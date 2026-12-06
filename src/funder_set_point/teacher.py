"""StartLux teacher distillation shards, non-Latin synthetic mining, and Stage 2A assembly.

CLI subcommands:
    python -m funder_set_point.teacher prepare ...
    python -m funder_set_point.teacher score_shard ...
    python -m funder_set_point.teacher calibrate_and_assemble ...

All heavy ML imports (`torch`, `transformers`, `huggingface_hub`) are kept lazy inside functions so
pure-Python preprocessing, HTTP shard scoring, calibration, and assembly run cleanly without GPU libraries.
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import hashlib
import http.client
import json
import math
import os
import random
import re
import threading
import time
import unicodedata

from funder_set_point.annotate import (
    BARE_SCHEME_ACRONYMS,
    COMPOUND_SEP_RE,
    is_ror_grounded_in_target,
)
from funder_set_point.data_loader import (
    ModeIsolatedCandidateGenerator,
    _resolve_dedup_rors,
    deterministic_shuffle_candidates,
    load_all_blocked_fundref_ids,
    serialize_mode_query,
)
from funder_set_point.records import (
    default_root_dir,
    parse_quarantined_keys,
    resolve_benchmark_path,
    resolve_ror,
)
from funder_set_point.serialize import MODES
from funder_set_point.stage2_set_model import build_mention_tester, extract_target_text

DEFAULT_ROOT_DIR = default_root_dir()
DEFAULT_QUESTION_PATH = "prompts/startlux_question.txt"
HF_NONLATIN_REPO = "adambuttrick/ror-set-point-matching-train-validation-test"
HF_NONLATIN_FILENAME = "data/synthetic_non_latin/train.jsonl"

QUESTION_KEY = "names_this_institution"
TEACHER_MODEL_NAME = "jev-1.13.0"
RETRY_WAIT = 1.0
PLATT_EPS = 1e-6
ALLOWED_HF_FORMS = frozenset({"full", "short", "other_script", "mixed", "unit"})
RELATION_KINDS = ("parent", "child", "related", "predecessor", "successor")


# ---------------------------------------------------------------------------
# General I/O & text helpers
# ---------------------------------------------------------------------------


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def _atomic_write_json(path: str, payload: dict) -> None:
    _ensure_parent_dir(path)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _iter_jsonl(path: str, limit: int = 0):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        count = 0
        for line in f:
            s = line.strip()
            if not s:
                continue
            yield json.loads(s)
            count += 1
            if limit and count >= limit:
                return


def _write_jsonl(path: str, rows) -> int:
    _ensure_parent_dir(path)
    tmp = f"{path}.tmp.{os.getpid()}"
    n = 0
    if path.endswith(".gz"):
        f = gzip.open(tmp, "wt", encoding="utf-8")
    else:
        f = open(tmp, "w", encoding="utf-8")
    try:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    finally:
        f.close()
    os.replace(tmp, path)
    return n


def normalize_text(s: str) -> str:
    """NFKC, casefold, and every run of non-word characters collapsed to one space."""
    return " ".join(re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", str(s or "")).casefold()).split())


def resolve_question_path(question_path: str, root_dir: str) -> str:
    """Resolve question file path directly, relative to package, or relative to `root_dir`."""
    candidates = [
        question_path,
        os.path.join(os.path.dirname(__file__), question_path),
        os.path.join(os.path.dirname(__file__), "prompts", os.path.basename(question_path)),
        os.path.join(root_dir, question_path),
        os.path.join(root_dir, "src", "funder_set_point", question_path),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Question file not found: {question_path}")


def load_ror_records_and_withdrawn(root_dir: str) -> tuple[dict[str, dict], set[str], dict[str, str | None]]:
    """Load ROR v2.16 active/inactive records and withdrawn resolution map."""
    ror_dir = os.path.join(root_dir, "data", "ror_records")
    ror_by_id: dict[str, dict] = {}
    with gzip.open(os.path.join(ror_dir, "records.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            ror_by_id[r["ror_id"]] = r
    withdrawn_path = os.path.join(ror_dir, "withdrawn.json")
    if os.path.exists(withdrawn_path):
        with open(withdrawn_path, encoding="utf-8") as f:
            withdrawn = json.load(f)
    else:
        withdrawn = {}
    return ror_by_id, set(ror_by_id), withdrawn


def load_sealed_unseen_rors(root_dir: str) -> set[str]:
    """Load all sealed unseen ROR IDs (active + lineage relatives) from `data/splits/unseen_ror_ids.json`."""
    path = os.path.join(root_dir, "data", "splits", "unseen_ror_ids.json")
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return set(data.get("all_sealed_unseen_ror_ids") or ()) | set(data.get("active_unseen_rors") or ())


def compute_sealed_and_neighbors(sealed_unseen: set[str], ror_by_id: dict[str, dict]) -> set[str]:
    """Return `sealed_unseen` union all 1-hop relation neighbors (both directions) in `ror_by_id`."""
    blocked = set(sealed_unseen)
    for rid in sealed_unseen:
        rrow = ror_by_id.get(rid)
        if not rrow:
            continue
        rels = rrow.get("relations") or {}
        for kind in RELATION_KINDS:
            for item in rels.get(kind) or ():
                if item.get("id"):
                    blocked.add(item["id"])
    for rid, rrow in ror_by_id.items():
        rels = rrow.get("relations") or {}
        if any(item.get("id") in sealed_unseen for kind in RELATION_KINDS for item in (rels.get(kind) or ())):
            blocked.add(rid)
    return blocked


def load_ambiguous_homonym_norms(root_dir: str) -> set[str]:
    """Load normalized ambiguous homonym strings from `data/splits/ror_strata_metadata.json.gz`."""
    path = os.path.join(root_dir, "data", "splits", "ror_strata_metadata.json.gz")
    if not os.path.exists(path):
        return set()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict) and "ambiguous_homonym_norms" in obj:
                return {normalize_text(x) for x in obj["ambiguous_homonym_norms"] if normalize_text(x)}
    return set()


def load_heldout_mode1_names(root_dir: str) -> set[str]:
    """Collect normalized Mode-1 funder names from val, test, unseen_organizations, and benchmark_v2_16_aligned."""
    names: set[str] = set()
    splits_dir = os.path.join(root_dir, "data", "splits")
    for works_fn in ("val_works.jsonl.gz", "test_works.jsonl.gz", "unseen_organizations_works.jsonl.gz"):
        p = os.path.join(splits_dir, works_fn)
        if not os.path.exists(p):
            continue
        for work in _iter_jsonl(p):
            for assn in work.get("assertions") or ():
                fn = normalize_text(assn.get("funder_name") or "")
                if fn:
                    names.add(fn)
    bench_p = resolve_benchmark_path(root_dir, "benchmark_v2_16_aligned.jsonl")
    if os.path.exists(bench_p):
        for row in _iter_jsonl(bench_p):
            fn = normalize_text(row.get("input") or "")
            if fn:
                names.add(fn)
    return names


def _build_lineage_components(ror_by_id: dict[str, dict]) -> dict[str, str]:
    """Map each ROR ID to its connected lineage component root across parent/child/predecessor/successor."""
    parent = {rid: rid for rid in ror_by_id}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for rid, row in ror_by_id.items():
        rels = row.get("relations") or {}
        for kind in ("parent", "child", "predecessor", "successor"):
            for item in rels.get(kind) or ():
                tid = item.get("id")
                if tid in parent:
                    ra, rb = find(rid), find(tid)
                    if ra != rb:
                        parent[rb] = ra
    return {rid: find(rid) for rid in ror_by_id}


def load_verified_mode1_positive_norms(root_dir: str) -> set[str]:
    """Return normalized Mode-1 funder names verified positive at least once and never NIL in master_annotated."""
    splits_dir = os.path.join(root_dir, "data", "splits")
    works_path = os.path.join(splits_dir, "train_works.jsonl.gz")
    focals_path = os.path.join(splits_dir, "train_focal_assertions.jsonl.gz")
    if not (os.path.exists(works_path) and os.path.exists(focals_path)):
        return set()

    work_assertions: dict[str, list[dict]] = {}
    for work in _iter_jsonl(works_path):
        rid = work.get("record_id")
        if rid is not None:
            work_assertions[str(rid)] = work.get("assertions") or []

    verified_statuses = ("astra_xhigh_verified", "gold_human", "funder_verified")
    pos_norms: set[str] = set()
    nil_norms: set[str] = set()
    for focal in _iter_jsonl(focals_path):
        if focal.get("split_origin") != "master_annotated":
            continue
        if "funder_string" not in (focal.get("supported_modes") or ()):
            continue
        if focal.get("label_status") not in verified_statuses:
            continue
        assertions = work_assertions.get(str(focal.get("record_id")))
        aidx = int(focal.get("assertion_idx", -1))
        if not assertions or not (0 <= aidx < len(assertions)):
            continue
        assn = assertions[aidx]
        norm = normalize_text(assn.get("funder_name") or "")
        if not norm:
            continue
        target_only = focal.get("ror_ids_target_only")
        if bool(target_only):
            pos_norms.add(norm)
        elif target_only == []:
            nil_norms.add(norm)

    return pos_norms - nil_norms


_RULE2_BARE_SCHEME_RE = re.compile(
    r"(?:"
    r"national\s+key\s+(?:r\s*&\s*d|research\s+and\s+development)"
    r"|key\s+research\s+and\s+development\s+program(?:me)?"
    r"|young\s+scholars"
    r"|youth\s+science\s+fund"
    r"|fundamental\s+research\s+funds\s+for\s+the\s+central\s+universities"
    r"|horizon\s*(?:2020|europe)"
    r"|marie\s+sk[lł]odowska[- ]curie"
    r"|\bfp7\b"
    r"|\bkakenhi\b"
    r"|grant[- ]in[- ]aid"
    r"|programma\s+(?:operativo|attuativo)"
    r"|por[- ]?fesr"
    r"|\berdf\b"
    r"|\bfeder\b"
    r"|national\s+funding\s+of\s+social\s+sciences"
    r")",
    re.I,
)

_RULE4_WRAPPER_RE = re.compile(
    r"\b(?:hospital|clinic|veterinary|infirmary|sanatorium|societe\s+des\s+medecins|alumni\s+association)\b",
    re.I,
)


def _fold_diacritics(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", str(s or "")) if not unicodedata.combining(ch))


def _extract_target_name_from_query(q_text: str) -> tuple[bool, str]:
    """Return `(has_target_tag, target_name)` extracted from `[TARGET] name: ...` or bare string."""
    s = str(q_text or "").strip()
    if "[TARGET]" not in s:
        return False, s
    m_target = re.search(r"\[TARGET\]\s*(.*?)(?=\s+\[(?:SIBLINGS|WORK|STATEMENT)\]|$)", s, re.S)
    target_body = m_target.group(1) if m_target else ""
    m_name = re.search(r"(?:^|\s)name:\s*(.*?)(?=\s*;\s*(?:id|scheme|award|title):|$)", target_body, re.S)
    return True, (m_name.group(1).strip() if m_name else "")


def _org_explicitly_named_in_target(target_name: str, ror_row: dict) -> bool:
    if not ror_row or not target_name:
        return False
    norm_t = f" {normalize_text(_fold_diacritics(target_name))} "
    for acr in ror_row.get("acronyms") or ():
        a = str(acr or "").strip()
        if len(a) >= 2 and a.lower() not in BARE_SCHEME_ACRONYMS:
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(a)}(?![A-Za-z0-9])", target_name):
                return True
    all_names = (
        [ror_row.get("name") or ""]
        + [x["v"] if isinstance(x, dict) else str(x) for x in (ror_row.get("labels") or ())]
        + list(ror_row.get("aliases") or ())
    )
    for nm in all_names:
        nn = normalize_text(_fold_diacritics(nm))
        if len(nn) >= 5 and f" {nn} " in norm_t:
            return True
    return False


def _is_matching_healthcare_or_wrapper_ror(target_name: str, ror_row: dict) -> bool:
    if not ror_row:
        return False
    types = {str(t).lower() for t in (ror_row.get("types") or ())}
    if "healthcare" in types and is_ror_grounded_in_target({"funder_name": target_name}, ror_row):
        return True
    all_names = (
        [ror_row.get("name") or ""]
        + [x["v"] if isinstance(x, dict) else str(x) for x in (ror_row.get("labels") or ())]
        + list(ror_row.get("aliases") or ())
    )
    has_wrapper_in_ror = any(_RULE4_WRAPPER_RE.search(_fold_diacritics(nm)) for nm in all_names if nm)
    return has_wrapper_in_ror and is_ror_grounded_in_target({"funder_name": target_name}, ror_row)


def is_rule2_or_rule4_teacher_hazard(
    q_text: str,
    p_cal: dict[str, float],
    ror_by_id: dict[str, dict] | None = None,
) -> bool:
    """Detect unverified positive StartLux items matching Rule 2 bare schemes or Rule 4 ROR-absent wrappers."""
    pos_cands = [rid for rid, p in (p_cal or {}).items() if p >= 0.5]
    if not pos_cands:
        return False

    _, target_name = _extract_target_name_from_query(q_text)
    if not target_name:
        return True

    folded = _fold_diacritics(target_name)
    ror_map = ror_by_id or {}

    if _RULE2_BARE_SCHEME_RE.search(folded):
        if not any(_org_explicitly_named_in_target(target_name, ror_map.get(rid)) for rid in pos_cands):
            return True

    if _RULE4_WRAPPER_RE.search(folded):
        if not any(_is_matching_healthcare_or_wrapper_ror(target_name, ror_map.get(rid)) for rid in pos_cands):
            return True

    return False


def is_bare_mode1_homonym_collision(
    mode: str,
    q_text: str,
    p_cal: dict[str, float],
    comp_of: dict[str, str],
    effective_homonym_norms: set[str],
    multi_lineage_p_thresh: float = 0.35,
) -> tuple[bool, str | None]:
    """Detect Mode-1 bare homonym collisions while sparing single-lineage parent/child/predecessor/successor spans."""
    if mode != "funder_string":
        return False, None
    raw_name = q_text[len("[TARGET] name:"):].strip() if q_text.startswith("[TARGET] name:") else q_text.strip()
    norm_name = normalize_text(raw_name)
    if norm_name and norm_name in effective_homonym_norms:
        return True, "ambiguous_table"
    if not COMPOUND_SEP_RE.search(raw_name) and "," not in raw_name:
        comps = {comp_of.get(r, r) for r, p in p_cal.items() if p >= multi_lineage_p_thresh}
        if len(comps) <= 1:
            return False, None
        return True, "multi_lineage_teacher"
    return False, None


# ---------------------------------------------------------------------------
# StartLux jev-1.13.0 card & request formatting
# ---------------------------------------------------------------------------


def build_startlux_card(r: dict) -> dict:
    """Format a ROR record into the 6-field `jev-1.13.0` institution card."""
    name = str(r.get("name") or "")
    raw_labels = [
        x["v"] if isinstance(x, dict) else str(x)
        for x in (r.get("labels") or ())
        if (x.get("v") if isinstance(x, dict) else x)
    ]
    raw_aliases = [str(x) for x in (r.get("aliases") or ()) if x]
    other = [x for x in dict.fromkeys(raw_labels + raw_aliases) if x != name]
    places = r.get("places") or ()
    place = places[0] if places and isinstance(places[0], dict) else {}
    types = [str(t) for t in (r.get("types") or ()) if t]
    acronyms = sorted({str(a) for a in (r.get("acronyms") or ()) if a})
    return {
        "name": name,
        "other_names": other[:6],
        "acronyms": acronyms[:4],
        "type": ", ".join(types) if types else None,
        "city": place.get("city"),
        "country": place.get("country"),
    }


def build_startlux_request_body(query_text: str, institution_card: dict, question_text: str) -> dict:
    """Build the `/v1/systemone` request payload for the StartLux teacher."""
    return {
        "model": TEACHER_MODEL_NAME,
        "state": {
            "affiliation_string": query_text,
            "institution": institution_card,
        },
        "questions": {
            QUESTION_KEY: {
                "type": "noul",
                "instructions": question_text,
            }
        },
    }


# ---------------------------------------------------------------------------
# Lazy dense retriever encoding & search
# ---------------------------------------------------------------------------


def _load_retriever_artifacts(model_dir: str, vectors_path: str | None = None, device: str | None = None):
    import torch
    from transformers import AutoModel, AutoTokenizer

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if not vectors_path:
        cand_local = [
            os.path.join(model_dir, "ror_vectors.pt"),
            os.path.join(os.path.dirname(model_dir.rstrip("/")), "ror_vectors.pt"),
        ]
        found = next((p for p in cand_local if os.path.isfile(p)), None)
        if found:
            vectors_path = found
        else:
            from huggingface_hub import hf_hub_download

            vectors_path = hf_hub_download(model_dir, "ror_v2_16/ror_vectors.pt")
    cfg_path = os.path.join(model_dir, "retriever_config.json")
    query_max_tokens = 384
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            query_max_tokens = int(json.load(f).get("query_max_tokens", 384))
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir)
    model = (model.half() if dev.type == "cuda" else model.float()).to(dev).eval()
    blob = torch.load(vectors_path, map_location="cpu")
    vec_ror_ids: list[str] = list(blob["ror_ids"])
    vectors = blob["vectors"].to(dev, dtype=torch.float16 if dev.type == "cuda" else torch.float32)
    return model, tok, vectors, vec_ror_ids, query_max_tokens, dev


def _dense_search_with_scores(
    unique_queries: list[str],
    model_dir: str,
    vectors_path: str,
    top_k: int,
    batch_size: int = 512,
    device: str | None = None,
    gold_by_query: dict[str, list[str]] | None = None,
    chunk_size: int = 1024,
) -> tuple[dict[str, tuple[list[str], list[float]]], dict[str, dict[str, float]]]:
    """Encode `unique_queries` once and return `(dense_hits_by_q, gold_scores_by_q)`."""
    import torch
    from funder_set_point.stage1_retriever import QUERY_PREFIX, _encode_texts

    if not unique_queries:
        return {}, {}

    model, tok, vectors, vec_ror_ids, query_max_tokens, dev = _load_retriever_artifacts(
        model_dir, vectors_path, device=device
    )
    ror_to_idx = {rid: idx for idx, rid in enumerate(vec_ror_ids)}
    q_vecs = _encode_texts(
        model,
        tok,
        unique_queries,
        QUERY_PREFIX,
        query_max_tokens,
        batch_size,
        dev,
        out_dtype=vectors.dtype,
    )
    k = min(top_k, len(vec_ror_ids))
    hits: dict[str, tuple[list[str], list[float]]] = {}
    gold_scores: dict[str, dict[str, float]] = {}

    with torch.no_grad():
        for start in range(0, len(unique_queries), chunk_size):
            end = min(start + chunk_size, len(unique_queries))
            sim = q_vecs[start:end] @ vectors.T
            vals, idxs = sim.float().topk(k, dim=1)
            for offset, (row_idxs, row_vals) in enumerate(zip(idxs.cpu().tolist(), vals.cpu().tolist())):
                q = unique_queries[start + offset]
                hits[q] = ([vec_ror_ids[j] for j in row_idxs], [float(v) for v in row_vals])
                if gold_by_query and q in gold_by_query:
                    gs = {}
                    for gid in gold_by_query[q]:
                        ridx = ror_to_idx.get(gid)
                        if ridx is not None:
                            gs[gid] = float(sim[offset, ridx].item())
                    gold_scores[q] = gs

    del model, vectors, q_vecs
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return hits, gold_scores


# ---------------------------------------------------------------------------
# Subcommand 1: prepare
# ---------------------------------------------------------------------------


def _make_minimal_funder_record(
    record_id: str,
    funder_name: str,
    funding_scheme: list[str] | None = None,
    award_ids: list[str] | None = None,
    award_title: list[str] | None = None,
) -> dict:
    return {
        "record_id": record_id,
        "source_track": "synthetic_non_latin",
        "source_name": "synthetic_non_latin",
        "license": None,
        "work_ids": {},
        "statement_language": None,
        "funding_statement": None,
        "assertions": [
            {
                "assertion_idx": 0,
                "funder_name": funder_name,
                "asserted_funder_ids": [],
                "funding_scheme": list(funding_scheme or ()),
                "award_ids": list(award_ids or ()),
                "award_title": list(award_title or ()),
                "ror_labels": {"status": "unassigned"},
                "is_trainable_focal": True,
            }
        ],
        "split_origin": "synthetic",
        "work_context": None,
    }


def _download_hf_synthetic_nonlatin() -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=HF_NONLATIN_REPO,
        filename=HF_NONLATIN_FILENAME,
        repo_type="dataset",
    )


def mine_four_filter_negatives(
    gold_ror_ids: list[str],
    dense_ids: list[str],
    dense_scores: list[float],
    gold_score_map: dict[str, float],
    ror_by_id: dict[str, dict],
    by_norm_name: dict[str, set[str]],
    ratio: float = 0.95,
    keep: int = 10,
    counts: collections.Counter | None = None,
) -> list[str]:
    """Run 4-filter hard-negative selection (label, related, same name, >= ratio*gold) over ranked dense hits."""
    labels = set(gold_ror_ids)
    related: set[str] = set()
    same_name: set[str] = set()
    for gid in labels:
        row = ror_by_id.get(gid)
        if not row:
            continue
        for kind in RELATION_KINDS:
            for item in (row.get("relations") or {}).get(kind) or ():
                if item.get("id"):
                    related.add(item["id"])
        same_name.update(by_norm_name.get(normalize_text(row.get("name") or ""), ()))

    g_scores = [gold_score_map[g] for g in labels if g in gold_score_map]
    top_gold_score = max(g_scores) if g_scores else None
    bar = (ratio * top_gold_score) if top_gold_score is not None else None

    negs: list[str] = []
    for x, s in zip(dense_ids, dense_scores):
        if x in labels:
            if counts is not None:
                counts["dropped: label"] += 1
            continue
        if x in related:
            if counts is not None:
                counts["dropped: related"] += 1
            continue
        if x in same_name:
            if counts is not None:
                counts["dropped: same name"] += 1
            continue
        if bar is not None and s >= bar:
            if counts is not None:
                counts["dropped: score"] += 1
            continue
        if x not in ror_by_id:
            continue
        negs.append(x)
        if len(negs) == keep:
            break
    return negs


def _select_teacher_candidates(
    dense_ids: list[str],
    lexical_ids: list[str],
    dense_k: int,
    candidates_per_query: int,
) -> list[str]:
    """Merge `top-dense_k` dense + lexical candidates up to `candidates_per_query` (backfilling from dense)."""
    out: list[str] = []
    seen: set[str] = set()
    for rid in dense_ids[:dense_k]:
        if len(out) >= candidates_per_query:
            break
        if rid not in seen:
            seen.add(rid)
            out.append(rid)
    for rid in lexical_ids:
        if len(out) >= candidates_per_query:
            break
        if rid not in seen:
            seen.add(rid)
            out.append(rid)
    for rid in dense_ids[dense_k:]:
        if len(out) >= candidates_per_query:
            break
        if rid not in seen:
            seen.add(rid)
            out.append(rid)
    return out


def _ingest_nonlatin_sources(
    hf_synthetic_jsonl: str | None,
    funder_nonlatin_jsonl: str | None,
    active_ids: set[str],
    withdrawn: dict[str, str | None],
    ror_by_id: dict[str, dict],
    blocked_fundrefs: frozenset[str],
    sealed_and_neighbors: set[str],
    heldout_mode1_names: set[str],
    ambiguous_homonym_norms: set[str],
    unit_sample_rate: float,
    seed: int,
) -> tuple[list[dict], collections.Counter]:
    counts: collections.Counter = collections.Counter()
    rng = random.Random(seed)
    items: list[dict] = []

    def _touches_sealed(raw_ids, resolved_ids) -> bool:
        for rid in list(raw_ids) + list(resolved_ids):
            if rid in sealed_and_neighbors:
                return True
        return False

    if hf_synthetic_jsonl:
        for idx, row in enumerate(_iter_jsonl(hf_synthetic_jsonl)):
            counts["hf_total"] += 1
            form = row.get("form")
            if form not in ALLOWED_HF_FORMS:
                counts["hf_dropped_form"] += 1
                continue
            if form == "unit" and rng.random() >= unit_sample_rate:
                counts["hf_dropped_unit_subsample"] += 1
                continue
            raw_rors = list(row.get("ror_ids") or ())
            if row.get("ror_id") and row["ror_id"] not in raw_rors:
                raw_rors.append(row["ror_id"])
            resolved = [
                r for r in _resolve_dedup_rors(raw_rors, active_ids, withdrawn) if r in ror_by_id
            ]
            if not resolved:
                counts["hf_dropped_empty_ror"] += 1
                continue
            if _touches_sealed(raw_rors, resolved):
                counts["hf_dropped_sealed_unseen"] += 1
                continue
            text = " ".join(str(row.get("text") or "").split())
            norm = normalize_text(text)
            if not norm or norm in heldout_mode1_names or norm in ambiguous_homonym_norms:
                counts["hf_dropped_heldout_or_homonym"] += 1
                continue
            item_id = f"hf_nl_{idx}"
            rec = _make_minimal_funder_record(item_id, text)
            items.append(
                {
                    "item_id": item_id,
                    "source": "hf_synthetic_nonlatin",
                    "form": form,
                    "mode": "funder_string",
                    "query_text": f"[TARGET] name: {text}",
                    "record": rec,
                    "focal_idx": 0,
                    "ror_ids": resolved,
                    "is_nil": False,
                    "weight_multiplier": 1.0,
                }
            )
            counts["hf_kept"] += 1

    if funder_nonlatin_jsonl:
        for idx, row in enumerate(_iter_jsonl(funder_nonlatin_jsonl)):
            counts["funder_nl_total"] += 1
            if isinstance(row.get("record"), dict):
                rec = row["record"]
                focal_idx = int(row.get("focal_idx", 0))
                assn = (rec.get("assertions") or [])[focal_idx]
                funder_name = " ".join(str(assn.get("funder_name") or "").split())
                has_award = bool(
                    assn.get("award_ids") or assn.get("funding_scheme") or assn.get("award_title")
                )
                mode = (
                    row.get("serialization_mode")
                    or row.get("mode")
                    or ("funder_and_award" if has_award else "funder_string")
                )
                query_text = (
                    row.get("serialized_query")
                    or row.get("query_text")
                    or serialize_mode_query(rec, focal_idx, mode, blocked_fundrefs=blocked_fundrefs)
                )
            elif isinstance(row.get("assertions"), list) and row["assertions"]:
                rec = row
                focal_idx = int(row.get("focal_idx", 0))
                assn = row["assertions"][focal_idx]
                funder_name = " ".join(str(assn.get("funder_name") or row.get("text") or "").split())
                has_award = bool(
                    assn.get("award_ids") or assn.get("funding_scheme") or assn.get("award_title")
                )
                mode = (
                    row.get("serialization_mode")
                    or row.get("mode")
                    or ("funder_and_award" if has_award else "funder_string")
                )
                query_text = (
                    row.get("serialized_query")
                    or row.get("query_text")
                    or serialize_mode_query(rec, focal_idx, mode, blocked_fundrefs=blocked_fundrefs)
                )
            else:
                funder_name = " ".join(str(row.get("funder_name") or row.get("text") or "").split())
                rec = _make_minimal_funder_record(
                    f"funder_nl_{idx}",
                    funder_name,
                    funding_scheme=row.get("funding_scheme"),
                    award_ids=row.get("award_ids"),
                    award_title=row.get("award_title"),
                )
                focal_idx = 0
                has_award = bool(
                    row.get("award_ids") or row.get("funding_scheme") or row.get("award_title")
                )
                mode = (
                    row.get("serialization_mode")
                    or row.get("mode")
                    or ("funder_and_award" if has_award else "funder_string")
                )
                query_text = (
                    row.get("serialized_query")
                    or row.get("query_text")
                    or serialize_mode_query(rec, 0, mode, blocked_fundrefs=blocked_fundrefs)
                )

            if not query_text or not funder_name:
                counts["funder_nl_dropped_empty_query"] += 1
                continue
            if mode not in ("funder_string", "funder_and_award"):
                mode = "funder_string"

            raw_rors = list(row.get("ror_ids") or ())
            if row.get("ror_id") and row["ror_id"] not in raw_rors:
                raw_rors.append(row["ror_id"])
            resolved = [
                r for r in _resolve_dedup_rors(raw_rors, active_ids, withdrawn) if r in ror_by_id
            ]
            if _touches_sealed(raw_rors, resolved):
                counts["funder_nl_dropped_sealed_unseen"] += 1
                continue

            is_nil = (
                bool(row.get("is_nil"))
                or row.get("form") == "hard_nil"
                or bool(row.get("nil_category"))
            ) and len(raw_rors) == 0
            if not resolved and not is_nil:
                counts["funder_nl_dropped_unresolved"] += 1
                continue

            norm_name = normalize_text(funder_name)
            if not norm_name or norm_name in heldout_mode1_names:
                counts["funder_nl_dropped_heldout_name"] += 1
                continue
            if (not is_nil) and mode == "funder_string" and norm_name in ambiguous_homonym_norms:
                counts["funder_nl_dropped_ambiguous_homonym"] += 1
                continue

            items.append(
                {
                    "item_id": str(row.get("item_id") or f"funder_nl_{idx}"),
                    "source": "funder_nonlatin",
                    "mode": mode,
                    "query_text": query_text,
                    "record": rec,
                    "focal_idx": focal_idx,
                    "ror_ids": resolved,
                    "is_nil": is_nil,
                    "weight_multiplier": 2.0,
                }
            )
            counts["funder_nl_kept_nil" if is_nil else "funder_nl_kept_pos"] += 1

    return items, counts


def _ingest_extra_synthetic_sources(
    extra_paths: list[str] | None,
    active_ids: set[str],
    withdrawn: dict[str, str | None],
    ror_by_id: dict[str, dict],
    blocked_fundrefs: frozenset[str],
    sealed_and_neighbors: set[str],
    heldout_mode1_names: set[str],
    ambiguous_homonym_norms: set[str],
) -> tuple[list[dict], collections.Counter]:
    """Ingest messy synthetic and real-mined JSONL(.GZ) files with strict unseen/homonym guards."""
    counts: collections.Counter = collections.Counter()
    items: list[dict] = []
    if not extra_paths:
        return items, counts

    def _touches_sealed(raw_ids, resolved_ids) -> bool:
        return any(rid in sealed_and_neighbors for rid in list(raw_ids) + list(resolved_ids))

    for p_idx, path in enumerate(extra_paths):
        if not path:
            continue
        for idx, row in enumerate(_iter_jsonl(path)):
            counts["messy_total"] += 1
            if isinstance(row.get("record"), dict):
                rec = row["record"]
                focal_idx = int(row.get("focal_idx", 0))
                assn = (rec.get("assertions") or [])[focal_idx]
                funder_name = " ".join(str(assn.get("funder_name") or "").split())
                mode = row.get("serialization_mode") or row.get("mode") or "funder_string"
                if mode not in MODES:
                    mode = "funder_string"
                query_text = (
                    row.get("serialized_query")
                    or row.get("query_text")
                    or row.get("s")
                    or serialize_mode_query(rec, focal_idx, mode, blocked_fundrefs=blocked_fundrefs)
                )
                lbl = assn.get("ror_labels") or {}
                raw_rors = list(
                    row.get("ror_ids")
                    or row.get("gold_ror_ids")
                    or lbl.get("named_ror_ids")
                    or ()
                )
            elif isinstance(row.get("assertions"), list) and row["assertions"]:
                rec = row
                focal_idx = int(row.get("focal_idx", 0))
                assn = row["assertions"][focal_idx]
                funder_name = " ".join(str(assn.get("funder_name") or row.get("text") or "").split())
                sup = assn.get("supported_modes") or row.get("supported_modes") or ()
                mode = row.get("serialization_mode") or row.get("mode") or (sup[-1] if sup else "funder_string")
                if mode not in MODES:
                    mode = "funder_string"
                query_text = (
                    row.get("serialized_query")
                    or row.get("query_text")
                    or row.get("s")
                    or serialize_mode_query(rec, focal_idx, mode, blocked_fundrefs=blocked_fundrefs)
                )
                lbl = assn.get("ror_labels") or {}
                raw_rors = list(
                    row.get("ror_ids")
                    or row.get("gold_ror_ids")
                    or lbl.get("named_ror_ids")
                    or assn.get("named_ror_ids")
                    or ()
                )
            else:
                query_text = row.get("serialized_query") or row.get("query_text") or row.get("s") or ""
                funder_name = " ".join(
                    str(row.get("funder_name") or row.get("text") or extract_target_text(query_text)).split()
                )
                rec = _make_minimal_funder_record(
                    f"messy_{p_idx}_{idx}",
                    funder_name,
                    funding_scheme=row.get("funding_scheme"),
                    award_ids=row.get("award_ids"),
                    award_title=row.get("award_title"),
                )
                focal_idx = 0
                mode = row.get("serialization_mode") or row.get("mode") or "funder_string"
                if mode not in MODES:
                    mode = "funder_string"
                if not query_text and funder_name:
                    query_text = serialize_mode_query(rec, 0, mode, blocked_fundrefs=blocked_fundrefs) or ""
                raw_rors = list(
                    row.get("ror_ids")
                    or row.get("gold_ror_ids")
                    or row.get("named_ror_ids")
                    or ()
                )
                if not raw_rors and row.get("y") is not None:
                    c_src = row.get("c") or row.get("cands") or row.get("merged_cands_48") or ()
                    raw_rors = [cid for cid, tgt in zip(c_src, row["y"]) if float(tgt) >= 0.5]

            if row.get("ror_id") and row["ror_id"] not in raw_rors:
                raw_rors.append(row["ror_id"])
            if not query_text:
                counts["messy_dropped_empty_query"] += 1
                continue

            resolved = [
                r for r in _resolve_dedup_rors(raw_rors, active_ids, withdrawn) if r in ror_by_id
            ]
            if _touches_sealed(raw_rors, resolved):
                counts["messy_dropped_sealed_unseen"] += 1
                continue

            is_nil = bool(row.get("is_nil")) or (len(raw_rors) == 0)
            if not resolved and not is_nil:
                counts["messy_dropped_unresolved"] += 1
                continue

            if mode == "funder_string":
                norm_name = normalize_text(funder_name)
                if not norm_name or norm_name in heldout_mode1_names:
                    counts["messy_dropped_heldout_name"] += 1
                    continue
                if (not is_nil) and norm_name in ambiguous_homonym_norms:
                    counts["messy_dropped_ambiguous_homonym"] += 1
                    continue

            src = str(row.get("source") or row.get("src") or row.get("split_origin") or "messy_synthetic")
            if src == "v3_real_mined":
                src = "real_mined"
            item = {
                "item_id": str(row.get("item_id") or row.get("record_id") or f"messy_{p_idx}_{idx}"),
                "source": src,
                "mode": mode,
                "query_text": query_text,
                "record": rec,
                "focal_idx": focal_idx,
                "ror_ids": resolved,
                "is_nil": is_nil,
                "weight_multiplier": float(row.get("weight_multiplier", 1.0)),
            }
            for opt_k in ("dense_top32", "lexical_48", "merged_cands_48", "negs", "cands", "c", "m", "mask", "loss_mask", "y", "targets"):
                if opt_k in row and row[opt_k] is not None:
                    item[opt_k] = row[opt_k]
            raw_hns = list(row.get("hard_neg_rors") or ())
            if isinstance(row.get("record"), dict):
                raw_hns.extend(row["record"].get("hard_neg_rors") or ())
            resolved_hns = [
                r
                for r in _resolve_dedup_rors(raw_hns, active_ids, withdrawn)
                if r in ror_by_id and r not in sealed_and_neighbors and r not in set(resolved)
            ]
            if resolved_hns:
                item["hard_neg_rors"] = resolved_hns
            items.append(item)
            counts["messy_kept_nil" if is_nil else "messy_kept_pos"] += 1

    return items, counts


def _mine_synthetic_items(
    items: list[dict],
    cand_gen: ModeIsolatedCandidateGenerator,
    ror_by_id: dict[str, dict],
    by_norm_name: dict[str, set[str]],
    init_retriever_dir: str,
    init_vectors_path: str,
    batch_size: int,
    device: str | None,
    seed: int,
    search_fn,
) -> tuple[list[dict], collections.Counter]:
    """Run dense search + 4-filter negative mining + candidate pool assembly for synthetic items."""
    mine_counts: collections.Counter = collections.Counter()
    if not items:
        return [], mine_counts

    unique_q = list(dict.fromkeys(it["query_text"] for it in items))
    gold_by_q: dict[str, list[str]] = collections.defaultdict(list)
    seen_gold_q: dict[str, set[str]] = collections.defaultdict(set)
    for it in items:
        for g in it["ror_ids"]:
            if g not in seen_gold_q[it["query_text"]]:
                seen_gold_q[it["query_text"]].add(g)
                gold_by_q[it["query_text"]].append(g)

    hits, gold_scores = search_fn(
        unique_q,
        init_retriever_dir,
        init_vectors_path,
        top_k=64,
        batch_size=batch_size,
        device=device,
        gold_by_query=gold_by_q,
    )

    out_rows: list[dict] = []
    for it in items:
        q_text = it["query_text"]
        d_ids, d_scores = hits.get(q_text, ([], []))
        lex_48 = it.get("lexical_48")
        if lex_48 is None:
            lex_48 = cand_gen.generate_lexical_and_heuristic_candidates(
                it["record"], it["focal_idx"], it["mode"], cap=48
            )
        dense_32 = [r for r in d_ids[:32] if r in ror_by_id]
        merged_48 = deterministic_shuffle_candidates(
            list(dict.fromkeys(dense_32 + list(lex_48)))[:48], q_text, seed=seed
        )
        if it["ror_ids"]:
            negs = mine_four_filter_negatives(
                gold_ror_ids=it["ror_ids"],
                dense_ids=d_ids[:64],
                dense_scores=d_scores[:64],
                gold_score_map=gold_scores.get(q_text, {}),
                ror_by_id=ror_by_id,
                by_norm_name=by_norm_name,
                ratio=0.95,
                keep=10,
                counts=mine_counts,
            )
            mine_counts["pos_rows"] += 1
            mine_counts["negatives_kept"] += len(negs)
        else:
            negs = []
            mine_counts["nil_rows"] += 1

        out_row = {
            "item_id": it["item_id"],
            "source": it["source"],
            "mode": it["mode"],
            "query_text": q_text,
            "ror_ids": it["ror_ids"],
            "is_nil": it["is_nil"],
            "negs": negs,
            "dense_top32": dense_32,
            "lexical_48": lex_48,
            "merged_cands_48": merged_48,
            "weight_multiplier": it["weight_multiplier"],
        }
        if "form" in it:
            out_row["form"] = it["form"]
        out_rows.append(out_row)
    return out_rows, mine_counts


def run_prepare(args: argparse.Namespace, dense_search_fn=None) -> dict:
    """Prepare StartLux teacher request shards + cleaned mined non-Latin and extra synthetic datasets."""
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.shards < 1:
        raise ValueError(f"--shards must be >= 1, got {args.shards}")

    blocked = load_all_blocked_fundref_ids(args.root_dir)
    cand_gen = ModeIsolatedCandidateGenerator(args.root_dir, blocked_fundrefs=blocked)
    ror_by_id = cand_gen.ror_by_id
    active_ids = cand_gen.active_ids
    withdrawn = cand_gen.withdrawn

    q_path = resolve_question_path(args.question_path, args.root_dir)
    with open(q_path, encoding="utf-8") as f:
        question_text = f.read().strip()
    cards = {rid: build_startlux_card(row) for rid, row in ror_by_id.items()}

    search_fn = dense_search_fn or _dense_search_with_scores
    nonlatin_only = bool(getattr(args, "nonlatin_only", False))

    if nonlatin_only:
        prev_manifest_path = os.path.join(args.out_dir, "prep_manifest.json")
        prev_manifest = {}
        if os.path.exists(prev_manifest_path):
            with open(prev_manifest_path, encoding="utf-8") as f:
                prev_manifest = json.load(f)
        shard_pair_counts = prev_manifest.get("shard_pair_counts") or [0] * args.shards
        part_a_counts = collections.Counter(prev_manifest.get("part_a_counts") or {})
        query_cands_path = os.path.join(args.out_dir, "query_candidates.jsonl.gz")
        shard_dirs = prev_manifest.get("outputs", {}).get("shard_dirs") or []
    else:
        if not args.distill_pool:
            default_pool = os.path.join(args.root_dir, "data", "teacher", "distill_pool.jsonl.gz")
            if os.path.isfile(default_pool):
                args.distill_pool = default_pool
            else:
                raise ValueError("--distill-pool is required unless --nonlatin-only is set")
        pool_items: list[dict] = []
        for raw in _iter_jsonl(args.distill_pool):
            row_type = raw["row_type"]
            if row_type not in ("unlabeled", "calibration"):
                raise ValueError(f"Unexpected row_type in distill_pool: {row_type!r}")
            mode = raw["mode"]
            rec = raw.get("record")
            focal_idx = int(raw.get("focal_idx", 0))
            q_text = raw.get("query_text")
            if not q_text and isinstance(rec, dict):
                q_text = serialize_mode_query(rec, focal_idx, mode, blocked_fundrefs=blocked)
            if not q_text:
                continue
            gold = []
            if row_type == "calibration":
                gold = [
                    r
                    for r in _resolve_dedup_rors(raw.get("gold_ror_ids") or (), active_ids, withdrawn)
                    if r in ror_by_id
                ]
            pool_items.append(
                {
                    "item_idx": len(pool_items),
                    "row_type": row_type,
                    "item_id": str(raw["item_id"]),
                    "mode": mode,
                    "record": rec,
                    "focal_idx": focal_idx,
                    "query_text": q_text,
                    "gold_ror_ids": gold,
                    "fold": raw.get("fold"),
                }
            )

        unique_pool_q = list(dict.fromkeys(it["query_text"] for it in pool_items))
        top_k_a = max(32, args.candidates_per_query, args.dense_k)
        pool_hits, _ = search_fn(
            unique_pool_q,
            args.init_retriever_dir,
            args.init_vectors_path,
            top_k=top_k_a,
            batch_size=args.batch_size,
            device=args.device,
            gold_by_query=None,
        )

        shard_writers = []
        shard_dirs = []
        for s in range(args.shards):
            sdir = os.path.join(args.out_dir, "shards", f"shard-{s:02d}-of-{args.shards:02d}")
            os.makedirs(sdir, exist_ok=True)
            shard_dirs.append(sdir)
            shard_writers.append(gzip.open(os.path.join(sdir, "requests.jsonl.gz"), "wt", encoding="utf-8"))

        cand_rows_out: list[dict] = []
        part_a_counts = collections.Counter()
        shard_pair_counts = [0] * args.shards

        try:
            for it in pool_items:
                idx = it["item_idx"]
                q_text = it["query_text"]
                dense_ids, _ = pool_hits.get(q_text, ([], []))
                dense_32 = [r for r in dense_ids[:32] if r in ror_by_id]
                if isinstance(it["record"], dict):
                    lex_48 = cand_gen.generate_lexical_and_heuristic_candidates(
                        it["record"], it["focal_idx"], it["mode"], cap=48
                    )
                else:
                    lex_48 = []

                teacher_cands = _select_teacher_candidates(
                    dense_ids=dense_ids,
                    lexical_ids=lex_48[:24],
                    dense_k=args.dense_k,
                    candidates_per_query=args.candidates_per_query,
                )
                merged_48 = deterministic_shuffle_candidates(
                    list(dict.fromkeys(dense_32 + lex_48))[:48], q_text, seed=args.seed
                )

                cand_row = {
                    "item_idx": idx,
                    "row_type": it["row_type"],
                    "item_id": it["item_id"],
                    "mode": it["mode"],
                    "query_text": q_text,
                    "dense_top32": dense_32,
                    "lexical_48": lex_48,
                    "merged_cands_48": merged_48,
                }
                if it["row_type"] == "calibration":
                    cand_row["gold_ror_ids"] = it["gold_ror_ids"]
                    cand_row["fold"] = it["fold"]
                cand_rows_out.append(cand_row)

                shard_id = idx % args.shards
                gold_set = set(it["gold_ror_ids"])
                sw = shard_writers[shard_id]
                for ror_id in teacher_cands:
                    rid = f"{it['row_type']}|{idx}|{it['item_id']}|{it['mode']}|{ror_id}"
                    req = {
                        "rid": rid,
                        "item_idx": idx,
                        "row_type": it["row_type"],
                        "item_id": it["item_id"],
                        "mode": it["mode"],
                        "ror_id": ror_id,
                        "body": build_startlux_request_body(q_text, cards[ror_id], question_text),
                    }
                    if it["row_type"] == "calibration":
                        req["y"] = 1.0 if ror_id in gold_set else 0.0
                        req["fold"] = it["fold"]
                    sw.write(json.dumps(req, ensure_ascii=False) + "\n")
                    shard_pair_counts[shard_id] += 1
                    part_a_counts["total_request_pairs"] += 1
                    part_a_counts[f"pairs_{it['row_type']}"] += 1
                part_a_counts[f"items_{it['row_type']}"] += 1
        finally:
            for sw in shard_writers:
                sw.close()

        query_cands_path = os.path.join(args.out_dir, "query_candidates.jsonl.gz")
        _write_jsonl(query_cands_path, cand_rows_out)

    sealed_unseen = load_sealed_unseen_rors(args.root_dir)
    sealed_and_neighbors = compute_sealed_and_neighbors(sealed_unseen, ror_by_id)
    ambiguous_homonym_norms = load_ambiguous_homonym_norms(args.root_dir)
    heldout_mode1_names = load_heldout_mode1_names(args.root_dir)

    by_norm_name: dict[str, set[str]] = collections.defaultdict(set)
    for rid, rrow in ror_by_id.items():
        by_norm_name[normalize_text(rrow.get("name") or "")].add(rid)

    hf_path = getattr(args, "nonlatin_jsonl", None)
    if hf_path is None and not getattr(args, "skip_hf_download", False):
        hf_path = _download_hf_synthetic_nonlatin()
    elif hf_path == "":
        hf_path = None

    nl_items, nl_ingest_counts = _ingest_nonlatin_sources(
        hf_synthetic_jsonl=hf_path,
        funder_nonlatin_jsonl=getattr(args, "funder_nonlatin", None),
        active_ids=active_ids,
        withdrawn=withdrawn,
        ror_by_id=ror_by_id,
        blocked_fundrefs=blocked,
        sealed_and_neighbors=sealed_and_neighbors,
        heldout_mode1_names=heldout_mode1_names,
        ambiguous_homonym_norms=ambiguous_homonym_norms,
        unit_sample_rate=args.unit_sample_rate,
        seed=args.seed,
    )
    nl_out_rows, mine_counts = _mine_synthetic_items(
        items=nl_items,
        cand_gen=cand_gen,
        ror_by_id=ror_by_id,
        by_norm_name=by_norm_name,
        init_retriever_dir=args.init_retriever_dir,
        init_vectors_path=args.init_vectors_path,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
        search_fn=search_fn,
    )

    nonlatin_out_path = os.path.join(args.out_dir, "nonlatin_synthetic_clean.jsonl.gz")
    _write_jsonl(nonlatin_out_path, nl_out_rows)

    outputs = {
        "query_candidates": query_cands_path,
        "nonlatin_synthetic_clean": nonlatin_out_path,
        "shard_dirs": shard_dirs,
    }

    extra_synth_paths = getattr(args, "extra_synthetic_jsonl", None)
    messy_ingest_counts: collections.Counter = collections.Counter()
    messy_mine_counts: collections.Counter = collections.Counter()
    messy_rows_written = 0
    if extra_synth_paths:
        messy_items, messy_ingest_counts = _ingest_extra_synthetic_sources(
            extra_paths=extra_synth_paths,
            active_ids=active_ids,
            withdrawn=withdrawn,
            ror_by_id=ror_by_id,
            blocked_fundrefs=blocked,
            sealed_and_neighbors=sealed_and_neighbors,
            heldout_mode1_names=heldout_mode1_names,
            ambiguous_homonym_norms=ambiguous_homonym_norms,
        )
        messy_out_rows, messy_mine_counts = _mine_synthetic_items(
            items=messy_items,
            cand_gen=cand_gen,
            ror_by_id=ror_by_id,
            by_norm_name=by_norm_name,
            init_retriever_dir=args.init_retriever_dir,
            init_vectors_path=args.init_vectors_path,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
            search_fn=search_fn,
        )
        messy_out_path = os.path.join(args.out_dir, "messy_synthetic_clean.jsonl.gz")
        _write_jsonl(messy_out_path, messy_out_rows)
        outputs["messy_synthetic_clean"] = messy_out_path
        messy_rows_written = len(messy_out_rows)

    manifest = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "shards": args.shards,
        "candidates_per_query": args.candidates_per_query,
        "dense_k": args.dense_k,
        "shard_pair_counts": shard_pair_counts,
        "part_a_counts": dict(sorted(part_a_counts.items())),
        "nonlatin_ingest_counts": dict(sorted(nl_ingest_counts.items())),
        "nonlatin_mine_counts": dict(sorted(mine_counts.items())),
        "nonlatin_rows_written": len(nl_out_rows),
        "messy_ingest_counts": dict(sorted(messy_ingest_counts.items())),
        "messy_mine_counts": dict(sorted(messy_mine_counts.items())),
        "messy_rows_written": messy_rows_written,
        "outputs": outputs,
    }
    _atomic_write_json(os.path.join(args.out_dir, "prep_manifest.json"), manifest)
    return manifest


# ---------------------------------------------------------------------------
# Subcommand 2: score_shard
# ---------------------------------------------------------------------------


def _complete_rows(path: str) -> int:
    """Truncate a partial trailing line without newline; return count of complete lines."""
    if not os.path.exists(path):
        return 0
    n = size = 0
    with open(path, "rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            n += 1
            size += len(line)
    os.truncate(path, size)
    return n


def _iter_scored(paths: list[str]):
    """Yield parsed score rows containing `'p'`, supporting plain and `.gz` JSONL files."""
    for path in paths:
        if not os.path.exists(path):
            continue
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "p" in r:
                    yield r


def _ask_systemone(
    conn: http.client.HTTPConnection,
    api_path: str,
    body: dict,
    retry_wait: float = RETRY_WAIT,
) -> dict:
    """Send one `/v1/systemone` request with up to 6 retries on transient failures."""
    last = None
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    for attempt in range(6):
        try:
            conn.request("POST", api_path, body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            status, data = resp.status, resp.read()
        except (OSError, http.client.HTTPException) as e:
            conn.close()
            last = f"{type(e).__name__}: {e}"
        else:
            if resp.will_close:
                conn.close()
            if status == 200:
                try:
                    d = json.loads(data)
                    p = float(d["answers"][QUESTION_KEY]["noul"])
                    tokens = int((d.get("usage") or {}).get("input_tokens") or 0)
                    return {"p": p, "tokens": tokens}
                except (ValueError, KeyError, TypeError):
                    last = f"no answer: {data[:300].decode(errors='replace')}"
            elif status in (429, 502, 503):
                last = f"HTTP {status}"
            else:
                return {"err": f"HTTP {status}: {data[:300].decode(errors='replace')}"}
        if attempt < 5 and retry_wait > 0:
            time.sleep(retry_wait * (1 + 2 * attempt))
    return {"err": last}


def run_score_shard(args: argparse.Namespace, retry_wait: float = RETRY_WAIT) -> dict:
    """Score one shard of StartLux requests concurrently with resumable `scores.jsonl`."""
    _ensure_parent_dir(args.out)
    _complete_rows(args.out)
    done = {r["rid"] for r in _iter_scored([args.out])}
    todo = [r for r in _iter_jsonl(args.requests) if r["rid"] not in done]

    lock = threading.Lock()
    stop = threading.Event()
    stats = collections.Counter()
    t0 = time.time()
    it = iter(todo)
    out = open(args.out, "a", encoding="utf-8")

    def progress() -> dict:
        dt = time.time() - t0
        n = stats["scored"]
        rate = n / dt if dt > 0 else 0.0
        left = len(todo) - n - stats["errors"]
        return {
            "scored": n,
            "errors": stats["errors"],
            "seconds": round(dt, 2),
            "pairs_per_s": round(rate, 1),
            "prompt_tokens_per_s": round(stats["tokens"] / dt) if dt > 0 else 0,
            "tokens_per_pair": round(stats["tokens"] / n, 1) if n else 0.0,
            "eta_min": round(left / rate / 60.0, 2) if rate > 0 else None,
        }

    def sync() -> None:
        with lock:
            out.flush()
            try:
                os.fsync(out.fileno())
            except OSError:
                pass

    def worker() -> None:
        conn = http.client.HTTPConnection(args.host, args.port, timeout=args.timeout)
        try:
            while True:
                with lock:
                    r = next(it, None)
                if r is None:
                    break
                res = _ask_systemone(conn, args.api_path, r["body"], retry_wait=retry_wait)
                row_out = {**{k: v for k, v in r.items() if k != "body"}, **res}
                line = json.dumps(row_out, ensure_ascii=False) + "\n"
                log_now = None
                with lock:
                    out.write(line)
                    if "p" in res:
                        stats["scored"] += 1
                        stats["tokens"] += res["tokens"]
                    else:
                        stats["errors"] += 1
                    total_done = stats["scored"] + stats["errors"]
                    if total_done % 2000 == 0:
                        log_now = progress()
                if log_now is not None:
                    print(json.dumps(log_now), flush=True)
        finally:
            conn.close()

    def reporter() -> None:
        while not stop.wait(60):
            sync()
            print(json.dumps(progress()), flush=True)

    n_threads = max(1, min(args.concurrency, max(1, len(todo))))
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_threads)]
    rep = threading.Thread(target=reporter, daemon=True)
    for t in threads:
        t.start()
    rep.start()
    for t in threads:
        t.join()
    stop.set()
    rep.join()
    sync()
    try:
        out.close()
    except OSError as e:
        print(f"warning: closing {args.out}: {e}", flush=True)

    want = {r["rid"] for r in _iter_jsonl(args.requests)}
    missing = len(want - {r["rid"] for r in _iter_scored([args.out])})
    summary = dict(
        progress(),
        already_scored_before_this_run=len(done),
        pairs=len(want),
        pairs_without_p=missing,
    )
    if args.summary:
        try:
            _atomic_write_json(args.summary, summary)
        except OSError as e:
            print(f"warning: writing {args.summary}: {e}", flush=True)
    if missing:
        raise SystemExit(f"{missing} of {len(want)} pairs have no p in {args.out}")
    return summary


# ---------------------------------------------------------------------------
# Subcommand 3: calibrate_and_assemble
# ---------------------------------------------------------------------------


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _logit(p: float) -> float:
    p = min(max(float(p), PLATT_EPS), 1.0 - PLATT_EPS)
    return math.log(p / (1.0 - p))


def _log_loss_logits(xs: list[float], ys: list[int | float], a: float, b: float) -> float:
    """Mean binary log-loss of `sigmoid(a * x + b)` computed stably via log1pexp."""
    total = 0.0
    for x, y in zip(xs, ys):
        z = a * x + b
        if z >= 0:
            softplus = z + math.log1p(math.exp(-z))
        else:
            softplus = math.log1p(math.exp(z))
        total += softplus - y * z
    return total / max(1, len(xs))


def _log_loss_probs(ps: list[float], ys: list[int | float]) -> float:
    total = 0.0
    for p, y in zip(ps, ys):
        pc = min(max(float(p), PLATT_EPS), 1.0 - PLATT_EPS)
        total += -(math.log(pc) if y >= 0.5 else math.log(1.0 - pc))
    return total / max(1, len(ps))


def fit_platt_damped(xs: list[float], ys: list[int | float], max_iters: int = 50, l2: float = 1e-6) -> tuple[float, float]:
    """Fit 2-parameter Platt scaling `sigmoid(a * x + b)` via damped Fisher scoring + Armijo line search."""
    if not xs:
        return 1.0, 0.0
    n = float(len(xs))
    a, b = 1.0, 0.0
    cur_loss = _log_loss_logits(xs, ys, a, b)

    for _ in range(max_iters):
        ga = gb = haa = hab = hbb = 0.0
        for x, y in zip(xs, ys):
            s = _sigmoid(a * x + b)
            w = s * (1.0 - s)
            diff = s - y
            ga += diff * x
            gb += diff
            haa += w * x * x
            hab += w * x
            hbb += w
        ga = ga / n + l2 * (a - 1.0)
        gb = gb / n + l2 * b
        haa = haa / n + l2
        hab = hab / n
        hbb = hbb / n + l2

        det = haa * hbb - hab * hab
        if det > 1e-12:
            da = -(hbb * ga - hab * gb) / det
            db = -(haa * gb - hab * ga) / det
        else:
            da, db = -ga, -gb

        slope = ga * da + gb * db
        if slope >= 0:
            da, db = -ga, -gb
            slope = -(ga * ga + gb * gb)
        if slope >= -1e-12:
            break

        step = 1.0
        accepted = False
        while step >= 1e-8:
            na = a + step * da
            nb = b + step * db
            n_loss = _log_loss_logits(xs, ys, na, nb)
            if n_loss <= cur_loss + 1e-4 * step * slope:
                a, b, cur_loss = na, nb, n_loss
                accepted = True
                break
            step *= 0.5

        if not accepted or max(abs(step * da), abs(step * db)) < 1e-9:
            break

    return float(a), float(b)


def _calibrate_p(p_raw: float, a: float, b: float) -> float:
    return round(_sigmoid(a * _logit(p_raw) + b), 4)


def _load_score_files(scores_path: str) -> list[str]:
    """Resolve teacher score file(s) from either a single `.jsonl`/`.jsonl.gz` file or a directory of shards."""
    if os.path.isfile(scores_path):
        return [scores_path]
    paths = sorted(glob.glob(os.path.join(scores_path, "shard-*-of-*", "scores.jsonl")))
    if not paths:
        for fn in ("raw_scores.jsonl.gz", "raw_scores.jsonl", "scores.jsonl.gz", "scores.jsonl"):
            direct = os.path.join(scores_path, fn)
            if os.path.exists(direct):
                paths = [direct]
                break
    if not paths:
        raise FileNotFoundError(f"No teacher scores file or shard-*-of-*/scores.jsonl found under {scores_path}")
    return paths


def _load_cleaned_train_positive_rors(
    root_dir: str,
    active_ids: set[str],
    withdrawn: dict[str, str | None],
    cleaned_manifest_path: str | None = None,
) -> set[str]:
    """Load positive RORs from non-quarantined rows of `train_focal_assertions.jsonl.gz`."""
    splits_dir = os.path.join(root_dir, "data", "splits")
    manifest_path = cleaned_manifest_path or os.path.join(splits_dir, "cleaned_train_focal_manifest.json")
    quarantined: set[tuple[str, int]] = set()
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            quarantined = parse_quarantined_keys(json.load(f))

    train_focals_path = os.path.join(splits_dir, "train_focal_assertions.jsonl.gz")
    pos: set[str] = set()
    if os.path.exists(train_focals_path):
        for entry in _iter_jsonl(train_focals_path):
            key = (str(entry["record_id"]), int(entry["assertion_idx"]))
            if key in quarantined:
                continue
            for field in ("named_ror_ids", "ror_ids_target_only"):
                pos.update(_resolve_dedup_rors(entry.get(field) or (), active_ids, withdrawn))
    return pos


def _direct_rel_ids(ror_id: str, ror_by_id: dict[str, dict]) -> set[str]:
    row = ror_by_id.get(ror_id) or {}
    rels = row.get("relations") or {}
    out: set[str] = set()
    for kind in RELATION_KINDS:
        for item in rels.get(kind) or ():
            nid = item.get("id")
            if nid:
                out.add(nid)
    return out


def run_calibrate_and_assemble(args: argparse.Namespace, dense_search_fn=None) -> dict:
    """Calibrate StartLux probabilities, enforce teacher_exclusion & Rule 2/4 guards, and build Stage 1 + Stage 2a sets."""
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    counts: collections.Counter = collections.Counter()

    ror_by_id, active_ids, withdrawn = load_ror_records_and_withdrawn(args.root_dir)
    sealed_unseen = load_sealed_unseen_rors(args.root_dir)

    scores_path = getattr(args, "scores_path", None) or getattr(args, "scores_dir", None)
    score_paths = _load_score_files(scores_path)
    calib_pairs: dict[str, tuple[float, int, int]] = {}
    unlabeled_raw: dict[tuple[str, str, str], dict[str, float]] = collections.defaultdict(dict)

    for row in _iter_scored(score_paths):
        rtype = row.get("row_type")
        if rtype == "calibration" and "y" in row:
            fold_val = 0 if row.get("fold") is None else int(row["fold"])
            calib_pairs[row["rid"]] = (_logit(row["p"]), int(float(row["y"]) >= 0.5), fold_val)
        elif rtype == "unlabeled":
            key = (str(row.get("item_idx", "")), str(row["item_id"]), str(row["mode"]))
            unlabeled_raw[key][row["ror_id"]] = float(row["p"])

    if not calib_pairs:
        raise ValueError(f"No scored calibration pairs found in {scores_path}")

    calib_rows = [calib_pairs[k] for k in sorted(calib_pairs)]
    avail_folds = sorted({f for _, _, f in calib_rows})
    if len(avail_folds) >= 2:
        default_fit = {0, 1, 2}
        if any(f in default_fit for f in avail_folds) and any(f not in default_fit for f in avail_folds):
            fit_folds = default_fit
        else:
            split_at = max(1, (len(avail_folds) * 3) // 5)
            fit_folds = set(avail_folds[:split_at])
        fit_xy = [(x, y) for x, y, f in calib_rows if f in fit_folds]
        test_xy = [(x, y) for x, y, f in calib_rows if f not in fit_folds]
        ca, cb = fit_platt_damped([x for x, _ in fit_xy], [y for _, y in fit_xy])
        tx = [x for x, _ in test_xy]
        ty = [y for _, y in test_xy]
        cv_check = {
            "fit_folds": sorted(fit_folds),
            "a": round(ca, 6),
            "b": round(cb, 6),
            "pairs_fit": len(fit_xy),
            "pairs_test": len(test_xy),
            "log_loss_raw": round(_log_loss_probs([_sigmoid(x) for x in tx], ty), 6),
            "log_loss_calibrated": round(_log_loss_logits(tx, ty, ca, cb), 6),
        }
    else:
        cv_check = None

    fa, fb = fit_platt_damped([x for x, _, _ in calib_rows], [y for _, y, _ in calib_rows])
    calib_payload = {
        "a": round(fa, 6),
        "b": round(fb, 6),
        "pairs": len(calib_rows),
        "positives": sum(y for _, y, _ in calib_rows),
        "check": cv_check,
    }
    cal_path = os.path.join(args.out_dir, "teacher_calibration.json")
    _atomic_write_json(cal_path, calib_payload)

    prep_dir = getattr(args, "prep_dir", None)
    if not prep_dir:
        candidate_dir = os.path.dirname(os.path.abspath(scores_path)) if os.path.isfile(scores_path) else scores_path
        if os.path.exists(os.path.join(candidate_dir, "query_candidates.jsonl.gz")):
            prep_dir = candidate_dir
        else:
            prep_dir = os.path.join(args.root_dir, "data", "teacher")

    query_cands_path = os.path.join(prep_dir, "query_candidates.jsonl.gz")
    nonlatin_clean_path = os.path.join(prep_dir, "nonlatin_synthetic_clean.jsonl.gz")
    messy_clean_path = os.path.join(prep_dir, "messy_synthetic_clean.jsonl.gz")

    unlabeled_items: list[dict] = []
    for crow in _iter_jsonl(query_cands_path):
        if crow.get("row_type") != "unlabeled":
            continue
        key = (str(crow.get("item_idx", "")), str(crow["item_id"]), str(crow["mode"]))
        raw_map = unlabeled_raw.get(key)
        if raw_map is None:
            for k2, v2 in unlabeled_raw.items():
                if k2[1] == key[1] and k2[2] == key[2]:
                    raw_map = v2
                    break
        if not raw_map:
            counts["unlabeled_missing_scores"] += 1
            continue
        p_cal = {
            rid: _calibrate_p(praw, fa, fb)
            for rid, praw in raw_map.items()
            if rid in ror_by_id
        }
        if sealed_unseen and any(p >= 0.5 and rid in sealed_unseen for rid, p in p_cal.items()):
            counts["unlabeled_excluded_sealed_unseen"] += 1
            continue
        if is_rule2_or_rule4_teacher_hazard(crow["query_text"], p_cal, ror_by_id):
            counts["teacher_rule2_rule4_filtered"] += 1
            continue
        counts["unlabeled_kept"] += 1
        unlabeled_items.append({"crow": crow, "p_cal": p_cal})

    nonlatin_rows = list(_iter_jsonl(nonlatin_clean_path)) if os.path.exists(nonlatin_clean_path) else []
    messy_rows: list[dict] = list(_iter_jsonl(messy_clean_path)) if os.path.exists(messy_clean_path) else []
    extra_synth_paths = getattr(args, "extra_synthetic_jsonl", None)
    if extra_synth_paths:
        blocked = load_all_blocked_fundref_ids(args.root_dir)
        sealed_and_neighbors = compute_sealed_and_neighbors(sealed_unseen, ror_by_id)
        ambiguous_norms_prep = load_ambiguous_homonym_norms(args.root_dir)
        heldout_names_prep = load_heldout_mode1_names(args.root_dir)
        extra_items, extra_ingest_counts = _ingest_extra_synthetic_sources(
            extra_paths=extra_synth_paths,
            active_ids=active_ids,
            withdrawn=withdrawn,
            ror_by_id=ror_by_id,
            blocked_fundrefs=blocked,
            sealed_and_neighbors=sealed_and_neighbors,
            heldout_mode1_names=heldout_names_prep,
            ambiguous_homonym_norms=ambiguous_norms_prep,
        )
        for k_c, v_c in extra_ingest_counts.items():
            counts[f"extra_synth_{k_c}"] += v_c
        seen_messy = {(str(r.get("item_id", "")), str(r.get("mode", "")), str(r.get("query_text", ""))) for r in messy_rows}
        cand_gen = None
        for it in extra_items:
            sig = (str(it["item_id"]), str(it["mode"]), str(it["query_text"]))
            if sig in seen_messy:
                continue
            seen_messy.add(sig)
            if "lexical_48" not in it and "merged_cands_48" not in it and "cands" not in it and "c" not in it:
                if cand_gen is None:
                    cand_gen = ModeIsolatedCandidateGenerator(args.root_dir, blocked_fundrefs=blocked)
                it["lexical_48"] = cand_gen.generate_lexical_and_heuristic_candidates(
                    it["record"], it["focal_idx"], it["mode"], cap=48
                )
            messy_rows.append(it)

    refreshed_dense: dict[str, list[str]] = {}
    trained_ret_dir = getattr(args, "trained_retriever_dir", None)
    trained_vec_path = getattr(args, "trained_vectors_path", None)
    if trained_ret_dir and trained_vec_path:
        search_fn = dense_search_fn or _dense_search_with_scores
        all_q = list(
            dict.fromkeys(
                [u["crow"]["query_text"] for u in unlabeled_items]
                + [r["query_text"] for r in nonlatin_rows]
                + [r["query_text"] for r in messy_rows]
            )
        )
        hits, _ = search_fn(
            all_q,
            trained_ret_dir,
            trained_vec_path,
            top_k=32,
            batch_size=args.batch_size,
            device=args.device,
            gold_by_query=None,
        )
        refreshed_dense = {q: [rid for rid in ids if rid in ror_by_id] for q, (ids, _) in hits.items()}

    # ------------------------------------------------------------------
    # Build retriever_extra_rows.jsonl.gz
    # ------------------------------------------------------------------
    comp_of = _build_lineage_components(ror_by_id)
    ambiguous_homonym_norms = load_ambiguous_homonym_norms(args.root_dir)
    verified_mode1_pos = load_verified_mode1_positive_norms(args.root_dir)
    effective_homonym_norms = ambiguous_homonym_norms - verified_mode1_pos

    startlux_ret_specs: list[tuple[dict, list[str], list[str]]] = []
    for u in unlabeled_items:
        crow = u["crow"]
        p_cal = u["p_cal"]
        if is_bare_mode1_homonym_collision(
            crow["mode"], crow["query_text"], p_cal, comp_of, effective_homonym_norms
        )[0]:
            counts["unlabeled_mode1_homonym_skipped_retriever"] += 1
            continue
        pos_all = [rid for rid, p in p_cal.items() if p >= 0.5]
        if not pos_all:
            counts["unlabeled_nil_items"] += 1
            continue
        counts["unlabeled_pos_items"] += 1
        pos_set = set(pos_all)
        negs = [rid for rid, p in p_cal.items() if p < 0.1 and rid not in pos_set]
        if len(negs) < 10:
            seen_n = set(negs)
            for rid in crow.get("lexical_48") or crow.get("merged_cands_48") or ():
                if len(negs) >= 10:
                    break
                if rid in ror_by_id and rid not in pos_set and rid not in seen_n and p_cal.get(rid, 0.0) < 0.1:
                    seen_n.add(rid)
                    negs.append(rid)
        startlux_ret_specs.append((crow, pos_all, negs))

    ret_rows: list[dict] = []
    if startlux_ret_specs and args.unlabeled_retriever_weight > 0:
        item_w = args.unlabeled_retriever_weight / len(startlux_ret_specs)
        for crow, pos_all, negs in startlux_ret_specs:
            per_row_w = item_w / len(pos_all)
            for pos_ror in pos_all:
                ret_rows.append(
                    {
                        "record_id": str(crow["item_id"]),
                        "assertion_idx": 0,
                        "mode": crow["mode"],
                        "split_origin": "startlux_unlabeled",
                        "query": crow["query_text"],
                        "pos": pos_ror,
                        "pos_all": pos_all,
                        "negs": negs,
                        "weight": per_row_w,
                    }
                )
                counts["retriever_rows_startlux"] += 1

    def _append_synth_retriever_rows(source_rows, total_weight, default_mult_fn, count_key):
        raw_specs: list[tuple[dict, str, list[str], list[str], float]] = []
        for sr in source_rows:
            pos_all = [r for r in (sr.get("ror_ids") or ()) if r in ror_by_id]
            if not pos_all:
                continue
            pos_set = set(pos_all)
            hard_negs = [r for r in (sr.get("hard_neg_rors") or ()) if r in ror_by_id and r not in pos_set]
            negs = list(
                dict.fromkeys(
                    hard_negs
                    + [r for r in (sr.get("negs") or ()) if r in ror_by_id and r not in pos_set]
                )
            )
            if len(negs) < 10:
                for r in (sr.get("lexical_48") or sr.get("merged_cands_48") or sr.get("cands") or sr.get("c") or ()):
                    if len(negs) >= 10:
                        break
                    if r in ror_by_id and r not in pos_set and r not in negs:
                        negs.append(r)
            mult = float(sr.get("weight_multiplier", default_mult_fn(sr)))
            for pos_ror in pos_all:
                raw_specs.append((sr, pos_ror, pos_all, negs, mult))
        if raw_specs and total_weight > 0:
            total_mult = sum(item[4] for item in raw_specs)
            for sr, pos_ror, pos_all, negs, mult in raw_specs:
                w = total_weight * (mult / total_mult)
                ret_rows.append(
                    {
                        "record_id": str(sr["item_id"]),
                        "assertion_idx": 0,
                        "mode": sr["mode"],
                        "split_origin": sr["source"],
                        "query": sr["query_text"],
                        "pos": pos_ror,
                        "pos_all": pos_all,
                        "negs": negs,
                        "weight": w,
                    }
                )
                counts[count_key] += 1

    _append_synth_retriever_rows(
        nonlatin_rows,
        args.nonlatin_retriever_weight,
        lambda nl: 2.0 if nl.get("source") in ("funder_nonlatin", "codex_nonlatin") else 1.0,
        "retriever_rows_nonlatin",
    )
    messy_ret_weight = float(getattr(args, "messy_synth_retriever_weight", 0.15))
    _append_synth_retriever_rows(
        messy_rows,
        messy_ret_weight,
        lambda _mr: 1.0,
        "retriever_rows_messy_synth",
    )

    ret_out_path = os.path.join(args.out_dir, "retriever_extra_rows.jsonl.gz")
    _write_jsonl(ret_out_path, ret_rows)

    if getattr(args, "retriever_only", False):
        summary = {
            "elapsed_seconds": round(time.time() - t0, 2),
            "retriever_only": True,
            "calibration": calib_payload,
            "counts": dict(sorted(counts.items())),
            "outputs": {
                "teacher_calibration": cal_path,
                "retriever_extra_rows": ret_out_path,
            },
        }
        _atomic_write_json(os.path.join(args.out_dir, "assemble_summary.json"), summary)
        return summary

    # ------------------------------------------------------------------
    # Build stage2a_pretrain.jsonl.gz
    # ------------------------------------------------------------------
    def _assemble_pool(
        item_id: str,
        mode: str,
        q_text: str,
        dense_32: list[str],
        lex_48: list[str],
        force_pos: list[str],
        cap: int = 48,
    ) -> list[str]:
        pool = [r for r in dict.fromkeys(list(dense_32[:32]) + list(lex_48)) if r in ror_by_id][:cap]
        pos_set = set(force_pos)
        rng = random.Random(
            int(hashlib.sha256(f"{args.seed}:ins:{item_id}:{mode}".encode()).hexdigest()[:16], 16)
        )
        for g in force_pos:
            if g not in pool:
                if len(pool) < cap:
                    pool.append(g)
                else:
                    non_gold = [i for i, x in enumerate(pool) if x not in pos_set]
                    if non_gold:
                        pool[rng.choice(non_gold)] = g
                    else:
                        pool.append(g)
        return deterministic_shuffle_candidates(pool, q_text, seed=args.seed)

    stage2a_teacher_rows: list[dict] = []
    for u in unlabeled_items:
        crow = u["crow"]
        p_cal = u["p_cal"]
        q_text = crow["query_text"]
        d32 = refreshed_dense.get(q_text, crow.get("dense_top32") or ())
        lex48 = crow.get("lexical_48") or ()
        is_hom, hom_reason = is_bare_mode1_homonym_collision(
            crow["mode"], q_text, p_cal, comp_of, effective_homonym_norms
        )
        if is_hom:
            force_cands = [r for r, p in sorted(p_cal.items(), key=lambda kv: -kv[1]) if p >= 0.35]
            cands = _assemble_pool(str(crow["item_id"]), crow["mode"], q_text, d32, lex48, force_cands, cap=48)
            if not cands:
                continue
            targets = [0.0 for _ in cands]
            unscored_mask = None
            counts["stage2a_mode1_homonym_zeroed"] += 1
            counts[f"stage2a_mode1_homonym_{hom_reason}"] += 1
        else:
            pos_cands = [r for r, p in p_cal.items() if p >= 0.5]
            cands = _assemble_pool(str(crow["item_id"]), crow["mode"], q_text, d32, lex48, pos_cands, cap=48)
            if not cands:
                continue
            targets = [round(float(p_cal.get(c, 0.0)), 4) for c in cands]
            unscored_mask = None
            if pos_cands:
                scored_cands = set(p_cal.keys())
                pos_rel_neighbors: set[str] = set()
                for pr in pos_cands:
                    pos_rel_neighbors.update(_direct_rel_ids(pr, ror_by_id))
                target_text = extract_target_text(q_text)
                m_vec = []
                for c in cands:
                    if c not in scored_cands and (
                        c in pos_rel_neighbors
                        or any(pr in _direct_rel_ids(c, ror_by_id) for pr in pos_cands)
                        or is_ror_grounded_in_target({"funder_name": target_text}, ror_by_id[c])
                    ):
                        m_vec.append(0)
                    else:
                        m_vec.append(1)
                if not all(m_vec):
                    unscored_mask = m_vec
                    counts["stage2a_unscored_masked_candidates"] += m_vec.count(0)
        row_out = {
            "record_id": str(crow["item_id"]),
            "assertion_idx": 0,
            "mode": crow["mode"],
            "src": "startlux_unlabeled",
            "s": q_text,
            "c": cands,
            "y": targets,
        }
        if unscored_mask is not None:
            row_out["m"] = unscored_mask
        stage2a_teacher_rows.append(row_out)

    def _build_synth_stage2a_rows(source_rows, default_mult_fn):
        built: list[tuple[dict, float]] = []
        for sr in source_rows:
            q_text = sr["query_text"]
            d32 = refreshed_dense.get(q_text, sr.get("dense_top32") or ())
            lex48 = sr.get("lexical_48") or sr.get("merged_cands_48") or sr.get("cands") or sr.get("c") or ()
            gold = [r for r in (sr.get("ror_ids") or ()) if r in ror_by_id]
            gold_set = set(gold)
            hard_negs = [h for h in (sr.get("hard_neg_rors") or ()) if h in ror_by_id and h not in gold_set]
            force_cands = list(dict.fromkeys(gold + hard_negs[:12]))
            cands = _assemble_pool(str(sr["item_id"]), sr["mode"], q_text, d32, lex48, force_cands, cap=48)
            if not cands:
                continue
            targets = [1.0 if c in gold_set else 0.0 for c in cands]
            mult = float(sr.get("weight_multiplier", default_mult_fn(sr)))
            row_dict = {
                "record_id": str(sr["item_id"]),
                "assertion_idx": 0,
                "mode": sr["mode"],
                "src": sr["source"],
                "s": q_text,
                "c": cands,
                "y": targets,
            }
            orig_c = sr.get("c") or sr.get("cands") or sr.get("merged_cands_48")
            orig_m = sr.get("m") if "m" in sr else (sr.get("mask") if "mask" in sr else sr.get("loss_mask"))
            if orig_c and orig_m and len(orig_c) == len(orig_m):
                m_by_cid = dict(zip(orig_c, orig_m))
                remapped = [1 if bool(m_by_cid.get(c, 1)) else 0 for c in cands]
                if not all(remapped):
                    row_dict["m"] = remapped
            built.append((row_dict, mult))
        return built

    stage2a_nl_rows = _build_synth_stage2a_rows(
        nonlatin_rows, lambda nl: 2.0 if nl.get("source") in ("funder_nonlatin", "codex_nonlatin") else 1.0
    )
    stage2a_messy_rows = _build_synth_stage2a_rows(messy_rows, lambda _mr: 1.0)

    stage2a_rows: list[dict] = []
    if stage2a_teacher_rows:
        tw = args.stage2a_teacher_weight / len(stage2a_teacher_rows)
        for r in stage2a_teacher_rows:
            r["w"] = tw
            stage2a_rows.append(r)
        counts["stage2a_teacher_rows"] = len(stage2a_teacher_rows)

    if stage2a_nl_rows:
        nl_mult_sum = sum(m for _, m in stage2a_nl_rows)
        for r, m in stage2a_nl_rows:
            r["w"] = args.stage2a_nonlatin_weight * (m / nl_mult_sum)
            stage2a_rows.append(r)
        counts["stage2a_nonlatin_rows"] = len(stage2a_nl_rows)

    messy_s2a_weight = float(getattr(args, "stage2a_messy_synth_weight", 0.25))
    if stage2a_messy_rows and messy_s2a_weight > 0:
        messy_mult_sum = sum(m for _, m in stage2a_messy_rows)
        for r, m in stage2a_messy_rows:
            r["w"] = messy_s2a_weight * (m / messy_mult_sum)
            stage2a_rows.append(r)
        counts["stage2a_messy_synth_rows"] = len(stage2a_messy_rows)

    if getattr(args, "mask_mentions", True) and stage2a_rows:
        pos_universe = _load_cleaned_train_positive_rors(
            args.root_dir,
            active_ids,
            withdrawn,
            cleaned_manifest_path=getattr(args, "cleaned_manifest", None),
        )
        for r in stage2a_rows:
            for c, t in zip(r["c"], r["y"]):
                if t >= 0.5:
                    pos_universe.add(c)
        mentions_fn = build_mention_tester(ror_by_id)
        for r in stage2a_rows:
            existing_m = r.get("m") or [1] * len(r["c"])
            gold = {c for c, t in zip(r["c"], r["y"]) if t >= 0.5}
            if gold:
                target_text = extract_target_text(r["s"])
                loss_mask = [
                    0 if (em == 0 or (t < 0.5 and x not in pos_universe and mentions_fn(target_text, x, gold))) else 1
                    for x, t, em in zip(r["c"], r["y"], existing_m)
                ]
            else:
                loss_mask = list(existing_m)
            r["m"] = loss_mask
            n_masked = loss_mask.count(0)
            if n_masked:
                counts["stage2a_masked_rows"] += 1
                counts["stage2a_masked_candidates"] += n_masked

    stage2a_out_path = os.path.join(args.out_dir, "stage2a_pretrain.jsonl.gz")
    _write_jsonl(stage2a_out_path, stage2a_rows)

    summary = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "calibration": calib_payload,
        "counts": dict(sorted(counts.items())),
        "outputs": {
            "teacher_calibration": cal_path,
            "retriever_extra_rows": ret_out_path,
            "stage2a_pretrain": stage2a_out_path,
        },
    }
    _atomic_write_json(os.path.join(args.out_dir, "assemble_summary.json"), summary)
    return summary


# ---------------------------------------------------------------------------
# CLI Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    root_default = default_root_dir()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Prepare StartLux request shards and clean mined non-Latin data.")
    p_prep.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    p_prep.add_argument("--distill-pool", default=None)
    p_prep.add_argument("--nonlatin-only", action="store_true")
    p_prep.add_argument("--init-retriever-dir", default="adambuttrick/funder-set-point-retriever-e5-base")
    p_prep.add_argument("--init-vectors-path", default=None)
    p_prep.add_argument("--nonlatin-jsonl", "--hf-synthetic-jsonl", dest="nonlatin_jsonl", default=None)
    p_prep.add_argument("--skip-hf-download", action="store_true")
    p_prep.add_argument("--funder-nonlatin", "--codex-nonlatin-jsonl", dest="funder_nonlatin", default=None)
    p_prep.add_argument("--extra-synthetic-jsonl", action="extend", nargs="+", default=None)
    p_prep.add_argument("--out-dir", required=True)
    p_prep.add_argument("--shards", type=int, default=8)
    p_prep.add_argument("--candidates-per-query", type=int, default=12)
    p_prep.add_argument("--dense-k", type=int, default=8)
    p_prep.add_argument("--question-path", default=DEFAULT_QUESTION_PATH)
    p_prep.add_argument("--batch-size", type=int, default=512)
    p_prep.add_argument("--workers", type=int, default=4)
    p_prep.add_argument("--unit-sample-rate", type=float, default=0.25)
    p_prep.add_argument("--seed", type=int, default=1363)
    p_prep.add_argument("--device", default=None)

    p_score = sub.add_parser("score_shard", help="Score one StartLux request shard over /v1/systemone.")
    p_score.add_argument("--requests", required=True)
    p_score.add_argument("--out", required=True)
    p_score.add_argument("--summary", default=None)
    p_score.add_argument("--host", default="127.0.0.1")
    p_score.add_argument("--port", type=int, default=8090)
    p_score.add_argument("--api-path", default="/v1/systemone")
    p_score.add_argument("--concurrency", type=int, default=256)
    p_score.add_argument("--timeout", type=int, default=600)

    p_cal = sub.add_parser("calibrate_and_assemble", help="Platt-calibrate teacher scores and assemble datasets.")
    p_cal.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    p_cal.add_argument("--prep-dir", default=None)
    p_cal.add_argument("--scores-path", "--scores-dir", dest="scores_path", required=True)
    p_cal.add_argument("--out-dir", required=True)
    p_cal.add_argument("--cleaned-manifest", default=None)
    p_cal.add_argument("--extra-synthetic-jsonl", action="extend", nargs="+", default=None)
    p_cal.add_argument("--unlabeled-retriever-weight", type=float, default=0.25)
    p_cal.add_argument("--nonlatin-retriever-weight", type=float, default=0.20)
    p_cal.add_argument("--messy-synth-retriever-weight", type=float, default=0.15)
    p_cal.add_argument("--stage2a-teacher-weight", type=float, default=0.60)
    p_cal.add_argument("--stage2a-nonlatin-weight", type=float, default=0.40)
    p_cal.add_argument("--stage2a-messy-synth-weight", type=float, default=0.25)
    p_cal.add_argument("--trained-retriever-dir", default=None)
    p_cal.add_argument("--trained-vectors-path", default=None)
    p_cal.add_argument("--batch-size", type=int, default=512)
    p_cal.add_argument("--seed", type=int, default=1363)
    p_cal.add_argument("--device", default=None)
    p_cal.add_argument("--retriever-only", action="store_true")
    p_cal.add_argument("--mask-mentions", action=argparse.BooleanOptionalAction, default=True)

    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "prepare":
        run_prepare(args)
    elif args.command == "score_shard":
        run_score_shard(args)
    elif args.command == "calibrate_and_assemble":
        run_calibrate_and_assemble(args)


if __name__ == "__main__":
    main()
