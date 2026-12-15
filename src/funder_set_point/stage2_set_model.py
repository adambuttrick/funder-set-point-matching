"""Stage 2 packed set cross-encoder (`jhu-clsp/mmBERT-base`), 5-fold OOF audit, and Platt scaling.

Subcommands:
  pretrain_stage2a    Warmup pretraining on continuous teacher probabilities and non-Latin / synthetic rows.
  train_fold          Train one work-cluster CV fold with mention masking, augmentations, and card-ID dropout,
                      and write raw OOF logits.
  audit_and_calibrate Run Confident Learning disagreement audit on 5-fold OOF logits, quarantine confirmed
                      matched_supplement noise, and fit sample-weighted Platt scaling (`a`, `b`) at `p >= 0.5`.
  train_final         Train final Stage 2 model on 100% of cleaned `train` and save weights + frozen Platt config.
"""
import argparse
import gzip
import hashlib
import inspect
import itertools
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np

from funder_set_point.annotate import (
    is_ror_grounded_in_target,
    load_blocked_fundref_ids,
    load_verified_multilingual_aliases,
)
from funder_set_point.records import (
    default_root_dir,
    normalize_fundref,
    parse_quarantined_keys,
    resolve_lookup_path,
)
from funder_set_point.serialize import MODES, serialize_query
from funder_set_point.hub_set_model import (
    Packer as BasePacker,
    SetMatcher,
    SetModel,
    calibrate_prob,
    cuda_amp_dtype,
    flash_attn_available,
    is_bare_mode1_query,
    load_encoder,
    packed_scores as score_packed,
    ranges as _ranges,
    resolve_query_calibration,
    scores as score_padded,
    token_batches as _token_batches,
)
from funder_set_point.splits import (
    assign_blend_weights,
    cluster_records_by_work_identity,
    extract_work_keys,
    supported_modes_for_assertion,
)

DEFAULT_ROOT_DIR = default_root_dir()
DEFAULT_BASE_MODEL = "jhu-clsp/mmBERT-base"
DEFAULT_BASE_REVISION = "c5955035435e2bf121cde7f3c8863ef52ff35d82"
RELATION_KINDS = ("parent", "child", "related", "predecessor", "successor")

_SPACE_FREE_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
    r"\u0e00-\u0e7f\u0e80-\u0eff\u1780-\u17ff\u1000-\u109f]"
)
_TARGET_SECTION_RE = re.compile(r"\[TARGET\]\s*(.*?)(?=\s+\[(?:SIBLINGS|WORK|STATEMENT)\]|$)", re.S)


def _try_import_data_loader():
    try:
        from funder_set_point import data_loader
        return data_loader
    except ImportError:
        return None


def short_ror_id(ror_id):
    dl = _try_import_data_loader()
    if dl is not None and hasattr(dl, "short_ror_id"):
        return dl.short_ror_id(ror_id)
    if not ror_id:
        return ""
    return str(ror_id).strip().rstrip("/").rsplit("/", 1)[-1].lower()


def load_all_blocked_fundrefs(root_dir):
    dl = _try_import_data_loader()
    if dl is not None and hasattr(dl, "load_all_blocked_fundref_ids"):
        fn = dl.load_all_blocked_fundref_ids
        sig = inspect.signature(fn)
        if len(sig.parameters) == 0:
            return frozenset(fn())
        return frozenset(fn(root_dir))
    china_rev = resolve_lookup_path(
        root_dir,
        "china_provincial_nsf_ror_review.json",
        legacy_subdir="non_western_funders",
    )
    fr_map = os.path.join(root_dir, "data", "ror_records", "fundref_to_ror.json")
    return load_blocked_fundref_ids(china_rev, fr_map)


def format_compact_card(ror_row, blocked_fundrefs=frozenset(), relation_cap=5):
    dl = _try_import_data_loader()
    if dl is not None and hasattr(dl, "format_compact_ror_card"):
        fn = dl.format_compact_ror_card
        sig = inspect.signature(fn)
        kwargs = {}
        if "blocked_fundrefs" in sig.parameters:
            kwargs["blocked_fundrefs"] = blocked_fundrefs
        elif "blocked_fundref_ids" in sig.parameters:
            kwargs["blocked_fundref_ids"] = blocked_fundrefs
        return fn(ror_row, **kwargs)

    sid = short_ror_id(ror_row["ror_id"])
    acrs = "; ".join(ror_row.get("acronyms") or [])
    other = [
        f"{x['v']} ({x['lang']})" if x.get("lang") else x["v"]
        for x in (ror_row.get("labels") or [])
    ] + list(ror_row.get("aliases") or [])
    places = "; ".join(
        ", ".join(v for v in (p.get("city"), p.get("region"), p.get("country"), p.get("cc")) if v)
        for p in (ror_row.get("places") or [])
    )
    types = ", ".join(ror_row.get("types") or [])
    status = ror_row.get("status") or "active"
    clean_frs = [f for f in (ror_row.get("fundref_ids") or []) if f not in blocked_fundrefs][:3]
    segs = [f"[{sid}] {ror_row['name']}"]
    if acrs:
        segs.append(f"acr: {acrs}")
    if other:
        segs.append(f"alt: {'; '.join(other[:5])}")
    if places:
        segs.append(f"loc: {places}")
    if types:
        segs.append(f"type: {types}")
    if status != "active":
        segs.append(f"status: {status}")
    if clean_frs:
        segs.append(f"fundref: {'; '.join(clean_frs)}")
    rels = ror_row.get("relations") or {}
    for kind in ("parent", "child", "related", "predecessor", "successor"):
        items = rels.get(kind) or []
        if items:
            shown = "; ".join(f"{x['name']} ({short_ror_id(x['id'])})" for x in items[:relation_cap])
            more = f" (+{len(items) - relation_cap})" if len(items) > relation_cap else ""
            segs.append(f"{kind}: {shown}{more}")
    return " | ".join(segs)


def strip_card_identifiers(card_text):
    """Strip leading `[short_ror_id]` prefix and `fundref:` segment for card-ID dropout regularization."""
    s = re.sub(r"^\[[^\]]+\]\s*", "", card_text)
    s = re.sub(r"\s*\|\s*fundref:\s*[^|]*", "", s)
    return s.strip() or card_text


def build_card_texts(ror_by_id, blocked_fundrefs):
    return {
        rid: format_compact_card(row, blocked_fundrefs=blocked_fundrefs)
        for rid, row in ror_by_id.items()
    }


def load_ror_registry(root_dir):
    ror_dir = os.path.join(root_dir, "data", "ror_records")
    ror_by_id = {}
    with gzip.open(os.path.join(ror_dir, "records.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ror_by_id[r["ror_id"]] = r
    with open(os.path.join(ror_dir, "withdrawn.json"), encoding="utf-8") as f:
        withdrawn_map = json.load(f)
    return ror_by_id, withdrawn_map


def read_jsonl_auto(path, limit=0):
    opener = gzip.open if path.endswith(".gz") else open
    out = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            out.append(json.loads(s))
            if limit and len(out) >= limit:
                break
    return out


def resolve_candidates_file(candidates_dir, names):
    """Return the first existing candidate file in `candidates_dir` matching `names`."""
    for nm in names:
        p = os.path.join(candidates_dir, nm)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"None of {names} found in {candidates_dir}")


def read_candidates_auto(path, limit=0, columns=None):
    """Read Stage-1 candidate rows from `.parquet` or `.jsonl` / `.jsonl.gz`."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        read_cols = None
        if columns is not None:
            schema_names = set(pq.read_schema(path).names)
            read_cols = [c for c in columns if c in schema_names]
        table = pq.read_table(path, columns=read_cols)
        if limit and limit > 0:
            table = table.slice(0, limit)
        return table.to_pylist()
    return read_jsonl_auto(path, limit=limit)


def write_jsonl_gz(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as gz:
        for r in rows:
            gz.write(json.dumps(r, ensure_ascii=False) + "\n")


def _atomic_write_json(path, payload):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=parent, suffix=".tmp", delete=False
        ) as f:
            tmp_path = f.name
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _atomic_write_parquet(path, table, compression="snappy"):
    import pyarrow.parquet as pq

    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=parent, suffix=".tmp", delete=False) as f:
            tmp_path = f.name
            pq.write_table(table, f, compression=compression)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


# ---------------------------------------------------------------------------
# Mention test ported from ror-set-point-matching
# ---------------------------------------------------------------------------

def _normalize_name(s):
    folded = unicodedata.normalize("NFKC", str(s)).casefold()
    kept = "".join(c if unicodedata.category(c)[0] in ("L", "N", "M") else " " for c in folded)
    return " ".join(kept.split())


def _has_space_free_script(s):
    return bool(_SPACE_FREE_RE.search(s))


def _name_length(n):
    return len(n.replace(" ", ""))


def _name_spans(norm_s, name):
    if not name:
        return []
    need_left = not _has_space_free_script(name[0])
    need_right = not _has_space_free_script(name[-1])
    spans, at, n = [], 0, len(norm_s)
    while True:
        i = norm_s.find(name, at)
        if i < 0:
            return spans
        j = i + len(name)
        if (not need_left or i == 0 or norm_s[i - 1] == " ") and (not need_right or j == n or norm_s[j] == " "):
            spans.append((i, j))
        at = i + 1


def _contains_acronym(s, acr):
    if not acr:
        return False
    left = r"(?<![A-Za-z0-9])" if acr[0].isascii() else r"(?<!\w)"
    right = r"(?![A-Za-z0-9])" if acr[-1].isascii() else r"(?!\w)"
    return bool(re.search(left + re.escape(acr) + right, s))


def _is_valid_unique_mention_name(n):
    if _has_space_free_script(n):
        return _name_length(n) >= 4
    return len(n) >= 10 and (" " in n)


def build_mention_tester(ror_by_id):
    """Build `mentions(target_text, x, gold)` using unique ROR names and acronyms across all ROR records."""
    records = list(ror_by_id.values())
    norm = {
        r["ror_id"]: {
            n
            for n in (_normalize_name(x) for x in [r["name"]] + [l["v"] for l in (r.get("labels") or [])] + list(r.get("aliases") or []))
            if n
        }
        for r in records
    }
    n_count = Counter(n for ns in norm.values() for n in ns)
    a_count = Counter(x for r in records for x in dict.fromkeys(r.get("acronyms") or []))
    names = {
        k: [n for n in ns if _is_valid_unique_mention_name(n) and n_count[n] == 1]
        for k, ns in norm.items()
    }
    acronyms = {
        r["ror_id"]: [
            x
            for x in (r.get("acronyms") or [])
            if len(x) >= 3 and a_count[x] == 1 and x.isupper()
        ]
        for r in records
    }

    def mentions(target_text, x, gold=()):
        if not target_text:
            return False
        if any(_contains_acronym(target_text, w) for w in acronyms.get(x, ())):
            return True
        norm_s = _normalize_name(target_text)
        gold_spans = [sp for g in gold for gn in norm.get(g, ()) for sp in _name_spans(norm_s, gn)]
        for n in names.get(x, ()):
            for i, j in _name_spans(norm_s, n):
                if not any(gi <= i and j <= gj for gi, gj in gold_spans):
                    return True
        return False

    return mentions


def extract_target_text(query_text):
    """Extract raw mention content inside `[TARGET] ...` excluding `[SIBLINGS]`/`[WORK]`/`[STATEMENT]`."""
    if not query_text:
        return ""
    m = _TARGET_SECTION_RE.search(query_text)
    seg = m.group(1) if m else query_text
    seg = re.sub(r"\b(?:name|id|scheme|award|title):\s*", " ", seg)
    return " ".join(seg.split())


def _direct_rel_ids(ror_id, ror_by_id):
    row = ror_by_id.get(ror_id) or {}
    rels = row.get("relations") or {}
    out = set()
    for kind in RELATION_KINDS:
        for item in rels.get(kind) or ():
            nid = item.get("id")
            if nid:
                out.add(nid)
    return out


def _is_ror_neighbor_2hop(ror_a, ror_b, ror_by_id):
    """Return True if `ror_a` and `ror_b` are within 1 or 2 hops across `RELATION_KINDS`."""
    if not ror_a or not ror_b or ror_a == ror_b:
        return False
    hop1_a = _direct_rel_ids(ror_a, ror_by_id)
    if ror_b in hop1_a:
        return True
    hop1_b = _direct_rel_ids(ror_b, ror_by_id)
    if ror_a in hop1_b or (hop1_a & hop1_b):
        return True
    for h in hop1_a:
        if ror_b in _direct_rel_ids(h, ror_by_id):
            return True
    for h in hop1_b:
        if ror_a in _direct_rel_ids(h, ror_by_id):
            return True
    return False


# ---------------------------------------------------------------------------
# Work-cluster fold assignment & candidate preparation
# ---------------------------------------------------------------------------

_BASE_ORIGINS = frozenset({"master_annotated", "matched_supplement"})
_REAL_MINED_ORIGINS = frozenset({"real_mined", "v3_real_mined"})


def assign_folds_for_works(works, focal_entries=None, n_folds=5, seed="20261204"):
    """Assign `0..n_folds-1` per `record_id`, keeping base folds stable and hashing extra work clusters."""
    if isinstance(works, dict):
        works_by_id = works
        works_list = list(works.values())
    else:
        works_list = list(works)
        works_by_id = {w["record_id"]: w for w in works_list}

    if focal_entries is None:
        focal_entries = [
            {
                "record_id": w["record_id"],
                "assertion_idx": a["assertion_idx"],
                "sample_weight": 1.0,
                "split_origin": w.get("split_origin") or "master_annotated",
            }
            for w in works_list
            for a in (w.get("assertions") or [])
            if a.get("is_trainable_focal")
        ]

    base_focals = [
        e for e in focal_entries
        if (e.get("split_origin") or (works_by_id.get(e["record_id"]) or {}).get("split_origin") or "master_annotated") in _BASE_ORIGINS
    ]
    extra_focals = [
        e for e in focal_entries
        if (e.get("split_origin") or (works_by_id.get(e["record_id"]) or {}).get("split_origin") or "master_annotated") not in _BASE_ORIGINS
    ]

    base_rids = {e["record_id"] for e in base_focals}
    if not extra_focals:
        base_works_by_id = works_by_id
        base_works_list = works_list
    else:
        base_works_by_id = {rid: works_by_id[rid] for rid in base_rids if rid in works_by_id}
        base_works_list = list(base_works_by_id.values())

    dl = _try_import_data_loader()
    rec_to_fold = None
    if dl is not None and hasattr(dl, "assign_work_cluster_folds") and base_focals:
        assignments = dl.assign_work_cluster_folds(base_works_by_id, base_focals, n_folds=n_folds, seed=seed)
        rec_to_fold = {}
        for key, f_idx in assignments.items():
            rid = key[0] if isinstance(key, tuple) else str(key)
            rec_to_fold[rid] = int(f_idx)
        for w in base_works_list:
            if w["record_id"] not in rec_to_fold:
                h = hashlib.sha256(f"{seed}:{w['record_id']}".encode("utf-8")).hexdigest()
                rec_to_fold[w["record_id"]] = int(h, 16) % n_folds

    if rec_to_fold is None:
        clusters = cluster_records_by_work_identity(base_works_list)
        rec_to_fold = {}
        for idxs in clusters:
            lead_keys = sorted(extract_work_keys(base_works_list[idxs[0]]))
            anchor = lead_keys[0] if lead_keys else base_works_list[idxs[0]]["record_id"]
            h = hashlib.sha256(f"{seed}|{anchor}".encode("utf-8")).hexdigest()
            f_idx = int(h, 16) % n_folds
            for i in idxs:
                rec_to_fold[base_works_list[i]["record_id"]] = f_idx

    extra_works = [w for w in works_list if w["record_id"] not in rec_to_fold]
    if extra_works:
        key_to_fold = {}
        for rid, f_idx in rec_to_fold.items():
            w = works_by_id.get(rid)
            if w is not None:
                for k in extract_work_keys(w):
                    key_to_fold[k] = f_idx
        for idxs in cluster_records_by_work_identity(extra_works):
            c_works = [extra_works[i] for i in idxs]
            c_keys = sorted({k for w in c_works for k in extract_work_keys(w)})
            existing_f = next((key_to_fold[k] for k in c_keys if k in key_to_fold), None)
            if existing_f is not None:
                f_idx = existing_f
            else:
                anchor = c_keys[0] if c_keys else min(w["record_id"] for w in c_works)
                h = hashlib.sha256(f"{seed}|{anchor}".encode("utf-8")).hexdigest()
                f_idx = int(h, 16) % n_folds
            for w in c_works:
                rec_to_fold[w["record_id"]] = f_idx
            for k in c_keys:
                key_to_fold[k] = f_idx

    focal_rids = {e["record_id"] for e in focal_entries} if focal_entries else set(works_by_id)
    keys_by_fold = [set() for _ in range(n_folds)]
    for rid in focal_rids:
        w = works_by_id[rid]
        f_idx = rec_to_fold[rid]
        keys_by_fold[f_idx].update(extract_work_keys(w))
    for f in range(n_folds):
        val_keys = keys_by_fold[f]
        train_keys = set().union(*(keys_by_fold[j] for j in range(n_folds) if j != f))
        overlap = val_keys & train_keys
        assert not overlap, f"Work-cluster fold leakage on fold {f}: {len(overlap)} shared keys e.g. {sorted(overlap)[:5]}"

    return rec_to_fold


def deterministic_shuffle(cands, query_text, seed=1363):
    dl = _try_import_data_loader()
    if dl is not None and hasattr(dl, "deterministic_shuffle_candidates"):
        return dl.deterministic_shuffle_candidates(list(cands), str(query_text), seed=int(seed))
    h_int = int(hashlib.sha256(f"{seed}:{query_text}".encode("utf-8")).hexdigest()[:16], 16)
    out = list(cands)
    random.Random(h_int).shuffle(out)
    return out


def extract_cands_from_row(row):
    raw = row.get("merged_cands_48")
    if raw is None:
        raw = row.get("cands")
    if raw is None:
        raw = []
    return list(dict.fromkeys(raw))


def select_epoch_modes(supported_modes, epoch_idx):
    """Select modes per focal assertion in `epoch_idx`, always including `funder_string` when supported."""
    if not supported_modes:
        return []
    if len(supported_modes) == 1:
        return [supported_modes[0]]
    richest = supported_modes[-1]
    others = supported_modes[:-1]
    other = others[epoch_idx % len(others)]
    chosen = []
    if "funder_string" in others:
        chosen.append("funder_string")
    if other not in chosen and other != richest:
        chosen.append(other)
    if richest not in chosen:
        chosen.append(richest)
    return chosen


def prepare_training_row(
    entry,
    cand_row,
    mode,
    epoch_weight,
    ror_by_id,
    seed,
    cand_cap=48,
    train_positive_rors=None,
    mentions_fn=None,
    extra_aliases=None,
):
    """Prepare one training row with gold force-insertion, deterministic shuffle, and optional mention masking."""
    query_text = cand_row["query_text"]
    raw_cands = [x for x in extract_cands_from_row(cand_row) if x in ror_by_id]
    if mode == "funder_string":
        gold = entry.get("ror_ids_target_only")
        if gold is None:
            gold = entry.get("named_ror_ids") or cand_row.get("gold_ror_ids") or []
    else:
        gold = entry.get("named_ror_ids")
        if gold is None:
            gold = cand_row.get("gold_ror_ids") or []
    gold = [g for g in gold if g in ror_by_id]
    gold_set = set(gold)

    c = list(raw_cands)
    rng = random.Random(
        int(hashlib.sha256(f"{seed}:insert:{entry['record_id']}:{entry['assertion_idx']}:{mode}".encode()).hexdigest()[:16], 16)
    )
    for g in gold:
        if g not in c:
            if len(c) < cand_cap:
                c.append(g)
            else:
                non_gold = [i for i, x in enumerate(c) if x not in gold_set]
                if non_gold:
                    c[rng.choice(non_gold)] = g
                else:
                    c.append(g)
    if not c:
        return None
    c = deterministic_shuffle(c, query_text, seed=seed)
    y = [1.0 if x in gold_set else 0.0 for x in c]

    # Never mask any candidate on NIL rows (`not gold_set`) so hard negatives keep full gradient.
    m = None
    if mentions_fn is not None and gold_set:
        target_text = extract_target_text(query_text)
        origin = entry.get("split_origin") or cand_row.get("split_origin") or ""
        g0 = next(iter(gold_set)) if len(gold_set) == 1 else None
        extra_map = extra_aliases or {}
        m_list = []
        for x in c:
            if x in gold_set:
                m_list.append(1)
                continue
            masked = False
            if (
                origin == "matched_supplement"
                and g0 is not None
                and _is_ror_neighbor_2hop(g0, x, ror_by_id)
                and is_ror_grounded_in_target(
                    {"funder_name": target_text},
                    ror_by_id[x],
                    extra_aliases=extra_map.get(x, ()),
                )
            ):
                masked = True
            elif (
                train_positive_rors is not None
                and x not in train_positive_rors
                and mentions_fn(target_text, x, gold_set)
            ):
                masked = True
            m_list.append(0 if masked else 1)
        if not all(m_list):
            m = m_list

    row = {
        "record_id": entry["record_id"],
        "assertion_idx": entry["assertion_idx"],
        "mode": mode,
        "s": query_text,
        "c": c,
        "y": y,
        "w": float(epoch_weight),
    }
    if m is not None:
        row["m"] = m
    return row


def _inject_work_context_bleed(query_text, chosen_cands, ror_by_id):
    """Append `chosen_cands` + names into `[WORK] affil_ror: ... ; affil: ...` without touching `[TARGET]`."""
    affil_rors = ", ".join(chosen_cands)
    affil_names = " | ".join(
        str(ror_by_id[c].get("name") or "").strip()
        for c in chosen_cands
        if ror_by_id.get(c) and ror_by_id[c].get("name")
    )
    extra_parts = [f"affil_ror: {affil_rors}"]
    if affil_names:
        extra_parts.append(f"affil: {affil_names}")
    extra_str = " ; ".join(extra_parts)

    m_work = re.search(r"(\[WORK\]\s*)(.*?)(?=\s+\[STATEMENT\]|$)", query_text, re.S)
    if m_work:
        work_body = m_work.group(2).strip()
        new_body = f"{work_body} ; {extra_str}" if work_body else extra_str
        return query_text[:m_work.start(2)] + new_body + query_text[m_work.end(2):]
    m_stmt = re.search(r"\s+\[STATEMENT\]", query_text)
    if m_stmt:
        idx = m_stmt.start()
        return f"{query_text[:idx]} [WORK] {extra_str}{query_text[idx:]}"
    return f"{query_text} [WORK] {extra_str}"


def _perturb_sibling_ids(query_text, distractor_id, ror_by_id, strip_only):
    """Strip or corrupt `id:` inside `[SIBLINGS]` while leaving `[TARGET]` and `[WORK]` intact."""
    m_sib = re.search(r"(\[SIBLINGS\]\s*)(.*?)(?=\s+\[(?:WORK|STATEMENT)\]|$)", query_text, re.S)
    if not m_sib:
        return query_text
    sib_body = m_sib.group(2)
    if "id:" not in sib_body:
        return query_text
    if strip_only:
        new_sib = re.sub(r"\s*;\s*id:\s*[^|;]+", "", sib_body)
        new_sib = re.sub(r"(?:^|\|\s*)id:\s*[^|;]+\s*;\s*", lambda mm: "| " if "|" in mm.group(0) else "", new_sib)
    else:
        frs = (ror_by_id.get(distractor_id) or {}).get("fundref_ids") or []
        rep_val = f"fundref:{frs[0]}" if frs else f"ror:{distractor_id}"
        if "fundref:" in sib_body:
            new_sib = re.sub(r"fundref:[^\s,;|]+", rep_val, sib_body, count=1)
        else:
            new_sib = re.sub(r"id:\s*[^|;]+", f"id: {rep_val}", sib_body, count=1)
    return query_text[:m_sib.start(2)] + new_sib.strip() + query_text[m_sib.end(2):]


def _apply_midword_split_sibling(query_text, rng):
    """Split `[TARGET] name:` mid-word at 45%..75% and prepend the tail to `[SIBLINGS]`."""
    m = re.match(r"^(\[TARGET\]\s*name:\s*)(.+?)(?=\s*;\s*|\s+\[(?:SIBLINGS|WORK|STATEMENT)\]|$)", query_text)
    if not m:
        return query_text, False
    funder_name = m.group(2).strip()
    if len(funder_name) < 18:
        return query_text, False
    lo = max(1, int(0.45 * len(funder_name)))
    hi = min(len(funder_name) - 1, int(0.75 * len(funder_name)))
    if lo > hi:
        return query_text, False
    split_idx = rng.randint(lo, hi)
    if funder_name[split_idx].isspace() or funder_name[split_idx - 1].isspace():
        for delta in (1, -1, 2, -2):
            cand_idx = split_idx + delta
            if lo <= cand_idx <= hi and not funder_name[cand_idx].isspace() and not funder_name[cand_idx - 1].isspace():
                split_idx = cand_idx
                break
    prefix = funder_name[:split_idx]
    suffix = funder_name[split_idx:]
    if not prefix.strip() or not suffix.strip():
        return query_text, False
    s_new = query_text[:m.start(2)] + prefix + query_text[m.end(2):]
    if "[SIBLINGS] " in s_new:
        s_new = s_new.replace("[SIBLINGS] ", f"[SIBLINGS] name: {suffix} | ", 1)
    else:
        m_tail = re.search(r"\s+\[(?:WORK|STATEMENT)\]", s_new)
        if m_tail:
            idx = m_tail.start()
            s_new = f"{s_new[:idx]} [SIBLINGS] name: {suffix}{s_new[idx:]}"
        else:
            s_new = f"{s_new} [SIBLINGS] name: {suffix}"
    return s_new, True


_TWIN_ALT_LOCATIONS = (
    ("Toronto, Ontario, Canada", "Canada", "CA"),
    ("Melbourne, Victoria, Australia", "Australia", "AU"),
    ("Dublin, Leinster, Ireland", "Ireland", "IE"),
    ("Auckland, Auckland, New Zealand", "New Zealand", "NZ"),
    ("Singapore, Singapore", "Singapore", "SG"),
    ("Geneva, Geneva, Switzerland", "Switzerland", "CH"),
    ("Cape Town, Western Cape, South Africa", "South Africa", "ZA"),
    ("Santiago, Región Metropolitana, Chile", "Chile", "CL"),
)
_GEO_UPPER_CODES = ("US", "UK", "AU", "CA", "CN", "DE", "FR", "JP")
_GEO_DEMONYMS = (
    "u.s.",
    "u.k.",
    "united states",
    "united kingdom",
    "american",
    "british",
    "australian",
    "canadian",
    "chinese",
    "german",
    "french",
    "japanese",
    "swiss",
    "dutch",
    "italian",
    "spanish",
    "korean",
    "indian",
    "brazilian",
    "swedish",
    "norwegian",
    "danish",
    "finnish",
    "austrian",
    "belgian",
    "polish",
    "european",
)


def _iter_rrec_location_dicts(rrec):
    for loc in rrec.get("places") or ():
        if isinstance(loc, dict):
            yield loc
    for loc in rrec.get("locations") or ():
        if isinstance(loc, dict):
            gd = loc.get("geonames_details")
            yield gd if isinstance(gd, dict) else loc


def _contains_geo_term(target_lower, term_lower):
    if not term_lower:
        return False
    if term_lower.isascii():
        return re.search(rf"(?<![a-z0-9]){re.escape(term_lower)}(?![a-z0-9])", target_lower) is not None
    return term_lower in target_lower


def _has_geo_qualifier_in_name(target_name, rrec):
    """Return True if `target_name` already carries a geo qualifier (city/region/country/CC/demonym)."""
    raw = str(target_name or "")
    if not raw:
        return False
    cc_codes = set(_GEO_UPPER_CODES)
    geo_terms = []
    for loc in _iter_rrec_location_dicts(rrec or {}):
        for key in ("city", "region", "country", "country_name", "name", "country_subdivision_name"):
            val = str(loc.get(key) or "").strip()
            if len(val) >= 3:
                geo_terms.append(val.lower())
        for cc_key in ("cc", "country_code"):
            cc = str(loc.get(cc_key) or "").strip().upper()
            if len(cc) == 2 and cc.isalpha():
                cc_codes.add(cc)

    if cc_codes and re.search(rf"(?<![A-Za-z])(?:{'|'.join(sorted(cc_codes))})(?![A-Za-z])", raw):
        return True

    t_low = raw.lower()
    for term in geo_terms:
        if _contains_geo_term(t_low, term):
            return True
    for dem in _GEO_DEMONYMS:
        if _contains_geo_term(t_low, dem):
            return True
    return False


def apply_training_augmentations(tr_row, raw_cands, ror_by_id, seed, epoch_idx, *, preserve_width: bool = False):
    """Apply deterministic robustness augmentations (context bleed, sibling ID noise, mid-word split, twin-card)."""
    row_key = f"{tr_row['record_id']}:{tr_row['assertion_idx']}:{tr_row['mode']}"
    digest = hashlib.sha256(f"{seed}:{epoch_idx}:{row_key}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    u_bleed = rng.random()
    u_sib = rng.random()
    u_split = rng.random()
    u_twin = rng.random()

    s = tr_row["s"]
    mode = tr_row["mode"]
    cands = tr_row["c"]
    ys = tr_row["y"]
    n_pos = sum(1 for val in ys if val >= 0.5)
    gold_set = {c for c, val in zip(cands, ys) if val >= 0.5}
    gold_set.update(tr_row.get("gold_ror_ids") or ())
    is_true_nil = (n_pos == 0) and not bool(tr_row.get("gold_ror_ids"))

    if is_true_nil and mode in ("work_metadata", "statement_and_assertions") and u_bleed < 0.15:
        pool = [cid for cid in (raw_cands or cands)[:5] if cid in ror_by_id]
        if pool:
            k = rng.choice([1, 2]) if len(pool) >= 2 else 1
            chosen = rng.sample(pool, k)
            s = _inject_work_context_bleed(s, chosen, ror_by_id)

    if "[SIBLINGS]" in s and "id: " in s and u_sib < 0.15:
        tail_pool = raw_cands if raw_cands else cands
        non_gold = [c for c in tail_pool if c not in gold_set]
        if non_gold:
            s = _perturb_sibling_ids(s, non_gold[-1], ror_by_id, strip_only=(rng.random() < 0.5))
        else:
            s = _perturb_sibling_ids(s, None, ror_by_id, strip_only=True)

    if n_pos == 1 and mode in ("assertion_set", "work_metadata", "statement_and_assertions") and u_split < 0.05:
        s, _ = _apply_midword_split_sibling(s, rng)

    if mode == "funder_string" and n_pos == 1 and u_twin < 0.12:
        pos_idx = next(i for i, val in enumerate(ys) if val >= 0.5)
        gold_ror = cands[pos_idx]
        rrec = ror_by_id.get(gold_ror) or {}
        target_raw = extract_target_text(s)
        if rrec and not _has_geo_qualifier_in_name(target_raw, rrec):
            rrec_countries = set()
            rrec_ccs = set()
            for loc in _iter_rrec_location_dicts(rrec):
                for key in ("country", "country_name"):
                    val = str(loc.get(key) or "").strip().lower()
                    if val:
                        rrec_countries.add(val)
                for cc_key in ("cc", "country_code"):
                    cc = str(loc.get(cc_key) or "").strip().upper()
                    if cc:
                        rrec_ccs.add(cc)
            avail_locs = [
                loc_str
                for loc_str, c_name, cc in _TWIN_ALT_LOCATIONS
                if c_name.lower() not in rrec_countries and cc not in rrec_ccs
            ] or [loc_str for loc_str, _, _ in _TWIN_ALT_LOCATIONS]
            alt_loc = rng.choice(avail_locs)
            twin_cid = f"__twin__:{gold_ror}:{alt_loc}"
            new_c = list(cands)
            non_gold_idxs = [i for i in range(len(new_c)) if i != pos_idx]
            if preserve_width:
                if not non_gold_idxs:
                    if s == tr_row["s"]:
                        return tr_row
                    out = dict(tr_row)
                    out["s"] = s
                    return out
                new_c[rng.choice(non_gold_idxs)] = twin_cid
            elif len(new_c) < 48:
                new_c.append(twin_cid)
            elif non_gold_idxs:
                new_c[rng.choice(non_gold_idxs)] = twin_cid
            else:
                new_c.append(twin_cid)
            rng.shuffle(new_c)
            out = dict(tr_row)
            out["s"] = s
            out["c"] = new_c
            out["y"] = [0.0] * len(new_c)
            out["m"] = [1] * len(new_c)
            return out

    if s == tr_row["s"]:
        return tr_row
    out = dict(tr_row)
    out["s"] = s
    return out


# ---------------------------------------------------------------------------
# Packed Set Cross-Encoder (delegated to hub_set_model; training extensions below)
# ---------------------------------------------------------------------------

def _is_fa2_encoder(model) -> bool:
    cfg = getattr(getattr(model, "enc", None), "config", None)
    attn = getattr(cfg, "_attn_implementation", None) or getattr(cfg, "attn_implementation", None)
    return attn == "flash_attention_2"


def _is_fa2_modernbert(model) -> bool:
    cfg = getattr(getattr(model, "enc", None), "config", None)
    return getattr(cfg, "model_type", None) == "modernbert" and _is_fa2_encoder(model)


def _should_use_packed_training(model_path, revision, dev, no_packed=False) -> bool:
    if no_packed or dev.type != "cuda" or not flash_attn_available(dev):
        return False
    from transformers import AutoConfig

    try:
        conf = AutoConfig.from_pretrained(model_path, revision=revision)
    except Exception:
        if revision is None:
            raise
        conf = AutoConfig.from_pretrained(model_path, revision=None)
    return getattr(conf, "model_type", None) == "modernbert"


def load_encoder_and_tokenizer(
    base=DEFAULT_BASE_MODEL,
    base_revision=DEFAULT_BASE_REVISION,
    dtype=None,
    attn_implementation=None,
    compile_model=False,
):
    import torch
    from transformers import AutoTokenizer

    dtype = torch.float32 if dtype is None else dtype
    rev = base_revision
    try:
        enc = load_encoder(base, revision=rev, dtype=dtype, attn_implementation=attn_implementation, compile=compile_model)
    except Exception:
        if rev is None:
            raise
        rev = None
        enc = load_encoder(base, revision=None, dtype=dtype, attn_implementation=attn_implementation, compile=compile_model)
    return enc, AutoTokenizer.from_pretrained(base, revision=rev)


def create_set_model(encoder):
    return SetModel(encoder)


def load_init_set_model(
    base,
    base_revision,
    init_model=None,
    dev=None,
    attn_implementation=None,
    compile_model=False,
):
    """Load `SetModel` + tokenizer from `(base, base_revision)` or warm-start from `init_model`."""
    import torch

    if init_model:
        enc, tok = load_encoder_and_tokenizer(
            init_model,
            base_revision=None,
            dtype=torch.float32,
            attn_implementation=attn_implementation,
            compile_model=compile_model,
        )
        enc = enc.float()
        model = create_set_model(enc)
        head_path = os.path.join(init_model, "head.safetensors")
        if not os.path.exists(head_path):
            if os.path.isdir(init_model) or init_model.startswith(("/", ".")):
                raise FileNotFoundError(f"Missing head.safetensors in --init-model directory: {init_model}")
            from huggingface_hub import hf_hub_download

            head_path = hf_hub_download(repo_id=init_model, filename="head.safetensors")
        from safetensors.torch import load_file

        head_sd = load_file(head_path)
        model.head.load_state_dict({k: v.float() for k, v in head_sd.items()})
        model.head.float()
    else:
        enc, tok = load_encoder_and_tokenizer(
            base,
            base_revision,
            dtype=torch.float32,
            attn_implementation=attn_implementation,
            compile_model=compile_model,
        )
        model = create_set_model(enc)

    if dev is not None:
        model = model.to(dev)
    return model, tok


def normalize_stage2a_row(raw_row, ror_by_id=None):
    """Normalize a Stage-2A pretraining row (long or short keys) with continuous targets and optional loss mask."""
    query_text = raw_row.get("s") if raw_row.get("s") is not None else raw_row.get("query_text")
    cands = raw_row.get("c") if raw_row.get("c") is not None else raw_row.get("cands")
    targets = raw_row.get("y") if raw_row.get("y") is not None else raw_row.get("targets")
    if "m" in raw_row:
        loss_mask = raw_row["m"]
    elif "mask" in raw_row:
        loss_mask = raw_row["mask"]
    else:
        loss_mask = raw_row.get("loss_mask")
    sample_weight = raw_row.get("w") if raw_row.get("w") is not None else raw_row.get("sample_weight", 1.0)
    source = raw_row.get("source") or raw_row.get("src") or "stage2a"

    if not query_text or not cands or targets is None:
        return None
    if len(cands) != len(targets):
        raise ValueError(f"Stage-2A row length mismatch: len(cands)={len(cands)} != len(targets)={len(targets)}")
    if loss_mask is not None and len(loss_mask) != len(cands):
        raise ValueError(f"Stage-2A row length mismatch: len(loss_mask)={len(loss_mask)} != len(cands)={len(cands)}")

    kept_c = []
    kept_y = []
    kept_m = [] if loss_mask is not None else None
    for idx, (cid, tgt) in enumerate(zip(cands, targets)):
        if ror_by_id is not None and cid not in ror_by_id:
            continue
        kept_c.append(cid)
        kept_y.append(min(1.0, max(0.0, float(tgt))))
        if kept_m is not None:
            kept_m.append(1 if bool(loss_mask[idx]) else 0)

    if not kept_c:
        return None
    if kept_m is not None and not any(kept_m):
        return None

    row = {
        "s": str(query_text),
        "c": kept_c,
        "y": kept_y,
        "w": max(0.0, float(sample_weight)),
        "source": str(source),
    }
    if kept_m is not None and not all(kept_m):
        row["m"] = kept_m
    return row


def load_stage2a_pretrain_rows(pretrain_rows_path, ror_by_id=None, limit=0):
    """Load and validate Stage-2A pretraining rows from `.jsonl` / `.jsonl.gz`."""
    raw_rows = read_jsonl_auto(pretrain_rows_path, limit=limit)
    rows = []
    source_counts = Counter()
    weight_sum_by_source = defaultdict(float)
    skipped = 0
    for raw in raw_rows:
        norm = normalize_stage2a_row(raw, ror_by_id=ror_by_id)
        if norm is None or norm["w"] <= 0.0:
            skipped += 1
            continue
        rows.append(norm)
        src = norm["source"]
        source_counts[src] += 1
        weight_sum_by_source[src] += norm["w"]
    stats = {
        "total_raw_rows": len(raw_rows),
        "kept_rows": len(rows),
        "skipped_rows": skipped,
        "source_counts": dict(sorted(source_counts.items())),
        "weight_sum_by_source": {k: round(v, 6) for k, v in sorted(weight_sum_by_source.items())},
    }
    return rows, stats


def assign_training_blend_weights(focal_entries, has_extra=False):
    """Blend `master_annotated+real_mined` (65%), `matched_supplement` (23%), and `synthetic_minimal_pair` (12%), or 55%/45% fallback."""
    if not focal_entries:
        return focal_entries
    has_extra_origins = has_extra or any(
        e.get("split_origin") in (_REAL_MINED_ORIGINS | {"synthetic_minimal_pair"})
        for e in focal_entries
    )
    if not has_extra_origins:
        return assign_blend_weights(focal_entries, master_share=0.55)

    master_group = []
    supp_group = []
    tier_b_group = []
    for e in focal_entries:
        orig = e.get("split_origin")
        if orig == "matched_supplement":
            supp_group.append(e)
        elif orig == "synthetic_minimal_pair":
            tier_b_group.append(e)
        else:
            master_group.append(e)

    buckets = [
        (master_group, 0.65),
        (supp_group, 0.23),
        (tier_b_group, 0.12),
    ]
    active = [(grp, share) for grp, share in buckets if grp]
    total_share = sum(share for _, share in active)
    for grp, share in active:
        w = (share / total_share) / len(grp)
        for e in grp:
            e["sample_weight"] = round(w, 10)
    return focal_entries


def _apply_cleaned_manifest_to_focals(focals, cleaned_manifest_path, has_extra=False):
    """Filter `focals` by quarantined keys and apply renormalized weights from `cleaned_manifest_path`."""
    with open(cleaned_manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    quarantined = parse_quarantined_keys(manifest)
    renorm_weights = manifest.get("renormalized_weights") or {} if isinstance(manifest, dict) else {}
    raw_reasons = manifest.get("quarantine_reasons") or {} if isinstance(manifest, dict) else {}
    reasons = {}
    for k in quarantined:
        wkey = f"{k[0]}::{k[1]}"
        reasons[k] = raw_reasons.get(wkey, "pre_quarantined")

    kept = []
    missing_weight = False
    for e in focals:
        k = (e["record_id"], int(e["assertion_idx"]))
        if k in quarantined:
            continue
        ecopy = dict(e)
        wkey = f"{k[0]}::{k[1]}"
        if wkey in renorm_weights:
            ecopy["sample_weight"] = float(renorm_weights[wkey])
        else:
            missing_weight = True
        kept.append(ecopy)
    if kept and (not renorm_weights or (has_extra and missing_weight)):
        assign_training_blend_weights(kept, has_extra=has_extra)
    return kept, quarantined, reasons


def _filter_active_rows(rows):
    active = []
    for r in rows:
        cands = r.get("c") or ()
        if not cands:
            continue
        if len(cands) != len(r["y"]):
            raise ValueError(f"candidate/target length mismatch: {len(cands)} != {len(r['y'])}")
        if "m" in r:
            if len(r["m"]) != len(cands):
                raise ValueError(f"candidate/mask length mismatch: {len(cands)} != {len(r['m'])}")
            if not any(r["m"]):
                continue
        active.append(r)
    return active


def _empty_epoch_plan():
    empty_i64 = np.empty(0, dtype=np.int64)
    return SimpleNamespace(
        st=[], n=empty_i64, first=empty_i64, c=empty_i64, k=empty_i64, length=empty_i64,
        targets=np.empty(0, dtype=np.float32), mask=np.empty(0, dtype=bool),
        row_w=np.empty(0, dtype=np.float64), unmasked_cnt=np.empty(0, dtype=np.float64),
        is_mode1=np.empty(0, dtype=bool), n_rows=0,
    )


def _attach_training_targets(plan, active_rows):
    n_rows = len(active_rows)
    total_cands = int(plan.n.sum())
    plan.targets = np.fromiter((float(v) for r in active_rows for v in r["y"]), dtype=np.float32, count=total_cands)
    plan.mask = np.fromiter(
        (bool(mv) for r in active_rows for mv in (r["m"] if "m" in r else itertools.repeat(True, len(r["c"])))),
        dtype=bool, count=total_cands,
    )
    plan.row_w = np.fromiter((float(r.get("w", 1.0)) for r in active_rows), dtype=np.float64, count=n_rows)
    plan.unmasked_cnt = np.fromiter(
        (sum(1 for mv in r["m"] if mv) if "m" in r else len(r["c"]) for r in active_rows),
        dtype=np.float64, count=n_rows,
    )
    plan.is_mode1 = np.fromiter(
        (r.get("mode") == "funder_string" or (r.get("mode") is None and is_bare_mode1_query(r["s"])) for r in active_rows),
        dtype=bool, count=n_rows,
    )
    plan.n_rows = n_rows
    return plan


class TrainPacker(BasePacker):
    """Training packer with int32 normal/id-dropped card tables and zero-copy epoch-local twin cards."""

    def __init__(
        self,
        tok,
        record_texts,
        query_max_tokens=384,
        card_max_tokens=96,
        max_tokens=4992,
        card_id_dropout=0.0,
        seed=1363,
        string_max_tokens=None,
    ):
        super().__init__(
            tok, record_texts, query_max_tokens=query_max_tokens, card_max_tokens=card_max_tokens,
            max_tokens=max_tokens, string_max_tokens=string_max_tokens,
        )
        self.record_texts = record_texts
        self._twin_cache = {}
        self.card_id_dropout = float(card_id_dropout)
        self.rng = random.Random(seed)
        self.n_cards = len(self.ctok)
        self.short_id = {}
        self.ctok_id_dropped = {}

        if self.card_id_dropout > 0.0:
            self.short_id = {x: short_ror_id(x) for x in self.ctok}
            ids = list(self.ctok)
            for s in range(0, len(ids), 8192):
                part = ids[s:s + 8192]
                stripped = [strip_card_identifiers(record_texts[x]) for x in part]
                enc_drop = tok(stripped, add_special_tokens=False, truncation=True, max_length=self.card)["input_ids"]
                self.ctok_id_dropped.update(zip(part, enc_drop))

            drop_rlen = np.array([len(self.ctok_id_dropped[x]) for x in ids], dtype=np.int64)
            drop_flat = np.fromiter(
                itertools.chain.from_iterable(self.ctok_id_dropped[x] for x in ids),
                dtype=np.int32, count=int(drop_rlen.sum()),
            )
            # Normal cards live at 0..N-1 and stripped cards at N..2N-1 so inference plan()
            # indexes 0..N-1 untouched while training dropout shifts indices by +N.
            self.rlen = np.concatenate([self.rlen, drop_rlen])
            self.off = np.cumsum(self.rlen) - self.rlen
            self.flat = np.concatenate([self.flat, drop_flat])

    def _card_tokens(self, p, c, k):
        extra_flat = getattr(p, "extra_flat", None)
        if extra_flat is None:
            return super()._card_tokens(p, c, k)
        base_cards = p.extra_base
        is_extra = c >= base_cards
        if not np.any(is_extra):
            return self.flat[_ranges(self.off[c], k)]
        if np.all(is_extra):
            return extra_flat[_ranges(p.extra_off[c - base_cards], k)]
        out = np.empty(int(k.sum()), dtype=np.int32)
        is_extra_tok = np.repeat(is_extra, k)
        out[~is_extra_tok] = self.flat[_ranges(self.off[c[~is_extra]], k[~is_extra])]
        out[is_extra_tok] = extra_flat[_ranges(p.extra_off[c[is_extra] - base_cards], k[is_extra])]
        return out

    def _format_twin_text(self, twin_cid: str) -> str:
        _, rest = twin_cid.split(":", 1)
        base_ror, alt_loc = rest.rsplit(":", 1)
        base_text = strip_card_identifiers(self.record_texts.get(base_ror, ""))
        twin_text = re.sub(r"\s*\|\s*(?:parent|predecessor|successor):.*$", "", base_text)
        if re.search(r"\|\s*loc:\s*[^|]+", twin_text):
            return re.sub(r"\|\s*loc:\s*[^|]+?(?=\s*\||$)", f"| loc: {alt_loc}", twin_text, count=1)
        return f"{twin_text} | loc: {alt_loc}" if twin_text else f"loc: {alt_loc}"

    def _tokenize_twin_card(self, twin_cid: str) -> list[int]:
        cached = self._twin_cache.get(twin_cid)
        if cached is not None:
            return cached
        toks = self.tok(self._format_twin_text(twin_cid), add_special_tokens=False, truncation=True, max_length=self.card)["input_ids"]
        self._twin_cache[twin_cid] = toks
        return toks

    def plan_epoch(self, rows, rng=None):
        """Build a packed epoch plan with per-row card-ID dropout and epoch-local `__twin__:` cards."""
        active_rows = _filter_active_rows(rows)
        if not active_rows:
            return _empty_epoch_plan()

        epoch_twins = list(dict.fromkeys(
            x for r in active_rows for x in r["c"] if isinstance(x, str) and x.startswith("__twin__:")
        ))
        uncached_twins = [cid for cid in epoch_twins if cid not in self._twin_cache]
        if uncached_twins:
            enc_twins = self.tok(
                [self._format_twin_text(cid) for cid in uncached_twins],
                add_special_tokens=False, truncation=True, max_length=self.card,
            )["input_ids"]
            self._twin_cache.update(zip(uncached_twins, enc_twins))

        base_cards = len(self.rlen)
        if epoch_twins:
            twin_toks = [self._twin_cache[cid] for cid in epoch_twins]
            twin_rlen = np.array([len(t) for t in twin_toks], dtype=np.int64)
            twin_off = np.cumsum(twin_rlen) - twin_rlen
            twin_flat = np.fromiter(
                itertools.chain.from_iterable(twin_toks), dtype=np.int32, count=int(twin_rlen.sum())
            )
            twin_id_map = {cid: base_cards + idx for idx, cid in enumerate(epoch_twins)}
        else:
            twin_rlen = twin_off = twin_flat = twin_id_map = None

        unique_q = list(dict.fromkeys(r["s"] for r in active_rows))
        q_tok_map = {}
        for s in range(0, len(unique_q), 8192):
            part = unique_q[s:s + 8192]
            q_tok_map.update(zip(part, self.tok(part, add_special_tokens=False, truncation=True, max_length=self.slen)["input_ids"]))
        st = [q_tok_map[r["s"]] for r in active_rows]

        use_rng = self.rng if rng is None else rng
        n_cards, rid_get, short_id_get, drop_p = self.n_cards, self.rid.__getitem__, self.short_id.__getitem__, self.card_id_dropout
        n = np.fromiter((len(r["c"]) for r in active_rows), dtype=np.int64, count=len(active_rows))
        c_list = []
        for r in active_rows:
            text = r["s"]
            drop_ids = drop_p > 0.0 and (use_rng.random() < drop_p)
            q_lower = text.lower() if drop_ids else ""
            for x in r["c"]:
                if twin_id_map is not None and isinstance(x, str) and x.startswith("__twin__:"):
                    c_list.append(twin_id_map[x])
                elif drop_ids and short_id_get(x) not in q_lower and x not in text:
                    c_list.append(rid_get(x) + n_cards)
                else:
                    c_list.append(rid_get(x))
        c = np.array(c_list, dtype=np.int64)

        head = np.fromiter((len(s) + 2 for s in st), dtype=np.int64, count=len(st))
        per = np.repeat(np.maximum(1, np.minimum(self.card, (self.max_len - head) // np.maximum(n, 1) - 1)), n)
        if twin_id_map is not None:
            is_twin = c >= base_cards
            rlen_c = np.empty(len(c), dtype=np.int64)
            rlen_c[~is_twin] = self.rlen[c[~is_twin]]
            rlen_c[is_twin] = twin_rlen[c[is_twin] - base_cards]
        else:
            rlen_c = self.rlen[c]
        k = np.minimum(rlen_c, per)
        item = np.repeat(np.arange(len(n)), n)
        length = head + np.bincount(item, weights=k + 1, minlength=len(n)).astype(np.int64)
        plan = _attach_training_targets(
            SimpleNamespace(st=st, n=n, first=np.cumsum(n) - n, c=c, k=k, length=length),
            active_rows,
        )
        if twin_id_map is not None:
            plan.extra_base = base_cards
            plan.extra_flat = twin_flat
            plan.extra_off = twin_off
            plan.extra_rlen = twin_rlen
        return plan

    def estimate_row_lengths(self, rows):
        """Return approximate packed token lengths for padded megabatch length-bucketing."""
        if not rows:
            return []
        unique_q = list(dict.fromkeys(r["s"] for r in rows))
        q_len_map = {}
        for s in range(0, len(unique_q), 8192):
            part = unique_q[s:s + 8192]
            enc = self.tok(part, add_special_tokens=False, truncation=True, max_length=self.slen)["input_ids"]
            for q, toks in zip(part, enc):
                q_len_map[q] = len(toks) + 2
        lengths = []
        for r in rows:
            head = q_len_map[r["s"]]
            cands = r["c"]
            nc = max(1, len(cands))
            per = max(1, min(self.card, (self.max_len - head) // nc - 1))
            total = head + sum(
                min(
                    per,
                    len(self._tokenize_twin_card(x))
                    if (isinstance(x, str) and x.startswith("__twin__:"))
                    else int(self.rlen[self.rid[x]]),
                )
                + 1
                for x in cands
            )
            lengths.append(total)
        return lengths

    def __call__(self, items, device, training=False):
        import torch

        if not training and not any(
            isinstance(x, str) and x.startswith("__twin__:") for _, cands in items for x in cands
        ):
            return super().__call__(items, device)

        n = max(len(c) for _, c in items)
        q_batch = (
            self.tok([t for t, _ in items], add_special_tokens=False, truncation=True, max_length=self.slen)["input_ids"]
            if items
            else []
        )
        seqs, segs = [], []
        for (text, cands), q_toks in zip(items, q_batch):
            s = [self.start] + q_toks + [self.sep]
            per = max(1, min(self.card, (self.max_len - len(s)) // max(1, len(cands)) - 1))
            g = [-1] * len(s)
            drop_ids = training and self.card_id_dropout > 0.0 and (self.rng.random() < self.card_id_dropout)
            q_lower = text.lower() if drop_ids else ""
            for i, x in enumerate(cands):
                if isinstance(x, str) and x.startswith("__twin__:"):
                    t = self._tokenize_twin_card(x)[:per]
                elif drop_ids and self.short_id[x] not in q_lower and x not in text:
                    t = self.ctok_id_dropped[x][:per]
                else:
                    t = self.ctok[x][:per]
                s += t + [self.sep]
                g += [i] * len(t) + [-1]
            seqs.append(s)
            segs.append(g)
        T = max(len(s) for s in seqs)
        ids = torch.full((len(items), T), self.pad, dtype=torch.long)
        mask = torch.zeros((len(items), T), dtype=torch.long)
        seg = torch.full((len(items), T), -1, dtype=torch.long)
        for i, (s, g) in enumerate(zip(seqs, segs)):
            ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, :len(s)] = 1
            seg[i, :len(g)] = torch.tensor(g, dtype=torch.long)
        return ids.to(device), mask.to(device), seg.to(device), n


Packer = TrainPacker


# ---------------------------------------------------------------------------
# Training loop & model saving
# ---------------------------------------------------------------------------

def _batch_targets(rows, n, dev):
    import torch

    y = torch.zeros((len(rows), n), dtype=torch.float32)
    real = torch.zeros((len(rows), n), dtype=torch.bool)
    w = torch.zeros((len(rows),), dtype=torch.float32)
    for i, r in enumerate(rows):
        y[i, :len(r["y"])] = torch.tensor(r["y"], dtype=torch.float32)
        if "m" in r:
            real[i, :len(r["c"])] = torch.tensor(r["m"], dtype=torch.bool)
        else:
            real[i, :len(r["c"])] = True
        w[i] = float(r["w"])
    return y.to(dev), real.to(dev), w.to(dev)


def build_length_bucketed_batches(rows, packer, batch_size, rng, pool_mult=32):
    """Shuffle rows, length-sort inside megabatch pools of `pool_mult * batch_size`, and shuffle batch order."""
    if not rows:
        return []
    n_rows = len(rows)
    order = list(range(n_rows))
    rng.shuffle(order)

    if hasattr(packer, "estimate_row_lengths"):
        lengths = packer.estimate_row_lengths(rows)
    else:
        lengths = [len(r["s"]) + len(r["c"]) * 40 for r in rows]

    pool_size = max(batch_size, pool_mult * batch_size)
    batches = []
    for p_start in range(0, n_rows, pool_size):
        pool = order[p_start:p_start + pool_size]
        pool.sort(key=lambda idx: lengths[idx])
        for b_start in range(0, len(pool), batch_size):
            batches.append([rows[idx] for idx in pool[b_start:b_start + batch_size]])
    rng.shuffle(batches)
    return batches


def _make_adamw(torch_mod, params, lr, weight_decay, cuda):
    param_list = list(params)
    if cuda:
        try:
            return torch_mod.optim.AdamW(param_list, lr=lr, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch_mod.optim.AdamW(param_list, lr=lr, weight_decay=weight_decay)


def _optimizer_step(torch_mod, loss, opt, sched, model, scaler):
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch_mod.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scale_before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            sched.step()
    else:
        loss.backward()
        torch_mod.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()


def _plan_packed_epoch(packer, rows, rng):
    if hasattr(packer, "plan_epoch"):
        return packer.plan_epoch(rows, rng=rng)
    active_rows = _filter_active_rows(rows)
    if not active_rows:
        return _empty_epoch_plan()
    return _attach_training_targets(packer.plan([(r["s"], r["c"]) for r in active_rows]), active_rows)


def train_packed(
    model,
    packer,
    epoch_builders,
    epochs,
    lr,
    weight_decay=0.01,
    batch_tokens=40960,
    rng=None,
    dev=None,
    log=None,
    tag="train",
    log_every=200,
    pos_weight=2.0,
):
    """Train `model` with unpadded FA2 packed batches and exact weighted/mode-pos_weight BCE."""
    import torch
    import torch.nn.functional as F

    if epochs < 1 or batch_tokens < 1:
        raise ValueError("epochs and batch_tokens must be positive")
    if rng is None:
        rng = random.Random(1363)
    if dev is None:
        dev = next(model.parameters()).device
    if log is None:
        log = lambda msg: print(msg, flush=True)

    epoch_plans = []
    for ep in range(epochs):
        rows = epoch_builders(ep) if callable(epoch_builders) else epoch_builders
        plan = _plan_packed_epoch(packer, rows, rng)
        if plan.n_rows == 0:
            epoch_plans.append((plan, [], 1.0))
            continue
        order = list(range(plan.n_rows))
        rng.shuffle(order)
        batches = _token_batches(plan.length.tolist(), order, batch_tokens)
        mean_w = max(float(plan.row_w.sum()) / plan.n_rows, 1e-12)
        epoch_plans.append((plan, batches, mean_w))

    total_steps = sum(len(batches) for _, batches, _ in epoch_plans)
    if total_steps == 0:
        raise RuntimeError(f"{tag}: zero training steps!")

    cuda = dev.type == "cuda"
    amp_dtype = cuda_amp_dtype(dev) if cuda else torch.float32
    if hasattr(model, "float"):
        model.float()
    model.train()

    opt = _make_adamw(torch, model.parameters(), lr=lr, weight_decay=weight_decay, cuda=cuda)
    warm = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total_steps - s) / max(1, total_steps - warm)))
    )
    pos_weight_val = float(pos_weight)
    use_scaler = cuda and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

    t0 = time.time()
    step = 0
    last_log_step = 0
    running = torch.zeros((), device=dev, dtype=torch.float32)

    for ep in range(epochs):
        plan, batches, mean_w = epoch_plans[ep]
        epoch_plans[ep] = None
        log(f"{tag} epoch {ep + 1}/{epochs}: {plan.n_rows:,} rows ({len(batches):,} packed FA2 steps, batch_tokens={batch_tokens:,})")
        if not batches:
            plan = batches = None
            continue
        row_cw_base = (plan.row_w / mean_w) / np.maximum(plan.unmasked_cnt, 1.0)
        cand_cw_base = np.repeat(row_cw_base, plan.n)
        if pos_weight_val != 1.0:
            row_pw = np.where(plan.is_mode1, 1.0, pos_weight_val).astype(np.float32)
            cand_pw = np.repeat(row_pw, plan.n)
        else:
            cand_pw = None

        for sel in batches:
            step += 1
            ids, cand, cnt, cu, longest = packer.pack(plan, sel)
            sel_arr = np.asarray(sel, dtype=np.int64)
            ci = _ranges(plan.first[sel_arr], plan.n[sel_arr])
            # Select unmasked candidates on CPU to avoid GPU boolean-mask sync while keeping
            # masked candidates present in the cross-encoder context sequence.
            keep = np.flatnonzero(plan.mask[ci]).astype(np.int64, copy=False)
            ci_keep = ci[keep]
            y_keep = plan.targets[ci_keep]
            cw_keep = (cand_cw_base[ci_keep] / float(len(sel_arr))).astype(np.float32)
            if cand_pw is not None:
                arrays = (ids, cand, cnt, cu, y_keep, keep, cw_keep, cand_pw[ci_keep])
            else:
                arrays = (ids, cand, cnt, cu, y_keep, keep, cw_keep)

            tensors = packer._to_device(arrays, dev, step)
            if cand_pw is not None:
                ids_t, cand_t, cnt_t, cu_t, y_t, idx_t, cw_t, pw_t = tensors
            else:
                ids_t, cand_t, cnt_t, cu_t, y_t, idx_t, cw_t = tensors
                pw_t = None

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=cuda):
                z = model.forward_packed(ids_t, cand_t, cnt_t, cu_t, longest)
            z_keep = z.float().index_select(0, idx_t)
            if pw_t is not None:
                elem = F.binary_cross_entropy_with_logits(z_keep, y_t, pos_weight=pw_t, reduction="none")
            else:
                elem = F.binary_cross_entropy_with_logits(z_keep, y_t, reduction="none")
            loss = (elem * cw_t).sum()

            _optimizer_step(torch, loss, opt, sched, model, scaler)

            running += loss.detach()
            if step % log_every == 0 or step == total_steps:
                el = time.time() - t0
                mean_loss = float(running.item()) / max(1, step - last_log_step)
                log(
                    f"{tag} step {step}/{total_steps} loss {mean_loss:.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {el / step:.3f} s/step "
                    f"eta {(total_steps - step) * el / step / 60:.1f} min"
                )
                running.zero_()
                last_log_step = step
        plan = batches = row_cw_base = cand_cw_base = cand_pw = None

    opt.zero_grad(set_to_none=True)
    return {"steps": total_steps, "seconds": round(time.time() - t0, 2), "packed": True}


def train_model_epochs(
    model,
    packer,
    epoch_builders,
    epochs,
    lr,
    weight_decay,
    batch_size,
    rng,
    dev,
    log,
    tag,
    log_every=200,
    pos_weight=2.0,
    batch_tokens=40960,
    packed=None,
):
    """Train `model` via packed FA2 when available (unless `packed=False`), else padded SDPA."""
    import torch
    import torch.nn.functional as F

    if packed is None:
        use_packed = (
            dev.type == "cuda"
            and flash_attn_available(dev)
            and _is_fa2_modernbert(model)
            and hasattr(packer, "pack")
        )
    else:
        use_packed = bool(packed)

    if use_packed:
        return train_packed(
            model=model,
            packer=packer,
            epoch_builders=epoch_builders,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            batch_tokens=batch_tokens,
            rng=rng,
            dev=dev,
            log=log,
            tag=tag,
            log_every=log_every,
            pos_weight=pos_weight,
        )

    epoch_batches = []
    epoch_mean_weights = []
    epoch_row_counts = []
    for ep in range(epochs):
        rows = epoch_builders(ep) if callable(epoch_builders) else epoch_builders
        mean_w = max(sum(float(r["w"]) for r in rows) / max(1, len(rows)), 1e-12)
        batches = build_length_bucketed_batches(rows, packer, batch_size, rng, pool_mult=32)
        epoch_batches.append(batches)
        epoch_mean_weights.append(mean_w)
        epoch_row_counts.append(len(rows))

    total_steps = sum(len(b) for b in epoch_batches)
    if total_steps == 0:
        raise RuntimeError(f"{tag}: zero training steps!")

    cuda = dev.type == "cuda"
    amp_dtype = cuda_amp_dtype(dev) if cuda else torch.float32
    if hasattr(model, "float"):
        model.float()
    model.train()

    opt = _make_adamw(torch, model.parameters(), lr=lr, weight_decay=weight_decay, cuda=cuda)
    warm = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total_steps - s) / max(1, total_steps - warm)))
    )
    pos_weight_val = float(pos_weight)
    use_scaler = cuda and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

    t0 = time.time()
    step = 0
    last_log_step = 0
    running_gpu = torch.zeros((), device=dev, dtype=torch.float32) if cuda else None
    run_loss = 0.0

    for ep, (batches, mean_w, n_rows) in enumerate(zip(epoch_batches, epoch_mean_weights, epoch_row_counts)):
        log(f"{tag} epoch {ep + 1}/{epochs}: {n_rows:,} rows ({len(batches):,} length-bucketed steps)")
        for batch in batches:
            ids, mask, seg, n = packer([(r["s"], r["c"]) for r in batch], dev, training=True)
            y, real, w = _batch_targets(batch, n, dev)

            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=cuda):
                z = model(ids, mask, seg, n)

            z_f = z.float()
            y_f = y.float()
            if pos_weight_val != 1.0:
                row_pw = torch.tensor(
                    [
                        [
                            1.0
                            if (
                                r.get("mode") == "funder_string"
                                or (r.get("mode") is None and is_bare_mode1_query(r["s"]))
                            )
                            else pos_weight_val
                        ]
                        for r in batch
                    ],
                    device=dev,
                    dtype=torch.float32,
                )
                elem_loss = F.binary_cross_entropy_with_logits(
                    z_f, y_f, reduction="none", pos_weight=row_pw.expand_as(z_f)
                )
            else:
                elem_loss = F.binary_cross_entropy_with_logits(z_f, y_f, reduction="none")
            real_f = real.float()
            query_loss = (elem_loss * real_f).sum(dim=1) / real_f.sum(dim=1).clamp_min(1.0)
            loss = (query_loss * (w / mean_w)).mean()

            _optimizer_step(torch, loss, opt, sched, model, scaler)
            opt.zero_grad(set_to_none=True)

            if running_gpu is not None:
                running_gpu += loss.detach()
            else:
                run_loss += float(loss.item())
            step += 1
            if step % log_every == 0 or step == total_steps:
                el = time.time() - t0
                n_window = max(1, step - last_log_step)
                mean_loss = float(running_gpu.item()) / n_window if running_gpu is not None else run_loss / n_window
                log(
                    f"{tag} step {step}/{total_steps} loss {mean_loss:.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {el / step:.3f} s/step "
                    f"eta {(total_steps - step) * el / step / 60:.1f} min"
                )
                if running_gpu is not None:
                    running_gpu.zero_()
                else:
                    run_loss = 0.0
                last_log_step = step

    return {"steps": total_steps, "seconds": round(time.time() - t0, 2), "packed": False}


def save_stage2_model(
    model,
    tok,
    out_model_dir,
    base_model,
    base_revision,
    query_max_tokens,
    card_max_tokens,
    max_tokens,
    calibration=None,
    threshold=0.5,
    calibration_by_mode=None,
):
    import torch
    from safetensors.torch import save_file

    os.makedirs(out_model_dir, exist_ok=True)
    model.enc.to(torch.bfloat16).save_pretrained(out_model_dir, safe_serialization=True)
    model.enc.float()
    save_file(
        {
            "weight": model.head.weight.detach().float().cpu().contiguous(),
            "bias": model.head.bias.detach().float().cpu().contiguous(),
        },
        os.path.join(out_model_dir, "head.safetensors"),
    )
    tok.save_pretrained(out_model_dir)
    cfg = {
        "base_model": base_model,
        "base_revision": base_revision,
        "string_max_tokens": query_max_tokens,
        "query_max_tokens": query_max_tokens,
        "card_max_tokens": card_max_tokens,
        "max_tokens": max_tokens,
        "threshold": threshold,
        "calibration": calibration or {"a": 1.0, "b": 0.0},
    }
    if calibration_by_mode is not None:
        cfg["calibration_by_mode"] = calibration_by_mode
    with open(os.path.join(out_model_dir, "set_model_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def score_oof_rows(model, packer, oof_items, dev, batch_size=32, batch_tokens=65536):
    """Score OOF items using FA2 packed execution if available on CUDA, else padded SDPA."""
    use_packed = dev.type == "cuda" and _is_fa2_modernbert(model) and flash_attn_available(dev)
    if use_packed:
        return score_packed(model, packer, oof_items, dev, batch_tokens=batch_tokens)
    return score_padded(model, packer, oof_items, dev, batch_size=batch_size)


# ---------------------------------------------------------------------------
# Subcommand 1: train_fold
# ---------------------------------------------------------------------------

def _load_optional_extra_aliases(root_dir, ror_by_id, oa_csv_override=None):
    oa_csv = oa_csv_override or resolve_lookup_path(
        root_dir,
        "openalex_funders_with_awards_classified.csv",
    )
    if oa_csv and os.path.exists(oa_csv):
        return load_verified_multilingual_aliases(oa_csv, ror_by_id=ror_by_id)
    return {}


def _load_train_inputs(root_dir, candidates_dir, limit=0):
    splits_dir = os.path.join(root_dir, "data", "splits")
    works = read_jsonl_auto(os.path.join(splits_dir, "train_works.jsonl.gz"))
    focals = read_jsonl_auto(os.path.join(splits_dir, "train_focal_assertions.jsonl.gz"), limit=limit)
    cand_path = resolve_candidates_file(candidates_dir, ("train_candidates.parquet", "train_candidates.jsonl.gz"))
    cand_rows = read_candidates_auto(
        cand_path,
        columns=("record_id", "assertion_idx", "mode", "query_text", "merged_cands_48", "cands"),
    )
    cand_by_key = {}
    for row in cand_rows:
        key = (row["record_id"], int(row["assertion_idx"]), row["mode"])
        cand_by_key[key] = row
    for extra_name in (
        "extra_works_candidates.parquet",
        "extra_works_candidates.jsonl.gz",
        "extra_candidates.parquet",
        "extra_candidates.jsonl.gz",
    ):
        ep = os.path.join(candidates_dir, extra_name)
        if os.path.exists(ep):
            for row in read_candidates_auto(
                ep,
                columns=("record_id", "assertion_idx", "mode", "query_text", "merged_cands_48", "cands"),
            ):
                key = (row["record_id"], int(row["assertion_idx"]), row["mode"])
                if key not in cand_by_key:
                    cand_by_key[key] = row
    return works, focals, cand_by_key


def _merge_hard_neg_rors(cands_list, hard_neg_rors, gold_ror_ids=(), cap=48):
    """Ensure any `hard_neg_rors` are force-included in `cands_list[:cap]` (evicting tail non-gold entries)."""
    out = list(dict.fromkeys(c for c in (cands_list or ()) if c))[:cap]
    hns = [h for h in dict.fromkeys(hard_neg_rors or ()) if h]
    if not hns:
        return out
    protected = set(gold_ror_ids or ()) | set(hns)
    for hn in hns:
        if hn in out:
            continue
        if len(out) < cap:
            out.append(hn)
        else:
            evict_idx = next((i for i in range(len(out) - 1, -1, -1) if out[i] not in protected), None)
            if evict_idx is not None:
                out[evict_idx] = hn
    return out


def _load_extra_works_and_focals(
    root_dir,
    extra_paths,
    works,
    focals,
    cand_by_key=None,
    blocked_fundrefs=frozenset(),
    include_candidates=True,
    limit=0,
):
    """Merge extra works (and optional minimal-pair works) into `works`, `focals`, and `cand_by_key`."""
    paths = [p for p in (extra_paths or []) if p]
    if not paths:
        return works, focals, False

    seen_work_ids = {w["record_id"] for w in works}
    seen_focal_keys = {(e["record_id"], int(e["assertion_idx"])) for e in focals}
    cand_gen = None
    dl = _try_import_data_loader()

    for path in paths:
        for raw_idx, raw in enumerate(read_jsonl_auto(path, limit=limit)):
            if isinstance(raw.get("assertions"), list):
                rid = str(raw["record_id"])
                src_hint = str(raw.get("source") or raw.get("src") or "").lower()
                default_origin = "synthetic_minimal_pair" if "minimal_pair" in src_hint else "real_mined"
                split_origin = raw.get("split_origin") or raw.get("origin") or default_origin
                if rid not in seen_work_ids:
                    w_copy = dict(raw)
                    w_copy["record_id"] = rid
                    w_copy["split_origin"] = split_origin
                    works.append(w_copy)
                    seen_work_ids.add(rid)

                assertions = raw["assertions"]
                has_flag = any("is_trainable_focal" in a for a in assertions)
                work_hns = list(raw.get("hard_neg_rors") or ())
                for idx, a in enumerate(assertions):
                    if a.get("is_trainable_focal") is False:
                        continue
                    if has_flag and a.get("is_trainable_focal") is not True:
                        continue
                    lbl = a.get("ror_labels") or {}
                    if (
                        not has_flag
                        and lbl.get("status", "unassigned") == "unassigned"
                        and a.get("named_ror_ids") is None
                        and a.get("ror_ids") is None
                    ):
                        continue
                    aidx = int(a.get("assertion_idx", idx))
                    if (rid, aidx) in seen_focal_keys:
                        continue
                    seen_focal_keys.add((rid, aidx))

                    named = lbl.get("named_ror_ids")
                    if named is None:
                        named = a.get("named_ror_ids") if a.get("named_ror_ids") is not None else (a.get("ror_ids") or raw.get("ror_ids") or [])
                    target_only = lbl.get("ror_ids_target_only")
                    if target_only is None:
                        target_only = a.get("ror_ids_target_only") if a.get("ror_ids_target_only") is not None else list(named)
                    status = lbl.get("status") or a.get("label_status") or raw.get("label_status") or (
                        "nil_verified" if not named else "gold_human"
                    )
                    sup_modes = list(a.get("supported_modes") or raw.get("supported_modes") or ())
                    if not sup_modes:
                        try:
                            sup_modes = supported_modes_for_assertion(raw, idx)
                        except Exception:
                            sup_modes = ["funder_string"] if (a.get("funder_name") or "").strip() else []
                    a_origin = a.get("split_origin") or split_origin
                    focals.append({
                        "record_id": rid,
                        "assertion_idx": aidx,
                        "split": "train",
                        "split_origin": a_origin,
                        "source_track": raw.get("source_track") or a_origin,
                        "discrete_split": raw.get("discrete_split") or a_origin,
                        "label_status": status,
                        "named_ror_ids": list(named),
                        "ror_ids_target_only": list(target_only),
                        "is_nil": not bool(named),
                        "supported_modes": sup_modes,
                        "sample_weight": float(a.get("sample_weight") or raw.get("sample_weight") or 1.0),
                    })

                    if include_candidates and cand_by_key is not None:
                        hard_negs = work_hns + list(a.get("hard_neg_rors") or ())
                        emb_map = raw.get("candidates_by_mode") or a.get("candidates_by_mode") or {}
                        for m in sup_modes:
                            key = (rid, aidx, m)
                            if key in cand_by_key:
                                continue
                            gold_m = target_only if m == "funder_string" else named
                            if m in emb_map and isinstance(emb_map[m], dict):
                                erow = dict(emb_map[m])
                                erow.setdefault("record_id", rid)
                                erow.setdefault("assertion_idx", aidx)
                                erow.setdefault("mode", m)
                                erow["merged_cands_48"] = _merge_hard_neg_rors(
                                    erow.get("merged_cands_48") or erow.get("cands"),
                                    hard_negs,
                                    gold_m,
                                )
                                cand_by_key[key] = erow
                                continue
                            flat_cands = raw.get("merged_cands_48") or raw.get("cands") or raw.get("c")
                            flat_q = raw.get("query_text") or raw.get("s")
                            if flat_cands is not None and flat_q and len(sup_modes) == 1:
                                cand_by_key[key] = {
                                    "record_id": rid,
                                    "assertion_idx": aidx,
                                    "mode": m,
                                    "query_text": flat_q,
                                    "merged_cands_48": _merge_hard_neg_rors(flat_cands, hard_negs, gold_m),
                                }
                                continue
                            if dl is not None and hasattr(dl, "serialize_mode_query"):
                                q_text = dl.serialize_mode_query(raw, idx, m, blocked_fundrefs=blocked_fundrefs)
                            else:
                                q_text = serialize_query(raw, idx, m, include_focal_ids=False)
                            if not q_text:
                                continue
                            if cand_gen is None and dl is not None and hasattr(dl, "ModeIsolatedCandidateGenerator"):
                                cand_gen = dl.ModeIsolatedCandidateGenerator(root_dir, blocked_fundrefs=blocked_fundrefs)
                            lex_cands = (
                                cand_gen.generate_lexical_and_heuristic_candidates(raw, idx, m, cap=48)
                                if cand_gen is not None
                                else []
                            )
                            cand_by_key[key] = {
                                "record_id": rid,
                                "assertion_idx": aidx,
                                "mode": m,
                                "query_text": q_text,
                                "merged_cands_48": _merge_hard_neg_rors(lex_cands, hard_negs, gold_m),
                            }
            else:
                rid = str(raw.get("record_id") or raw.get("item_id") or f"extra_{raw_idx}")
                aidx = int(raw.get("assertion_idx", 0))
                if (rid, aidx) in seen_focal_keys:
                    continue
                q_text = raw.get("query_text") or raw.get("s") or ""
                if not q_text:
                    continue
                mode = raw.get("mode") or "funder_string"
                c_list = list(raw.get("merged_cands_48") or raw.get("cands") or raw.get("c") or ())
                hard_negs = list(raw.get("hard_neg_rors") or raw.get("negs") or ())
                named = raw.get("named_ror_ids")
                if named is None:
                    named = raw.get("gold_ror_ids")
                if named is None:
                    named = raw.get("ror_ids")
                if named is None and raw.get("y") is not None:
                    named = [cid for cid, tgt in zip(c_list, raw["y"]) if float(tgt) >= 0.5]
                named = list(named or ())
                target_only = raw.get("ror_ids_target_only")
                if target_only is None:
                    target_only = list(named)
                split_origin = raw.get("split_origin") or raw.get("origin") or "synthetic_minimal_pair"
                status = raw.get("label_status") or ("nil_verified" if not named else "gold_human")

                if rid not in seen_work_ids:
                    works.append({
                        "record_id": rid,
                        "split_origin": split_origin,
                        "source_track": raw.get("source_track") or split_origin,
                        "work_ids": raw.get("work_ids") or {},
                        "funding_statement": raw.get("funding_statement"),
                        "assertions": [
                            {
                                "assertion_idx": aidx,
                                "funder_name": extract_target_text(q_text),
                                "ror_labels": {
                                    "status": status,
                                    "named_ror_ids": named,
                                    "ror_ids_target_only": target_only,
                                },
                                "is_trainable_focal": True,
                            }
                        ],
                    })
                    seen_work_ids.add(rid)

                seen_focal_keys.add((rid, aidx))
                focals.append({
                    "record_id": rid,
                    "assertion_idx": aidx,
                    "split": "train",
                    "split_origin": split_origin,
                    "source_track": raw.get("source_track") or split_origin,
                    "discrete_split": raw.get("discrete_split") or split_origin,
                    "label_status": status,
                    "named_ror_ids": list(named),
                    "ror_ids_target_only": list(target_only),
                    "is_nil": not bool(named),
                    "supported_modes": list(raw.get("supported_modes") or [mode]),
                    "sample_weight": float(raw.get("sample_weight") or raw.get("w") or 1.0),
                })
                if include_candidates and cand_by_key is not None and (rid, aidx, mode) not in cand_by_key:
                    cand_by_key[(rid, aidx, mode)] = {
                        "record_id": rid,
                        "assertion_idx": aidx,
                        "mode": mode,
                        "query_text": q_text,
                        "merged_cands_48": _merge_hard_neg_rors(c_list, hard_negs, named),
                    }

    return works, focals, True


def _build_epoch_rows_for_focals(
    focals_list,
    cand_by_key,
    ror_by_id,
    seed,
    epoch_idx,
    train_positive_rors,
    mentions_fn,
    augment=False,
    extra_aliases=None,
    log=None,
    tag="",
):
    rows = []
    missing_cands = 0
    for e in focals_list:
        sup_modes = [m for m in (e.get("supported_modes") or []) if (e["record_id"], int(e["assertion_idx"]), m) in cand_by_key]
        if not sup_modes:
            missing_cands += 1
            continue
        active_modes = select_epoch_modes(sup_modes, epoch_idx)
        per_mode_w = float(e["sample_weight"]) / len(active_modes)
        for m in active_modes:
            crow = cand_by_key[(e["record_id"], int(e["assertion_idx"]), m)]
            tr_row = prepare_training_row(
                e,
                crow,
                m,
                per_mode_w,
                ror_by_id,
                seed=seed + epoch_idx * 1009,
                train_positive_rors=train_positive_rors,
                mentions_fn=mentions_fn,
                extra_aliases=extra_aliases,
            )
            if tr_row is not None:
                if augment:
                    raw_cands = [x for x in extract_cands_from_row(crow) if x in ror_by_id]
                    tr_row = apply_training_augmentations(tr_row, raw_cands, ror_by_id, seed=seed, epoch_idx=epoch_idx)
                rows.append(tr_row)
    if missing_cands and log is not None:
        log(f"warning: {missing_cands} focal assertions lacked cached candidates in {tag} epoch {epoch_idx}")
    return rows


def cmd_train_fold(args):
    import torch

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    fold = args.fold
    fold_dir = os.path.join(args.out_dir, f"fold_{fold}")
    model_dir = os.path.join(fold_dir, "model")
    done_path = os.path.join(fold_dir, "done.json")
    oof_parquet_path = os.path.join(args.out_dir, f"oof_fold_{fold}.parquet")

    if (
        not args.overwrite
        and os.path.exists(done_path)
        and os.path.exists(oof_parquet_path)
        and os.path.exists(os.path.join(model_dir, "head.safetensors"))
    ):
        print(f"Fold {fold} already complete at {done_path}; skipping.", flush=True)
        return

    os.makedirs(fold_dir, exist_ok=True)
    log_path = os.path.join(fold_dir, "train_log.txt")
    logf = open(log_path, "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t0 = time.time()
    dev = torch.device(args.device)
    torch.manual_seed(args.seed + fold)
    rng = random.Random(args.seed + fold)

    ror_by_id, _ = load_ror_registry(args.root_dir)
    blocked_fundrefs = load_all_blocked_fundrefs(args.root_dir)
    card_texts = build_card_texts(ror_by_id, blocked_fundrefs)
    extra_aliases = _load_optional_extra_aliases(args.root_dir, ror_by_id)

    works, focals, cand_by_key = _load_train_inputs(args.root_dir, args.candidates_dir, limit=args.limit)
    extra_paths = list(getattr(args, "extra_works_jsonl", None) or ()) + list(getattr(args, "extra_focal_jsonl", None) or ())
    works, focals, has_extra = _load_extra_works_and_focals(
        args.root_dir,
        extra_paths,
        works,
        focals,
        cand_by_key=cand_by_key,
        blocked_fundrefs=blocked_fundrefs,
        include_candidates=True,
        limit=args.limit,
    )

    pre_quarantined_count = 0
    if getattr(args, "cleaned_manifest", None):
        focals, pre_q, _ = _apply_cleaned_manifest_to_focals(focals, args.cleaned_manifest, has_extra=has_extra)
        pre_quarantined_count = len(pre_q)
    elif has_extra:
        assign_training_blend_weights(focals, has_extra=True)

    rec_to_fold = assign_folds_for_works(works, focal_entries=focals, n_folds=args.n_folds, seed=args.fold_seed)

    train_focals = [e for e in focals if rec_to_fold[e["record_id"]] != fold]
    val_focals = [e for e in focals if rec_to_fold[e["record_id"]] == fold]
    pos_weight = float(getattr(args, "pos_weight", 2.0))
    augment = bool(getattr(args, "augment", True))
    log(
        f"fold {fold}/{args.n_folds}: train_focals={len(train_focals):,}, val_focals={len(val_focals):,}, "
        f"cand_rows={len(cand_by_key):,}, mask_mentions={args.mask_mentions}, pos_weight={pos_weight}, "
        f"augment={augment}, has_extra={has_extra}, "
        f"pre_quarantined_excluded={pre_quarantined_count}, init_model={getattr(args, 'init_model', None)}"
    )

    train_positive_rors = set()
    for e in train_focals:
        train_positive_rors.update(e.get("named_ror_ids") or [])
        train_positive_rors.update(e.get("ror_ids_target_only") or [])

    mentions_fn = build_mention_tester(ror_by_id) if args.mask_mentions else None
    card_id_dropout = args.card_id_dropout if args.mask_mentions else 0.0
    init_model = getattr(args, "init_model", None)
    use_packed = _should_use_packed_training(
        init_model or args.base,
        None if init_model else args.base_revision,
        dev,
        no_packed=getattr(args, "no_packed", False),
    )
    batch_tokens = int(getattr(args, "batch_tokens", 40960))
    log(f"fold {fold}: packed={use_packed}, batch_tokens={batch_tokens}")

    model, tok = load_init_set_model(
        args.base,
        args.base_revision,
        init_model=init_model,
        dev=dev,
        attn_implementation="flash_attention_2" if use_packed else None,
        compile_model=False,
    )
    packer = TrainPacker(
        tok,
        card_texts,
        query_max_tokens=args.query_max_tokens,
        card_max_tokens=args.card_max_tokens,
        max_tokens=args.max_tokens,
        card_id_dropout=card_id_dropout,
        seed=args.seed + fold,
    )

    def build_epoch_rows(epoch_idx):
        return _build_epoch_rows_for_focals(
            train_focals,
            cand_by_key,
            ror_by_id,
            seed=args.seed + fold,
            epoch_idx=epoch_idx,
            train_positive_rors=train_positive_rors,
            mentions_fn=mentions_fn,
            augment=augment,
            extra_aliases=extra_aliases,
            log=log,
            tag=f"fold {fold}",
        )

    train_stats = train_model_epochs(
        model=model,
        packer=packer,
        epoch_builders=build_epoch_rows,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        rng=rng,
        dev=dev,
        log=log,
        tag=f"fold_{fold}",
        log_every=args.log_every,
        pos_weight=pos_weight,
        batch_tokens=batch_tokens,
        packed=use_packed,
    )

    save_stage2_model(
        model=model,
        tok=tok,
        out_model_dir=model_dir,
        base_model=args.base,
        base_revision=args.base_revision,
        query_max_tokens=args.query_max_tokens,
        card_max_tokens=args.card_max_tokens,
        max_tokens=args.max_tokens,
    )

    oof_meta = []
    oof_items = []
    for e in val_focals:
        sup_modes = list(e.get("supported_modes") or [])
        richest_mode = sup_modes[-1] if sup_modes else None
        for m in sup_modes:
            crow = cand_by_key.get((e["record_id"], int(e["assertion_idx"]), m))
            if crow is None:
                continue
            raw_cands = [x for x in extract_cands_from_row(crow) if x in ror_by_id]
            raw_cands = deterministic_shuffle(raw_cands, crow["query_text"], seed=args.seed)
            if m == "funder_string":
                gold = e.get("ror_ids_target_only")
                if gold is None:
                    gold = e.get("named_ror_ids") or []
            else:
                gold = e.get("named_ror_ids") or []
            gold = [g for g in gold if g in ror_by_id]
            raw_set = set(raw_cands)
            missed_gold = sum(1 for g in gold if g not in raw_set)
            oof_items.append((crow["query_text"], raw_cands))
            oof_meta.append({
                "record_id": e["record_id"],
                "assertion_idx": int(e["assertion_idx"]),
                "fold": int(fold),
                "mode": m,
                "is_richest_mode": bool(m == richest_mode),
                "split_origin": e["split_origin"],
                "discrete_split": e["discrete_split"],
                "label_status": e["label_status"],
                "sample_weight": float(e["sample_weight"]),
                "cands": raw_cands,
                "gold_ror_ids": gold,
                "missed_gold": int(missed_gold),
            })

    if (
        not getattr(args, "no_packed", False)
        and dev.type == "cuda"
        and flash_attn_available(dev)
        and getattr(model.enc.config, "model_type", None) == "modernbert"
        and not _is_fa2_encoder(model)
    ):
        del model
        torch.cuda.empty_cache()
        matcher = SetMatcher(model_dir, card_texts, device=args.device, compile=False)
        oof_logits = matcher.scores(
            oof_items, batch_size=max(args.batch_size, 32), batch_tokens=batch_tokens
        )
        del matcher
    else:
        oof_logits = score_oof_rows(
            model, packer, oof_items, dev, batch_size=max(args.batch_size, 32), batch_tokens=batch_tokens
        )

    for meta, z in zip(oof_meta, oof_logits):
        meta["logits"] = [float(v) for v in z]

    import pyarrow as pa

    table = pa.Table.from_pylist(oof_meta)
    _atomic_write_parquet(oof_parquet_path, table, compression="snappy")

    done_payload = {
        "fold": fold,
        "train_focals": len(train_focals),
        "val_focals": len(val_focals),
        "oof_rows": len(oof_meta),
        "pre_quarantined_excluded": pre_quarantined_count,
        "init_model": getattr(args, "init_model", None),
        "train_stats": train_stats,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    _atomic_write_json(done_path, done_payload)
    log(f"Fold {fold} complete in {done_payload['elapsed_seconds']}s; wrote {oof_parquet_path}")
    logf.close()


# ---------------------------------------------------------------------------
# Subcommand 2: audit_and_calibrate (OOF Audit + Sample-Weighted Platt)
# ---------------------------------------------------------------------------

def _fit_platt_lbfgs(zs_arr, ys_arr, ws_arr):
    """Fit `p = sigmoid(a * z + b)` with `a = exp(log_a) > 0` minimizing sample-weighted BCE."""
    if len(zs_arr) == 0:
        return 1.0, 0.0
    try:
        import torch
        import torch.nn.functional as F

        zs = torch.tensor(zs_arr, dtype=torch.float64)
        ys = torch.tensor(ys_arr, dtype=torch.float64)
        ws = torch.tensor(ws_arr, dtype=torch.float64)
        ws = ws / ws.sum().clamp_min(1e-12)
        params = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([params], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            a = torch.exp(params[0].clamp(-4.0, 4.0))
            logits = a * zs + params[1]
            loss = (F.binary_cross_entropy_with_logits(logits, ys, reduction="none") * ws).sum()
            loss.backward()
            return loss

        opt.step(closure)
        a = float(torch.exp(params[0].clamp(-4.0, 4.0)).item())
        b = float(params[1].item())
        return a, b
    except ImportError:
        w = ws_arr / max(float(ws_arr.sum()), 1e-12)

        def _loss(la, bb):
            a_val = math.exp(max(-4.0, min(4.0, la)))
            u_val = a_val * zs_arr + bb
            bce = np.maximum(u_val, 0.0) - u_val * ys_arr + np.log1p(np.exp(-np.abs(u_val)))
            return float(np.sum(w * bce))

        log_a, b = 0.0, 0.0
        cur_loss = _loss(log_a, b)
        for _ in range(100):
            a = math.exp(max(-4.0, min(4.0, log_a)))
            u = a * zs_arr + b
            p = 1.0 / (1.0 + np.exp(-np.clip(u, -40.0, 40.0)))
            diff = p - ys_arr
            g0 = float(np.sum(w * diff * a * zs_arr))
            g1 = float(np.sum(w * diff))
            pq = p * (1.0 - p)
            h00 = float(np.sum(w * pq * (a * zs_arr) ** 2)) + 1e-4
            h01 = float(np.sum(w * pq * a * zs_arr))
            h11 = float(np.sum(w * pq)) + 1e-4
            det = h00 * h11 - h01 * h01
            if det <= 1e-18:
                break
            d0 = (h11 * g0 - h01 * g1) / det
            d1 = (-h01 * g0 + h00 * g1) / det
            step = 1.0
            accepted = False
            while step >= 1e-6:
                cand_la = max(-4.0, min(4.0, log_a - step * d0))
                cand_b = max(-20.0, min(20.0, b - step * d1))
                cand_loss = _loss(cand_la, cand_b)
                if cand_loss <= cur_loss:
                    log_a, b, cur_loss = cand_la, cand_b, cand_loss
                    accepted = True
                    break
                step *= 0.5
            if not accepted or max(abs(step * d0), abs(step * d1)) < 1e-7:
                break
        return math.exp(log_a), b


def _compute_ece10(probs, labels, weights):
    if len(probs) == 0 or float(weights.sum()) <= 0:
        return 0.0
    w_tot = float(weights.sum())
    ece = 0.0
    for k in range(10):
        lo = k * 0.1
        hi = (k + 1) * 0.1
        mask = (probs >= lo) & (probs <= hi if k == 9 else probs < hi)
        if not np.any(mask):
            continue
        wb = float(weights[mask].sum())
        if wb <= 0:
            continue
        avg_p = float(np.sum(weights[mask] * probs[mask]) / wb)
        avg_y = float(np.sum(weights[mask] * labels[mask]) / wb)
        ece += (wb / w_tot) * abs(avg_p - avg_y)
    return ece


def _score_oof_rows_metrics(rows, row_weights, a, b, threshold=0.5, calibration_by_mode=None):
    """Compute sample-weighted ECE-10, log-loss, Exact Match, Micro P/R/F1, and NIL FPR."""
    if not rows:
        return {"n_rows": 0}

    cand_z, cand_u, cand_y, cand_w = [], [], [], []
    exact_sum = 0.0
    tp_sum = 0.0
    pred_sum = 0.0
    gold_sum = 0.0
    nil_w_sum = 0.0
    nil_fp_w_sum = 0.0
    w_tot = 0.0
    missed_tot = 0

    for row, w in zip(rows, row_weights):
        if w <= 0:
            continue
        w_tot += w
        cands = row["cands"]
        logits = row["logits"]
        gold_set = set(row["gold_ror_ids"])
        missed = int(row.get("missed_gold") or 0)
        missed_tot += missed

        row_a, row_b = a, b
        if isinstance(calibration_by_mode, dict):
            sub = calibration_by_mode.get("mode1" if row.get("mode") == "funder_string" else "contextual")
            if isinstance(sub, dict) and "a" in sub and "b" in sub:
                row_a = float(sub["a"])
                row_b = float(sub["b"])

        pred_set = set()
        nc = max(1, len(cands))
        for cand, z in zip(cands, logits):
            zf = float(z)
            p = calibrate_prob(zf, row_a, row_b)
            if p >= threshold:
                pred_set.add(cand)
            cand_z.append(zf)
            cand_u.append(row_a * zf + row_b)
            cand_y.append(1.0 if cand in gold_set else 0.0)
            cand_w.append(w / nc)

        if pred_set == gold_set:
            exact_sum += w
        tp_sum += w * len(pred_set & gold_set)
        pred_sum += w * len(pred_set)
        gold_sum += w * len(gold_set)
        if not gold_set:
            nil_w_sum += w
            if pred_set:
                nil_fp_w_sum += w

    zs = np.array(cand_z, dtype=np.float64)
    us = np.array(cand_u, dtype=np.float64)
    ys = np.array(cand_y, dtype=np.float64)
    cw = np.array(cand_w, dtype=np.float64)
    cw_norm = cw / max(float(cw.sum()), 1e-12)

    p_raw = 1.0 / (1.0 + np.exp(-np.clip(zs, -40.0, 40.0)))
    p_cal = 1.0 / (1.0 + np.exp(-np.clip(us, -40.0, 40.0)))
    eps = 1e-12
    ll_raw = float(-np.sum(cw_norm * (ys * np.log(np.clip(p_raw, eps, 1 - eps)) + (1 - ys) * np.log(np.clip(1 - p_raw, eps, 1 - eps)))))
    ll_cal = float(-np.sum(cw_norm * (ys * np.log(np.clip(p_cal, eps, 1 - eps)) + (1 - ys) * np.log(np.clip(1 - p_cal, eps, 1 - eps)))))
    ece10 = _compute_ece10(p_cal, ys, cw)

    prec = tp_sum / pred_sum if pred_sum > 0 else 1.0
    rec = tp_sum / gold_sum if gold_sum > 0 else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "n_rows": len(rows),
        "weight_sum": round(w_tot, 6),
        "missed_gold_links": missed_tot,
        "ece_10": round(ece10, 6),
        "log_loss_raw": round(ll_raw, 6),
        "log_loss_calibrated": round(ll_cal, 6),
        "exact_set_match": round(exact_sum / max(w_tot, 1e-12), 6),
        "micro_precision": round(prec, 6),
        "micro_recall": round(rec, 6),
        "micro_f1": round(f1, 6),
        "nil_weight_sum": round(nil_w_sum, 6),
        "nil_fpr": round(nil_fp_w_sum / nil_w_sum, 6) if nil_w_sum > 0 else None,
    }


def _collect_platt_arrays(oof_rows, key_to_weight, key_to_n_modes):
    zs, ys, ws = [], [], []
    row_weights = []
    for r in oof_rows:
        key = (r["record_id"], int(r["assertion_idx"]))
        w_assert = key_to_weight.get(key, 0.0)
        k_modes = max(1, key_to_n_modes.get(key, 1))
        w_row = w_assert / k_modes
        row_weights.append(w_row)
        if w_row <= 0:
            continue
        cands = r["cands"]
        logits = r["logits"]
        gold_set = set(r["gold_ror_ids"])
        nc = max(1, len(cands))
        cw = w_row / nc
        for cand, z in zip(cands, logits):
            zs.append(float(z))
            ys.append(1.0 if cand in gold_set else 0.0)
            ws.append(cw)
    return (
        np.array(zs, dtype=np.float64),
        np.array(ys, dtype=np.float64),
        np.array(ws, dtype=np.float64),
        row_weights,
    )


def _is_parent_or_child_2hop(ror_a, ror_b, ror_by_id):
    row_a = ror_by_id.get(ror_a) or {}
    rels = row_a.get("relations") or {}
    for kind in ("parent", "child"):
        for item in rels.get(kind) or []:
            nid = item.get("id")
            if nid == ror_b:
                return kind
            nrow = ror_by_id.get(nid) or {}
            for g_item in (nrow.get("relations") or {}).get(kind) or []:
                if g_item.get("id") == ror_b:
                    return f"2hop_{kind}"
    return None


def cmd_audit_and_calibrate(args):
    import pyarrow.parquet as pq

    t0 = time.time()
    splits_dir = os.path.join(args.root_dir, "data", "splits")
    oof_dir = args.oof_dir or args.out_dir

    focals = read_jsonl_auto(os.path.join(splits_dir, "train_focal_assertions.jsonl.gz"))
    works = read_jsonl_auto(os.path.join(splits_dir, "train_works.jsonl.gz"))
    extra_paths = list(getattr(args, "extra_works_jsonl", None) or ()) + list(getattr(args, "extra_focal_jsonl", None) or ())
    works, focals, has_extra = _load_extra_works_and_focals(
        args.root_dir,
        extra_paths,
        works,
        focals,
        cand_by_key=None,
        include_candidates=False,
    )

    pre_quarantined = set()
    pre_reasons = {}
    if getattr(args, "cleaned_manifest", None):
        focals, pre_quarantined, pre_reasons = _apply_cleaned_manifest_to_focals(
            focals, args.cleaned_manifest, has_extra=has_extra
        )
    elif has_extra:
        assign_training_blend_weights(focals, has_extra=True)

    work_by_id = {w["record_id"]: w for w in works}
    ror_by_id, _ = load_ror_registry(args.root_dir)
    extra_aliases = _load_optional_extra_aliases(
        args.root_dir, ror_by_id, oa_csv_override=getattr(args, "oa_classified_csv", None)
    )

    oof_rows = []
    for f_idx in range(args.n_folds):
        pq_path = os.path.join(oof_dir, f"oof_fold_{f_idx}.parquet")
        if not os.path.exists(pq_path):
            raise FileNotFoundError(f"Missing OOF parquet: {pq_path}")
        oof_rows.extend(pq.read_table(pq_path).to_pylist())

    expected_keys = {(e["record_id"], int(e["assertion_idx"])) for e in focals}
    oof_keys = {(r["record_id"], int(r["assertion_idx"])) for r in oof_rows}
    if not args.allow_partial:
        missing_keys = expected_keys - oof_keys
        extra_keys = oof_keys - expected_keys
        assert not missing_keys, f"OOF coverage incomplete: missing {len(missing_keys)} of {len(expected_keys)} train assertions"
        assert not extra_keys, f"OOF contains unexpected assertions: {len(extra_keys)}"

    modes_by_key = defaultdict(set)
    for r in oof_rows:
        modes_by_key[(r["record_id"], int(r["assertion_idx"]))].add(r["mode"])
    key_to_n_modes = {k: len(ms) for k, ms in modes_by_key.items()}
    key_to_weight_init = {(e["record_id"], int(e["assertion_idx"])): float(e["sample_weight"]) for e in focals}

    real_oof_rows_init = [r for r in oof_rows if r.get("split_origin") != "synthetic_minimal_pair"] or oof_rows
    zs_init, ys_init, ws_init, _ = _collect_platt_arrays(real_oof_rows_init, key_to_weight_init, key_to_n_modes)
    a_init, b_init = _fit_platt_lbfgs(zs_init, ys_init, ws_init)

    underlabel_thresh = getattr(args, "underlabel_prob_threshold", None)
    fn_thresh = getattr(args, "fn_threshold", 0.70)
    if underlabel_thresh is None or (underlabel_thresh == 0.70 and fn_thresh != 0.70):
        underlabel_thresh = fn_thresh

    by_key_best = {}
    mode_rank = {m: i for i, m in enumerate(MODES)}
    for r in oof_rows:
        k = (r["record_id"], int(r["assertion_idx"]))
        prev = by_key_best.get(k)
        if r.get("is_richest_mode"):
            if prev is None or not prev.get("is_richest_mode") or mode_rank.get(r["mode"], -1) > mode_rank.get(prev["mode"], -1):
                by_key_best[k] = r
        elif prev is None or (not prev.get("is_richest_mode") and mode_rank.get(r["mode"], -1) > mode_rank.get(prev["mode"], -1)):
            by_key_best[k] = r
    richest_rows = list(by_key_best.values())

    fp_suspects = {"matched_supplement": [], "master_annotated_diagnostic": []}
    fn_suspects = {"matched_supplement": [], "master_annotated_diagnostic": []}
    missed_from_stage1 = Counter()
    fn_subtype_counts = {"matched_supplement": Counter(), "master_annotated_diagnostic": Counter()}
    quarantined_map = {}

    for r in richest_rows:
        rid = r["record_id"]
        aidx = int(r["assertion_idx"])
        origin = r["split_origin"]
        status = r["label_status"]
        cands = r["cands"]
        logits = r["logits"]
        gold = list(r["gold_ror_ids"])
        gold_set = set(gold)
        prob_by_cand = {c: calibrate_prob(float(z), a_init, b_init) for c, z in zip(cands, logits)}

        work = work_by_id.get(rid) or {}
        assertions = work.get("assertions") or []
        assertion = assertions[aidx] if 0 <= aidx < len(assertions) else {}
        fname = assertion.get("funder_name") or ""

        is_supp_auditable = origin == "matched_supplement" and status in ("silver_registry", "funder_verified")
        bucket = "matched_supplement" if is_supp_auditable else "master_annotated_diagnostic"

        low_p_golds = []
        for g in gold:
            if g not in prob_by_cand:
                missed_from_stage1[bucket] += 1
            elif prob_by_cand[g] < args.fp_threshold:
                low_p_golds.append({
                    "ror_id": g,
                    "ror_name": (ror_by_id.get(g) or {}).get("name"),
                    "p": prob_by_cand[g],
                })
        if low_p_golds:
            low_p_golds.sort(key=lambda x: x["p"])
            item = {
                "record_id": rid,
                "assertion_idx": aidx,
                "split_origin": origin,
                "discrete_split": r["discrete_split"],
                "label_status": status,
                "mode": r["mode"],
                "funder_name": fname,
                "gold_ror_ids": gold,
                "min_gold_p": low_p_golds[0]["p"],
                "low_p_golds": low_p_golds,
                "top_predicted": [
                    {"ror_id": c, "name": (ror_by_id.get(c) or {}).get("name"), "p": p}
                    for c, p in sorted(prob_by_cand.items(), key=lambda kv: -kv[1])[:5]
                ],
            }
            fp_suspects[bucket].append(item)
            if is_supp_auditable:
                quarantined_map[(rid, aidx)] = f"false_positive_p_lt_{args.fp_threshold}"

        if len(gold) >= 1:
            g0 = gold[0]
            high_unlabeled = []
            has_grounded_missing = False
            for c, p in prob_by_cand.items():
                if c in gold_set or p <= underlabel_thresh:
                    continue
                crow_ror = ror_by_id.get(c)
                rel_kind = None
                for g_id in gold:
                    rel_kind = _is_parent_or_child_2hop(g_id, c, ror_by_id)
                    if rel_kind:
                        break
                grounded = bool(
                    crow_ror
                    and is_ror_grounded_in_target(assertion, crow_ror, extra_aliases=extra_aliases.get(c, ()))
                )
                if rel_kind and grounded:
                    subtype = "parent_child_grounded_in_target"
                    has_grounded_missing = True
                elif grounded:
                    subtype = "compound_cofunder_grounded_in_target"
                    has_grounded_missing = True
                else:
                    subtype = "ungrounded_sibling_or_context_confuser"
                fn_subtype_counts[bucket][subtype] += 1
                high_unlabeled.append({
                    "ror_id": c,
                    "ror_name": crow_ror.get("name") if crow_ror else None,
                    "p": p,
                    "relation_to_gold": rel_kind,
                    "grounded_in_target": grounded,
                    "subtype": subtype,
                })
            if high_unlabeled:
                high_unlabeled.sort(key=lambda x: -x["p"])
                item = {
                    "record_id": rid,
                    "assertion_idx": aidx,
                    "split_origin": origin,
                    "discrete_split": r["discrete_split"],
                    "label_status": status,
                    "mode": r["mode"],
                    "funder_name": fname,
                    "gold_ror_id": g0,
                    "gold_ror_ids": gold,
                    "gold_ror_name": (ror_by_id.get(g0) or {}).get("name"),
                    "max_unlabeled_p": high_unlabeled[0]["p"],
                    "has_grounded_missing": has_grounded_missing,
                    "high_p_unlabeled": high_unlabeled,
                }
                fn_suspects[bucket].append(item)
                if is_supp_auditable and has_grounded_missing and (rid, aidx) not in quarantined_map:
                    quarantined_map[(rid, aidx)] = f"missing_cofunder_or_parent_child_p_gt_{underlabel_thresh}"

    cleaned_entries = [
        dict(e)
        for e in focals
        if (e["record_id"], int(e["assertion_idx"])) not in quarantined_map
    ]
    assign_training_blend_weights(cleaned_entries, has_extra=has_extra)
    key_to_weight_clean = {
        (e["record_id"], int(e["assertion_idx"])): float(e["sample_weight"])
        for e in cleaned_entries
    }

    cleaned_oof_rows = [
        r for r in oof_rows if (r["record_id"], int(r["assertion_idx"])) not in quarantined_map
    ]
    real_cleaned_oof_rows = [
        r for r in cleaned_oof_rows if r.get("split_origin") != "synthetic_minimal_pair"
    ] or cleaned_oof_rows
    zs_clean, ys_clean, ws_clean, _ = _collect_platt_arrays(
        real_cleaned_oof_rows, key_to_weight_clean, key_to_n_modes
    )
    a_final, b_final = _fit_platt_lbfgs(zs_clean, ys_clean, ws_clean)

    m1_oof_rows = [r for r in real_cleaned_oof_rows if r["mode"] == "funder_string"]
    if m1_oof_rows:
        zs_m1, ys_m1, ws_m1, _ = _collect_platt_arrays(m1_oof_rows, key_to_weight_clean, key_to_n_modes)
        a_m1, b_m1 = _fit_platt_lbfgs(zs_m1, ys_m1, ws_m1)
    else:
        a_m1, b_m1 = a_final, b_final

    ctx_oof_rows = [r for r in real_cleaned_oof_rows if r["mode"] != "funder_string"]
    if ctx_oof_rows:
        zs_ctx, ys_ctx, ws_ctx, _ = _collect_platt_arrays(ctx_oof_rows, key_to_weight_clean, key_to_n_modes)
        a_ctx, b_ctx = _fit_platt_lbfgs(zs_ctx, ys_ctx, ws_ctx)
    else:
        a_ctx, b_ctx = a_final, b_final

    calibration_by_mode = {
        "mode1": {"a": round(a_m1, 6), "b": round(b_m1, 6)},
        "contextual": {"a": round(a_ctx, 6), "b": round(b_ctx, 6)},
    }

    def _eval_slice(rows_sub, key_weights, cal_by_mode=None):
        rw = [key_weights.get((r["record_id"], int(r["assertion_idx"])), 0.0) / max(1, key_to_n_modes[(r["record_id"], int(r["assertion_idx"]))]) for r in rows_sub]
        return _score_oof_rows_metrics(
            rows_sub,
            rw,
            a_final,
            b_final,
            threshold=args.decision_threshold,
            calibration_by_mode=cal_by_mode,
        )

    master_oof_rows = [r for r in real_cleaned_oof_rows if r["split_origin"] == "master_annotated"]
    cal_metrics_full = _eval_slice(real_cleaned_oof_rows, key_to_weight_clean)
    cal_metrics_full_by_mode = {
        m: _eval_slice([r for r in real_cleaned_oof_rows if r["mode"] == m], key_to_weight_clean)
        for m in MODES
    }
    cal_metrics_mode_cond_full = _eval_slice(
        real_cleaned_oof_rows, key_to_weight_clean, cal_by_mode=calibration_by_mode
    )
    cal_metrics_mode_cond_by_mode = {
        m: _eval_slice(
            [r for r in real_cleaned_oof_rows if r["mode"] == m],
            key_to_weight_clean,
            cal_by_mode=calibration_by_mode,
        )
        for m in MODES
    }
    cal_metrics_master = _eval_slice(master_oof_rows, key_to_weight_clean)
    cal_metrics_master_by_mode = {
        m: _eval_slice([r for r in master_oof_rows if r["mode"] == m], key_to_weight_clean)
        for m in MODES
    }
    cal_metrics_mode_cond_master = _eval_slice(
        master_oof_rows, key_to_weight_clean, cal_by_mode=calibration_by_mode
    )

    fp_supp_sorted = sorted(fp_suspects["matched_supplement"], key=lambda x: x["min_gold_p"])
    fn_supp_sorted = sorted(fn_suspects["matched_supplement"], key=lambda x: -x["max_unlabeled_p"])
    fp_master_sorted = sorted(fp_suspects["master_annotated_diagnostic"], key=lambda x: x["min_gold_p"])
    fn_master_sorted = sorted(fn_suspects["master_annotated_diagnostic"], key=lambda x: -x["max_unlabeled_p"])

    out_audit_json = args.out_audit_json or os.path.join(args.out_dir, "oof_layer3_disagreement_audit.json")
    out_cleaned_manifest = args.out_cleaned_manifest or os.path.join(args.out_dir, "cleaned_train_focal_manifest.json")
    out_platt_json = args.out_platt_json or os.path.join(args.out_dir, "platt_params.json")

    audit_report = {
        "generated_at_epoch": int(time.time()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "total_oof_rows": len(oof_rows),
        "total_focal_assertions": len(expected_keys),
        "oof_covered_focal_assertions": len(oof_keys),
        "initial_platt": {"a": round(a_init, 6), "b": round(b_init, 6)},
        "thresholds": {
            "fp_threshold": args.fp_threshold,
            "fn_threshold": fn_thresh,
            "underlabel_prob_threshold": underlabel_thresh,
            "decision_threshold": args.decision_threshold,
        },
        "disagreement_counts": {
            "matched_supplement": {
                "false_positive_rows": len(fp_supp_sorted),
                "missing_cofunder_or_parent_child_rows": len(fn_supp_sorted),
                "missing_cofunder_subtypes": dict(fn_subtype_counts["matched_supplement"]),
                "missed_gold_from_stage1_pool": missed_from_stage1["matched_supplement"],
                "pre_quarantined_excluded": len(pre_quarantined),
                "total_quarantined_assertions": len(quarantined_map),
                "quarantined_by_reason": dict(Counter(quarantined_map.values())),
            },
            "master_annotated_diagnostic_never_quarantined": {
                "false_positive_rows": len(fp_master_sorted),
                "missing_cofunder_or_parent_child_rows": len(fn_master_sorted),
                "missing_cofunder_subtypes": dict(fn_subtype_counts["master_annotated_diagnostic"]),
                "missed_gold_from_stage1_pool": missed_from_stage1["master_annotated_diagnostic"],
            },
        },
        "cleaned_train_counts": {
            "total_kept": len(cleaned_entries),
            "master_annotated_kept": sum(1 for e in cleaned_entries if e["split_origin"] == "master_annotated"),
            "real_mined_kept": sum(1 for e in cleaned_entries if e["split_origin"] in _REAL_MINED_ORIGINS),
            "matched_supplement_kept": sum(1 for e in cleaned_entries if e["split_origin"] == "matched_supplement"),
            "synthetic_minimal_pair_kept": sum(1 for e in cleaned_entries if e["split_origin"] == "synthetic_minimal_pair"),
            "weight_sum_master": round(sum(e["sample_weight"] for e in cleaned_entries if e["split_origin"] == "master_annotated"), 6),
            "weight_sum_real_mined": round(sum(e["sample_weight"] for e in cleaned_entries if e["split_origin"] in _REAL_MINED_ORIGINS), 6),
            "weight_sum_supplement": round(sum(e["sample_weight"] for e in cleaned_entries if e["split_origin"] == "matched_supplement"), 6),
            "weight_sum_synthetic_minimal_pair": round(sum(e["sample_weight"] for e in cleaned_entries if e["split_origin"] == "synthetic_minimal_pair"), 6),
        },
        "final_platt_calibration": {
            "a": round(a_final, 6),
            "b": round(b_final, 6),
            "calibration_by_mode": calibration_by_mode,
            "threshold": args.decision_threshold,
            "platt_excluded_synthetic_minimal_pair_rows": len(cleaned_oof_rows) - len(real_cleaned_oof_rows),
            "cleaned_sample_weighted_oof": cal_metrics_full,
            "cleaned_sample_weighted_oof_by_mode": cal_metrics_full_by_mode,
            "mode_conditioned_sample_weighted_oof": cal_metrics_mode_cond_full,
            "mode_conditioned_sample_weighted_oof_by_mode": cal_metrics_mode_cond_by_mode,
            "master_annotated_oof_slice": cal_metrics_master,
            "master_annotated_oof_slice_by_mode": cal_metrics_master_by_mode,
            "mode_conditioned_master_annotated_oof_slice": cal_metrics_mode_cond_master,
        },
        "top_50_matched_supplement_false_positive_suspects": fp_supp_sorted[:50],
        "top_50_matched_supplement_missing_cofunder_suspects": fn_supp_sorted[:50],
        "top_50_master_annotated_false_positive_diagnostic": fp_master_sorted[:50],
        "top_50_master_annotated_missing_cofunder_diagnostic": fn_master_sorted[:50],
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_audit_json)), exist_ok=True)
    with open(out_audit_json, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2, ensure_ascii=False)

    all_quarantine_reasons = dict(pre_reasons)
    all_quarantine_reasons.update(quarantined_map)
    manifest_payload = {
        "quarantined_count": len(all_quarantine_reasons),
        "quarantined_keys": [[k[0], k[1]] for k in sorted(all_quarantine_reasons)],
        "quarantine_reasons": {f"{k[0]}::{k[1]}": v for k, v in sorted(all_quarantine_reasons.items())},
        "renormalized_weights": {
            f"{k[0]}::{k[1]}": w for k, w in sorted(key_to_weight_clean.items())
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_cleaned_manifest)), exist_ok=True)
    with open(out_cleaned_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest_payload, f, indent=2)

    platt_payload = {
        "a": round(a_final, 6),
        "b": round(b_final, 6),
        "calibration_by_mode": calibration_by_mode,
        "threshold": args.decision_threshold,
        "a_init": round(a_init, 6),
        "b_init": round(b_init, 6),
        "cleaned_sample_weighted_oof": cal_metrics_full,
        "mode_conditioned_sample_weighted_oof": cal_metrics_mode_cond_full,
        "master_annotated_oof_slice": cal_metrics_master,
        "mode_conditioned_master_annotated_oof_slice": cal_metrics_mode_cond_master,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_platt_json)), exist_ok=True)
    with open(out_platt_json, "w", encoding="utf-8") as f:
        json.dump(platt_payload, f, indent=2)

    print(
        f"Audit complete: quarantined {len(quarantined_map)} matched_supplement assertions. "
        f"Platt: a={a_final:.4f}, b={b_final:.4f}. Wrote {out_audit_json}"
    )


# ---------------------------------------------------------------------------
# Subcommand 3: train_final
# ---------------------------------------------------------------------------

def cmd_train_final(args):
    import torch

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    final_dir = os.path.join(args.out_dir, "final_model")
    done_path = os.path.join(final_dir, "done.json")
    if not args.overwrite and os.path.exists(done_path) and os.path.exists(os.path.join(final_dir, "head.safetensors")):
        print(f"Final model already complete at {final_dir}; skipping.", flush=True)
        return

    os.makedirs(final_dir, exist_ok=True)
    logf = open(os.path.join(args.out_dir, "train_final_log.txt"), "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t0 = time.time()
    cleaned_manifest_path = args.cleaned_manifest or os.path.join(args.out_dir, "cleaned_train_focal_manifest.json")
    platt_path = args.platt_json or os.path.join(args.out_dir, "platt_params.json")

    with open(cleaned_manifest_path, encoding="utf-8") as f:
        cleaned_manifest = json.load(f)
    with open(platt_path, encoding="utf-8") as f:
        platt = json.load(f)

    quarantined = parse_quarantined_keys(cleaned_manifest)
    renorm_weights = cleaned_manifest.get("renormalized_weights") or {} if isinstance(cleaned_manifest, dict) else {}

    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    ror_by_id, _ = load_ror_registry(args.root_dir)
    blocked_fundrefs = load_all_blocked_fundrefs(args.root_dir)
    card_texts = build_card_texts(ror_by_id, blocked_fundrefs)
    extra_aliases = _load_optional_extra_aliases(args.root_dir, ror_by_id)

    works, focals, cand_by_key = _load_train_inputs(args.root_dir, args.candidates_dir, limit=args.limit)
    extra_paths = list(getattr(args, "extra_works_jsonl", None) or ()) + list(getattr(args, "extra_focal_jsonl", None) or ())
    works, focals, has_extra = _load_extra_works_and_focals(
        args.root_dir,
        extra_paths,
        works,
        focals,
        cand_by_key=cand_by_key,
        blocked_fundrefs=blocked_fundrefs,
        include_candidates=True,
        limit=args.limit,
    )

    cleaned_focals = []
    missing_weight = False
    for e in focals:
        k = (e["record_id"], int(e["assertion_idx"]))
        if k in quarantined:
            continue
        ecopy = dict(e)
        wkey = f"{k[0]}::{k[1]}"
        if wkey in renorm_weights:
            ecopy["sample_weight"] = float(renorm_weights[wkey])
        else:
            missing_weight = True
        cleaned_focals.append(ecopy)

    if not renorm_weights or (has_extra and missing_weight):
        assign_training_blend_weights(cleaned_focals, has_extra=has_extra)

    train_positive_rors = set()
    for e in cleaned_focals:
        train_positive_rors.update(e.get("named_ror_ids") or [])
        train_positive_rors.update(e.get("ror_ids_target_only") or [])

    mentions_fn = build_mention_tester(ror_by_id) if args.mask_mentions else None
    card_id_dropout = args.card_id_dropout if args.mask_mentions else 0.0

    init_model = getattr(args, "init_model", None)
    pos_weight = float(getattr(args, "pos_weight", 2.0))
    augment = bool(getattr(args, "augment", True))
    use_packed = _should_use_packed_training(
        init_model or args.base,
        None if init_model else args.base_revision,
        dev,
        no_packed=getattr(args, "no_packed", False),
    )
    batch_tokens = int(getattr(args, "batch_tokens", 40960))
    model, tok = load_init_set_model(
        args.base,
        args.base_revision,
        init_model=init_model,
        dev=dev,
        attn_implementation="flash_attention_2" if use_packed else None,
        compile_model=False,
    )
    packer = TrainPacker(
        tok,
        card_texts,
        query_max_tokens=args.query_max_tokens,
        card_max_tokens=args.card_max_tokens,
        max_tokens=args.max_tokens,
        card_id_dropout=card_id_dropout,
        seed=args.seed,
    )

    log(
        f"train_final: {len(cleaned_focals):,} cleaned focal assertions (excluded {len(quarantined):,} quarantined), "
        f"Platt a={platt['a']}, b={platt['b']}, mask_mentions={args.mask_mentions}, pos_weight={pos_weight}, "
        f"augment={augment}, has_extra={has_extra}, init_model={init_model}, "
        f"packed={use_packed}, batch_tokens={batch_tokens}"
    )

    def build_epoch_rows(epoch_idx):
        return _build_epoch_rows_for_focals(
            cleaned_focals,
            cand_by_key,
            ror_by_id,
            seed=args.seed,
            epoch_idx=epoch_idx,
            train_positive_rors=train_positive_rors,
            mentions_fn=mentions_fn,
            augment=augment,
            extra_aliases=extra_aliases,
            log=log,
            tag="final",
        )

    train_stats = train_model_epochs(
        model=model,
        packer=packer,
        epoch_builders=build_epoch_rows,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        rng=rng,
        dev=dev,
        log=log,
        tag="final",
        log_every=args.log_every,
        pos_weight=pos_weight,
        batch_tokens=batch_tokens,
        packed=use_packed,
    )

    save_stage2_model(
        model=model,
        tok=tok,
        out_model_dir=final_dir,
        base_model=args.base,
        base_revision=args.base_revision,
        query_max_tokens=args.query_max_tokens,
        card_max_tokens=args.card_max_tokens,
        max_tokens=args.max_tokens,
        calibration={"a": platt["a"], "b": platt["b"]},
        threshold=platt.get("threshold", 0.5),
        calibration_by_mode=platt.get("calibration_by_mode"),
    )

    done_payload = {
        "cleaned_focals": len(cleaned_focals),
        "quarantined_excluded": len(quarantined),
        "init_model": init_model,
        "pos_weight": pos_weight,
        "augment": augment,
        "platt": {
            "a": platt["a"],
            "b": platt["b"],
            "calibration_by_mode": platt.get("calibration_by_mode"),
            "threshold": platt.get("threshold", 0.5),
        },
        "train_stats": train_stats,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    _atomic_write_json(done_path, done_payload)
    log(f"Final model saved to {final_dir} in {done_payload['elapsed_seconds']}s.")
    logf.close()


# ---------------------------------------------------------------------------
# Subcommand 4: pretrain_stage2a (Distillation + Synthetic Non-Latin Warmup)
# ---------------------------------------------------------------------------

def cmd_pretrain_stage2a(args):
    import torch

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    stage2a_model_dir = os.path.join(args.out_dir, "stage2a_model")
    summary_path = os.path.join(args.out_dir, "stage2a_summary.json")
    if (
        not args.overwrite
        and os.path.exists(summary_path)
        and os.path.exists(os.path.join(stage2a_model_dir, "head.safetensors"))
    ):
        print(f"Stage 2A model already complete at {stage2a_model_dir}; skipping.", flush=True)
        return

    os.makedirs(stage2a_model_dir, exist_ok=True)
    logf = open(os.path.join(args.out_dir, "train_stage2a_log.txt"), "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t0 = time.time()
    try:
        dev = torch.device(args.device)
        torch.manual_seed(args.seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        rng = random.Random(args.seed)

        ror_by_id, _ = load_ror_registry(args.root_dir)
        blocked_fundrefs = load_all_blocked_fundrefs(args.root_dir)
        card_texts = build_card_texts(ror_by_id, blocked_fundrefs)

        pretrain_rows, row_stats = load_stage2a_pretrain_rows(
            args.pretrain_rows,
            ror_by_id=ror_by_id,
            limit=args.limit,
        )
        if not pretrain_rows:
            raise RuntimeError(f"No valid Stage-2A pretraining rows loaded from {args.pretrain_rows}")

        init_model = getattr(args, "init_model", None)
        pos_weight = float(getattr(args, "pos_weight", 1.0))
        use_packed = _should_use_packed_training(
            init_model or args.base,
            None if init_model else args.base_revision,
            dev,
            no_packed=getattr(args, "no_packed", False),
        )
        batch_tokens = int(getattr(args, "batch_tokens", 40960))
        log(
            f"pretrain_stage2a: loaded {len(pretrain_rows):,} rows from {args.pretrain_rows} "
            f"(init_model={init_model}, pos_weight={pos_weight}, packed={use_packed}, "
            f"batch_tokens={batch_tokens}, "
            f"sources={row_stats['source_counts']}, weight_sums={row_stats['weight_sum_by_source']})"
        )

        model, tok = load_init_set_model(
            args.base,
            args.base_revision,
            init_model=init_model,
            dev=dev,
            attn_implementation="flash_attention_2" if use_packed else None,
            compile_model=False,
        )
        packer = TrainPacker(
            tok,
            card_texts,
            query_max_tokens=args.query_max_tokens,
            card_max_tokens=args.card_max_tokens,
            max_tokens=args.max_tokens,
            card_id_dropout=args.card_id_dropout,
            seed=args.seed,
        )

        train_stats = train_model_epochs(
            model=model,
            packer=packer,
            epoch_builders=lambda _ep: pretrain_rows,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            rng=rng,
            dev=dev,
            log=log,
            tag="stage2a",
            log_every=args.log_every,
            pos_weight=pos_weight,
            batch_tokens=batch_tokens,
            packed=use_packed,
        )

        save_stage2_model(
            model=model,
            tok=tok,
            out_model_dir=stage2a_model_dir,
            base_model=args.base,
            base_revision=args.base_revision,
            query_max_tokens=args.query_max_tokens,
            card_max_tokens=args.card_max_tokens,
            max_tokens=args.max_tokens,
        )

        summary = {
            "base_model": args.base,
            "base_revision": args.base_revision,
            "init_model": init_model,
            "pretrain_rows_path": args.pretrain_rows,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "pos_weight": pos_weight,
            "card_id_dropout": args.card_id_dropout,
            "query_max_tokens": args.query_max_tokens,
            "card_max_tokens": args.card_max_tokens,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "row_stats": row_stats,
            "train_stats": train_stats,
            "model_dir": stage2a_model_dir,
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        _atomic_write_json(summary_path, summary)
        log(f"Stage 2A pretraining complete in {summary['elapsed_seconds']}s; saved {stage2a_model_dir}")
    finally:
        logf.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_train_args(p, root_default):
    p.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    p.add_argument("--candidates-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--base", "--base-model", dest="base", default=DEFAULT_BASE_MODEL)
    p.add_argument("--base-revision", default=DEFAULT_BASE_REVISION)
    p.add_argument("--init-model", default=None)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--batch-tokens", type=int, default=40960)
    p.add_argument("--no-packed", action="store_true")
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--pos-weight", type=float, default=2.0)
    p.add_argument("--mask-mentions", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--card-id-dropout", type=float, default=0.75)
    p.add_argument("--query-max-tokens", type=int, default=384)
    p.add_argument("--card-max-tokens", type=int, default=96)
    p.add_argument("--max-tokens", type=int, default=4992)
    p.add_argument("--extra-works-jsonl", action="extend", nargs="+", default=None)
    p.add_argument("--extra-focal-jsonl", action="extend", nargs="+", default=None)
    p.add_argument("--seed", type=int, default=1363)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--overwrite", action="store_true")


def build_parser():
    root_default = default_root_dir()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_2a = sub.add_parser("pretrain_stage2a", help="Stage 2A warmup pretraining on continuous teacher + synthetic rows.")
    p_2a.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    p_2a.add_argument("--pretrain-rows", required=True)
    p_2a.add_argument("--out-dir", required=True)
    p_2a.add_argument("--base", "--base-model", dest="base", default=DEFAULT_BASE_MODEL)
    p_2a.add_argument("--base-revision", default=DEFAULT_BASE_REVISION)
    p_2a.add_argument("--init-model", default=None)
    p_2a.add_argument("--epochs", type=int, default=1)
    p_2a.add_argument("--batch-size", type=int, default=16)
    p_2a.add_argument("--batch-tokens", type=int, default=40960)
    p_2a.add_argument("--no-packed", action="store_true")
    p_2a.add_argument("--lr", type=float, default=2e-5)
    p_2a.add_argument("--weight-decay", type=float, default=0.01)
    p_2a.add_argument("--pos-weight", type=float, default=1.0)
    p_2a.add_argument("--card-id-dropout", type=float, default=0.3)
    p_2a.add_argument("--query-max-tokens", type=int, default=384)
    p_2a.add_argument("--card-max-tokens", type=int, default=96)
    p_2a.add_argument("--max-tokens", type=int, default=4992)
    p_2a.add_argument("--seed", type=int, default=1363)
    p_2a.add_argument("--device", default="cuda")
    p_2a.add_argument("--limit", type=int, default=0)
    p_2a.add_argument("--log-every", type=int, default=200)
    p_2a.add_argument("--overwrite", action="store_true")
    p_2a.set_defaults(func=cmd_pretrain_stage2a)

    p_fold = sub.add_parser("train_fold", help="Train one CV fold and save OOF logits parquet.")
    _add_train_args(p_fold, root_default)
    p_fold.add_argument("--fold", type=int, required=True)
    p_fold.add_argument("--n-folds", type=int, default=5)
    p_fold.add_argument("--fold-seed", default="20261204")
    p_fold.add_argument("--cleaned-manifest", default=None)
    p_fold.set_defaults(func=cmd_train_fold)

    p_audit = sub.add_parser("audit_and_calibrate", help="Run OOF disagreement audit and sample-weighted Platt scaling.")
    p_audit.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    p_audit.add_argument("--out-dir", required=True)
    p_audit.add_argument("--oof-dir", default=None)
    p_audit.add_argument("--n-folds", type=int, default=5)
    p_audit.add_argument("--cleaned-manifest", default=None)
    p_audit.add_argument("--extra-works-jsonl", action="extend", nargs="+", default=None)
    p_audit.add_argument("--extra-focal-jsonl", action="extend", nargs="+", default=None)
    p_audit.add_argument("--out-audit-json", default=None)
    p_audit.add_argument("--out-cleaned-manifest", default=None)
    p_audit.add_argument("--out-platt-json", default=None)
    p_audit.add_argument("--fp-threshold", type=float, default=0.05)
    p_audit.add_argument("--fn-threshold", type=float, default=0.70)
    p_audit.add_argument("--underlabel-prob-threshold", type=float, default=0.70)
    p_audit.add_argument("--decision-threshold", type=float, default=0.5)
    p_audit.add_argument("--oa-classified-csv", default=None)
    p_audit.add_argument("--allow-partial", action="store_true")
    p_audit.set_defaults(func=cmd_audit_and_calibrate)

    p_final = sub.add_parser("train_final", help="Train final Stage 2 model on cleaned train split.")
    _add_train_args(p_final, root_default)
    p_final.add_argument("--cleaned-manifest", default=None)
    p_final.add_argument("--platt-json", default=None)
    p_final.set_defaults(func=cmd_train_final)
    return ap


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
