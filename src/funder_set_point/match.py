"""Match funder assertions to ROR records. The retriever and lexical index generate candidates,
and the packed set model selects the records that each assertion names.

    python -m funder_set_point.match run --input queries.jsonl --records dataset/data/ror_records \\
        --lookups dataset/data/lookups \\
        --retriever adambuttrick/funder-set-point-retriever-e5-base \\
        --set-model adambuttrick/funder-set-point-set-model-mmbert-base \\
        --record-vectors ror_vectors.pt --out answers.jsonl

Modes:
  candidates  Writes `{id, query, candidates}`: dense top `--dense-k`, merged with lexical/heuristic
              candidates up to `--cap`, in a fixed random order for each query.
  answer      Reads candidate rows (`--input`) and writes `{id, ror_ids, p}` for candidates with `p >= threshold`.
  run         Generates candidates, then runs the set model.
  retriever   Builds or verifies `--record-vectors` atomically and exits without loading the set model.

`--input` accepts `.txt` (one funder string per line), flat or structured query `.jsonl`/`.jsonl.gz`,
or canonical work-record `.jsonl`/`.jsonl.gz` (`{record_id, assertions: [...]}`). Input streams in
chunks of `--chunk-size` rows and flushes/fsyncs each chunk to `--out`. `--resume` truncates any
incomplete trailing line of `--out` and processes the remaining input items.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import contextlib
import gc
import gzip
import hashlib
import inspect
import io
import itertools
import json
import multiprocessing as mp
import os
import random
import re
import sys
import threading
import time
import uuid

from funder_set_point.data_loader import (
    ModeIsolatedCandidateGenerator,
    _is_blocked_fundref_aid,
    format_compact_ror_card,
    load_all_blocked_fundref_ids,
    serialize_mode_query,
)
from funder_set_point.hub_set_model import SetMatcher, format_query
from funder_set_point.records import default_root_dir, resolve_ror
from funder_set_point.serialize import UPSTREAM_ID_ASSERTION_SOURCES, best_available_mode

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


def _dumps_line(row: dict) -> str:
    if _orjson is not None:
        return _orjson.dumps(row).decode("utf-8") + "\n"
    return json.dumps(row, ensure_ascii=False) + "\n"


DEFAULT_RETRIEVER_REPO = "adambuttrick/funder-set-point-retriever-e5-base"
DEFAULT_SET_MODEL_REPO = "adambuttrick/funder-set-point-set-model-mmbert-base"

_FORK_CAND_GENS: dict[str, ModeIsolatedCandidateGenerator] = {}
_WORKER_CAND_GEN: ModeIsolatedCandidateGenerator | None = None
_WORKER_TWO_PHASE: bool = False


def _supports_two_phase(cand_gen) -> bool:
    fn = getattr(cand_gen, "generate_lexical_and_heuristic_candidates", None)
    if fn is None:
        return False
    try:
        return "phase" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _can_use_fork() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_initialized():
                return False
        except Exception:
            pass
    return True


def _init_lex_worker(
    fork_key: str | None,
    root_dir: str,
    records_dir: str,
    lookups_dir: str | None,
    blocked_fundrefs: frozenset[str],
    parent_sys_path: list[str] | None = None,
) -> None:
    global _WORKER_CAND_GEN, _WORKER_TWO_PHASE
    os.environ["OMP_NUM_THREADS"] = "1"
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        with contextlib.suppress(Exception):
            torch_mod.set_num_threads(1)
    if parent_sys_path:
        for p in reversed(parent_sys_path):
            if p and p not in sys.path:
                sys.path.insert(0, p)
    if fork_key is not None and fork_key in _FORK_CAND_GENS:
        _WORKER_CAND_GEN = _FORK_CAND_GENS[fork_key]
    else:
        _WORKER_CAND_GEN = ModeIsolatedCandidateGenerator(
            root_dir=root_dir,
            blocked_fundrefs=blocked_fundrefs,
            records_dir=records_dir,
            lookups_dir=lookups_dir,
        )
    _WORKER_TWO_PHASE = _supports_two_phase(_WORKER_CAND_GEN)


def _run_lex_worker(task: tuple[dict, int, str, int]) -> list[str]:
    san_rec, san_idx, mode, cap = task
    assert _WORKER_CAND_GEN is not None
    if _WORKER_TWO_PHASE:
        return _WORKER_CAND_GEN.generate_lexical_and_heuristic_candidates(
            san_rec,
            san_idx,
            mode,
            cap=cap,
            sanitized=(san_rec, san_idx),
            phase="head",
        )
    return _WORKER_CAND_GEN.generate_lexical_and_heuristic_candidates(
        san_rec,
        san_idx,
        mode,
        cap=cap,
        sanitized=(san_rec, san_idx),
    )


def _run_lex_tail_worker(
    task: tuple[dict, int, str, int, frozenset[str], int, list[str]],
) -> list[str]:
    san_rec, san_idx, mode, cap, exclude_resolved_ids, needed_new, seed_ordered = task
    assert _WORKER_CAND_GEN is not None
    return _WORKER_CAND_GEN.generate_lexical_and_heuristic_candidates(
        san_rec,
        san_idx,
        mode,
        cap=cap,
        sanitized=(san_rec, san_idx),
        exclude_resolved_ids=exclude_resolved_ids,
        needed_new=needed_new,
        phase="tail",
        seed_ordered=seed_ordered,
    )

_TARGET_SECTION_RE = re.compile(r"\[TARGET\]\s*(.*?)(?=\s+\[(?:SIBLINGS|WORK|STATEMENT)\]|$)", re.S)
_STRUCTURED_QUERY_FIELDS = (
    "name",
    "funder_name",
    "scheme",
    "funding_scheme",
    "award_ids",
    "award_title",
    "siblings",
    "work_countries",
    "work_affiliations",
    "work_affiliation_rors",
    "work_language",
    "work_type",
    "work_venue",
    "work_title",
    "funding_statement",
)


def _open_text(path: str, mode: str = "r"):
    if not path.endswith(".gz"):
        return open(path, mode, encoding="utf-8")
    if mode == "r":
        return gzip.open(path, "rt", encoding="utf-8")
    return io.TextIOWrapper(gzip.GzipFile(path, mode + "b", mtime=0), encoding="utf-8")


def _complete_rows(path: str) -> int:
    """Truncate an incomplete trailing line without newline and return complete line count."""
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


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _extract_target_name(query_text: str) -> str:
    m = _TARGET_SECTION_RE.search(query_text or "")
    seg = m.group(1) if m else (query_text or "")
    m_name = re.search(r"(?:^|\s)name:\s*(.*?)(?=\s*;\s*(?:id|scheme|award|title):|$)", seg, re.S)
    if m_name:
        return " ".join(m_name.group(1).split())
    seg = re.sub(r"\b(?:name|id|scheme|award|title):\s*", " ", seg)
    return " ".join(seg.split())


def _as_str_list(val) -> list[str]:
    if not val:
        return []
    if isinstance(val, str):
        s = " ".join(val.split())
        return [s] if s else []
    out = []
    for item in val:
        if item is None:
            continue
        s = " ".join(str(item).split())
        if s and s not in out:
            out.append(s)
    return out


def _siblings_to_assertions(siblings) -> list[dict]:
    if not siblings:
        return []
    items = [siblings] if isinstance(siblings, (str, dict)) else siblings
    out = []
    for idx, item in enumerate(items, 1):
        if isinstance(item, dict):
            raw_ids = item.get("asserted_funder_ids")
            if raw_ids is None:
                raw_ids = item.get("ids") if item.get("ids") is not None else item.get("id")
            if isinstance(raw_ids, (str, dict)):
                raw_ids = [raw_ids]
            norm_ids = []
            for entry in raw_ids or ():
                if isinstance(entry, dict):
                    norm_ids.append(entry)
                else:
                    s = str(entry).strip()
                    if ":" in s:
                        kind, val = s.split(":", 1)
                        norm_ids.append({"type": kind.strip(), "id": val.strip(), "asserted_by": "publisher"})
                    elif s:
                        norm_ids.append({"type": "id", "id": s, "asserted_by": "publisher"})
            out.append({
                "assertion_idx": idx,
                "funder_name": item.get("funder_name") or item.get("name") or "",
                "asserted_funder_ids": norm_ids,
                "funding_scheme": _as_str_list(item.get("funding_scheme") or item.get("scheme")),
                "award_ids": _as_str_list(item.get("award_ids") or item.get("award")),
                "award_title": _as_str_list(item.get("award_title") or item.get("title")),
            })
        else:
            s = " ".join(str(item).split())
            if s:
                out.append({
                    "assertion_idx": idx,
                    "funder_name": s,
                    "asserted_funder_ids": [],
                    "funding_scheme": [],
                    "award_ids": [],
                    "award_title": [],
                })
    return out


def _structured_row_to_record(row: dict, item_id: str) -> dict:
    name = row.get("name") if row.get("name") is not None else (row.get("funder_name") or "")
    scheme = row.get("scheme") if row.get("scheme") is not None else row.get("funding_scheme")
    focal_assertion = {
        "assertion_idx": 0,
        "funder_name": name,
        "asserted_funder_ids": list(row.get("asserted_funder_ids") or ()),
        "funding_scheme": _as_str_list(scheme),
        "award_ids": _as_str_list(row.get("award_ids")),
        "award_title": _as_str_list(row.get("award_title")),
    }
    siblings = _siblings_to_assertions(row.get("siblings"))
    wc = {}
    if row.get("work_countries"):
        wc["affiliation_countries"] = _as_str_list(row.get("work_countries"))
    if row.get("work_affiliation_rors"):
        wc["affiliation_rors"] = _as_str_list(row.get("work_affiliation_rors"))
    if row.get("work_affiliations"):
        wc["affiliation_strings"] = _as_str_list(row.get("work_affiliations"))
    if row.get("work_language"):
        wc["language"] = row.get("work_language")
    if row.get("work_type"):
        wc["resource_type"] = row.get("work_type")
    if row.get("work_venue"):
        wc["venue"] = row.get("work_venue")
    if row.get("work_title"):
        wc["title"] = row.get("work_title")
    return {
        "record_id": item_id,
        "assertions": [focal_assertion] + siblings,
        "work_context": wc or None,
        "funding_statement": row.get("funding_statement"),
    }


class _CanonicalNormItem(tuple):
    """5-tuple `(id, query_text, record, focal_idx, mode)` whose `query_text` already matches `serialize_query`."""

    __slots__ = ()


def _normalize_item(item, idx: int, blocked_fundrefs: frozenset[str], text_field: str = "text", id_field: str = "id"):
    """Normalize a string, flat/structured query dict, or work dict into `(id, query_text, record, focal_idx, mode)` items."""
    if isinstance(item, str):
        raw_text = item.rstrip("\r\n")
        is_preformatted = raw_text.startswith("[TARGET]")
        q_text = raw_text if is_preformatted else format_query(raw_text)
        f_name = _extract_target_name(raw_text) if is_preformatted else raw_text
        rec = {
            "record_id": str(idx),
            "assertions": [{"assertion_idx": 0, "funder_name": f_name}],
        }
        tup = (str(idx), q_text, rec, 0, "funder_string")
        return [_CanonicalNormItem(tup) if (not is_preformatted and q_text) else tup]

    if not isinstance(item, dict):
        raise TypeError(f"Unsupported input item type: {type(item).__name__}")

    if isinstance(item.get("assertions"), list):
        rec_id = str(item.get("record_id") or item.get(id_field) or idx)
        out = []
        for a_idx, assn in enumerate(item["assertions"]):
            mode = best_available_mode(item, focal_idx=a_idx)
            q_text = serialize_mode_query(item, a_idx, mode, blocked_fundrefs=blocked_fundrefs)
            q_canon = bool(q_text)
            if not q_text:
                fn = " ".join(str((assn or {}).get("funder_name") or "").split())
                q_text = format_query(fn) if fn else ""
            tup = (f"{rec_id}:{a_idx}", q_text, item, a_idx, mode)
            out.append(_CanonicalNormItem(tup) if q_canon else tup)
        return out

    item_id = str(item.get(id_field) if item.get(id_field) is not None else (item.get("record_id") or idx))
    raw_text = item.get(text_field)
    if raw_text is not None and not any(k in item for k in _STRUCTURED_QUERY_FIELDS):
        s_text = str(raw_text)
        is_preformatted = s_text.startswith("[TARGET]")
        q_text = s_text if is_preformatted else format_query(s_text)
        f_name = _extract_target_name(s_text) if is_preformatted else s_text
        rec = {
            "record_id": item_id,
            "assertions": [{"assertion_idx": 0, "funder_name": f_name}],
        }
        tup = (item_id, q_text, rec, 0, "funder_string")
        return [_CanonicalNormItem(tup) if (not is_preformatted and q_text) else tup]

    if any(k in item for k in _STRUCTURED_QUERY_FIELDS):
        name = item.get("name") if item.get("name") is not None else (item.get("funder_name") or "")
        scheme = item.get("scheme") if item.get("scheme") is not None else item.get("funding_scheme")
        q_text = format_query(
            name=name,
            scheme=scheme,
            award_ids=item.get("award_ids"),
            award_title=item.get("award_title"),
            siblings=item.get("siblings"),
            work_countries=item.get("work_countries"),
            work_affiliations=item.get("work_affiliations"),
            work_title=item.get("work_title"),
            funding_statement=item.get("funding_statement"),
            work_affiliation_rors=item.get("work_affiliation_rors"),
            work_language=item.get("work_language"),
            work_type=item.get("work_type"),
            work_venue=item.get("work_venue"),
        )
        rec = _structured_row_to_record(item, item_id)
        mode = best_available_mode(rec, focal_idx=0)
        return [(item_id, q_text, rec, 0, mode)]

    raise ValueError(f"Unrecognized query row keys at index {idx}: {sorted(item.keys())}")


def _cache_key(
    it: tuple[str, str, dict, int, str],
    blocked_fundrefs: frozenset[str] = frozenset(),
) -> tuple:
    _, q_text, rec, fidx, mode = it
    if mode in ("work_metadata", "statement_and_assertions"):
        wc = rec.get("work_context") or {}
        arors = tuple(wc.get("affiliation_rors") or ())
        # format_work_context truncates q_text at 8 countries and 3 affiliations, while candidates.py reads all.
        extra_ccs = tuple(wc.get("affiliation_countries") or ())[8:]
        extra_affils = tuple(str(s) for s in tuple(wc.get("affiliation_strings") or ())[3:])
    else:
        arors = ()
        extra_ccs = ()
        extra_affils = ()
    if mode in ("assertion_set", "work_metadata", "statement_and_assertions"):
        sib_ids = tuple(
            (str(aid.get("type") or "").strip().lower(), str(aid.get("id")).strip())
            for j, a in enumerate(rec.get("assertions") or ())
            if j != fidx
            for aid in ((a or {}).get("asserted_funder_ids") or ())
            if isinstance(aid, dict)
            and aid.get("id")
            and str(aid.get("asserted_by") or "").strip().lower() in UPSTREAM_ID_ASSERTION_SOURCES
            and not _is_blocked_fundref_aid(aid, blocked_fundrefs)
        )
    else:
        sib_ids = ()
    return (q_text, mode, arors, extra_ccs, extra_affils, sib_ids)


class _SkipKeysView:
    """Read-only membership view over a frozen LRU dict, its keys due for eviction, and in-flight keys."""

    __slots__ = ("_lru", "_evicted", "_in_flight")

    def __init__(self, lru, evicted, in_flight):
        self._lru = lru
        self._evicted = evicted
        self._in_flight = in_flight

    def __contains__(self, key) -> bool:
        if self._in_flight and key in self._in_flight:
            return True
        if self._lru is not None and key in self._lru:
            return not self._evicted or key not in self._evicted
        return False


def order_candidates(cands: list[str], query_text: str, seed: int) -> list[str]:
    """Return `cands` in a deterministic random order depending only on `seed` and `query_text`."""
    c = list(cands)
    random.Random(f"{seed}:{query_text}").shuffle(c)
    return c


def unique(keys):
    """Return distinct keys in order and the index of each key among them."""
    u = {}
    at = [u.setdefault(x, len(u)) for x in keys]
    return list(u), at


def _weights_sha256(model) -> str:
    h = hashlib.sha256()
    for p in list(model.parameters())[-4:]:
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def _load_retriever_config(model_name_or_path: str, model_spec: str, *, allow_hub: bool = False) -> dict:
    for base in (model_spec, model_name_or_path):
        if base and os.path.isdir(base):
            cfg_path = os.path.join(base, "retriever_config.json")
            if os.path.isfile(cfg_path):
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    with open(cfg_path, encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, dict):
                        return data
    if allow_hub and model_name_or_path and not os.path.exists(model_name_or_path):
        with contextlib.suppress(Exception):
            from huggingface_hub import hf_hub_download

            cfg_path = hf_hub_download(model_name_or_path, "retriever_config.json")
            with open(cfg_path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
    return {}


def _atomic_torch_save(payload: dict, path: str) -> None:
    import torch

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            if os.path.exists(tmp):
                os.unlink(tmp)
        raise


class _DenseRetriever:
    """SentenceTransformer dense retriever with `ror_vectors.pt` caching and Hub vector support."""

    def __init__(
        self,
        model_name_or_path: str,
        records: list[dict],
        records_dir: str,
        card_texts: dict[str, str],
        device: str | None = None,
        batch_size: int = 512,
        record_length: int = 128,
        query_length: int = 384,
        vectors_path: str | None = None,
    ):
        import torch
        from sentence_transformers import SentenceTransformer

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model_spec = model_name_or_path
        local_vec_fallback = None
        if os.path.isdir(model_name_or_path):
            sub_model = os.path.join(model_name_or_path, "model")
            if not os.path.isfile(os.path.join(model_name_or_path, "config.json")) and os.path.isfile(
                os.path.join(sub_model, "config.json")
            ):
                model_spec = sub_model
                cand_vec = os.path.join(model_name_or_path, "ror_vectors.pt")
                if os.path.isfile(cand_vec):
                    local_vec_fallback = cand_vec
            else:
                cand_vec = os.path.join(model_name_or_path, "ror_vectors.pt")
                if os.path.isfile(cand_vec):
                    local_vec_fallback = cand_vec

        self.model = SentenceTransformer(model_spec, device=str(self.device), model_kwargs={"dtype": "auto"})
        if self.device.type != "cuda":
            self.model.float()
        self.model.eval()
        self.batch_size = batch_size
        self.query_length = query_length
        self.record_length = record_length

        self.ids = [r["ror_id"] for r in records]
        rec_file = os.path.join(records_dir, "records.jsonl.gz")
        key = {
            "model": model_name_or_path,
            "weights": _weights_sha256(self.model),
            "records": _sha256_file(rec_file) if os.path.isfile(rec_file) else "",
            "record_length": record_length,
        }

        vectors = None
        if vectors_path and os.path.isfile(vectors_path):
            saved = torch.load(vectors_path, map_location="cpu")
            if saved.get("key") == key or (
                "key" not in saved and list(saved.get("ror_ids") or ()) == self.ids
            ):
                vectors = saved["vectors"]
        elif vectors_path is None and local_vec_fallback is not None:
            saved = torch.load(local_vec_fallback, map_location="cpu")
            if list(saved.get("ror_ids") or ()) == self.ids:
                vectors = saved["vectors"]

        if vectors is None and not os.path.exists(model_name_or_path):
            try:
                from huggingface_hub import hf_hub_download

                hub_vec_path = hf_hub_download(model_name_or_path, "ror_v2_16/ror_vectors.pt")
                saved = torch.load(hub_vec_path, map_location="cpu")
                if list(saved.get("ror_ids") or ()) == self.ids:
                    vectors = saved["vectors"]
                    if vectors_path:
                        _atomic_torch_save({"key": key, "ror_ids": self.ids, "vectors": vectors.cpu()}, vectors_path)
            except Exception:
                vectors = None

        if vectors is None:
            ret_cfg = _load_retriever_config(model_name_or_path, model_spec, allow_hub=True)
            max_other = ret_cfg.get("card_max_other_names", ret_cfg.get("max_other_names"))
            rel_cap = ret_cfg.get("card_relation_cap", ret_cfg.get("relation_cap"))
            if (max_other is not None and int(max_other) != 8) or (rel_cap is not None and int(rel_cap) != 5):
                eff_rel = int(rel_cap) if rel_cap is not None else 5
                eff_other = int(max_other) if max_other is not None else 8
                passage_texts = [
                    format_compact_ror_card(r, relation_cap=eff_rel, max_other_names=eff_other)
                    for r in records
                ]
            else:
                passage_texts = [card_texts[rid] for rid in self.ids]
            vectors = self._encode(passage_texts, "passage", record_length)
            if vectors_path:
                _atomic_torch_save({"key": key, "ror_ids": self.ids, "vectors": vectors.cpu()}, vectors_path)

        target_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.vectors = vectors.to(device=self.device, dtype=target_dtype)

    def _encode(self, texts: list[str], role: str, max_length: int):
        import torch

        if not texts:
            return torch.empty((0, self.vectors.shape[1] if hasattr(self, "vectors") else 768), device=self.device)
        self.model.max_seq_length = max_length
        prompts = getattr(self.model, "prompts", None) or {}
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
        with ctx:
            if role in prompts:
                v = self.model.encode(
                    texts,
                    prompt_name=role,
                    batch_size=self.batch_size,
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            else:
                prefix = f"{role}: "
                v = self.model.encode(
                    [prefix + t for t in texts],
                    batch_size=self.batch_size,
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
        return v.half() if v.device.type == "cuda" else v.float()

    def search(self, texts: list[str], k: int, chunk: int = 1024) -> list[list[str]]:
        import torch

        if not texts:
            return []
        q = self._encode(texts, "query", self.query_length)
        if q.dtype != self.vectors.dtype:
            q = q.to(self.vectors.dtype)
        top_k = min(k, len(self.ids))
        out: list[list[str]] = []
        with torch.no_grad():
            for s in range(0, len(texts), chunk):
                sim = q[s:s + chunk] @ self.vectors.T
                _, idx = sim.float().topk(top_k, dim=1)
                for row_idx in idx.cpu().tolist():
                    out.append([self.ids[j] for j in row_idx])
        return out


def _build_card_texts(records: list[dict], blocked_fundrefs: frozenset[str]) -> dict[str, str]:
    return {
        r["ror_id"]: format_compact_ror_card(r, blocked_fundrefs=blocked_fundrefs)
        for r in records
    }


class FunderMatcher:
    """End-to-end funder-to-ROR matcher combining Stage 1 dense + lexical retrieval with the Stage 2 set model."""

    def __init__(
        self,
        records_dir: str | None = None,
        retriever: str | None = DEFAULT_RETRIEVER_REPO,
        set_model: str | None = DEFAULT_SET_MODEL_REPO,
        lookups_dir: str | None = None,
        record_vectors: str | None = None,
        device: str | None = None,
        dense_k: int = 32,
        cap: int = 48,
        seed: int = 1363,
        retriever_batch_size: int = 512,
        workers: int = 1,
        **set_model_kw,
    ):
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")
        root = default_root_dir()
        self.records_dir = records_dir or os.path.join(root, "data", "ror_records")
        self.lookups_dir = lookups_dir
        self.dense_k = dense_k
        self.cap = cap
        self.seed = seed
        self._workers = workers
        self._lex_pool = None
        self._fork_gen_key = None
        self._gc_frozen = False

        self.blocked_fundrefs = load_all_blocked_fundref_ids(
            root_dir=root,
            records_dir=self.records_dir,
            lookups_dir=lookups_dir,
        )
        self.cand_gen = ModeIsolatedCandidateGenerator(
            root_dir=root,
            blocked_fundrefs=self.blocked_fundrefs,
            records_dir=self.records_dir,
            lookups_dir=lookups_dir,
        )
        self.card_texts = _build_card_texts(self.cand_gen.gen.records, self.blocked_fundrefs)

        # Create the lexical multiprocessing pool BEFORE initializing CUDA models so Linux can fork COW.
        try:
            if workers > 1:
                use_fork = _can_use_fork()
                ctx = mp.get_context("fork" if use_fork else "spawn")
                if use_fork:
                    self._fork_gen_key = uuid.uuid4().hex
                    _FORK_CAND_GENS[self._fork_gen_key] = self.cand_gen
                    gc.freeze()
                    self._gc_frozen = True
                self._lex_pool = ctx.Pool(
                    processes=workers,
                    initializer=_init_lex_worker,
                    initargs=(
                        self._fork_gen_key,
                        root,
                        self.records_dir,
                        lookups_dir,
                        self.blocked_fundrefs,
                        None if use_fork else list(sys.path),
                    ),
                )

            self.retriever = (
                _DenseRetriever(
                    retriever,
                    self.cand_gen.gen.records,
                    self.records_dir,
                    self.card_texts,
                    device=device,
                    batch_size=retriever_batch_size,
                    vectors_path=record_vectors,
                )
                if retriever
                else None
            )
            self.set_model = (
                SetMatcher.from_pretrained(set_model, self.card_texts, device=device, **set_model_kw)
                if set_model
                else None
            )
        except BaseException:
            self.close(terminate=True)
            raise

    def close(self, terminate: bool = False) -> None:
        """Shut down the lexical worker pool, if active."""
        pool = getattr(self, "_lex_pool", None)
        if pool is not None:
            self._lex_pool = None
            try:
                if terminate:
                    pool.terminate()
                else:
                    pool.close()
                pool.join()
            except Exception:
                with contextlib.suppress(Exception):
                    pool.terminate()
                    pool.join()
        fork_key = getattr(self, "_fork_gen_key", None)
        if fork_key is not None:
            self._fork_gen_key = None
            _FORK_CAND_GENS.pop(fork_key, None)
        if getattr(self, "_gc_frozen", False):
            self._gc_frozen = False
            with contextlib.suppress(Exception):
                gc.unfreeze()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_exc) -> None:
        self.close(terminate=exc_type is not None)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def _build_candidate_plan(
        self,
        norm_items: list[tuple[str, str, dict, int, str]],
        skip_keys=None,
    ) -> dict:
        from funder_set_point.data_loader import sanitize_record_for_mode

        q_texts = [it[1] for it in norm_items]
        keys = [_cache_key(it, self.blocked_fundrefs) for it in norm_items]
        uniq_keys, key_at = unique(keys)
        first_idx: dict[tuple, int] = {}
        for pos, k in enumerate(keys):
            first_idx.setdefault(k, pos)

        uniq_q: list[str] = []
        q_to_idx: dict[str, int] = {}
        skipped_ukeys: list[int] = []
        sanitized_items: list[tuple[int, dict, int, str, str, int, bool] | None] = []
        tasks: list[tuple[dict, int, str, int]] = []
        task_of_ukey: dict[int, int] = {}
        for u_idx, k in enumerate(uniq_keys):
            pos = first_idx[k]
            it = norm_items[pos]
            _, q_text, rec, fidx, mode = it
            if not q_text:
                sanitized_items.append(None)
                continue
            if skip_keys is not None and k in skip_keys:
                skipped_ukeys.append(u_idx)
                sanitized_items.append(None)
                continue
            san_rec, san_idx = sanitize_record_for_mode(rec, fidx, mode, self.blocked_fundrefs)
            compact_rec = {
                "assertions": san_rec["assertions"],
                "work_context": san_rec.get("work_context"),
                "funding_statement": san_rec.get("funding_statement"),
            }
            qi = q_to_idx.get(q_text)
            if qi is None:
                qi = len(uniq_q)
                q_to_idx[q_text] = qi
                uniq_q.append(q_text)
            q_canon = isinstance(it, _CanonicalNormItem)
            sanitized_items.append((pos, compact_rec, san_idx, mode, q_text, qi, q_canon))
            task_of_ukey[u_idx] = len(tasks)
            tasks.append((compact_rec, san_idx, mode, self.cap))

        return {
            "q_texts": q_texts,
            "uniq_q": uniq_q,
            "uniq_keys": uniq_keys,
            "key_at": key_at,
            "skipped_ukeys": skipped_ukeys,
            "sanitized_items": sanitized_items,
            "tasks": tasks,
            "task_of_ukey": task_of_ukey,
        }

    def _lex_chunksize(self, n_tasks: int) -> int:
        return max(1, min(64, (n_tasks // max(1, self._workers * 4)) or 1))

    def _solve_lex_tasks(
        self,
        plan: dict,
        abort_event: threading.Event | None = None,
    ) -> list[list[str]]:
        tasks = plan["tasks"]
        if not tasks or (abort_event is not None and abort_event.is_set()):
            return []
        if self._lex_pool is not None:
            if abort_event is None:
                return self._lex_pool.map(_run_lex_worker, tasks, chunksize=self._lex_chunksize(len(tasks)))
            async_res = self._lex_pool.map_async(
                _run_lex_worker, tasks, chunksize=self._lex_chunksize(len(tasks))
            )
            while not async_res.ready():
                if abort_event.wait(0.05):
                    return []
            return async_res.get()
        two_phase = _supports_two_phase(self.cand_gen)
        out: list[list[str]] = []
        for san_rec, san_idx, mode, cap in tasks:
            if abort_event is not None and abort_event.is_set():
                return []
            if two_phase:
                out.append(
                    self.cand_gen.generate_lexical_and_heuristic_candidates(
                        san_rec,
                        san_idx,
                        mode,
                        cap=cap,
                        sanitized=(san_rec, san_idx),
                        phase="head",
                    )
                )
            else:
                out.append(
                    self.cand_gen.generate_lexical_and_heuristic_candidates(
                        san_rec,
                        san_idx,
                        mode,
                        cap=cap,
                        sanitized=(san_rec, san_idx),
                    )
                )
        return out

    def _finish_candidate_plan_unique(
        self,
        plan: dict,
        lex_by_task: list[list[str]] | None = None,
        dense_hits: list[list[str]] | None = None,
    ) -> list[list[str]]:
        uniq_q = plan["uniq_q"]
        if dense_hits is None:
            dense_hits = (
                self.retriever.search(uniq_q, self.dense_k)
                if self.retriever and uniq_q
                else [[] for _ in uniq_q]
            )
        task_of_ukey = plan["task_of_ukey"]
        sanitized_items = plan["sanitized_items"]

        if lex_by_task is not None and _supports_two_phase(self.cand_gen):
            dense_limit = min(max(0, self.dense_k), max(0, self.cap))
            active_ids = getattr(self.cand_gen, "active_ids", None)
            withdrawn = getattr(self.cand_gen, "withdrawn", None) or {}
            deficit_indices: list[int] = []
            deficit_tasks: list[tuple[dict, int, str, int, frozenset[str], int, list[str]]] = []
            for u_idx, item in enumerate(sanitized_items):
                if item is None:
                    continue
                _, compact_rec, san_idx, mode, _, qi, _ = item
                t_idx = task_of_ukey[u_idx]
                head_ids = lex_by_task[t_idx]
                if len(head_ids) >= self.cap:
                    continue
                has_tail_source = (
                    bool(compact_rec.get("funding_statement"))
                    or bool((compact_rec.get("work_context") or {}).get("venue"))
                    or (mode != "funder_string" and bool(compact_rec["assertions"][san_idx].get("funding_scheme")))
                )
                if not has_tail_source:
                    continue
                dense_seen: set[str] = set()
                if dense_limit > 0:
                    for rid in dense_hits[qi] or ():
                        if len(dense_seen) >= dense_limit:
                            break
                        rr = resolve_ror(rid, active_ids, withdrawn) if active_ids is not None else rid
                        if rr and rr not in dense_seen:
                            dense_seen.add(rr)
                novel_in_head = sum(1 for r in head_ids if r not in dense_seen)
                if len(dense_seen) + novel_in_head < self.cap:
                    deficit_indices.append(t_idx)
                    deficit_tasks.append((
                        compact_rec,
                        san_idx,
                        mode,
                        self.cap,
                        frozenset(dense_seen),
                        self.cap - len(dense_seen),
                        head_ids,
                    ))
            if deficit_tasks:
                if self._lex_pool is not None and len(deficit_tasks) >= 2:
                    tail_results = self._lex_pool.map(
                        _run_lex_tail_worker,
                        deficit_tasks,
                        chunksize=self._lex_chunksize(len(deficit_tasks)),
                    )
                else:
                    tail_results = [
                        self.cand_gen.generate_lexical_and_heuristic_candidates(
                            san_rec,
                            san_idx,
                            mode,
                            cap=cap,
                            sanitized=(san_rec, san_idx),
                            exclude_resolved_ids=exclude_ids,
                            needed_new=needed_new,
                            phase="tail",
                            seed_ordered=seed_ordered,
                        )
                        for san_rec, san_idx, mode, cap, exclude_ids, needed_new, seed_ordered in deficit_tasks
                    ]
                lex_by_task = list(lex_by_task)
                for t_idx, full_ids in zip(deficit_indices, tail_results):
                    lex_by_task[t_idx] = full_ids

        cands_uniq: list[list[str]] = []
        for u_idx, item in enumerate(sanitized_items):
            if item is None:
                cands_uniq.append([])
                continue
            _, compact_rec, san_idx, mode, q_text, qi, q_canon = item
            d_ids = dense_hits[qi]
            lex_ids = lex_by_task[task_of_ukey[u_idx]] if lex_by_task is not None else None
            merged, _ = self.cand_gen.merge_and_shuffle_candidates(
                compact_rec,
                san_idx,
                mode,
                dense_ror_ids=d_ids,
                dense_k=self.dense_k,
                cap=self.cap,
                seed=self.seed,
                shuffle=True,
                query_text=q_text if q_canon else None,
                sanitized=(compact_rec, san_idx),
                lex_ror_ids=lex_ids,
            )
            cands_uniq.append(merged)
        return cands_uniq

    def _finish_candidate_plan(
        self,
        plan: dict,
        lex_by_task: list[list[str]] | None = None,
        dense_hits: list[list[str]] | None = None,
    ) -> tuple[list[str], list[list[str]]]:
        cands_uniq = self._finish_candidate_plan_unique(plan, lex_by_task=lex_by_task, dense_hits=dense_hits)
        return plan["q_texts"], [cands_uniq[i] for i in plan["key_at"]]

    def _run_plan_to_unique_candidates(self, plan: dict) -> list[list[str]]:
        tasks = plan["tasks"]
        lex_async = (
            self._lex_pool.map_async(_run_lex_worker, tasks, chunksize=self._lex_chunksize(len(tasks)))
            if self._lex_pool is not None and tasks
            else None
        )
        uniq_q = plan["uniq_q"]
        dense_hits = (
            self.retriever.search(uniq_q, self.dense_k)
            if self.retriever and uniq_q
            else [[] for _ in uniq_q]
        )
        lex_by_task = lex_async.get() if lex_async is not None else None
        return self._finish_candidate_plan_unique(plan, lex_by_task=lex_by_task, dense_hits=dense_hits)

    def _candidates_from_normalized(self, norm_items: list[tuple[str, str, dict, int, str]]) -> tuple[list[str], list[list[str]]]:
        if not norm_items:
            return [], []
        plan = self._build_candidate_plan(norm_items)
        cands_uniq = self._run_plan_to_unique_candidates(plan)
        return plan["q_texts"], [cands_uniq[i] for i in plan["key_at"]]

    def _score_unique_candidates(
        self,
        plan: dict,
        cands_uniq: list[list[str]],
        batch_size: int,
        batch_tokens: int,
        *,
        prefilled: dict[int, list[tuple[str, float]]] | None = None,
        active_ukeys: list[int] | None = None,
    ) -> list[list[tuple[str, float]]]:
        pred_by_ukey: list[list[tuple[str, float]]] = [[] for _ in plan["uniq_keys"]]
        if prefilled:
            for u_idx, val in prefilled.items():
                pred_by_ukey[u_idx] = val
        sanitized_items = plan["sanitized_items"]
        if active_ukeys is None:
            active_ukeys = [u_idx for u_idx, item in enumerate(sanitized_items) if item is not None]
        if active_ukeys:
            active_pairs = [(sanitized_items[u_idx][4], tuple(cands_uniq[u_idx])) for u_idx in active_ukeys]
            uniq_pairs, pair_at = unique(active_pairs)
            raw_preds = self.set_model.predict(
                [(q, list(c)) for q, c in uniq_pairs],
                batch_size,
                batch_tokens,
            )
            rounded = [[(rid, round(float(p), 4)) for rid, p in row] for row in raw_preds]
            for pos_a, u_idx in enumerate(active_ukeys):
                pred_by_ukey[u_idx] = rounded[pair_at[pos_a]]
        return pred_by_ukey

    def candidates(self, inputs) -> list[list[str]]:
        """Generate up to `cap` merged and deterministically shuffled candidate ROR IDs for each input."""
        norm_items = []
        for idx, item in enumerate(inputs):
            norm_items.extend(_normalize_item(item, idx, self.blocked_fundrefs))
        _, cands_list = self._candidates_from_normalized(norm_items)
        return cands_list

    def match(self, inputs, batch_size: int = 32, batch_tokens: int = 65536) -> list[list[tuple[str, float]]]:
        """Return `[(ror_id, p), ...]` (with `p` rounded to 4 decimals) for each input item."""
        if self.set_model is None:
            raise RuntimeError("FunderMatcher initialized with set_model=None cannot run match()")
        norm_items = []
        for idx, item in enumerate(inputs):
            norm_items.extend(_normalize_item(item, idx, self.blocked_fundrefs))
        if not norm_items:
            return []
        plan = self._build_candidate_plan(norm_items)
        cands_uniq = self._run_plan_to_unique_candidates(plan)
        pred_by_ukey = self._score_unique_candidates(plan, cands_uniq, batch_size, batch_tokens)
        return [pred_by_ukey[i] for i in plan["key_at"]]


Matcher = FunderMatcher


def _iter_jsonl_rows(path: str):
    with _open_text(path) as f:
        for line in f:
            s = line.strip()
            if s:
                yield json.loads(s)


def _iter_input_items(path: str, text_field: str, id_field: str, blocked_fundrefs: frozenset[str], skip: int = 0):
    if path.endswith(".txt"):
        def _gen_txt():
            with open(path, encoding="utf-8") as f:
                for n, line in enumerate(f):
                    text = line.rstrip("\r\n")
                    yield from _normalize_item(text, n, blocked_fundrefs)

        yield from itertools.islice(_gen_txt(), skip, None)
        return

    def _gen_jsonl():
        for n, row in enumerate(_iter_jsonl_rows(path)):
            yield from _normalize_item(row, n, blocked_fundrefs, text_field=text_field, id_field=id_field)

    yield from itertools.islice(_gen_jsonl(), skip, None)


def _chunks(rows, size: int, done: int = 0):
    it = iter(rows)
    n = size - done % size
    while part := list(itertools.islice(it, n)):
        yield part
        n = size


def answer_row(key: str, pairs: list[tuple[str, float]]) -> dict:
    return {
        "id": key,
        "ror_ids": [x for x, _ in pairs],
        "p": [round(float(v), 4) for _, v in pairs],
    }


def _load_raw_records(records_dir: str) -> list[dict]:
    rec_path = os.path.join(records_dir, "records.jsonl.gz")
    rows: list[dict] = []
    with gzip.open(rec_path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _load_records_for_answer(records_dir: str, blocked_fundrefs: frozenset[str]) -> dict[str, str]:
    return _build_card_texts(_load_raw_records(records_dir), blocked_fundrefs)


def _run_dedup(chunk_keys, compute_fn, lru: OrderedDict, limit: int):
    u, at = unique(chunk_keys)
    if limit <= 0:
        computed = compute_fn(u) if u else []
        return [computed[i] for i in at]
    cached = {}
    missing = []
    for k in u:
        if k in lru:
            lru.move_to_end(k)
            cached[k] = lru[k]
        else:
            missing.append(k)
    if missing:
        computed = compute_fn(missing)
        for k, v in zip(missing, computed, strict=True):
            lru[k] = v
            lru.move_to_end(k)
            cached[k] = v
        while len(lru) > limit:
            lru.popitem(last=False)
    return [cached[u[i]] for i in at]


def _write_chunk_sync(f, out_rows: list[dict]) -> float:
    f.write("".join(_dumps_line(r) for r in out_rows))
    f.flush()
    with contextlib.suppress(OSError):
        os.fsync(f.fileno())
    return time.perf_counter()


class _AsyncChunkWriter:
    """Overlap JSONL serialization, flush, and fsync on a dedicated single-worker thread."""

    def __init__(self, f, done: int):
        self._f = f
        self.done = done
        self._exec = ThreadPoolExecutor(max_workers=1)
        self._pending: tuple | None = None

    def _await_pending(self) -> None:
        if self._pending is None:
            return
        fut, n_rows, t0 = self._pending
        self._pending = None
        t_done = fut.result()
        self.done += n_rows
        dt = max(t_done - t0, 1e-6)
        print(
            f"{self.done} rows done: {n_rows} in {dt:.1f} s, {n_rows / dt:.0f} each second",
            file=sys.stderr,
            flush=True,
        )

    def submit(self, out_rows: list[dict], n_rows: int, t0: float) -> None:
        self._await_pending()
        self._pending = (self._exec.submit(_write_chunk_sync, self._f, out_rows), n_rows, t0)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_exc) -> None:
        if exc_type is None:
            try:
                self._await_pending()
            finally:
                self._exec.shutdown(wait=True)
        else:
            self._exec.shutdown(wait=True, cancel_futures=True)


def build_parser() -> argparse.ArgumentParser:
    root = default_root_dir()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["candidates", "answer", "run", "retriever"])
    ap.add_argument("--input", default=None, help=".txt or .jsonl(.gz) input queries or candidate rows")
    ap.add_argument("--out", default=None, help="Output .jsonl or .jsonl.gz path")
    ap.add_argument(
        "--records",
        default=os.path.join(root, "data", "ror_records"),
        help="Path to ROR records directory",
    )
    ap.add_argument("--lookups", default=None, help="Optional lookups directory")
    ap.add_argument("--retriever", default=DEFAULT_RETRIEVER_REPO, help="Retriever folder or Hub repository")
    ap.add_argument("--set-model", default=DEFAULT_SET_MODEL_REPO, help="Set model folder or Hub repository")
    ap.add_argument("--record-vectors", default=None, help="File caching retriever record vectors between runs")
    ap.add_argument(
        "--dedup-cache",
        type=int,
        default=200000,
        help="Bounded LRU cache of distinct queries across chunks (0 disables)",
    )
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--id-field", default="id")
    ap.add_argument("--dense-k", type=int, default=32)
    ap.add_argument("--cap", type=int, default=48)
    ap.add_argument("--seed", type=int, default=1363)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=32, help="Batch size for padded encoder execution")
    ap.add_argument("--batch-tokens", type=int, default=65536, help="Tokens per packed batch (CUDA + flash-attn)")
    ap.add_argument("--retriever-batch-size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=1, help="CPU worker processes for lexical candidate generation")
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile for packed set model")
    ap.add_argument("--chunk-size", type=int, default=100000, help="Rows processed and flushed per chunk")
    ap.add_argument("--resume", action="store_true", help="Keep complete rows of --out and process the rest")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.chunk_size < 1:
        ap.error("--chunk-size must be at least 1")
    if a.workers < 1:
        ap.error("--workers must be at least 1")
    if a.dedup_cache < 0:
        ap.error("--dedup-cache must be at least 0")

    if a.mode == "retriever":
        if not a.retriever:
            ap.error("retriever mode needs --retriever")
        if not a.record_vectors:
            ap.error("retriever mode needs --record-vectors")
        t0 = time.perf_counter()
        root = default_root_dir()
        blocked = load_all_blocked_fundref_ids(root_dir=root, records_dir=a.records, lookups_dir=a.lookups)
        records = _load_raw_records(a.records)
        card_texts = _build_card_texts(records, blocked)
        ret = _DenseRetriever(
            a.retriever,
            records,
            a.records,
            card_texts,
            device=a.device,
            batch_size=a.retriever_batch_size,
            vectors_path=a.record_vectors,
        )
        vecs = getattr(ret, "vectors", None)
        shape = tuple(vecs.shape) if vecs is not None and hasattr(vecs, "shape") else (len(records),)
        print(
            f"retriever vectors ready: shape={shape} path={a.record_vectors} ({time.perf_counter() - t0:.1f} s)",
            file=sys.stderr,
            flush=True,
        )
        return 0

    if not a.input:
        ap.error(f"{a.mode} needs --input")
    if not a.out:
        ap.error(f"{a.mode} needs --out")
    if os.path.exists(a.out) and not a.resume:
        raise SystemExit(f"{a.out} exists (--resume continues it)")
    if a.resume and a.out.endswith(".gz"):
        ap.error("--resume needs an --out that is not gzip")
    if a.mode != "answer" and not a.retriever:
        ap.error("candidates and run need --retriever")
    if a.mode != "candidates" and not a.set_model:
        ap.error("answer and run need --set-model")

    done = _complete_rows(a.out) if a.resume else 0
    lru: OrderedDict = OrderedDict()

    if a.mode == "answer":
        raw_gen = _iter_jsonl_rows(a.input)
        rows = itertools.islice(raw_gen, done, None)
        if a.resume and done > 0:
            first = next(rows, None)
            if first is None:
                raw_gen.close()
                print("0 rows to do (already complete)", file=sys.stderr, flush=True)
                return 0
            rows = itertools.chain([first], rows)

        out_dir = os.path.dirname(os.path.abspath(a.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        with contextlib.closing(raw_gen):
            root = default_root_dir()
            blocked = load_all_blocked_fundref_ids(root_dir=root, records_dir=a.records, lookups_dir=a.lookups)
            card_texts = _load_records_for_answer(a.records, blocked)
            matcher = SetMatcher.from_pretrained(a.set_model, card_texts, device=a.device, compile=not a.no_compile)
            with _open_text(a.out, "a" if a.resume else "w") as f, _AsyncChunkWriter(f, done) as writer:
                for part in _chunks(rows, a.chunk_size, done):
                    t0 = time.perf_counter()
                    keys = [str(r["id"]) for r in part]
                    pairs = [
                        ((r.get("query") if r.get("query") is not None else r["text"]), tuple(r["candidates"]))
                        for r in part
                    ]
                    pred = _run_dedup(
                        pairs,
                        lambda ks: matcher.predict([(q, list(c)) for q, c in ks], a.batch_size, a.batch_tokens),
                        lru,
                        a.dedup_cache,
                    )
                    out_rows = [answer_row(k, p) for k, p in zip(keys, pred)]
                    writer.submit(out_rows, len(part), t0)
        return 0

    peeked_gen = None
    rows = None
    if a.resume and done > 0:
        root = default_root_dir()
        blocked = load_all_blocked_fundref_ids(root_dir=root, records_dir=a.records, lookups_dir=a.lookups)
        peeked_gen = _iter_input_items(a.input, a.text_field, a.id_field, blocked, skip=done)
        first = next(peeked_gen, None)
        if first is None:
            peeked_gen.close()
            print("0 rows to do (already complete)", file=sys.stderr, flush=True)
            return 0
        rows = itertools.chain([first], peeked_gen)

    out_dir = os.path.dirname(os.path.abspath(a.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with (
        contextlib.closing(peeked_gen) if peeked_gen is not None else contextlib.nullcontext(),
        FunderMatcher(
            records_dir=a.records,
            retriever=a.retriever,
            set_model=a.set_model if a.mode == "run" else None,
            lookups_dir=a.lookups,
            record_vectors=a.record_vectors,
            device=a.device,
            dense_k=a.dense_k,
            cap=a.cap,
            seed=a.seed,
            retriever_batch_size=a.retriever_batch_size,
            workers=a.workers,
            compile=not a.no_compile,
        ) as matcher,
    ):
        if rows is None:
            rows = _iter_input_items(a.input, a.text_field, a.id_field, matcher.blocked_fundrefs, skip=done)
        chunk_iter = _chunks(rows, a.chunk_size, done)
        with _open_text(a.out, "a" if a.resume else "w") as f, _AsyncChunkWriter(f, done) as writer:
            if a.mode == "candidates":
                for part in chunk_iter:
                    t0 = time.perf_counter()
                    if a.dedup_cache > 0:
                        chunk_keys = [_cache_key(it, matcher.blocked_fundrefs) for it in part]
                        u, at = unique(chunk_keys)
                        first_pos: dict[tuple, int] = {}
                        for pos, k in enumerate(chunk_keys):
                            first_pos.setdefault(k, pos)
                        cached: dict[tuple, tuple[str, list[str]]] = {}
                        missing_keys: list[tuple] = []
                        missing_items: list[tuple] = []
                        for k in u:
                            if not k[0]:
                                cached[k] = ("", [])
                            elif k in lru:
                                lru.move_to_end(k)
                                cached[k] = lru[k]
                            else:
                                missing_keys.append(k)
                                missing_items.append(part[first_pos[k]])
                        if missing_items:
                            m_qs, m_cands = matcher._candidates_from_normalized(missing_items)
                            for k, q, c in zip(missing_keys, m_qs, m_cands):
                                val = (q, c)
                                lru[k] = val
                                lru.move_to_end(k)
                                cached[k] = val
                            while len(lru) > a.dedup_cache:
                                lru.popitem(last=False)
                        out_rows = [
                            {"id": it[0], "query": cached[u[i]][0], "candidates": cached[u[i]][1]}
                            for it, i in zip(part, at)
                        ]
                    else:
                        q_texts, cands_list = matcher._candidates_from_normalized(part)
                        out_rows = [
                            {"id": it[0], "query": q, "candidates": c}
                            for it, q, c in zip(part, q_texts, cands_list)
                        ]
                    writer.submit(out_rows, len(part), t0)
                return 0

            abort_event = threading.Event()

            def _fetch_and_prepare(skip_view):
                if abort_event.is_set():
                    return None
                next_part = next(chunk_iter, None)
                if next_part is None or abort_event.is_set():
                    return None
                next_plan = matcher._build_candidate_plan(next_part, skip_keys=skip_view)
                if abort_event.is_set():
                    return None
                next_lex = matcher._solve_lex_tasks(next_plan, abort_event=abort_event)
                if abort_event.is_set():
                    return None
                return next_part, next_plan, next_lex

            part = next(chunk_iter, None)
            if part is None:
                return 0
            t0 = time.perf_counter()
            plan = matcher._build_candidate_plan(part)
            cands_uniq = matcher._run_plan_to_unique_candidates(plan)
            chunk_hits: dict[int, list[tuple[str, float]]] = {}
            bg_exec = ThreadPoolExecutor(max_workers=1)
            try:
                while True:
                    active_ukeys = [u_idx for u_idx, item in enumerate(plan["sanitized_items"]) if item is not None]
                    if a.dedup_cache > 0:
                        missing_keys = [plan["uniq_keys"][u_idx] for u_idx in active_ukeys]
                        limit = a.dedup_cache
                        m = len(missing_keys)
                        if m >= limit:
                            skip_view = _SkipKeysView(None, None, frozenset(missing_keys[-limit:]))
                        else:
                            n_evict = max(0, len(lru) + m - limit)
                            evicted = frozenset(itertools.islice(lru, n_evict)) if n_evict > 0 else None
                            skip_view = _SkipKeysView(lru, evicted, frozenset(missing_keys) if missing_keys else None)
                    else:
                        skip_view = None

                    # lru is frozen until next_future.result() completes, so bg_exec reads skip_view lock-free.
                    next_future = bg_exec.submit(_fetch_and_prepare, skip_view)
                    pred_by_ukey = matcher._score_unique_candidates(
                        plan,
                        cands_uniq,
                        a.batch_size,
                        a.batch_tokens,
                        prefilled=chunk_hits,
                        active_ukeys=active_ukeys,
                    )
                    out_rows = [answer_row(it[0], pred_by_ukey[i]) for it, i in zip(part, plan["key_at"])]
                    writer.submit(out_rows, len(part), t0)

                    prepared = next_future.result()
                    if a.dedup_cache > 0 and active_ukeys:
                        for u_idx in active_ukeys:
                            k = plan["uniq_keys"][u_idx]
                            lru[k] = pred_by_ukey[u_idx]
                            lru.move_to_end(k)
                        while len(lru) > a.dedup_cache:
                            lru.popitem(last=False)

                    if prepared is None:
                        break
                    t0 = time.perf_counter()
                    part, plan, lex_by_task = prepared
                    chunk_hits = {}
                    if a.dedup_cache > 0 and plan["skipped_ukeys"]:
                        for u_idx in plan["skipped_ukeys"]:
                            k = plan["uniq_keys"][u_idx]
                            lru.move_to_end(k)
                            chunk_hits[u_idx] = lru[k]
                    cands_uniq = matcher._finish_candidate_plan_unique(plan, lex_by_task=lex_by_task)
            except BaseException:
                abort_event.set()
                bg_exec.shutdown(wait=True, cancel_futures=True)
                matcher.close(terminate=True)
                raise
            else:
                bg_exec.shutdown(wait=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
