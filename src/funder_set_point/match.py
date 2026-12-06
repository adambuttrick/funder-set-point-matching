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

`--input` accepts `.txt` (one funder string per line), flat or structured query `.jsonl`/`.jsonl.gz`,
or canonical work-record `.jsonl`/`.jsonl.gz` (`{record_id, assertions: [...]}`). Input streams in
chunks of `--chunk-size` rows and flushes/fsyncs each chunk to `--out`. `--resume` truncates any
incomplete trailing line of `--out` and processes the remaining input items.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import gzip
import hashlib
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
    _resolve_dedup_rors,
    format_compact_ror_card,
    load_all_blocked_fundref_ids,
    serialize_mode_query,
)
from funder_set_point.hub_set_model import SetMatcher, format_query
from funder_set_point.records import default_root_dir, resolve_ror
from funder_set_point.serialize import best_available_mode

DEFAULT_RETRIEVER_REPO = "adambuttrick/funder-set-point-retriever-e5-base"
DEFAULT_SET_MODEL_REPO = "adambuttrick/funder-set-point-set-model-mmbert-base"

_FORK_CAND_GENS: dict[str, ModeIsolatedCandidateGenerator] = {}
_WORKER_CAND_GEN: ModeIsolatedCandidateGenerator | None = None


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
    global _WORKER_CAND_GEN
    if parent_sys_path:
        for p in reversed(parent_sys_path):
            if p and p not in sys.path:
                sys.path.insert(0, p)
    if fork_key is not None and fork_key in _FORK_CAND_GENS:
        _WORKER_CAND_GEN = _FORK_CAND_GENS[fork_key]
        return
    _WORKER_CAND_GEN = ModeIsolatedCandidateGenerator(
        root_dir=root_dir,
        blocked_fundrefs=blocked_fundrefs,
        records_dir=records_dir,
        lookups_dir=lookups_dir,
    )


def _run_lex_worker(task: tuple[dict, int, str, int]) -> list[str]:
    san_rec, san_idx, mode, cap = task
    assert _WORKER_CAND_GEN is not None
    return _WORKER_CAND_GEN.generate_lexical_and_heuristic_candidates(
        san_rec,
        san_idx,
        mode,
        cap=cap,
        sanitized=(san_rec, san_idx),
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


def _normalize_item(item, idx: int, blocked_fundrefs: frozenset[str], text_field: str = "text", id_field: str = "id"):
    """Normalize a string, flat/structured query dict, or work dict into `(id, query_text, record, focal_idx, mode)` items."""
    if isinstance(item, str):
        raw_text = item.rstrip("\r\n")
        q_text = raw_text if raw_text.startswith("[TARGET]") else format_query(raw_text)
        f_name = _extract_target_name(raw_text) if raw_text.startswith("[TARGET]") else raw_text
        rec = {
            "record_id": str(idx),
            "assertions": [{"assertion_idx": 0, "funder_name": f_name}],
        }
        return [(str(idx), q_text, rec, 0, "funder_string")]

    if not isinstance(item, dict):
        raise TypeError(f"Unsupported input item type: {type(item).__name__}")

    if isinstance(item.get("assertions"), list):
        rec_id = str(item.get("record_id") or item.get(id_field) or idx)
        out = []
        for a_idx, assn in enumerate(item["assertions"]):
            mode = best_available_mode(item, focal_idx=a_idx)
            q_text = serialize_mode_query(item, a_idx, mode, blocked_fundrefs=blocked_fundrefs)
            if not q_text:
                fn = " ".join(str((assn or {}).get("funder_name") or "").split())
                q_text = format_query(fn) if fn else ""
            out.append((f"{rec_id}:{a_idx}", q_text, item, a_idx, mode))
        return out

    item_id = str(item.get(id_field) if item.get(id_field) is not None else (item.get("record_id") or idx))
    raw_text = item.get(text_field)
    if raw_text is not None and not any(k in item for k in _STRUCTURED_QUERY_FIELDS):
        s_text = str(raw_text)
        q_text = s_text if s_text.startswith("[TARGET]") else format_query(s_text)
        f_name = _extract_target_name(s_text) if s_text.startswith("[TARGET]") else s_text
        rec = {
            "record_id": item_id,
            "assertions": [{"assertion_idx": 0, "funder_name": f_name}],
        }
        return [(item_id, q_text, rec, 0, "funder_string")]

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
                        os.makedirs(os.path.dirname(os.path.abspath(vectors_path)), exist_ok=True)
                        torch.save({"key": key, "ror_ids": self.ids, "vectors": vectors.cpu()}, vectors_path)
            except Exception:
                vectors = None

        if vectors is None:
            passage_texts = [card_texts[rid] for rid in self.ids]
            vectors = self._encode(passage_texts, "passage", record_length)
            if vectors_path:
                os.makedirs(os.path.dirname(os.path.abspath(vectors_path)), exist_ok=True)
                torch.save({"key": key, "ror_ids": self.ids, "vectors": vectors.cpu()}, vectors_path)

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
        if workers > 1:
            use_fork = _can_use_fork()
            ctx = mp.get_context("fork" if use_fork else "spawn")
            if use_fork:
                self._fork_gen_key = uuid.uuid4().hex
                _FORK_CAND_GENS[self._fork_gen_key] = self.cand_gen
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

        try:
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

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_exc) -> None:
        self.close(terminate=exc_type is not None)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def _build_candidate_plan(self, norm_items: list[tuple[str, str, dict, int, str]]) -> dict:
        from funder_set_point.data_loader import sanitize_record_for_mode

        q_texts = [it[1] for it in norm_items]
        uniq_q, q_at = unique(q_texts)

        def _cache_key(it):
            _, q_text, rec, fidx, mode = it
            arors = tuple((rec.get("work_context") or {}).get("affiliation_rors") or ())
            sib_ids = tuple(
                str(aid.get("id"))
                for j, a in enumerate(rec.get("assertions") or ())
                if j != fidx
                for aid in (a.get("asserted_funder_ids") or ())
                if isinstance(aid, dict) and aid.get("id")
            )
            return (q_text, mode, arors, sib_ids)

        keys = [_cache_key(it) for it in norm_items]
        uniq_keys, key_at = unique(keys)
        first_idx = {}
        for pos, k in enumerate(keys):
            first_idx.setdefault(k, pos)

        sanitized_items: list[tuple[int, dict, int, str, str, int] | None] = []
        tasks: list[tuple[dict, int, str, int]] = []
        task_of_ukey: dict[int, int] = {}
        for u_idx, k in enumerate(uniq_keys):
            pos = first_idx[k]
            _, q_text, rec, fidx, mode = norm_items[pos]
            if not q_text:
                sanitized_items.append(None)
                continue
            san_rec, san_idx = sanitize_record_for_mode(rec, fidx, mode, self.blocked_fundrefs)
            compact_rec = {
                "assertions": san_rec["assertions"],
                "work_context": san_rec.get("work_context"),
                "funding_statement": san_rec.get("funding_statement"),
            }
            sanitized_items.append((pos, compact_rec, san_idx, mode, q_text, q_at[pos]))
            task_of_ukey[u_idx] = len(tasks)
            tasks.append((compact_rec, san_idx, mode, self.cap))

        return {
            "q_texts": q_texts,
            "uniq_q": uniq_q,
            "key_at": key_at,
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
        out: list[list[str]] = []
        for san_rec, san_idx, mode, cap in tasks:
            if abort_event is not None and abort_event.is_set():
                return []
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

    def _finish_candidate_plan(
        self,
        plan: dict,
        lex_by_task: list[list[str]] | None = None,
        dense_hits: list[list[str]] | None = None,
    ) -> tuple[list[str], list[list[str]]]:
        uniq_q = plan["uniq_q"]
        if dense_hits is None:
            dense_hits = self.retriever.search(uniq_q, self.dense_k) if self.retriever else [[] for _ in uniq_q]
        task_of_ukey = plan["task_of_ukey"]
        cands_uniq: list[list[str]] = []
        for u_idx, item in enumerate(plan["sanitized_items"]):
            if item is None:
                cands_uniq.append([])
                continue
            _, compact_rec, san_idx, mode, _, qi = item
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
                sanitized=(compact_rec, san_idx),
                lex_ror_ids=lex_ids,
            )
            cands_uniq.append(merged)
        return plan["q_texts"], [cands_uniq[i] for i in plan["key_at"]]

    def _candidates_from_normalized(self, norm_items: list[tuple[str, str, dict, int, str]]) -> tuple[list[str], list[list[str]]]:
        if not norm_items:
            return [], []
        plan = self._build_candidate_plan(norm_items)
        tasks = plan["tasks"]
        lex_async = (
            self._lex_pool.map_async(_run_lex_worker, tasks, chunksize=self._lex_chunksize(len(tasks)))
            if self._lex_pool is not None and tasks
            else None
        )
        dense_hits = self.retriever.search(plan["uniq_q"], self.dense_k) if self.retriever else [[] for _ in plan["uniq_q"]]
        lex_by_task = lex_async.get() if lex_async is not None else None
        return self._finish_candidate_plan(plan, lex_by_task=lex_by_task, dense_hits=dense_hits)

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
        q_texts, cands_list = self._candidates_from_normalized(norm_items)
        pair_keys = [(q, tuple(c)) for q, c in zip(q_texts, cands_list)]
        uniq_pairs, at = unique(pair_keys)
        preds = self.set_model.predict([(q, list(c)) for q, c in uniq_pairs], batch_size, batch_tokens)
        rounded = [[(rid, round(float(p), 4)) for rid, p in row] for row in preds]
        return [rounded[i] for i in at]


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


def _load_records_for_answer(records_dir: str, blocked_fundrefs: frozenset[str]) -> dict[str, str]:
    rec_path = os.path.join(records_dir, "records.jsonl.gz")
    cards = {}
    with gzip.open(rec_path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                r = json.loads(s)
                cards[r["ror_id"]] = format_compact_ror_card(r, blocked_fundrefs=blocked_fundrefs)
    return cards


def build_parser() -> argparse.ArgumentParser:
    root = default_root_dir()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["candidates", "answer", "run"])
    ap.add_argument("--input", required=True, help=".txt or .jsonl(.gz) input queries or candidate rows")
    ap.add_argument("--out", required=True, help="Output .jsonl or .jsonl.gz path")
    ap.add_argument(
        "--records",
        default=os.path.join(root, "data", "ror_records"),
        help="Path to ROR records directory",
    )
    ap.add_argument("--lookups", default=None, help="Optional lookups directory")
    ap.add_argument("--retriever", default=DEFAULT_RETRIEVER_REPO, help="Retriever folder or Hub repository")
    ap.add_argument("--set-model", default=DEFAULT_SET_MODEL_REPO, help="Set model folder or Hub repository")
    ap.add_argument("--record-vectors", default=None, help="File caching retriever record vectors between runs")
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


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    if os.path.exists(a.out) and not a.resume:
        raise SystemExit(f"{a.out} exists (--resume continues it)")
    if a.resume and a.out.endswith(".gz"):
        ap.error("--resume needs an --out that is not gzip")
    if a.chunk_size < 1:
        ap.error("--chunk-size must be at least 1")
    if a.workers < 1:
        ap.error("--workers must be at least 1")
    if a.mode != "answer" and not a.retriever:
        ap.error("candidates and run need --retriever")
    if a.mode != "candidates" and not a.set_model:
        ap.error("answer and run need --set-model")

    done = _complete_rows(a.out) if a.resume else 0

    out_dir = os.path.dirname(os.path.abspath(a.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    def _write_chunk(f, out_rows, n_rows: int, t0: float) -> int:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows))
        f.flush()
        with contextlib.suppress(OSError):
            os.fsync(f.fileno())
        dt = time.perf_counter() - t0
        print(
            f"{done + n_rows} rows done: {n_rows} in {dt:.1f} s, {n_rows / max(dt, 1e-6):.0f} each second",
            file=sys.stderr,
            flush=True,
        )
        return done + n_rows

    if a.mode == "answer":
        root = default_root_dir()
        blocked = load_all_blocked_fundref_ids(root_dir=root, records_dir=a.records, lookups_dir=a.lookups)
        card_texts = _load_records_for_answer(a.records, blocked)
        matcher = SetMatcher.from_pretrained(a.set_model, card_texts, device=a.device, compile=not a.no_compile)
        rows = itertools.islice(_iter_jsonl_rows(a.input), done, None)
        with _open_text(a.out, "a" if a.resume else "w") as f:
            for part in _chunks(rows, a.chunk_size, done):
                t0 = time.perf_counter()
                keys = [str(r["id"]) for r in part]
                pairs = [((r.get("query") if r.get("query") is not None else r["text"]), tuple(r["candidates"])) for r in part]
                u, at = unique(pairs)
                pred = matcher.predict([(q, list(c)) for q, c in u], a.batch_size, a.batch_tokens)
                out_rows = [answer_row(k, pred[i]) for k, i in zip(keys, at)]
                done = _write_chunk(f, out_rows, len(part), t0)
        return

    with FunderMatcher(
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
    ) as matcher:
        rows = _iter_input_items(a.input, a.text_field, a.id_field, matcher.blocked_fundrefs, skip=done)
        chunk_iter = _chunks(rows, a.chunk_size, done)
        with _open_text(a.out, "a" if a.resume else "w") as f:
            if a.mode == "candidates":
                for part in chunk_iter:
                    t0 = time.perf_counter()
                    q_texts, cands_list = matcher._candidates_from_normalized(part)
                    out_rows = [
                        {"id": it[0], "query": q, "candidates": c}
                        for it, q, c in zip(part, q_texts, cands_list)
                    ]
                    done = _write_chunk(f, out_rows, len(part), t0)
                return

            abort_event = threading.Event()

            def _fetch_and_prepare():
                if abort_event.is_set():
                    return None
                next_part = next(chunk_iter, None)
                if next_part is None or abort_event.is_set():
                    return None
                plan = matcher._build_candidate_plan(next_part)
                if abort_event.is_set():
                    return None
                lex_by_task = matcher._solve_lex_tasks(plan, abort_event=abort_event)
                if abort_event.is_set():
                    return None
                return next_part, plan, lex_by_task

            part = next(chunk_iter, None)
            if part is None:
                return
            t0 = time.perf_counter()
            q_texts, cands_list = matcher._candidates_from_normalized(part)
            bg_exec = ThreadPoolExecutor(max_workers=1)
            try:
                while True:
                    # Only CPU chunk prep and lexical generation run on bg_exec while GPU scores `part`.
                    next_future = bg_exec.submit(_fetch_and_prepare)
                    pair_keys = [(q, tuple(c)) for q, c in zip(q_texts, cands_list)]
                    u, at = unique(pair_keys)
                    pred = matcher.set_model.predict([(q, list(c)) for q, c in u], a.batch_size, a.batch_tokens)
                    out_rows = [answer_row(it[0], pred[i]) for it, i in zip(part, at)]
                    done = _write_chunk(f, out_rows, len(part), t0)

                    prepared = next_future.result()
                    if prepared is None:
                        break
                    t0 = time.perf_counter()
                    part, plan, lex_by_task = prepared
                    q_texts, cands_list = matcher._finish_candidate_plan(plan, lex_by_task=lex_by_task)
            except BaseException:
                abort_event.set()
                bg_exec.shutdown(wait=True, cancel_futures=True)
                matcher.close(terminate=True)
                raise
            else:
                bg_exec.shutdown(wait=True)


if __name__ == "__main__":
    main()
