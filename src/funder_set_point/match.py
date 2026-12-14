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
  run         Generates candidates, then runs the set model (or `--fast` engine when opted in).
  retriever   Builds or verifies `--record-vectors` atomically and exits without loading the set model.
  fast-cache  Builds or verifies a projected `--fast-cache` file and exits without loading the reviewer.

`--input` accepts `.txt`/`.txt.gz` (one funder string per line), flat or structured query `.jsonl`/`.jsonl.gz`,
or canonical work-record `.jsonl`/`.jsonl.gz` (`{record_id, assertions: [...]}`). Input streams in
chunks of `--chunk-size` rows and flushes/fsyncs each chunk to `--out`. `--resume` truncates any
incomplete trailing line of `--out` and processes the remaining input items.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import gc
import inspect
import itertools
import multiprocessing as mp
import os
import sys
import threading
import time
import uuid

from funder_set_point.data_loader import ModeIsolatedCandidateGenerator, load_all_blocked_fundref_ids, sanitize_record_for_mode
from funder_set_point.dense_retriever import (
    _DenseRetriever, _atomic_torch_save, _load_retriever_config, _sha256_file, _weights_sha256, verify_vectors_fast,
)
from funder_set_point.hub_set_model import SetMatcher, format_query, is_bare_mode1_query
from funder_set_point.match_io import (
    BoundedDedupCache, NormItem, QueryLRU, _AsyncChunkWriter, _CanonicalNormItem, _STRUCTURED_QUERY_FIELDS,
    _SkipKeysView, _TARGET_SECTION_RE, _build_card_texts, _cache_key, _chunks, _complete_rows, _dumps_line,
    _extract_target_name, _iter_input_items, _iter_jsonl_rows, _load_raw_records, _load_records_for_answer,
    _normalize_item, _open_text, _orjson, _structured_row_to_record, _write_chunk_sync, answer_row,
    order_candidates, unique,
)
from funder_set_point.records import default_root_dir, resolve_ror

DEFAULT_RETRIEVER_REPO = "adambuttrick/funder-set-point-retriever-e5-base"
DEFAULT_SET_MODEL_REPO = "adambuttrick/funder-set-point-set-model-mmbert-base"
DEFAULT_FAST_MODEL = "adambuttrick/funder-set-point-fast"
_FAST_ENCODE_SUBBATCH = 4096
_MATCH_INPUT_CHUNK = 16384

_FORK_CAND_GENS: dict[str, ModeIsolatedCandidateGenerator] = {}
_FORK_FREEZE_LOCK = threading.Lock()
_FORK_FREEZE_COUNT = 0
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


def _lex_head_kwargs(two_phase: bool) -> dict:
    return {"phase": "head"} if two_phase else {}


def _can_use_fork() -> bool:
    if not sys.platform.startswith("linux") or "fork" not in mp.get_all_start_methods():
        return False
    if threading.active_count() != 1:
        return False
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        with contextlib.suppress(Exception):
            if torch_mod.cuda.is_initialized():
                return False
    return True


def _acquire_fork_gc_freeze() -> None:
    global _FORK_FREEZE_COUNT
    with _FORK_FREEZE_LOCK:
        gc.collect()
        gc.freeze()
        _FORK_FREEZE_COUNT += 1


def _release_fork_gc_freeze() -> None:
    global _FORK_FREEZE_COUNT
    with _FORK_FREEZE_LOCK:
        if _FORK_FREEZE_COUNT > 0:
            _FORK_FREEZE_COUNT -= 1
            if _FORK_FREEZE_COUNT == 0:
                with contextlib.suppress(Exception):
                    gc.unfreeze()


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
            root_dir=root_dir, blocked_fundrefs=blocked_fundrefs,
            records_dir=records_dir, lookups_dir=lookups_dir,
        )
        _WORKER_CAND_GEN.gen.blocked_fundrefs = blocked_fundrefs
    _WORKER_TWO_PHASE = _supports_two_phase(_WORKER_CAND_GEN)


def _run_lex_worker(task: tuple[dict, int, str, int]) -> list[str]:
    san_rec, san_idx, mode, cap = task
    assert _WORKER_CAND_GEN is not None
    return _WORKER_CAND_GEN.generate_lexical_and_heuristic_candidates(
        san_rec, san_idx, mode, cap=cap, sanitized=(san_rec, san_idx),
        **_lex_head_kwargs(_WORKER_TWO_PHASE),
    )


def _run_lex_full_worker(task: tuple[dict, int, str, int]) -> list[str]:
    san_rec, san_idx, mode, cap = task
    assert _WORKER_CAND_GEN is not None
    return _WORKER_CAND_GEN.generate_lexical_and_heuristic_candidates(
        san_rec, san_idx, mode, cap=cap, sanitized=(san_rec, san_idx),
    )


def _run_lex_tail_worker(
    task: tuple[dict, int, str, int, frozenset[str], int, list[str]],
) -> list[str]:
    san_rec, san_idx, mode, cap, exclude_ids, needed_new, seed_ordered = task
    assert _WORKER_CAND_GEN is not None
    return _WORKER_CAND_GEN.generate_lexical_and_heuristic_candidates(
        san_rec, san_idx, mode, cap=cap, sanitized=(san_rec, san_idx),
        exclude_resolved_ids=exclude_ids, needed_new=needed_new,
        phase="tail", seed_ordered=seed_ordered,
    )


class _FastRetrieverProxy:
    """Thin view exposing `.device` and `.search(texts, k)` over `FunderFastEngine` without duplicate weights."""

    def __init__(self, engine, batch_size: int):
        self._engine = engine
        self.batch_size = int(batch_size)
        self.device = engine.index.device

    def search(self, texts: list[str], k: int = 32) -> list[list[str]]:
        if not texts:
            return []
        if len(texts) <= _FAST_ENCODE_SUBBATCH:
            _, hits = self._engine.encode_and_retrieve(texts, k=k, batch_size=self.batch_size)
            return hits
        hits: list[list[str]] = []
        for s in range(0, len(texts), _FAST_ENCODE_SUBBATCH):
            q_enc, sub_hits = self._engine.encode_and_retrieve(
                texts[s : s + _FAST_ENCODE_SUBBATCH], k=k, batch_size=self.batch_size
            )
            del q_enc
            hits.extend(sub_hits)
        return hits


class FunderMatcher:
    """End-to-end funder-to-ROR matcher combining Stage 1 dense + lexical retrieval with the Stage 2 set model."""

    def __init__(
        self, records_dir: str | None = None, retriever: str | None = DEFAULT_RETRIEVER_REPO,
        set_model: str | None = DEFAULT_SET_MODEL_REPO, lookups_dir: str | None = None,
        record_vectors: str | None = None, device: str | None = None, dense_k: int = 32, cap: int = 48,
        seed: int = 1363, retriever_batch_size: int = 512, workers: int = 1,
        blocked_fundrefs: frozenset[str] | None = None, fast: bool = False, fast_model: str | None = None,
        fast_cache: str | None = None, quantize_index: bool = False, **set_model_kw,
    ):
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")
        root = default_root_dir()
        self.records_dir = records_dir or os.path.join(root, "data", "ror_records")
        self.lookups_dir = lookups_dir
        self.dense_k = dense_k
        self.cap = cap
        self.seed = seed
        self.retriever_batch_size = int(retriever_batch_size)
        self.fast = bool(fast or fast_model)
        self.fast_engine = None
        self._workers = workers
        self._lex_pool = None
        self._fork_gen_key = None
        self._gc_frozen = False

        self.blocked_fundrefs = (
            blocked_fundrefs
            if blocked_fundrefs is not None
            else load_all_blocked_fundref_ids(root_dir=root, records_dir=self.records_dir, lookups_dir=lookups_dir)
        )
        self.cand_gen = ModeIsolatedCandidateGenerator(
            root_dir=root, blocked_fundrefs=self.blocked_fundrefs,
            records_dir=self.records_dir, lookups_dir=lookups_dir,
        )
        self.cand_gen.gen.blocked_fundrefs = self.blocked_fundrefs

        # Create the lexical multiprocessing pool before initializing CUDA models so Linux can fork CoW.
        try:
            if workers > 1:
                use_fork = _can_use_fork()
                ctx = mp.get_context("fork" if use_fork else "spawn")
                if use_fork:
                    self._fork_gen_key = uuid.uuid4().hex
                    _FORK_CAND_GENS[self._fork_gen_key] = self.cand_gen
                    _acquire_fork_gc_freeze()
                    self._gc_frozen = True
                self._lex_pool = ctx.Pool(
                    processes=workers,
                    initializer=_init_lex_worker,
                    initargs=(
                        self._fork_gen_key, root, self.records_dir, lookups_dir,
                        self.blocked_fundrefs, None if use_fork else list(sys.path),
                    ),
                )

            if self.fast:
                from funder_set_point.fast_bundle import FunderFastEngine

                compile_reviewer = bool(set_model_kw.pop("compile", set_model_kw.pop("compile_model", True)))
                self.card_texts = _build_card_texts(self.cand_gen.gen.records, self.blocked_fundrefs)
                self.fast_engine = FunderFastEngine.from_pretrained(
                    fast_model or DEFAULT_FAST_MODEL, records=self.cand_gen.gen.records, records_dir=self.records_dir,
                    card_texts=self.card_texts, gen=self.cand_gen.gen, device=device, fast_cache=fast_cache,
                    quantize_index=quantize_index, compile_reviewer=compile_reviewer,
                )
                self.retriever = _FastRetrieverProxy(self.fast_engine, self.retriever_batch_size)
                self.set_model = self.fast_engine.reviewer
            else:
                self.card_texts = (
                    _build_card_texts(self.cand_gen.gen.records, self.blocked_fundrefs) if set_model else None
                )
                self.retriever = (
                    _DenseRetriever(
                        retriever, self.cand_gen.gen.records, self.records_dir, self.card_texts,
                        device=device, batch_size=retriever_batch_size, vectors_path=record_vectors,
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
                (pool.terminate if terminate else pool.close)()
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
            _release_fork_gc_freeze()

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
            _, q_text, rec, fidx, mode = it[:5]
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
            q_canon = bool(getattr(it, "is_canonical", False))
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
            "two_phase": True,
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
        use_two_phase = bool(plan.get("two_phase", True))
        if self._lex_pool is not None:
            worker_fn = _run_lex_worker if use_two_phase else _run_lex_full_worker
            chunksize = self._lex_chunksize(len(tasks))
            if abort_event is None:
                return self._lex_pool.map(worker_fn, tasks, chunksize=chunksize)
            async_res = self._lex_pool.map_async(worker_fn, tasks, chunksize=chunksize)
            while not async_res.ready():
                if abort_event.wait(0.05):
                    return []
            return async_res.get()
        head_kw = _lex_head_kwargs(use_two_phase and _supports_two_phase(self.cand_gen))
        out: list[list[str]] = []
        for san_rec, san_idx, mode, cap in tasks:
            if abort_event is not None and abort_event.is_set():
                return []
            out.append(
                self.cand_gen.generate_lexical_and_heuristic_candidates(
                    san_rec, san_idx, mode, cap=cap, sanitized=(san_rec, san_idx), **head_kw
                )
            )
        return out

    def _resolve_tail_deficits(
        self,
        sanitized_items: list[tuple[int, dict, int, str, str, int, bool] | None],
        task_of_ukey: dict[int, int],
        lex_by_task: list[list[str]],
        dense_hits: list[list[str]],
    ) -> list[list[str]]:
        dense_limit = min(max(0, self.dense_k), max(0, self.cap))
        active_ids = getattr(self.cand_gen, "active_ids", None)
        withdrawn = getattr(self.cand_gen, "withdrawn", None) or {}
        has_tail_fn = getattr(self.cand_gen, "has_tail_sources", None)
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
            has_tail = (
                has_tail_fn(compact_rec, san_idx, mode)
                if has_tail_fn is not None
                else (
                    bool(compact_rec.get("funding_statement"))
                    or bool((compact_rec.get("work_context") or {}).get("venue"))
                    or (mode != "funder_string" and bool(compact_rec["assertions"][san_idx].get("funding_scheme")))
                )
            )
            if not has_tail:
                continue
            dense_seen: set[str] = set()
            if dense_limit > 0:
                for rid in dense_hits[qi] or ():
                    if len(dense_seen) >= dense_limit:
                        break
                    if not rid:
                        continue
                    if active_ids is None:
                        rr = rid
                    else:
                        rr = rid if rid in active_ids else resolve_ror(rid, active_ids, withdrawn)
                    if rr and rr not in dense_seen:
                        dense_seen.add(rr)
            novel_in_head = sum(1 for r in head_ids if r not in dense_seen)
            if len(dense_seen) + novel_in_head < self.cap:
                deficit_indices.append(t_idx)
                deficit_tasks.append((
                    compact_rec, san_idx, mode, self.cap,
                    frozenset(dense_seen), self.cap - len(dense_seen), head_ids,
                ))

        if not deficit_tasks:
            return lex_by_task
        if self._lex_pool is not None and len(deficit_tasks) >= 2:
            tail_results = self._lex_pool.map(
                _run_lex_tail_worker, deficit_tasks, chunksize=self._lex_chunksize(len(deficit_tasks))
            )
        else:
            tail_results = [
                self.cand_gen.generate_lexical_and_heuristic_candidates(
                    san_rec, san_idx, mode, cap=cap, sanitized=(san_rec, san_idx),
                    exclude_resolved_ids=exclude_ids, needed_new=needed_new,
                    phase="tail", seed_ordered=seed_ordered,
                )
                for san_rec, san_idx, mode, cap, exclude_ids, needed_new, seed_ordered in deficit_tasks
            ]
        merged_lex = list(lex_by_task)
        for t_idx, full_ids in zip(deficit_indices, tail_results, strict=True):
            merged_lex[t_idx] = full_ids
        return merged_lex

    def _run_dense_for_plan(self, plan: dict) -> list[list[str]]:
        uniq_q = plan["uniq_q"]
        if self.fast_engine is not None:
            if not uniq_q:
                query_enc, dense_hits = None, []
            elif len(uniq_q) <= _FAST_ENCODE_SUBBATCH:
                query_enc, dense_hits = self.fast_engine.encode_and_retrieve(
                    uniq_q, k=self.dense_k, batch_size=self.retriever_batch_size
                )
            else:
                query_enc, dense_hits = None, []
                for s in range(0, len(uniq_q), _FAST_ENCODE_SUBBATCH):
                    sub_enc, sub_hits = self.fast_engine.encode_and_retrieve(
                        uniq_q[s : s + _FAST_ENCODE_SUBBATCH], k=self.dense_k, batch_size=self.retriever_batch_size
                    )
                    del sub_enc
                    dense_hits.extend(sub_hits)
            plan["fast_query_enc"] = query_enc
            plan["fast_dense_hits"] = dense_hits
            return dense_hits
        return self.retriever.search(uniq_q, self.dense_k) if self.retriever and uniq_q else [[] for _ in uniq_q]

    def _finish_candidate_plan_unique(
        self,
        plan: dict,
        lex_by_task: list[list[str]] | None = None,
        dense_hits: list[list[str]] | None = None,
    ) -> list[list[str]]:
        if dense_hits is None:
            dense_hits = self._run_dense_for_plan(plan)
        elif self.fast_engine is not None:
            plan.setdefault("fast_dense_hits", dense_hits)
        task_of_ukey = plan["task_of_ukey"]
        sanitized_items = plan["sanitized_items"]
        if lex_by_task is not None and bool(plan.get("two_phase", True)) and _supports_two_phase(self.cand_gen):
            lex_by_task = self._resolve_tail_deficits(sanitized_items, task_of_ukey, lex_by_task, dense_hits)

        cands_uniq: list[list[str]] = []
        dense_top32_uniq: list[list[str]] | None = [] if self.fast_engine is not None else None
        for u_idx, item in enumerate(sanitized_items):
            if item is None:
                cands_uniq.append([])
                if dense_top32_uniq is not None:
                    dense_top32_uniq.append([])
                continue
            _, compact_rec, san_idx, mode, q_text, qi, q_canon = item
            lex_ids = lex_by_task[task_of_ukey[u_idx]] if lex_by_task is not None else None
            merged, _ = self.cand_gen.merge_and_shuffle_candidates(
                compact_rec, san_idx, mode,
                dense_ror_ids=dense_hits[qi], dense_k=self.dense_k, cap=self.cap,
                seed=self.seed, shuffle=True, query_text=q_text if q_canon else None,
                sanitized=(compact_rec, san_idx), lex_ror_ids=lex_ids,
            )
            cands_uniq.append(merged)
            if dense_top32_uniq is not None:
                dense_top32_uniq.append(dense_hits[qi])
        if dense_top32_uniq is not None:
            plan["dense_top32_uniq"] = dense_top32_uniq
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
        dense_hits = self._run_dense_for_plan(plan)
        lex_by_task = lex_async.get() if lex_async is not None else None
        return self._finish_candidate_plan_unique(plan, lex_by_task=lex_by_task, dense_hits=dense_hits)

    def _candidates_from_normalized(
        self, norm_items: list[tuple[str, str, dict, int, str]]
    ) -> tuple[list[str], list[list[str]]]:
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
            if self.fast_engine is not None:
                import torch
                from funder_set_point.fast_features import parse_serialized_query

                dense_uniq, fast_dense = plan.get("dense_top32_uniq"), plan.get("fast_dense_hits") or []
                active_specs = []
                for u_idx in active_ukeys:
                    item = sanitized_items[u_idx]
                    mode_raw, q_text, qi, q_canon = item[3], item[4], item[5], item[6]
                    # Preformatted strings normalize with mode="funder_string"; infer real mode from tags (including nameless scheme/award).
                    if mode_raw == "funder_string" and (not q_canon or not is_bare_mode1_query(q_text)):
                        eff_mode = parse_serialized_query(q_text, mode=None).mode
                    else:
                        eff_mode = mode_raw
                    d32 = dense_uniq[u_idx] if dense_uniq is not None else (fast_dense[qi] if qi < len(fast_dense) else [])
                    active_specs.append((q_text, eff_mode, qi, tuple(d32), tuple(cands_uniq[u_idx])))
                uniq_specs, spec_at = unique(active_specs)
                q_enc_all = plan.get("fast_query_enc")
                raw_fast = []
                for s in range(0, len(uniq_specs), _FAST_ENCODE_SUBBATCH):
                    sub_specs = uniq_specs[s : s + _FAST_ENCODE_SUBBATCH]
                    sub_enc = None
                    if q_enc_all is not None:
                        sub_qi = [sp[2] for sp in sub_specs]
                        if s == 0 and len(sub_specs) == len(uniq_specs) and sub_qi == list(range(len(plan["uniq_q"]))):
                            sub_enc = q_enc_all
                        else:
                            sub_enc = {
                                k: v.index_select(0, torch.as_tensor(sub_qi, dtype=torch.long, device=v.device))
                                for k, v in q_enc_all.items()
                            }
                    raw_fast.extend(
                        self.fast_engine.score_precomputed_pools(
                            [sp[0] for sp in sub_specs], [list(sp[3]) for sp in sub_specs], [list(sp[4]) for sp in sub_specs],
                            [sp[1] for sp in sub_specs], query_enc=sub_enc, batch_size=batch_size, batch_tokens=batch_tokens,
                            return_full_48=False, seed=self.seed,
                        )
                    )
                    del sub_enc
                rounded = [
                    [(rid, round(float(p), 4)) for rid, p in zip(row["ror_ids"], row["probabilities"], strict=True)]
                    for row in raw_fast
                ]
                for pos_a, u_idx in enumerate(active_ukeys):
                    pred_by_ukey[u_idx] = rounded[spec_at[pos_a]]
            else:
                active_pairs = [(sanitized_items[u_idx][4], tuple(cands_uniq[u_idx])) for u_idx in active_ukeys]
                uniq_pairs, pair_at = unique(active_pairs)
                raw_preds = self.set_model.predict([(q, list(c)) for q, c in uniq_pairs], batch_size, batch_tokens)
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
        out: list[list[tuple[str, float]]] = []
        it = iter(inputs)
        idx = 0
        while True:
            block = list(itertools.islice(it, _MATCH_INPUT_CHUNK))
            if not block:
                break
            norm_items = []
            for item in block:
                norm_items.extend(_normalize_item(item, idx, self.blocked_fundrefs))
                idx += 1
            if not norm_items:
                continue
            plan = self._build_candidate_plan(norm_items)
            cands_uniq = self._run_plan_to_unique_candidates(plan)
            pred_by_ukey = self._score_unique_candidates(plan, cands_uniq, batch_size, batch_tokens)
            plan.pop("fast_query_enc", None)
            out.extend(pred_by_ukey[i] for i in plan["key_at"])
        return out


Matcher = FunderMatcher


def build_parser() -> argparse.ArgumentParser:
    root = default_root_dir()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["candidates", "answer", "run", "retriever", "fast-cache"])
    ap.add_argument("--input", default=None, help=".txt(.gz) or .jsonl(.gz) input queries or candidate rows")
    ap.add_argument("--out", default=None, help="Output .jsonl or .jsonl.gz path")
    ap.add_argument("--records", default=os.path.join(root, "data", "ror_records"), help="Path to ROR records directory")
    ap.add_argument("--lookups", default=None, help="Optional lookups directory")
    ap.add_argument("--retriever", default=DEFAULT_RETRIEVER_REPO, help="Retriever folder or Hub repository")
    ap.add_argument("--set-model", default=DEFAULT_SET_MODEL_REPO, help="Set model folder or Hub repository")
    ap.add_argument("--record-vectors", default=None, help="File caching retriever record vectors between runs")
    ap.add_argument("--fast", action="store_true", help="Enable opt-in fast inference engine")
    ap.add_argument("--fast-model", default=None, help="Fast bundle folder or Hub repository (implies --fast)")
    ap.add_argument("--fast-cache", default=None, help="Projected fast index safetensors cache path")
    ap.add_argument("--quantize-index", action="store_true", help="Store and load projected fast cache in int8")
    ap.add_argument("--dedup-cache", type=int, default=200000, help="Bounded LRU cache of distinct queries (0 disables)")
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


def _ensure_out_dir(out_path: str) -> None:
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)


def _peek_resumable_stream(stream_gen, resume: bool, done: int, *, closer=None):
    """When resuming past `done > 0`, peek one item so completed outputs skip model loading."""
    if not (resume and done > 0):
        return stream_gen, False
    first = next(stream_gen, None)
    if first is None:
        target = closer if closer is not None else stream_gen
        if hasattr(target, "close"):
            target.close()
        print("0 rows to do (already complete)", file=sys.stderr, flush=True)
        return None, True
    return itertools.chain([first], stream_gen), False


def _prepare_matcher_stream(a, done: int):
    blocked = load_all_blocked_fundref_ids(
        root_dir=default_root_dir(), records_dir=a.records, lookups_dir=a.lookups
    )
    raw_gen = _iter_input_items(a.input, a.text_field, a.id_field, blocked, skip=done)
    rows, already_done = _peek_resumable_stream(raw_gen, a.resume, done)
    return blocked, raw_gen, rows, already_done


def _matcher_kwargs(a, blocked: frozenset[str], *, with_set_model: bool) -> dict:
    is_fast = bool(getattr(a, "fast", False) or getattr(a, "fast_model", None))
    kw = dict(
        records_dir=a.records, retriever=a.retriever,
        set_model=a.set_model if with_set_model else None,
        lookups_dir=a.lookups, record_vectors=a.record_vectors, device=a.device,
        dense_k=a.dense_k, cap=a.cap, seed=a.seed,
        retriever_batch_size=a.retriever_batch_size, workers=a.workers,
        blocked_fundrefs=blocked,
        fast=is_fast, fast_model=getattr(a, "fast_model", None),
        fast_cache=getattr(a, "fast_cache", None),
        quantize_index=bool(getattr(a, "quantize_index", False)),
    )
    if with_set_model or is_fast:
        kw["compile"] = not a.no_compile
    return kw


def _cmd_fast_cache(a) -> int:
    from funder_set_point.fast_bundle import ensure_fast_cache

    t0 = time.perf_counter()
    built = ensure_fast_cache(
        a.fast_model or DEFAULT_FAST_MODEL, a.records, a.fast_cache,
        quantize_index=a.quantize_index, device=a.device,
    )
    status = "built" if built else "warm-hit"
    print(
        f"fast cache ready ({status}): path={a.fast_cache} quantize={int(bool(a.quantize_index))} ({time.perf_counter() - t0:.2f} s)",
        file=sys.stderr, flush=True,
    )
    return 0


def _cmd_retriever(a) -> int:
    t0 = time.perf_counter()
    fast_shape = verify_vectors_fast(a.record_vectors, a.retriever, a.records)
    if fast_shape is not None:
        print(
            f"retriever vectors ready: shape={fast_shape} path={a.record_vectors} ({time.perf_counter() - t0:.2f} s)",
            file=sys.stderr,
            flush=True,
        )
        return 0
    records = _load_raw_records(a.records)
    ret = _DenseRetriever(
        a.retriever, records, a.records, None,
        device=a.device, batch_size=a.retriever_batch_size, vectors_path=a.record_vectors,
    )
    vecs = getattr(ret, "vectors", None)
    shape = tuple(vecs.shape) if vecs is not None and hasattr(vecs, "shape") else (len(records),)
    print(
        f"retriever vectors ready: shape={shape} path={a.record_vectors} ({time.perf_counter() - t0:.1f} s)",
        file=sys.stderr,
        flush=True,
    )
    return 0


def _cmd_answer(a, done: int) -> int:
    raw_gen = _iter_jsonl_rows(a.input)
    rows, already_done = _peek_resumable_stream(
        itertools.islice(raw_gen, done, None), a.resume, done, closer=raw_gen
    )
    if already_done:
        return 0
    _ensure_out_dir(a.out)
    cache = BoundedDedupCache(a.dedup_cache)
    with contextlib.closing(raw_gen):
        blocked = load_all_blocked_fundref_ids(
            root_dir=default_root_dir(), records_dir=a.records, lookups_dir=a.lookups
        )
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
                pred = cache.resolve(
                    pairs,
                    lambda ks: matcher.predict([(q, list(c)) for q, c in ks], a.batch_size, a.batch_tokens),
                )
                writer.submit([answer_row(k, p) for k, p in zip(keys, pred, strict=True)], len(part), t0)
    return 0


def _cmd_candidates(a, done: int) -> int:
    blocked, raw_gen, rows, already_done = _prepare_matcher_stream(a, done)
    if already_done:
        return 0
    _ensure_out_dir(a.out)
    cache = BoundedDedupCache(a.dedup_cache)
    with (
        contextlib.closing(raw_gen),
        FunderMatcher(**_matcher_kwargs(a, blocked, with_set_model=False)) as matcher,
        _open_text(a.out, "a" if a.resume else "w") as f,
        _AsyncChunkWriter(f, done) as writer,
    ):
        for part in _chunks(rows, a.chunk_size, done):
            t0 = time.perf_counter()
            if cache.enabled:
                chunk_keys = [_cache_key(it, matcher.blocked_fundrefs) for it in part]
                first_pos: dict[tuple, int] = {}
                for pos, k in enumerate(chunk_keys):
                    first_pos.setdefault(k, pos)

                def _compute_cands(missing_keys):
                    m_qs, m_cands = matcher._candidates_from_normalized([part[first_pos[k]] for k in missing_keys])
                    return list(zip(m_qs, m_cands, strict=True))

                resolved = cache.resolve(
                    chunk_keys, _compute_cands, short_circuit=lambda k: ("", []) if not k[0] else None
                )
                out_rows = [
                    {"id": it[0], "query": q, "candidates": c}
                    for it, (q, c) in zip(part, resolved, strict=True)
                ]
            else:
                q_texts, cands_list = matcher._candidates_from_normalized(part)
                out_rows = [
                    {"id": it[0], "query": q, "candidates": c}
                    for it, q, c in zip(part, q_texts, cands_list, strict=True)
                ]
            writer.submit(out_rows, len(part), t0)
    return 0


def _cmd_run(a, done: int) -> int:
    blocked, raw_gen, rows, already_done = _prepare_matcher_stream(a, done)
    if already_done:
        return 0
    _ensure_out_dir(a.out)
    cache = BoundedDedupCache(a.dedup_cache)
    with (
        contextlib.closing(raw_gen),
        FunderMatcher(**_matcher_kwargs(a, blocked, with_set_model=True)) as matcher,
        _open_text(a.out, "a" if a.resume else "w") as f,
        _AsyncChunkWriter(f, done) as writer,
    ):
        chunk_iter = _chunks(rows, a.chunk_size, done)
        part = next(chunk_iter, None)
        if part is None:
            return 0
        abort_event = threading.Event()

        def _fetch_and_prepare(skip_view):
            if abort_event.is_set():
                return None
            next_part = next(chunk_iter, None)
            if next_part is None or abort_event.is_set():
                return None
            next_plan = matcher._build_candidate_plan(next_part, skip_keys=skip_view)
            next_plan["two_phase"] = False
            if abort_event.is_set():
                return None
            next_lex = matcher._solve_lex_tasks(next_plan, abort_event=abort_event)
            if abort_event.is_set():
                return None
            return next_part, next_plan, next_lex

        t0 = time.perf_counter()
        plan = matcher._build_candidate_plan(part)
        cands_uniq = matcher._run_plan_to_unique_candidates(plan)
        chunk_hits: dict[int, list[tuple[str, float]]] = {}
        bg_exec = ThreadPoolExecutor(max_workers=1)
        try:
            while True:
                active_ukeys = [u_idx for u_idx, item in enumerate(plan["sanitized_items"]) if item is not None]
                skip_view = cache.skip_view([plan["uniq_keys"][u_idx] for u_idx in active_ukeys])
                # Cache stays frozen until next_future.result() completes, so bg_exec reads skip_view lock-free.
                next_future = bg_exec.submit(_fetch_and_prepare, skip_view)
                pred_by_ukey = matcher._score_unique_candidates(
                    plan, cands_uniq, a.batch_size, a.batch_tokens,
                    prefilled=chunk_hits, active_ukeys=active_ukeys,
                )
                plan.pop("fast_query_enc", None)
                out_rows = [answer_row(it[0], pred_by_ukey[i]) for it, i in zip(part, plan["key_at"])]
                writer.submit(out_rows, len(part), t0)

                t_next = time.perf_counter()
                prepared = next_future.result()
                if cache.enabled and active_ukeys:
                    cache.put_many((plan["uniq_keys"][u_idx], pred_by_ukey[u_idx]) for u_idx in active_ukeys)

                if prepared is None:
                    break
                t0 = t_next
                part, plan, lex_by_task = prepared
                chunk_hits = (
                    {u_idx: cache.get_touch(plan["uniq_keys"][u_idx]) for u_idx in plan["skipped_ukeys"]}
                    if cache.enabled and plan["skipped_ukeys"]
                    else {}
                )
                cands_uniq = matcher._finish_candidate_plan_unique(plan, lex_by_task=lex_by_task)
        except BaseException:
            abort_event.set()
            bg_exec.shutdown(wait=True, cancel_futures=True)
            matcher.close(terminate=True)
            raise
        else:
            bg_exec.shutdown(wait=True)
    return 0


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
        return _cmd_retriever(a)
    if a.mode == "fast-cache":
        if not a.fast_cache:
            ap.error("fast-cache mode needs --fast-cache")
        return _cmd_fast_cache(a)

    is_fast = bool(a.fast or a.fast_model)
    if a.mode in ("answer", "candidates") and is_fast:
        ap.error(f"--fast is only supported with run mode (got {a.mode})")
    if not a.input:
        ap.error(f"{a.mode} needs --input")
    if not a.out:
        ap.error(f"{a.mode} needs --out")
    if os.path.exists(a.out) and not a.resume:
        raise SystemExit(f"{a.out} exists (--resume continues it)")
    if a.resume and a.out.endswith(".gz"):
        ap.error("--resume needs an --out that is not gzip")
    if not is_fast and a.mode != "answer" and not a.retriever:
        ap.error("candidates and run need --retriever")
    if not is_fast and a.mode != "candidates" and not a.set_model:
        ap.error("answer and run need --set-model")

    done = _complete_rows(a.out) if a.resume else 0
    if a.mode == "answer":
        return _cmd_answer(a, done)
    if a.mode == "candidates":
        return _cmd_candidates(a, done)
    return _cmd_run(a, done)


if __name__ == "__main__":
    raise SystemExit(main())
