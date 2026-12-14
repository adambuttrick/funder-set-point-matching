"""Stage 1 multilingual-e5-base dense retriever: mining, training, evaluation, and candidate caching.

CLI subcommands:
    python -m funder_set_point.stage1_retriever mine ...
    python -m funder_set_point.stage1_retriever train ...
    python -m funder_set_point.stage1_retriever eval_and_cache ...
    python -m funder_set_point.stage1_retriever cache_extra_works ...
    python -m funder_set_point.stage1_retriever run_all ...

Strict anti-leakage contract:
  - `mine` and `train` read ONLY the `train` split (never `val`, `test`, `unseen_organizations`, or benchmark).
  - Hard-negative mining, query serialization, and lexical/heuristic candidate generation are strictly isolated
    to the active mode via `funder_set_point.data_loader`.
  - Blocked FundRef IDs are stripped from ROR cards and candidate signals.
  - Training uses `sample_weight` (`WeightedRandomSampler`), multi-positive InfoNCE masking (including identical
    query strings in-batch), bf16 autocast training, and fp16 index search.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import multiprocessing as mp
import os
import random
import sys
import tempfile
import threading
import time
import unicodedata
from collections import Counter, defaultdict

from funder_set_point.data_loader import (
    MODES,
    ModeIsolatedCandidateGenerator,
    _resolve_dedup_rors,
    deterministic_shuffle_candidates,
    format_compact_ror_card,
    load_all_blocked_fundref_ids,
    load_benchmark_bundle,
    load_split_bundle,
    resolve_supervision_target,
    sanitize_record_for_mode,
    serialize_mode_query,
)
from funder_set_point.records import default_root_dir, parse_quarantined_keys
from funder_set_point.splits import supported_modes_for_assertion

DEFAULT_ROOT_DIR = default_root_dir()
CARD_RELATION_CAP = 6
CARD_MAX_OTHER_NAMES = 10
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

_WORKER_CTX: dict = {}


def _log(msg: str, log_file=None) -> None:
    print(msg, flush=True)
    if log_file is not None:
        log_file.write(msg + "\n")
        log_file.flush()


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def _can_use_fork() -> bool:
    """Return True when fork is available, single-threaded, and CUDA is uninitialized."""
    if sys.platform == "darwin" or "fork" not in mp.get_all_start_methods():
        return False
    if threading.active_count() != 1:
        return False
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_initialized():
            return False
    return True


def _init_fork_cand_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            torch_mod.set_num_threads(1)
        except Exception:
            pass


def _open_fork_pool(workers: int, worker_ctx: dict):
    """Populate `_WORKER_CTX`, freeze GC pages for CoW sharing, and open a pre-CUDA fork pool."""
    _WORKER_CTX.clear()
    _WORKER_CTX.update(worker_ctx)
    gc.collect()
    froze_gc = hasattr(gc, "freeze")
    if froze_gc:
        gc.freeze()
    try:
        pool = mp.get_context("fork").Pool(
            processes=workers,
            initializer=_init_fork_cand_worker,
        )
    except BaseException:
        _WORKER_CTX.clear()
        if froze_gc:
            gc.unfreeze()
        raise
    return pool, froze_gc


def _close_pool(pool, *, had_error: bool, clear_ctx: bool = False, froze_gc: bool = False) -> None:
    try:
        if pool is not None:
            if had_error:
                pool.terminate()
            else:
                pool.close()
            pool.join()
    finally:
        if clear_ctx:
            _WORKER_CTX.clear()
        if froze_gc:
            gc.unfreeze()


def _atomic_write_json(path: str, payload: dict) -> None:
    _ensure_parent_dir(path)
    parent = os.path.dirname(os.path.abspath(path))
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=f".{os.path.basename(path)}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp = f.name
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _atomic_torch_save(payload: object, vec_path: str) -> None:
    import torch

    _ensure_parent_dir(vec_path)
    vec_dir = os.path.dirname(os.path.abspath(vec_path))
    tmp_vec = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=vec_dir,
            prefix=".ror_vectors.",
            suffix=".tmp",
            delete=False,
        ) as tmp_f:
            tmp_vec = tmp_f.name
            torch.save(payload, tmp_f)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        os.replace(tmp_vec, vec_path)
        tmp_vec = None
    finally:
        if tmp_vec is not None:
            try:
                os.unlink(tmp_vec)
            except OSError:
                pass


def _stats_path_for_rows(out_train_rows: str) -> str:
    if out_train_rows.endswith(".jsonl.gz"):
        return out_train_rows[: -len(".jsonl.gz")] + ".stats.json"
    if out_train_rows.endswith(".jsonl"):
        return out_train_rows[: -len(".jsonl")] + ".stats.json"
    return out_train_rows + ".stats.json"


def _iter_jsonl_gz(path: str, limit: int = 0):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit and idx >= limit:
                break
            line = line.strip()
            if line:
                yield json.loads(line)


def _load_quarantined_keys(cleaned_manifest_path: str | None) -> set[tuple[str, int]] | None:
    """Load `(record_id, assertion_idx)` pairs to exclude from a cleaned manifest JSON (dict or list)."""
    if not cleaned_manifest_path:
        return None
    with open(cleaned_manifest_path, encoding="utf-8") as f:
        data = json.load(f)
    return parse_quarantined_keys(data)


def load_and_blend_train_rows(
    train_rows_path: str,
    extra_train_rows_path: str | None = None,
    base_train_weight_share: float = 0.55,
    limit: int = 0,
    valid_ror_ids=None,
) -> tuple[list[dict], dict]:
    """Load base mined rows and optionally blend extra rows to `(base_share, 1 - base_share)` weight sums."""
    base_rows = [dict(r) for r in _iter_jsonl_gz(train_rows_path, limit=limit)]
    if valid_ror_ids is not None:
        base_rows = [r for r in base_rows if r.get("pos") in valid_ror_ids]
    if not base_rows:
        raise ValueError(f"No training rows loaded from {train_rows_path}")

    meta = {
        "base_train_rows": len(base_rows),
        "extra_train_rows": 0,
        "extra_train_rows_path": extra_train_rows_path,
        "base_train_weight_share": None,
    }
    if not extra_train_rows_path:
        return base_rows, meta

    if not (0.0 < float(base_train_weight_share) < 1.0):
        raise ValueError(f"base_train_weight_share must be in (0, 1), got {base_train_weight_share}")

    extra_rows = [dict(r) for r in _iter_jsonl_gz(extra_train_rows_path, limit=limit)]
    if valid_ror_ids is not None:
        extra_rows = [r for r in extra_rows if r.get("pos") in valid_ror_ids]
    if not extra_rows:
        return base_rows, meta

    base_sum = sum(max(0.0, float(r.get("weight", 0.0))) for r in base_rows)
    if base_sum <= 0.0:
        raise ValueError("Sum of base training row weights must be positive")
    extra_sum = sum(max(0.0, float(r.get("weight", 1.0))) for r in extra_rows)
    if extra_sum <= 0.0:
        raise ValueError("Sum of extra training row weights must be positive")

    share = float(base_train_weight_share)
    base_scale = share / base_sum
    extra_scale = (1.0 - share) / extra_sum

    blended: list[dict] = []
    for r in base_rows:
        r["weight"] = max(0.0, float(r.get("weight", 0.0))) * base_scale
        blended.append(r)
    for r in extra_rows:
        if not r.get("pos_all"):
            r["pos_all"] = [r["pos"]] if r.get("pos") else []
        if r.get("negs") is None:
            r["negs"] = []
        r["weight"] = max(0.0, float(r.get("weight", 1.0))) * extra_scale
        blended.append(r)

    meta["extra_train_rows"] = len(extra_rows)
    meta["base_train_weight_share"] = share
    return blended, meta


def load_ror_records_and_cards(root_dir: str) -> tuple[list[str], dict[str, dict], dict[str, str], frozenset[str]]:
    """Load all ROR v2.16 records and build Stage-1 compact passage cards."""
    blocked = load_all_blocked_fundref_ids(root_dir)
    records_path = os.path.join(root_dir, "data", "ror_records", "records.jsonl.gz")
    ror_ids: list[str] = []
    ror_by_id: dict[str, dict] = {}
    cards: dict[str, str] = {}
    with gzip.open(records_path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rid = row["ror_id"]
            ror_ids.append(rid)
            ror_by_id[rid] = row
            cards[rid] = format_compact_ror_card(
                row,
                blocked_fundrefs=blocked,
                relation_cap=CARD_RELATION_CAP,
                max_other_names=CARD_MAX_OTHER_NAMES,
            )
    return ror_ids, ror_by_id, cards, blocked


# ---------------------------------------------------------------------------
# Subcommand 1: mine
# ---------------------------------------------------------------------------


def _mine_one_entry(entry: dict, work: dict, cand_gen: ModeIsolatedCandidateGenerator, negatives_per_row: int) -> dict:
    """Mine positive training rows and hard negatives for one focal assertion across supported modes."""
    focal_idx = entry["assertion_idx"]
    blocked = cand_gen.blocked_fundrefs
    active_ids = cand_gen.active_ids
    withdrawn = cand_gen.withdrawn
    ror_by_id = cand_gen.ror_by_id

    mode_pairs_checked = 0
    nil_modes: list[str] = []
    empty_query_modes: list[str] = []
    emitted_specs: list[tuple[str, str, str, list[str], list[str]]] = []

    for mode in entry.get("supported_modes") or ():
        mode_pairs_checked += 1
        gold = resolve_supervision_target(entry, mode, active_ids, withdrawn)
        if not gold:
            nil_modes.append(mode)
            continue
        q_text = serialize_mode_query(work, focal_idx, mode, blocked_fundrefs=blocked)
        if not q_text:
            empty_query_modes.append(mode)
            continue

        hard_negs = cand_gen.mine_hard_negatives(work, focal_idx, mode, gold, k=negatives_per_row)
        gold_set = set(gold)
        clean_negs: list[str] = []
        seen_negs: set[str] = set()
        for rid in hard_negs:
            if rid not in gold_set and rid not in seen_negs and rid in ror_by_id:
                seen_negs.add(rid)
                clean_negs.append(rid)

        valid_gold = [pos for pos in gold if pos in ror_by_id]
        for pos_ror in valid_gold:
            emitted_specs.append((mode, q_text, pos_ror, valid_gold, clean_negs))

    rows: list[dict] = []
    if emitted_specs:
        row_weight = float(entry["sample_weight"]) / len(emitted_specs)
        for mode, q_text, pos_ror, valid_gold, clean_negs in emitted_specs:
            rows.append(
                {
                    "record_id": entry["record_id"],
                    "assertion_idx": focal_idx,
                    "mode": mode,
                    "split_origin": entry["split_origin"],
                    "query": q_text,
                    "pos": pos_ror,
                    "pos_all": valid_gold,
                    "negs": clean_negs,
                    "weight": row_weight,
                }
            )

    return {
        "rows": rows,
        "mode_pairs_checked": mode_pairs_checked,
        "nil_modes": nil_modes,
        "empty_query_modes": empty_query_modes,
        "split_origin": entry["split_origin"],
    }


def _init_mine_worker(root_dir: str) -> None:
    blocked = load_all_blocked_fundref_ids(root_dir)
    _WORKER_CTX["cand_gen"] = ModeIsolatedCandidateGenerator(root_dir, blocked_fundrefs=blocked)


def _mine_worker_task(item: tuple[dict, dict, int]) -> dict:
    entry, work, negatives_per_row = item
    return _mine_one_entry(entry, work, _WORKER_CTX["cand_gen"], negatives_per_row)


def _mine_fork_task(item: tuple[dict, int]) -> dict:
    entry, negatives_per_row = item
    work = _WORKER_CTX["works_by_id"][entry["record_id"]]
    return _mine_one_entry(entry, work, _WORKER_CTX["cand_gen"], negatives_per_row)


def run_mine(args: argparse.Namespace) -> dict:
    """Mine mode-isolated contrastive training rows strictly from the `train` split."""
    t0 = time.time()
    blocked = load_all_blocked_fundref_ids(args.root_dir)
    cand_gen = ModeIsolatedCandidateGenerator(args.root_dir, blocked_fundrefs=blocked)

    card_lens: list[int] = []
    out_cards_f = None
    if getattr(args, "out_cards", None):
        _ensure_parent_dir(args.out_cards)
        out_cards_f = gzip.open(args.out_cards, "wt", encoding="utf-8")
    try:
        for rid, row in cand_gen.ror_by_id.items():
            card = format_compact_ror_card(
                row,
                blocked_fundrefs=blocked,
                relation_cap=CARD_RELATION_CAP,
                max_other_names=CARD_MAX_OTHER_NAMES,
            )
            card_lens.append(len(card))
            if out_cards_f is not None:
                out_cards_f.write(json.dumps({"ror_id": rid, "text": card}, ensure_ascii=False) + "\n")
    finally:
        if out_cards_f is not None:
            out_cards_f.close()

    cleaned_manifest = getattr(args, "cleaned_manifest", None)
    quarantined_keys = _load_quarantined_keys(cleaned_manifest)
    train_bundle = load_split_bundle(args.root_dir, "train", quarantined_keys=quarantined_keys)
    works_by_id = train_bundle["works_by_id"]
    focal_entries = train_bundle["focal_entries"]
    if args.limit and args.limit > 0:
        focal_entries = focal_entries[: args.limit]

    _log(
        f"[mine] Loaded train split: {len(works_by_id):,} works, {len(focal_entries):,} focal assertions, "
        f"{len(cand_gen.ror_by_id):,} ROR cards (blocked FundRefs={len(blocked)}, "
        f"quarantined_excluded={len(quarantined_keys) if quarantined_keys else 0})"
    )

    stats = {
        "split": "train",
        "ror_cards_count": len(card_lens),
        "ror_card_char_len": {
            "min": min(card_lens) if card_lens else 0,
            "mean": round(sum(card_lens) / len(card_lens), 2) if card_lens else 0.0,
            "max": max(card_lens) if card_lens else 0,
        },
        "total_focal_assertions": len(focal_entries),
        "positive_focal_assertions_emitted": 0,
        "skipped_all_nil_assertions": 0,
        "total_mode_pairs_checked": 0,
        "skipped_nil_mode_pairs": 0,
        "skipped_nil_by_mode": Counter(),
        "skipped_empty_query_pairs": 0,
        "total_emitted_rows": 0,
        "emitted_rows_by_mode": Counter(),
        "emitted_rows_by_split_origin": Counter(),
        "weight_sum_by_split_origin": defaultdict(float),
        "zero_negative_rows": 0,
        "neg_count_sum": 0,
        "neg_count_min": None,
        "neg_count_max": 0,
    }

    _ensure_parent_dir(args.out_train_rows)
    out_dir = os.path.dirname(os.path.abspath(args.out_train_rows))
    fd, tmp_out = tempfile.mkstemp(
        dir=out_dir,
        prefix=f".{os.path.basename(args.out_train_rows)}.",
        suffix=".tmp",
    )
    os.close(fd)

    def consume_result(res: dict, out_gz) -> None:
        stats["total_mode_pairs_checked"] += res["mode_pairs_checked"]
        for m in res["nil_modes"]:
            stats["skipped_nil_mode_pairs"] += 1
            stats["skipped_nil_by_mode"][m] += 1
        stats["skipped_empty_query_pairs"] += len(res["empty_query_modes"])
        rows = res["rows"]
        if not rows:
            stats["skipped_all_nil_assertions"] += 1
            return
        stats["positive_focal_assertions_emitted"] += 1
        for row in rows:
            out_gz.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["total_emitted_rows"] += 1
            stats["emitted_rows_by_mode"][row["mode"]] += 1
            stats["emitted_rows_by_split_origin"][row["split_origin"]] += 1
            stats["weight_sum_by_split_origin"][row["split_origin"]] += row["weight"]
            nc = len(row["negs"])
            stats["neg_count_sum"] += nc
            if nc == 0:
                stats["zero_negative_rows"] += 1
            stats["neg_count_min"] = nc if stats["neg_count_min"] is None else min(stats["neg_count_min"], nc)
            stats["neg_count_max"] = max(stats["neg_count_max"], nc)

    try:
        with gzip.open(tmp_out, "wt", encoding="utf-8") as out_gz:
            if args.workers and args.workers > 1:
                if _can_use_fork():
                    fork_pool, froze_gc = _open_fork_pool(
                        args.workers,
                        {"cand_gen": cand_gen, "works_by_id": works_by_id},
                    )
                    had_error = False
                    try:
                        tasks = ((e, args.negatives_per_row) for e in focal_entries)
                        for idx, res in enumerate(fork_pool.imap(_mine_fork_task, tasks, chunksize=128), 1):
                            consume_result(res, out_gz)
                            if idx % 10000 == 0:
                                _log(f"[mine] Processed {idx:,}/{len(focal_entries):,} assertions...")
                    except BaseException:
                        had_error = True
                        raise
                    finally:
                        _close_pool(fork_pool, had_error=had_error, clear_ctx=True, froze_gc=froze_gc)
                else:
                    ctx = mp.get_context("spawn")
                    with ctx.Pool(processes=args.workers, initializer=_init_mine_worker, initargs=(args.root_dir,)) as pool:
                        tasks = ((e, works_by_id[e["record_id"]], args.negatives_per_row) for e in focal_entries)
                        for idx, res in enumerate(pool.imap(_mine_worker_task, tasks, chunksize=64), 1):
                            consume_result(res, out_gz)
                            if idx % 10000 == 0:
                                _log(f"[mine] Processed {idx:,}/{len(focal_entries):,} assertions...")
            else:
                for idx, entry in enumerate(focal_entries, 1):
                    res = _mine_one_entry(entry, works_by_id[entry["record_id"]], cand_gen, args.negatives_per_row)
                    consume_result(res, out_gz)
                    if idx % 10000 == 0:
                        _log(f"[mine] Processed {idx:,}/{len(focal_entries):,} assertions...")

        os.replace(tmp_out, args.out_train_rows)
        tmp_out = None
    finally:
        if tmp_out is not None:
            try:
                os.unlink(tmp_out)
            except OSError:
                pass

    tot_w = sum(stats["weight_sum_by_split_origin"].values())
    summary = {
        "split": stats["split"],
        "cleaned_manifest": cleaned_manifest,
        "quarantined_keys_excluded": len(quarantined_keys) if quarantined_keys else 0,
        "negatives_per_row": args.negatives_per_row,
        "ror_cards_count": stats["ror_cards_count"],
        "ror_card_char_len": stats["ror_card_char_len"],
        "total_focal_assertions": stats["total_focal_assertions"],
        "positive_focal_assertions_emitted": stats["positive_focal_assertions_emitted"],
        "skipped_all_nil_assertions": stats["skipped_all_nil_assertions"],
        "total_mode_pairs_checked": stats["total_mode_pairs_checked"],
        "skipped_nil_mode_pairs": stats["skipped_nil_mode_pairs"],
        "skipped_nil_by_mode": dict(sorted(stats["skipped_nil_by_mode"].items())),
        "skipped_empty_query_pairs": stats["skipped_empty_query_pairs"],
        "total_emitted_rows": stats["total_emitted_rows"],
        "emitted_rows_by_mode": dict(sorted(stats["emitted_rows_by_mode"].items())),
        "emitted_rows_by_split_origin": dict(sorted(stats["emitted_rows_by_split_origin"].items())),
        "weight_sum_by_split_origin": {
            k: round(v, 8) for k, v in sorted(stats["weight_sum_by_split_origin"].items())
        },
        "weight_share_by_split_origin": {
            k: round(v / tot_w, 6) if tot_w > 0 else 0.0
            for k, v in sorted(stats["weight_sum_by_split_origin"].items())
        },
        "hard_negatives_stats": {
            "mean": round(stats["neg_count_sum"] / stats["total_emitted_rows"], 3)
            if stats["total_emitted_rows"]
            else 0.0,
            "min": stats["neg_count_min"] if stats["neg_count_min"] is not None else 0,
            "max": stats["neg_count_max"],
            "zero_negative_rows": stats["zero_negative_rows"],
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    stats_path = getattr(args, "out_stats", None) or _stats_path_for_rows(args.out_train_rows)
    _atomic_write_json(stats_path, summary)
    _log(
        f"[mine] Done in {summary['elapsed_seconds']}s -> {args.out_train_rows} "
        f"({summary['total_emitted_rows']:,} rows, {summary['skipped_nil_mode_pairs']:,} NIL mode pairs skipped, "
        f"weight shares={summary['weight_share_by_split_origin']})"
    )
    return summary


# ---------------------------------------------------------------------------
# Encoder & dense encoding helpers (lazy torch / transformers imports)
# ---------------------------------------------------------------------------


def _build_encoder_class():
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    class MeanPoolEncoder(torch.nn.Module):
        def __init__(self, model_name_or_path: str, revision: str | None = None):
            super().__init__()
            self.m = AutoModel.from_pretrained(model_name_or_path, revision=revision, add_pooling_layer=False)
            self.tok = AutoTokenizer.from_pretrained(model_name_or_path, revision=revision)

        def forward(self, input_ids, attention_mask):
            h = self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
            mask = attention_mask.unsqueeze(-1).float()
            return F.normalize((h * mask).sum(1) / mask.sum(1).clamp_min(1.0), dim=-1)

    return MeanPoolEncoder


def _mean_pool_normalize(hf_model, input_ids, attention_mask):
    import torch.nn.functional as F

    h = hf_model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
    mask = attention_mask.unsqueeze(-1).float()
    return F.normalize((h * mask).sum(1) / mask.sum(1).clamp_min(1.0), dim=-1)


def _encode_texts(
    hf_model,
    tokenizer,
    texts: list[str],
    prefix: str,
    max_length: int,
    batch_size: int,
    device,
    out_dtype=None,
    log_prefix: str | None = None,
):
    """Encode `texts` into normalized embeddings, length-sorted internally for minimal padding."""
    import torch

    if not texts:
        hidden = getattr(hf_model.config, "hidden_size", 768)
        dtype = out_dtype or (torch.float16 if device.type == "cuda" else torch.float32)
        return torch.empty((0, hidden), dtype=dtype, device=device)

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    n = len(texts)
    target_dtype = out_dtype or (torch.float16 if device.type == "cuda" else torch.float32)
    out = None

    hf_model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch_idx = order[start : start + batch_size]
            batch_texts = [prefix + texts[i] for i in batch_idx]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(device, non_blocking=True)
            mask = enc["attention_mask"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                emb = _mean_pool_normalize(hf_model, ids, mask)
            emb = emb.to(target_dtype)
            if out is None:
                out = torch.empty((n, emb.shape[1]), dtype=target_dtype, device=device)
            idx_tensor = torch.tensor(batch_idx, dtype=torch.long, device=device)
            out[idx_tensor] = emb
            if log_prefix and ((start // batch_size + 1) % 50 == 0 or start + batch_size >= n):
                _log(f"{log_prefix} {min(start + batch_size, n):,}/{n:,}")
    return out


# ---------------------------------------------------------------------------
# Subcommand 2: train
# ---------------------------------------------------------------------------


def run_train(args: argparse.Namespace) -> dict:
    """Fine-tune multilingual-e5-base on mined train rows and encode all ROR cards."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train_log.txt")
    logf = open(log_path, "w", encoding="utf-8")

    try:
        t_start = time.time()
        dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(args.seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)

        dev_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else dev.type
        _log(f"[train] Device: {dev_name}; args: {json.dumps(vars(args), default=str)}", logf)

        ror_ids, _, cards_by_id, blocked = load_ror_records_and_cards(args.root_dir)
        _log(f"[train] Loaded {len(ror_ids):,} ROR cards (blocked FundRefs={len(blocked)})", logf)

        extra_train_rows = getattr(args, "extra_train_rows", None)
        base_share = float(getattr(args, "base_train_weight_share", 0.55))
        rows, blend_meta = load_and_blend_train_rows(
            args.train_rows,
            extra_train_rows_path=extra_train_rows,
            base_train_weight_share=base_share,
            limit=args.limit,
            valid_ror_ids=cards_by_id,
        )
        _log(
            f"[train] Loaded {blend_meta['base_train_rows']:,} base rows from {args.train_rows}"
            + (
                f" + {blend_meta['extra_train_rows']:,} extra rows from {extra_train_rows} "
                f"(base_share={blend_meta['base_train_weight_share']})"
                if blend_meta["extra_train_rows"]
                else ""
            ),
            logf,
        )

        init_model = getattr(args, "init_model", None)
        model_source = init_model or args.base_model
        if (
            init_model
            and os.path.isdir(init_model)
            and not os.path.isfile(os.path.join(init_model, "config.json"))
            and os.path.isfile(os.path.join(init_model, "model", "config.json"))
        ):
            model_source = os.path.join(init_model, "model")
        model_revision = None if init_model else args.base_revision
        _log(
            f"[train] Initializing encoder from {model_source}"
            + (f" (revision={model_revision})" if model_revision else ""),
            logf,
        )
        EncoderCls = _build_encoder_class()
        model = EncoderCls(model_source, revision=model_revision).to(dev)
        tok = model.tok

        steps_per_epoch = (
            args.steps_per_epoch
            if args.steps_per_epoch is not None and args.steps_per_epoch > 0
            else max(1, len(rows) // args.batch_size)
        )
        total_steps = args.epochs * steps_per_epoch
        _log(
            f"[train] epochs={args.epochs}, steps_per_epoch={steps_per_epoch:,}, "
            f"total_steps={total_steps:,}, batch_size={args.batch_size}, negatives={args.negatives}",
            logf,
        )

        if total_steps > 0:
            weights = torch.tensor([max(0.0, float(r["weight"])) for r in rows], dtype=torch.double)
            if float(weights.sum()) <= 0.0:
                raise ValueError("Sum of training row weights must be positive")

            if args.gradient_checkpointing:
                model.m.gradient_checkpointing_enable()
            model.m.config.use_cache = False

            if dev.type == "cuda":
                try:
                    opt = torch.optim.AdamW(
                        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=True
                    )
                except (TypeError, RuntimeError):
                    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            warm = max(1, int(0.05 * total_steps))
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lambda s: min((s + 1) / warm, max(0.0, (total_steps - s) / max(1, total_steps - warm))),
            )

            rng = random.Random(args.seed)
            model.train()
            global_step = 0
            t_train = time.time()
            run_loss = torch.zeros((), dtype=torch.float32, device=dev)
            run_acc = torch.zeros((), dtype=torch.float32, device=dev)
            run_n = 0
            stride = 1 + args.negatives

            for epoch in range(args.epochs):
                gen = torch.Generator()
                gen.manual_seed(args.seed + epoch)
                sampler = torch.utils.data.WeightedRandomSampler(
                    weights,
                    num_samples=steps_per_epoch * args.batch_size,
                    replacement=True,
                    generator=gen,
                )
                sampled_indices = list(sampler)

                for s_idx in range(steps_per_epoch):
                    batch_idx = sampled_indices[s_idx * args.batch_size : (s_idx + 1) * args.batch_size]
                    batch = [rows[idx] for idx in batch_idx]

                    pos_by_query: dict[str, set[str]] = defaultdict(set)
                    for r in batch:
                        pos_by_query[r["query"]].update(r["pos_all"])

                    pid: list[str] = []
                    for r in batch:
                        pos_set = pos_by_query[r["query"]]
                        avail_negs = [x for x in r["negs"] if x not in pos_set and x in cards_by_id]
                        if len(avail_negs) >= args.negatives:
                            negs = rng.sample(avail_negs, args.negatives)
                        else:
                            negs = list(avail_negs)
                            used = set(negs)
                            while len(negs) < args.negatives:
                                x = ror_ids[rng.randrange(len(ror_ids))]
                                if x not in pos_set and x not in used:
                                    used.add(x)
                                    negs.append(x)
                        pid.append(r["pos"])
                        pid.extend(negs)

                    eq = tok(
                        [QUERY_PREFIX + r["query"] for r in batch],
                        padding=True,
                        truncation=True,
                        max_length=args.query_max_tokens,
                        return_tensors="pt",
                    )
                    ep = tok(
                        [PASSAGE_PREFIX + cards_by_id[x] for x in pid],
                        padding=True,
                        truncation=True,
                        max_length=args.record_max_tokens,
                        return_tensors="pt",
                    )

                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        q = model(eq["input_ids"].to(dev, non_blocking=True), eq["attention_mask"].to(dev, non_blocking=True))
                        p = model(ep["input_ids"].to(dev, non_blocking=True), ep["attention_mask"].to(dev, non_blocking=True))

                    scores = (q @ p.T) / args.temperature
                    where: dict[str, list[int]] = defaultdict(list)
                    for j, x in enumerate(pid):
                        where[x].append(j)

                    target = torch.arange(len(batch), device=dev) * stride
                    mask_cpu = torch.zeros((len(batch), len(pid)), dtype=torch.bool)
                    for i, r in enumerate(batch):
                        gold_col = i * stride
                        for x in pos_by_query[r["query"]]:
                            for j in where.get(x, ()):
                                if j != gold_col:
                                    mask_cpu[i, j] = True
                    mask = mask_cpu.to(dev, non_blocking=True)
                    scores = scores.masked_fill(mask, float("-inf"))

                    loss = F.cross_entropy(scores, target)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

                    global_step += 1
                    with torch.no_grad():
                        run_loss += loss.detach().float()
                        run_acc += (scores.detach().argmax(dim=1) == target).float().mean()
                    run_n += 1

                    if global_step % args.log_every == 0 or global_step == total_steps:
                        el = time.time() - t_train
                        eta_min = (total_steps - global_step) * el / global_step / 60.0
                        avg_loss = float(run_loss.item()) / run_n
                        avg_acc = float(run_acc.item()) / run_n
                        _log(
                            f"[train] epoch {epoch + 1}/{args.epochs} step {global_step}/{total_steps} "
                            f"loss={avg_loss:.4f} acc={avg_acc:.3f} "
                            f"lr={sched.get_last_lr()[0]:.2e} ({el / global_step:.2f}s/step, eta={eta_min:.1f}m)",
                            logf,
                        )
                        run_loss.zero_()
                        run_acc.zero_()
                        run_n = 0

            if args.gradient_checkpointing:
                model.m.gradient_checkpointing_disable()
            train_seconds = round(time.time() - t_train, 2)
        else:
            train_seconds = 0.0

        model_dir = os.path.join(args.out_dir, "model")
        os.makedirs(model_dir, exist_ok=True)
        model.eval()

        sample_queries = [r["query"] for r in rows[:16]]
        sample_cards = [cards_by_id[rid] for rid in ror_ids[:16]]
        ref_q = _encode_texts(model.m, tok, sample_queries, QUERY_PREFIX, args.query_max_tokens, 16, dev, out_dtype=torch.float32).cpu()
        ref_c = _encode_texts(model.m, tok, sample_cards, PASSAGE_PREFIX, args.record_max_tokens, 16, dev, out_dtype=torch.float32).cpu()

        save_dtype_str = getattr(args, "save_dtype", "float16")
        save_torch_dtype = torch.bfloat16 if save_dtype_str == "bfloat16" else torch.float16
        model.m.to(save_torch_dtype)
        model.m.save_pretrained(model_dir, safe_serialization=True)
        tok.save_pretrained(model_dir)

        retriever_config = {
            "base_model": args.base_model,
            "base_revision": args.base_revision,
            "init_model": init_model,
            "query_prefix": QUERY_PREFIX,
            "passage_prefix": PASSAGE_PREFIX,
            "query_max_tokens": args.query_max_tokens,
            "record_max_tokens": args.record_max_tokens,
            "pooling": "mean",
            "normalize": True,
            "relation_cap": CARD_RELATION_CAP,
            "max_other_names": CARD_MAX_OTHER_NAMES,
            "dtype": save_dtype_str,
            "temperature": args.temperature,
            "num_records": len(ror_ids),
        }
        _atomic_write_json(os.path.join(model_dir, "retriever_config.json"), retriever_config)

        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        reloaded = AutoModel.from_pretrained(model_dir)
        reloaded = (reloaded.half() if dev.type == "cuda" else reloaded.float()).to(dev).eval()
        got_q = _encode_texts(reloaded, tok, sample_queries, QUERY_PREFIX, args.query_max_tokens, 16, dev, out_dtype=torch.float32).cpu()
        got_c = _encode_texts(reloaded, tok, sample_cards, PASSAGE_PREFIX, args.record_max_tokens, 16, dev, out_dtype=torch.float32).cpu()
        reload_check = {
            "min_cosine_queries": round(float((ref_q * got_q).sum(1).min()), 6),
            "min_cosine_records": round(float((ref_c * got_c).sum(1).min()), 6),
        }
        _log(f"[train] Saved model to {model_dir}; reload_check={json.dumps(reload_check)}", logf)

        t_enc = time.time()
        all_card_texts = [cards_by_id[rid] for rid in ror_ids]
        vectors = _encode_texts(
            reloaded,
            tok,
            all_card_texts,
            PASSAGE_PREFIX,
            args.record_max_tokens,
            args.encode_batch_size,
            dev,
            out_dtype=torch.float16 if dev.type == "cuda" else torch.float32,
            log_prefix="[train] Encoding ROR cards",
        )
        vectors_fp16_cpu = vectors.to(torch.float16).cpu()
        vectors_path = os.path.join(args.out_dir, "ror_vectors.pt")
        _atomic_torch_save(
            {
                "ror_ids": ror_ids,
                "vectors": vectors_fp16_cpu,
                "config": retriever_config,
            },
            vectors_path,
        )
        encode_seconds = round(time.time() - t_enc, 2)
        _log(
            f"[train] Wrote {vectors_path} shape={tuple(vectors_fp16_cpu.shape)} dtype={vectors_fp16_cpu.dtype} in {encode_seconds}s",
            logf,
        )

        summary = {
            "base_model": args.base_model,
            "init_model": init_model,
            "train_rows": len(rows),
            **blend_meta,
            "epochs": args.epochs,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "batch_size": args.batch_size,
            "negatives": args.negatives,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "temperature": args.temperature,
            "seed": args.seed,
            "query_max_tokens": args.query_max_tokens,
            "record_max_tokens": args.record_max_tokens,
            "reload_check": reload_check,
            "train_seconds": train_seconds,
            "encode_seconds": encode_seconds,
            "total_seconds": round(time.time() - t_start, 2),
            "model_dir": model_dir,
            "vectors_path": vectors_path,
        }
        _atomic_write_json(os.path.join(args.out_dir, "train_summary.json"), summary)
        return summary
    finally:
        logf.close()


# ---------------------------------------------------------------------------
# Subcommand 3: eval_and_cache
# ---------------------------------------------------------------------------


def _has_non_latin_script(text: str) -> bool:
    """Return True if `text` contains any alphabetic character from a non-Latin script (CJK, Cyrillic, Arabic, etc.)."""
    for ch in text:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            if "LATIN" not in name:
                return True
    return False


def _has_parent_child_pair(gold_list: list[str], ror_by_id: dict[str, dict]) -> bool:
    if len(gold_list) < 2:
        return False
    gset = set(gold_list)
    for rid in gset:
        row = ror_by_id.get(rid)
        if not row:
            continue
        rels = row.get("relations") or {}
        for kind in ("parent", "child"):
            for item in rels.get(kind) or ():
                tid = item.get("id")
                if tid in gset and tid != rid:
                    return True
    return False


def _compute_pool_metrics(records: list[tuple[list[str], list[str], float]]) -> dict:
    """Compute micro link recall, query macro recall, ROR macro recall, and all-gold-in-pool recall."""
    pos_items = [(g, p, float(w)) for g, p, w in records if g]
    if not pos_items:
        return {
            "n_positive": 0,
            "n_gold_links": 0,
            "micro_link_recall": 0.0,
            "query_macro_recall": 0.0,
            "ror_macro_recall": 0.0,
            "all_gold_in_pool": 0.0,
        }

    tot_w = 0.0
    tot_links_w = 0.0
    tot_hits_w = 0.0
    sum_q_recall_w = 0.0
    sum_all_in_w = 0.0
    ror_hits_w: dict[str, float] = defaultdict(float)
    ror_tot_w: dict[str, float] = defaultdict(float)
    raw_links = 0

    for gold, pool, w in pos_items:
        gset = set(gold)
        pset = set(pool)
        hits = len(gset & pset)
        glen = len(gset)
        raw_links += glen
        tot_w += w
        tot_links_w += w * glen
        tot_hits_w += w * hits
        sum_q_recall_w += w * (hits / glen)
        sum_all_in_w += w * (1.0 if gset.issubset(pset) else 0.0)
        for rid in gset:
            ror_tot_w[rid] += w
            if rid in pset:
                ror_hits_w[rid] += w

    ror_macro = sum(ror_hits_w[r] / ror_tot_w[r] for r in ror_tot_w) / len(ror_tot_w)
    return {
        "n_positive": len(pos_items),
        "n_gold_links": raw_links,
        "micro_link_recall": round(tot_hits_w / tot_links_w, 6) if tot_links_w > 0 else 0.0,
        "query_macro_recall": round(sum_q_recall_w / tot_w, 6) if tot_w > 0 else 0.0,
        "ror_macro_recall": round(ror_macro, 6),
        "all_gold_in_pool": round(sum_all_in_w / tot_w, 6) if tot_w > 0 else 0.0,
    }


def _evaluate_query_records(
    eval_items: list[dict],
    ror_by_id: dict[str, dict],
    weighted: bool = False,
    unseen_set: set[str] | None = None,
) -> dict:
    """Compute dense R@{1,10,32,64}, lexical R@48, merged R@48, and required slices over `eval_items`."""

    def get_w(it: dict) -> float:
        return float(it["sample_weight"]) if weighted else 1.0

    def run_block(items: list[dict], gold_fn=None) -> dict:
        if gold_fn is None:
            gold_fn = lambda it: it["gold_ror_ids"]
        dense_1, dense_10, dense_32, dense_64, lex_48, merged_48 = [], [], [], [], [], []
        for it in items:
            g = gold_fn(it)
            if not g:
                continue
            w = get_w(it)
            d64 = it["dense_top64"]
            dense_1.append((g, d64[:1], w))
            dense_10.append((g, d64[:10], w))
            dense_32.append((g, d64[:32], w))
            dense_64.append((g, d64[:64], w))
            lex_48.append((g, it["lex_cands_48"], w))
            merged_48.append((g, it["merged_cands_48"], w))

        n_pos = len(dense_64)
        return {
            "n_queries": len(items),
            "n_positive": n_pos,
            "n_nil": len(items) - n_pos,
            "dense_1": _compute_pool_metrics(dense_1),
            "dense_10": _compute_pool_metrics(dense_10),
            "dense_32": _compute_pool_metrics(dense_32),
            "dense_64": _compute_pool_metrics(dense_64),
            "lexical_48": _compute_pool_metrics(lex_48),
            "merged_48": _compute_pool_metrics(merged_48),
        }

    out = run_block(eval_items)

    multi_items = [it for it in eval_items if len(it["gold_ror_ids"]) >= 2]
    pc_items = [it for it in multi_items if _has_parent_child_pair(it["gold_ror_ids"], ror_by_id)]
    non_latin_items = [it for it in eval_items if it["is_non_latin"]]
    latin_items = [it for it in eval_items if not it["is_non_latin"]]

    def slice_summary(items: list[dict], gold_fn=None) -> dict:
        blk = run_block(items, gold_fn=gold_fn)
        return {
            "n_queries": blk["n_queries"],
            "n_positive": blk["n_positive"],
            "dense_32": blk["dense_32"],
            "merged_48": blk["merged_48"],
            "lexical_48": blk["lexical_48"],
            "dense_64": blk["dense_64"],
        }

    out["slices"] = {
        "compound_multi_ror": slice_summary(multi_items),
        "parent_child_pairs": slice_summary(pc_items),
        "non_latin_script": slice_summary(non_latin_items),
        "latin_script": slice_summary(latin_items),
    }

    if unseen_set is not None:
        unseen_filtered = [
            it for it in eval_items if any(r in unseen_set for r in it["gold_ror_ids"])
        ]
        out["slices"]["sealed_unseen_2886_rors_only"] = slice_summary(
            unseen_filtered,
            gold_fn=lambda it: [r for r in it["gold_ror_ids"] if r in unseen_set],
        )

    return out


def _init_cand_worker(root_dir: str, compute_lex: bool = False) -> None:
    blocked = load_all_blocked_fundref_ids(root_dir)
    _WORKER_CTX["cand_gen"] = ModeIsolatedCandidateGenerator(root_dir, blocked_fundrefs=blocked)
    _WORKER_CTX["compute_lex"] = compute_lex


def _cand_one(
    cg: ModeIsolatedCandidateGenerator,
    work: dict,
    focal_idx: int,
    mode: str,
    dense_64: list[str],
    dense_k: int,
    cap: int,
    seed: int,
    compute_lex: bool,
) -> tuple[list[str], list[str], str]:
    san = sanitize_record_for_mode(work, focal_idx, mode, cg.blocked_fundrefs)
    lex_48 = (
        cg.generate_lexical_and_heuristic_candidates(work, focal_idx, mode, cap=cap, sanitized=san)
        if compute_lex
        else []
    )
    merged_48, pool_hash = cg.merge_and_shuffle_candidates(
        work,
        focal_idx,
        mode,
        dense_ror_ids=dense_64,
        dense_k=dense_k,
        cap=cap,
        seed=seed,
        shuffle=True,
        sanitized=san,
        lex_ror_ids=lex_48 if compute_lex else None,
    )
    return lex_48, merged_48, pool_hash


def _cand_worker_task(item: tuple) -> tuple[list[str], list[str], str]:
    if len(item) == 8:
        work, focal_idx, mode, dense_64, dense_k, cap, seed, compute_lex = item
    else:
        work, focal_idx, mode, dense_64, dense_k, cap, seed = item
        compute_lex = _WORKER_CTX["compute_lex"]
    return _cand_one(_WORKER_CTX["cand_gen"], work, focal_idx, mode, dense_64, dense_k, cap, seed, compute_lex)


def _cand_fork_task(
    item: tuple[str | dict, int, str, list[str], int, int, int, bool],
) -> tuple[list[str], list[str], str]:
    work_or_id, focal_idx, mode, dense_64, dense_k, cap, seed, compute_lex = item
    work = work_or_id if isinstance(work_or_id, dict) else _WORKER_CTX["works_by_id"][work_or_id]
    return _cand_one(_WORKER_CTX["cand_gen"], work, focal_idx, mode, dense_64, dense_k, cap, seed, compute_lex)


def _write_cached_candidates(rows: list[dict], out_path: str, cache_format: str) -> None:
    _ensure_parent_dir(out_path)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    fd, tmp_path = tempfile.mkstemp(
        dir=out_dir,
        prefix=f".{os.path.basename(out_path)}.",
        suffix=".tmp",
    )
    os.close(fd)
    try:
        if cache_format == "parquet":
            import pyarrow as pa
            import pyarrow.parquet as pq

            schema = pa.schema(
                [
                    ("record_id", pa.string()),
                    ("assertion_idx", pa.int32()),
                    ("mode", pa.string()),
                    ("query_text", pa.string()),
                    ("dense_top32", pa.list_(pa.string())),
                    ("dense_top64", pa.list_(pa.string())),
                    ("merged_cands_48", pa.list_(pa.string())),
                    ("pool_hash", pa.string()),
                    ("gold_ror_ids", pa.list_(pa.string())),
                    ("sample_weight", pa.float64()),
                    ("split_origin", pa.string()),
                    ("discrete_split", pa.string()),
                    ("label_status", pa.string()),
                    ("seq_no", pa.int64()),
                    ("num_occurrences", pa.int64()),
                ]
            )
            writer = pq.ParquetWriter(tmp_path, schema, compression="zstd")
            try:
                chunk_size = 8192
                for start in range(0, len(rows), chunk_size):
                    chunk = rows[start : start + chunk_size]
                    table = pa.Table.from_pylist(chunk, schema=schema)
                    writer.write_table(table)
            finally:
                writer.close()
        else:
            with gzip.open(tmp_path, "wt", encoding="utf-8") as gz:
                for row in rows:
                    gz.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _dense_search_unique_queries(
    unique_queries: list[str],
    hf_model,
    tokenizer,
    vectors,
    ror_ids: list[str],
    query_max_tokens: int,
    batch_size: int,
    top_k_dense: int,
    device,
    chunk_size: int = 1024,
) -> dict[str, list[str]]:
    """Encode unique query texts and retrieve top-k ROR IDs via exact matrix multiplication."""
    import torch

    if not unique_queries:
        return {}
    q_vecs = _encode_texts(
        hf_model,
        tokenizer,
        unique_queries,
        QUERY_PREFIX,
        query_max_tokens,
        batch_size,
        device,
        out_dtype=vectors.dtype,
    )
    results: dict[str, list[str]] = {}
    k = min(top_k_dense, len(ror_ids))
    with torch.no_grad():
        for start in range(0, len(unique_queries), chunk_size):
            sim = q_vecs[start : start + chunk_size] @ vectors.T
            _, top_idx = sim.float().topk(k, dim=1)
            for offset, idxs in enumerate(top_idx.cpu().tolist()):
                results[unique_queries[start + offset]] = [ror_ids[j] for j in idxs]
    return results


def _prepare_split_queries(
    split_name: str,
    root_dir: str,
    cand_gen: ModeIsolatedCandidateGenerator,
    limit: int = 0,
) -> tuple[dict[str, dict], list[dict]]:
    blocked = cand_gen.blocked_fundrefs
    active_ids = cand_gen.active_ids
    withdrawn = cand_gen.withdrawn

    if split_name == "benchmark_v2_16_aligned":
        bench = load_benchmark_bundle(root_dir)
        if limit and limit > 0:
            bench = bench[:limit]
        works_by_id: dict[str, dict] = {}
        items: list[dict] = []
        for b in bench:
            work = b["record"]
            rec_id = work.get("record_id") or f"benchmark:{b['seq_no']}"
            works_by_id[rec_id] = work
            focal_idx = int(b["focal_idx"])
            q_text = serialize_mode_query(work, focal_idx, "funder_string", blocked_fundrefs=blocked)
            if not q_text:
                continue
            items.append(
                {
                    "record_id": rec_id,
                    "assertion_idx": focal_idx,
                    "mode": "funder_string",
                    "query_text": q_text,
                    "gold_ror_ids": list(b["gold_ror_ids"]),
                    "sample_weight": float(b["weight"]),
                    "split_origin": "benchmark",
                    "discrete_split": str(b.get("nil_class") or "benchmark_positive"),
                    "label_status": "benchmark_aligned",
                    "seq_no": int(b["seq_no"]),
                    "num_occurrences": int(b["num_occurrences"]),
                    "is_non_latin": _has_non_latin_script(q_text),
                }
            )
        return works_by_id, items

    bundle = load_split_bundle(root_dir, split_name)
    works_by_id = bundle["works_by_id"]
    focal_entries = bundle["focal_entries"]
    if limit and limit > 0:
        focal_entries = focal_entries[:limit]

    items = []
    for entry in focal_entries:
        rec_id = entry["record_id"]
        work = works_by_id[rec_id]
        focal_idx = int(entry["assertion_idx"])
        for mode in entry.get("supported_modes") or ():
            q_text = serialize_mode_query(work, focal_idx, mode, blocked_fundrefs=blocked)
            if not q_text:
                continue
            gold = resolve_supervision_target(entry, mode, active_ids, withdrawn)
            items.append(
                {
                    "record_id": rec_id,
                    "assertion_idx": focal_idx,
                    "mode": mode,
                    "query_text": q_text,
                    "gold_ror_ids": gold,
                    "sample_weight": float(entry["sample_weight"]),
                    "split_origin": str(entry["split_origin"]),
                    "discrete_split": str(entry.get("discrete_split") or ""),
                    "label_status": str(entry.get("label_status") or ""),
                    "seq_no": -1,
                    "num_occurrences": 1,
                    "is_non_latin": _has_non_latin_script(q_text),
                }
            )
    return works_by_id, items


def run_eval_and_cache(args: argparse.Namespace) -> dict:
    """Evaluate dense, lexical/heuristic, and merged Stage-1 recall and cache candidate pools."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    t0 = time.time()

    blocked = load_all_blocked_fundref_ids(args.root_dir)
    cand_gen = ModeIsolatedCandidateGenerator(args.root_dir, blocked_fundrefs=blocked)

    workers = int(getattr(args, "workers", 1) or 1)
    fork_pool = None
    spawn_pool = None
    froze_gc = False
    if workers > 1 and _can_use_fork():
        fork_pool, froze_gc = _open_fork_pool(workers, {"cand_gen": cand_gen})

    had_error = False
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer

        dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

        cfg_path = os.path.join(args.model_dir, "retriever_config.json")
        query_max_tokens = args.query_max_tokens
        if os.path.exists(cfg_path) and query_max_tokens is None:
            with open(cfg_path, encoding="utf-8") as f:
                query_max_tokens = json.load(f).get("query_max_tokens", 384)
        query_max_tokens = query_max_tokens or 384

        _log(f"[eval_and_cache] Loading model from {args.model_dir} on {dev}")
        tok = AutoTokenizer.from_pretrained(args.model_dir)
        model = AutoModel.from_pretrained(args.model_dir)
        model = (model.half() if dev.type == "cuda" else model.float()).to(dev).eval()

        vec_blob = torch.load(args.vectors_path, map_location="cpu")
        vec_ror_ids: list[str] = vec_blob["ror_ids"]
        vectors = vec_blob["vectors"].to(dev, dtype=torch.float16 if dev.type == "cuda" else torch.float32)
        _log(f"[eval_and_cache] Loaded ROR vectors shape={tuple(vectors.shape)} dtype={vectors.dtype}")

        unseen_path = os.path.join(args.root_dir, "data", "splits", "unseen_ror_ids.json")
        with open(unseen_path, encoding="utf-8") as f:
            unseen_json = json.load(f)
        sealed_unseen_2886 = set(unseen_json["active_unseen_rors"])

        os.makedirs(args.out_candidates_dir, exist_ok=True)
        eval_splits = ("val", "test", "unseen_organizations", "benchmark_v2_16_aligned")
        all_splits = ("val", "test", "unseen_organizations", "benchmark_v2_16_aligned", "train")

        eval_report = {
            "metadata": {
                "model_dir": args.model_dir,
                "vectors_path": args.vectors_path,
                "top_k_dense": args.top_k_dense,
                "dense_k": args.dense_k,
                "cap": args.cap,
                "seed": args.seed,
                "query_max_tokens": query_max_tokens,
                "sealed_unseen_2886_count": len(sealed_unseen_2886),
                "cache_format": args.cache_format,
            },
            "splits": {},
            "cached_files": {},
        }

        ext = "parquet" if args.cache_format == "parquet" else "jsonl.gz"

        for split_name in all_splits:
            t_split = time.time()
            is_eval_split = split_name in eval_splits
            works_by_id, items = _prepare_split_queries(split_name, args.root_dir, cand_gen, limit=args.limit)
            unique_q = list(dict.fromkeys(it["query_text"] for it in items))
            _log(f"[eval_and_cache] {split_name}: {len(items):,} mode-queries ({len(unique_q):,} unique)...")

            dense_map = _dense_search_unique_queries(
                unique_q,
                model,
                tok,
                vectors,
                vec_ror_ids,
                query_max_tokens=query_max_tokens,
                batch_size=args.batch_size,
                top_k_dense=args.top_k_dense,
                device=dev,
            )

            if workers > 1 and items:
                tasks = (
                    (
                        works_by_id[it["record_id"]],
                        it["assertion_idx"],
                        it["mode"],
                        dense_map[it["query_text"]],
                        args.dense_k,
                        args.cap,
                        args.seed,
                        is_eval_split,
                    )
                    for it in items
                )
                if fork_pool is not None:
                    cand_results = list(fork_pool.imap(_cand_fork_task, tasks, chunksize=256))
                else:
                    if spawn_pool is None:
                        spawn_pool = mp.get_context("spawn").Pool(
                            processes=workers,
                            initializer=_init_cand_worker,
                            initargs=(args.root_dir, False),
                        )
                    cand_results = list(spawn_pool.imap(_cand_worker_task, tasks, chunksize=128))
            else:
                cand_results = [
                    _cand_one(
                        cand_gen,
                        works_by_id[it["record_id"]],
                        it["assertion_idx"],
                        it["mode"],
                        dense_map[it["query_text"]],
                        args.dense_k,
                        args.cap,
                        args.seed,
                        is_eval_split,
                    )
                    for it in items
                ]

            cache_rows: list[dict] = []
            for it, (lex_48, merged_48, pool_hash) in zip(items, cand_results):
                d64 = dense_map[it["query_text"]]
                it["dense_top32"] = d64[: args.dense_k]
                it["dense_top64"] = d64
                it["lex_cands_48"] = lex_48
                it["merged_cands_48"] = merged_48
                it["pool_hash"] = pool_hash
                cache_rows.append(
                    {
                        "record_id": it["record_id"],
                        "assertion_idx": it["assertion_idx"],
                        "mode": it["mode"],
                        "query_text": it["query_text"],
                        "dense_top32": it["dense_top32"],
                        "dense_top64": d64,
                        "merged_cands_48": merged_48,
                        "pool_hash": pool_hash,
                        "gold_ror_ids": it["gold_ror_ids"],
                        "sample_weight": it["sample_weight"],
                        "split_origin": it["split_origin"],
                        "discrete_split": it["discrete_split"],
                        "label_status": it["label_status"],
                        "seq_no": it["seq_no"],
                        "num_occurrences": it["num_occurrences"],
                    }
                )

            out_cache_path = os.path.join(args.out_candidates_dir, f"{split_name}_candidates.{ext}")
            _write_cached_candidates(cache_rows, out_cache_path, args.cache_format)
            eval_report["cached_files"][split_name] = {
                "path": out_cache_path,
                "rows": len(cache_rows),
            }

            if is_eval_split:
                unseen_arg = sealed_unseen_2886 if split_name == "unseen_organizations" else None
                if split_name == "benchmark_v2_16_aligned":
                    split_eval = {
                        "mode": "funder_string",
                        "unweighted": _evaluate_query_records(items, cand_gen.ror_by_id, weighted=False),
                        "occurrence_weighted": _evaluate_query_records(items, cand_gen.ror_by_id, weighted=True),
                    }
                else:
                    by_mode = {}
                    for mode in MODES:
                        m_items = [it for it in items if it["mode"] == mode]
                        if m_items:
                            by_mode[mode] = _evaluate_query_records(
                                m_items, cand_gen.ror_by_id, weighted=False, unseen_set=unseen_arg
                            )
                    split_eval = {
                        "overall_across_modes": _evaluate_query_records(
                            items, cand_gen.ror_by_id, weighted=False, unseen_set=unseen_arg
                        ),
                        "by_mode": by_mode,
                    }
                eval_report["splits"][split_name] = split_eval

            _log(f"[eval_and_cache] Finished {split_name} in {round(time.time() - t_split, 2)}s -> {out_cache_path}")
    except BaseException:
        had_error = True
        raise
    finally:
        _close_pool(fork_pool, had_error=had_error, clear_ctx=fork_pool is not None, froze_gc=froze_gc)
        _close_pool(spawn_pool, had_error=had_error)

    eval_report["metadata"]["elapsed_seconds"] = round(time.time() - t0, 2)
    _atomic_write_json(args.out_eval_json, eval_report)
    _log(f"[eval_and_cache] Saved evaluation report to {args.out_eval_json} ({eval_report['metadata']['elapsed_seconds']}s)")

    extra_works_paths = getattr(args, "extra_works_jsonl", None)
    if extra_works_paths:
        extra_args = argparse.Namespace(
            root_dir=args.root_dir,
            model_dir=args.model_dir,
            vectors_path=args.vectors_path,
            extra_works_jsonl=extra_works_paths,
            out_path=os.path.join(args.out_candidates_dir, f"extra_candidates.{ext}"),
            out_candidates_dir=args.out_candidates_dir,
            top_k_dense=args.top_k_dense,
            dense_k=args.dense_k,
            cap=args.cap,
            seed=args.seed,
            query_max_tokens=query_max_tokens,
            batch_size=args.batch_size,
            cache_format=args.cache_format,
            workers=args.workers,
            device=args.device,
            limit=args.limit,
        )
        run_cache_extra_works(extra_args)

    return eval_report


# ---------------------------------------------------------------------------
# Subcommand 3b: cache_extra_works
# ---------------------------------------------------------------------------


def _force_include_hard_negs_and_shuffle(
    merged_unshuffled: list[str],
    hard_neg_rors: list[str],
    gold_ror_ids: list[str],
    ror_by_id: dict[str, dict],
    cap: int,
    query_text: str,
    seed: int,
) -> list[str]:
    """Force-include `hard_neg_rors` into `merged_unshuffled[:cap]` (evicting tail non-gold entries) then shuffle."""
    merged = [r for r in dict.fromkeys(merged_unshuffled) if r in ror_by_id][:cap]
    hard_negs = [r for r in dict.fromkeys(hard_neg_rors or ()) if r in ror_by_id]
    if hard_negs:
        protected = set(gold_ror_ids or ()) | set(hard_negs)
        for hn in hard_negs:
            if hn in merged:
                continue
            if len(merged) < cap:
                merged.append(hn)
            else:
                evict_idx = next(
                    (i for i in range(len(merged) - 1, -1, -1) if merged[i] not in protected),
                    None,
                )
                if evict_idx is not None:
                    merged[evict_idx] = hn
    return deterministic_shuffle_candidates(merged, query_text, seed=seed)


def _prepare_extra_works_queries(
    extra_works_paths: list[str],
    cand_gen: ModeIsolatedCandidateGenerator,
    limit: int = 0,
) -> list[dict]:
    """Expand `--extra-works-jsonl` records into `(work, focal_idx, mode)` query items with `hard_neg_rors`."""
    blocked = cand_gen.blocked_fundrefs
    active_ids = cand_gen.active_ids
    withdrawn = cand_gen.withdrawn
    ror_by_id = cand_gen.ror_by_id

    items: list[dict] = []
    seen_keys: set[tuple[str, int, str]] = set()
    n_works = 0
    for path in extra_works_paths or ():
        if not path:
            continue
        for raw_idx, raw in enumerate(_iter_jsonl_gz(path)):
            if limit and n_works >= limit:
                break
            n_works += 1
            if isinstance(raw.get("assertions"), list):
                work = raw
                rid = str(work["record_id"])
                assertions = work["assertions"]
                has_flag = any("is_trainable_focal" in a for a in assertions)
                split_origin = str(work.get("split_origin") or work.get("origin") or "real_mined")
                work_hns = list(work.get("hard_neg_rors") or ())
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
                    sup_modes = list(a.get("supported_modes") or work.get("supported_modes") or ())
                    if not sup_modes:
                        try:
                            sup_modes = supported_modes_for_assertion(work, idx)
                        except Exception:
                            sup_modes = ["funder_string"] if (a.get("funder_name") or "").strip() else []
                    raw_hns = work_hns + list(a.get("hard_neg_rors") or ())
                    hard_negs = [r for r in _resolve_dedup_rors(raw_hns, active_ids, withdrawn) if r in ror_by_id]
                    named = lbl.get("named_ror_ids")
                    if named is None:
                        named = a.get("named_ror_ids") if a.get("named_ror_ids") is not None else (a.get("ror_ids") or ())
                    target_only = lbl.get("ror_ids_target_only")
                    if target_only is None:
                        target_only = a.get("ror_ids_target_only") if a.get("ror_ids_target_only") is not None else named
                    status = str(lbl.get("status") or a.get("label_status") or work.get("label_status") or (
                        "nil_verified" if not named else "gold_human"
                    ))
                    discrete_split = str(work.get("discrete_split") or split_origin)
                    sample_weight = float(a.get("sample_weight") or work.get("sample_weight") or 1.0)

                    for mode in sup_modes:
                        key = (rid, aidx, mode)
                        if key in seen_keys:
                            continue
                        q_text = serialize_mode_query(work, idx, mode, blocked_fundrefs=blocked)
                        if not q_text:
                            continue
                        seen_keys.add(key)
                        raw_gold = target_only if mode == "funder_string" else named
                        gold = [r for r in _resolve_dedup_rors(raw_gold, active_ids, withdrawn) if r in ror_by_id]
                        items.append({
                            "work": work,
                            "list_idx": idx,
                            "record_id": rid,
                            "assertion_idx": aidx,
                            "mode": mode,
                            "query_text": q_text,
                            "gold_ror_ids": gold,
                            "hard_neg_rors": hard_negs,
                            "sample_weight": sample_weight,
                            "split_origin": str(a.get("split_origin") or split_origin),
                            "discrete_split": discrete_split,
                            "label_status": status,
                        })
            else:
                rid = str(raw.get("record_id") or raw.get("item_id") or f"extra_{raw_idx}")
                aidx = int(raw.get("assertion_idx", 0))
                mode = str(raw.get("mode") or "funder_string")
                if mode not in MODES:
                    mode = "funder_string"
                q_text = raw.get("query_text") or raw.get("s") or ""
                if not q_text:
                    continue
                key = (rid, aidx, mode)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                raw_gold = raw.get("named_ror_ids")
                if raw_gold is None:
                    raw_gold = raw.get("gold_ror_ids") if raw.get("gold_ror_ids") is not None else (raw.get("ror_ids") or ())
                gold = [r for r in _resolve_dedup_rors(raw_gold, active_ids, withdrawn) if r in ror_by_id]
                raw_hns = list(raw.get("hard_neg_rors") or raw.get("negs") or ())
                hard_negs = [r for r in _resolve_dedup_rors(raw_hns, active_ids, withdrawn) if r in ror_by_id]
                work = {
                    "record_id": rid,
                    "assertions": [{"assertion_idx": aidx, "funder_name": raw.get("funder_name") or raw.get("text") or q_text}],
                }
                split_origin = str(raw.get("split_origin") or raw.get("origin") or "synthetic_minimal_pair")
                items.append({
                    "work": work,
                    "list_idx": 0,
                    "record_id": rid,
                    "assertion_idx": aidx,
                    "mode": mode,
                    "query_text": q_text,
                    "gold_ror_ids": gold,
                    "hard_neg_rors": hard_negs,
                    "sample_weight": float(raw.get("sample_weight") or raw.get("w") or 1.0),
                    "split_origin": split_origin,
                    "discrete_split": str(raw.get("discrete_split") or split_origin),
                    "label_status": str(raw.get("label_status") or ("nil_verified" if not gold else "gold_human")),
                })
    return items


def _init_extra_cand_worker(root_dir: str) -> None:
    blocked = load_all_blocked_fundref_ids(root_dir)
    _WORKER_CTX["cand_gen"] = ModeIsolatedCandidateGenerator(root_dir, blocked_fundrefs=blocked)


def _extra_cand_one(
    cg: ModeIsolatedCandidateGenerator,
    work: dict,
    list_idx: int,
    mode: str,
    d64: list[str],
    dense_k: int,
    cap: int,
    seed: int,
    hard_neg_rors: list[str],
    gold_ror_ids: list[str],
    query_text: str,
) -> tuple[list[str], str]:
    merged_unshuffled, pool_hash = cg.merge_and_shuffle_candidates(
        work,
        list_idx,
        mode,
        dense_ror_ids=d64,
        dense_k=dense_k,
        cap=cap,
        seed=seed,
        shuffle=False,
        query_text=query_text,
    )
    merged_48 = _force_include_hard_negs_and_shuffle(
        merged_unshuffled=merged_unshuffled,
        hard_neg_rors=hard_neg_rors,
        gold_ror_ids=gold_ror_ids,
        ror_by_id=cg.ror_by_id,
        cap=cap,
        query_text=query_text,
        seed=seed,
    )
    return merged_48, pool_hash


def _extra_cand_worker_task(
    item: tuple[dict, int, str, list[str], int, int, int, list[str], list[str], str],
) -> tuple[list[str], str]:
    work, list_idx, mode, d64, dense_k, cap, seed, hard_neg_rors, gold_ror_ids, query_text = item
    return _extra_cand_one(
        _WORKER_CTX["cand_gen"],
        work,
        list_idx,
        mode,
        d64,
        dense_k,
        cap,
        seed,
        hard_neg_rors,
        gold_ror_ids,
        query_text,
    )


def _extra_cand_fork_task(item: tuple[int, list[str], int, int, int]) -> tuple[list[str], str]:
    idx, d64, dense_k, cap, seed = item
    it = _WORKER_CTX["extra_items"][idx]
    return _extra_cand_one(
        _WORKER_CTX["cand_gen"],
        it["work"],
        it["list_idx"],
        it["mode"],
        d64,
        dense_k,
        cap,
        seed,
        it["hard_neg_rors"],
        it["gold_ror_ids"],
        it["query_text"],
    )


def run_cache_extra_works(args: argparse.Namespace, dense_search_fn=None) -> dict:
    """Encode `--extra-works-jsonl` queries with Stage 1 retriever, merge lexical + hard_neg_rors, and write parquet/jsonl.gz."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    t0 = time.time()

    ext = "parquet" if args.cache_format == "parquet" else "jsonl.gz"
    out_path = getattr(args, "out_path", None)
    if not out_path:
        if not getattr(args, "out_candidates_dir", None):
            raise ValueError("Provide either --out-path or --out-candidates-dir")
        out_path = os.path.join(args.out_candidates_dir, f"extra_candidates.{ext}")

    blocked = load_all_blocked_fundref_ids(args.root_dir)
    cand_gen = ModeIsolatedCandidateGenerator(args.root_dir, blocked_fundrefs=blocked)
    items = _prepare_extra_works_queries(args.extra_works_jsonl, cand_gen, limit=getattr(args, "limit", 0))
    unique_q = list(dict.fromkeys(it["query_text"] for it in items))
    _log(f"[cache_extra_works] {len(items):,} mode-queries ({len(unique_q):,} unique) from {args.extra_works_jsonl}")

    workers = int(getattr(args, "workers", 1) or 1)
    fork_pool = None
    froze_gc = False
    if workers > 1 and items and _can_use_fork():
        fork_pool, froze_gc = _open_fork_pool(
            workers,
            {"cand_gen": cand_gen, "extra_items": items},
        )

    had_error = False
    try:
        if dense_search_fn is not None:
            dense_map = dense_search_fn(
                unique_q,
                args.model_dir,
                args.vectors_path,
                top_k_dense=args.top_k_dense,
                batch_size=args.batch_size,
                device=args.device,
            )
        else:
            import torch
            from transformers import AutoModel, AutoTokenizer

            dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
            cfg_path = os.path.join(args.model_dir, "retriever_config.json")
            query_max_tokens = getattr(args, "query_max_tokens", None)
            if os.path.exists(cfg_path) and query_max_tokens is None:
                with open(cfg_path, encoding="utf-8") as f:
                    query_max_tokens = json.load(f).get("query_max_tokens", 384)
            query_max_tokens = query_max_tokens or 384

            tok = AutoTokenizer.from_pretrained(args.model_dir)
            model = AutoModel.from_pretrained(args.model_dir)
            model = (model.half() if dev.type == "cuda" else model.float()).to(dev).eval()
            vec_blob = torch.load(args.vectors_path, map_location="cpu")
            vec_ror_ids: list[str] = vec_blob["ror_ids"]
            vectors = vec_blob["vectors"].to(dev, dtype=torch.float16 if dev.type == "cuda" else torch.float32)

            dense_map = _dense_search_unique_queries(
                unique_q,
                model,
                tok,
                vectors,
                vec_ror_ids,
                query_max_tokens=query_max_tokens,
                batch_size=args.batch_size,
                top_k_dense=args.top_k_dense,
                device=dev,
            )

        if workers > 1 and items:
            if fork_pool is not None:
                tasks = (
                    (idx, dense_map.get(it["query_text"], []), args.dense_k, args.cap, args.seed)
                    for idx, it in enumerate(items)
                )
                extra_results = list(fork_pool.imap(_extra_cand_fork_task, tasks, chunksize=256))
            else:
                ctx = mp.get_context("spawn")
                with ctx.Pool(
                    processes=workers,
                    initializer=_init_extra_cand_worker,
                    initargs=(args.root_dir,),
                ) as pool:
                    tasks = (
                        (
                            it["work"],
                            it["list_idx"],
                            it["mode"],
                            dense_map.get(it["query_text"], []),
                            args.dense_k,
                            args.cap,
                            args.seed,
                            it["hard_neg_rors"],
                            it["gold_ror_ids"],
                            it["query_text"],
                        )
                        for it in items
                    )
                    extra_results = list(pool.imap(_extra_cand_worker_task, tasks, chunksize=128))
        else:
            extra_results = [
                _extra_cand_one(
                    cand_gen,
                    it["work"],
                    it["list_idx"],
                    it["mode"],
                    dense_map.get(it["query_text"], []),
                    args.dense_k,
                    args.cap,
                    args.seed,
                    it["hard_neg_rors"],
                    it["gold_ror_ids"],
                    it["query_text"],
                )
                for it in items
            ]
    except BaseException:
        had_error = True
        raise
    finally:
        _close_pool(fork_pool, had_error=had_error, clear_ctx=fork_pool is not None, froze_gc=froze_gc)

    cache_rows: list[dict] = []
    for it, (merged_48, pool_hash) in zip(items, extra_results):
        d64 = dense_map.get(it["query_text"], [])
        cache_rows.append({
            "record_id": it["record_id"],
            "assertion_idx": it["assertion_idx"],
            "mode": it["mode"],
            "query_text": it["query_text"],
            "dense_top32": d64[: args.dense_k],
            "dense_top64": d64,
            "merged_cands_48": merged_48,
            "pool_hash": pool_hash,
            "gold_ror_ids": it["gold_ror_ids"],
            "sample_weight": it["sample_weight"],
            "split_origin": it["split_origin"],
            "discrete_split": it["discrete_split"],
            "label_status": it["label_status"],
            "seq_no": -1,
            "num_occurrences": 1,
        })

    _write_cached_candidates(cache_rows, out_path, args.cache_format)
    elapsed = round(time.time() - t0, 2)
    _log(f"[cache_extra_works] Wrote {len(cache_rows):,} rows -> {out_path} in {elapsed}s")
    return {"out_path": out_path, "rows": len(cache_rows), "elapsed_seconds": elapsed}


# ---------------------------------------------------------------------------
# Subcommand 4: run_all
# ---------------------------------------------------------------------------


def _run_step_with_sentinel(sentinel_path: str, force: bool, step_name: str, fn) -> None:
    if not force and os.path.exists(sentinel_path):
        _log(f"[run_all] Skipping {step_name} (sentinel exists: {sentinel_path})")
        return
    fn()
    _atomic_write_json(sentinel_path, {"step": step_name, "completed_at": time.time()})


def run_all(args: argparse.Namespace) -> None:
    """Run mine -> train -> eval_and_cache with atomic sentinel resume checks."""
    os.makedirs(args.work_dir, exist_ok=True)
    train_rows_path = os.path.join(args.work_dir, "train_rows.jsonl.gz")
    train_stats_path = os.path.join(args.work_dir, "train_rows.stats.json")
    retriever_dir = os.path.join(args.work_dir, "retriever")
    candidates_dir = args.out_candidates_dir or os.path.join(args.work_dir, "candidates")
    eval_json_path = args.out_eval_json or os.path.join(args.work_dir, "stage1_retrieval_eval.json")

    mine_args = argparse.Namespace(
        root_dir=args.root_dir,
        out_train_rows=train_rows_path,
        out_stats=train_stats_path,
        out_cards=None,
        cleaned_manifest=getattr(args, "cleaned_manifest", None),
        negatives_per_row=args.negatives_per_row,
        workers=args.workers,
        limit=args.limit,
    )
    _run_step_with_sentinel(
        os.path.join(args.work_dir, "mine.done"),
        args.force,
        "mine",
        lambda: run_mine(mine_args),
    )

    train_args = argparse.Namespace(
        root_dir=args.root_dir,
        train_rows=train_rows_path,
        extra_train_rows=getattr(args, "extra_train_rows", None),
        base_train_weight_share=getattr(args, "base_train_weight_share", 0.55),
        out_dir=retriever_dir,
        base_model=args.base_model,
        base_revision=args.base_revision,
        init_model=getattr(args, "init_model", None),
        query_max_tokens=args.query_max_tokens,
        record_max_tokens=args.record_max_tokens,
        batch_size=args.batch_size,
        negatives=args.negatives,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        lr=args.lr,
        weight_decay=args.weight_decay,
        temperature=args.temperature,
        seed=args.seed,
        gradient_checkpointing=args.gradient_checkpointing,
        encode_batch_size=args.encode_batch_size,
        save_dtype=args.save_dtype,
        log_every=args.log_every,
        device=args.device,
        limit=args.limit,
    )
    _run_step_with_sentinel(
        os.path.join(args.work_dir, "train.done"),
        args.force,
        "train",
        lambda: run_train(train_args),
    )

    eval_args = argparse.Namespace(
        root_dir=args.root_dir,
        model_dir=os.path.join(retriever_dir, "model"),
        vectors_path=os.path.join(retriever_dir, "ror_vectors.pt"),
        out_eval_json=eval_json_path,
        out_candidates_dir=candidates_dir,
        extra_works_jsonl=getattr(args, "extra_works_jsonl", None),
        top_k_dense=args.top_k_dense,
        dense_k=args.dense_k,
        cap=args.cap,
        seed=args.seed,
        query_max_tokens=args.query_max_tokens,
        batch_size=args.eval_batch_size,
        cache_format=args.cache_format,
        workers=args.workers,
        device=args.device,
        limit=args.limit,
    )
    _run_step_with_sentinel(
        os.path.join(args.work_dir, "eval_and_cache.done"),
        args.force,
        "eval_and_cache",
        lambda: run_eval_and_cache(eval_args),
    )


# ---------------------------------------------------------------------------
# CLI Parser
# ---------------------------------------------------------------------------


def _add_shared_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--base-model", default="intfloat/multilingual-e5-base")
    p.add_argument("--base-revision", default=None)
    p.add_argument("--init-model", default=None)
    p.add_argument("--query-max-tokens", type=int, default=384)
    p.add_argument("--record-max-tokens", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--negatives", type=int, default=3)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--steps-per-epoch", type=int, default=1800)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--temperature", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=1363)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--encode-batch-size", type=int, default=512)
    p.add_argument("--save-dtype", choices=("float16", "bfloat16"), default="float16")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--device", default=None)
    p.add_argument("--extra-train-rows", default=None)
    p.add_argument(
        "--base-train-weight-share",
        "--base-weight-share",
        dest="base_train_weight_share",
        type=float,
        default=0.55,
    )


def build_parser() -> argparse.ArgumentParser:
    root_default = default_root_dir()
    ap = argparse.ArgumentParser(description="Stage 1 dense retriever mining, training, evaluation, and caching.")
    sub = ap.add_subparsers(dest="command", required=True)

    p_mine = sub.add_parser("mine", help="Mine mode-isolated hard-negative training rows strictly from train.")
    p_mine.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    p_mine.add_argument("--out-train-rows", required=True)
    p_mine.add_argument("--out-stats", default=None)
    p_mine.add_argument("--out-cards", default=None)
    p_mine.add_argument("--cleaned-manifest", default=None)
    p_mine.add_argument("--negatives-per-row", type=int, default=8)
    p_mine.add_argument("--workers", type=int, default=1)
    p_mine.add_argument("--limit", type=int, default=0)

    p_train = sub.add_parser("train", help="Fine-tune multilingual-e5-base and encode all ROR cards.")
    p_train.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    p_train.add_argument("--train-rows", required=True)
    p_train.add_argument("--out-dir", required=True)
    p_train.add_argument("--limit", type=int, default=0)
    _add_shared_train_args(p_train)

    p_eval = sub.add_parser("eval_and_cache", help="Evaluate Recall@K across splits/modes and cache Stage-1 pools.")
    p_eval.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    p_eval.add_argument("--model-dir", required=True)
    p_eval.add_argument("--vectors-path", required=True)
    p_eval.add_argument("--out-eval-json", required=True)
    p_eval.add_argument("--out-candidates-dir", required=True)
    p_eval.add_argument("--extra-works-jsonl", action="extend", nargs="+", default=None)
    p_eval.add_argument("--top-k-dense", type=int, default=64)
    p_eval.add_argument("--dense-k", type=int, default=32)
    p_eval.add_argument("--cap", type=int, default=48)
    p_eval.add_argument("--seed", type=int, default=1363)
    p_eval.add_argument("--query-max-tokens", type=int, default=None)
    p_eval.add_argument("--batch-size", type=int, default=256)
    p_eval.add_argument("--cache-format", choices=("parquet", "jsonl.gz"), default="parquet")
    p_eval.add_argument("--workers", type=int, default=1)
    p_eval.add_argument("--device", default=None)
    p_eval.add_argument("--limit", type=int, default=0)

    p_ce = sub.add_parser("cache_extra_works", help="Cache dense+lexical merged@48 candidates for --extra-works-jsonl.")
    p_ce.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    p_ce.add_argument("--model-dir", required=True)
    p_ce.add_argument("--vectors-path", required=True)
    p_ce.add_argument("--extra-works-jsonl", action="extend", nargs="+", required=True)
    p_ce.add_argument("--out-path", default=None)
    p_ce.add_argument("--out-candidates-dir", default=None)
    p_ce.add_argument("--top-k-dense", type=int, default=64)
    p_ce.add_argument("--dense-k", type=int, default=32)
    p_ce.add_argument("--cap", type=int, default=48)
    p_ce.add_argument("--seed", type=int, default=1363)
    p_ce.add_argument("--query-max-tokens", type=int, default=None)
    p_ce.add_argument("--batch-size", type=int, default=256)
    p_ce.add_argument("--cache-format", choices=("parquet", "jsonl.gz"), default="parquet")
    p_ce.add_argument("--workers", type=int, default=1)
    p_ce.add_argument("--device", default=None)
    p_ce.add_argument("--limit", type=int, default=0)

    p_all = sub.add_parser("run_all", help="Chain mine -> train -> eval_and_cache with sentinel resume checks.")
    p_all.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    p_all.add_argument("--work-dir", "--out-dir", dest="work_dir", required=True)
    p_all.add_argument("--out-eval-json", default=None)
    p_all.add_argument("--out-candidates-dir", default=None)
    p_all.add_argument("--extra-works-jsonl", action="extend", nargs="+", default=None)
    p_all.add_argument("--cleaned-manifest", default=None)
    p_all.add_argument("--negatives-per-row", type=int, default=8)
    p_all.add_argument("--top-k-dense", type=int, default=64)
    p_all.add_argument("--dense-k", type=int, default=32)
    p_all.add_argument("--cap", type=int, default=48)
    p_all.add_argument("--eval-batch-size", type=int, default=256)
    p_all.add_argument("--cache-format", choices=("parquet", "jsonl.gz"), default="parquet")
    p_all.add_argument("--workers", type=int, default=1)
    p_all.add_argument("--limit", type=int, default=0)
    p_all.add_argument("--force", action="store_true")
    _add_shared_train_args(p_all)

    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "mine":
        run_mine(args)
    elif args.command == "train":
        run_train(args)
    elif args.command == "eval_and_cache":
        run_eval_and_cache(args)
    elif args.command == "cache_extra_works":
        run_cache_extra_works(args)
    elif args.command == "run_all":
        run_all(args)


if __name__ == "__main__":
    main()
