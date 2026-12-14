"""Measure warm throughput and verify exact candidate, packed backward, and sharded output parity.

    python jobs/benchmark_match.py --records dataset/data/ror_records \\
        --lookups dataset/data/lookups \\
        --dataset-dir dataset \\
        --retriever adambuttrick/funder-set-point-retriever-e5-base \\
        --set-model adambuttrick/funder-set-point-set-model-mmbert-base \\
        --record-vectors ror_vectors.pt --json-out benchmark_report.json

Benchmarks warm Stage 1 (dense + lexical), Stage 2 packed mmBERT-base, end-to-end
FunderMatcher.match, and cross-chunk --dedup-cache corpus throughput alongside peak
CUDA memory (GiB) on Mode 1 strings and Mode 4/5 contextual works. Also checks exact
candidate equivalence between single-pass phase="full" (workers=1), explicit two-phase
head+tail lexical dispatch, and FunderMatcher.candidates, runs a packed flash_attention_2
forward+backward autograd check when CUDA + flash_attn are available, and checks output
equivalence between single-process match run and 2-shard jobs/shards.py (hash and contiguous).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import gzip
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time

from funder_set_point.data_loader import sanitize_record_for_mode
from funder_set_point.match import (
    DEFAULT_FAST_MODEL,
    DEFAULT_RETRIEVER_REPO,
    DEFAULT_SET_MODEL_REPO,
    FunderMatcher,
    _normalize_item,
    unique,
)
from funder_set_point.records import default_root_dir, resolve_benchmark_path, resolve_ror
from funder_set_point.serialize import best_available_mode

_CHUNK_TIMING_RE = re.compile(r"(\d+)\s+rows done:\s+(\d+)\s+in\s+([0-9.]+)\s+s")
_CONTEXTUAL_MODES = frozenset({"work_metadata", "statement_and_assertions"})


def _open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def _write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: str) -> list[dict]:
    with _open_text(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_json_atomic(path: str, payload: dict) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp: str | None = None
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
            json.dump(payload, f, indent=2)
            f.write("\n")
            f.flush()
            with contextlib.suppress(OSError):
                os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp is not None:
            with contextlib.suppress(OSError):
                if os.path.exists(tmp):
                    os.unlink(tmp)
        raise


def _normalize_shard_device(device: str | None) -> str | None:
    """Strip explicit non-zero CUDA ordinals because shards.py isolates each worker to one visible GPU."""
    if not device:
        return None
    if device.startswith("cuda:"):
        try:
            if int(device.split(":", 1)[1]) > 0:
                return None
        except ValueError:
            pass
    return device


def _build_match_cli_args(
    *,
    records_dir: str,
    lookups_dir: str | None,
    retriever: str,
    set_model: str,
    record_vectors: str | None,
    dense_k: int,
    cap: int,
    seed: int,
    batch_size: int,
    batch_tokens: int,
    workers: int,
    device: str | None,
    no_compile: bool,
    fast: bool = False,
    fast_model: str | None = None,
    fast_cache: str | None = None,
    quantize_index: bool = False,
) -> list[str]:
    use_fast = bool(fast or fast_model)
    args = [
        "--records", records_dir,
        "--dense-k", str(dense_k),
        "--cap", str(cap),
        "--seed", str(seed),
        "--batch-size", str(batch_size),
        "--batch-tokens", str(batch_tokens),
        "--workers", str(max(1, workers)),
    ]
    if use_fast:
        args.append("--fast")
        if fast_model:
            args.extend(["--fast-model", fast_model])
        if fast_cache:
            args.extend(["--fast-cache", fast_cache])
        if quantize_index:
            args.append("--quantize-index")
    else:
        args.extend(["--retriever", retriever, "--set-model", set_model])
        if record_vectors:
            args.extend(["--record-vectors", record_vectors])
    if lookups_dir:
        args.extend(["--lookups", lookups_dir])
    if device:
        args.extend(["--device", device])
    if no_compile:
        args.append("--no-compile")
    return args


def load_mode1_items(path: str, limit: int = 0) -> tuple[list[dict], list[int]]:
    """Load unique Mode 1 query rows and occurrence weights from benchmark, works, or text files."""
    seen: dict[str, int] = {}
    rows: list[dict] = []
    weights: list[int] = []

    def _add(text: str, weight: int) -> None:
        s = text.strip()
        if not s:
            return
        idx = seen.get(s)
        if idx is not None:
            weights[idx] += max(1, weight)
            return
        if limit > 0 and len(rows) >= limit:
            return
        seen[s] = len(rows)
        rows.append({"id": f"m1_{len(rows)}", "text": s})
        weights.append(max(1, weight))

    if path.endswith((".txt", ".txt.gz")):
        with _open_text(path) as f:
            for line in f:
                _add(line.rstrip("\r\n"), 1)
        return rows, weights

    with _open_text(path) as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                continue
            if "input" in obj:
                _add(str(obj["input"]), int(obj.get("num_occurrences", 1)))
            elif isinstance(obj.get("assertions"), list):
                for assn in obj["assertions"]:
                    if isinstance(assn, dict) and assn.get("funder_name"):
                        _add(str(assn["funder_name"]), 1)
            elif obj.get("text") is not None:
                _add(str(obj["text"]), int(obj.get("num_occurrences", 1)))
            elif obj.get("name") or obj.get("funder_name"):
                _add(str(obj.get("name") or obj.get("funder_name")), int(obj.get("num_occurrences", 1)))
    return rows, weights


def build_repeated_corpus(
    unique_rows: list[dict],
    weights: list[int],
    size: int,
    seed: int = 1363,
) -> list[dict]:
    """Build a deterministic repeated Mode 1 corpus preserving Zipfian occurrence skew."""
    if size <= 0 or not unique_rows:
        return []
    if len(weights) != len(unique_rows):
        raise ValueError(f"weights length ({len(weights)}) != unique_rows length ({len(unique_rows)})")
    if all(w == weights[0] for w in weights) and len(unique_rows) > 1:
        draw_weights = [1.0 / (rank + 1) for rank in range(len(unique_rows))]
    else:
        draw_weights = [float(max(1, w)) for w in weights]
    rng = random.Random(seed)
    sampled = rng.choices(unique_rows, weights=draw_weights, k=size)
    return [{"id": f"corp_{i}", "text": row["text"]} for i, row in enumerate(sampled)]


def load_contextual_works(path: str, limit: int = 0) -> tuple[list[dict], dict[str, int]]:
    """Load canonical works prioritizing Mode 4/5 contextual works and tally assertion modes."""
    contextual: list[dict] = []
    fallback: list[dict] = []
    with _open_text(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict) or not isinstance(rec.get("assertions"), list) or not rec["assertions"]:
                continue
            modes = [best_available_mode(rec, focal_idx=i) for i in range(len(rec["assertions"]))]
            if any(m in _CONTEXTUAL_MODES for m in modes):
                contextual.append(rec)
                if limit > 0 and len(contextual) >= limit:
                    break
            elif limit <= 0 or len(fallback) < limit:
                fallback.append(rec)
    selected = contextual if contextual else fallback
    if limit > 0:
        selected = selected[:limit]
    mode_counts: collections.Counter[str] = collections.Counter()
    for rec in selected:
        for i in range(len(rec["assertions"])):
            mode_counts[best_available_mode(rec, focal_idx=i)] += 1
    return selected, dict(sorted(mode_counts.items()))


def _cuda_device(matcher: FunderMatcher):
    for comp in (getattr(matcher, "set_model", None), getattr(matcher, "retriever", None)):
        dev = getattr(comp, "device", None)
        if dev is not None and getattr(dev, "type", None) == "cuda":
            return dev
    return None


def _cuda_sync(dev) -> None:
    if dev is None or getattr(dev, "type", None) != "cuda":
        return
    import torch

    torch.cuda.synchronize(dev)


def _cuda_reset_peak(dev) -> None:
    if dev is None or getattr(dev, "type", None) != "cuda":
        return
    import torch

    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)


def _cuda_peak_gib(dev) -> float:
    if dev is None or getattr(dev, "type", None) != "cuda":
        return 0.0
    import torch

    torch.cuda.synchronize(dev)
    return round(torch.cuda.max_memory_allocated(dev) / (1024**3), 4)


def _collect_hardware_info(matcher: FunderMatcher, workers: int, batch_tokens: int, compile_enabled: bool) -> dict:
    info: dict = {
        "vcpus": os.cpu_count() or 1,
        "workers": workers,
        "batch_tokens": batch_tokens,
        "torch_compile": compile_enabled,
        "cuda_available": False,
        "device_name": "cpu",
        "flash_attn_version": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            dev = _cuda_device(matcher)
            idx = dev.index if (dev is not None and dev.index is not None) else torch.cuda.current_device()
            info["device_name"] = torch.cuda.get_device_name(idx)
            info["cuda_version"] = torch.version.cuda
    except Exception:
        pass
    try:
        import flash_attn

        info["flash_attn_version"] = getattr(flash_attn, "__version__", "installed")
    except Exception:
        pass
    return info


def measure_workload(
    matcher: FunderMatcher,
    items: list,
    repeat: int,
    batch_size: int,
    batch_tokens: int,
    warmup_n: int = 64,
) -> dict:
    """Measure warm Stage 1, Stage 2, and end-to-end throughput plus peak CUDA GiB on `items`."""
    norm_items = []
    for idx, item in enumerate(items):
        norm_items.extend(_normalize_item(item, idx, matcher.blocked_fundrefs))
    n_assertions = len(norm_items)
    if n_assertions == 0:
        return {"n_inputs": len(items), "n_assertions": 0}

    dev = _cuda_device(matcher)
    warm_slice = items[: min(warmup_n, len(items))]
    if warm_slice:
        matcher.match(warm_slice, batch_size=batch_size, batch_tokens=batch_tokens)
        _cuda_sync(dev)

    plan = matcher._build_candidate_plan(norm_items)
    n_unique_q = len(plan["uniq_q"])

    dense_times: list[float] = []
    stage1_times: list[float] = []
    q_texts: list[str] = []
    cands_list: list[list[str]] = []
    for _ in range(repeat):
        _cuda_sync(dev)
        t0 = time.perf_counter()
        if matcher.retriever is not None:
            matcher.retriever.search(plan["uniq_q"], matcher.dense_k)
        _cuda_sync(dev)
        dense_times.append(time.perf_counter() - t0)

        _cuda_sync(dev)
        t1 = time.perf_counter()
        q_texts, cands_list = matcher._candidates_from_normalized(norm_items)
        _cuda_sync(dev)
        stage1_times.append(time.perf_counter() - t1)

    pair_keys = [(q, tuple(c)) for q, c in zip(q_texts, cands_list, strict=True)]
    uniq_pairs, _ = unique(pair_keys)
    stage2_inputs = [(q, list(c)) for q, c in uniq_pairs]
    stage2_times: list[float] = []
    stage2_peaks: list[float] = []
    if getattr(matcher, "fast_engine", None) is not None:
        s2_plan = matcher._build_candidate_plan(norm_items)
        s2_cands_uniq = matcher._run_plan_to_unique_candidates(s2_plan)
        for _ in range(repeat):
            _cuda_reset_peak(dev)
            t0 = time.perf_counter()
            matcher._score_unique_candidates(s2_plan, s2_cands_uniq, batch_size, batch_tokens)
            _cuda_sync(dev)
            stage2_times.append(time.perf_counter() - t0)
            stage2_peaks.append(_cuda_peak_gib(dev))
        s2_plan.clear()
        del s2_plan, s2_cands_uniq
    else:
        for _ in range(repeat):
            _cuda_reset_peak(dev)
            t0 = time.perf_counter()
            matcher.set_model.predict(stage2_inputs, batch_size, batch_tokens)
            _cuda_sync(dev)
            stage2_times.append(time.perf_counter() - t0)
            stage2_peaks.append(_cuda_peak_gib(dev))

    e2e_times: list[float] = []
    e2e_peaks: list[float] = []
    for _ in range(repeat):
        _cuda_reset_peak(dev)
        t0 = time.perf_counter()
        preds = matcher.match(items, batch_size=batch_size, batch_tokens=batch_tokens)
        _cuda_sync(dev)
        e2e_times.append(time.perf_counter() - t0)
        e2e_peaks.append(_cuda_peak_gib(dev))
        if len(preds) != n_assertions:
            raise RuntimeError(f"Expected {n_assertions} predictions, got {len(preds)}")

    med_dense = statistics.median(dense_times)
    med_stage1 = statistics.median(stage1_times)
    med_stage2 = statistics.median(stage2_times)
    med_e2e = statistics.median(e2e_times)

    return {
        "n_inputs": len(items),
        "n_assertions": n_assertions,
        "n_unique_queries": n_unique_q,
        "n_unique_stage2_pairs": len(stage2_inputs),
        "stage1_dense": {
            "seconds": [round(t, 4) for t in dense_times],
            "median_seconds": round(med_dense, 4),
            "assertions_per_second": round(n_assertions / max(med_dense, 1e-9), 2),
        },
        "stage1_total": {
            "seconds": [round(t, 4) for t in stage1_times],
            "median_seconds": round(med_stage1, 4),
            "assertions_per_second": round(n_assertions / max(med_stage1, 1e-9), 2),
        },
        "stage2_packed": {
            "seconds": [round(t, 4) for t in stage2_times],
            "median_seconds": round(med_stage2, 4),
            "assertions_per_second": round(n_assertions / max(med_stage2, 1e-9), 2),
            "unique_pairs_per_second": round(len(stage2_inputs) / max(med_stage2, 1e-9), 2),
            "peak_cuda_gib": max(stage2_peaks),
        },
        "end_to_end": {
            "seconds": [round(t, 4) for t in e2e_times],
            "median_seconds": round(med_e2e, 4),
            "assertions_per_second": round(n_assertions / max(med_e2e, 1e-9), 2),
            "peak_cuda_gib": max(e2e_peaks),
        },
    }


def verify_candidate_equivalence(matcher: FunderMatcher, items: list) -> dict:
    """Compare single-pass phase='full' (workers=1) against both matcher.candidates() and explicit two-phase head+tail."""
    norm_items = []
    for idx, item in enumerate(items):
        norm_items.extend(_normalize_item(item, idx, matcher.blocked_fundrefs))
    if not norm_items:
        return {
            "passed": True,
            "two_phase_passed": True,
            "n_assertions": 0,
            "exact_matches": 0,
            "mismatches": 0,
            "two_phase_mismatches": 0,
            "sample_mismatches": [],
        }

    nonempty_q = [it[1] for it in norm_items if it[1]]
    uniq_q, _ = unique(nonempty_q)
    q_to_idx = {q: i for i, q in enumerate(uniq_q)}
    dense_hits = (
        matcher.retriever.search(uniq_q, matcher.dense_k)
        if matcher.retriever is not None and uniq_q
        else [[] for _ in uniq_q]
    )

    gen_fn = matcher.cand_gen.generate_lexical_and_heuristic_candidates
    active_ids = matcher.cand_gen.active_ids
    withdrawn = matcher.cand_gen.withdrawn
    dense_limit = min(max(0, matcher.dense_k), matcher.cap)

    ref_cands: list[list[str]] = []
    for _, q_text, rec, fidx, mode in norm_items:
        if not q_text:
            ref_cands.append([])
            continue
        san_rec, san_idx = sanitize_record_for_mode(rec, fidx, mode, matcher.blocked_fundrefs)
        d_ids = dense_hits[q_to_idx[q_text]]
        seen: set[str] = set()
        for rid in d_ids:
            if len(seen) >= dense_limit:
                break
            if not rid:
                continue
            rr = rid if rid in active_ids else resolve_ror(rid, active_ids, withdrawn)
            if rr and rr not in seen:
                seen.add(rr)
        lex_ids = (
            gen_fn(
                san_rec,
                san_idx,
                mode,
                cap=matcher.cap,
                sanitized=(san_rec, san_idx),
                exclude_resolved_ids=seen,
                needed_new=max(0, matcher.cap - len(seen)),
                phase="full",
            )
            if len(seen) < matcher.cap
            else []
        )
        merged, _ = matcher.cand_gen.merge_and_shuffle_candidates(
            san_rec,
            san_idx,
            mode,
            dense_ror_ids=d_ids,
            dense_k=matcher.dense_k,
            cap=matcher.cap,
            seed=matcher.seed,
            shuffle=True,
            sanitized=(san_rec, san_idx),
            lex_ror_ids=lex_ids,
        )
        ref_cands.append(merged)

    opt_cands = matcher.candidates(items)
    if len(opt_cands) != len(ref_cands):
        raise RuntimeError(f"Candidate count mismatch: ref={len(ref_cands)} opt={len(opt_cands)}")

    plan = matcher._build_candidate_plan(norm_items)
    lex_head = matcher._solve_lex_tasks(plan)
    plan_dense = [dense_hits[q_to_idx[q]] for q in plan["uniq_q"]]
    _, two_phase_cands = matcher._finish_candidate_plan(plan, lex_by_task=lex_head, dense_hits=plan_dense)
    if len(two_phase_cands) != len(ref_cands):
        raise RuntimeError(f"Two-phase candidate count mismatch: ref={len(ref_cands)} two_phase={len(two_phase_cands)}")

    mismatches = []
    two_phase_mismatches = []
    for i, (ref_row, opt_row, tp_row) in enumerate(zip(ref_cands, opt_cands, two_phase_cands, strict=True)):
        if ref_row != opt_row:
            mismatches.append(
                {
                    "index": i,
                    "id": norm_items[i][0],
                    "mode": norm_items[i][4],
                    "kind": "candidates",
                    "ref_len": len(ref_row),
                    "opt_len": len(opt_row),
                    "ref_head": ref_row[:5],
                    "opt_head": opt_row[:5],
                }
            )
        if ref_row != tp_row:
            two_phase_mismatches.append(
                {
                    "index": i,
                    "id": norm_items[i][0],
                    "mode": norm_items[i][4],
                    "kind": "two_phase",
                    "ref_len": len(ref_row),
                    "opt_len": len(tp_row),
                    "ref_head": ref_row[:5],
                    "opt_head": tp_row[:5],
                }
            )
    return {
        "passed": len(mismatches) == 0 and len(two_phase_mismatches) == 0,
        "two_phase_passed": len(two_phase_mismatches) == 0,
        "n_assertions": len(ref_cands),
        "exact_matches": len(ref_cands) - len(mismatches),
        "two_phase_exact_matches": len(ref_cands) - len(two_phase_mismatches),
        "mismatches": len(mismatches),
        "two_phase_mismatches": len(two_phase_mismatches),
        "sample_mismatches": (mismatches + two_phase_mismatches)[:5],
    }


def verify_packed_backward(matcher: FunderMatcher, sample_items: list[tuple[str, list[str]]]) -> dict:
    """Run 1 real packed FA2 forward + loss.backward() step on SetModel, zero grads, and restore eval mode."""
    import torch
    import torch.nn.functional as F

    from funder_set_point.hub_set_model import cuda_amp_dtype

    sm = matcher.set_model
    if sm is None or not getattr(sm, "packed", False):
        return {
            "packed_backward_ok": False,
            "skipped": True,
            "reason": "packed flash_attention_2 is not active on this device",
        }
    nonempty = [(q, c) for q, c in sample_items if q and c][:4]
    if not nonempty:
        return {
            "packed_backward_ok": False,
            "skipped": True,
            "reason": "no non-empty candidate pairs available",
        }

    model = sm.model
    packer = sm.packer
    dev = sm.device
    amp_dtype = cuda_amp_dtype(dev)
    was_training = model.training
    params = list(model.parameters())
    orig_req_grad = [p.requires_grad for p in params]
    model.train()
    model.zero_grad(set_to_none=True)
    try:
        for p in params:
            p.requires_grad_(True)
        with torch.enable_grad():
            plan = packer.plan(nonempty)
            sel = list(range(len(nonempty)))
            ids, cand, cnt, cu, longest = packer.pack(plan, sel)
            ids_t, cand_t, cnt_t, cu_t = packer._to_device((ids, cand, cnt, cu), dev, 0)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=dev.type == "cuda"):
                z = model.forward_packed(ids_t, cand_t, cnt_t, cu_t, longest)
            targets = torch.zeros_like(z, dtype=torch.float32)
            if targets.numel() > 0:
                targets[0] = 1.0
            loss = F.binary_cross_entropy_with_logits(z.float(), targets)
            loss.backward()
        _cuda_sync(dev)

        head_grad = model.head.weight.grad
        enc_grads = [p.grad for p in model.enc.parameters() if p.requires_grad and p.grad is not None]
        head_ok = head_grad is not None and bool(torch.isfinite(head_grad).all().item())
        enc_ok = len(enc_grads) > 0 and all(bool(torch.isfinite(g).all().item()) for g in enc_grads)
        loss_val = float(loss.detach().cpu().item())
        ok = head_ok and enc_ok and (loss_val == loss_val)
        return {
            "packed_backward_ok": bool(ok),
            "skipped": False,
            "n_items": len(nonempty),
            "n_candidates": int(z.numel()),
            "amp_dtype": str(amp_dtype),
            "loss": round(loss_val, 6),
            "encoder_tensors_with_grad": len(enc_grads),
            "head_grad_finite": head_ok,
            "encoder_grads_finite": enc_ok,
        }
    finally:
        model.zero_grad(set_to_none=True)
        for p, orig in zip(params, orig_req_grad, strict=True):
            p.requires_grad_(orig)
        model.train(was_training)
        _cuda_sync(dev)


def compare_output_files(
    ref_path: str,
    cand_path: str,
    prob_tol: float = 1e-3,
    min_decision_agreement: float = 1.0,
) -> dict:
    """Verify output row order, predicted ROR sets, and probabilities match between two JSONL files."""
    ref_rows = _read_jsonl(ref_path)
    cand_rows = _read_jsonl(cand_path)
    n_ref = len(ref_rows)
    n_cand = len(cand_rows)
    if n_ref != n_cand:
        return {
            "passed": False,
            "n_ref": n_ref,
            "n_cand": n_cand,
            "exact_id_order": False,
            "exact_ror_ids": 0,
            "exact_rows": 0,
            "max_prob_diff": None,
            "sample_mismatches": [{"reason": "row_count_mismatch", "n_ref": n_ref, "n_cand": n_cand}],
        }

    exact_id_order = True
    exact_ror_ids = 0
    exact_rows = 0
    max_prob_diff = 0.0
    mismatches = []

    for i, (r, c) in enumerate(zip(ref_rows, cand_rows, strict=True)):
        if r.get("id") != c.get("id"):
            exact_id_order = False
            mismatches.append({"index": i, "reason": "id_mismatch", "ref_id": r.get("id"), "cand_id": c.get("id")})
            continue
        r_ids = r.get("ror_ids") or []
        c_ids = c.get("ror_ids") or []
        r_p = r.get("p") or []
        c_p = c.get("p") or []
        if r_ids != c_ids:
            mismatches.append({"index": i, "id": r.get("id"), "reason": "ror_ids_mismatch", "ref": r_ids, "cand": c_ids})
            continue
        if len(r_p) != len(c_p):
            mismatches.append(
                {"index": i, "id": r.get("id"), "reason": "prob_len_mismatch", "ref_len": len(r_p), "cand_len": len(c_p)}
            )
            continue
        exact_ror_ids += 1
        row_diff = max((abs(float(a) - float(b)) for a, b in zip(r_p, c_p, strict=True)), default=0.0)
        if row_diff > max_prob_diff:
            max_prob_diff = row_diff
        if r_p == c_p:
            exact_rows += 1
        elif row_diff > prob_tol:
            mismatches.append(
                {"index": i, "id": r.get("id"), "reason": "prob_diff", "max_diff": round(row_diff, 6)}
            )

    decision_agreement = (exact_ror_ids / n_ref) if n_ref > 0 else 1.0
    passed = (
        exact_id_order
        and decision_agreement >= min_decision_agreement
        and max_prob_diff <= prob_tol
    )
    return {
        "passed": passed,
        "n_ref": n_ref,
        "n_cand": n_cand,
        "exact_id_order": exact_id_order,
        "exact_ror_ids": exact_ror_ids,
        "decision_agreement": round(decision_agreement, 6),
        "exact_rows": exact_rows,
        "max_prob_diff": round(max_prob_diff, 6),
        "sample_mismatches": mismatches[:5],
    }


def _parse_chunk_seconds(stderr_text: str) -> tuple[float, int]:
    total_s = 0.0
    total_rows = 0
    for match in _CHUNK_TIMING_RE.finditer(stderr_text):
        total_rows += int(match.group(2))
        total_s += float(match.group(3))
    return total_s, total_rows


def _run_subprocess(cmd: list[str], env: dict[str, str] | None = None) -> tuple[float, str]:
    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {res.returncode}): {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return dt, res.stderr


def measure_dedup_cache_corpus(
    corpus_rows: list[dict],
    single_match_args: list[str],
    chunk_size: int,
    dedup_cache: int,
    work_dir: str,
    python_exe: str = sys.executable,
    prob_tol: float = 1e-3,
) -> dict:
    """Measure CLI cross-chunk --dedup-cache wall-clock and steady-state throughput vs --dedup-cache 0."""
    in_path = os.path.join(work_dir, "dedup_corpus.jsonl")
    out_cached = os.path.join(work_dir, "dedup_cached.jsonl")
    out_nocache = os.path.join(work_dir, "dedup_nocache.jsonl")
    _write_jsonl(in_path, corpus_rows)
    n_rows = len(corpus_rows)
    n_unique = len({r["text"] for r in corpus_rows})

    cmd_cached = [
        python_exe, "-m", "funder_set_point.match", "run",
        *single_match_args,
        "--input", in_path, "--out", out_cached,
        "--chunk-size", str(chunk_size), "--dedup-cache", str(dedup_cache),
    ]
    cmd_nocache = [
        python_exe, "-m", "funder_set_point.match", "run",
        *single_match_args,
        "--input", in_path, "--out", out_nocache,
        "--chunk-size", str(chunk_size), "--dedup-cache", "0",
    ]
    wall_cached, stderr_cached = _run_subprocess(cmd_cached)
    wall_nocache, stderr_nocache = _run_subprocess(cmd_nocache)
    chunk_cached, _ = _parse_chunk_seconds(stderr_cached)
    chunk_nocache, _ = _parse_chunk_seconds(stderr_nocache)
    parity = compare_output_files(out_nocache, out_cached, prob_tol=prob_tol)

    return {
        "n_assertions": n_rows,
        "n_unique_queries": n_unique,
        "chunk_size": chunk_size,
        "dedup_cache": dedup_cache,
        "with_cache": {
            "wall_seconds": round(wall_cached, 4),
            "chunk_seconds": round(chunk_cached, 4),
            "wall_assertions_per_second": round(n_rows / max(wall_cached, 1e-9), 2),
            "chunk_assertions_per_second": round(n_rows / max(chunk_cached, 1e-9), 2) if chunk_cached > 0 else None,
        },
        "without_cache": {
            "wall_seconds": round(wall_nocache, 4),
            "chunk_seconds": round(chunk_nocache, 4),
            "wall_assertions_per_second": round(n_rows / max(wall_nocache, 1e-9), 2),
            "chunk_assertions_per_second": round(n_rows / max(chunk_nocache, 1e-9), 2) if chunk_nocache > 0 else None,
        },
        "wall_speedup": round(wall_nocache / max(wall_cached, 1e-9), 3),
        "chunk_speedup": round(chunk_nocache / chunk_cached, 3) if chunk_cached > 0 and chunk_nocache > 0 else None,
        "parity": parity,
    }


def verify_sharded_equivalence(
    parity_rows: list[dict],
    single_match_args: list[str],
    work_dir: str,
    shards_script: str,
    shard_match_args: list[str] | None = None,
    python_exe: str = sys.executable,
    shard_gpus: int = 1,
    shard_procs_per_gpu: int = 2,
    prob_tol: float = 0.35,
    min_decision_agreement: float = 0.998,
) -> dict:
    """Verify output equivalence between single-process match run and 2-shard jobs/shards.py.

    Sharding changes per-worker batch boundaries, which shifts bf16 Stage 1 padding lengths and can swap
    a rank-32 dense context distractor without changing predicted ROR decisions.
    """
    in_path = os.path.join(work_dir, "parity_in.jsonl")
    out_single = os.path.join(work_dir, "parity_single.jsonl")
    out_hash = os.path.join(work_dir, "parity_hash.jsonl")
    out_cont = os.path.join(work_dir, "parity_contiguous.jsonl")
    _write_jsonl(in_path, parity_rows)

    single_cmd = [python_exe, "-m", "funder_set_point.match", "run", *single_match_args]
    worker_cmd = [
        python_exe, "-m", "funder_set_point.match", "run",
        *(single_match_args if shard_match_args is None else shard_match_args),
    ]
    _run_subprocess([*single_cmd, "--input", in_path, "--out", out_single])

    for partition, out_path, wsub in (
        ("hash", out_hash, "w_hash"),
        ("contiguous", out_cont, "w_cont"),
    ):
        _run_subprocess(
            [
                python_exe, shards_script,
                "--input", in_path, "--out", out_path,
                "--gpus", str(shard_gpus),
                "--procs-per-gpu", str(shard_procs_per_gpu),
                "--partition", partition,
                "--work-dir", os.path.join(work_dir, wsub),
                "--", *worker_cmd,
            ]
        )

    hash_cmp = compare_output_files(
        out_single, out_hash, prob_tol=prob_tol, min_decision_agreement=min_decision_agreement
    )
    cont_cmp = compare_output_files(
        out_single, out_cont, prob_tol=prob_tol, min_decision_agreement=min_decision_agreement
    )
    return {
        "shard_gpus": shard_gpus,
        "shard_procs_per_gpu": shard_procs_per_gpu,
        "hash": hash_cmp,
        "contiguous": cont_cmp,
        "passed": bool(hash_cmp["passed"] and cont_cmp["passed"]),
    }


def _resolve_default_inputs(dataset_dir: str | None) -> tuple[str | None, str | None]:
    root = dataset_dir or default_root_dir()
    mode1_path = None
    try:
        cand = resolve_benchmark_path(root, "benchmark_v2_16_aligned.jsonl")
        if cand and os.path.isfile(cand):
            mode1_path = cand
    except Exception:
        pass
    works_path = None
    for name in ("val_works.jsonl.gz", "test_works.jsonl.gz"):
        cand = os.path.join(root, "data", "splits", name)
        if os.path.isfile(cand):
            works_path = cand
            break
    return mode1_path, works_path


def build_parser() -> argparse.ArgumentParser:
    root = default_root_dir()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset-dir", default=None, help="Dataset root used to auto-locate benchmark and split inputs")
    ap.add_argument("--records", default=None, help="Path to ROR records directory")
    ap.add_argument("--lookups", default=None, help="Path to lookups directory")
    ap.add_argument("--retriever", default=DEFAULT_RETRIEVER_REPO, help="Retriever folder or Hub repository")
    ap.add_argument("--set-model", default=DEFAULT_SET_MODEL_REPO, help="Set model folder or Hub repository")
    ap.add_argument("--record-vectors", default=None, help="Optional cached ror_vectors.pt path")
    ap.add_argument("--fast", action="store_true", help="Benchmark opt-in FunderFastEngine (--fast) path")
    ap.add_argument("--fast-model", default=None, help="Fast bundle folder or Hub repository (implies --fast)")
    ap.add_argument("--fast-cache", default=None, help="Optional projected --fast-cache safetensors path")
    ap.add_argument("--quantize-index", action="store_true", help="Use int8 quantized projected fast cache")
    ap.add_argument("--mode1-input", default=None, help="Mode 1 benchmark or query file (.jsonl/.jsonl.gz/.txt/.txt.gz)")
    ap.add_argument("--works-input", default=None, help="Contextual canonical works file (.jsonl/.jsonl.gz)")
    ap.add_argument("--mode1-limit", type=int, default=2000, help="Max unique Mode 1 strings to time (0 = all)")
    ap.add_argument("--corpus-size", type=int, default=10000, help="Repeated Mode 1 corpus size for --dedup-cache test")
    ap.add_argument("--corpus-chunk-size", type=int, default=2000, help="Chunk size for --dedup-cache corpus test")
    ap.add_argument("--dedup-cache", type=int, default=200000, help="Cross-chunk --dedup-cache size")
    ap.add_argument("--works-limit", type=int, default=1000, help="Max Mode 4/5 works to time (0 = all)")
    ap.add_argument("--parity-limit", type=int, default=200, help="Max rows per parity check slice")
    ap.add_argument(
        "--workers",
        type=int,
        default=min(16, max(1, (os.cpu_count() or 2) - 1)),
        help="CPU lexical worker processes for FunderMatcher",
    )
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--batch-tokens", type=int, default=65536)
    ap.add_argument("--dense-k", type=int, default=32)
    ap.add_argument("--cap", type=int, default=48)
    ap.add_argument("--seed", type=int, default=1363)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument(
        "--verify-packed-backward",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run 1 packed FA2 forward+backward autograd check on SetModel (default: enabled on CUDA + flash-attn)",
    )
    ap.add_argument("--shard-gpus", type=int, default=1)
    ap.add_argument("--shard-procs-per-gpu", type=int, default=2)
    ap.add_argument("--skip-shard-parity", action="store_true")
    ap.add_argument("--skip-dedup-benchmark", action="store_true")
    ap.add_argument("--prob-tol", type=float, default=1e-3)
    ap.add_argument(
        "--dedup-prob-tol",
        type=float,
        default=None,
        help="Cross-chunk dedup probability tolerance for bf16 batch-size shifts (default: 0.02 with --fast, else --prob-tol)",
    )
    ap.add_argument("--shard-prob-tol", type=float, default=0.35)
    ap.add_argument("--min-shard-decision-agreement", type=float, default=0.998)
    ap.add_argument("--json-out", default=None, help="Optional path to write structured JSON report")
    ap.set_defaults(_default_root=root)
    return ap


def _resolve_dedup_prob_tol(args: argparse.Namespace, argv: list[str] | None, *, use_fast: bool) -> float:
    """Resolve dedup-cache probability tolerance, accounting for bf16 batch-size shifts in fast mode."""
    if args.dedup_prob_tol is not None:
        return float(args.dedup_prob_tol)
    eff_argv = sys.argv[1:] if argv is None else argv
    if any(tok == "--prob-tol" or tok.startswith("--prob-tol=") for tok in eff_argv):
        return float(args.prob_tol)
    return 0.02 if use_fast else float(args.prob_tol)


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    base_root = a.dataset_dir or a._default_root
    records_dir = a.records or os.path.join(base_root, "data", "ror_records")
    lookups_dir = a.lookups
    if lookups_dir is None:
        cand_lookups = os.path.join(base_root, "data", "lookups")
        if os.path.isdir(cand_lookups):
            lookups_dir = cand_lookups

    default_mode1, default_works = _resolve_default_inputs(a.dataset_dir)
    mode1_path = a.mode1_input or default_mode1
    works_path = a.works_input or default_works
    if not mode1_path and not works_path:
        raise SystemExit("Provide --dataset-dir or at least one of --mode1-input / --works-input")

    mode1_rows: list[dict] = []
    mode1_weights: list[int] = []
    if mode1_path:
        mode1_rows, mode1_weights = load_mode1_items(mode1_path, limit=a.mode1_limit)

    works_rows: list[dict] = []
    works_modes: dict[str, int] = {}
    if works_path:
        works_rows, works_modes = load_contextual_works(works_path, limit=a.works_limit)
        if not mode1_rows:
            mode1_rows, mode1_weights = load_mode1_items(works_path, limit=a.mode1_limit)

    use_fast = bool(a.fast or a.fast_model)
    eff_fast_model = (a.fast_model or DEFAULT_FAST_MODEL) if use_fast else None

    report: dict = {
        "inputs": {
            "records": records_dir,
            "lookups": lookups_dir,
            "retriever": a.retriever,
            "set_model": a.set_model,
            "fast": use_fast,
            "fast_model": eff_fast_model,
            "fast_cache": a.fast_cache,
            "quantize_index": bool(a.quantize_index),
            "mode1_input": mode1_path,
            "works_input": works_path,
        },
        "parity": {},
    }

    with FunderMatcher(
        records_dir=records_dir,
        retriever=a.retriever,
        set_model=a.set_model,
        lookups_dir=lookups_dir,
        record_vectors=a.record_vectors,
        device=a.device,
        dense_k=a.dense_k,
        cap=a.cap,
        seed=a.seed,
        workers=a.workers,
        fast=use_fast,
        fast_model=eff_fast_model,
        fast_cache=a.fast_cache,
        quantize_index=a.quantize_index,
        compile=not a.no_compile,
    ) as matcher:
        report["hardware"] = _collect_hardware_info(
            matcher, workers=a.workers, batch_tokens=a.batch_tokens, compile_enabled=not a.no_compile
        )

        if mode1_rows:
            report["mode1_unique"] = measure_workload(
                matcher, mode1_rows, repeat=a.repeat, batch_size=a.batch_size, batch_tokens=a.batch_tokens
            )

        if works_rows:
            ctx_metrics = measure_workload(
                matcher, works_rows, repeat=a.repeat, batch_size=a.batch_size, batch_tokens=a.batch_tokens
            )
            ctx_metrics["mode_counts"] = works_modes
            report["contextual_works"] = ctx_metrics

        parity_items: list[dict] = []
        if mode1_rows:
            parity_items.extend(mode1_rows[: a.parity_limit])
        if works_rows:
            parity_items.extend(works_rows[: a.parity_limit])

        cand_parity = verify_candidate_equivalence(matcher, parity_items)
        report["parity"]["candidate_equivalence"] = cand_parity

        should_check_backward = (
            a.verify_packed_backward
            if a.verify_packed_backward is not None
            else bool(matcher.set_model is not None and getattr(matcher.set_model, "packed", False))
        )
        if should_check_backward:
            sample_norm = []
            for idx, item in enumerate(parity_items[:4]):
                sample_norm.extend(_normalize_item(item, idx, matcher.blocked_fundrefs))
            sample_qs, sample_cands = matcher._candidates_from_normalized(sample_norm)
            pb_res = verify_packed_backward(matcher, list(zip(sample_qs, sample_cands, strict=True)))
            report["parity"]["packed_backward"] = pb_res
            report["packed_backward_ok"] = bool(pb_res["packed_backward_ok"])

    single_match_args = _build_match_cli_args(
        records_dir=records_dir,
        lookups_dir=lookups_dir,
        retriever=a.retriever,
        set_model=a.set_model,
        record_vectors=a.record_vectors,
        dense_k=a.dense_k,
        cap=a.cap,
        seed=a.seed,
        batch_size=a.batch_size,
        batch_tokens=a.batch_tokens,
        workers=a.workers,
        device=a.device,
        no_compile=a.no_compile,
        fast=use_fast,
        fast_model=eff_fast_model,
        fast_cache=a.fast_cache,
        quantize_index=a.quantize_index,
    )
    per_shard_workers = max(1, a.workers // max(1, a.shard_gpus * a.shard_procs_per_gpu))
    shard_match_args = _build_match_cli_args(
        records_dir=records_dir,
        lookups_dir=lookups_dir,
        retriever=a.retriever,
        set_model=a.set_model,
        record_vectors=a.record_vectors,
        dense_k=a.dense_k,
        cap=a.cap,
        seed=a.seed,
        batch_size=a.batch_size,
        batch_tokens=a.batch_tokens,
        workers=per_shard_workers,
        device=_normalize_shard_device(a.device),
        no_compile=a.no_compile,
        fast=use_fast,
        fast_model=eff_fast_model,
        fast_cache=a.fast_cache,
        quantize_index=a.quantize_index,
    )

    shards_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shards.py")
    need_subproc = (not a.skip_dedup_benchmark and bool(mode1_rows)) or (not a.skip_shard_parity and bool(parity_items))
    with tempfile.TemporaryDirectory(prefix="funder_bench_") as tmp_dir:
        if use_fast and not a.fast_cache and need_subproc:
            from funder_set_point.fast_bundle import ensure_fast_cache

            tmp_cache_name = "fast_cache_int8.safetensors" if a.quantize_index else "fast_cache.safetensors"
            tmp_cache = os.path.join(tmp_dir, tmp_cache_name)
            ensure_fast_cache(
                eff_fast_model,
                records_dir,
                tmp_cache,
                quantize_index=a.quantize_index,
                device=a.device,
            )
            single_match_args = [*single_match_args, "--fast-cache", tmp_cache]
            shard_match_args = [*shard_match_args, "--fast-cache", tmp_cache]
        if not a.skip_dedup_benchmark and mode1_rows:
            dedup_tol = _resolve_dedup_prob_tol(a, argv, use_fast=use_fast)
            corpus_rows = build_repeated_corpus(mode1_rows, mode1_weights, size=a.corpus_size, seed=a.seed)
            report["mode1_corpus_dedup_cache"] = measure_dedup_cache_corpus(
                corpus_rows,
                single_match_args=single_match_args,
                chunk_size=a.corpus_chunk_size,
                dedup_cache=a.dedup_cache,
                work_dir=tmp_dir,
                prob_tol=dedup_tol,
            )

        if not a.skip_shard_parity and parity_items:
            report["parity"]["sharded_equivalence"] = verify_sharded_equivalence(
                parity_items,
                single_match_args=single_match_args,
                shard_match_args=shard_match_args,
                work_dir=tmp_dir,
                shards_script=shards_script,
                shard_gpus=a.shard_gpus,
                shard_procs_per_gpu=a.shard_procs_per_gpu,
                prob_tol=a.shard_prob_tol,
                min_decision_agreement=a.min_shard_decision_agreement,
            )

    if a.json_out:
        _write_json_atomic(a.json_out, report)

    print(json.dumps(report, indent=2))

    if not report["parity"]["candidate_equivalence"]["passed"]:
        raise SystemExit("Candidate equivalence verification failed")
    pb_res = report["parity"].get("packed_backward")
    if pb_res is not None and not pb_res["packed_backward_ok"]:
        raise SystemExit(f"Packed FA2 backward verification failed: {pb_res.get('reason', 'invalid gradients')}")
    shard_res = report["parity"].get("sharded_equivalence")
    if shard_res is not None and not shard_res["passed"]:
        raise SystemExit("Sharded output equivalence verification failed")
    dedup_res = report.get("mode1_corpus_dedup_cache")
    if dedup_res is not None and not dedup_res["parity"]["passed"]:
        raise SystemExit("Dedup-cache output parity verification failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
