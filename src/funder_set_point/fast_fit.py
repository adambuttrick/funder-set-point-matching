"""Memory-safe, resumable 1x H200 training pipeline producing a verified `funder-fast-v1` bundle."""
from __future__ import annotations

import argparse, contextlib, gc, hashlib, json, math, multiprocessing as mp, os, random, sys, threading, time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np, pyarrow as pa, pyarrow.parquet as pq, torch, torch.nn.functional as F

from funder_set_point.annotate import is_ror_grounded_in_target
from funder_set_point.data_loader import ModeIsolatedCandidateGenerator, format_compact_ror_card, load_all_blocked_fundref_ids
from funder_set_point.fast_bundle import FunderInteractionIndex, _write_json_atomic, ensure_fast_cache, file_sha256, package_fast_bundle, verify_fast_bundle
from funder_set_point.fast_features import F_TOTAL, QueryRoutingMeta, parse_serialized_query, reconstruct_sanitized_record
from funder_set_point.fast_router import FunderBenefitRouter, FunderPolicy, new_reviewer, save_reviewer
from funder_set_point.fast_scorer import AlignedInputs, InteractionScorer
from funder_set_point.hub_set_model import SetMatcher, calibrate_prob, cuda_amp_dtype, resolve_query_calibration
from funder_set_point.records import default_root_dir
from funder_set_point.serialize import MODES
from funder_set_point.stage2_set_model import (
    TrainPacker, _TWIN_ALT_LOCATIONS, _apply_cleaned_manifest_to_focals, _apply_midword_split_sibling, _atomic_write_parquet,
    _collect_platt_arrays, _direct_rel_ids, _fit_platt_lbfgs, _has_geo_qualifier_in_name, _inject_work_context_bleed,
    _is_ror_neighbor_2hop, _iter_rrec_location_dicts, _load_extra_works_and_focals, _load_optional_extra_aliases,
    _make_adamw, _optimizer_step, _perturb_sibling_ids, assign_folds_for_works, build_mention_tester, extract_cands_from_row,
    extract_target_text, normalize_stage2a_row, read_candidates_auto, read_jsonl_auto, score_oof_rows, select_epoch_modes,
    train_model_epochs, write_jsonl_gz,
)
from funder_set_point.teacher import (
    compute_sealed_and_neighbors, is_bare_mode1_homonym_collision, load_ambiguous_homonym_norms,
    load_sealed_unseen_rors, load_verified_mode1_positive_norms,
)

_FORK_CAND_GEN: ModeIsolatedCandidateGenerator | None = None
_CHUNK_SIZE = 8192


def reserve_for_gate(query_text: str) -> bool:
    """Deterministically hold out ~10% of queries for disagreement-gate training."""
    return int.from_bytes(hashlib.sha256(str(query_text).strip().lower().encode("utf-8")).digest()[:8], "big") % 10 == 0


def set_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, row_weights: torch.Tensor | None = None) -> torch.Tensor:
    """BCE + 0.15 pairwise softplus ranking + 0.30 smooth-L1 count loss over active slots."""
    if logits.numel() == 0:
        return logits.float().sum() * 0.0
    z_in, t_in = logits.float(), target.float()
    active = valid.bool() & (t_in >= 0.0)
    y, z = t_in.masked_fill(~active, 0.0), z_in.masked_fill(~active, -1e4)
    binary = F.binary_cross_entropy_with_logits(z, y, reduction="none").sum(1)
    pos, neg = active & (y >= 0.5), active & (y < 0.1)
    hard_neg = z.masked_fill(~neg, -1e4).amax(1, keepdim=True)
    ranking = (F.softplus(hard_neg - z + 1.0) * pos * y * neg.any(1, keepdim=True)).sum(1)
    per_row = binary + 0.15 * ranking + 0.30 * F.smooth_l1_loss(z.sigmoid().sum(1), y.sum(1), reduction="none")
    if row_weights is not None:
        w = row_weights.to(device=per_row.device, dtype=per_row.dtype).clamp_min(0.0)
        return (per_row * w).sum() / w.sum().clamp_min(1e-12)
    return per_row.mean()


def apply_shortlist_augmentations(tr_row: dict, ror_by_id: dict[str, dict], seed: int, epoch_idx: int) -> dict:
    """Apply Stage 2B augmentations adapted for M-width shortlists (twin replaces a non-gold slot)."""
    key = f"{seed}:{epoch_idx}:{tr_row['record_id']}:{tr_row['assertion_idx']}:{tr_row['mode']}"
    rng = random.Random(int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16))
    u_bleed, u_sib, u_split, u_twin = rng.random(), rng.random(), rng.random(), rng.random()
    s, mode, cands, ys = tr_row["s"], tr_row["mode"], tr_row["c"], tr_row["y"]
    n_pos = sum(1 for val in ys if val >= 0.5)

    if n_pos == 0 and mode in ("work_metadata", "statement_and_assertions") and u_bleed < 0.15:
        if pool := [cid for cid in cands[:5] if cid in ror_by_id]:
            s = _inject_work_context_bleed(s, rng.sample(pool, rng.choice([1, 2]) if len(pool) >= 2 else 1), ror_by_id)
    if "[SIBLINGS]" in s and "id: " in s and u_sib < 0.15 and cands:
        s = _perturb_sibling_ids(s, cands[-1], ror_by_id, strip_only=(rng.random() < 0.5))
    if n_pos == 1 and mode in ("assertion_set", "work_metadata", "statement_and_assertions") and u_split < 0.05:
        s, _ = _apply_midword_split_sibling(s, rng)

    if mode == "funder_string" and n_pos == 1 and u_twin < 0.12:
        pos_idx = next(i for i, val in enumerate(ys) if val >= 0.5)
        gold_ror = cands[pos_idx]
        if (rrec := ror_by_id.get(gold_ror) or {}) and not _has_geo_qualifier_in_name(extract_target_text(s), rrec):
            locs = list(_iter_rrec_location_dicts(rrec))
            r_ctry = {str(d.get(k) or "").strip().lower() for d in locs for k in ("country", "country_name") if d.get(k)}
            r_cc = {str(d.get(k) or "").strip().upper() for d in locs for k in ("cc", "country_code") if d.get(k)}
            avail = [loc for loc, cn, cc in _TWIN_ALT_LOCATIONS if cn.lower() not in r_ctry and cc not in r_cc] or [x[0] for x in _TWIN_ALT_LOCATIONS]
            twin_cid, new_c = f"__twin__:{gold_ror}:{rng.choice(avail)}", list(cands)
            non_gold = [i for i in range(len(new_c)) if i != pos_idx]
            # Replace a non-gold slot in place so shortlist width never grows past M.
            if non_gold:
                new_c[rng.choice(non_gold)] = twin_cid
            else:
                new_c.append(twin_cid)
            rng.shuffle(new_c)
            return {**tr_row, "s": s, "c": new_c, "y": [0.0] * len(new_c), "m": [1] * len(new_c)}
    return tr_row if s == tr_row["s"] else {**tr_row, "s": s}


def _can_use_fork() -> bool:
    if not sys.platform.startswith("linux") or "fork" not in mp.get_all_start_methods() or threading.active_count() != 1:
        return False
    with contextlib.suppress(Exception):
        if torch.cuda.is_initialized():
            return False
    return True


def _lex_worker_fn(task: tuple[str, str, int]) -> list[str]:
    q_text, mode, cap = task
    assert _FORK_CAND_GEN is not None
    san = reconstruct_sanitized_record(parse_serialized_query(q_text, mode=mode))
    return _FORK_CAND_GEN.generate_lexical_and_heuristic_candidates(*san, mode, cap=cap, sanitized=san)


def _compute_lexical_pools_pre_cuda(cand_gen: ModeIsolatedCandidateGenerator, unique_pairs: list[tuple[str, str]], cap: int, workers: int) -> dict[tuple[str, str], list[str]]:
    """Run lexical backfill on forked CPU workers before CUDA init to avoid post-CUDA fork deadlocks."""
    global _FORK_CAND_GEN
    if not unique_pairs:
        return {}
    if workers > 1 and len(unique_pairs) >= 64 and _can_use_fork():
        _FORK_CAND_GEN = cand_gen
        gc.collect(); gc.freeze()
        try:
            with mp.get_context("fork").Pool(processes=workers) as pool:
                return dict(zip(unique_pairs, pool.map(_lex_worker_fn, [(s, m, cap) for s, m in unique_pairs], chunksize=64), strict=True))
        finally:
            _FORK_CAND_GEN = None
            with contextlib.suppress(Exception):
                gc.unfreeze()
    return {(s, m): cand_gen.generate_lexical_and_heuristic_candidates(*(san := reconstruct_sanitized_record(parse_serialized_query(s, mode=m))), m, cap=cap, sanitized=san) for s, m in unique_pairs}


def _free_device_memory(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_device(device_arg: str) -> torch.device:
    return torch.device(device_arg) if (device_arg and device_arg != "auto") else torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _open_raw_index(ctx: SimpleNamespace) -> FunderInteractionIndex:
    a = ctx.args
    return FunderInteractionIndex(
        a.retriever_dir, ctx.records, Path(a.root_dir) / "data" / "ror_records", card_texts=ctx.card_texts,
        raw_mode=True, cache_path=ctx.work_dir / "raw_passage_cache.safetensors", device=ctx.dev,
        query_max_tokens=a.query_max_tokens, record_max_tokens=a.record_max_tokens, query_tokens=a.query_tokens, record_tokens=a.record_tokens,
    )


def _load_platt_cfg(platt_json: str | None, final_dir: str) -> dict:
    raw = json.loads((Path(platt_json) if (platt_json and os.path.isfile(platt_json)) else Path(final_dir) / "set_model_config.json").read_text(encoding="utf-8"))
    cal = raw["calibration"] if isinstance(raw.get("calibration"), dict) else {"a": float(raw.get("a", 1.0)), "b": float(raw.get("b", 0.0))}
    out: dict[str, Any] = {"calibration": {"a": float(cal["a"]), "b": float(cal["b"])}}
    if isinstance(raw.get("calibration_by_mode"), dict):
        out["calibration_by_mode"] = raw["calibration_by_mode"]
    return out


def _build_aligned_chunks(index: FunderInteractionIndex, gen, query_texts: list[str], dense_top32: list[list[str]] | None, cands_48: list[list[str]], modes: list[str | None], *, cap: int, dense_k: int) -> tuple[AlignedInputs, list[QueryRoutingMeta]]:
    """Build `AlignedInputs` in chunks with `tokens` stored exclusively on pinned CPU RAM."""
    n, want_pin = len(query_texts), index.device.type == "cuda" and torch.cuda.is_available()
    if n == 0:
        d = index.retriever_vectors.shape[1]
        empty = {"pooled": index.retriever_vectors.new_empty((0, d)), "slots": index.retriever_vectors.new_empty((0, 4, d)), "vec": index.retriever_vectors.new_empty((0, index.query_tokens, 128)), "ids": torch.empty((0, index.query_tokens), device=index.device, dtype=torch.int32), "tokens": index.retriever_vectors.new_empty((0, index.query_tokens, d))}
        return index.build_aligned_inputs(empty, [], [], [], gen, cap=cap, offload_tokens_cpu=True)
    bufs: list[torch.Tensor] | None = None
    all_metas: list[QueryRoutingMeta] = []
    for s in range(0, n, _CHUNK_SIZE):
        e = min(s + _CHUNK_SIZE, n)
        q_c, c_c, m_c, d_c = query_texts[s:e], cands_48[s:e], modes[s:e], (None if dense_top32 is None else dense_top32[s:e])
        q_enc, comp_d = index.encode_queries_and_dense_top_k(q_c, k=dense_k if (d_c is None or any(not d for d in d_c)) else 0)
        eff_d = comp_d if d_c is None else [d if d else cd for d, cd in zip(d_c, comp_d, strict=True)]
        part, metas = index.build_aligned_inputs(q_enc, q_c, eff_d, c_c, gen, modes=m_c, cap=cap, offload_tokens_cpu=True)
        if bufs is None:
            try:
                tok_out = torch.empty((n, *part.tokens.shape[1:]), dtype=part.tokens.dtype, device="cpu", pin_memory=want_pin)
            except RuntimeError:
                tok_out = torch.empty((n, *part.tokens.shape[1:]), dtype=part.tokens.dtype, device="cpu")
            bufs = [torch.empty((n, cap), device=index.device, dtype=torch.long), torch.empty((n, *part.query.shape[1:]), device=index.device, dtype=part.query.dtype), torch.empty((n, cap, F_TOTAL), device=index.device, dtype=torch.float32), tok_out, torch.empty((n, part.ids.shape[1]), device=index.device, dtype=torch.int32)]
        for dst, src in zip(bufs, part, strict=True):
            dst[s:e].copy_(src)
        all_metas.extend(metas)
        del q_enc, part
    assert bufs is not None
    return AlignedInputs(*bufs), all_metas


def _clone_scorer(src: InteractionScorer, index: FunderInteractionIndex, dev: torch.device) -> InteractionScorer:
    # Clone weights via state_dict instead of deepcopy so src.table (the full E5 index) is never duplicated.
    sc = InteractionScorer(src.feature_count, src.hidden_dim, table=index, align_k=src.model.alignment.align_k, align_dense_k=src.model.alignment.align_dense_k, lex_cap=src.model.alignment.lex_cap).to(dev)
    sc.load_state_dict({k: v.detach().clone() for k, v in src.state_dict().items()}, strict=True)
    return sc


def _fit_standardization(scorer: InteractionScorer, batch: AlignedInputs, reserved: torch.Tensor) -> None:
    keep = ~reserved if (~reserved).any() else torch.ones_like(reserved, dtype=torch.bool)
    s1 = torch.zeros(scorer.feature_count, dtype=torch.float64, device=batch.features.device)
    s2, n_tot = torch.zeros_like(s1), 0
    for s in range(0, len(batch.index), 16384):
        mask = keep[s:s + 16384, None] & (batch.index[s:s + 16384] >= 0)
        if mask.any():
            v = batch.features[s:s + 16384][mask].double()
            s1, s2, n_tot = s1 + v.sum(0), s2 + (v * v).sum(0), n_tot + int(v.shape[0])
    if n_tot > 0:
        mean = s1 / n_tot
        scorer.mean.copy_(mean.float())
        scorer.scale.copy_((s2 / n_tot - mean * mean).clamp_min(0.0).sqrt().float().clamp_min(1e-3))


def _train_scorer_stage(scorer: InteractionScorer, index: FunderInteractionIndex, batch: AlignedInputs, targets: torch.Tensor, reserved: torch.Tensor, *, epochs: int, lr: float, batch_size: int, row_weights: torch.Tensor | None = None, subset_mask: torch.Tensor | None = None, tag: str = "scorer") -> dict[str, float]:
    if epochs < 1:
        return {"steps": 0, "final_loss": 0.0, "rows": 0}
    eligible = ~reserved if subset_mask is None else ((~reserved) & subset_mask)
    if not eligible.any():
        eligible = subset_mask if (subset_mask is not None and subset_mask.any()) else torch.ones_like(reserved, dtype=torch.bool)
    train_idx = torch.where(eligible)[0]
    if (multi := (targets[train_idx] >= 0.5).sum(1) > 1).any():
        train_idx = torch.cat((train_idx, train_idx[multi]))
    dev, records = index.device, index.slots
    assert records is not None
    scorer.table, scorer.projected_slots, scorer.projected_tokens, scorer.projected_tokens_scale = index, None, None, None
    scorer.model.requires_grad_(True)
    opt = _make_adamw(torch, scorer.model.parameters(), lr=lr, weight_decay=0.02, cuda=(dev.type == "cuda"))
    total_steps = math.ceil(len(train_idx) / batch_size) * epochs
    warm = max(1, total_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min((t + 1) / warm, max(0.0, (total_steps - t) / max(1, total_steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=True) if (dev.type == "cuda" and cuda_amp_dtype(dev) == torch.float16) else None
    scorer.train()
    last_loss = 0.0
    for ep in range(epochs):
        running = torch.zeros((), device=dev, dtype=torch.float32)
        for ix in train_idx[torch.randperm(len(train_idx), device=train_idx.device)].split(batch_size):
            sub = batch.select(ix)
            opt.zero_grad(set_to_none=True)
            loss = set_loss(scorer(records, sub, table=index), targets[ix], sub.index >= 0, row_weights=(row_weights[ix] if row_weights is not None else None))
            _optimizer_step(torch, loss, opt, sched, scorer.model, scaler)
            running += loss.detach() * len(ix)
        if not running.isfinite().item():
            raise ValueError(f"non-finite {tag} loss at epoch {ep + 1}")
        last_loss = float(running.item()) / max(1, len(train_idx))
        print(f"[{tag}] epoch {ep + 1}/{epochs} loss={last_loss:.4f} rows={len(train_idx):,}", flush=True)
    if not all(p.isfinite().all().item() for p in scorer.model.parameters()):
        raise ValueError(f"non-finite {tag} parameters")
    scorer.eval()
    return {"steps": total_steps, "final_loss": round(last_loss, 6), "rows": int(len(train_idx))}


def _train_gate(scorer: InteractionScorer, index: FunderInteractionIndex, gate_sources: list, *, epochs: int, lr: float, batch_size: int) -> dict[str, int]:
    scorer.eval()
    xs, ys = [], []
    with torch.no_grad():
        for batch, teacher, hold_idx in gate_sources:
            for ix in hold_idx.split(batch_size):
                if ix.numel():
                    sub = batch.select(ix)
                    z, t_sub = scorer(index.slots, sub, table=index), teacher[ix]
                    xs.append(scorer.gate_inputs(sub, z))
                    ys.append((((z >= 0.0) != (t_sub >= 0.5)) & (sub.index >= 0) & (t_sub >= 0.0)).any(1).float())
    if not xs:
        return {"examples": 0, "disagreements": 0}
    x_all, y_all = torch.cat(xs, dim=0), torch.cat(ys, dim=0)
    scorer.gate.requires_grad_(True).train()
    opt = torch.optim.AdamW(scorer.gate.parameters(), lr=lr)
    for _ in range(max(1, epochs)):
        for ix in torch.randperm(len(x_all), device=x_all.device).split(batch_size):
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(scorer.gate(x_all[ix]).flatten(), y_all[ix]).backward()
            opt.step()
    if not all(p.isfinite().all().item() for p in scorer.gate.parameters()):
        raise ValueError("non-finite gate parameters")
    scorer.eval()
    return {"examples": int(len(y_all)), "disagreements": int(y_all.sum().item())}


def _compute_stage2b_mask(q_text: str, cands: list[str], gold_set: set[str], origin: str, ror_by_id: dict[str, dict], train_pos: set[str] | None, mentions_fn, extra_aliases: dict, sealed: set[str] = frozenset()) -> list[int]:
    if not gold_set:
        return [0 if x in sealed else 1 for x in cands]
    t_txt, g0 = extract_target_text(q_text), (next(iter(gold_set)) if len(gold_set) == 1 else None)
    return [
        0 if (x in sealed or (x not in gold_set and (
            (origin == "matched_supplement" and g0 is not None and _is_ror_neighbor_2hop(g0, x, ror_by_id)
             and is_ror_grounded_in_target({"funder_name": t_txt}, ror_by_id[x], extra_aliases=extra_aliases.get(x, ())))
            or (mentions_fn is not None and train_pos is not None and x not in train_pos and mentions_fn(t_txt, x, gold_set))
        ))) else 1 for x in cands
    ]


def _build_reviewer_shortlist_rows(*, stage: str, router: FunderBenefitRouter, cand_gen: ModeIsolatedCandidateGenerator, rng: random.Random, seed: int, **kw) -> list[dict]:
    """Assemble Reviewer shortlist rows for Stage 2A or Stage 2B without force-inserting omitted golds."""
    out: list[dict] = []
    if stage == "stage2a":
        s2a_rows, probs, risks, metas, keep_rate = kw["s2a_rows"], kw["probs"], kw["risks"], kw["metas"], float(kw.get("keep_rate", 0.35))
        for i, row in enumerate(s2a_rows):
            if float(risks[i]) < 0.05 and rng.random() >= keep_rate:
                continue
            w = 8 if metas[i].force_wide else rng.choices([4, 6, 8], weights=[4, 3, 3])[0]
            if not (short_c := router.assemble_shortlist(row["cands_48"], probs[i], w, metas[i], row["s"], gen=cand_gen.gen, seed=seed)):
                continue
            t_map = dict(zip(row["cands_48"], row["targets"], strict=True))
            vals = [float(t_map.get(r, 0.0)) for r in short_c]
            m_vec = [1 if v >= 0.0 else 0 for v in vals]
            if any(m_vec):
                item: dict[str, Any] = {"s": row["s"], "c": short_c, "y": [max(0.0, v) for v in vals], "w": float(row.get("w", 1.0)), "mode": row["mode"]}
                if not all(m_vec):
                    item["m"] = m_vec
                out.append(item)
        return out

    focals, s2b_by_key, s2b_probs, s2b_metas, ror_by_id = kw["focals"], kw["s2b_by_key"], kw["s2b_probs"], kw["s2b_metas"], kw["ror_by_id"]
    epoch_idx, prod = int(kw.get("epoch_idx", 0)), bool(kw.get("production_widths", False))
    augment, train_pos, mentions_fn, extra_map = bool(kw.get("augment", True)), kw.get("train_positive_rors"), kw.get("mentions_fn"), kw.get("extra_aliases") or {}
    entries = []
    for e in focals:
        rid, aidx = str(e["record_id"]), int(e["assertion_idx"])
        if sup := [m for m in (e.get("supported_modes") or MODES) if (rid, aidx, m) in s2b_by_key]:
            chosen = sup if prod else select_epoch_modes(sup, epoch_idx)
            entries.extend((e, s2b_by_key[(rid, aidx, m)], m, float(e["sample_weight"]) / len(chosen)) for m in chosen)
    if not entries:
        return []
    if prod:
        idxs = [row["row_idx"] for _, row, _, _ in entries]
        sub_p, sub_v = s2b_probs[idxs], np.zeros((len(idxs), s2b_probs.shape[1]), dtype=bool)
        for j, (_, row, _, _) in enumerate(entries):
            sub_v[j, : len(row["cands_48"])] = True
        widths = router.choose_widths(sub_p, sub_v, [s2b_metas[k] for k in idxs]).tolist()
    else:
        widths = [8 if s2b_metas[row["row_idx"]].force_wide else rng.choices([4, 6, 8], weights=[4, 3, 3])[0] for _, row, _, _ in entries]

    shuf_seed = seed if prod else (seed + epoch_idx * 1009)
    for (e, row, mode, pw), width in zip(entries, widths, strict=True):
        r_idx = row["row_idx"]
        if not (short_c := router.assemble_shortlist(row["cands_48"], s2b_probs[r_idx], int(width), s2b_metas[r_idx], row["query_text"], gen=cand_gen.gen, seed=shuf_seed)):
            continue
        gold_set, origin = set(row["gold_ror_ids"]), e.get("split_origin") or row.get("split_origin") or ""
        m_vec = _compute_stage2b_mask(row["query_text"], short_c, gold_set, origin, ror_by_id, train_pos, mentions_fn, extra_map)
        if not any(m_vec):
            continue
        tr_row: dict[str, Any] = {"record_id": e["record_id"], "assertion_idx": int(e["assertion_idx"]), "mode": mode, "split_origin": origin, "s": row["query_text"], "c": short_c, "y": [1.0 if x in gold_set else 0.0 for x in short_c], "w": float(pw), "gold_ror_ids": list(row["gold_ror_ids"])}
        if not all(m_vec):
            tr_row["m"] = m_vec
        out.append(apply_shortlist_augmentations(tr_row, ror_by_id, seed=seed, epoch_idx=epoch_idx) if (augment and not prod) else tr_row)
    return out


def _step1_stage2a_distill(ctx: SimpleNamespace) -> tuple[FunderInteractionIndex, dict]:
    """Prepare natural 48-pools for Stage 2A and re-score StartLux rows using stage2a_teacher_model."""
    a, ror_by_id, sealed = ctx.args, ctx.ror_by_id, ctx.sealed_unseen
    s2a_base = Path(a.root_dir) / "data" / "stage2a_pretrain"
    s2a_path = Path(a.stage2a_rows) if a.stage2a_rows else next((s2a_base / nm for nm in ("train.jsonl.gz", "v2_stage2a_pretrain.jsonl.gz") if (s2a_base / nm).is_file()), s2a_base / "train.jsonl.gz")
    kept_raw, counts = [], Counter()
    for raw in read_jsonl_auto(str(s2a_path), limit=a.stage2a_limit):
        norm = normalize_stage2a_row(raw, ror_by_id=ror_by_id)
        if norm is None or norm["w"] <= 0.0:
            counts["skipped_invalid"] += 1; continue
        src, oc, oy = norm["source"], norm["c"], norm["y"]
        if src != "startlux_unlabeled" and ({r for r, yv in zip(oc, oy, strict=True) if yv >= 0.5} & ctx.sealed_and_neighbors):
            counts["dropped_sealed_neighbor_synth"] += 1; continue
        kept_raw.append({"s": norm["s"], "mode": parse_serialized_query(norm["s"], mode=raw.get("mode")).mode, "src": src, "w": float(norm["w"]), "orig_c": oc, "orig_y": oy, "orig_m": norm.get("m")})

    unique_pairs = list(dict.fromkeys((r["s"], r["mode"]) for r in kept_raw))
    lex_by_pair = _compute_lexical_pools_pre_cuda(ctx.cand_gen, unique_pairs, a.cap, a.workers)
    # Initialize CUDA only after the forked CPU lexical pool has exited cleanly.
    ctx.dev = _resolve_device(a.device)
    index = _open_raw_index(ctx)
    dense_by_pair, cands_by_pair = {}, {}
    for s_i in range(0, len(unique_pairs), _CHUNK_SIZE):
        part_pairs = unique_pairs[s_i:s_i + _CHUNK_SIZE]
        q_enc, dense_lists = index.encode_queries_and_dense_top_k([p[0] for p in part_pairs], k=a.dense_k)
        del q_enc
        for (q_text, mode), d32 in zip(part_pairs, dense_lists, strict=True):
            san = reconstruct_sanitized_record(parse_serialized_query(q_text, mode=mode))
            merged, _ = ctx.cand_gen.merge_and_shuffle_candidates(*san, mode, dense_ror_ids=d32, dense_k=a.dense_k, cap=a.cap, seed=20261204, shuffle=True, query_text=q_text, sanitized=san, lex_ror_ids=lex_by_pair[(q_text, mode)])
            dense_by_pair[(q_text, mode)], cands_by_pair[(q_text, mode)] = d32, merged
    del lex_by_pair

    prepared: list[dict] = []
    def _append(row: dict, cands: list[str], targets: list[float], tag: str) -> None:
        if any(t >= 0.0 for t in targets):
            prepared.append({"s": row["s"], "mode": row["mode"], "src": row["src"], "w": row["w"], "dense_top32": dense_by_pair[(row["s"], row["mode"])], "cands_48": cands, "targets": targets})
            counts[tag] += 1

    if startlux := [r for r in kept_raw if r["src"] == "startlux_unlabeled" and cands_by_pair.get((r["s"], r["mode"]))]:
        teacher = SetMatcher(a.stage2a_teacher_model or a.final_set_model, record_texts=ctx.card_texts, device=str(ctx.dev), compile=False)
        comp_of = {rid: str(int(ctx.cand_gen.gen.lineage_comp_id[idx])) for rid, idx in ctx.cand_gen.gen.idx_by_id.items()}
        eff_hom = (load_ambiguous_homonym_norms(a.root_dir) | set(ctx.cand_gen.gen.ambiguous_name_rors.keys())) - load_verified_mode1_positive_norms(a.root_dir)
        for s_i in range(0, len(startlux), 4096):
            chunk = startlux[s_i:s_i + 4096]
            scored = teacher.probabilities([(r["s"], cands_by_pair[(r["s"], r["mode"])]) for r in chunk], batch_size=max(a.reviewer_batch_size, 32), batch_tokens=max(a.reviewer_batch_tokens, 65536))
            for row, pairs in zip(chunk, scored, strict=True):
                p_cal = dict(pairs)
                if sealed and any(r in sealed and pv >= 0.5 for r, pv in p_cal.items()):
                    counts["dropped_sealed_startlux"] += 1; continue
                cands, orig_c_set = cands_by_pair[(row["s"], row["mode"])], set(row["orig_c"])
                orig_mask = {r for r, mv in zip(row["orig_c"], row["orig_m"], strict=True) if mv == 0} if row["orig_m"] is not None else set()
                if is_bare_mode1_homonym_collision(row["mode"], row["s"], p_cal, comp_of, eff_hom)[0]:
                    targets = [-1.0 if (c in orig_mask or c in sealed) else 0.0 for c in cands]
                    counts["startlux_homonym_zeroed"] += 1
                else:
                    pos = [r for r, pv in p_cal.items() if pv >= 0.5]
                    pos_nb = {n for pr in pos for n in _direct_rel_ids(pr, ror_by_id)} if pos else set()
                    t_txt = extract_target_text(row["s"]) if pos else ""
                    targets = [-1.0 if (c in orig_mask or c in sealed or (pos and c not in orig_c_set and p_cal.get(c, 0.0) < 0.5 and (c in pos_nb or any(pr in _direct_rel_ids(c, ror_by_id) for pr in pos)) and is_ror_grounded_in_target({"funder_name": t_txt}, ror_by_id[c]))) else float(p_cal.get(c, 0.0)) for c in cands]
                _append(row, cands, targets, "kept_startlux")
        del teacher
        _free_device_memory(ctx.dev)

    for row in kept_raw:
        if row["src"] == "startlux_unlabeled" or not (cands := cands_by_pair.get((row["s"], row["mode"]))):
            continue
        orig_pos = {r for r, yv in zip(row["orig_c"], row["orig_y"], strict=True) if yv >= 0.5}
        orig_mask = {r for r, mv in zip(row["orig_c"], row["orig_m"], strict=True) if mv == 0} if row["orig_m"] is not None else set()
        t_txt = extract_target_text(row["s"]) if orig_pos else ""
        targets = [1.0 if c in orig_pos else (-1.0 if (c in orig_mask or c in sealed or (orig_pos and ctx.mentions_fn and ctx.mentions_fn(t_txt, c, orig_pos))) else 0.0) for c in cands]
        _append(row, cands, targets, "kept_synth_mined")

    if not prepared:
        raise ValueError("no Stage 2A rows available after filtering")
    schema = pa.schema([("s", pa.string()), ("mode", pa.string()), ("src", pa.string()), ("w", pa.float64()), ("dense_top32", pa.list_(pa.string())), ("cands_48", pa.list_(pa.string())), ("targets", pa.list_(pa.float32()))])
    _atomic_write_parquet(str(ctx.work_dir / "stage2a_prepared.parquet"), pa.Table.from_pylist(prepared, schema=schema))
    stats = {"kept_rows": len(prepared), "counts": dict(sorted(counts.items()))}
    _write_json_atomic(stats, ctx.work_dir / "step1_stage2a_distill.done")
    return index, stats


def _load_stage2b_data(ctx: SimpleNamespace) -> None:
    a, ror_by_id, sealed = ctx.args, ctx.ror_by_id, ctx.sealed_unseen
    sdir = Path(a.root_dir) / "data" / "splits"
    works = read_jsonl_auto(str(sdir / "train_works.jsonl.gz")) if (sdir / "train_works.jsonl.gz").is_file() else []
    focals = read_jsonl_auto(str(sdir / "train_focal_assertions.jsonl.gz")) if (sdir / "train_focal_assertions.jsonl.gz").is_file() else []
    cols = ("record_id", "assertion_idx", "mode", "query_text", "dense_top32", "merged_cands_48", "cands", "gold_ror_ids", "sample_weight", "split_origin")
    cand_by_key = {(str(r["record_id"]), int(r["assertion_idx"]), str(r["mode"])): r for r in read_candidates_auto(a.train_candidates_parquet, columns=cols)}
    for nm in ("extra_works_candidates.parquet", "extra_candidates.parquet"):
        if (ep := Path(a.train_candidates_parquet).parent / nm).is_file():
            for r in read_candidates_auto(str(ep), columns=cols):
                cand_by_key.setdefault((str(r["record_id"]), int(r["assertion_idx"]), str(r["mode"])), r)
    extra_paths = list(a.extra_works_jsonl or ()) or [str(p) for fn in ("real_mined_works.jsonl.gz", "minimal_pair_works.jsonl.gz") if (p := Path(a.root_dir) / "data" / "extra_works" / fn).is_file()]
    works, focals, has_extra = _load_extra_works_and_focals(a.root_dir, extra_paths, works, focals, cand_by_key=cand_by_key, blocked_fundrefs=ctx.blocked_fundrefs, include_candidates=True)

    if not (oof_paths := sorted(Path(a.oof_dir).glob("oof_fold_*.parquet"))):
        raise FileNotFoundError(f"no oof_fold_*.parquet files in {a.oof_dir}")
    oof_by_key, fold_by_key = {}, {}
    for op in oof_paths:
        f_hint = int(op.stem.rsplit("_", 1)[-1])
        for row in pq.read_table(str(op)).to_pylist():
            rid, aidx, mode = str(row["record_id"]), int(row["assertion_idx"]), str(row["mode"])
            oof_by_key[(rid, aidx, mode)], fold_by_key[(rid, aidx)] = row, int(row.get("fold", f_hint))

    cleaned_focals, quarantined, _ = _apply_cleaned_manifest_to_focals(focals, a.cleaned_manifest, has_extra=has_extra)
    if works and any((str(e["record_id"]), int(e["assertion_idx"])) not in fold_by_key for e in cleaned_focals):
        r2f = assign_folds_for_works(works, focal_entries=cleaned_focals)
        for e in cleaned_focals:
            fold_by_key.setdefault((str(e["record_id"]), int(e["assertion_idx"])), int(r2f.get(e["record_id"], 1)))

    train_pos_all = {g for e in cleaned_focals for g in (*(e.get("named_ror_ids") or ()), *(e.get("ror_ids_target_only") or ()))}
    train_pos_nf0 = {g for e in cleaned_focals if fold_by_key.get((str(e["record_id"]), int(e["assertion_idx"])), 1) != 0 for g in (*(e.get("named_ror_ids") or ()), *(e.get("ror_ids_target_only") or ()))}
    platt_cfg = _load_platt_cfg(a.stage2_platt_json, a.final_set_model)
    s2b_rows, s2b_by_key = [], {}
    for e in cleaned_focals:
        rid, aidx = str(e["record_id"]), int(e["assertion_idx"])
        if (rid, aidx) in quarantined or not (sup := [m for m in (e.get("supported_modes") or MODES) if (rid, aidx, m) in cand_by_key and (rid, aidx, m) in oof_by_key]):
            continue
        fold_val, w_mode, origin = fold_by_key.get((rid, aidx), 1), float(e["sample_weight"]) / len(sup), str(e.get("split_origin") or "")
        for m in sup:
            crow, orow = cand_by_key[(rid, aidx, m)], oof_by_key[(rid, aidx, m)]
            q_text = str(crow["query_text"])
            if not (cands := [x for x in extract_cands_from_row(crow) if x in ror_by_id][: a.cap]):
                continue
            raw_g = e.get("ror_ids_target_only") if (m == "funder_string" and e.get("ror_ids_target_only") is not None) else e.get("named_ror_ids")
            gold = [g for g in (raw_g if raw_g is not None else (orow.get("gold_ror_ids") or crow.get("gold_ror_ids") or [])) if g in ror_by_id]
            gold_set = set(gold)
            a_m, b_m = resolve_query_calibration(platt_cfg, q_text, mode=m)
            oof_p = {cid: float(calibrate_prob(round(float(zv), 4), a_m, b_m)) for cid, zv in zip(orow.get("cands") or (), orow.get("logits") or (), strict=True)}
            m_vec = _compute_stage2b_mask(q_text, cands, gold_set, origin, ror_by_id, train_pos_all, ctx.mentions_fn, ctx.extra_aliases, sealed=sealed)
            targets, teacher = [], []
            for cid, mv in zip(cands, m_vec, strict=True):
                op_v = oof_p.get(cid)
                if mv == 0 or (cid in sealed and op_v is not None and op_v >= 0.5):
                    targets.append(-1.0); teacher.append(-1.0)
                else:
                    gv = 1.0 if cid in gold_set else 0.0
                    targets.append(0.75 * gv + 0.25 * op_v if op_v is not None else gv)
                    teacher.append(op_v if op_v is not None else gv)
            rec = {"row_idx": len(s2b_rows), "record_id": rid, "assertion_idx": aidx, "mode": m, "fold": fold_val, "split_origin": origin, "sample_weight": float(e["sample_weight"]), "w": w_mode, "query_text": q_text, "dense_top32": list(crow.get("dense_top32") or ()), "cands_48": cands, "gold_ror_ids": gold, "targets": targets, "teacher": teacher}
            s2b_rows.append(rec); s2b_by_key[(rid, aidx, m)] = rec
    if not s2b_rows:
        raise ValueError("no joined Stage 2B rows available after manifest filtering")
    ctx.cleaned_focals, ctx.s2b_rows, ctx.s2b_by_key, ctx.fold_by_key, ctx.train_pos_all, ctx.train_pos_nf0 = cleaned_focals, s2b_rows, s2b_by_key, fold_by_key, train_pos_all, train_pos_nf0


def _pack_target(rows: list[dict], key: str, cap: int, batch_index: torch.Tensor, dev: torch.device) -> torch.Tensor:
    arr = np.full((len(rows), cap), -1.0, dtype=np.float32)
    for i, r in enumerate(rows):
        arr[i, : len(r[key][:cap])] = r[key][:cap]
    return torch.from_numpy(arr).to(dev).masked_fill(batch_index < 0, -1.0)


def _save_s2b_cache(work_dir: Path, s2b_rows: list[dict], p_f0: np.ndarray, p_fin: np.ndarray, metas: list[QueryRoutingMeta], cap: int) -> None:
    n = len(metas)
    grp, lin, lex = np.zeros((n, cap), dtype=np.int32), np.full((n, cap), -1, dtype=np.int32), np.zeros((n, cap), dtype=bool)
    for i, m in enumerate(metas):
        k = min(cap, len(m.cand_group_ids))
        grp[i, :k], lin[i, :k], lex[i, :k] = m.cand_group_ids[:k], m.cand_lineage_ids[:k], m.cand_lex_hit[:k]
    tmp = work_dir / f".s2b_shortlist_inputs.{os.getpid()}.tmp.npz"
    np.savez(tmp, probs_fold0=p_f0.astype(np.float32), probs_final=p_fin.astype(np.float32), flags=np.array([[m.force_wide, m.is_bare_mode1, m.is_compound] for m in metas], dtype=bool), cand_group_ids=grp, cand_lineage_ids=lin, cand_lex_hit=lex)
    os.replace(tmp, work_dir / "s2b_shortlist_inputs.npz")
    _write_json_atomic({"keys": [[r["record_id"], r["assertion_idx"], r["mode"]] for r in s2b_rows]}, work_dir / "s2b_keys.json")


def _load_s2b_cache(work_dir: Path, s2b_by_key: dict) -> tuple[np.ndarray, np.ndarray, list[QueryRoutingMeta]]:
    d, keys = np.load(work_dir / "s2b_shortlist_inputs.npz"), json.loads((work_dir / "s2b_keys.json").read_text(encoding="utf-8"))["keys"]
    for i, (rid, aidx, mode) in enumerate(keys):
        if (str(rid), int(aidx), str(mode)) in s2b_by_key:
            s2b_by_key[(str(rid), int(aidx), str(mode))]["row_idx"] = i
    metas = [QueryRoutingMeta(bool(d["flags"][i, 0]), bool(d["flags"][i, 1]), bool(d["flags"][i, 2]), tuple(int(x) for x in d["cand_group_ids"][i].tolist()), tuple(int(x) for x in d["cand_lineage_ids"][i].tolist()), tuple(bool(x) for x in d["cand_lex_hit"][i].tolist())) for i in range(len(keys))]
    return d["probs_fold0"], d["probs_final"], metas


def _step2_scorer(ctx: SimpleNamespace, index: FunderInteractionIndex) -> dict:
    """Train scorer_stage1, leak-free scorer_fold0, full scorer + gate, and precompute shortlist scores."""
    a, dev, wd = ctx.args, ctx.dev, ctx.work_dir
    torch.manual_seed(a.seed)
    s2a_rows = pq.read_table(str(wd / "stage2a_prepared.parquet")).to_pylist()
    s2a_batch, _ = _build_aligned_chunks(index, ctx.cand_gen.gen, [r["s"] for r in s2a_rows], [r["dense_top32"] for r in s2a_rows], [r["cands_48"] for r in s2a_rows], [r["mode"] for r in s2a_rows], cap=a.cap, dense_k=a.dense_k)
    s2a_tgt = _pack_target(s2a_rows, "targets", a.cap, s2a_batch.index, dev)
    s2a_w = torch.tensor([float(r["w"]) for r in s2a_rows], device=dev, dtype=torch.float32)
    s2a_res = torch.tensor([reserve_for_gate(r["s"]) for r in s2a_rows], device=dev, dtype=torch.bool)

    meta = {"records": index.records_sha, "weights": index.weights_sha, "query_max_tokens": a.query_max_tokens, "record_max_tokens": a.record_max_tokens, "query_tokens": a.query_tokens, "record_tokens": a.record_tokens}
    scorer_s1 = InteractionScorer(F_TOTAL, int(index.retriever_vectors.shape[1]), table=index, align_k=a.align_k, align_dense_k=a.align_dense_k, lex_cap=a.cap).to(dev)
    _fit_standardization(scorer_s1, s2a_batch, s2a_res)
    s1_st = _train_scorer_stage(scorer_s1, index, s2a_batch, s2a_tgt, s2a_res, epochs=a.scorer_s1_epochs, lr=a.scorer_s1_lr, batch_size=a.scorer_s1_batch, row_weights=s2a_w, tag="scorer_stage1")
    scorer_s1.save(wd / "scorer_stage1.safetensors", metadata=meta)

    res_idx = torch.where(s2a_res)[0]
    s2a_res_b, s2a_res_t = s2a_batch.select(res_idx), s2a_tgt[res_idx]
    # Free full Stage 2A tensors before allocating Stage 2B aligned inputs.
    del s2a_batch, s2a_tgt, s2a_w, s2a_res
    _free_device_memory(dev)

    s2b = ctx.s2b_rows
    s2b_b, s2b_metas = _build_aligned_chunks(index, ctx.cand_gen.gen, [r["query_text"] for r in s2b], [r["dense_top32"] for r in s2b], [r["cands_48"] for r in s2b], [r["mode"] for r in s2b], cap=a.cap, dense_k=a.dense_k)
    s2b_t, s2b_tch = _pack_target(s2b, "targets", a.cap, s2b_b.index, dev), _pack_target(s2b, "teacher", a.cap, s2b_b.index, dev)
    s2b_w = torch.tensor([float(r["w"]) for r in s2b], device=dev, dtype=torch.float32)
    s2b_res = torch.tensor([reserve_for_gate(r["query_text"]) for r in s2b], device=dev, dtype=torch.bool)
    non_f0 = torch.tensor([int(r["fold"]) != 0 for r in s2b], device=dev, dtype=torch.bool)

    def _fit_branch(subset, fname, tag):
        sc = _clone_scorer(scorer_s1, index, dev)
        st = _train_scorer_stage(sc, index, s2b_b, s2b_t, s2b_res, epochs=a.scorer_s2_epochs, lr=a.scorer_s2_lr, batch_size=a.scorer_s2_batch, row_weights=s2b_w, subset_mask=subset, tag=tag)
        rm = s2b_res if subset is None else (s2b_res & subset)
        gst = _train_gate(sc, index, [(s2a_res_b, s2a_res_t, torch.arange(len(s2a_res_t), device=dev)), (s2b_b, s2b_tch, torch.where(rm)[0])], epochs=a.gate_epochs, lr=a.gate_lr, batch_size=a.gate_batch)
        sc.save(wd / fname, metadata=meta)
        if len(index.ror_ids) > 0:
            sc.project_records(index)
        return sc, sc.score(index.slots, s2b_b, risk=False, table=index)[0].cpu().numpy(), st, gst

    sc_f0, p_f0, s2_f0_st, g_f0_st = _fit_branch(non_f0, "scorer_fold0.safetensors", "scorer_fold0")
    sc_fin, p_fin, s2_fin_st, g_fin_st = _fit_branch(None, "scorer.safetensors", "scorer_final")
    _save_s2b_cache(wd, s2b, p_f0, p_fin, s2b_metas, a.cap)
    del s2a_res_b, s2a_res_t, s2b_b, s2b_t, s2b_tch, s2b_w, s2b_res, non_f0, p_f0, p_fin
    _free_device_memory(dev)

    router, rng_f0, rng_fin, sl_f0, sl_fin = FunderBenefitRouter(FunderPolicy(threshold=0.5)), random.Random(a.seed), random.Random(a.seed), [], []
    for s_i in range(0, len(s2a_rows), _CHUNK_SIZE):
        ch = s2a_rows[s_i:s_i + _CHUNK_SIZE]
        qt, d32, c48, md = [r["s"] for r in ch], [r["dense_top32"] for r in ch], [r["cands_48"] for r in ch], [r["mode"] for r in ch]
        q_enc, _ = index.encode_queries_and_dense_top_k(qt, k=0)
        pf0_c, rf0_c, _, mc = index.score_candidates(q_enc, qt, d32, c48, ctx.cand_gen.gen, sc_f0, modes=md, cap=a.cap, risk=True)
        pfin_c, rfin_c, _, _ = index.score_candidates(q_enc, qt, d32, c48, ctx.cand_gen.gen, sc_fin, modes=md, cap=a.cap, risk=True)
        del q_enc
        sl_f0.extend(_build_reviewer_shortlist_rows(stage="stage2a", router=router, cand_gen=ctx.cand_gen, rng=rng_f0, seed=a.seed, s2a_rows=ch, probs=pf0_c, risks=rf0_c, metas=mc, keep_rate=a.reviewer_s1_keep))
        sl_fin.extend(_build_reviewer_shortlist_rows(stage="stage2a", router=router, cand_gen=ctx.cand_gen, rng=rng_fin, seed=a.seed, s2a_rows=ch, probs=pfin_c, risks=rfin_c, metas=mc, keep_rate=a.reviewer_s1_keep))
    write_jsonl_gz(str(wd / "stage2a_shortlists_fold0.jsonl.gz"), sl_f0)
    write_jsonl_gz(str(wd / "stage2a_shortlists_final.jsonl.gz"), sl_fin)
    del scorer_s1, sc_f0, sc_fin
    _free_device_memory(dev)
    stats = {"stage1": s1_st, "stage2_fold0": s2_f0_st, "gate_fold0": g_f0_st, "stage2_final": s2_fin_st, "gate_final": g_fin_st, "stage2a_shortlists_fold0": len(sl_f0), "stage2a_shortlists_final": len(sl_fin)}
    _write_json_atomic(stats, wd / "step2_scorer.done")
    return stats


def _train_reviewer_stages(ctx: SimpleNamespace, set_model_dir: str, s2a_sl_path: Path, train_focals: list[dict], s2b_probs: np.ndarray, s2b_metas: list[QueryRoutingMeta], router: FunderBenefitRouter, train_pos: set[str], s2_epochs: int, tag: str, rng_stride: int):
    a, dev = ctx.args, ctx.dev
    torch.manual_seed(a.seed)
    teacher = SetMatcher(set_model_dir, record_texts={}, device=str(dev), compile=False)
    student, tok, cfg = new_reviewer(teacher, freeze_embeddings=True).to(dev), teacher.packer.tok, dict(teacher.cfg)
    del teacher; _free_device_memory(dev)
    q_max = min(a.query_max_tokens, int(cfg.get("query_max_tokens") or a.query_max_tokens))
    packer = TrainPacker(tok, ctx.card_texts, query_max_tokens=q_max, card_max_tokens=int(cfg["card_max_tokens"]) if cfg.get("card_max_tokens") is not None else 96, max_tokens=int(cfg["max_tokens"]) if cfg.get("max_tokens") is not None else 4992, card_id_dropout=a.card_id_dropout, seed=a.seed)
    log = lambda msg: print(msg, flush=True)
    s2a_sl = read_jsonl_auto(str(s2a_sl_path))
    s1_st = train_model_epochs(model=student, packer=packer, epoch_builders=s2a_sl, epochs=a.reviewer_s1_epochs, lr=a.reviewer_s1_lr, weight_decay=0.01, batch_size=a.reviewer_batch_size, rng=random.Random(a.seed), dev=dev, log=log, tag=f"{tag}_s1", pos_weight=a.pos_weight, batch_tokens=a.reviewer_batch_tokens, packed=None) if (a.reviewer_s1_epochs > 0 and s2a_sl) else {}
    del s2a_sl
    build_s2 = lambda ep: _build_reviewer_shortlist_rows(stage="stage2b", router=router, cand_gen=ctx.cand_gen, rng=random.Random(a.seed + ep * rng_stride), seed=a.seed, focals=train_focals, s2b_by_key=ctx.s2b_by_key, s2b_probs=s2b_probs, s2b_metas=s2b_metas, ror_by_id=ctx.ror_by_id, epoch_idx=ep, train_positive_rors=train_pos, mentions_fn=ctx.mentions_fn, extra_aliases=ctx.extra_aliases, augment=True, production_widths=False)
    s2_st = train_model_epochs(model=student, packer=packer, epoch_builders=build_s2, epochs=s2_epochs, lr=a.reviewer_s2_lr, weight_decay=0.01, batch_size=a.reviewer_batch_size, rng=random.Random(a.seed + 1), dev=dev, log=log, tag=f"{tag}_s2", pos_weight=a.pos_weight, batch_tokens=a.reviewer_batch_tokens, packed=None) if s2_epochs > 0 else {}
    if any(not p.isfinite().all().item() for p in student.parameters() if p.requires_grad):
        raise ValueError(f"non-finite {tag} reviewer parameters")
    return student, packer, s1_st, s2_st


def _step3_calib_fold0(ctx: SimpleNamespace, p_f0: np.ndarray, metas: list[QueryRoutingMeta]) -> dict:
    """Train leak-free Reviewer_fold0 on folds 1..4 and fit dual Platt calibration on fold 0."""
    a = ctx.args
    train_f = [e for e in ctx.cleaned_focals if ctx.fold_by_key.get((str(e["record_id"]), int(e["assertion_idx"])), 1) != 0]
    cal_f = [e for e in ctx.cleaned_focals if ctx.fold_by_key.get((str(e["record_id"]), int(e["assertion_idx"])), 1) == 0]
    if not train_f or not cal_f:
        raise ValueError(f"fold0 calibration requires both fold!=0 ({len(train_f)}) and fold==0 ({len(cal_f)}) focals")
    router = FunderBenefitRouter(FunderPolicy(threshold=0.5))
    student, packer, s1_st, s2_st = _train_reviewer_stages(ctx, a.fold0_set_model, ctx.work_dir / "stage2a_shortlists_fold0.jsonl.gz", train_f, p_f0, metas, router, ctx.train_pos_nf0, a.calib_s2_epochs, "calib_fold0", 97)
    real_cal = [e for e in cal_f if e.get("split_origin") != "synthetic_minimal_pair"] or cal_f
    cal_rows = _build_reviewer_shortlist_rows(stage="stage2b", router=router, cand_gen=ctx.cand_gen, rng=random.Random(a.seed), seed=a.seed, focals=real_cal, s2b_by_key=ctx.s2b_by_key, s2b_probs=p_f0, s2b_metas=metas, ror_by_id=ctx.ror_by_id, epoch_idx=0, train_positive_rors=None, mentions_fn=None, extra_aliases=ctx.extra_aliases, augment=False, production_widths=True)
    student.eval()
    oof_z = score_oof_rows(student, packer, [(r["s"], r["c"]) for r in cal_rows], ctx.dev, batch_size=max(a.reviewer_batch_size, 32), batch_tokens=max(a.reviewer_batch_tokens, 65536))
    scored = [{"record_id": r["record_id"], "assertion_idx": r["assertion_idx"], "mode": r["mode"], "cands": r["c"], "gold_ror_ids": r["gold_ror_ids"], "logits": [float(v) for v in z]} for r, z in zip(cal_rows, oof_z, strict=True)]
    key_w = {(str(e["record_id"]), int(e["assertion_idx"])): float(e["sample_weight"]) for e in real_cal}
    m_by_k: dict[tuple[str, int], set[str]] = defaultdict(set)
    for r in scored:
        m_by_k[(str(r["record_id"]), int(r["assertion_idx"]))].add(r["mode"])
    k_nm = {k: len(ms) for k, ms in m_by_k.items()}
    a_all, b_all = _fit_platt_lbfgs(*_collect_platt_arrays(scored, key_w, k_nm)[:3])
    m1_rows, ctx_rows = [r for r in scored if r["mode"] == "funder_string"], [r for r in scored if r["mode"] != "funder_string"]
    a_m1, b_m1 = _fit_platt_lbfgs(*_collect_platt_arrays(m1_rows, key_w, k_nm)[:3]) if m1_rows else (a_all, b_all)
    a_ctx, b_ctx = _fit_platt_lbfgs(*_collect_platt_arrays(ctx_rows, key_w, k_nm)[:3]) if ctx_rows else (a_all, b_all)
    payload = {"a": round(float(a_all), 6), "b": round(float(b_all), 6), "calibration": {"a": round(float(a_all), 6), "b": round(float(b_all), 6)}, "calibration_by_mode": {"mode1": {"a": round(float(a_m1), 6), "b": round(float(b_m1), 6)}, "contextual": {"a": round(float(a_ctx), 6), "b": round(float(b_ctx), 6)}}, "threshold": 0.5, "n_cal_rows": len(scored), "n_mode1_rows": len(m1_rows), "n_contextual_rows": len(ctx_rows), "stage1_stats": s1_st, "stage2_stats": s2_st}
    _write_json_atomic(payload, ctx.work_dir / "calib_fold0" / "platt_params.json")
    _write_json_atomic(payload, ctx.work_dir / "step3_calib_fold0.done")
    del student, packer; _free_device_memory(ctx.dev)
    return payload


def _step4_reviewer(ctx: SimpleNamespace, p_fin: np.ndarray, metas: list[QueryRoutingMeta]) -> dict:
    """Train final shortlist Reviewer on Stage 2A + 100% cleaned Stage 2B and save reviewer + router."""
    a, wd = ctx.args, ctx.work_dir
    cal = json.loads((wd / "calib_fold0" / "platt_params.json").read_text(encoding="utf-8"))
    router = FunderBenefitRouter(FunderPolicy(threshold=0.5), calibration=cal["calibration"], calibration_by_mode=cal["calibration_by_mode"])
    student, packer, s1_st, s2_st = _train_reviewer_stages(ctx, a.final_set_model, wd / "stage2a_shortlists_final.jsonl.gz", ctx.cleaned_focals, p_fin, metas, router, ctx.train_pos_all, a.reviewer_s2_epochs, "reviewer", 131)
    scorer_sha = file_sha256(wd / "scorer.safetensors")
    rev_p, rt_p = wd / "reviewer.safetensors", wd / "router.safetensors"
    save_reviewer(student, rev_p, a.final_set_model, scorer_sha)
    router.save(rt_p, scorer_sha=scorer_sha, reviewer_sha=file_sha256(rev_p))
    stats = {"stage1_stats": s1_st, "stage2_stats": s2_st, "scorer_sha256": scorer_sha, "reviewer_sha256": file_sha256(rev_p), "router_sha256": file_sha256(rt_p)}
    _write_json_atomic(stats, wd / "step4_reviewer.done")
    del student, packer; _free_device_memory(ctx.dev)
    return stats


def _step5_bundle(args: argparse.Namespace, work_dir: Path, dev: torch.device) -> dict:
    rdir = Path(args.root_dir) / "data" / "ror_records"
    cal = json.loads((work_dir / "calib_fold0" / "platt_params.json").read_text(encoding="utf-8"))
    package_fast_bundle(args.out_bundle_dir, retriever_dir=args.retriever_dir, set_model_dir=args.final_set_model, scorer_path=work_dir / "scorer.safetensors", reviewer_path=work_dir / "reviewer.safetensors", router_path=work_dir / "router.safetensors", records_path=rdir / "records.jsonl.gz", extra_manifest={"calibration_fold0": {"calibration": cal["calibration"], "calibration_by_mode": cal["calibration_by_mode"]}})
    manifest = verify_fast_bundle(args.out_bundle_dir, rdir / "records.jsonl.gz", allow_new_records=False)
    caches = {k: bool(ensure_fast_cache(args.out_bundle_dir, rdir, cp, quantize_index=qf, device=str(dev), allow_new_records=False)) for k, cp, qf in (("fast_cache", args.build_fast_cache, False), ("quantized_cache", args.build_quantized_cache, True)) if cp}
    summary = {"bundle_dir": str(Path(args.out_bundle_dir).resolve()), "schema": manifest["schema"], "records_sha256": manifest["records_sha256"], "calibration_fold0": cal, "caches_built": caches}
    _write_json_atomic(summary, work_dir / "fit_summary.json")
    _write_json_atomic(summary, work_dir / "step5_bundle.done")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Memory-safe 1x H200 training pipeline for funder-fast-v1 bundles.")
    p.add_argument("--root-dir", default=default_root_dir())
    p.add_argument("--extra-works-jsonl", nargs="*", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--overwrite", action="store_true")
    for flag in ("--stage2a-rows", "--stage2a-teacher-model", "--stage2-platt-json", "--build-fast-cache", "--build-quantized-cache"):
        p.add_argument(flag, default=None)
    for flag in ("--retriever-dir", "--fold0-set-model", "--final-set-model", "--train-candidates-parquet", "--oof-dir", "--cleaned-manifest", "--work-dir", "--out-bundle-dir"):
        p.add_argument(flag, required=True)
    for flag, tp, default in (
        ("--query-max-tokens", int, 384), ("--record-max-tokens", int, 128), ("--query-tokens", int, 96), ("--record-tokens", int, 96),
        ("--cap", int, 48), ("--dense-k", int, 32), ("--align-k", int, 16), ("--align-dense-k", int, 8),
        ("--scorer-s1-epochs", int, 4), ("--scorer-s1-lr", float, 5e-4), ("--scorer-s1-batch", int, 384),
        ("--scorer-s2-epochs", int, 5), ("--scorer-s2-lr", float, 1e-4), ("--scorer-s2-batch", int, 256),
        ("--gate-epochs", int, 14), ("--gate-lr", float, 2e-3), ("--gate-batch", int, 512),
        ("--reviewer-s1-epochs", int, 1), ("--reviewer-s1-lr", float, 7e-6), ("--reviewer-s1-keep", float, 0.35),
        ("--reviewer-s2-epochs", int, 3), ("--reviewer-s2-lr", float, 3.5e-6), ("--calib-s2-epochs", int, 2),
        ("--reviewer-batch-tokens", int, 32768), ("--reviewer-batch-size", int, 16),
        ("--pos-weight", float, 2.0), ("--card-id-dropout", float, 0.75), ("--stage2a-limit", int, 0), ("--workers", int, 8), ("--seed", int, 1363),
    ):
        p.add_argument(flag, type=tp, default=default)
    return p


def main(argv: list[str] | None = None) -> dict:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = build_parser().parse_args(argv)
    t0, wd, ow = time.time(), Path(args.work_dir), bool(args.overwrite)
    wd.mkdir(parents=True, exist_ok=True)
    has = lambda *fns: all((wd / fn).is_file() for fn in fns)
    need_s1 = ow or not has("step1_stage2a_distill.done", "stage2a_prepared.parquet")
    need_s2 = ow or need_s1 or not has("step2_scorer.done", "scorer.safetensors", "scorer_fold0.safetensors", "s2b_shortlist_inputs.npz", "s2b_keys.json", "stage2a_shortlists_fold0.jsonl.gz", "stage2a_shortlists_final.jsonl.gz")
    need_s3 = ow or need_s2 or not has("step3_calib_fold0.done", "calib_fold0/platt_params.json")
    need_s4 = ow or need_s3 or not has("step4_reviewer.done", "reviewer.safetensors", "router.safetensors")
    need_s5 = ow or need_s4 or not (has("step5_bundle.done", "fit_summary.json") and (Path(args.out_bundle_dir) / "manifest.json").is_file())

    if not any((need_s1, need_s2, need_s3, need_s4)):
        dev, rdir = _resolve_device(args.device), Path(args.root_dir) / "data" / "ror_records"
        if need_s5:
            summary = _step5_bundle(args, wd, dev)
            summary["elapsed_seconds"] = round(time.time() - t0, 2)
            _write_json_atomic(summary, wd / "fit_summary.json")
            return summary
        verify_fast_bundle(args.out_bundle_dir, rdir / "records.jsonl.gz", allow_new_records=False)
        for cp, qf in ((args.build_fast_cache, False), (args.build_quantized_cache, True)):
            if cp:
                ensure_fast_cache(args.out_bundle_dir, rdir, cp, quantize_index=qf, device=str(dev), allow_new_records=False)
        return json.loads((wd / "fit_summary.json").read_text(encoding="utf-8"))

    blocked = load_all_blocked_fundref_ids(args.root_dir)
    cand_gen = ModeIsolatedCandidateGenerator(root_dir=args.root_dir, blocked_fundrefs=blocked)
    sealed = load_sealed_unseen_rors(args.root_dir)
    ctx = SimpleNamespace(
        args=args, work_dir=wd, dev=None, blocked_fundrefs=blocked, cand_gen=cand_gen,
        records=cand_gen.gen.records, ror_by_id=cand_gen.ror_by_id,
        card_texts={r["ror_id"]: format_compact_ror_card(r) for r in cand_gen.gen.records},
        sealed_unseen=sealed, sealed_and_neighbors=compute_sealed_and_neighbors(sealed, cand_gen.ror_by_id) if sealed else set(),
        mentions_fn=build_mention_tester(cand_gen.ror_by_id), extra_aliases=_load_optional_extra_aliases(args.root_dir, cand_gen.ror_by_id),
    )

    index = None
    if need_s1:
        index, s1_info = _step1_stage2a_distill(ctx)
        print(f"[step1] prepared {s1_info['kept_rows']:,} Stage 2A rows", flush=True)
    ctx.dev = ctx.dev or _resolve_device(args.device)
    _load_stage2b_data(ctx)
    if need_s2:
        index = index or _open_raw_index(ctx)
        print(f"[step2] scorer complete: {json.dumps(_step2_scorer(ctx, index))}", flush=True)
    if index is not None:
        del index; _free_device_memory(ctx.dev)

    p_f0, p_fin, metas = _load_s2b_cache(wd, ctx.s2b_by_key) if (need_s3 or need_s4) else (None, None, None)
    if need_s3:
        assert p_f0 is not None and metas is not None
        print(f"[step3] fold0 dual Platt: {json.dumps(_step3_calib_fold0(ctx, p_f0, metas)['calibration_by_mode'])}", flush=True)
    if need_s4:
        assert p_fin is not None and metas is not None
        print(f"[step4] reviewer saved: sha={_step4_reviewer(ctx, p_fin, metas)['reviewer_sha256'][:12]}", flush=True)

    summary = _step5_bundle(args, wd, ctx.dev)
    summary["elapsed_seconds"] = round(time.time() - t0, 2)
    _write_json_atomic(summary, wd / "fit_summary.json")
    print(f"[fast_fit] complete in {summary['elapsed_seconds']}s -> {summary['bundle_dir']}", flush=True)
    return summary


if __name__ == "__main__":
    main()
