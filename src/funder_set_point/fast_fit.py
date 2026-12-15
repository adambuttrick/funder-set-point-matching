"""Memory-safe, resumable 1x H200 training pipeline producing a verified `funder-fast-v1` bundle."""
from __future__ import annotations

import argparse, gc, hashlib, json, math, os, random, time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np, pyarrow.parquet as pq, torch, torch.nn.functional as F

from funder_set_point import fast_bundle, fast_fit_data as fdata, fast_router as fr, stage2_set_model as s2m, teacher as tch
from funder_set_point.data_loader import ModeIsolatedCandidateGenerator, format_compact_ror_card, load_all_blocked_fundref_ids
from funder_set_point.fast_bundle import FunderInteractionIndex, _write_json_atomic, ensure_fast_cache, file_sha256
from funder_set_point.fast_features import F_TOTAL, QueryRoutingMeta
from funder_set_point.fast_scorer import AlignedInputs, InteractionScorer
from funder_set_point.hub_set_model import SetMatcher, cuda_amp_dtype
from funder_set_point.records import default_root_dir

_compute_lexical_pools_pre_cuda = fdata._compute_lexical_pools_pre_cuda
_REV_HP = ("reviewer_s1_epochs", "reviewer_s1_lr", "reviewer_s2_lr", "reviewer_batch_tokens",
           "reviewer_batch_size", "pos_weight", "card_id_dropout", "query_max_tokens", "seed")
_STEP_HP = {
    1: ("cap", "dense_k", "query_max_tokens", "record_max_tokens", "query_tokens", "record_tokens",
        "stage2a_limit", "stage2a_teacher_pos_weight", "seed"),
    2: ("cap", "dense_k", "align_k", "align_dense_k", "scorer_s1_epochs", "scorer_s1_lr", "scorer_s1_batch",
        "scorer_s2_epochs", "scorer_s2_lr", "scorer_s2_batch", "gate_epochs", "gate_lr", "gate_batch", "reviewer_s1_keep", "seed"),
    3: (*_REV_HP, "calib_s2_epochs"),
    4: (*_REV_HP, "reviewer_s2_epochs"),
}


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
    pos, neg = active & (y >= 0.5), active & (y < 0.1)
    ranking = (F.softplus(z.masked_fill(~neg, -1e4).amax(1, keepdim=True) - z + 1.0) * pos * y * neg.any(1, keepdim=True)).sum(1)
    per_row = (F.binary_cross_entropy_with_logits(z, y, reduction="none").sum(1) + 0.15 * ranking
               + 0.30 * F.smooth_l1_loss(z.sigmoid().sum(1), y.sum(1), reduction="none"))
    if row_weights is None:
        return per_row.mean()
    w = row_weights.to(device=per_row.device, dtype=per_row.dtype).clamp_min(0.0)
    return (per_row * w).sum() / w.sum().clamp_min(1e-12)


def _free_device_memory(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_device(device_arg: str) -> torch.device:
    return torch.device(device_arg) if (device_arg and device_arg != "auto") else torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _open_raw_index(ctx: SimpleNamespace) -> FunderInteractionIndex:
    a = ctx.args
    cp = (ctx.work_dir / "raw_passage_cache.safetensors") if getattr(a, "save_raw_index_cache", False) else None
    return FunderInteractionIndex(a.retriever_dir, ctx.records, Path(a.root_dir) / "data" / "ror_records", card_texts=ctx.card_texts,
                                  raw_mode=True, cache_path=cp, device=ctx.dev, query_max_tokens=a.query_max_tokens,
                                  record_max_tokens=a.record_max_tokens, query_tokens=a.query_tokens, record_tokens=a.record_tokens)


def _build_aligned_chunks(
    index: FunderInteractionIndex, gen, query_texts: list[str], dense_top32: list[list[str]] | None,
    cands_48: list[list[str]], modes: list[str | None], *, cap: int, dense_k: int,
) -> tuple[AlignedInputs, list[QueryRoutingMeta]]:
    """Build `AlignedInputs` in chunks with `tokens` stored exclusively in pageable CPU RAM."""
    n, dev = len(query_texts), index.device
    if n == 0:
        d, dt, qt = index.retriever_vectors.shape[1], index.retriever_vectors.dtype, index.query_tokens
        specs = (((0, cap), dev, torch.long), ((0, 4, d), dev, dt), ((0, cap, F_TOTAL), dev, torch.float32),
                 ((0, qt, d), "cpu", dt), ((0, qt), dev, torch.int32))
        return AlignedInputs(*(torch.empty(sh, device=dv, dtype=tp) for sh, dv, tp in specs)), []
    bufs, all_metas = None, []
    for s in range(0, n, fdata._CHUNK_SIZE):
        e = min(s + fdata._CHUNK_SIZE, n)
        q_c, d_c = query_texts[s:e], (None if dense_top32 is None else dense_top32[s:e])
        q_enc, comp_d = index.encode_queries_and_dense_top_k(q_c, k=dense_k if (d_c is None or any(not d for d in d_c)) else 0)
        eff_d = comp_d if d_c is None else [d or cd for d, cd in zip(d_c, comp_d, strict=True)]
        part, metas = index.build_aligned_inputs(q_enc, q_c, eff_d, cands_48[s:e], gen, modes=modes[s:e], cap=cap, offload_tokens_cpu=True)
        bufs = bufs or [torch.empty((n, *t.shape[1:]), dtype=t.dtype, device=("cpu" if i == 3 else dev)) for i, t in enumerate(part)]
        for dst, src in zip(bufs, part, strict=True):
            dst[s:e].copy_(src)
        all_metas.extend(metas)
        del q_enc, part
    assert bufs is not None
    return AlignedInputs(*bufs), all_metas


def _clone_scorer(src: InteractionScorer, index: FunderInteractionIndex, dev: torch.device) -> InteractionScorer:
    sc = InteractionScorer(
        src.feature_count, src.hidden_dim, table=index, align_k=src.model.alignment.align_k,
        align_dense_k=src.model.alignment.align_dense_k, lex_cap=src.model.alignment.lex_cap,
    ).to(dev)
    sc.load_state_dict({k: v.detach().clone() for k, v in src.state_dict().items()}, strict=True)
    return sc


def _fit_standardization(scorer: InteractionScorer, batch: AlignedInputs, reserved: torch.Tensor) -> None:
    keep = ~reserved if (~reserved).any() else torch.ones_like(reserved, dtype=torch.bool)
    s1 = torch.zeros(scorer.feature_count, dtype=torch.float64, device=batch.features.device)
    s2, n_tot = torch.zeros_like(s1), 0
    for s in range(0, len(batch.index), 16384):
        if (mask := keep[s : s + 16384, None] & (batch.index[s : s + 16384] >= 0)).any():
            v = batch.features[s : s + 16384][mask].double()
            s1, s2, n_tot = s1 + v.sum(0), s2 + (v * v).sum(0), n_tot + int(v.shape[0])
    if n_tot > 0:
        mean = s1 / n_tot
        scorer.mean.copy_(mean.float())
        scorer.scale.copy_((s2 / n_tot - mean * mean).clamp_min(0.0).sqrt().float().clamp_min(1e-3))


def _iter_pinned_minibatches(batch: AlignedInputs, idx_cpu: torch.Tensor, batch_size: int, dev: torch.device):
    """Yield `(sub_batch, ix_dev)` using one reusable pinned CPU staging buffer with zero D2H syncs."""
    if idx_cpu.numel() == 0:
        return
    is_cuda = dev.type == "cuda" and torch.cuda.is_available()
    shape = (min(max(1, int(batch_size)), int(idx_cpu.numel())), *batch.tokens.shape[1:])
    try:
        pin_buf = torch.empty(shape, dtype=batch.tokens.dtype, device="cpu", pin_memory=is_cuda)
    except RuntimeError:
        pin_buf = torch.empty(shape, dtype=batch.tokens.dtype, device="cpu")
    ev, armed = (torch.cuda.Event() if is_cuda else None), False
    try:
        for ix_cpu in idx_cpu.split(batch_size):
            if ev is not None and armed:
                ev.synchronize()
            ix_dev = ix_cpu.to(dev, non_blocking=True) if is_cuda else ix_cpu
            if batch.tokens.device.type == "cpu":
                dst = torch.index_select(batch.tokens, 0, ix_cpu, out=pin_buf[: len(ix_cpu)])
                q_tok = dst.to(dev, non_blocking=True) if is_cuda else dst
            else:
                q_tok = batch.tokens.index_select(0, ix_dev)
            if ev is not None:
                ev.record()
                armed = True
            yield AlignedInputs(batch.index.index_select(0, ix_dev), batch.query.index_select(0, ix_dev),
                                batch.features.index_select(0, ix_dev), q_tok, batch.ids.index_select(0, ix_dev)), ix_dev
    finally:
        if ev is not None and armed:
            ev.synchronize()


def _train_scorer_stage(
    scorer: InteractionScorer, index: FunderInteractionIndex, batch: AlignedInputs, targets: torch.Tensor,
    reserved: torch.Tensor, *, epochs: int, lr: float, batch_size: int,
    row_weights: torch.Tensor | None = None, subset_mask: torch.Tensor | None = None, tag: str = "scorer",
) -> dict[str, float]:
    if epochs < 1:
        return {"steps": 0, "final_loss": 0.0, "rows": 0}
    eligible = ~reserved if subset_mask is None else ((~reserved) & subset_mask)
    if not eligible.any():
        eligible = subset_mask if (subset_mask is not None and subset_mask.any()) else torch.ones_like(reserved, dtype=torch.bool)
    dev, records = index.device, index.slots
    assert records is not None
    train_idx = torch.where(eligible.cpu())[0]
    if (multi := ((targets.index_select(0, train_idx.to(dev)) >= 0.5).sum(1) > 1).cpu()).any():
        train_idx = torch.cat((train_idx, train_idx[multi]))
    scorer.table, scorer.projected_slots, scorer.projected_tokens, scorer.projected_tokens_scale = index, None, None, None
    scorer.model.requires_grad_(True)
    opt = s2m._make_adamw(torch, scorer.model.parameters(), lr=lr, weight_decay=0.02, cuda=(dev.type == "cuda"))
    steps = math.ceil(len(train_idx) / batch_size) * epochs
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min((t + 1) / warm, max(0.0, (steps - t) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=True) if (dev.type == "cuda" and cuda_amp_dtype(dev) == torch.float16) else None
    cpu_gen = torch.Generator(device="cpu").manual_seed(int(torch.initial_seed()) & ((1 << 63) - 1))
    scorer.train()
    last_loss = 0.0
    for ep in range(epochs):
        running = torch.zeros((), device=dev, dtype=torch.float32)
        for sub, ix_dev in _iter_pinned_minibatches(batch, train_idx[torch.randperm(len(train_idx), generator=cpu_gen)], batch_size, dev):
            opt.zero_grad(set_to_none=True)
            rw = row_weights.index_select(0, ix_dev) if row_weights is not None else None
            loss = set_loss(scorer(records, sub, table=index), targets.index_select(0, ix_dev), sub.index >= 0, row_weights=rw)
            s2m._optimizer_step(torch, loss, opt, sched, scorer.model, scaler)
            running += loss.detach() * len(ix_dev)
        if not running.isfinite().item():
            raise ValueError(f"non-finite {tag} loss at epoch {ep + 1}")
        last_loss = float(running.item()) / max(1, len(train_idx))
        print(f"[{tag}] epoch {ep + 1}/{epochs} loss={last_loss:.4f} rows={len(train_idx):,}", flush=True)
    if not all(p.isfinite().all().item() for p in scorer.model.parameters()):
        raise ValueError(f"non-finite {tag} parameters")
    scorer.eval()
    return {"steps": steps, "final_loss": round(last_loss, 6), "rows": int(len(train_idx))}


def _train_gate(scorer: InteractionScorer, index: FunderInteractionIndex, gate_sources: list,
                *, epochs: int, lr: float, batch_size: int) -> dict[str, int]:
    scorer.eval()
    xs, ys = [], []
    with torch.no_grad():
        for batch, teacher, hold_idx in gate_sources:
            for sub, ix_dev in _iter_pinned_minibatches(batch, hold_idx.cpu(), batch_size, index.device):
                z, t_sub = scorer(index.slots, sub, table=index), teacher.index_select(0, ix_dev)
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


def _step1_stage2a_distill(ctx: SimpleNamespace, *, input_fingerprint: str | None = None) -> tuple[FunderInteractionIndex, dict]:
    return fdata._step1_stage2a_distill(ctx, open_raw_index_fn=_open_raw_index, resolve_device_fn=_resolve_device,
        free_device_memory_fn=_free_device_memory, compute_lex_fn=_compute_lexical_pools_pre_cuda, input_fingerprint=input_fingerprint)


def _step2_scorer(ctx: SimpleNamespace, index: FunderInteractionIndex, *, input_fingerprint: str | None = None) -> dict:
    """Train scorer_stage1, leak-free scorer_fold0, full scorer + gate, and precompute shortlist scores."""
    a, dev, wd = ctx.args, ctx.dev, ctx.work_dir
    torch.manual_seed(a.seed)
    align = lambda rows, qk: _build_aligned_chunks(index, ctx.cand_gen.gen, [r[qk] for r in rows], [r["dense_top32"] for r in rows],
                                                   [r["cands_48"] for r in rows], [r["mode"] for r in rows], cap=a.cap, dense_k=a.dense_k)
    s2a = pq.read_table(str(wd / "stage2a_prepared.parquet")).to_pylist()
    s2a_b, _ = align(s2a, "s")
    s2a_tgt = fdata._pack_target(s2a, "targets", a.cap, s2a_b.index, dev)
    s2a_w = torch.tensor([float(r["w"]) for r in s2a], device=dev, dtype=torch.float32)
    s2a_res = torch.tensor([reserve_for_gate(r["s"]) for r in s2a], device=dev, dtype=torch.bool)
    del s2a
    meta = {"records": index.records_sha, "weights": index.weights_sha,
            **{k: getattr(a, k) for k in ("query_max_tokens", "record_max_tokens", "query_tokens", "record_tokens")}}
    sc_s1 = InteractionScorer(F_TOTAL, int(index.retriever_vectors.shape[1]), table=index,
                              align_k=a.align_k, align_dense_k=a.align_dense_k, lex_cap=a.cap).to(dev)
    _fit_standardization(sc_s1, s2a_b, s2a_res)
    s1_st = _train_scorer_stage(sc_s1, index, s2a_b, s2a_tgt, s2a_res, epochs=a.scorer_s1_epochs,
                                lr=a.scorer_s1_lr, batch_size=a.scorer_s1_batch, row_weights=s2a_w, tag="scorer_stage1")
    sc_s1.save(wd / "scorer_stage1.safetensors", metadata=meta)
    res_cpu, res_dev = (r := torch.where(s2a_res.cpu())[0]), r.to(dev)
    s2a_res_b = AlignedInputs(*(t.index_select(0, res_cpu if t.device.type == "cpu" else res_dev) for t in s2a_b))
    s2a_res_t = s2a_tgt.index_select(0, res_dev)
    del s2a_b, s2a_tgt, s2a_w, s2a_res
    _free_device_memory(dev)

    if not hasattr(ctx, "s2b_rows"):
        fdata._load_stage2b_data(ctx)
    s2b = ctx.s2b_rows
    s2b_b, s2b_metas = align(s2b, "query_text")
    s2b_w = torch.tensor([float(r["w"]) for r in s2b], device=dev, dtype=torch.float32)
    s2b_res = torch.tensor([reserve_for_gate(r["query_text"]) for r in s2b], device=dev, dtype=torch.bool)
    non_f0 = torch.tensor([int(r["fold"]) != 0 for r in s2b], device=dev, dtype=torch.bool)

    def _fit_branch(subset, tgt_k: str, tch_k: str, fname: str, tag: str):
        sc, tgt = _clone_scorer(sc_s1, index, dev), fdata._pack_target(s2b, tgt_k, a.cap, s2b_b.index, dev)
        st = _train_scorer_stage(sc, index, s2b_b, tgt, s2b_res, epochs=a.scorer_s2_epochs, lr=a.scorer_s2_lr,
                                 batch_size=a.scorer_s2_batch, row_weights=s2b_w, subset_mask=subset, tag=tag)
        del tgt
        if len(index.ror_ids) > 0:
            sc.project_records(index)
        tch_t, rm = fdata._pack_target(s2b, tch_k, a.cap, s2b_b.index, dev), (s2b_res if subset is None else (s2b_res & subset))
        gst = _train_gate(sc, index, [(s2a_res_b, s2a_res_t, torch.arange(len(s2a_res_t))), (s2b_b, tch_t, torch.where(rm.cpu())[0])],
                          epochs=a.gate_epochs, lr=a.gate_lr, batch_size=a.gate_batch)
        del tch_t
        sc.save(wd / fname, metadata=meta)
        return sc, sc.score(index.slots, s2b_b, risk=False, table=index)[0].cpu().numpy(), st, gst

    sc_f0, p_f0, s2_f0_st, g_f0_st = _fit_branch(non_f0, "targets_fold0", "teacher_fold0", "scorer_fold0.safetensors", "scorer_fold0")
    sc_fin, p_fin, s2_fin_st, g_fin_st = _fit_branch(None, "targets_final", "teacher_final", "scorer.safetensors", "scorer_final")
    fdata._save_s2b_cache(wd, s2b, p_f0, p_fin, s2b_metas, a.cap)
    del s2a_res_b, s2a_res_t, s2b_b, s2b_w, s2b_res, non_f0, p_f0, p_fin
    _free_device_memory(dev)
    n_f0, n_fin = fdata._stream_stage2a_shortlists(wd, index, ctx.cand_gen, sc_f0, sc_fin, cap=a.cap, seed=a.seed, keep_rate=a.reviewer_s1_keep)
    del sc_s1, sc_f0, sc_fin
    _free_device_memory(dev)
    return fdata._write_done({"stage1": s1_st, "stage2_fold0": s2_f0_st, "gate_fold0": g_f0_st, "stage2_final": s2_fin_st,
        "gate_final": g_fin_st, "stage2a_shortlists_fold0": n_f0, "stage2a_shortlists_final": n_fin}, wd / "step2_scorer.done", input_fingerprint)


def _train_reviewer_stages(
    ctx: SimpleNamespace, set_model_dir: str, s2a_sl_path: Path, train_focals: list[dict],
    s2b_probs: np.ndarray, s2b_metas: list[QueryRoutingMeta], router: fr.FunderBenefitRouter,
    train_pos: set[str], s2_epochs: int, tag: str, rng_stride: int,
):
    a, dev = ctx.args, ctx.dev
    torch.manual_seed(a.seed)
    teacher = SetMatcher(set_model_dir, record_texts={}, device=str(dev), compile=False)
    student, tok, cfg = fr.new_reviewer(teacher, freeze_embeddings=True).to(dev), teacher.packer.tok, dict(teacher.cfg)
    del teacher
    _free_device_memory(dev)
    packer = s2m.TrainPacker(
        tok, ctx.card_texts, query_max_tokens=min(a.query_max_tokens, int(cfg.get("query_max_tokens") or a.query_max_tokens)),
        card_max_tokens=int(cfg["card_max_tokens"]) if cfg.get("card_max_tokens") is not None else 96,
        max_tokens=int(cfg["max_tokens"]) if cfg.get("max_tokens") is not None else 4992, card_id_dropout=a.card_id_dropout, seed=a.seed,
    )
    common = dict(model=student, packer=packer, weight_decay=0.01, batch_size=a.reviewer_batch_size,
                  dev=dev, log=lambda m: print(m, flush=True), batch_tokens=a.reviewer_batch_tokens, packed=None)
    s2a_sl = s2m.read_jsonl_auto(str(s2a_sl_path))
    s1_st = (s2m.train_model_epochs(epoch_builders=s2a_sl, epochs=a.reviewer_s1_epochs, lr=a.reviewer_s1_lr,
                                    rng=random.Random(a.seed), tag=f"{tag}_s1", pos_weight=1.0, **common)
             if (a.reviewer_s1_epochs > 0 and s2a_sl) else {})
    del s2a_sl
    build_s2 = lambda ep: fdata._build_s2b_shortlist_rows(
        train_focals, ctx.s2b_by_key, s2b_probs, s2b_metas, ctx.ror_by_id, router=router, cand_gen=ctx.cand_gen,
        rng=random.Random(a.seed + ep * rng_stride), seed=a.seed, sealed=ctx.sealed_unseen, epoch_idx=ep,
        train_positive_rors=train_pos, mentions_fn=ctx.mentions_fn, extra_aliases=ctx.extra_aliases,
    )
    s2_st = (s2m.train_model_epochs(epoch_builders=build_s2, epochs=s2_epochs, lr=a.reviewer_s2_lr,
                                    rng=random.Random(a.seed + 1), tag=f"{tag}_s2", pos_weight=a.pos_weight, **common)
             if s2_epochs > 0 else {})
    if any(not p.isfinite().all().item() for p in student.parameters() if p.requires_grad):
        raise ValueError(f"non-finite {tag} reviewer parameters")
    return student, packer, s1_st, s2_st


def _step3_calib_fold0(ctx: SimpleNamespace, p_f0: np.ndarray, metas: list[QueryRoutingMeta], *, input_fingerprint: str | None = None) -> dict:
    """Train leak-free Reviewer_fold0 on folds 1..4 and fit dual Platt calibration on fold 0."""
    a = ctx.args
    is_f0 = lambda e: ctx.fold_by_key.get((str(e["record_id"]), int(e["assertion_idx"])), 1) == 0
    train_f, cal_f = [e for e in ctx.cleaned_focals if not is_f0(e)], [e for e in ctx.cleaned_focals if is_f0(e)]
    if not train_f or not cal_f:
        raise ValueError(f"fold0 calibration requires both fold!=0 ({len(train_f)}) and fold==0 ({len(cal_f)}) focals")
    router = fr.FunderBenefitRouter(fr.FunderPolicy(threshold=0.5))
    student, packer, s1_st, s2_st = _train_reviewer_stages(
        ctx, a.fold0_set_model, ctx.work_dir / "stage2a_shortlists_fold0.jsonl.gz",
        train_f, p_f0, metas, router, ctx.train_pos_nf0, a.calib_s2_epochs, "calib_fold0", 97,
    )
    real_cal = [e for e in cal_f if e.get("split_origin") != "synthetic_minimal_pair"] or cal_f
    cal_rows = fdata._build_s2b_shortlist_rows(
        real_cal, ctx.s2b_by_key, p_f0, metas, ctx.ror_by_id, router=router, cand_gen=ctx.cand_gen, rng=random.Random(a.seed),
        seed=a.seed, sealed=ctx.sealed_unseen, extra_aliases=ctx.extra_aliases, augment=False, production_widths=True,
    )
    student.eval()
    oof_z = s2m.score_oof_rows(student, packer, [(r["s"], r["c"]) for r in cal_rows], ctx.dev,
                               batch_size=max(a.reviewer_batch_size, 32), batch_tokens=max(a.reviewer_batch_tokens, 65536))
    scored = [{"record_id": r["record_id"], "assertion_idx": r["assertion_idx"], "mode": r["mode"], "cands": r["c"],
               "gold_ror_ids": r["gold_ror_ids"], "logits": [float(v) for v in z]} for r, z in zip(cal_rows, oof_z, strict=True)]
    m_by_k: dict[tuple[str, int], set[str]] = defaultdict(set)
    for r in scored:
        m_by_k[(str(r["record_id"]), int(r["assertion_idx"]))].add(r["mode"])
    key_w = {(str(e["record_id"]), int(e["assertion_idx"])): float(e["sample_weight"]) for e in real_cal}
    k_nm = {k: len(ms) for k, ms in m_by_k.items()}
    _fit = lambda rs: dict(zip(("a", "b"), (round(float(v), 6) for v in s2m._fit_platt_lbfgs(*s2m._collect_platt_arrays(rs, key_w, k_nm)[:3]))))
    cal_all = _fit(scored)
    m1_rows, ctx_rows = [r for r in scored if r["mode"] == "funder_string"], [r for r in scored if r["mode"] != "funder_string"]
    payload = fdata._write_done({
        **cal_all, "calibration": cal_all, "threshold": 0.5, "n_cal_rows": len(scored), "n_mode1_rows": len(m1_rows),
        "calibration_by_mode": {"mode1": _fit(m1_rows) if m1_rows else cal_all, "contextual": _fit(ctx_rows) if ctx_rows else cal_all},
        "n_contextual_rows": len(ctx_rows), "stage1_stats": s1_st, "stage2_stats": s2_st,
    }, ctx.work_dir / "calib_fold0" / "platt_params.json", input_fingerprint)
    _write_json_atomic(payload, ctx.work_dir / "step3_calib_fold0.done")
    del student, packer
    _free_device_memory(ctx.dev)
    return payload


def _step4_reviewer(ctx: SimpleNamespace, p_fin: np.ndarray, metas: list[QueryRoutingMeta], *, input_fingerprint: str | None = None) -> dict:
    """Train final shortlist Reviewer on Stage 2A + 100% cleaned Stage 2B and save reviewer + router."""
    a, wd = ctx.args, ctx.work_dir
    cal = json.loads((wd / "calib_fold0" / "platt_params.json").read_text(encoding="utf-8"))
    router = fr.FunderBenefitRouter(fr.FunderPolicy(threshold=0.5), calibration=cal["calibration"], calibration_by_mode=cal["calibration_by_mode"])
    student, packer, s1_st, s2_st = _train_reviewer_stages(
        ctx, a.final_set_model, wd / "stage2a_shortlists_final.jsonl.gz",
        ctx.cleaned_focals, p_fin, metas, router, ctx.train_pos_all, a.reviewer_s2_epochs, "reviewer", 131,
    )
    s_sha, rev_p, rt_p = file_sha256(wd / "scorer.safetensors"), wd / "reviewer.safetensors", wd / "router.safetensors"
    fr.save_reviewer(student, rev_p, a.final_set_model, s_sha)
    r_sha = file_sha256(rev_p)
    router.save(rt_p, scorer_sha=s_sha, reviewer_sha=r_sha)
    del student, packer
    _free_device_memory(ctx.dev)
    return fdata._write_done({"stage1_stats": s1_st, "stage2_stats": s2_st, "scorer_sha256": s_sha,
        "reviewer_sha256": r_sha, "router_sha256": file_sha256(rt_p)}, wd / "step4_reviewer.done", input_fingerprint)


def _ensure_bundle_caches(args: argparse.Namespace, rdir: Path, dev: torch.device) -> dict[str, bool]:
    caches, kw = {}, dict(device=str(dev), allow_new_records=False)
    if args.build_fast_cache:
        caches["fast_cache"] = bool(ensure_fast_cache(args.out_bundle_dir, rdir, args.build_fast_cache, quantize_index=False, **kw))
    if args.build_quantized_cache:
        q_fn = getattr(fast_bundle, "quantize_fast_cache", None)
        if q_fn is not None and args.build_fast_cache and Path(args.build_fast_cache).is_file():
            caches["quantized_cache"] = (res := q_fn(args.build_fast_cache, args.build_quantized_cache)) is None or bool(res)
        else:
            caches["quantized_cache"] = bool(ensure_fast_cache(args.out_bundle_dir, rdir, args.build_quantized_cache, quantize_index=True, **kw))
    return caches


def _step5_bundle(args: argparse.Namespace, work_dir: Path, dev: torch.device, *, input_fingerprint: str | None = None) -> dict:
    rdir = Path(args.root_dir) / "data" / "ror_records"
    cal = json.loads((work_dir / "calib_fold0" / "platt_params.json").read_text(encoding="utf-8"))
    fast_bundle.package_fast_bundle(
        args.out_bundle_dir, retriever_dir=args.retriever_dir, set_model_dir=args.final_set_model,
        scorer_path=work_dir / "scorer.safetensors", reviewer_path=work_dir / "reviewer.safetensors",
        router_path=work_dir / "router.safetensors", records_path=rdir / "records.jsonl.gz",
        extra_manifest={"calibration_fold0": {"calibration": cal["calibration"], "calibration_by_mode": cal["calibration_by_mode"]}},
    )
    manifest = fast_bundle.verify_fast_bundle(args.out_bundle_dir, rdir / "records.jsonl.gz", allow_new_records=False)
    summary = fdata._write_done({"bundle_dir": str(Path(args.out_bundle_dir).resolve()), "schema": manifest["schema"],
                                 "records_sha256": manifest["records_sha256"], "calibration_fold0": cal,
                                 "caches_built": _ensure_bundle_caches(args, rdir, dev)}, work_dir / "fit_summary.json", input_fingerprint)
    _write_json_atomic(summary, work_dir / "step5_bundle.done")
    return summary


def _step_fingerprint(step: int, args: argparse.Namespace, wd: Path) -> str:
    def _f(p: str | Path | None, h: bool = False) -> Any:
        if not p or not (fp := Path(p)).is_file():
            return None
        return [fp.stat().st_size, file_sha256(fp)] if (h and fp.stat().st_size <= 4 << 20) else fp.stat().st_size

    def _d(p: str | Path | None) -> Any:
        if not p:
            return None
        b = Path(p)
        s = (b / "model") if (not (b / "config.json").is_file() and (b / "model" / "config.json").is_file()) else b
        fns = ("config.json", "retriever_config.json", "set_model_config.json", "model.safetensors", "head.safetensors")
        return [_f(s / n, n != "model.safetensors") for n in fns]

    rdir, hp = Path(args.root_dir) / "data" / "ror_records", [getattr(args, k) for k in _STEP_HP.get(step, ())]
    if step == 1:
        data: Any = [1, _f(rdir / "records.jsonl.gz"), _d(args.retriever_dir), _d(args.stage2a_teacher_model),
                     _f(fdata._resolve_stage2a_path(args.root_dir, args.stage2a_rows)), hp]
    elif step == 2:
        platt = args.stage2_platt_json if (args.stage2_platt_json and os.path.isfile(args.stage2_platt_json)) else None
        platt = platt or (Path(args.final_set_model) / "set_model_config.json")
        cb = Path(args.train_candidates_parquet)
        data = [2, _f(wd / "step1_stage2a_distill.done", True), _f(wd / "stage2a_prepared.parquet"),
                [_f(p) for p in (cb, cb.parent / "extra_works_candidates.parquet", cb.parent / "extra_candidates.parquet")],
                _f(args.cleaned_manifest, True), _f(platt, True),
                [[q.name, q.stat().st_size] for q in sorted(Path(args.oof_dir).glob("oof_fold_*.parquet"))],
                sorted([[Path(x).name, _f(x)] for x in fdata._extra_works_paths(args)]), hp]
    elif step in (3, 4):
        data = [step, _f(wd / "step2_scorer.done", True), (_f(wd / "step3_calib_fold0.done", True) if step == 4 else None),
                _d(args.fold0_set_model if step == 3 else args.final_set_model), hp]
    else:
        data = [5, _f(wd / "step3_calib_fold0.done", True), _f(wd / "step4_reviewer.done", True),
                _f(rdir / "records.jsonl.gz"), _d(args.retriever_dir), _d(args.final_set_model)]
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Memory-safe 1x H200 training pipeline for funder-fast-v1 bundles.")
    p.add_argument("--root-dir", default=default_root_dir())
    p.add_argument("--extra-works-jsonl", nargs="*", default=None)
    p.add_argument("--device", default="auto")
    for flag in ("--overwrite", "--allow-final-as-stage2a-teacher", "--save-raw-index-cache"):
        p.add_argument(flag, action="store_true")
    for flag in ("--stage2a-rows", "--stage2a-teacher-model", "--stage2-platt-json", "--build-fast-cache", "--build-quantized-cache"):
        p.add_argument(flag, default=None)
    for flag in ("--retriever-dir", "--fold0-set-model", "--final-set-model", "--train-candidates-parquet",
                 "--oof-dir", "--cleaned-manifest", "--work-dir", "--out-bundle-dir"):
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
        ("--pos-weight", float, 2.0), ("--stage2a-teacher-pos-weight", float, 2.0),
        ("--card-id-dropout", float, 0.75), ("--stage2a-limit", int, 0), ("--workers", int, 8), ("--seed", int, 1363),
    ):
        p.add_argument(flag, type=tp, default=default)
    return p


def main(argv: list[str] | None = None) -> dict:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = build_parser().parse_args(argv)
    t0, wd, ow = time.time(), Path(args.work_dir), bool(args.overwrite)
    wd.mkdir(parents=True, exist_ok=True)
    fp = lambda st: _step_fingerprint(st, args, wd)

    def _done_ok(st: int, done_fn: str, *req: str) -> bool:
        if ow or not all((wd / fn).is_file() for fn in (done_fn, *req)):
            return False
        try:
            return json.loads((wd / done_fn).read_text(encoding="utf-8")).get("input_fingerprint") == fp(st)
        except Exception:
            return False

    def _finish_s5(dev: torch.device) -> dict:
        s = {**_step5_bundle(args, wd, dev, input_fingerprint=fp(5)), "elapsed_seconds": round(time.time() - t0, 2)}
        _write_json_atomic(s, wd / "fit_summary.json")
        print(f"[fast_fit] complete in {s['elapsed_seconds']}s -> {s['bundle_dir']}", flush=True)
        return s

    n1 = not _done_ok(1, "step1_stage2a_distill.done", "stage2a_prepared.parquet")
    n2 = n1 or not _done_ok(2, "step2_scorer.done", "scorer.safetensors", "scorer_fold0.safetensors", "s2b_shortlist_inputs.npz",
                            "s2b_keys.json", "stage2a_shortlists_fold0.jsonl.gz", "stage2a_shortlists_final.jsonl.gz")
    n3 = n2 or not _done_ok(3, "step3_calib_fold0.done", "calib_fold0/platt_params.json")
    n4 = n3 or not _done_ok(4, "step4_reviewer.done", "reviewer.safetensors", "router.safetensors")
    n5 = n4 or not ((Path(args.out_bundle_dir) / "manifest.json").is_file() and _done_ok(5, "step5_bundle.done", "fit_summary.json"))
    if not any((n1, n2, n3, n4)):
        dev, rdir = _resolve_device(args.device), Path(args.root_dir) / "data" / "ror_records"
        if n5:
            return _finish_s5(dev)
        fast_bundle.verify_fast_bundle(args.out_bundle_dir, rdir / "records.jsonl.gz", allow_new_records=False)
        _ensure_bundle_caches(args, rdir, dev)
        return json.loads((wd / "fit_summary.json").read_text(encoding="utf-8"))
    blocked = load_all_blocked_fundref_ids(args.root_dir)
    cand_gen = ModeIsolatedCandidateGenerator(root_dir=args.root_dir, blocked_fundrefs=blocked)
    cand_gen.gen.blocked_fundrefs = blocked
    sealed = tch.load_sealed_unseen_rors(args.root_dir)
    ctx = SimpleNamespace(
        args=args, work_dir=wd, dev=None, blocked_fundrefs=blocked, cand_gen=cand_gen, records=cand_gen.gen.records,
        ror_by_id=cand_gen.ror_by_id, card_texts={r["ror_id"]: format_compact_ror_card(r) for r in cand_gen.gen.records},
        sealed_unseen=sealed, sealed_and_neighbors=tch.compute_sealed_and_neighbors(sealed, cand_gen.ror_by_id) if sealed else set(),
        mentions_fn=s2m.build_mention_tester(cand_gen.ror_by_id), extra_aliases=s2m._load_optional_extra_aliases(args.root_dir, cand_gen.ror_by_id),
    )
    index = None
    if n1:
        index, s1_info = _step1_stage2a_distill(ctx, input_fingerprint=fp(1))
        print(f"[step1] prepared {s1_info['kept_rows']:,} Stage 2A rows", flush=True)
    ctx.dev = ctx.dev or _resolve_device(args.device)
    if n2:
        index = index or _open_raw_index(ctx)
        print(f"[step2] scorer complete: {json.dumps(_step2_scorer(ctx, index, input_fingerprint=fp(2)))}", flush=True)
    if index is not None:
        del index
        _free_device_memory(ctx.dev)
    if n3 or n4:
        if not hasattr(ctx, "s2b_rows"):
            fdata._load_stage2b_data(ctx)
        p_f0, p_fin, metas = fdata._load_s2b_cache(wd, ctx.s2b_by_key)
        if n3:
            s3 = _step3_calib_fold0(ctx, p_f0, metas, input_fingerprint=fp(3))
            print(f"[step3] fold0 dual Platt: {json.dumps(s3['calibration_by_mode'])}", flush=True)
        if n4:
            s4 = _step4_reviewer(ctx, p_fin, metas, input_fingerprint=fp(4))
            print(f"[step4] reviewer saved: sha={s4['reviewer_sha256'][:12]}", flush=True)
    return _finish_s5(ctx.dev)


if __name__ == "__main__":
    main()
