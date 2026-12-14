"""Stage 2A distillation, Stage 2B target loading, shortlist assembly, and cache I/O for fast_fit."""
from __future__ import annotations

from collections import Counter
import contextlib, gc, gzip, json, math, multiprocessing as mp, os, random, sys, threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np, pyarrow as pa, pyarrow.parquet as pq, torch

from funder_set_point import stage2_set_model as s2m, teacher as tch
from funder_set_point.annotate import is_ror_grounded_in_target
from funder_set_point.data_loader import ModeIsolatedCandidateGenerator
from funder_set_point.fast_bundle import FunderInteractionIndex, _write_json_atomic
from funder_set_point.fast_features import QueryRoutingMeta, parse_serialized_query, reconstruct_sanitized_record
from funder_set_point.fast_router import FunderBenefitRouter, FunderPolicy
from funder_set_point.hub_set_model import SetMatcher, calibrate_prob, is_bare_mode1_query, resolve_query_calibration
from funder_set_point.serialize import MODES

_FORK_CAND_GEN: ModeIsolatedCandidateGenerator | None = None
_CHUNK_SIZE = 8192


def _can_use_fork() -> bool:
    if not sys.platform.startswith("linux") or "fork" not in mp.get_all_start_methods() or threading.active_count() != 1:
        return False
    return not (torch.cuda.is_available() and torch.cuda.is_initialized())


def _lex_worker_fn(task: tuple[str, str, int]) -> list[str]:
    q_text, mode, cap = task
    assert _FORK_CAND_GEN is not None
    san = reconstruct_sanitized_record(parse_serialized_query(q_text, mode=mode))
    return _FORK_CAND_GEN.generate_lexical_and_heuristic_candidates(*san, mode, cap=cap, sanitized=san)


def _compute_lexical_pools_pre_cuda(
    cand_gen: ModeIsolatedCandidateGenerator, unique_pairs: list[tuple[str, str]], cap: int, workers: int,
) -> dict[tuple[str, str], list[str]]:
    """Run lexical backfill on forked CPU workers before CUDA init to avoid fork deadlocks."""
    global _FORK_CAND_GEN
    if not unique_pairs:
        return {}
    if workers > 1 and len(unique_pairs) >= 64 and _can_use_fork():
        _FORK_CAND_GEN = cand_gen
        gc.collect()
        gc.freeze()
        try:
            with mp.get_context("fork").Pool(processes=workers) as pool:
                res = pool.map(_lex_worker_fn, [(s, m, cap) for s, m in unique_pairs], chunksize=64)
                return dict(zip(unique_pairs, res, strict=True))
        finally:
            _FORK_CAND_GEN = None
            with contextlib.suppress(Exception):
                gc.unfreeze()
    return {
        (s, m): cand_gen.generate_lexical_and_heuristic_candidates(
            *(san := reconstruct_sanitized_record(parse_serialized_query(s, mode=m))), m, cap=cap, sanitized=san,
        )
        for s, m in unique_pairs
    }


def _resolve_stage2a_path(root_dir: str, stage2a_rows: str | None) -> Path:
    if stage2a_rows:
        return Path(stage2a_rows)
    base = Path(root_dir) / "data" / "stage2a_pretrain"
    return next((p for n in ("train.jsonl.gz", "v2_stage2a_pretrain.jsonl.gz") if (p := base / n).is_file()), base / "train.jsonl.gz")


def _write_done(payload: dict[str, Any], path: Path, fp: str | None) -> dict[str, Any]:
    if fp is not None:
        payload["input_fingerprint"] = fp
    _write_json_atomic(payload, path)
    return payload


def _pack_target(rows: list[dict], key: str, cap: int, batch_index: torch.Tensor, dev: torch.device) -> torch.Tensor:
    arr = np.full((len(rows), cap), -1.0, dtype=np.float32)
    for i, r in enumerate(rows):
        arr[i, : len(r[key][:cap])] = r[key][:cap]
    return torch.from_numpy(arr).to(dev).masked_fill(batch_index < 0, -1.0)


def _extra_works_paths(args) -> list[str]:
    if args.extra_works_jsonl:
        return list(args.extra_works_jsonl)
    base = Path(args.root_dir) / "data" / "extra_works"
    return [str(p) for fn in ("real_mined_works.jsonl.gz", "minimal_pair_works.jsonl.gz") if (p := base / fn).is_file()]


def _load_platt_cfg(platt_json: str | None, final_dir: str) -> dict[str, Any]:
    path = Path(platt_json) if (platt_json and os.path.isfile(platt_json)) else (Path(final_dir) / "set_model_config.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    cal = raw["calibration"] if isinstance(raw.get("calibration"), dict) else raw
    out: dict[str, Any] = {"calibration": {"a": float(cal.get("a", 1.0)), "b": float(cal.get("b", 0.0))}}
    if isinstance(raw.get("calibration_by_mode"), dict):
        out["calibration_by_mode"] = raw["calibration_by_mode"]
    return out


def _score_stage2a_teacher_chunk(
    teacher: SetMatcher, items: list[tuple[str, list[str]]], *, pos_weight: float, batch_size: int, batch_tokens: int,
) -> list[list[tuple[str, float]]]:
    """Score StartLux items, undoing contextual pos_weight logit inflation when teacher is uncalibrated."""
    if not items:
        return []
    cal = teacher.cfg.get("calibration")
    if cal not in (None, {"a": 1.0, "b": 0.0}) or teacher.cfg.get("calibration_by_mode") is not None:
        return teacher.probabilities(items, batch_size=batch_size, batch_tokens=batch_tokens)
    z_flat, _, offsets = teacher._raw_flat_scores(items, batch_size=batch_size, batch_tokens=batch_tokens)
    shift, offs = (math.log(float(pos_weight)) if float(pos_weight) > 1.0 else 0.0), offsets.tolist()
    scored: list[list[tuple[str, float]]] = []
    for i, (q_text, cands) in enumerate(items):
        zs = z_flat[offs[i] : offs[i + 1]]
        if shift > 0.0 and not is_bare_mode1_query(q_text):
            zs = zs - shift
        ps = np.round(1.0 / (1.0 + np.exp(-np.clip(zs, -80.0, 80.0))), 6).tolist()
        scored.append(list(zip(cands, ps, strict=True)))
    return scored


def _compute_stage2b_mask(
    q_text: str, cands: list[str], gold_set: set[str], origin: str, ror_by_id: dict[str, dict],
    train_pos: set[str] | None, mentions_fn, extra_aliases: dict, sealed: set[str] | frozenset[str],
) -> list[int]:
    """Compute per-candidate Stage 2B loss mask with mandatory sealed_unseen masking."""
    if not gold_set:
        return [0 if x in sealed else 1 for x in cands]
    t_txt, g0 = s2m.extract_target_text(q_text), (next(iter(gold_set)) if len(gold_set) == 1 else None)
    return [
        0 if (x in sealed or (x not in gold_set and (
            (origin == "matched_supplement" and g0 is not None and s2m._is_ror_neighbor_2hop(g0, x, ror_by_id)
             and is_ror_grounded_in_target({"funder_name": t_txt}, ror_by_id[x], extra_aliases=extra_aliases.get(x, ())))
            or (mentions_fn is not None and train_pos is not None and x not in train_pos and mentions_fn(t_txt, x, gold_set))
        ))) else 1
        for x in cands
    ]


def _build_s2a_shortlist_rows(
    s2a_rows: list[dict], probs: np.ndarray, risks: np.ndarray, metas: list[QueryRoutingMeta],
    *, router: FunderBenefitRouter, cand_gen: ModeIsolatedCandidateGenerator,
    rng: random.Random, seed: int, keep_rate: float = 0.35,
) -> list[dict]:
    """Assemble Reviewer Stage 1 shortlist rows from Stage 2A pools without force-inserting golds."""
    out: list[dict] = []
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
            item: dict[str, Any] = {"s": row["s"], "c": short_c, "y": [max(0.0, v) for v in vals],
                                    "w": float(row.get("w", 1.0)), "mode": row["mode"]}
            if not all(m_vec):
                item["m"] = m_vec
            out.append(item)
    return out


def _build_s2b_shortlist_rows(
    focals: list[dict], s2b_by_key: dict[tuple[str, int, str], dict],
    s2b_probs: np.ndarray, s2b_metas: list[QueryRoutingMeta], ror_by_id: dict[str, dict],
    *, router: FunderBenefitRouter, cand_gen: ModeIsolatedCandidateGenerator,
    rng: random.Random, seed: int, sealed: set[str] | frozenset[str],
    epoch_idx: int = 0, train_positive_rors: set[str] | None = None,
    mentions_fn=None, extra_aliases: dict | None = None, augment: bool = True, production_widths: bool = False,
) -> list[dict]:
    """Assemble Reviewer Stage 2 shortlist rows with sealed masking and width-preserving augmentations."""
    extra_map, entries = extra_aliases or {}, []
    for e in focals:
        rid, aidx = str(e["record_id"]), int(e["assertion_idx"])
        if sup := [m for m in (e.get("supported_modes") or MODES) if (rid, aidx, m) in s2b_by_key]:
            chosen = sup if production_widths else s2m.select_epoch_modes(sup, epoch_idx)
            entries.extend((e, s2b_by_key[(rid, aidx, m)], m, float(e["sample_weight"]) / len(chosen)) for m in chosen)
    if not entries:
        return []
    if production_widths:
        idxs = [r["row_idx"] for _, r, _, _ in entries]
        sub_v = np.arange(s2b_probs.shape[1]) < np.array([len(r["cands_48"]) for _, r, _, _ in entries])[:, None]
        widths = router.choose_widths(s2b_probs[idxs], sub_v, [s2b_metas[k] for k in idxs]).tolist()
    else:
        widths = [8 if s2b_metas[r["row_idx"]].force_wide else rng.choices([4, 6, 8], weights=[4, 3, 3])[0] for _, r, _, _ in entries]

    shuf_seed, out = (seed if production_widths else (seed + epoch_idx * 1009)), []
    for (entry, row, mode, pw), width in zip(entries, widths, strict=True):
        r_idx = row["row_idx"]
        short_c = router.assemble_shortlist(row["cands_48"], s2b_probs[r_idx], int(width), s2b_metas[r_idx],
                                            row["query_text"], gen=cand_gen.gen, seed=shuf_seed)
        if not short_c:
            continue
        gold_set, origin = set(row["gold_ror_ids"]), entry.get("split_origin") or row.get("split_origin") or ""
        m_vec = _compute_stage2b_mask(row["query_text"], short_c, gold_set, origin, ror_by_id,
                                      train_positive_rors, mentions_fn, extra_map, sealed=sealed)
        if not any(m_vec):
            continue
        tr_row: dict[str, Any] = {
            "record_id": entry["record_id"], "assertion_idx": int(entry["assertion_idx"]), "mode": mode, "split_origin": origin,
            "s": row["query_text"], "c": short_c, "y": [1.0 if x in gold_set else 0.0 for x in short_c],
            "w": float(pw), "gold_ror_ids": list(row["gold_ror_ids"]),
        }
        if not all(m_vec):
            tr_row["m"] = m_vec
        if augment and not production_widths:
            tr_row = s2m.apply_training_augmentations(tr_row, short_c, ror_by_id, seed=seed, epoch_idx=epoch_idx, preserve_width=True)
        out.append(tr_row)
    return out


def _step1_stage2a_distill(
    ctx: SimpleNamespace, *, open_raw_index_fn: Callable[[SimpleNamespace], FunderInteractionIndex],
    resolve_device_fn: Callable[[str], torch.device], free_device_memory_fn: Callable[[torch.device], None],
    compute_lex_fn: Callable[..., dict[tuple[str, str], list[str]]] | None = None, input_fingerprint: str | None = None,
) -> tuple[FunderInteractionIndex, dict]:
    """Prepare natural 48-pools for Stage 2A and re-score StartLux rows using stage2a_teacher_model."""
    a, ror_by_id, sealed = ctx.args, ctx.ror_by_id, ctx.sealed_unseen
    kept_raw, counts = [], Counter()
    for raw in s2m.read_jsonl_auto(str(_resolve_stage2a_path(a.root_dir, a.stage2a_rows)), limit=a.stage2a_limit):
        norm = s2m.normalize_stage2a_row(raw, ror_by_id=ror_by_id)
        if norm is None or norm["w"] <= 0.0:
            counts["skipped_invalid"] += 1
            continue
        pos_ids = {r for r, yv in zip(norm["c"], norm["y"], strict=True) if yv >= 0.5}
        if norm["source"] != "startlux_unlabeled" and (pos_ids & ctx.sealed_and_neighbors):
            counts["dropped_sealed_neighbor_synth"] += 1
            continue
        norm["mode"] = parse_serialized_query(norm["s"], mode=raw.get("mode")).mode
        kept_raw.append(norm)

    if any(r["source"] == "startlux_unlabeled" for r in kept_raw):
        t_path = a.stage2a_teacher_model
        same = bool(t_path) and os.path.realpath(t_path) == os.path.realpath(a.final_set_model)
        if not t_path or (same and not getattr(a, "allow_final_as_stage2a_teacher", False)):
            raise ValueError("--stage2a-teacher-model is required when startlux_unlabeled rows are present to prevent fold-0 leakage")

    unique_pairs = list(dict.fromkeys((r["s"], r["mode"]) for r in kept_raw))
    lex_by_pair = (compute_lex_fn or _compute_lexical_pools_pre_cuda)(ctx.cand_gen, unique_pairs, a.cap, a.workers)
    ctx.dev = resolve_device_fn(a.device)
    index = open_raw_index_fn(ctx)
    dense_by_pair, cands_by_pair = {}, {}
    for s_i in range(0, len(unique_pairs), _CHUNK_SIZE):
        part_pairs = unique_pairs[s_i : s_i + _CHUNK_SIZE]
        q_enc, dense_lists = index.encode_queries_and_dense_top_k([p[0] for p in part_pairs], k=a.dense_k)
        del q_enc
        for (q_text, mode), d32 in zip(part_pairs, dense_lists, strict=True):
            san = reconstruct_sanitized_record(parse_serialized_query(q_text, mode=mode))
            merged, _ = ctx.cand_gen.merge_and_shuffle_candidates(
                *san, mode, dense_ror_ids=d32, dense_k=a.dense_k, cap=a.cap, seed=20261204,
                shuffle=True, query_text=q_text, sanitized=san, lex_ror_ids=lex_by_pair[(q_text, mode)],
            )
            dense_by_pair[(q_text, mode)], cands_by_pair[(q_text, mode)] = d32, merged
    del lex_by_pair

    _om = lambda r: ({c for c, mv in zip(r["c"], r["m"], strict=True) if mv == 0} if r.get("m") is not None else set())
    _mk = lambda r, k, cs, ts: {"s": r["s"], "mode": r["mode"], "src": r["source"], "w": float(r["w"]),
                                "dense_top32": dense_by_pair[k], "cands_48": cs, "targets": ts}
    staged: list[tuple[dict, str]] = []
    if startlux := [r for r in kept_raw if r["source"] == "startlux_unlabeled" and cands_by_pair.get((r["s"], r["mode"]))]:
        teacher = SetMatcher(a.stage2a_teacher_model, record_texts=ctx.card_texts, device=str(ctx.dev), compile=False)
        comp_of = {r: str(int(ctx.cand_gen.gen.lineage_comp_id[i])) for r, i in ctx.cand_gen.gen.idx_by_id.items()}
        eff_hom = tch.load_ambiguous_homonym_norms(a.root_dir) - tch.load_verified_mode1_positive_norms(a.root_dir)
        t_pw = float(getattr(a, "stage2a_teacher_pos_weight", 2.0))
        for s_i in range(0, len(startlux), 4096):
            chunk = startlux[s_i : s_i + 4096]
            scored = _score_stage2a_teacher_chunk(
                teacher, [(r["s"], cands_by_pair[(r["s"], r["mode"])]) for r in chunk], pos_weight=t_pw,
                batch_size=max(a.reviewer_batch_size, 32), batch_tokens=max(a.reviewer_batch_tokens, 65536),
            )
            for row, pairs in zip(chunk, scored, strict=True):
                p_cal = dict(pairs)
                if sealed and any(r in sealed and pv >= 0.5 for r, pv in p_cal.items()):
                    counts["dropped_sealed_startlux"] += 1
                    continue
                if tch.is_rule2_or_rule4_teacher_hazard(row["s"], p_cal, ror_by_id):
                    counts["dropped_teacher_rule2_rule4"] += 1
                    continue
                key = (row["s"], row["mode"])
                cands, om = cands_by_pair[key], _om(row)
                is_hom = tch.is_bare_mode1_homonym_collision(row["mode"], row["s"], p_cal, comp_of, eff_hom)[0]
                counts["startlux_homonym_zeroed"] += int(is_hom)
                tgts = [-1.0 if (c in om or c in sealed) else (0.0 if is_hom else float(p_cal.get(c, 0.0))) for c in cands]
                staged.append((_mk(row, key, cands, tgts), "kept_startlux"))
        del teacher
        free_device_memory_fn(ctx.dev)

    for row in kept_raw:
        key = (row["s"], row["mode"])
        if row["source"] == "startlux_unlabeled" or not (cands := cands_by_pair.get(key)):
            continue
        orig_pos = {r for r, yv in zip(row["c"], row["y"], strict=True) if yv >= 0.5}
        if orig_pos and not (orig_pos & set(cands)):
            counts["dropped_missed_gold_synth"] += 1
            continue
        om = _om(row)
        tgts = [1.0 if c in orig_pos else (-1.0 if (c in om or c in sealed) else 0.0) for c in cands]
        staged.append((_mk(row, key, cands, tgts), "kept_synth_mined"))

    s2a_pos = {c for it, _ in staged for c, tv in zip(it["cands_48"], it["targets"], strict=True) if tv >= 0.5}
    prepared: list[dict] = []
    for item, tag in staged:
        tgts = item["targets"]
        if ctx.mentions_fn is not None and (gold := {c for c, tv in zip(item["cands_48"], tgts, strict=True) if tv >= 0.5}):
            t_txt = s2m.extract_target_text(item["s"])
            tgts = [-1.0 if (0.0 <= tv < 0.5 and c not in s2a_pos and ctx.mentions_fn(t_txt, c, gold)) else tv
                    for c, tv in zip(item["cands_48"], tgts, strict=True)]
            item["targets"] = tgts
        if any(tv >= 0.0 for tv in tgts):
            prepared.append(item)
            counts[tag] += 1
    if not prepared:
        raise ValueError("no Stage 2A rows available after filtering")
    schema = pa.schema([("s", pa.string()), ("mode", pa.string()), ("src", pa.string()), ("w", pa.float64()),
                        ("dense_top32", pa.list_(pa.string())), ("cands_48", pa.list_(pa.string())), ("targets", pa.list_(pa.float32()))])
    s2m._atomic_write_parquet(str(ctx.work_dir / "stage2a_prepared.parquet"), pa.Table.from_pylist(prepared, schema=schema))
    stats = _write_done({"kept_rows": len(prepared), "counts": dict(sorted(counts.items()))},
                        ctx.work_dir / "step1_stage2a_distill.done", input_fingerprint)
    return index, stats


def _load_stage2b_data(ctx: SimpleNamespace) -> None:
    """Load Stage 2B works, focals, candidates, and OOF logits with leak-free fold-0 targets."""
    a, ror_by_id, sealed = ctx.args, ctx.ror_by_id, ctx.sealed_unseen
    sdir = Path(a.root_dir) / "data" / "splits"
    works = s2m.read_jsonl_auto(str(sdir / "train_works.jsonl.gz")) if (sdir / "train_works.jsonl.gz").is_file() else []
    focals = s2m.read_jsonl_auto(str(sdir / "train_focal_assertions.jsonl.gz")) if (sdir / "train_focal_assertions.jsonl.gz").is_file() else []
    cols = ("record_id", "assertion_idx", "mode", "query_text", "dense_top32",
            "merged_cands_48", "cands", "gold_ror_ids", "sample_weight", "split_origin")
    cand_by_key: dict[tuple[str, int, str], dict] = {}
    cb = Path(a.train_candidates_parquet)
    for cp in (cb, cb.parent / "extra_works_candidates.parquet", cb.parent / "extra_candidates.parquet"):
        if cp.is_file():
            for r in s2m.read_candidates_auto(str(cp), columns=cols):
                cand_by_key.setdefault((str(r["record_id"]), int(r["assertion_idx"]), str(r["mode"])), r)
    works, focals, has_extra = s2m._load_extra_works_and_focals(
        a.root_dir, _extra_works_paths(a), works, focals, cand_by_key=cand_by_key,
        blocked_fundrefs=ctx.blocked_fundrefs, include_candidates=True,
    )
    if not (oof_paths := sorted(Path(a.oof_dir).glob("oof_fold_*.parquet"))):
        raise FileNotFoundError(f"no oof_fold_*.parquet files in {a.oof_dir}")
    oof_by_key, fold_by_key = {}, {}
    for op in oof_paths:
        f_hint = int(op.stem.rsplit("_", 1)[-1])
        for row in pq.read_table(str(op)).to_pylist():
            rid, aidx, mode = str(row["record_id"]), int(row["assertion_idx"]), str(row["mode"])
            oof_by_key[(rid, aidx, mode)], fold_by_key[(rid, aidx)] = row, int(row.get("fold", f_hint))

    cleaned_focals, quarantined, _ = s2m._apply_cleaned_manifest_to_focals(focals, a.cleaned_manifest, has_extra=has_extra)
    if works and any((str(e["record_id"]), int(e["assertion_idx"])) not in fold_by_key for e in cleaned_focals):
        r2f = s2m.assign_folds_for_works(works, focal_entries=cleaned_focals)
        for e in cleaned_focals:
            fold_by_key.setdefault((str(e["record_id"]), int(e["assertion_idx"])), int(r2f.get(e["record_id"], 1)))

    train_pos_all = {g for e in cleaned_focals for g in (*(e.get("named_ror_ids") or ()), *(e.get("ror_ids_target_only") or ()))}
    train_pos_nf0 = {
        g for e in cleaned_focals if fold_by_key.get((str(e["record_id"]), int(e["assertion_idx"])), 1) != 0
        for g in (*(e.get("named_ror_ids") or ()), *(e.get("ror_ids_target_only") or ()))
    }
    platt_cfg = _load_platt_cfg(a.stage2_platt_json, a.final_set_model)
    s2b_rows, s2b_by_key = [], {}
    for e in cleaned_focals:
        rid, aidx = str(e["record_id"]), int(e["assertion_idx"])
        sup = [m for m in (e.get("supported_modes") or MODES) if (rid, aidx, m) in cand_by_key and (rid, aidx, m) in oof_by_key]
        if (rid, aidx) in quarantined or not sup:
            continue
        fold_val = fold_by_key.get((rid, aidx), 1)
        w_mode, origin = float(e["sample_weight"]) / len(sup), str(e.get("split_origin") or "")
        for m in sup:
            crow, orow = cand_by_key[(rid, aidx, m)], oof_by_key[(rid, aidx, m)]
            q_text = str(crow["query_text"])
            if not (cands := [x for x in s2m.extract_cands_from_row(crow) if x in ror_by_id][: a.cap]):
                continue
            use_t = m == "funder_string" and e.get("ror_ids_target_only") is not None
            raw_g = e.get("ror_ids_target_only") if use_t else e.get("named_ror_ids")
            fb_g = orow.get("gold_ror_ids") or crow.get("gold_ror_ids") or []
            gold = [g for g in (raw_g if raw_g is not None else fb_g) if g in ror_by_id]
            gold_set, g_vec = set(gold), [1.0 if c in set(gold) else 0.0 for c in cands]
            m_f0 = _compute_stage2b_mask(q_text, cands, gold_set, origin, ror_by_id,
                                         train_pos_nf0, ctx.mentions_fn, ctx.extra_aliases, sealed=sealed)
            t_f0 = [-1.0 if mv == 0 else gv for mv, gv in zip(m_f0, g_vec, strict=True)]
            a_m, b_m = resolve_query_calibration(platt_cfg, q_text, mode=m)
            oof_p = {c: float(calibrate_prob(round(float(zv), 4), a_m, b_m))
                     for c, zv in zip(orow.get("cands") or (), orow.get("logits") or (), strict=True)}
            m_fin = _compute_stage2b_mask(q_text, cands, gold_set, origin, ror_by_id,
                                          train_pos_all, ctx.mentions_fn, ctx.extra_aliases, sealed=sealed)
            t_fin = [-1.0 if mv == 0 else (0.75 * gv + 0.25 * oof_p[c] if c in oof_p else gv)
                     for c, mv, gv in zip(cands, m_fin, g_vec, strict=True)]
            tch_fin = [-1.0 if mv == 0 else oof_p.get(c, gv) for c, mv, gv in zip(cands, m_fin, g_vec, strict=True)]
            rec = {
                "row_idx": len(s2b_rows), "record_id": rid, "assertion_idx": aidx, "mode": m, "fold": fold_val,
                "split_origin": origin, "sample_weight": float(e["sample_weight"]), "w": w_mode, "query_text": q_text,
                "dense_top32": list(crow.get("dense_top32") or ()), "cands_48": cands, "gold_ror_ids": gold,
                "targets_fold0": t_f0, "teacher_fold0": list(t_f0), "targets_final": t_fin, "teacher_final": tch_fin,
            }
            s2b_rows.append(rec)
            s2b_by_key[(rid, aidx, m)] = rec
    if not s2b_rows:
        raise ValueError("no joined Stage 2B rows available after manifest filtering")
    ctx.cleaned_focals, ctx.s2b_rows, ctx.s2b_by_key = cleaned_focals, s2b_rows, s2b_by_key
    ctx.fold_by_key, ctx.train_pos_all, ctx.train_pos_nf0 = fold_by_key, train_pos_all, train_pos_nf0


def _save_s2b_cache(work_dir: Path, s2b_rows: list[dict], p_f0: np.ndarray, p_fin: np.ndarray, metas: list[QueryRoutingMeta], cap: int) -> None:
    n = len(metas)
    grp, lin, lex = np.zeros((n, cap), dtype=np.int32), np.full((n, cap), -1, dtype=np.int32), np.zeros((n, cap), dtype=bool)
    for i, m in enumerate(metas):
        k = min(cap, len(m.cand_group_ids))
        grp[i, :k], lin[i, :k], lex[i, :k] = m.cand_group_ids[:k], m.cand_lineage_ids[:k], m.cand_lex_hit[:k]
    flags = np.array([[m.force_wide, m.is_bare_mode1, m.is_compound] for m in metas], dtype=bool)
    tmp = work_dir / f".s2b_shortlist_inputs.{os.getpid()}.tmp.npz"
    np.savez(tmp, probs_fold0=p_f0.astype(np.float32), probs_final=p_fin.astype(np.float32),
             flags=flags, cand_group_ids=grp, cand_lineage_ids=lin, cand_lex_hit=lex)
    os.replace(tmp, work_dir / "s2b_shortlist_inputs.npz")
    _write_json_atomic({"keys": [[r["record_id"], r["assertion_idx"], r["mode"]] for r in s2b_rows]}, work_dir / "s2b_keys.json")


def _load_s2b_cache(work_dir: Path, s2b_by_key: dict[tuple[str, int, str], dict]) -> tuple[np.ndarray, np.ndarray, list[QueryRoutingMeta]]:
    keys = json.loads((work_dir / "s2b_keys.json").read_text(encoding="utf-8"))["keys"]
    matched = 0
    for i, (rid, aidx, mode) in enumerate(keys):
        if (k := (str(rid), int(aidx), str(mode))) in s2b_by_key:
            s2b_by_key[k]["row_idx"] = i
            matched += 1
    if matched != len(s2b_by_key):
        missing = sorted(set(s2b_by_key) - {(str(r), int(a), str(m)) for r, a, m in keys})
        raise ValueError(f"s2b_keys.json missing {len(missing)} Stage 2B keys (e.g. {missing[:3]})")
    with np.load(work_dir / "s2b_shortlist_inputs.npz") as d:
        p0, pf = np.array(d["probs_fold0"], copy=True), np.array(d["probs_final"], copy=True)
        fl, grp, lin, lex = d["flags"], d["cand_group_ids"], d["cand_lineage_ids"], d["cand_lex_hit"]
        metas = [
            QueryRoutingMeta(bool(fl[i, 0]), bool(fl[i, 1]), bool(fl[i, 2]), tuple(int(x) for x in grp[i].tolist()),
                             tuple(int(x) for x in lin[i].tolist()), tuple(bool(x) for x in lex[i].tolist()))
            for i in range(len(keys))
        ]
    return p0, pf, metas


def _stream_stage2a_shortlists(
    wd: Path, index: FunderInteractionIndex, cand_gen: ModeIsolatedCandidateGenerator,
    sc_f0, sc_fin, *, cap: int, seed: int, keep_rate: float,
) -> tuple[int, int]:
    router, rng_f0, rng_fin = FunderBenefitRouter(FunderPolicy(threshold=0.5)), random.Random(seed), random.Random(seed)
    p_f0, p_fin = wd / "stage2a_shortlists_fold0.jsonl.gz", wd / "stage2a_shortlists_final.jsonl.gz"
    tmp_f0, tmp_fin = wd / f".{p_f0.name}.{os.getpid()}.tmp", wd / f".{p_fin.name}.{os.getpid()}.tmp"
    n_f0 = n_fin = 0
    try:
        with gzip.open(tmp_f0, "wt", encoding="utf-8") as f0, gzip.open(tmp_fin, "wt", encoding="utf-8") as ffin:
            for batch in pq.ParquetFile(str(wd / "stage2a_prepared.parquet")).iter_batches(batch_size=_CHUNK_SIZE):
                ch = batch.to_pylist()
                qt, d32, c48, md = [r["s"] for r in ch], [r["dense_top32"] for r in ch], [r["cands_48"] for r in ch], [r["mode"] for r in ch]
                q_enc, _ = index.encode_queries_and_dense_top_k(qt, k=0)
                pf0_c, rf0_c, _, mc = index.score_candidates(q_enc, qt, d32, c48, cand_gen.gen, sc_f0, modes=md, cap=cap, risk=True)
                pfin_c, rfin_c, _, _ = index.score_candidates(q_enc, qt, d32, c48, cand_gen.gen, sc_fin, modes=md, cap=cap, risk=True)
                del q_enc
                kw = dict(router=router, cand_gen=cand_gen, seed=seed, keep_rate=keep_rate)
                for fh, sl in ((f0, _build_s2a_shortlist_rows(ch, pf0_c, rf0_c, mc, rng=rng_f0, **kw)),
                               (ffin, _build_s2a_shortlist_rows(ch, pfin_c, rfin_c, mc, rng=rng_fin, **kw))):
                    fh.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in sl)
                    if fh is f0:
                        n_f0 += len(sl)
                    else:
                        n_fin += len(sl)
        os.replace(tmp_f0, p_f0)
        os.replace(tmp_fin, p_fin)
    except BaseException:
        tmp_f0.unlink(missing_ok=True)
        tmp_fin.unlink(missing_ok=True)
        raise
    return n_f0, n_fin
