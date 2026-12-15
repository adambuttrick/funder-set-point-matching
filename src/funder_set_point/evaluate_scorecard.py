"""Stratified post-training evaluation and alignment-slice scorecard.

Runs the frozen Stage 1 + Stage 2 pipeline (`p >= threshold` from `set_model_config.json`) ONCE across:
  - `val` (Modes 1..5 on supported assertions)
  - `test` (Modes 1..5 on supported assertions)
  - `unseen_organizations` (Modes 1..5 on supported assertions)
  - `benchmark_v2_16_aligned` (Mode 1, both unweighted and occurrence-weighted)

Computes Exact Set Match, Micro/Macro Precision, Recall, F1, and `NIL` False-Positive Rate, with 95%
cluster bootstrap confidence intervals on primary splits, broken down by split, context mode (including
common-intersection Mode 1..4/5 progression and paired bare-homonym abstention vs contextual resolution),
discrete domain split, and all alignment stress slices from `ror_strata_metadata.json.gz`.
"""
import argparse
import gzip
import json
import os
import re
import time
import unicodedata
from collections import defaultdict

import numpy as np

from funder_set_point.annotate import _fold_expand_text, _norm_text
from funder_set_point.candidates import NIH_GRANT_IC_RE, UKRI_GRANT_RE
from funder_set_point.data_loader import serialize_mode_query
from funder_set_point.records import default_root_dir, resolve_benchmark_path
from funder_set_point.serialize import MODES
from funder_set_point.stage2_set_model import (
    SetMatcher,
    build_card_texts,
    calibrate_prob,
    deterministic_shuffle,
    extract_cands_from_row,
    load_all_blocked_fundrefs,
    load_ror_registry,
    read_candidates_auto,
    read_jsonl_auto,
    resolve_candidates_file,
    resolve_query_calibration,
    write_jsonl_gz,
)

DEFAULT_ROOT_DIR = default_root_dir()

DISCRETE_SPLITS = (
    "crossref_unmatched",
    "crossref_matched",
    "crossref_mixed_master",
    "datacite_unmatched",
    "datacite_matched",
    "datacite_mixed_master",
    "openalex_raw",
    "statements_multilingual",
    "direct_and_global",
)

VOLUME_STRATA = (
    "mega_head_100k_plus",
    "head_10k_100k",
    "upper_torso_1k_10k",
    "lower_torso_100_1k",
    "tail_10_99",
    "micro_tail_1_9",
    "zero_oa_works",
)


# ---------------------------------------------------------------------------
# Metric & Bootstrap helpers
# ---------------------------------------------------------------------------

def compute_slice_metrics(rows, weight_key=None):
    """Compute Exact Set Match, Micro/Macro P/R/F1, NIL FPR, and Stage-1 pool recall over scored rows."""
    if not rows:
        return {"n_queries": 0}

    w_tot = 0.0
    n_pos = 0
    n_nil = 0
    exact_w = 0.0
    tp_w = 0.0
    pred_w = 0.0
    gold_w = 0.0
    pool_hit_w = 0.0
    nil_w = 0.0
    nil_fp_w = 0.0
    pred_nil_w = 0.0
    pred_nil_tp_w = 0.0
    ece_bin_w = [0.0] * 10
    ece_bin_wp = [0.0] * 10
    ece_bin_wy = [0.0] * 10
    ece_w_tot = 0.0

    per_ror_tp = defaultdict(float)
    per_ror_pred = defaultdict(float)
    per_ror_gold = defaultdict(float)

    for r in rows:
        w = float(r.get(weight_key) or 1.0) if weight_key else 1.0
        if w <= 0:
            continue
        G = r["gold_set"]
        P = r["pred_set"]
        C = r["cand_set"]

        w_tot += w
        if G:
            n_pos += 1
        else:
            n_nil += 1

        if P == G:
            exact_w += w
        tp_w += w * len(P & G)
        pred_w += w * len(P)
        gold_w += w * len(G)
        pool_hit_w += w * len(C & G)

        if not G:
            nil_w += w
            if P:
                nil_fp_w += w
        if not P:
            pred_nil_w += w
            if not G:
                pred_nil_tp_w += w

        probs = r.get("probs")
        cands = r.get("cands")
        if probs and cands and len(probs) == len(cands):
            for cid, p in zip(cands, probs):
                pf = float(p)
                bidx = min(9, max(0, int(pf * 10.0)))
                ece_bin_w[bidx] += w
                ece_bin_wp[bidx] += w * pf
                if cid in G:
                    ece_bin_wy[bidx] += w
                ece_w_tot += w

        for rid in P:
            per_ror_pred[rid] += w
            if rid in G:
                per_ror_tp[rid] += w
        for rid in G:
            per_ror_gold[rid] += w

    if w_tot <= 0:
        return {"n_queries": 0}

    micro_p = tp_w / pred_w if pred_w > 0 else (1.0 if gold_w == 0 else 0.0)
    micro_r = tp_w / gold_w if gold_w > 0 else 1.0
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    pred_rors = list(per_ror_pred.keys())
    gold_rors = list(per_ror_gold.keys())
    all_rors = sorted(set(pred_rors) | set(gold_rors))

    macro_p = (sum(per_ror_tp[r] / per_ror_pred[r] for r in pred_rors) / len(pred_rors)) if pred_rors else None
    macro_r = (sum(per_ror_tp[r] / per_ror_gold[r] for r in gold_rors) / len(gold_rors)) if gold_rors else None
    macro_f1 = (
        sum((2.0 * per_ror_tp[r]) / (per_ror_pred[r] + per_ror_gold[r]) for r in all_rors) / len(all_rors)
        if all_rors
        else None
    )
    nil_fpr = (nil_fp_w / nil_w) if nil_w > 0 else None
    nil_recall = (1.0 - nil_fpr) if nil_fpr is not None else None
    nil_precision = (pred_nil_tp_w / pred_nil_w) if pred_nil_w > 0 else None
    if nil_precision is not None and nil_recall is not None:
        nil_f1 = (2.0 * nil_precision * nil_recall / (nil_precision + nil_recall)) if (nil_precision + nil_recall) > 0 else 0.0
    else:
        nil_f1 = None
    ece_10 = (
        round(
            sum(abs(ece_bin_wp[b] - ece_bin_wy[b]) for b in range(10) if ece_bin_w[b] > 0) / ece_w_tot,
            6,
        )
        if ece_w_tot > 0
        else None
    )

    out = {
        "n_queries": len(rows),
        "n_positive_queries": n_pos,
        "n_nil_queries": n_nil,
        "distinct_gold_rors": len(gold_rors),
        "distinct_pred_rors": len(pred_rors),
        "exact_set_match": round(exact_w / w_tot, 6),
        "micro_precision": round(micro_p, 6),
        "micro_recall": round(micro_r, 6),
        "micro_f1": round(micro_f1, 6),
        "macro_precision": round(macro_p, 6) if macro_p is not None else None,
        "macro_recall": round(macro_r, 6) if macro_r is not None else None,
        "macro_f1": round(macro_f1, 6) if macro_f1 is not None else None,
        "nil_fpr": round(nil_fpr, 6) if nil_fpr is not None else None,
        "nil_abstention_rate": round(1.0 - nil_fpr, 6) if nil_fpr is not None else None,
        "nil_precision": round(nil_precision, 6) if nil_precision is not None else None,
        "nil_recall": round(nil_recall, 6) if nil_recall is not None else None,
        "nil_f1": round(nil_f1, 6) if nil_f1 is not None else None,
        "ece_10": ece_10,
        "stage1_recall_at_pool": round(pool_hit_w / gold_w, 6) if gold_w > 0 else None,
    }
    if weight_key:
        out["total_weight"] = round(w_tot, 2)
    return out


def compute_restricted_link_metrics(rows, allowed_rors, weight_key=None):
    """Link-level P/R/F1 and per-ROR Macro P/R/F1 restricted strictly to ROR IDs in `allowed_rors`."""
    if not rows:
        return {"n_queries": 0}
    tp_w = pred_w = gold_w = pool_hit_w = 0.0
    per_ror_tp = defaultdict(float)
    per_ror_pred = defaultdict(float)
    per_ror_gold = defaultdict(float)

    for r in rows:
        w = float(r.get(weight_key) or 1.0) if weight_key else 1.0
        if w <= 0:
            continue
        G = r["gold_set"] & allowed_rors
        P = r["pred_set"] & allowed_rors
        C = r["cand_set"] & allowed_rors
        tp_w += w * len(P & G)
        pred_w += w * len(P)
        gold_w += w * len(G)
        pool_hit_w += w * len(C & G)
        for rid in P:
            per_ror_pred[rid] += w
            if rid in G:
                per_ror_tp[rid] += w
        for rid in G:
            per_ror_gold[rid] += w

    micro_p = tp_w / pred_w if pred_w > 0 else None
    micro_r = tp_w / gold_w if gold_w > 0 else None
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p and micro_r and (micro_p + micro_r) > 0) else (0.0 if (micro_p is not None and micro_r is not None) else None)

    pred_rors = list(per_ror_pred.keys())
    gold_rors = list(per_ror_gold.keys())
    all_rors = sorted(set(pred_rors) | set(gold_rors))
    macro_p = (sum(per_ror_tp[r] / per_ror_pred[r] for r in pred_rors) / len(pred_rors)) if pred_rors else None
    macro_r = (sum(per_ror_tp[r] / per_ror_gold[r] for r in gold_rors) / len(gold_rors)) if gold_rors else None
    macro_f1 = (
        sum((2.0 * per_ror_tp[r]) / (per_ror_pred[r] + per_ror_gold[r]) for r in all_rors) / len(all_rors)
        if all_rors
        else None
    )
    return {
        "gold_links_weight": round(gold_w, 2),
        "pred_links_weight": round(pred_w, 2),
        "tp_links_weight": round(tp_w, 2),
        "distinct_gold_rors_hit": len(gold_rors),
        "distinct_pred_rors_hit": len(pred_rors),
        "micro_precision": round(micro_p, 6) if micro_p is not None else None,
        "micro_recall": round(micro_r, 6) if micro_r is not None else None,
        "micro_f1": round(micro_f1, 6) if micro_f1 is not None else None,
        "macro_precision": round(macro_p, 6) if macro_p is not None else None,
        "macro_recall": round(macro_r, 6) if macro_r is not None else None,
        "macro_f1": round(macro_f1, 6) if macro_f1 is not None else None,
        "stage1_recall_at_pool": round(pool_hit_w / gold_w, 6) if gold_w > 0 else None,
    }


def compute_cluster_bootstrap_ci(rows, n_boot=1000, seed=20261204, weight_key=None):
    """Compute 95% percentile CIs resampling by `cluster_id` (`record_id` or `seq_no`)."""
    if not rows or n_boot <= 0:
        return {}
    by_cluster = defaultdict(list)
    for r in rows:
        by_cluster[r.get("cluster_id") or r["record_id"]].append(r)
    clusters = list(by_cluster.values())
    m = len(clusters)
    if m < 2:
        return {}

    stats = np.zeros((m, 7), dtype=np.float64)
    for i, grp in enumerate(clusters):
        for r in grp:
            w = float(r.get(weight_key) or 1.0) if weight_key else 1.0
            if w <= 0:
                continue
            G = r["gold_set"]
            P = r["pred_set"]
            stats[i, 0] += w
            if P == G:
                stats[i, 1] += w
            stats[i, 2] += w * len(P & G)
            stats[i, 3] += w * len(P)
            stats[i, 4] += w * len(G)
            if not G:
                stats[i, 5] += w
                if P:
                    stats[i, 6] += w

    rng = np.random.default_rng(seed)
    chunk = 250
    ex_vals, p_vals, r_vals, f1_vals, nil_vals = [], [], [], [], []
    for s in range(0, n_boot, chunk):
        b = min(chunk, n_boot - s)
        idx = rng.integers(0, m, size=(b, m))
        boot = stats[idx].sum(axis=1)
        w_t, ex_t, tp_t, pr_t, gl_t, nl_t, nf_t = (boot[:, j] for j in range(7))
        ex_vals.append(ex_t / np.maximum(w_t, 1e-12))
        p_arr = np.where(pr_t > 0, tp_t / np.maximum(pr_t, 1e-12), np.nan)
        r_arr = np.where(gl_t > 0, tp_t / np.maximum(gl_t, 1e-12), np.nan)
        f1_arr = np.where((p_arr + r_arr) > 0, 2.0 * p_arr * r_arr / np.maximum(p_arr + r_arr, 1e-12), np.nan)
        n_arr = np.where(nl_t > 0, nf_t / np.maximum(nl_t, 1e-12), np.nan)
        p_vals.append(p_arr)
        r_vals.append(r_arr)
        f1_vals.append(f1_arr)
        nil_vals.append(n_arr)

    def _ci(arr_list):
        v = np.concatenate(arr_list)
        v = v[~np.isnan(v)]
        if len(v) == 0:
            return None
        lo, hi = np.percentile(v, [2.5, 97.5])
        return [round(float(lo), 6), round(float(hi), 6)]

    return {
        "n_clusters": m,
        "n_boot": n_boot,
        "exact_set_match_ci95": _ci(ex_vals),
        "micro_precision_ci95": _ci(p_vals),
        "micro_recall_ci95": _ci(r_vals),
        "micro_f1_ci95": _ci(f1_vals),
        "nil_fpr_ci95": _ci(nil_vals),
    }


# ---------------------------------------------------------------------------
# Loading & Stage 2 Scoring
# ---------------------------------------------------------------------------

def _resolve_candidates_file(candidates_dir, names):
    return resolve_candidates_file(candidates_dir, names)


def _load_split_records_for_eval(
    root_dir,
    candidates_dir,
    split_name,
    cand_filenames,
    limit=0,
    predictions_dir=None,
    cand_rows=None,
):
    splits_dir = os.path.join(root_dir, "data", "splits")
    works_fn = "unseen_organizations_works.jsonl.gz" if split_name == "unseen_organizations" else f"{split_name}_works.jsonl.gz"
    focals_fn = "unseen_focal_assertions.jsonl.gz" if split_name == "unseen_organizations" else f"{split_name}_focal_assertions.jsonl.gz"

    works = {w["record_id"]: w for w in read_jsonl_auto(os.path.join(splits_dir, works_fn))}
    focals = read_jsonl_auto(os.path.join(splits_dir, focals_fn), limit=limit)
    if cand_rows is None:
        if predictions_dir:
            cand_rows = read_jsonl_auto(os.path.join(predictions_dir, f"{split_name}_predictions.jsonl.gz"))
        else:
            cand_path = _resolve_candidates_file(candidates_dir, cand_filenames)
            cand_rows = read_candidates_auto(
                cand_path,
                columns=("record_id", "assertion_idx", "mode", "query_text", "merged_cands_48", "cands", "dense_top32"),
            )
    cand_by_key = {(str(r["record_id"]), int(r.get("assertion_idx", 0)), r["mode"]): r for r in cand_rows}

    records = []
    for e in focals:
        rid = str(e["record_id"])
        aidx = int(e["assertion_idx"])
        work = works.get(rid) or {}
        assertions = work.get("assertions") or []
        assertion = assertions[aidx] if 0 <= aidx < len(assertions) else {}
        lbl = assertion.get("ror_labels") or {}
        sup_modes = list(e.get("supported_modes") or [])
        richest_mode = sup_modes[-1] if sup_modes else None

        for m in sup_modes:
            crow = cand_by_key.get((rid, aidx, m))
            if crow is None:
                continue
            if m == "funder_string":
                gold = e.get("ror_ids_target_only")
                if gold is None:
                    gold = e.get("named_ror_ids") or []
            else:
                gold = e.get("named_ror_ids") or []

            qt = crow.get("query_text")
            if not qt and work:
                try:
                    qt = serialize_mode_query(work, aidx, m)
                except Exception:
                    qt = None
            if not qt:
                fn = " ".join(str(assertion.get("funder_name") or "").split())
                qt = f"[TARGET] name: {fn}" if fn else ""

            records.append({
                "split": split_name,
                "record_id": rid,
                "cluster_id": rid,
                "assertion_idx": aidx,
                "mode": m,
                "is_richest_mode": bool(m == richest_mode),
                "supported_modes": sup_modes,
                "split_origin": e["split_origin"],
                "discrete_split": e["discrete_split"],
                "label_status": e["label_status"],
                "decision_class": lbl.get("decision_class"),
                "funder_name": assertion.get("funder_name") or "",
                "award_ids": list(assertion.get("award_ids") or []),
                "funding_scheme": list(assertion.get("funding_scheme") or []),
                "award_title": list(assertion.get("award_title") or []),
                "award_funder_ror_ids": list(lbl.get("award_funder_ror_ids") or []),
                "named_ror_ids": list(e.get("named_ror_ids") or []),
                "ror_ids_target_only": e.get("ror_ids_target_only"),
                "query_text": qt,
                "raw_cands": extract_cands_from_row(crow),
                "dense_top32": list(crow.get("dense_top32") or []),
                "gold_ror_ids": list(gold),
            })
    return records


def _index_benchmark_rows(cand_rows):
    by_id = {}
    by_seq = {}
    by_qtext = {}
    for cr in cand_rows:
        rid = str(cr.get("record_id", ""))
        by_id[rid] = cr
        if ":" in rid:
            by_seq[rid.rsplit(":", 1)[-1]] = cr
        elif rid.startswith("bench_"):
            tail = rid[len("bench_"):]
            by_seq[tail if tail.isdigit() else rid] = cr
        else:
            by_seq[rid] = cr
        if cr.get("seq_no") is not None:
            by_seq[str(cr["seq_no"])] = cr
        if cr.get("query_text"):
            by_qtext[cr["query_text"]] = cr
    return by_id, by_seq, by_qtext


def _lookup_benchmark_row(by_id, by_seq, by_qtext, seq_str, default_qt, record_id=None):
    return (
        (by_id.get(str(record_id)) if record_id is not None else None)
        or by_id.get(f"bench_{seq_str}")
        or by_id.get(f"benchmark:{seq_str}")
        or by_id.get(f"crossref_benchmark:{seq_str}")
        or by_seq.get(seq_str)
        or by_qtext.get(default_qt)
    )


def _load_benchmark_records_for_eval(
    root_dir,
    candidates_dir,
    limit=0,
    predictions_dir=None,
    cand_rows=None,
):
    bench_path = resolve_benchmark_path(root_dir, "benchmark_v2_16_aligned.jsonl")
    bench_rows = read_jsonl_auto(bench_path, limit=limit)
    if cand_rows is None:
        if predictions_dir:
            cand_rows = read_jsonl_auto(os.path.join(predictions_dir, "benchmark_v2_16_aligned_predictions.jsonl.gz"))
        else:
            cand_path = _resolve_candidates_file(
                candidates_dir,
                (
                    "benchmark_v2_16_aligned_candidates.parquet",
                    "benchmark_v2_16_aligned_candidates.jsonl.gz",
                    "benchmark_candidates.parquet",
                    "benchmark_candidates.jsonl.gz",
                ),
            )
            cand_rows = read_candidates_auto(
                cand_path,
                columns=("record_id", "seq_no", "query_text", "merged_cands_48", "cands", "dense_top32"),
            )

    by_id, by_seq, by_qtext = _index_benchmark_rows(cand_rows)

    records = []
    for b in bench_rows:
        seq_str = str(b["seq_no"])
        default_qt = f"[TARGET] name: {' '.join(str(b.get('input') or '').split())}"
        crow = _lookup_benchmark_row(by_id, by_seq, by_qtext, seq_str, default_qt)
        if crow is None:
            raise KeyError(f"Missing Stage-1 benchmark candidate row for seq_no={seq_str}")
        records.append({
            "split": "benchmark_v2_16_aligned",
            "record_id": crow.get("record_id") or f"benchmark:{seq_str}",
            "cluster_id": f"bench:{seq_str}",
            "seq_no": int(b["seq_no"]),
            "assertion_idx": 0,
            "mode": "funder_string",
            "is_richest_mode": True,
            "funder_name": b.get("input") or "",
            "nil_class": b.get("nil_class"),
            "base_nil_class": b.get("base_nil_class"),
            "weight_field": float(b["weight"]) if b.get("weight") is not None else 1.0,
            "num_occurrences": float(b["num_occurrences"]) if b.get("num_occurrences") is not None else 1.0,
            "query_text": crow.get("query_text") or default_qt,
            "raw_cands": extract_cands_from_row(crow),
            "dense_top32": list(crow.get("dense_top32") or []),
            "gold_ror_ids": list(b.get("output_v2_16") or []),
        })
    return records


def score_records_from_predictions(records, pred_rows, ror_by_id, is_benchmark=False):
    """Attach precomputed `cands`, `logits`, `probs`, and `pred_ror_ids` from saved predictions."""
    if is_benchmark:
        by_id, by_seq, by_qtext = _index_benchmark_rows(pred_rows)
    else:
        pred_by_key = {
            (str(p["record_id"]), int(p.get("assertion_idx", 0)), p["mode"]): p
            for p in pred_rows
        }

    for r in records:
        if is_benchmark:
            seq_str = str(r["seq_no"])
            default_qt = f"[TARGET] name: {' '.join(str(r.get('funder_name') or '').split())}"
            prow = _lookup_benchmark_row(
                by_id, by_seq, by_qtext, seq_str, default_qt, record_id=r.get("record_id")
            )
            if prow is None:
                raise KeyError(f"Missing saved benchmark prediction row for seq_no={seq_str}")
        else:
            key = (str(r["record_id"]), int(r["assertion_idx"]), r["mode"])
            prow = pred_by_key.get(key)
            if prow is None:
                raise KeyError(f"Missing saved prediction row for {key}")

        cands = list(prow.get("cands") or [])
        preds = list(prow.get("pred_ror_ids") or [])
        r["cands"] = cands
        r["logits"] = [float(z) for z in (prow.get("logits") or [])]
        r["probs"] = [float(p) for p in (prow.get("probs") or [])]
        r["pred_ror_ids"] = preds
        r["cand_set"] = set(cands)
        r["pred_set"] = set(preds)
        r["gold_set"] = {g for g in r["gold_ror_ids"] if g in ror_by_id}
    return records


def score_records_once(records, matcher, ror_by_id, seed=20261204, batch_size=32, batch_tokens=65536):
    """Run Stage 2 inference ONCE across `records`, calibrating probabilities at frozen Platt `a, b`."""
    threshold = float(matcher.cfg.get("threshold", 0.5))

    items = []
    shuffled_cands = []
    for r in records:
        cands = [x for x in r["raw_cands"] if x in ror_by_id]
        cands = deterministic_shuffle(cands, r["query_text"], seed=seed)
        shuffled_cands.append(cands)
        items.append((r["query_text"], cands))

    raw_logits = matcher.scores(items, batch_size=batch_size, batch_tokens=batch_tokens)
    for r, cands, zs in zip(records, shuffled_cands, raw_logits):
        a_r, b_r = resolve_query_calibration(matcher.cfg, r["query_text"], mode=r.get("mode"))
        probs = [calibrate_prob(float(z), a_r, b_r) for z in zs]
        preds = [c for c, p in zip(cands, probs) if p >= threshold]
        r["cands"] = cands
        r["logits"] = [float(z) for z in zs]
        r["probs"] = probs
        r["pred_ror_ids"] = preds
        r["cand_set"] = set(cands)
        r["pred_set"] = set(preds)
        r["gold_set"] = {g for g in r["gold_ror_ids"] if g in ror_by_id}
    return records


def score_records_fast(
    records,
    fast_engine,
    *,
    ror_by_id=None,
    seed=20261204,
    batch_size=32,
    batch_tokens=65536,
):
    """Run the fast scorer/router/reviewer pipeline across `records` and return router telemetry."""
    t0 = time.perf_counter()
    eff_ror_by_id = ror_by_id if ror_by_id is not None else fast_engine.gen.ror_by_id
    if not records:
        return {
            "n_queries": 0,
            "m4_queries": 0,
            "m8_queries": 0,
            "m4_fraction": 0.0,
            "mean_shortlist_width": 0.0,
            "elapsed_seconds": 0.0,
            "queries_per_second": 0.0,
        }

    shuffled_cands = []
    uniq_map = {}
    uniq_specs = []
    spec_at = []
    for r in records:
        cands = [x for x in r["raw_cands"] if x in eff_ror_by_id]
        cands = deterministic_shuffle(cands, r["query_text"], seed=seed)
        shuffled_cands.append(cands)
        d32 = tuple(str(x) for x in (r.get("dense_top32") or []) if x)
        spec = (r["query_text"], r.get("mode"), d32, tuple(cands))
        u_idx = uniq_map.get(spec)
        if u_idx is None:
            u_idx = len(uniq_specs)
            uniq_map[spec] = u_idx
            uniq_specs.append(spec)
        spec_at.append(u_idx)

    uniq_results = []
    for start in range(0, len(uniq_specs), 4096):
        chunk = uniq_specs[start : start + 4096]
        uniq_results.extend(
            fast_engine.score_precomputed_pools(
                [sp[0] for sp in chunk],
                [list(sp[2]) for sp in chunk],
                [list(sp[3]) for sp in chunk],
                [sp[1] for sp in chunk],
                batch_size=batch_size,
                batch_tokens=batch_tokens,
                return_full_48=True,
                seed=seed,
            )
        )

    short_w = int(fast_engine.router.policy.short_width)
    wide_w = int(fast_engine.router.policy.width)
    m4_queries = 0
    m8_queries = 0
    total_shortlist_width = 0

    for r, cands, u_idx in zip(records, shuffled_cands, spec_at):
        res = uniq_results[u_idx]
        probs = [float(p) for p in res["full_probs"]]
        logits = [float(z) for z in res["full_logits"]]
        preds = list(res["ror_ids"])
        r["cands"] = cands
        r["logits"] = logits
        r["probs"] = probs
        r["pred_ror_ids"] = preds
        r["cand_set"] = set(cands)
        r["pred_set"] = set(preds)
        r["gold_set"] = {g for g in r["gold_ror_ids"] if g in eff_ror_by_id}

        w = int(res["width"])
        if w == 4 or (short_w != wide_w and w == short_w):
            m4_queries += 1
        elif w == 8 or (w == wide_w and w > 0):
            m8_queries += 1
        total_shortlist_width += len(res["shortlist"])

    n_q = len(records)
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return {
        "n_queries": n_q,
        "m4_queries": m4_queries,
        "m8_queries": m8_queries,
        "m4_fraction": round(m4_queries / n_q, 6),
        "mean_shortlist_width": round(total_shortlist_width / n_q, 4),
        "elapsed_seconds": round(elapsed, 4),
        "queries_per_second": round(n_q / elapsed, 2),
    }


def _aggregate_fast_telemetry(telemetry_by_split):
    tot_n = sum(int(t["n_queries"]) for t in telemetry_by_split.values())
    tot_m4 = sum(int(t["m4_queries"]) for t in telemetry_by_split.values())
    tot_m8 = sum(int(t["m8_queries"]) for t in telemetry_by_split.values())
    tot_sl = sum(float(t["mean_shortlist_width"]) * int(t["n_queries"]) for t in telemetry_by_split.values())
    tot_elapsed = sum(float(t["elapsed_seconds"]) for t in telemetry_by_split.values())
    return {
        "n_queries": tot_n,
        "m4_queries": tot_m4,
        "m8_queries": tot_m8,
        "m4_fraction": round(tot_m4 / tot_n, 6) if tot_n else 0.0,
        "mean_shortlist_width": round(tot_sl / tot_n, 4) if tot_n else 0.0,
        "elapsed_seconds": round(tot_elapsed, 4),
        "queries_per_second": round(tot_n / max(tot_elapsed, 1e-9), 2) if tot_n else 0.0,
        "by_split": telemetry_by_split,
    }


# ---------------------------------------------------------------------------
# Alignment Stress Slices
# ---------------------------------------------------------------------------

def _has_non_latin_script(text):
    """Return True if `text` contains any alphabetic character outside the Latin script."""
    if not text:
        return False
    for ch in str(text):
        if ch.isalpha():
            if "LATIN" not in unicodedata.name(ch, ""):
                return True
    return False


def _has_parent_child_pair(rors, ror_by_id):
    if len(rors) < 2:
        return False
    rset = set(rors)
    for r in rset:
        rels = (ror_by_id.get(r) or {}).get("relations") or {}
        for kind in ("parent", "child"):
            for item in rels.get(kind) or []:
                if item.get("id") in rset and item["id"] != r:
                    return True
    return False


def _matches_china_nil_nsf(name, china_patterns):
    if not name:
        return False
    for rx in china_patterns.get("zhejiang_regexes") or ():
        if re.search(rx, name, re.I):
            return False
    nn = _norm_text(name)
    if nn in set(china_patterns.get("nil_exact_norms") or ()):
        return True
    for rx in china_patterns.get("nil_regexes") or ():
        if re.search(rx, name, re.I):
            return True
    return False


def _compute_strata_breakdown(rows, ror_strata, weight_key=None):
    """Compute link-level and query/set-level metrics across OpenAlex volume, corporate, healthcare, and vintage."""
    strata_preds = {
        **{s: (lambda meta, s=s: meta.get("oa_volume_stratum") == s) for s in VOLUME_STRATA},
        "corporate": lambda meta: bool(meta.get("is_corporate")),
        "healthcare": lambda meta: bool(meta.get("is_healthcare")),
        "funder_typed": lambda meta: bool(meta.get("is_funder")),
        "2026_minted": lambda meta: meta.get("vintage") == "2026_minted",
        "2025": lambda meta: meta.get("vintage") == "2025",
        "pre_2025": lambda meta: meta.get("vintage") == "pre_2025",
    }
    rors_by_stratum = {
        sname: {rid for rid, meta in ror_strata.items() if pred(meta)}
        for sname, pred in strata_preds.items()
    }
    out = {}
    for sname, allowed_rors in rors_by_stratum.items():
        matching_rows = [r for r in rows if r["gold_set"] & allowed_rors]
        out[sname] = {
            "link_level": compute_restricted_link_metrics(rows, allowed_rors, weight_key=weight_key),
            "query_level_where_gold_in_stratum": compute_slice_metrics(matching_rows, weight_key=weight_key),
        }
    return out


def build_scorecard(
    split_rows,
    bench_rows,
    ror_by_id,
    strata_meta,
    model_cfg,
    n_boot=1000,
    seed=20261204,
):
    unseen_active = set(strata_meta.get("unseen_ror_ids") or [])
    ambiguous_homonyms = set(strata_meta.get("ambiguous_homonym_norms") or [])
    china_patterns = strata_meta.get("china_provincial_nil_patterns") or {}
    bare_scheme_norms = set(strata_meta.get("bare_scheme_norms") or [])
    bare_scheme_re = re.compile(strata_meta["bare_scheme_regex"], re.I) if strata_meta.get("bare_scheme_regex") else None
    ror_strata = strata_meta.get("ror_strata") or {}

    richest_by_split = {
        sname: [r for r in rows if r["is_richest_mode"]]
        for sname, rows in split_rows.items()
    }

    by_split = {}
    for sname in ("val", "test", "unseen_organizations"):
        rrows = richest_by_split[sname]
        entry = {
            "richest_mode_overall": compute_slice_metrics(rrows),
            "bootstrap_ci95": compute_cluster_bootstrap_ci(rrows, n_boot=n_boot, seed=seed),
        }
        if sname == "unseen_organizations":
            unseen_set_rows = [r for r in rrows if r["gold_set"] & unseen_active]
            entry["strict_2886_unseen_rors_set_level"] = compute_slice_metrics(unseen_set_rows)
            entry["strict_2886_unseen_rors_set_level_ci95"] = compute_cluster_bootstrap_ci(
                unseen_set_rows, n_boot=n_boot, seed=seed + 1
            )
            entry["strict_2886_unseen_rors_link_level"] = compute_restricted_link_metrics(rrows, unseen_active)
        by_split[sname] = entry

    nil_classes = sorted({r["nil_class"] for r in bench_rows if r.get("nil_class")})
    by_split["benchmark_v2_16_aligned"] = {
        "unweighted": compute_slice_metrics(bench_rows),
        "unweighted_ci95": compute_cluster_bootstrap_ci(bench_rows, n_boot=n_boot, seed=seed + 2),
        "occurrence_weighted_num_occurrences": compute_slice_metrics(bench_rows, weight_key="num_occurrences"),
        "occurrence_weighted_num_occurrences_ci95": compute_cluster_bootstrap_ci(
            bench_rows, n_boot=n_boot, seed=seed + 3, weight_key="num_occurrences"
        ),
        "occurrence_weighted_weight_field": compute_slice_metrics(bench_rows, weight_key="weight_field"),
        "by_nil_class_unweighted": {
            nc: compute_slice_metrics([r for r in bench_rows if r.get("nil_class") == nc])
            for nc in nil_classes
        },
        "by_nil_class_occurrence_weighted": {
            nc: compute_slice_metrics(
                [r for r in bench_rows if r.get("nil_class") == nc], weight_key="num_occurrences"
            )
            for nc in nil_classes
        },
    }

    by_context_mode = {}
    for sname in ("val", "test", "unseen_organizations"):
        rows = split_rows[sname]
        by_key_mode = defaultdict(dict)
        for r in rows:
            by_key_mode[(r["record_id"], r["assertion_idx"])][r["mode"]] = r

        all_modes_metrics = {
            m: compute_slice_metrics([r for r in rows if r["mode"] == m])
            for m in MODES
        }

        def _intersection_metrics(req_modes):
            common_keys = [k for k, mmap in by_key_mode.items() if all(m in mmap for m in req_modes)]
            per_m = {m: compute_slice_metrics([by_key_mode[k][m] for k in common_keys]) for m in req_modes}
            m1_em = per_m[req_modes[0]].get("exact_set_match") if common_keys else None
            m1_f1 = per_m[req_modes[0]].get("micro_f1") if common_keys else None
            deltas = {}
            if common_keys and m1_em is not None:
                for m in req_modes[1:]:
                    if per_m[m].get("exact_set_match") is not None and per_m[m].get("micro_f1") is not None:
                        deltas[f"{m}_minus_{req_modes[0]}"] = {
                            "exact_set_match_delta": round(per_m[m]["exact_set_match"] - m1_em, 6),
                            "micro_f1_delta": round(per_m[m]["micro_f1"] - m1_f1, 6),
                        }
            return {"n_common_assertions": len(common_keys), "by_mode": per_m, "deltas_vs_mode1": deltas}

        homonym_keys = [
            k
            for k, mmap in by_key_mode.items()
            if "funder_string" in mmap
            and mmap["funder_string"]["ror_ids_target_only"] is not None
            and len(mmap["funder_string"]["ror_ids_target_only"]) == 0
            and len(mmap["funder_string"]["named_ror_ids"]) >= 1
        ]
        paired_homonym = {}
        for target_mode in MODES[1:]:
            k_pair = [k for k in homonym_keys if target_mode in by_key_mode[k]]
            m1_rows = [by_key_mode[k]["funder_string"] for k in k_pair]
            mk_rows = [by_key_mode[k][target_mode] for k in k_pair]
            both_ok = sum(
                1
                for r1, rk in zip(m1_rows, mk_rows)
                if r1["pred_set"] == set() and rk["pred_set"] == rk["gold_set"]
            )
            m1_stat = compute_slice_metrics(m1_rows)
            mk_stat = compute_slice_metrics(mk_rows)
            paired_homonym[f"funder_string_vs_{target_mode}"] = {
                "n_paired_homonym_assertions": len(k_pair),
                "mode1_bare_abstention_accuracy": m1_stat.get("nil_abstention_rate"),
                "mode1_nil_fpr": m1_stat.get("nil_fpr"),
                f"{target_mode}_contextual_resolution": mk_stat,
                "joint_both_correct_rate": round(both_ok / len(k_pair), 6) if k_pair else None,
            }

        amb_table_keys = [
            k
            for k in homonym_keys
            if _norm_text(by_key_mode[k]["funder_string"]["funder_name"]) in ambiguous_homonyms
        ]
        richest_amb_rows = []
        for k in amb_table_keys:
            rm = next((r for r in by_key_mode[k].values() if r["is_richest_mode"]), None)
            if rm is not None:
                richest_amb_rows.append(rm)
        paired_homonym["ambiguous_table_2221_vs_richest_mode"] = {
            "n_assertions": len(amb_table_keys),
            "mode1_bare_abstention": compute_slice_metrics(
                [by_key_mode[k]["funder_string"] for k in amb_table_keys]
            ),
            "richest_mode_resolution": compute_slice_metrics(richest_amb_rows),
        }

        by_context_mode[sname] = {
            "all_supported_assertions": all_modes_metrics,
            "common_intersection_modes_1_to_4": _intersection_metrics(MODES[:4]),
            "common_intersection_modes_1_to_5": _intersection_metrics(MODES),
            "paired_bare_homonym_audit": paired_homonym,
        }

    by_discrete_domain_split = {}
    for sname in ("val", "test", "unseen_organizations"):
        rows = split_rows[sname]
        rrows = richest_by_split[sname]
        dom_out = {}
        for dsplit in DISCRETE_SPLITS:
            dom_out[dsplit] = {
                "richest_mode": compute_slice_metrics([r for r in rrows if r["discrete_split"] == dsplit]),
                "by_mode": {
                    m: compute_slice_metrics(
                        [r for r in rows if r["discrete_split"] == dsplit and r["mode"] == m]
                    )
                    for m in MODES
                },
            }
        by_discrete_domain_split[sname] = dom_out

    val_test_rich = richest_by_split["val"] + richest_by_split["test"]
    all_eval_rich = val_test_rich + richest_by_split["unseen_organizations"]

    def _is_zero_implied_umbrella(r):
        if len(r["gold_set"]) != 1:
            return False
        g0 = next(iter(r["gold_set"]))
        if r.get("award_funder_ror_ids") and any(x != g0 for x in r["award_funder_ror_ids"]):
            return True
        for aw in r.get("award_ids") or []:
            if g0 == "https://ror.org/01cwqze88" and NIH_GRANT_IC_RE.search(str(aw)):
                return True
            if g0 == "https://ror.org/001aqnf71" and UKRI_GRANT_RE.search(str(aw)):
                return True
        return False

    def _zero_implied_metrics(rows):
        sub = [r for r in rows if _is_zero_implied_umbrella(r)]
        if not sub:
            return {"n_queries": 0}
        over_emit = sum(1 for r in sub if bool(r["pred_set"] - r["gold_set"]))
        unnamed_child_over = 0
        for r in sub:
            g0 = next(iter(r["gold_set"]))
            children = {
                x["id"] for x in ((ror_by_id.get(g0) or {}).get("relations") or {}).get("child") or []
            }
            if (r["pred_set"] - r["gold_set"]) & children:
                unnamed_child_over += 1
        base = compute_slice_metrics(sub)
        base["over_emission_rate"] = round(over_emit / len(sub), 6)
        base["unnamed_child_over_emission_rate"] = round(unnamed_child_over / len(sub), 6)
        return base

    def _is_bare_scheme_nil(r):
        if r["gold_set"]:
            return False
        if r.get("decision_class") == "nil_bare_scheme_or_award":
            return True
        if not (r.get("funding_scheme") or r.get("award_title")):
            fn = _fold_expand_text(r.get("funder_name") or "")
            if fn in bare_scheme_norms:
                return True
            if bare_scheme_re and bare_scheme_re.search(r.get("funder_name") or ""):
                return True
        return False

    def _cn_slice_metrics(rows, weight_key=None):
        zj_pos = [r for r in rows if "https://ror.org/04aqat463" in r["gold_set"]]
        cn_nil = [
            r
            for r in rows
            if not r["gold_set"] and _matches_china_nil_nsf(r.get("funder_name") or "", china_patterns)
        ]
        nsfc_conflated = sum(
            (float(r.get(weight_key) or 1.0) if weight_key else 1.0)
            for r in cn_nil
            if "https://ror.org/01h0zpd94" in r["pred_set"]
        )
        return {
            "zhejiang_04aqat463_positive": compute_slice_metrics(zj_pos, weight_key=weight_key),
            "mainland_30_nil_provincial_and_municipal": {
                **compute_slice_metrics(cn_nil, weight_key=weight_key),
                "nsfc_01h0zpd94_conflation_weight": round(nsfc_conflated, 2),
            },
        }

    def _script_slice_metrics(rows, weight_key=None):
        nl = [r for r in rows if _has_non_latin_script(r.get("query_text") or r.get("funder_name"))]
        lat = [r for r in rows if not _has_non_latin_script(r.get("query_text") or r.get("funder_name"))]
        return {
            "non_latin_script": compute_slice_metrics(nl, weight_key=weight_key),
            "latin_script": compute_slice_metrics(lat, weight_key=weight_key),
        }

    stress_slices = {
        "multi_ror_completeness": {
            "val_multi_ror_all": compute_slice_metrics([r for r in richest_by_split["val"] if len(r["gold_set"]) >= 2]),
            "val_multi_ror_parent_child": compute_slice_metrics(
                [r for r in richest_by_split["val"] if _has_parent_child_pair(r["gold_set"], ror_by_id)]
            ),
            "test_multi_ror_all": compute_slice_metrics([r for r in richest_by_split["test"] if len(r["gold_set"]) >= 2]),
            "test_multi_ror_parent_child": compute_slice_metrics(
                [r for r in richest_by_split["test"] if _has_parent_child_pair(r["gold_set"], ror_by_id)]
            ),
            "val_plus_test_multi_ror_all": compute_slice_metrics([r for r in val_test_rich if len(r["gold_set"]) >= 2]),
            "val_plus_test_multi_ror_parent_child": compute_slice_metrics(
                [r for r in val_test_rich if _has_parent_child_pair(r["gold_set"], ror_by_id)]
            ),
            "unseen_multi_ror_all": compute_slice_metrics(
                [r for r in richest_by_split["unseen_organizations"] if len(r["gold_set"]) >= 2]
            ),
            "unseen_multi_ror_parent_child": compute_slice_metrics(
                [r for r in richest_by_split["unseen_organizations"] if _has_parent_child_pair(r["gold_set"], ror_by_id)]
            ),
        },
        "zero_implied_inference": {
            "val": _zero_implied_metrics(richest_by_split["val"]),
            "test": _zero_implied_metrics(richest_by_split["test"]),
            "val_plus_test": _zero_implied_metrics(val_test_rich),
        },
        "bare_funding_scheme_nil": {
            "val": compute_slice_metrics([r for r in richest_by_split["val"] if _is_bare_scheme_nil(r)]),
            "test": compute_slice_metrics([r for r in richest_by_split["test"] if _is_bare_scheme_nil(r)]),
            "val_plus_test": compute_slice_metrics([r for r in val_test_rich if _is_bare_scheme_nil(r)]),
            "benchmark_unweighted": compute_slice_metrics(
                [r for r in bench_rows if r.get("nil_class") == "unattributed_or_multi_org_scheme"]
            ),
            "benchmark_occurrence_weighted": compute_slice_metrics(
                [r for r in bench_rows if r.get("nil_class") == "unattributed_or_multi_org_scheme"],
                weight_key="num_occurrences",
            ),
        },
        "chinese_provincial_nsf": {
            "val_plus_test": _cn_slice_metrics(val_test_rich),
            "val_test_unseen_combined": _cn_slice_metrics(all_eval_rich),
            "benchmark_unweighted": _cn_slice_metrics(bench_rows),
            "benchmark_occurrence_weighted": _cn_slice_metrics(bench_rows, weight_key="num_occurrences"),
        },
        "openalex_ror_strata_and_types_and_vintage": {
            "val": _compute_strata_breakdown(richest_by_split["val"], ror_strata),
            "test": _compute_strata_breakdown(richest_by_split["test"], ror_strata),
            "val_plus_test": _compute_strata_breakdown(val_test_rich, ror_strata),
            "unseen_organizations": _compute_strata_breakdown(richest_by_split["unseen_organizations"], ror_strata),
            "benchmark_unweighted": _compute_strata_breakdown(bench_rows, ror_strata),
            "benchmark_occurrence_weighted": _compute_strata_breakdown(
                bench_rows, ror_strata, weight_key="num_occurrences"
            ),
        },
        "script_slices": {
            "val": _script_slice_metrics(richest_by_split["val"]),
            "test": _script_slice_metrics(richest_by_split["test"]),
            "unseen_organizations": {
                "richest_mode": _script_slice_metrics(richest_by_split["unseen_organizations"]),
                "all_modes": _script_slice_metrics(split_rows["unseen_organizations"]),
            },
            "benchmark_unweighted": _script_slice_metrics(bench_rows),
        },
    }

    return {
        "generated_at_epoch": int(time.time()),
        "model_config": model_cfg,
        "by_split": by_split,
        "by_context_mode": by_context_mode,
        "by_discrete_domain_split": by_discrete_domain_split,
        "by_alignment_stress_slices": stress_slices,
    }


def _serialize_prediction_row(r):
    return {
        "split": r["split"],
        "record_id": r["record_id"],
        "assertion_idx": r["assertion_idx"],
        "mode": r["mode"],
        "is_richest_mode": r["is_richest_mode"],
        "cands": r["cands"],
        "logits": r["logits"],
        "probs": r["probs"],
        "pred_ror_ids": r["pred_ror_ids"],
        "gold_ror_ids": r["gold_ror_ids"],
    }


def build_parser():
    root_default = default_root_dir()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    ap.add_argument("--candidates-dir", default=None)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--fast-model", default=None)
    ap.add_argument("--fast-cache", default=None)
    ap.add_argument("--quantize-index", action="store_true")
    ap.add_argument("--from-predictions-dir", default=None)
    ap.add_argument("--model-config-json", default=None)
    ap.add_argument("--strata-metadata", default=None)
    ap.add_argument("--out-scorecard-json", default=None)
    ap.add_argument("--out-predictions-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--batch-tokens", type=int, default=65536)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=0)
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if not args.from_predictions_dir and (not args.candidates_dir or (not args.model_dir and not args.fast_model)):
        ap.error("--candidates-dir and one of --model-dir or --fast-model are required unless --from-predictions-dir is provided")

    t0 = time.time()
    strata_path = args.strata_metadata or os.path.join(args.root_dir, "data", "splits", "ror_strata_metadata.json.gz")
    default_out_dir = args.out_predictions_dir or args.from_predictions_dir or "."
    out_scorecard = args.out_scorecard_json or os.path.join(default_out_dir, "final_evaluation_scorecard.json")

    with gzip.open(strata_path, "rt", encoding="utf-8") as f:
        strata_meta = json.load(f)

    ror_by_id, _ = load_ror_registry(args.root_dir)

    split_specs = {
        "val": ("val_candidates.parquet", "val_candidates.jsonl.gz"),
        "test": ("test_candidates.parquet", "test_candidates.jsonl.gz"),
        "unseen_organizations": (
            "unseen_organizations_candidates.parquet",
            "unseen_organizations_candidates.jsonl.gz",
            "unseen_candidates.parquet",
            "unseen_candidates.jsonl.gz",
        ),
    }
    split_rows = {}
    fast_router_telemetry = None

    if args.from_predictions_dir:
        model_cfg = {}
        if args.model_config_json:
            with open(args.model_config_json, encoding="utf-8") as f:
                model_cfg = json.load(f)
        for sname, cfiles in split_specs.items():
            pred_rows = read_jsonl_auto(os.path.join(args.from_predictions_dir, f"{sname}_predictions.jsonl.gz"))
            rows = _load_split_records_for_eval(
                args.root_dir,
                None,
                sname,
                cfiles,
                limit=args.limit,
                cand_rows=pred_rows,
            )
            score_records_from_predictions(rows, pred_rows, ror_by_id, is_benchmark=False)
            split_rows[sname] = rows

        bench_pred_rows = read_jsonl_auto(
            os.path.join(args.from_predictions_dir, "benchmark_v2_16_aligned_predictions.jsonl.gz")
        )
        bench_rows = _load_benchmark_records_for_eval(
            args.root_dir,
            None,
            limit=args.limit,
            cand_rows=bench_pred_rows,
        )
        score_records_from_predictions(bench_rows, bench_pred_rows, ror_by_id, is_benchmark=True)
    elif args.fast_model:
        from funder_set_point.data_loader import ModeIsolatedCandidateGenerator
        from funder_set_point.fast_bundle import FunderFastEngine

        blocked_fundrefs = load_all_blocked_fundrefs(args.root_dir)
        records_dir = os.path.join(args.root_dir, "data", "ror_records")
        lookups_cand = os.path.join(args.root_dir, "data", "lookups")
        lookups_dir = lookups_cand if os.path.isdir(lookups_cand) else None
        cand_gen = ModeIsolatedCandidateGenerator(
            root_dir=args.root_dir,
            blocked_fundrefs=blocked_fundrefs,
            records_dir=records_dir,
            lookups_dir=lookups_dir,
        )
        cand_gen.gen.blocked_fundrefs = blocked_fundrefs
        card_texts = build_card_texts(ror_by_id, blocked_fundrefs)
        fast_engine = FunderFastEngine.from_pretrained(
            args.fast_model,
            records=cand_gen.gen.records,
            records_dir=records_dir,
            card_texts=card_texts,
            gen=cand_gen.gen,
            device=args.device,
            fast_cache=args.fast_cache,
            quantize_index=args.quantize_index,
        )

        telemetry_by_split = {}
        for sname, cfiles in split_specs.items():
            rows = _load_split_records_for_eval(args.root_dir, args.candidates_dir, sname, cfiles, limit=args.limit)
            telemetry_by_split[sname] = score_records_fast(
                rows,
                fast_engine,
                ror_by_id=ror_by_id,
                seed=args.seed,
                batch_size=args.batch_size,
                batch_tokens=args.batch_tokens,
            )
            split_rows[sname] = rows

        bench_rows = _load_benchmark_records_for_eval(args.root_dir, args.candidates_dir, limit=args.limit)
        telemetry_by_split["benchmark_v2_16_aligned"] = score_records_fast(
            bench_rows,
            fast_engine,
            ror_by_id=ror_by_id,
            seed=args.seed,
            batch_size=args.batch_size,
            batch_tokens=args.batch_tokens,
        )
        fast_router_telemetry = _aggregate_fast_telemetry(telemetry_by_split)
        model_cfg = {
            **fast_engine.reviewer.cfg,
            "fast_model": args.fast_model,
            "fast_bundle_schema": fast_engine.manifest.get("schema"),
            "quantize_index": bool(args.quantize_index),
            "fast_router_telemetry": fast_router_telemetry,
        }
    else:
        blocked_fundrefs = load_all_blocked_fundrefs(args.root_dir)
        card_texts = build_card_texts(ror_by_id, blocked_fundrefs)
        matcher = SetMatcher(args.model_dir, card_texts, device=args.device)
        model_cfg = matcher.cfg

        for sname, cfiles in split_specs.items():
            rows = _load_split_records_for_eval(args.root_dir, args.candidates_dir, sname, cfiles, limit=args.limit)
            score_records_once(
                rows,
                matcher,
                ror_by_id,
                seed=args.seed,
                batch_size=args.batch_size,
                batch_tokens=args.batch_tokens,
            )
            split_rows[sname] = rows

        bench_rows = _load_benchmark_records_for_eval(args.root_dir, args.candidates_dir, limit=args.limit)
        score_records_once(
            bench_rows,
            matcher,
            ror_by_id,
            seed=args.seed,
            batch_size=args.batch_size,
            batch_tokens=args.batch_tokens,
        )

    if args.out_predictions_dir:
        os.makedirs(args.out_predictions_dir, exist_ok=True)
        for sname, rows in split_rows.items():
            write_jsonl_gz(
                os.path.join(args.out_predictions_dir, f"{sname}_predictions.jsonl.gz"),
                (_serialize_prediction_row(r) for r in rows),
            )
        write_jsonl_gz(
            os.path.join(args.out_predictions_dir, "benchmark_v2_16_aligned_predictions.jsonl.gz"),
            (_serialize_prediction_row(r) for r in bench_rows),
        )

    scorecard = build_scorecard(
        split_rows=split_rows,
        bench_rows=bench_rows,
        ror_by_id=ror_by_id,
        strata_meta=strata_meta,
        model_cfg=model_cfg,
        n_boot=args.bootstrap,
        seed=args.seed,
    )
    if fast_router_telemetry is not None:
        scorecard["fast_router_telemetry"] = fast_router_telemetry
    scorecard["elapsed_seconds"] = round(time.time() - t0, 2)

    os.makedirs(os.path.dirname(os.path.abspath(out_scorecard)), exist_ok=True)
    with open(out_scorecard, "w", encoding="utf-8") as f:
        json.dump(scorecard, f, indent=2, ensure_ascii=False)

    print(f"Evaluation scorecard written to {out_scorecard} in {scorecard['elapsed_seconds']}s.")
    print(json.dumps({k: v.get("richest_mode_overall", v.get("unweighted")) for k, v in scorecard["by_split"].items()}, indent=2))


if __name__ == "__main__":
    main()
