"""Paired statistical comparison between two Stage 2 models (`system_a` vs `system_b`).

Computes Exact McNemar two-sided p-values and 95% paired work-cluster bootstrap intervals
(Exact Set Match, Micro F1, Micro Recall, and NIL FPR) across:
  - `val`
  - `test`
  - `unseen_organizations` (overall, `sealed_unseen_2886`, and `non_latin_script`)
  - `benchmark_v2_16_aligned` (unweighted and occurrence-weighted)
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import time
import unicodedata
from collections import defaultdict

import numpy as np

from funder_set_point.data_loader import serialize_mode_query
from funder_set_point.records import default_root_dir, resolve_benchmark_path
from funder_set_point.stage2_set_model import read_jsonl_auto

DEFAULT_ROOT_DIR = default_root_dir()


def _has_non_latin_script(text: str | None) -> bool:
    """Return True if `text` contains any alphabetic character outside the Latin script."""
    if not text:
        return False
    for ch in str(text):
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            if "LATIN" not in name:
                return True
    return False


def log_binom_pmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log(1.0 - p)
    )


def binom_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, sum(math.exp(log_binom_pmf(i, n, p)) for i in range(0, k + 1)))


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar p-value from discordant exact-match counts."""
    d = int(a_only) + int(b_only)
    if d <= 0:
        return 1.0
    return min(1.0, 2.0 * binom_cdf(min(int(a_only), int(b_only)), d, 0.5))


def _compute_metrics_from_pairs(pairs: list[dict], weight_key: str | None = None) -> dict:
    if not pairs:
        return {"n_queries": 0}

    def _side_metrics(side: str) -> dict:
        w_tot = 0.0
        n_pos = 0
        n_nil = 0
        exact_w = 0.0
        tp_w = 0.0
        pred_w = 0.0
        gold_w = 0.0
        nil_w = 0.0
        nil_fp_w = 0.0
        for row in pairs:
            w = float(row.get(weight_key) or 1.0) if weight_key else 1.0
            if w <= 0.0:
                continue
            G = row["gold_set"]
            P = row[side]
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
            if not G:
                nil_w += w
                if P:
                    nil_fp_w += w
        if w_tot <= 0.0:
            return {"n_queries": 0}
        micro_p = tp_w / pred_w if pred_w > 0.0 else (1.0 if gold_w == 0.0 else 0.0)
        micro_r = tp_w / gold_w if gold_w > 0.0 else 1.0
        micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0.0 else 0.0
        nil_fpr = (nil_fp_w / nil_w) if nil_w > 0.0 else None
        out = {
            "n_queries": len(pairs),
            "n_positive_queries": n_pos,
            "n_nil_queries": n_nil,
            "exact_set_match": round(exact_w / w_tot, 6),
            "micro_precision": round(micro_p, 6),
            "micro_recall": round(micro_r, 6),
            "micro_f1": round(micro_f1, 6),
            "nil_fpr": round(nil_fpr, 6) if nil_fpr is not None else None,
            "nil_abstention_rate": round(1.0 - nil_fpr, 6) if nil_fpr is not None else None,
        }
        if weight_key:
            out["total_weight"] = round(w_tot, 2)
        return out

    m_a = _side_metrics("pred_set_a")
    m_b = _side_metrics("pred_set_b")
    if m_a.get("n_queries", 0) == 0:
        return {"n_queries": 0}

    deltas = {}
    for k in ("exact_set_match", "micro_precision", "micro_recall", "micro_f1", "nil_fpr"):
        va, vb = m_a.get(k), m_b.get(k)
        deltas[k] = round(vb - va, 6) if (va is not None and vb is not None) else None

    return {"model_a": m_a, "model_b": m_b, "delta_b_minus_a": deltas}


def _compute_mcnemar(pairs: list[dict], weight_key: str | None = None) -> dict:
    a_only = 0
    b_only = 0
    both_correct = 0
    both_wrong = 0
    w_a_only = 0.0
    w_b_only = 0.0

    for row in pairs:
        G = row["gold_set"]
        a_ok = row["pred_set_a"] == G
        b_ok = row["pred_set_b"] == G
        w = float(row.get(weight_key) or 1.0) if weight_key else 1.0
        if a_ok and b_ok:
            both_correct += 1
        elif a_ok and not b_ok:
            a_only += 1
            w_a_only += w
        elif b_ok and not a_ok:
            b_only += 1
            w_b_only += w
        else:
            both_wrong += 1

    out = {
        "a_only": a_only,
        "b_only": b_only,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "discordant": a_only + b_only,
        "p_value": round(mcnemar_exact(a_only, b_only), 12),
    }
    if weight_key:
        out["weighted_a_only"] = round(w_a_only, 2)
        out["weighted_b_only"] = round(w_b_only, 2)
    return out


def compute_paired_cluster_bootstrap_ci(
    pairs: list[dict],
    n_boot: int = 1000,
    seed: int = 20261204,
    weight_key: str | None = None,
) -> dict:
    """Compute 95% percentile CIs on `B - A` resampling whole work clusters with replacement."""
    if not pairs or n_boot <= 0:
        return {}

    by_cluster: dict[str, list[dict]] = defaultdict(list)
    for row in pairs:
        by_cluster[str(row.get("cluster_id") or row["record_id"])].append(row)
    clusters = list(by_cluster.values())
    m = len(clusters)
    if m < 2:
        return {}

    stats_a = np.zeros((m, 7), dtype=np.float64)
    stats_b = np.zeros((m, 7), dtype=np.float64)
    for i, grp in enumerate(clusters):
        for row in grp:
            w = float(row.get(weight_key) or 1.0) if weight_key else 1.0
            if w <= 0.0:
                continue
            G = row["gold_set"]
            for arr, key in ((stats_a, "pred_set_a"), (stats_b, "pred_set_b")):
                P = row[key]
                arr[i, 0] += w
                if P == G:
                    arr[i, 1] += w
                arr[i, 2] += w * len(P & G)
                arr[i, 3] += w * len(P)
                arr[i, 4] += w * len(G)
                if not G:
                    arr[i, 5] += w
                    if P:
                        arr[i, 6] += w

    rng = np.random.default_rng(seed)
    chunk = 250
    diffs: dict[str, list[np.ndarray]] = {
        "exact": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "nil_fpr": [],
    }

    def _rates(boot: np.ndarray):
        w_t, ex_t, tp_t, pr_t, gl_t, nl_t, nf_t = (boot[:, j] for j in range(7))
        ex = np.where(w_t > 0, ex_t / np.maximum(w_t, 1e-12), np.nan)
        p = np.where(pr_t > 0, tp_t / np.maximum(pr_t, 1e-12), np.nan)
        r = np.where(gl_t > 0, tp_t / np.maximum(gl_t, 1e-12), np.nan)
        f1 = np.where((p + r) > 0, 2.0 * p * r / np.maximum(p + r, 1e-12), np.nan)
        nf = np.where(nl_t > 0, nf_t / np.maximum(nl_t, 1e-12), np.nan)
        return ex, p, r, f1, nf

    for s in range(0, n_boot, chunk):
        b = min(chunk, n_boot - s)
        idx = rng.integers(0, m, size=(b, m))
        ex_a, p_a, r_a, f1_a, nf_a = _rates(stats_a[idx].sum(axis=1))
        ex_b, p_b, r_b, f1_b, nf_b = _rates(stats_b[idx].sum(axis=1))
        diffs["exact"].append(ex_b - ex_a)
        diffs["precision"].append(p_b - p_a)
        diffs["recall"].append(r_b - r_a)
        diffs["f1"].append(f1_b - f1_a)
        diffs["nil_fpr"].append(nf_b - nf_a)

    def _ci(arr_list: list[np.ndarray]):
        v = np.concatenate(arr_list)
        v = v[~np.isnan(v)]
        if len(v) == 0:
            return None
        lo, hi = np.percentile(v, [2.5, 97.5])
        return [round(float(lo), 6), round(float(hi), 6)]

    return {
        "n_clusters": m,
        "n_boot": n_boot,
        "exact_set_match_diff_ci95": _ci(diffs["exact"]),
        "micro_precision_diff_ci95": _ci(diffs["precision"]),
        "micro_recall_diff_ci95": _ci(diffs["recall"]),
        "micro_f1_diff_ci95": _ci(diffs["f1"]),
        "nil_fpr_diff_ci95": _ci(diffs["nil_fpr"]),
    }


def compare_paired_slice(
    pairs: list[dict],
    n_boot: int = 1000,
    seed: int = 20261204,
    weight_key: str | None = None,
) -> dict:
    """Compare model A vs model B on a single paired slice."""
    if not pairs:
        return {"n_paired_queries": 0}
    metrics = _compute_metrics_from_pairs(pairs, weight_key=weight_key)
    if metrics.get("model_a", {}).get("n_queries", 0) == 0:
        return {"n_paired_queries": 0}
    return {
        "n_paired_queries": len(pairs),
        **metrics,
        "mcnemar_exact": _compute_mcnemar(pairs, weight_key=weight_key),
        "paired_cluster_bootstrap_ci95": compute_paired_cluster_bootstrap_ci(
            pairs, n_boot=n_boot, seed=seed, weight_key=weight_key
        ),
    }


def _benchmark_pair_key(row: dict) -> str:
    if row.get("seq_no") is not None:
        return f"seq:{int(row['seq_no'])}"
    rid = str(row.get("record_id") or "")
    if rid.startswith("bench_"):
        tail = rid[len("bench_") :]
        if tail.isdigit():
            return f"seq:{int(tail)}"
    if ":" in rid:
        tail = rid.rsplit(":", 1)[-1]
        if tail.isdigit():
            return f"seq:{int(tail)}"
    return rid


def _load_split_pairs(
    pred_dir_a: str,
    pred_dir_b: str,
    split_name: str,
) -> list[dict]:
    fn = f"{split_name}_predictions.jsonl.gz"
    rows_a = read_jsonl_auto(os.path.join(pred_dir_a, fn))
    rows_b = read_jsonl_auto(os.path.join(pred_dir_b, fn))

    def _index(rows):
        out = {}
        for r in rows:
            if r.get("is_richest_mode") is False:
                continue
            key = (str(r["record_id"]), int(r.get("assertion_idx", 0)), str(r.get("mode", "")))
            out[key] = r
        return out

    idx_a = _index(rows_a)
    idx_b = _index(rows_b)
    common = sorted(set(idx_a) & set(idx_b))
    pairs = []
    for k in common:
        ra = idx_a[k]
        rb = idx_b[k]
        gold = set(ra.get("gold_ror_ids") or rb.get("gold_ror_ids") or [])
        pairs.append({
            "record_id": ra["record_id"],
            "cluster_id": ra.get("cluster_id") or ra["record_id"],
            "assertion_idx": int(ra.get("assertion_idx", 0)),
            "mode": ra.get("mode", ""),
            "query_text": ra.get("query_text") or rb.get("query_text"),
            "funder_name": ra.get("funder_name") or rb.get("funder_name"),
            "is_non_latin": ra.get("is_non_latin") if "is_non_latin" in ra else rb.get("is_non_latin"),
            "gold_set": gold,
            "pred_set_a": set(ra.get("pred_ror_ids") or []),
            "pred_set_b": set(rb.get("pred_ror_ids") or []),
        })
    return pairs


def _load_benchmark_pairs(root_dir: str, pred_dir_a: str, pred_dir_b: str) -> list[dict]:
    fn = "benchmark_v2_16_aligned_predictions.jsonl.gz"
    rows_a = read_jsonl_auto(os.path.join(pred_dir_a, fn))
    rows_b = read_jsonl_auto(os.path.join(pred_dir_b, fn))

    occ_by_seq: dict[str, float] = {}
    bench_path = resolve_benchmark_path(root_dir, "benchmark_v2_16_aligned.jsonl")
    if os.path.exists(bench_path):
        for b in read_jsonl_auto(bench_path):
            occ_by_seq[f"seq:{int(b['seq_no'])}"] = float(b.get("num_occurrences") or 1.0)

    idx_a = {_benchmark_pair_key(r): r for r in rows_a}
    idx_b = {_benchmark_pair_key(r): r for r in rows_b}
    common = sorted(set(idx_a) & set(idx_b))
    pairs = []
    for k in common:
        ra = idx_a[k]
        rb = idx_b[k]
        gold = set(ra.get("gold_ror_ids") or rb.get("gold_ror_ids") or [])
        occ = occ_by_seq.get(k)
        if occ is None:
            occ = float(ra.get("num_occurrences") or rb.get("num_occurrences") or 1.0)
        pairs.append({
            "record_id": ra["record_id"],
            "cluster_id": k,
            "num_occurrences": occ,
            "gold_set": gold,
            "pred_set_a": set(ra.get("pred_ror_ids") or []),
            "pred_set_b": set(rb.get("pred_ror_ids") or []),
        })
    return pairs


def _load_split_works(root_dir: str, split_name: str) -> dict[str, dict]:
    works_fn = (
        "unseen_organizations_works.jsonl.gz"
        if split_name == "unseen_organizations"
        else f"{split_name}_works.jsonl.gz"
    )
    works_by_id: dict[str, dict] = {}
    works_path = os.path.join(root_dir, "data", "splits", works_fn)
    if os.path.exists(works_path):
        for w in read_jsonl_auto(works_path):
            works_by_id[w["record_id"]] = w
    return works_by_id


def _load_unseen_metadata(root_dir: str) -> tuple[set[str], dict[str, dict]]:
    unseen_active: set[str] = set()
    strata_path = os.path.join(root_dir, "data", "splits", "ror_strata_metadata.json.gz")
    if os.path.exists(strata_path):
        with gzip.open(strata_path, "rt", encoding="utf-8") as f:
            meta = json.load(f)
        unseen_active = set(meta.get("unseen_ror_ids") or [])
    if not unseen_active:
        unseen_json_path = os.path.join(root_dir, "data", "splits", "unseen_ror_ids.json")
        if os.path.exists(unseen_json_path):
            with open(unseen_json_path, encoding="utf-8") as f:
                unseen_active = set(json.load(f).get("active_unseen_rors") or [])

    return unseen_active, _load_split_works(root_dir, "unseen_organizations")


def _is_pair_non_latin(pair: dict, works_by_id: dict[str, dict]) -> bool:
    if pair.get("is_non_latin") is not None:
        return bool(pair["is_non_latin"])
    if pair.get("query_text"):
        return _has_non_latin_script(pair["query_text"])
    if pair.get("funder_name"):
        return _has_non_latin_script(pair["funder_name"])
    work = works_by_id.get(pair["record_id"])
    if not work:
        return False
    aidx = int(pair.get("assertion_idx", 0))
    mode = pair.get("mode") or "funder_string"
    try:
        qt = serialize_mode_query(work, aidx, mode)
        if qt:
            return _has_non_latin_script(qt)
    except Exception:
        pass
    assertions = work.get("assertions") or []
    if 0 <= aidx < len(assertions):
        return _has_non_latin_script(assertions[aidx].get("funder_name"))
    return False


def build_comparison_report(
    root_dir: str,
    predictions_dir_a: str,
    predictions_dir_b: str,
    name_a: str = "system_a",
    name_b: str = "system_b",
    scorecard_a_path: str | None = None,
    scorecard_b_path: str | None = None,
    n_boot: int = 1000,
    seed: int = 20261204,
) -> dict:
    """Build complete paired comparison report across val, test, unseen_organizations, and benchmark."""
    unseen_active, unseen_works = _load_unseen_metadata(root_dir)
    val_works = _load_split_works(root_dir, "val")
    test_works = _load_split_works(root_dir, "test")

    val_pairs = _load_split_pairs(predictions_dir_a, predictions_dir_b, "val")
    test_pairs = _load_split_pairs(predictions_dir_a, predictions_dir_b, "test")
    unseen_pairs = _load_split_pairs(predictions_dir_a, predictions_dir_b, "unseen_organizations")
    bench_pairs = _load_benchmark_pairs(root_dir, predictions_dir_a, predictions_dir_b)

    val_nonlatin_pairs = [p for p in val_pairs if _is_pair_non_latin(p, val_works)]
    test_nonlatin_pairs = [p for p in test_pairs if _is_pair_non_latin(p, test_works)]
    unseen_2886_pairs = [p for p in unseen_pairs if p["gold_set"] & unseen_active]
    unseen_nonlatin_pairs = [p for p in unseen_pairs if _is_pair_non_latin(p, unseen_works)]

    report = {
        "generated_at_epoch": int(time.time()),
        "name_a": name_a,
        "name_b": name_b,
        "predictions_dir_a": predictions_dir_a,
        "predictions_dir_b": predictions_dir_b,
        "bootstrap": n_boot,
        "seed": seed,
        "comparisons": {
            "val": compare_paired_slice(val_pairs, n_boot=n_boot, seed=seed),
            "val_non_latin_script": compare_paired_slice(val_nonlatin_pairs, n_boot=n_boot, seed=seed + 7),
            "test": compare_paired_slice(test_pairs, n_boot=n_boot, seed=seed + 1),
            "test_non_latin_script": compare_paired_slice(test_nonlatin_pairs, n_boot=n_boot, seed=seed + 8),
            "unseen_organizations": {
                "overall": compare_paired_slice(unseen_pairs, n_boot=n_boot, seed=seed + 2),
                "sealed_unseen_2886": compare_paired_slice(unseen_2886_pairs, n_boot=n_boot, seed=seed + 3),
                "non_latin_script": compare_paired_slice(unseen_nonlatin_pairs, n_boot=n_boot, seed=seed + 4),
            },
            "benchmark_v2_16_aligned": {
                "unweighted": compare_paired_slice(bench_pairs, n_boot=n_boot, seed=seed + 5),
                "occurrence_weighted": compare_paired_slice(
                    bench_pairs, n_boot=n_boot, seed=seed + 6, weight_key="num_occurrences"
                ),
            },
        },
    }

    if scorecard_a_path and scorecard_b_path and os.path.exists(scorecard_a_path) and os.path.exists(scorecard_b_path):
        with open(scorecard_a_path, encoding="utf-8") as f:
            sc_a = json.load(f)
        with open(scorecard_b_path, encoding="utf-8") as f:
            sc_b = json.load(f)
        report["scorecard_a_path"] = scorecard_a_path
        report["scorecard_b_path"] = scorecard_b_path
        report["scorecard_headline"] = {
            name_a: {
                k: v.get("richest_mode_overall", v.get("unweighted"))
                for k, v in (sc_a.get("by_split") or {}).items()
            },
            name_b: {
                k: v.get("richest_mode_overall", v.get("unweighted"))
                for k, v in (sc_b.get("by_split") or {}).items()
            },
        }

    return report


def build_parser() -> argparse.ArgumentParser:
    root_default = default_root_dir()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    ap.add_argument("--scorecard-a", default=None)
    ap.add_argument("--predictions-dir-a", required=True)
    ap.add_argument("--name-a", default="system_a")
    ap.add_argument("--scorecard-b", default=None)
    ap.add_argument("--predictions-dir-b", required=True)
    ap.add_argument("--name-b", default="system_b")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261204)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    report = build_comparison_report(
        root_dir=args.root_dir,
        predictions_dir_a=args.predictions_dir_a,
        predictions_dir_b=args.predictions_dir_b,
        name_a=args.name_a,
        name_b=args.name_b,
        scorecard_a_path=args.scorecard_a,
        scorecard_b_path=args.scorecard_b,
        n_boot=args.bootstrap,
        seed=args.seed,
    )
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        tmp = f"{args.out_json}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(tmp, args.out_json)
        print(f"Comparison report written to {args.out_json}")
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
