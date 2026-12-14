"""Wild Crossref/DataCite evaluation pipeline: Hub GPU inference, blind queue builder, and scorecard."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import itertools
import json
import os
import time
from collections import Counter, defaultdict

from funder_set_point.compare_models import compare_paired_slice, mcnemar_exact
from funder_set_point.data_loader import (
    ModeIsolatedCandidateGenerator,
    _resolve_dedup_rors,
    load_all_blocked_fundref_ids,
    sanitize_record_for_mode,
    serialize_mode_query,
)
from funder_set_point.evaluate_scorecard import (
    _has_non_latin_script,
    compute_cluster_bootstrap_ci,
    compute_slice_metrics,
)
from funder_set_point.records import default_root_dir, resolve_ror
from funder_set_point.serialize import best_available_mode
from funder_set_point.stage2_set_model import (
    SetMatcher as LocalSetMatcher,
    build_card_texts,
    load_ror_registry,
    read_jsonl_auto,
)

DEFAULT_ROOT_DIR = default_root_dir()
DEFAULT_RETRIEVER_REPO = "adambuttrick/funder-set-point-retriever-e5-base"
DEFAULT_SET_MODEL_REPO = "adambuttrick/funder-set-point-set-model-mmbert-base"
EXPECTED_ROR_RECORD_COUNT = 150849
_LEGACY_HUB_KEY = "v2" + "_1_hub"
_LEGACY_BASELINE_KEY = "v1" + "_supervised"

DECISION_CLASSES = (
    "positive_single",
    "positive_multi",
    "nil_bare_scheme_or_award",
    "nil_non_funder_boilerplate",
    "nil_org_absent_from_ror",
    "nil_unresolvable_homonym",
)


def _atomic_write_json(path: str, payload: object) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def _atomic_write_json_gz(path: str, payload: object) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with gzip.open(tmp, "wt", encoding="utf-8") as gz:
        json.dump(payload, gz, ensure_ascii=False)
    os.replace(tmp, path)


def _read_json_auto(path: str) -> dict:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _unpack_wild_row(row: dict) -> tuple[dict, int, str, str, dict]:
    """Return `(record, focal_idx, richest_mode, stratum, wild_meta)` from a wild JSONL row."""
    rec = row["record"] if isinstance(row.get("record"), dict) and "assertions" not in row else row
    focal_idx = int(row.get("focal_idx", 0))
    wild_meta = row.get("wild_meta") if isinstance(row.get("wild_meta"), dict) else {}
    richest_mode = row.get("richest_mode") or wild_meta.get("richest_mode") or best_available_mode(rec, focal_idx=focal_idx)
    stratum = str(row.get("stratum") or wild_meta.get("stratum") or "").strip()
    return rec, focal_idx, richest_mode, stratum, wild_meta


def _safe_mode_query(
    rec: dict,
    focal_idx: int,
    mode: str,
    blocked_fundrefs: frozenset[str],
) -> str:
    qt = serialize_mode_query(rec, focal_idx, mode, blocked_fundrefs)
    if qt:
        return qt
    assertions = rec.get("assertions") or []
    if 0 <= focal_idx < len(assertions):
        fn = " ".join(str(assertions[focal_idx].get("funder_name") or "").split())
        if fn:
            return f"[TARGET] name: {fn}"
    return ""


def _dense_retrieve_hub(
    unique_queries: list[str],
    retriever_repo: str,
    device_str: str,
    batch_size: int = 128,
    top_k: int = 32,
) -> dict[str, list[str]]:
    """Load published Hub SentenceTransformer + ror_vectors.pt and retrieve top-k ROR IDs."""
    import torch
    from huggingface_hub import hf_hub_download
    from sentence_transformers import SentenceTransformer

    if not unique_queries:
        return {}

    ret = SentenceTransformer(retriever_repo, device=device_str)
    ret.max_seq_length = 384

    vec_path = hf_hub_download(retriever_repo, "ror_v2_16/ror_vectors.pt")
    vec_payload = torch.load(vec_path, map_location="cpu")
    ror_ids: list[str] = list(vec_payload["ror_ids"])
    if len(ror_ids) != EXPECTED_ROR_RECORD_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_ROR_RECORD_COUNT} ROR vectors in {retriever_repo}, got {len(ror_ids)}"
        )

    dev = torch.device(device_str)
    record_vecs = vec_payload["vectors"].to(device=dev, dtype=torch.float32)

    q_vecs = ret.encode(
        unique_queries,
        prompt_name="query",
        batch_size=batch_size,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )
    q_vecs = q_vecs.to(device=dev, dtype=torch.float32)

    k = min(top_k, len(ror_ids))
    dense_map: dict[str, list[str]] = {}
    with torch.no_grad():
        for start in range(0, len(unique_queries), batch_size):
            sim = q_vecs[start : start + batch_size] @ record_vecs.T
            _, top_idx = sim.topk(k, dim=1)
            for offset, idxs in enumerate(top_idx.cpu().tolist()):
                dense_map[unique_queries[start + offset]] = [ror_ids[j] for j in idxs]
    return dense_map


def _load_hub_set_model_module(set_model_repo: str):
    from huggingface_hub import hf_hub_download

    set_model_path = hf_hub_download(set_model_repo, "set_model.py")
    spec = importlib.util.spec_from_file_location("hub_set_model_dynamic", set_model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import set_model.py from {set_model_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _score_set_matcher(
    matcher,
    items: list[tuple[str, list[str]]],
    batch_size: int,
    batch_tokens: int,
) -> tuple[list[dict], float]:
    """Run SetMatcher.probabilities once and return `{cands, probs, pred_rors}` per item."""
    threshold = float(matcher.cfg.get("threshold", 0.5))
    prob_rows = matcher.probabilities(items, batch_size=batch_size, batch_tokens=batch_tokens)
    out: list[dict] = []
    for (_, cands), prob_pairs in zip(items, prob_rows):
        probs = [round(float(p), 6) for _, p in prob_pairs]
        pred_rors = [cid for cid, p in prob_pairs if float(p) >= threshold]
        out.append({
            "cands": list(cands),
            "probs": probs,
            "pred_rors": pred_rors,
        })
    return out, threshold


def _dense_retrieve_local(
    unique_queries: list[str],
    retriever_dir: str,
    device_str: str,
    batch_size: int = 128,
    top_k: int = 32,
) -> dict[str, list[str]]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    from funder_set_point.stage1_retriever import _dense_search_unique_queries

    if not unique_queries:
        return {}

    model_dir = os.path.join(retriever_dir, "model")
    vectors_path = os.path.join(retriever_dir, "ror_vectors.pt")
    cfg_path = os.path.join(model_dir, "retriever_config.json")
    query_max_tokens = 384
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            query_max_tokens = int(json.load(f).get("query_max_tokens", 384))

    dev = torch.device(device_str)
    tok = AutoTokenizer.from_pretrained(model_dir)
    hf_model = AutoModel.from_pretrained(model_dir)
    hf_model = (hf_model.half() if dev.type == "cuda" else hf_model.float()).to(dev).eval()

    vec_blob = torch.load(vectors_path, map_location="cpu")
    vec_ror_ids: list[str] = list(vec_blob["ror_ids"])
    vectors = vec_blob["vectors"].to(dev, dtype=torch.float16 if dev.type == "cuda" else torch.float32)

    return _dense_search_unique_queries(
        unique_queries=unique_queries,
        hf_model=hf_model,
        tokenizer=tok,
        vectors=vectors,
        ror_ids=vec_ror_ids,
        query_max_tokens=query_max_tokens,
        batch_size=batch_size,
        top_k_dense=top_k,
        device=dev,
    )


def _local_run_paths_exist(run_dir: str | None) -> tuple[bool, str, str]:
    if not run_dir:
        return False, "", ""
    ret_dir = os.path.join(run_dir, "stage1", "retriever")
    model_dir = os.path.join(run_dir, "stage2_final", "final_model")
    ok = (
        os.path.isdir(os.path.join(ret_dir, "model"))
        and os.path.isfile(os.path.join(ret_dir, "ror_vectors.pt"))
        and os.path.isdir(model_dir)
    )
    return ok, ret_dir, model_dir


def _resolve_device(device_arg: str | None) -> str:
    if device_arg:
        return device_arg
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _empty_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _infer_local_run(
    run_dir: str | None,
    *,
    prepared: list[dict],
    unique_queries_ordered: list[str],
    cand_gen: ModeIsolatedCandidateGenerator,
    blocked: frozenset[str],
    card_texts: dict[str, str] | None,
    device_str: str,
    args: argparse.Namespace,
) -> tuple[bool, list[dict] | None, float | None, dict | None, dict[str, str] | None]:
    """Run Stage 1 dense retrieval + Stage 2 LocalSetMatcher for a local run directory."""
    available, ret_dir, model_dir = _local_run_paths_exist(run_dir)
    if not available:
        return False, None, None, None, card_texts

    dense_map = _dense_retrieve_local(
        unique_queries=unique_queries_ordered,
        retriever_dir=ret_dir,
        device_str=device_str,
        batch_size=args.retriever_batch_size,
        top_k=args.dense_k,
    )
    items: list[tuple[str, list[str]]] = []
    for item in prepared:
        for mode_name, q_key in (("funder_string", "query_mode1"), (item["richest_mode"], "query_richest")):
            q_text = item[q_key]
            cands, _ = cand_gen.merge_and_shuffle_candidates(
                item["rec"],
                item["focal_idx"],
                mode_name,
                dense_ror_ids=dense_map.get(q_text, ()),
                dense_k=args.dense_k,
                cap=args.cap,
                seed=args.seed,
                shuffle=True,
            )
            items.append((q_text, cands))

    if card_texts is None:
        card_texts = build_card_texts(cand_gen.ror_by_id, blocked)
    matcher = LocalSetMatcher(model_dir, card_texts, device=device_str)
    calibration = matcher.cfg.get("calibration")
    scored, threshold = _score_set_matcher(
        matcher,
        items,
        batch_size=args.batch_size,
        batch_tokens=args.batch_tokens,
    )
    del matcher
    _empty_cuda_cache()
    return True, scored, threshold, calibration, card_texts


def _infer_fast_model(
    fast_model: str | None,
    *,
    prepared: list[dict],
    unique_queries_ordered: list[str],
    cand_gen: ModeIsolatedCandidateGenerator,
    blocked: frozenset[str],
    card_texts: dict[str, str] | None,
    device_str: str,
    args: argparse.Namespace,
) -> tuple[bool, list[dict] | None, float | None, dict | None, dict | None, dict | None, dict[str, str] | None]:
    """Run end-to-end FunderFastEngine inference across Mode 1 and richest mode for all wild works."""
    if not fast_model:
        return False, None, None, None, None, None, card_texts

    import torch

    from funder_set_point.fast_bundle import FunderFastEngine

    t_fast = time.perf_counter()
    if card_texts is None:
        card_texts = build_card_texts(cand_gen.ror_by_id, blocked)
    records_dir = os.path.join(args.root_dir, "data", "ror_records")
    engine = FunderFastEngine.from_pretrained(
        fast_model,
        records=cand_gen.gen.records,
        records_dir=records_dir,
        card_texts=card_texts,
        gen=cand_gen.gen,
        device=device_str,
        fast_cache=getattr(args, "fast_cache", None),
        quantize_index=bool(getattr(args, "quantize_index", False)),
    )

    fast_q_enc, fast_dense_list = engine.encode_and_retrieve(
        unique_queries_ordered,
        k=args.dense_k,
        batch_size=args.retriever_batch_size,
    )
    q_to_qi = {q: i for i, q in enumerate(unique_queries_ordered)}
    dense_map = {q: hits for q, hits in zip(unique_queries_ordered, fast_dense_list, strict=True)}

    raw_items: list[tuple[str, str, list[str], list[str]]] = []
    for item in prepared:
        for mode_name, q_key in (("funder_string", "query_mode1"), (item["richest_mode"], "query_richest")):
            q_text = item[q_key]
            d_hits = dense_map.get(q_text, [])
            if q_text:
                cands, _ = cand_gen.merge_and_shuffle_candidates(
                    item["rec"],
                    item["focal_idx"],
                    mode_name,
                    dense_ror_ids=d_hits,
                    dense_k=args.dense_k,
                    cap=args.cap,
                    seed=args.seed,
                    shuffle=True,
                )
            else:
                cands = []
            raw_items.append((q_text, mode_name, d_hits, cands))

    scored: list[dict] = [{"cands": [], "probs": [], "pred_rors": []} for _ in raw_items]
    active_pos = [i for i, (qt, _, _, _) in enumerate(raw_items) if qt]
    m4_queries = 0
    m8_queries = 0
    total_sl = 0
    short_w = int(engine.router.policy.short_width)
    wide_w = int(engine.router.policy.width)

    if active_pos:
        qi_list = [q_to_qi[raw_items[i][0]] for i in active_pos]
        sliced_enc = {
            k: v.index_select(0, torch.as_tensor(qi_list, dtype=torch.long, device=v.device))
            for k, v in fast_q_enc.items()
        }
        fast_out = engine.score_precomputed_pools(
            [raw_items[i][0] for i in active_pos],
            [raw_items[i][2] for i in active_pos],
            [raw_items[i][3] for i in active_pos],
            [raw_items[i][1] for i in active_pos],
            query_enc=sliced_enc,
            batch_size=args.batch_size,
            batch_tokens=args.batch_tokens,
            return_full_48=True,
            seed=args.seed,
        )
        for pos, res in zip(active_pos, fast_out, strict=True):
            cands = raw_items[pos][3]
            scored[pos] = {
                "cands": list(cands),
                "probs": [round(float(p), 6) for p in res["full_probs"]],
                "pred_rors": list(res["ror_ids"]),
            }
            w = int(res["width"])
            if w == 4 or (short_w != wide_w and w == short_w):
                m4_queries += 1
            elif w == 8 or (w == wide_w and w > 0):
                m8_queries += 1
            total_sl += len(res["shortlist"])

    n_q = len(active_pos)
    elapsed = max(time.perf_counter() - t_fast, 1e-9)
    telemetry = {
        "n_queries": n_q,
        "m4_queries": m4_queries,
        "m8_queries": m8_queries,
        "m4_fraction": round(m4_queries / n_q, 6) if n_q else 0.0,
        "mean_shortlist_width": round(total_sl / n_q, 4) if n_q else 0.0,
        "elapsed_seconds": round(elapsed, 4),
        "queries_per_second": round(n_q / elapsed, 2) if n_q else 0.0,
    }
    threshold = float(engine.reviewer.cfg.get("threshold", engine.router.policy.threshold))
    calibration = engine.reviewer.cfg.get("calibration")
    calibration_by_mode = engine.reviewer.cfg.get("calibration_by_mode")
    del engine
    _empty_cuda_cache()
    return True, scored, threshold, calibration, calibration_by_mode, telemetry, card_texts


def _resolve_wild_jsonl(args: argparse.Namespace) -> str:
    if getattr(args, "wild_jsonl", None):
        return str(args.wild_jsonl)
    for rel in ("data/benchmarks/wild_400_works.jsonl", "data/wild_eval/wild_400_works.jsonl"):
        cand = os.path.join(args.root_dir, rel)
        if os.path.isfile(cand):
            args.wild_jsonl = cand
            return cand
    default_p = os.path.join(args.root_dir, "data", "benchmarks", "wild_400_works.jsonl")
    args.wild_jsonl = default_p
    return default_p


def run_infer(args: argparse.Namespace) -> dict:
    """Run published Hub retriever + set model (plus optional local baselines/candidates) on wild_400_works.jsonl."""
    t0 = time.time()
    device_str = _resolve_device(args.device)

    wild_rows = read_jsonl_auto(_resolve_wild_jsonl(args))
    blocked = load_all_blocked_fundref_ids(args.root_dir)
    cand_gen = ModeIsolatedCandidateGenerator(args.root_dir, blocked_fundrefs=blocked)
    cand_gen.gen.blocked_fundrefs = blocked

    prepared: list[dict] = []
    unique_queries_ordered: list[str] = []
    seen_q: set[str] = set()

    for row in wild_rows:
        rec, focal_idx, richest_mode, stratum, _ = _unpack_wild_row(row)
        q_mode1 = _safe_mode_query(rec, focal_idx, "funder_string", blocked)
        q_richest = _safe_mode_query(rec, focal_idx, richest_mode, blocked)
        for q in (q_mode1, q_richest):
            if q and q not in seen_q:
                seen_q.add(q)
                unique_queries_ordered.append(q)
        prepared.append({
            "rec": rec,
            "record_id": str(rec.get("record_id") or ""),
            "focal_idx": focal_idx,
            "stratum": stratum,
            "richest_mode": richest_mode,
            "query_mode1": q_mode1,
            "query_richest": q_richest,
        })

    dense_hub = _dense_retrieve_hub(
        unique_queries=unique_queries_ordered,
        retriever_repo=args.retriever_repo,
        device_str=device_str,
        batch_size=args.retriever_batch_size,
        top_k=args.dense_k,
    )

    hub_items: list[tuple[str, list[str]]] = []
    for item in prepared:
        for mode_name, q_key in (("funder_string", "query_mode1"), (item["richest_mode"], "query_richest")):
            q_text = item[q_key]
            cands, _ = cand_gen.merge_and_shuffle_candidates(
                item["rec"],
                item["focal_idx"],
                mode_name,
                dense_ror_ids=dense_hub.get(q_text, ()),
                dense_k=args.dense_k,
                cap=args.cap,
                seed=args.seed,
                shuffle=True,
            )
            hub_items.append((q_text, cands))

    hub_mod = _load_hub_set_model_module(args.set_model_repo)
    matcher_hub = hub_mod.SetMatcher.from_pretrained(args.set_model_repo, device=device_str)

    smoke_q = hub_mod.format_query(
        "National Science Foundation",
        award_ids=["2101234"],
        work_countries=["US"],
    )
    smoke_cands = ["https://ror.org/021nxhr62", "https://ror.org/01cwqze88"]
    smoke_preds = matcher_hub.predict([(smoke_q, smoke_cands)])
    if not (
        isinstance(smoke_preds, list)
        and len(smoke_preds) == 1
        and any(rid == "https://ror.org/021nxhr62" for rid, _ in smoke_preds[0])
    ):
        raise RuntimeError(f"Hub standalone smoke test failed: query={smoke_q!r}, preds={smoke_preds!r}")

    hub_scored, hub_threshold = _score_set_matcher(
        matcher_hub,
        hub_items,
        batch_size=args.batch_size,
        batch_tokens=args.batch_tokens,
    )

    del matcher_hub
    _empty_cuda_cache()

    card_texts: dict[str, str] | None = None
    baseline_run_dir = getattr(args, "baseline_run_dir", None)
    base_available, base_scored, base_threshold, base_calibration, card_texts = _infer_local_run(
        baseline_run_dir,
        prepared=prepared,
        unique_queries_ordered=unique_queries_ordered,
        cand_gen=cand_gen,
        blocked=blocked,
        card_texts=card_texts,
        device_str=device_str,
        args=args,
    )

    cand_run_dir = getattr(args, "candidate_run_dir", None)
    cand_name = str(getattr(args, "candidate_name", None) or "candidate_model")
    cand_available, cand_scored, cand_threshold, cand_calibration, card_texts = _infer_local_run(
        cand_run_dir,
        prepared=prepared,
        unique_queries_ordered=unique_queries_ordered,
        cand_gen=cand_gen,
        blocked=blocked,
        card_texts=card_texts,
        device_str=device_str,
        args=args,
    )

    fast_model = getattr(args, "fast_model", None)
    fast_name = str(getattr(args, "fast_name", None) or "fast_model")
    (
        fast_available,
        fast_scored,
        fast_threshold,
        fast_calibration,
        fast_calibration_by_mode,
        fast_telemetry,
        card_texts,
    ) = _infer_fast_model(
        fast_model,
        prepared=prepared,
        unique_queries_ordered=unique_queries_ordered,
        cand_gen=cand_gen,
        blocked=blocked,
        card_texts=card_texts,
        device_str=device_str,
        args=args,
    )

    records_out: list[dict] = []
    for idx, item in enumerate(prepared):
        rec_out = {
            "record_id": item["record_id"],
            "focal_idx": item["focal_idx"],
            "stratum": item["stratum"],
            "richest_mode": item["richest_mode"],
            "query_mode1": item["query_mode1"],
            "query_richest": item["query_richest"],
            "hub_model": {
                "mode1": hub_scored[2 * idx],
                "richest": hub_scored[2 * idx + 1],
            },
            "baseline_model": (
                {
                    "mode1": base_scored[2 * idx],
                    "richest": base_scored[2 * idx + 1],
                }
                if base_scored is not None
                else None
            ),
        }
        if cand_available and cand_scored is not None:
            rec_out[cand_name] = {
                "mode1": cand_scored[2 * idx],
                "richest": cand_scored[2 * idx + 1],
            }
        if fast_available and fast_scored is not None:
            rec_out[fast_name] = {
                "mode1": fast_scored[2 * idx],
                "richest": fast_scored[2 * idx + 1],
            }
        records_out.append(rec_out)

    payload = {
        "metadata": {
            "wild_jsonl": args.wild_jsonl,
            "n_records": len(records_out),
            "n_unique_queries": len(unique_queries_ordered),
            "device": device_str,
            "retriever_repo": args.retriever_repo,
            "set_model_repo": args.set_model_repo,
            "ror_vector_count": EXPECTED_ROR_RECORD_COUNT,
            "hub_threshold": hub_threshold,
            "hub_standalone_smoke_ok": True,
            "hub_standalone_smoke": {
                "query": smoke_q,
                "cands": smoke_cands,
                "preds": smoke_preds[0],
            },
            "baseline_run_dir": baseline_run_dir,
            "baseline_available": base_available,
            "baseline_threshold": base_threshold,
            "baseline_calibration": base_calibration,
            "candidate_run_dir": cand_run_dir,
            "candidate_name": cand_name,
            "candidate_available": cand_available,
            "candidate_threshold": cand_threshold,
            "candidate_calibration": cand_calibration,
            "fast_model": fast_model,
            "fast_name": fast_name,
            "fast_available": fast_available,
            "fast_threshold": fast_threshold,
            "fast_calibration": fast_calibration,
            "fast_calibration_by_mode": fast_calibration_by_mode,
            "fast_router_telemetry": fast_telemetry,
            "dense_k": args.dense_k,
            "cap": args.cap,
            "seed": args.seed,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "records": records_out,
    }
    _atomic_write_json_gz(args.out_json_gz, payload)
    print(
        f"[wild_eval infer] Wrote {len(records_out)} predictions to {args.out_json_gz} "
        f"(baseline_available={base_available}, candidate={cand_name}:{cand_available}, "
        f"fast={fast_name}:{fast_available}, elapsed={payload['metadata']['elapsed_seconds']}s)"
    )
    return payload


# ---------------------------------------------------------------------------
# Subcommand: build_queue
# ---------------------------------------------------------------------------


def _extract_cand_prob_pairs(block: dict | None) -> list[tuple[str, float]]:
    if not block:
        return []
    cands = block.get("cands") or []
    probs = block.get("probs") or []
    if cands and probs and len(cands) == len(probs):
        return [(str(c), float(p)) for c, p in zip(cands, probs)]
    if probs and isinstance(probs[0], (list, tuple)) and len(probs[0]) >= 2:
        return [(str(p[0]), float(p[1])) for p in probs]
    return [(str(c), 0.0) for c in cands]


def _top_k_by_prob(block: dict | None, k: int = 5) -> list[str]:
    pairs = _extract_cand_prob_pairs(block)
    pairs.sort(key=lambda x: (-x[1], x[0]))
    return [cid for cid, _ in pairs[:k]]


def _index_prediction_rows(pred_payload: dict) -> tuple[dict[tuple[str, int], dict], list[dict]]:
    rows = pred_payload.get("records") if isinstance(pred_payload, dict) else pred_payload
    rows = list(rows or [])
    by_key: dict[tuple[str, int], dict] = {}
    for r in rows:
        by_key[(str(r["record_id"]), int(r.get("focal_idx", 0)))] = r
    return by_key, rows


def _stratified_subsample(
    items: list[dict],
    target_n: int,
    seed: int | str,
) -> list[dict]:
    """Select `target_n` items proportionally across `stratum` using largest-remainder allocation."""
    if target_n <= 0 or not items:
        return []
    if len(items) <= target_n:
        return list(items)

    by_stratum: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_stratum[str(it.get("stratum") or "unknown")].append(it)

    total = len(items)
    exact = {s: (target_n * len(grp)) / total for s, grp in by_stratum.items()}
    alloc = {s: int(v) for s, v in exact.items()}
    rem = target_n - sum(alloc.values())
    if rem > 0:
        remainders = sorted(
            by_stratum.keys(),
            key=lambda s: (-(exact[s] - alloc[s]), s),
        )
        for s in remainders[:rem]:
            alloc[s] += 1

    chosen_qids: set[str] = set()
    for s, grp in sorted(by_stratum.items()):
        k = alloc[s]
        if k <= 0:
            continue
        ranked = sorted(
            grp,
            key=lambda it: hashlib.sha256(f"{seed}:{s}:{it['queue_id']}".encode("utf-8")).hexdigest(),
        )
        for it in ranked[:k]:
            chosen_qids.add(it["queue_id"])

    return [it for it in items if it["queue_id"] in chosen_qids]


def _get_hub_block(prow: dict) -> dict:
    return prow.get("hub_model") or prow.get(_LEGACY_HUB_KEY) or {}


def _get_baseline_block(prow: dict) -> dict | None:
    blk = prow.get("baseline_model")
    if isinstance(blk, dict) and blk.get("richest"):
        return blk
    legacy = prow.get(_LEGACY_BASELINE_KEY)
    if isinstance(legacy, dict) and legacy.get("richest"):
        return legacy
    return None


def build_queue(args: argparse.Namespace) -> dict:
    """Build blind pooled 48-candidate evaluation queue and stratified dual-pass subsample."""
    wild_rows = read_jsonl_auto(_resolve_wild_jsonl(args))
    pred_payload = _read_json_auto(args.predictions_json)
    pred_by_key, pred_list = _index_prediction_rows(pred_payload)

    blocked = load_all_blocked_fundref_ids(args.root_dir)
    cand_gen = ModeIsolatedCandidateGenerator(args.root_dir, blocked_fundrefs=blocked)
    cand_gen.gen.blocked_fundrefs = blocked
    ror_by_id = cand_gen.ror_by_id
    active_ids = cand_gen.active_ids
    withdrawn = cand_gen.withdrawn

    cap = int(args.cap)
    queue_items: list[dict] = []

    for idx, row in enumerate(wild_rows):
        rec, focal_idx, richest_mode, stratum, wild_meta = _unpack_wild_row(row)
        record_id = str(rec.get("record_id") or f"wild_rec_{idx:04d}")
        prow = pred_by_key.get((record_id, focal_idx))
        if prow is None and idx < len(pred_list):
            prow = pred_list[idx]
        if prow is None:
            raise KeyError(f"Missing prediction row for ({record_id!r}, {focal_idx})")

        san_rec, san_idx = sanitize_record_for_mode(rec, focal_idx, richest_mode, blocked_fundrefs=blocked)
        focal_assn = san_rec["assertions"][san_idx]
        focal_assn["asserted_funder_ids"] = []
        focal_assn["ror_labels"] = {"status": "unassigned"}

        pool: list[str] = []
        seen: set[str] = set()

        def _add_candidates(raw_ids) -> None:
            for raw in raw_ids or ():
                if len(pool) >= cap:
                    return
                rr = resolve_ror(raw, active_ids, withdrawn)
                if rr and rr in ror_by_id and rr not in seen:
                    seen.add(rr)
                    pool.append(rr)

        hub_block = _get_hub_block(prow)
        base_block = _get_baseline_block(prow) or {}

        for model_blk in (hub_block, base_block):
            for mode_key in ("mode1", "richest"):
                mblk = model_blk.get(mode_key) if isinstance(model_blk, dict) else None
                if not mblk:
                    continue
                _add_candidates(mblk.get("pred_rors") or [])
                _add_candidates(_top_k_by_prob(mblk, k=5))

        pub_raw = (
            wild_meta.get("publisher_resolved_ror_ids_raw")
            if "publisher_resolved_ror_ids_raw" in wild_meta
            else (row.get("publisher_resolved_ror_ids_raw") or [])
        )
        _add_candidates(pub_raw)

        if len(pool) < cap:
            lex_rows = cand_gen.gen.generate_candidates(
                san_rec,
                san_idx,
                cap=32,
                include_existing_label_hints=False,
            )
            _add_candidates(r["ror_id"] for r in lex_rows)

        if len(pool) < cap:
            hub_cands = (hub_block.get("richest") or {}).get("cands") or []
            base_cands = (base_block.get("richest") or {}).get("cands") or []
            rr_cands = [
                cid
                for pair in itertools.zip_longest(hub_cands, base_cands)
                for cid in pair
                if cid is not None
            ]
            _add_candidates(rr_cands)

        shuffled_cands = sorted(
            pool[:cap],
            key=lambda rid: hashlib.sha256(
                f"wild_pool:{record_id}:{focal_idx}:{rid}".encode("utf-8")
            ).hexdigest(),
        )

        queue_items.append({
            "queue_id": f"wild:{idx:04d}",
            "record_id": record_id,
            "focal_idx": san_idx,
            "orig_focal_idx": focal_idx,
            "stratum": stratum,
            "mode": richest_mode,
            "record": san_rec,
            "candidate_ids": shuffled_cands,
        })

    os.makedirs(os.path.dirname(os.path.abspath(args.out_queue)), exist_ok=True)
    with open(args.out_queue, "w", encoding="utf-8") as f:
        for item in queue_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    perm1_items = _stratified_subsample(queue_items, target_n=args.perm1_size, seed=args.perm1_seed)
    if args.out_perm1_queue:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_perm1_queue)), exist_ok=True)
        with open(args.out_perm1_queue, "w", encoding="utf-8") as f:
            for item in perm1_items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "n_queue": len(queue_items),
        "n_perm1_queue": len(perm1_items),
        "perm1_strata": dict(Counter(it["stratum"] for it in perm1_items)),
        "out_queue": args.out_queue,
        "out_perm1_queue": args.out_perm1_queue,
    }
    print(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Subcommand: score
# ---------------------------------------------------------------------------


def _load_seen_train_rors(
    root_dir: str,
    active_ids: set[str],
    withdrawn: dict[str, str | None],
    train_focal_jsonl: str | None = None,
    extra_seen_rors_json: str | None = None,
) -> set[str]:
    """Collect all ROR IDs seen as positives in training splits."""
    seen: set[str] = set()
    tf_path = train_focal_jsonl or os.path.join(root_dir, "data", "splits", "train_focal_assertions.jsonl.gz")
    if tf_path and os.path.exists(tf_path):
        for row in read_jsonl_auto(tf_path):
            for field in ("named_ror_ids", "ror_ids_target_only"):
                for rr in _resolve_dedup_rors(row.get(field) or [], active_ids, withdrawn):
                    seen.add(rr)
    if extra_seen_rors_json and os.path.exists(extra_seen_rors_json):
        with open(extra_seen_rors_json, encoding="utf-8") as f:
            data = json.load(f)
        raw_list = data if isinstance(data, list) else (data.get("seen_ror_ids") or [])
        for rr in _resolve_dedup_rors(raw_list, active_ids, withdrawn):
            seen.add(rr)
    return seen


def _make_scored_row(
    *,
    queue_id: str,
    record_id: str,
    gold_set: set[str],
    pred_set: set[str],
    cand_set: set[str],
    cands: list[str],
    probs: list[float],
    extra: dict | None = None,
) -> dict:
    row = {
        "queue_id": queue_id,
        "record_id": record_id,
        "cluster_id": record_id,
        "gold_set": gold_set,
        "pred_set": pred_set,
        "cand_set": cand_set,
        "cands": cands,
        "probs": probs,
    }
    if extra:
        row.update(extra)
    return row


def _eval_systems_on_subset(
    items: list[dict],
    system_keys: list[str],
    n_boot: int,
    seed: int,
    with_ci: bool = False,
) -> dict:
    if not items:
        return {"n_items": 0}
    out: dict = {"n_items": len(items)}
    for sk in system_keys:
        rows = [it["systems"][sk] for it in items if sk in it["systems"]]
        if not rows:
            continue
        metrics = compute_slice_metrics(rows)
        if with_ci and len(rows) >= 2:
            metrics["bootstrap_ci95"] = compute_cluster_bootstrap_ci(rows, n_boot=n_boot, seed=seed)
        out[sk] = metrics
    return out


def _paired_comparison_block(
    items: list[dict],
    sys_a: str,
    sys_b: str,
    n_boot: int,
    seed: int,
) -> dict:
    pairs = []
    for it in items:
        ra = it["systems"].get(sys_a)
        rb = it["systems"].get(sys_b)
        if ra is None or rb is None:
            continue
        pairs.append({
            "record_id": it["record_id"],
            "cluster_id": it["record_id"],
            "gold_set": ra["gold_set"],
            "pred_set_a": ra["pred_set"],
            "pred_set_b": rb["pred_set"],
        })
    if not pairs:
        return {"n_paired_queries": 0}
    return compare_paired_slice(pairs, n_boot=n_boot, seed=seed)


def _compute_stage1_pool_recall(rows: list[dict]) -> dict:
    pos_rows = [r for r in rows if r["gold_set"]]
    if not pos_rows:
        return {"n_positive": 0, "n_gold_links": 0, "micro_link_recall": None, "all_gold_in_pool": None}
    tot_links = sum(len(r["gold_set"]) for r in pos_rows)
    hits = sum(len(r["gold_set"] & r["cand_set"]) for r in pos_rows)
    all_in = sum(1 for r in pos_rows if r["gold_set"].issubset(r["cand_set"]))
    return {
        "n_positive": len(pos_rows),
        "n_gold_links": tot_links,
        "hits": hits,
        "micro_link_recall": round(hits / tot_links, 6) if tot_links > 0 else None,
        "all_gold_in_pool": round(all_in / len(pos_rows), 6),
    }


def _compute_perm_agreement(
    gold_by_qid: dict[str, dict],
    perm1_rows: list[dict],
    item_meta_by_qid: dict[str, dict],
    active_ids: set[str],
    withdrawn: dict[str, str | None],
    ror_by_id: dict[str, dict],
) -> dict:
    paired = 0
    exact_richest = 0
    exact_mode1 = 0
    dc_agree = 0
    tp_links = 0
    a_links = 0
    b_links = 0
    disagreements = []

    for r1 in perm1_rows:
        qid = str(r1["queue_id"])
        r0 = gold_by_qid.get(qid)
        if not r0 or "annotation" not in r0 or "annotation" not in r1:
            continue
        ann0 = r0["annotation"]
        ann1 = r1["annotation"]
        g0 = {x for x in _resolve_dedup_rors(ann0.get("ror_ids") or [], active_ids, withdrawn) if x in ror_by_id}
        g1 = {x for x in _resolve_dedup_rors(ann1.get("ror_ids") or [], active_ids, withdrawn) if x in ror_by_id}
        raw_t0 = ann0.get("ror_ids_target_only")
        raw_t1 = ann1.get("ror_ids_target_only")
        t0 = {
            x
            for x in _resolve_dedup_rors(
                ann0.get("ror_ids") or [] if raw_t0 is None else raw_t0, active_ids, withdrawn
            )
            if x in ror_by_id
        }
        t1 = {
            x
            for x in _resolve_dedup_rors(
                ann1.get("ror_ids") or [] if raw_t1 is None else raw_t1, active_ids, withdrawn
            )
            if x in ror_by_id
        }
        dc0 = ann0.get("decision_class")
        dc1 = ann1.get("decision_class")

        paired += 1
        if g0 == g1:
            exact_richest += 1
        else:
            meta = item_meta_by_qid.get(qid, {})
            disagreements.append({
                "queue_id": qid,
                "record_id": meta.get("record_id"),
                "funder_name": meta.get("funder_name"),
                "perm0_rors": sorted(g0),
                "perm1_rors": sorted(g1),
                "perm0_decision_class": dc0,
                "perm1_decision_class": dc1,
            })
        if t0 == t1:
            exact_mode1 += 1
        if dc0 == dc1:
            dc_agree += 1
        tp_links += len(g0 & g1)
        a_links += len(g0)
        b_links += len(g1)

    if paired == 0:
        return {"n_paired": 0}

    link_f1 = (2.0 * tp_links / (a_links + b_links)) if (a_links + b_links) > 0 else 1.0
    return {
        "n_paired": paired,
        "exact_set_match": round(exact_richest / paired, 6),
        "mode1_exact_set_match": round(exact_mode1 / paired, 6),
        "decision_class_agreement": round(dc_agree / paired, 6),
        "link_level_f1": round(link_f1, 6),
        "tp_links": tp_links,
        "perm0_links": a_links,
        "perm1_links": b_links,
        "disagreements": disagreements,
    }


def _resolve_publisher_rors(raw_list, active_ids: set[str], withdrawn: dict[str, str | None]) -> set[str]:
    out: set[str] = set()
    for r in raw_list or ():
        if not r:
            continue
        rr = resolve_ror(str(r), active_ids, withdrawn)
        out.add(rr if rr else str(r).strip())
    return out


def _ror_names_map(rors: set[str] | list[str], ror_by_id: dict[str, dict]) -> list[dict]:
    return [
        {"ror_id": r, "name": (ror_by_id.get(r) or {}).get("name")}
        for r in sorted(rors)
    ]


def _populate_model_system_rows(
    systems_rich: dict[str, dict],
    systems_mode1: dict[str, dict],
    model_key: str,
    block: dict,
    *,
    queue_id: str,
    record_id: str,
    gold_richest: set[str],
    gold_mode1: set[str],
) -> None:
    rich = block.get("richest") or {}
    m1 = block.get("mode1") or {}
    systems_rich[model_key] = _make_scored_row(
        queue_id=queue_id,
        record_id=record_id,
        gold_set=gold_richest,
        pred_set=set(rich.get("pred_rors") or []),
        cand_set=set(rich.get("cands") or []),
        cands=list(rich.get("cands") or []),
        probs=[float(p) for p in (rich.get("probs") or [])],
    )
    systems_mode1[model_key] = _make_scored_row(
        queue_id=queue_id,
        record_id=record_id,
        gold_set=gold_mode1,
        pred_set=set(m1.get("pred_rors") or []),
        cand_set=set(m1.get("cands") or []),
        cands=list(m1.get("cands") or []),
        probs=[float(p) for p in (m1.get("probs") or [])],
    )


def _classify_set_error(gold: set[str], pred: set[str]) -> str:
    if not gold and pred:
        return "false_positive_on_nil"
    if gold and not pred:
        return "false_negative_total_miss"
    if gold.issubset(pred):
        return "false_positive_extra_ror"
    if pred.issubset(gold):
        return "false_negative_partial_miss"
    return "set_mismatch_both_fp_and_fn"


def _build_error_entry(
    it: dict,
    pred_set: set[str],
    cand_set: set[str],
    pub_raw_set: set[str],
    ror_by_id: dict[str, dict],
) -> dict:
    gold = it["gold_richest"]
    return {
        "queue_id": it["queue_id"],
        "record_id": it["record_id"],
        "stratum": it["stratum"],
        "richest_mode": it["richest_mode"],
        "funder_name": it["funder_name"],
        "decision_class": it["decision_class"],
        "focal_has_publisher_id": it["focal_has_publisher_id"],
        "error_type": _classify_set_error(gold, pred_set),
        "gold_rors": _ror_names_map(gold, ror_by_id),
        "pred_rors": _ror_names_map(pred_set, ror_by_id),
        "publisher_raw": sorted(pub_raw_set),
        "all_gold_in_stage1_pool": gold.issubset(cand_set),
        "rationale": it["rationale"],
    }


def _net_new_yield_summary(unmatched_items: list[dict], model_key: str) -> dict:
    rows = [it["systems"][model_key] for it in unmatched_items if model_key in it["systems"]]
    return {
        "n_unmatched_items": len(unmatched_items),
        "n_gold_positive_items": sum(1 for r in rows if r["gold_set"]),
        "n_predicted_positive_items": sum(1 for r in rows if r["pred_set"]),
        "n_exact_matches_on_gold_positive": sum(
            1 for r in rows if r["gold_set"] and r["pred_set"] == r["gold_set"]
        ),
        "tp_links_recovered": sum(len(r["pred_set"] & r["gold_set"]) for r in rows),
        "pred_links_total": sum(len(r["pred_set"]) for r in rows),
        "gold_links_total": sum(len(r["gold_set"]) for r in rows),
    }


def _publisher_raw_corrections_summary(matched_items: list[dict], model_key: str) -> dict:
    return {
        "n_matched_items": len(matched_items),
        "publisher_raw_errors_fixed": sum(
            1
            for it in matched_items
            if model_key in it["systems"]
            and it["systems"]["publisher_raw"]["pred_set"] != it["gold_richest"]
            and it["systems"][model_key]["pred_set"] == it["gold_richest"]
        ),
        "regressions_from_publisher_raw": sum(
            1
            for it in matched_items
            if model_key in it["systems"]
            and it["systems"]["publisher_raw"]["pred_set"] == it["gold_richest"]
            and it["systems"][model_key]["pred_set"] != it["gold_richest"]
        ),
    }


def score_wild_eval(args: argparse.Namespace) -> dict:
    """Compute wild Crossref/DataCite evaluation scorecard across baseline, Hub, and optional candidate systems."""
    t0 = time.time()
    wild_rows = read_jsonl_auto(_resolve_wild_jsonl(args))
    pred_payload = _read_json_auto(args.predictions_json)
    pred_by_key, pred_list = _index_prediction_rows(pred_payload)

    gold_path = getattr(args, "gold_annotations", None) or getattr(args, "codex_out", None)
    perm1_path = getattr(args, "perm1_annotations", None) or getattr(args, "perm1_out", None)
    gold_rows = [r for r in read_jsonl_auto(gold_path) if "annotation" in r]
    gold_by_qid = {str(r["queue_id"]): r for r in gold_rows}

    ror_by_id, withdrawn = load_ror_registry(args.root_dir)
    active_ids = set(ror_by_id.keys())
    seen_train_rors = _load_seen_train_rors(
        args.root_dir,
        active_ids,
        withdrawn,
        train_focal_jsonl=args.train_focal_jsonl,
        extra_seen_rors_json=args.extra_seen_rors_json,
    )

    items: list[dict] = []
    missing_gold: list[str] = []
    has_baseline = False
    extra_sys_keys_set: set[str] = set()

    for idx, row in enumerate(wild_rows):
        qid = f"wild:{idx:04d}"
        crow = gold_by_qid.get(qid)
        if crow is None:
            missing_gold.append(qid)
            continue

        rec, focal_idx, richest_mode, stratum, wild_meta = _unpack_wild_row(row)
        record_id = str(rec.get("record_id") or f"wild_rec_{idx:04d}")
        assertions = rec.get("assertions") or []
        funder_name = (
            str(assertions[focal_idx].get("funder_name") or "")
            if 0 <= focal_idx < len(assertions)
            else ""
        )

        prow = pred_by_key.get((record_id, focal_idx))
        if prow is None and idx < len(pred_list):
            prow = pred_list[idx]
        if prow is None:
            raise KeyError(f"Missing prediction row for ({record_id!r}, {focal_idx})")

        ann = crow["annotation"]
        gold_richest = {
            x for x in _resolve_dedup_rors(ann.get("ror_ids") or [], active_ids, withdrawn) if x in ror_by_id
        }
        raw_t = ann.get("ror_ids_target_only")
        gold_mode1 = {
            x
            for x in _resolve_dedup_rors(
                (ann.get("ror_ids") or []) if raw_t is None else raw_t,
                active_ids,
                withdrawn,
            )
            if x in ror_by_id
        }

        pub_raw_list = (
            wild_meta.get("publisher_resolved_ror_ids_raw")
            if "publisher_resolved_ror_ids_raw" in wild_meta
            else (row.get("publisher_resolved_ror_ids_raw") or [])
        )
        pub_clean_list = (
            wild_meta.get("publisher_resolved_ror_ids_cleaned")
            if "publisher_resolved_ror_ids_cleaned" in wild_meta
            else (row.get("publisher_resolved_ror_ids_cleaned") or [])
        )
        pub_raw_set = _resolve_publisher_rors(pub_raw_list, active_ids, withdrawn)
        pub_clean_set = _resolve_publisher_rors(pub_clean_list, active_ids, withdrawn)

        focal_has_pub_id = (
            bool(wild_meta["focal_has_publisher_id"])
            if "focal_has_publisher_id" in wild_meta
            else bool(pub_raw_set)
        )

        systems_rich: dict[str, dict] = {
            "publisher_raw": _make_scored_row(
                queue_id=qid,
                record_id=record_id,
                gold_set=gold_richest,
                pred_set=pub_raw_set,
                cand_set=set(pub_raw_set),
                cands=[],
                probs=[],
            ),
            "publisher_cleaned": _make_scored_row(
                queue_id=qid,
                record_id=record_id,
                gold_set=gold_richest,
                pred_set=pub_clean_set,
                cand_set=set(pub_clean_set),
                cands=[],
                probs=[],
            ),
        }
        systems_mode1: dict[str, dict] = {}

        _populate_model_system_rows(
            systems_rich,
            systems_mode1,
            "hub_model",
            _get_hub_block(prow),
            queue_id=qid,
            record_id=record_id,
            gold_richest=gold_richest,
            gold_mode1=gold_mode1,
        )

        base_block = _get_baseline_block(prow)
        if base_block is not None:
            has_baseline = True
            _populate_model_system_rows(
                systems_rich,
                systems_mode1,
                "baseline_model",
                base_block,
                queue_id=qid,
                record_id=record_id,
                gold_richest=gold_richest,
                gold_mode1=gold_mode1,
            )

        for k, blk in prow.items():
            if k in ("hub_model", _LEGACY_HUB_KEY, "baseline_model", _LEGACY_BASELINE_KEY):
                continue
            if isinstance(blk, dict) and blk.get("richest"):
                extra_sys_keys_set.add(k)
                _populate_model_system_rows(
                    systems_rich,
                    systems_mode1,
                    k,
                    blk,
                    queue_id=qid,
                    record_id=record_id,
                    gold_richest=gold_richest,
                    gold_mode1=gold_mode1,
                )

        stratum_l = stratum.lower()
        src_l = f"{rec.get('source_track') or ''} {rec.get('source_name') or ''} {record_id}".lower()
        is_crossref = "crossref" in stratum_l or ("datacite" not in stratum_l and "crossref" in src_l)
        is_datacite = "datacite" in stratum_l or ("crossref" not in stratum_l and "datacite" in src_l)
        is_natural = "natural" in stratum_l
        is_unseen_surface = "unseen" in stratum_l

        has_unseen_gold_ror = bool(gold_richest) and any(r not in seen_train_rors for r in gold_richest)
        is_non_latin = _has_non_latin_script(funder_name)

        items.append({
            "queue_id": qid,
            "record_id": record_id,
            "focal_idx": focal_idx,
            "stratum": stratum,
            "richest_mode": richest_mode,
            "funder_name": funder_name,
            "decision_class": ann.get("decision_class"),
            "rationale": ann.get("rationale"),
            "gold_richest": gold_richest,
            "gold_mode1": gold_mode1,
            "focal_has_publisher_id": focal_has_pub_id,
            "is_crossref": is_crossref,
            "is_datacite": is_datacite,
            "is_natural": is_natural,
            "is_unseen_surface": is_unseen_surface,
            "has_unseen_gold_ror": has_unseen_gold_ror,
            "is_non_latin": is_non_latin,
            "systems": systems_rich,
            "systems_mode1": systems_mode1,
        })

    extra_sys_keys = sorted(extra_sys_keys_set)
    sys_order = ["publisher_raw", "publisher_cleaned"]
    if has_baseline:
        sys_order.append("baseline_model")
    sys_order.append("hub_model")
    sys_order.extend(extra_sys_keys)

    slice_preds = {
        "overall_400": lambda it: True,
        "crossref_200": lambda it: it["is_crossref"],
        "datacite_200": lambda it: it["is_datacite"],
        "natural_random_250": lambda it: it["is_natural"],
        "crossref_natural_125": lambda it: it["is_crossref"] and it["is_natural"],
        "datacite_natural_125": lambda it: it["is_datacite"] and it["is_natural"],
        "unseen_surface_150": lambda it: it["is_unseen_surface"],
        "crossref_unseen_surface_75": lambda it: it["is_crossref"] and it["is_unseen_surface"],
        "datacite_unseen_surface_75": lambda it: it["is_datacite"] and it["is_unseen_surface"],
        "publisher_unmatched": lambda it: not it["focal_has_publisher_id"],
        "publisher_matched": lambda it: it["focal_has_publisher_id"],
        "unseen_gold_ror": lambda it: it["has_unseen_gold_ror"],
        "non_latin_script": lambda it: it["is_non_latin"],
    }

    slices_out: dict[str, dict] = {}
    for sname, pred_fn in slice_preds.items():
        sub = [it for it in items if pred_fn(it)]
        with_ci = sname in (
            "overall_400",
            "crossref_200",
            "datacite_200",
            "natural_random_250",
            "unseen_surface_150",
            "publisher_unmatched",
            "publisher_matched",
        )
        s_block = _eval_systems_on_subset(sub, sys_order, n_boot=args.bootstrap, seed=args.seed, with_ci=with_ci)
        s_block["paired_tests"] = {
            "hub_model_vs_publisher_raw": _paired_comparison_block(
                sub, "publisher_raw", "hub_model", n_boot=args.bootstrap, seed=args.seed + 1
            ),
            "hub_model_vs_publisher_cleaned": _paired_comparison_block(
                sub, "publisher_cleaned", "hub_model", n_boot=args.bootstrap, seed=args.seed + 2
            ),
        }
        if has_baseline:
            s_block["paired_tests"]["hub_model_vs_baseline_model"] = _paired_comparison_block(
                sub, "baseline_model", "hub_model", n_boot=args.bootstrap, seed=args.seed + 3
            )
        for k_idx, k in enumerate(extra_sys_keys):
            seed_base = args.seed + 100 + k_idx * 4
            s_block["paired_tests"][f"{k}_vs_hub_model"] = _paired_comparison_block(
                sub, "hub_model", k, n_boot=args.bootstrap, seed=seed_base + 1
            )
            s_block["paired_tests"][f"{k}_vs_publisher_raw"] = _paired_comparison_block(
                sub, "publisher_raw", k, n_boot=args.bootstrap, seed=seed_base + 2
            )
            s_block["paired_tests"][f"{k}_vs_publisher_cleaned"] = _paired_comparison_block(
                sub, "publisher_cleaned", k, n_boot=args.bootstrap, seed=seed_base + 3
            )
            if has_baseline:
                s_block["paired_tests"][f"{k}_vs_baseline_model"] = _paired_comparison_block(
                    sub, "baseline_model", k, n_boot=args.bootstrap, seed=seed_base + 4
                )
        slices_out[sname] = s_block

    unmatched_items = [it for it in items if not it["focal_has_publisher_id"]]
    matched_items = [it for it in items if it["focal_has_publisher_id"]]
    for model_key in ["hub_model"] + extra_sys_keys:
        slices_out["publisher_unmatched"][f"{model_key}_net_new_yield"] = _net_new_yield_summary(
            unmatched_items, model_key
        )
        slices_out["publisher_matched"][f"{model_key}_vs_publisher_raw_corrections"] = (
            _publisher_raw_corrections_summary(matched_items, model_key)
        )

    seen_dcs = [dc for dc in DECISION_CLASSES] + sorted(
        {it["decision_class"] for it in items if it.get("decision_class") and it["decision_class"] not in DECISION_CLASSES}
    )
    by_decision_class = {}
    for dc in seen_dcs:
        sub = [it for it in items if it.get("decision_class") == dc]
        by_decision_class[dc] = _eval_systems_on_subset(
            sub, sys_order, n_boot=args.bootstrap, seed=args.seed + 10, with_ci=False
        )

    mode1_model_keys = (["baseline_model", "hub_model"] if has_baseline else ["hub_model"]) + extra_sys_keys
    mode1_systems_out = {}
    for sk in mode1_model_keys:
        m1_rows_target = [it["systems_mode1"][sk] for it in items if sk in it["systems_mode1"]]
        m1_rows_vs_rich = [
            dict(it["systems_mode1"][sk], gold_set=it["gold_richest"])
            for it in items
            if sk in it["systems_mode1"]
        ]
        rich_rows = [it["systems"][sk] for it in items if sk in it["systems"]]
        mode1_systems_out[sk] = {
            "mode1_vs_gold_mode1": compute_slice_metrics(m1_rows_target),
            "mode1_vs_gold_richest": compute_slice_metrics(m1_rows_vs_rich),
            "richest_vs_gold_richest": compute_slice_metrics(rich_rows),
        }
    for pub_sk in ("publisher_raw", "publisher_cleaned"):
        mode1_systems_out[f"{pub_sk}_vs_gold_richest"] = compute_slice_metrics(
            [it["systems"][pub_sk] for it in items]
        )

    mode1_vs_richest_lift: dict[str, dict] = {}
    lift_model_keys = (["hub_model", "baseline_model"] if has_baseline else ["hub_model"]) + extra_sys_keys
    for model_key in lift_model_keys:
        model_items = [it for it in items if model_key in it["systems"] and model_key in it["systems_mode1"]]
        ctx_items = [it for it in model_items if it["richest_mode"] != "funder_string"]
        homonym_items = [
            it for it in model_items if len(it["gold_mode1"]) == 0 and len(it["gold_richest"]) > 0
        ]

        def _lift_block(sub: list[dict]) -> dict:
            if not sub:
                return {"n_items": 0}
            m1_on_m1 = [it["systems_mode1"][model_key] for it in sub]
            m1_on_rich = [dict(it["systems_mode1"][model_key], gold_set=it["gold_richest"]) for it in sub]
            rich_on_rich = [it["systems"][model_key] for it in sub]
            m1_stat = compute_slice_metrics(m1_on_m1)
            m1_vs_rich_stat = compute_slice_metrics(m1_on_rich)
            rich_stat = compute_slice_metrics(rich_on_rich)
            a_only = sum(
                1
                for r1, rk in zip(m1_on_rich, rich_on_rich)
                if r1["pred_set"] == r1["gold_set"] and rk["pred_set"] != rk["gold_set"]
            )
            b_only = sum(
                1
                for r1, rk in zip(m1_on_rich, rich_on_rich)
                if rk["pred_set"] == rk["gold_set"] and r1["pred_set"] != r1["gold_set"]
            )
            return {
                "n_items": len(sub),
                "mode1_vs_gold_mode1": m1_stat,
                "mode1_vs_gold_richest": m1_vs_rich_stat,
                "richest_vs_gold_richest": rich_stat,
                "lift_richest_minus_mode1_on_gold_richest": {
                    "exact_set_match_delta": round(
                        rich_stat["exact_set_match"] - m1_vs_rich_stat["exact_set_match"], 6
                    ),
                    "micro_f1_delta": round(rich_stat["micro_f1"] - m1_vs_rich_stat["micro_f1"], 6),
                    "mcnemar_exact": {
                        "mode1_only": a_only,
                        "richest_only": b_only,
                        "p_value": round(mcnemar_exact(a_only, b_only), 12),
                    },
                },
            }

        h_m1_rows = [it["systems_mode1"][model_key] for it in homonym_items]
        h_rich_rows = [it["systems"][model_key] for it in homonym_items]
        h_m1_stat = compute_slice_metrics(h_m1_rows)
        h_rich_stat = compute_slice_metrics(h_rich_rows)
        joint_ok = sum(
            1
            for r1, rk in zip(h_m1_rows, h_rich_rows)
            if r1["pred_set"] == set() and rk["pred_set"] == rk["gold_set"]
        )
        mode1_vs_richest_lift[model_key] = {
            "all_400": _lift_block(model_items),
            "with_contextual_metadata": _lift_block(ctx_items),
            "bare_homonyms": {
                "n_bare_homonyms": len(homonym_items),
                "mode1_bare_abstention_rate": h_m1_stat.get("nil_abstention_rate"),
                "mode1_nil_fpr": h_m1_stat.get("nil_fpr"),
                "richest_contextual_resolution": h_rich_stat,
                "joint_both_correct_rate": round(joint_ok / len(homonym_items), 6) if homonym_items else None,
            },
        }

    stage1_pool_recall: dict[str, dict] = {}
    for sk in lift_model_keys:
        stage1_pool_recall[sk] = {
            "richest_vs_gold_richest": _compute_stage1_pool_recall(
                [it["systems"][sk] for it in items if sk in it["systems"]]
            ),
            "mode1_vs_gold_mode1": _compute_stage1_pool_recall(
                [it["systems_mode1"][sk] for it in items if sk in it["systems_mode1"]]
            ),
        }

    annotator_perm_agreement = None
    if perm1_path:
        perm1_rows = [r for r in read_jsonl_auto(perm1_path) if "annotation" in r]
        item_meta_by_qid = {it["queue_id"]: it for it in items}
        annotator_perm_agreement = _compute_perm_agreement(
            gold_by_qid=gold_by_qid,
            perm1_rows=perm1_rows,
            item_meta_by_qid=item_meta_by_qid,
            active_ids=active_ids,
            withdrawn=withdrawn,
            ror_by_id=ror_by_id,
        )

    hub_errors = []
    pub_raw_corrected = []
    hub_regressions = []
    extra_errors: dict[str, list[dict]] = {k: [] for k in extra_sys_keys}
    extra_fixed_hub: dict[str, list[dict]] = {k: [] for k in extra_sys_keys}
    extra_regressions_hub: dict[str, list[dict]] = {k: [] for k in extra_sys_keys}

    for it in items:
        G = it["gold_richest"]
        P_hub = it["systems"]["hub_model"]["pred_set"]
        C_hub = it["systems"]["hub_model"]["cand_set"]
        P_pub = it["systems"]["publisher_raw"]["pred_set"]

        if P_hub != G:
            hub_errors.append(_build_error_entry(it, P_hub, C_hub, P_pub, ror_by_id))

        if P_pub != G and P_hub == G:
            pub_raw_corrected.append({
                "queue_id": it["queue_id"],
                "record_id": it["record_id"],
                "stratum": it["stratum"],
                "funder_name": it["funder_name"],
                "focal_has_publisher_id": it["focal_has_publisher_id"],
                "publisher_raw": sorted(P_pub),
                "hub_model_pred": _ror_names_map(P_hub, ror_by_id),
            })
        elif P_pub == G and P_hub != G:
            hub_regressions.append({
                "queue_id": it["queue_id"],
                "record_id": it["record_id"],
                "stratum": it["stratum"],
                "funder_name": it["funder_name"],
                "gold_rors": _ror_names_map(G, ror_by_id),
                "hub_model_pred": _ror_names_map(P_hub, ror_by_id),
            })

        for k in extra_sys_keys:
            if k not in it["systems"]:
                continue
            P_k = it["systems"][k]["pred_set"]
            C_k = it["systems"][k]["cand_set"]
            if P_k != G:
                extra_errors[k].append(_build_error_entry(it, P_k, C_k, P_pub, ror_by_id))
            if P_hub != G and P_k == G:
                extra_fixed_hub[k].append({
                    "queue_id": it["queue_id"],
                    "record_id": it["record_id"],
                    "stratum": it["stratum"],
                    "richest_mode": it["richest_mode"],
                    "funder_name": it["funder_name"],
                    "decision_class": it["decision_class"],
                    "gold_rors": _ror_names_map(G, ror_by_id),
                    "hub_model_pred": _ror_names_map(P_hub, ror_by_id),
                    f"{k}_pred": _ror_names_map(P_k, ror_by_id),
                    "all_gold_in_hub_pool": G.issubset(C_hub),
                    f"all_gold_in_{k}_pool": G.issubset(C_k),
                })
            elif P_hub == G and P_k != G:
                extra_regressions_hub[k].append({
                    "queue_id": it["queue_id"],
                    "record_id": it["record_id"],
                    "stratum": it["stratum"],
                    "richest_mode": it["richest_mode"],
                    "funder_name": it["funder_name"],
                    "decision_class": it["decision_class"],
                    "gold_rors": _ror_names_map(G, ror_by_id),
                    "hub_model_pred": _ror_names_map(P_hub, ror_by_id),
                    f"{k}_pred": _ror_names_map(P_k, ror_by_id),
                    "all_gold_in_hub_pool": G.issubset(C_hub),
                    f"all_gold_in_{k}_pool": G.issubset(C_k),
                })

    error_analysis_out: dict[str, object] = {
        "n_hub_model_errors": len(hub_errors),
        "hub_model_error_type_counts": dict(Counter(e["error_type"] for e in hub_errors)),
        "n_publisher_raw_corrected_by_hub_model": len(pub_raw_corrected),
        "n_hub_model_regressions_vs_publisher_raw": len(hub_regressions),
        "hub_model_errors": hub_errors,
        "publisher_raw_corrected_by_hub_model": pub_raw_corrected,
        "hub_model_regressions_vs_publisher_raw": hub_regressions,
    }
    for k in extra_sys_keys:
        k_errs = extra_errors[k]
        k_fixed = extra_fixed_hub[k]
        k_regr = extra_regressions_hub[k]
        error_analysis_out[f"n_{k}_errors"] = len(k_errs)
        error_analysis_out[f"{k}_error_type_counts"] = dict(Counter(e["error_type"] for e in k_errs))
        error_analysis_out[f"n_hub_model_errors_fixed_by_{k}"] = len(k_fixed)
        error_analysis_out[f"n_{k}_regressions_vs_hub_model"] = len(k_regr)
        error_analysis_out[f"{k}_errors"] = k_errs
        error_analysis_out[f"hub_model_errors_fixed_by_{k}"] = k_fixed
        error_analysis_out[f"{k}_regressions_vs_hub_model"] = k_regr

    scorecard = {
        "metadata": {
            "generated_at_epoch": int(time.time()),
            "wild_jsonl": args.wild_jsonl,
            "predictions_json": args.predictions_json,
            "gold_annotations": gold_path,
            "perm1_annotations": perm1_path,
            "n_wild_rows": len(wild_rows),
            "n_scored": len(items),
            "n_missing_gold": len(missing_gold),
            "missing_gold_queue_ids": missing_gold,
            "baseline_available": has_baseline,
            "extra_systems": extra_sys_keys,
            "seen_train_rors_count": len(seen_train_rors),
            "prediction_metadata": pred_payload.get("metadata") if isinstance(pred_payload, dict) else {},
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "slices": slices_out,
        "by_decision_class": by_decision_class,
        "mode1_evaluation": mode1_systems_out,
        "mode1_vs_richest_lift": mode1_vs_richest_lift,
        "stage1_pool_recall": stage1_pool_recall,
        "annotator_perm_agreement": annotator_perm_agreement,
        "error_analysis": error_analysis_out,
    }

    _atomic_write_json(args.out_scorecard, scorecard)
    print(f"[wild_eval score] Wrote scorecard for {len(items)} items to {args.out_scorecard}")
    return scorecard


# ---------------------------------------------------------------------------
# CLI entrypoints
# ---------------------------------------------------------------------------


def build_infer_parser(ap: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    root_default = default_root_dir()
    if ap is None:
        ap = argparse.ArgumentParser(description="Run published Hub GPU inference on wild_400_works.jsonl")
    ap.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    ap.add_argument("--wild-jsonl", default=None)
    ap.add_argument("--retriever-repo", default=DEFAULT_RETRIEVER_REPO)
    ap.add_argument("--set-model-repo", default=DEFAULT_SET_MODEL_REPO)
    ap.add_argument("--baseline-run-dir", "--v1-run-dir", dest="baseline_run_dir", default=None)
    ap.add_argument("--candidate-run-dir", default=None)
    ap.add_argument("--candidate-name", default="candidate_model")
    ap.add_argument("--fast-model", default=None)
    ap.add_argument("--fast-name", default="fast_model")
    ap.add_argument("--fast-cache", default=None)
    ap.add_argument("--quantize-index", action="store_true")
    ap.add_argument("--out-json-gz", "--out-predictions", dest="out_json_gz", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--batch-tokens", type=int, default=65536)
    ap.add_argument("--retriever-batch-size", type=int, default=128)
    ap.add_argument("--dense-k", type=int, default=32)
    ap.add_argument("--cap", type=int, default=48)
    ap.add_argument("--seed", type=int, default=1363)
    return ap


def _add_build_queue_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    root_default = default_root_dir()
    ap.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    ap.add_argument("--wild-jsonl", default=None)
    ap.add_argument("--predictions-json", required=True)
    ap.add_argument("--out-queue", required=True)
    ap.add_argument("--out-perm1-queue", default=None)
    ap.add_argument("--perm1-size", type=int, default=50)
    ap.add_argument("--perm1-seed", default="20261205")
    ap.add_argument("--cap", type=int, default=48)
    return ap


def _add_score_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    root_default = default_root_dir()
    ap.add_argument("--root-dir", "--data-dir", dest="root_dir", default=root_default)
    ap.add_argument("--wild-jsonl", default=None)
    ap.add_argument("--predictions-json", required=True)
    ap.add_argument("--gold-annotations", "--codex-out", dest="gold_annotations", required=True)
    ap.add_argument("--perm1-annotations", "--perm1-out", dest="perm1_annotations", default=None)
    ap.add_argument("--out-scorecard", required=True)
    ap.add_argument("--train-focal-jsonl", default=None)
    ap.add_argument("--extra-seen-rors-json", default=None)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261205)
    return ap


def build_score_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Build blind wild evaluation queue or compute final wild scorecard")
    sub = ap.add_subparsers(dest="cmd", required=True)
    _add_build_queue_args(sub.add_parser("build_queue", help="Build blind pooled evaluation queue + perm1 subsample"))
    _add_score_args(sub.add_parser("score", help="Score wild predictions against blind gold annotations"))
    return ap


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Wild Crossref/DataCite evaluation pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    build_infer_parser(sub.add_parser("infer", help="Run Hub (+ optional local) GPU inference on wild_400_works.jsonl"))
    _add_build_queue_args(sub.add_parser("build_queue", help="Build blind pooled evaluation queue + perm1 subsample"))
    _add_score_args(sub.add_parser("score", help="Score wild predictions against blind gold annotations"))
    return ap


def infer_main(argv: list[str] | None = None) -> None:
    args = build_infer_parser().parse_args(argv)
    run_infer(args)


def score_cli_main(argv: list[str] | None = None) -> None:
    args = build_score_cli_parser().parse_args(argv)
    if args.cmd == "build_queue":
        build_queue(args)
    elif args.cmd == "score":
        score_wild_eval(args)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "infer":
        run_infer(args)
    elif args.cmd == "build_queue":
        build_queue(args)
    elif args.cmd == "score":
        score_wild_eval(args)


if __name__ == "__main__":
    main()
