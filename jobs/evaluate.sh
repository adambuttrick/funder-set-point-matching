#!/usr/bin/env bash
# Re-runnable evaluation job for split scorecards and/or wild Crossref/DataCite inference + scoring.
#
# Environment overrides:
#   RUN_ID             Run identifier (default: default)
#   RUN_SCORECARD      Set 1 (default) to run `evaluate_scorecard`, 0 to skip
#   RUN_WILD           Set 1 (default) to run `wild_eval infer` + `wild_eval score`, 0 to skip
#   MODEL_DIR          Frozen Stage 2 model dir (default: $RUN_DIR/stage2_final/final_model)
#   FAST_MODEL_DIR     Optional fast bundle dir or HF Hub repo ID to evaluate with --fast-model across scorecard and wild_eval
#   FAST_CACHE         Projected fast cache path forwarded as --fast-cache when FAST_MODEL_DIR is set (default: $WORK/fast_cache.safetensors)
#   QUANTIZE_INDEX     Set 1 to pass --quantize-index when FAST_MODEL_DIR is set (default: 0)
#   CANDIDATES_DIR     Frozen Stage 1 candidates dir (default: $RUN_DIR/stage1/candidates)
#   RETRIEVER_REPO     Stage 1 retriever repo or local dir for wild_eval (default: adambuttrick/funder-set-point-retriever-e5-base)
#   SET_MODEL_REPO     Stage 2 set model repo or local dir for wild_eval (default: adambuttrick/funder-set-point-set-model-mmbert-base)
#   WILD_WORKS         Wild works JSONL (default: $ROOT_DIR/data/benchmarks/wild_400_works.jsonl)
#   WILD_ANNOTATIONS   Wild gold annotations JSONL (default: $ROOT_DIR/data/benchmarks/wild_400_annotations.jsonl)
#   WILD_PERM1         Optional wild dual-pass annotations JSONL (default: $ROOT_DIR/data/benchmarks/wild_50_perm1_annotations.jsonl)
#   EVAL_OUT           Output bucket dir (default: $RUN_DIR/eval)
#   EVAL_BATCH_SIZE    Padded fallback batch size (default: 32)
#   EVAL_BATCH_TOKENS  FA2 packed token budget (default: 65536)
#   EVAL_BOOTSTRAP     Cluster bootstrap resamples (default: 1000)
#   SKIP_IF_DONE       Set 1 to skip if $EVAL_OUT/done.json exists (default: 0)
#   EVAL_ARGS          Extra CLI flags for `evaluate_scorecard`
#   WILD_ARGS          Extra CLI flags for `wild_eval infer`
source "$(dirname "$0")/lib.sh"

RUN_SCORECARD=${RUN_SCORECARD:-1}
RUN_WILD=${RUN_WILD:-1}
MODEL_DIR=${MODEL_DIR:-$RUN_DIR/stage2_final/final_model}
FAST_MODEL_DIR=${FAST_MODEL_DIR:-}
FAST_CACHE=${FAST_CACHE:-}
QUANTIZE_INDEX=${QUANTIZE_INDEX:-0}
[[ "$QUANTIZE_INDEX" == "0" || "$QUANTIZE_INDEX" == "1" ]] || die "QUANTIZE_INDEX must be 0 or 1 (got $QUANTIZE_INDEX)"
CANDIDATES_DIR=${CANDIDATES_DIR:-$RUN_DIR/stage1/candidates}
RETRIEVER_REPO=${RETRIEVER_REPO:-adambuttrick/funder-set-point-retriever-e5-base}
SET_MODEL_REPO=${SET_MODEL_REPO:-adambuttrick/funder-set-point-set-model-mmbert-base}
EVAL_OUT=${EVAL_OUT:-$RUN_DIR/eval}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-32}
EVAL_BATCH_TOKENS=${EVAL_BATCH_TOKENS:-65536}
EVAL_BOOTSTRAP=${EVAL_BOOTSTRAP:-1000}
SKIP_IF_DONE=${SKIP_IF_DONE:-0}

if [ "$SKIP_IF_DONE" = 1 ] && [ -s "$EVAL_OUT/done.json" ]; then
    log "eval already complete at $EVAL_OUT/done.json: skip"
    exit 0
fi

describe_job
stage_dataset_to_local
setup_gpu_env

rm -rf "$WORK/eval"
mkdir -p "$WORK/eval"

fast_eval_args=()
if [ -n "$FAST_MODEL_DIR" ]; then
    if [ -d "$FAST_MODEL_DIR" ]; then
        log "copying fast bundle to local workdir"
        rm -rf "$WORK/fast_bundle"
        cp -r "$FAST_MODEL_DIR" "$WORK/fast_bundle"
        fast_eval_args=(--fast-model "$WORK/fast_bundle")
    else
        log "using fast bundle repository $FAST_MODEL_DIR"
        fast_eval_args=(--fast-model "$FAST_MODEL_DIR")
    fi
    FAST_CACHE=${FAST_CACHE:-$WORK/fast_cache.safetensors}
    mkdir -p "$(dirname "$FAST_CACHE")"
    fast_eval_args+=(--fast-cache "$FAST_CACHE")
    if [ "$QUANTIZE_INDEX" = "1" ]; then
        fast_eval_args+=(--quantize-index)
    fi
fi

if [ "$RUN_SCORECARD" = 1 ]; then
    if [ -n "$FAST_MODEL_DIR" ]; then
        need "$CANDIDATES_DIR"
        log "copying stage1 candidates to local workdir"
        rm -rf "$WORK/candidates"
        cp -r "$CANDIDATES_DIR" "$WORK/candidates"
        scorecard_model_args=("${fast_eval_args[@]}")
    else
        need "$MODEL_DIR" "$CANDIDATES_DIR"
        log "copying frozen model and stage1 candidates to local workdir"
        rm -rf "$WORK/final_model" "$WORK/candidates"
        cp -r "$MODEL_DIR" "$WORK/final_model"
        cp -r "$CANDIDATES_DIR" "$WORK/candidates"
        scorecard_model_args=(--model-dir "$WORK/final_model")
    fi
    has_candidates_files "$WORK/candidates" \
        || die "no *_candidates.{parquet,jsonl.gz} files found in $WORK/candidates"

    eval_extra=()
    if [ -n "${EVAL_ARGS:-}" ]; then
        read -r -a eval_extra <<< "$EVAL_ARGS"
    fi

    mkdir -p "$WORK/eval/predictions"
    log "== evaluate_scorecard"
    run "$PY" -m funder_set_point.evaluate_scorecard \
        --root-dir "$ROOT_DIR" \
        "${scorecard_model_args[@]}" \
        --candidates-dir "$WORK/candidates" \
        --strata-metadata "$ROOT_DIR/data/splits/ror_strata_metadata.json.gz" \
        --out-scorecard-json "$WORK/eval/final_evaluation_scorecard.json" \
        --out-predictions-dir "$WORK/eval/predictions" \
        --batch-size "$EVAL_BATCH_SIZE" \
        --batch-tokens "$EVAL_BATCH_TOKENS" \
        --bootstrap "$EVAL_BOOTSTRAP" \
        ${eval_extra[@]+"${eval_extra[@]}"}
    need "$WORK/eval/final_evaluation_scorecard.json"
fi

if [ "$RUN_WILD" = 1 ]; then
    WILD_WORKS=${WILD_WORKS:-$ROOT_DIR/data/benchmarks/wild_400_works.jsonl}
    WILD_ANNOTATIONS=${WILD_ANNOTATIONS:-$ROOT_DIR/data/benchmarks/wild_400_annotations.jsonl}
    WILD_PERM1=${WILD_PERM1:-$ROOT_DIR/data/benchmarks/wild_50_perm1_annotations.jsonl}
    need "$WILD_WORKS" "$WILD_ANNOTATIONS"

    wild_extra=()
    if [ -n "${WILD_ARGS:-}" ]; then
        read -r -a wild_extra <<< "$WILD_ARGS"
    fi

    perm1_args=()
    if [ -s "$WILD_PERM1" ]; then
        perm1_args=(--perm1-annotations "$WILD_PERM1")
    fi

    log "== wild_eval infer"
    run "$PY" -m funder_set_point.wild_eval infer \
        --root-dir "$ROOT_DIR" \
        --wild-jsonl "$WILD_WORKS" \
        --retriever-repo "$RETRIEVER_REPO" \
        --set-model-repo "$SET_MODEL_REPO" \
        --out-json-gz "$WORK/eval/wild_predictions.json.gz" \
        --batch-size "$EVAL_BATCH_SIZE" \
        --batch-tokens "$EVAL_BATCH_TOKENS" \
        ${fast_eval_args[@]+"${fast_eval_args[@]}"} \
        ${wild_extra[@]+"${wild_extra[@]}"}

    need "$WORK/eval/wild_predictions.json.gz"

    log "== wild_eval score"
    run "$PY" -m funder_set_point.wild_eval score \
        --root-dir "$ROOT_DIR" \
        --wild-jsonl "$WILD_WORKS" \
        --predictions-json "$WORK/eval/wild_predictions.json.gz" \
        --gold-annotations "$WILD_ANNOTATIONS" \
        ${perm1_args[@]+"${perm1_args[@]}"} \
        --out-scorecard "$WORK/eval/wild_400_scorecard.json" \
        --bootstrap "$EVAL_BOOTSTRAP"

    need "$WORK/eval/wild_400_scorecard.json"
fi

write_done_json "$WORK/eval/done.json" "evaluate"
atomic_copy_dir "$WORK/eval" "$EVAL_OUT" "done.json"
log "evaluate finished; outputs synced to $EVAL_OUT"
