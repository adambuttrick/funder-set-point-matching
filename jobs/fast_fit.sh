#!/usr/bin/env bash
# Memory-safe, resumable 1x H200 training job producing a verified funder-fast-v1 bundle and caches.
#
# Environment overrides:
#   RUN_ID                Run identifier (default: default)
#   UPSTREAM_ROOT         Base run dir for Stage 1 and Stage 2A artifacts (default: $RUN_DIR)
#   UPSTREAM_STAGE1_DIR   Stage 1 dir with retriever/ and candidates/ (default: $UPSTREAM_ROOT/stage1)
#   UPSTREAM_STAGE2A_DIR  Stage 2A dir with stage2a_model/ (default: $UPSTREAM_ROOT/stage2a)
#   UPSTREAM_STAGE2_ROOT  Base run dir for Stage 2B OOF, audit, and final model (default: $RUN_DIR)
#   UPSTREAM_STAGE2_DIR   Stage 2B dir holding stage2_oof/, stage2_audit/, stage2_final/ (default: $UPSTREAM_STAGE2_ROOT)
#   FAST_OUT              Output bucket dir (default: $RUN_DIR/fast)
#   STAGE2A_ROWS          Optional override path to Stage 2A pretrain JSONL(.GZ)
#   EXTRA_WORKS_JSONL     Optional space-separated extra works JSONL(.GZ) files forwarded via --extra-works-jsonl
#   NUM_FOLDS             Expected Stage 2B OOF fold count (default: 5)
#   WORKERS               CPU worker count for pre-CUDA Stage 2A lexical backfill (default: min(cpus, 12))
#   FORCE                 Set 1 to ignore prior checkpoints and retrain from scratch (default: 0)
#   SKIP_IF_DONE          Set 1 to exit immediately if $FAST_OUT/done.json exists (default: 0)
#   FAST_ARGS             Extra CLI flags forwarded to `python -m funder_set_point.fast_fit`
source "$(dirname "$0")/lib.sh"

UPSTREAM_ROOT=${UPSTREAM_ROOT:-$RUN_DIR}
UPSTREAM_STAGE2_ROOT=${UPSTREAM_STAGE2_ROOT:-$RUN_DIR}
UPSTREAM_STAGE1_DIR=${UPSTREAM_STAGE1_DIR:-$UPSTREAM_ROOT/stage1}
UPSTREAM_STAGE2A_DIR=${UPSTREAM_STAGE2A_DIR:-$UPSTREAM_ROOT/stage2a}
UPSTREAM_STAGE2_DIR=${UPSTREAM_STAGE2_DIR:-$UPSTREAM_STAGE2_ROOT}
FAST_OUT=${FAST_OUT:-$RUN_DIR/fast}
NUM_FOLDS=${NUM_FOLDS:-5}
FORCE=${FORCE:-0}
SKIP_IF_DONE=${SKIP_IF_DONE:-0}

[[ "$NUM_FOLDS" =~ ^[1-9][0-9]*$ ]] || die "NUM_FOLDS must be a positive integer (got $NUM_FOLDS)"

if [ "$SKIP_IF_DONE" = 1 ] && [ "$FORCE" != 1 ] && [ -s "$FAST_OUT/done.json" ]; then
    log "fast_fit already complete at $FAST_OUT/done.json: skip"
    exit 0
fi

describe_job
STAGE_MODE=full stage_dataset_to_local
setup_gpu_env
run_preflight_tests

if [ -z "${WORKERS:-}" ]; then
    _n_cpu=$(cpus)
    WORKERS=$(( _n_cpu > 12 ? 12 : _n_cpu ))
fi

if [ -d "$UPSTREAM_STAGE1_DIR/retriever/model" ]; then
    SRC_RETRIEVER="$UPSTREAM_STAGE1_DIR/retriever/model"
    SRC_RETRIEVER_CFG="$UPSTREAM_STAGE1_DIR/retriever/retriever_config.json"
else
    SRC_RETRIEVER="$UPSTREAM_STAGE1_DIR/retriever"
    SRC_RETRIEVER_CFG="$UPSTREAM_STAGE1_DIR/retriever/retriever_config.json"
fi

if [ -d "$UPSTREAM_STAGE2A_DIR/stage2a_model" ]; then
    SRC_STAGE2A_MODEL="$UPSTREAM_STAGE2A_DIR/stage2a_model"
else
    SRC_STAGE2A_MODEL="$UPSTREAM_STAGE2A_DIR"
fi

SRC_FOLD0_MODEL="$UPSTREAM_STAGE2_DIR/stage2_oof/fold_0/model"
SRC_FINAL_MODEL="$UPSTREAM_STAGE2_DIR/stage2_final/final_model"
SRC_TRAIN_CANDS="$UPSTREAM_STAGE1_DIR/candidates/train_candidates.parquet"

if [ -s "$UPSTREAM_STAGE2_DIR/stage2_audit/cleaned_train_focal_manifest.json" ]; then
    SRC_CLEANED_MANIFEST="$UPSTREAM_STAGE2_DIR/stage2_audit/cleaned_train_focal_manifest.json"
else
    SRC_CLEANED_MANIFEST="$UPSTREAM_STAGE2_DIR/stage2_final/cleaned_train_focal_manifest.json"
fi

if [ -s "$UPSTREAM_STAGE2_DIR/stage2_audit/platt_params.json" ]; then
    SRC_PLATT_JSON="$UPSTREAM_STAGE2_DIR/stage2_audit/platt_params.json"
elif [ -s "$UPSTREAM_STAGE2_DIR/stage2_final/platt_params.json" ]; then
    SRC_PLATT_JSON="$UPSTREAM_STAGE2_DIR/stage2_final/platt_params.json"
else
    SRC_PLATT_JSON="$SRC_FINAL_MODEL/set_model_config.json"
fi

need \
    "$SRC_RETRIEVER" \
    "$SRC_STAGE2A_MODEL" \
    "$SRC_FOLD0_MODEL" \
    "$SRC_FINAL_MODEL" \
    "$SRC_TRAIN_CANDS" \
    "$SRC_CLEANED_MANIFEST" \
    "$SRC_PLATT_JSON"

for ((f = 0; f < NUM_FOLDS; f++)); do
    need "$UPSTREAM_STAGE2_DIR/stage2_oof/oof_fold_${f}.parquet"
done

FAST_INPUTS="$WORK/fast_inputs"
log "staging upstream models, candidates, OOF parquets, and audit metadata to $FAST_INPUTS"
rm -rf "$FAST_INPUTS"
mkdir -p "$FAST_INPUTS/candidates" "$FAST_INPUTS/oof"

cp -r "$SRC_RETRIEVER" "$FAST_INPUTS/retriever"
if [ -s "$SRC_RETRIEVER_CFG" ] && [ ! -s "$FAST_INPUTS/retriever/retriever_config.json" ]; then
    cp "$SRC_RETRIEVER_CFG" "$FAST_INPUTS/retriever/retriever_config.json"
fi
cp -r "$SRC_STAGE2A_MODEL" "$FAST_INPUTS/stage2a_model"
cp -r "$SRC_FOLD0_MODEL" "$FAST_INPUTS/fold0_model"
cp -r "$SRC_FINAL_MODEL" "$FAST_INPUTS/final_model"
cp "$SRC_TRAIN_CANDS" "$FAST_INPUTS/candidates/train_candidates.parquet"
for extra_cand in extra_works_candidates.parquet extra_candidates.parquet; do
    if [ -s "$UPSTREAM_STAGE1_DIR/candidates/$extra_cand" ]; then
        cp "$UPSTREAM_STAGE1_DIR/candidates/$extra_cand" "$FAST_INPUTS/candidates/$extra_cand"
    fi
done
for ((f = 0; f < NUM_FOLDS; f++)); do
    cp "$UPSTREAM_STAGE2_DIR/stage2_oof/oof_fold_${f}.parquet" "$FAST_INPUTS/oof/oof_fold_${f}.parquet"
done
cp "$SRC_CLEANED_MANIFEST" "$FAST_INPUTS/cleaned_train_focal_manifest.json"
cp "$SRC_PLATT_JSON" "$FAST_INPUTS/platt_params.json"

FAST_WORK="$WORK/fast_work"
FAST_STAGE="$WORK/fast_out"
rm -rf "$FAST_STAGE"
if [ "$FORCE" = 1 ]; then
    rm -rf "$FAST_WORK"
fi
mkdir -p "$FAST_WORK" "$FAST_STAGE"

if [ "$FORCE" != 1 ] && [ -d "$FAST_OUT/checkpoints" ]; then
    log "restoring prior checkpoints from $FAST_OUT/checkpoints to $FAST_WORK"
    cp -r "$FAST_OUT/checkpoints/." "$FAST_WORK/" 2>/dev/null || true
fi

FAST_FIT_SUCCEEDED=0
_sync_checkpoints_on_exit() {
    local rc=$?
    if [ "$FAST_FIT_SUCCEEDED" = 1 ]; then
        return 0
    fi
    if [ -d "$FAST_WORK" ] && [ -n "$(ls -A "$FAST_WORK" 2>/dev/null || true)" ]; then
        log "fast_fit exited with rc=$rc before completion; syncing lightweight checkpoints to $FAST_OUT/checkpoints"
        local ckpt_stage="$WORK/.fast_ckpt_sync"
        rm -rf "$ckpt_stage"
        mkdir -p "$ckpt_stage"
        local item base
        while IFS= read -r -d '' item; do
            base=$(basename "$item")
            case "$base" in
                raw_passage_cache.safetensors|.*.tmp*|.partial_sync.json) continue ;;
            esac
            cp -r "$item" "$ckpt_stage/$base" || true
        done < <(find "$FAST_WORK" -mindepth 1 -maxdepth 1 -print0)
        if [ -n "$(ls -A "$ckpt_stage" 2>/dev/null || true)" ]; then
            write_done_json "$ckpt_stage/.partial_sync.json" "fast_fit_partial" || true
            atomic_copy_dir "$ckpt_stage" "$FAST_OUT/checkpoints" ".partial_sync.json" || true
        fi
        rm -rf "$ckpt_stage"
    fi
    return "$rc"
}
trap 'exit 143' TERM
trap 'exit 130' INT
trap _sync_checkpoints_on_exit EXIT

stage2a_rows_args=()
if [ -n "${STAGE2A_ROWS:-}" ]; then
    need "$STAGE2A_ROWS"
    LOCAL_S2A="$FAST_INPUTS/$(basename "$STAGE2A_ROWS")"
    cp "$STAGE2A_ROWS" "$LOCAL_S2A"
    stage2a_rows_args=(--stage2a-rows "$LOCAL_S2A")
fi

extra_works_args=()
if [ -n "${EXTRA_WORKS_JSONL:-}" ]; then
    read -r -a _extra_works_raw <<< "$EXTRA_WORKS_JSONL"
    mkdir -p "$FAST_INPUTS/extra_works"
    extra_works_args=(--extra-works-jsonl)
    _ew_i=0
    for _ew in "${_extra_works_raw[@]}"; do
        need "$_ew"
        _ew_dst="$FAST_INPUTS/extra_works/${_ew_i}_$(basename "$_ew")"
        cp "$_ew" "$_ew_dst"
        extra_works_args+=("$_ew_dst")
        _ew_i=$((_ew_i + 1))
    done
fi

force_args=()
if [ "$FORCE" = 1 ]; then
    force_args=(--overwrite)
fi

fast_extra=()
if [ -n "${FAST_ARGS:-}" ]; then
    read -r -a fast_extra <<< "$FAST_ARGS"
fi

log "== funder_set_point.fast_fit (workers=$WORKERS)"
run "$PY" -m funder_set_point.fast_fit \
    --root-dir "$ROOT_DIR" \
    ${stage2a_rows_args[@]+"${stage2a_rows_args[@]}"} \
    ${extra_works_args[@]+"${extra_works_args[@]}"} \
    --retriever-dir "$FAST_INPUTS/retriever" \
    --stage2a-teacher-model "$FAST_INPUTS/stage2a_model" \
    --fold0-set-model "$FAST_INPUTS/fold0_model" \
    --final-set-model "$FAST_INPUTS/final_model" \
    --train-candidates-parquet "$FAST_INPUTS/candidates/train_candidates.parquet" \
    --oof-dir "$FAST_INPUTS/oof" \
    --cleaned-manifest "$FAST_INPUTS/cleaned_train_focal_manifest.json" \
    --stage2-platt-json "$FAST_INPUTS/platt_params.json" \
    --work-dir "$FAST_WORK" \
    --out-bundle-dir "$FAST_STAGE/bundle" \
    --build-fast-cache "$FAST_STAGE/fast_cache.safetensors" \
    --build-quantized-cache "$FAST_STAGE/fast_cache_int8.safetensors" \
    --workers "$WORKERS" \
    ${force_args[@]+"${force_args[@]}"} \
    ${fast_extra[@]+"${fast_extra[@]}"} \
    2>&1 | tee "$FAST_WORK/fast_fit.log"

need \
    "$FAST_STAGE/bundle/manifest.json" \
    "$FAST_STAGE/fast_cache.safetensors" \
    "$FAST_STAGE/fast_cache_int8.safetensors" \
    "$FAST_WORK/fit_summary.json"

cp "$FAST_WORK/fit_summary.json" "$FAST_STAGE/fit_summary.json"
if [ -s "$FAST_WORK/fast_fit.log" ]; then
    cp "$FAST_WORK/fast_fit.log" "$FAST_STAGE/fast_fit.log"
fi
write_done_json "$FAST_STAGE/done.json" "fast_fit"
atomic_copy_dir "$FAST_STAGE" "$FAST_OUT" "done.json"
FAST_FIT_SUCCEEDED=1
log "fast_fit finished; bundle and caches synced to $FAST_OUT"
