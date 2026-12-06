#!/usr/bin/env bash
# Stage 1 dense retriever mining, training, evaluation, and candidate-pool caching.
#
# Environment overrides:
#   RUN_ID                  Run identifier (default: default)
#   FORCE                   Set 1 to re-run even if $RUN_DIR/stage1/done.json exists (default: 0)
#   RUN_TESTS               Set 1 to run pre-flight unittest suite (default: 0)
#   WORKERS                 CPU worker count for mining/caching (default: min(8, max(1, cpus - 1)))
#   RETRIEVER_BASE          Base retriever model (default: intfloat/multilingual-e5-base)
#   RETRIEVER_REV           Optional Hugging Face base model revision
#   INIT_MODEL              Optional warm-start checkpoint or HF repo
#   BATCH_SIZE              Training batch size (default: 128)
#   ENCODE_BATCH_SIZE       ROR card encoding batch size (default: 512)
#   EVAL_BATCH_SIZE         Query evaluation/caching batch size (default: 512)
#   EPOCHS                  Training epochs (default: 3)
#   STEPS_PER_EPOCH         Training steps per epoch (default: 1800)
#   BASE_WEIGHT_SHARE       Weight share on base train split (default: 0.55)
#   CACHE_FORMAT            Candidate cache format: parquet or jsonl.gz (default: parquet)
#   GRADIENT_CHECKPOINTING  Set 1 to enable gradient checkpointing (default: 0)
#   CLEANED_MANIFEST        Cleaned train manifest JSON (default: $ROOT_DIR/data/splits/cleaned_train_focal_manifest.json)
#   EXTRA_TRAIN_ROWS        Extra retriever rows JSONL(.GZ) (default: $ROOT_DIR/data/retriever_extra/train.jsonl.gz)
#   EXTRA_WORKS_JSONL       Optional space-separated extra works JSONL(.GZ) paths for cache_extra_works
#   STAGE1_ARGS             Extra CLI flags for `stage1_retriever run_all`
source "$(dirname "$0")/lib.sh"

FORCE=${FORCE:-0}
RUN_TESTS=${RUN_TESTS:-0}
_avail_cpus=$(cpus)
_default_workers=$(( _avail_cpus > 1 ? _avail_cpus - 1 : 1 ))
if [ "$_default_workers" -gt 8 ]; then _default_workers=8; fi
WORKERS=${WORKERS:-$_default_workers}

RETRIEVER_BASE=${RETRIEVER_BASE:-intfloat/multilingual-e5-base}
RETRIEVER_REV=${RETRIEVER_REV:-}
INIT_MODEL=${INIT_MODEL:-}
BATCH_SIZE=${BATCH_SIZE:-128}
ENCODE_BATCH_SIZE=${ENCODE_BATCH_SIZE:-512}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-512}
EPOCHS=${EPOCHS:-3}
STEPS_PER_EPOCH=${STEPS_PER_EPOCH:-1800}
BASE_WEIGHT_SHARE=${BASE_WEIGHT_SHARE:-0.55}
CACHE_FORMAT=${CACHE_FORMAT:-parquet}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-0}

STAGE1_DIR=${STAGE1_DIR:-$RUN_DIR/stage1}
if [ "$FORCE" != 1 ] && [ -s "$STAGE1_DIR/done.json" ]; then
    log "stage1 already complete at $STAGE1_DIR/done.json: skip"
    exit 0
fi

describe_job
log "WORKERS=$WORKERS RETRIEVER_BASE=$RETRIEVER_BASE EPOCHS=$EPOCHS STEPS_PER_EPOCH=$STEPS_PER_EPOCH BASE_WEIGHT_SHARE=$BASE_WEIGHT_SHARE"

stage_dataset_to_local
setup_gpu_env
run_preflight_tests

STAGE1_WORK="$WORK/stage1"
if [ "$FORCE" = 1 ]; then
    rm -rf "$STAGE1_WORK"
fi
mkdir -p "$STAGE1_WORK"

cleaned_args=()
CLEANED_MANIFEST=${CLEANED_MANIFEST:-$ROOT_DIR/data/splits/cleaned_train_focal_manifest.json}
if [ -n "$CLEANED_MANIFEST" ] && [ -s "$CLEANED_MANIFEST" ]; then
    cleaned_args=(--cleaned-manifest "$CLEANED_MANIFEST")
fi

extra_train_args=()
EXTRA_TRAIN_ROWS=${EXTRA_TRAIN_ROWS:-$ROOT_DIR/data/retriever_extra/train.jsonl.gz}
if [ -n "$EXTRA_TRAIN_ROWS" ] && [ -s "$EXTRA_TRAIN_ROWS" ]; then
    extra_train_args=(--extra-train-rows "$EXTRA_TRAIN_ROWS")
fi

rev_args=()
if [ -n "$RETRIEVER_REV" ]; then
    rev_args=(--base-revision "$RETRIEVER_REV")
fi

init_args=()
if [ -n "$INIT_MODEL" ]; then
    if [ -d "$INIT_MODEL" ]; then
        rm -rf "$WORK/stage1_init_model"
        cp -r "$INIT_MODEL" "$WORK/stage1_init_model"
        init_args=(--init-model "$WORK/stage1_init_model")
    else
        init_args=(--init-model "$INIT_MODEL")
    fi
fi

ckpt_args=(--no-gradient-checkpointing)
if [ "$GRADIENT_CHECKPOINTING" = 1 ]; then
    ckpt_args=(--gradient-checkpointing)
fi

force_args=()
if [ "$FORCE" = 1 ]; then
    force_args=(--force)
fi

stage1_extra=()
if [ -n "${STAGE1_ARGS:-}" ]; then
    read -r -a stage1_extra <<< "$STAGE1_ARGS"
fi

log "== stage1_retriever run_all"
run "$PY" -m funder_set_point.stage1_retriever run_all \
    --root-dir "$ROOT_DIR" \
    --work-dir "$STAGE1_WORK" \
    --out-eval-json "$STAGE1_WORK/stage1_retrieval_eval.json" \
    --out-candidates-dir "$STAGE1_WORK/candidates" \
    --workers "$WORKERS" \
    --base-model "$RETRIEVER_BASE" \
    ${init_args[@]+"${init_args[@]}"} \
    ${rev_args[@]+"${rev_args[@]}"} \
    --batch-size "$BATCH_SIZE" \
    --encode-batch-size "$ENCODE_BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --steps-per-epoch "$STEPS_PER_EPOCH" \
    --base-weight-share "$BASE_WEIGHT_SHARE" \
    --cache-format "$CACHE_FORMAT" \
    ${cleaned_args[@]+"${cleaned_args[@]}"} \
    ${extra_train_args[@]+"${extra_train_args[@]}"} \
    ${ckpt_args[@]+"${ckpt_args[@]}"} \
    ${force_args[@]+"${force_args[@]}"} \
    ${stage1_extra[@]+"${stage1_extra[@]}"}

need \
    "$STAGE1_WORK/train_rows.jsonl.gz" \
    "$STAGE1_WORK/retriever/model" \
    "$STAGE1_WORK/retriever/ror_vectors.pt" \
    "$STAGE1_WORK/stage1_retrieval_eval.json" \
    "$STAGE1_WORK/candidates"
has_candidates_files "$STAGE1_WORK/candidates" \
    || die "no *_candidates.{parquet,jsonl.gz} files produced in $STAGE1_WORK/candidates"

extra_works_args=()
if [ -n "${EXTRA_WORKS_JSONL:-}" ]; then
    read -r -a _ew_paths <<< "$EXTRA_WORKS_JSONL"
    for ewp in "${_ew_paths[@]}"; do
        if [ -s "$ewp" ]; then
            extra_works_args+=(--extra-works-jsonl "$ewp")
        fi
    done
else
    for candidate in \
        "$ROOT_DIR/data/extra_works/real_mined_works.jsonl.gz" \
        "$ROOT_DIR/data/extra_works/minimal_pair_works.jsonl.gz"; do
        if [ -s "$candidate" ]; then
            extra_works_args+=(--extra-works-jsonl "$candidate")
        fi
    done
fi

if [ ${#extra_works_args[@]} -gt 0 ]; then
    extra_ext="parquet"
    if [ "$CACHE_FORMAT" = "jsonl.gz" ]; then
        extra_ext="jsonl.gz"
    fi
    log "== stage1_retriever cache_extra_works -> $STAGE1_WORK/candidates/extra_candidates.${extra_ext}"
    run "$PY" -m funder_set_point.stage1_retriever cache_extra_works \
        --root-dir "$ROOT_DIR" \
        --model-dir "$STAGE1_WORK/retriever/model" \
        --vectors-path "$STAGE1_WORK/retriever/ror_vectors.pt" \
        --out-path "$STAGE1_WORK/candidates/extra_candidates.${extra_ext}" \
        --cache-format "$CACHE_FORMAT" \
        --batch-size "$EVAL_BATCH_SIZE" \
        --workers "$WORKERS" \
        ${extra_works_args[@]+"${extra_works_args[@]}"}
    need "$STAGE1_WORK/candidates/extra_candidates.${extra_ext}"
fi

write_done_json "$STAGE1_WORK/done.json" "stage1"
atomic_copy_dir "$STAGE1_WORK" "$STAGE1_DIR" "done.json"
log "stage1 finished; outputs synced to $STAGE1_DIR"
