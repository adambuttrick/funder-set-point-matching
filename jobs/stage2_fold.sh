#!/usr/bin/env bash
# Stage 2B out-of-fold CV worker (submitted with --folds 5 for FOLD=0..4).
#
# Required environment:
#   FOLD                    Fold index in 0..NUM_FOLDS-1 (e.g. 0..4)
#
# Environment overrides:
#   RUN_ID                  Run identifier (default: default)
#   NUM_FOLDS               Total CV folds (default: 5)
#   FORCE                   Set 1 to re-run even if fold_${FOLD}/done.json exists (default: 0)
#   STAGE1_DIR              Stage 1 output dir (default: $RUN_DIR/stage1)
#   INIT_MODEL              Stage 2A model dir (default: $RUN_DIR/stage2a/stage2a_model)
#   CLEANED_MANIFEST        Cleaned manifest JSON (default: $ROOT_DIR/data/splits/cleaned_train_focal_manifest.json)
#   SET_BASE                Base encoder model (default: jhu-clsp/mmBERT-base)
#   SET_REV                 Base model revision (default: c5955035435e2bf121cde7f3c8863ef52ff35d82)
#   CARD_MAX_TOKENS         Max tokens per ROR card (default: 96)
#   MAX_TOKENS              Max packed sequence tokens (default: 4992)
#   POS_WEIGHT              Positive-candidate BCE weight on contextual modes (default: 2.0)
#   STAGE2_EPOCHS           Training epochs (default: 2)
#   STAGE2_BATCH_SIZE       Training batch size (default: 16)
#   STAGE2_LR               Learning rate (default: 1e-5)
#   STAGE2_LOG_EVERY        Logging interval in steps (default: 200)
#   MASK_MENTIONS           Set 1 to enable mention masking, 0 to disable (default: 1)
#   AUGMENT                 Set 1 to enable training augmentations, 0 to disable (default: 1)
#   STAGE2_CARD_ID_DROPOUT  Card ID dropout probability (default: 0.75)
#   EXTRA_WORKS_JSONL       Optional space-separated extra works JSONL(.GZ) paths
#   STAGE2_FOLD_ARGS        Extra CLI flags for `stage2_set_model train_fold`
source "$(dirname "$0")/lib.sh"

: "${FOLD:?set FOLD (0..4)}"
NUM_FOLDS=${NUM_FOLDS:-5}
FORCE=${FORCE:-0}
STAGE1_DIR=${STAGE1_DIR:-$RUN_DIR/stage1}
INIT_MODEL=${INIT_MODEL:-$RUN_DIR/stage2a/stage2a_model}
SET_BASE=${SET_BASE:-jhu-clsp/mmBERT-base}
SET_REV=${SET_REV:-c5955035435e2bf121cde7f3c8863ef52ff35d82}
CARD_MAX_TOKENS=${CARD_MAX_TOKENS:-96}
MAX_TOKENS=${MAX_TOKENS:-4992}
POS_WEIGHT=${POS_WEIGHT:-2.0}
STAGE2_EPOCHS=${STAGE2_EPOCHS:-2}
STAGE2_BATCH_SIZE=${STAGE2_BATCH_SIZE:-16}
STAGE2_LR=${STAGE2_LR:-1e-5}
STAGE2_LOG_EVERY=${STAGE2_LOG_EVERY:-200}
MASK_MENTIONS=${MASK_MENTIONS:-1}
AUGMENT=${AUGMENT:-1}
STAGE2_CARD_ID_DROPOUT=${STAGE2_CARD_ID_DROPOUT:-0.75}

[[ "$NUM_FOLDS" =~ ^[1-9][0-9]*$ ]] || die "NUM_FOLDS must be a positive integer (got $NUM_FOLDS)"
[[ "$FOLD" =~ ^[0-9]+$ ]] && [ "$FOLD" -lt "$NUM_FOLDS" ] \
    || die "FOLD must be an integer in 0..$((NUM_FOLDS - 1)) (got $FOLD)"

if [ "$FORCE" != 1 ] \
    && [ -s "$RUN_DIR/stage2_oof/fold_${FOLD}/done.json" ] \
    && [ -s "$RUN_DIR/stage2_oof/oof_fold_${FOLD}.parquet" ]; then
    log "stage2 fold $FOLD already complete at $RUN_DIR/stage2_oof/fold_${FOLD}/done.json: skip"
    exit 0
fi

need "$STAGE1_DIR/done.json" "$STAGE1_DIR/candidates" "$INIT_MODEL"

describe_job
log "FOLD=$FOLD/$NUM_FOLDS STAGE1_DIR=$STAGE1_DIR INIT_MODEL=$INIT_MODEL CARD_MAX_TOKENS=$CARD_MAX_TOKENS MAX_TOKENS=$MAX_TOKENS POS_WEIGHT=$POS_WEIGHT MASK_MENTIONS=$MASK_MENTIONS AUGMENT=$AUGMENT DROPOUT=$STAGE2_CARD_ID_DROPOUT"

stage_dataset_to_local
setup_gpu_env

log "copying stage1 candidates and stage2a model locally"
rm -rf "$WORK/candidates" "$WORK/stage2a_model"
cp -r "$STAGE1_DIR/candidates" "$WORK/candidates"
cp -r "$INIT_MODEL" "$WORK/stage2a_model"
has_candidates_files "$WORK/candidates" \
    || die "no *_candidates.{parquet,jsonl.gz} files found in $WORK/candidates"

cleaned_args=()
CLEANED_MANIFEST=${CLEANED_MANIFEST:-$ROOT_DIR/data/splits/cleaned_train_focal_manifest.json}
if [ -n "$CLEANED_MANIFEST" ] && [ -s "$CLEANED_MANIFEST" ]; then
    cleaned_args=(--cleaned-manifest "$CLEANED_MANIFEST")
fi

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

FOLD_WORK="$WORK/stage2_oof_fold_${FOLD}"
rm -rf "$FOLD_WORK"
mkdir -p "$FOLD_WORK/fold_${FOLD}"

rev_args=()
if [ -n "$SET_REV" ]; then
    rev_args=(--base-revision "$SET_REV")
fi

mask_flag=(--no-mask-mentions)
if [ "$MASK_MENTIONS" = 1 ]; then
    mask_flag=(--mask-mentions)
fi

augment_flag=(--no-augment)
if [ "$AUGMENT" = 1 ]; then
    augment_flag=(--augment)
fi

overwrite_flag=()
if [ "$FORCE" = 1 ]; then
    overwrite_flag=(--overwrite)
fi

fold_extra=()
if [ -n "${STAGE2_FOLD_ARGS:-}" ]; then
    read -r -a fold_extra <<< "$STAGE2_FOLD_ARGS"
fi

log "== stage2_set_model train_fold FOLD=$FOLD"
run "$PY" -m funder_set_point.stage2_set_model train_fold \
    --fold "$FOLD" \
    --n-folds "$NUM_FOLDS" \
    --root-dir "$ROOT_DIR" \
    --candidates-dir "$WORK/candidates" \
    --out-dir "$FOLD_WORK" \
    --base "$SET_BASE" \
    ${rev_args[@]+"${rev_args[@]}"} \
    --init-model "$WORK/stage2a_model" \
    ${cleaned_args[@]+"${cleaned_args[@]}"} \
    ${extra_works_args[@]+"${extra_works_args[@]}"} \
    --epochs "$STAGE2_EPOCHS" \
    --batch-size "$STAGE2_BATCH_SIZE" \
    --lr "$STAGE2_LR" \
    --pos-weight "$POS_WEIGHT" \
    --card-max-tokens "$CARD_MAX_TOKENS" \
    --max-tokens "$MAX_TOKENS" \
    --log-every "$STAGE2_LOG_EVERY" \
    --card-id-dropout "$STAGE2_CARD_ID_DROPOUT" \
    ${mask_flag[@]+"${mask_flag[@]}"} \
    ${augment_flag[@]+"${augment_flag[@]}"} \
    ${overwrite_flag[@]+"${overwrite_flag[@]}"} \
    ${fold_extra[@]+"${fold_extra[@]}"}

need \
    "$FOLD_WORK/fold_${FOLD}/model" \
    "$FOLD_WORK/oof_fold_${FOLD}.parquet"

write_done_json "$FOLD_WORK/fold_${FOLD}/done.json" "stage2_fold_${FOLD}"
atomic_copy_dir "$FOLD_WORK" "$RUN_DIR/stage2_oof" "fold_${FOLD}/done.json"
log "stage2 fold $FOLD finished; outputs synced to $RUN_DIR/stage2_oof"
