#!/usr/bin/env bash
# Stage 2B Layer-3 OOF audit + mode-conditioned Platt calibration + final training + scorecard evaluation.
#
# Environment overrides:
#   RUN_ID                  Run identifier (default: default)
#   NUM_FOLDS               Total CV folds expected (default: 5)
#   FORCE                   Set 1 to re-run already-completed sub-stages (default: 0)
#   RUN_EVAL                Set 1 (default) to run evaluate_scorecard after train_final; 0 to skip
#   STAGE1_DIR              Stage 1 output dir (default: $RUN_DIR/stage1)
#   INIT_MODEL              Stage 2A warmup model dir (default: $RUN_DIR/stage2a/stage2a_model)
#   CLEANED_MANIFEST        Optional prior cleaned manifest JSON (default: $ROOT_DIR/data/splits/cleaned_train_focal_manifest.json)
#   SET_BASE                Base encoder model (default: jhu-clsp/mmBERT-base)
#   SET_REV                 Base model revision (default: c5955035435e2bf121cde7f3c8863ef52ff35d82)
#   CARD_MAX_TOKENS         Max tokens per ROR card (default: 96)
#   MAX_TOKENS              Max packed sequence tokens (default: 4992)
#   POS_WEIGHT              Positive-candidate BCE weight on contextual modes (default: 2.0)
#   UNDERLABEL_THRESH       Under-labeling audit threshold (default: 0.70)
#   MASK_MENTIONS           Set 1 to enable mention masking, 0 to disable (default: 1)
#   AUGMENT                 Set 1 to enable training augmentations, 0 to disable (default: 1)
#   STAGE2_EPOCHS           Training epochs for train_final (default: 2)
#   STAGE2_BATCH_SIZE       Training batch size for train_final (default: 16)
#   STAGE2_LR               Learning rate for train_final (default: 1e-5)
#   STAGE2_LOG_EVERY        Logging interval in steps (default: 200)
#   STAGE2_CARD_ID_DROPOUT  Card ID dropout probability for train_final (default: 0.75)
#   EXTRA_WORKS_JSONL       Optional space-separated extra works JSONL(.GZ) paths
#   EVAL_BATCH_SIZE         Padded fallback batch size for evaluate_scorecard (default: 32)
#   EVAL_BATCH_TOKENS       FA2 packed token budget for evaluate_scorecard (default: 65536)
#   EVAL_BOOTSTRAP          Cluster bootstrap resamples (default: 1000)
#   AUDIT_ARGS              Extra CLI flags for `stage2_set_model audit_and_calibrate`
#   TRAIN_FINAL_ARGS        Extra CLI flags for `stage2_set_model train_final`
#   EVAL_ARGS               Extra CLI flags for `evaluate_scorecard`
source "$(dirname "$0")/lib.sh"

NUM_FOLDS=${NUM_FOLDS:-5}
FORCE=${FORCE:-0}
RUN_EVAL=${RUN_EVAL:-1}
STAGE1_DIR=${STAGE1_DIR:-$RUN_DIR/stage1}
INIT_MODEL=${INIT_MODEL:-$RUN_DIR/stage2a/stage2a_model}
SET_BASE=${SET_BASE:-jhu-clsp/mmBERT-base}
SET_REV=${SET_REV:-c5955035435e2bf121cde7f3c8863ef52ff35d82}
CARD_MAX_TOKENS=${CARD_MAX_TOKENS:-96}
MAX_TOKENS=${MAX_TOKENS:-4992}
POS_WEIGHT=${POS_WEIGHT:-2.0}
UNDERLABEL_THRESH=${UNDERLABEL_THRESH:-0.70}
MASK_MENTIONS=${MASK_MENTIONS:-1}
AUGMENT=${AUGMENT:-1}
STAGE2_EPOCHS=${STAGE2_EPOCHS:-2}
STAGE2_BATCH_SIZE=${STAGE2_BATCH_SIZE:-16}
STAGE2_LR=${STAGE2_LR:-1e-5}
STAGE2_LOG_EVERY=${STAGE2_LOG_EVERY:-200}
STAGE2_CARD_ID_DROPOUT=${STAGE2_CARD_ID_DROPOUT:-0.75}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-32}
EVAL_BATCH_TOKENS=${EVAL_BATCH_TOKENS:-65536}
EVAL_BOOTSTRAP=${EVAL_BOOTSTRAP:-1000}

[[ "$NUM_FOLDS" =~ ^[1-9][0-9]*$ ]] || die "NUM_FOLDS must be a positive integer (got $NUM_FOLDS)"

need "$STAGE1_DIR/done.json" "$STAGE1_DIR/candidates" "$INIT_MODEL"
for ((f = 0; f < NUM_FOLDS; f++)); do
    need \
        "$RUN_DIR/stage2_oof/fold_${f}/done.json" \
        "$RUN_DIR/stage2_oof/oof_fold_${f}.parquet"
done

describe_job
log "NUM_FOLDS=$NUM_FOLDS STAGE1_DIR=$STAGE1_DIR INIT_MODEL=$INIT_MODEL CARD_MAX_TOKENS=$CARD_MAX_TOKENS MAX_TOKENS=$MAX_TOKENS POS_WEIGHT=$POS_WEIGHT UNDERLABEL_THRESH=$UNDERLABEL_THRESH MASK_MENTIONS=$MASK_MENTIONS AUGMENT=$AUGMENT"

stage_dataset_to_local
setup_gpu_env

log "copying stage1 candidates, stage2a model, and OOF parquets locally"
rm -rf "$WORK/candidates" "$WORK/stage2a_model" "$WORK/oof"
cp -r "$STAGE1_DIR/candidates" "$WORK/candidates"
cp -r "$INIT_MODEL" "$WORK/stage2a_model"
has_candidates_files "$WORK/candidates" \
    || die "no *_candidates.{parquet,jsonl.gz} files found in $WORK/candidates"

mkdir -p "$WORK/oof"
for ((f = 0; f < NUM_FOLDS; f++)); do
    cp "$RUN_DIR/stage2_oof/oof_fold_${f}.parquet" "$WORK/oof/oof_fold_${f}.parquet"
done

pre_cleaned_args=()
CLEANED_MANIFEST=${CLEANED_MANIFEST:-$ROOT_DIR/data/splits/cleaned_train_focal_manifest.json}
if [ -n "$CLEANED_MANIFEST" ] && [ -s "$CLEANED_MANIFEST" ]; then
    pre_cleaned_args=(--cleaned-manifest "$CLEANED_MANIFEST")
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

audit_extra=()
final_extra=()
eval_extra=()
if [ -n "${AUDIT_ARGS:-}" ]; then read -r -a audit_extra <<< "$AUDIT_ARGS"; fi
if [ -n "${TRAIN_FINAL_ARGS:-}" ]; then read -r -a final_extra <<< "$TRAIN_FINAL_ARGS"; fi
if [ -n "${EVAL_ARGS:-}" ]; then read -r -a eval_extra <<< "$EVAL_ARGS"; fi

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

AUDIT_WORK="$WORK/stage2_audit"
if [ "$FORCE" != 1 ] && [ -s "$RUN_DIR/stage2_audit/done.json" ]; then
    log "== stage2_audit already exists: copying to $AUDIT_WORK"
    rm -rf "$AUDIT_WORK"
    cp -r "$RUN_DIR/stage2_audit" "$AUDIT_WORK"
else
    log "== stage2_set_model audit_and_calibrate"
    rm -rf "$AUDIT_WORK"
    mkdir -p "$AUDIT_WORK"
    run "$PY" -m funder_set_point.stage2_set_model audit_and_calibrate \
        --root-dir "$ROOT_DIR" \
        --oof-dir "$WORK/oof" \
        --out-dir "$AUDIT_WORK" \
        --n-folds "$NUM_FOLDS" \
        --underlabel-prob-threshold "$UNDERLABEL_THRESH" \
        ${pre_cleaned_args[@]+"${pre_cleaned_args[@]}"} \
        ${extra_works_args[@]+"${extra_works_args[@]}"} \
        --out-audit-json "$AUDIT_WORK/oof_layer3_disagreement_audit.json" \
        --out-cleaned-manifest "$AUDIT_WORK/cleaned_train_focal_manifest.json" \
        --out-platt-json "$AUDIT_WORK/platt_params.json" \
        ${audit_extra[@]+"${audit_extra[@]}"}

    need \
        "$AUDIT_WORK/oof_layer3_disagreement_audit.json" \
        "$AUDIT_WORK/cleaned_train_focal_manifest.json" \
        "$AUDIT_WORK/platt_params.json"
    write_done_json "$AUDIT_WORK/done.json" "stage2_audit"
    atomic_copy_dir "$AUDIT_WORK" "$RUN_DIR/stage2_audit" "done.json"
fi

need \
    "$AUDIT_WORK/oof_layer3_disagreement_audit.json" \
    "$AUDIT_WORK/cleaned_train_focal_manifest.json" \
    "$AUDIT_WORK/platt_params.json"

FINAL_WORK="$WORK/stage2_final"
if [ "$FORCE" != 1 ] && [ -s "$RUN_DIR/stage2_final/done.json" ]; then
    log "== stage2_final already exists: copying to $FINAL_WORK"
    rm -rf "$FINAL_WORK"
    cp -r "$RUN_DIR/stage2_final" "$FINAL_WORK"
else
    log "== stage2_set_model train_final"
    rm -rf "$FINAL_WORK"
    mkdir -p "$FINAL_WORK"
    run "$PY" -m funder_set_point.stage2_set_model train_final \
        --root-dir "$ROOT_DIR" \
        --candidates-dir "$WORK/candidates" \
        --cleaned-manifest "$AUDIT_WORK/cleaned_train_focal_manifest.json" \
        --platt-json "$AUDIT_WORK/platt_params.json" \
        --out-dir "$FINAL_WORK" \
        --base "$SET_BASE" \
        ${rev_args[@]+"${rev_args[@]}"} \
        --init-model "$WORK/stage2a_model" \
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
        ${final_extra[@]+"${final_extra[@]}"}

    need "$FINAL_WORK/final_model"
    cp "$AUDIT_WORK/oof_layer3_disagreement_audit.json" "$FINAL_WORK/oof_layer3_disagreement_audit.json"
    cp "$AUDIT_WORK/cleaned_train_focal_manifest.json" "$FINAL_WORK/cleaned_train_focal_manifest.json"
    cp "$AUDIT_WORK/platt_params.json" "$FINAL_WORK/platt_params.json"
    write_done_json "$FINAL_WORK/done.json" "stage2_final"
    atomic_copy_dir "$FINAL_WORK" "$RUN_DIR/stage2_final" "done.json"
fi

need "$FINAL_WORK/final_model"

if [ "$RUN_EVAL" = 1 ]; then
    EVAL_WORK="$WORK/eval"
    if [ "$FORCE" != 1 ] && [ -s "$RUN_DIR/eval/done.json" ]; then
        log "== eval already exists at $RUN_DIR/eval/done.json: skip"
    else
        log "== evaluate_scorecard"
        rm -rf "$EVAL_WORK"
        mkdir -p "$EVAL_WORK/predictions"
        SCORECARD_OUT="$EVAL_WORK/final_evaluation_scorecard.json"
        run "$PY" -m funder_set_point.evaluate_scorecard \
            --root-dir "$ROOT_DIR" \
            --model-dir "$FINAL_WORK/final_model" \
            --candidates-dir "$WORK/candidates" \
            --strata-metadata "$ROOT_DIR/data/splits/ror_strata_metadata.json.gz" \
            --out-scorecard-json "$SCORECARD_OUT" \
            --out-predictions-dir "$EVAL_WORK/predictions" \
            --batch-size "$EVAL_BATCH_SIZE" \
            --batch-tokens "$EVAL_BATCH_TOKENS" \
            --bootstrap "$EVAL_BOOTSTRAP" \
            ${eval_extra[@]+"${eval_extra[@]}"}

        need "$SCORECARD_OUT"
        write_done_json "$EVAL_WORK/done.json" "evaluate"
        atomic_copy_dir "$EVAL_WORK" "$RUN_DIR/eval" "done.json"
    fi
fi

log "stage2_final finished; outputs synced to $RUN_DIR"
