#!/usr/bin/env bash
# Stage 2A warmup pretraining (with optional teacher calibrate_and_assemble rebuild).
#
# Environment overrides:
#   RUN_ID                   Run identifier (default: default)
#   FORCE                    Set 1 to re-run even if $RUN_DIR/stage2a/done.json exists (default: 0)
#   REBUILD_PRETRAIN         Set 1 to re-run `funder_set_point.teacher calibrate_and_assemble` first (default: 0)
#   PRETRAIN_ROWS            Pretraining rows JSONL(.GZ) (default: $ROOT_DIR/data/stage2a_pretrain/train.jsonl.gz)
#   SCORES_PATH              Teacher scores JSONL(.GZ) or shard directory (default: $ROOT_DIR/data/teacher/raw_scores.jsonl.gz)
#   SET_BASE                 Base encoder model (default: jhu-clsp/mmBERT-base)
#   SET_REV                  Base model revision (default: c5955035435e2bf121cde7f3c8863ef52ff35d82)
#   INIT_MODEL               Optional warm-start SetModel checkpoint or HF repo
#   CARD_MAX_TOKENS          Max tokens per ROR card (default: 96)
#   MAX_TOKENS               Max packed sequence tokens (default: 4992)
#   STAGE2A_EPOCHS           Pretraining epochs (default: 1)
#   STAGE2A_BATCH_SIZE       Pretraining batch size (default: 16)
#   STAGE2A_LR               Learning rate (default: 1.5e-5)
#   STAGE2A_WEIGHT_DECAY     Weight decay (default: 0.01)
#   STAGE2A_POS_WEIGHT       Positive-candidate BCE weight (default: 2.0)
#   STAGE2A_CARD_ID_DROPOUT  Card ID dropout probability (default: 0.75)
#   STAGE2A_LOG_EVERY        Logging interval in steps (default: 200)
#   STAGE2A_ARGS             Extra CLI flags for `stage2_set_model pretrain_stage2a`
source "$(dirname "$0")/lib.sh"

FORCE=${FORCE:-0}
REBUILD_PRETRAIN=${REBUILD_PRETRAIN:-0}
SET_BASE=${SET_BASE:-jhu-clsp/mmBERT-base}
SET_REV=${SET_REV:-c5955035435e2bf121cde7f3c8863ef52ff35d82}
INIT_MODEL=${INIT_MODEL:-}
CARD_MAX_TOKENS=${CARD_MAX_TOKENS:-96}
MAX_TOKENS=${MAX_TOKENS:-4992}
STAGE2A_EPOCHS=${STAGE2A_EPOCHS:-1}
STAGE2A_BATCH_SIZE=${STAGE2A_BATCH_SIZE:-16}
STAGE2A_LR=${STAGE2A_LR:-1.5e-5}
STAGE2A_WEIGHT_DECAY=${STAGE2A_WEIGHT_DECAY:-0.01}
STAGE2A_POS_WEIGHT=${STAGE2A_POS_WEIGHT:-2.0}
STAGE2A_CARD_ID_DROPOUT=${STAGE2A_CARD_ID_DROPOUT:-0.75}
STAGE2A_LOG_EVERY=${STAGE2A_LOG_EVERY:-200}

if [ "$FORCE" != 1 ] \
    && [ -s "$RUN_DIR/stage2a/done.json" ] \
    && [ -d "$RUN_DIR/stage2a/stage2a_model" ]; then
    log "stage2a already complete at $RUN_DIR/stage2a/done.json: skip"
    exit 0
fi

describe_job
log "REBUILD_PRETRAIN=$REBUILD_PRETRAIN SET_BASE=$SET_BASE CARD_MAX_TOKENS=$CARD_MAX_TOKENS MAX_TOKENS=$MAX_TOKENS STAGE2A_POS_WEIGHT=$STAGE2A_POS_WEIGHT STAGE2A_CARD_ID_DROPOUT=$STAGE2A_CARD_ID_DROPOUT"

stage_dataset_to_local
setup_gpu_env

PRETRAIN_ROWS=${PRETRAIN_ROWS:-$ROOT_DIR/data/stage2a_pretrain/train.jsonl.gz}

if [ "$REBUILD_PRETRAIN" = 1 ]; then
    ASSEMBLE_WORK="$WORK/assemble"
    rm -rf "$ASSEMBLE_WORK"
    mkdir -p "$ASSEMBLE_WORK"

    SCORES_PATH=${SCORES_PATH:-$ROOT_DIR/data/teacher/raw_scores.jsonl.gz}
    need "$SCORES_PATH"

    STAGE1_DIR=${STAGE1_DIR:-$RUN_DIR/stage1}
    ret_args=()
    if [ -d "$STAGE1_DIR/retriever/model" ] && [ -f "$STAGE1_DIR/retriever/ror_vectors.pt" ]; then
        rm -rf "$WORK/stage1_retriever"
        mkdir -p "$WORK/stage1_retriever"
        cp -r "$STAGE1_DIR/retriever/model" "$WORK/stage1_retriever/model"
        cp "$STAGE1_DIR/retriever/ror_vectors.pt" "$WORK/stage1_retriever/ror_vectors.pt"
        ret_args=(
            --trained-retriever-dir "$WORK/stage1_retriever/model"
            --trained-vectors-path "$WORK/stage1_retriever/ror_vectors.pt"
        )
    fi

    extra_synth_args=()
    for candidate in \
        "$ROOT_DIR/data/synthetic/messy_surface.jsonl.gz" \
        "$ROOT_DIR/data/synthetic/minimal_pairs.jsonl.gz" \
        "$ROOT_DIR/data/synthetic/real_mined_positives.jsonl.gz"; do
        if [ -s "$candidate" ]; then
            extra_synth_args+=(--extra-synthetic-jsonl "$candidate")
        fi
    done

    cleaned_args=()
    if [ -s "$ROOT_DIR/data/splits/cleaned_train_focal_manifest.json" ]; then
        cleaned_args=(--cleaned-manifest "$ROOT_DIR/data/splits/cleaned_train_focal_manifest.json")
    fi

    log "== teacher calibrate_and_assemble"
    run "$PY" -m funder_set_point.teacher calibrate_and_assemble \
        --root-dir "$ROOT_DIR" \
        --scores-path "$SCORES_PATH" \
        --out-dir "$ASSEMBLE_WORK" \
        ${ret_args[@]+"${ret_args[@]}"} \
        ${cleaned_args[@]+"${cleaned_args[@]}"} \
        ${extra_synth_args[@]+"${extra_synth_args[@]}"}

    need "$ASSEMBLE_WORK/stage2a_pretrain.jsonl.gz"
    write_done_json "$ASSEMBLE_WORK/done.json" "teacher_assemble"
    atomic_copy_dir "$ASSEMBLE_WORK" "$RUN_DIR/assemble" "done.json"
    PRETRAIN_ROWS="$ASSEMBLE_WORK/stage2a_pretrain.jsonl.gz"
fi

need "$PRETRAIN_ROWS"

STAGE2A_WORK="$WORK/stage2a"
rm -rf "$STAGE2A_WORK"
mkdir -p "$STAGE2A_WORK"

init_args=()
if [ -n "$INIT_MODEL" ]; then
    if [ -d "$INIT_MODEL" ]; then
        rm -rf "$WORK/stage2a_init_model"
        cp -r "$INIT_MODEL" "$WORK/stage2a_init_model"
        init_args=(--init-model "$WORK/stage2a_init_model")
    else
        init_args=(--init-model "$INIT_MODEL")
    fi
fi

rev_args=()
if [ -n "$SET_REV" ]; then
    rev_args=(--base-revision "$SET_REV")
fi

overwrite_flag=()
if [ "$FORCE" = 1 ]; then
    overwrite_flag=(--overwrite)
fi

stage2a_extra=()
if [ -n "${STAGE2A_ARGS:-}" ]; then
    read -r -a stage2a_extra <<< "$STAGE2A_ARGS"
fi

log "== stage2_set_model pretrain_stage2a"
run "$PY" -m funder_set_point.stage2_set_model pretrain_stage2a \
    --root-dir "$ROOT_DIR" \
    --pretrain-rows "$PRETRAIN_ROWS" \
    --out-dir "$STAGE2A_WORK" \
    --base "$SET_BASE" \
    ${rev_args[@]+"${rev_args[@]}"} \
    ${init_args[@]+"${init_args[@]}"} \
    --epochs "$STAGE2A_EPOCHS" \
    --batch-size "$STAGE2A_BATCH_SIZE" \
    --lr "$STAGE2A_LR" \
    --weight-decay "$STAGE2A_WEIGHT_DECAY" \
    --pos-weight "$STAGE2A_POS_WEIGHT" \
    --card-id-dropout "$STAGE2A_CARD_ID_DROPOUT" \
    --query-max-tokens 384 \
    --card-max-tokens "$CARD_MAX_TOKENS" \
    --max-tokens "$MAX_TOKENS" \
    --seed 1363 \
    --log-every "$STAGE2A_LOG_EVERY" \
    ${overwrite_flag[@]+"${overwrite_flag[@]}"} \
    ${stage2a_extra[@]+"${stage2a_extra[@]}"}

need "$STAGE2A_WORK/stage2a_model" "$STAGE2A_WORK/stage2a_summary.json"
write_done_json "$STAGE2A_WORK/done.json" "stage2a"
atomic_copy_dir "$STAGE2A_WORK" "$RUN_DIR/stage2a" "done.json"
log "stage2a finished; outputs synced to $RUN_DIR/stage2a"
