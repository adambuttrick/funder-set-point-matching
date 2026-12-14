#!/usr/bin/env bash
# Shared environment, dataset staging, and atomic bucket-sync helpers for HF Jobs.
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_PROGRESS_BARS=1

CODE=${CODE:-/code}
WORK=${WORK:-/tmp/work}
BUCKET_ROOT=${BUCKET_ROOT:-/bucket/funder-set-point-matching}
RUN_ID=${RUN_ID:-default}
RUN_DIR=${RUN_DIR:-$BUCKET_ROOT/runs/$RUN_ID}
DATASET_DIR=${DATASET_DIR:-/dataset}
STAGE_LOCAL=${STAGE_LOCAL:-1}
mkdir -p "$WORK"
export CODE WORK BUCKET_ROOT RUN_ID RUN_DIR DATASET_DIR STAGE_LOCAL

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
run() { log "+ $*"; "$@"; }
die() { log "error: $*"; exit 1; }

cpus() {
    local q p
    if [ -r /sys/fs/cgroup/cpu.max ] && read -r q p < /sys/fs/cgroup/cpu.max && [ "$q" != max ]; then
        echo $(( (q + p - 1) / p ))
    elif command -v nproc >/dev/null 2>&1; then
        nproc
    elif command -v sysctl >/dev/null 2>&1; then
        sysctl -n hw.ncpu
    else
        echo 1
    fi
}

gpus() {
    if [ -n "${CUDA_VISIBLE_DEVICES+x}" ]; then
        awk -F',' '{
            n = 0
            for (i = 1; i <= NF; i++) {
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", $i)
                v = tolower($i)
                if (v != "" && v != "-1" && v != "none" && v != "nodevfiles") n++
            }
            print n
        }' <<< "$CUDA_VISIBLE_DEVICES"
    elif command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi -L | grep -c '^GPU' || true
    else
        echo 0
    fi
}

need() {
    local x
    for x in "$@"; do
        [ -e "$x" ] || die "required path does not exist: $x"
    done
}

describe_job() {
    log "RUN_ID=$RUN_ID RUN_DIR=$RUN_DIR DATASET_DIR=$DATASET_DIR $(cpus) vCPU, $(gpus) GPU"
    if command -v nvidia-smi >/dev/null 2>&1 && [ "$(gpus)" -gt 0 ]; then
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >&2
    fi
}

stage_dataset_to_local() {
    local stage_mode=${STAGE_MODE:-full}
    if [ "$stage_mode" != "full" ] && [ "$stage_mode" != "inference" ]; then
        die "STAGE_MODE must be full or inference (got $stage_mode)"
    fi

    if [ "$STAGE_LOCAL" = 0 ]; then
        ROOT_DIR=${ROOT_DIR:-$DATASET_DIR}
        export ROOT_DIR
        if [ "$stage_mode" = "inference" ]; then
            need "$ROOT_DIR/data/ror_records/records.jsonl.gz"
            log "using dataset directly at $ROOT_DIR (mode=inference)"
        else
            need \
                "$ROOT_DIR/data/ror_records/records.jsonl.gz" \
                "$ROOT_DIR/data/splits/ror_strata_metadata.json.gz"
            log "using dataset directly at $ROOT_DIR"
        fi
        return 0
    fi

    ROOT_DIR=${ROOT_DIR:-$WORK/dataset}
    export ROOT_DIR

    if [ "$stage_mode" = "inference" ]; then
        if { [ -e "$ROOT_DIR/data/.staged" ] || [ -e "$ROOT_DIR/data/.staged_inference" ]; } \
            && [ -e "$ROOT_DIR/data/ror_records/records.jsonl.gz" ]; then
            log "inference dataset already staged at $ROOT_DIR/data"
            return 0
        fi
        if [ -d "$DATASET_DIR/data" ]; then
            need "$DATASET_DIR/data/ror_records/records.jsonl.gz"
            mkdir -p "$ROOT_DIR/data"
            rm -f "$ROOT_DIR/data/.staged_inference"
            log "staging inference dataset from $DATASET_DIR/data to $ROOT_DIR/data"
            rm -rf "$ROOT_DIR/data/.ror_records.tmp" "$ROOT_DIR/data/.lookups.tmp"
            cp -r "$DATASET_DIR/data/ror_records" "$ROOT_DIR/data/.ror_records.tmp"
            rm -rf "$ROOT_DIR/data/ror_records"
            mv "$ROOT_DIR/data/.ror_records.tmp" "$ROOT_DIR/data/ror_records"
            if [ -d "$DATASET_DIR/data/lookups" ]; then
                cp -r "$DATASET_DIR/data/lookups" "$ROOT_DIR/data/.lookups.tmp"
                rm -rf "$ROOT_DIR/data/lookups"
                mv "$ROOT_DIR/data/.lookups.tmp" "$ROOT_DIR/data/lookups"
            fi
            sync || true
            touch "$ROOT_DIR/data/.staged_inference"
        fi
        need "$ROOT_DIR/data/ror_records/records.jsonl.gz"
        return 0
    fi

    if [ ! -e "$ROOT_DIR/data/.staged" ]; then
        need \
            "$DATASET_DIR/data/ror_records/records.jsonl.gz" \
            "$DATASET_DIR/data/splits/ror_strata_metadata.json.gz"
        mkdir -p "$ROOT_DIR"
        rm -rf "$ROOT_DIR/data"
        log "staging dataset from $DATASET_DIR/data to $ROOT_DIR/data"
        cp -r "$DATASET_DIR/data" "$ROOT_DIR/data"
        sync || true
        touch "$ROOT_DIR/data/.staged"
    else
        log "dataset already staged at $ROOT_DIR/data"
    fi

    need \
        "$ROOT_DIR/data/ror_records/records.jsonl.gz" \
        "$ROOT_DIR/data/splits/ror_strata_metadata.json.gz"
}

has_candidates_files() {
    local dir=$1
    compgen -G "$dir/*_candidates.parquet" >/dev/null \
        || compgen -G "$dir/*_candidates.jsonl.gz" >/dev/null
}

setup_gpu_env() {
    if [ -n "${PY:-}" ] && [ -x "${PY:-}" ]; then
        export PYTHONPATH="$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
        return
    fi

    need "$CODE/jobs/requirements-gpu.txt"
    rm -rf "$WORK/venv"
    run uv venv -q -p 3.12 "$WORK/venv"
    run uv pip install -q --python "$WORK/venv/bin/python" -r "$CODE/jobs/requirements-gpu.txt"
    run uv pip install -q --python "$WORK/venv/bin/python" --no-deps -e "$CODE"

    export PYTHONPATH="$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
    PY="$WORK/venv/bin/python"
    export PY

    local n_gpus
    n_gpus=$(gpus)
    if [ "$n_gpus" -gt 0 ]; then
        if command -v nvidia-smi >/dev/null 2>&1; then
            nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >&2 || true
        fi
        "$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count()); assert torch.cuda.is_available(), 'CUDA is not available'" \
            || die "CUDA verification failed"
        if [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ]; then
            # Without flash-attn the set model falls back to padded SDPA (~5x slower).
            "$PY" -c "import flash_attn; print('flash_attn', flash_attn.__version__)" \
                || die "flash_attn verification failed"
        fi
    else
        "$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())" \
            || die "PyTorch verification failed"
    fi
}

_copy_dir_excluding_sentinel() {
    local src=$1 dst=$2 rel_sentinel=$3
    local item base head tail

    mkdir -p "$dst"
    if [[ "$rel_sentinel" == */* ]]; then
        head=${rel_sentinel%%/*}
        tail=${rel_sentinel#*/}
        while IFS= read -r -d '' item; do
            base=$(basename "$item")
            if [ "$base" = "$head" ]; then
                _copy_dir_excluding_sentinel "$item" "$dst/$base" "$tail"
            else
                rm -rf "$dst/$base"
                cp -r "$item" "$dst/$base"
            fi
        done < <(find "$src" -mindepth 1 -maxdepth 1 -print0)
    else
        while IFS= read -r -d '' item; do
            base=$(basename "$item")
            [ "$base" = "$rel_sentinel" ] && continue
            rm -rf "$dst/$base"
            cp -r "$item" "$dst/$base"
        done < <(find "$src" -mindepth 1 -maxdepth 1 -print0)
    fi
}

ensure_hf_sync_py() {
    if [ ! -x "$WORK/hf_sync_venv/bin/python" ]; then
        uv venv -q -p 3.12 "$WORK/hf_sync_venv"
        uv pip install -q --python "$WORK/hf_sync_venv/bin/python" "huggingface_hub>=2.2.0"
    fi
}

hf_upload_file() {  # SRC DST_PATH
    local src=${1:?usage: hf_upload_file SRC DST_PATH}
    local dst=${2:?usage: hf_upload_file SRC DST_PATH}
    [ -e "$src" ] || die "hf_upload_file: missing source: $src"
    if [[ "$dst" == /bucket/* ]] && command -v uv >/dev/null 2>&1 && [ -n "${HF_TOKEN:-}" ]; then
        ensure_hf_sync_py
        local bucket_id=${BUCKET:-adambuttrick/funder-set-point-matching-jobs}
        local rel_dst=${dst#/bucket/}
        "$WORK/hf_sync_venv/bin/python" - "$bucket_id" "$src" "$rel_dst" <<'PY' \
            || die "hf_upload_file: batch_bucket_files failed for $dst"
import sys
from huggingface_hub import batch_bucket_files

bucket_id, src_path, rel_dst = sys.argv[1], sys.argv[2], sys.argv[3].lstrip("/")
batch_bucket_files(bucket_id, add=[(src_path, rel_dst)])
PY
        mkdir -p "$(dirname "$dst")" 2>/dev/null || true
        cp "$src" "$dst" 2>/dev/null || true
        return 0
    fi
    mkdir -p "$(dirname "$dst")"
    cp "$src" "$dst"
    sync || true
}

atomic_copy_dir() {  # SRC DST SENTINEL
    local src=${1:?usage: atomic_copy_dir SRC DST SENTINEL}
    local dst=${2:?usage: atomic_copy_dir SRC DST SENTINEL}
    local sentinel=${3:?usage: atomic_copy_dir SRC DST SENTINEL}

    [ -d "$src" ] || die "atomic_copy_dir: source directory does not exist: $src"
    [ -s "$src/$sentinel" ] || die "atomic_copy_dir: source sentinel missing or empty: $src/$sentinel"

    log "syncing $src -> $dst (sentinel: $sentinel)"
    if [[ "$dst" == /bucket/* ]] && command -v uv >/dev/null 2>&1 && [ -n "${HF_TOKEN:-}" ]; then
        ensure_hf_sync_py
        local bucket_id=${BUCKET:-adambuttrick/funder-set-point-matching-jobs}
        local rel_dst=${dst#/bucket/}
        "$WORK/hf_sync_venv/bin/python" - "$bucket_id" "$src" "$rel_dst" "$sentinel" <<'PY' \
            || die "atomic_copy_dir: batch_bucket_files failed for $dst"
import os, sys
from huggingface_hub import batch_bucket_files

bucket_id, src_dir, rel_dst, sentinel = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3].strip("/"),
    sys.argv[4].lstrip("/"),
)
non_sentinel = []
for root, _, files in os.walk(src_dir):
    for fn in sorted(files):
        full = os.path.join(root, fn)
        rel = os.path.relpath(full, src_dir).replace(os.sep, "/")
        if rel == sentinel:
            continue
        non_sentinel.append((full, f"{rel_dst}/{rel}"))

if non_sentinel:
    batch_bucket_files(bucket_id, add=non_sentinel)

sentinel_src = os.path.join(src_dir, sentinel)
batch_bucket_files(bucket_id, add=[(sentinel_src, f"{rel_dst}/{sentinel}")])
PY
        mkdir -p "$dst" 2>/dev/null || true
        _copy_dir_excluding_sentinel "$src" "$dst" "$sentinel" 2>/dev/null || true
        mkdir -p "$(dirname "$dst/$sentinel")" 2>/dev/null || true
        cp "$src/$sentinel" "$dst/$sentinel" 2>/dev/null || true
        log "synced $src -> hf://buckets/$bucket_id/$rel_dst (sentinel: $sentinel)"
        return 0
    fi

    mkdir -p "$dst"
    rm -f "$dst/$sentinel"

    _copy_dir_excluding_sentinel "$src" "$dst" "$sentinel"
    sync || true

    mkdir -p "$(dirname "$dst/$sentinel")"
    cp "$src/$sentinel" "$dst/$sentinel"
    sync || true

    [ -s "$dst/$sentinel" ] || die "atomic_copy_dir: failed to verify non-empty sentinel at $dst/$sentinel"
}

write_done_json() {  # PATH STEP
    local path=$1 step=$2
    if [ -s "$path" ]; then
        return
    fi
    mkdir -p "$(dirname "$path")"
    "${PY:-python3}" - "$path" "$step" "$RUN_ID" <<'PY'
import json, sys
from datetime import datetime, timezone

out_path, step, run_id = sys.argv[1], sys.argv[2], sys.argv[3]
payload = {
    "step": step,
    "run_id": run_id,
    "completed_at": datetime.now(timezone.utc).isoformat(),
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
PY
}

run_preflight_tests() {
    if [ "${RUN_TESTS:-0}" = 1 ]; then
        local unset_args=(
            -u AUDIT_ARGS -u AUGMENT -u BASE_WEIGHT_SHARE -u BATCH_SIZE -u BUCKET -u BUCKET_ROOT
            -u CACHE_FORMAT -u CANDIDATES_DIR -u CARD_MAX_TOKENS -u CLEANED_MANIFEST -u CODE
            -u CONCURRENCY -u DATASET -u DATASET_DIR -u DEDUP_CACHE -u ENCODE_BATCH_SIZE -u EPOCHS
            -u EVAL_ARGS -u EVAL_BATCH_SIZE -u EVAL_BATCH_TOKENS -u EVAL_BOOTSTRAP -u EVAL_OUT
            -u EXTRA_TRAIN_ROWS -u EXTRA_WORKS_JSONL -u FAST -u FAST_ARGS -u FAST_CACHE -u FAST_MODEL
            -u FAST_MODEL_DIR -u FAST_OUT -u FOLD -u FOLDS -u FORCE -u GRADIENT_CHECKPOINTING -u HF_BIN
            -u IMAGE -u INIT_MODEL -u INPUT -u MASK_MENTIONS -u MATCH_ARGS -u MAX_TOKENS -u MODE
            -u MODEL_DIR -u MODEL_REPO -u MODEL_REVISION -u NAMESPACE -u NUM_FOLDS -u OUT -u PARTITION
            -u POS_WEIGHT -u PRETRAIN_ROWS -u PROCS_PER_GPU -u QUANTIZE_INDEX -u REBUILD_PRETRAIN
            -u RETRIEVER -u RETRIEVER_BASE -u RETRIEVER_REPO -u RETRIEVER_REV -u ROOT_DIR -u RUN_DIR
            -u RUN_EVAL -u RUN_ID -u RUN_SCORECARD -u RUN_TESTS -u RUN_WILD -u SCORE_ARGS -u SCORE_PY
            -u SCORE_TIMEOUT -u SCORES_PATH -u SET_BASE -u SET_MODEL -u SET_MODEL_REPO -u SET_REV
            -u SHARD -u SHARD_LIST -u SHARDS -u SKIP_IF_DONE -u STAGE_LOCAL -u STAGE_MODE
            -u STAGE1_ARGS -u STAGE1_DIR -u STAGE2_BATCH_SIZE -u STAGE2_CARD_ID_DROPOUT
            -u STAGE2_EPOCHS -u STAGE2_FOLD_ARGS -u STAGE2_LOG_EVERY -u STAGE2_LR -u STAGE2A_ARGS
            -u STAGE2A_BATCH_SIZE -u STAGE2A_CARD_ID_DROPOUT -u STAGE2A_EPOCHS -u STAGE2A_LOG_EVERY
            -u STAGE2A_LR -u STAGE2A_POS_WEIGHT -u STAGE2A_ROWS -u STAGE2A_WEIGHT_DECAY
            -u STARTLUX_DECIDE -u STEPS_PER_EPOCH -u TRAIN_FINAL_ARGS -u UNDERLABEL_THRESH
            -u UPSTREAM_ROOT -u UPSTREAM_STAGE1_DIR -u UPSTREAM_STAGE2_DIR -u UPSTREAM_STAGE2_ROOT
            -u UPSTREAM_STAGE2A_DIR -u VECTORS -u VLLM_PORT -u VLLM_VENV -u VLLM_VERSION
            -u WILD_ANNOTATIONS -u WILD_ARGS -u WILD_PERM1 -u WILD_WORKS -u WORK -u WORKERS
        )
        if "$PY" -c "import pytest" >/dev/null 2>&1; then
            log "== pre-flight pytest suite"
            (cd "$CODE" && run env "${unset_args[@]}" "$PY" -m pytest -q)
        else
            log "== pre-flight unittest suite"
            (cd "$CODE" && run env "${unset_args[@]}" "$PY" -m unittest discover -s tests -v)
        fi
    fi
}
