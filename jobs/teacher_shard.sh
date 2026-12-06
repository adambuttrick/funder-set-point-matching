#!/usr/bin/env bash
# StartLux teacher shard scoring worker (1x H200 per shard via --shards N).
#
# Required environment:
#   SHARD            Shard index in 0..SHARDS-1 (set by jobs/submit.sh --shards N)
#   SHARDS           Total shard count (e.g. 8)
#
# Environment overrides:
#   RUN_ID           Run identifier (default: default)
#   FORCE            Set 1 to re-run even if shard done.json exists (default: 0)
#   CONCURRENCY      In-flight requests to vLLM StartLux server (default: 256)
#   SCORE_TIMEOUT    Per-request HTTP timeout in seconds (default: 600)
#   VLLM_PORT        Local vLLM server port (default: 8090)
#   MODEL_REPO       Teacher HF model repo (default: startlux-models/StartLux-Decision-v1.1-27B-Instant)
#   MODEL_REVISION   Pinned model git commit revision
#   VLLM_VERSION     Pinned vLLM version (default: 0.31.0)
#   STARTLUX_DECIDE  Pinned StartLux-Decision archive commit
#   SCORE_ARGS       Extra CLI flags for `funder_set_point.teacher score_shard`
source "$(dirname "$0")/lib.sh"

MODEL_REPO=${MODEL_REPO:-startlux-models/StartLux-Decision-v1.1-27B-Instant}
MODEL_REVISION=${MODEL_REVISION:-32e7d35d74db615c4a059181efbf21c5421f3561}
VLLM_VERSION=${VLLM_VERSION:-0.31.0}
STARTLUX_DECIDE=${STARTLUX_DECIDE:-a99977d9332decc9fb27a2488b4a83b533b6cd5f}

SHARD=${SHARD:?set SHARD}
SHARDS=${SHARDS:?set SHARDS}
FORCE=${FORCE:-0}
CONCURRENCY=${CONCURRENCY:-256}
SCORE_TIMEOUT=${SCORE_TIMEOUT:-600}
VLLM_PORT=${VLLM_PORT:-8090}

[[ "$SHARDS" =~ ^[1-9][0-9]*$ ]] || die "SHARDS must be a positive integer (got $SHARDS)"
[[ "$SHARD" =~ ^[0-9]+$ ]] && [ "$SHARD" -lt "$SHARDS" ] \
    || die "SHARD must be an integer in 0..$((SHARDS - 1)) (got $SHARD)"

SHARD_LABEL="shard-$(printf %02d "$SHARD")-of-$(printf %02d "$SHARDS")"
PART="$RUN_DIR/teacher/$SHARD_LABEL"
REQ_SRC="$RUN_DIR/teacher_prep/shards/$SHARD_LABEL/requests.jsonl.gz"

if [ "$FORCE" != 1 ] && [ -s "$PART/done.json" ] && [ -s "$PART/scores.jsonl" ]; then
    log "teacher_shard $SHARD/$SHARDS already complete at $PART/done.json: skip"
    exit 0
fi

need "$RUN_DIR/teacher_prep/done.json" "$REQ_SRC"

describe_job
log "shard $SHARD of $SHARDS ($SHARD_LABEL) -> $PART"

LOCAL_PART="$WORK/teacher_${SHARD_LABEL}"
rm -rf "$LOCAL_PART"
mkdir -p "$LOCAL_PART/logs" "$PART/logs"

cp "$REQ_SRC" "$WORK/requests.jsonl.gz"
if [ "$FORCE" != 1 ] && [ -s "$PART/scores.jsonl" ]; then
    cp "$PART/scores.jsonl" "$LOCAL_PART/scores.jsonl"
fi

serve_pid=""
cleanup_and_save_logs() {
    if [ -n "${serve_pid:-}" ] && kill -0 "$serve_pid" 2>/dev/null; then
        kill "$serve_pid" 2>/dev/null || true
    fi
    cp "$WORK/serve.log" "$LOCAL_PART/logs/" 2>/dev/null || true
    cp "$WORK/serve.log" "$PART/logs/" 2>/dev/null || true
    cp -r "$WORK/vllm_logs" "$LOCAL_PART/logs/" 2>/dev/null || true
    cp -r "$WORK/vllm_logs" "$PART/logs/" 2>/dev/null || true
}
trap cleanup_and_save_logs EXIT

VLLM_VENV=${VLLM_VENV:-$WORK/vllm}
if [ ! -x "$VLLM_VENV/bin/startlux-decide" ]; then
    log "installing vLLM $VLLM_VERSION and startlux-decide ${STARTLUX_DECIDE:0:7} into $VLLM_VENV"
    rm -rf "$VLLM_VENV"
    uv venv -q -p 3.12 "$VLLM_VENV"
    VIRTUAL_ENV="$VLLM_VENV" uv pip install -q "vllm==$VLLM_VERSION" \
        "startlux-decide @ https://github.com/StartLuxLabs/StartLux-Decision/archive/$STARTLUX_DECIDE.tar.gz"
fi
"$VLLM_VENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)" >&2

if [ ! -d "$WORK/model" ] || [ -z "$(ls -A "$WORK/model" 2>/dev/null || true)" ]; then
    log "downloading model $MODEL_REPO at ${MODEL_REVISION:0:7} to $WORK/model"
    "$VLLM_VENV/bin/python" -c "from huggingface_hub import snapshot_download
snapshot_download('$MODEL_REPO', revision='$MODEL_REVISION', local_dir='$WORK/model')"
fi

log "launching startlux-decide server on port $VLLM_PORT"
rm -rf "$WORK/vllm_logs"
mkdir -p "$WORK/vllm_logs"
PATH="$VLLM_VENV/bin:$PATH" "$VLLM_VENV/bin/startlux-decide" serve \
    --model "$WORK/model" \
    --launch-vllm \
    --gpus 0 \
    --port "$VLLM_PORT" \
    --no-images \
    --max-model-len 16384 \
    --vllm-log-dir "$WORK/vllm_logs" > "$WORK/serve.log" 2>&1 &
serve_pid=$!

up() {
    "${PY:-python3}" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${VLLM_PORT}/health', timeout=5)" 2>/dev/null
}
for _ in $(seq 240); do
    up && break
    if ! kill -0 "$serve_pid" 2>/dev/null; then
        tail -n 80 "$WORK/serve.log" >&2 || true
        tail -n 80 "$WORK"/vllm_logs/* >&2 || true
        die "startlux-decide server stopped unexpectedly"
    fi
    sleep 10
done
up || die "startlux-decide server did not become healthy in 40 min"
grep -qh "prefix-bidirectional prompt attention ON" "$WORK"/vllm_logs/* \
    || die "startlux-decide prefix-bidirectional prompt attention plugin is not active"

SCORE_PY=${PY:-$VLLM_VENV/bin/python}
export PYTHONPATH="$CODE/src${PYTHONPATH:+:$PYTHONPATH}"

score_extra=()
if [ -n "${SCORE_ARGS:-}" ]; then
    read -r -a score_extra <<< "$SCORE_ARGS"
fi

scored=0
for attempt in 1 2 3; do
    log "score_shard (attempt $attempt)"
    if "$SCORE_PY" -m funder_set_point.teacher score_shard \
        --requests "$WORK/requests.jsonl.gz" \
        --out "$LOCAL_PART/scores.jsonl" \
        --summary "$LOCAL_PART/summary.json" \
        --host 127.0.0.1 \
        --port "$VLLM_PORT" \
        --concurrency "$CONCURRENCY" \
        --timeout "$SCORE_TIMEOUT" \
        ${score_extra[@]+"${score_extra[@]}"}; then
        scored=1
        break
    fi
done
[ "$scored" = 1 ] || die "pairs without a p after 3 attempts (see $LOCAL_PART/summary.json)"

need "$LOCAL_PART/scores.jsonl" "$LOCAL_PART/summary.json"
cp "$WORK/serve.log" "$LOCAL_PART/logs/" 2>/dev/null || true
cp -r "$WORK/vllm_logs" "$LOCAL_PART/logs/" 2>/dev/null || true
write_done_json "$LOCAL_PART/done.json" "teacher_shard_${SHARD}"
atomic_copy_dir "$LOCAL_PART" "$PART" "done.json"
log "teacher_shard $SHARD/$SHARDS finished; synced to $PART"
