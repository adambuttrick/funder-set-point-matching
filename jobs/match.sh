#!/usr/bin/env bash
# Run funder matching inference on an input file (.txt, .txt.gz, .jsonl, or .jsonl.gz).
# With multiple GPUs or PROCS_PER_GPU > 1, shards the input via jobs/shards.py.
#
# Required environment:
#   INPUT          Path to input strings (.txt/.txt.gz) or JSONL(.GZ) queries/works
#   OUT            Path to output JSONL file (must not end in .gz so --resume works)
#
# Environment overrides:
#   MODE           run (default), candidates, or answer
#   RETRIEVER      Stage 1 retriever HF repo or local dir (default: adambuttrick/funder-set-point-retriever-e5-base)
#   SET_MODEL      Stage 2 set model HF repo or local dir (default: adambuttrick/funder-set-point-set-model-mmbert-base)
#   VECTORS        Precomputed ROR vectors .pt file (default: $BUCKET_ROOT/index/ror_vectors.pt)
#   PROCS_PER_GPU  Worker processes per GPU (default: 1; >1 shards via jobs/shards.py)
#   PARTITION      Sharding mode for jobs/shards.py: hash (default) or contiguous
#   DEDUP_CACHE    Cross-chunk LRU cache size passed as --dedup-cache (default: 200000; 0 disables)
#   WORKERS        CPU worker processes for lexical candidate generation per process (default: min(12, PER_PROC - RAYON_NUM_THREADS - 2) when PER_PROC > 4, else max(1, PER_PROC - 1))
#   STAGE_MODE     Dataset staging mode: inference (default) or full
#   MATCH_ARGS     Extra CLI flags for `funder_set_point.match`
source "$(dirname "$0")/lib.sh"

: "${INPUT:?set INPUT}" "${OUT:?set OUT}"
MODE=${MODE:-run}
PROCS_PER_GPU=${PROCS_PER_GPU:-1}
PARTITION=${PARTITION:-hash}
DEDUP_CACHE=${DEDUP_CACHE:-200000}

[[ "$PROCS_PER_GPU" =~ ^[1-9][0-9]*$ ]] || die "PROCS_PER_GPU must be a positive integer (got $PROCS_PER_GPU)"
[[ "$PARTITION" == "hash" || "$PARTITION" == "contiguous" ]] || die "PARTITION must be hash or contiguous (got $PARTITION)"
[[ "$DEDUP_CACHE" =~ ^[0-9]+$ ]] || die "DEDUP_CACHE must be a non-negative integer (got $DEDUP_CACHE)"
[[ "$OUT" != *.gz ]] || die "OUT must not be gzip when using --resume ($OUT)"

RETRIEVER=${RETRIEVER:-adambuttrick/funder-set-point-retriever-e5-base}
SET_MODEL=${SET_MODEL:-adambuttrick/funder-set-point-set-model-mmbert-base}
VECTORS=${VECTORS:-$BUCKET_ROOT/index/ror_vectors.pt}

RAW_GPUS=$(gpus)
if [ "$PROCS_PER_GPU" -gt 1 ] && [ "$RAW_GPUS" -lt 1 ]; then
    die "PROCS_PER_GPU=$PROCS_PER_GPU requires at least 1 GPU"
fi
N_GPUS=$(( RAW_GPUS > 0 ? RAW_GPUS : 1 ))
TOTAL_PARTS=$(( N_GPUS * PROCS_PER_GPU ))

_avail_cpus=$(cpus)
PER_PROC=$(( _avail_cpus / TOTAL_PARTS ))
if [ "$PER_PROC" -lt 1 ]; then PER_PROC=1; fi

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
if [ "$PER_PROC" -le 4 ]; then
    _default_rayon=1
    _default_workers=$(( PER_PROC > 1 ? PER_PROC - 1 : 1 ))
else
    _default_rayon=$(( PER_PROC / 4 ))
    if [ "$_default_rayon" -lt 1 ]; then _default_rayon=1; fi
    if [ "$_default_rayon" -gt 4 ]; then _default_rayon=4; fi
    _default_workers=$(( PER_PROC - _default_rayon - 2 ))
    if [ "$_default_workers" -lt 1 ]; then _default_workers=1; fi
    if [ "$_default_workers" -gt 12 ]; then _default_workers=12; fi
fi
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-$_default_rayon}
WORKERS=${WORKERS:-$_default_workers}

need "$INPUT"
describe_job
log "MODE=$MODE INPUT=$INPUT OUT=$OUT GPUS=$RAW_GPUS PROCS_PER_GPU=$PROCS_PER_GPU TOTAL_PARTS=$TOTAL_PARTS PARTITION=$PARTITION WORKERS=$WORKERS DEDUP_CACHE=$DEDUP_CACHE OMP_NUM_THREADS=$OMP_NUM_THREADS RAYON_NUM_THREADS=$RAYON_NUM_THREADS RETRIEVER=$RETRIEVER SET_MODEL=$SET_MODEL VECTORS=$VECTORS"

export STAGE_MODE="${STAGE_MODE:-inference}"
stage_dataset_to_local
setup_gpu_env

match_extra=()
if [ -n "${MATCH_ARGS:-}" ]; then
    read -r -a match_extra <<< "$MATCH_ARGS"
fi

match_cmd=(
    "$PY" -m funder_set_point.match "$MODE"
    --records "$ROOT_DIR/data/ror_records"
    --lookups "$ROOT_DIR/data/lookups"
    --workers "$WORKERS"
    --dedup-cache "$DEDUP_CACHE"
)
if [ "$MODE" != "answer" ]; then
    match_cmd+=(--retriever "$RETRIEVER" --record-vectors "$VECTORS")
fi
if [ "$MODE" != "candidates" ]; then
    match_cmd+=(--set-model "$SET_MODEL")
fi
if [ "${#match_extra[@]}" -gt 0 ]; then
    match_cmd+=("${match_extra[@]}")
fi

mkdir -p "$(dirname "$OUT")" "$(dirname "$VECTORS")"
start=$SECONDS

if [ "$TOTAL_PARTS" -gt 1 ]; then
    if [ ! -e "$OUT" ] && [ -e "$OUT.parts/plan.json" ]; then
        run "$PY" "$CODE/jobs/shards.py" \
            --check-plan \
            --input "$INPUT" \
            --out "$OUT" \
            --gpus "$N_GPUS" \
            --procs-per-gpu "$PROCS_PER_GPU" \
            --partition "$PARTITION" \
            -- "${match_cmd[@]}"
    fi
    if [ ! -e "$OUT" ] && [ "$MODE" != "answer" ]; then
        prewarm_extra=()
        _prewarm_has_device=0
        _idx=0
        while [ "$_idx" -lt "${#match_extra[@]}" ]; do
            _arg=${match_extra[$_idx]}
            case "$_arg" in
                --retriever-batch-size)
                    if [ $(( _idx + 1 )) -lt "${#match_extra[@]}" ]; then
                        prewarm_extra+=("$_arg" "${match_extra[$(( _idx + 1 ))]}")
                        _idx=$(( _idx + 2 ))
                        continue
                    fi
                    ;;
                --retriever-batch-size=*)
                    prewarm_extra+=("$_arg")
                    ;;
                --device)
                    if [ $(( _idx + 1 )) -lt "${#match_extra[@]}" ]; then
                        prewarm_extra+=("$_arg" "${match_extra[$(( _idx + 1 ))]}")
                        _prewarm_has_device=1
                        _idx=$(( _idx + 2 ))
                        continue
                    fi
                    ;;
                --device=*)
                    prewarm_extra+=("$_arg")
                    _prewarm_has_device=1
                    ;;
            esac
            _idx=$(( _idx + 1 ))
        done

        prewarm_cmd=(
            "$PY" -m funder_set_point.match retriever
            --records "$ROOT_DIR/data/ror_records"
            --lookups "$ROOT_DIR/data/lookups"
            --retriever "$RETRIEVER"
            --record-vectors "$VECTORS"
        )
        if [ "${#prewarm_extra[@]}" -gt 0 ]; then
            prewarm_cmd+=("${prewarm_extra[@]}")
        fi
        if [ "$_prewarm_has_device" -eq 1 ]; then
            log "== prewarming retriever vectors (caller --device)"
            run "${prewarm_cmd[@]}"
        else
            first_gpu=$(awk -F',' '{
                for (i = 1; i <= NF; i++) {
                    gsub(/^[[:space:]]+|[[:space:]]+$/, "", $i)
                    v = tolower($i)
                    if (v != "" && v != "-1" && v != "none" && v != "nodevfiles") { print $i; exit }
                }
                print "0"
            }' <<< "${CUDA_VISIBLE_DEVICES:-0}")
            log "== prewarming retriever vectors on GPU $first_gpu"
            run env CUDA_VISIBLE_DEVICES="$first_gpu" "${prewarm_cmd[@]}"
        fi
    fi
    log "== funder_set_point.match $MODE (sharded: gpus=$N_GPUS procs_per_gpu=$PROCS_PER_GPU partition=$PARTITION)"
    run "$PY" "$CODE/jobs/shards.py" \
        --input "$INPUT" \
        --out "$OUT" \
        --gpus "$N_GPUS" \
        --procs-per-gpu "$PROCS_PER_GPU" \
        --partition "$PARTITION" \
        --work-dir "$WORK/parts" \
        -- "${match_cmd[@]}"
else
    [ ! -e "$OUT.parts/plan.json" ] || die "$OUT.parts/plan.json exists from a sharded run; resume with the original GPU count and PROCS_PER_GPU, or remove $OUT.parts"
    log "== funder_set_point.match $MODE"
    run "${match_cmd[@]}" --input "$INPUT" --out "$OUT" --resume
fi

log "$OUT: $(wc -l < "$OUT") rows, $(( SECONDS - start )) s"
