#!/usr/bin/env bash
# Run funder matching inference on an input file (.txt, .jsonl, or .jsonl.gz).
#
# Required environment:
#   INPUT        Path to input strings (.txt) or JSONL(.GZ) queries/works
#   OUT          Path to output JSONL file (must not end in .gz so --resume works)
#
# Environment overrides:
#   MODE         run (default), candidates, or answer
#   RETRIEVER    Stage 1 retriever HF repo or local dir (default: adambuttrick/funder-set-point-retriever-e5-base)
#   SET_MODEL    Stage 2 set model HF repo or local dir (default: adambuttrick/funder-set-point-set-model-mmbert-base)
#   VECTORS      Precomputed ROR vectors .pt file (default: $BUCKET_ROOT/index/ror_vectors.pt)
#   MATCH_ARGS   Extra CLI flags for `funder_set_point.match`
source "$(dirname "$0")/lib.sh"

: "${INPUT:?set INPUT}" "${OUT:?set OUT}"
MODE=${MODE:-run}
[[ "$OUT" != *.gz ]] || die "OUT must not be gzip when using --resume ($OUT)"

RETRIEVER=${RETRIEVER:-adambuttrick/funder-set-point-retriever-e5-base}
SET_MODEL=${SET_MODEL:-adambuttrick/funder-set-point-set-model-mmbert-base}
VECTORS=${VECTORS:-$BUCKET_ROOT/index/ror_vectors.pt}

need "$INPUT"
describe_job
log "MODE=$MODE INPUT=$INPUT OUT=$OUT RETRIEVER=$RETRIEVER SET_MODEL=$SET_MODEL VECTORS=$VECTORS"

stage_dataset_to_local
setup_gpu_env

match_extra=()
if [ -n "${MATCH_ARGS:-}" ]; then
    read -r -a match_extra <<< "$MATCH_ARGS"
fi

mkdir -p "$(dirname "$OUT")" "$(dirname "$VECTORS")"
log "== funder_set_point.match $MODE"
run "$PY" -m funder_set_point.match "$MODE" \
    --input "$INPUT" \
    --records "$ROOT_DIR/data/ror_records" \
    --lookups "$ROOT_DIR/data/lookups" \
    --retriever "$RETRIEVER" \
    --set-model "$SET_MODEL" \
    --record-vectors "$VECTORS" \
    --out "$OUT" \
    --resume \
    ${match_extra[@]+"${match_extra[@]}"}

log "$OUT: $(wc -l < "$OUT") rows"
