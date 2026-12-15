#!/usr/bin/env bash
# Submit a pipeline step as a Hugging Face Job.
#
#   jobs/submit.sh [--folds N] [--shards N] [--shard-list "..."] [--namespace ORG] STEP [OPTIONS OF hf jobs run]
#
# Examples:
#   jobs/submit.sh stage1 --flavor h200 --timeout 4h --detach
#   jobs/submit.sh stage2a --flavor h200 --timeout 4h --detach
#   jobs/submit.sh --folds 5 stage2_fold --flavor h200 --timeout 6h --detach
#   jobs/submit.sh stage2_final --flavor h200 --timeout 6h --detach
#   jobs/submit.sh evaluate --flavor h200 --timeout 2h --detach
#   jobs/submit.sh --shards 8 teacher_shard --flavor h200 --timeout 2h --detach
#
# Environment overrides:
#   NAMESPACE  Optional HF Jobs billing namespace (user or org)
#   BUCKET     HF bucket path (default: adambuttrick/funder-set-point-matching-jobs)
#   DATASET    HF dataset repo (default: adambuttrick/funder-set-point-matching-train-validation-test)
#   IMAGE      Container image (default: ghcr.io/astral-sh/uv:0.12.1-python3.12-trixie)
#   FOLDS      If set (e.g. FOLDS=5), submit detached jobs for FOLD=0..FOLDS-1
#   SHARDS     If set (e.g. SHARDS=8), submit detached jobs for SHARD=0..SHARDS-1
#   SHARD_LIST Optional space-separated subset of shard indices
#   HF_BIN     hf CLI binary (resolved via command -v hf, with /opt/homebrew/bin/hf fallback)
set -euo pipefail

while [[ "${1:-}" == --folds || "${1:-}" == --shards || "${1:-}" == --shard-list || "${1:-}" == --namespace ]]; do
    case "$1" in
        --folds)
            FOLDS=${2:?--folds requires an integer}
            shift 2
            ;;
        --shards)
            SHARDS=${2:?--shards requires an integer}
            shift 2
            ;;
        --shard-list)
            SHARD_LIST=${2:?--shard-list requires space-separated indices}
            shift 2
            ;;
        --namespace)
            NAMESPACE=${2:?--namespace requires an HF user or org}
            shift 2
            ;;
    esac
done
step=${1:?usage: jobs/submit.sh [--folds N] [--shards N] [--shard-list "..."] [--namespace ORG] STEP [OPTIONS OF hf jobs run]}
shift

root=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$root/jobs/$step.sh" ] || { echo "no step $step (jobs/$step.sh)" >&2; exit 2; }

NAMESPACE=${NAMESPACE:-}
BUCKET=${BUCKET:-adambuttrick/funder-set-point-matching-jobs}
DATASET=${DATASET:-adambuttrick/funder-set-point-matching-train-validation-test}
IMAGE=${IMAGE:-ghcr.io/astral-sh/uv:0.12.1-python3.12-trixie}

if [ -z "${HF_BIN:-}" ]; then
    HF_BIN=$(command -v hf || true)
    if [ -z "$HF_BIN" ] && [ -x /opt/homebrew/bin/hf ]; then
        HF_BIN=/opt/homebrew/bin/hf
    fi
fi
[ -n "$HF_BIN" ] && [ -x "$HF_BIN" ] || { echo "hf CLI not found" >&2; exit 1; }

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
code_tar=$stage/code.tar.gz

items=()
for p in src jobs scripts docs tests pyproject.toml uv.lock README.md .python-version; do
    if [ -e "$root/$p" ]; then
        items+=("$p")
    fi
done
COPYFILE_DISABLE=1 tar -C "$root" --exclude __pycache__ --exclude '*.pyc' --exclude '.DS_Store' -czf "$code_tar" "${items[@]}"
code_hash=$(shasum -a 256 "$code_tar" | cut -c1-12)
remote_tar="funder-set-point-matching/code/code_${code_hash}.tar.gz"

if [[ " $* " != *" --dry-run "* ]]; then
    "$HF_BIN" buckets cp "$code_tar" "hf://buckets/$BUCKET/$remote_tar"
fi

submit() {  # NAME [OPTIONS OF hf jobs run]
    local name=$1
    shift
    local ns_args=()
    if [ -n "$NAMESPACE" ]; then
        ns_args=(--namespace "$NAMESPACE")
    fi
    "$HF_BIN" jobs run \
        ${ns_args[@]+"${ns_args[@]}"} \
        --name "$name" \
        --label "project=funder-set-point-matching" \
        --label "step=$step" \
        --secrets HF_TOKEN \
        -e "DATASET_DIR=/dataset" \
        -e "BUCKET=$BUCKET" \
        -v "hf://datasets/$DATASET:/dataset" \
        -v "hf://buckets/$BUCKET:/bucket" \
        "$@" \
        "$IMAGE" \
        bash -c "set -euo pipefail; mkdir -p /tmp/code; tar -xzf /bucket/$remote_tar -C /tmp/code; export CODE=/tmp/code; exec bash /tmp/code/jobs/$step.sh"
}

if [ -n "${SHARDS:-}" ]; then
    [[ "$SHARDS" =~ ^[1-9][0-9]*$ ]] || { echo "SHARDS must be a positive integer (got $SHARDS)" >&2; exit 2; }

    extra_detach=()
    if [[ " $* " != *" --detach "* && " $* " != *" -d "* ]]; then
        extra_detach=(--detach)
    fi

    shard_indices=()
    if [ -n "${SHARD_LIST:-}" ]; then
        read -r -a shard_indices <<< "$SHARD_LIST"
    else
        for ((s = 0; s < SHARDS; s++)); do
            shard_indices+=("$s")
        done
    fi

    for s in "${shard_indices[@]}"; do
        echo "submitting shard $s of $SHARDS" >&2
        submit "funder-$step-shard-$s" -e "SHARD=$s" -e "SHARDS=$SHARDS" ${extra_detach[@]+"${extra_detach[@]}"} "$@"
    done
    exit 0
fi

if [ -z "${FOLDS:-}" ]; then
    submit "funder-$step" "$@"
    exit 0
fi

[[ "$FOLDS" =~ ^[1-9][0-9]*$ ]] || { echo "FOLDS must be a positive integer (got $FOLDS)" >&2; exit 2; }

extra_detach=()
if [[ " $* " != *" --detach "* && " $* " != *" -d "* ]]; then
    extra_detach=(--detach)
fi

for ((f = 0; f < FOLDS; f++)); do
    echo "submitting fold $f of $FOLDS" >&2
    submit "funder-$step-fold-$f" -e "FOLD=$f" ${extra_detach[@]+"${extra_detach[@]}"} "$@"
done
