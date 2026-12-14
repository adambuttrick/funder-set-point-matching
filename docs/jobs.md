# Run on Hugging Face Jobs

This document explains how to run training, matching, teacher scoring, and evaluation on [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs) using the scripts in `jobs/`.

| Script | Step | Hardware |
|---|---|---|
| `submit.sh` | Packages the repository and submits a job or parallel shard/fold array | Local CLI |
| `teacher_shard.sh` | Serves StartLux-Decision and scores one teacher shard | 1 x NVIDIA H200 |
| `stage1.sh` | Runs Stage 1 retriever mining, training, evaluation, and candidate caching | 1 x NVIDIA H200 |
| `stage2a.sh` | Runs Stage 2A warmup pretraining | 1 x NVIDIA H200 |
| `stage2_fold.sh` | Trains one Stage 2B cross-validation fold and writes out-of-fold Parquet logits | 1 x NVIDIA H200 |
| `stage2_final.sh` | Runs Layer-3 out-of-fold audit, fits Platt calibration, and trains the final set model | 1 x NVIDIA H200 |
| `fast_fit.sh` | Trains the interaction scorer, disagreement gate, and shortlist reviewer, then packages a verified `funder-fast-v1` bundle and projected caches | 1 x NVIDIA H200 |
| `match.sh` | Matches a file of queries or works on one or more GPUs with `--resume` | 1+ GPU |
| `evaluate.sh` | Runs `evaluate_scorecard` and `wild_eval` on a trained model and candidate directory | GPU |

`lib.sh` provides shared staging, `CUDA_VISIBLE_DEVICES`-aware GPU detection, environment setup, atomic bucket copies, and completion marker helpers. `shards.py` shards inference across GPUs and worker processes per GPU, `benchmark_match.py` measures GPU throughput and checks candidate and shard parity, and `requirements-gpu.txt` supplies the FlashAttention-2 and `orjson` GPU environment dependencies.

## Prerequisites

- Install and authenticate the `hf` CLI via `hf auth login`, with `HF_TOKEN` available in the environment.
- Create a Hugging Face bucket for job artifacts and outputs. By default `submit.sh` mounts `adambuttrick/funder-set-point-matching-jobs`, or you can override `BUCKET`:

  ```bash
  hf buckets create <your-user>/funder-set-point-matching-jobs --private
  export BUCKET=<your-user>/funder-set-point-matching-jobs
  ```

## How jobs are submitted

`jobs/submit.sh` bundles `src`, `jobs`, `scripts`, `pyproject.toml`, `uv.lock`, `README.md`, and `.python-version`, uploads the tarball to the bucket, and starts `bash /code/jobs/<step>.sh` with two mounts:

| Path in job | Source | Access |
|---|---|---|
| `/dataset` | `hf://datasets/$DATASET`, defaulting to `adambuttrick/funder-set-point-matching-train-validation-test` | Read |
| `/bucket` | `hf://buckets/$BUCKET`, defaulting to `adambuttrick/funder-set-point-matching-jobs` | Read and write |

The default container image is `ghcr.io/astral-sh/uv:0.12.1-python3.12-trixie`, overridable via `IMAGE`. `setup_gpu_env` in `lib.sh` verifies that `flash_attn` imports on Linux x86_64 GPU jobs and stops immediately if it fails so a job never falls back silently to padded SDPA.

`submit.sh` supports four wrapper flags before the step name:

- `--folds N` submits `N` detached jobs with `FOLD=0` through `FOLD=N-1`.
- `--shards N` submits `N` detached jobs with `SHARD=0` through `SHARD=N-1` and `SHARDS=N`.
- `--shard-list "0 3 7"` restricts shard submission to listed indices.
- `--namespace ORG` sets the Hugging Face Jobs billing namespace.

## Shared environment variables

Pass step options with `-e NAME=value`:

| Variable | Default | Meaning |
|---|---|---|
| `DATASET` | `adambuttrick/funder-set-point-matching-train-validation-test` | Dataset repository mounted at `/dataset` |
| `BUCKET` | `adambuttrick/funder-set-point-matching-jobs` | Bucket mounted at `/bucket` |
| `RUN_ID` | `default` | Run directory under `/bucket/runs/$RUN_ID` |
| `FORCE` | `0` | Set `1` to rerun sub-stages even when `done.json` exists |
| `RETRIEVER` | `adambuttrick/funder-set-point-retriever-e5-base` | Retriever path or Hub ID for `match` |
| `SET_MODEL` | `adambuttrick/funder-set-point-set-model-mmbert-base` | Set model path or Hub ID for `match` |
| `VECTORS` | `$BUCKET_ROOT/index/ror_vectors.pt` | Cached Stage 1 ROR record vectors for full-mode `match` |
| `FAST` | `0` | Set `1` in `match.sh` to enable opt-in `--fast` mode. Implied when `FAST_MODEL` is non-empty |
| `FAST_MODEL` | none | Fast bundle path or Hub ID for `match.sh`. Defaults to `adambuttrick/funder-set-point-fast` when `FAST=1` |
| `FAST_CACHE` | `$BUCKET_ROOT/index/fast_cache.safetensors` in `match.sh`, `$WORK/fast_cache.safetensors` in `evaluate.sh` | Projected fast cache `.safetensors` path for `match.sh` or `evaluate.sh`. Defaults to `fast_cache_int8.safetensors` in `match.sh` when `QUANTIZE_INDEX=1`, and defaults to local NVMe in `evaluate.sh` when `FAST_MODEL_DIR` is set so `wild_eval infer` reuses the cache built by `evaluate_scorecard` |
| `QUANTIZE_INDEX` | `0` | Set `1` to pass `--quantize-index` for int8 projected cache storage in `match.sh` or `evaluate.sh` |
| `FAST_MODEL_DIR` | none | Fast bundle local directory or Hub repository ID for `evaluate.sh`. Copies local directories to scratch or passes Hub repo IDs directly as `--fast-model` to `evaluate_scorecard` and `wild_eval infer` |
| `STAGE_MODE` | `full` in training and evaluation, `inference` in `match.sh` | Dataset staging scope for `stage_dataset_to_local`. `inference` copies only `data/ror_records` and `data/lookups` without copying split or pretraining files |
| `INPUT` | none | Input `.txt`, `.jsonl`, or `.jsonl.gz` path for `match` |
| `OUT` | none | Output `.jsonl` path for `match` |
| `PROCS_PER_GPU` | `1` | Worker processes per GPU in `match.sh`. Keep `1` for normal single-GPU runs; values above 1 shard via `jobs/shards.py` |
| `PARTITION` | `hash` | Partition strategy for `jobs/shards.py`, either `hash` or `contiguous` |
| `DEDUP_CACHE` | `200000` | Cross-chunk LRU cache size passed as `--dedup-cache`. Set `0` to disable caching |
| `WORKERS` | auto | Lexical CPU workers per match process, defaulting to the min of 12 and `PER_PROC - RAYON_NUM_THREADS - 2` when `PER_PROC > 4`, or `PER_PROC - 1` clamped at 1 when `PER_PROC <= 4` |
| `RAYON_NUM_THREADS` | auto | Rust tokenizer threads per match process, defaulting to `PER_PROC / 4` capped at 4 when `PER_PROC > 4`, or `1` when `PER_PROC <= 4` |

## Pipeline commands

1. Optional teacher scoring across 8 H200 shards:

   ```bash
   jobs/submit.sh --shards 8 teacher_shard --flavor h200 --timeout 2h --detach
   ```

2. Train Stage 1 retriever and cache Parquet candidate pools:

   ```bash
   jobs/submit.sh stage1 --flavor h200 --timeout 4h --detach
   ```

3. Run Stage 2A warmup pretraining:

   ```bash
   jobs/submit.sh stage2a --flavor h200 --timeout 4h --detach
   ```

4. Train 5 Stage 2B cross-validation folds in parallel:

   ```bash
   jobs/submit.sh --folds 5 stage2_fold --flavor h200 --timeout 6h --detach
   ```

5. Run Layer-3 out-of-fold audit, Platt calibration, and final Stage 2 training:

   ```bash
   jobs/submit.sh stage2_final --flavor h200 --timeout 6h --detach
   ```

6. Train and package a verified `funder-fast-v1` fast bundle and projected caches:

   ```bash
   jobs/submit.sh fast_fit --flavor h200 --timeout 6h --attempts 3 --detach
   ```

7. Evaluate the final model on all benchmark splits:

   ```bash
   jobs/submit.sh evaluate --flavor h200 --timeout 2h --detach
   ```

8. Run full-mode inference on new queries or works:

   ```bash
   jobs/submit.sh match --flavor h200 --timeout 3h --attempts 3 \
       -e INPUT=/bucket/inputs/queries.jsonl -e OUT=/bucket/runs/my-run/answers.jsonl
   ```

9. Run opt-in fast inference or fast evaluation:

   ```bash
   jobs/submit.sh match --flavor h200 --timeout 2h --attempts 3 \
       -e FAST=1 -e INPUT=/bucket/inputs/queries.jsonl -e OUT=/bucket/runs/my-run/answers_fast.jsonl

   jobs/submit.sh evaluate --flavor h200 --timeout 2h --detach \
       -e FAST_MODEL_DIR=/bucket/runs/my-run/fast/bundle \
       -e EVAL_OUT=/bucket/runs/my-run/eval_fast
   ```

## Sharded inference and throughput tuning

`jobs/match.sh` scales automatically when a job has multiple GPUs or when you set `PROCS_PER_GPU` above 1. Keep the default `PROCS_PER_GPU=1` for normal single-GPU runs because `PROCS_PER_GPU=2` loads and compiles the models twice at startup and pays off only on multi-million-row runs. On a single H200 with 141 GB VRAM, two worker processes fit in ~15 GB total VRAM and keep the GPU busy across Stage 1 and Stage 2 transitions:

```bash
jobs/submit.sh match --flavor h200 --timeout 3h --attempts 3 \
    -e PROCS_PER_GPU=2 -e PARTITION=hash -e DEDUP_CACHE=200000 \
    -e INPUT=/bucket/inputs/queries.jsonl -e OUT=/bucket/runs/my-run/answers.jsonl
```

`match.sh` defaults `STAGE_MODE` to `inference`, so `stage_dataset_to_local` copies only `data/ror_records` and `data/lookups` to local scratch and skips multi-GB training splits and `ror_strata_metadata.json.gz`.

When `N_GPUS * PROCS_PER_GPU > 1`, `match.sh` prepares the run in three steps:

1. Computes per-process CPU budget `PER_PROC` from the container cgroup quota divided by `TOTAL_PARTS`. It pins `OMP_NUM_THREADS` to `2` and scales `RAYON_NUM_THREADS` to `PER_PROC / 4` capped at 4 when `PER_PROC > 4`, or `1` when `PER_PROC <= 4`. It then sets `WORKERS` to the min of 12 and `PER_PROC - RAYON_NUM_THREADS - 2` when `PER_PROC > 4`, or `PER_PROC - 1` clamped at 1 when `PER_PROC <= 4`, so lexical workers and tokenizer threads stay within the cgroup CPU budget.
2. When `MODE` is not `answer` and `OUT` does not exist yet, prewarms the shared index once on the first visible GPU before spawning workers. Full mode runs `python -m funder_set_point.match retriever`, which verifies warm `VECTORS` files on CPU in under 0.1 seconds via `.meta.json` or zip header checks before falling back to GPU encoding. Fast mode with `FAST=1` runs `python -m funder_set_point.match fast-cache` once on the first visible GPU so parallel workers load the warm `FAST_CACHE` without racing to build it.
3. Dispatches `jobs/shards.py` using local scratch `$WORK/parts` for shard input files and `$OUT.parts` on the bucket for `plan.json`, `order.bin`, and shard outputs.

Use the default `PARTITION=hash` for corpora with repeated Mode 1 or Mode 2 funder strings so duplicates land on the same worker and hit `--dedup-cache`. Multi-assertion and contextual works hash on `record_id` to balance load across shards. Use `PARTITION=contiguous` when you want consecutive input rows grouped together without an `order.bin` join file.

To benchmark throughput and verify candidate and shard parity on an H200 container, run `jobs/benchmark_match.py` with `--json-out`:

```bash
"$PY" "$CODE/jobs/benchmark_match.py" \
    --dataset-dir "$ROOT_DIR" \
    --records "$ROOT_DIR/data/ror_records" \
    --lookups "$ROOT_DIR/data/lookups" \
    --retriever "$RETRIEVER" \
    --set-model "$SET_MODEL" \
    --record-vectors "$VECTORS" \
    --json-out "$RUN_DIR/benchmark_report.json"
```

## Resume behavior

Each training and scoring script writes atomic `done.json` markers to `/bucket/runs/$RUN_ID/...`. Re-running a job with `FORCE=0` skips completed sub-stages automatically.

`match.sh` passes `--resume` on every run and flushes chunks of 100,000 rows to `OUT`, so interrupted or timed-out jobs resume from the last complete output line. Output paths must end in `.jsonl`, not `.gz`, when using `--resume`.

Single-process and sharded runs guard against mismatched resumes. A single-process run fails fast if `$OUT.parts/plan.json` exists from a sharded run, and a sharded run fails fast if a partial `$OUT` exists from a single-process run or if `--gpus`, `--procs-per-gpu`, or `--partition` differs from `$OUT.parts/plan.json`. If `$OUT` already holds every expected output row, `shards.py` cleans up any leftover `$OUT.parts` folder and exits cleanly.

## Monitoring jobs

```bash
hf jobs ps
hf jobs logs <JOB_ID> -f
hf jobs inspect <JOB_ID>
hf buckets list $BUCKET -R
```
