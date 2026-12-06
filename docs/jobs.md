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
| `match.sh` | Matches a file of queries or works on GPU with `--resume` | GPU |
| `evaluate.sh` | Runs `evaluate_scorecard` and `wild_eval` on a trained model and candidate directory | GPU |

`lib.sh` provides shared staging, environment setup, atomic bucket copies, and completion marker helpers. `requirements-gpu.txt` supplies the FlashAttention-2 environment dependencies.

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

The default container image is `ghcr.io/astral-sh/uv:0.12.1-python3.12-trixie`, overridable via `IMAGE`. `submit.sh` supports four wrapper flags before the step name:

- `--folds N`: submits `N` detached jobs with `FOLD=0` through `FOLD=N-1`.
- `--shards N`: submits `N` detached jobs with `SHARD=0` through `SHARD=N-1` and `SHARDS=N`.
- `--shard-list "0 3 7"`: restricts shard submission to listed indices.
- `--namespace ORG`: sets the Hugging Face Jobs billing namespace.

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
| `INPUT` | none | Input `.txt`, `.jsonl`, or `.jsonl.gz` path for `match` |
| `OUT` | none | Output `.jsonl` path for `match` |
| `WORKERS` | auto | CPU worker processes for lexical candidate generation |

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

6. Evaluate the final model on all benchmark splits:

   ```bash
   jobs/submit.sh evaluate --flavor h200 --timeout 2h --detach
   ```

7. Run inference on new queries or works:

   ```bash
   jobs/submit.sh match --flavor h200 --timeout 3h --attempts 3 \
       -e INPUT=/bucket/inputs/queries.jsonl -e OUT=/bucket/runs/my-run/answers.jsonl
   ```

## Resume behavior

Each training and scoring script writes atomic `done.json` markers to `/bucket/runs/$RUN_ID/...`. Re-running a job with `FORCE=0` skips completed sub-stages automatically.

`match.sh` passes `--resume` on every run and flushes chunks of 100,000 rows to `OUT`, so interrupted or timed-out jobs resume from the last complete output line. Output paths must end in `.jsonl`, not `.gz`, when using `--resume`.

## Monitoring jobs

```bash
hf jobs ps
hf jobs logs <JOB_ID> -f
hf jobs inspect <JOB_ID>
hf buckets list $BUCKET -R
```
