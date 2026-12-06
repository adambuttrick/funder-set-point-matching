# Training phase 3: the retriever

The Stage 1 retriever proposes candidate ROR v2.16 records for each serialized funder query. It is a dual encoder that maps queries and compact ROR cards into unit-normalized 768-dimensional vectors. At inference time, cosine search returns the top 32 dense candidates for each query across all 150,849 ROR records.

The released retriever is [funder-set-point-retriever-e5-base](https://huggingface.co/adambuttrick/funder-set-point-retriever-e5-base).

## The model

| Property | Value |
|---|---|
| Base model | [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) |
| Pooling | Mean pooling over token hidden states, followed by L2 normalization |
| Prompts | `query: ` for funder queries, `passage: ` for ROR cards |
| Sequence limits | 384 tokens for queries, 128 tokens for ROR cards |
| Index storage | `ror_v2_16/ror_vectors.pt` in fp16 for all 150,849 active and inactive ROR v2.16 records |

## Training data

Training combines 515,423 query-positive rows sampled with `WeightedRandomSampler`:

- **Base mined rows**: 180,044 mode-isolated rows mined from the cleaned `train` split, scaled to 55% total sample weight share. Hard negatives mix up to 3 relation neighbors, 3 homonym records, and top mode-isolated lexical confusers.
- **Extra rows**: 335,379 rows from `data/retriever_extra/train.jsonl.gz`, scaled to 45% total sample weight share. This pool combines 150,000 synthetic messy funder queries, 117,490 non-Latin retriever rows, 24,945 calibrated [StartLux-Decision-v1.1-27B-Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) teacher rows, 14,080 counterfactual minimal-pair positives, and 13,426 mined real funder positives.

Multi-positive InfoNCE masking excludes all gold ROR IDs of a query, plus identical query strings inside the same batch, from acting as in-batch negatives. All 61 conflated Chinese provincial FundRef IDs are stripped before mining and card formatting.

## Procedure

Run the full mining, training, evaluation, and candidate caching pipeline with `funder_set_point.stage1_retriever run_all`:

```bash
uv run python -m funder_set_point.stage1_retriever run_all \
    --root-dir dataset \
    --out-dir work/stage1 \
    --out-eval-json work/stage1/stage1_retrieval_eval.json \
    --out-candidates-dir work/stage1/candidates \
    --base-model intfloat/multilingual-e5-base \
    --epochs 3 \
    --steps-per-epoch 1800 \
    --batch-size 128 \
    --negatives 3 \
    --lr 2e-5 \
    --temperature 0.02 \
    --query-max-tokens 384 \
    --record-max-tokens 128 \
    --extra-train-rows dataset/data/retriever_extra/train.jsonl.gz \
    --base-weight-share 0.55 \
    --cache-format parquet \
    --seed 1363
```

Then cache top-48 dense-plus-lexical candidate pools for the extra Stage 2B works with `cache_extra_works`:

```bash
uv run python -m funder_set_point.stage1_retriever cache_extra_works \
    --root-dir dataset \
    --model-dir work/stage1/retriever/model \
    --vectors-path work/stage1/retriever/ror_vectors.pt \
    --out-path work/stage1/candidates/extra_candidates.parquet \
    --cache-format parquet \
    --extra-works-jsonl dataset/data/extra_works/real_mined_works.jsonl.gz \
        dataset/data/extra_works/minimal_pair_works.jsonl.gz
```

`run_all` executes three subcommands in sequence: `mine` builds the 180,044 base rows, `train` trains the dual encoder and saves `ror_vectors.pt`, and `eval_and_cache` evaluates recall and writes Parquet candidate caches for `train`, `val`, `test`, `unseen_organizations`, and `benchmark_v2_16_aligned`.

## Settings

| Setting | Value |
|---|---|
| Loss | Multi-positive InfoNCE with temperature 0.02 |
| Batch size | 128 queries, each paired with 1 positive and 3 hard negatives |
| Schedule | 3 epochs, 1,800 steps per epoch, 5,400 total steps |
| Optimizer | AdamW, learning rate `2e-5`, linear warm-up and linear decay |
| Precision | bf16 autocast during training, fp16 index vectors for search |
| Blend share | 0.55 base mined rows, 0.45 extra rows |
| Candidate merge | Top 32 dense hits merged with mode-isolated lexical hits up to cap 48 |
| Seed | 1363 |

## Hardware and time

`stage1_retriever run_all` and `cache_extra_works` run on 1 x NVIDIA H200. Encoding all 150,849 ROR v2.16 cards and scoring all evaluation splits takes 221.7 seconds during `eval_and_cache`.

## Candidate recall

The table reports micro link recall in percent across all modes, comparing dense top 32 against merged top 48 combining dense top 32 and mode-isolated lexical and lookup hits.

| Split | Queries | Dense@32 | Merged@48 |
|---|---:|---:|---:|
| `val` | 15,798 | 99.65 | 99.82 |
| `val` non-Latin script | 294 | 100.00 | 100.00 |
| `test` | 15,853 | 99.77 | 99.89 |
| `test` non-Latin script | 332 | 99.66 | 100.00 |
| `unseen_organizations` overall | 30,180 | 99.45 | 99.80 |
| `unseen_organizations` 2,886 unseen RORs | 25,528 | 99.50 | 99.83 |
| `unseen_organizations` non-Latin script | 491 | 97.99 | 97.99 |
| `benchmark_v2_16_aligned` unweighted | 3,505 | 99.66 | 100.00 |
| `benchmark_v2_16_aligned` occurrence-weighted | 3,505 | 100.00 | 100.00 |
| `wild_400` post-cutoff works | 400 | n/a | 100.00 |

Across Modes 1 to 5 on `test`, `Merged@48` achieves 99.95% on `funder_string`, 99.88% on `funder_and_award`, 99.84% on `assertion_set`, 99.89% on `work_metadata`, and 100.00% on `statement_and_assertions`. On `wild_400`, the Stage 1 candidate pool holds all 365 gold links across 331 positive works.
