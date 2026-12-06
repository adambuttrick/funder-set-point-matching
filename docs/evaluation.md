# Evaluation

This document defines the evaluation measures, describes the test splits and external benchmarks, gives the CLI commands to score models, and lists the full results for the released matcher.

| Module | Role |
|---|---|
| `funder_set_point.evaluate_scorecard` | Runs Stage 2 inference across `val`, `test`, `unseen_organizations`, and `benchmark_v2_16_aligned`, writing `final_evaluation_scorecard.json` and per-split predictions |
| `funder_set_point.compare_models` | Runs paired exact McNemar tests and 95% work-cluster bootstrap intervals comparing two prediction directories |
| `funder_set_point.wild_eval` | Runs Hub inference, builds blind annotation queues, and scores the post-cutoff `wild_400` Crossref and DataCite benchmark |

## Measures

| Measure | Definition |
|---|---|
| Exact match | Share of queries where the predicted ROR set equals the gold ROR set |
| Micro precision | Correct predicted ROR links divided by all predicted ROR links across all queries |
| Micro recall | Correct predicted ROR links divided by all gold ROR links across all queries |
| Micro F1 | Harmonic mean of micro precision and micro recall |
| Macro precision, recall, F1 | Unweighted mean of per-ROR precision, recall, and F1 across distinct ROR IDs |
| NIL FPR | Share of zero-organization gold queries where the matcher predicts at least one ROR ID |
| ECE-10 | Sample-weighted 10-bin expected calibration error over candidate probabilities |
| Exact McNemar test | Two-sided exact binomial test over queries where only system A or only system B achieves an exact set match |
| 95% cluster bootstrap CI | Percentile interval over 1,000 resamples grouped by work cluster so multi-assertion works stay intact |

All evaluations resolve withdrawn ROR IDs to active or inactive successors in `data/ror_records/` and operate strictly over ROR IDs.

## Evaluation splits and benchmarks

| Split | Works or items | Focal queries | Description |
|---|---:|---:|---|
| `val` | 2,283 works | 4,209 | Work-clustered validation split covering seen ROR lineages across Modes 1 to 5 |
| `test` | 2,241 works | 4,222 | Held-out work-clustered test split covering seen ROR lineages across Modes 1 to 5 |
| `unseen_organizations` | 5,646 works | 7,934 | Lineage-sealed split isolating 2,886 active unseen RORs and 3,890 sealed relatives never seen as positive targets during training |
| `benchmark_v2_16_aligned` | 3,505 strings | 3,505 | Mode 1 Crossref funder strings aligned to ROR v2.16, scored both unweighted and weighted by corpus occurrence counts |
| `wild_400` | 400 works | 400 | Blind-annotated post-cutoff Crossref and DataCite works with zero DOI overlap against training or held-out splits |

## Evaluation commands

1. Score the full scorecard and save per-split predictions:

   ```bash
   uv run python -m funder_set_point.evaluate_scorecard \
       --root-dir dataset \
       --model-dir work/stage2_final/final_model \
       --candidates-dir work/stage1/candidates \
       --strata-metadata dataset/data/splits/ror_strata_metadata.json.gz \
       --out-scorecard-json work/eval/final_evaluation_scorecard.json \
       --out-predictions-dir work/eval/predictions \
       --bootstrap 1000
   ```

2. Compare two models with paired exact McNemar tests and cluster bootstrap intervals:

   ```bash
   uv run python -m funder_set_point.compare_models \
       --root-dir dataset \
       --scorecard-a run_a/final_evaluation_scorecard.json \
       --predictions-dir-a run_a/predictions \
       --name-a system_a \
       --scorecard-b run_b/final_evaluation_scorecard.json \
       --predictions-dir-b run_b/predictions \
       --name-b system_b \
       --out-json work/eval/comparison.json \
       --bootstrap 1000
   ```

3. Score the `wild_400` Crossref and DataCite benchmark against blind gold annotations:

   ```bash
   uv run python -m funder_set_point.wild_eval infer \
       --root-dir dataset --out-predictions work/wild/predictions.json.gz
   uv run python -m funder_set_point.wild_eval score \
       --root-dir dataset --predictions-json work/wild/predictions.json.gz \
       --gold-annotations dataset/data/benchmarks/wild_400_annotations.jsonl \
       --perm1-annotations dataset/data/benchmarks/wild_50_perm1_annotations.jsonl \
       --out-scorecard work/wild/wild_400_scorecard.json
   ```

## Results

All percentages below use the released Stage 1 retriever and Stage 2 set model at threshold `p >= 0.5`.

### Main splits and benchmark

| Split | Queries | Exact match | Precision | Recall | F1 | NIL FPR | ECE-10 | Stage 1 recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `val` | 4,209 | 96.67 | 97.10 | 98.59 | 97.84 | 5.63 | 0.000469 | 99.83 |
| `test` | 4,222 | 96.76 | 97.39 | 98.63 | 98.01 | 6.42 | 0.000472 | 99.90 |
| `unseen_organizations` overall | 7,934 | 95.41 | 96.36 | 97.03 | 96.69 | 7.04 | 0.000490 | 99.80 |
| `unseen_organizations` 2,886 unseen RORs set level | 6,812 | 95.82 | 97.46 | 97.03 | 97.24 | n/a | 0.000566 | 99.80 |
| `unseen_organizations` 2,886 unseen RORs link level | 6,820 links | n/a | 99.35 | 97.10 | 98.21 | n/a | n/a | 99.82 |
| `benchmark_v2_16_aligned` occurrence-weighted | 3,505 | 97.96 | 98.70 | 97.84 | 98.27 | 0.87 | 0.000332 | 100.00 |
| `benchmark_v2_16_aligned` unweighted | 3,505 | 90.19 | 87.46 | 94.44 | 90.81 | 10.33 | 0.001505 | 100.00 |

95% work-cluster bootstrap confidence intervals for exact match and micro F1:

| Split | Exact match 95% CI | Micro F1 95% CI | NIL FPR 95% CI |
|---|---|---|---|
| `val` | 96.05 to 97.28 | 97.40 to 98.27 | 3.50 to 8.18 |
| `test` | 96.11 to 97.35 | 97.57 to 98.40 | 3.65 to 9.44 |
| `unseen_organizations` overall | 94.85 to 95.95 | 96.25 to 97.08 | 5.38 to 9.05 |
| `unseen_organizations` 2,886 unseen RORs | 95.29 to 96.28 | 96.90 to 97.56 | n/a |
| `benchmark_v2_16_aligned` occurrence-weighted | 95.76 to 99.16 | 95.39 to 99.39 | 0.27 to 2.06 |
| `benchmark_v2_16_aligned` unweighted | 89.22 to 91.16 | 89.86 to 91.73 | 8.83 to 11.79 |

### Performance across Modes 1 to 5

| Split | Mode | Queries | Exact match | Precision | Recall | F1 | NIL FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `val` | `funder_string` | 4,163 | 96.81 | 98.19 | 97.78 | 97.99 | 4.89 |
| `val` | `funder_and_award` | 4,202 | 95.72 | 97.67 | 97.18 | 97.42 | 3.91 |
| `val` | `assertion_set` | 3,247 | 96.83 | 97.57 | 98.41 | 97.99 | 2.66 |
| `val` | `work_metadata` | 3,763 | 96.86 | 97.23 | 98.78 | 98.00 | 5.65 |
| `val` | `statement_and_assertions` | 423 | 95.27 | 95.51 | 97.55 | 96.52 | 5.69 |
| `test` | `funder_string` | 4,180 | 97.51 | 98.27 | 98.55 | 98.41 | 5.83 |
| `test` | `funder_and_award` | 4,220 | 95.38 | 97.52 | 97.06 | 97.29 | 5.91 |
| `test` | `assertion_set` | 3,280 | 96.74 | 97.32 | 98.60 | 97.96 | 5.40 |
| `test` | `work_metadata` | 3,737 | 97.08 | 97.61 | 98.83 | 98.22 | 5.11 |
| `test` | `statement_and_assertions` | 436 | 95.41 | 97.26 | 96.68 | 96.97 | 4.80 |
| `unseen_organizations` | `funder_string` | 7,899 | 95.85 | 97.72 | 96.70 | 97.21 | 5.95 |
| `unseen_organizations` | `funder_and_award` | 7,923 | 94.95 | 97.36 | 95.81 | 96.58 | 4.23 |
| `unseen_organizations` | `assertion_set` | 6,294 | 95.25 | 96.12 | 96.76 | 96.44 | 6.60 |
| `unseen_organizations` | `work_metadata` | 7,683 | 95.51 | 96.28 | 97.21 | 96.74 | 7.45 |
| `unseen_organizations` | `statement_and_assertions` | 381 | 86.35 | 86.40 | 87.56 | 86.98 | 13.40 |

### Alignment stress slices

| Stress slice | Queries | Exact match | Precision | Recall | F1 | NIL FPR |
|---|---:|---:|---:|---:|---:|---:|
| Multi-ROR `val` + `test` | 332 | 92.47 | 99.61 | 96.51 | 98.04 | n/a |
| Multi-ROR parent-child `val` + `test` | 259 | 96.14 | 99.69 | 98.15 | 98.91 | n/a |
| Multi-ROR `unseen_organizations` | 61 | 70.49 | 95.35 | 86.62 | 90.77 | n/a |
| Non-Latin script `val` | 119 | 94.96 | 96.95 | 98.45 | 97.69 | 0.00 |
| Non-Latin script `test` | 133 | 94.74 | 96.61 | 96.61 | 96.61 | 10.00 |
| Non-Latin script `unseen_organizations` richest mode | 272 | 94.49 | 95.63 | 96.10 | 95.86 | 6.67 |
| Non-Latin script `unseen_organizations` all modes | 491 | 92.87 | 93.45 | 94.25 | 93.85 | 7.50 |
| Zhejiang NSF `04aqat463` `val` + `test` + `unseen` | 6 | 100.00 | 100.00 | 100.00 | 100.00 | n/a |
| Zhejiang NSF `04aqat463` benchmark | 2 | 100.00 | 100.00 | 100.00 | 100.00 | n/a |
| 30 mainland provincial and municipal NILs `val` + `test` + `unseen` | 114 | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 |
| 30 mainland provincial and municipal NILs benchmark unweighted | 75 | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 |
| Zero-implied-inference `val` + `test` | 82 | 98.78 | 100.00 | 98.78 | 99.39 | n/a |
| Bare funding scheme NIL `val` + `test` | 373 | 95.71 | 0.00 | 100.00 | 0.00 | 4.29 |
| Bare funding scheme NIL benchmark unweighted | 935 | 92.41 | 0.00 | 100.00 | 0.00 | 7.59 |
| Bare funding scheme NIL benchmark occurrence-weighted | 935 | 99.59 | 0.00 | 100.00 | 0.00 | 0.41 |

Across all 114 `val + test + unseen` queries and 75 benchmark queries for the 30 mainland Chinese provincial and municipal NILs, conflation weight to NSFC `01h0zpd94` is 0.

### Post-cutoff Crossref and DataCite benchmark

`wild_400` evaluates 400 blind-annotated works: 200 Crossref and 200 DataCite, split into 250 natural random samples and 150 hard unseen-surface samples. On a 50-item dual-pass blind annotation check, annotators agree at 98.0% exact set match, 100.0% Mode 1 exact set match, and 98.92% link-level F1.

| Slice | Queries | System | Exact match | Precision | Recall | F1 | NIL FPR |
|---|---:|---|---:|---:|---:|---:|---:|
| `overall_400` | 400 | Publisher metadata, raw | 72.25 | 94.38 | 64.38 | 76.55 | 13.04 |
|  |  | Publisher metadata, cleaned | 72.75 | 95.14 | 64.38 | 76.80 | 10.14 |
|  |  | funder-set-point | 96.75 | 98.61 | 97.26 | 97.93 | 2.90 |
| `natural_random_250` | 250 | Publisher metadata, raw | 87.60 | 96.23 | 87.55 | 91.69 | 22.73 |
|  |  | Publisher metadata, cleaned | 88.40 | 97.14 | 87.55 | 92.10 | 13.64 |
|  |  | funder-set-point | 98.80 | 99.15 | 99.57 | 99.36 | 4.55 |
| `unseen_surface_150` | 150 | Publisher metadata, raw | 46.67 | 83.78 | 23.48 | 36.69 | 8.51 |
|  |  | Publisher metadata, cleaned | 46.67 | 83.78 | 23.48 | 36.69 | 8.51 |
|  |  | funder-set-point | 93.33 | 97.62 | 93.18 | 95.35 | 2.13 |
| `crossref_200` | 200 | Publisher metadata, raw | 70.50 | 87.83 | 63.52 | 73.72 | 17.31 |
|  |  | Publisher metadata, cleaned | 71.50 | 89.38 | 63.52 | 74.26 | 13.46 |
|  |  | funder-set-point | 96.50 | 98.09 | 96.86 | 97.47 | 1.92 |
| `datacite_200` | 200 | Publisher metadata, raw | 74.00 | 100.00 | 65.05 | 78.82 | 0.00 |
|  |  | Publisher metadata, cleaned | 74.00 | 100.00 | 65.05 | 78.82 | 0.00 |
|  |  | funder-set-point | 97.00 | 99.01 | 97.57 | 98.29 | 5.88 |
| `publisher_unmatched` | 146 | Publisher metadata, cleaned | 39.04 | 0.00 | 0.00 | 0.00 | 0.00 |
|  |  | funder-set-point | 94.52 | 95.73 | 95.73 | 95.73 | 3.51 |
| `publisher_matched` | 254 | Publisher metadata, cleaned | 92.13 | 95.14 | 94.76 | 94.95 | 58.33 |
|  |  | funder-set-point | 98.03 | 100.00 | 97.98 | 98.98 | 0.00 |
| `unseen_gold_ror` | 40 | Publisher metadata, cleaned | 30.00 | 100.00 | 24.53 | 39.39 | n/a |
|  |  | funder-set-point | 90.00 | 98.04 | 94.34 | 96.15 | n/a |
| Mode 1 `funder_string` | 400 | funder-set-point | 97.25 | 98.83 | 97.97 | 98.40 | 3.49 |

By decision class on `wild_400`, `funder-set-point` reaches 98.36% exact match on 305 single-ROR assertions, 76.92% exact match with 100.00% precision and 90.00% recall on 26 multi-ROR assertions, 100.00% exact match on 36 bare schemes and 6 boilerplate assertions, and 92.59% exact match with 7.41% NIL FPR on 27 organizations absent from ROR.

On `overall_400`, paired exact McNemar comparisons show:

- Against raw publisher metadata: `funder-set-point` wins on 101 works and loses on 3 works, with `p < 1e-12`.
- Against cleaned publisher metadata: `funder-set-point` wins on 99 works and loses on 3 works, with `p < 1e-12`.
- Contextual richest mode vs bare Mode 1 evaluated against gold richest labels: richest mode wins on 17 works and loses on 1 work, with `p = 0.000145`, gaining 4.00 exact match points from contextual metadata.
