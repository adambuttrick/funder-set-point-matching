# Training phase 1: data

This phase builds the core data artifacts that later phases read:

- the ROR v2.16 records folder with active and inactive records, withdrawn successor chains, and external identifier maps;
- the work-clustered and ROR-lineage-sealed splits `train`, `val`, `test`, and `unseen_organizations`;
- the calibrated teacher judgments from [StartLux-Decision-v1.1-27B-Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) over the 39,600-query distillation pool.

The dataset [funder-set-point-matching-train-validation-test](https://huggingface.co/datasets/adambuttrick/funder-set-point-matching-train-validation-test) already includes these outputs. Repeat this phase only to rebuild the splits or adapt the pipeline to a new ROR release.

## Step 1: make the records folder

`funder_set_point.records` converts the ROR v2.16 JSON dump and classified OpenAlex funders table into `data/ror_records/`:

```bash
uv run python -m funder_set_point.records --ror v2.16-2026-11-19-ror-data.json \
    --openalex-funders openalex_funders.csv --out dataset/data/ror_records
```

| File | Content |
|---|---|
| `records.jsonl.gz` | 150,849 active and inactive ROR v2.16 records with display names, acronyms, labels, aliases, places, types, status, FundRef IDs, and relations |
| `withdrawn.json` | Single-successor resolution chains for all 1,448 withdrawn ROR IDs |
| `fundref_to_ror.json` | Crossref Funder Registry ID to ROR ID list across 29,998 distinct FundRef IDs |
| `isni_to_ror.json` | ISNI identifier map across 61,142 distinct ISNI IDs |
| `grid_to_ror.json` | GRID identifier map across 103,605 distinct GRID IDs |
| `openalex_funder_to_ror.json` | OpenAlex funder identifier map across 29,959 OpenAlex funder entries |
| `manifest.json` | Input SHA-256 hashes, output SHA-256 hashes, and record counts |

A withdrawn record resolves to a target only when a single-successor chain ends at an active or inactive record within 10 hops. Multi-successor splits or dead ends resolve to `null`.

| Count | Value |
|---|---:|
| Active ROR records | 148,516 |
| Inactive ROR records | 2,333 |
| Total records written | 150,849 |
| Withdrawn records resolved to active | 1,258 |
| Withdrawn records resolved to inactive | 40 |
| Withdrawn records with no single successor | 150 |
| Records with `funder` type | 24,838 |
| Records with FundRef IDs | 24,984 |

### Conflated Chinese provincial FundRef exclusions

ROR v2.16 inherits 58 Chinese provincial and municipal Natural Science Foundation FundRef IDs that point to the National Natural Science Foundation of China `https://ror.org/01h0zpd94`, alongside 3 additional conflated FundRef IDs. `china_provincial_nsf_ror_review.json` in `data/lookups/` tracks these 61 conflated FundRef IDs.

During candidate generation, sibling serialization, and card formatting, the matcher suppresses all 61 blocked FundRef IDs so a provincial grant assertion never resolves by identifier conflation to the national foundation.

## Step 2: build work-clustered and lineage-sealed splits

`funder_set_point.splits` constructs four mutually disjoint evaluation and training splits from annotated works and audited matched Crossref and DataCite supplements:

1. **Lineage-cluster holdout**: Builds connected components over all 150,849 ROR v2.16 records using `parent`, `child`, `predecessor`, and `successor` edges. Self-contained components with at most 40 members and under 100,000 OpenAlex works are stratified by work volume, organization type, and vintage. Deterministic SHA-256 sampling holds out 2,656 clusters containing 2,886 active unseen RORs and 3,890 sealed lineage records. Every work referencing any sealed ROR or lineage relative routes strictly to `unseen_organizations`.
2. **Composite work-key clustering**: Runs Union-Find across normalized `doi`, `arxiv_id`, `pmid`, `pmcid`, `openalex_id`, and `funding_statement` keys of at least 30 characters so duplicate views or multi-repository copies of the same paper always land in the same split.
3. **Matched supplement audit**: Only aligned assertions pass into trainable supplement focal entries. Supplement assertions are capped at 5 per ROR ID, or 2 when annotated gold training data already has 5 or more assertions for that ROR.

| Split | Works | Focal assertions | Positive | NIL | Distinct RORs |
|---|---:|---:|---:|---:|---:|
| `train` | 31,179 | 51,023 | 47,731 | 3,292 | 17,980 |
| `val` | 2,283 | 4,209 | 3,818 | 391 | 2,099 |
| `test` | 2,241 | 4,222 | 3,848 | 374 | 2,070 |
| `unseen_organizations` | 5,646 | 7,934 | 6,812 | 1,122 | 2,945 |

`verify_split_leakage_invariants` confirms zero shared work keys across splits and zero touches of the 3,890 sealed unseen RORs or their 1-hop lineage neighbors inside `train`, `val`, or `test`. In `train`, 15,007 assertions come from `master_annotated` and 36,016 come from `matched_supplement`.

## Step 3: score the distillation pool with StartLux

`funder_set_point.teacher` prepares and scores 39,600 funder assertions using [StartLux-Decision-v1.1-27B-Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) served through vLLM 0.31.0 and `startlux-decide`.

| Pool part | Assertions | Composition |
|---|---:|---|
| Unlabeled distillation pool | 36,000 | 11,000 Crossref unmatched, 7,000 DataCite unmatched, 5,500 GROBID PDF statements, 5,500 repositories and biomed, 3,500 arXiv, 3,500 multilingual |
| Calibration slice | 3,600 | Stratified gold assertions across 5 folds with 2,125 positive and 1,475 NIL assertions |

Each assertion pairs with candidate ROR cards formatted into compact 6-field institution cards and scored with the binary grounding prompt `src/funder_set_point/prompts/startlux_question.txt`. On Hugging Face Jobs, `jobs/teacher_shard.sh` scores the requests across 8 parallel H200 shards at concurrency 256:

```bash
uv run python -m funder_set_point.teacher prepare --root-dir dataset --out-dir teacher_prep
uv run python -m funder_set_point.teacher score_shard --requests teacher_prep/shards/shard-00-of-08/requests.jsonl.gz \
    --out teacher_scores/shard-00-of-08/scores.jsonl
```

## Step 4: calibrate teacher probabilities and filter hazards

`funder_set_point.teacher calibrate_and_assemble` calibrates raw teacher probabilities and enforces strict anti-leakage and contamination guards:

```bash
uv run python -m funder_set_point.teacher calibrate_and_assemble \
    --root-dir dataset --prep-dir teacher_prep --scores-path dataset/data/teacher/raw_scores.jsonl.gz \
    --out-dir teacher_out
```

Damped Fisher-scoring Platt calibration fits a two-parameter logistic curve `a * logit + b` on 43,200 candidate pairs from the 3,600 calibration assertions containing 2,975 positive pairs.

| Calibration parameter or metric | Value |
|---|---|
| `a` | 1.812549 |
| `b` | -4.038723 |
| Held-out folds 3 and 4 raw log loss | 0.172427 |
| Held-out folds 3 and 4 calibrated log loss | 0.038023 |

Before writing `retriever_extra_rows.jsonl.gz` and `stage2a_pretrain.jsonl.gz`, assembly applies three safety filters:

1. **Unseen ROR exclusion**: Drops any unlabeled assertion where the calibrated teacher assigns `p >= 0.5` to a sealed unseen ROR, removing 1,036 items.
2. **Bare scheme and wrapper hazard filters**: Drops unverified positive teacher items whose `[TARGET]` matches a bare funding scheme pattern such as Horizon 2020 or KAKENHI without naming an organization, or matches wrapper nouns such as hospital, clinic, or alumni association when the candidate ROR lacks that wrapper or healthcare grounding.
3. **Bare Mode 1 homonym guard**: Zeroes or skips bare Mode 1 funder names matching the 2,221 normalized ambiguous homonym entries or splitting `p >= 0.35` across distinct ROR lineage components.
