# Funder set point matching

Funder set point matching links funder assertions from research works to [ROR](https://ror.org) records. A funder assertion can name zero, one, or more organizations. The matcher handles five query modes, from a bare funder name in Mode 1 up to full work metadata and a funding acknowledgment statement in Mode 5.

The repository holds the code that prepares the data, trains the models, runs inference, and scores predictions. The dataset and trained models live on the Hugging Face Hub, as listed in [Data and models](#data-and-models).

## How the matcher works

The matcher runs in two stages. Stage 1 gathers up to 48 candidate ROR records for each query. Stage 2 reads the query together with all its candidate cards in one sequence, scores each candidate, and outputs calibrated probabilities.

```mermaid
flowchart LR
    Q(["Funder query<br/>(Modes 1 to 5)"])
    subgraph stage1 ["Stage 1: find the candidates"]
        R["Retriever<br/>(multilingual-e5-base)"]
        L["Lexical & lookup index<br/>(names, acronyms, schemes, IDs)"]
        C["Candidate list<br/>(up to 48 records,<br/>seeded random order)"]
    end
    subgraph stage2 ["Stage 2: select the records"]
        M["Set model<br/>(mmBERT-base cross-encoder)"]
        P["Mode-conditioned Platt scaling<br/>(mode1 or contextual)"]
        T["Set point threshold<br/>(keep p >= 0.5)"]
    end
    A(["Answer:<br/>ROR IDs and p"])
    Q --> R
    Q --> L
    R -- "top 32 dense hits" --> C
    L -- "lexical, scheme, and ID hits" --> C
    C -- "query and<br/>candidate cards" --> M
    M -- "raw logits" --> P
    P -- "calibrated p" --> T
    T --> A
```

### Terms

| Term | Meaning |
|---|---|
| ROR record | One organization in the ROR registry. The matcher indexes all 150,849 active and inactive records of ROR data release v2.16 |
| Card text | The compact text of a ROR record that the models read. It front-loads the short ROR ID, display name, acronyms, and alternate names, followed by locations, types, status, and parent, predecessor, and successor links |
| Funder assertion | One structured funder entry from a work record, with fields such as funder name, funding scheme, award IDs, and award title |
| Mode | One of five context levels, from Mode 1 with only the funder name to Mode 5 with all work metadata and the funding statement |
| Query | The serialized string built from a funder assertion and its allowed context for a given mode |
| Candidate | A ROR record that Stage 1 proposes for a query. Stage 2 scores only these candidates |
| p | The calibrated probability from the set model that the query names a candidate |
| Calibrated | p is calibrated when it matches the true rate of correct matches. For example, 80% of candidates with p = 0.8 are correct |
| Answer | The set of ROR IDs with p >= 0.5 for a query. An empty answer means the matcher assigns no ROR organization |

### Query modes

The serializer formats each query into tagged sections using only the fields permitted by the active mode.

| Mode | Name | Sections included |
|---|---|---|
| Mode 1 | `funder_string` | `[TARGET]` with `name:` only |
| Mode 2 | `funder_and_award` | `[TARGET]` with `name:`, `scheme:`, `award:`, and `title:` |
| Mode 3 | `assertion_set` | Mode 2 plus `[SIBLINGS]` with co-funder assertions on the same work |
| Mode 4 | `work_metadata` | Mode 3 plus `[WORK]` with countries, affiliation RORs, affiliation strings, language, resource type, venue, and title |
| Mode 5 | `statement_and_assertions` | Mode 4 plus `[STATEMENT]` with the raw funding acknowledgment text |

Focal `[TARGET]` queries never copy external funder IDs during training or standard evaluation. Upstream sibling assertions in `[SIBLINGS]` keep valid publisher-supplied IDs while stripping 61 conflated Chinese provincial FundRef IDs.

### Stage 1: find the candidates

The set model cannot score all 150,849 ROR records for every query. Stage 1 reduces the search space to at most 48 candidates per query using two complementary signals:

- **Dense retriever**: A dual encoder based on `intfloat/multilingual-e5-base` encodes the query with the `query: ` prefix up to 384 tokens and each ROR card with the `passage: ` prefix up to 128 tokens. It keeps the top 32 records by cosine similarity.
- **Mode-isolated lexical and lookup generator**: An IDF-weighted name, label, and alias window matcher combines with case-sensitive acronym lookup, 4,014 ambiguous funder variant entries, funding scheme tables, NIH and UKRI grant prefix patterns, upstream non-blocked external ID maps, and parent-child relation expansion. It fills remaining candidate slots up to 48 records.

Each ROR v2.16 card text puts identity fields first: display name, up to 6 acronyms, and up to 8 alternate names, followed by up to 2 locations, types, status, and capped lineage links for `parent`, `predecessor`, and `successor` relations. Cards omit raw FundRef IDs, `child`, and `related` lists so key aliases stay inside the 128-token retriever window and the 96-token cross-encoder window. Stage 1 strips 61 conflated Chinese provincial FundRef IDs from candidate signals.

The merged candidate list is placed in a deterministic random order keyed by the seed and query string. Shuffling ensures the set model cannot infer which generator proposed a candidate.

### Stage 2: select the records

The set model is a packed cross-encoder built on `jhu-clsp/mmBERT-base`. It reads the query and all candidate cards in one sequence: `[CLS] query [SEP] card 1 [SEP] card 2 [SEP] ...`, up to 4,992 total tokens. The query takes up to 384 tokens and each candidate card takes up to 96 tokens.

An fp32 linear head maps the mean hidden state of each candidate's tokens to a raw logit. Mode-conditioned Platt scaling converts each logit into a calibrated probability via the logistic sigmoid of `a * logit + b`. Bare Mode 1 queries use `mode1` parameters `a = 0.707231` and `b = -0.05199`. Contextual queries in Modes 2 to 5 use `contextual` parameters `a = 0.65002` and `b = -0.191547`. The global fallback uses `a = 0.664967` and `b = -0.143727`.

Reading all candidates together allows the model to compare competing organizations directly, such as selecting a specific institute instead of its umbrella ministry or abstaining when two homonyms tie without location context. Every candidate with `p >= 0.5` enters the answer set.

### The meaning of "set point"

The name comes from two design choices. The set model evaluates the candidate list as one set rather than one pair at a time. The probability `p = 0.5` acts as the calibrated set point separating accepted ROR records from rejected ones.

## Results

All results below use the released retriever and set model with threshold `p >= 0.5`. Values are percentages.

### Main evaluation splits and benchmarks

Exact match is the share of queries where the predicted ROR set equals the gold ROR set. Precision, recall, and F1 are micro-averaged over ROR IDs. NIL FPR is the share of no-organization queries where the matcher predicts at least one ROR ID.

| Split | Queries | Exact match | Precision | Recall | F1 | NIL FPR |
|---|---:|---:|---:|---:|---:|---:|
| `val` | 4,209 | 96.67 | 97.10 | 98.59 | 97.84 | 5.63 |
| `test` | 4,222 | 96.76 | 97.39 | 98.63 | 98.01 | 6.42 |
| `unseen_organizations` overall | 7,934 | 95.41 | 96.36 | 97.03 | 96.69 | 7.04 |
| `unseen_organizations` 2,886 unseen RORs | 6,812 | 95.82 | 97.46 | 97.03 | 97.24 | n/a |
| `benchmark_v2_16_aligned` occurrence-weighted | 3,505 | 97.96 | 98.70 | 97.84 | 98.27 | 0.87 |
| `benchmark_v2_16_aligned` unweighted | 3,505 | 90.19 | 87.46 | 94.44 | 90.81 | 10.33 |

No training row in either stage contains any of the 2,886 held-out active unseen RORs or their 1-hop lineage neighbors as a positive target.

### Post-cutoff Crossref and DataCite benchmark

The `wild_400` benchmark evaluates 400 blind-annotated works published after training cutoffs with zero DOI overlap against training or held-out splits. It compares `funder-set-point` against raw publisher metadata links and cleaned publisher metadata links with withdrawn RORs resolved.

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
| Mode 1 `funder_string` | 400 | funder-set-point | 97.25 | 98.83 | 97.97 | 98.40 | 3.49 |

On `overall_400`, `funder-set-point` gets 99 works right where cleaned publisher metadata is wrong, and is wrong on 3 works where cleaned publisher metadata is right. [docs/evaluation.md](docs/evaluation.md) reports full mode breakdowns, confidence intervals, and stress slice results.

## Repository layout

```text
src/funder_set_point/
  records.py            phase 1: ROR v2.16 records, withdrawn chains, external ID maps
  splits.py             phase 1: ROR lineage holdout, work-key clustering, blend weights
  teacher.py            phase 1: teacher request shards, HTTP scoring, calibration, assembly
  data_loader.py        mode isolation, compact ROR cards, candidate merging
  candidates.py         lexical window index, acronyms, schemes, grant prefixes, lookups
  serialize.py          deterministic Mode 1 to Mode 5 query serializer
  stage1_retriever.py   phase 3: multilingual-e5-base mining, training, evaluation, caching
  dense_retriever.py    unpadded FlashAttention-2 E5 retriever and fast vector cache check
  stage2_set_model.py   phase 4: mmBERT-base Stage 2A, 5-fold CV, audit, Platt scaling, Stage 2B
  fast_encoder.py       single-pass E5 slot, token, and Layer-8 contextual encoder
  fast_features.py      88-feature token-overlap, ROR graph, and query-parsed provenance extractor
  fast_scorer.py        Layer-8 token-alignment interaction scorer and disagreement gate
  fast_router.py        safety-routed shortlist builder and reviewer weight overlay
  fast_bundle.py        funder-fast-v1 bundle verifier, projected caches, and FunderFastEngine
  fast_fit.py           memory-safe 1x H200 fast bundle and dual Platt trainer
  fast_fit_data.py      Stage 2A teacher distillation and Stage 2B shortlist builder
  match.py              end-to-end chunked matcher CLI and FunderMatcher Python API
  match_io.py           streaming reader, chunk deduplicator, and atomic resume writer
  hub_set_model.py      standalone Hugging Face Hub SetMatcher and format_query loader
  evaluate_scorecard.py stratified scorecard, mode deltas, and stress slice evaluation
  compare_models.py     paired exact McNemar test and cluster bootstrap comparison
  wild_eval.py          wild_400 Hub inference, blind annotation queue, and scorecard
docs/                   detailed guides for inference, training phases, evaluation, and Jobs
jobs/                   Hugging Face Jobs scripts and submit wrapper
tests/                  unit tests
```

## Install

The project uses [uv](https://docs.astral.sh/uv/). Run this command in the repository root:

```bash
uv sync
```

Training requires a CUDA GPU. Inference runs on CPU or GPU, and CUDA GPUs run much faster with FlashAttention-2. On Linux with a CUDA GPU, install the `gpu` extra:

```bash
uv sync --extra gpu
```

Run the unit test suite with:

```bash
uv run pytest
```

## Quick start

These steps match funder strings or structured works using the released models. [docs/inference.md](docs/inference.md) describes all input formats and options.

1. Download the ROR records and lookup tables from the dataset:

   ```bash
   hf download adambuttrick/funder-set-point-matching-train-validation-test --repo-type dataset \
       --include "data/ror_records/*" "data/lookups/*" --local-dir dataset
   ```

2. Run matching on a JSON Lines or text file:

   ```bash
   uv run python -m funder_set_point.match run --input queries.jsonl \
       --records dataset/data/ror_records --lookups dataset/data/lookups \
       --retriever adambuttrick/funder-set-point-retriever-e5-base \
       --set-model adambuttrick/funder-set-point-set-model-mmbert-base \
       --record-vectors ror_vectors.pt --out answers.jsonl
   ```

   Each output row has the schema `{"id": ..., "ror_ids": [...], "p": [...]}`. Pass `--fast` with `--fast-cache fast_cache.safetensors` to use the shortlist bundle [funder-set-point-fast](https://huggingface.co/adambuttrick/funder-set-point-fast) for higher throughput.

3. Score candidate pairs directly in Python with the standalone Hub wrapper:

   ```python
   from funder_set_point.hub_set_model import SetMatcher, format_query

   matcher = SetMatcher.from_pretrained("adambuttrick/funder-set-point-set-model-mmbert-base")
   query = format_query("National Science Foundation", award_ids=["DMS-2101234"], work_countries=["US"])
   answers = matcher.predict([(query, ["https://ror.org/021nxhr62", "https://ror.org/01cwqze88"])])
   ```

### On Hugging Face Jobs

The scripts in `jobs/` run the training, matching, and evaluation steps on [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs) with outputs synced to a bucket. [docs/jobs.md](docs/jobs.md) explains the setup and environment variables.

```bash
jobs/submit.sh match --flavor h200 --timeout 3h --attempts 3 \
    -e INPUT=/bucket/inputs/queries.jsonl -e OUT=/bucket/runs/my-run/answers.jsonl
```

## Training

Training has four phases. Each phase consumes artifacts from earlier phases. The dataset repository includes the outputs of Phases 1 and 2 so you can start directly at Phase 3.

| Phase | Document | Output | Compute |
|---|---|---|---|
| 1. Data | [docs/training-1-data.md](docs/training-1-data.md) | ROR records, lineage-sealed splits, StartLux teacher pool and calibration | CPU for splits; 8 shards on 1 x NVIDIA H200 each for teacher scoring |
| 2. Synthetic & mined data | [docs/training-2-synthetic.md](docs/training-2-synthetic.md) | Non-Latin, messy surface, counterfactual minimal pairs, mined real works | CPU and language model batch workers |
| 3. Retriever | [docs/training-3-retriever.md](docs/training-3-retriever.md) | Dense retriever, precomputed ROR vectors, cached top-48 candidate pools | 1 x NVIDIA H200 |
| 4. Set model | [docs/training-4-set-model.md](docs/training-4-set-model.md) | Stage 2A warmup, 5-fold CV audit, Platt parameters, final set model | 5 x NVIDIA H200 in parallel for folds, 1 x H200 for Stage 2A and final |

## Evaluation

[docs/evaluation.md](docs/evaluation.md) defines all evaluation metrics, describes the benchmark splits and stress slices, and lists the commands to reproduce the scorecards.

## Data and models

| Repository | Content |
|---|---|
| [funder-set-point-matching-train-validation-test](https://huggingface.co/datasets/adambuttrick/funder-set-point-matching-train-validation-test) | ROR v2.16 records, lookup tables, lineage-sealed train/val/test/unseen splits, teacher judgments, synthetic pools, and evaluation benchmarks |
| [funder-set-point-retriever-e5-base](https://huggingface.co/adambuttrick/funder-set-point-retriever-e5-base) | Stage 1 dense retriever weights, `ror_v2_16/ror_vectors.pt`, compact ROR cards, and retrieval evaluation results |
| [funder-set-point-set-model-mmbert-base](https://huggingface.co/adambuttrick/funder-set-point-set-model-mmbert-base) | Stage 2 set model weights, fp32 linear head, standalone `set_model.py`, compact ROR cards, Platt parameters, and evaluation scorecards |
| [funder-set-point-fast](https://huggingface.co/adambuttrick/funder-set-point-fast) | Opt-in `--fast` shortlist bundle combining Stage 1 E5 weights, Layer-8 interaction scorer, safety router, overlaid shortlist reviewer, dual Platt calibration, and evaluation scorecards |

## Licenses of the parts

| Part | License |
|---|---|
| `src/funder_set_point/candidates.py` lexical index | MIT, adapted from `openalex-affiliation-matcher` and `ror-set-point-matching` |
| ROR v2.16 records and Crossref/DataCite metadata | CC0 |
| Teacher judgments | CC0. Derived from [StartLux-Decision-v1.1-27B-Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) by StartLux Labs; the teacher weights are CC BY-NC 4.0 and are not part of this repository |
| Retriever weights | MIT, derived from `intfloat/multilingual-e5-base` |
| Set model weights | MIT, derived from `jhu-clsp/mmBERT-base` |
