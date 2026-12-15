# Inference

This document explains how to link funder assertions to ROR v2.16 records with the trained retriever and set model. The inference code lives in `src/funder_set_point/match.py`, `src/funder_set_point/dense_retriever.py`, `src/funder_set_point/match_io.py`, `src/funder_set_point/hub_set_model.py`, `src/funder_set_point/candidates.py`, `src/funder_set_point/data_loader.py`, and the opt-in fast modules `fast_bundle.py`, `fast_encoder.py`, `fast_features.py`, `fast_scorer.py`, and `fast_router.py`.

| Module | Role |
|---|---|
| `match.py` | Runs the end-to-end pipeline, two-phase lexical dispatch, `retriever` and `fast-cache` prewarming, and the `FunderMatcher` Python class |
| `dense_retriever.py` | Encodes queries and ROR cards with config-aware atomic `ror_vectors.pt` caching, CPU metadata verification, and Hub vector fallback |
| `match_io.py` | Normalizes `.txt`/`.txt.gz` and `.jsonl`/`.jsonl.gz` inputs, manages the bounded `--dedup-cache` LRU, and handles async chunk writing |
| `hub_set_model.py` | Provides the standalone `SetMatcher` loader, `Packer`, and `format_query` with zero training dependencies |
| `candidates.py` | Implements `FunderCandidateGenerator` for lexical windows, acronyms, schemes, grant prefixes, external IDs, and lineage indices |
| `data_loader.py` | Implements `ModeIsolatedCandidateGenerator`, compact card formatting, and deterministic candidate shuffling |
| `fast_bundle.py` | Loads and verifies `funder-fast-v1` bundles, builds or loads projected `--fast-cache` indices, and exposes `FunderFastEngine` |
| `fast_encoder.py`, `fast_features.py`, `fast_scorer.py`, `fast_router.py` | Encode E5 query and passage interactions once, score 48-candidate pools with 88 features, and route shortlists of width 4 or 8 to the overlaid reviewer |

## What you need

| Item | Source |
|---|---|
| Records folder | `data/ror_records` from the dataset, or built with [Phase 1](training-1-data.md#step-1-make-the-records-folder) |
| Lookups folder | `data/lookups` from the dataset for Chinese provincial FundRef exclusions, homonyms, schemes, NIH ICs, and UKRI prefixes |
| Retriever | Local folder from Phase 3 or `adambuttrick/funder-set-point-retriever-e5-base` |
| Set model | Local folder from Phase 4 or `adambuttrick/funder-set-point-set-model-mmbert-base` |

Both Stage 1 generators read the ROR records folder dynamically. If you supply a newer ROR release, the lexical index and retriever also score the new organizations without retraining.

## Match a file

Run the full two-stage matcher with `funder_set_point.match run`:

```bash
uv run python -m funder_set_point.match run --input queries.jsonl \
    --records dataset/data/ror_records --lookups dataset/data/lookups \
    --retriever adambuttrick/funder-set-point-retriever-e5-base \
    --set-model adambuttrick/funder-set-point-set-model-mmbert-base \
    --record-vectors ror_vectors.pt --out answers.jsonl
```

The first run encodes all 150,849 ROR card texts if `ror_vectors.pt` does not exist locally, then saves the vectors atomically for reuse. You can also download the precomputed `ror_v2_16/ror_vectors.pt` directly from `adambuttrick/funder-set-point-retriever-e5-base`, or build and verify the cache ahead of time with `match retriever`:

```bash
uv run python -m funder_set_point.match retriever \
    --records dataset/data/ror_records --lookups dataset/data/lookups \
    --retriever adambuttrick/funder-set-point-retriever-e5-base \
    --record-vectors ror_vectors.pt
```

Prewarming `ror_vectors.pt` once before launching multiple processes stops parallel workers from encoding the ROR registry at the same time. When `ror_vectors.pt` already matches the records hash, retriever weights, and card settings, `match retriever` verifies the `.meta.json` sidecar or PyTorch zip header on CPU without loading `SentenceTransformer` on GPU or reading the 232 MB vector tensor, exiting in under 0.1 seconds.

`match run` overlaps the next chunk's CPU preparation and lexical matching with Stage 2 GPU scoring. Pass `--workers N` greater than 1 to `run` or `candidates` to run a persistent multiprocessing lexical pool alongside GPU dense retrieval.

## Opt-in fast mode

The default `match run` path scores all 48 Stage 1 candidates with the full `mmBERT-base` set model. Pass `--fast` or `--fast-model` to opt into the faster shortlist pipeline instead.

```bash
uv run python -m funder_set_point.match run --fast \
    --input queries.jsonl \
    --records dataset/data/ror_records --lookups dataset/data/lookups \
    --fast-model adambuttrick/funder-set-point-fast \
    --fast-cache fast_cache.safetensors \
    --out answers.jsonl
```

Passing `--fast-model` implies `--fast`. Passing `--fast` without `--fast-model` resolves `adambuttrick/funder-set-point-fast`.

The fast engine runs four steps per query without encoding queries twice:

1. **Single-pass E5 encoding and dense retrieval.** The frozen E5 encoder produces pooled query vectors, four quarter-span slots, projected token vectors, token IDs, and Layer-8 contextual states in one forward pass, then retrieves top-32 dense candidates from the projected passage index.
2. **Interaction scoring over all 48 candidates.** `InteractionScorer` combines 48 token-interaction features, 12 ROR parent-child graph features, 28 mode-isolated provenance features, and Layer-8 bidirectional token alignment over the merged 48-candidate pool.
3. **Shortlist routing with safety guarantees.** `FunderBenefitRouter` picks width 4 for clean high-margin queries and width 8 for Mode 5, compound names, bare homonyms, ambiguous acronyms, bare schemes, or tight margins. Shortlist assembly preserves cross-lineage homonym twins and grounded compound parent-child pairs so bare homonym abstention and multi-ROR completeness stay intact.
4. **Shortlist review with dual Platt calibration.** An overlaid packed `mmBERT-base` reviewer scores only the 4-card or 8-card shortlist and applies `mode1` or `contextual` Platt scaling at threshold `0.5`.

### Projected cache and int8 quantization

`--fast-cache` saves the projected E5 passage tables in a `.safetensors` file keyed by the records hash, retriever weights, scorer weights, card settings, and quantization flag. Add `--quantize-index` to store the projected token tables in symmetric int8 with fp16 scales for lower disk and GPU memory usage.

Prewarm the projected cache once before launching sharded or multi-process runs with `match fast-cache`:

```bash
uv run python -m funder_set_point.match fast-cache \
    --records dataset/data/ror_records \
    --fast-model adambuttrick/funder-set-point-fast \
    --fast-cache fast_cache.safetensors
```

Add `--quantize-index` to `match fast-cache` when prewarming an int8 cache. On a warm cache hit, `match fast-cache` checks safetensors metadata on CPU without loading E5 or the reviewer, prints `warm-hit` to stderr, and exits with code 0.

### Accepted input formats

The CLI accepts three input formats:

1. **Plain text `.txt` or `.txt.gz`.** One funder name per line. The matcher assigns 0-based string line indices as `"id"` and formats each line as a Mode 1 query.
2. **Query JSON Lines `.jsonl` or `.jsonl.gz`.** Rows with `{"id": ..., "text": ...}` use `text` directly if it starts with `[TARGET]`, or format it as Mode 1 via `format_query`. Rows with structured fields `name` or `funder_name`, `scheme`, `award_ids`, `award_title`, `siblings`, `work_countries`, `work_affiliations`, `work_affiliation_rors`, `work_language`, `work_type`, `work_venue`, `work_title`, and `funding_statement` format via `format_query` and pass through the mode-isolated candidate generator.
3. **Canonical work JSON Lines `.jsonl` or `.jsonl.gz`.** Rows with `{"record_id": ..., "assertions": [...]}` emit one output row per assertion with `"id": f"{record_id}:{idx}"` using the richest mode available on that work. Works with an empty `assertions` list emit zero output rows.

Each output row of `run` and `answer` has the form `{"id": str, "ror_ids": list[str], "p": list[float]}`. An empty `ror_ids` list indicates abstention.

## Chunked streaming, deduplication, and resume

`match` processes inputs in chunks of 100,000 rows by default via `--chunk-size`. Within each chunk, it deduplicates identical queries so repeated inputs run through the retriever and set model once. Across chunks, `--dedup-cache` keeps an in-memory LRU cache of the 200,000 most recent query results by default. Pass `--dedup-cache 0` to turn cross-chunk caching off. On repeated Mode 1 and Mode 2 corpora, cross-chunk caching avoids re-scoring frequent funder strings across chunk boundaries while writing results in exact input order.

If an uncompressed `.jsonl` run stops early, pass the same command with `--resume` and the same `--chunk-size`:

```bash
uv run python -m funder_set_point.match run --input queries.jsonl \
    --records dataset/data/ror_records --lookups dataset/data/lookups \
    --retriever adambuttrick/funder-set-point-retriever-e5-base \
    --set-model adambuttrick/funder-set-point-set-model-mmbert-base \
    --record-vectors ror_vectors.pt --out answers.jsonl --resume
```

`--resume` validates complete lines already written to `--out`, trims any partial trailing line, and continues from the next expanded output item. If `--out` already holds every expected output row, `match` exits immediately without loading GPU weights.

## Multi-GPU and multi-process sharding

Use `jobs/shards.py` to split one input file across multiple GPUs or multiple worker processes per GPU via `--procs-per-gpu`:

```bash
uv run python jobs/shards.py \
    --input queries.jsonl --out answers.jsonl \
    --gpus 4 --procs-per-gpu 2 --partition hash -- \
    uv run python -m funder_set_point.match run \
        --records dataset/data/ror_records --lookups dataset/data/lookups \
        --retriever adambuttrick/funder-set-point-retriever-e5-base \
        --set-model adambuttrick/funder-set-point-set-model-mmbert-base \
        --record-vectors ror_vectors.pt --dedup-cache 200000 --workers 10
```

`jobs/shards.py` reads `.txt`, `.txt.gz`, `.jsonl`, and `.jsonl.gz` inputs, honors existing `CUDA_VISIBLE_DEVICES` masks including MIG UUIDs, and assigns worker `i` to `visible_devices[i // procs_per_gpu]`. It handles two partition modes:

- **`hash`, the default.** Streams the input once and routes rows by CRC32 to `gpus * procs_per_gpu` shards while writing output-line shard indices to `<out>.parts/order.bin`. Plain strings, flat queries, and Mode 1 or Mode 2 single-assertion works hash on funder text, scheme, and award IDs so duplicates co-locate on the same worker and hit `--dedup-cache`. Multi-assertion works and contextual works hash on `record_id` so high-volume funders spread evenly across workers instead of creating a straggler shard.
- **`contiguous`.** Splits consecutive rows into shards without reordering and joins shard outputs sequentially after checking every shard's output line count.

For canonical works, `jobs/shards.py` records one output entry per assertion in `order.bin` and skips 0-assertion works, matching `match.py` line for line. Rows without an explicit ID receive injected global 0-based non-blank indices before sharding so fallback IDs stay identical to a single-process run. If a sharded run stops early, `<out>.parts/plan.json` validates `--gpus`, `--procs-per-gpu`, and `--partition` on resume, skips 0-row shards, and reassembles `<out>` atomically once all workers finish.

## Match in two steps

Run Stage 1 and Stage 2 separately when you want to inspect or cache candidate pools before scoring.

1. Generate up to 48 candidates per query:

   ```bash
   uv run python -m funder_set_point.match candidates --input queries.jsonl \
       --records dataset/data/ror_records --lookups dataset/data/lookups \
       --retriever adambuttrick/funder-set-point-retriever-e5-base \
       --record-vectors ror_vectors.pt --out candidates.jsonl
   ```

   Each row contains `{"id": ..., "query": ..., "candidates": [...]}`. By default, Stage 1 merges the top 32 dense retriever hits via `--dense-k 32` with mode-isolated lexical and lookup hits up to `--cap 48`, then shuffles the candidate list deterministically using `--seed 1363` and the query string.

2. Score the candidate lists with the set model:

   ```bash
   uv run python -m funder_set_point.match answer --input candidates.jsonl \
       --records dataset/data/ror_records --lookups dataset/data/lookups \
       --set-model adambuttrick/funder-set-point-set-model-mmbert-base \
       --out answers.jsonl
   ```

## Use from Python

### End-to-end matcher

`FunderMatcher` loads the ROR registry, lookups, Stage 1 retriever, lexical generator, and Stage 2 set model together:

```python
from funder_set_point.match import FunderMatcher

with FunderMatcher(
    records_dir="dataset/data/ror_records",
    retriever="adambuttrick/funder-set-point-retriever-e5-base",
    set_model="adambuttrick/funder-set-point-set-model-mmbert-base",
    lookups_dir="dataset/data/lookups",
    record_vectors="ror_vectors.pt",
    workers=16,
) as m:
    results = m.match(["National Science Foundation"])
```

Set `workers` above 1 to enable a persistent CPU lexical pool. Using a `with` block or calling the `close` method shuts down the worker pool after matching finishes.

To use opt-in fast mode from Python, pass `fast=True` or a `fast_model` path:

```python
from funder_set_point.match import FunderMatcher

with FunderMatcher(
    records_dir="dataset/data/ror_records",
    lookups_dir="dataset/data/lookups",
    fast=True,
    fast_model="adambuttrick/funder-set-point-fast",
    fast_cache="fast_cache.safetensors",
    quantize_index=False,
    workers=16,
) as m:
    results = m.match(["National Science Foundation"])
```

### Standalone Hub set model

`funder_set_point.hub_set_model` has zero imports from the rest of the repository and requires only `torch`, `transformers`, `safetensors`, `huggingface_hub`, and `numpy`. When `record_texts` is omitted, `SetMatcher.from_pretrained` downloads `ror_v2_16/ror_cards.jsonl.gz` automatically from the model repository.

```python
from funder_set_point.hub_set_model import SetMatcher, format_query

matcher = SetMatcher.from_pretrained("adambuttrick/funder-set-point-set-model-mmbert-base")

q1 = format_query("National Science Foundation")
q4 = format_query(
    name="NSFC",
    award_ids=["62176001"],
    siblings=["Ministry of Science and Technology of the People's Republic of China"],
    work_countries=["CN"],
    work_affiliations=["Tsinghua University"],
    work_language="en",
    work_type="article",
)

preds = matcher.predict([
    (q1, ["https://ror.org/021nxhr62", "https://ror.org/01h0zpd94"]),
    (q4, ["https://ror.org/01h0zpd94", "https://ror.org/021nxhr62"]),
])
```

`matcher.probabilities` selects `mode1` or `contextual` Platt parameters automatically based on whether the query contains only `[TARGET] name:` or additional contextual tags. `matcher.predict` keeps every candidate with calibrated `p >= 0.5`.

## Mode-isolated lexical and lookup generator

`ModeIsolatedCandidateGenerator` sanitizes each record before generating candidates so Stage 1 never leaks fields outside the active mode. Across modes, `FunderCandidateGenerator` combines six candidate signals:

1. **IDF-weighted lexical window search.** Splits `[TARGET]` text and `[STATEMENT]` spans at punctuation, `of`, and `and` boundaries, expands common multilingual abbreviations such as `univ` and `fdn`, and extracts CJK character bigrams. A prefix screen in `numpy` filters out variants whose rare tokens cannot reach the IDF cut of 4.2 or half of total IDF, leaving only high-coverage matches with place and funder-type bonuses.
2. **Acronym and initialism lookup.** Matches case-sensitive acronyms and short-query case-folded acronyms, prioritizing records matching `[WORK]` or `[SIBLINGS]` countries and `funder` or `government` ROR types. A synthetic `uox` and `ux` initialism index provides fallback candidates for phrases like `"University of X"` when context agrees.
3. **Homonym and variant tables.** Looks up normalized names in `ambiguous_funder_names_ror.json` covering 4,014 ambiguous funder variants and OpenAlex funder names.
4. **Funding scheme and award-prefix rules.** Maps scheme strings via `scheme_to_ror_candidates.json`, extracts two-letter NIH institute codes from grant patterns such as `R01CA123456` via `nih_ic_to_ror.json`, and maps UKRI prefixes such as `EP/` and `MR/` via `ukri_council_to_ror.json`.
5. **External ID resolution.** Resolves valid inline or sibling `ror`, `fundref`, `isni`, and `grid` identifiers while blocking the 61 conflated Chinese provincial FundRef IDs.
6. **Relation expansion.** Adds `parent` and matching `child` records of the top 12 hits so compound or hierarchical assertions have every named organization in the candidate pool.

Ties in exact and acronym ranking break deterministically by a `blake2b` hash of the input text and the candidate ROR ID.

## Front-loaded ROR card format

Both Stage 1 and Stage 2 read the same compact card representation for every ROR v2.16 record. Each card front-loads identity fields before location and lineage metadata:

```text
[021nxhr62] National Science Foundation | acr: NSF | alt: U.S. National Science Foundation | loc: Alexandria, United States (US) | type: funder, government (active) | parent: United States Federal Government (0475g5967)
```

Specifically, `format_compact_ror_card` emits:

- `[short_ror_id]` followed by the ROR display name.
- `acr:` with up to 6 unique acronyms.
- `alt:` with up to 8 deduplicated labels and aliases.
- `loc:` with up to 2 locations formatted as city, country, and two-letter country code.
- `type:` with ROR types and status.
- `parent:` up to 3, `predecessor:` up to 2, and `successor:` up to 2, each showing the target name and short ROR ID.

Cards omit raw FundRef IDs, `child` lists, and `related` lists so multilingual names and acronyms stay within the 128-token retriever budget and the 96-token cross-encoder card budget.

## Packed FlashAttention-2 inference on CUDA GPUs

Installing the GPU extra with `uv sync --extra gpu` installs `flash-attn` on Linux x86_64 Python 3.12 and `orjson` for fast JSONL serialization. On Ampere and newer CUDA GPUs with `flash-attn` installed, `SetMatcher` packs all queries and candidate cards in a batch into one unpadded 1D token tensor up to `--batch-tokens 65536`. Longest inputs pack first to balance batch shapes. The ModernBERT encoder runs in `bf16` using `flash_attention_2` with `cu_seqlens` boundaries, and the linear scoring head runs in `fp32` on mean-pooled candidate token states.

On older pre-Ampere `fp16` CUDA cards or when FlashAttention-2 is absent, `SetMatcher` falls back automatically to padded SDPA batches of `--batch-size 32` in `bf16` or `fp16` on CUDA or `fp32` on CPU and Apple Silicon. On `wild_400`, packed Hub inference across 400 works and 652 unique queries completes in 115.4 seconds on one CUDA GPU.

## Benchmarking and parity checks

Run `jobs/benchmark_match.py` on a GPU host to record warm throughput and verify equivalence:

```bash
uv run python jobs/benchmark_match.py \
    --dataset-dir dataset \
    --records dataset/data/ror_records --lookups dataset/data/lookups \
    --retriever adambuttrick/funder-set-point-retriever-e5-base \
    --set-model adambuttrick/funder-set-point-set-model-mmbert-base \
    --record-vectors ror_vectors.pt \
    --json-out benchmark_report.json
```

The script measures warm Stage 1 dense and lexical throughput, Stage 2 packed `mmBERT-base` throughput, end-to-end `assertions/s`, and peak CUDA allocated memory in GiB via `torch.cuda.max_memory_allocated` on both Mode 1 queries and Mode 4/5 contextual works, plus cross-chunk `--dedup-cache` speedup on a repeated Mode 1 corpus. It verifies exact candidate equivalence across single-pass `phase="full"` with `workers=1`, explicit two-phase lexical dispatch, and parallel `FunderMatcher.candidates`, checks output parity between single-process `match run` and 2-shard `jobs/shards.py` in both `hash` and `contiguous` modes, and runs a packed `flash_attention_2` backward autograd check when CUDA and `flash-attn` are available. Pass `--fast`, `--fast-model`, `--fast-cache`, and optional `--quantize-index` to benchmark the fast path with the same parity checks.
