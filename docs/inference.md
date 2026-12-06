# Inference

This document explains how to link funder assertions to ROR v2.16 records with the trained retriever and set model. The inference code lives in `src/funder_set_point/match.py`, `src/funder_set_point/hub_set_model.py`, `src/funder_set_point/candidates.py`, and `src/funder_set_point/data_loader.py`.

| Module | Role |
|---|---|
| `match.py` | Runs the end-to-end pipeline, chunked streaming, `--resume`, and `FunderMatcher` Python class |
| `hub_set_model.py` | Provides the standalone `SetMatcher` loader, `Packer`, and `format_query` with zero training dependencies |
| `candidates.py` | Implements `FunderCandidateGenerator` for lexical windows, acronyms, schemes, grant prefixes, and external IDs |
| `data_loader.py` | Implements `ModeIsolatedCandidateGenerator`, compact card formatting, and deterministic candidate shuffling |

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

The first run encodes all 150,849 ROR card texts if `ror_vectors.pt` does not exist locally, then saves the vectors for reuse. You can also download the precomputed `ror_v2_16/ror_vectors.pt` directly from `adambuttrick/funder-set-point-retriever-e5-base`.

Pass `--workers N` to `run` or `candidates` to parallelize Stage 1 CPU lexical matching across `N` worker processes. When `--workers` is greater than 1, `match` runs lexical generation concurrently with GPU dense retrieval and overlaps the next chunk's CPU preparation with Stage 2 GPU scoring.

### Accepted input formats

The CLI accepts three input formats:

1. **Plain text `.txt`**: One funder name per line. The matcher assigns 0-based string line indices as `"id"` and serializes each line as a Mode 1 query.
2. **Query JSON Lines `.jsonl` or `.jsonl.gz`**: Rows with `{"id": ..., "text": ...}` use `text` directly if it starts with `[TARGET]`, or format it as Mode 1 via `format_query`. Rows with structured fields `name` or `funder_name`, `scheme`, `award_ids`, `award_title`, `siblings`, `work_countries`, `work_affiliations`, `work_affiliation_rors`, `work_language`, `work_type`, `work_venue`, `work_title`, and `funding_statement` format via `format_query` and pass through the mode-isolated candidate generator.
3. **Canonical work JSON Lines `.jsonl` or `.jsonl.gz`**: Rows with `{"record_id": ..., "assertions": [...]}` emit one output row per assertion with `"id": f"{record_id}:{idx}"` using the richest mode available on that work.

Each output row of `run` and `answer` has the form `{"id": str, "ror_ids": list[str], "p": list[float]}`. An empty `ror_ids` list indicates abstention.

## Chunked streaming and resume

`match` processes inputs in chunks of 100,000 rows by default via `--chunk-size`. Within each chunk, it deduplicates identical queries so repeated strings run through the retriever and set model once, then writes results to `--out` in the exact input order and flushes to disk.

If an uncompressed `.jsonl` run stops early, pass the same command with `--resume` and the same `--chunk-size`:

```bash
uv run python -m funder_set_point.match run --input queries.jsonl \
    --records dataset/data/ror_records --lookups dataset/data/lookups \
    --retriever adambuttrick/funder-set-point-retriever-e5-base \
    --set-model adambuttrick/funder-set-point-set-model-mmbert-base \
    --record-vectors ror_vectors.pt --out answers.jsonl --resume
```

`--resume` validates complete lines already written to `--out`, trims any partial trailing line, and continues from the next input row.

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
    workers=8,
) as m:
    results = m.match(["National Science Foundation"])
```

Set `workers` to a value above 1 to enable a persistent CPU lexical pool. Using a `with` block or calling the `close` method shuts down the worker pool after matching finishes.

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

1. **IDF-weighted lexical window search**: Splits `[TARGET]` text and `[STATEMENT]` spans at punctuation, `of`, and `and` boundaries, expands common multilingual abbreviations such as `univ` and `fdn`, and extracts CJK character bigrams. A prefix screen in `numpy` filters out variants whose rare tokens cannot reach the IDF cut of 4.2 or half of total IDF, leaving only high-coverage matches with place and funder-type bonuses.
2. **Acronym and initialism lookup**: Matches case-sensitive acronyms and short-query case-folded acronyms, prioritizing records matching `[WORK]` or `[SIBLINGS]` countries and `funder` or `government` ROR types. A synthetic `uox` and `ux` initialism index provides fallback candidates for phrases like `"University of X"` when context agrees.
3. **Homonym and variant tables**: Looks up normalized names in `ambiguous_funder_names_ror.json` covering 4,014 ambiguous funder variants and OpenAlex funder names.
4. **Funding scheme and award-prefix rules**: Maps scheme strings via `scheme_to_ror_candidates.json`, extracts two-letter NIH institute codes from grant patterns such as `R01CA123456` via `nih_ic_to_ror.json`, and maps UKRI prefixes such as `EP/` and `MR/` via `ukri_council_to_ror.json`.
5. **External ID resolution**: Resolves valid inline or sibling `ror`, `fundref`, `isni`, and `grid` identifiers while blocking the 61 conflated Chinese provincial FundRef IDs.
6. **Relation expansion**: Adds `parent` and matching `child` records of the top 12 hits so compound or hierarchical assertions have every named organization in the candidate pool.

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

When `flash-attn` is installed on a CUDA GPU via `uv sync --extra gpu`, `SetMatcher` packs all queries and candidate cards in a batch into one unpadded 1D token tensor up to `--batch-tokens 65536`. Longest inputs pack first to balance batch shapes. The ModernBERT encoder runs in `bf16` using `flash_attention_2` with `cu_seqlens` boundaries, and the linear scoring head runs in `fp32` on mean-pooled candidate token states.

When FlashAttention-2 is absent, `SetMatcher` falls back automatically to padded SDPA batches of `--batch-size 32` in `bf16` on CUDA or `fp32` on CPU and Apple Silicon. On `wild_400`, packed Hub inference across 400 works and 652 unique queries completes in 115.4 seconds on one CUDA GPU.
