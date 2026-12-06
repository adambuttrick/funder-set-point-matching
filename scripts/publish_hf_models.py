"""Stage and upload Hugging Face Hub model repositories for funder set-point matching.

Generates compact ROR v2.16 cards in `ror_cards.jsonl.gz` with conflated FundRef IDs stripped,
builds SentenceTransformer and SetMatcher repository layouts, validates model card prose, and
optionally uploads to Hugging Face Hub.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import os
import re
import shutil
import sys


def default_root_dir() -> str:
    """Return `./dataset` when `./dataset/data` exists, else the current working directory."""
    ds_dir = os.path.join(os.getcwd(), "dataset")
    if os.path.isdir(os.path.join(ds_dir, "data")):
        return ds_dir
    return os.getcwd()


DEFAULT_ROOT_DIR = default_root_dir()
DEFAULT_WORK_DIR = "/tmp/hf_publish_work"
RETRIEVER_REPO_ID = "adambuttrick/funder-set-point-retriever-e5-base"
SET_MODEL_REPO_ID = "adambuttrick/funder-set-point-set-model-mmbert-base"

_MD_LINK_RE = re.compile(r"\]\([^)]*\)")
_CURLY_QUOTES = ("\u201c", "\u201d", "\u2018", "\u2019")


def _ensure_src_on_path(root_dir: str) -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for candidate in (
        os.path.join(root_dir, "src"),
        os.path.join(repo_root, "src"),
        os.path.join(os.getcwd(), "src"),
    ):
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.insert(0, candidate)


def _write_json(path: str, payload: object) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def _write_text(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def _resolve_first(candidates: list[str], label: str) -> str:
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Missing {label}; checked: {', '.join(candidates)}")


def _copy_file(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    shutil.copy2(src, dst)


def validate_readme_prose(markdown_text: str, label: str = "README.md") -> None:
    """Assert prose outside fenced code blocks has zero em/en dashes, curly quotes, or parens."""
    in_fence = False
    violations: list[str] = []
    for lineno, line in enumerate(markdown_text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if "\u2014" in line:
            violations.append(f"{label}:{lineno}: contains em dash: {line}")
        if "\u2013" in line:
            violations.append(f"{label}:{lineno}: contains en dash: {line}")
        for cq in _CURLY_QUOTES:
            if cq in line:
                violations.append(f"{label}:{lineno}: contains curly quote {cq!r}: {line}")
        without_links = _MD_LINK_RE.sub("]", line)
        if "(" in without_links or ")" in without_links:
            violations.append(f"{label}:{lineno}: contains parentheses outside code/link: {line}")
    if violations:
        raise AssertionError("README prose validation failed:\n" + "\n".join(violations))


def generate_ror_cards(root_dir: str, out_path: str, overwrite: bool = False) -> str:
    """Build `ror_cards.jsonl.gz` sorted by `ror_id` from CC0 ROR v2.16 with blocked FundRefs stripped."""
    if os.path.isfile(out_path) and not overwrite:
        return out_path
    _ensure_src_on_path(root_dir)
    from funder_set_point.stage2_set_model import (
        build_card_texts,
        load_all_blocked_fundrefs,
        load_ror_registry,
    )

    ror_by_id, _ = load_ror_registry(root_dir)
    blocked = load_all_blocked_fundrefs(root_dir)
    cards = build_card_texts(ror_by_id, blocked)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = f"{out_path}.tmp.{os.getpid()}"
    with gzip.open(tmp, "wt", encoding="utf-8") as gz:
        for rid in sorted(cards):
            gz.write(json.dumps({"ror_id": rid, "text": cards[rid]}, ensure_ascii=False) + "\n")
    os.replace(tmp, out_path)
    return out_path


def build_public_wild_400_scorecard(raw_scorecard: dict) -> dict:
    """Sanitize a `wild_400` scorecard JSON to an aggregate-only public dictionary."""
    raw_meta = raw_scorecard.get("metadata") or {}
    meta_keys = (
        "generated_at_epoch",
        "n_wild_rows",
        "n_scored",
        "n_missing_annotations",
        "n_missing_codex",
        "baseline_available",
        "extra_systems",
        "seen_train_rors_count",
        "elapsed_seconds",
    )
    clean_meta = {k: copy.deepcopy(raw_meta[k]) for k in meta_keys if k in raw_meta}
    raw_pred_meta = raw_meta.get("prediction_metadata")
    if isinstance(raw_pred_meta, dict):
        clean_meta["prediction_metadata"] = {
            k: copy.deepcopy(v)
            for k, v in raw_pred_meta.items()
            if k not in ("wild_jsonl", "baseline_run_dir", "v1_run_dir")
        }

    raw_perm = raw_scorecard.get("annotator_perm_agreement") or {}
    perm_keys = (
        "n_paired",
        "exact_set_match",
        "mode1_exact_set_match",
        "decision_class_agreement",
        "link_level_f1",
        "tp_links",
        "perm0_links",
        "perm1_links",
    )
    clean_perm = {k: copy.deepcopy(raw_perm[k]) for k in perm_keys if k in raw_perm}

    raw_errors = raw_scorecard.get("error_analysis") or {}
    clean_errors = {
        k: copy.deepcopy(v)
        for k, v in raw_errors.items()
        if not isinstance(v, list)
    }

    public_scorecard = {
        "metadata": clean_meta,
        "slices": copy.deepcopy(raw_scorecard["slices"]),
        "by_decision_class": copy.deepcopy(raw_scorecard["by_decision_class"]),
        "mode1_evaluation": copy.deepcopy(raw_scorecard["mode1_evaluation"]),
        "mode1_vs_richest_lift": copy.deepcopy(raw_scorecard["mode1_vs_richest_lift"]),
        "stage1_pool_recall": copy.deepcopy(raw_scorecard["stage1_pool_recall"]),
        "annotator_perm_agreement": clean_perm,
        "error_analysis": clean_errors,
    }

    dumped = json.dumps(public_scorecard, ensure_ascii=False)
    for forbidden in ("/Users/", "funder_name", '"doi"'):
        if forbidden in dumped:
            raise AssertionError(f"Public wild_400 scorecard contains forbidden substring {forbidden!r}")
    return public_scorecard


def build_retriever_readme() -> str:
    """Render and validate the model card README for `adambuttrick/funder-set-point-retriever-e5-base`."""
    readme = """---
license: mit
base_model: intfloat/multilingual-e5-base
library_name: sentence-transformers
pipeline_tag: sentence-similarity
tags:
- ror
- funders
- funding
- entity-linking
- retrieval
---

# funder-set-point-retriever-e5-base

This model is the Stage 1 dense retriever for funder-to-ROR set point matching. It maps a serialized funder query and each ROR v2.16 organization card into unit-normalized 768-dimensional vectors. Fast dot-product search surfaces candidate ROR records for the Stage 2 set model [funder-set-point-set-model-mmbert-base](https://huggingface.co/adambuttrick/funder-set-point-set-model-mmbert-base).

## Terms

| Term | Meaning |
|---|---|
| Query | A serialized funder assertion with `[TARGET]`, `[SIBLINGS]`, `[WORK]`, and `[STATEMENT]` sections |
| ROR card | A front-loaded text summary of one ROR v2.16 organization record |
| Candidate pool | Up to 48 candidate ROR IDs formed by merging top 32 dense hits with lexical matches |
| Empty set | An abstention output when the query names no valid ROR funder |

## What the model does

The retriever encodes a funder query with the `"query: "` prefix and up to 384 tokens. It encodes each ROR v2.16 card with the `"passage: "` prefix and up to 128 tokens. Mean pooling and L2 normalization produce cosine-comparable vectors over all 150,849 active and inactive ROR v2.16 records.

Each card uses the layout `[id] name | acr: ... | alt: ... | loc: ... | type: ... | parent/predecessor/successor`. It omits `child`, `related`, and `fundref` fields, and strips 61 conflated Chinese provincial FundRef IDs so acronyms and multilingual aliases fit inside the 128-token retriever window and 96-token cross-encoder window.

During inference, the pipeline takes the top 32 dense candidates and merges them with a mode-isolated lexical candidate generator up to a cap of 48 candidates per query.

## How to use

### With SentenceTransformer

```python
import gzip
import json
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("adambuttrick/funder-set-point-retriever-e5-base")

cards_path = hf_hub_download("adambuttrick/funder-set-point-retriever-e5-base", "ror_v2_16/ror_cards.jsonl.gz")
with gzip.open(cards_path, "rt", encoding="utf-8") as f:
    cards = [json.loads(line) for line in f if line.strip()]

model.max_seq_length = 128
record_vecs = model.encode(
    [row["text"] for row in cards],
    prompt_name="passage",
    batch_size=256,
    convert_to_tensor=True,
    normalize_embeddings=True,
)

model.max_seq_length = 384
query = "[TARGET] name: National Natural Science Foundation of China ; award: 62176001 [WORK] cc: CN"
q_vec = model.encode([query], prompt_name="query", convert_to_tensor=True, normalize_embeddings=True)
top = (q_vec @ record_vecs.T).topk(32)
candidates = [(cards[int(i)]["ror_id"], float(s)) for i, s in zip(top.indices[0], top.values[0])]
```

### Direct search with precomputed ROR vectors

`ror_v2_16/ror_vectors.pt` stores precomputed fp16 vectors for all 150,849 ROR v2.16 records so inference encodes only incoming queries.

```python
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("adambuttrick/funder-set-point-retriever-e5-base")
model.max_seq_length = 384

vec_path = hf_hub_download("adambuttrick/funder-set-point-retriever-e5-base", "ror_v2_16/ror_vectors.pt")
payload = torch.load(vec_path, map_location="cpu")
ror_ids = payload["ror_ids"]
record_vecs = payload["vectors"].float()

query = "[TARGET] name: European Research Council ; award: 101001234 [WORK] cc: DE"
q_vec = model.encode([query], prompt_name="query", convert_to_tensor=True, normalize_embeddings=True).cpu().float()
top = (q_vec @ record_vecs.T).topk(32)
candidates = [(ror_ids[int(i)], float(s)) for i, s in zip(top.indices[0], top.values[0])]
```

## Training details

Training runs on 515,423 total rows blended at 55% weight share on 180,044 base rows and 45% weight share on 335,379 extra rows. The extra pool combines 150,000 synthetic messy funder strings, 117,490 non-Latin retriever rows, 24,945 calibrated [StartLux-Decision-v1.1-27B-Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) teacher rows, 14,080 synthetic minimal-pair positives, and 13,426 mined real funder positives. Training has zero overlap with held-out splits, `wild_400`, or the 2,886 sealed unseen RORs and their 1-hop lineage neighbors.

| Setting | Value |
|---|---|
| Base model | [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) |
| Loss | Multi-positive InfoNCE, temperature 0.02, 3 hard negatives per query |
| Batch size | 128 queries |
| Schedule | 3 epochs, 1,800 steps per epoch, 5,400 total steps, learning rate `2e-5` |
| Max lengths | 384 query tokens, 128 card tokens |
| Seed | 1363 |

## Evaluation

Micro link recall in percent comes from `evaluation/stage1_retrieval_eval.json`. Dense@32 uses only the retriever. Merged@48 merges Dense@32 with mode-isolated lexical candidates up to 48 candidates per query. For `wild_400`, the Stage 1 scorecard measures Merged@48 pool recall across all 365 gold links on 331 positive works.

| Split | Queries | Dense@32 | Merged@48 |
|---|---:|---:|---:|
| `val` | 15,798 | 99.65 | 99.82 |
| `val` non-Latin script | 294 | 100.00 | 100.00 |
| `test` | 15,853 | 99.77 | 99.89 |
| `test` non-Latin script | 332 | 99.66 | 100.00 |
| `unseen_organizations` overall | 30,180 | 99.45 | 99.80 |
| `unseen_organizations` 2,886 sealed unseen RORs | 25,528 | 99.50 | 99.83 |
| `unseen_organizations` non-Latin script | 491 | 97.99 | 97.99 |
| `benchmark_v2_16_aligned` unweighted | 3,505 | 99.66 | 100.00 |
| `benchmark_v2_16_aligned` occurrence-weighted | 3,505 | 100.00 | 100.00 |
| `wild_400` post-cutoff Crossref and DataCite | 400 | n/a | 100.00 |

## Files

| Path | Content |
|---|---|
| Model and tokenizer weights | `config.json`, `model.safetensors`, `retriever_config.json`, `sentencepiece.bpe.model`, tokenizer JSON files |
| SentenceTransformer config | `modules.json`, `1_Pooling/config.json`, `config_sentence_transformers.json`, `sentence_bert_config.json` |
| `ror_v2_16/ror_vectors.pt` | Precomputed fp16 vectors for all 150,849 ROR v2.16 records |
| `ror_v2_16/ror_cards.jsonl.gz` | Compact ROR v2.16 cards with 61 conflated FundRef IDs stripped |
| `logs/` | `train_log.txt` and `train_summary.json` |
| `evaluation/` | `stage1_retrieval_eval.json` |

## License and credits

Model weights derive from [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) under the MIT license. ROR v2.16 metadata is CC0. Teacher judgments come from [StartLux-Decision-v1.1-27B-Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) by StartLux Labs.
"""
    validate_readme_prose(readme, "retriever README.md")
    return readme


def build_set_model_readme() -> str:
    """Render and validate the model card README for `adambuttrick/funder-set-point-set-model-mmbert-base`."""
    readme = """---
license: mit
base_model: jhu-clsp/mmBERT-base
library_name: transformers
tags:
- ror
- funders
- funding
- entity-linking
- cross-encoder
---

# funder-set-point-set-model-mmbert-base

This model is the Stage 2 packed set cross-encoder for funder-to-ROR set point matching. It reads a serialized funder query together with its candidate ROR v2.16 cards in one sequence and outputs a calibrated probability for each candidate.

## Terms

| Term | Meaning |
|---|---|
| Query | A serialized funder assertion with `[TARGET]`, `[SIBLINGS]`, `[WORK]`, and `[STATEMENT]` sections |
| ROR card | A front-loaded text summary of one ROR v2.16 organization record |
| Candidate pool | Up to 48 candidate ROR IDs passed from Stage 1 retrieval |
| Platt scaling | Logistic calibration fit on out-of-fold logits |
| Abstention | An empty predicted ROR set when no candidate reaches `p >= 0.5` |

## Architecture and training

The model processes Modes 1 to 5 in one unified format with `[TARGET]`, `[SIBLINGS]`, `[WORK]`, and `[STATEMENT]` sections:

- Mode 1 `funder_string`: focal funder name only.
- Mode 2 `funder_and_award`: focal name plus funding scheme, award IDs, and award title.
- Mode 3 `assertion_set`: Mode 2 plus sibling funder assertions on the same work.
- Mode 4 `work_metadata`: Mode 3 plus work countries, `affil_ror`, author affiliations, `lang`, `type`, `venue`, and work title via `format_query`.
- Mode 5 `statement_and_assertions`: Mode 4 plus the raw funding acknowledgment statement.

Each batch packs `[CLS] query [SEP] card_1 [SEP] card_2 [SEP] ...` up to 4,992 tokens total, with up to 384 tokens for the query and up to 96 tokens per front-loaded ROR v2.16 card. An fp32 linear head scores the mean hidden state of each candidate's tokens. `set_model_config.json` stores mode-conditioned Platt scaling under `calibration_by_mode`. Under `calibration_by_mode`, `mode1` uses `a = 0.707231` and `b = -0.05199` for bare `funder_string` queries, `contextual` uses `a = 0.65002` and `b = -0.191547` for Modes 2 to 5, and global `calibration` stores `a = 0.664967` and `b = -0.143727` at threshold `0.5`. `SetMatcher.probabilities` selects the mode calibration automatically per query. Candidates with `p >= 0.5` form the predicted ROR set, and an empty set indicates abstention.

Training runs in two stages on `jhu-clsp/mmBERT-base`:

1. Stage 2A pretrains for 1 epoch on 335,020 rows combining 150,000 synthetic messy funder strings, 113,246 synthetic non-Latin queries, 34,908 Rule-2-and-Rule-4-filtered [StartLux-Decision-v1.1-27B-Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) teacher rows, 23,440 synthetic minimal pairs, and 13,426 mined real positives, with 75% card-ID dropout and mention masking.
2. Stage 2B runs 5-fold cross-validation across work clusters on 274,085 mode-exploded rows from 91,258 focal assertions, quarantines 294 noisy supplement assertions via Layer-3 out-of-fold disagreement audit to leave 90,964 cleaned assertions, and fits sample-weighted mode-conditioned Platt calibration on 249,525 non-synthetic out-of-fold rows. The final model trains with every-epoch Mode 1 supervision, mode-aware positive class weights of 1.0 on Mode 1 and 2.0 on Modes 2 to 5, 75% card-ID dropout, mention masking, and 12% synthetic twin-card collision packs so bare homonyms abstain natively in neural weights without any lookup table.

## How to use

`set_model.py` runs standalone with `torch`, `transformers`, `safetensors`, and `huggingface_hub`. When `record_texts` is omitted, `SetMatcher.from_pretrained` automatically downloads and loads `ror_v2_16/ror_cards.jsonl.gz`.

```python
import importlib.util
from huggingface_hub import hf_hub_download

path = hf_hub_download("adambuttrick/funder-set-point-set-model-mmbert-base", "set_model.py")
spec = importlib.util.spec_from_file_location("set_model", path)
set_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(set_model)

matcher = set_model.SetMatcher.from_pretrained("adambuttrick/funder-set-point-set-model-mmbert-base")

# Mode 1: funder name only
q1 = set_model.format_query("National Science Foundation")

# Mode 4: funder name with award, siblings, and work context
q4 = set_model.format_query(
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
print(preds)
```

## Evaluation

All metrics come from `evaluation/wild_400_scorecard.json` and `evaluation/final_evaluation_scorecard.json` using the frozen Stage 1 retriever pool and `p >= 0.5`. Values are percentages.

### Post-cutoff wild_400 benchmark

Metrics come from `evaluation/wild_400_scorecard.json` on 400 unseen post-cutoff Crossref and DataCite works with zero DOI overlap against training or held-out splits.

| Slice | Queries | Exact match | Precision | Recall | F1 | NIL FPR |
|---|---:|---:|---:|---:|---:|---:|
| `overall_400` | 400 | 96.75 | 98.61 | 97.26 | 97.93 | 2.90 |
| `natural_random_250` | 250 | 98.80 | 99.15 | 99.57 | 99.36 | 4.55 |
| `unseen_surface_150` | 150 | 93.33 | 97.62 | 93.18 | 95.35 | 2.13 |
| `crossref_200` | 200 | 96.50 | 98.09 | 96.86 | 97.47 | 1.92 |
| `datacite_200` | 200 | 97.00 | 99.01 | 97.57 | 98.29 | 5.88 |
| `positive_multi` | 26 | 76.92 | 100.00 | 90.00 | 94.74 | n/a |
| Mode 1 `funder_string` | 400 | 97.25 | 98.83 | 97.97 | 98.40 | 3.49 |

### Main splits

| Split | Queries | Exact match | Precision | Recall | F1 | NIL FPR |
|---|---:|---:|---:|---:|---:|---:|
| `val` | 4,209 | 96.67 | 97.10 | 98.59 | 97.84 | 5.63 |
| `test` | 4,222 | 96.76 | 97.39 | 98.63 | 98.01 | 6.42 |
| `unseen_organizations` overall | 7,934 | 95.41 | 96.36 | 97.03 | 96.69 | 7.04 |
| `unseen_organizations` strict 2,886 unseen RORs | 6,812 | 95.82 | 97.46 | 97.03 | 97.24 | n/a |
| `benchmark_v2_16_aligned` occurrence-weighted | 3,505 | 97.96 | 98.70 | 97.84 | 98.27 | 0.87 |
| `benchmark_v2_16_aligned` unweighted | 3,505 | 90.19 | 87.46 | 94.44 | 90.81 | 10.33 |

### Modes 1 to 5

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

### Stress slices

| Slice | Queries | Exact match | Precision | Recall | F1 | NIL FPR |
|---|---:|---:|---:|---:|---:|---:|
| Multi-ROR `val` + `test` | 332 | 92.47 | 99.61 | 96.51 | 98.04 | n/a |
| Multi-ROR `unseen_organizations` | 61 | 70.49 | 95.35 | 86.62 | 90.77 | n/a |
| Non-Latin script `val` | 119 | 94.96 | 96.95 | 98.45 | 97.69 | 0.00 |
| Non-Latin script `test` | 133 | 94.74 | 96.61 | 96.61 | 96.61 | 10.00 |
| Non-Latin script `unseen_organizations` richest mode | 272 | 94.49 | 95.63 | 96.10 | 95.86 | 6.67 |
| Non-Latin script `unseen_organizations` all modes | 491 | 92.87 | 93.45 | 94.25 | 93.85 | 7.50 |
| Zhejiang NSF `04aqat463` val + test + unseen | 6 | 100.00 | 100.00 | 100.00 | 100.00 | n/a |
| Zhejiang NSF `04aqat463` benchmark | 2 | 100.00 | 100.00 | 100.00 | 100.00 | n/a |
| 30 mainland provincial and municipal NILs val + test + unseen | 114 | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 |
| 30 mainland provincial and municipal NILs benchmark unweighted | 75 | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 |
| Zero-implied-inference `val` | 39 | 100.00 | 100.00 | 100.00 | 100.00 | n/a |
| Zero-implied-inference `test` | 43 | 97.67 | 100.00 | 97.67 | 98.82 | n/a |
| Zero-implied-inference `val` + `test` | 82 | 98.78 | 100.00 | 98.78 | 99.39 | n/a |
| Bare funding scheme NIL `val` + `test` | 373 | 95.71 | 0.00 | 100.00 | 0.00 | 4.29 |
| Bare funding scheme NIL benchmark occurrence-weighted | 935 | 99.59 | 0.00 | 100.00 | 0.00 | 0.41 |

Across all 114 val + test + unseen and 75 benchmark Chinese provincial and municipal NIL queries, NSFC `01h0zpd94` conflation weight is 0.

## Files

| Path | Content |
|---|---|
| `config.json`, `model.safetensors`, tokenizer files | ModernBERT encoder weights and tokenizer |
| `head.safetensors` | fp32 linear scoring head |
| `set_model_config.json` | Token limits, mode-conditioned Platt calibration parameters, and threshold |
| `set_model.py` | Standalone inference loader and `format_query` helper |
| `ror_v2_16/ror_cards.jsonl.gz` | Compact ROR v2.16 cards with 61 conflated FundRef IDs stripped |
| `logs/` | `train_stage2a_log.txt`, `stage2a_summary.json`, and `train_final_log.txt` |
| `evaluation/` | `platt_params.json`, `final_evaluation_scorecard.json`, and `wild_400_scorecard.json` |

## License and credits

Model weights derive from [jhu-clsp/mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base) under the MIT license. ROR v2.16 metadata is CC0. Teacher judgments come from [StartLux-Decision-v1.1-27B-Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) by StartLux Labs.
"""
    validate_readme_prose(readme, "set_model README.md")
    return readme


def stage_retriever(root_dir: str, src_dir: str, repo_dir: str, ror_cards_path: str) -> str:
    """Stage the complete `adambuttrick/funder-set-point-retriever-e5-base` repository."""
    os.makedirs(repo_dir, exist_ok=True)

    model_files = (
        "config.json",
        "model.safetensors",
        "retriever_config.json",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    for fname in model_files:
        src = _resolve_first(
            [os.path.join(src_dir, "model", fname), os.path.join(src_dir, fname)],
            f"retriever model file {fname}",
        )
        _copy_file(src, os.path.join(repo_dir, fname))

    _write_json(
        os.path.join(repo_dir, "modules.json"),
        [
            {
                "idx": 0,
                "name": "0",
                "path": "",
                "type": "sentence_transformers.models.Transformer",
            },
            {
                "idx": 1,
                "name": "1",
                "path": "1_Pooling",
                "type": "sentence_transformers.models.Pooling",
            },
            {
                "idx": 2,
                "name": "2",
                "path": "2_Normalize",
                "type": "sentence_transformers.models.Normalize",
            },
        ],
    )
    _write_json(
        os.path.join(repo_dir, "1_Pooling", "config.json"),
        {
            "word_embedding_dimension": 768,
            "pooling_mode_cls_token": False,
            "pooling_mode_mean_tokens": True,
            "pooling_mode_max_tokens": False,
            "pooling_mode_mean_sqrt_len_tokens": False,
            "pooling_mode_weightedmean_tokens": False,
            "pooling_mode_lasttoken": False,
            "include_prompt": True,
        },
    )
    _write_json(
        os.path.join(repo_dir, "config_sentence_transformers.json"),
        {
            "model_type": "SentenceTransformer",
            "prompts": {
                "query": "query: ",
                "document": "",
                "passage": "passage: ",
            },
            "default_prompt_name": None,
            "similarity_fn_name": "cosine",
        },
    )
    _write_json(
        os.path.join(repo_dir, "sentence_bert_config.json"),
        {
            "max_seq_length": 384,
            "do_lower_case": False,
        },
    )

    vectors_src = _resolve_first(
        [
            os.path.join(src_dir, "ror_vectors.pt"),
            os.path.join(src_dir, "ror_v2_16", "ror_vectors.pt"),
        ],
        "ror_vectors.pt",
    )
    _copy_file(vectors_src, os.path.join(repo_dir, "ror_v2_16", "ror_vectors.pt"))
    _copy_file(ror_cards_path, os.path.join(repo_dir, "ror_v2_16", "ror_cards.jsonl.gz"))

    for log_name in ("train_log.txt", "train_summary.json"):
        log_src = _resolve_first(
            [os.path.join(src_dir, log_name), os.path.join(src_dir, "logs", log_name)],
            f"retriever log {log_name}",
        )
        _copy_file(log_src, os.path.join(repo_dir, "logs", log_name))

    eval_src = _resolve_first(
        [
            os.path.join(src_dir, "stage1_retrieval_eval.json"),
            os.path.join(src_dir, "evaluation", "stage1_retrieval_eval.json"),
            os.path.join(root_dir, "data", "splits", "stage1_retrieval_eval.json"),
        ],
        "stage1_retrieval_eval.json",
    )
    _copy_file(eval_src, os.path.join(repo_dir, "evaluation", "stage1_retrieval_eval.json"))

    _write_text(os.path.join(repo_dir, "README.md"), build_retriever_readme())
    return repo_dir


def stage_set_model(root_dir: str, src_dir: str, repo_dir: str, ror_cards_path: str) -> str:
    """Stage the complete `adambuttrick/funder-set-point-set-model-mmbert-base` repository."""
    os.makedirs(repo_dir, exist_ok=True)

    model_files = (
        "config.json",
        "model.safetensors",
        "head.safetensors",
        "set_model_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    for fname in model_files:
        src = _resolve_first(
            [
                os.path.join(src_dir, "final_model", fname),
                os.path.join(src_dir, "stage2_final", "final_model", fname),
                os.path.join(src_dir, fname),
            ],
            f"set_model file {fname}",
        )
        _copy_file(src, os.path.join(repo_dir, fname))

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    hub_loader_src = _resolve_first(
        [
            os.path.join(root_dir, "src", "funder_set_point", "hub_set_model.py"),
            os.path.join(repo_root, "src", "funder_set_point", "hub_set_model.py"),
            os.path.join(os.getcwd(), "src", "funder_set_point", "hub_set_model.py"),
        ],
        "hub_set_model.py",
    )
    _copy_file(hub_loader_src, os.path.join(repo_dir, "set_model.py"))
    _copy_file(ror_cards_path, os.path.join(repo_dir, "ror_v2_16", "ror_cards.jsonl.gz"))

    log_files = ("train_stage2a_log.txt", "stage2a_summary.json", "train_final_log.txt")
    for log_name in log_files:
        log_src = _resolve_first(
            [
                os.path.join(src_dir, "logs", log_name),
                os.path.join(src_dir, "stage2a", log_name),
                os.path.join(src_dir, "stage2_final", log_name),
                os.path.join(src_dir, log_name),
            ],
            f"set_model log {log_name}",
        )
        _copy_file(log_src, os.path.join(repo_dir, "logs", log_name))

    platt_src = _resolve_first(
        [
            os.path.join(src_dir, "evaluation", "platt_params.json"),
            os.path.join(src_dir, "stage2_audit", "platt_params.json"),
            os.path.join(src_dir, "platt_params.json"),
            os.path.join(root_dir, "data", "splits", "platt_params.json"),
        ],
        "platt_params.json",
    )
    _copy_file(platt_src, os.path.join(repo_dir, "evaluation", "platt_params.json"))

    eval_src = _resolve_first(
        [
            os.path.join(src_dir, "evaluation", "final_evaluation_scorecard.json"),
            os.path.join(src_dir, "eval", "final_evaluation_scorecard.json"),
            os.path.join(src_dir, "final_evaluation_scorecard.json"),
            os.path.join(root_dir, "data", "splits", "final_evaluation_scorecard.json"),
        ],
        "final_evaluation_scorecard.json",
    )
    _copy_file(eval_src, os.path.join(repo_dir, "evaluation", "final_evaluation_scorecard.json"))

    wild_src = _resolve_first(
        [
            os.path.join(src_dir, "evaluation", "wild_400_scorecard.json"),
            os.path.join(src_dir, "wild_400_scorecard.json"),
            os.path.join(root_dir, "data", "benchmarks", "wild_400_scorecard.json"),
            os.path.join(root_dir, "data", "wild_eval", "wild_400_scorecard.json"),
        ],
        "wild_400_scorecard.json",
    )
    with open(wild_src, encoding="utf-8") as f:
        raw_wild = json.load(f)
    _write_json(
        os.path.join(repo_dir, "evaluation", "wild_400_scorecard.json"),
        build_public_wild_400_scorecard(raw_wild),
    )

    _write_text(os.path.join(repo_dir, "README.md"), build_set_model_readme())
    return repo_dir


def upload_repo(
    repo_dir: str,
    repo_id: str,
    commit_message: str,
    private: bool = False,
    delete_patterns: list[str] | None = None,
) -> None:
    """Create the model repo if needed and upload `repo_dir` to Hugging Face Hub."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=repo_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
        ignore_patterns=["__pycache__/**", "*.pyc", ".DS_Store"],
        delete_patterns=delete_patterns,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", choices=["retriever", "set_model", "both"], default="both")
    mode_group = ap.add_mutually_exclusive_group()
    mode_group.add_argument("--stage-only", action="store_true", help="Stage repos locally without uploading (default)")
    mode_group.add_argument("--upload", action="store_true", help="Stage repos and upload to Hugging Face Hub")
    ap.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    ap.add_argument("--root-dir", "--data-dir", dest="root_dir", default=DEFAULT_ROOT_DIR)
    ap.add_argument("--retriever-repo", default=RETRIEVER_REPO_ID)
    ap.add_argument("--set-model-repo", default=SET_MODEL_REPO_ID)
    ap.add_argument("--commit-message", default="Publish funder set point matching model")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--overwrite-cards", action="store_true")
    args = ap.parse_args(argv)

    cards_path = generate_ror_cards(
        args.root_dir,
        os.path.join(args.work_dir, "ror_cards.jsonl.gz"),
        overwrite=args.overwrite_cards,
    )
    print(f"ROR cards ready: {cards_path}", flush=True)

    if args.target in ("retriever", "both"):
        repo_ret = stage_retriever(
            args.root_dir,
            os.path.join(args.work_dir, "src_retriever"),
            os.path.join(args.work_dir, "repo_retriever"),
            cards_path,
        )
        print(f"Staged retriever repo: {repo_ret}", flush=True)
        if args.upload:
            upload_repo(repo_ret, args.retriever_repo, args.commit_message, private=args.private)
            print(f"Uploaded retriever repo: {args.retriever_repo}", flush=True)

    if args.target in ("set_model", "both"):
        repo_set = stage_set_model(
            args.root_dir,
            os.path.join(args.work_dir, "src_set_model"),
            os.path.join(args.work_dir, "repo_set_model"),
            cards_path,
        )
        print(f"Staged set-model repo: {repo_set}", flush=True)
        if args.upload:
            upload_repo(
                repo_set,
                args.set_model_repo,
                args.commit_message,
                private=args.private,
            )
            print(f"Uploaded set-model repo: {args.set_model_repo}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
