# Training phase 4: the set model

The Stage 2 set model selects the ROR v2.16 records named by a serialized funder query. It packs the query and all Stage 1 candidate cards into one sequence, scores every candidate simultaneously, and maps each raw logit through mode-conditioned Platt scaling. Candidates with calibrated `p >= 0.5` form the predicted answer set.

The released set model is [funder-set-point-set-model-mmbert-base](https://huggingface.co/adambuttrick/funder-set-point-set-model-mmbert-base).

## The model

| Property | Value |
|---|---|
| Base model | [jhu-clsp/mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base), revision `c5955035435e2bf121cde7f3c8863ef52ff35d82` |
| Input packing | `[CLS] query [SEP] card 1 [SEP] card 2 [SEP] ...` up to 4,992 tokens total |
| Token limits | 384 tokens for the query, 96 tokens per compact ROR card |
| Scoring head | fp32 linear projection over mean hidden states of each candidate's tokens |
| Calibration | Mode-conditioned Platt scaling with `mode1` and `contextual` parameters, plus global fallback |
| Threshold | `p >= 0.5` |

When a query and its candidate cards exceed 4,992 tokens, the packer trims the per-card budget evenly so all candidates remain in the sequence.

## Training pipeline

Training runs in two stages: Stage 2A warmup pretraining on continuous teacher and synthetic data, followed by Stage 2B 5-fold cross-validation, out-of-fold noise auditing, Platt calibration, and final training on all cleaned training assertions.

### Stage 2A pretraining

`pretrain_stage2a` trains for 1 epoch on 335,020 rows from `data/stage2a_pretrain/train.jsonl.gz`:

- 150,000 synthetic messy funder strings across Modes 1 to 5.
- 113,246 synthetic non-Latin queries.
- 34,908 calibrated [StartLux-Decision-v1.1-27B-Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) teacher rows after Rule 2 and Rule 4 hazard filtering.
- 23,440 counterfactual minimal pairs.
- 13,426 mined real funder positives.

Stage 2A enables 75% card-ID dropout and mention masking. In 75% of training sequences, the packer strips `[short_ror_id]` and `fundref:` prefixes from candidate cards unless the query explicitly contains that ROR ID. Mention masking removes any unlabeled candidate from the loss if it has zero positives in training and is explicitly mentioned by unique name or uppercase acronym inside `[TARGET]`.

### Stage 2B cross-validation and regularizations

`train_fold` trains 5 work-cluster-isolated folds across 91,258 focal assertions, producing 274,085 mode-exploded out-of-fold evaluation rows across all supported modes. Work clusters never cross fold boundaries.

Stage 2B applies five key training mechanics:

1. **Every-epoch Mode 1 supervision**: Every epoch includes `funder_string` alongside the richest supported mode and a rotating intermediate mode when available.
2. **Mode-aware positive class weights**: Applies binary cross-entropy `pos_weight` of `1.0` on bare Mode 1 queries and `2.0` on contextual Modes 2 to 5, encouraging contextual recall without inflating false positives on ambiguous bare funder names.
3. **Blend weights**: Normalizes sample weights across assertions so gold annotations from `master_annotated` and `real_mined` carry 65% of training weight, `matched_supplement` carries 23%, and `synthetic_minimal_pair` carries 12%.
4. **Mention masking and 75% card-ID dropout**: Prevents the model from treating un-annotated or held-out ROR records as negatives when mentioned in `[TARGET]` and prevents memorization of short ROR ID prefixes.
5. **Training augmentations**: Deterministic per-epoch augmentations harden the model against noisy real metadata:
   - 15% of NIL rows in Modes 4 and 5 receive injected distractor `affil_ror` and `affil` bleed in `[WORK]` so author affiliations do not trigger false funder links.
   - 15% of rows with `[SIBLINGS]` `id:` tags have sibling IDs stripped or replaced with a distractor ID.
   - 5% of single-ROR rows in Modes 3 to 5 split `[TARGET] name:` mid-word into `[SIBLINGS]` to mirror segmented deposit errors.
   - 12% of location-free single-ROR Mode 1 rows receive a synthetic twin card carrying the same organization name in a different country and are labeled NIL, teaching bare homonyms to abstain natively in neural weights without any lookup table.

### Layer-3 out-of-fold disagreement audit

`audit_and_calibrate` scores all 274,085 out-of-fold rows and inspects `matched_supplement` predictions in the richest supported mode:

- Quarantines supplement assertions whose assigned gold ROR receives out-of-fold `p < 0.05`.
- Quarantines positive supplement assertions where an unlabeled grounded co-funder or 2-hop parent or child ROR receives out-of-fold `p > 0.70` via `--underlabel-prob-threshold 0.70`.

The audit quarantines 294 noisy supplement assertions, leaving 90,964 cleaned focal assertions and renormalizing the 65 / 23 / 12 blend weights. Gold human annotations in `master_annotated` and `real_mined` are logged diagnostically and never quarantined.

### Mode-conditioned Platt scaling

Using sample-weighted L-BFGS on 249,525 non-synthetic cleaned out-of-fold rows, `audit_and_calibrate` fits two mode-conditioned logistic Platt curves over `a * logit + b` plus a global fallback:

| Regime | `a` | `b` |
|---|---:|---:|
| `mode1` | 0.707231 | -0.05199 |
| `contextual` | 0.650020 | -0.191547 |
| Global fallback | 0.664967 | -0.143727 |

On the 249,525 sample-weighted out-of-fold rows, mode-conditioned calibration reaches 95.87% exact match, 97.85% micro precision, 97.18% micro recall, 97.51% micro F1, 5.12% NIL FPR, and 0.000118 ECE-10, lowering log loss from 0.004054 raw to 0.003376 calibrated.

## Procedure

1. Run Stage 2A pretraining:

   ```bash
   uv run python -m funder_set_point.stage2_set_model pretrain_stage2a \
       --root-dir dataset \
       --pretrain-rows dataset/data/stage2a_pretrain/train.jsonl.gz \
       --out-dir work/stage2a \
       --base-model jhu-clsp/mmBERT-base \
       --base-revision c5955035435e2bf121cde7f3c8863ef52ff35d82 \
       --epochs 1 \
       --batch-size 16 \
       --lr 1.5e-5 \
       --pos-weight 2.0 \
       --card-id-dropout 0.75 \
       --query-max-tokens 384 \
       --card-max-tokens 96 \
       --max-tokens 4992
   ```

2. Run the 5 cross-validation folds in parallel across GPUs:

   ```bash
   for FOLD in 0 1 2 3 4; do
       uv run python -m funder_set_point.stage2_set_model train_fold \
           --fold $FOLD \
           --n-folds 5 \
           --root-dir dataset \
           --candidates-dir work/stage1/candidates \
           --out-dir work/stage2_oof \
           --init-model work/stage2a/stage2a_model \
           --cleaned-manifest dataset/data/splits/cleaned_train_focal_manifest.json \
           --extra-works-jsonl dataset/data/extra_works/real_mined_works.jsonl.gz \
               dataset/data/extra_works/minimal_pair_works.jsonl.gz \
           --epochs 2 \
           --batch-size 16 \
           --lr 1e-5 \
           --pos-weight 2.0 \
           --card-id-dropout 0.75 \
           --mask-mentions \
           --augment \
           --query-max-tokens 384 \
           --card-max-tokens 96 \
           --max-tokens 4992
   done
   ```

3. Run the Layer-3 disagreement audit and fit mode-conditioned Platt calibration:

   ```bash
   uv run python -m funder_set_point.stage2_set_model audit_and_calibrate \
       --root-dir dataset \
       --oof-dir work/stage2_oof \
       --out-dir work/stage2_audit \
       --n-folds 5 \
       --underlabel-prob-threshold 0.70 \
       --cleaned-manifest dataset/data/splits/cleaned_train_focal_manifest.json \
       --extra-works-jsonl dataset/data/extra_works/real_mined_works.jsonl.gz \
           dataset/data/extra_works/minimal_pair_works.jsonl.gz
   ```

4. Train the final model on 100% of cleaned assertions:

   ```bash
   uv run python -m funder_set_point.stage2_set_model train_final \
       --root-dir dataset \
       --candidates-dir work/stage1/candidates \
       --cleaned-manifest work/stage2_audit/cleaned_train_focal_manifest.json \
       --platt-json work/stage2_audit/platt_params.json \
       --out-dir work/stage2_final \
       --init-model work/stage2a/stage2a_model \
       --extra-works-jsonl dataset/data/extra_works/real_mined_works.jsonl.gz \
           dataset/data/extra_works/minimal_pair_works.jsonl.gz \
       --epochs 2 \
       --batch-size 16 \
       --lr 1e-5 \
       --pos-weight 2.0 \
       --card-id-dropout 0.75 \
       --mask-mentions \
       --augment \
       --query-max-tokens 384 \
       --card-max-tokens 96 \
       --max-tokens 4992
   ```

## Settings

| Setting | Stage 2A | Stage 2B folds and final |
|---|---|---|
| Base model | `jhu-clsp/mmBERT-base` | Warm-started from Stage 2A checkpoint |
| Epochs | 1 | 2 |
| Batch size | 16 queries, length-bucketed megabatches | 16 queries, length-bucketed megabatches |
| Optimizer | AdamW, weight decay 0.01 | AdamW, weight decay 0.01 |
| Learning rate | `1.5e-5`, 5% linear warm-up and decay | `1e-5`, 5% linear warm-up and decay |
| Positive loss weight | 1.0 on Mode 1, 2.0 on Modes 2 to 5 | 1.0 on Mode 1, 2.0 on Modes 2 to 5 |
| Card-ID dropout | 0.75 | 0.75 |
| Mention masking | Enabled | Enabled |
| Precision | bf16 autocast encoder, fp32 linear head | bf16 autocast encoder, fp32 linear head |
| Seed | 1363 | 1363 |

## Limitations

- Assertions with very long funding statements or long sibling lists past 384 query tokens lose tail context.
- Queries naming three or more organizations show lower exact match than single-organization queries, especially for unseen RORs where multi-ROR exact match is 70.49%.
- Rare non-Latin acronyms without English aliases or work country metadata remain harder to resolve than named Latin assertions.
- Organizations absent from ROR v2.16 still cause occasional false positives when their name closely resembles an active ROR organization in the same country.
