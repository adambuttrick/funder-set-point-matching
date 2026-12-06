# Training phase 2: synthetic and mined supervision

Real metadata from Crossref and DataCite under-represents non-Latin scripts, malformed strings, parent-child ambiguity, and zero-organization boilerplate. Phase 2 constructs four auxiliary supervision pools stored in `data/synthetic/` and `data/extra_works/` in the dataset.

## Summary of auxiliary pools

| Pool | Dataset file | Rows or works | Purpose |
|---|---|---:|---|
| 1. Non-Latin funder strings | `data/synthetic/non_latin.jsonl.gz` and `funder_non_latin.jsonl.gz` | 113,246 + 7,943 | Teach cross-script retrieval and matching across 51 non-Latin countries |
| 2. Messy surface variants | `data/synthetic/messy_surface.jsonl.gz` | 150,000 | Cover 93,068 distinct RORs under typos, split tokens, scheme bleed, and award titles across Modes 1 to 5 |
| 3. Counterfactual minimal pairs | `data/synthetic/minimal_pairs.jsonl.gz` and `data/extra_works/minimal_pair_works.jsonl.gz` | 23,440 | Contrast subunits vs independent hospitals or societies, bare grants vs named orgs, and geographical twins |
| 4. Annotated real multi-ROR and hard-NIL works | `data/extra_works/real_mined_works.jsonl.gz` and `data/synthetic/real_mined_positives.jsonl.gz` | 17,172 works / 18,034 assertions | Add real multi-ROR compound assertions, ungrounded label repairs, and hard NILs from unmatched repositories |

## Pool 1: non-Latin funder strings

Non-Latin supervision combines two sources:

- `non_latin.jsonl.gz` supplies 113,246 clean synthetic non-Latin affiliation and organization queries mapped to ROR v2.16 records.
- `funder_non_latin.jsonl.gz` adds 7,943 funder-idiomatic strings generated across 51 non-Latin countries plus India: 7,200 positive queries covering 2,144 distinct RORs and 800 hard-NIL queries. Positive forms span full funder names, grant-and-award pairs, parent-child bilingual mentions, and short local names. Hard-NIL items cover 30 missing mainland Chinese provincial NSFs, 5 municipal NSFs, bare funding schemes, and boilerplate declarations.

## Pool 2: messy surface variants

`messy_surface.jsonl.gz` contains 150,000 rule-based queries built across Modes 1 to 5 from ROR v2.16 records: 120,000 positive queries across 93,068 distinct RORs and 30,000 hard-NIL queries. It comprises four deterministic families:

| Family | Count | Coverage |
|---|---:|---|
| A1. Multi-mode coverage | 50,000 | Clean Mode 1 to Mode 5 views across stratified tail and newly minted RORs |
| A2. Compound and hierarchical surfaces | 35,000 | Award titles, slash-DOI wrappers, intermediary agencies, and parent-child pairs |
| A3. Surface corruption | 35,000 | Mid-word split siblings, right-clipped strings, footnote asterisks, glued awards, HTML entities, missing spaces, stripped diacritics, zero-width spaces, and lowercase initialisms |
| A4. Hard NILs | 30,000 | Bare scheme bleed, ROR-absent subunits, and geographical twin NILs |

## Pool 3: counterfactual minimal pairs

`minimal_pairs.jsonl.gz` and `minimal_pair_works.jsonl.gz` contain 23,440 LLM-authored counterfactual queries paired by minimal surface changes across 5,679 distinct RORs: 14,080 positive queries and 9,360 hard-NIL queries.

| Batch group | Count | Contrast |
|---|---:|---|
| B1. Subunit vs independent entity | 8,000 | Positive departments, laboratories, and internal grants vs NIL independent hospitals, clinics, societies, and alumni associations |
| B2. Bare grant vs named funder | 6,000 | Positive named organization plus grant vs NIL bare grant scheme or fellowship across 18 languages |
| B3. Geographical twins and nicknames | 9,440 | Positive colloquial nicknames and unregistered translations vs NIL bare cross-country homonyms |

Each batch carries explicit `hard_neg_rors` so Stage 1 mining and Stage 2 training place the closest confusing ROR in the same candidate set.

## Pool 4: annotated real multi-ROR and hard-NIL works

`real_mined_works.jsonl.gz` contains 17,172 real works and 18,034 audited focal assertions from Crossref, DataCite, GROBID PDF funding statements, arXiv, EuropePMC, PubMed, HAL, and IRDB:

- 13,426 positive assertions, including 3,202 multi-ROR compound or parent-child assertions across 4,972 distinct RORs, plus `real_mined_positives.jsonl.gz` for Stage 1 retrieval.
- 4,608 hard-NIL assertions comprising 2,269 bare schemes or awards, 1,805 organizations absent from ROR, 417 non-funder boilerplate declarations, and 117 unresolvable bare homonyms.
- 716 in-place repairs of noisy supplement assertions, recorded in `cleaned_train_focal_manifest.json` alongside prior oracle exclusions totaling 1,239 quarantined keys.

## Zero-leakage filtering

Every generator and the Phase 2 assembly pipeline enforce four automated zero-leakage checks before emitting any file:

1. **Sealed unseen ROR fence**: Excludes all 3,890 sealed unseen RORs and their 1-hop ROR relation neighbors, 4,388 IDs total, from positive targets, sibling assertions, `[WORK] affil_ror`, and counterfactual cards.
2. **Work-key fence**: Verifies zero overlap on `doi`, `arxiv_id`, `pmid`, `pmcid`, `openalex_id`, and `funding_statement` keys against `val`, `test`, `unseen_organizations`, and `wild_400`.
3. **Evaluation surface fence**: Excludes any bare Mode 1 surface string colliding with normalized funder names in `val`, `test`, `unseen_organizations`, `benchmark_v2_16_aligned`, or `wild_400`.
4. **Bare homonym and provincial NSF rules**: Excludes bare Mode 1 positives colliding with the 2,221 ambiguous homonym norms, allows only Zhejiang Provincial Natural Science Foundation `https://ror.org/04aqat463` as a positive Chinese provincial NSF, and maps the other 30 mainland provincial and municipal NSFs to NIL.
