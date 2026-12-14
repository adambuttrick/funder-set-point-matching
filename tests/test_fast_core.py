"""Unit tests for the fast inference core (`candidates.py` indices, `fast_encoder`, `fast_features`, `fast_scorer`, `fast_router`, `fast_bundle`)."""
from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from sentence_transformers import SentenceTransformer
from sentence_transformers.models import Normalize, Pooling, Transformer as STTransformer
from tokenizers import Tokenizer as HFTokenizer, models, pre_tokenizers, processors
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

from funder_set_point.candidates import (
    BIT_ACTIVE,
    BIT_COMPANY,
    BIT_EDU,
    BIT_FUNDER,
    BIT_GOV,
    BIT_HEALTH,
    BIT_NONPROFIT,
    FunderCandidateGenerator,
)
from funder_set_point.data_loader import (
    ModeIsolatedCandidateGenerator,
    format_compact_ror_card,
    serialize_mode_query,
)
from funder_set_point.fast_bundle import (
    FAST_BUNDLE_SCHEMA,
    FAST_CACHE_SCHEMA,
    FunderFastEngine,
    FunderInteractionIndex,
    content_sha256,
    ensure_fast_cache,
    file_sha256,
    package_fast_bundle,
    verify_fast_bundle,
)
from funder_set_point.fast_encoder import _quantize_int8, dequantize_int8, encode_interactions
from funder_set_point.fast_features import (
    F_BASE,
    F_EXTRA,
    F_GRAPH,
    F_TOTAL,
    NIH_UMBRELLA_ROR,
    QueryRoutingMeta,
    RelationIndex,
    extract_funder_features_batch,
    interaction_features,
    parse_serialized_query,
    reconstruct_sanitized_record,
)
from funder_set_point.fast_router import (
    FAST_REVIEWER_SCHEMA,
    FAST_ROUTER_SCHEMA,
    FunderBenefitRouter,
    FunderPolicy,
    new_reviewer,
    overlay_reviewer_in_place,
    save_reviewer,
)
from funder_set_point.fast_scorer import (
    FAST_SCORER_SCHEMA,
    AlignedInputs,
    InteractionScorer,
    alignment_columns,
)
from funder_set_point.hub_set_model import SetMatcher, SetModel, resolve_query_calibration
from funder_set_point.serialize import MODES


def _make_mini_registry(tmp_path: Path, *, with_lookups: bool = True) -> tuple[Path, Path, Path, list[dict]]:
    """Create a self-contained mini ROR registry and optional funder lookup tables."""
    root = tmp_path / "mini_root"
    ror_dir = root / "data" / "ror_records"
    lookups_dir = root / "data" / "lookups"
    ror_dir.mkdir(parents=True, exist_ok=True)
    if with_lookups:
        lookups_dir.mkdir(parents=True, exist_ok=True)

    records = [
        {
            "ror_id": "https://ror.org/021nxhr62",
            "status": "active",
            "name": "National Science Foundation",
            "acronyms": ["NSF"],
            "labels": [],
            "aliases": ["US NSF"],
            "places": [{"city": "Alexandria", "region": "Virginia", "country": "United States", "cc": "US"}],
            "types": ["funder", "government"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/04f525k22",
            "status": "active",
            "name": "National Science Foundation",
            "acronyms": ["NSF"],
            "labels": [],
            "aliases": ["NSF Sri Lanka"],
            "places": [{"city": "Colombo", "region": "Western", "country": "Sri Lanka", "cc": "LK"}],
            "types": ["funder", "government"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/033jnv181",
            "status": "active",
            "name": "Department of Health and Human Services",
            "acronyms": ["HHS"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Washington", "region": "District of Columbia", "country": "United States", "cc": "US"}],
            "types": ["funder", "government"],
            "relations": {
                "parent": [],
                "child": [{"id": NIH_UMBRELLA_ROR, "name": "National Institutes of Health"}],
                "related": [],
                "predecessor": [],
                "successor": [],
            },
        },
        {
            "ror_id": NIH_UMBRELLA_ROR,
            "status": "active",
            "name": "National Institutes of Health",
            "acronyms": ["NIH"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Bethesda", "region": "Maryland", "country": "United States", "cc": "US"}],
            "types": ["funder", "government"],
            "relations": {
                "parent": [{"id": "https://ror.org/033jnv181", "name": "Department of Health and Human Services"}],
                "child": [
                    {"id": "https://ror.org/040gcmg81", "name": "National Cancer Institute"},
                    {"id": "https://ror.org/00j4k1h63", "name": "National Institute of Environmental Health Sciences"},
                ],
                "related": [],
                "predecessor": [],
                "successor": [],
            },
        },
        {
            "ror_id": "https://ror.org/040gcmg81",
            "status": "active",
            "name": "National Cancer Institute",
            "acronyms": ["NCI"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Bethesda", "region": "Maryland", "country": "United States", "cc": "US"}],
            "types": ["funder", "healthcare"],
            "relations": {
                "parent": [{"id": NIH_UMBRELLA_ROR, "name": "National Institutes of Health"}],
                "child": [],
                "related": [],
                "predecessor": [],
                "successor": [],
            },
        },
        {
            "ror_id": "https://ror.org/00j4k1h63",
            "status": "active",
            "name": "National Institute of Environmental Health Sciences",
            "acronyms": ["NIEHS"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Durham", "region": "North Carolina", "country": "United States", "cc": "US"}],
            "types": ["funder", "government"],
            "relations": {
                "parent": [{"id": NIH_UMBRELLA_ROR, "name": "National Institutes of Health"}],
                "child": [],
                "related": [],
                "predecessor": [],
                "successor": [],
            },
        },
        {
            "ror_id": "https://ror.org/001aqnf71",
            "status": "active",
            "name": "UK Research and Innovation",
            "acronyms": ["UKRI"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Swindon", "region": "England", "country": "United Kingdom", "cc": "GB"}],
            "types": ["funder", "government"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/03x94j517",
            "status": "active",
            "name": "Medical Research Council",
            "acronyms": ["MRC"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "London", "region": "England", "country": "United Kingdom", "cc": "GB"}],
            "types": ["funder", "nonprofit"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/042nb2s44",
            "status": "active",
            "name": "Massachusetts Institute of Technology",
            "acronyms": ["MIT"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Cambridge", "region": "Massachusetts", "country": "United States", "cc": "US"}],
            "types": ["education"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/099old001",
            "status": "inactive",
            "name": "Legacy Research Board",
            "acronyms": ["LRB"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Berlin", "region": "Berlin", "country": "Germany", "cc": "DE"}],
            "types": ["company"],
            "relations": {
                "parent": [],
                "child": [],
                "related": [],
                "predecessor": [],
                "successor": [{"id": "https://ror.org/099new002", "name": "Modern Research Board"}],
            },
        },
        {
            "ror_id": "https://ror.org/099new002",
            "status": "active",
            "name": "Modern Research Board",
            "acronyms": ["MRB"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Berlin", "region": "Berlin", "country": "Germany", "cc": "DE"}],
            "types": ["funder"],
            "relations": {
                "parent": [],
                "child": [],
                "related": [],
                "predecessor": [{"id": "https://ror.org/099old001", "name": "Legacy Research Board"}],
                "successor": [],
            },
        },
    ]

    with gzip.open(ror_dir / "records.jsonl.gz", "wt", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    (ror_dir / "withdrawn.json").write_text("{}", encoding="utf-8")
    (ror_dir / "fundref_to_ror.json").write_text(
        json.dumps({"100000001": ["https://ror.org/021nxhr62"], "100000054": ["https://ror.org/040gcmg81"]}),
        encoding="utf-8",
    )
    (ror_dir / "isni_to_ror.json").write_text("{}", encoding="utf-8")
    (ror_dir / "grid_to_ror.json").write_text("{}", encoding="utf-8")

    if with_lookups:
        (lookups_dir / "ambiguous_funder_names_ror.json").write_text(
            json.dumps({
                "ambiguous_names": {
                    "National Science Foundation": {
                        "distinct_ror_ids": ["https://ror.org/021nxhr62", "https://ror.org/04f525k22"]
                    },
                    "NSF": {
                        "distinct_ror_ids": ["https://ror.org/021nxhr62", "https://ror.org/04f525k22"]
                    },
                }
            }),
            encoding="utf-8",
        )
        (lookups_dir / "scheme_to_ror_candidates.json").write_text(
            json.dumps({"schemes": {"Horizon Program": {"ror_ids": ["https://ror.org/021nxhr62", "https://ror.org/03x94j517"]}}}),
            encoding="utf-8",
        )
        (lookups_dir / "nih_ic_to_ror.json").write_text(
            json.dumps({"CA": "https://ror.org/040gcmg81", "ES": "https://ror.org/00j4k1h63"}),
            encoding="utf-8",
        )
        (lookups_dir / "ukri_council_to_ror.json").write_text(
            json.dumps({"MR": "https://ror.org/03x94j517"}),
            encoding="utf-8",
        )
    return root, ror_dir, lookups_dir, records


def _build_wordlevel_tokenizer(extra_words: list[str] | None = None) -> PreTrainedTokenizerFast:
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    base_words = [
        "query", "passage", ":", ";", "|", "[", "]", "(", ")", ",", "TARGET", "SIBLINGS", "WORK", "STATEMENT",
        "name", "scheme", "award", "title", "cc", "affil_ror", "affil", "venue", "id",
        "national", "science", "foundation", "institutes", "health", "cancer", "institute",
        "environmental", "sciences", "department", "human", "services", "medical", "research",
        "council", "massachusetts", "technology", "legacy", "modern", "board", "uk", "innovation",
        "nsf", "nih", "nci", "niehs", "hhs", "mrc", "mit", "ukri", "us", "gb", "lk", "de",
        "alexandria", "colombo", "bethesda", "london", "berlin", "cambridge", "funded", "by", "grant",
        "horizon", "program", "shared", "prefix", "alpha", "beta", "gamma", "delta",
    ] + [f"w{i}" for i in range(60)] + (extra_words or [])
    for w in base_words:
        vocab.setdefault(w, len(vocab))
        vocab.setdefault(w.lower(), len(vocab))
    tok_obj = HFTokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()
    tok_obj.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        special_tokens=[("<s>", 1), ("</s>", 2)],
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        cls_token="<s>",
        sep_token="</s>",
    )
    tok.padding_side = "right"
    return tok


def _make_tiny_retriever_dir(tmp_path: Path, *, hidden_size: int = 32, num_layers: int = 3) -> Path:
    torch.manual_seed(42)
    tok = _build_wordlevel_tokenizer()
    cfg = XLMRobertaConfig(
        vocab_size=len(tok),
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        intermediate_size=hidden_size * 2,
        max_position_embeddings=192,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    base_dir = tmp_path / "tiny_xlmr_base"
    XLMRobertaModel(cfg).save_pretrained(base_dir)
    tok.save_pretrained(base_dir)
    st = SentenceTransformer(
        modules=[STTransformer(str(base_dir), max_seq_length=128), Pooling(hidden_size, pooling_mode_mean_tokens=True), Normalize()]
    )
    ret_dir = tmp_path / "tiny_retriever"
    st.save(str(ret_dir))
    (ret_dir / "retriever_config.json").write_text(
        json.dumps({"relation_cap": 6, "max_other_names": 10, "record_length": 128, "query_length": 384}),
        encoding="utf-8",
    )
    return ret_dir


def _make_tiny_set_model_dir(tmp_path: Path, *, hidden_size: int = 32, num_layers: int = 2) -> Path:
    torch.manual_seed(77)
    tok = _build_wordlevel_tokenizer()
    cfg = BertConfig(
        vocab_size=len(tok),
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        intermediate_size=hidden_size * 2,
        max_position_embeddings=512,
        pad_token_id=tok.pad_token_id,
    )
    set_dir = tmp_path / "tiny_set_model"
    set_dir.mkdir(parents=True, exist_ok=True)
    enc = BertModel(cfg)
    enc.save_pretrained(set_dir, safe_serialization=True)
    tok.save_pretrained(set_dir)
    head = torch.nn.Linear(hidden_size, 1)
    save_file({"weight": head.weight.detach().float().contiguous(), "bias": head.bias.detach().float().contiguous()}, str(set_dir / "head.safetensors"))
    (set_dir / "set_model_config.json").write_text(
        json.dumps({
            "query_max_tokens": 64,
            "card_max_tokens": 32,
            "max_tokens": 480,
            "threshold": 0.5,
            "calibration": {"a": 1.0, "b": 0.0},
            "calibration_by_mode": {"mode1": {"a": 1.0, "b": 0.0}, "contextual": {"a": 1.0, "b": 0.0}},
        }),
        encoding="utf-8",
    )
    return set_dir


def test_candidates_lineage_type_homonym_and_csr_indices(tmp_path: Path) -> None:
    root, ror_dir, lookups_dir, records = _make_mini_registry(tmp_path, with_lookups=True)
    gen = FunderCandidateGenerator(root_dir=str(root), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
    n = len(records)

    assert gen.lineage_comp_id.shape == (n,) and gen.lineage_comp_id.dtype == np.int32
    assert gen.primary_norm_id.shape == (n,) and gen.primary_norm_id.dtype == np.int32
    assert gen.type_mask.shape == (n,) and gen.type_mask.dtype == np.uint16

    # Cross-country NSF homonyms share primary_norm_id but have distinct lineage components.
    nsf_us = gen.idx_by_id["https://ror.org/021nxhr62"]
    nsf_lk = gen.idx_by_id["https://ror.org/04f525k22"]
    assert gen.primary_norm_id[nsf_us] == gen.primary_norm_id[nsf_lk] >= 0
    assert gen.lineage_comp_id[nsf_us] != gen.lineage_comp_id[nsf_lk]

    # HHS -> NIH -> NCI/NIEHS share one lineage component; parent/child tuples match.
    hhs = gen.idx_by_id["https://ror.org/033jnv181"]
    nih = gen.idx_by_id[NIH_UMBRELLA_ROR]
    nci = gen.idx_by_id["https://ror.org/040gcmg81"]
    niehs = gen.idx_by_id["https://ror.org/00j4k1h63"]
    assert len({gen.lineage_comp_id[i] for i in (hhs, nih, nci, niehs)}) == 1
    assert gen.parent_idx_of[nih] == (hhs,)
    assert set(gen.child_idx_of[nih]) == {nci, niehs}
    assert gen.parent_idx_of[nci] == (nih,)

    # Predecessor/successor chain merges into one lineage component too.
    old_b = gen.idx_by_id["https://ror.org/099old001"]
    new_b = gen.idx_by_id["https://ror.org/099new002"]
    assert gen.lineage_comp_id[old_b] == gen.lineage_comp_id[new_b]

    # Type bitmask flags including active/inactive distinction.
    assert gen.type_mask[nsf_us] == (BIT_FUNDER | BIT_GOV | BIT_ACTIVE)
    assert gen.type_mask[nci] == (BIT_FUNDER | BIT_HEALTH | BIT_ACTIVE)
    assert gen.type_mask[gen.idx_by_id["https://ror.org/03x94j517"]] == (BIT_FUNDER | BIT_NONPROFIT | BIT_ACTIVE)
    assert gen.type_mask[gen.idx_by_id["https://ror.org/042nb2s44"]] == (BIT_EDU | BIT_ACTIVE)
    assert gen.type_mask[old_b] == BIT_COMPANY  # inactive -> BIT_ACTIVE unset

    # Ambiguous names table populated with resolved record indices.
    assert gen.ambiguous_name_rors["national science foundation"] == (nsf_us, nsf_lk)
    assert gen.ambiguous_name_rors["nsf"] == (nsf_us, nsf_lk)

    # CSR variant index maps every record to exact variant rows.
    assert gen.rec_var_offsets.shape == (n + 1,) and gen.rec_var_offsets.dtype == np.int32
    assert gen.rec_var_ids.shape == (len(gen.variants),) and gen.rec_var_ids.dtype == np.int32
    assert int(gen.rec_var_offsets[0]) == 0 and int(gen.rec_var_offsets[-1]) == len(gen.variants)
    for rec_i in range(n):
        v_slice = gen.rec_var_ids[gen.rec_var_offsets[rec_i]:gen.rec_var_offsets[rec_i + 1]]
        expected_vs = [vi for vi, (r_i, _) in enumerate(gen.variants) if r_i == rec_i]
        assert v_slice.tolist() == expected_vs

    # Existing candidate generation still works identically.
    rec = {
        "assertions": [{"assertion_idx": 0, "funder_name": "National Science Foundation", "asserted_funder_ids": [], "funding_scheme": [], "award_ids": [], "award_title": []}],
        "work_context": {"affiliation_countries": ["US"]},
    }
    cands = gen.generate_candidates(rec, 0, cap=8)
    assert cands[0]["ror_id"] == "https://ror.org/021nxhr62"
    assert "https://ror.org/04f525k22" in [c["ror_id"] for c in cands]

    # Missing lookups directory still leaves ambiguous_name_rors initialized as {}.
    root_nol, ror_dir_nol, _, _ = _make_mini_registry(tmp_path / "nol", with_lookups=False)
    gen_nol = FunderCandidateGenerator(root_dir=str(root_nol), records_dir=str(ror_dir_nol))
    assert gen_nol.ambiguous_name_rors == {}


def test_encode_interactions_full_length_vs_token_limit_and_int8_quant(tmp_path: Path) -> None:
    ret_dir = _make_tiny_retriever_dir(tmp_path, hidden_size=32, num_layers=3)
    st = SentenceTransformer(str(ret_dir), device="cpu")
    st.eval()

    shared_prefix = " ".join(f"w{i}" for i in range(24))
    text_a = shared_prefix + " " + " ".join(["alpha", "beta"] * 10)
    text_b = shared_prefix + " " + " ".join(["gamma", "delta"] * 10)

    pooled, slots, vectors, token_ids, contextual = encode_interactions(
        st, [text_a, text_b], "query: ", max_length=64, batch_size=4, token_limit=16, token_layer=8
    )
    assert pooled.shape == (2, 32)
    assert slots.shape == (2, 4, 32)
    assert vectors.shape == (2, 16, 128)
    assert token_ids.shape == (2, 16) and token_ids.dtype == torch.int32
    assert contextual.shape == (2, 16, 32)

    # Pooled embedding matches SentenceTransformer.encode(..., normalize_embeddings=True).
    st.max_seq_length = 64
    ref = st.encode(["query: " + text_a, "query: " + text_b], convert_to_tensor=True, normalize_embeddings=True)
    cos = (pooled * ref).sum(dim=-1)
    assert float(cos.min()) > 0.9999

    # Tokens past token_limit=16 still influence pooled and later quarter slots (up to max_length=64).
    assert not torch.allclose(pooled[0], pooled[1], atol=1e-4)
    assert not torch.allclose(slots[0, 3], slots[1, 3], atol=1e-4)
    assert torch.equal(token_ids[0], token_ids[1])  # first 16 content tokens are identical

    # Short sequence has -1 padded token_ids and 0 padded vectors/contextual.
    _, _, vec_s, ids_s, ctx_s = encode_interactions(st, ["nsf"], "query: ", max_length=64, token_limit=16, token_layer=8)
    assert int(ids_s[0, 0]) >= 0
    assert (ids_s[0, 1:] == -1).all()
    assert torch.all(vec_s[0, 1:] == 0)
    assert torch.all(ctx_s[0, 1:] == 0)

    # Empty input returns valid zero-row tensors.
    empty_out = encode_interactions(st, [], "passage: ", max_length=64, token_limit=16, token_layer=8)
    assert [tuple(t.shape) for t in empty_out] == [(0, 32), (0, 4, 32), (0, 16, 128), (0, 16), (0, 16, 32)]

    # Symmetric int8 quantization round-trip preserves cosines and zeroes padded rows.
    valid_mask = ids_s >= 0
    q, sc = _quantize_int8(vec_s, valid_mask=valid_mask)
    dq = dequantize_int8(q, sc, torch.float32)
    assert q.dtype == torch.int8 and sc.dtype == torch.float16
    assert torch.all(dq[0, 1:] == 0)
    cos_q = float((torch.nn.functional.normalize(dq[0, 0], dim=-1) * vec_s[0, 0]).sum())
    assert cos_q > 0.999


def test_parse_serialized_query_and_reconstruct_all_modes(tmp_path: Path) -> None:
    root, ror_dir, lookups_dir, _ = _make_mini_registry(tmp_path, with_lookups=True)
    record = {
        "record_id": "rec:1",
        "funding_statement": "Supported by National Science Foundation and [WORK] note in text.",
        "assertions": [
            {
                "assertion_idx": 0,
                "funder_name": "National Cancer Institute",
                "asserted_funder_ids": [{"type": "fundref", "id": "100000054", "asserted_by": "publisher"}],
                "funding_scheme": ["Horizon Program"],
                "award_ids": ["R01CA123456", "MR/P012345/1"],
                "award_title": ["Genomics of Cancer"],
                "is_trainable_focal": True,
            },
            {
                "assertion_idx": 1,
                "funder_name": "National Science Foundation",
                "asserted_funder_ids": [{"type": "fundref", "id": "100000001", "asserted_by": "publisher"}],
                "funding_scheme": [],
                "award_ids": [],
                "award_title": [],
                "is_trainable_focal": False,
            },
        ],
        "work_context": {
            "affiliation_countries": ["US", "GB"],
            "affiliation_rors": ["https://ror.org/042nb2s44"],
            "affiliation_strings": ["Massachusetts Institute of Technology"],
            "venue": "Nature",
            "language": "en",
            "resource_type": "article",
            "title": "Sample Study",
        },
    }

    micg = ModeIsolatedCandidateGenerator(root_dir=str(root), blocked_fundrefs=frozenset(), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
    for mode in MODES:
        q = serialize_mode_query(record, 0, mode)
        assert q is not None
        parsed = parse_serialized_query(q)
        assert parsed.mode == mode
        assert parsed.mode_idx == MODES.index(mode)
        assert parsed.funder_name == "National Cancer Institute"
        if mode == "funder_string":
            assert parsed.schemes == () and parsed.awards == () and parsed.sibling_ids == () and parsed.work_ccs == frozenset() and parsed.statement == ""
            assert parsed.target_char_frac == pytest.approx(1.0)
        if mode in ("funder_and_award", "assertion_set", "work_metadata", "statement_and_assertions"):
            assert parsed.schemes == ("Horizon Program",)
            assert parsed.awards == ("R01CA123456", "MR/P012345/1")
            assert parsed.titles == ("Genomics of Cancer",)
        if mode in ("assertion_set", "work_metadata", "statement_and_assertions"):
            assert any("100000001" in sid for sid in parsed.sibling_ids)
        if mode in ("work_metadata", "statement_and_assertions"):
            assert parsed.work_ccs == frozenset({"US", "GB"})
            assert parsed.work_affil_rors == ("https://ror.org/042nb2s44",)
            assert parsed.work_venue == "Nature"
            assert 0.0 < parsed.target_char_frac < 1.0
        if mode == "statement_and_assertions":
            assert "[WORK] note in text." in parsed.statement

        san_rec, san_idx = reconstruct_sanitized_record(parsed)
        assert san_idx == 0
        cands = micg.generate_lexical_and_heuristic_candidates(san_rec, 0, parsed.mode, cap=12, sanitized=(san_rec, 0))
        assert "https://ror.org/040gcmg81" in cands

    # Plain raw string without [TARGET] degrades gracefully to Mode 1.
    bare = parse_serialized_query("National Science Foundation")
    assert bare.mode == "funder_string" and bare.funder_name == "National Science Foundation" and bare.target_char_frac == 1.0


def test_extract_funder_features_signals_and_permutation_equivariance(tmp_path: Path) -> None:
    root, ror_dir, lookups_dir, records = _make_mini_registry(tmp_path, with_lookups=True)
    gen = FunderCandidateGenerator(root_dir=str(root), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
    ret_dir = _make_tiny_retriever_dir(tmp_path, hidden_size=32, num_layers=3)

    index = FunderInteractionIndex(ret_dir, records, ror_dir, raw_mode=True, device="cpu", query_max_tokens=64, record_max_tokens=64, query_tokens=16, record_tokens=16, token_layer=8)
    scorer = InteractionScorer(feature_count=F_TOTAL, hidden_dim=32, table=index, align_k=6, align_dense_k=3, lex_cap=12)
    scorer.eval()

    q_rich = (
        "[TARGET] name: National Cancer Institute, NIEHS, NIH 10.13039/100000054 ; scheme: Horizon Program ; award: R01CA123456, MR/P012345/1 "
        "[SIBLINGS] name: NSF ; id: fundref:100000001 "
        "[WORK] cc: US ; affil_ror: https://ror.org/042nb2s44 ; affil: Cambridge "
        "[STATEMENT] Funded by Medical Research Council in London."
    )
    q_hom = "[TARGET] name: National Science Foundation"
    all_rors = [r["ror_id"] for r in records]
    dense_lists = [all_rors[:6], all_rors[:6]]
    cands_orig = [all_rors[:10], all_rors[:10]]

    # Check specific extra feature signals on q_rich.
    c_idx, d_rk, l_rk, ex, metas = extract_funder_features_batch(gen, [q_rich, q_hom], dense_lists, cands_orig, cap=12)
    assert c_idx.shape == (2, 12) and ex.shape == (2, 12, F_EXTRA)
    assert metas[0].force_wide is True and metas[0].is_compound is True
    assert metas[1].force_wide is True and metas[1].is_bare_mode1 is True

    slot_by_ror = {rid: i for i, rid in enumerate(cands_orig[0])}
    # Mode 5 one-hot
    assert ex[0, 0, 4] == 1.0 and ex[0, 0, 6] == 1.0  # mode=4, is_compound=1
    # Segment exact norm & acronym hits on NIEHS/NIH
    assert ex[0, slot_by_ror["https://ror.org/040gcmg81"], 8] == 1.0  # exact_norm_seg_hit (National Cancer Institute segment)
    assert ex[0, slot_by_ror["https://ror.org/00j4k1h63"], 13] == 1.0  # acr_case_hit (NIEHS)
    assert ex[0, slot_by_ror[NIH_UMBRELLA_ROR], 20] == 1.0  # grant_umbrella_hit (NIH)
    assert ex[0, slot_by_ror["https://ror.org/040gcmg81"], 19] == 1.0  # grant_ic_hit (NCI from R01CA123456)
    assert ex[0, slot_by_ror["https://ror.org/040gcmg81"], 21] == 1.0  # inline_id_hit (10.13039/100000054)
    assert ex[0, slot_by_ror["https://ror.org/03x94j517"], 18] == 1.0  # scheme_hit (Horizon Program)
    assert ex[0, slot_by_ror["https://ror.org/03x94j517"], 19] == 1.0  # grant_ic_hit (MR/ -> MRC)
    assert ex[0, slot_by_ror["https://ror.org/042nb2s44"], 22] == 1.0  # work_affil_ror_hit (MIT)
    assert ex[0, slot_by_ror["https://ror.org/021nxhr62"], 23] == 1.0  # cc_match_work (US)
    assert ex[0, slot_by_ror["https://ror.org/04f525k22"], 24] == 1.0  # cc_conflict_work (LK vs US)
    assert ex[0, slot_by_ror["https://ror.org/03x94j517"], 25] == 1.0  # place_or_stmt_hit (London / statement)
    assert ex[0, slot_by_ror["https://ror.org/021nxhr62"], 26] == 1.0  # sibling_lineage_or_cc_hit (NSF sibling)
    assert ex[0, slot_by_ror["https://ror.org/021nxhr62"], 27] == 1.0  # is_funder_or_gov
    assert ex[0, slot_by_ror["https://ror.org/042nb2s44"], 27] == 0.0  # MIT is education only
    # Homonym query features
    assert ex[1, slot_by_ror["https://ror.org/021nxhr62"], 7] == 1.0  # exact_norm_full_hit
    assert ex[1, slot_by_ror["https://ror.org/021nxhr62"], 11] == 1.0  # ambiguous_table_hit
    assert ex[1, slot_by_ror["https://ror.org/021nxhr62"], 12] == pytest.approx(math.log1p(2))
    assert ex[1, slot_by_ror["https://ror.org/021nxhr62"], 16] >= 0.999 and ex[1, slot_by_ror["https://ror.org/021nxhr62"], 17] == 1.0
    # Padded slots are strictly zero
    assert np.all(ex[:, 10:, :] == 0.0)

    # Strict permutation equivariance across features, lex_ranks, interaction_features, RelationIndex, and InteractionScorer!
    perm = [7, 2, 9, 0, 5, 1, 8, 3, 6, 4]
    cands_perm = [[c[i] for i in perm] for c in cands_orig]
    c_idx_p, d_rk_p, l_rk_p, ex_p, _ = extract_funder_features_batch(gen, [q_rich, q_hom], dense_lists, cands_perm, cap=12)
    assert np.array_equal(c_idx_p[:, :10], c_idx[:, perm])
    assert np.array_equal(d_rk_p[:, :10], d_rk[:, perm])
    assert np.array_equal(l_rk_p[:, :10], l_rk[:, perm])
    assert np.allclose(ex_p[:, :10, :], ex[:, perm, :], atol=1e-6)

    q_enc, _ = index.encode_queries_and_dense_top_k([q_rich, q_hom], k=6)
    batch_a, _ = index.build_aligned_inputs(q_enc, [q_rich, q_hom], dense_lists, cands_orig, gen, cap=12)
    batch_b, _ = index.build_aligned_inputs(q_enc, [q_rich, q_hom], dense_lists, cands_perm, gen, cap=12)
    assert torch.allclose(batch_b.features[:, :10, :], batch_a.features[:, perm, :], atol=1e-5)

    p_a, r_a = scorer.score(index.slots, batch_a, risk=True)
    p_b, r_b = scorer.score(index.slots, batch_b, risk=True)
    assert torch.allclose(p_b[:, :10], p_a[:, perm], atol=1e-5)
    assert torch.allclose(r_b, r_a, atol=1e-5)


def test_aligned_inputs_cpu_offload_matches_resident_forward_and_grads(tmp_path: Path) -> None:
    root, ror_dir, lookups_dir, records = _make_mini_registry(tmp_path, with_lookups=True)
    gen = FunderCandidateGenerator(root_dir=str(root), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
    ret_dir = _make_tiny_retriever_dir(tmp_path, hidden_size=32, num_layers=3)

    index = FunderInteractionIndex(ret_dir, records, ror_dir, raw_mode=True, device="cpu", query_max_tokens=64, record_max_tokens=64, query_tokens=16, record_tokens=16, token_layer=8)
    queries = ["[TARGET] name: National Science Foundation", "[TARGET] name: National Cancer Institute"]
    q_enc, dense_top = index.encode_queries_and_dense_top_k(queries, k=6)
    cands = [[r["ror_id"] for r in records[:8]], [r["ror_id"] for r in records[:8]]]

    b_res, _ = index.build_aligned_inputs(q_enc, queries, dense_top, cands, gen, cap=10, offload_tokens_cpu=False)
    b_cpu, _ = index.build_aligned_inputs(q_enc, queries, dense_top, cands, gen, cap=10, offload_tokens_cpu=True)
    assert b_cpu.tokens.device.type == "cpu"

    # Test .select with both slice and index tensor.
    ix_t = torch.tensor([1, 0], dtype=torch.long)
    sel_res = b_res.select(ix_t)
    sel_cpu = b_cpu.select(ix_t)

    torch.manual_seed(11)
    s1 = InteractionScorer(feature_count=F_TOTAL, hidden_dim=32, table=index, align_k=6, align_dense_k=3, lex_cap=10)
    s2 = InteractionScorer(feature_count=F_TOTAL, hidden_dim=32, table=index, align_k=6, align_dense_k=3, lex_cap=10)
    s2.load_state_dict(s1.state_dict())
    s1.train()
    s2.train()

    z1 = s1(index.slots, sel_res)
    z2 = s2(index.slots, sel_cpu)
    assert torch.allclose(z1, z2, atol=1e-6)

    target = torch.zeros_like(z1)
    target[:, 0] = 1.0
    torch.nn.functional.binary_cross_entropy_with_logits(z1, target).backward()
    torch.nn.functional.binary_cross_entropy_with_logits(z2, target).backward()
    for (n1, p1), (n2, p2) in zip(s1.model.named_parameters(), s2.model.named_parameters(), strict=True):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6)


def test_router_widths_forced_wide_twin_and_compound_guarantees(tmp_path: Path) -> None:
    root, ror_dir, lookups_dir, records = _make_mini_registry(tmp_path, with_lookups=True)
    gen = FunderCandidateGenerator(root_dir=str(root), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
    router = FunderBenefitRouter(
        policy=FunderPolicy(),
        calibration={"a": 0.7, "b": -0.1},
        calibration_by_mode={"mode1": {"a": 0.71, "b": -0.05}, "contextual": {"a": 0.65, "b": -0.19}},
    )

    # 1. Default 0% width-0 bypass, M=4 on unambiguous high-margin query, M=8 on runner-up >= 0.10 or force_wide.
    m_plain = QueryRoutingMeta(False, True, False, (0, 0, 0, 0), (0, 1, 2, 3), (True, False, False, False))
    m_wide = QueryRoutingMeta(True, True, False, (1, 1, 0, 0), (0, 1, 2, 3), (True, True, False, False))
    probs = np.array([
        [0.999, 0.001, 0.000, 0.000],  # unambiguous high-margin -> M=4 (never 0!)
        [0.001, 0.000, 0.000, 0.000],  # low NIL probs -> M=4 (never 0!)
        [0.800, 0.150, 0.020, 0.010],  # runner-up >= 0.10 -> M=8
        [0.990, 0.001, 0.000, 0.000],  # force_wide -> M=8
    ], dtype=np.float32)
    valid = np.ones_like(probs, dtype=bool)
    widths = router.choose_widths(probs, valid, [m_plain, m_plain, m_plain, m_wide])
    assert widths.tolist() == [4, 4, 8, 8]

    # 2. Verify all 5 force_wide triggers via extract_funder_features_batch.
    all_rors = [r["ror_id"] for r in records]
    q_cases = [
        "[TARGET] name: Massachusetts Institute of Technology",  # unambiguous -> force_wide=False (use pool w/o homonyms!)
        "[TARGET] name: National Science Foundation",  # homonym -> force_wide=True
        "[TARGET] name: NSF",  # multi-lineage acronym -> force_wide=True
        "[TARGET] name: Horizon Program",  # scheme in Mode 1 -> force_wide=True
        "[TARGET] name: NIEHS, NIH",  # compound -> force_wide=True
        "[TARGET] name: Massachusetts Institute of Technology [STATEMENT] Funded by MIT.",  # Mode 5 -> force_wide=True
    ]
    cands_clean = [r["ror_id"] for r in records if r["ror_id"] != "https://ror.org/04f525k22"]
    pools = [cands_clean, all_rors, all_rors, all_rors, all_rors, cands_clean]
    _, _, _, _, metas = extract_funder_features_batch(gen, q_cases, pools, pools, cap=12)
    assert [m.force_wide for m in metas] == [False, True, True, True, True, True]

    # 3. Competitor-twin guarantee: homonym A (#1, p=0.40) + 5 distractors (p=0.06..0.09) + twin B (#7, p=0.05) under M=4 and M=8!
    hom_a = "https://ror.org/021nxhr62"
    hom_b = "https://ror.org/04f525k22"
    distractors = [
        "https://ror.org/033jnv181", NIH_UMBRELLA_ROR, "https://ror.org/040gcmg81",
        "https://ror.org/00j4k1h63", "https://ror.org/001aqnf71", "https://ror.org/03x94j517",
        "https://ror.org/042nb2s44",
    ]
    pool_twin = [hom_a, *distractors[:5], hom_b, *distractors[5:]]
    probs_twin = np.array([0.40, 0.09, 0.085, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03], dtype=np.float32)
    _, _, _, _, [meta_twin] = extract_funder_features_batch(gen, ["[TARGET] name: National Science Foundation"], [pool_twin], [pool_twin], cap=12)
    sl_m4 = router.assemble_shortlist(pool_twin, probs_twin, width=4, meta=meta_twin, query_text="[TARGET] name: National Science Foundation", gen=gen)
    assert len(sl_m4) == 4
    assert hom_a in sl_m4 and hom_b in sl_m4

    # Under M=8 when twin B ranks #9 (p=0.02) behind 7 distractors, twin B is still retained!
    probs_twin8 = np.array([0.40, 0.09, 0.085, 0.08, 0.075, 0.07, 0.065, 0.06, 0.02], dtype=np.float32)
    pool_twin8 = [hom_a, *distractors, hom_b]
    _, _, _, _, [meta_twin8] = extract_funder_features_batch(gen, ["[TARGET] name: National Science Foundation"], [pool_twin8], [pool_twin8], cap=12)
    sl_m8 = router.assemble_shortlist(pool_twin8, probs_twin8, width=8, meta=meta_twin8, query_text="[TARGET] name: National Science Foundation", gen=gen)
    assert len(sl_m8) == 8
    assert hom_a in sl_m8 and hom_b in sl_m8

    # 4. Compound parent/child guarantee: child NIEHS (#1) + 5 distractors + grounded parent NIH (#7) under M=4!
    pool_comp = [
        "https://ror.org/00j4k1h63",
        "https://ror.org/001aqnf71", "https://ror.org/03x94j517", "https://ror.org/042nb2s44",
        "https://ror.org/099old001", "https://ror.org/099new002",
        NIH_UMBRELLA_ROR,
    ]
    probs_comp = np.array([0.75, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04], dtype=np.float32)
    _, _, _, _, [meta_comp] = extract_funder_features_batch(gen, ["[TARGET] name: NIEHS, NIH"], [pool_comp], [pool_comp], cap=12)
    sl_comp = router.assemble_shortlist(pool_comp, probs_comp, width=4, meta=meta_comp, query_text="[TARGET] name: NIEHS, NIH", gen=gen)
    assert len(sl_comp) == 4
    assert "https://ror.org/00j4k1h63" in sl_comp and NIH_UMBRELLA_ROR in sl_comp

    # 5. Router save/load round-trip and SHA verification.
    r_path = tmp_path / "router.safetensors"
    router.save(r_path, scorer_sha="a" * 64, reviewer_sha="b" * 64)
    loaded = FunderBenefitRouter.load(r_path, scorer_sha="a" * 64, reviewer_sha="b" * 64)
    assert loaded.policy == router.policy
    assert loaded.calibration == router.calibration
    assert loaded.calibration_by_mode == router.calibration_by_mode
    with pytest.raises(ValueError):
        FunderBenefitRouter.load(r_path, scorer_sha="c" * 64, reviewer_sha="b" * 64)


def test_full_bundle_lifecycle_cache_quantization_and_dual_platt(tmp_path: Path) -> None:
    root, ror_dir, lookups_dir, records = _make_mini_registry(tmp_path, with_lookups=True)
    gen = FunderCandidateGenerator(root_dir=str(root), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
    ret_dir = _make_tiny_retriever_dir(tmp_path, hidden_size=32, num_layers=3)
    set_dir = _make_tiny_set_model_dir(tmp_path, hidden_size=32, num_layers=2)
    card_texts = {r["ror_id"]: format_compact_ror_card(r) for r in records}

    # Train/save InteractionScorer checkpoint.
    scorer = InteractionScorer(feature_count=F_TOTAL, hidden_dim=32, align_k=6, align_dense_k=3, lex_cap=12)
    scorer_path = tmp_path / "scorer.safetensors"
    scorer.save(
        scorer_path,
        metadata={
            "records": content_sha256(ror_dir / "records.jsonl.gz"),
            "weights": file_sha256(ret_dir / "model.safetensors"),
            "query_max_tokens": 64,
            "record_max_tokens": 64,
            "query_tokens": 16,
            "record_tokens": 16,
        },
    )
    loaded_scorer, s_meta = InteractionScorer.load(scorer_path, device="cpu")
    assert s_meta["schema"] == FAST_SCORER_SCHEMA and int(s_meta["hidden_dim"]) == 32
    assert loaded_scorer.feature_count == F_TOTAL

    # Build reviewer via new_reviewer, mutate non-embedding weights, save_reviewer, overlay_reviewer_in_place.
    teacher = SetMatcher(str(set_dir), record_texts=card_texts, device="cpu", compile=False)
    student = new_reviewer(teacher, freeze_embeddings=True)
    assert isinstance(student, SetModel)
    for name, p in student.named_parameters():
        if name.startswith("enc.embeddings."):
            assert not p.requires_grad
        else:
            assert p.requires_grad
    with torch.no_grad():
        student.head.bias.fill_(1.25)
        student.head.weight.mul_(0.5)

    reviewer_path = tmp_path / "reviewer.safetensors"
    scorer_sha = file_sha256(scorer_path)
    save_reviewer(student, reviewer_path, set_dir, scorer_sha)
    with safe_open(str(reviewer_path), framework="pt", device="cpu") as rf:
        rmeta = rf.metadata() or {}
        assert rmeta["schema"] == FAST_REVIEWER_SCHEMA
        assert all(not k.startswith("enc.embeddings.") for k in rf.keys())
        assert rf.get_tensor("head.bias").dtype == torch.float32
        enc_key = next(k for k in rf.keys() if k.startswith("enc."))
        assert rf.get_tensor(enc_key).dtype == torch.bfloat16

    cal_global = {"a": 0.70, "b": -0.10}
    cal_by_mode = {"mode1": {"a": 0.90, "b": -0.80}, "contextual": {"a": 1.10, "b": 0.80}}
    router_path = tmp_path / "router.safetensors"
    FunderBenefitRouter(
        policy=FunderPolicy(width=6, short_width=4, short_below=0.10),
        calibration=cal_global,
        calibration_by_mode=cal_by_mode,
    ).save(router_path, scorer_sha=scorer_sha, reviewer_sha=file_sha256(reviewer_path))

    # Overlay in place on teacher (same model instance, updated weights & cfg).
    orig_model_obj = teacher.model
    overlay_reviewer_in_place(
        teacher, reviewer_path, set_model_dir=set_dir, scorer_sha=scorer_sha,
        calibration=cal_global, calibration_by_mode=cal_by_mode, threshold=0.5,
    )
    assert teacher.model is orig_model_obj
    assert float(teacher.model.head.bias.item()) == pytest.approx(1.25, abs=1e-5)
    assert teacher.cfg["calibration_by_mode"] == cal_by_mode

    # Package and verify bundle.
    bundle_dir = tmp_path / "fast_bundle"
    package_fast_bundle(
        bundle_dir,
        retriever_dir=ret_dir,
        set_model_dir=set_dir,
        scorer_path=scorer_path,
        reviewer_path=reviewer_path,
        router_path=router_path,
        records_path=ror_dir / "records.jsonl.gz",
    )
    manifest = verify_fast_bundle(bundle_dir, ror_dir, allow_new_records=False)
    assert manifest["schema"] == FAST_BUNDLE_SCHEMA
    assert manifest["actual_records_sha256"] == manifest["records_sha256"]

    # Prewarm projected caches (fp32 and int8) and confirm second call returns False without loading SentenceTransformer.
    cache_fp = tmp_path / "fast_cache_fp.safetensors"
    cache_q = tmp_path / "fast_cache_int8.safetensors"
    assert ensure_fast_cache(bundle_dir, ror_dir, cache_fp, quantize_index=False, device="cpu") is True
    assert ensure_fast_cache(bundle_dir, ror_dir, cache_q, quantize_index=True, device="cpu") is True
    with safe_open(str(cache_q), framework="pt", device="cpu") as qf:
        assert (qf.metadata() or {})["schema"] == FAST_CACHE_SCHEMA
        assert qf.get_tensor("vec").dtype == torch.int8
        assert qf.get_tensor("projected_tokens").dtype == torch.int8
        assert "vec_scale" in qf.keys() and "projected_tokens_scale" in qf.keys()

    with mock.patch("sentence_transformers.SentenceTransformer", side_effect=AssertionError("should not load model on cache hit")):
        assert ensure_fast_cache(bundle_dir, ror_dir, cache_fp, quantize_index=False, device="cpu") is False
        assert ensure_fast_cache(bundle_dir, ror_dir, cache_q, quantize_index=True, device="cpu") is False

    # Load FunderFastEngine from pretrained bundle (both caches) and score precomputed pools.
    for cache_p, q_flag in ((cache_fp, False), (cache_q, True)):
        engine = FunderFastEngine.from_pretrained(
            bundle_dir, records=records, records_dir=ror_dir, card_texts=card_texts,
            gen=gen, device="cpu", fast_cache=cache_p, quantize_index=q_flag, compile_reviewer=False,
        )
        q_m1 = "[TARGET] name: National Science Foundation"
        q_ctx = "[TARGET] name: National Science Foundation [WORK] cc: US"
        q_enc, dense_hits = engine.encode_and_retrieve([q_m1, q_ctx], k=6)
        assert len(dense_hits) == 2 and all(len(row) == 6 for row in dense_hits)

        cands_all = [[r["ror_id"] for r in records[:10]], [r["ror_id"] for r in records[:10]]]
        out_compact = engine.score_precomputed_pools([q_m1, q_ctx], dense_hits, cands_all, query_enc=q_enc, return_full_48=False)
        out_full = engine.score_precomputed_pools([q_m1, q_ctx], dense_hits, cands_all, query_enc=q_enc, return_full_48=True)
        assert len(out_compact) == 2 and len(out_full) == 2
        for rc, rf in zip(out_compact, out_full, strict=True):
            assert rc["ror_ids"] == rf["ror_ids"]
            assert rc["probabilities"] == rf["probabilities"]
            assert rc["shortlist"] == rf["shortlist"]
            assert rc["width"] == rf["width"] and rc["width"] in (4, 6)
            assert "full_probs" not in rc and len(rf["full_probs"]) == 10 and len(rf["full_logits"]) == 10
            sl_set = set(rf["shortlist"])
            for rid, p_val, z_val in zip(cands_all[0], rf["full_probs"], rf["full_logits"], strict=True):
                assert math.isfinite(p_val) and math.isfinite(z_val)
                if rid not in sl_set:
                    assert p_val < 0.5 and z_val == -6.0

        # Verify dual Platt calibration (mode1 vs contextual) matches resolve_query_calibration exactly on reviewed slots!
        for q_text, rf in zip((q_m1, q_ctx), out_full, strict=True):
            a_exp, b_exp = resolve_query_calibration(engine.reviewer.cfg, q_text)
            sl_set = set(rf["shortlist"])
            for rid, p_val, z_val in zip(cands_all[0], rf["full_probs"], rf["full_logits"], strict=True):
                if rid in sl_set:
                    expected_p = round(1.0 / (1.0 + math.exp(-max(-80.0, min(80.0, a_exp * z_val + b_exp)))), 6)
                    assert p_val == pytest.approx(expected_p, abs=1e-6)

        # Confirm mode1 and contextual applied distinct Platt parameters.
        assert resolve_query_calibration(engine.reviewer.cfg, q_m1) == (0.90, -0.80)
        assert resolve_query_calibration(engine.reviewer.cfg, q_ctx) == (1.10, 0.80)

    # Corruption detection in verify_fast_bundle.
    (bundle_dir / "router.safetensors").write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        verify_fast_bundle(bundle_dir, ror_dir)


def test_alignment_columns_raw_cache_and_content_sha_parity(tmp_path: Path) -> None:
    # alignment_columns prioritizes dense_k dense hits, then lex hits, then remaining dense hits.
    ranks = torch.tensor([[32, 0, 32, 1, 10, 32, 32, 32]], dtype=torch.int32)
    lex = torch.tensor([[0, 48, 1, 48, 48, 48, 48, 48]], dtype=torch.int32)
    valid = torch.tensor([[True, True, True, True, True, True, False, False]])
    cols = alignment_columns(ranks, lex, valid, k=4, dense_k=2, lex_cap=48)
    assert cols[0].tolist() == [1, 3, 0, 2]
    all_cols = alignment_columns(ranks, lex, valid, k=16, dense_k=2, lex_cap=48)
    assert all_cols[0].tolist() == list(range(8))

    # content_sha256 matches identically between plain .jsonl and .jsonl.gz.
    raw_bytes = b'{"ror_id": "https://ror.org/021nxhr62"}\n'
    plain_p = tmp_path / "records.jsonl"
    gz_p = tmp_path / "records.jsonl.gz"
    plain_p.write_bytes(raw_bytes)
    with gzip.open(gz_p, "wb") as gz:
        gz.write(raw_bytes)
    assert content_sha256(plain_p) == content_sha256(gz_p)

    # Raw cache round-trip and projected vs raw scorer parity.
    root, ror_dir, lookups_dir, records = _make_mini_registry(tmp_path, with_lookups=True)
    gen = FunderCandidateGenerator(root_dir=str(root), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
    ret_dir = _make_tiny_retriever_dir(tmp_path, hidden_size=32, num_layers=3)
    raw_cache = tmp_path / "raw_cache.safetensors"
    idx_raw = FunderInteractionIndex(
        ret_dir, records, ror_dir, raw_mode=True, cache_path=raw_cache, device="cpu",
        query_max_tokens=64, record_max_tokens=64, query_tokens=16, record_tokens=16, token_layer=8,
    )
    assert raw_cache.is_file()
    idx_raw2 = FunderInteractionIndex(
        ret_dir, records, ror_dir, raw_mode=True, cache_path=raw_cache, device="cpu",
        query_max_tokens=64, record_max_tokens=64, query_tokens=16, record_tokens=16, token_layer=8,
    )
    assert torch.equal(idx_raw.ids, idx_raw2.ids)
    assert torch.allclose(idx_raw.tokens, idx_raw2.tokens)

    scorer = InteractionScorer(feature_count=F_TOTAL, hidden_dim=32, table=idx_raw, align_k=6, align_dense_k=3, lex_cap=12)
    scorer.eval()
    qs = ["[TARGET] name: National Science Foundation"]
    q_enc, d_hits = idx_raw.encode_queries_and_dense_top_k(qs, k=6)
    cands = [[r["ror_id"] for r in records[:8]]]
    p_raw, _, _, _ = idx_raw.score_candidates(q_enc, qs, d_hits, cands, gen, scorer, cap=12)
    scorer.project_records(idx_raw)
    p_proj, _, _, _ = idx_raw.score_candidates(q_enc, qs, d_hits, cands, gen, scorer, cap=12)
    assert np.allclose(p_raw, p_proj, atol=1e-5)


def test_router_protects_high_prob_slots_and_allow_new_records_flag(tmp_path: Path) -> None:
    root, ror_dir, lookups_dir, records = _make_mini_registry(tmp_path, with_lookups=True)
    gen = FunderCandidateGenerator(root_dir=str(root), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
    router = FunderBenefitRouter(policy=FunderPolicy(width=4, short_width=4, extra_prob_keep=0.50))

    # Even when 4 candidates all have p >= 0.50, none of them are evicted by twin insertion.
    pool = [
        "https://ror.org/021nxhr62", "https://ror.org/033jnv181", NIH_UMBRELLA_ROR,
        "https://ror.org/040gcmg81", "https://ror.org/04f525k22",
    ]
    probs = np.array([0.85, 0.70, 0.65, 0.55, 0.05], dtype=np.float32)
    _, _, _, _, [meta] = extract_funder_features_batch(gen, ["[TARGET] name: National Science Foundation"], [pool], [pool], cap=8)
    sl = router.assemble_shortlist(pool, probs, width=4, meta=meta, query_text="[TARGET] name: National Science Foundation", gen=gen)
    assert set(sl) == set(pool[:4])

    # Verify allow_new_records=False rejects modified records while allow_new_records=True warns and passes.
    ret_dir = _make_tiny_retriever_dir(tmp_path, hidden_size=32, num_layers=3)
    set_dir = _make_tiny_set_model_dir(tmp_path, hidden_size=32, num_layers=2)
    card_texts = {r["ror_id"]: format_compact_ror_card(r) for r in records}
    scorer = InteractionScorer(feature_count=F_TOTAL, hidden_dim=32, align_k=6, align_dense_k=3, lex_cap=12)
    scorer_path = tmp_path / "sc.safetensors"
    scorer.save(scorer_path, metadata={"records": content_sha256(ror_dir / "records.jsonl.gz"), "weights": file_sha256(ret_dir / "model.safetensors")})
    teacher = SetMatcher(str(set_dir), record_texts=card_texts, device="cpu", compile=False)
    rev_path = tmp_path / "rv.safetensors"
    save_reviewer(new_reviewer(teacher), rev_path, set_dir, file_sha256(scorer_path))
    rt_path = tmp_path / "rt.safetensors"
    router.save(rt_path, scorer_sha=file_sha256(scorer_path), reviewer_sha=file_sha256(rev_path))
    bdir = package_fast_bundle(
        tmp_path / "bnd", retriever_dir=ret_dir, set_model_dir=set_dir,
        scorer_path=scorer_path, reviewer_path=rev_path, router_path=rt_path,
        records_path=ror_dir / "records.jsonl.gz",
    )
    alt_recs = tmp_path / "alt_records.jsonl"
    alt_recs.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_fast_bundle(bdir, alt_recs, allow_new_records=False)
    m_ok = verify_fast_bundle(bdir, alt_recs, allow_new_records=True)
    assert m_ok["actual_records_sha256"] != m_ok["records_sha256"]
