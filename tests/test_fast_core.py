"""Unit tests for the fast inference core (`candidates`, `fast_encoder`, `fast_features`, `fast_scorer`, `fast_router`, `fast_bundle`)."""
from __future__ import annotations

import gzip, json, math, os, tempfile, unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from sentence_transformers import SentenceTransformer
from sentence_transformers.models import Normalize, Pooling, Transformer as STTransformer
from tokenizers import Tokenizer as HFTokenizer, models, pre_tokenizers, processors
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

from funder_set_point.candidates import (
    BIT_ACTIVE, BIT_COMPANY, BIT_EDU, BIT_FUNDER, BIT_GOV, BIT_HEALTH, BIT_NONPROFIT, FunderCandidateGenerator,
)
from funder_set_point.data_loader import ModeIsolatedCandidateGenerator, format_compact_ror_card, serialize_mode_query
from funder_set_point.fast_bundle import (
    FAST_BUNDLE_SCHEMA, FAST_CACHE_SCHEMA, FunderFastEngine, FunderInteractionIndex,
    content_sha256, ensure_fast_cache, file_sha256, package_fast_bundle, quantize_fast_cache, verify_fast_bundle,
)
from funder_set_point.fast_encoder import _can_use_unpadded_xlmr, _quantize_int8, dequantize_int8, encode_interactions
from funder_set_point.fast_features import (
    EX_ACR_CASE_HIT, EX_ACR_LOWER_HIT, EX_AMBIGUOUS_HIT, EX_AMBIGUOUS_LINEAGES, EX_CC_CONFLICT_WORK,
    EX_CC_MATCH_WORK, EX_EXACT_NORM_FULL, EX_EXACT_NORM_SEG, EX_GRANT_IC_HIT, EX_GRANT_UMBRELLA_HIT,
    EX_IDF_COV, EX_IDF_FULL, EX_INLINE_ID_HIT, EX_IS_COMPOUND, EX_IS_FUNDER_OR_GOV, EX_PLACE_OR_STMT_HIT,
    EX_SCHEME_HIT, EX_SIBLING_HIT, EX_WORK_AFFIL_ROR_HIT, F_EXTRA, F_TOTAL, NIH_UMBRELLA_ROR,
    QueryRoutingMeta, extract_funder_features_batch, parse_serialized_query, reconstruct_sanitized_record,
)
from funder_set_point.fast_router import (
    FAST_REVIEWER_SCHEMA, FunderBenefitRouter, FunderPolicy, new_reviewer, overlay_reviewer_in_place,
    save_reviewer, summarize_router_telemetry,
)
from funder_set_point.fast_scorer import FAST_SCORER_SCHEMA, InteractionScorer, alignment_columns
from funder_set_point.hub_set_model import SetMatcher, SetModel, is_bare_mode1_query, resolve_query_calibration
from funder_set_point.serialize import MODES


def _rec(
    ror_id: str, name: str, *, acronyms: list[str] | None = None, aliases: list[str] | None = None,
    place: tuple[str, str, str, str] = ("Alexandria", "Virginia", "United States", "US"),
    types: list[str] | None = None, status: str = "active", rels: dict | None = None,
) -> dict:
    city, region, country, cc = place
    base_rel = {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []}
    if rels:
        base_rel.update(rels)
    return {
        "ror_id": ror_id, "status": status, "name": name, "acronyms": acronyms or [], "labels": [],
        "aliases": aliases or [], "places": [{"city": city, "region": region, "country": country, "cc": cc}],
        "types": types if types is not None else ["funder", "government"], "relations": base_rel,
    }


def _make_mini_registry(
    tmp_path: Path, *, with_lookups: bool = True, extra_records: list[dict] | None = None,
    withdrawn: dict | None = None, fundref_map: dict | None = None, amb_names: dict | None = None,
) -> tuple[Path, Path, Path, list[dict]]:
    root = tmp_path / "mini_root"
    ror_dir, lookups_dir = root / "data" / "ror_records", root / "data" / "lookups"
    ror_dir.mkdir(parents=True, exist_ok=True)
    if with_lookups:
        lookups_dir.mkdir(parents=True, exist_ok=True)

    records = [
        _rec("https://ror.org/021nxhr62", "National Science Foundation", acronyms=["NSF"], aliases=["US NSF"]),
        _rec("https://ror.org/04f525k22", "National Science Foundation", acronyms=["NSF"], aliases=["NSF Sri Lanka"], place=("Colombo", "Western", "Sri Lanka", "LK")),
        _rec("https://ror.org/033jnv181", "Department of Health and Human Services", acronyms=["HHS"], place=("Washington", "District of Columbia", "United States", "US"), rels={"child": [{"id": NIH_UMBRELLA_ROR, "name": "National Institutes of Health"}]}),
        _rec(NIH_UMBRELLA_ROR, "National Institutes of Health", acronyms=["NIH"], place=("Bethesda", "Maryland", "United States", "US"), rels={"parent": [{"id": "https://ror.org/033jnv181", "name": "Department of Health and Human Services"}], "child": [{"id": "https://ror.org/040gcmg81", "name": "National Cancer Institute"}, {"id": "https://ror.org/00j4k1h63", "name": "National Institute of Environmental Health Sciences"}]}),
        _rec("https://ror.org/040gcmg81", "National Cancer Institute", acronyms=["NCI"], place=("Bethesda", "Maryland", "United States", "US"), types=["funder", "healthcare"], rels={"parent": [{"id": NIH_UMBRELLA_ROR, "name": "National Institutes of Health"}]}),
        _rec("https://ror.org/00j4k1h63", "National Institute of Environmental Health Sciences", acronyms=["NIEHS"], place=("Durham", "North Carolina", "United States", "US"), rels={"parent": [{"id": NIH_UMBRELLA_ROR, "name": "National Institutes of Health"}]}),
        _rec("https://ror.org/001aqnf71", "UK Research and Innovation", acronyms=["UKRI"], place=("Swindon", "England", "United Kingdom", "GB")),
        _rec("https://ror.org/03x94j517", "Medical Research Council", acronyms=["MRC"], place=("London", "England", "United Kingdom", "GB"), types=["funder", "nonprofit"]),
        _rec("https://ror.org/042nb2s44", "Massachusetts Institute of Technology", acronyms=["MIT"], place=("Cambridge", "Massachusetts", "United States", "US"), types=["education"]),
        _rec("https://ror.org/099old001", "Legacy Research Board", acronyms=["LRB"], place=("Berlin", "Berlin", "Germany", "DE"), types=["company"], status="inactive", rels={"successor": [{"id": "https://ror.org/099new002", "name": "Modern Research Board"}]}),
        _rec("https://ror.org/099new002", "Modern Research Board", acronyms=["MRB"], place=("Berlin", "Berlin", "Germany", "DE"), types=["funder"], rels={"predecessor": [{"id": "https://ror.org/099old001", "name": "Legacy Research Board"}]}),
    ] + list(extra_records or [])

    with gzip.open(ror_dir / "records.jsonl.gz", "wt", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    fmap = {"100000001": ["https://ror.org/021nxhr62"], "100000054": ["https://ror.org/040gcmg81"], **(fundref_map or {})}
    for fn, obj in (("withdrawn.json", withdrawn or {}), ("fundref_to_ror.json", fmap), ("isni_to_ror.json", {}), ("grid_to_ror.json", {})):
        (ror_dir / fn).write_text(json.dumps(obj), encoding="utf-8")
    if with_lookups:
        default_amb = {k: {"distinct_ror_ids": ["https://ror.org/021nxhr62", "https://ror.org/04f525k22"]} for k in ("National Science Foundation", "NSF")}
        for fn, obj in (
            ("ambiguous_funder_names_ror.json", {"ambiguous_names": default_amb if amb_names is None else amb_names}),
            ("scheme_to_ror_candidates.json", {"schemes": {"Horizon Program": {"ror_ids": ["https://ror.org/021nxhr62", "https://ror.org/03x94j517"]}}}),
            ("nih_ic_to_ror.json", {"CA": "https://ror.org/040gcmg81", "ES": "https://ror.org/00j4k1h63"}),
            ("ukri_council_to_ror.json", {"MR": "https://ror.org/03x94j517"}),
        ):
            (lookups_dir / fn).write_text(json.dumps(obj), encoding="utf-8")
    return root, ror_dir, lookups_dir, records


def _build_wordlevel_tokenizer(extra_words: list[str] | None = None) -> PreTrainedTokenizerFast:
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    words = (
        "query passage : ; | [ ] ( ) , TARGET SIBLINGS WORK STATEMENT name scheme award title cc affil_ror affil venue id "
        "national science foundation institutes health cancer institute environmental sciences department human services "
        "medical research council massachusetts technology legacy modern board uk innovation nsf nih nci niehs hhs mrc mit "
        "ukri us gb lk de alexandria colombo bethesda london berlin cambridge funded by grant horizon program shared prefix "
        "alpha beta gamma delta"
    ).split() + [f"w{i}" for i in range(60)] + (extra_words or [])
    for w in words:
        vocab.setdefault(w, len(vocab)); vocab.setdefault(w.lower(), len(vocab))
    tok_obj = HFTokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()
    tok_obj.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 1), ("</s>", 2)])
    tok = PreTrainedTokenizerFast(tokenizer_object=tok_obj, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>", cls_token="<s>", sep_token="</s>")
    tok.padding_side = "right"
    return tok


def _make_tiny_retriever_dir(tmp_path: Path, *, hidden_size: int = 32, num_layers: int = 3) -> Path:
    torch.manual_seed(42)
    tok = _build_wordlevel_tokenizer()
    cfg = XLMRobertaConfig(vocab_size=len(tok), hidden_size=hidden_size, num_hidden_layers=num_layers, num_attention_heads=4, intermediate_size=hidden_size * 2, max_position_embeddings=192, pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    base_dir, ret_dir = tmp_path / "tiny_xlmr_base", tmp_path / "tiny_retriever"
    XLMRobertaModel(cfg).save_pretrained(base_dir); tok.save_pretrained(base_dir)
    SentenceTransformer(modules=[STTransformer(str(base_dir), max_seq_length=128), Pooling(hidden_size, pooling_mode_mean_tokens=True), Normalize()]).save(str(ret_dir))
    (ret_dir / "retriever_config.json").write_text(json.dumps({"relation_cap": 6, "max_other_names": 10, "record_length": 128, "query_length": 384}), encoding="utf-8")
    return ret_dir


def _make_tiny_set_model_dir(tmp_path: Path, *, hidden_size: int = 32, num_layers: int = 2) -> Path:
    torch.manual_seed(77)
    tok, set_dir = _build_wordlevel_tokenizer(), tmp_path / "tiny_set_model"
    set_dir.mkdir(parents=True, exist_ok=True)
    cfg = BertConfig(vocab_size=len(tok), hidden_size=hidden_size, num_hidden_layers=num_layers, num_attention_heads=4, intermediate_size=hidden_size * 2, max_position_embeddings=512, pad_token_id=tok.pad_token_id)
    BertModel(cfg).save_pretrained(set_dir, safe_serialization=True); tok.save_pretrained(set_dir)
    head = torch.nn.Linear(hidden_size, 1)
    save_file({"weight": head.weight.detach().float().contiguous(), "bias": head.bias.detach().float().contiguous()}, str(set_dir / "head.safetensors"))
    (set_dir / "set_model_config.json").write_text(json.dumps({"query_max_tokens": 64, "card_max_tokens": 32, "max_tokens": 480, "threshold": 0.5, "calibration": {"a": 1.0, "b": 0.0}, "calibration_by_mode": {"mode1": {"a": 1.0, "b": 0.0}, "contextual": {"a": 1.0, "b": 0.0}}}), encoding="utf-8")
    return set_dir


class TestFastCore(unittest.TestCase):
    def test_candidates_lineage_type_homonym_and_csr_indices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp_path = Path(tmp_s)
            root, ror_dir, lookups_dir, records = _make_mini_registry(tmp_path, with_lookups=True)
            gen = FunderCandidateGenerator(root_dir=str(root), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
            n = len(records)

            self.assertEqual((gen.lineage_comp_id.shape, gen.lineage_comp_id.dtype), ((n,), np.int32))
            self.assertEqual((gen.primary_norm_id.shape, gen.primary_norm_id.dtype), ((n,), np.int32))
            self.assertEqual((gen.type_mask.shape, gen.type_mask.dtype), ((n,), np.uint16))

            nsf_us, nsf_lk = gen.idx_by_id["https://ror.org/021nxhr62"], gen.idx_by_id["https://ror.org/04f525k22"]
            self.assertEqual(gen.primary_norm_id[nsf_us], gen.primary_norm_id[nsf_lk])
            self.assertGreaterEqual(gen.primary_norm_id[nsf_us], 0)
            self.assertNotEqual(gen.lineage_comp_id[nsf_us], gen.lineage_comp_id[nsf_lk])

            hhs, nih = gen.idx_by_id["https://ror.org/033jnv181"], gen.idx_by_id[NIH_UMBRELLA_ROR]
            nci, niehs = gen.idx_by_id["https://ror.org/040gcmg81"], gen.idx_by_id["https://ror.org/00j4k1h63"]
            self.assertEqual(len({gen.lineage_comp_id[i] for i in (hhs, nih, nci, niehs)}), 1)
            self.assertEqual(gen.parent_idx_of[nih], (hhs,))
            self.assertEqual(set(gen.child_idx_of[nih]), {nci, niehs})
            self.assertEqual(gen.parent_idx_of[nci], (nih,))

            old_b, new_b = gen.idx_by_id["https://ror.org/099old001"], gen.idx_by_id["https://ror.org/099new002"]
            self.assertEqual(gen.lineage_comp_id[old_b], gen.lineage_comp_id[new_b])

            self.assertEqual(gen.type_mask[nsf_us], BIT_FUNDER | BIT_GOV | BIT_ACTIVE)
            self.assertEqual(gen.type_mask[nci], BIT_FUNDER | BIT_HEALTH | BIT_ACTIVE)
            self.assertEqual(gen.type_mask[gen.idx_by_id["https://ror.org/03x94j517"]], BIT_FUNDER | BIT_NONPROFIT | BIT_ACTIVE)
            self.assertEqual(gen.type_mask[gen.idx_by_id["https://ror.org/042nb2s44"]], BIT_EDU | BIT_ACTIVE)
            self.assertEqual(gen.type_mask[old_b], BIT_COMPANY)

            self.assertEqual(gen.ambiguous_name_rors["national science foundation"], (nsf_us, nsf_lk))
            self.assertEqual(gen.ambiguous_name_rors["nsf"], (nsf_us, nsf_lk))

            self.assertEqual((gen.rec_var_offsets.shape, gen.rec_var_offsets.dtype), ((n + 1,), np.int32))
            self.assertEqual((gen.rec_var_ids.shape, gen.rec_var_ids.dtype), ((len(gen.variants),), np.int32))
            for rec_i in range(n):
                v_slice = gen.rec_var_ids[gen.rec_var_offsets[rec_i]:gen.rec_var_offsets[rec_i + 1]]
                self.assertEqual(v_slice.tolist(), [vi for vi, (r_i, _) in enumerate(gen.variants) if r_i == rec_i])

            rec = {"assertions": [{"assertion_idx": 0, "funder_name": "National Science Foundation", "asserted_funder_ids": [], "funding_scheme": [], "award_ids": [], "award_title": []}], "work_context": {"affiliation_countries": ["US"]}}
            cands = gen.generate_candidates(rec, 0, cap=8)
            self.assertEqual(cands[0]["ror_id"], "https://ror.org/021nxhr62")
            self.assertIn("https://ror.org/04f525k22", [c["ror_id"] for c in cands])

            root_nol, ror_dir_nol, _, _ = _make_mini_registry(tmp_path / "nol", with_lookups=False)
            self.assertEqual(FunderCandidateGenerator(root_dir=str(root_nol), records_dir=str(ror_dir_nol)).ambiguous_name_rors, {})

    def test_encode_interactions_device_guard_and_int8_quant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            ret_dir = _make_tiny_retriever_dir(Path(tmp_s), hidden_size=32, num_layers=3)
            st = SentenceTransformer(str(ret_dir), device="cpu")
            st.eval()

            # CPU weights with target CUDA device must never enable unpadded FA2 path.
            st_fp16_cpu = SentenceTransformer(str(ret_dir), device="cpu").to(dtype=torch.float16)
            with (
                mock.patch("torch.cuda.is_available", return_value=True),
                mock.patch("torch.cuda.get_device_capability", return_value=(9, 0)),
                mock.patch("funder_set_point.fast_encoder._get_flash_varlen_qkvpacked", return_value=lambda *a, **kw: None),
            ):
                self.assertFalse(_can_use_unpadded_xlmr(st_fp16_cpu, torch.device("cuda:0"), packed=True))

            shared_prefix = " ".join(f"w{i}" for i in range(24))
            text_a = shared_prefix + " " + " ".join(["alpha", "beta"] * 10)
            text_b = shared_prefix + " " + " ".join(["gamma", "delta"] * 10)

            pooled, slots, vectors, token_ids, contextual = encode_interactions(
                st, [text_a, text_b], "query: ", max_length=64, batch_size=4, token_limit=16, token_layer=8
            )
            self.assertEqual((tuple(pooled.shape), tuple(slots.shape), tuple(vectors.shape)), ((2, 32), (2, 4, 32), (2, 16, 128)))
            self.assertEqual((tuple(token_ids.shape), token_ids.dtype, tuple(contextual.shape)), ((2, 16), torch.int32, (2, 16, 32)))

            st.max_seq_length = 64
            ref = st.encode(["query: " + text_a, "query: " + text_b], convert_to_tensor=True, normalize_embeddings=True)
            self.assertGreater(float((pooled * ref).sum(dim=-1).min()), 0.9999)
            self.assertFalse(torch.allclose(pooled[0], pooled[1], atol=1e-4))
            self.assertFalse(torch.allclose(slots[0, 3], slots[1, 3], atol=1e-4))
            self.assertTrue(torch.equal(token_ids[0], token_ids[1]))

            _, _, vec_s, ids_s, ctx_s = encode_interactions(st, ["nsf"], "query: ", max_length=64, token_limit=16, token_layer=8)
            self.assertGreaterEqual(int(ids_s[0, 0]), 0)
            self.assertTrue(bool((ids_s[0, 1:] == -1).all()))
            self.assertTrue(bool(torch.all(vec_s[0, 1:] == 0)))
            self.assertTrue(bool(torch.all(ctx_s[0, 1:] == 0)))

            empty_out = encode_interactions(st, [], "passage: ", max_length=64, token_limit=16, token_layer=8)
            self.assertEqual([tuple(t.shape) for t in empty_out], [(0, 32), (0, 4, 32), (0, 16, 128), (0, 16), (0, 16, 32)])

            q, sc = _quantize_int8(vec_s, valid_mask=ids_s >= 0)
            dq = dequantize_int8(q, sc, torch.float32)
            self.assertEqual((q.dtype, sc.dtype), (torch.int8, torch.float16))
            self.assertTrue(bool(torch.all(dq[0, 1:] == 0)))
            self.assertGreater(float((torch.nn.functional.normalize(dq[0, 0], dim=-1) * vec_s[0, 0]).sum()), 0.999)

    def test_parse_serialized_query_reconstruct_and_is_bare_mode1(self) -> None:
        self.assertTrue(is_bare_mode1_query("National Science Foundation"))
        self.assertTrue(is_bare_mode1_query("[TARGET] name: National Science Foundation"))
        for q_non_m1 in ("[TARGET] scheme: Horizon 2020", "[TARGET] award: 12345", "[TARGET] title: Quantum Gravity", "[TARGET] id: fundref:100000001", "[TARGET] name: NSF ; scheme: Horizon 2020", "[TARGET] name: NSF [WORK] cc: US"):
            self.assertFalse(is_bare_mode1_query(q_non_m1), q_non_m1)

        with tempfile.TemporaryDirectory() as tmp_s:
            root, ror_dir, lookups_dir, _ = _make_mini_registry(Path(tmp_s), with_lookups=True)
            record = {
                "record_id": "rec:1", "funding_statement": "Supported by National Science Foundation and [WORK] note in text.",
                "assertions": [
                    {"assertion_idx": 0, "funder_name": "National Cancer Institute", "asserted_funder_ids": [{"type": "fundref", "id": "100000054", "asserted_by": "publisher"}], "funding_scheme": ["Horizon Program"], "award_ids": ["R01CA123456", "MR/P012345/1"], "award_title": ["Genomics of Cancer"], "is_trainable_focal": True},
                    {"assertion_idx": 1, "funder_name": "National Science Foundation", "asserted_funder_ids": [{"type": "fundref", "id": "100000001", "asserted_by": "publisher"}], "funding_scheme": [], "award_ids": [], "award_title": [], "is_trainable_focal": False},
                ],
                "work_context": {"affiliation_countries": ["US", "GB"], "affiliation_rors": ["https://ror.org/042nb2s44"], "affiliation_strings": ["Massachusetts Institute of Technology"], "venue": "Nature", "language": "en", "resource_type": "article", "title": "Sample Study"},
            }
            micg = ModeIsolatedCandidateGenerator(root_dir=str(root), blocked_fundrefs=frozenset(), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
            for mode in MODES:
                q = serialize_mode_query(record, 0, mode)
                self.assertIsNotNone(q)
                parsed = parse_serialized_query(q)
                self.assertEqual((parsed.mode, parsed.mode_idx, parsed.funder_name), (mode, MODES.index(mode), "National Cancer Institute"))
                if mode == "funder_string":
                    self.assertEqual((parsed.schemes, parsed.awards, parsed.sibling_ids, parsed.work_ccs, parsed.statement), ((), (), (), frozenset(), ""))
                    self.assertAlmostEqual(parsed.target_char_frac, 1.0)
                if mode != "funder_string":
                    self.assertEqual((parsed.schemes, parsed.awards, parsed.titles), (("Horizon Program",), ("R01CA123456", "MR/P012345/1"), ("Genomics of Cancer",)))
                if mode in ("assertion_set", "work_metadata", "statement_and_assertions"):
                    self.assertTrue(any("100000001" in sid for sid in parsed.sibling_ids))
                if mode in ("work_metadata", "statement_and_assertions"):
                    self.assertEqual((parsed.work_ccs, parsed.work_affil_rors, parsed.work_venue), (frozenset({"US", "GB"}), ("https://ror.org/042nb2s44",), "Nature"))
                    self.assertTrue(0.0 < parsed.target_char_frac < 1.0)
                if mode == "statement_and_assertions":
                    self.assertIn("[WORK] note in text.", parsed.statement)
                san_rec, san_idx = reconstruct_sanitized_record(parsed)
                self.assertEqual(san_idx, 0)
                self.assertIn("https://ror.org/040gcmg81", micg.generate_lexical_and_heuristic_candidates(san_rec, 0, parsed.mode, cap=12, sanitized=(san_rec, 0)))

            bare = parse_serialized_query("National Science Foundation")
            self.assertEqual((bare.mode, bare.funder_name, bare.target_char_frac), ("funder_string", "National Science Foundation", 1.0))

    def test_extract_features_signals_permutation_and_tied_gate_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp_path = Path(tmp_s)
            root, ror_dir, lookups_dir, records = _make_mini_registry(tmp_path, with_lookups=True)
            gen = FunderCandidateGenerator(root_dir=str(root), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
            ret_dir = _make_tiny_retriever_dir(tmp_path, hidden_size=32, num_layers=3)
            index = FunderInteractionIndex(ret_dir, records, ror_dir, raw_mode=True, device="cpu", query_max_tokens=64, record_max_tokens=64, query_tokens=16, record_tokens=16, token_layer=8)
            scorer = InteractionScorer(feature_count=F_TOTAL, hidden_dim=32, table=index, align_k=6, align_dense_k=3, lex_cap=12).eval()

            q_rich = (
                "[TARGET] name: National Cancer Institute, NIEHS, NIH 10.13039/100000054 ; scheme: Horizon Program ; award: R01CA123456, MR/P012345/1 "
                "[SIBLINGS] name: NSF ; id: fundref:100000001 "
                "[WORK] cc: US ; affil_ror: https://ror.org/042nb2s44 ; affil: Cambridge "
                "[STATEMENT] Funded by Medical Research Council in London."
            )
            q_hom = "[TARGET] name: National Science Foundation"
            all_rors = [r["ror_id"] for r in records]
            dense_lists, cands_orig = [all_rors[:6], all_rors[:6]], [all_rors[:10], all_rors[:10]]

            c_idx, d_rk, l_rk, ex, metas = extract_funder_features_batch(gen, [q_rich, q_hom], dense_lists, cands_orig, cap=12)
            self.assertEqual((c_idx.shape, ex.shape), ((2, 12), (2, 12, F_EXTRA)))
            self.assertTrue(metas[0].force_wide and metas[0].is_compound and metas[1].force_wide and metas[1].is_bare_mode1)

            slot = {rid: i for i, rid in enumerate(cands_orig[0])}
            for rid, col, expected in (
                ("https://ror.org/040gcmg81", EX_EXACT_NORM_SEG, 1.0), ("https://ror.org/00j4k1h63", EX_ACR_CASE_HIT, 1.0),
                (NIH_UMBRELLA_ROR, EX_GRANT_UMBRELLA_HIT, 1.0), ("https://ror.org/040gcmg81", EX_GRANT_IC_HIT, 1.0),
                ("https://ror.org/040gcmg81", EX_INLINE_ID_HIT, 1.0), ("https://ror.org/03x94j517", EX_SCHEME_HIT, 1.0),
                ("https://ror.org/03x94j517", EX_GRANT_IC_HIT, 1.0), ("https://ror.org/042nb2s44", EX_WORK_AFFIL_ROR_HIT, 1.0),
                ("https://ror.org/021nxhr62", EX_CC_MATCH_WORK, 1.0), ("https://ror.org/04f525k22", EX_CC_CONFLICT_WORK, 1.0),
                ("https://ror.org/03x94j517", EX_PLACE_OR_STMT_HIT, 1.0), ("https://ror.org/021nxhr62", EX_SIBLING_HIT, 1.0),
                ("https://ror.org/021nxhr62", EX_IS_FUNDER_OR_GOV, 1.0), ("https://ror.org/042nb2s44", EX_IS_FUNDER_OR_GOV, 0.0),
            ):
                self.assertEqual(ex[0, slot[rid], col], expected, (rid, col))
            self.assertEqual((ex[0, 0, 4], ex[0, 0, EX_IS_COMPOUND]), (1.0, 1.0))
            self.assertEqual((ex[1, slot["https://ror.org/021nxhr62"], EX_EXACT_NORM_FULL], ex[1, slot["https://ror.org/021nxhr62"], EX_AMBIGUOUS_HIT]), (1.0, 1.0))
            self.assertAlmostEqual(float(ex[1, slot["https://ror.org/021nxhr62"], EX_AMBIGUOUS_LINEAGES]), math.log1p(2), places=5)
            self.assertGreaterEqual(float(ex[1, slot["https://ror.org/021nxhr62"], EX_IDF_COV]), 0.999)
            self.assertEqual(ex[1, slot["https://ror.org/021nxhr62"], EX_IDF_FULL], 1.0)
            self.assertTrue(bool(np.all(ex[:, 10:, :] == 0.0)))

            perm = [7, 2, 9, 0, 5, 1, 8, 3, 6, 4]
            cands_perm = [[c[i] for i in perm] for c in cands_orig]
            c_idx_p, d_rk_p, l_rk_p, ex_p, _ = extract_funder_features_batch(gen, [q_rich, q_hom], dense_lists, cands_perm, cap=12)
            self.assertTrue(np.array_equal(c_idx_p[:, :10], c_idx[:, perm]))
            self.assertTrue(np.array_equal(d_rk_p[:, :10], d_rk[:, perm]))
            self.assertTrue(np.array_equal(l_rk_p[:, :10], l_rk[:, perm]))
            self.assertTrue(np.allclose(ex_p[:, :10, :], ex[:, perm, :], atol=1e-6))

            q_enc, _ = index.encode_queries_and_dense_top_k([q_rich, q_hom], k=6)
            batch_a, _ = index.build_aligned_inputs(q_enc, [q_rich, q_hom], dense_lists, cands_orig, gen, cap=12)
            batch_b, _ = index.build_aligned_inputs(q_enc, [q_rich, q_hom], dense_lists, cands_perm, gen, cap=12)
            self.assertTrue(torch.allclose(batch_b.features[:, :10, :], batch_a.features[:, perm, :], atol=1e-5))

            p_a, r_a = scorer.score(index.slots, batch_a, risk=True)
            p_b, r_b = scorer.score(index.slots, batch_b, risk=True)
            self.assertTrue(torch.allclose(p_b[:, :10], p_a[:, perm], atol=1e-5))
            self.assertTrue(torch.allclose(r_b, r_a, atol=1e-5))

            # Exact tied logits must produce strictly permutation-invariant gate_inputs and risk.
            tied_z = torch.zeros_like(p_a)
            self.assertTrue(torch.allclose(scorer.gate_inputs(batch_a, tied_z), scorer.gate_inputs(batch_b, tied_z), atol=1e-6))
            _, r_tie_a = scorer.decisions(batch_a, tied_z, risk=True)
            _, r_tie_b = scorer.decisions(batch_b, tied_z, risk=True)
            self.assertTrue(torch.allclose(r_tie_a, r_tie_b, atol=1e-6))

    def test_acronym_false_wide_routing_and_blocked_fundrefs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp_path = Path(tmp_s)
            root = tmp_path / "acr_root"
            ror_dir, lookups_dir = root / "data" / "ror_records", root / "data" / "lookups"
            ror_dir.mkdir(parents=True, exist_ok=True)
            lookups_dir.mkdir(parents=True, exist_ok=True)

            # Unique "National Science Foundation" plus multi-lineage distractors whose acronyms are common English words!
            nsfc_ror = "https://ror.org/01h0zpd94"
            records = [
                _rec("https://ror.org/021nxhr62", "National Science Foundation", acronyms=["NSF"]),
                _rec("https://ror.org/04f525k22", "Nanjing Steel Factory", acronyms=["NSF"], place=("Nanjing", "Jiangsu", "China", "CN")),
                _rec("https://ror.org/011sci001", "Society for Computation in Europe", acronyms=["SCIENCE"], place=("Paris", "Ile-de-France", "France", "FR")),
                _rec("https://ror.org/011sci002", "Scientific Consortium of North America", acronyms=["SCIENCE"], place=("Toronto", "Ontario", "Canada", "CA")),
                _rec("https://ror.org/011fnd001", "Foundation Network One", acronyms=["FOUNDATION"], place=("Rome", "Lazio", "Italy", "IT")),
                _rec("https://ror.org/011fnd002", "Foundation Network Two", acronyms=["FOUNDATION"], place=("Madrid", "Madrid", "Spain", "ES")),
                _rec("https://ror.org/011moe001", "Ministry of Education", acronyms=["MOE"], place=("Beijing", "Beijing", "China", "CN")),
                _rec("https://ror.org/011moe002", "Ministry of Education", acronyms=["MOE"], place=("Tokyo", "Tokyo", "Japan", "JP")),
                _rec("https://ror.org/011abc001", "Alpha Bio Center", acronyms=["ABC"], place=("Boston", "Massachusetts", "United States", "US")),
                _rec("https://ror.org/011abc002", "Applied Botany Consortium", acronyms=["ABC"], place=("Sydney", "NSW", "Australia", "AU")),
                _rec(nsfc_ror, "National Natural Science Foundation of China", acronyms=["NSFC"], place=("Beijing", "Beijing", "China", "CN")),
            ]
            with gzip.open(ror_dir / "records.jsonl.gz", "wt", encoding="utf-8") as f:
                f.writelines(json.dumps(rec) + "\n" for rec in records)
            for fn, obj in (("withdrawn.json", {}), ("fundref_to_ror.json", {"501100001809": [nsfc_ror]}), ("isni_to_ror.json", {}), ("grid_to_ror.json", {})):
                (ror_dir / fn).write_text(json.dumps(obj), encoding="utf-8")
            (lookups_dir / "ambiguous_funder_names_ror.json").write_text(json.dumps({"ambiguous_names": {"Ministry of Education": {"distinct_ror_ids": ["https://ror.org/011moe001", "https://ror.org/011moe002"]}}}), encoding="utf-8")
            for fn in ("scheme_to_ror_candidates.json", "nih_ic_to_ror.json", "ukri_council_to_ror.json"):
                (lookups_dir / fn).write_text("{}", encoding="utf-8")

            gen = FunderCandidateGenerator(root_dir=str(root), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
            router = FunderBenefitRouter(policy=FunderPolicy())
            clean_pool = ["https://ror.org/021nxhr62", "https://ror.org/011sci001", "https://ror.org/011sci002", "https://ror.org/011fnd001", "https://ror.org/011fnd002"]
            full_pool = [r["ror_id"] for r in records]
            abc_one_lin = ["https://ror.org/011abc001", "https://ror.org/021nxhr62", "https://ror.org/011sci001"]
            abc_two_lin = ["https://ror.org/011abc001", "https://ror.org/011abc002", "https://ror.org/021nxhr62"]

            qs = [
                "[TARGET] name: National Science Foundation", "[TARGET] name: National Science Foundation ; title: NSF SCIENCE Funding Study",
                "[TARGET] name: NSF", "[TARGET] name: nsf", "[TARGET] name: Ministry of Education",
                "[TARGET] name: ABC [WORK] cc: US", "[TARGET] name: ABC [WORK] cc: US",
            ]
            pools = [clean_pool, clean_pool, full_pool, full_pool, full_pool, abc_one_lin, abc_two_lin]
            _, _, _, ex, metas = extract_funder_features_batch(gen, qs, pools, pools, cap=12)

            # "National Science Foundation" (3 common English words) stays force_wide=False -> M=4!
            self.assertEqual([m.force_wide for m in metas], [False, False, True, True, True, False, True])
            self.assertEqual(ex[0, 1, EX_ACR_CASE_HIT], 0.0)
            self.assertEqual(ex[0, 1, EX_ACR_LOWER_HIT], 0.0)
            self.assertEqual(ex[1, 1, EX_ACR_CASE_HIT], 0.0)  # title acronym SCIENCE not scanned
            self.assertEqual(ex[3, 0, EX_ACR_LOWER_HIT], 1.0)  # single-token "nsf" matches acr_lower

            probs = np.zeros((len(qs), 12), dtype=np.float32)
            probs[:, 0] = 0.95
            probs[:, 1] = 0.02
            valid = np.zeros((len(qs), 12), dtype=bool)
            for i, p_i in enumerate(pools):
                valid[i, :len(p_i)] = True
            self.assertEqual(router.choose_widths(probs, valid, metas).tolist(), [4, 4, 8, 8, 8, 4, 8])

            # Blocked FundRef ID must not resolve inline or sibling IDs to NSFC.
            q_blk = "[TARGET] name: Provincial Fund 10.13039/501100001809 [SIBLINGS] name: Sib ; id: fundref:501100001809"
            pool_blk = [nsfc_ror, "https://ror.org/021nxhr62"]
            _, _, _, ex_unblk, _ = extract_funder_features_batch(gen, [q_blk], [pool_blk], [pool_blk], cap=4)
            self.assertEqual((ex_unblk[0, 0, EX_INLINE_ID_HIT], ex_unblk[0, 0, EX_SIBLING_HIT]), (1.0, 1.0))
            for blk_set in (frozenset({"501100001809"}), frozenset({"10.13039/501100001809"})):
                _, _, _, ex_blk, _ = extract_funder_features_batch(gen, [q_blk], [pool_blk], [pool_blk], cap=4, blocked_fundrefs=blk_set)
                self.assertEqual((ex_blk[0, 0, EX_INLINE_ID_HIT], ex_blk[0, 0, EX_SIBLING_HIT]), (0.0, 0.0))

    def test_aligned_inputs_cpu_offload_matches_resident_forward_and_grads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp_path = Path(tmp_s)
            root, ror_dir, lookups_dir, records = _make_mini_registry(tmp_path, with_lookups=True)
            gen = FunderCandidateGenerator(root_dir=str(root), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
            ret_dir = _make_tiny_retriever_dir(tmp_path, hidden_size=32, num_layers=3)
            index = FunderInteractionIndex(ret_dir, records, ror_dir, raw_mode=True, device="cpu", query_max_tokens=64, record_max_tokens=64, query_tokens=16, record_tokens=16, token_layer=8)
            queries = ["[TARGET] name: National Science Foundation", "[TARGET] name: National Cancer Institute"]
            q_enc, dense_top = index.encode_queries_and_dense_top_k(queries, k=6)
            cands = [[r["ror_id"] for r in records[:8]], [r["ror_id"] for r in records[:8]]]

            b_res, _ = index.build_aligned_inputs(q_enc, queries, dense_top, cands, gen, cap=10, offload_tokens_cpu=False)
            b_cpu, _ = index.build_aligned_inputs(q_enc, queries, dense_top, cands, gen, cap=10, offload_tokens_cpu=True)
            self.assertEqual(b_cpu.tokens.device.type, "cpu")
            self.assertFalse(b_cpu.tokens.is_pinned())

            ix_t = torch.tensor([1, 0], dtype=torch.long)
            sel_res, sel_cpu = b_res.select(ix_t), b_cpu.select(ix_t)

            torch.manual_seed(11)
            s1 = InteractionScorer(feature_count=F_TOTAL, hidden_dim=32, table=index, align_k=6, align_dense_k=3, lex_cap=10).train()
            s2 = InteractionScorer(feature_count=F_TOTAL, hidden_dim=32, table=index, align_k=6, align_dense_k=3, lex_cap=10).train()
            s2.load_state_dict(s1.state_dict())

            z1, z2 = s1(index.slots, sel_res), s2(index.slots, sel_cpu)
            self.assertTrue(torch.allclose(z1, z2, atol=1e-6))
            target = torch.zeros_like(z1)
            target[:, 0] = 1.0
            torch.nn.functional.binary_cross_entropy_with_logits(z1, target).backward()
            torch.nn.functional.binary_cross_entropy_with_logits(z2, target).backward()
            for (n1, p1), (n2, p2) in zip(s1.model.named_parameters(), s2.model.named_parameters(), strict=True):
                self.assertEqual(n1, n2)
                self.assertTrue(p1.grad is not None and p2.grad is not None and torch.allclose(p1.grad, p2.grad, atol=1e-6))

    def test_router_widths_twin_topup_compound_target_lex_and_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp_path = Path(tmp_s)
            extra = [
                _rec("https://ror.org/055nsf003", "National Science Foundation", acronyms=["NSF"], place=("Accra", "Greater Accra", "Ghana", "GH")),
            ]
            root, ror_dir, lookups_dir, records = _make_mini_registry(
                tmp_path, with_lookups=True, extra_records=extra,
                amb_names={
                    "National Science Foundation": {"distinct_ror_ids": ["https://ror.org/021nxhr62", "https://ror.org/04f525k22", "https://ror.org/055nsf003"]},
                    "NSF": {"distinct_ror_ids": ["https://ror.org/021nxhr62", "https://ror.org/04f525k22", "https://ror.org/055nsf003"]},
                },
            )
            gen = FunderCandidateGenerator(root_dir=str(root), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
            router = FunderBenefitRouter(
                policy=FunderPolicy(), calibration={"a": 0.7, "b": -0.1},
                calibration_by_mode={"mode1": {"a": 0.71, "b": -0.05}, "contextual": {"a": 0.65, "b": -0.19}},
            )

            m_plain = QueryRoutingMeta(False, True, False, (0, 0, 0, 0), (0, 1, 2, 3), (True, False, False, False))
            m_wide = QueryRoutingMeta(True, True, False, (1, 1, 0, 0), (0, 1, 2, 3), (True, True, False, False))
            probs = np.array([[0.999, 0.001, 0.0, 0.0], [0.001, 0.0, 0.0, 0.0], [0.80, 0.15, 0.02, 0.01], [0.99, 0.001, 0.0, 0.0]], dtype=np.float32)
            self.assertEqual(router.choose_widths(probs, np.ones_like(probs, dtype=bool), [m_plain, m_plain, m_plain, m_wide]).tolist(), [4, 4, 8, 8])

            all_rors = [r["ror_id"] for r in records]
            cands_clean = [r["ror_id"] for r in records if r["ror_id"] not in ("https://ror.org/04f525k22", "https://ror.org/055nsf003")]
            q_cases = [
                "[TARGET] name: Massachusetts Institute of Technology", "[TARGET] name: National Science Foundation",
                "[TARGET] name: NSF", "[TARGET] name: Horizon Program", "[TARGET] name: NIEHS, NIH",
                "[TARGET] name: Massachusetts Institute of Technology [STATEMENT] Funded by MIT.",
            ]
            pools = [cands_clean, all_rors, all_rors, all_rors, all_rors, cands_clean]
            _, _, _, _, metas = extract_funder_features_batch(gen, q_cases, pools, pools, cap=12)
            self.assertEqual([m.force_wide for m in metas], [False, True, True, True, True, True])

            # 2-twin top-up on M=8: top0 + 1 twin already in top 8 + 2nd distinct-lineage twin at #10 -> both twins retained!
            hom_a, hom_b, hom_c = "https://ror.org/021nxhr62", "https://ror.org/04f525k22", "https://ror.org/055nsf003"
            distractors = ["https://ror.org/033jnv181", NIH_UMBRELLA_ROR, "https://ror.org/040gcmg81", "https://ror.org/00j4k1h63", "https://ror.org/001aqnf71", "https://ror.org/03x94j517", "https://ror.org/042nb2s44"]
            pool_topup = [hom_a, distractors[0], hom_b, *distractors[1:], hom_c]
            probs_topup = np.array([0.40, 0.09, 0.085, 0.08, 0.075, 0.07, 0.065, 0.06, 0.05, 0.02], dtype=np.float32)
            _, _, _, _, [meta_topup] = extract_funder_features_batch(gen, ["[TARGET] name: National Science Foundation"], [pool_topup], [pool_topup], cap=12)
            sl_m8 = router.assemble_shortlist(pool_topup, probs_topup, width=8, meta=meta_topup, query_text="[TARGET] name: National Science Foundation", gen=gen)
            self.assertEqual(len(sl_m8), 8)
            self.assertTrue({hom_a, hom_b, hom_c}.issubset(set(sl_m8)))

            # Under M=4 when twin B ranks #7 behind 5 distractors, 1 twin is retained.
            pool_m4 = [hom_a, *distractors[:5], hom_b]
            probs_m4 = np.array([0.40, 0.09, 0.085, 0.08, 0.07, 0.06, 0.05], dtype=np.float32)
            _, _, _, _, [meta_m4] = extract_funder_features_batch(gen, ["[TARGET] name: National Science Foundation"], [pool_m4], [pool_m4], cap=12)
            sl_m4 = router.assemble_shortlist(pool_m4, probs_m4, width=4, meta=meta_m4, query_text="[TARGET] name: National Science Foundation", gen=gen)
            self.assertEqual(len(sl_m4), 4)
            self.assertTrue({hom_a, hom_b}.issubset(set(sl_m4)))

            # Compound parent/child swap when missing vs no extra swap when a grounded relative is already selected.
            pool_comp = [NIH_UMBRELLA_ROR, "https://ror.org/00j4k1h63", "https://ror.org/001aqnf71", "https://ror.org/03x94j517", "https://ror.org/040gcmg81"]
            probs_comp_has = np.array([0.75, 0.45, 0.30, 0.25, 0.04], dtype=np.float32)
            q_comp = "[TARGET] name: NIH, NIEHS, NCI"
            _, _, _, _, [meta_comp_has] = extract_funder_features_batch(gen, [q_comp], [pool_comp], [pool_comp], cap=8)
            sl_has = router.assemble_shortlist(pool_comp, probs_comp_has, width=4, meta=meta_comp_has, query_text=q_comp, gen=gen)
            self.assertEqual(set(sl_has), set(pool_comp[:4]))  # NIEHS already selected -> NCI NOT swapped into slot 4!

            # Target-only cand_lex_hit: [WORK] affil_ror, grant umbrella, and [STATEMENT] do NOT qualify as grounded compound relatives.
            q_affil = "[TARGET] name: National Cancer Institute, Medical Research Council ; award: R01CA123456 [WORK] affil_ror: https://ror.org/01cwqze88 [STATEMENT] Funded by National Institutes of Health."
            pool_affil = ["https://ror.org/040gcmg81", "https://ror.org/03x94j517", "https://ror.org/001aqnf71", "https://ror.org/042nb2s44", NIH_UMBRELLA_ROR]
            probs_affil = np.array([0.75, 0.60, 0.20, 0.15, 0.05], dtype=np.float32)
            _, _, _, _, [meta_affil] = extract_funder_features_batch(gen, [q_affil], [pool_affil], [pool_affil], cap=8)
            self.assertFalse(meta_affil.cand_lex_hit[4])  # NIH hit only via affil_ror / gumb_h / statement
            sl_affil = router.assemble_shortlist(pool_affil, probs_affil, width=4, meta=meta_affil, query_text=q_affil, gen=gen)
            self.assertNotIn(NIH_UMBRELLA_ROR, sl_affil)

            # High-prob slots (>= 0.50) are never evicted by twin insertion.
            pool_hi = [hom_a, "https://ror.org/033jnv181", NIH_UMBRELLA_ROR, "https://ror.org/040gcmg81", hom_b]
            probs_hi = np.array([0.85, 0.70, 0.65, 0.55, 0.05], dtype=np.float32)
            _, _, _, _, [meta_hi] = extract_funder_features_batch(gen, ["[TARGET] name: National Science Foundation"], [pool_hi], [pool_hi], cap=8)
            self.assertEqual(set(router.assemble_shortlist(pool_hi, probs_hi, width=4, meta=meta_hi, query_text="[TARGET] name: National Science Foundation", gen=gen)), set(pool_hi[:4]))

            # Router save/load SHA verification and summarize_router_telemetry helper.
            r_path = tmp_path / "router.safetensors"
            router.save(r_path, scorer_sha="a" * 64, reviewer_sha="b" * 64)
            loaded = FunderBenefitRouter.load(r_path, scorer_sha="a" * 64, reviewer_sha="b" * 64)
            self.assertEqual((loaded.policy, loaded.calibration, loaded.calibration_by_mode), (router.policy, router.calibration, router.calibration_by_mode))
            with self.assertRaises(ValueError):
                FunderBenefitRouter.load(r_path, scorer_sha="c" * 64, reviewer_sha="b" * 64)

            telem = summarize_router_telemetry([4, 4, 8, 8], [4, 4, 8, 6], 2.0)
            self.assertEqual((telem["n_queries"], telem["m4_queries"], telem["m8_queries"], telem["m4_fraction"], telem["mean_shortlist_width"], telem["queries_per_second"]), (4, 2, 2, 0.5, 5.5, 2.0))
            self.assertEqual(summarize_router_telemetry([], [], 0.0)["n_queries"], 0)
            with self.assertRaises(ValueError):
                summarize_router_telemetry([4, 8], [4], 1.0)

    def test_bundle_lifecycle_quantize_corrupt_traversal_unknown_withdrawn_and_cap_gt_48(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp_path = Path(tmp_s)
            withdrawn = {"https://ror.org/099with00": "https://ror.org/099new002", "https://ror.org/099dead00": None}
            root, ror_dir, lookups_dir, records = _make_mini_registry(tmp_path, with_lookups=True, withdrawn=withdrawn)
            gen = FunderCandidateGenerator(root_dir=str(root), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
            ret_dir = _make_tiny_retriever_dir(tmp_path, hidden_size=32, num_layers=3)
            set_dir = _make_tiny_set_model_dir(tmp_path, hidden_size=32, num_layers=2)
            card_texts = {r["ror_id"]: format_compact_ror_card(r) for r in records}

            scorer = InteractionScorer(feature_count=F_TOTAL, hidden_dim=32, align_k=6, align_dense_k=3, lex_cap=12)
            scorer_path = tmp_path / "scorer.safetensors"
            scorer.save(scorer_path, metadata={"records": content_sha256(ror_dir / "records.jsonl.gz"), "weights": file_sha256(ret_dir / "model.safetensors"), "query_max_tokens": 64, "record_max_tokens": 64, "query_tokens": 16, "record_tokens": 16})
            loaded_scorer, s_meta = InteractionScorer.load(scorer_path, device="cpu")
            self.assertEqual((s_meta["schema"], int(s_meta["hidden_dim"]), loaded_scorer.feature_count), (FAST_SCORER_SCHEMA, 32, F_TOTAL))

            teacher = SetMatcher(str(set_dir), record_texts=card_texts, device="cpu", compile=False)
            student = new_reviewer(teacher, freeze_embeddings=True)
            self.assertIsInstance(student, SetModel)
            for name, param in student.named_parameters():
                self.assertEqual(param.requires_grad, not name.startswith("enc.embeddings."))
            with torch.no_grad():
                student.head.bias.fill_(1.25)
                student.head.weight.mul_(0.5)

            reviewer_path = tmp_path / "reviewer.safetensors"
            scorer_sha = file_sha256(scorer_path)
            save_reviewer(student, reviewer_path, set_dir, scorer_sha)
            with safe_open(str(reviewer_path), framework="pt", device="cpu") as rf:
                self.assertEqual((rf.metadata() or {})["schema"], FAST_REVIEWER_SCHEMA)
                self.assertTrue(all(not k.startswith("enc.embeddings.") for k in rf.keys()))
                self.assertEqual(rf.get_tensor("head.bias").dtype, torch.float32)
                self.assertEqual(rf.get_tensor(next(k for k in rf.keys() if k.startswith("enc."))).dtype, torch.bfloat16)

            cal_global = {"a": 0.70, "b": -0.10}
            cal_by_mode = {"mode1": {"a": 0.90, "b": -0.80}, "contextual": {"a": 1.10, "b": 0.80}}
            router_path = tmp_path / "router.safetensors"
            FunderBenefitRouter(policy=FunderPolicy(width=6, short_width=4, short_below=0.10), calibration=cal_global, calibration_by_mode=cal_by_mode).save(
                router_path, scorer_sha=scorer_sha, reviewer_sha=file_sha256(reviewer_path)
            )
            orig_model_obj = teacher.model
            overlay_reviewer_in_place(teacher, reviewer_path, set_model_dir=set_dir, scorer_sha=scorer_sha, calibration=cal_global, calibration_by_mode=cal_by_mode, threshold=0.5)
            self.assertIs(teacher.model, orig_model_obj)
            self.assertAlmostEqual(float(teacher.model.head.bias.item()), 1.25, places=5)
            self.assertEqual(teacher.cfg["calibration_by_mode"], cal_by_mode)

            # Atomic clean staging removes pre-existing stale files from out_dir.
            bundle_dir = tmp_path / "fast_bundle"
            bundle_dir.mkdir()
            (bundle_dir / "stale_junk.txt").write_text("stale", encoding="utf-8")
            package_fast_bundle(bundle_dir, retriever_dir=ret_dir, set_model_dir=set_dir, scorer_path=scorer_path, reviewer_path=reviewer_path, router_path=router_path, records_path=ror_dir / "records.jsonl.gz")
            self.assertFalse((bundle_dir / "stale_junk.txt").exists())
            manifest = verify_fast_bundle(bundle_dir, ror_dir, allow_new_records=False)
            self.assertEqual((manifest["schema"], manifest["actual_records_sha256"]), (FAST_BUNDLE_SCHEMA, manifest["records_sha256"]))
            self.assertNotIn("stale_junk.txt", manifest["sha256"])

            # Prewarm fp32 cache, then quantize offline with quantize_fast_cache (zero E5 calls!).
            cache_fp, cache_q, cache_q_direct = tmp_path / "fast_fp.safetensors", tmp_path / "fast_q.safetensors", tmp_path / "fast_q_dir.safetensors"
            self.assertTrue(ensure_fast_cache(bundle_dir, ror_dir, cache_fp, quantize_index=False, device="cpu"))
            self.assertTrue(ensure_fast_cache(bundle_dir, ror_dir, cache_q_direct, quantize_index=True, device="cpu"))
            with mock.patch("sentence_transformers.SentenceTransformer", side_effect=AssertionError("must not load E5")):
                quantize_fast_cache(cache_fp, cache_q)
                self.assertFalse(ensure_fast_cache(bundle_dir, ror_dir, cache_fp, quantize_index=False, device="cpu"))
                self.assertFalse(ensure_fast_cache(bundle_dir, ror_dir, cache_q, quantize_index=True, device="cpu"))
            with safe_open(str(cache_q), framework="pt", device="cpu") as qf, safe_open(str(cache_q_direct), framework="pt", device="cpu") as qd:
                self.assertEqual((qf.metadata() or {})["schema"], FAST_CACHE_SCHEMA)
                self.assertNotIn("e5_packed", qf.metadata() or {})
                self.assertEqual((qf.get_tensor("vec").dtype, qf.get_tensor("projected_tokens").dtype), (torch.int8, torch.int8))
                self.assertTrue(torch.equal(qf.get_tensor("vec"), qd.get_tensor("vec")))
                self.assertTrue(torch.equal(qf.get_tensor("projected_tokens"), qd.get_tensor("projected_tokens")))
            with self.assertRaises(ValueError):
                quantize_fast_cache(cache_q, tmp_path / "re_q.safetensors")

            # Corrupt fast_cache auto-rebuilds cleanly instead of crashing.
            corrupt_cache = tmp_path / "corrupt.safetensors"
            corrupt_cache.write_bytes(b"truncated-not-safetensors")
            self.assertTrue(ensure_fast_cache(bundle_dir, ror_dir, corrupt_cache, quantize_index=False, device="cpu"))
            self.assertFalse(ensure_fast_cache(bundle_dir, ror_dir, corrupt_cache, quantize_index=False, device="cpu"))

            # End-to-end FunderFastEngine scoring (both caches), dual Platt, sub-batch parity, backfill, unknown/withdrawn, cap > 48!
            for cache_p, q_flag in ((cache_fp, False), (cache_q, True)):
                engine = FunderFastEngine.from_pretrained(
                    bundle_dir, records=records, records_dir=ror_dir, card_texts=card_texts,
                    gen=gen, device="cpu", fast_cache=cache_p, quantize_index=q_flag, compile_reviewer=False,
                    blocked_fundrefs=frozenset({"100000054"}),
                )
                self.assertEqual(engine.blocked_fundrefs, frozenset({"100000054"}))
                q_m1, q_ctx = "[TARGET] name: National Science Foundation", "[TARGET] name: National Science Foundation [WORK] cc: US"
                q_enc, dense_hits = engine.encode_and_retrieve([q_m1, q_ctx], k=32)
                cands_all = [[r["ror_id"] for r in records[:10]], [r["ror_id"] for r in records[:10]]]
                out_compact = engine.score_precomputed_pools([q_m1, q_ctx], dense_hits, cands_all, query_enc=q_enc, return_full_48=False)
                out_full = engine.score_precomputed_pools([q_m1, q_ctx], dense_hits, cands_all, query_enc=q_enc, return_full_48=True)
                out_sb1 = engine.score_precomputed_pools([q_m1, q_ctx], [[], []], cands_all, return_full_48=True, sub_batch_size=1)
                for rc, rf, rsb in zip(out_compact, out_full, out_sb1, strict=True):
                    self.assertEqual((rc["ror_ids"], rc["probabilities"], rc["shortlist"], rc["width"]), (rf["ror_ids"], rf["probabilities"], rf["shortlist"], rf["width"]))
                    self.assertEqual((rf["shortlist"], rf["full_logits"]), (rsb["shortlist"], rsb["full_logits"]))
                    self.assertTrue(np.allclose(rf["full_probs"], rsb["full_probs"], atol=1e-3))
                    self.assertIn(rc["width"], (4, 6))
                    self.assertNotIn("full_probs", rc)
                    self.assertEqual((len(rf["full_probs"]), len(rf["full_logits"])), (10, 10))
                for q_text, rf in zip((q_m1, q_ctx), out_full, strict=True):
                    a_exp, b_exp = resolve_query_calibration(engine.reviewer.cfg, q_text)
                    sl_set = set(rf["shortlist"])
                    for rid, p_val, z_val in zip(cands_all[0], rf["full_probs"], rf["full_logits"], strict=True):
                        self.assertTrue(math.isfinite(p_val) and math.isfinite(z_val))
                        if rid in sl_set:
                            self.assertAlmostEqual(p_val, round(1.0 / (1.0 + math.exp(-max(-80.0, min(80.0, a_exp * z_val + b_exp)))), 6), places=6)
                        else:
                            self.assertTrue(p_val < 0.5 and z_val == -6.0)

            # Unknown & withdrawn ROR IDs do not raise KeyError; cap > 48 scores candidates past slot 47!
            pool_dirty = ["https://ror.org/000000bad", "https://ror.org/099dead00", "https://ror.org/099with00", "https://ror.org/021nxhr62", "https://ror.org/099new002"]
            pool_all_bad = ["https://ror.org/000000bad", "https://ror.org/099dead00"]
            pool_wide52 = [f"https://ror.org/0000bad{k:02d}" for k in range(51)] + ["https://ror.org/021nxhr62"]
            dirty_out = engine.score_precomputed_pools(
                ["[TARGET] name: Modern Research Board", "[TARGET] name: Unknown", "[TARGET] name: National Science Foundation"],
                [[], [], []], [pool_dirty, pool_all_bad, pool_wide52], return_full_48=True,
            )
            self.assertEqual(set(dirty_out[0]["shortlist"]), {"https://ror.org/099new002", "https://ror.org/021nxhr62"})
            self.assertEqual((dirty_out[0]["full_probs"][0], dirty_out[0]["full_probs"][1]), (0.0, 0.0))
            self.assertEqual(dirty_out[0]["full_probs"][2], dirty_out[0]["full_probs"][4])  # withdrawn maps to canonical successor score
            self.assertEqual((dirty_out[1]["ror_ids"], dirty_out[1]["shortlist"], dirty_out[1]["full_probs"]), ([], [], [0.0, 0.0]))
            self.assertEqual(dirty_out[2]["shortlist"], ["https://ror.org/021nxhr62"])  # slot 51 (>47) scored and reviewed!
            self.assertGreater(dirty_out[2]["full_probs"][51], 0.0)

            # Custom width-0 bypass policy uses Stage 1.5 probabilities consistently in full_probs.
            bypass_eng = FunderFastEngine(index=engine.index, scorer=engine.scorer, router=FunderBenefitRouter(policy=FunderPolicy(bypass_top_above=0.0, short_below=1.0)), reviewer=engine.reviewer, gen=gen, manifest=manifest)
            bp_out = bypass_eng.score_precomputed_pools(["[TARGET] name: Massachusetts Institute of Technology"], [[]], [["https://ror.org/042nb2s44", "https://ror.org/000000bad"]], return_full_48=True)
            self.assertEqual((bp_out[0]["width"], bp_out[0]["shortlist"], bp_out[0]["full_probs"][1], bp_out[0]["full_logits"][1]), (0, [], 0.0, -6.0))
            self.assertGreater(bp_out[0]["full_probs"][0], 0.0)

            # verify_fast_bundle rejects path traversal, absolute paths, escaping symlinks, and modified records/files.
            alt_recs = tmp_path / "alt_records.jsonl"
            alt_recs.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_fast_bundle(bundle_dir, alt_recs, allow_new_records=False)
            self.assertNotEqual(verify_fast_bundle(bundle_dir, alt_recs, allow_new_records=True)["actual_records_sha256"], manifest["records_sha256"])

            outside = tmp_path / "outside_secret.txt"
            outside.write_text("secret", encoding="utf-8")
            outside_sha, m_path = file_sha256(outside), bundle_dir / "manifest.json"
            orig_m = m_path.read_text(encoding="utf-8")
            sym_escape = bundle_dir / "escape_link.txt"
            os.symlink(outside, sym_escape)
            for bad_rel in ("../outside_secret.txt", str(outside), "escape_link.txt"):
                m_bad = json.loads(orig_m)
                m_bad["sha256"][bad_rel] = outside_sha
                m_path.write_text(json.dumps(m_bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    verify_fast_bundle(bundle_dir, ror_dir)
            sym_escape.unlink(); m_path.write_text(orig_m, encoding="utf-8")

            (bundle_dir / "router.safetensors").write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                verify_fast_bundle(bundle_dir, ror_dir)

    def test_alignment_columns_raw_cache_corrupt_rebuild_and_content_sha_parity(self) -> None:
        ranks = torch.tensor([[32, 0, 32, 1, 10, 32, 32, 32]], dtype=torch.int32)
        lex = torch.tensor([[0, 48, 1, 48, 48, 48, 48, 48]], dtype=torch.int32)
        valid = torch.tensor([[True, True, True, True, True, True, False, False]])
        self.assertEqual(alignment_columns(ranks, lex, valid, k=4, dense_k=2, lex_cap=48)[0].tolist(), [1, 3, 0, 2])
        self.assertEqual(alignment_columns(ranks, lex, valid, k=16, dense_k=2, lex_cap=48)[0].tolist(), list(range(8)))

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp_path = Path(tmp_s)
            raw_bytes = b'{"ror_id": "https://ror.org/021nxhr62"}\n'
            plain_p, gz_p = tmp_path / "records.jsonl", tmp_path / "records.jsonl.gz"
            plain_p.write_bytes(raw_bytes)
            with gzip.open(gz_p, "wb") as gz:
                gz.write(raw_bytes)
            self.assertEqual(content_sha256(plain_p), content_sha256(gz_p))

            root, ror_dir, lookups_dir, records = _make_mini_registry(tmp_path, with_lookups=True)
            gen = FunderCandidateGenerator(root_dir=str(root), records_dir=str(ror_dir), lookups_dir=str(lookups_dir))
            ret_dir = _make_tiny_retriever_dir(tmp_path, hidden_size=32, num_layers=3)
            raw_cache = tmp_path / "raw_cache.safetensors"
            idx_raw = FunderInteractionIndex(ret_dir, records, ror_dir, raw_mode=True, cache_path=raw_cache, device="cpu", query_max_tokens=64, record_max_tokens=64, query_tokens=16, record_tokens=16, token_layer=8)
            self.assertTrue(raw_cache.is_file())
            idx_raw2 = FunderInteractionIndex(ret_dir, records, ror_dir, raw_mode=True, cache_path=raw_cache, device="cpu", query_max_tokens=64, record_max_tokens=64, query_tokens=16, record_tokens=16, token_layer=8)
            self.assertTrue(torch.equal(idx_raw.ids, idx_raw2.ids) and torch.allclose(idx_raw.tokens, idx_raw2.tokens))

            # Corrupt raw cache rebuilds automatically without crashing.
            raw_cache.write_bytes(b"corrupt")
            idx_rebuilt = FunderInteractionIndex(ret_dir, records, ror_dir, raw_mode=True, cache_path=raw_cache, device="cpu", query_max_tokens=64, record_max_tokens=64, query_tokens=16, record_tokens=16, token_layer=8)
            self.assertTrue(torch.equal(idx_raw.ids, idx_rebuilt.ids))

            scorer = InteractionScorer(feature_count=F_TOTAL, hidden_dim=32, table=idx_raw, align_k=6, align_dense_k=3, lex_cap=12).eval()
            qs = ["[TARGET] name: National Science Foundation"]
            q_enc, d_hits = idx_raw.encode_queries_and_dense_top_k(qs, k=6)
            cands = [[r["ror_id"] for r in records[:8]]]
            p_raw, _, _, _ = idx_raw.score_candidates(q_enc, qs, d_hits, cands, gen, scorer, cap=12)
            scorer.project_records(idx_raw)
            p_proj, _, _, _ = idx_raw.score_candidates(q_enc, qs, d_hits, cands, gen, scorer, cap=12)
            self.assertTrue(np.allclose(p_raw, p_proj, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
