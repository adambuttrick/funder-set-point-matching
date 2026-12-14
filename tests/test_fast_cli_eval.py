"""End-to-end tests for opt-in --fast CLI, evaluate_scorecard, wild_eval, job wiring, benchmark, and docs."""
from __future__ import annotations

import contextlib
import gzip
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from sentence_transformers import SentenceTransformer
from sentence_transformers.models import Normalize, Pooling, Transformer as STTransformer
from tokenizers import Tokenizer as HFTokenizer, models, pre_tokenizers, processors
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

from funder_set_point import compare_models, evaluate_scorecard, fast_bundle, hub_set_model, match, wild_eval
from funder_set_point.data_loader import format_compact_ror_card, serialize_mode_query
from funder_set_point.fast_bundle import (
    FAST_CACHE_SCHEMA,
    content_sha256,
    file_sha256,
    package_fast_bundle,
)
from funder_set_point.fast_features import F_TOTAL, NIH_UMBRELLA_ROR
from funder_set_point.fast_router import FunderBenefitRouter, FunderPolicy, new_reviewer, save_reviewer
from funder_set_point.fast_scorer import InteractionScorer
from funder_set_point.hub_set_model import SetMatcher

ROOT_DIR = Path(__file__).resolve().parents[1]
JOBS_DIR = ROOT_DIR / "jobs"
SCRIPTS_DIR = ROOT_DIR / "scripts"


def _write_gz_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as gz:
        for row in rows:
            gz.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _build_wordlevel_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    words = [
        "query", "passage", ":", ";", "|", "[", "]", "(", ")", ",", "TARGET", "SIBLINGS", "WORK", "STATEMENT",
        "name", "scheme", "award", "title", "cc", "affil_ror", "affil", "venue", "id",
        "national", "science", "foundation", "institutes", "health", "cancer", "institute",
        "environmental", "sciences", "department", "human", "services", "medical", "research",
        "council", "massachusetts", "technology", "zhejiang", "natural", "china", "beijing",
        "provincial", "horizon", "program", "nsf", "nih", "nci", "niehs", "hhs", "mrc", "mit",
        "ukri", "us", "gb", "lk", "cn", "alexandria", "colombo", "bethesda", "london", "cambridge",
        "funded", "by", "grant", "unseen", "agency", "global", "unknown", "board",
    ]
    for w in words:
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


def _make_mini_dataset_and_bundle(base: Path) -> dict:
    """Create a real self-contained mini ROR dataset, retriever, set model, and packaged fast bundle on CPU."""
    root = base / "dataset"
    ror_dir = root / "data" / "ror_records"
    lookups_dir = root / "data" / "lookups"
    ror_dir.mkdir(parents=True, exist_ok=True)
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
            "ror_id": NIH_UMBRELLA_ROR,
            "status": "active",
            "name": "National Institutes of Health",
            "acronyms": ["NIH"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Bethesda", "region": "Maryland", "country": "United States", "cc": "US"}],
            "types": ["funder", "government"],
            "relations": {
                "parent": [],
                "child": [{"id": "https://ror.org/040gcmg81", "name": "National Cancer Institute"}],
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
            "ror_id": "https://ror.org/04aqat463",
            "status": "active",
            "name": "Natural Science Foundation of Zhejiang Province",
            "acronyms": ["ZJNSF"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Hangzhou", "region": "Zhejiang", "country": "China", "cc": "CN"}],
            "types": ["funder", "government"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/01h0zpd94",
            "status": "active",
            "name": "National Natural Science Foundation of China",
            "acronyms": ["NSFC"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Beijing", "region": "Beijing", "country": "China", "cc": "CN"}],
            "types": ["funder", "government"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/09unseen1",
            "status": "active",
            "name": "Global Unseen Agency",
            "acronyms": ["GUA"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "London", "region": "England", "country": "United Kingdom", "cc": "GB"}],
            "types": ["funder"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
    ]

    _write_gz_jsonl(ror_dir / "records.jsonl.gz", records)
    _write_json(ror_dir / "withdrawn.json", {})
    _write_json(ror_dir / "fundref_to_ror.json", {"100000001": ["https://ror.org/021nxhr62"]})
    _write_json(ror_dir / "isni_to_ror.json", {})
    _write_json(ror_dir / "grid_to_ror.json", {})

    _write_json(
        lookups_dir / "ambiguous_funder_names_ror.json",
        {
            "ambiguous_names": {
                "National Science Foundation": {
                    "distinct_ror_ids": ["https://ror.org/021nxhr62", "https://ror.org/04f525k22"]
                },
                "NSF": {
                    "distinct_ror_ids": ["https://ror.org/021nxhr62", "https://ror.org/04f525k22"]
                },
            }
        },
    )
    _write_json(
        lookups_dir / "scheme_to_ror_candidates.json",
        {"schemes": {"Horizon Program": {"ror_ids": ["https://ror.org/021nxhr62", "https://ror.org/03x94j517"]}}},
    )
    _write_json(lookups_dir / "nih_ic_to_ror.json", {"CA": "https://ror.org/040gcmg81"})
    _write_json(lookups_dir / "ukri_council_to_ror.json", {"MR": "https://ror.org/03x94j517"})
    _write_json(lookups_dir / "china_provincial_nsf_ror_review.json", {"blocked_fundrefs": []})

    tok = _build_wordlevel_tokenizer()
    hidden = 32

    torch.manual_seed(42)
    xlmr_cfg = XLMRobertaConfig(
        vocab_size=len(tok),
        hidden_size=hidden,
        num_hidden_layers=3,
        num_attention_heads=4,
        intermediate_size=hidden * 2,
        max_position_embeddings=192,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    xlmr_base = base / "xlmr_base"
    XLMRobertaModel(xlmr_cfg).save_pretrained(xlmr_base)
    tok.save_pretrained(xlmr_base)
    st = SentenceTransformer(
        modules=[STTransformer(str(xlmr_base), max_seq_length=128), Pooling(hidden, pooling_mode_mean_tokens=True), Normalize()]
    )
    ret_dir = base / "tiny_retriever"
    st.save(str(ret_dir))
    _write_json(ret_dir / "retriever_config.json", {"relation_cap": 6, "max_other_names": 10, "record_length": 128, "query_length": 384})

    torch.manual_seed(77)
    bert_cfg = BertConfig(
        vocab_size=len(tok),
        hidden_size=hidden,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=hidden * 2,
        max_position_embeddings=512,
        pad_token_id=tok.pad_token_id,
    )
    set_dir = base / "tiny_set_model"
    set_dir.mkdir(parents=True, exist_ok=True)
    BertModel(bert_cfg).save_pretrained(set_dir, safe_serialization=True)
    tok.save_pretrained(set_dir)
    head = torch.nn.Linear(hidden, 1)
    save_file({"weight": head.weight.detach().float().contiguous(), "bias": head.bias.detach().float().contiguous()}, str(set_dir / "head.safetensors"))
    _write_json(
        set_dir / "set_model_config.json",
        {
            "query_max_tokens": 64,
            "card_max_tokens": 32,
            "max_tokens": 480,
            "threshold": 0.5,
            "calibration": {"a": 1.0, "b": 0.0},
            "calibration_by_mode": {"mode1": {"a": 0.9, "b": -0.1}, "contextual": {"a": 1.1, "b": 0.1}},
        },
    )

    card_texts = {r["ror_id"]: format_compact_ror_card(r) for r in records}
    scorer = InteractionScorer(feature_count=F_TOTAL, hidden_dim=hidden, align_k=6, align_dense_k=3, lex_cap=12)
    scorer_path = base / "scorer.safetensors"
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
    teacher = SetMatcher(str(set_dir), record_texts=card_texts, device="cpu", compile=False)
    student = new_reviewer(teacher, freeze_embeddings=True)
    with torch.no_grad():
        student.head.bias.fill_(0.4)
    reviewer_path = base / "reviewer.safetensors"
    scorer_sha = file_sha256(scorer_path)
    save_reviewer(student, reviewer_path, set_dir, scorer_sha)

    router_path = base / "router.safetensors"
    FunderBenefitRouter(
        policy=FunderPolicy(width=8, short_width=4, short_below=0.10),
        calibration={"a": 0.80, "b": -0.05},
        calibration_by_mode={"mode1": {"a": 0.85, "b": -0.15}, "contextual": {"a": 1.05, "b": 0.15}},
    ).save(router_path, scorer_sha=scorer_sha, reviewer_sha=file_sha256(reviewer_path))

    bundle_dir = base / "fast_bundle"
    package_fast_bundle(
        bundle_dir,
        retriever_dir=ret_dir,
        set_model_dir=set_dir,
        scorer_path=scorer_path,
        reviewer_path=reviewer_path,
        router_path=router_path,
        records_path=ror_dir / "records.jsonl.gz",
    )

    return {
        "root": root,
        "ror_dir": ror_dir,
        "lookups_dir": lookups_dir,
        "records": records,
        "card_texts": card_texts,
        "ret_dir": ret_dir,
        "set_dir": set_dir,
        "bundle_dir": bundle_dir,
    }


def _load_job_module(name: str):
    spec = importlib.util.spec_from_file_location(f"fast_cli_test_{name}", JOBS_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestFastCliEvalAndOps(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="funder_fast_cli_eval_")
        cls.base = Path(cls._tmp.name)
        cls.env = _make_mini_dataset_and_bundle(cls.base)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_funder_matcher_default_vs_fast_all_modes_and_single_e5_pass(self) -> None:
        env = self.env
        inputs = [
            "National Science Foundation",
            {"id": "m2", "name": "National Cancer Institute", "scheme": ["Horizon Program"], "award_ids": ["R01CA123456"]},
            {"id": "m3", "name": "National Science Foundation", "siblings": ["National Institutes of Health"]},
            {"id": "m4_pre", "text": "[TARGET] name: National Science Foundation [WORK] cc: US"},
            {
                "record_id": "w_m5",
                "funding_statement": "Supported by Medical Research Council in London.",
                "work_context": {"affiliation_countries": ["GB"], "affiliation_rors": ["https://ror.org/042nb2s44"]},
                "assertions": [
                    {"assertion_idx": 0, "funder_name": "Medical Research Council", "award_ids": ["MR/P012345/1"]},
                    {"assertion_idx": 1, "funder_name": "NIH, National Cancer Institute"},
                ],
            },
            {"id": "blank", "text": ""},
        ]

        # Default path (fast=False) keeps exact legacy behavior with fast_engine=None.
        with match.FunderMatcher(
            records_dir=str(env["ror_dir"]),
            lookups_dir=str(env["lookups_dir"]),
            retriever=str(env["ret_dir"]),
            set_model=str(env["set_dir"]),
            device="cpu",
            compile=False,
        ) as m_full:
            self.assertFalse(m_full.fast)
            self.assertIsNone(m_full.fast_engine)
            full_res = m_full.match(inputs, batch_size=4)
            self.assertEqual(len(full_res), 7)
            self.assertEqual(full_res[-1], [])

        # Opt-in fast path (fast_model implies fast=True) never instantiates _DenseRetriever or duplicate SetMatcher.
        cache_fp = self.base / "matcher_cache_fp.safetensors"
        cache_q = self.base / "matcher_cache_int8.safetensors"
        for cache_path, quant_flag in ((cache_fp, False), (cache_q, True)):
            with (
                mock.patch.object(match, "_DenseRetriever", side_effect=AssertionError("must not load _DenseRetriever in fast mode")),
                match.FunderMatcher(
                    records_dir=str(env["ror_dir"]),
                    lookups_dir=str(env["lookups_dir"]),
                    fast_model=str(env["bundle_dir"]),
                    fast_cache=str(cache_path),
                    quantize_index=quant_flag,
                    device="cpu",
                    compile=False,
                ) as m_fast,
            ):
                self.assertTrue(m_fast.fast)
                self.assertIsNotNone(m_fast.fast_engine)
                self.assertIs(m_fast.set_model, m_fast.fast_engine.reviewer)
                self.assertIs(m_fast.retriever._engine, m_fast.fast_engine)

                orig_enc = fast_bundle.encode_interactions
                enc_calls = []

                def _spy_enc(*args, **kwargs):
                    enc_calls.append(len(args[1]))
                    return orig_enc(*args, **kwargs)

                with mock.patch.object(fast_bundle, "encode_interactions", side_effect=_spy_enc):
                    fast_res = m_fast.match(inputs, batch_size=4)

                # E5 encodes queries exactly ONCE (never re-encoded in score_precomputed_pools).
                self.assertEqual(len(enc_calls), 1)
                self.assertEqual(len(fast_res), 7)
                self.assertEqual(fast_res[-1], [])
                for row in fast_res:
                    for rid, prob in row:
                        self.assertIn(rid, env["card_texts"])
                        self.assertGreaterEqual(prob, 0.5)
                        self.assertLessEqual(prob, 1.0)
            self.assertTrue(cache_path.is_file())

    def test_cli_fast_cache_prewarm_and_run_dedup_cache_parity(self) -> None:
        env = self.env
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cache_fp = tmp / "prewarm_fp.safetensors"
            cache_q = tmp / "prewarm_int8.safetensors"

            # Cold fast-cache build returns 0 and reports built.
            buf_cold = io.StringIO()
            with contextlib.redirect_stderr(buf_cold):
                rc_cold = match.main([
                    "fast-cache",
                    "--records", str(env["ror_dir"]),
                    "--fast-model", str(env["bundle_dir"]),
                    "--fast-cache", str(cache_fp),
                    "--device", "cpu",
                ])
            self.assertEqual(rc_cold, 0)
            self.assertTrue(cache_fp.is_file())
            self.assertIn("built", buf_cold.getvalue())

            # Warm fast-cache re-run returns 0 and hits metadata cache on CPU without loading SentenceTransformer.
            buf_warm = io.StringIO()
            with (
                mock.patch("sentence_transformers.SentenceTransformer", side_effect=AssertionError("must not load ST on warm hit")),
                contextlib.redirect_stderr(buf_warm),
            ):
                rc_warm = match.main([
                    "fast-cache",
                    "--records", str(env["ror_dir"]),
                    "--fast-model", str(env["bundle_dir"]),
                    "--fast-cache", str(cache_fp),
                    "--device", "cpu",
                ])
            self.assertEqual(rc_warm, 0)
            self.assertIn("warm-hit", buf_warm.getvalue())

            # Quantized fast-cache cold + warm round-trip.
            self.assertEqual(
                match.main([
                    "fast-cache",
                    "--records", str(env["ror_dir"]),
                    "--fast-model", str(env["bundle_dir"]),
                    "--fast-cache", str(cache_q),
                    "--quantize-index",
                    "--device", "cpu",
                ]),
                0,
            )
            with safe_open(str(cache_q), framework="pt", device="cpu") as cf:
                self.assertEqual((cf.metadata() or {}).get("schema"), FAST_CACHE_SCHEMA)
                self.assertEqual(cf.get_tensor("vec").dtype, torch.int8)

            # Error guards: fast-cache requires --fast-cache; --fast/--fast-model rejected with answer and candidates modes.
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                match.main(["fast-cache", "--records", str(env["ror_dir"]), "--fast-model", str(env["bundle_dir"])])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                match.main(["answer", "--fast", "--input", str(tmp / "x.jsonl"), "--out", str(tmp / "y.jsonl")])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                match.main(["candidates", "--fast", "--input", str(tmp / "x.jsonl"), "--out", str(tmp / "y.jsonl")])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                match.main(["candidates", "--fast-model", str(env["bundle_dir"]), "--input", str(tmp / "x.jsonl"), "--out", str(tmp / "y.jsonl")])

            # Multi-chunk CLI match run --fast with cross-chunk --dedup-cache parity vs --dedup-cache 0.
            in_jsonl = tmp / "queries.jsonl"
            rows = [
                {"id": "q0", "text": "National Science Foundation"},
                {"id": "q1", "text": "Medical Research Council"},
                {"id": "q2", "text": "National Cancer Institute"},
                # Chunk 2 repeats q0, q1, q2 completely -> must hit dedup cache!
                {"id": "q3", "text": "National Science Foundation"},
                {"id": "q4", "text": "Medical Research Council"},
                {"id": "q5", "text": "National Cancer Institute"},
                # Chunk 3 mixes a repeated Mode 1 query with a Mode 4 canonical work.
                {"id": "q6", "text": "National Science Foundation"},
                {
                    "record_id": "w_ctx",
                    "work_context": {"affiliation_countries": ["US"]},
                    "assertions": [{"assertion_idx": 0, "funder_name": "National Science Foundation"}],
                },
            ]
            in_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

            out_cached = tmp / "out_cached.jsonl"
            out_nocache = tmp / "out_nocache.jsonl"

            orig_encode = fast_bundle.FunderFastEngine.encode_and_retrieve
            encoded_counts = []

            def _spy_e_and_r(self_eng, q_texts, *args, **kwargs):
                encoded_counts.append(len(q_texts))
                return orig_encode(self_eng, q_texts, *args, **kwargs)

            with mock.patch.object(fast_bundle.FunderFastEngine, "encode_and_retrieve", _spy_e_and_r):
                rc_c = match.main([
                    "run",
                    "--fast",
                    "--fast-model", str(env["bundle_dir"]),
                    "--fast-cache", str(cache_fp),
                    "--records", str(env["ror_dir"]),
                    "--lookups", str(env["lookups_dir"]),
                    "--input", str(in_jsonl),
                    "--out", str(out_cached),
                    "--chunk-size", "3",
                    "--dedup-cache", "100",
                    "--no-compile",
                    "--device", "cpu",
                ])
            self.assertEqual(rc_c, 0)
            # Chunk 1 encodes 3 unique queries, chunk 2 hits cache (0 encoded), chunk 3 encodes 1 new work query = 4 total!
            self.assertEqual(sum(encoded_counts), 4)

            rc_nc = match.main([
                "run",
                "--fast",
                "--fast-model", str(env["bundle_dir"]),
                "--fast-cache", str(cache_fp),
                "--records", str(env["ror_dir"]),
                "--lookups", str(env["lookups_dir"]),
                "--input", str(in_jsonl),
                "--out", str(out_nocache),
                "--chunk-size", "3",
                "--dedup-cache", "0",
                "--no-compile",
                "--device", "cpu",
            ])
            self.assertEqual(rc_nc, 0)

            cached_rows = [json.loads(line) for line in out_cached.read_text(encoding="utf-8").splitlines() if line.strip()]
            nocache_rows = [json.loads(line) for line in out_nocache.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(cached_rows, nocache_rows)
            self.assertEqual([r["id"] for r in cached_rows], ["q0", "q1", "q2", "q3", "q4", "q5", "q6", "w_ctx:0"])

    def test_evaluate_scorecard_fast_and_compare_models_end_to_end(self) -> None:
        env = self.env
        all_rors = [r["ror_id"] for r in env["records"]]
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            eval_root = tmp / "eval_root"
            # Symlink ror_records and lookups into eval_root/data.
            (eval_root / "data").mkdir(parents=True)
            os.symlink(env["ror_dir"], eval_root / "data" / "ror_records")
            os.symlink(env["lookups_dir"], eval_root / "data" / "lookups")
            splits_dir = eval_root / "data" / "splits"
            bench_dir = eval_root / "data" / "benchmarks"
            cand_dir = tmp / "candidates"
            cand_dir.mkdir(parents=True)

            # Build split works + focals covering bare homonym, multi-ROR parent-child, China NIL, bare scheme, unseen org.
            def _make_split(prefix: str, unseen: bool = False):
                works = [
                    {
                        "record_id": f"{prefix}:0",
                        "work_context": {"affiliation_countries": ["US"]},
                        "funding_statement": "Supported by National Science Foundation.",
                        "assertions": [{"assertion_idx": 0, "funder_name": "National Science Foundation", "ror_labels": {"decision_class": "positive_single"}}],
                    },
                    {
                        "record_id": f"{prefix}:1",
                        "work_context": {"affiliation_countries": ["US"]},
                        "assertions": [{"assertion_idx": 0, "funder_name": "NIH, National Cancer Institute", "ror_labels": {"decision_class": "positive_multi"}}],
                    },
                    {
                        "record_id": f"{prefix}:2",
                        "assertions": [{"assertion_idx": 0, "funder_name": "Beijing Municipal Natural Science Foundation", "ror_labels": {"decision_class": "nil_org_absent_from_ror"}}],
                    },
                    {
                        "record_id": f"{prefix}:3",
                        "assertions": [{"assertion_idx": 0, "funder_name": "Horizon Program", "ror_labels": {"decision_class": "nil_bare_scheme_or_award"}}],
                    },
                ]
                focals = [
                    {
                        "record_id": f"{prefix}:0",
                        "assertion_idx": 0,
                        "supported_modes": ["funder_string", "work_metadata", "statement_and_assertions"],
                        "split_origin": "master_annotated",
                        "discrete_split": "crossref_unmatched",
                        "label_status": "gold_human",
                        "named_ror_ids": ["https://ror.org/09unseen1"] if unseen else ["https://ror.org/021nxhr62"],
                        "ror_ids_target_only": [],
                    },
                    {
                        "record_id": f"{prefix}:1",
                        "assertion_idx": 0,
                        "supported_modes": ["funder_string", "work_metadata"],
                        "split_origin": "master_annotated",
                        "discrete_split": "datacite_matched",
                        "label_status": "gold_human",
                        "named_ror_ids": [NIH_UMBRELLA_ROR, "https://ror.org/040gcmg81"],
                        "ror_ids_target_only": [NIH_UMBRELLA_ROR, "https://ror.org/040gcmg81"],
                    },
                    {
                        "record_id": f"{prefix}:2",
                        "assertion_idx": 0,
                        "supported_modes": ["funder_string"],
                        "split_origin": "master_annotated",
                        "discrete_split": "openalex_raw",
                        "label_status": "gold_human",
                        "named_ror_ids": [],
                        "ror_ids_target_only": [],
                    },
                    {
                        "record_id": f"{prefix}:3",
                        "assertion_idx": 0,
                        "supported_modes": ["funder_string"],
                        "split_origin": "master_annotated",
                        "discrete_split": "crossref_matched",
                        "label_status": "gold_human",
                        "named_ror_ids": [],
                        "ror_ids_target_only": [],
                    },
                ]
                cand_rows = []
                for w, f_item in zip(works, focals, strict=True):
                    for mode in f_item["supported_modes"]:
                        qt = serialize_mode_query(w, 0, mode)
                        cand_rows.append({
                            "record_id": w["record_id"],
                            "assertion_idx": 0,
                            "mode": mode,
                            "query_text": qt,
                            "merged_cands_48": all_rors,
                            "dense_top32": all_rors[:6],
                        })
                return works, focals, cand_rows

            for sname, unseen_flag in (("val", False), ("test", False), ("unseen_organizations", True)):
                w_rows, f_rows, c_rows = _make_split(sname, unseen=unseen_flag)
                w_fn = "unseen_organizations_works.jsonl.gz" if sname == "unseen_organizations" else f"{sname}_works.jsonl.gz"
                f_fn = "unseen_focal_assertions.jsonl.gz" if sname == "unseen_organizations" else f"{sname}_focal_assertions.jsonl.gz"
                _write_gz_jsonl(splits_dir / w_fn, w_rows)
                _write_gz_jsonl(splits_dir / f_fn, f_rows)
                pq.write_table(pa.Table.from_pylist(c_rows), cand_dir / f"{sname}_candidates.parquet")

            # Legacy parquet WITHOUT dense_top32 on benchmark to verify graceful fallback to [].
            bench_dir.mkdir(parents=True, exist_ok=True)
            bench_rows = [
                {"seq_no": 1, "input": "National Science Foundation", "output_v2_16": ["https://ror.org/021nxhr62"], "num_occurrences": 100, "weight": 100.0, "nil_class": "matched"},
                {"seq_no": 2, "input": "Horizon Program", "output_v2_16": [], "num_occurrences": 25, "weight": 25.0, "nil_class": "unattributed_or_multi_org_scheme"},
            ]
            (bench_dir / "benchmark_v2_16_aligned.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in bench_rows), encoding="utf-8"
            )
            bench_cands = [
                {"record_id": "bench_1", "seq_no": 1, "query_text": "[TARGET] name: National Science Foundation", "merged_cands_48": all_rors},
                {"record_id": "bench_2", "seq_no": 2, "query_text": "[TARGET] name: Horizon Program", "merged_cands_48": all_rors},
            ]
            pq.write_table(pa.Table.from_pylist(bench_cands), cand_dir / "benchmark_v2_16_aligned_candidates.parquet")

            strata_meta = {
                "unseen_ror_ids": ["https://ror.org/09unseen1"],
                "ambiguous_homonym_norms": ["national science foundation"],
                "china_provincial_nil_patterns": {
                    "zhejiang_regexes": [r"zhejiang"],
                    "nil_exact_norms": ["beijing municipal natural science foundation"],
                    "nil_regexes": [],
                },
                "bare_scheme_norms": ["horizon program"],
                "ror_strata": {
                    "https://ror.org/021nxhr62": {"oa_volume_stratum": "mega_head_100k_plus", "is_funder": True, "vintage": "pre_2025"},
                    "https://ror.org/09unseen1": {"oa_volume_stratum": "tail_10_99", "is_funder": True, "vintage": "2026_minted"},
                },
            }
            with gzip.open(splits_dir / "ror_strata_metadata.json.gz", "wt", encoding="utf-8") as gz:
                json.dump(strata_meta, gz)

            full_sc_path = tmp / "full_scorecard.json"
            full_preds_dir = tmp / "full_preds"
            fast_sc_path = tmp / "fast_scorecard.json"
            fast_preds_dir = tmp / "fast_preds"
            replay_sc_path = tmp / "replay_scorecard.json"
            fast_cache = tmp / "eval_fast_cache.safetensors"

            evaluate_scorecard.main([
                "--root-dir", str(eval_root),
                "--model-dir", str(env["set_dir"]),
                "--candidates-dir", str(cand_dir),
                "--out-scorecard-json", str(full_sc_path),
                "--out-predictions-dir", str(full_preds_dir),
                "--bootstrap", "20",
                "--device", "cpu",
            ])
            seen_seeds: list[int] = []
            seen_gen_blocked: list[object] = []
            orig_from_pre = fast_bundle.FunderFastEngine.from_pretrained
            orig_score_pools = fast_bundle.FunderFastEngine.score_precomputed_pools

            def _spy_from_pre(cls, *a, **kw):
                eng = orig_from_pre.__func__(cls, *a, **kw)
                seen_gen_blocked.append(getattr(eng.gen, "blocked_fundrefs", None))
                return eng

            def _spy_score_pools(self_eng, *a, **kw):
                seen_seeds.append(kw.get("seed"))
                return orig_score_pools(self_eng, *a, **kw)

            with (
                mock.patch.object(fast_bundle.FunderFastEngine, "from_pretrained", classmethod(_spy_from_pre)),
                mock.patch.object(fast_bundle.FunderFastEngine, "score_precomputed_pools", _spy_score_pools),
            ):
                evaluate_scorecard.main([
                    "--root-dir", str(eval_root),
                    "--fast-model", str(env["bundle_dir"]),
                    "--fast-cache", str(fast_cache),
                    "--candidates-dir", str(cand_dir),
                    "--out-scorecard-json", str(fast_sc_path),
                    "--out-predictions-dir", str(fast_preds_dir),
                    "--bootstrap", "20",
                    "--seed", "4242",
                    "--device", "cpu",
                ])
            self.assertEqual(len(seen_gen_blocked), 1)
            self.assertIsNotNone(seen_gen_blocked[0])
            self.assertTrue(seen_seeds and all(s == 4242 for s in seen_seeds))

            sc_fast = json.loads(fast_sc_path.read_text(encoding="utf-8"))
            self.assertIn("fast_router_telemetry", sc_fast)
            self.assertIn("fast_router_telemetry", sc_fast["model_config"])
            telem = sc_fast["fast_router_telemetry"]
            for req_key in ("n_queries", "m4_queries", "m8_queries", "m4_fraction", "mean_shortlist_width", "elapsed_seconds", "queries_per_second", "by_split"):
                self.assertIn(req_key, telem)
            self.assertEqual(telem["n_queries"], 23)  # 7 * 3 splits + 2 benchmark
            self.assertEqual(telem["m4_queries"] + telem["m8_queries"], telem["n_queries"])

            # Verify --from-predictions-dir reproduces exact split metrics from fast predictions.
            evaluate_scorecard.main([
                "--root-dir", str(eval_root),
                "--from-predictions-dir", str(fast_preds_dir),
                "--out-scorecard-json", str(replay_sc_path),
                "--bootstrap", "20",
            ])
            sc_replay = json.loads(replay_sc_path.read_text(encoding="utf-8"))
            self.assertEqual(
                sc_replay["by_split"]["val"]["richest_mode_overall"]["exact_set_match"],
                sc_fast["by_split"]["val"]["richest_mode_overall"]["exact_set_match"],
            )

            # Verify compare_models.py compares full vs fast predictions seamlessly.
            cmp_rep = compare_models.build_comparison_report(
                root_dir=str(eval_root),
                predictions_dir_a=str(full_preds_dir),
                predictions_dir_b=str(fast_preds_dir),
                name_a="full_model",
                name_b="fast_model",
                scorecard_a_path=str(full_sc_path),
                scorecard_b_path=str(fast_sc_path),
                n_boot=20,
            )
            self.assertEqual(cmp_rep["comparisons"]["val"]["n_paired_queries"], 4)
            self.assertEqual(cmp_rep["comparisons"]["test"]["n_paired_queries"], 4)
            self.assertEqual(cmp_rep["comparisons"]["unseen_organizations"]["overall"]["n_paired_queries"], 4)
            self.assertEqual(cmp_rep["comparisons"]["benchmark_v2_16_aligned"]["unweighted"]["n_paired_queries"], 2)
            self.assertIn("fast_model", cmp_rep["scorecard_headline"])

    def test_wild_eval_infer_fast_model_and_score_end_to_end(self) -> None:
        env = self.env
        all_rors = [r["ror_id"] for r in env["records"]]
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            wild_root = tmp / "wild_root"
            (wild_root / "data" / "splits").mkdir(parents=True)
            os.symlink(env["ror_dir"], wild_root / "data" / "ror_records")
            os.symlink(env["lookups_dir"], wild_root / "data" / "lookups")
            _write_gz_jsonl(
                wild_root / "data" / "splits" / "train_focal_assertions.jsonl.gz",
                [{"record_id": "tr0", "assertion_idx": 0, "named_ror_ids": ["https://ror.org/021nxhr62"], "ror_ids_target_only": ["https://ror.org/021nxhr62"]}],
            )

            wild_works = tmp / "wild_works.jsonl"
            works = [
                {
                    "record_id": "wild:0",
                    "stratum": "crossref_natural",
                    "richest_mode": "work_metadata",
                    "work_context": {"affiliation_countries": ["US"]},
                    "assertions": [{"assertion_idx": 0, "funder_name": "National Science Foundation"}],
                },
                {
                    "record_id": "wild:1",
                    "stratum": "datacite_unseen_surface",
                    "richest_mode": "statement_and_assertions",
                    "work_context": {"affiliation_countries": ["GB"]},
                    "funding_statement": "Supported by Medical Research Council.",
                    "assertions": [{"assertion_idx": 0, "funder_name": "Medical Research Council", "award_ids": ["MR/P012345/1"]}],
                },
                {
                    "record_id": "wild:2",
                    "stratum": "crossref_unseen_surface",
                    "richest_mode": "funder_string",
                    "assertions": [{"assertion_idx": 0, "funder_name": "Horizon Program"}],
                },
            ]
            wild_works.write_text("".join(json.dumps(r) + "\n" for r in works), encoding="utf-8")

            gold_path = tmp / "wild_gold.jsonl"
            gold_rows = [
                {
                    "queue_id": "wild:0000",
                    "annotation": {
                        "decision_class": "positive_single",
                        "ror_ids": ["https://ror.org/021nxhr62"],
                        "ror_ids_target_only": [],  # bare homonym!
                    },
                },
                {
                    "queue_id": "wild:0001",
                    "annotation": {
                        "decision_class": "positive_single",
                        "ror_ids": ["https://ror.org/03x94j517"],
                        "ror_ids_target_only": ["https://ror.org/03x94j517"],
                    },
                },
                {
                    "queue_id": "wild:0002",
                    "annotation": {
                        "decision_class": "nil_bare_scheme_or_award",
                        "ror_ids": [],
                        "ror_ids_target_only": [],
                    },
                },
            ]
            gold_path.write_text("".join(json.dumps(r) + "\n" for r in gold_rows), encoding="utf-8")

            preds_gz = tmp / "wild_preds.json.gz"
            out_sc = tmp / "wild_scorecard.json"
            fast_cache = tmp / "wild_fast_cache.safetensors"

            # Offline Hub shim ONLY for the reference Hub model; FunderFastEngine runs 100% real from bundle_dir!
            class _OfflineHubMatcher(SetMatcher):
                @classmethod
                def from_pretrained(cls, _repo, device=None, **_kw):
                    return cls(str(env["set_dir"]), record_texts=env["card_texts"], device=device, compile=False)

                def predict(self, items, batch_size=32, batch_tokens=65536):
                    if len(items) == 1 and "2101234" in items[0][0]:
                        return [[("https://ror.org/021nxhr62", 0.99)]]
                    return super().predict(items, batch_size=batch_size, batch_tokens=batch_tokens)

            fake_hub_mod = types.SimpleNamespace(SetMatcher=_OfflineHubMatcher, format_query=hub_set_model.format_query)

            with (
                mock.patch.object(wild_eval, "_dense_retrieve_hub", side_effect=lambda unique_queries, **_kw: {q: all_rors[:6] for q in unique_queries}),
                mock.patch.object(wild_eval, "_load_hub_set_model_module", return_value=fake_hub_mod),
            ):
                wild_eval.main([
                    "infer",
                    "--root-dir", str(wild_root),
                    "--wild-jsonl", str(wild_works),
                    "--fast-model", str(env["bundle_dir"]),
                    "--fast-cache", str(fast_cache),
                    "--out-json-gz", str(preds_gz),
                    "--device", "cpu",
                ])

            with gzip.open(preds_gz, "rt", encoding="utf-8") as gz:
                pred_payload = json.load(gz)
            self.assertTrue(pred_payload["metadata"]["fast_available"])
            self.assertEqual(pred_payload["metadata"]["fast_name"], "fast_model")
            self.assertEqual(pred_payload["metadata"]["fast_router_telemetry"]["n_queries"], 6)
            for rec in pred_payload["records"]:
                self.assertIn("fast_model", rec)
                for mk in ("mode1", "richest"):
                    blk = rec["fast_model"][mk]
                    self.assertEqual(len(blk["probs"]), len(blk["cands"]))
                    self.assertIsInstance(blk["pred_rors"], list)

            wild_eval.main([
                "score",
                "--root-dir", str(wild_root),
                "--wild-jsonl", str(wild_works),
                "--predictions-json", str(preds_gz),
                "--gold-annotations", str(gold_path),
                "--out-scorecard", str(out_sc),
                "--bootstrap", "20",
            ])
            sc = json.loads(out_sc.read_text(encoding="utf-8"))
            self.assertIn("fast_model", sc["metadata"]["extra_systems"])
            self.assertIn("fast_model", sc["slices"]["overall_400"])
            self.assertIn("fast_model_vs_hub_model", sc["slices"]["overall_400"]["paired_tests"])
            self.assertIn("mcnemar_exact", sc["slices"]["overall_400"]["paired_tests"]["fast_model_vs_hub_model"])
            self.assertIn("fast_model", sc["mode1_evaluation"])
            self.assertIn("fast_model", sc["mode1_vs_richest_lift"])
            self.assertEqual(sc["mode1_vs_richest_lift"]["fast_model"]["bare_homonyms"]["n_bare_homonyms"], 1)
            self.assertIn("fast_model", sc["stage1_pool_recall"])

    def test_job_scripts_fast_wiring_benchmark_and_doc_prose(self) -> None:
        env = self.env
        # 1. bash -n syntax and executable bits on fast_fit.sh, match.sh, evaluate.sh, and syntax on lib.sh.
        for name in ("fast_fit.sh", "match.sh", "evaluate.sh"):
            script = JOBS_DIR / name
            self.assertTrue(os.access(script, os.X_OK), f"{name} is not executable")
            res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"bash -n failed for {name}: {res.stderr}")
        res_lib = subprocess.run(["bash", "-n", str(JOBS_DIR / "lib.sh")], capture_output=True, text=True)
        self.assertEqual(res_lib.returncode, 0, f"bash -n failed for lib.sh: {res_lib.stderr}")
        ff_text = (JOBS_DIR / "fast_fit.sh").read_text(encoding="utf-8")
        self.assertIn("trap 'exit 143' TERM", ff_text)
        self.assertIn("trap 'exit 130' INT", ff_text)
        self.assertIn('rm -rf "$FAST_WORK"', ff_text)
        self.assertIn("EXTRA_WORKS_JSONL", ff_text)
        self.assertIn("pytest -q", (JOBS_DIR / "lib.sh").read_text(encoding="utf-8"))

        # 2. Validate match.sh (FAST=1 single-GPU and 2-GPU fast-cache prewarm) and evaluate.sh (FAST_MODEL_DIR)
        #    against the REAL Python argparse parsers!
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            invocations = tmp / "calls.jsonl"
            shim_py = tmp / "shim_py"
            shim_py.write_text(
                f"""#!{sys.executable}
import json, os, runpy, sys

REAL_SRC = {str(ROOT_DIR / "src")!r}
if REAL_SRC not in sys.path:
    sys.path.insert(0, REAL_SRC)
LOG = {str(invocations)!r}

if len(sys.argv) >= 2 and sys.argv[1] == "-":
    sys.argv = sys.argv[1:]
    exec(compile(sys.stdin.read(), "<stdin>", "exec"), {{"__name__": "__main__"}})
    sys.exit(0)
if len(sys.argv) >= 3 and sys.argv[1] == "-c":
    code = sys.argv[2]
    if "import torch" in code:
        print("torch 2.6.0 cuda True 1")
        sys.exit(0)
    if "import flash_attn" in code:
        print("flash_attn 2.7.4")
        sys.exit(0)
    exec(compile(code, "<inline>", "exec"), {{"__name__": "__main__"}})
    sys.exit(0)
if len(sys.argv) >= 2 and sys.argv[1].endswith("shards.py"):
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
    sys.exit(0)
if len(sys.argv) >= 3 and sys.argv[1] == "-m":
    mod, argv = sys.argv[2], sys.argv[3:]
    with open(LOG, "a", encoding="utf-8") as lf:
        lf.write(json.dumps({{"module": mod, "argv": argv, "cuda": os.environ.get("CUDA_VISIBLE_DEVICES")}}) + "\\n")
    if mod == "funder_set_point.match":
        from funder_set_point.match import build_parser
        a = build_parser().parse_args(argv)
        if a.mode == "fast-cache":
            os.makedirs(os.path.dirname(os.path.abspath(a.fast_cache)), exist_ok=True)
            open(a.fast_cache, "wb").write(b"cache")
            sys.exit(0)
        rows = [json.loads(line) for line in open(a.input, encoding="utf-8") if line.strip()]
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as out:
            for i, r in enumerate(rows):
                out.write(json.dumps({{"id": str(r.get("id", i)), "ror_ids": [], "p": []}}) + "\\n")
        sys.exit(0)
    if mod == "funder_set_point.evaluate_scorecard":
        from funder_set_point.evaluate_scorecard import build_parser
        a = build_parser().parse_args(argv)
        assert a.fast_model and not a.model_dir
        os.makedirs(os.path.dirname(a.out_scorecard_json), exist_ok=True)
        os.makedirs(a.out_predictions_dir, exist_ok=True)
        open(a.out_scorecard_json, "w").write("{{\\"ok\\": true}}\\n")
        sys.exit(0)
    if mod == "funder_set_point.wild_eval":
        from funder_set_point.wild_eval import build_parser
        a = build_parser().parse_args(argv)
        if a.cmd == "infer":
            assert a.fast_model
            os.makedirs(os.path.dirname(a.out_json_gz), exist_ok=True)
            open(a.out_json_gz, "wb").write(b"ok")
        elif a.cmd == "score":
            os.makedirs(os.path.dirname(a.out_scorecard), exist_ok=True)
            open(a.out_scorecard, "w").write("{{\\"ok\\": true}}\\n")
        sys.exit(0)
raise SystemExit(f"Unexpected call: {{sys.argv}}")
""",
                encoding="utf-8",
            )
            shim_py.chmod(shim_py.stat().st_mode | stat.S_IXUSR)

            inp = tmp / "in.jsonl"
            inp.write_text("".join(json.dumps({"id": f"q{i}", "text": "NSF"}) + "\n" for i in range(6)), encoding="utf-8")
            bucket_root = tmp / "bucket"

            # 2a. Multi-GPU match.sh with FAST_MODEL + QUANTIZE_INDEX=1 prewarms fast-cache once on first_gpu.
            out_sh = tmp / "fast_sharded.jsonl"
            res_m = subprocess.run(
                ["bash", str(JOBS_DIR / "match.sh")],
                env=dict(
                    os.environ,
                    CODE=str(ROOT_DIR),
                    DATASET_DIR=str(env["root"]),
                    STAGE_LOCAL="0",
                    BUCKET_ROOT=str(bucket_root),
                    WORK=str(tmp / "w_match"),
                    PY=str(shim_py),
                    INPUT=str(inp),
                    OUT=str(out_sh),
                    FAST_MODEL=str(env["bundle_dir"]),
                    QUANTIZE_INDEX="1",
                    CUDA_VISIBLE_DEVICES="2,5",
                    PROCS_PER_GPU="1",
                ),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_m.returncode, 0, res_m.stderr)
            calls = [json.loads(line) for line in invocations.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(calls[0]["argv"][0], "fast-cache")
            self.assertEqual(calls[0]["cuda"], "2")
            self.assertIn("--quantize-index", calls[0]["argv"])
            self.assertIn(str(bucket_root / "index" / "fast_cache_int8.safetensors"), calls[0]["argv"])
            for wc in calls[1:]:
                self.assertEqual(wc["argv"][0], "run")
                self.assertIn("--fast", wc["argv"])
                self.assertIn("--fast-model", wc["argv"])
                self.assertIn("--quantize-index", wc["argv"])
                self.assertNotIn("--retriever", wc["argv"])
                self.assertNotIn("--set-model", wc["argv"])

            # 2b. FAST=1 with MODE=answer fails fast cleanly.
            res_bad = subprocess.run(
                ["bash", str(JOBS_DIR / "match.sh")],
                env=dict(
                    os.environ,
                    CODE=str(ROOT_DIR),
                    DATASET_DIR=str(env["root"]),
                    STAGE_LOCAL="0",
                    BUCKET_ROOT=str(bucket_root),
                    WORK=str(tmp / "w_bad"),
                    PY=str(shim_py),
                    INPUT=str(inp),
                    OUT=str(tmp / "bad.jsonl"),
                    MODE="answer",
                    FAST="1",
                    CUDA_VISIBLE_DEVICES="",
                ),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_bad.returncode, 0)

            # 2c. evaluate.sh with FAST_MODEL_DIR (no MODEL_DIR required!) passes --fast-model to both scorecard and wild_eval.
            invocations.unlink()
            eval_ds = tmp / "eval_ds"
            (eval_ds / "data" / "splits").mkdir(parents=True)
            (eval_ds / "data" / "benchmarks").mkdir(parents=True)
            os.symlink(env["ror_dir"], eval_ds / "data" / "ror_records")
            _write_gz_jsonl(eval_ds / "data" / "splits" / "ror_strata_metadata.json.gz", [{}])
            (eval_ds / "data" / "benchmarks" / "wild_400_works.jsonl").write_text('{"record_id":"w0","assertions":[{"funder_name":"NSF"}]}\n', encoding="utf-8")
            (eval_ds / "data" / "benchmarks" / "wild_400_annotations.jsonl").write_text('{"queue_id":"wild:0000","annotation":{"ror_ids":[]}}\n', encoding="utf-8")
            cands_dir = tmp / "ev_cands"
            cands_dir.mkdir()
            (cands_dir / "val_candidates.parquet").write_bytes(b"ok")
            eval_out = tmp / "ev_out"
            eval_fast_cache = tmp / "ev_cache.safetensors"

            res_ev = subprocess.run(
                ["bash", str(JOBS_DIR / "evaluate.sh")],
                env=dict(
                    os.environ,
                    CODE=str(ROOT_DIR),
                    DATASET_DIR=str(eval_ds),
                    STAGE_LOCAL="0",
                    BUCKET_ROOT=str(bucket_root),
                    WORK=str(tmp / "w_eval"),
                    PY=str(shim_py),
                    FAST_MODEL_DIR=str(env["bundle_dir"]),
                    FAST_CACHE=str(eval_fast_cache),
                    QUANTIZE_INDEX="1",
                    CANDIDATES_DIR=str(cands_dir),
                    MODEL_DIR=str(tmp / "nonexistent_full_model"),
                    EVAL_OUT=str(eval_out),
                ),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_ev.returncode, 0, res_ev.stderr)
            ev_calls = [json.loads(line) for line in invocations.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual([c["module"] for c in ev_calls], ["funder_set_point.evaluate_scorecard", "funder_set_point.wild_eval", "funder_set_point.wild_eval"])
            self.assertIn("--fast-model", ev_calls[0]["argv"])
            self.assertIn("--fast-cache", ev_calls[0]["argv"])
            self.assertIn("--quantize-index", ev_calls[0]["argv"])
            self.assertIn("--fast-model", ev_calls[1]["argv"])
            self.assertTrue((eval_out / "done.json").is_file())

            # 2d. evaluate.sh supports HF Hub repo ID in FAST_MODEL_DIR and defaults FAST_CACHE to $WORK/fast_cache.safetensors.
            invocations.unlink()
            eval_out_hub = tmp / "ev_out_hub"
            w_eval_hub = tmp / "w_eval_hub"
            res_ev_hub = subprocess.run(
                ["bash", str(JOBS_DIR / "evaluate.sh")],
                env={
                    **{k: v for k, v in os.environ.items() if k != "FAST_CACHE"},
                    "CODE": str(ROOT_DIR),
                    "DATASET_DIR": str(eval_ds),
                    "STAGE_LOCAL": "0",
                    "BUCKET_ROOT": str(bucket_root),
                    "WORK": str(w_eval_hub),
                    "PY": str(shim_py),
                    "FAST_MODEL_DIR": "adambuttrick/funder-set-point-fast",
                    "CANDIDATES_DIR": str(cands_dir),
                    "MODEL_DIR": str(tmp / "nonexistent_full_model"),
                    "EVAL_OUT": str(eval_out_hub),
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_ev_hub.returncode, 0, res_ev_hub.stderr)
            ev_hub_calls = [json.loads(line) for line in invocations.read_text(encoding="utf-8").splitlines() if line.strip()]
            expected_cache = str(w_eval_hub / "fast_cache.safetensors")
            for idx_call in (0, 1):
                argv = ev_hub_calls[idx_call]["argv"]
                self.assertEqual(argv[argv.index("--fast-model") + 1], "adambuttrick/funder-set-point-fast")
                self.assertEqual(argv[argv.index("--fast-cache") + 1], expected_cache)

        # 3. jobs/benchmark_match.py --fast parser, CLI builder, measure_workload, and candidate equivalence!
        bench = _load_job_module("benchmark_match")
        b_args = bench.build_parser().parse_args([
            "--fast", "--fast-model", str(env["bundle_dir"]), "--fast-cache", "/tmp/c.safetensors", "--quantize-index"
        ])
        self.assertTrue(b_args.fast)
        self.assertEqual(b_args.fast_model, str(env["bundle_dir"]))
        self.assertTrue(b_args.quantize_index)
        self.assertAlmostEqual(bench._resolve_dedup_prob_tol(b_args, ["--fast"], use_fast=True), 0.02)
        b_def = bench.build_parser().parse_args([])
        self.assertAlmostEqual(bench._resolve_dedup_prob_tol(b_def, [], use_fast=False), 1e-3)
        b_ovr = bench.build_parser().parse_args(["--fast", "--prob-tol", "0.0005"])
        self.assertAlmostEqual(bench._resolve_dedup_prob_tol(b_ovr, ["--fast", "--prob-tol", "0.0005"], use_fast=True), 0.0005)
        b_ded = bench.build_parser().parse_args(["--fast", "--dedup-prob-tol", "0.01"])
        self.assertAlmostEqual(bench._resolve_dedup_prob_tol(b_ded, ["--fast", "--dedup-prob-tol", "0.01"], use_fast=True), 0.01)
        cli_fast = bench._build_match_cli_args(
            records_dir=str(env["ror_dir"]), lookups_dir=str(env["lookups_dir"]),
            retriever="r", set_model="s", record_vectors="v", dense_k=32, cap=48, seed=1363,
            batch_size=8, batch_tokens=1024, workers=1, device="cpu", no_compile=True,
            fast=True, fast_model=str(env["bundle_dir"]), fast_cache="/tmp/c.safetensors", quantize_index=True,
        )
        self.assertIn("--fast", cli_fast)
        self.assertIn("--fast-model", cli_fast)
        self.assertIn("--quantize-index", cli_fast)
        self.assertNotIn("--retriever", cli_fast)
        with match.FunderMatcher(
            records_dir=str(env["ror_dir"]),
            lookups_dir=str(env["lookups_dir"]),
            fast=True,
            fast_model=str(env["bundle_dir"]),
            device="cpu",
            compile=False,
        ) as fm_fast:
            b_items = [{"id": "0", "text": "National Science Foundation"}, {"id": "1", "text": "Medical Research Council"}]
            wl = bench.measure_workload(fm_fast, b_items, repeat=1, batch_size=4, batch_tokens=1024, warmup_n=1)
            self.assertEqual(wl["n_assertions"], 2)
            self.assertGreater(wl["end_to_end"]["assertions_per_second"], 0.0)
            eq = bench.verify_candidate_equivalence(fm_fast, b_items)
            self.assertTrue(eq["passed"])

        # 4. Strict prose validation on README.md, docs/inference.md, and docs/jobs.md.
        if str(SCRIPTS_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPTS_DIR))
        import publish_hf_models as phm

        for rel in ("README.md", "docs/inference.md", "docs/jobs.md"):
            phm.validate_readme_prose((ROOT_DIR / rel).read_text(encoding="utf-8"), rel)
        jobs_doc = (ROOT_DIR / "docs/jobs.md").read_text(encoding="utf-8")
        self.assertIn("fast_fit.sh", jobs_doc)
        self.assertIn("/fast/bundle", jobs_doc)
        self.assertNotIn("/fast_fit/bundle", jobs_doc)

    def test_fast_subbatching_and_nameless_scheme_mode_inference(self) -> None:
        env = self.env
        inputs = [
            "National Science Foundation",
            "Medical Research Council",
            "National Cancer Institute",
            "[TARGET] scheme: Horizon Program",
            "Massachusetts Institute of Technology",
            "Global Unseen Agency",
        ]
        with match.FunderMatcher(
            records_dir=str(env["ror_dir"]),
            lookups_dir=str(env["lookups_dir"]),
            fast_model=str(env["bundle_dir"]),
            device="cpu",
            compile=False,
        ) as m_fast:
            self.assertEqual(m_fast.cand_gen.gen.blocked_fundrefs, m_fast.blocked_fundrefs)
            seen_modes: list[list[str | None]] = []
            orig_score = m_fast.fast_engine.score_precomputed_pools

            def _spy_score(q_texts, d32, c48, modes, *a, **kw):
                seen_modes.append(list(modes))
                return orig_score(q_texts, d32, c48, modes, *a, **kw)

            with mock.patch.object(m_fast.fast_engine, "score_precomputed_pools", side_effect=_spy_score):
                baseline = m_fast.match(inputs, batch_size=4)
            # Nameless preformatted `[TARGET] scheme: Horizon Program` must infer funder_and_award, not funder_string.
            self.assertEqual(seen_modes[0][3], "funder_and_award")

            # Force sub-batching in _run_dense_for_plan / _score_unique_candidates and chunking in match().
            observed_q_enc: list[object] = []
            orig_dense = m_fast._run_dense_for_plan

            def _spy_dense(plan):
                hits = orig_dense(plan)
                observed_q_enc.append(plan.get("fast_query_enc"))
                return hits

            with (
                mock.patch.object(match, "_FAST_ENCODE_SUBBATCH", 2),
                mock.patch.object(match, "_MATCH_INPUT_CHUNK", 3),
                mock.patch.object(m_fast, "_run_dense_for_plan", side_effect=_spy_dense),
            ):
                subbatched = m_fast.match(inputs, batch_size=4)

            self.assertEqual(subbatched, baseline)
            # Each 3-item chunk had 3 > 2 unique queries, so fast_query_enc was NOT materialized across the chunk!
            self.assertEqual(observed_q_enc, [None, None])

    def test_verify_packed_backward_on_frozen_set_model_restores_requires_grad(self) -> None:
        env = self.env
        bench = _load_job_module("benchmark_match")
        sm = SetMatcher(str(env["set_dir"]), record_texts=env["card_texts"], device="cpu", compile=False)
        for p in sm.model.parameters():
            p.requires_grad_(False)
        sm.packed = True

        # Provide a real differentiable CPU forward_packed path through sm.model.enc + sm.model.head.
        def _cpu_forward_packed(ids_t, cand_t, cnt_t, cu_t, _longest):
            hs = sm.model.enc(input_ids=ids_t.unsqueeze(0), attention_mask=torch.ones_like(ids_t).unsqueeze(0)).last_hidden_state[0]
            return sm.model.head(hs[cand_t]).squeeze(-1)

        sm.model.forward_packed = _cpu_forward_packed
        fake_matcher = types.SimpleNamespace(set_model=sm)
        sample_items = [
            ("[TARGET] name: National Science Foundation", ["https://ror.org/021nxhr62", "https://ror.org/040gcmg81"]),
            ("[TARGET] name: Medical Research Council", ["https://ror.org/03x94j517", "https://ror.org/021nxhr62"]),
        ]
        res = bench.verify_packed_backward(fake_matcher, sample_items)
        self.assertTrue(res["packed_backward_ok"], msg=res)
        self.assertTrue(res["head_grad_finite"])
        self.assertTrue(res["encoder_grads_finite"])
        self.assertGreater(res["encoder_tensors_with_grad"], 0)
        for p in sm.model.parameters():
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)


if __name__ == "__main__":
    unittest.main()
