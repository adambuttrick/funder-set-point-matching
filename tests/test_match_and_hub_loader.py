"""Unit tests for `hub_set_model.py`, `scripts/publish_hf_models.py`, and `match.py`."""
from __future__ import annotations

import ast
import gzip
import importlib.util
import json
import os
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

from funder_set_point import hub_set_model, match
from funder_set_point.serialize import serialize_query

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(ROOT_DIR, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import publish_hf_models as phm  # noqa: E402


class _MiniTokenizer:
    cls_token_id = 1
    sep_token_id = 2
    pad_token_id = 0
    bos_token_id = None
    eos_token_id = None

    def __call__(self, texts, add_special_tokens=False, truncation=True, max_length=None):
        one = isinstance(texts, str)
        items = [texts] if one else texts
        ids = [[3 + (ord(c) % 80) for c in t][:max_length] for t in items]
        return {"input_ids": ids[0] if one else ids}


class TestHubLoaderAndPublisher(unittest.TestCase):
    def test_hub_set_model_has_no_internal_imports(self) -> None:
        path = os.path.join(ROOT_DIR, "src", "funder_set_point", "hub_set_model.py")
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=path)

        imported_roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported_roots.add(node.module.split(".")[0])

        self.assertNotIn("funder_set_point", imported_roots)
        allowed_third_party = {"torch", "transformers", "safetensors", "huggingface_hub", "numpy", "flash_attn"}
        stdlib_and_expected = set(sys.stdlib_module_names) | allowed_third_party
        self.assertTrue(
            imported_roots.issubset(stdlib_and_expected),
            f"Unexpected imports in hub_set_model.py: {sorted(imported_roots - stdlib_and_expected)}",
        )

    def test_format_query_7_field_parity_across_modes(self) -> None:
        affil_rors = [f"https://ror.org/00000000{i}" for i in range(6)]
        countries = ["US", "GB", "FR", "DE", "JP", "CN", "ES", "NO", "CA"]
        affils = ["Org 1", "Org 2", "Org 3", "Org 4"]
        long_title = "Research Paper Title " * 15
        record = {
            "record_id": "test:hub",
            "funding_statement": "Funded by NSFC (62176001) and Wellcome Trust.",
            "assertions": [
                {
                    "assertion_idx": 0,
                    "funder_name": "NSFC",
                    "asserted_funder_ids": [],
                    "funding_scheme": ["General Program"],
                    "award_ids": ["62176001"],
                    "award_title": ["Multilingual Entity Linking"],
                },
                {
                    "assertion_idx": 1,
                    "funder_name": "Wellcome Trust",
                    "asserted_funder_ids": [],
                    "funding_scheme": [],
                    "award_ids": [],
                    "award_title": [],
                },
            ],
            "work_context": {
                "affiliation_countries": countries,
                "affiliation_rors": affil_rors,
                "affiliation_strings": affils,
                "language": "en",
                "resource_type": "dataset",
                "venue": "bl.brighton",
                "title": long_title,
            },
        }

        self.assertEqual(hub_set_model.format_query("NSFC"), serialize_query(record, 0, "funder_string"))
        self.assertEqual(
            hub_set_model.format_query(
                name="NSFC",
                scheme=["General Program"],
                award_ids=["62176001"],
                award_title=["Multilingual Entity Linking"],
            ),
            serialize_query(record, 0, "funder_and_award"),
        )
        self.assertEqual(
            hub_set_model.format_query(
                name="NSFC",
                scheme=["General Program"],
                award_ids=["62176001"],
                award_title=["Multilingual Entity Linking"],
                siblings=["Wellcome Trust"],
            ),
            serialize_query(record, 0, "assertion_set"),
        )
        m4 = hub_set_model.format_query(
            name="NSFC",
            scheme=["General Program"],
            award_ids=["62176001"],
            award_title=["Multilingual Entity Linking"],
            siblings=[{"funder_name": "Wellcome Trust"}],
            work_countries=countries,
            work_affiliation_rors=affil_rors,
            work_affiliations=affils,
            work_language="en",
            work_type="dataset",
            work_venue="bl.brighton",
            work_title=long_title,
        )
        self.assertEqual(m4, serialize_query(record, 0, "work_metadata"))
        self.assertIn("affil_ror:", m4)
        self.assertIn("lang: en", m4)
        self.assertIn("type: dataset", m4)
        self.assertIn("venue: bl.brighton", m4)

        self.assertEqual(
            hub_set_model.format_query(
                name="NSFC",
                scheme=["General Program"],
                award_ids=["62176001"],
                award_title=["Multilingual Entity Linking"],
                siblings=["Wellcome Trust"],
                work_countries=countries,
                work_affiliation_rors=affil_rors,
                work_affiliations=affils,
                work_language="en",
                work_type="dataset",
                work_venue="bl.brighton",
                work_title=long_title,
                funding_statement="Funded by NSFC (62176001) and Wellcome Trust.",
            ),
            serialize_query(record, 0, "statement_and_assertions"),
        )

    def test_resolve_query_calibration_and_packer(self) -> None:
        self.assertTrue(hub_set_model.is_bare_mode1_query("[TARGET] name: National Science Foundation"))
        for q in (
            "[TARGET] name: NSFC ; scheme: General Program",
            "[TARGET] name: NSFC ; award: 62176001",
            "[TARGET] name: NSFC ; title: Project",
            "[TARGET] name: NSFC ; id: fundref:501100001809",
            "[TARGET] name: NSFC [SIBLINGS] name: Wellcome Trust",
            "[TARGET] name: NSFC [WORK] cc: CN",
            "[TARGET] name: NSFC [STATEMENT] Funded by NSFC.",
        ):
            self.assertFalse(hub_set_model.is_bare_mode1_query(q))

        cfg_mode = {
            "calibration": {"a": 0.664967, "b": -0.143727},
            "calibration_by_mode": {
                "mode1": {"a": 0.707231, "b": -0.05199},
                "contextual": {"a": 0.65002, "b": -0.191547},
            },
        }
        self.assertEqual(
            hub_set_model.resolve_query_calibration(cfg_mode, "[TARGET] name: NSF"),
            (0.707231, -0.05199),
        )
        self.assertEqual(
            hub_set_model.resolve_query_calibration(cfg_mode, "[TARGET] name: NSF [WORK] cc: US"),
            (0.65002, -0.191547),
        )
        self.assertEqual(
            hub_set_model.resolve_query_calibration(cfg_mode, "[TARGET] name: NSF", mode="work_metadata"),
            (0.65002, -0.191547),
        )
        self.assertEqual(
            hub_set_model.resolve_query_calibration(cfg_mode, "[TARGET] name: NSF [WORK] cc: US", mode="funder_string"),
            (0.707231, -0.05199),
        )
        cfg_fallback = {"calibration": {"a": 0.664967, "b": -0.143727}}
        self.assertEqual(
            hub_set_model.resolve_query_calibration(cfg_fallback, "[TARGET] name: NSF"),
            (0.664967, -0.143727),
        )

        records = {
            "https://ror.org/01": "alpha card",
            "https://ror.org/02": "beta card",
            "https://ror.org/03": "gamma card",
        }
        pk = hub_set_model.Packer(_MiniTokenizer(), records)
        self.assertEqual(pk.card, 96)
        self.assertEqual(pk.max_len, 4992)
        items = [
            ("[TARGET] name: alpha", ["https://ror.org/01", "https://ror.org/02"]),
            ("[TARGET] name: gamma", ["https://ror.org/03"]),
        ]
        plan = pk.plan(items)
        self.assertEqual(plan.n.tolist(), [2, 1])
        ids, cand, cnt, cu, max_len = pk.pack(plan, [1, 0])
        self.assertEqual(len(cnt), 3)
        self.assertEqual(cu.tolist(), [0, int(plan.length[1]), int(plan.length[1] + plan.length[0])])
        self.assertEqual(max_len, int(max(plan.length)))
        self.assertEqual(len(ids), len(cand))
        self.assertAlmostEqual(hub_set_model.calibrate(1.0, 0.651537, -0.20716), 0.609301, places=6)

    def test_load_ror_cards_and_model_folder(self) -> None:
        sample = [
            {"ror_id": "https://ror.org/021nxhr62", "text": "[021nxhr62] National Science Foundation"},
            {"ror_id": "https://ror.org/01h0zpd94", "text": "[01h0zpd94] National Natural Science Foundation of China"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            nested = os.path.join(tmp, "ror_v2_16", "ror_cards.jsonl.gz")
            os.makedirs(os.path.dirname(nested), exist_ok=True)
            with gzip.open(nested, "wt", encoding="utf-8") as gz:
                for row in sample:
                    gz.write(json.dumps(row) + "\n")

            expected = {r["ror_id"]: r["text"] for r in sample}
            self.assertEqual(hub_set_model.load_ror_cards(nested), expected)
            self.assertEqual(hub_set_model.load_ror_cards(tmp), expected)

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.hf_hub_download = mock.MagicMock(return_value=nested)
            fake_hf.snapshot_download = mock.MagicMock(return_value="/tmp/snap")
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
                self.assertEqual(hub_set_model.load_ror_cards("org/repo"), expected)
                out_with = hub_set_model.model_folder("org/repo", include_cards=True)
                self.assertEqual(out_with, "/tmp/snap")
                self.assertIn("ror_v2_16/*.jsonl.gz", fake_hf.snapshot_download.call_args.kwargs["allow_patterns"])
                fake_hf.snapshot_download.reset_mock()
                hub_set_model.model_folder("org/repo", include_cards=False)
                self.assertNotIn("ror_v2_16/*.jsonl.gz", fake_hf.snapshot_download.call_args.kwargs["allow_patterns"])

    def test_publish_hf_models_prose_sanitization_and_staging(self) -> None:
        ret_md = phm.build_retriever_readme()
        set_md = phm.build_set_model_readme()
        fast_md = phm.build_fast_model_readme()
        phm.validate_readme_prose(ret_md, "retriever README.md")
        phm.validate_readme_prose(set_md, "set_model README.md")
        phm.validate_readme_prose(fast_md, "fast_model README.md")
        for forbidden in (r"\bv2\.1\b", r"\bv3\.1\b", r"\bv2_1\b", r"\bv3_1\b"):
            self.assertIsNone(re.search(forbidden, ret_md))
            self.assertIsNone(re.search(forbidden, set_md))
            self.assertIsNone(re.search(forbidden, fast_md))

        for bad in (
            "Text with em dash \u2014 bad.",
            "Text with en dash 1\u20135 bad.",
            "Text with (parentheses) outside code.",
            "Text with \u201ccurly quotes\u201d.",
        ):
            with self.assertRaises(AssertionError):
                phm.validate_readme_prose(bad, "bad.md")

        raw = {
            "metadata": {
                "generated_at_epoch": 1796538203,
                "wild_jsonl": "/Users/example/wild.jsonl",
                "n_wild_rows": 400,
                "n_scored": 400,
                "n_missing_annotations": 0,
                "baseline_available": False,
                "extra_systems": [],
                "seen_train_rors_count": 17981,
                "elapsed_seconds": 2.41,
                "prediction_metadata": {
                    "wild_jsonl": "/tmp/work/wild.jsonl",
                    "baseline_run_dir": "/tmp/work/base",
                    "n_records": 400,
                    "device": "cuda",
                },
            },
            "slices": {"overall_400": {"n_items": 400}},
            "by_decision_class": {"positive_single": {"n_items": 305}},
            "mode1_evaluation": {"hub_model": {"exact_set_match": 0.9725}},
            "mode1_vs_richest_lift": {"delta": 0.0},
            "stage1_pool_recall": {"hub_model": {"micro_link_recall": 1.0}},
            "annotator_perm_agreement": {
                "n_paired": 50,
                "exact_set_match": 0.96,
                "disagreements": [{"doi": "10.1000/abc", "funder_name": "Leaked"}],
            },
            "error_analysis": {
                "n_hub_model_errors": 13,
                "hub_model_errors": [{"doi": "10.1000/xyz", "funder_name": "Secret"}],
            },
        }
        pub = phm.build_public_wild_400_scorecard(raw)
        self.assertNotIn("wild_jsonl", pub["metadata"])
        self.assertNotIn("disagreements", pub["annotator_perm_agreement"])
        self.assertNotIn("hub_model_errors", pub["error_analysis"])
        self.assertEqual(pub["error_analysis"]["n_hub_model_errors"], 13)

        with tempfile.TemporaryDirectory() as tmp:
            cards_path = os.path.join(tmp, "ror_cards.jsonl.gz")
            with gzip.open(cards_path, "wt", encoding="utf-8") as gz:
                gz.write(json.dumps({"ror_id": "https://ror.org/01", "text": "[01] Test Org"}) + "\n")

            src_ret = os.path.join(tmp, "src_retriever")
            os.makedirs(os.path.join(src_ret, "model"), exist_ok=True)
            for fname in (
                "config.json",
                "model.safetensors",
                "retriever_config.json",
                "sentencepiece.bpe.model",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ):
                with open(os.path.join(src_ret, "model", fname), "w", encoding="utf-8") as f:
                    f.write("{}")
            for fname in ("ror_vectors.pt", "train_log.txt", "train_summary.json"):
                with open(os.path.join(src_ret, fname), "w", encoding="utf-8") as f:
                    f.write("{}")
            os.makedirs(os.path.join(tmp, "data", "splits"), exist_ok=True)
            with open(os.path.join(tmp, "data", "splits", "stage1_retrieval_eval.json"), "w", encoding="utf-8") as f:
                f.write("{}")

            repo_ret = os.path.join(tmp, "repo_retriever")
            phm.stage_retriever(tmp, src_ret, repo_ret, cards_path)
            for rel in (
                "config.json",
                "modules.json",
                "1_Pooling/config.json",
                "config_sentence_transformers.json",
                "sentence_bert_config.json",
                "ror_v2_16/ror_vectors.pt",
                "ror_v2_16/ror_cards.jsonl.gz",
                "logs/train_log.txt",
                "logs/train_summary.json",
                "evaluation/stage1_retrieval_eval.json",
                "README.md",
            ):
                self.assertTrue(os.path.isfile(os.path.join(repo_ret, rel)), f"Missing {rel}")

            src_set = os.path.join(tmp, "src_set_model")
            os.makedirs(os.path.join(src_set, "final_model"), exist_ok=True)
            os.makedirs(os.path.join(src_set, "stage2a"), exist_ok=True)
            for fname in (
                "config.json",
                "model.safetensors",
                "head.safetensors",
                "set_model_config.json",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ):
                with open(os.path.join(src_set, "final_model", fname), "w", encoding="utf-8") as f:
                    f.write("{}")
            for rel in (
                os.path.join("stage2a", "train_stage2a_log.txt"),
                os.path.join("stage2a", "stage2a_summary.json"),
                "train_final_log.txt",
            ):
                with open(os.path.join(src_set, rel), "w", encoding="utf-8") as f:
                    f.write("{}")
            with open(os.path.join(tmp, "data", "splits", "platt_params.json"), "w", encoding="utf-8") as f:
                f.write('{"a": 1.0, "b": 0.0}')
            with open(
                os.path.join(tmp, "data", "splits", "final_evaluation_scorecard.json"), "w", encoding="utf-8"
            ) as f:
                f.write("{}")
            os.makedirs(os.path.join(tmp, "data", "benchmarks"), exist_ok=True)
            with open(os.path.join(tmp, "data", "benchmarks", "wild_400_scorecard.json"), "w", encoding="utf-8") as f:
                json.dump(raw, f)

            repo_set = os.path.join(tmp, "repo_set_model")
            phm.stage_set_model(tmp, src_set, repo_set, cards_path)
            for rel in (
                "config.json",
                "model.safetensors",
                "head.safetensors",
                "set_model_config.json",
                "set_model.py",
                "ror_v2_16/ror_cards.jsonl.gz",
                "logs/train_stage2a_log.txt",
                "logs/stage2a_summary.json",
                "logs/train_final_log.txt",
                "evaluation/platt_params.json",
                "evaluation/final_evaluation_scorecard.json",
                "evaluation/wild_400_scorecard.json",
                "README.md",
            ):
                self.assertTrue(os.path.isfile(os.path.join(repo_set, rel)), f"Missing {rel}")

            spec = importlib.util.spec_from_file_location("staged_set_model", os.path.join(repo_set, "set_model.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertEqual(mod.load_ror_cards(repo_set), {"https://ror.org/01": "[01] Test Org"})

            src_fast = os.path.join(tmp, "src_fast")
            os.makedirs(os.path.join(src_fast, "bundle", "retriever"), exist_ok=True)
            os.makedirs(os.path.join(src_fast, "bundle", "set_model"), exist_ok=True)
            for top_fn in ("scorer.safetensors", "reviewer.safetensors", "router.safetensors"):
                with open(os.path.join(src_fast, "bundle", top_fn), "w", encoding="utf-8") as f:
                    f.write("{}")
            for fname in (
                "config.json",
                "model.safetensors",
                "retriever_config.json",
                "sentencepiece.bpe.model",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ):
                with open(os.path.join(src_fast, "bundle", "retriever", fname), "w", encoding="utf-8") as f:
                    f.write("{}")
            for fname in (
                "config.json",
                "model.safetensors",
                "head.safetensors",
                "set_model_config.json",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "done.json",
            ):
                with open(os.path.join(src_fast, "bundle", "set_model", fname), "w", encoding="utf-8") as f:
                    f.write("{}")
            with open(os.path.join(src_fast, "bundle", "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "schema": "funder-fast-v1",
                        "records_sha256": "abc123",
                        "primary_seed": 1363,
                        "calibration_fold0": {"calibration": {"a": 0.566, "b": -0.403}},
                        "sha256": {},
                    },
                    f,
                )
            with open(os.path.join(src_fast, "fit_summary.json"), "w", encoding="utf-8") as f:
                json.dump({"bundle_dir": "/tmp/work/fast_out/bundle", "schema": "funder-fast-v1"}, f)
            with open(os.path.join(src_fast, "fast_fit.log"), "w", encoding="utf-8") as f:
                f.write("[step1] loaded /tmp/work/dataset/data/splits\n")
            with open(os.path.join(src_fast, "final_evaluation_scorecard_fast.json"), "w", encoding="utf-8") as f:
                json.dump({"model_dir": "/tmp/work/fast_out/bundle", "by_split": {}}, f)
            with open(os.path.join(src_fast, "final_evaluation_scorecard_fast_int8.json"), "w", encoding="utf-8") as f:
                json.dump({"model_dir": "/tmp/work/fast_out/bundle", "by_split": {}}, f)
            with open(os.path.join(src_fast, "compare_full_vs_fast.json"), "w", encoding="utf-8") as f:
                json.dump({"predictions_dir_a": "/tmp/work/preds_full", "comparisons": {}}, f)
            with open(os.path.join(src_fast, "benchmark_match_fast_report.json"), "w", encoding="utf-8") as f:
                json.dump({"inputs": {"records": "/tmp/work/dataset/data/ror_records", "fast_model": "/tmp/work/fast_out/bundle"}}, f)
            raw_with_fast = phm.copy.deepcopy(raw)
            raw_with_fast["metadata"]["prediction_metadata"]["fast_model"] = "/tmp/work/fast_out/bundle"
            with open(os.path.join(src_fast, "wild_400_scorecard_full_and_fast.json"), "w", encoding="utf-8") as f:
                json.dump(raw_with_fast, f)

            repo_fast = os.path.join(tmp, "repo_fast")
            phm.stage_fast_model(tmp, src_fast, repo_fast, cards_path)
            for rel in (
                "manifest.json",
                "scorer.safetensors",
                "reviewer.safetensors",
                "router.safetensors",
                "retriever/modules.json",
                "retriever/1_Pooling/config.json",
                "set_model/model.safetensors",
                "ror_v2_16/ror_cards.jsonl.gz",
                "logs/fit_summary.json",
                "logs/fast_fit.log",
                "evaluation/final_evaluation_scorecard.json",
                "evaluation/final_evaluation_scorecard_int8.json",
                "evaluation/compare_full_vs_fast.json",
                "evaluation/benchmark_match_fast.json",
                "evaluation/wild_400_scorecard.json",
                "README.md",
            ):
                self.assertTrue(os.path.isfile(os.path.join(repo_fast, rel)), f"Missing {rel}")
            self.assertFalse(os.path.exists(os.path.join(repo_fast, "set_model", "done.json")))
            from funder_set_point.fast_bundle import verify_fast_bundle
            verified_m = verify_fast_bundle(repo_fast)
            self.assertEqual(verified_m["schema"], "funder-fast-v1")
            for check_rel in (
                "logs/fit_summary.json",
                "logs/fast_fit.log",
                "evaluation/final_evaluation_scorecard.json",
                "evaluation/compare_full_vs_fast.json",
                "evaluation/benchmark_match_fast.json",
                "evaluation/wild_400_scorecard.json",
            ):
                txt = open(os.path.join(repo_fast, check_rel), encoding="utf-8").read()
                self.assertNotIn("/tmp/", txt)
                self.assertNotIn("/Users/", txt)

        fake_hf = types.ModuleType("huggingface_hub")
        fake_api = mock.MagicMock()
        fake_hf.HfApi = mock.MagicMock(return_value=fake_api)
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            phm.upload_repo("/tmp/repo", "org/repo", "Publish funder set point matching model", private=False)
        fake_api.upload_folder.assert_called_once_with(
            folder_path="/tmp/repo",
            repo_id="org/repo",
            repo_type="model",
            commit_message="Publish funder set point matching model",
            ignore_patterns=["__pycache__/**", "*.pyc", ".DS_Store"],
            delete_patterns=None,
        )

    def test_funder_matcher_input_parsing_chunking_and_resume(self) -> None:
        ror_nsf = "https://ror.org/021nxhr62"
        ror_wt = "https://ror.org/029chgv08"
        ror_rows = [
            {
                "ror_id": ror_nsf,
                "status": "active",
                "name": "National Science Foundation",
                "acronyms": ["NSF"],
                "labels": [],
                "aliases": [],
                "places": [{"city": "Alexandria", "country": "United States", "cc": "US"}],
                "types": ["funder"],
                "fundref_ids": ["100000001"],
                "relations": {},
            },
            {
                "ror_id": ror_wt,
                "status": "active",
                "name": "Wellcome Trust",
                "acronyms": ["WT"],
                "labels": [],
                "aliases": [],
                "places": [{"city": "London", "country": "United Kingdom", "cc": "GB"}],
                "types": ["funder"],
                "fundref_ids": ["100010269"],
                "relations": {},
            },
        ]

        class _FakeDenseRetriever:
            def __init__(self, *_a, **_kw):
                pass

            def search(self, queries, k):
                return [[ror_nsf, ror_wt] for _ in queries]

        class _FakeSetMatcher:
            @classmethod
            def from_pretrained(cls, *_a, **_kw):
                return cls()

            def predict(self, pairs, batch_size=32, batch_tokens=65536):
                out = []
                for q, cands in pairs:
                    target = q.split("[SIBLINGS]")[0].split("[WORK]")[0]
                    if "Wellcome" in target and ror_wt in cands:
                        out.append([(ror_wt, 0.96123)])
                    elif ror_nsf in cands:
                        out.append([(ror_nsf, 0.91234)])
                    else:
                        out.append([])
                return out

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = os.path.join(tmp, "ror_records")
            lookups_dir = os.path.join(tmp, "lookups")
            os.makedirs(rec_dir, exist_ok=True)
            os.makedirs(lookups_dir, exist_ok=True)
            with gzip.open(os.path.join(rec_dir, "records.jsonl.gz"), "wt", encoding="utf-8") as gz:
                for row in ror_rows:
                    gz.write(json.dumps(row) + "\n")
            for fn in ("withdrawn.json", "fundref_to_ror.json", "isni_to_ror.json", "grid_to_ror.json"):
                with open(os.path.join(rec_dir, fn), "w", encoding="utf-8") as f:
                    json.dump({}, f)

            with (
                mock.patch.object(match, "_DenseRetriever", _FakeDenseRetriever),
                mock.patch.object(match, "SetMatcher", _FakeSetMatcher),
            ):
                fm = match.FunderMatcher(
                    records_dir=rec_dir,
                    lookups_dir=lookups_dir,
                    retriever="mock/ret",
                    set_model="mock/set",
                )
                preds = fm.match(
                    [
                        "National Science Foundation",
                        {"id": "q_struct", "name": "Wellcome Trust", "work_countries": ["GB"]},
                        {
                            "record_id": "w_1",
                            "assertions": [
                                {"assertion_idx": 0, "funder_name": "NSF"},
                                {"assertion_idx": 1, "funder_name": "Wellcome Trust"},
                            ],
                        },
                    ]
                )
                self.assertEqual(len(preds), 4)
                self.assertEqual(preds[0], [(ror_nsf, 0.9123)])
                self.assertEqual(preds[1], [(ror_wt, 0.9612)])
                self.assertEqual(preds[2], [(ror_nsf, 0.9123)])
                self.assertEqual(preds[3], [(ror_wt, 0.9612)])

                # CLI run + chunking + --resume
                in_jsonl = os.path.join(tmp, "queries.jsonl")
                out_jsonl = os.path.join(tmp, "answers.jsonl")
                rows_in = [
                    {"id": "a", "text": "National Science Foundation"},
                    {"id": "b", "name": "Wellcome Trust", "work_countries": ["GB"]},
                    {
                        "record_id": "w2",
                        "assertions": [{"assertion_idx": 0, "funder_name": "National Science Foundation"}],
                    },
                ]
                with open(in_jsonl, "w", encoding="utf-8") as f:
                    for r in rows_in:
                        f.write(json.dumps(r) + "\n")

                # Simulate partial file with 1 complete line + 1 truncated line
                with open(out_jsonl, "w", encoding="utf-8") as f:
                    f.write(json.dumps({"id": "a", "ror_ids": [ror_nsf], "p": [0.9123]}) + "\n")
                    f.write('{"id": "b", "trunc')

                match.main(
                    [
                        "run",
                        "--input",
                        in_jsonl,
                        "--records",
                        rec_dir,
                        "--lookups",
                        lookups_dir,
                        "--retriever",
                        "mock/ret",
                        "--set-model",
                        "mock/set",
                        "--out",
                        out_jsonl,
                        "--chunk-size",
                        "1",
                        "--resume",
                    ]
                )
                with open(out_jsonl, encoding="utf-8") as f:
                    out_rows = [json.loads(line) for line in f if line.strip()]
                self.assertEqual([r["id"] for r in out_rows], ["a", "b", "w2:0"])
                self.assertEqual(out_rows[1]["ror_ids"], [ror_wt])
                self.assertEqual(out_rows[2]["ror_ids"], [ror_nsf])

                # Also test .txt input with candidates mode
                in_txt = os.path.join(tmp, "queries.txt")
                cand_out = os.path.join(tmp, "cands.jsonl")
                with open(in_txt, "w", encoding="utf-8") as f:
                    f.write("National Science Foundation\nWellcome Trust\n")
                match.main(
                    [
                        "candidates",
                        "--input",
                        in_txt,
                        "--records",
                        rec_dir,
                        "--lookups",
                        lookups_dir,
                        "--retriever",
                        "mock/ret",
                        "--out",
                        cand_out,
                    ]
                )
                with open(cand_out, encoding="utf-8") as f:
                    cand_rows = [json.loads(line) for line in f if line.strip()]
                self.assertEqual([r["id"] for r in cand_rows], ["0", "1"])
                self.assertIn(ror_nsf, cand_rows[0]["candidates"])
                self.assertIn(ror_wt, cand_rows[1]["candidates"])

                # Multi-worker (workers=2) vs single-worker (workers=1) exact equivalence
                multi_inputs = [
                    "National Science Foundation",
                    "National Science Foundation",
                    {"id": "q_struct", "name": "Wellcome Trust", "work_countries": ["GB"]},
                    {
                        "record_id": "w_multi",
                        "funding_statement": "Supported by Wellcome Trust and NSF.",
                        "assertions": [
                            {"assertion_idx": 0, "funder_name": "NSF", "award_ids": ["DMS-123"]},
                            {"assertion_idx": 1, "funder_name": "Wellcome Trust"},
                        ],
                        "work_context": {"affiliation_countries": ["US", "GB"]},
                    },
                    "",
                ]
                with (
                    match.FunderMatcher(
                        records_dir=rec_dir,
                        lookups_dir=lookups_dir,
                        retriever="mock/ret",
                        set_model="mock/set",
                        workers=1,
                    ) as fm1,
                    match.FunderMatcher(
                        records_dir=rec_dir,
                        lookups_dir=lookups_dir,
                        retriever="mock/ret",
                        set_model="mock/set",
                        workers=2,
                    ) as fm2,
                ):
                    self.assertEqual(fm1.candidates(multi_inputs), fm2.candidates(multi_inputs))
                    self.assertEqual(fm1.match(multi_inputs), fm2.match(multi_inputs))

                in_multi = os.path.join(tmp, "multi_in.jsonl")
                out_w1 = os.path.join(tmp, "out_w1.jsonl")
                out_w2 = os.path.join(tmp, "out_w2.jsonl")
                with open(in_multi, "w", encoding="utf-8") as f:
                    for i_row, item in enumerate(multi_inputs):
                        row = {"id": f"r{i_row}", "text": item} if isinstance(item, str) else item
                        f.write(json.dumps(row) + "\n")
                for workers_n, out_p in ((1, out_w1), (2, out_w2)):
                    match.main(
                        [
                            "run",
                            "--input",
                            in_multi,
                            "--records",
                            rec_dir,
                            "--lookups",
                            lookups_dir,
                            "--retriever",
                            "mock/ret",
                            "--set-model",
                            "mock/set",
                            "--out",
                            out_p,
                            "--chunk-size",
                            "2",
                            "--workers",
                            str(workers_n),
                        ]
                    )
                with open(out_w1, encoding="utf-8") as f1, open(out_w2, encoding="utf-8") as f2:
                    self.assertEqual(f1.read(), f2.read())

    def test_vectorized_set_matcher_numerical_equivalence(self) -> None:
        import contextlib
        import numpy as np

        class _FakeTensor:
            def __init__(self, arr):
                self.arr = np.asarray(arr)
                self.device = types.SimpleNamespace(type="cpu")

            @property
            def shape(self):
                return self.arr.shape

            def __getitem__(self, idx):
                if isinstance(idx, _FakeTensor):
                    idx = idx.arr
                return _FakeTensor(self.arr[idx])

            def __setitem__(self, idx, val):
                self.arr[idx] = val.arr if isinstance(val, _FakeTensor) else val

            def __eq__(self, other):
                return _FakeTensor(self.arr == other)

            def float(self):
                return _FakeTensor(self.arr.astype(np.float32))

            def cpu(self):
                return self

            def numpy(self):
                return self.arr

            def tolist(self):
                return self.arr.tolist()

            def to(self, *_a, **_kw):
                return self

            def pin_memory(self):
                return self

        class _FakeTorch:
            long = np.int64
            float32 = np.float32
            bfloat16 = np.float32

            @staticmethod
            def device(name):
                return types.SimpleNamespace(type=str(name).split(":")[0])

            @staticmethod
            def full(shape, fill_value, dtype=None):
                return _FakeTensor(np.full(shape, fill_value, dtype=dtype or np.int64))

            @staticmethod
            def zeros(shape, dtype=None):
                return _FakeTensor(np.zeros(shape, dtype=dtype or np.float32))

            @staticmethod
            def tensor(data, dtype=None):
                return _FakeTensor(np.array(data, dtype=dtype))

            @staticmethod
            def from_numpy(arr):
                return _FakeTensor(arr)

            @staticmethod
            def cat(tensors):
                return _FakeTensor(np.concatenate([t.arr for t in tensors]))

            @staticmethod
            @contextlib.contextmanager
            def autocast(**_kw):
                yield

        records = {
            "https://ror.org/01": "alpha card",
            "https://ror.org/02": "beta card",
            "https://ror.org/03": "gamma card",
            "https://ror.org/04": "delta card",
        }
        logit_map = {
            "https://ror.org/01": -100.0,
            "https://ror.org/02": 0.0,
            "https://ror.org/03": 100.0,
            "https://ror.org/04": 0.345678,
        }
        items = [
            ("[TARGET] name: alpha", ["https://ror.org/01", "https://ror.org/02", "https://ror.org/03", "https://ror.org/04"]),
            ("[TARGET] name: empty", []),
            ("[TARGET] name: beta ; award: 123", ["https://ror.org/04", "https://ror.org/01"]),
            ("[TARGET] name: gamma [SIBLINGS] name: alpha [WORK] cc: US", ["https://ror.org/03", "https://ror.org/02"]),
            ("[TARGET] name: delta [STATEMENT] Funded by delta.", ["https://ror.org/02", "https://ror.org/04", "https://ror.org/03"]),
        ]

        class _DeterministicModel:
            def __init__(self, packer):
                self.packer = packer
                self.tok_to_logit = {tuple(packer.ctok[rid]): val for rid, val in logit_map.items()}

            def eval(self):
                return self

            def __call__(self, ids, mask, seg, n):
                bsz = ids.shape[0]
                out = np.zeros((bsz, n), dtype=np.float32)
                for b in range(bsz):
                    for c_idx in range(n):
                        c_toks = tuple(ids.arr[b][seg.arr[b] == c_idx].tolist())
                        if c_toks:
                            out[b, c_idx] = self.tok_to_logit[c_toks]
                return _FakeTensor(out)

            def forward_packed(self, ids, cand, cnt, cu, m):
                n_cands = len(cnt.arr)
                out = np.zeros(n_cands, dtype=np.float32)
                for c_idx in range(n_cands):
                    c_toks = tuple(ids.arr[cand.arr == c_idx].tolist())
                    out[c_idx] = self.tok_to_logit[c_toks]
                return _FakeTensor(out)

        packer = hub_set_model.Packer(_MiniTokenizer(), records)
        cfg = {
            "threshold": 0.5,
            "calibration": {"a": 0.664967, "b": -0.143727},
            "calibration_by_mode": {
                "mode1": {"a": 0.707231, "b": -0.05199},
                "contextual": {"a": 0.65002, "b": -0.191547},
            },
        }
        sm = hub_set_model.SetMatcher.__new__(hub_set_model.SetMatcher)
        sm.cfg = cfg
        sm.device = _FakeTorch.device("cpu")
        sm.packer = packer
        sm.model = _DeterministicModel(packer)

        # Scalar reference matching original round(v, 4) + calibrate(z, a, b)
        ref_scores = [[round(logit_map[rid], 4) for rid in cands] for _, cands in items]
        ref_probs = []
        for (q_text, cands), zz in zip(items, ref_scores):
            a, b = hub_set_model.resolve_query_calibration(cfg, q_text)
            ref_probs.append([(rid, hub_set_model.calibrate(v, a, b)) for rid, v in zip(cands, zz)])
        ref_preds = [[(rid, p) for rid, p in row if p >= 0.5] for row in ref_probs]

        with mock.patch.object(hub_set_model, "torch", _FakeTorch):
            for is_packed in (False, True):
                sm.packed = is_packed
                got_scores = sm.scores(items, batch_size=2, batch_tokens=64)
                got_probs = sm.probabilities(items, batch_size=2, batch_tokens=64)
                got_preds = sm.predict(items, batch_size=2, batch_tokens=64)

                self.assertEqual(got_scores, ref_scores)
                self.assertEqual(len(got_probs), len(ref_probs))
                for got_row, ref_row in zip(got_probs, ref_probs):
                    self.assertEqual([r for r, _ in got_row], [r for r, _ in ref_row])
                    for (_, gp), (_, rp) in zip(got_row, ref_row):
                        self.assertIsInstance(gp, float)
                        self.assertAlmostEqual(gp, rp, places=6)
                self.assertEqual(len(got_preds), len(ref_preds))
                for got_row, ref_row in zip(got_preds, ref_preds):
                    self.assertEqual([r for r, _ in got_row], [r for r, _ in ref_row])
                    for (_, gp), (_, rp) in zip(got_row, ref_row):
                        self.assertIsInstance(gp, float)
                        self.assertAlmostEqual(gp, rp, places=6)

    def test_docs_inference_prose_clean(self) -> None:
        for rel_path in ("docs/inference.md", "docs/jobs.md"):
            doc_path = os.path.join(ROOT_DIR, *rel_path.split("/"))
            with open(doc_path, encoding="utf-8") as f:
                doc_text = f.read()
            phm.validate_readme_prose(doc_text, rel_path)

    def test_shuffle_seed_parity_and_error_cleanup(self) -> None:
        import threading
        import time

        ror_nsf = "https://ror.org/021nxhr62"
        ror_wt = "https://ror.org/029chgv08"
        ror_most = "https://ror.org/027s68j25"
        extra_rors = [f"https://ror.org/09fill{i:03d}" for i in range(6)]
        ror_rows = [
            {
                "ror_id": ror_nsf,
                "status": "active",
                "name": "National Science Foundation",
                "acronyms": ["NSF"],
                "labels": [],
                "aliases": [],
                "places": [{"city": "Alexandria", "country": "United States", "cc": "US"}],
                "types": ["funder"],
                "fundref_ids": ["100000001"],
                "relations": {},
            },
            {
                "ror_id": ror_wt,
                "status": "active",
                "name": "Wellcome Trust",
                "acronyms": ["WT"],
                "labels": [],
                "aliases": [],
                "places": [{"city": "London", "country": "United Kingdom", "cc": "GB"}],
                "types": ["funder"],
                "fundref_ids": ["100010269"],
                "relations": {},
            },
            {
                "ror_id": ror_most,
                "status": "active",
                "name": "Ministry of Science and Technology",
                "acronyms": ["MOST"],
                "labels": [],
                "aliases": [],
                "places": [{"city": "Beijing", "country": "China", "cc": "CN"}],
                "types": ["funder"],
                "fundref_ids": ["501100002855"],
                "relations": {},
            },
        ] + [
            {
                "ror_id": rid,
                "status": "active",
                "name": f"Filler Org {i}",
                "acronyms": [f"FO{i}"],
                "labels": [],
                "aliases": [],
                "places": [],
                "types": ["funder"],
                "fundref_ids": [],
                "relations": {},
            }
            for i, rid in enumerate(extra_rors)
        ]

        dense_pool = [ror_nsf, ror_wt, ror_most] + extra_rors

        class _FakeDenseRetriever:
            def __init__(self, *_a, **_kw):
                pass

            def search(self, queries, k):
                return [list(dense_pool) for _ in queries]

        class _FakeSetMatcher:
            @classmethod
            def from_pretrained(cls, *_a, **_kw):
                return cls()

            def predict(self, pairs, batch_size=32, batch_tokens=65536):
                return [[(cands[0], 0.9)] if cands else [] for _, cands in pairs]

        reproducer_inputs = [
            "[TARGET] name: National Science Foundation ; award: DMS-123",
            "[TARGET] name: National Science Foundation [WORK] cc: US",
            {"id": "flat1", "text": "[TARGET] name: Wellcome Trust ; scheme: Foo"},
            {"id": "struct_work_type_only", "name": "National Science Foundation", "work_type": "article"},
            {
                "id": "struct_blocked_sib",
                "name": "National Science Foundation",
                "siblings": [
                    {
                        "funder_name": "MOST",
                        "asserted_funder_ids": [
                            {"type": "fundref", "id": "501100004826", "asserted_by": "publisher"}
                        ],
                    }
                ],
            },
            {
                "id": "struct_sib_no_src",
                "name": "National Science Foundation",
                "siblings": [
                    {
                        "funder_name": "Wellcome Trust",
                        "asserted_funder_ids": [{"type": "ror", "id": ror_wt}],
                    }
                ],
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = os.path.join(tmp, "ror_records")
            lookups_dir = os.path.join(tmp, "lookups")
            os.makedirs(rec_dir, exist_ok=True)
            os.makedirs(lookups_dir, exist_ok=True)
            with gzip.open(os.path.join(rec_dir, "records.jsonl.gz"), "wt", encoding="utf-8") as gz:
                for row in ror_rows:
                    gz.write(json.dumps(row) + "\n")
            for fn in ("withdrawn.json", "fundref_to_ror.json", "isni_to_ror.json", "grid_to_ror.json"):
                with open(os.path.join(rec_dir, fn), "w", encoding="utf-8") as f:
                    json.dump({}, f)
            with open(os.path.join(lookups_dir, "china_provincial_nsf_ror_review.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "nsfc_01h0zpd94_fundref_cleanup_list": [
                            {"fundref_id": "501100004826", "remove_from_01h0zpd94": True}
                        ]
                    },
                    f,
                )

            with (
                mock.patch.object(match, "_DenseRetriever", _FakeDenseRetriever),
                mock.patch.object(match, "SetMatcher", _FakeSetMatcher),
            ):
                with (
                    match.FunderMatcher(
                        records_dir=rec_dir,
                        lookups_dir=lookups_dir,
                        retriever="mock/ret",
                        set_model="mock/set",
                        workers=1,
                    ) as fm1,
                    match.FunderMatcher(
                        records_dir=rec_dir,
                        lookups_dir=lookups_dir,
                        retriever="mock/ret",
                        set_model="mock/set",
                        workers=2,
                    ) as fm2,
                ):
                    ref_cands = []
                    for idx, item in enumerate(reproducer_inputs):
                        for _, _, rec, fidx, mode in match._normalize_item(item, idx, fm1.blocked_fundrefs):
                            merged, _ = fm1.cand_gen.merge_and_shuffle_candidates(
                                rec,
                                fidx,
                                mode,
                                dense_ror_ids=dense_pool,
                                dense_k=fm1.dense_k,
                                cap=fm1.cap,
                                seed=fm1.seed,
                                shuffle=True,
                            )
                            ref_cands.append(merged)

                    self.assertEqual(fm1.candidates(reproducer_inputs), ref_cands)
                    self.assertEqual(fm2.candidates(reproducer_inputs), ref_cands)

                # BaseException (KeyboardInterrupt) during FunderMatcher.__init__ cleans up worker pool
                class _InterruptSetMatcher:
                    @classmethod
                    def from_pretrained(cls, *_a, **_kw):
                        raise KeyboardInterrupt("aborted")

                with mock.patch.object(match, "SetMatcher", _InterruptSetMatcher):
                    with self.assertRaises(KeyboardInterrupt):
                        match.FunderMatcher(
                            records_dir=rec_dir,
                            lookups_dir=lookups_dir,
                            retriever="mock/ret",
                            set_model="mock/set",
                            workers=2,
                        )
                self.assertEqual(match._FORK_CAND_GENS, {})

                # Immediate abort in match.main("run") if set_model.predict raises while chunk 2 is blocked
                bg_entered = threading.Event()
                bg_release = threading.Event()
                orig_solve = match.FunderMatcher._solve_lex_tasks

                def _blocking_solve(self_fm, plan, abort_event=None):
                    bg_entered.set()
                    if abort_event is not None:
                        abort_event.wait(timeout=10.0)
                        return []
                    bg_release.wait(timeout=10.0)
                    return orig_solve(self_fm, plan, abort_event=abort_event)

                t_abort: list[float | None] = [None]

                class _FailingSetMatcher:
                    @classmethod
                    def from_pretrained(cls, *_a, **_kw):
                        return cls()

                    def predict(self, pairs, batch_size=32, batch_tokens=65536):
                        bg_entered.wait(timeout=2.0)
                        t_abort[0] = time.perf_counter()
                        raise RuntimeError("CUDA OOM")

                in_abort = os.path.join(tmp, "abort_in.txt")
                out_abort = os.path.join(tmp, "abort_out.jsonl")
                with open(in_abort, "w", encoding="utf-8") as f:
                    f.write("National Science Foundation\nWellcome Trust\n")

                try:
                    with (
                        mock.patch.object(match, "SetMatcher", _FailingSetMatcher),
                        mock.patch.object(match.FunderMatcher, "_solve_lex_tasks", _blocking_solve),
                    ):
                        with self.assertRaisesRegex(RuntimeError, "CUDA OOM"):
                            match.main(
                                [
                                    "run",
                                    "--input",
                                    in_abort,
                                    "--records",
                                    rec_dir,
                                    "--lookups",
                                    lookups_dir,
                                    "--retriever",
                                    "mock/ret",
                                    "--set-model",
                                    "mock/set",
                                    "--out",
                                    out_abort,
                                    "--chunk-size",
                                    "1",
                                    "--workers",
                                    "2",
                                ]
                            )
                        self.assertIsNotNone(t_abort[0])
                        self.assertLess(time.perf_counter() - t_abort[0], 2.0)
                finally:
                    bg_release.set()

    def test_dense_retriever_no_cuda_autocast_on_cpu(self) -> None:
        class _FakeOut:
            device = types.SimpleNamespace(type="cpu")

            def float(self):
                return self

        class _FakeST:
            max_seq_length = 128
            prompts = {"query": "query: "}

            def encode(self, texts, **_kw):
                return _FakeOut()

        class _NoCudaAutocastTorch:
            @staticmethod
            def autocast(**_kw):
                raise AssertionError("torch.autocast should not be entered when device is CPU")

            class cuda:
                @staticmethod
                def is_bf16_supported():
                    return True

        ret = match._DenseRetriever.__new__(match._DenseRetriever)
        ret.device = types.SimpleNamespace(type="cpu")
        ret.model = _FakeST()
        ret.batch_size = 512

        with mock.patch.dict(sys.modules, {"torch": _NoCudaAutocastTorch}):
            out = ret._encode(["hello"], "query", 384)
        self.assertEqual(out.device.type, "cpu")

    def test_subprocess_run_abort_with_real_workers_no_atexit_hang(self) -> None:
        import subprocess

        ror_nsf = "https://ror.org/021nxhr62"
        ror_wt = "https://ror.org/029chgv08"
        ror_rows = [
            {
                "ror_id": ror_nsf,
                "status": "active",
                "name": "National Science Foundation",
                "acronyms": ["NSF"],
                "labels": [],
                "aliases": [],
                "places": [{"city": "Alexandria", "country": "United States", "cc": "US"}],
                "types": ["funder"],
                "fundref_ids": ["100000001"],
                "relations": {},
            },
            {
                "ror_id": ror_wt,
                "status": "active",
                "name": "Wellcome Trust",
                "acronyms": ["WT"],
                "labels": [],
                "aliases": [],
                "places": [{"city": "London", "country": "United Kingdom", "cc": "GB"}],
                "types": ["funder"],
                "fundref_ids": ["100010269"],
                "relations": {},
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = os.path.join(tmp, "ror_records")
            lookups_dir = os.path.join(tmp, "lookups")
            os.makedirs(rec_dir, exist_ok=True)
            os.makedirs(lookups_dir, exist_ok=True)
            with gzip.open(os.path.join(rec_dir, "records.jsonl.gz"), "wt", encoding="utf-8") as gz:
                for row in ror_rows:
                    gz.write(json.dumps(row) + "\n")
            for fn in ("withdrawn.json", "fundref_to_ror.json", "isni_to_ror.json", "grid_to_ror.json"):
                with open(os.path.join(rec_dir, fn), "w", encoding="utf-8") as f:
                    json.dump({}, f)

            in_path = os.path.join(tmp, "in.txt")
            out_path = os.path.join(tmp, "out.jsonl")
            # 128 distinct lines with chunk_size=64 -> chunk 2 has 64 real tasks on real _lex_pool
            with open(in_path, "w", encoding="utf-8") as f:
                for i in range(128):
                    f.write(f"National Science Foundation Grant {i} " + ("x " * 80) + "\n")

            src_dir = os.path.join(ROOT_DIR, "src")
            child_code = f"""
import sys, time
sys.path.insert(0, {src_dir!r})
from funder_set_point import match

class _Ret:
    def __init__(self, *_a, **_kw): pass
    def search(self, queries, k): return [[{ror_nsf!r}, {ror_wt!r}] for _ in queries]

class _Set:
    @classmethod
    def from_pretrained(cls, *_a, **_kw): return cls()
    def predict(self, pairs, batch_size=32, batch_tokens=65536):
        time.sleep(0.05)
        raise RuntimeError("CUDA OOM")

match._DenseRetriever = _Ret
match.SetMatcher = _Set
match.main([
    "run",
    "--input", {in_path!r},
    "--records", {rec_dir!r},
    "--lookups", {lookups_dir!r},
    "--retriever", "mock/ret",
    "--set-model", "mock/set",
    "--out", {out_path!r},
    "--chunk-size", "64",
    "--workers", "2",
])
"""
            env = dict(os.environ, PYTHONPATH=src_dir)
            res = subprocess.run(
                [sys.executable, "-c", child_code],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("CUDA OOM", res.stderr)


if __name__ == "__main__":
    unittest.main()
