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
        phm.validate_readme_prose(ret_md, "retriever README.md")
        phm.validate_readme_prose(set_md, "set_model README.md")
        for forbidden in (r"\bv2\.1\b", r"\bv3\.1\b", r"\bv2_1\b", r"\bv3_1\b"):
            self.assertIsNone(re.search(forbidden, ret_md))
            self.assertIsNone(re.search(forbidden, set_md))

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


if __name__ == "__main__":
    unittest.main()
