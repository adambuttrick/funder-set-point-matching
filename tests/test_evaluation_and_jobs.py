"""Unit tests for evaluation metrics, model comparison, wild_eval, and jobs/scripts contracts."""
from __future__ import annotations

import gzip
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest

from funder_set_point import compare_models, evaluate_scorecard, wild_eval

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
JOBS_DIR = os.path.join(ROOT_DIR, "jobs")
SCRIPTS_DIR = os.path.join(ROOT_DIR, "scripts")


def _write_gz_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as gz:
        for row in rows:
            gz.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: str, obj: object) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _make_minimal_dataset(dataset_dir: str) -> None:
    data_dir = os.path.join(dataset_dir, "data")
    _write_gz_jsonl(
        os.path.join(data_dir, "ror_records", "records.jsonl.gz"),
        [{"ror_id": "https://ror.org/021nxhr62", "name": "National Science Foundation"}],
    )
    _write_json(os.path.join(data_dir, "ror_records", "withdrawn.json"), {})
    _write_json(os.path.join(data_dir, "ror_records", "fundref_to_ror.json"), {})
    _write_json(os.path.join(data_dir, "ror_records", "isni_to_ror.json"), {})
    _write_json(os.path.join(data_dir, "ror_records", "grid_to_ror.json"), {})
    _write_gz_jsonl(os.path.join(data_dir, "splits", "ror_strata_metadata.json.gz"), [{}])
    _write_gz_jsonl(
        os.path.join(data_dir, "splits", "train_works.jsonl.gz"),
        [{"record_id": "w1", "assertions": [{"funder_name": "NSF", "ror_labels": {}}]}],
    )
    _write_gz_jsonl(
        os.path.join(data_dir, "splits", "train_focal_assertions.jsonl.gz"),
        [
            {
                "record_id": "w1",
                "assertion_idx": 0,
                "supported_modes": ["funder_string"],
                "split_origin": "master_annotated",
                "discrete_split": "crossref_unmatched",
                "label_status": "gold_human",
                "sample_weight": 1.0,
                "named_ror_ids": ["https://ror.org/021nxhr62"],
                "ror_ids_target_only": [],
            }
        ],
    )
    _write_json(os.path.join(data_dir, "splits", "cleaned_train_focal_manifest.json"), {"quarantined_keys": []})
    _write_gz_jsonl(
        os.path.join(data_dir, "retriever_extra", "train.jsonl.gz"),
        [{"query": "[TARGET] name: NSF", "pos": "https://ror.org/021nxhr62", "weight": 1.0}],
    )
    _write_gz_jsonl(
        os.path.join(data_dir, "stage2a_pretrain", "train.jsonl.gz"),
        [
            {
                "record_id": "p1",
                "assertion_idx": 0,
                "mode": "funder_string",
                "s": "[TARGET] name: NSF",
                "c": ["https://ror.org/021nxhr62"],
                "y": [1.0],
            }
        ],
    )
    _write_gz_jsonl(
        os.path.join(data_dir, "extra_works", "real_mined_works.jsonl.gz"),
        [{"record_id": "rm1", "assertions": [{"funder_name": "NSF"}]}],
    )
    _write_gz_jsonl(
        os.path.join(data_dir, "extra_works", "minimal_pair_works.jsonl.gz"),
        [{"record_id": "mp1", "assertions": [{"funder_name": "NSF"}]}],
    )
    os.makedirs(os.path.join(data_dir, "benchmarks"), exist_ok=True)
    with open(os.path.join(data_dir, "benchmarks", "wild_400_works.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"record_id": "wild:1", "assertions": [{"funder_name": "NSF"}]}) + "\n")
    with open(os.path.join(data_dir, "benchmarks", "wild_400_annotations.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"queue_id": "q1", "ror_ids": ["https://ror.org/021nxhr62"]}) + "\n")


class TestJobsContracts(unittest.TestCase):
    def test_shell_scripts_syntax_executable_and_clean(self) -> None:
        expected_scripts = [
            "lib.sh",
            "submit.sh",
            "stage1.sh",
            "stage2a.sh",
            "stage2_fold.sh",
            "stage2_final.sh",
            "match.sh",
            "evaluate.sh",
            "teacher_shard.sh",
        ]
        for name in expected_scripts:
            p = os.path.join(JOBS_DIR, name)
            self.assertTrue(os.path.exists(p), f"missing {p}")
            self.assertTrue(os.access(p, os.X_OK), f"not executable: {p}")
            res = subprocess.run(["bash", "-n", p], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"bash -n failed for {name}: {res.stderr}")

        # Zero /Users/ or v2_1/v3_1 leaks across jobs/ and scripts/
        for directory in (JOBS_DIR, SCRIPTS_DIR):
            for fname in os.listdir(directory):
                fpath = os.path.join(directory, fname)
                if not os.path.isfile(fpath):
                    continue
                with open(fpath, encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                self.assertIsNone(
                    re.search(r"/Users/[A-Za-z0-9_.-]+", content),
                    f"Hardcoded /Users/... path in {fpath}",
                )
                for bad_tok in (r"\bv2_1\b", r"\bv3_1\b", r"\bv2\.1\b", r"\bv3\.1\b"):
                    self.assertIsNone(
                        re.search(bad_tok, content),
                        f"Forbidden version token matching {bad_tok!r} in {fpath}",
                    )

    def test_stage_dataset_to_local_and_direct_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = os.path.join(tmp, "dataset")
            _make_minimal_dataset(dataset_dir)

            work1 = os.path.join(tmp, "work1")
            cmd1 = (
                f'set -euo pipefail; export WORK="{work1}" DATASET_DIR="{dataset_dir}" CODE="{ROOT_DIR}"; '
                f'source "{JOBS_DIR}/lib.sh"; stage_dataset_to_local; '
                f'test -f "$ROOT_DIR/data/ror_records/records.jsonl.gz"; '
                f'test -f "$ROOT_DIR/data/splits/ror_strata_metadata.json.gz"; '
                f'test -f "$ROOT_DIR/data/splits/.staged" || test -f "$ROOT_DIR/data/.staged"'
            )
            res1 = subprocess.run(["bash", "-c", cmd1], capture_output=True, text=True)
            self.assertEqual(res1.returncode, 0, f"stage_dataset_to_local failed: {res1.stderr}")

            work2 = os.path.join(tmp, "work2")
            cmd2 = (
                f'set -euo pipefail; export WORK="{work2}" DATASET_DIR="{dataset_dir}" STAGE_LOCAL=0 CODE="{ROOT_DIR}"; '
                f'source "{JOBS_DIR}/lib.sh"; stage_dataset_to_local; '
                f'test "$ROOT_DIR" = "{dataset_dir}"'
            )
            res2 = subprocess.run(["bash", "-c", cmd2], capture_output=True, text=True)
            self.assertEqual(res2.returncode, 0, f"STAGE_LOCAL=0 failed: {res2.stderr}")

    def test_job_scripts_cli_flags_accepted_by_python_parsers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = os.path.join(tmp, "dataset")
            _make_minimal_dataset(dataset_dir)
            bucket_root = os.path.join(tmp, "bucket", "funder-set-point-matching")
            invocations_log = os.path.join(tmp, "invocations.jsonl")
            shim_py = os.path.join(tmp, "shim_py.py")
            shim_code = f'''#!{sys.executable}
import json, os, sys

REAL_SRC = {os.path.join(ROOT_DIR, "src")!r}
if REAL_SRC not in sys.path:
    sys.path.insert(0, REAL_SRC)

LOG_PATH = {invocations_log!r}

if len(sys.argv) >= 2 and sys.argv[1] == "-":
    code = sys.stdin.read()
    sys.argv = sys.argv[1:]
    exec(compile(code, "<stdin>", "exec"), {{"__name__": "__main__"}})
    sys.exit(0)

if len(sys.argv) >= 3 and sys.argv[1] == "-c":
    code = sys.argv[2]
    if "import torch" in code:
        print("torch 2.6.0 cuda True 1")
        sys.exit(0)
    if "import flash_attn" in code:
        print("flash_attn 2.7.4.post1")
        sys.exit(0)
    exec(compile(code, "<inline>", "exec"), {{"__name__": "__main__"}})
    sys.exit(0)

if len(sys.argv) >= 3 and sys.argv[1] == "-m":
    mod = sys.argv[2]
    argv = sys.argv[3:]
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps({{"module": mod, "argv": argv}}) + "\\n")

    if mod == "funder_set_point.stage1_retriever":
        from funder_set_point.stage1_retriever import build_parser
        args = build_parser().parse_args(argv)
        if args.command == "run_all":
            os.makedirs(os.path.join(args.work_dir, "retriever", "model"), exist_ok=True)
            os.makedirs(args.out_candidates_dir, exist_ok=True)
            open(os.path.join(args.work_dir, "train_rows.jsonl.gz"), "wb").write(b"ok")
            open(os.path.join(args.work_dir, "retriever", "ror_vectors.pt"), "wb").write(b"ok")
            open(args.out_eval_json, "w").write("{{\\"ok\\":true}}")
            ext = "parquet" if args.cache_format == "parquet" else "jsonl.gz"
            for sp in ("train", "val", "test", "unseen_organizations", "benchmark_v2_16_aligned"):
                open(os.path.join(args.out_candidates_dir, f"{{sp}}_candidates.{{ext}}"), "wb").write(b"ok")
        elif args.command == "cache_extra_works":
            os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
            open(args.out_path, "wb").write(b"ok")
    elif mod == "funder_set_point.stage2_set_model":
        from funder_set_point.stage2_set_model import build_parser
        args = build_parser().parse_args(argv)
        if args.cmd == "pretrain_stage2a":
            os.makedirs(os.path.join(args.out_dir, "stage2a_model"), exist_ok=True)
            open(os.path.join(args.out_dir, "stage2a_summary.json"), "w").write("{{\\"ok\\":true}}")
        elif args.cmd == "train_fold":
            os.makedirs(os.path.join(args.out_dir, f"fold_{{args.fold}}", "model"), exist_ok=True)
            open(os.path.join(args.out_dir, f"oof_fold_{{args.fold}}.parquet"), "wb").write(b"ok")
        elif args.cmd == "audit_and_calibrate":
            os.makedirs(args.out_dir, exist_ok=True)
            open(args.out_audit_json, "w").write("{{\\"ok\\":true}}")
            open(args.out_cleaned_manifest, "w").write("{{\\"ok\\":true}}")
            open(args.out_platt_json, "w").write("{{\\"a\\":1.0,\\"b\\":0.0}}")
        elif args.cmd == "train_final":
            os.makedirs(os.path.join(args.out_dir, "final_model"), exist_ok=True)
    elif mod == "funder_set_point.evaluate_scorecard":
        from funder_set_point.evaluate_scorecard import build_parser
        args = build_parser().parse_args(argv)
        os.makedirs(os.path.dirname(args.out_scorecard_json), exist_ok=True)
        os.makedirs(args.out_predictions_dir, exist_ok=True)
        open(args.out_scorecard_json, "w").write("{{\\"ok\\":true}}")
    elif mod == "funder_set_point.wild_eval":
        from funder_set_point.wild_eval import build_parser
        args = build_parser().parse_args(argv)
        if args.cmd == "infer":
            os.makedirs(os.path.dirname(args.out_json_gz), exist_ok=True)
            open(args.out_json_gz, "wb").write(b"ok")
        elif args.cmd == "score":
            os.makedirs(os.path.dirname(args.out_scorecard), exist_ok=True)
            open(args.out_scorecard, "w").write("{{\\"ok\\":true}}")
    elif mod == "funder_set_point.match":
        from funder_set_point.match import build_parser
        args = build_parser().parse_args(argv)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        open(args.out, "w").write("{{\\"id\\":\\"0\\",\\"ror_ids\\":[],\\"p\\":[]}}\\n")
    else:
        raise RuntimeError(f"Unexpected module: {{mod}}")
    sys.exit(0)

raise RuntimeError(f"Unexpected shim invocation: {{sys.argv}}")
'''
            with open(shim_py, "w", encoding="utf-8") as f:
                f.write(shim_code)
            os.chmod(shim_py, 0o755)

            _job_override_keys = {
                "AUDIT_ARGS", "AUGMENT", "BASE_WEIGHT_SHARE", "BATCH_SIZE", "BUCKET", "BUCKET_ROOT",
                "CACHE_FORMAT", "CANDIDATES_DIR", "CARD_MAX_TOKENS", "CLEANED_MANIFEST", "CODE",
                "CONCURRENCY", "DATASET", "DATASET_DIR", "DEDUP_CACHE", "ENCODE_BATCH_SIZE", "EPOCHS",
                "EVAL_ARGS", "EVAL_BATCH_SIZE", "EVAL_BATCH_TOKENS", "EVAL_BOOTSTRAP", "EVAL_OUT",
                "EXTRA_TRAIN_ROWS", "EXTRA_WORKS_JSONL", "FAST", "FAST_ARGS", "FAST_CACHE", "FAST_MODEL",
                "FAST_MODEL_DIR", "FAST_OUT", "FOLD", "FOLDS", "FORCE", "GRADIENT_CHECKPOINTING", "HF_BIN",
                "IMAGE", "INIT_MODEL", "INPUT", "MASK_MENTIONS", "MATCH_ARGS", "MAX_TOKENS", "MODE",
                "MODEL_DIR", "MODEL_REPO", "MODEL_REVISION", "NAMESPACE", "NUM_FOLDS", "OUT", "PARTITION",
                "POS_WEIGHT", "PRETRAIN_ROWS", "PROCS_PER_GPU", "QUANTIZE_INDEX", "REBUILD_PRETRAIN",
                "RETRIEVER", "RETRIEVER_BASE", "RETRIEVER_REPO", "RETRIEVER_REV", "ROOT_DIR", "RUN_DIR",
                "RUN_EVAL", "RUN_ID", "RUN_SCORECARD", "RUN_TESTS", "RUN_WILD", "SCORE_ARGS", "SCORE_PY",
                "SCORE_TIMEOUT", "SCORES_PATH", "SET_BASE", "SET_MODEL", "SET_MODEL_REPO", "SET_REV",
                "SHARD", "SHARD_LIST", "SHARDS", "SKIP_IF_DONE", "STAGE_LOCAL", "STAGE_MODE",
                "STAGE1_ARGS", "STAGE1_DIR", "STAGE2_BATCH_SIZE", "STAGE2_CARD_ID_DROPOUT",
                "STAGE2_EPOCHS", "STAGE2_FOLD_ARGS", "STAGE2_LOG_EVERY", "STAGE2_LR", "STAGE2A_ARGS",
                "STAGE2A_BATCH_SIZE", "STAGE2A_CARD_ID_DROPOUT", "STAGE2A_EPOCHS", "STAGE2A_LOG_EVERY",
                "STAGE2A_LR", "STAGE2A_POS_WEIGHT", "STAGE2A_ROWS", "STAGE2A_WEIGHT_DECAY",
                "STARTLUX_DECIDE", "STEPS_PER_EPOCH", "TRAIN_FINAL_ARGS", "UNDERLABEL_THRESH",
                "UPSTREAM_ROOT", "UPSTREAM_STAGE1_DIR", "UPSTREAM_STAGE2_DIR", "UPSTREAM_STAGE2_ROOT",
                "UPSTREAM_STAGE2A_DIR", "VECTORS", "VLLM_PORT", "VLLM_VENV", "VLLM_VERSION",
                "WILD_ANNOTATIONS", "WILD_ARGS", "WILD_PERM1", "WILD_WORKS", "WORK", "WORKERS",
            }
            clean_outer = {k: v for k, v in os.environ.items() if k not in _job_override_keys}
            base_env = dict(
                clean_outer,
                CODE=ROOT_DIR,
                DATASET_DIR=dataset_dir,
                BUCKET_ROOT=bucket_root,
                RUN_ID="contract-test",
                PY=shim_py,
                WORKERS="2",
                NUM_FOLDS="2",
            )

            # 1. stage1.sh
            r1 = subprocess.run(
                ["bash", os.path.join(JOBS_DIR, "stage1.sh")],
                env=dict(base_env, WORK=os.path.join(tmp, "w_s1")),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r1.returncode, 0, f"stage1.sh failed:\n{r1.stderr}")
            self.assertTrue(os.path.exists(os.path.join(bucket_root, "runs/contract-test/stage1/done.json")))

            # 2. stage2a.sh
            r2a = subprocess.run(
                ["bash", os.path.join(JOBS_DIR, "stage2a.sh")],
                env=dict(base_env, WORK=os.path.join(tmp, "w_s2a")),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r2a.returncode, 0, f"stage2a.sh failed:\n{r2a.stderr}")
            self.assertTrue(os.path.exists(os.path.join(bucket_root, "runs/contract-test/stage2a/done.json")))

            # 3. stage2_fold.sh for folds 0 and 1
            for fold in (0, 1):
                rf = subprocess.run(
                    ["bash", os.path.join(JOBS_DIR, "stage2_fold.sh")],
                    env=dict(base_env, WORK=os.path.join(tmp, f"w_f{fold}"), FOLD=str(fold)),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(rf.returncode, 0, f"stage2_fold.sh (fold={fold}) failed:\n{rf.stderr}")
                self.assertTrue(
                    os.path.exists(os.path.join(bucket_root, f"runs/contract-test/stage2_oof/fold_{fold}/done.json"))
                )

            # 4. stage2_final.sh (RUN_EVAL=1)
            rfin = subprocess.run(
                ["bash", os.path.join(JOBS_DIR, "stage2_final.sh")],
                env=dict(base_env, WORK=os.path.join(tmp, "w_fin"), RUN_EVAL="1"),
                capture_output=True,
                text=True,
            )
            self.assertEqual(rfin.returncode, 0, f"stage2_final.sh failed:\n{rfin.stderr}")
            self.assertTrue(os.path.exists(os.path.join(bucket_root, "runs/contract-test/stage2_final/done.json")))
            self.assertTrue(os.path.exists(os.path.join(bucket_root, "runs/contract-test/eval/done.json")))

            # 5. evaluate.sh (scorecard + wild_eval)
            reval = subprocess.run(
                ["bash", os.path.join(JOBS_DIR, "evaluate.sh")],
                env=dict(base_env, WORK=os.path.join(tmp, "w_eval"), RUN_SCORECARD="1", RUN_WILD="1"),
                capture_output=True,
                text=True,
            )
            self.assertEqual(reval.returncode, 0, f"evaluate.sh failed:\n{reval.stderr}")
            self.assertTrue(os.path.exists(os.path.join(bucket_root, "runs/contract-test/eval/done.json")))

            # 6. match.sh
            in_txt = os.path.join(tmp, "match_in.txt")
            out_match = os.path.join(tmp, "match_out.jsonl")
            with open(in_txt, "w", encoding="utf-8") as f:
                f.write("National Science Foundation\n")
            rmatch = subprocess.run(
                ["bash", os.path.join(JOBS_DIR, "match.sh")],
                env=dict(base_env, WORK=os.path.join(tmp, "w_match"), INPUT=in_txt, OUT=out_match, MODE="run"),
                capture_output=True,
                text=True,
            )
            self.assertEqual(rmatch.returncode, 0, f"match.sh failed:\n{rmatch.stderr}")
            self.assertTrue(os.path.exists(out_match))

            with open(invocations_log, encoding="utf-8") as f:
                calls = [json.loads(line) for line in f]
            self.assertEqual(
                [c["module"] for c in calls],
                [
                    "funder_set_point.stage1_retriever",
                    "funder_set_point.stage1_retriever",
                    "funder_set_point.stage2_set_model",
                    "funder_set_point.stage2_set_model",
                    "funder_set_point.stage2_set_model",
                    "funder_set_point.stage2_set_model",
                    "funder_set_point.stage2_set_model",
                    "funder_set_point.evaluate_scorecard",
                    "funder_set_point.evaluate_scorecard",
                    "funder_set_point.wild_eval",
                    "funder_set_point.wild_eval",
                    "funder_set_point.match",
                ],
            )

    def test_submit_sh_mounts_tarball_and_fanout_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hf_log = os.path.join(tmp, "hf_calls.jsonl")
            tar_members_path = os.path.join(tmp, "tar_members.json")
            fake_hf = os.path.join(tmp, "hf")
            with open(fake_hf, "w", encoding="utf-8") as f:
                f.write(
                    f"""#!{sys.executable}
import json, sys, tarfile
args = sys.argv[1:]
with open({hf_log!r}, "a", encoding="utf-8") as out:
    out.write(json.dumps(args) + "\\n")
if len(args) >= 3 and args[0] == "buckets" and args[1] == "cp":
    with tarfile.open(args[2], "r:gz") as tf:
        with open({tar_members_path!r}, "w", encoding="utf-8") as mf:
            json.dump(sorted(tf.getnames()), mf)
"""
                )
            os.chmod(fake_hf, 0o755)
            _submit_override_keys = {"BUCKET", "DATASET", "FOLDS", "HF_BIN", "IMAGE", "NAMESPACE", "RUN_ID", "SHARD_LIST", "SHARDS"}
            env = dict({k: v for k, v in os.environ.items() if k not in _submit_override_keys}, HF_BIN=fake_hf)

            res_folds = subprocess.run(
                ["bash", os.path.join(JOBS_DIR, "submit.sh"), "--folds", "2", "--namespace", "testorg", "stage2_fold", "--flavor", "h200"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_folds.returncode, 0, res_folds.stderr)

            res_shards = subprocess.run(
                [
                    "bash",
                    os.path.join(JOBS_DIR, "submit.sh"),
                    "--shards",
                    "3",
                    "--shard-list",
                    "0 2",
                    "teacher_shard",
                    "--flavor",
                    "h200",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_shards.returncode, 0, res_shards.stderr)

            with open(tar_members_path, encoding="utf-8") as f:
                members = json.load(f)
            for req in ("src", "jobs/submit.sh", "scripts/publish_hf_models.py", "pyproject.toml", ".python-version"):
                self.assertTrue(any(m == req or m.startswith(req + "/") for m in members), f"Missing {req} in tarball")

            with open(hf_log, encoding="utf-8") as f:
                calls = [json.loads(line) for line in f]
            job_runs = [c for c in calls if c[:2] == ["jobs", "run"]]
            self.assertEqual(len(job_runs), 4)
            for jr in job_runs:
                joined = " ".join(jr)
                self.assertIn("hf://datasets/adambuttrick/funder-set-point-matching-train-validation-test:/dataset", joined)
                self.assertIn("hf://buckets/adambuttrick/funder-set-point-matching-jobs:/bucket", joined)
                self.assertIn("DATASET_DIR=/dataset", joined)
                self.assertIn("HF_TOKEN", joined)
            self.assertIn("testorg", job_runs[0])
            self.assertIn("FOLD=0", job_runs[0])
            self.assertIn("FOLD=1", job_runs[1])
            self.assertIn("SHARD=0", job_runs[2])
            self.assertIn("SHARD=2", job_runs[3])


class TestEvaluationCompareAndWildEval(unittest.TestCase):
    def test_evaluate_scorecard_metrics_and_build_scorecard(self) -> None:
        ror_nsf = "https://ror.org/021nxhr62"
        ror_nih = "https://ror.org/01cwqze88"
        ror_unseen = "https://ror.org/03unseen0"
        ror_by_id = {
            ror_nsf: {"ror_id": ror_nsf, "name": "National Science Foundation", "acronyms": ["NSF"], "relations": {}},
            ror_nih: {"ror_id": ror_nih, "name": "National Institutes of Health", "acronyms": ["NIH"], "relations": {}},
            ror_unseen: {"ror_id": ror_unseen, "name": "Unseen Foundation", "acronyms": ["UF"], "relations": {}},
        }
        rows = [
            {
                "split": "val",
                "record_id": "w1",
                "cluster_id": "c1",
                "assertion_idx": 0,
                "mode": "work_metadata",
                "is_richest_mode": True,
                "funder_name": "NSF",
                "discrete_split": "crossref_unmatched",
                "cands": [ror_nsf, ror_nih],
                "cand_set": {ror_nsf, ror_nih},
                "probs": [0.95, 0.05],
                "pred_ror_ids": [ror_nsf],
                "pred_set": {ror_nsf},
                "gold_ror_ids": [ror_nsf],
                "gold_set": {ror_nsf},
                "is_non_latin": False,
                "is_multi_ror": False,
                "is_parent_child_multi": False,
                "is_zero_implied": False,
                "is_bare_homonym_nil": False,
                "is_china_provincial_nil": False,
                "is_bare_scheme_nil": False,
                "is_mode1_zero_nil": False,
            },
            {
                "split": "val",
                "record_id": "w2",
                "cluster_id": "c2",
                "assertion_idx": 0,
                "mode": "work_metadata",
                "is_richest_mode": True,
                "funder_name": "Imaginary Fund",
                "discrete_split": "crossref_unmatched",
                "cands": [ror_nsf, ror_nih],
                "cand_set": {ror_nsf, ror_nih},
                "probs": [0.1, 0.05],
                "pred_ror_ids": [],
                "pred_set": set(),
                "gold_ror_ids": [],
                "gold_set": set(),
                "is_non_latin": False,
                "is_multi_ror": False,
                "is_parent_child_multi": False,
                "is_zero_implied": False,
                "is_bare_homonym_nil": False,
                "is_china_provincial_nil": False,
                "is_bare_scheme_nil": False,
                "is_mode1_zero_nil": False,
            },
        ]
        m = evaluate_scorecard.compute_slice_metrics(rows)
        self.assertEqual(m["n_queries"], 2)
        self.assertEqual(m["exact_set_match"], 1.0)
        self.assertEqual(m["micro_f1"], 1.0)
        self.assertEqual(m["nil_fpr"], 0.0)

        unseen_rows = [
            dict(
                rows[0],
                split="unseen_organizations",
                record_id="u1",
                cluster_id="uc1",
                cands=[ror_unseen],
                cand_set={ror_unseen},
                probs=[0.9],
                pred_ror_ids=[ror_unseen],
                pred_set={ror_unseen},
                gold_ror_ids=[ror_unseen],
                gold_set={ror_unseen},
            ),
            dict(rows[1], split="unseen_organizations", record_id="u2", cluster_id="uc2"),
        ]
        bench_rows = [
            dict(
                rows[0],
                split="benchmark_v2_16_aligned",
                record_id="b1",
                cluster_id="bc1",
                mode="funder_string",
                num_occurrences=10,
                weight_field=10.0,
                nil_class="matched",
            ),
            dict(
                rows[1],
                split="benchmark_v2_16_aligned",
                record_id="b2",
                cluster_id="bc2",
                mode="funder_string",
                num_occurrences=5,
                weight_field=5.0,
                nil_class="nil",
            ),
        ]
        strata_meta = {
            "unseen_ror_ids": [ror_unseen],
            "ambiguous_homonym_norms": [],
            "china_provincial_nil_patterns": {},
            "bare_scheme_norms": [],
            "ror_strata": {
                ror_nsf: {"oa_volume_stratum": "head", "is_funder": True, "vintage": "pre_2025"},
                ror_unseen: {"oa_volume_stratum": "tail", "is_funder": True, "vintage": "2026_minted"},
            },
        }
        sc = evaluate_scorecard.build_scorecard(
            {"val": rows, "test": rows, "unseen_organizations": unseen_rows},
            bench_rows,
            ror_by_id,
            strata_meta,
            model_cfg={"threshold": 0.5},
            n_boot=20,
            seed=1363,
        )
        self.assertEqual(sc["by_split"]["val"]["richest_mode_overall"]["exact_set_match"], 1.0)
        self.assertEqual(sc["by_split"]["unseen_organizations"]["strict_2886_unseen_rors_set_level"]["exact_set_match"], 1.0)
        self.assertEqual(sc["by_split"]["benchmark_v2_16_aligned"]["occurrence_weighted_num_occurrences"]["exact_set_match"], 1.0)

    def test_compare_models_mcnemar_and_bootstrap(self) -> None:
        self.assertAlmostEqual(compare_models.mcnemar_exact(0, 10), 2.0 * (0.5**10), places=8)
        self.assertEqual(compare_models.mcnemar_exact(0, 0), 1.0)

        pairs = [
            {"record_id": "r0", "cluster_id": "c0", "gold_set": {"r1"}, "pred_set_a": set(), "pred_set_b": {"r1"}},
            {"record_id": "r1", "cluster_id": "c1", "gold_set": {"r1"}, "pred_set_a": {"r1"}, "pred_set_b": {"r1"}},
            {"record_id": "r2", "cluster_id": "c2", "gold_set": set(), "pred_set_a": {"r1"}, "pred_set_b": set()},
        ]
        res = compare_models.compare_paired_slice(pairs, n_boot=50, seed=1363)
        self.assertEqual(res["mcnemar_exact"]["a_only"], 0)
        self.assertEqual(res["mcnemar_exact"]["b_only"], 2)
        self.assertGreater(res["delta_b_minus_a"]["exact_set_match"], 0.0)
        self.assertIn("exact_set_match_diff_ci95", res["paired_cluster_bootstrap_ci95"])

    def test_wild_eval_score_with_hub_model(self) -> None:
        ror_nsf = "https://ror.org/021nxhr62"
        ror_wt = "https://ror.org/029chgv08"
        with tempfile.TemporaryDirectory() as tmp:
            _write_gz_jsonl(
                os.path.join(tmp, "data", "ror_records", "records.jsonl.gz"),
                [
                    {"ror_id": ror_nsf, "status": "active", "name": "National Science Foundation", "acronyms": ["NSF"], "relations": {}},
                    {"ror_id": ror_wt, "status": "active", "name": "Wellcome Trust", "acronyms": ["WT"], "relations": {}},
                ],
            )
            _write_json(os.path.join(tmp, "data", "ror_records", "withdrawn.json"), {})
            _write_gz_jsonl(
                os.path.join(tmp, "data", "splits", "train_focal_assertions.jsonl.gz"),
                [{"record_id": "tr0", "assertion_idx": 0, "named_ror_ids": [ror_nsf], "ror_ids_target_only": [ror_nsf]}],
            )
            wild_path = os.path.join(tmp, "wild_works.jsonl")
            preds_path = os.path.join(tmp, "preds.json.gz")
            gold_path = os.path.join(tmp, "gold.jsonl")
            perm1_path = os.path.join(tmp, "perm1.jsonl")
            out_sc = os.path.join(tmp, "wild_scorecard.json")

            wild_rows = [
                {
                    "record_id": "wild:0",
                    "stratum": "crossref_natural",
                    "richest_mode": "work_metadata",
                    "work_context": {"affiliation_countries": ["US"]},
                    "assertions": [{"assertion_idx": 0, "funder_name": "NSF"}],
                },
                {
                    "record_id": "wild:1",
                    "stratum": "datacite_unseen_surface",
                    "richest_mode": "funder_string",
                    "assertions": [{"assertion_idx": 0, "funder_name": "Wellcome Trust"}],
                },
            ]
            with open(wild_path, "w", encoding="utf-8") as f:
                for r in wild_rows:
                    f.write(json.dumps(r) + "\n")

            pred_payload = {
                "metadata": {"n_records": 2},
                "records": [
                    {
                        "record_id": "wild:0",
                        "focal_idx": 0,
                        "hub_model": {
                            "richest": {"cands": [ror_nsf, ror_wt], "probs": [0.95, 0.05], "pred_rors": [ror_nsf]},
                            "mode1": {"cands": [ror_nsf, ror_wt], "probs": [0.92, 0.04], "pred_rors": [ror_nsf]},
                        },
                    },
                    {
                        "record_id": "wild:1",
                        "focal_idx": 0,
                        "hub_model": {
                            "richest": {"cands": [ror_wt, ror_nsf], "probs": [0.91, 0.02], "pred_rors": [ror_wt]},
                            "mode1": {"cands": [ror_wt, ror_nsf], "probs": [0.91, 0.02], "pred_rors": [ror_wt]},
                        },
                    },
                ],
            }
            with gzip.open(preds_path, "wt", encoding="utf-8") as gz:
                json.dump(pred_payload, gz)

            gold_rows = [
                {
                    "queue_id": "wild:0000",
                    "annotation": {"decision_class": "positive_single", "ror_ids": [ror_nsf], "ror_ids_target_only": [ror_nsf]},
                },
                {
                    "queue_id": "wild:0001",
                    "annotation": {"decision_class": "positive_single", "ror_ids": [ror_wt], "ror_ids_target_only": [ror_wt]},
                },
            ]
            with open(gold_path, "w", encoding="utf-8") as f:
                for r in gold_rows:
                    f.write(json.dumps(r) + "\n")
            with open(perm1_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(gold_rows[0]) + "\n")

            args = wild_eval.build_parser().parse_args([
                "score",
                "--root-dir", tmp,
                "--wild-jsonl", wild_path,
                "--predictions-json", preds_path,
                "--gold-annotations", gold_path,
                "--perm1-annotations", perm1_path,
                "--out-scorecard", out_sc,
                "--bootstrap", "20",
            ])
            sc = wild_eval.score_wild_eval(args)
            self.assertEqual(sc["slices"]["overall_400"]["hub_model"]["exact_set_match"], 1.0)
            self.assertEqual(sc["mode1_evaluation"]["hub_model"]["mode1_vs_gold_mode1"]["exact_set_match"], 1.0)
            self.assertEqual(sc["stage1_pool_recall"]["hub_model"]["richest_vs_gold_richest"]["micro_link_recall"], 1.0)
            self.assertEqual(sc["annotator_perm_agreement"]["n_paired"], 1)
            self.assertEqual(sc["annotator_perm_agreement"]["exact_set_match"], 1.0)


if __name__ == "__main__":
    unittest.main()
