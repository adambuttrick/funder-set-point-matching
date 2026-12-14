"""Tests for fast CPU retriever vector verification, inference-only staging, and shard prob tolerance."""
from __future__ import annotations

import contextlib
import gzip
import importlib.util
import inspect
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock
import zipfile
from pathlib import Path

import torch

from funder_set_point import dense_retriever, match

ROOT_DIR = Path(__file__).resolve().parents[1]
JOBS_DIR = ROOT_DIR / "jobs"


def _write_gz_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _sample_records(n: int = 8) -> list[dict]:
    return [
        {
            "ror_id": f"https://ror.org/0000000{i:02d}",
            "name": f"Test Funder {i}",
            "types": ["funder"],
            "status": "active",
            "country_code": "US",
            "country": "United States",
        }
        for i in range(n)
    ]


def _make_local_model(model_dir: Path, *, nested: bool = False, retriever_cfg: dict | None = None) -> Path:
    weights_dir = model_dir / "model" if nested else model_dir
    weights_dir.mkdir(parents=True, exist_ok=True)
    (weights_dir / "config.json").write_text(json.dumps({"model_type": "xlm-roberta", "hidden_size": 8}), encoding="utf-8")
    (weights_dir / "model.safetensors").write_bytes(b"SAFETENSORS_HEADER" + os.urandom(512))
    if retriever_cfg is not None:
        (model_dir / "retriever_config.json").write_text(json.dumps(retriever_cfg), encoding="utf-8")
    return weights_dir / "model.safetensors"


def _make_fake_st_module(dim: int = 8, weight_val: float = 1.0) -> tuple[types.ModuleType, list[int]]:
    calls: list[int] = []

    class _FakeST:
        def __init__(self, model_spec, device=None, model_kwargs=None):
            calls.append(1)
            self.prompts = {"passage": "passage: ", "query": "query: "}
            self.max_seq_length = 128
            self._params = [torch.full((4,), weight_val, dtype=torch.float32)]

        def float(self):
            return self

        def eval(self):
            return self

        def parameters(self):
            return list(self._params)

        def encode(self, texts, **_kw):
            return torch.ones((len(texts), dim), dtype=torch.float32)

    fake_mod = types.ModuleType("sentence_transformers")
    fake_mod.SentenceTransformer = _FakeST
    return fake_mod, calls


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("benchmark_match_ops_test", JOBS_DIR / "benchmark_match.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestFastOps(unittest.TestCase):
    def test_verify_vectors_fast_sidecar_hit_skips_model_and_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp_path = Path(tmp_s)
            rec_dir = tmp_path / "ror_records"
            records = _sample_records(12)
            _write_gz_jsonl(rec_dir / "records.jsonl.gz", records)

            model_dir = tmp_path / "retriever_run"
            _make_local_model(model_dir, nested=True, retriever_cfg={"relation_cap": 6, "max_other_names": 10})
            vec_path = tmp_path / "cache" / "ror_vectors.pt"

            fake_mod, st_calls = _make_fake_st_module(dim=16)
            with mock.patch.dict(sys.modules, {"sentence_transformers": fake_mod}):
                rc_build = match.main([
                    "retriever", "--records", str(rec_dir), "--retriever", str(model_dir),
                    "--record-vectors", str(vec_path), "--device", "cpu",
                ])
            self.assertEqual(rc_build, 0)
            self.assertEqual(len(st_calls), 1)
            self.assertTrue(vec_path.is_file())
            self.assertTrue(Path(f"{vec_path}.meta.json").is_file())

            # Warm hit must not instantiate SentenceTransformer, gunzip records, or call torch.load.
            fail_mod = types.ModuleType("sentence_transformers")
            fail_mod.SentenceTransformer = mock.Mock(side_effect=AssertionError("SentenceTransformer must not load"))
            with (
                mock.patch.dict(sys.modules, {"sentence_transformers": fail_mod}),
                mock.patch.object(match, "_load_raw_records", side_effect=AssertionError("_load_raw_records must not run")),
                mock.patch.object(torch, "load", side_effect=AssertionError("torch.load must not run on warm hit")),
            ):
                t0 = time.perf_counter()
                shape = dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir))
                dt = time.perf_counter() - t0
                self.assertEqual(shape, (12, 16))
                self.assertLess(dt, 0.1)

                stderr_buf = io.StringIO()
                with contextlib.redirect_stderr(stderr_buf):
                    t1 = time.perf_counter()
                    rc_warm = match.main([
                        "retriever", "--records", str(rec_dir), "--retriever", str(model_dir),
                        "--record-vectors", str(vec_path),
                    ])
                    dt_cli = time.perf_counter() - t1
                self.assertEqual(rc_warm, 0)
                self.assertLess(dt_cli, 0.1)
                self.assertIn("retriever vectors ready:", stderr_buf.getvalue())
                self.assertIn("shape=(12, 16)", stderr_buf.getvalue())

    def test_verify_vectors_fast_local_without_sidecar_defers_to_dense_retriever(self) -> None:
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as tmp_s:
                tmp_path = Path(tmp_s)
                rec_dir = tmp_path / "ror_records"
                records = _sample_records(10)
                rec_file = rec_dir / "records.jsonl.gz"
                _write_gz_jsonl(rec_file, records)

                model_dir = tmp_path / "local_model"
                _make_local_model(model_dir, retriever_cfg={"relation_cap": 6, "max_other_names": 10})
                vec_path = tmp_path / "ror_vectors.pt"
                meta_path = Path(f"{vec_path}.meta.json")

                fake_mod, st_calls = _make_fake_st_module(dim=32, weight_val=2.5)
                expected_weights_sha = dense_retriever._weights_sha256(fake_mod.SentenceTransformer(str(model_dir)))
                st_calls.clear()

                key = {
                    "model": str(model_dir),
                    "weights": expected_weights_sha,
                    "records": dense_retriever._sha256_file(str(rec_file)),
                    "record_length": 128,
                    "card_relation_cap": 6,
                    "card_max_other_names": 10,
                }
                torch.save(
                    {"key": key, "ror_ids": [r["ror_id"] for r in records], "vectors": torch.randn(10, 32, dtype=dtype)},
                    vec_path,
                )
                self.assertFalse(meta_path.exists())

                # Local dir without .meta.json returns None without minting an unverified sidecar.
                self.assertIsNone(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)))
                self.assertFalse(meta_path.exists())

                # _DenseRetriever validates _weights_sha256 once and writes the authoritative .meta.json.
                with mock.patch.dict(sys.modules, {"sentence_transformers": fake_mod}):
                    rc = match.main([
                        "retriever", "--records", str(rec_dir), "--retriever", str(model_dir),
                        "--record-vectors", str(vec_path), "--device", "cpu",
                    ])
                self.assertEqual(rc, 0)
                self.assertEqual(len(st_calls), 1)
                self.assertTrue(meta_path.is_file())

                # Subsequent verify_vectors_fast hits in <0.1s with zero model/torch.load calls.
                with mock.patch.object(torch, "load", side_effect=AssertionError("torch.load must not run")):
                    t0 = time.perf_counter()
                    shape = dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir))
                    dt = time.perf_counter() - t0
                self.assertEqual(shape, (10, 32))
                self.assertLess(dt, 0.1)

                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.assertEqual(meta["num_records"], 10)
                self.assertEqual(meta["dim"], 32)
                self.assertEqual(meta["vectors_size"], vec_path.stat().st_size)
                self.assertEqual(meta["key"], key)

    def test_legacy_keyless_pt_backfills_sidecar_via_dense_retriever(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp_path = Path(tmp_s)
            rec_dir = tmp_path / "ror_records"
            records = _sample_records(5)
            _write_gz_jsonl(rec_dir / "records.jsonl.gz", records)

            model_dir = tmp_path / "local_model"
            _make_local_model(model_dir)
            vec_path = tmp_path / "ror_vectors.pt"
            meta_path = Path(f"{vec_path}.meta.json")

            torch.save({"ror_ids": [r["ror_id"] for r in records], "vectors": torch.randn(5, 8, dtype=torch.float16)}, vec_path)
            self.assertIsNone(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)))

            fake_mod, st_calls = _make_fake_st_module(dim=8)
            with mock.patch.dict(sys.modules, {"sentence_transformers": fake_mod}):
                rc = match.main([
                    "retriever", "--records", str(rec_dir), "--retriever", str(model_dir),
                    "--record-vectors", str(vec_path), "--device", "cpu",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(len(st_calls), 1)
            self.assertTrue(meta_path.is_file())
            self.assertEqual(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)), (5, 8))

    def test_verify_vectors_fast_invalidation_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp_path = Path(tmp_s)
            rec_dir = tmp_path / "ror_records"
            records = _sample_records(6)
            rec_file = rec_dir / "records.jsonl.gz"
            _write_gz_jsonl(rec_file, records)

            model_dir = tmp_path / "local_model"
            st_file = _make_local_model(model_dir, retriever_cfg={"relation_cap": 6, "max_other_names": 10})
            vec_path = tmp_path / "ror_vectors.pt"
            meta_path = Path(f"{vec_path}.meta.json")

            fake_mod, _ = _make_fake_st_module(dim=8)
            with mock.patch.dict(sys.modules, {"sentence_transformers": fake_mod}):
                rc = match.main([
                    "retriever", "--records", str(rec_dir), "--retriever", str(model_dir),
                    "--record-vectors", str(vec_path), "--device", "cpu",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)), (6, 8))

            # 1. Mismatched record_length invalidates.
            self.assertIsNone(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir), record_length=64))

            # 2. Mismatched retriever_config.json invalidates.
            cfg_file = model_dir / "retriever_config.json"
            orig_cfg = cfg_file.read_text(encoding="utf-8")
            cfg_file.write_text(json.dumps({"relation_cap": 6, "max_other_names": 12}), encoding="utf-8")
            self.assertIsNone(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)))
            cfg_file.write_text(orig_cfg, encoding="utf-8")
            self.assertEqual(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)), (6, 8))

            # 3. Modified model.safetensors bytes invalidate sidecar path.
            orig_weights = st_file.read_bytes()
            st_file.write_bytes(bytes([orig_weights[0] ^ 0xFF]) + orig_weights[1:])
            self.assertIsNone(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)))
            st_file.write_bytes(orig_weights)
            self.assertEqual(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)), (6, 8))

            # 4. Deleting sidecar on local model dir forces full _DenseRetriever verification (never mints).
            orig_meta_text = meta_path.read_text(encoding="utf-8")
            meta_path.unlink()
            self.assertIsNone(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)))
            self.assertFalse(meta_path.exists())
            meta_path.write_text(orig_meta_text, encoding="utf-8")
            self.assertEqual(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)), (6, 8))

            # 5. Mismatched records.jsonl.gz sha256 invalidates.
            orig_rec_bytes = rec_file.read_bytes()
            _write_gz_jsonl(rec_file, _sample_records(7))
            self.assertIsNone(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)))
            rec_file.write_bytes(orig_rec_bytes)
            self.assertEqual(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)), (6, 8))

            # 6. Missing records.jsonl.gz returns None.
            rec_file.unlink()
            (rec_dir / "records.jsonl").write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
            self.assertIsNone(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)))
            rec_file.write_bytes(orig_rec_bytes)
            self.assertEqual(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)), (6, 8))

            # 7. Corrupt / truncated / undersized zip files invalidate.
            orig_vec_bytes = vec_path.read_bytes()
            vec_path.write_bytes(orig_vec_bytes[: len(orig_vec_bytes) // 2])
            self.assertIsNone(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)))

            vec_path.write_bytes(b"not a zip")
            self.assertIsNone(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)))

            with zipfile.ZipFile(vec_path, "w") as zf:
                zf.writestr("archive/data/0", b"x" * 4)
            meta_path.unlink(missing_ok=True)
            self.assertIsNone(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)))

            bad_meta = {
                "key": {
                    "model": str(model_dir), "weights": "abcd", "records": dense_retriever._sha256_file(str(rec_file)),
                    "record_length": 128, "card_relation_cap": 6, "card_max_other_names": 10,
                },
                "num_records": 6, "dim": 8, "vectors_size": vec_path.stat().st_size,
                "model_fingerprint": dense_retriever._model_file_fingerprint(str(model_dir)),
            }
            meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
            self.assertIsNone(dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)))

    def test_verify_vectors_fast_hub_cache_offline_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp_path = Path(tmp_s)
            rec_dir = tmp_path / "ror_records"
            records = _sample_records(4)
            rec_file = rec_dir / "records.jsonl.gz"
            _write_gz_jsonl(rec_file, records)

            hf_cache = tmp_path / "hf_hub_cache"
            repo_id = "example-org/funder-retriever-test"
            vec_path = tmp_path / "hub_vectors.pt"
            meta_path = Path(f"{vec_path}.meta.json")
            key = {
                "model": repo_id,
                "weights": "feedface" * 8,
                "records": dense_retriever._sha256_file(str(rec_file)),
                "record_length": 128,
                "card_relation_cap": 6,
                "card_max_other_names": 10,
            }
            torch.save(
                {"key": key, "ror_ids": [r["ror_id"] for r in records], "vectors": torch.randn(4, 8, dtype=torch.float16)},
                vec_path,
            )

            with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_cache)}):
                # Uncached Hub repo must return None without network access.
                self.assertIsNone(dense_retriever.verify_vectors_fast(str(vec_path), repo_id, str(rec_dir)))

                # Populate local HF cache immutable snapshot for repo_id.
                commit = "1111111111111111111111111111111111111111"
                repo_cache = hf_cache / "models--example-org--funder-retriever-test"
                (repo_cache / "refs").mkdir(parents=True)
                (repo_cache / "refs" / "main").write_text(commit, encoding="utf-8")
                snap = repo_cache / "snapshots" / commit
                snap.mkdir(parents=True)
                (snap / "config.json").write_text("{}", encoding="utf-8")
                (snap / "retriever_config.json").write_text(json.dumps({"relation_cap": 6, "max_other_names": 10}), encoding="utf-8")

                # Immutable Hub snapshot matches key offline without minting an unverified .meta.json.
                self.assertEqual(dense_retriever.verify_vectors_fast(str(vec_path), repo_id, str(rec_dir)), (4, 8))
                self.assertFalse(meta_path.exists())

                # Absent retriever_config.json inside cached snapshot resolves offline cleanly (no _CACHED_NO_EXIST).
                (snap / "retriever_config.json").unlink()
                ok_cfg, cfg_data = dense_retriever._load_retriever_config_offline(repo_id, repo_id)
                self.assertTrue(ok_cfg)
                self.assertEqual(cfg_data, {})
                (snap / "retriever_config.json").write_text(json.dumps({"relation_cap": 6, "max_other_names": 10}), encoding="utf-8")

                # Once _DenseRetriever writes authoritative .meta.json, updating cached Hub commit invalidates it.
                dense_retriever._write_vectors_meta(str(vec_path), key, 4, 8, repo_id)
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.assertEqual(meta["model_fingerprint"], {"hub_repo": repo_id, "commit": commit})
                self.assertEqual(dense_retriever.verify_vectors_fast(str(vec_path), repo_id, str(rec_dir)), (4, 8))

                commit2 = "2222222222222222222222222222222222222222"
                (repo_cache / "refs" / "main").write_text(commit2, encoding="utf-8")
                snap2 = repo_cache / "snapshots" / commit2
                snap2.mkdir(parents=True)
                (snap2 / "config.json").write_text("{}", encoding="utf-8")
                (snap2 / "retriever_config.json").write_text(json.dumps({"relation_cap": 6, "max_other_names": 10}), encoding="utf-8")
                self.assertIsNone(dense_retriever.verify_vectors_fast(str(vec_path), repo_id, str(rec_dir)))

    def test_stage_dataset_to_local_inference_and_full_transitions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp_path = Path(tmp_s)
            dataset = tmp_path / "dataset"
            _write_gz_jsonl(dataset / "data" / "ror_records" / "records.jsonl.gz", _sample_records(2))
            (dataset / "data" / "lookups").mkdir(parents=True)
            (dataset / "data" / "lookups" / "scheme_to_ror_candidates.json").write_text("{}", encoding="utf-8")
            (dataset / "data" / "splits").mkdir(parents=True)
            (dataset / "data" / "splits" / "heavy_split.bin").write_bytes(b"split-data")
            (dataset / "data" / "stage2a_pretrain").mkdir(parents=True)
            (dataset / "data" / "stage2a_pretrain" / "train.jsonl.gz").write_bytes(b"pretrain-data")

            work = tmp_path / "work"
            lib_sh = JOBS_DIR / "lib.sh"

            def _run_stage(extra_env: dict[str, str], check_cmd: str = "") -> subprocess.CompletedProcess:
                env = os.environ.copy()
                env.update({"WORK": str(work), "DATASET_DIR": str(dataset), "CODE": str(ROOT_DIR), "STAGE_LOCAL": "1"})
                env.pop("ROOT_DIR", None)
                env.pop("STAGE_MODE", None)
                env.update(extra_env)
                script = f'set -euo pipefail; source "{lib_sh}"; stage_dataset_to_local; {check_cmd}'
                return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)

            res_inf = _run_stage({"STAGE_MODE": "inference"})
            self.assertEqual(res_inf.returncode, 0, res_inf.stderr)
            staged_data = work / "dataset" / "data"
            self.assertTrue((staged_data / "ror_records" / "records.jsonl.gz").is_file())
            self.assertTrue((staged_data / "lookups" / "scheme_to_ror_candidates.json").is_file())
            self.assertTrue((staged_data / ".staged_inference").is_file())
            self.assertFalse((staged_data / ".staged").exists())
            self.assertFalse((staged_data / "splits").exists())
            self.assertFalse((staged_data / "stage2a_pretrain").exists())

            marker = staged_data / "ror_records" / ".keep_sentinel"
            marker.write_text("ok", encoding="utf-8")
            res_inf2 = _run_stage({"STAGE_MODE": "inference"})
            self.assertEqual(res_inf2.returncode, 0, res_inf2.stderr)
            self.assertTrue(marker.is_file())

            res_full_missing = _run_stage({"STAGE_MODE": "full"})
            self.assertNotEqual(res_full_missing.returncode, 0)

            _write_gz_jsonl(dataset / "data" / "splits" / "ror_strata_metadata.json.gz", [{}])
            res_full = _run_stage({"STAGE_MODE": "full"})
            self.assertEqual(res_full.returncode, 0, res_full.stderr)
            self.assertTrue((staged_data / ".staged").is_file())
            self.assertTrue((staged_data / "splits" / "ror_strata_metadata.json.gz").is_file())
            self.assertTrue((staged_data / "splits" / "heavy_split.bin").is_file())
            self.assertTrue((staged_data / "stage2a_pretrain" / "train.jsonl.gz").is_file())
            self.assertFalse(marker.exists())

            marker2 = staged_data / "ror_records" / ".keep_after_full"
            marker2.write_text("ok", encoding="utf-8")
            res_inf_after_full = _run_stage({"STAGE_MODE": "inference"})
            self.assertEqual(res_inf_after_full.returncode, 0, res_inf_after_full.stderr)
            self.assertTrue(marker2.is_file())
            self.assertTrue((staged_data / "splits" / "heavy_split.bin").is_file())

            (dataset / "data" / "splits" / "ror_strata_metadata.json.gz").unlink()
            res_direct = _run_stage({"STAGE_LOCAL": "0", "STAGE_MODE": "inference"}, 'test "$ROOT_DIR" = "$DATASET_DIR"')
            self.assertEqual(res_direct.returncode, 0, res_direct.stderr)

            res_bad = _run_stage({"STAGE_MODE": "invalid"})
            self.assertNotEqual(res_bad.returncode, 0)

    def test_match_sh_defaults_to_inference_staging_without_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp_path = Path(tmp_s)
            dataset = tmp_path / "dataset"
            _write_gz_jsonl(dataset / "data" / "ror_records" / "records.jsonl.gz", _sample_records(2))
            (dataset / "data" / "lookups").mkdir(parents=True)

            fake_py = tmp_path / "fake_py"
            fake_py.write_text(
                f"#!{sys.executable}\n"
                "import argparse, json, os, sys\n"
                "argv = sys.argv[3:]\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--input', required=True)\n"
                "ap.add_argument('--out', required=True)\n"
                "a, _ = ap.parse_known_args(argv[1:])\n"
                "rows = [json.loads(line) for line in open(a.input, encoding='utf-8') if line.strip()]\n"
                "os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)\n"
                "with open(a.out, 'w', encoding='utf-8') as out:\n"
                "    for r in rows:\n"
                "        out.write(json.dumps({'id': r['id'], 'ror_ids': [], 'p': []}) + '\\n')\n",
                encoding="utf-8",
            )
            fake_py.chmod(fake_py.stat().st_mode | stat.S_IXUSR)

            inp = tmp_path / "in.jsonl"
            inp.write_text(json.dumps({"id": "q0", "text": "NSF"}) + "\n", encoding="utf-8")
            out = tmp_path / "out.jsonl"
            work = tmp_path / "work"

            env = os.environ.copy()
            env.update({
                "CODE": str(ROOT_DIR), "WORK": str(work), "DATASET_DIR": str(dataset),
                "BUCKET_ROOT": str(tmp_path / "bucket"), "PY": str(fake_py),
                "INPUT": str(inp), "OUT": str(out), "CUDA_VISIBLE_DEVICES": "",
            })
            env.pop("ROOT_DIR", None)
            env.pop("STAGE_MODE", None)
            res = subprocess.run(["bash", str(JOBS_DIR / "match.sh")], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue((work / "dataset" / "data" / ".staged_inference").is_file())
            self.assertFalse((work / "dataset" / "data" / ".staged").exists())
            self.assertTrue(out.is_file())

    def test_benchmark_match_shard_prob_tol_default(self) -> None:
        bench = _load_benchmark_module()
        sig = inspect.signature(bench.verify_sharded_equivalence)
        self.assertAlmostEqual(sig.parameters["prob_tol"].default, 0.35)

        args = bench.build_parser().parse_args([])
        self.assertAlmostEqual(args.shard_prob_tol, 0.35)
        self.assertAlmostEqual(args.prob_tol, 1e-3)


if __name__ == "__main__":
    unittest.main()
