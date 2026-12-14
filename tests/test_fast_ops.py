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
import time
import types
import zipfile
from pathlib import Path

import pytest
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


def _install_fake_st(monkeypatch, dim: int = 8, weight_val: float = 1.0) -> list[int]:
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
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)
    return calls


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("benchmark_match_ops_test", JOBS_DIR / "benchmark_match.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_verify_vectors_fast_sidecar_hit_skips_model_and_records(tmp_path, monkeypatch):
    rec_dir = tmp_path / "ror_records"
    records = _sample_records(12)
    _write_gz_jsonl(rec_dir / "records.jsonl.gz", records)

    model_dir = tmp_path / "retriever_run"
    _make_local_model(model_dir, nested=True, retriever_cfg={"relation_cap": 6, "max_other_names": 10})
    vec_path = tmp_path / "cache" / "ror_vectors.pt"

    st_calls = _install_fake_st(monkeypatch, dim=16)
    rc_build = match.main(
        [
            "retriever",
            "--records",
            str(rec_dir),
            "--retriever",
            str(model_dir),
            "--record-vectors",
            str(vec_path),
            "--device",
            "cpu",
        ]
    )
    assert rc_build == 0
    assert len(st_calls) == 1
    assert vec_path.is_file()
    meta_path = Path(f"{vec_path}.meta.json")
    assert meta_path.is_file()

    # Warm hit must not instantiate SentenceTransformer, gunzip records, or call torch.load.
    def _fail_st(*_a, **_kw):
        pytest.fail("SentenceTransformer must not be loaded on warm sidecar hit")

    fail_st_mod = types.ModuleType("sentence_transformers")
    fail_st_mod.SentenceTransformer = _fail_st
    monkeypatch.setitem(sys.modules, "sentence_transformers", fail_st_mod)
    monkeypatch.setattr(
        match, "_load_raw_records", lambda *_a, **_kw: pytest.fail("_load_raw_records must not run on warm hit")
    )
    monkeypatch.setattr(torch, "load", lambda *_a, **_kw: pytest.fail("torch.load must not run on warm hit"))

    t0 = time.perf_counter()
    shape = dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir))
    dt = time.perf_counter() - t0
    assert shape == (12, 16)
    assert dt < 0.1

    stderr_buf = io.StringIO()
    with contextlib.redirect_stderr(stderr_buf):
        t1 = time.perf_counter()
        rc_warm = match.main(
            [
                "retriever",
                "--records",
                str(rec_dir),
                "--retriever",
                str(model_dir),
                "--record-vectors",
                str(vec_path),
            ]
        )
        dt_cli = time.perf_counter() - t1
    assert rc_warm == 0
    assert dt_cli < 0.1
    assert "retriever vectors ready:" in stderr_buf.getvalue()
    assert "shape=(12, 16)" in stderr_buf.getvalue()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_verify_vectors_fast_legacy_pt_without_sidecar_writes_meta(tmp_path, monkeypatch, dtype):
    rec_dir = tmp_path / "ror_records"
    records = _sample_records(10)
    rec_file = rec_dir / "records.jsonl.gz"
    _write_gz_jsonl(rec_file, records)

    model_dir = tmp_path / "local_model"
    st_file = _make_local_model(model_dir, retriever_cfg={"relation_cap": 6, "max_other_names": 10})
    vec_path = tmp_path / "ror_vectors.pt"

    key = {
        "model": str(model_dir),
        "weights": "deadbeef" * 8,
        "records": dense_retriever._sha256_file(str(rec_file)),
        "record_length": 128,
        "card_relation_cap": 6,
        "card_max_other_names": 10,
    }
    torch.save(
        {"key": key, "ror_ids": [r["ror_id"] for r in records], "vectors": torch.randn(10, 32, dtype=dtype)},
        vec_path,
    )
    meta_path = Path(f"{vec_path}.meta.json")
    assert not meta_path.exists()
    vec_mtime = os.stat(vec_path).st_mtime_ns
    for p in (st_file, model_dir / "config.json", model_dir / "retriever_config.json"):
        os.utime(p, ns=(vec_mtime - 1_000_000, vec_mtime - 1_000_000))

    fail_st_mod = types.ModuleType("sentence_transformers")
    fail_st_mod.SentenceTransformer = lambda *_a, **_kw: pytest.fail("SentenceTransformer must not load")
    monkeypatch.setitem(sys.modules, "sentence_transformers", fail_st_mod)
    monkeypatch.setattr(match, "_load_raw_records", lambda *_a, **_kw: pytest.fail("_load_raw_records must not run"))
    monkeypatch.setattr(torch, "load", lambda *_a, **_kw: pytest.fail("torch.load must not run on legacy header check"))

    t0 = time.perf_counter()
    shape = dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir))
    dt = time.perf_counter() - t0
    assert shape == (10, 32)
    assert dt < 0.1
    assert meta_path.is_file()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["num_records"] == 10
    assert meta["dim"] == 32
    assert meta["vectors_size"] == vec_path.stat().st_size
    assert meta["key"] == key


def test_legacy_keyless_pt_backfills_sidecar_via_dense_retriever(tmp_path, monkeypatch):
    rec_dir = tmp_path / "ror_records"
    records = _sample_records(5)
    _write_gz_jsonl(rec_dir / "records.jsonl.gz", records)

    model_dir = tmp_path / "local_model"
    _make_local_model(model_dir)
    vec_path = tmp_path / "ror_vectors.pt"
    meta_path = Path(f"{vec_path}.meta.json")

    torch.save({"ror_ids": [r["ror_id"] for r in records], "vectors": torch.randn(5, 8, dtype=torch.float16)}, vec_path)
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) is None

    st_calls = _install_fake_st(monkeypatch, dim=8)
    assert (
        match.main(
            [
                "retriever",
                "--records",
                str(rec_dir),
                "--retriever",
                str(model_dir),
                "--record-vectors",
                str(vec_path),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert len(st_calls) == 1
    assert meta_path.is_file()
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) == (5, 8)


def test_verify_vectors_fast_invalidation_cases(tmp_path, monkeypatch):
    rec_dir = tmp_path / "ror_records"
    records = _sample_records(6)
    rec_file = rec_dir / "records.jsonl.gz"
    _write_gz_jsonl(rec_file, records)

    model_dir = tmp_path / "local_model"
    st_file = _make_local_model(model_dir, retriever_cfg={"relation_cap": 6, "max_other_names": 10})
    vec_path = tmp_path / "ror_vectors.pt"
    meta_path = Path(f"{vec_path}.meta.json")

    _install_fake_st(monkeypatch, dim=8)
    assert (
        match.main(
            [
                "retriever",
                "--records",
                str(rec_dir),
                "--retriever",
                str(model_dir),
                "--record-vectors",
                str(vec_path),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) == (6, 8)

    # 1. Mismatched record_length invalidates.
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir), record_length=64) is None

    # 2. Mismatched retriever_config.json (relation_cap / max_other_names) invalidates.
    cfg_file = model_dir / "retriever_config.json"
    orig_cfg = cfg_file.read_text(encoding="utf-8")
    orig_cfg_mtime = os.stat(cfg_file).st_mtime_ns
    cfg_file.write_text(json.dumps({"relation_cap": 6, "max_other_names": 12}), encoding="utf-8")
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) is None
    cfg_file.write_text(orig_cfg, encoding="utf-8")
    os.utime(cfg_file, ns=(orig_cfg_mtime, orig_cfg_mtime))
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) == (6, 8)

    # 3. Modified model.safetensors bytes invalidate sidecar path.
    orig_weights = st_file.read_bytes()
    st_file.write_bytes(bytes([orig_weights[0] ^ 0xFF]) + orig_weights[1:])
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) is None
    st_file.write_bytes(orig_weights)
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) == (6, 8)

    # 4. Newer model.safetensors mtime invalidates legacy no-sidecar path.
    meta_path.unlink()
    vec_mtime = os.stat(vec_path).st_mtime_ns
    os.utime(st_file, ns=(vec_mtime + 10_000_000_000, vec_mtime + 10_000_000_000))
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) is None
    os.utime(st_file, ns=(vec_mtime - 1_000_000, vec_mtime - 1_000_000))
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) == (6, 8)
    assert meta_path.is_file()

    # 5. Mismatched records.jsonl.gz sha256 invalidates.
    orig_rec_bytes = rec_file.read_bytes()
    _write_gz_jsonl(rec_file, _sample_records(7))
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) is None
    rec_file.write_bytes(orig_rec_bytes)
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) == (6, 8)

    # 6. Missing records.jsonl.gz (only plain records.jsonl present) returns None.
    rec_file.unlink()
    (rec_dir / "records.jsonl").write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) is None
    rec_file.write_bytes(orig_rec_bytes)
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) == (6, 8)

    # 7. Corrupt / truncated vector files invalidate.
    orig_vec_bytes = vec_path.read_bytes()
    vec_path.write_bytes(orig_vec_bytes[: len(orig_vec_bytes) // 2])
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) is None

    vec_path.write_bytes(b"not a zip")
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) is None

    # Valid zip with undersized /data/ entry invalidates both legacy and sidecar paths.
    with zipfile.ZipFile(vec_path, "w") as zf:
        zf.writestr("archive/data/0", b"x" * 4)
    meta_path.unlink(missing_ok=True)
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) is None

    bad_zip_size = vec_path.stat().st_size
    bad_meta = {
        "key": {
            "model": str(model_dir),
            "weights": "abcd",
            "records": dense_retriever._sha256_file(str(rec_file)),
            "record_length": 128,
            "card_relation_cap": 6,
            "card_max_other_names": 10,
        },
        "num_records": 6,
        "dim": 8,
        "vectors_size": bad_zip_size,
        "model_fingerprint": dense_retriever._model_file_fingerprint(str(model_dir)),
    }
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    assert dense_retriever.verify_vectors_fast(str(vec_path), str(model_dir), str(rec_dir)) is None


def test_verify_vectors_fast_hub_cache_offline_only(tmp_path, monkeypatch):
    rec_dir = tmp_path / "ror_records"
    records = _sample_records(4)
    rec_file = rec_dir / "records.jsonl.gz"
    _write_gz_jsonl(rec_file, records)

    hf_cache = tmp_path / "hf_hub_cache"
    monkeypatch.setenv("HF_HUB_CACHE", str(hf_cache))

    repo_id = "example-org/funder-retriever-test"
    vec_path = tmp_path / "hub_vectors.pt"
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

    # Uncached Hub repo must return None without network access.
    assert dense_retriever.verify_vectors_fast(str(vec_path), repo_id, str(rec_dir)) is None

    # Populate local HF cache snapshot for repo_id.
    commit = "1111111111111111111111111111111111111111"
    repo_cache = hf_cache / "models--example-org--funder-retriever-test"
    (repo_cache / "refs").mkdir(parents=True)
    (repo_cache / "refs" / "main").write_text(commit, encoding="utf-8")
    snap = repo_cache / "snapshots" / commit
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    (snap / "retriever_config.json").write_text(json.dumps({"relation_cap": 6, "max_other_names": 10}), encoding="utf-8")

    assert dense_retriever.verify_vectors_fast(str(vec_path), repo_id, str(rec_dir)) == (4, 8)
    meta = json.loads(Path(f"{vec_path}.meta.json").read_text(encoding="utf-8"))
    assert meta["model_fingerprint"] == {"hub_repo": repo_id, "commit": commit}

    # Updating cached Hub commit invalidates sidecar.
    commit2 = "2222222222222222222222222222222222222222"
    (repo_cache / "refs" / "main").write_text(commit2, encoding="utf-8")
    snap2 = repo_cache / "snapshots" / commit2
    snap2.mkdir(parents=True)
    (snap2 / "config.json").write_text("{}", encoding="utf-8")
    (snap2 / "retriever_config.json").write_text(json.dumps({"relation_cap": 6, "max_other_names": 10}), encoding="utf-8")
    assert dense_retriever.verify_vectors_fast(str(vec_path), repo_id, str(rec_dir)) is None


def test_stage_dataset_to_local_inference_and_full_transitions(tmp_path):
    dataset = tmp_path / "dataset"
    _write_gz_jsonl(dataset / "data" / "ror_records" / "records.jsonl.gz", _sample_records(2))
    (dataset / "data" / "lookups").mkdir(parents=True)
    (dataset / "data" / "lookups" / "scheme_to_ror_candidates.json").write_text("{}", encoding="utf-8")
    (dataset / "data" / "splits").mkdir(parents=True)
    (dataset / "data" / "splits" / "heavy_split.bin").write_bytes(b"split-data")
    (dataset / "data" / "stage2a_pretrain").mkdir(parents=True)
    (dataset / "data" / "stage2a_pretrain" / "train.jsonl.gz").write_bytes(b"pretrain-data")
    # Intentionally omit data/splits/ror_strata_metadata.json.gz for inference staging test.

    work = tmp_path / "work"
    lib_sh = JOBS_DIR / "lib.sh"

    def _run_stage(extra_env: dict[str, str], check_cmd: str = "") -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env.update(
            {
                "WORK": str(work),
                "DATASET_DIR": str(dataset),
                "CODE": str(ROOT_DIR),
                "STAGE_LOCAL": "1",
            }
        )
        env.pop("ROOT_DIR", None)
        env.pop("STAGE_MODE", None)
        env.update(extra_env)
        script = f'set -euo pipefail; source "{lib_sh}"; stage_dataset_to_local; {check_cmd}'
        return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)

    # 1. STAGE_MODE=inference succeeds without ror_strata_metadata.json.gz, copies only ror_records + lookups.
    res_inf = _run_stage({"STAGE_MODE": "inference"})
    assert res_inf.returncode == 0, res_inf.stderr
    staged_data = work / "dataset" / "data"
    assert (staged_data / "ror_records" / "records.jsonl.gz").is_file()
    assert (staged_data / "lookups" / "scheme_to_ror_candidates.json").is_file()
    assert (staged_data / ".staged_inference").is_file()
    assert not (staged_data / ".staged").exists()
    assert not (staged_data / "splits").exists()
    assert not (staged_data / "stage2a_pretrain").exists()

    # 2. Second STAGE_MODE=inference call is a no-op (preserves marker file inside staged ror_records).
    marker = staged_data / "ror_records" / ".keep_sentinel"
    marker.write_text("ok", encoding="utf-8")
    res_inf2 = _run_stage({"STAGE_MODE": "inference"})
    assert res_inf2.returncode == 0, res_inf2.stderr
    assert marker.is_file()

    # 3. STAGE_MODE=full fails without ror_strata_metadata.json.gz, then succeeds once present on top of .staged_inference.
    res_full_missing = _run_stage({"STAGE_MODE": "full"})
    assert res_full_missing.returncode != 0

    _write_gz_jsonl(dataset / "data" / "splits" / "ror_strata_metadata.json.gz", [{}])
    res_full = _run_stage({"STAGE_MODE": "full"})
    assert res_full.returncode == 0, res_full.stderr
    assert (staged_data / ".staged").is_file()
    assert (staged_data / "splits" / "ror_strata_metadata.json.gz").is_file()
    assert (staged_data / "splits" / "heavy_split.bin").is_file()
    assert (staged_data / "stage2a_pretrain" / "train.jsonl.gz").is_file()
    assert not marker.exists()

    # 4. Subsequent STAGE_MODE=inference on top of .staged is an instant no-op.
    marker2 = staged_data / "ror_records" / ".keep_after_full"
    marker2.write_text("ok", encoding="utf-8")
    res_inf_after_full = _run_stage({"STAGE_MODE": "inference"})
    assert res_inf_after_full.returncode == 0, res_inf_after_full.stderr
    assert marker2.is_file()
    assert (staged_data / "splits" / "heavy_split.bin").is_file()

    # 5. STAGE_LOCAL=0 with STAGE_MODE=inference works without ror_strata_metadata.json.gz.
    (dataset / "data" / "splits" / "ror_strata_metadata.json.gz").unlink()
    res_direct = _run_stage({"STAGE_LOCAL": "0", "STAGE_MODE": "inference"}, 'test "$ROOT_DIR" = "$DATASET_DIR"')
    assert res_direct.returncode == 0, res_direct.stderr

    # 6. Invalid STAGE_MODE fails loudly.
    res_bad = _run_stage({"STAGE_MODE": "invalid"})
    assert res_bad.returncode != 0


def test_match_sh_defaults_to_inference_staging_without_splits(tmp_path):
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
    env.update(
        {
            "CODE": str(ROOT_DIR),
            "WORK": str(work),
            "DATASET_DIR": str(dataset),
            "BUCKET_ROOT": str(tmp_path / "bucket"),
            "PY": str(fake_py),
            "INPUT": str(inp),
            "OUT": str(out),
            "CUDA_VISIBLE_DEVICES": "",
        }
    )
    env.pop("ROOT_DIR", None)
    env.pop("STAGE_MODE", None)
    res = subprocess.run(["bash", str(JOBS_DIR / "match.sh")], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert (work / "dataset" / "data" / ".staged_inference").is_file()
    assert not (work / "dataset" / "data" / ".staged").exists()
    assert out.is_file()


def test_benchmark_match_shard_prob_tol_default():
    bench = _load_benchmark_module()
    sig = inspect.signature(bench.verify_sharded_equivalence)
    assert sig.parameters["prob_tol"].default == pytest.approx(0.35)

    args = bench.build_parser().parse_args([])
    assert args.shard_prob_tol == pytest.approx(0.35)
    assert args.prob_tol == pytest.approx(1e-3)
