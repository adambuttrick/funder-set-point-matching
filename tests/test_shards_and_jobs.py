"""Unit tests for jobs/shards.py, jobs/lib.sh, jobs/match.sh, and jobs/benchmark_match.py."""
from __future__ import annotations

import gzip
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from funder_set_point.match import _iter_input_items

ROOT_DIR = Path(__file__).resolve().parents[1]
JOBS_DIR = ROOT_DIR / "jobs"


def _load_job_module(name: str):
    spec = importlib.util.spec_from_file_location(name, JOBS_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def shards():
    return _load_job_module("shards")


@pytest.fixture
def bench():
    return _load_job_module("benchmark_match")


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def _make_stub_worker(tmp_path: Path) -> str:
    """Create a stub worker script mirroring funder_set_point.match input expansion and --resume."""
    stub = tmp_path / "stub_worker.py"
    stub.write_text(
        """
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--text-field", default="text")
ap.add_argument("--id-field", default="id")
ap.add_argument("--fail-shard-gpu")
ap.add_argument("--fail-after", type=int, default=0)
ap.add_argument("--sentinel-dir")
ap.add_argument("--log-file")
a, _ = ap.parse_known_args()

gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
done = 0
if a.resume and os.path.exists(a.out):
    with open(a.out, encoding="utf-8") as fp:
        done = sum(1 for line in fp if line.endswith("\\n"))

expanded = []
with open(a.input, encoding="utf-8") as fp:
    idx = 0
    for line in fp:
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row.get("assertions"), list):
            rec_id = str(row.get("record_id") or row.get(a.id_field) or idx)
            for a_idx, assn in enumerate(row["assertions"]):
                expanded.append({
                    "id": f"{rec_id}:{a_idx}",
                    "text": (assn or {}).get("funder_name", ""),
                    "gpu": gpu,
                    "shard_in": os.path.basename(a.input),
                })
        elif isinstance(row.get("candidates"), list):
            item_id = str(row.get(a.id_field) if row.get(a.id_field) is not None else (row.get("record_id") or idx))
            q = row.get("query") if row.get("query") is not None else row.get(a.text_field, "")
            expanded.append({
                "id": item_id,
                "text": q,
                "candidates": row["candidates"],
                "gpu": gpu,
                "shard_in": os.path.basename(a.input),
            })
        else:
            item_id = str(row.get(a.id_field) if row.get(a.id_field) is not None else (row.get("record_id") or idx))
            val = row.get(a.text_field)
            if val is None:
                val = row.get("name") or row.get("funder_name") or ""
            expanded.append({
                "id": item_id,
                "text": str(val),
                "gpu": gpu,
                "shard_in": os.path.basename(a.input),
            })
        idx += 1

should_fail = False
if a.fail_shard_gpu is not None and gpu == a.fail_shard_gpu and a.sentinel_dir:
    sentinel = os.path.join(a.sentinel_dir, f"failed-{os.path.basename(a.input)}")
    if not os.path.exists(sentinel):
        should_fail = True
        with open(sentinel, "w", encoding="utf-8") as sf:
            sf.write("failed\\n")

mode = "a" if a.resume else "w"
written = 0
with open(a.out, mode, encoding="utf-8") as out:
    for item in expanded[done:]:
        if should_fail and written >= a.fail_after:
            sys.exit(1)
        out.write(json.dumps(item, ensure_ascii=False) + "\\n")
        out.flush()
        if a.log_file:
            with open(a.log_file, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({"gpu": gpu, "shard_in": item["shard_in"], "id": item["id"]}) + "\\n")
        written += 1
if should_fail:
    sys.exit(1)
""",
        encoding="utf-8",
    )
    return str(stub)


def test_visible_devices_and_cuda_mask_handling(shards):
    assert shards.visible_devices(3, 1, {}) == ["0", "1", "2"]
    assert shards.visible_devices(2, 2, {}) == ["0", "0", "1", "1"]
    with pytest.raises(SystemExit, match=r"exceeds visible CUDA devices \(0\)"):
        shards.visible_devices(2, 2, {"CUDA_VISIBLE_DEVICES": ""})
    with pytest.raises(SystemExit, match=r"exceeds visible CUDA devices \(0\)"):
        shards.visible_devices(1, 1, {"CUDA_VISIBLE_DEVICES": "  "})
    assert shards.visible_devices(2, 2, {"CUDA_VISIBLE_DEVICES": "2,5"}) == ["2", "2", "5", "5"]
    assert shards.visible_devices(2, 2, {"CUDA_VISIBLE_DEVICES": "MIG-a, MIG-b, MIG-c"}) == [
        "MIG-a", "MIG-a", "MIG-b", "MIG-b",
    ]
    with pytest.raises(SystemExit, match="exceeds visible"):
        shards.visible_devices(3, 1, {"CUDA_VISIBLE_DEVICES": "0,1"})
    with pytest.raises(SystemExit, match="exceeds visible"):
        shards.visible_devices(1, 1, {"CUDA_VISIBLE_DEVICES": "-1"})
    with pytest.raises(SystemExit, match="exceeds visible"):
        shards.visible_devices(1, 1, {"CUDA_VISIBLE_DEVICES": "none"})
    with pytest.raises(SystemExit, match="at least 1"):
        shards.visible_devices(0, 1, {})
    with pytest.raises(SystemExit, match="at least 1"):
        shards.visible_devices(1, 0, {})


@pytest.mark.parametrize("partition", ["hash", "contiguous"])
@pytest.mark.parametrize("fmt", ["txt_crlf_blank", "txt_gz_crlf_blank", "jsonl", "jsonl.gz"])
def test_shards_formats_blank_lines_and_exact_order(shards, tmp_path, monkeypatch, partition, fmt):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    stub = _make_stub_worker(tmp_path)

    if fmt in ("txt_crlf_blank", "txt_gz_crlf_blank"):
        raw_lines = [
            "Alpha Foundation",
            "",
            "Beta Institute ",
            "Alpha Foundation",
            "東京大学",
            "Gamma Trust",
            "",
            "Delta Agency",
        ]
        raw = b"".join(s.encode("utf-8") + (b"\r\n" if i % 2 == 0 else b"\n") for i, s in enumerate(raw_lines))
        if fmt == "txt_crlf_blank":
            inp = tmp_path / "input.txt"
            inp.write_bytes(raw)
        else:
            inp = tmp_path / "input.txt.gz"
            with gzip.open(inp, "wb") as gz:
                gz.write(raw)
        expected = [(str(i), s) for i, s in enumerate(raw_lines)]
    else:
        rows = [
            {"id": "k0", "text": "Alpha Foundation"},
            {"text": "Missing ID Row"},  # non-blank index 1 -> fallback id "1"
            {"id": 0, "text": "Zero ID Kept"},  # id=0 is not None -> "0"
            {"id": "", "text": "Empty ID Kept"},  # id="" is not None -> ""
            {"record_id": "rec4", "text": "Record ID Fallback"},
            {"id": "k5", "text": "Alpha Foundation"},
            {"id": "k6", "text": "東京大学"},
        ]
        lines_out = []
        for idx, r in enumerate(rows):
            if idx in (1, 4):
                lines_out.append("   ")  # blank/whitespace line skipped by match.py
            lines_out.append(json.dumps(r, ensure_ascii=False))
        if fmt == "jsonl":
            inp = tmp_path / "input.jsonl"
            # Omit trailing newline on final row to verify normalization.
            inp.write_text("\n".join(lines_out), encoding="utf-8")
        else:
            inp = tmp_path / "input.jsonl.gz"
            with gzip.open(inp, "wt", encoding="utf-8") as fp:
                fp.write("\n".join(lines_out) + "\n")
        expected = [
            ("k0", "Alpha Foundation"),
            ("1", "Missing ID Row"),
            ("0", "Zero ID Kept"),
            ("", "Empty ID Kept"),
            ("rec4", "Record ID Fallback"),
            ("k5", "Alpha Foundation"),
            ("k6", "東京大学"),
        ]

    # Verify expected IDs match funder_set_point.match._iter_input_items exactly.
    match_items = list(_iter_input_items(str(inp), "text", "id", frozenset()))
    assert [it[0] for it in match_items] == [eid for eid, _ in expected]

    out = tmp_path / "answers.jsonl"
    # Omit --work-dir on contiguous to test default work_dir == f"{out}.parts" without filename collisions.
    argv = [
        "--input", str(inp), "--out", str(out), "--gpus", "2", "--procs-per-gpu", "2",
        "--partition", partition,
    ]
    if partition == "hash":
        argv.extend(["--work-dir", str(tmp_path / "work")])
    argv.extend(["--", sys.executable, stub])

    shards.main(argv)

    assert not (tmp_path / "answers.jsonl.parts").exists()
    out_rows = _read_jsonl(out)
    assert [(r["id"], r["text"]) for r in out_rows] == expected
    assert all("\r" not in r["text"] for r in out_rows)


@pytest.mark.parametrize("partition", ["hash", "contiguous"])
@pytest.mark.parametrize("gz", [False, True])
def test_shards_work_multiplicity_zero_and_three_assertions_and_fallback_ids(shards, tmp_path, monkeypatch, partition, gz):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    stub = _make_stub_worker(tmp_path)

    raw_records = [
        # Non-blank index 0: 0-assertion work -> emits 0 rows but still advances global row index!
        {"assertions": []},
        # Non-blank index 1: 3-assertion work without record_id -> fallback "1:0", "1:1", "1:2"
        {
            "assertions": [
                {"funder_name": "NSF"},
                {"funder_name": "NIH"},
                {"funder_name": "Wellcome Trust"},
            ],
        },
        # Non-blank index 2: flat query without id -> fallback "2"
        {"text": "European Research Council"},
        # Non-blank index 3: explicit record_id with 2 assertions -> "w3:0", "w3:1"
        {
            "record_id": "w3",
            "work_context": {"title": "Deep learning", "affiliation_countries": ["US"]},
            "assertions": [
                {"funder_name": "NSF"},
                {"funder_name": "DARPA"},
            ],
        },
        # Non-blank index 4: 0-assertion work with record_id -> emits 0 rows
        {"record_id": "empty-work", "assertions": []},
        # Non-blank index 5: single-assertion work with empty record_id -> fallback "5:0"
        {"record_id": "", "assertions": [{"funder_name": "DFG"}]},
        # Non-blank index 6: structured query without id -> fallback "6"
        {"name": "NSFC", "award_ids": ["62176001"], "work_countries": ["CN"]},
    ]

    payload_lines = [
        "",
        json.dumps(raw_records[0]),
        "   ",
        json.dumps(raw_records[1]),
        json.dumps(raw_records[2]),
        "\t",
        json.dumps(raw_records[3]),
        json.dumps(raw_records[4]),
        json.dumps(raw_records[5]),
        json.dumps(raw_records[6]),
    ]
    if gz:
        inp = tmp_path / "works.jsonl.gz"
        with gzip.open(inp, "wt", encoding="utf-8") as fp:
            fp.write("\n".join(payload_lines) + "\n")
    else:
        inp = tmp_path / "works.jsonl"
        inp.write_text("\n".join(payload_lines) + "\n", encoding="utf-8")

    match_items = list(_iter_input_items(str(inp), "text", "id", frozenset()))
    expected_ids = [it[0] for it in match_items]
    assert expected_ids == ["1:0", "1:1", "1:2", "2", "w3:0", "w3:1", "5:0", "6"]
    assert shards.count_expected_output_rows(str(inp)) == len(expected_ids)

    out = tmp_path / "out.jsonl"
    shards.main([
        "--input", str(inp), "--out", str(out), "--gpus", "2", "--procs-per-gpu", "2",
        "--partition", partition, "--work-dir", str(tmp_path / "work"),
        "--", sys.executable, stub,
    ])
    out_rows = _read_jsonl(out)
    assert [r["id"] for r in out_rows] == expected_ids
    assert [r["text"] for r in out_rows] == [
        "NSF", "NIH", "Wellcome Trust", "European Research Council", "NSF", "DARPA", "DFG", "NSFC",
    ]


def test_hash_colocation_and_skew_safe_contextual_routing(shards, tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "10,11,12,13")
    stub = _make_stub_worker(tmp_path)

    rows = []
    # 1. Identical Mode 1/2 single-assertion works with distinct record_ids must co-locate on one shard.
    for i in range(8):
        rows.append({
            "record_id": f"m1_{i}",
            "assertions": [{"funder_name": "National Science Foundation", "funding_scheme": ["CAREER"], "award_ids": ["123"]}],
        })
    # 2. Identical non-contextual structured queries must co-locate on one shard.
    for i in range(6):
        rows.append({"id": f"sq_{i}", "name": "Wellcome Trust", "scheme": "Investigator"})
    # 3. Identical answer rows must co-locate on one shard.
    for i in range(6):
        rows.append({"id": f"ans_{i}", "query": "[TARGET] name: NIH", "candidates": ["https://ror.org/01cwqze88"]})
    # 4. Contextual Mode 4/5 works all naming the same mega-funder ("NSFC") must spread across shards!
    for i in range(24):
        rows.append({
            "record_id": f"ctx_work_{i}",
            "work_context": {"title": f"Paper title {i}", "affiliation_countries": ["CN"]},
            "funding_statement": f"Supported by NSFC grant 6217{i:04d}.",
            "assertions": [{"funder_name": "NSFC"}],
        })
    # 5. Contextual structured queries all naming "NSFC" with distinct titles/statements must spread across shards!
    for i in range(24):
        rows.append({
            "id": f"ctx_sq_{i}",
            "name": "NSFC",
            "work_title": f"Unique Study {i}",
            "work_countries": ["CN"],
            "funding_statement": f"Funded under NSFC {i}.",
        })

    inp = tmp_path / "skew.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "skew_out.jsonl"

    shards.main([
        "--input", str(inp), "--out", str(out), "--gpus", "4", "--partition", "hash",
        "--work-dir", str(tmp_path / "w"), "--", sys.executable, stub,
    ])
    out_rows = _read_jsonl(out)
    by_id = {r["id"]: r for r in out_rows}

    assert len({by_id[f"m1_{i}:0"]["gpu"] for i in range(8)}) == 1
    assert len({by_id[f"sq_{i}"]["gpu"] for i in range(6)}) == 1
    assert len({by_id[f"ans_{i}"]["gpu"] for i in range(6)}) == 1
    assert len({by_id[f"ctx_work_{i}:0"]["gpu"] for i in range(24)}) >= 3
    assert len({by_id[f"ctx_sq_{i}"]["gpu"] for i in range(24)}) >= 3


@pytest.mark.parametrize("partition", ["hash", "contiguous"])
def test_empty_inputs_and_zero_row_shards_skip_workers(shards, tmp_path, monkeypatch, partition):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    stub = _make_stub_worker(tmp_path)

    # File containing only blank lines and 0-assertion works -> 0 output rows, zero workers spawned.
    only_empty = tmp_path / "zero_out.jsonl"
    only_empty.write_text('\n{"assertions": []}\n   \n{"record_id": "x", "assertions": []}\n', encoding="utf-8")
    out_zero = tmp_path / "out_zero.jsonl"
    log_zero = tmp_path / "log_zero.jsonl"
    shards.main([
        "--input", str(only_empty), "--out", str(out_zero), "--gpus", "4",
        "--partition", partition, "--work-dir", str(tmp_path / "w0"),
        "--", sys.executable, stub, "--log-file", str(log_zero),
    ])
    assert out_zero.read_text(encoding="utf-8") == ""
    assert not log_zero.exists()
    assert not (tmp_path / "out_zero.jsonl.parts").exists()

    # Single-row input across 4 parts -> at most 1 worker spawns; 3 empty shards never launch Python.
    one_in = tmp_path / "one.jsonl"
    one_in.write_text(json.dumps({"id": "only", "text": "NSF"}) + "\n", encoding="utf-8")
    out_one = tmp_path / "out_one.jsonl"
    log_one = tmp_path / "log_one.jsonl"
    shards.main([
        "--input", str(one_in), "--out", str(out_one), "--gpus", "4",
        "--partition", partition, "--work-dir", str(tmp_path / "w1"),
        "--", sys.executable, stub, "--log-file", str(log_one),
    ])
    assert [r["id"] for r in _read_jsonl(out_one)] == ["only"]
    assert len({e["shard_in"] for e in _read_jsonl(log_one)}) == 1


@pytest.mark.parametrize("partition", ["hash", "contiguous"])
@pytest.mark.parametrize("wipe_work", [False, True])
def test_resume_after_partial_failure_and_plan_validation(shards, tmp_path, monkeypatch, partition, wipe_work):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "10,11")
    stub = _make_stub_worker(tmp_path)

    rows = [
        {"record_id": f"w{i}", "work_context": {"title": f"T{i}"}, "assertions": [{"funder_name": f"F{i}"}, {"funder_name": f"G{i}"}]}
        for i in range(16)
    ]
    inp = tmp_path / "resume_in.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "resume_out.jsonl"
    work = tmp_path / "work"
    sentinel = tmp_path / "sentinel"
    sentinel.mkdir()
    log_file = tmp_path / "processed.jsonl"

    argv = [
        "--input", str(inp), "--out", str(out), "--gpus", "2", "--procs-per-gpu", "2",
        "--partition", partition, "--work-dir", str(work),
        "--", sys.executable, stub, "--fail-shard-gpu", "11", "--fail-after", "1",
        "--sentinel-dir", str(sentinel), "--log-file", str(log_file),
    ]
    with pytest.raises(SystemExit, match="match failed on shards"):
        shards.main(argv)

    parts_dir = tmp_path / "resume_out.jsonl.parts"
    plan = json.loads((parts_dir / "plan.json").read_text(encoding="utf-8"))
    assert plan["rows"] == 32
    assert plan["gpus"] == 2
    assert plan["procs_per_gpu"] == 2
    assert plan["parts"] == 4
    assert plan["partition"] == partition
    assert sum(plan["part_rows"]) == 32

    # Mismatched --gpus, --procs-per-gpu, or --partition must fail fast!
    with pytest.raises(SystemExit, match="another input"):
        shards.main([
            "--input", str(inp), "--out", str(out), "--gpus", "1", "--procs-per-gpu", "4",
            "--partition", partition, "--work-dir", str(work), "--", sys.executable, stub,
        ])
    with pytest.raises(SystemExit, match="another input"):
        shards.main([
            "--input", str(inp), "--out", str(out), "--gpus", "2", "--procs-per-gpu", "1",
            "--partition", partition, "--work-dir", str(work), "--", sys.executable, stub,
        ])
    with pytest.raises(SystemExit, match="another input"):
        shards.main([
            "--input", str(inp), "--out", str(out), "--gpus", "2", "--procs-per-gpu", "2",
            "--partition", "contiguous" if partition == "hash" else "hash",
            "--work-dir", str(work), "--", sys.executable, stub,
        ])

    before = len(_read_jsonl(log_file))
    if wipe_work:
        shutil.rmtree(work)
        work.mkdir()

    cut_calls = 0
    orig_cut = shards.cut_hash if partition == "hash" else shards.cut_contiguous

    def _spy_cut(*args, **kwargs):
        nonlocal cut_calls
        cut_calls += 1
        return orig_cut(*args, **kwargs)

    spawned_gpus = []
    orig_popen = shards.subprocess.Popen

    def _spy_popen(cmd, *args, **kwargs):
        spawned_gpus.append((kwargs.get("env") or {}).get("CUDA_VISIBLE_DEVICES"))
        return orig_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(shards, "cut_hash" if partition == "hash" else "cut_contiguous", _spy_cut)
    monkeypatch.setattr(shards.subprocess, "Popen", _spy_popen)
    shards.main(argv)
    monkeypatch.setattr(shards, "cut_hash" if partition == "hash" else "cut_contiguous", orig_cut)
    monkeypatch.setattr(shards.subprocess, "Popen", orig_popen)

    assert cut_calls == (1 if wipe_work else 0)
    # Completed shards on GPU 10 skipped spawning worker subprocesses completely.
    assert spawned_gpus and set(spawned_gpus) == {"11"}
    assert not parts_dir.exists()
    # Generated files in work_dir and the empty work_dir itself are cleaned up on completion.
    assert not work.exists()
    out_rows = _read_jsonl(out)
    expected_ids = [f"w{i}:{a}" for i in range(16) for a in (0, 1)]
    assert [r["id"] for r in out_rows] == expected_ids

    resumed_entries = _read_jsonl(log_file)[before:]
    assert {e["gpu"] for e in resumed_entries} == {"11"}

    # Complete output exits cleanly BEFORE visible_devices check, even on a CPU node (CUDA_VISIBLE_DEVICES="").
    before_done = len(_read_jsonl(log_file))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    shards.main(argv)
    assert len(_read_jsonl(log_file)) == before_done
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "10,11")

    # Truncated partial output (simulating interrupted single-process run) fails fast.
    partial_out = tmp_path / "partial.jsonl"
    partial_out.write_text(json.dumps(out_rows[0]) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="1 of 32 complete rows"):
        shards.main([
            "--input", str(inp), "--out", str(partial_out), "--gpus", "2",
            "--partition", partition, "--work-dir", str(tmp_path / "w_p"),
            "--", sys.executable, stub,
        ])


def test_shards_corrupted_order_bin_triggers_recut_and_placeholder_cmd(shards, tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    stub = _make_stub_worker(tmp_path)
    rows = [{"id": f"r{i}", "text": f"Org {i}"} for i in range(10)]
    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    work = tmp_path / "work"
    parts_dir = tmp_path / "out.jsonl.parts"
    parts_dir.mkdir()
    work.mkdir()

    # Pre-cut once, then truncate order.bin so _can_reuse_work returns False and forces deterministic recut.
    inputs, n_out, part_counts = shards.cut_hash(str(inp), 2, str(work), str(parts_dir / "order.bin"))
    plan = {
        "input": os.path.abspath(str(inp)),
        "rows": n_out,
        "gpus": 2,
        "procs_per_gpu": 1,
        "parts": 2,
        "partition": "hash",
        "part_rows": part_counts,
        "text_field": "text",
        "id_field": "id",
    }
    (parts_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (work / "work_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (parts_dir / "order.bin").write_bytes(b"\x00")  # wrong byte length!

    assert not shards._can_reuse_work(
        plan, str(work / "work_plan.json"), inputs, str(parts_dir / "order.bin"), 2, "hash", "text", "id"
    )

    # Also test {input}/{out} placeholder substitution in build_worker_cmd.
    shards.main([
        "--input", str(inp), "--out", str(out), "--gpus", "2", "--partition", "hash",
        "--work-dir", str(work), "--", sys.executable, stub, "--input={input}", "--out={out}", "--resume",
    ])
    assert [r["id"] for r in _read_jsonl(out)] == [f"r{i}" for i in range(10)]


def test_shards_field_forwarding_conflicts_and_allow_abbrev_false(shards, tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    stub = _make_stub_worker(tmp_path)

    rows = [
        {"uid": "u0", "funder": "National Science Foundation"},
        {"funder": "Wellcome Trust"},  # fallback uid -> "1"
        {"uid": "u2", "funder": "NSFC"},
    ]
    inp = tmp_path / "custom.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "custom_out.jsonl"

    # Forward explicit --text-field and --id-field to workers when absent from worker cmd;
    # --text-extra / --id-extra in worker cmd must NOT be misparsed as abbreviations.
    shards.main([
        "--input", str(inp), "--out", str(out), "--gpus", "2", "--partition", "hash",
        "--text-field", "funder", "--id-field", "uid",
        "--work-dir", str(tmp_path / "w_fields"),
        "--", sys.executable, stub, "--text-extra", "ignored", "--id-extra", "ignored2",
    ])
    out_rows = _read_jsonl(out)
    assert [(r["id"], r["text"]) for r in out_rows] == [
        ("u0", "National Science Foundation"),
        ("1", "Wellcome Trust"),
        ("u2", "NSFC"),
    ]
    assert not (tmp_path / "w_fields").exists()

    # Conflicting --text-field or --id-field between shards.py and worker cmd fails fast.
    with pytest.raises(SystemExit, match="conflicts with worker command --text-field"):
        shards.main([
            "--input", str(inp), "--out", str(tmp_path / "c1.jsonl"), "--gpus", "2",
            "--text-field", "funder", "--", sys.executable, stub, "--text-field", "other",
        ])
    with pytest.raises(SystemExit, match="conflicts with worker command --id-field"):
        shards.main([
            "--input", str(inp), "--out", str(tmp_path / "c2.jsonl"), "--gpus", "2",
            "--id-field", "uid", "--", sys.executable, stub, "--id-field", "other_id",
        ])


def test_shards_nondestructive_order_bin_on_mismatched_resume(shards, tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    stub = _make_stub_worker(tmp_path)

    rows = [{"id": f"r{i}", "text": f"Org {i}"} for i in range(6)]
    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    parts_dir = tmp_path / "out.jsonl.parts"
    parts_dir.mkdir()
    work = tmp_path / "work"
    work.mkdir()

    order_path = parts_dir / "order.bin"
    _, n_out, part_counts = shards.cut_hash(str(inp), 2, str(work), str(order_path))
    orig_order_bytes = order_path.read_bytes()
    plan = {
        "input": os.path.abspath(str(inp)),
        "rows": n_out,
        "gpus": 2,
        "procs_per_gpu": 1,
        "parts": 2,
        "partition": "hash",
        "part_rows": part_counts,
        "text_field": "text",
        "id_field": "id",
    }
    (parts_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    shutil.rmtree(work)

    # Mutate input row count before resuming -> must fail WITHOUT clobbering existing order.bin.
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows[:4]), encoding="utf-8")
    with pytest.raises(SystemExit, match="does not match"):
        shards.main([
            "--input", str(inp), "--out", str(out), "--gpus", "2", "--partition", "hash",
            "--work-dir", str(work), "--", sys.executable, stub,
        ])
    assert order_path.read_bytes() == orig_order_bytes
    assert not [name for name in os.listdir(parts_dir) if name.endswith(".tmp")]


def test_shards_reaps_child_workers_on_interrupt_and_spawn_failure(shards, tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    sleeper = tmp_path / "sleeper.py"
    sleeper.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")

    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(json.dumps({"id": f"r{i}", "text": f"Funder {i}"}) + "\n" for i in range(6)), encoding="utf-8")
    out = tmp_path / "out.jsonl"

    spawned: list[subprocess.Popen] = []
    orig_popen = shards.subprocess.Popen

    def _interrupt_on_second(cmd, *args, **kwargs):
        if len(spawned) == 1:
            raise KeyboardInterrupt("user cancelled")
        proc = orig_popen(cmd, *args, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(shards.subprocess, "Popen", _interrupt_on_second)
    with pytest.raises(KeyboardInterrupt):
        shards.main([
            "--input", str(inp), "--out", str(out), "--gpus", "2", "--partition", "contiguous",
            "--work-dir", str(tmp_path / "w_int"), "--", sys.executable, str(sleeper),
        ])
    assert len(spawned) == 1
    assert spawned[0].poll() is not None


def test_lib_sh_gpus_cuda_visible_devices_and_nvidia_smi(tmp_path):
    lib_sh = JOBS_DIR / "lib.sh"
    assert subprocess.run(["bash", "-n", str(lib_sh)], capture_output=True).returncode == 0

    def run_gpus(extra_env: dict[str, str], unset_cuda: bool = False, path_override: str | None = None) -> str:
        env = dict(os.environ)
        if unset_cuda:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        env.update(extra_env)
        if path_override is not None:
            env["PATH"] = path_override
        cmd = f'export WORK="{tmp_path / "w"}"; source "{lib_sh}"; gpus'
        res = subprocess.run([shutil.which("bash") or "/bin/bash", "-c", cmd], env=env, capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        return res.stdout.strip()

    assert run_gpus({"CUDA_VISIBLE_DEVICES": ""}) == "0"
    assert run_gpus({"CUDA_VISIBLE_DEVICES": "   "}) == "0"
    assert run_gpus({"CUDA_VISIBLE_DEVICES": "-1"}) == "0"
    assert run_gpus({"CUDA_VISIBLE_DEVICES": "none"}) == "0"
    assert run_gpus({"CUDA_VISIBLE_DEVICES": "NONE"}) == "0"
    assert run_gpus({"CUDA_VISIBLE_DEVICES": "0"}) == "1"
    assert run_gpus({"CUDA_VISIBLE_DEVICES": "0,2"}) == "2"
    assert run_gpus({"CUDA_VISIBLE_DEVICES": " 0, 2, "}) == "2"
    assert run_gpus({"CUDA_VISIBLE_DEVICES": "MIG-GPU-111/1/0, MIG-GPU-222/2/0"}) == "2"

    # Unset CUDA_VISIBLE_DEVICES with a mock nvidia-smi returning 3 GPUs.
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir()
    fake_smi = bin_dir / "nvidia-smi"
    fake_smi.write_text("#!/bin/sh\nprintf 'GPU 0: H200\\nGPU 1: H200\\nGPU 2: H200\\n'\n", encoding="utf-8")
    fake_smi.chmod(fake_smi.stat().st_mode | stat.S_IXUSR)
    assert run_gpus({}, unset_cuda=True, path_override=f"{bin_dir}:{os.environ.get('PATH', '')}") == "3"

    # Unset CUDA_VISIBLE_DEVICES with no nvidia-smi on PATH -> 0.
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    for tool in ("awk", "grep", "mkdir", "date"):
        src = shutil.which(tool)
        if src:
            os.symlink(src, empty_bin / tool)
    assert run_gpus({}, unset_cuda=True, path_override=str(empty_bin)) == "0"


def test_match_sh_syntax_worker_math_prewarm_sharding_and_guards(tmp_path):
    match_sh = JOBS_DIR / "match.sh"
    assert subprocess.run(["bash", "-n", str(match_sh)], capture_output=True).returncode == 0

    # Build a minimal dataset directory for stage_dataset_to_local.
    dataset = tmp_path / "dataset"
    (dataset / "data" / "ror_records").mkdir(parents=True)
    (dataset / "data" / "splits").mkdir(parents=True)
    (dataset / "data" / "lookups").mkdir(parents=True)
    with gzip.open(dataset / "data" / "ror_records" / "records.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps({"ror_id": "https://ror.org/021nxhr62", "name": "NSF"}) + "\n")
    with gzip.open(dataset / "data" / "splits" / "ror_strata_metadata.json.gz", "wt", encoding="utf-8") as f:
        f.write("{}\n")

    invocations = tmp_path / "match_sh_calls.jsonl"
    fake_py = tmp_path / "fake_py"
    fake_py.write_text(
        f"""#!{sys.executable}
import argparse, json, os, sys

LOG = {str(invocations)!r}
if len(sys.argv) >= 2 and sys.argv[1].endswith("shards.py"):
    import runpy
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
    sys.exit(0)

if len(sys.argv) >= 3 and sys.argv[1] == "-m" and sys.argv[2] == "funder_set_point.match":
    argv = sys.argv[3:]
    with open(LOG, "a", encoding="utf-8") as lf:
        lf.write(json.dumps({{
            "argv": argv,
            "cuda": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "omp": os.environ.get("OMP_NUM_THREADS"),
            "rayon": os.environ.get("RAYON_NUM_THREADS"),
        }}) + "\\n")
    mode = argv[0]
    if mode == "retriever":
        ap = argparse.ArgumentParser()
        ap.add_argument("--record-vectors", required=True)
        a, _ = ap.parse_known_args(argv[1:])
        os.makedirs(os.path.dirname(os.path.abspath(a.record_vectors)), exist_ok=True)
        open(a.record_vectors, "wb").write(b"vectors")
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    a, _ = ap.parse_known_args(argv[1:])
    rows = [json.loads(line) for line in open(a.input, encoding="utf-8") if line.strip()]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as out:
        for i, r in enumerate(rows):
            out.write(json.dumps({{"id": str(r.get("id", i)), "ror_ids": [], "p": []}}) + "\\n")
    sys.exit(0)

raise SystemExit(f"Unexpected fake_py call: {{sys.argv}}")
""",
        encoding="utf-8",
    )
    fake_py.chmod(fake_py.stat().st_mode | stat.S_IXUSR)

    inp = tmp_path / "queries.jsonl"
    inp.write_text(
        "".join(json.dumps({"id": f"q{i}", "text": f"Funder {i % 3}"}) + "\n" for i in range(12)),
        encoding="utf-8",
    )

    # 1. Multi-GPU + PROCS_PER_GPU=2 sharded run: verifies retriever prewarm on first GPU,
    #    uncapped worker math, OMP/RAYON thread scaling, --dedup-cache forwarding, and exact output order.
    out_sharded = tmp_path / "sharded_out.jsonl"
    vectors = tmp_path / "index" / "ror_vectors.pt"
    base_env = dict(
        os.environ,
        CODE=str(ROOT_DIR),
        DATASET_DIR=str(dataset),
        STAGE_LOCAL="0",
        BUCKET_ROOT=str(tmp_path / "bucket"),
        WORK=str(tmp_path / "work_s"),
        PY=str(fake_py),
        INPUT=str(inp),
        OUT=str(out_sharded),
        VECTORS=str(vectors),
        CUDA_VISIBLE_DEVICES="3,7",
        PROCS_PER_GPU="2",
        PARTITION="hash",
        DEDUP_CACHE="123456",
    )
    res = subprocess.run(["bash", str(match_sh)], env=base_env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert vectors.exists()
    assert [r["id"] for r in _read_jsonl(out_sharded)] == [f"q{i}" for i in range(12)]

    calls = _read_jsonl(invocations)
    # First call must be retriever prewarm on first visible GPU ("3"), followed by shard workers.
    assert calls[0]["argv"][0] == "retriever"
    assert calls[0]["cuda"] == "3"
    worker_calls = calls[1:]
    assert len(worker_calls) >= 1
    assert all("--dedup-cache" in c["argv"] and "123456" in c["argv"] for c in worker_calls)
    assert all(c["cuda"] in {"3", "7"} for c in worker_calls)
    assert all(c["omp"] == "2" for c in worker_calls)

    # 2. Verify uncapped WORKERS & RAYON_NUM_THREADS math via a mocked cgroup/cpus() override.
    math_probe = tmp_path / "probe.sh"
    math_probe.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
source "{JOBS_DIR / 'lib.sh'}"
cpus() {{ echo "$FAKE_CPUS"; }}
gpus() {{ echo "$FAKE_GPUS"; }}
check_math() {{
    local FAKE_CPUS=$1 FAKE_GPUS=$2 PROCS_PER_GPU=$3
    local RAW_GPUS N_GPUS TOTAL_PARTS _avail_cpus PER_PROC _default_workers _default_rayon
    RAW_GPUS=$(gpus)
    N_GPUS=$(( RAW_GPUS > 0 ? RAW_GPUS : 1 ))
    TOTAL_PARTS=$(( N_GPUS * PROCS_PER_GPU ))
    _avail_cpus=$(cpus)
    PER_PROC=$(( _avail_cpus / TOTAL_PARTS ))
    if [ "$PER_PROC" -lt 1 ]; then PER_PROC=1; fi
    _default_workers=$(( PER_PROC > 1 ? PER_PROC - 1 : 1 ))
    if [ "$PER_PROC" -le 4 ]; then
        _default_rayon=1
    else
        _default_rayon=$(( PER_PROC / 3 ))
        if [ "$_default_rayon" -lt 1 ]; then _default_rayon=1; fi
        if [ "$_default_rayon" -gt 8 ]; then _default_rayon=8; fi
    fi
    echo "$TOTAL_PARTS $PER_PROC $_default_workers $_default_rayon"
}}
check_math 23 1 1
check_math 23 1 2
check_math 192 8 1
check_math 4 1 1
check_math 2 2 2
""",
        encoding="utf-8",
    )
    mres = subprocess.run(["bash", str(math_probe)], env=dict(os.environ, WORK=str(tmp_path / "wm")), capture_output=True, text=True)
    assert mres.returncode == 0, mres.stderr
    assert mres.stdout.strip().splitlines() == [
        "1 23 22 7",   # 23 vCPU / 1 proc -> 22 workers (uncapped!), rayon 7
        "2 11 10 3",   # 23 vCPU / 2 procs -> 10 workers, rayon 3
        "8 24 23 8",   # 192 vCPU / 8 procs -> 23 workers, rayon capped at 8
        "1 4 3 1",     # 4 vCPU -> rayon 1
        "4 1 1 1",     # 2 vCPU / 4 procs -> clamped to PER_PROC=1, 1 worker, rayon 1
    ]

    # Verify match.sh itself does not cap WORKERS at 8 when cpus() > 9.
    match_text = match_sh.read_text(encoding="utf-8")
    assert "_default_workers -gt 8" not in match_text

    # 3. MODE=answer skips retriever prewarm.
    invocations.unlink()
    ans_in = tmp_path / "cands.jsonl"
    ans_in.write_text(
        "".join(json.dumps({"id": f"a{i}", "query": f"Q{i}", "candidates": ["r1"]}) + "\n" for i in range(4)),
        encoding="utf-8",
    )
    ans_out = tmp_path / "ans_out.jsonl"
    res_ans = subprocess.run(
        ["bash", str(match_sh)],
        env=dict(base_env, MODE="answer", INPUT=str(ans_in), OUT=str(ans_out), PROCS_PER_GPU="2", CUDA_VISIBLE_DEVICES="5"),
        capture_output=True,
        text=True,
    )
    assert res_ans.returncode == 0, res_ans.stderr
    ans_calls = _read_jsonl(invocations)
    assert all(c["argv"][0] == "answer" for c in ans_calls)

    # 4. TOTAL_PARTS == 1 fails fast when $OUT.parts/plan.json exists.
    conflict_out = tmp_path / "conflict.jsonl"
    (tmp_path / "conflict.jsonl.parts").mkdir()
    (tmp_path / "conflict.jsonl.parts" / "plan.json").write_text("{}", encoding="utf-8")
    res_c1 = subprocess.run(
        ["bash", str(match_sh)],
        env=dict(base_env, OUT=str(conflict_out), PROCS_PER_GPU="1", CUDA_VISIBLE_DEVICES="0"),
        capture_output=True,
        text=True,
    )
    assert res_c1.returncode != 0
    assert "plan.json exists from a sharded run" in res_c1.stderr

    # 5. TOTAL_PARTS > 1 fails fast WITHOUT running retriever prewarm when partial single-process $OUT exists.
    invocations.unlink()
    partial_out = tmp_path / "partial_single.jsonl"
    partial_out.write_text(json.dumps({"id": "q0", "ror_ids": [], "p": []}) + "\n", encoding="utf-8")
    res_c2 = subprocess.run(
        ["bash", str(match_sh)],
        env=dict(base_env, OUT=str(partial_out), PROCS_PER_GPU="2", CUDA_VISIBLE_DEVICES="0"),
        capture_output=True,
        text=True,
    )
    assert res_c2.returncode != 0
    assert "1 of 12 complete rows" in res_c2.stderr
    assert not invocations.exists()

    # 6. PROCS_PER_GPU > 1 on 0 GPUs fails fast.
    res_nogpu = subprocess.run(
        ["bash", str(match_sh)],
        env=dict(base_env, OUT=str(tmp_path / "nogpu.jsonl"), PROCS_PER_GPU="2", CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert res_nogpu.returncode != 0
    assert "requires at least 1 GPU" in res_nogpu.stderr

    # 7. No fragile grep check for --dedup-cache; mismatched plan.json fails fast BEFORE retriever prewarm.
    assert "grep -q -- '--dedup-cache'" not in match_text
    if invocations.exists():
        invocations.unlink()
    bad_plan_out = tmp_path / "bad_plan.jsonl"
    (tmp_path / "bad_plan.jsonl.parts").mkdir()
    (tmp_path / "bad_plan.jsonl.parts" / "plan.json").write_text(
        json.dumps({"input": str(inp.resolve()), "gpus": 4, "procs_per_gpu": 1, "parts": 4, "partition": "hash"}),
        encoding="utf-8",
    )
    res_bad_plan = subprocess.run(
        ["bash", str(match_sh)],
        env=dict(base_env, OUT=str(bad_plan_out), PROCS_PER_GPU="2", CUDA_VISIBLE_DEVICES="0"),
        capture_output=True,
        text=True,
    )
    assert res_bad_plan.returncode != 0
    assert "another input" in res_bad_plan.stderr
    assert not invocations.exists()

    # 8. MATCH_ARGS forwards retriever-safe flags (--retriever-batch-size) to prewarm without non-retriever flags.
    out_flags = tmp_path / "flags_out.jsonl"
    res_flags = subprocess.run(
        ["bash", str(match_sh)],
        env=dict(
            base_env,
            OUT=str(out_flags),
            PROCS_PER_GPU="2",
            CUDA_VISIBLE_DEVICES="3",
            MATCH_ARGS="--retriever-batch-size 128 --chunk-size 500",
        ),
        capture_output=True,
        text=True,
    )
    assert res_flags.returncode == 0, res_flags.stderr
    flag_calls = _read_jsonl(invocations)
    assert flag_calls[0]["argv"][0] == "retriever"
    assert "--retriever-batch-size" in flag_calls[0]["argv"] and "128" in flag_calls[0]["argv"]
    assert "--chunk-size" not in flag_calls[0]["argv"]


def test_benchmark_match_helpers_and_parity_verifiers(bench, tmp_path):
    # 1. Mode 1 benchmark loader + repeated corpus builder
    b_in = tmp_path / "bench.jsonl"
    b_in.write_text(
        "\n".join([
            json.dumps({"seq_no": 1, "input": "NSF", "num_occurrences": 100}),
            json.dumps({"seq_no": 2, "input": "NIH", "num_occurrences": 20}),
            json.dumps({"seq_no": 3, "input": "NSF", "num_occurrences": 50}),
        ]) + "\n",
        encoding="utf-8",
    )
    m1_rows, weights = bench.load_mode1_items(str(b_in))
    assert [r["text"] for r in m1_rows] == ["NSF", "NIH"]
    assert weights == [150, 20]

    corpus = bench.build_repeated_corpus(m1_rows, weights, size=50, seed=1363)
    assert len(corpus) == 50
    assert len({r["id"] for r in corpus}) == 50
    assert sum(1 for r in corpus if r["text"] == "NSF") > sum(1 for r in corpus if r["text"] == "NIH")

    # 2. Contextual works loader
    w_in = tmp_path / "works.jsonl.gz"
    with gzip.open(w_in, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"record_id": "m1", "assertions": [{"funder_name": "NSF"}]}) + "\n")
        f.write(json.dumps({
            "record_id": "m4",
            "work_context": {"title": "Study", "affiliation_countries": ["US"]},
            "assertions": [{"funder_name": "NSF"}],
        }) + "\n")
        f.write(json.dumps({
            "record_id": "m5",
            "work_context": {"title": "Study 2", "affiliation_countries": ["GB"]},
            "funding_statement": "Supported by Wellcome Trust.",
            "assertions": [{"funder_name": "Wellcome Trust"}],
        }) + "\n")
    works, mode_counts = bench.load_contextual_works(str(w_in))
    assert [w["record_id"] for w in works] == ["m4", "m5"]
    assert mode_counts == {"statement_and_assertions": 1, "work_metadata": 1}

    # 3. Output comparison parity helper
    ref_p = tmp_path / "ref.jsonl"
    same_p = tmp_path / "same.jsonl"
    diff_p = tmp_path / "diff.jsonl"
    ref_p.write_text(json.dumps({"id": "0", "ror_ids": ["r1"], "p": [0.9123]}) + "\n", encoding="utf-8")
    same_p.write_text(json.dumps({"id": "0", "ror_ids": ["r1"], "p": [0.9124]}) + "\n", encoding="utf-8")
    diff_p.write_text(json.dumps({"id": "0", "ror_ids": ["r2"], "p": [0.9123]}) + "\n", encoding="utf-8")

    ok = bench.compare_output_files(str(ref_p), str(same_p), prob_tol=1e-3)
    assert ok["passed"] is True
    assert ok["exact_id_order"] is True
    assert ok["exact_ror_ids"] == 1
    assert ok["exact_rows"] == 0
    assert ok["max_prob_diff"] == pytest.approx(1e-4, abs=1e-6)

    bad = bench.compare_output_files(str(ref_p), str(diff_p), prob_tol=1e-3)
    assert bad["passed"] is False
    assert bad["exact_ror_ids"] == 0

    bad_plen = tmp_path / "bad_plen.jsonl"
    bad_plen.write_text(json.dumps({"id": "0", "ror_ids": ["r1"], "p": [0.9123, 0.5]}) + "\n", encoding="utf-8")
    plen_cmp = bench.compare_output_files(str(ref_p), str(bad_plen), prob_tol=1e-3)
    assert plen_cmp["passed"] is False
    assert plen_cmp["sample_mismatches"][0]["reason"] == "prob_len_mismatch"

    # Device normalization for shard workers strips cuda:N (N > 0) while preserving cuda:0/cuda/cpu/None.
    assert bench._normalize_shard_device(None) is None
    assert bench._normalize_shard_device("cpu") == "cpu"
    assert bench._normalize_shard_device("cuda") == "cuda"
    assert bench._normalize_shard_device("cuda:0") == "cuda:0"
    assert bench._normalize_shard_device("cuda:1") is None
    assert bench._normalize_shard_device("cuda:3") is None

    # 4. Candidate equivalence helper tests BOTH matcher.candidates() and explicit two-phase head+tail (workers=1)
    #    and skips empty queries before calling matcher.retriever.search.
    from funder_set_point.match import FunderMatcher

    ror_dir = tmp_path / "mini_ror"
    lookups_dir = tmp_path / "mini_lookups"
    ror_dir.mkdir()
    lookups_dir.mkdir()
    with gzip.open(ror_dir / "records.jsonl.gz", "wt", encoding="utf-8") as gz:
        for rid, name, acr in (
            ("https://ror.org/021nxhr62", "National Science Foundation", ["NSF"]),
            ("https://ror.org/01cwqze88", "National Institutes of Health", ["NIH"]),
        ):
            gz.write(json.dumps({
                "ror_id": rid, "status": "active", "name": name, "acronyms": acr,
                "labels": [], "aliases": [], "places": [], "types": ["funder"],
                "fundref_ids": [], "relations": {},
            }) + "\n")
    for fn in ("withdrawn.json", "fundref_to_ror.json", "isni_to_ror.json", "grid_to_ror.json"):
        (ror_dir / fn).write_text("{}", encoding="utf-8")

    searched_queries = []

    class _StubRetriever:
        def search(self, texts, k):
            searched_queries.extend(texts)
            assert "" not in texts
            return [["https://ror.org/01cwqze88"] for _ in texts]

    with FunderMatcher(records_dir=str(ror_dir), lookups_dir=str(lookups_dir), retriever=None, set_model=None, workers=1) as fm:
        fm.retriever = _StubRetriever()
        eq = bench.verify_candidate_equivalence(
            fm,
            [
                {"id": "0", "text": "NSF"},
                {"id": "empty", "text": ""},
                {"record_id": "w_ctx", "funding_statement": "Supported by NIH.", "assertions": [{"assertion_idx": 0, "funder_name": "NSF"}]},
            ],
        )
    assert eq["passed"] is True
    assert eq["two_phase_passed"] is True
    assert eq["exact_matches"] == 3
    assert eq["two_phase_exact_matches"] == 3
    assert "" not in searched_queries

    # 5. Packed backward autograd verifier runs real forward_packed + loss.backward(), zeroes grads, restores eval mode.
    import torch
    from funder_set_point.hub_set_model import Packer, SetModel

    class _MiniTok:
        cls_token_id = 1
        sep_token_id = 2
        pad_token_id = 0
        bos_token_id = None
        eos_token_id = None

        def __call__(self, texts, add_special_tokens=False, truncation=True, max_length=None):
            return {"input_ids": [[3 + (ord(c) % 16) for c in t][:max_length] for t in texts]}

    class _MiniPackedEnc(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Cfg", (), {"hidden_size": 8})()
            self.emb = torch.nn.Embedding(32, 8)
            self.proj = torch.nn.Linear(8, 8)

    class _MiniSetModel(SetModel):
        def encode_packed(self, ids, cu_seqlens, max_seqlen):
            return self.enc.proj(self.enc.emb(ids.long()))

    mini_model = _MiniSetModel(_MiniPackedEnc()).eval()
    mini_cards = {"r1": "National Science Foundation", "r2": "Wellcome Trust"}
    mini_packer = Packer(_MiniTok(), mini_cards)
    fake_sm = type(
        "FakeSM",
        (),
        {"packed": True, "model": mini_model, "packer": mini_packer, "device": torch.device("cpu")},
    )()
    fake_matcher = type("FakeMatcher", (), {"set_model": fake_sm})()
    pb = bench.verify_packed_backward(fake_matcher, [("[TARGET] name: NSF", ["r1", "r2"])])
    assert pb["packed_backward_ok"] is True
    assert pb["head_grad_finite"] is True
    assert pb["encoder_grads_finite"] is True
    assert not mini_model.training
    assert all(p.grad is None for p in mini_model.parameters())

    # Skips cleanly when packed mode is False.
    fake_sm.packed = False
    pb_skip = bench.verify_packed_backward(fake_matcher, [("[TARGET] name: NSF", ["r1", "r2"])])
    assert pb_skip["skipped"] is True and pb_skip["packed_backward_ok"] is False

    # 6. Sharded equivalence helper running jobs/shards.py in hash and contiguous modes with distinct single vs shard args
    cmd_log = tmp_path / "bench_cmd_log.jsonl"
    stub_py = tmp_path / "bench_stub_py"
    stub_py.write_text(
        f"#!{sys.executable}\n"
        + f"CMD_LOG = {str(cmd_log)!r}\n"
        + r"""import argparse, json, os, runpy, sys
if len(sys.argv) >= 2 and sys.argv[1].endswith("shards.py"):
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
    sys.exit(0)
if len(sys.argv) >= 3 and sys.argv[1] == "-m" and sys.argv[2] == "funder_set_point.match":
    with open(CMD_LOG, "a", encoding="utf-8") as lf:
        lf.write(json.dumps(sys.argv[4:]) + "\n")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    a, _ = ap.parse_known_args(sys.argv[4:])
    rows = [json.loads(line) for line in open(a.input, encoding="utf-8") if line.strip()]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as out:
        for i, r in enumerate(rows):
            if isinstance(r.get("assertions"), list):
                rid = str(r.get("record_id") or r.get("id") or i)
                for j, _ in enumerate(r["assertions"]):
                    out.write(json.dumps({"id": f"{rid}:{j}", "ror_ids": ["r1"], "p": [0.95]}) + "\n")
            else:
                out.write(json.dumps({"id": str(r.get("id", i)), "ror_ids": ["r1"], "p": [0.95]}) + "\n")
    sys.exit(0)
raise SystemExit(f"Unexpected call: {sys.argv}")
""",
        encoding="utf-8",
    )
    stub_py.chmod(stub_py.stat().st_mode | stat.S_IXUSR)
    parity_rows = [
        {"id": "m1_0", "text": "NSF"},
        {"record_id": "w1", "assertions": [{"funder_name": "NSF"}, {"funder_name": "NIH"}]},
        {"id": "m1_1", "text": "Wellcome Trust"},
    ]
    sh_res = bench.verify_sharded_equivalence(
        parity_rows,
        single_match_args=["--workers", "4", "--device", "cuda:1"],
        shard_match_args=["--workers", "2"],
        work_dir=str(tmp_path / "bench_sh"),
        shards_script=str(JOBS_DIR / "shards.py"),
        python_exe=str(stub_py),
        shard_gpus=1,
        shard_procs_per_gpu=2,
    )
    assert sh_res["passed"] is True
    assert sh_res["hash"]["exact_rows"] == 4
    assert sh_res["contiguous"]["exact_rows"] == 4
    logged_cmds = _read_jsonl(cmd_log)
    assert "--device" in logged_cmds[0] and "cuda:1" in logged_cmds[0]
    assert "--workers" in logged_cmds[0] and "4" in logged_cmds[0]
    for shard_argv in logged_cmds[1:]:
        assert "--device" not in shard_argv
        assert "--workers" in shard_argv and "2" in shard_argv
