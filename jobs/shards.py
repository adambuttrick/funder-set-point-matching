"""Run funder matching across one or more GPUs and worker processes per GPU.

    python jobs/shards.py --input queries.jsonl --out answers.jsonl --gpus 4 \
        --procs-per-gpu 2 --partition hash -- \
        python -m funder_set_point.match run --records ... --lookups ...

By default (--partition hash), input rows stream in a single pass and route by a
skew-safe CRC32 key so identical Mode 1/2 queries co-locate on one worker and hit
its --dedup-cache while multi-assertion and contextual works balance uniformly.
OUT.parts/order.bin records output-line shard indices (accounting for multi-assertion
work expansion and 0-assertion work skipping) so exact output order is restored on
join. --partition contiguous keeps consecutive rows together and verifies per-shard
output counts. Interrupted runs resume from OUT.parts/plan.json.
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import zlib

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

_STRUCTURED_QUERY_FIELDS = (
    "name",
    "funder_name",
    "scheme",
    "funding_scheme",
    "award_ids",
    "award_title",
    "siblings",
    "work_countries",
    "work_affiliations",
    "work_affiliation_rors",
    "work_language",
    "work_type",
    "work_venue",
    "work_title",
    "funding_statement",
)

_CONTEXTUAL_QUERY_FIELDS = (
    "siblings",
    "work_countries",
    "work_affiliations",
    "work_affiliation_rors",
    "work_title",
    "work_venue",
    "funding_statement",
)

_NO_DEVICE_SENTINELS = frozenset({"-1", "none", "nodevfiles"})
_MATCH_MODES = frozenset({"run", "candidates", "answer"})


def _loads(raw: str):
    if _orjson is not None:
        return _orjson.loads(raw)
    return json.loads(raw)


def _dumps_line(obj) -> str:
    if _orjson is not None:
        return _orjson.dumps(obj).decode("utf-8") + "\n"
    return json.dumps(obj, ensure_ascii=False) + "\n"


def _canonical_key(payload) -> str:
    # Keep hash keys invariant to whether orjson is installed across hosts.
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def lines(path: str):
    with (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")) as f:
        yield from f


def _is_txt_path(path: str) -> bool:
    return path.endswith((".txt", ".txt.gz"))


def gpu_devices(n_gpus: int, env: dict[str, str] | None = None) -> list[str]:
    """Resolve `n_gpus` physical/MIG device IDs, honoring `CUDA_VISIBLE_DEVICES` when set."""
    if n_gpus < 1:
        raise SystemExit(f"--gpus must be at least 1 (got {n_gpus})")
    environ = os.environ if env is None else env
    raw = environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None or not raw.strip():
        return [str(i) for i in range(n_gpus)]
    visible = [
        tok
        for tok in (x.strip() for x in raw.split(","))
        if tok and tok.lower() not in _NO_DEVICE_SENTINELS
    ]
    if len(visible) < n_gpus:
        raise SystemExit(f"--gpus {n_gpus} exceeds visible CUDA devices ({len(visible)}): {raw!r}")
    return visible[:n_gpus]


def visible_devices(gpus: int, procs_per_gpu: int = 1, env: dict[str, str] | None = None) -> list[str]:
    """Map worker index `i` to `base_devices[i // procs_per_gpu]` honoring `CUDA_VISIBLE_DEVICES`."""
    if procs_per_gpu < 1:
        raise SystemExit(f"--procs-per-gpu must be at least 1 (got {procs_per_gpu})")
    base_devices = gpu_devices(gpus, env=env)
    total_parts = gpus * procs_per_gpu
    return [base_devices[i // procs_per_gpu] for i in range(total_parts)]


def _order_width(n_parts: int) -> int:
    if n_parts <= 256:
        return 1
    if n_parts <= 65536:
        return 2
    return 4


def _write_json_atomic(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(payload, fp)
    os.replace(tmp, path)


def _clear_dir(path: str) -> None:
    for name in os.listdir(path):
        entry = os.path.join(path, name)
        if os.path.isdir(entry) and not os.path.islink(entry):
            shutil.rmtree(entry)
        else:
            os.remove(entry)


def _has_work_context(wc) -> bool:
    return isinstance(wc, dict) and any(bool(v) for v in wc.values())


def _has_funding_statement(fs) -> bool:
    return bool(fs and str(fs).strip())


def _prepare_jsonl_row(
    row: dict,
    raw_line: str,
    row_idx: int,
    text_field: str,
    id_field: str,
) -> tuple[int, str | None, str]:
    """Return `(m_out, shard_line, hash_key)` matching `funder_set_point.match._normalize_item`."""
    if not isinstance(row, dict):
        raise ValueError(f"Expected JSON object at non-blank row {row_idx}, got {type(row).__name__}")

    clean_raw = raw_line.rstrip("\r\n")

    if isinstance(row.get("assertions"), list):
        assertions = row["assertions"]
        m_out = len(assertions)
        if m_out == 0:
            return 0, None, ""
        if (
            m_out == 1
            and not _has_work_context(row.get("work_context"))
            and not _has_funding_statement(row.get("funding_statement"))
        ):
            a0 = assertions[0] if isinstance(assertions[0], dict) else {}
            hash_key = _canonical_key(
                [a0.get("funder_name") or "", a0.get("funding_scheme") or [], a0.get("award_ids") or []]
            )
        else:
            rec_id = row.get("record_id") or row.get(id_field)
            hash_key = str(rec_id) if rec_id else clean_raw

        # Mirror match.py:279 `str(item.get("record_id") or item.get(id_field) or idx)`.
        if not row.get("record_id") and not row.get(id_field):
            patched = dict(row)
            patched["record_id"] = str(row_idx)
            out_line = _dumps_line(patched)
        else:
            out_line = clean_raw + "\n"
        return m_out, out_line, hash_key

    if isinstance(row.get("candidates"), list):
        q = row.get("query") if row.get("query") is not None else (row.get(text_field) or "")
        hash_key = _canonical_key([str(q), row["candidates"]])
    elif any(k in row for k in _STRUCTURED_QUERY_FIELDS):
        name = row.get("name") if row.get("name") is not None else (row.get("funder_name") or "")
        scheme = row.get("scheme") if row.get("scheme") is not None else row.get("funding_scheme")
        award_ids = row.get("award_ids")
        if any(bool(row.get(k)) for k in _CONTEXTUAL_QUERY_FIELDS):
            fs = row.get("funding_statement")
            fs_prefix = str(fs)[:64] if fs else ""
            hash_key = _canonical_key(
                [
                    name,
                    scheme,
                    award_ids,
                    row.get("work_title") or "",
                    row.get("work_venue") or "",
                    row.get("work_countries") or [],
                    fs_prefix,
                ]
            )
        else:
            hash_key = _canonical_key([name, scheme, award_ids])
    else:
        raw_text = row.get(text_field)
        hash_key = str(raw_text) if raw_text is not None else clean_raw

    # Mirror match.py:290 `item.get(id_field) if item.get(id_field) is not None else (item.get("record_id") or idx)`.
    if row.get(id_field) is None and not row.get("record_id"):
        patched = dict(row)
        patched[id_field] = str(row_idx)
        out_line = _dumps_line(patched)
    else:
        out_line = clean_raw + "\n"
    return 1, out_line, hash_key


def count_expected_output_rows(path: str) -> int:
    """Count exact output rows `match` emits for `path`, accounting for work assertions and blank lines."""
    if _is_txt_path(path):
        return sum(1 for _ in lines(path))
    total = 0
    for line in lines(path):
        if not line.strip():
            continue
        row = _loads(line)
        if isinstance(row, dict) and isinstance(row.get("assertions"), list):
            total += len(row["assertions"])
        else:
            total += 1
    return total


def _count_complete_lines(path: str) -> tuple[int, bool]:
    """Return `(complete_line_count, has_trailing_partial_line)` for an output file."""
    n = 0
    partial = False
    with open(path, "rb") as f:
        for line in f:
            if line.endswith(b"\n"):
                n += 1
            else:
                partial = True
    return n, partial


def _input_shard_paths(work_dir: str, n_parts: int) -> list[str]:
    # Distinct prefix `in-` prevents collisions with output `part-` files when work_dir == f"{out}.parts".
    return [os.path.join(work_dir, f"in-{i:02d}.jsonl") for i in range(n_parts)]


def cut_hash(
    path: str,
    n_parts: int,
    work_dir: str,
    order_path: str,
    text_field: str = "text",
    id_field: str = "id",
) -> tuple[list[str], int, list[int]]:
    """Stream `path` once into hash-partitioned shard inputs and write `order.bin` with output multiplicities."""
    os.makedirs(work_dir, exist_ok=True)
    paths = _input_shard_paths(work_dir, n_parts)
    is_txt = _is_txt_path(path)
    part_counts = [0] * n_parts
    width = _order_width(n_parts)
    order_tmp = order_path + ".tmp"
    buf = bytearray()
    n_out = 0
    row_idx = 0

    with contextlib.ExitStack() as stack:
        files = [stack.enter_context(open(p, "w", encoding="utf-8")) for p in paths]
        order_fp = stack.enter_context(open(order_tmp, "wb"))
        for line in lines(path):
            if is_txt:
                raw_text = line.rstrip("\r\n")
                out_line = _dumps_line({id_field: str(row_idx), text_field: raw_text})
                hash_key = raw_text
                m_out = 1
                row_idx += 1
            else:
                if not line.strip():
                    continue
                row = _loads(line)
                m_out, out_line, hash_key = _prepare_jsonl_row(row, line, row_idx, text_field, id_field)
                row_idx += 1
                if m_out == 0:
                    continue

            part = zlib.crc32(hash_key.encode("utf-8")) % n_parts
            files[part].write(out_line)
            part_counts[part] += m_out
            n_out += m_out
            if width == 1:
                if m_out == 1:
                    buf.append(part)
                else:
                    buf.extend(bytes((part,)) * m_out)
            else:
                part_bytes = part.to_bytes(width, "little")
                if m_out == 1:
                    buf.extend(part_bytes)
                else:
                    buf.extend(part_bytes * m_out)
            if len(buf) >= 65536:
                order_fp.write(buf)
                buf.clear()
        if buf:
            order_fp.write(buf)
    os.replace(order_tmp, order_path)
    print(f"{n_out} output rows in {n_parts} parts (hash): {part_counts}", file=sys.stderr)
    return paths, n_out, part_counts


def cut_contiguous(
    path: str,
    n_parts: int,
    work_dir: str,
    text_field: str = "text",
    id_field: str = "id",
) -> tuple[list[str], int, list[int]]:
    """Split `path` into contiguous shard inputs while preserving fallback IDs and exact output counts."""
    os.makedirs(work_dir, exist_ok=True)
    paths = _input_shard_paths(work_dir, n_parts)
    is_txt = _is_txt_path(path)
    part_counts = [0] * n_parts

    if not path.endswith(".gz"):
        size = os.path.getsize(path)
        if size == 0:
            for p in paths:
                open(p, "wb").close()
            print(f"0 output rows in {n_parts} parts (contiguous): {part_counts}", file=sys.stderr)
            return paths, 0, part_counts

        n_out = 0
        row_idx = 0
        bytes_read = 0
        part = 0
        with contextlib.ExitStack() as stack:
            files = [stack.enter_context(open(p, "w", encoding="utf-8")) for p in paths]
            src = stack.enter_context(open(path, "rb"))
            for raw_bytes in src:
                bytes_read += len(raw_bytes)
                line = raw_bytes.decode("utf-8")
                if is_txt:
                    raw_text = line.rstrip("\r\n")
                    out_line = _dumps_line({id_field: str(row_idx), text_field: raw_text})
                    m_out = 1
                    row_idx += 1
                else:
                    if not line.strip():
                        while part + 1 < n_parts and bytes_read >= size * (part + 1) // n_parts:
                            part += 1
                        continue
                    row = _loads(line)
                    m_out, out_line, _ = _prepare_jsonl_row(row, line, row_idx, text_field, id_field)
                    row_idx += 1

                if m_out > 0:
                    files[part].write(out_line)
                    part_counts[part] += m_out
                    n_out += m_out
                while part + 1 < n_parts and bytes_read >= size * (part + 1) // n_parts:
                    part += 1
        print(f"{n_out} output rows in {n_parts} parts (contiguous): {part_counts}", file=sys.stderr)
        return paths, n_out, part_counts

    total_out = count_expected_output_rows(path)
    if total_out == 0:
        for p in paths:
            open(p, "wb").close()
        print(f"0 output rows in {n_parts} parts (contiguous): {part_counts}", file=sys.stderr)
        return paths, 0, part_counts

    out_seen = 0
    row_idx = 0
    part = 0
    with contextlib.ExitStack() as stack:
        files = [stack.enter_context(open(p, "w", encoding="utf-8")) for p in paths]
        for line in lines(path):
            if is_txt:
                raw_text = line.rstrip("\r\n")
                out_line = _dumps_line({id_field: str(row_idx), text_field: raw_text})
                m_out = 1
                row_idx += 1
            else:
                if not line.strip():
                    continue
                row = _loads(line)
                m_out, out_line, _ = _prepare_jsonl_row(row, line, row_idx, text_field, id_field)
                row_idx += 1
            if m_out == 0:
                continue
            while part + 1 < n_parts and out_seen >= total_out * (part + 1) // n_parts:
                part += 1
            files[part].write(out_line)
            part_counts[part] += m_out
            out_seen += m_out
    print(f"{out_seen} output rows in {n_parts} parts (contiguous): {part_counts}", file=sys.stderr)
    return paths, out_seen, part_counts


def join_hash(outs: list[str], order_path: str, tmp_out: str, n_parts: int, n_out: int) -> None:
    """Reassemble hash-partitioned shard outputs in exact original output order."""
    width = _order_width(n_parts)
    chunk_bytes = 65536 * width
    fmt = "<H" if width == 2 else "<I"
    written = 0
    with contextlib.ExitStack() as stack:
        readers = [stack.enter_context(open(p, "rb")) for p in outs]
        order_fp = stack.enter_context(open(order_path, "rb"))
        w = stack.enter_context(open(tmp_out, "wb"))
        while chunk := order_fp.read(chunk_bytes):
            parts_iter = chunk if width == 1 else (p for (p,) in struct.iter_unpack(fmt, chunk))
            for part in parts_iter:
                line = readers[part].readline()
                if not line:
                    raise SystemExit(f"shard {part} ended early while joining {tmp_out}")
                if not line.endswith(b"\n"):
                    line += b"\n"
                w.write(line)
                written += 1
        for i, r in enumerate(readers):
            if r.readline():
                raise SystemExit(f"shard {i} has extra rows while joining {tmp_out}")
    if written != n_out:
        raise SystemExit(f"order.bin had {written} entries, expected {n_out}")


def join_contiguous(outs: list[str], tmp_out: str, part_counts: list[int]) -> None:
    """Concatenate contiguous shard outputs while verifying per-shard output row counts."""
    with open(tmp_out, "wb") as w:
        for i, (out, expected) in enumerate(zip(outs, part_counts)):
            part_written = 0
            saw_any = False
            last = 0
            with open(out, "rb") as r:
                while chunk := r.read(1 << 20):
                    w.write(chunk)
                    part_written += chunk.count(b"\n")
                    saw_any = True
                    last = chunk[-1]
            if saw_any and last != ord("\n"):
                w.write(b"\n")
                part_written += 1
            if part_written != expected:
                raise SystemExit(f"shard {i} wrote {part_written} rows, expected {expected}")


def _can_reuse_work(
    existing_plan: dict | None,
    work_plan_path: str,
    inputs: list[str],
    order_path: str,
    n_parts: int,
    partition: str,
    text_field: str,
    id_field: str,
) -> bool:
    if existing_plan is None or "part_rows" not in existing_plan:
        return False
    if (
        len(existing_plan["part_rows"]) != n_parts
        or sum(existing_plan["part_rows"]) != existing_plan.get("rows")
        or not os.path.exists(work_plan_path)
    ):
        return False
    try:
        with open(work_plan_path, encoding="utf-8") as fp:
            work_plan = json.load(fp)
    except (OSError, ValueError):
        return False
    expected_work = dict(existing_plan, text_field=text_field, id_field=id_field)
    if work_plan != expected_work or not all(os.path.exists(p) for p in inputs):
        return False
    if partition == "hash":
        expected_bytes = existing_plan["rows"] * _order_width(n_parts)
        if not os.path.exists(order_path) or os.path.getsize(order_path) != expected_bytes:
            return False
    return True


def build_worker_cmd(base_cmd: list[str], inp: str, out: str) -> list[str]:
    """Bind per-shard input and output paths to `base_cmd`."""
    if any("{input}" in tok or "{out}" in tok for tok in base_cmd):
        return [tok.replace("{input}", inp).replace("{out}", out) for tok in base_cmd]
    cmd = [*base_cmd, "--input", inp, "--out", out]
    if "--resume" not in base_cmd:
        cmd.append("--resume")
    return cmd


def relay(proc, tag: str) -> None:
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stderr.write(f"[{tag}] {line}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", required=True, help="Input .txt, .jsonl, or .jsonl.gz file")
    ap.add_argument("--out", required=True, help="Output .jsonl path (must not end in .gz)")
    ap.add_argument("--gpus", type=int, required=True, help="Number of GPUs to shard across")
    ap.add_argument("--procs-per-gpu", type=int, default=1, help="Worker processes to run on each GPU")
    ap.add_argument(
        "--partition",
        choices=("hash", "contiguous"),
        default="hash",
        help="How to partition input rows across workers",
    )
    ap.add_argument("--text-field", default=None, help="JSONL text field name (default: inferred from worker args or 'text')")
    ap.add_argument("--id-field", default=None, help="JSONL id field name (default: inferred from worker args or 'id')")
    ap.add_argument(
        "--work-dir",
        "--work",
        dest="work_dir",
        default=None,
        help="Directory for sharded input parts (default: <out>.parts)",
    )
    ap.add_argument("--python", default=sys.executable, help="Python executable used when worker command omits one")
    ap.add_argument("worker_cmd", nargs=argparse.REMAINDER, help="-- CMD [ARGS...] worker command")
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    cmd_args = a.worker_cmd[1:] if a.worker_cmd[:1] == ["--"] else a.worker_cmd
    if not cmd_args:
        raise SystemExit("missing worker command after --")
    if cmd_args[0] in _MATCH_MODES:
        base_cmd = [a.python, "-m", "funder_set_point.match", *cmd_args]
    else:
        base_cmd = list(cmd_args)

    fields = argparse.ArgumentParser(add_help=False)
    fields.add_argument("--text-field", default="text")
    fields.add_argument("--id-field", default="id")
    parsed_fields, _ = fields.parse_known_args(base_cmd)
    text_field = a.text_field if a.text_field is not None else parsed_fields.text_field
    id_field = a.id_field if a.id_field is not None else parsed_fields.id_field

    if a.out.endswith(".gz"):
        raise SystemExit("--out must not be gzip (sharded workers use --resume)")
    devices = visible_devices(a.gpus, a.procs_per_gpu)
    total_parts = a.gpus * a.procs_per_gpu

    parts_dir = a.out + ".parts"
    work_dir = a.work_dir if a.work_dir is not None else parts_dir
    out_dir = os.path.dirname(os.path.abspath(a.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if os.path.exists(a.out):
        expected = count_expected_output_rows(a.input)
        done, partial = _count_complete_lines(a.out)
        if not partial and done == expected:
            print(f"{a.out} is complete: nothing to do", file=sys.stderr)
            shutil.rmtree(parts_dir, ignore_errors=True)
            return
        raise SystemExit(
            f"{a.out} has {done} of {expected} complete rows (from a single-process run?): "
            f"continue with one process or remove it"
        )

    os.makedirs(parts_dir, exist_ok=True)
    plan_path = os.path.join(parts_dir, "plan.json")
    order_path = os.path.join(parts_dir, "order.bin")
    work_plan_path = os.path.join(work_dir, "work_plan.json")
    abs_input = os.path.abspath(a.input)

    existing_plan = None
    if os.path.exists(plan_path):
        with open(plan_path, encoding="utf-8") as fp:
            existing_plan = json.load(fp)
        if (
            existing_plan.get("input") != abs_input
            or (existing_plan.get("gpus") is not None and existing_plan.get("gpus") != a.gpus)
            or existing_plan.get("procs_per_gpu", 1) != a.procs_per_gpu
            or existing_plan.get("parts") != total_parts
            or existing_plan.get("partition") != a.partition
            or existing_plan.get("text_field", "text") != text_field
            or existing_plan.get("id_field", "id") != id_field
        ):
            raise SystemExit(
                f"{parts_dir} was made for another input, partition mode, or shard shape: "
                f"remove it, or use the same --gpus, --procs-per-gpu and --partition"
            )
    else:
        # Remove leftover shard artifacts from a run interrupted before plan.json was written.
        _clear_dir(parts_dir)

    inputs = _input_shard_paths(work_dir, total_parts)
    if _can_reuse_work(
        existing_plan, work_plan_path, inputs, order_path, total_parts, a.partition, text_field, id_field
    ):
        n_out = existing_plan["rows"]
        part_counts = existing_plan["part_rows"]
    else:
        os.makedirs(work_dir, exist_ok=True)
        if a.partition == "hash":
            inputs, n_out, part_counts = cut_hash(
                a.input, total_parts, work_dir, order_path, text_field=text_field, id_field=id_field
            )
        else:
            inputs, n_out, part_counts = cut_contiguous(
                a.input, total_parts, work_dir, text_field=text_field, id_field=id_field
            )
        if existing_plan is not None:
            if existing_plan.get("rows") != n_out or existing_plan.get("part_rows") != part_counts:
                raise SystemExit(f"{parts_dir} plan does not match {a.input}: remove {parts_dir} to restart")
        if n_out == 0:
            tmp_out = a.out + ".tmp"
            open(tmp_out, "wb").close()
            os.replace(tmp_out, a.out)
            shutil.rmtree(parts_dir, ignore_errors=True)
            print(f"{a.out}: 0 rows", file=sys.stderr)
            return
        want = {
            "input": abs_input,
            "rows": n_out,
            "gpus": a.gpus,
            "procs_per_gpu": a.procs_per_gpu,
            "parts": total_parts,
            "partition": a.partition,
            "part_rows": part_counts,
            "text_field": text_field,
            "id_field": id_field,
        }
        _write_json_atomic(work_plan_path, want)
        if existing_plan is None:
            _write_json_atomic(plan_path, want)

    outs = [os.path.join(parts_dir, f"part-{i:02d}.jsonl") for i in range(total_parts)]
    launched, threads = [], []
    for i, (inp, out, count) in enumerate(zip(inputs, outs, part_counts)):
        if count == 0:
            open(out, "wb").close()
            continue
        cmd = build_worker_cmd(base_cmd, inp, out)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[i])
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tag = f"gpu {i // a.procs_per_gpu}.{i % a.procs_per_gpu}" if a.procs_per_gpu > 1 else f"gpu {i}"
        t = threading.Thread(target=relay, args=(proc, tag), daemon=True)
        t.start()
        launched.append((i, proc))
        threads.append(t)

    codes = [p.wait() for _, p in launched]
    for t in threads:
        t.join()
    if any(codes):
        failed = [i for (i, _), c in zip(launched, codes) if c]
        raise SystemExit(f"match failed on shards {failed} (exit codes {codes})")

    tmp_out = a.out + ".tmp"
    if a.partition == "hash":
        join_hash(outs, order_path, tmp_out, total_parts, n_out)
    else:
        join_contiguous(outs, tmp_out, part_counts)
    os.replace(tmp_out, a.out)
    shutil.rmtree(parts_dir)
    print(f"{a.out}: {n_out} rows", file=sys.stderr)


if __name__ == "__main__":
    main()
