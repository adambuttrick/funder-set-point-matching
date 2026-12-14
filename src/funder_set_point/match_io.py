"""Input normalization, streaming I/O, bounded LRU dedup caching, and async JSONL writing for `match.py`."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import contextlib
import gzip
import io
import itertools
import json
import os
import random
import re
import sys
import time
from typing import NamedTuple

from funder_set_point.data_loader import _is_blocked_fundref_aid, serialize_mode_query
from funder_set_point.hub_set_model import format_query
from funder_set_point.serialize import UPSTREAM_ID_ASSERTION_SOURCES, best_available_mode

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

_TARGET_SECTION_RE = re.compile(r"\[TARGET\]\s*(.*?)(?=\s+\[(?:SIBLINGS|WORK|STATEMENT)\]|$)", re.S)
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


def _dumps_line(row: dict) -> str:
    if _orjson is not None:
        return _orjson.dumps(row).decode("utf-8") + "\n"
    return json.dumps(row, ensure_ascii=False) + "\n"


def _open_text(path: str, mode: str = "r"):
    if not path.endswith(".gz"):
        return open(path, mode, encoding="utf-8")
    if mode == "r":
        return gzip.open(path, "rt", encoding="utf-8")
    return io.TextIOWrapper(gzip.GzipFile(path, mode + "b", mtime=0), encoding="utf-8")


def _complete_rows(path: str) -> int:
    """Truncate an incomplete trailing line without newline and return complete line count."""
    if not os.path.exists(path):
        return 0
    n = size = 0
    with open(path, "rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            n += 1
            size += len(line)
    os.truncate(path, size)
    return n


def _extract_target_name(query_text: str) -> str:
    m = _TARGET_SECTION_RE.search(query_text or "")
    seg = m.group(1) if m else (query_text or "")
    m_name = re.search(r"(?:^|\s)name:\s*(.*?)(?=\s*;\s*(?:id|scheme|award|title):|$)", seg, re.S)
    if m_name:
        return " ".join(m_name.group(1).split())
    seg = re.sub(r"\b(?:name|id|scheme|award|title):\s*", " ", seg)
    return " ".join(seg.split())


def _as_str_list(val) -> list[str]:
    if not val:
        return []
    if isinstance(val, str):
        s = " ".join(val.split())
        return [s] if s else []
    out = []
    for item in val:
        if item is None:
            continue
        s = " ".join(str(item).split())
        if s and s not in out:
            out.append(s)
    return out


def _siblings_to_assertions(siblings) -> list[dict]:
    if not siblings:
        return []
    items = [siblings] if isinstance(siblings, (str, dict)) else siblings
    out = []
    for idx, item in enumerate(items, 1):
        if isinstance(item, dict):
            raw_ids = item.get("asserted_funder_ids")
            if raw_ids is None:
                raw_ids = item.get("ids") if item.get("ids") is not None else item.get("id")
            if isinstance(raw_ids, (str, dict)):
                raw_ids = [raw_ids]
            norm_ids = []
            for entry in raw_ids or ():
                if isinstance(entry, dict):
                    norm_ids.append(entry)
                else:
                    s = str(entry).strip()
                    if ":" in s:
                        kind, val = s.split(":", 1)
                        norm_ids.append({"type": kind.strip(), "id": val.strip(), "asserted_by": "publisher"})
                    elif s:
                        norm_ids.append({"type": "id", "id": s, "asserted_by": "publisher"})
            out.append({
                "assertion_idx": idx,
                "funder_name": item.get("funder_name") or item.get("name") or "",
                "asserted_funder_ids": norm_ids,
                "funding_scheme": _as_str_list(item.get("funding_scheme") or item.get("scheme")),
                "award_ids": _as_str_list(item.get("award_ids") or item.get("award")),
                "award_title": _as_str_list(item.get("award_title") or item.get("title")),
            })
        else:
            s = " ".join(str(item).split())
            if s:
                out.append({
                    "assertion_idx": idx,
                    "funder_name": s,
                    "asserted_funder_ids": [],
                    "funding_scheme": [],
                    "award_ids": [],
                    "award_title": [],
                })
    return out


def _structured_row_to_record(row: dict, item_id: str) -> dict:
    name = row.get("name") if row.get("name") is not None else (row.get("funder_name") or "")
    scheme = row.get("scheme") if row.get("scheme") is not None else row.get("funding_scheme")
    focal_assertion = {
        "assertion_idx": 0,
        "funder_name": name,
        "asserted_funder_ids": list(row.get("asserted_funder_ids") or ()),
        "funding_scheme": _as_str_list(scheme),
        "award_ids": _as_str_list(row.get("award_ids")),
        "award_title": _as_str_list(row.get("award_title")),
    }
    siblings = _siblings_to_assertions(row.get("siblings"))
    wc = {}
    if row.get("work_countries"):
        wc["affiliation_countries"] = _as_str_list(row.get("work_countries"))
    if row.get("work_affiliation_rors"):
        wc["affiliation_rors"] = _as_str_list(row.get("work_affiliation_rors"))
    if row.get("work_affiliations"):
        wc["affiliation_strings"] = _as_str_list(row.get("work_affiliations"))
    if row.get("work_language"):
        wc["language"] = row.get("work_language")
    if row.get("work_type"):
        wc["resource_type"] = row.get("work_type")
    if row.get("work_venue"):
        wc["venue"] = row.get("work_venue")
    if row.get("work_title"):
        wc["title"] = row.get("work_title")
    return {
        "record_id": item_id,
        "assertions": [focal_assertion] + siblings,
        "work_context": wc or None,
        "funding_statement": row.get("funding_statement"),
    }


class NormItem(NamedTuple):
    """Normalized 5-tuple `(item_id, query_text, record, focal_idx, mode)`."""

    item_id: str
    query_text: str
    record: dict
    focal_idx: int
    mode: str

    @property
    def is_canonical(self) -> bool:
        return False


class _CanonicalNormItem(NormItem):
    """`NormItem` whose `query_text` already matches `serialize_query`."""

    __slots__ = ()

    @property
    def is_canonical(self) -> bool:
        return True


def _make_norm_item(
    item_id: str,
    query_text: str,
    record: dict,
    focal_idx: int,
    mode: str,
    *,
    canonical: bool = False,
) -> NormItem:
    cls = _CanonicalNormItem if canonical else NormItem
    return cls(item_id, query_text, record, focal_idx, mode)


def _normalize_item(
    item,
    idx: int,
    blocked_fundrefs: frozenset[str],
    text_field: str = "text",
    id_field: str = "id",
) -> list[NormItem]:
    """Normalize a string, flat/structured query dict, or work dict into `NormItem` entries."""
    if isinstance(item, str):
        raw_text = item.rstrip("\r\n")
        is_preformatted = raw_text.startswith("[TARGET]")
        q_text = raw_text if is_preformatted else format_query(raw_text)
        f_name = _extract_target_name(raw_text) if is_preformatted else raw_text
        rec = {
            "record_id": str(idx),
            "assertions": [{"assertion_idx": 0, "funder_name": f_name}],
        }
        return [_make_norm_item(str(idx), q_text, rec, 0, "funder_string", canonical=(not is_preformatted and bool(q_text)))]

    if not isinstance(item, dict):
        raise TypeError(f"Unsupported input item type: {type(item).__name__}")

    if isinstance(item.get("assertions"), list):
        rec_id = str(item.get("record_id") or item.get(id_field) or idx)
        out: list[NormItem] = []
        for a_idx, assn in enumerate(item["assertions"]):
            mode = best_available_mode(item, focal_idx=a_idx)
            q_text = serialize_mode_query(item, a_idx, mode, blocked_fundrefs=blocked_fundrefs)
            q_canon = bool(q_text)
            if not q_text:
                fn = " ".join(str((assn or {}).get("funder_name") or "").split())
                q_text = format_query(fn) if fn else ""
            out.append(_make_norm_item(f"{rec_id}:{a_idx}", q_text, item, a_idx, mode, canonical=q_canon))
        return out

    item_id = str(item.get(id_field) if item.get(id_field) is not None else (item.get("record_id") or idx))
    raw_text = item.get(text_field)
    if raw_text is not None and not any(k in item for k in _STRUCTURED_QUERY_FIELDS):
        s_text = str(raw_text)
        is_preformatted = s_text.startswith("[TARGET]")
        q_text = s_text if is_preformatted else format_query(s_text)
        f_name = _extract_target_name(s_text) if is_preformatted else s_text
        rec = {
            "record_id": item_id,
            "assertions": [{"assertion_idx": 0, "funder_name": f_name}],
        }
        return [_make_norm_item(item_id, q_text, rec, 0, "funder_string", canonical=(not is_preformatted and bool(q_text)))]

    if any(k in item for k in _STRUCTURED_QUERY_FIELDS):
        name = item.get("name") if item.get("name") is not None else (item.get("funder_name") or "")
        scheme = item.get("scheme") if item.get("scheme") is not None else item.get("funding_scheme")
        q_text = format_query(
            name=name,
            scheme=scheme,
            award_ids=item.get("award_ids"),
            award_title=item.get("award_title"),
            siblings=item.get("siblings"),
            work_countries=item.get("work_countries"),
            work_affiliations=item.get("work_affiliations"),
            work_title=item.get("work_title"),
            funding_statement=item.get("funding_statement"),
            work_affiliation_rors=item.get("work_affiliation_rors"),
            work_language=item.get("work_language"),
            work_type=item.get("work_type"),
            work_venue=item.get("work_venue"),
        )
        rec = _structured_row_to_record(item, item_id)
        mode = best_available_mode(rec, focal_idx=0)
        return [_make_norm_item(item_id, q_text, rec, 0, mode, canonical=False)]

    raise ValueError(f"Unrecognized query row keys at index {idx}: {sorted(item.keys())}")


def _cache_key(
    it: tuple[str, str, dict, int, str],
    blocked_fundrefs: frozenset[str] = frozenset(),
) -> tuple:
    _, q_text, rec, fidx, mode = it[:5]
    if mode in ("work_metadata", "statement_and_assertions"):
        wc = rec.get("work_context") or {}
        arors = tuple(wc.get("affiliation_rors") or ())
        # format_work_context truncates q_text at 8 countries and 3 affiliations, while candidates.py reads all.
        extra_ccs = tuple(wc.get("affiliation_countries") or ())[8:]
        extra_affils = tuple(str(s) for s in tuple(wc.get("affiliation_strings") or ())[3:])
    else:
        arors = ()
        extra_ccs = ()
        extra_affils = ()
    if mode in ("assertion_set", "work_metadata", "statement_and_assertions"):
        sib_ids = tuple(
            (str(aid.get("type") or "").strip().lower(), str(aid.get("id")).strip())
            for j, a in enumerate(rec.get("assertions") or ())
            if j != fidx
            for aid in ((a or {}).get("asserted_funder_ids") or ())
            if isinstance(aid, dict)
            and aid.get("id")
            and str(aid.get("asserted_by") or "").strip().lower() in UPSTREAM_ID_ASSERTION_SOURCES
            and not _is_blocked_fundref_aid(aid, blocked_fundrefs)
        )
    else:
        sib_ids = ()
    return (q_text, mode, arors, extra_ccs, extra_affils, sib_ids)


def order_candidates(cands: list[str], query_text: str, seed: int) -> list[str]:
    """Return `cands` in a deterministic random order depending only on `seed` and `query_text`."""
    c = list(cands)
    random.Random(f"{seed}:{query_text}").shuffle(c)
    return c


def unique(keys):
    """Return distinct keys in order and the index of each key among them."""
    u = {}
    at = [u.setdefault(x, len(u)) for x in keys]
    return list(u), at


class _SkipKeysView:
    """Read-only membership view over a frozen LRU dict, its keys due for eviction, and in-flight keys."""

    __slots__ = ("_lru", "_evicted", "_in_flight")

    def __init__(self, lru, evicted, in_flight):
        self._lru = lru
        self._evicted = evicted
        self._in_flight = in_flight

    def __contains__(self, key) -> bool:
        if self._in_flight and key in self._in_flight:
            return True
        if self._lru is not None and key in self._lru:
            return not self._evicted or key not in self._evicted
        return False


class BoundedDedupCache:
    """Bounded LRU cache shared across `answer`, `candidates`, and lock-free async `run` prefetch."""

    def __init__(self, capacity: int):
        self.capacity = max(0, int(capacity))
        self._lru: OrderedDict = OrderedDict()

    @property
    def enabled(self) -> bool:
        return self.capacity > 0

    def __len__(self) -> int:
        return len(self._lru)

    def get_touch(self, key):
        self._lru.move_to_end(key)
        return self._lru[key]

    def put_many(self, entries) -> None:
        if self.capacity <= 0:
            return
        lru = self._lru
        for k, v in entries:
            lru[k] = v
            lru.move_to_end(k)
        while len(lru) > self.capacity:
            lru.popitem(last=False)

    def skip_view(self, in_flight_keys: list | tuple) -> _SkipKeysView | None:
        """Return a lock-free read-only membership view of keys that will survive after `in_flight_keys` commit."""
        if self.capacity <= 0:
            return None
        limit = self.capacity
        m = len(in_flight_keys)
        if m >= limit:
            return _SkipKeysView(None, None, frozenset(in_flight_keys[-limit:]))
        n_evict = max(0, len(self._lru) + m - limit)
        evicted = frozenset(itertools.islice(self._lru, n_evict)) if n_evict > 0 else None
        return _SkipKeysView(self._lru, evicted, frozenset(in_flight_keys) if in_flight_keys else None)

    def resolve(self, keys, compute_fn, *, short_circuit=None):
        """Deduplicate `keys`, serve hits from the LRU, compute misses via `compute_fn`, and update LRU."""
        uniq, at = unique(keys)
        if self.capacity <= 0:
            if short_circuit is None:
                computed = compute_fn(uniq) if uniq else []
                return [computed[i] for i in at]
            resolved = {}
            missing = []
            for k in uniq:
                sc = short_circuit(k)
                if sc is not None:
                    resolved[k] = sc
                else:
                    missing.append(k)
            if missing:
                for k, v in zip(missing, compute_fn(missing), strict=True):
                    resolved[k] = v
            return [resolved[uniq[i]] for i in at]

        resolved = {}
        missing = []
        lru = self._lru
        for k in uniq:
            if short_circuit is not None:
                sc = short_circuit(k)
                if sc is not None:
                    resolved[k] = sc
                    continue
            if k in lru:
                lru.move_to_end(k)
                resolved[k] = lru[k]
            else:
                missing.append(k)
        if missing:
            pairs = list(zip(missing, compute_fn(missing), strict=True))
            for k, v in pairs:
                resolved[k] = v
            self.put_many(pairs)
        return [resolved[uniq[i]] for i in at]


QueryLRU = BoundedDedupCache


def _iter_jsonl_rows(path: str):
    with _open_text(path) as f:
        for line in f:
            s = line.strip()
            if s:
                yield json.loads(s)


def _iter_input_items(path: str, text_field: str, id_field: str, blocked_fundrefs: frozenset[str], skip: int = 0):
    if path.endswith((".txt", ".txt.gz")):
        with _open_text(path) as f:
            for n, line in enumerate(f):
                if n < skip:
                    continue
                yield from _normalize_item(line.rstrip("\r\n"), n, blocked_fundrefs)
        return

    skipped = 0
    with _open_text(path) as f:
        n = 0
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            for item in _normalize_item(row, n, blocked_fundrefs, text_field=text_field, id_field=id_field):
                if skipped < skip:
                    skipped += 1
                else:
                    yield item
            n += 1


def _chunks(rows, size: int, done: int = 0):
    it = iter(rows)
    n = size - done % size
    while part := list(itertools.islice(it, n)):
        yield part
        n = size


def answer_row(key: str, pairs: list[tuple[str, float]]) -> dict:
    return {
        "id": key,
        "ror_ids": [x for x, _ in pairs],
        "p": [round(float(v), 4) for _, v in pairs],
    }


def _load_raw_records(records_dir: str) -> list[dict]:
    rec_path = os.path.join(records_dir, "records.jsonl.gz")
    rows: list[dict] = []
    with gzip.open(rec_path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _write_chunk_sync(f, out_rows: list[dict]) -> float:
    f.write("".join(_dumps_line(r) for r in out_rows))
    f.flush()
    with contextlib.suppress(OSError):
        os.fsync(f.fileno())
    return time.perf_counter()


class _AsyncChunkWriter:
    """Overlap JSONL serialization, flush, and fsync on a dedicated single-worker thread."""

    def __init__(self, f, done: int):
        self._f = f
        self.done = done
        self._exec = ThreadPoolExecutor(max_workers=1)
        self._pending: tuple | None = None

    def _await_pending(self) -> None:
        if self._pending is None:
            return
        fut, n_rows, t0 = self._pending
        self._pending = None
        t_done = fut.result()
        self.done += n_rows
        dt = max(t_done - t0, 1e-6)
        print(
            f"{self.done} rows done: {n_rows} in {dt:.3f} s, {n_rows / dt:.0f} each second",
            file=sys.stderr,
            flush=True,
        )

    def submit(self, out_rows: list[dict], n_rows: int, t0: float) -> None:
        self._await_pending()
        self._pending = (self._exec.submit(_write_chunk_sync, self._f, out_rows), n_rows, t0)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_exc) -> None:
        if exc_type is None:
            try:
                self._await_pending()
            finally:
                self._exec.shutdown(wait=True)
        else:
            self._exec.shutdown(wait=True, cancel_futures=True)


def _build_card_texts(records: list[dict], blocked_fundrefs: frozenset[str]) -> dict[str, str]:
    from funder_set_point.data_loader import format_compact_ror_card

    return {
        r["ror_id"]: format_compact_ror_card(r, blocked_fundrefs=blocked_fundrefs)
        for r in records
    }


def _load_records_for_answer(records_dir: str, blocked_fundrefs: frozenset[str]) -> dict[str, str]:
    return _build_card_texts(_load_raw_records(records_dir), blocked_fundrefs)
