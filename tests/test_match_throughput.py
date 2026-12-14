"""Unit tests for match.py throughput orchestration, caching, two-phase lexical, resume, and async I/O."""
from __future__ import annotations

import contextlib
import gzip
import io
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from funder_set_point import dense_retriever, match, match_io


def _write_mini_ror_dir(tmp: str, ror_rows: list[dict], withdrawn: dict | None = None, blocked: list[str] | None = None):
    rec_dir = os.path.join(tmp, "ror_records")
    lookups_dir = os.path.join(tmp, "lookups")
    os.makedirs(rec_dir, exist_ok=True)
    os.makedirs(lookups_dir, exist_ok=True)
    with gzip.open(os.path.join(rec_dir, "records.jsonl.gz"), "wt", encoding="utf-8") as gz:
        for row in ror_rows:
            gz.write(json.dumps(row) + "\n")
    with open(os.path.join(rec_dir, "withdrawn.json"), "w", encoding="utf-8") as f:
        json.dump(withdrawn or {}, f)
    for fn in ("fundref_to_ror.json", "isni_to_ror.json", "grid_to_ror.json"):
        with open(os.path.join(rec_dir, fn), "w", encoding="utf-8") as f:
            json.dump({}, f)
    if blocked:
        with open(os.path.join(lookups_dir, "china_provincial_nsf_ror_review.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "nsfc_01h0zpd94_fundref_cleanup_list": [
                        {"fundref_id": fid, "remove_from_01h0zpd94": True} for fid in blocked
                    ]
                },
                f,
            )
    return rec_dir, lookups_dir


def _sample_ror_rows() -> list[dict]:
    return [
        {
            "ror_id": "https://ror.org/021nxhr62",
            "status": "active",
            "name": "National Science Foundation",
            "acronyms": ["NSF"],
            "labels": [],
            "aliases": [f"NSF Alias {i}" for i in range(12)],
            "places": [{"city": "Alexandria", "country": "United States", "cc": "US"}],
            "types": ["funder"],
            "fundref_ids": ["100000001"],
            "relations": {},
        },
        {
            "ror_id": "https://ror.org/029chgv08",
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
            "ror_id": "https://ror.org/01h0zpd94",
            "status": "active",
            "name": "National Natural Science Foundation of China",
            "acronyms": ["NSFC"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Beijing", "country": "China", "cc": "CN"}],
            "types": ["funder"],
            "fundref_ids": ["501100001809"],
            "relations": {},
        },
        {
            "ror_id": "https://ror.org/001aqnf71",
            "status": "active",
            "name": "UK Research and Innovation",
            "acronyms": ["UKRI"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Swindon", "country": "United Kingdom", "cc": "GB"}],
            "types": ["funder"],
            "fundref_ids": ["100014013"],
            "relations": {},
        },
        {
            "ror_id": "https://ror.org/01cwqze88",
            "status": "active",
            "name": "National Institutes of Health",
            "acronyms": ["NIH"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Bethesda", "country": "United States", "cc": "US"}],
            "types": ["funder"],
            "fundref_ids": ["100000002"],
            "relations": {},
        },
    ]


class TestMatchThroughput(unittest.TestCase):
    def test_cache_key_context_isolation_and_tail_fields(self) -> None:
        blocked = frozenset({"501100004826"})
        base_ccs = ["US", "GB", "FR", "DE", "JP", "CN", "ES", "NO"]
        base_affils = ["Org One", "Org Two", "Org Three"]
        base_arors = [f"https://ror.org/00000000{i}" for i in range(5)]

        def _make_work(ccs, affils, arors, sib_aids, mode_override=None):
            rec = {
                "record_id": "w",
                "assertions": [
                    {"assertion_idx": 0, "funder_name": "National Science Foundation"},
                    {"assertion_idx": 1, "funder_name": "Wellcome Trust", "asserted_funder_ids": sib_aids},
                ],
                "work_context": {
                    "affiliation_countries": ccs,
                    "affiliation_strings": affils,
                    "affiliation_rors": arors,
                },
            }
            if mode_override is None:
                items = match._normalize_item(rec, 0, blocked)
                return items[0]
            return ("w:0", "[TARGET] name: National Science Foundation", rec, 0, mode_override)

        # Mode 4: identical q_text (first 8 countries, first 3 affils, first 5 arors) but differing tail fields.
        it_cc_a = _make_work(base_ccs + ["CA"], base_affils, base_arors, [])
        it_cc_b = _make_work(base_ccs + ["BR"], base_affils, base_arors, [])
        self.assertEqual(it_cc_a[1], it_cc_b[1])
        self.assertNotEqual(match._cache_key(it_cc_a, blocked), match._cache_key(it_cc_b, blocked))

        it_aff_a = _make_work(base_ccs, base_affils + ["Tail Univ A"], base_arors, [])
        it_aff_b = _make_work(base_ccs, base_affils + ["Tail Univ B"], base_arors, [])
        self.assertEqual(it_aff_a[1], it_aff_b[1])
        self.assertNotEqual(match._cache_key(it_aff_a, blocked), match._cache_key(it_aff_b, blocked))

        it_aror_a = _make_work(base_ccs, base_affils, base_arors + ["https://ror.org/021nxhr62"], [])
        it_aror_b = _make_work(base_ccs, base_affils, base_arors + ["https://ror.org/029chgv08"], [])
        self.assertEqual(it_aror_a[1], it_aror_b[1])
        self.assertNotEqual(match._cache_key(it_aror_a, blocked), match._cache_key(it_aror_b, blocked))

        # Modes 1-3 ignore work_context fields so raw work dicts never cause false misses.
        for low_mode in ("funder_string", "funder_and_award", "assertion_set"):
            a = _make_work(base_ccs + ["CA"], base_affils + ["Tail A"], base_arors + ["https://ror.org/021nxhr62"], [], low_mode)
            b = _make_work(base_ccs + ["BR"], base_affils + ["Tail B"], base_arors + ["https://ror.org/029chgv08"], [], low_mode)
            ka = match._cache_key(a, blocked)
            kb = match._cache_key(b, blocked)
            self.assertEqual(ka[2:5], ((), (), ()))
            self.assertEqual(ka, kb)

        # Modes 1-2 ignore sibling IDs completely.
        pub_aid = [{"type": "fundref", "id": "100010269", "asserted_by": "publisher"}]
        for m12 in ("funder_string", "funder_and_award"):
            a = _make_work([], [], [], pub_aid, m12)
            b = _make_work([], [], [], [], m12)
            self.assertEqual(match._cache_key(a, blocked)[5], ())
            self.assertEqual(match._cache_key(a, blocked), match._cache_key(b, blocked))

        # Modes 3-5 strip openalex and blocked FundRef sibling IDs, while keeping upstream non-blocked (type, id) pairs.
        openalex_and_blocked = [
            {"type": "fundref", "id": "100010269", "asserted_by": "openalex"},
            {"type": "fundref", "id": "501100004826", "asserted_by": "publisher"},
        ]
        m3_ignored = _make_work([], [], [], openalex_and_blocked, "assertion_set")
        m3_empty = _make_work([], [], [], [], "assertion_set")
        self.assertEqual(match._cache_key(m3_ignored, blocked), match._cache_key(m3_empty, blocked))

        m3_pub = _make_work([], [], [], pub_aid, "assertion_set")
        self.assertNotEqual(match._cache_key(m3_pub, blocked), match._cache_key(m3_empty, blocked))
        self.assertEqual(match._cache_key(m3_pub, blocked)[5], (("fundref", "100010269"),))

    def test_cross_chunk_dedup_cache_run_candidates_answer(self) -> None:
        ror_rows = _sample_ror_rows()
        ror_nsf = "https://ror.org/021nxhr62"
        ror_wt = "https://ror.org/029chgv08"
        ror_nsfc = "https://ror.org/01h0zpd94"
        ror_ukri = "https://ror.org/001aqnf71"

        class _CountingRetriever:
            calls: list[list[str]] = []

            def __init__(self, *_a, **_kw):
                pass

            def search(self, queries, k):
                type(self).calls.append(list(queries))
                out = []
                for q in queries:
                    if "Wellcome" in q:
                        out.append([ror_wt, ror_nsf])
                    elif "China" in q or "NSFC" in q:
                        out.append([ror_nsfc, ror_nsf])
                    elif "UKRI" in q:
                        out.append([ror_ukri, ror_wt])
                    else:
                        out.append([ror_nsf, ror_wt])
                return out

        class _CountingSetMatcher:
            calls: list[list[tuple[str, list[str]]]] = []
            delay: float = 0.0

            @classmethod
            def from_pretrained(cls, *_a, **_kw):
                return cls()

            def predict(self, pairs, batch_size=32, batch_tokens=65536):
                if type(self).delay:
                    time.sleep(type(self).delay)
                type(self).calls.append([(q, list(c)) for q, c in pairs])
                out = []
                for q, cands in pairs:
                    if "Wellcome" in q and ror_wt in cands:
                        out.append([(ror_wt, 0.96123)])
                    elif ("China" in q or "NSFC" in q) and ror_nsfc in cands:
                        out.append([(ror_nsfc, 0.93123)])
                    elif "UKRI" in q and ror_ukri in cands:
                        out.append([(ror_ukri, 0.94123)])
                    elif ror_nsf in cands:
                        out.append([(ror_nsf, 0.91234)])
                    else:
                        out.append([])
                return out

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir, lookups_dir = _write_mini_ror_dir(tmp, ror_rows)

            # Sequence specifically exercises LRU hit refresh, eviction, in-flight adjacent hits, and empty queries:
            # Chunk 0: [A, B] -> lru=[A, B]
            # Chunk 1: [A, C] -> A hit (lru=[B, A]), C miss -> lru=[A, C] (B evicted)
            # Chunk 2: [B, A] -> B miss, A hit (lru=[C, A]) -> lru=[A, B] (C evicted)
            # Chunk 3: [C, A] -> C miss, A hit (lru=[B, A]) -> lru=[A, C]
            # Chunk 4: ["", A] -> "" empty (no Stage 1/2), A hit (100% cache hit chunk!)
            in_txt = os.path.join(tmp, "seq.txt")
            lines = [
                "National Science Foundation",
                "Wellcome Trust",
                "National Science Foundation",
                "NSFC",
                "Wellcome Trust",
                "National Science Foundation",
                "NSFC",
                "National Science Foundation",
                "",
                "National Science Foundation",
            ]
            with open(in_txt, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")

            def _run_cli(dedup_cache: int, chunk_size: int = 2, delay: float = 0.0):
                _CountingRetriever.calls = []
                _CountingSetMatcher.calls = []
                _CountingSetMatcher.delay = delay
                out_p = os.path.join(tmp, f"run_d{dedup_cache}_c{chunk_size}.jsonl")
                if os.path.exists(out_p):
                    os.unlink(out_p)
                with (
                    mock.patch.object(match, "_DenseRetriever", _CountingRetriever),
                    mock.patch.object(match, "SetMatcher", _CountingSetMatcher),
                ):
                    rc = match.main(
                        [
                            "run",
                            "--input",
                            in_txt,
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
                            str(chunk_size),
                            "--dedup-cache",
                            str(dedup_cache),
                        ]
                    )
                self.assertEqual(rc, 0)
                with open(out_p, encoding="utf-8") as f:
                    rows = [json.loads(line) for line in f if line.strip()]
                return rows, [q for batch in _CountingRetriever.calls for q in batch], [q for batch in _CountingSetMatcher.calls for q, _ in batch]

            rows_0, ret_0, set_0 = _run_cli(dedup_cache=0)
            rows_2, ret_2, set_2 = _run_cli(dedup_cache=2, delay=0.02)
            rows_100, ret_100, set_100 = _run_cli(dedup_cache=100, delay=0.02)

            self.assertEqual(rows_2, rows_0)
            self.assertEqual(rows_100, rows_0)
            self.assertEqual(rows_2[8], {"id": "8", "ror_ids": [], "p": []})

            # Empty query "" never reaches Stage 1 or Stage 2 in any configuration.
            self.assertNotIn("", ret_0)
            self.assertNotIn("", set_0)
            self.assertNotIn("", ret_2)
            self.assertNotIn("", set_2)

            # With dedup_cache=0: 9 non-empty queries scored across 5 chunks.
            self.assertEqual(len(ret_0), 9)
            self.assertEqual(len(set_0), 9)
            # With dedup_cache=100: only 3 distinct non-empty queries ever reach Stage 1 or Stage 2.
            self.assertEqual(len(ret_100), 3)
            self.assertEqual(len(set_100), 3)
            # With dedup_cache=2: exact sequential LRU computes [A, B], [C], [B], [C] = 5 total queries.
            self.assertEqual(
                ret_2,
                [
                    "[TARGET] name: National Science Foundation",
                    "[TARGET] name: Wellcome Trust",
                    "[TARGET] name: NSFC",
                    "[TARGET] name: Wellcome Trust",
                    "[TARGET] name: NSFC",
                ],
            )
            self.assertEqual(set_2, ret_2)

            # Stress case: chunk_size=3 > dedup_cache=2 (in-flight chunk overflows cache capacity).
            rows_ovf_0, _, _ = _run_cli(dedup_cache=0, chunk_size=3)
            rows_ovf_2, ret_ovf_2, set_ovf_2 = _run_cli(dedup_cache=2, chunk_size=3, delay=0.01)
            self.assertEqual(rows_ovf_2, rows_ovf_0)
            self.assertEqual(ret_ovf_2, set_ovf_2)

            # Adjacent-chunk in-flight dedup: verify bg_exec skips lexical work on keys in flight from chunk 0.
            in_adj = os.path.join(tmp, "adj.txt")
            with open(in_adj, "w", encoding="utf-8") as f:
                f.write("\n".join(["National Science Foundation", "Wellcome Trust", "National Science Foundation", "Wellcome Trust"]) + "\n")
            out_adj = os.path.join(tmp, "adj_out.jsonl")
            lex_calls: list[int] = []
            orig_solve = match.FunderMatcher._solve_lex_tasks

            def _spy_solve(self_fm, plan, abort_event=None):
                lex_calls.append(len(plan["tasks"]))
                return orig_solve(self_fm, plan, abort_event=abort_event)

            _CountingRetriever.calls = []
            _CountingSetMatcher.calls = []
            _CountingSetMatcher.delay = 0.02
            with (
                mock.patch.object(match, "_DenseRetriever", _CountingRetriever),
                mock.patch.object(match, "SetMatcher", _CountingSetMatcher),
                mock.patch.object(match.FunderMatcher, "_solve_lex_tasks", _spy_solve),
            ):
                match.main(
                    [
                        "run",
                        "--input",
                        in_adj,
                        "--records",
                        rec_dir,
                        "--lookups",
                        lookups_dir,
                        "--retriever",
                        "mock/ret",
                        "--set-model",
                        "mock/set",
                        "--out",
                        out_adj,
                        "--chunk-size",
                        "2",
                        "--dedup-cache",
                        "10",
                    ]
                )
            # Chunk 1 repeated both in-flight keys from chunk 0, so bg_exec scheduled 0 lexical tasks.
            self.assertEqual(lex_calls, [0])
            self.assertEqual(len(_CountingRetriever.calls), 1)
            self.assertEqual(len(_CountingSetMatcher.calls), 1)

            # Mode 4 tail-context separation in run --dedup-cache: two works sharing identical q_text but differing in cc[8:].
            base_ccs = ["US", "GB", "FR", "DE", "JP", "CN", "ES", "NO"]
            in_tail = os.path.join(tmp, "tail_ctx.jsonl")
            with open(in_tail, "w", encoding="utf-8") as f:
                for rid, tail_cc in (("w1", "CA"), ("w2", "AU")):
                    f.write(
                        json.dumps(
                            {
                                "record_id": rid,
                                "assertions": [{"assertion_idx": 0, "funder_name": "NSF"}],
                                "work_context": {"affiliation_countries": base_ccs + [tail_cc]},
                            }
                        )
                        + "\n"
                    )
            out_tail = os.path.join(tmp, "tail_out.jsonl")
            _CountingRetriever.calls = []
            _CountingSetMatcher.calls = []
            _CountingSetMatcher.delay = 0.0
            with (
                mock.patch.object(match, "_DenseRetriever", _CountingRetriever),
                mock.patch.object(match, "SetMatcher", _CountingSetMatcher),
            ):
                match.main(
                    [
                        "run",
                        "--input",
                        in_tail,
                        "--records",
                        rec_dir,
                        "--lookups",
                        lookups_dir,
                        "--retriever",
                        "mock/ret",
                        "--set-model",
                        "mock/set",
                        "--out",
                        out_tail,
                        "--chunk-size",
                        "1",
                        "--dedup-cache",
                        "100",
                    ]
                )
            # Both chunks must miss cache because affiliation_countries[8:] differs despite identical q_text.
            self.assertEqual(len(_CountingRetriever.calls), 2)
            self.assertEqual(len(_CountingSetMatcher.calls), 2)

            # candidates mode with dedup_cache=0, 2, 100
            cand_results = {}
            cand_ret_counts = {}
            for dc in (0, 2, 100):
                _CountingRetriever.calls = []
                out_c = os.path.join(tmp, f"cands_d{dc}.jsonl")
                with mock.patch.object(match, "_DenseRetriever", _CountingRetriever):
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
                            out_c,
                            "--chunk-size",
                            "2",
                            "--dedup-cache",
                            str(dc),
                        ]
                    )
                with open(out_c, encoding="utf-8") as f:
                    cand_results[dc] = [json.loads(line) for line in f if line.strip()]
                cand_ret_counts[dc] = sum(len(b) for b in _CountingRetriever.calls)
            self.assertEqual(cand_results[2], cand_results[0])
            self.assertEqual(cand_results[100], cand_results[0])
            self.assertEqual(cand_ret_counts[0], 9)
            self.assertEqual(cand_ret_counts[2], 5)
            self.assertEqual(cand_ret_counts[100], 3)

            # answer mode with dedup_cache=0, 2, 100
            cand_in = os.path.join(tmp, "cands_d0.jsonl")
            ans_results = {}
            ans_set_counts = {}
            for dc in (0, 2, 100):
                _CountingSetMatcher.calls = []
                out_a = os.path.join(tmp, f"ans_d{dc}.jsonl")
                with mock.patch.object(match, "SetMatcher", _CountingSetMatcher):
                    match.main(
                        [
                            "answer",
                            "--input",
                            cand_in,
                            "--records",
                            rec_dir,
                            "--lookups",
                            lookups_dir,
                            "--set-model",
                            "mock/set",
                            "--out",
                            out_a,
                            "--chunk-size",
                            "2",
                            "--dedup-cache",
                            str(dc),
                        ]
                    )
                with open(out_a, encoding="utf-8") as f:
                    ans_results[dc] = [json.loads(line) for line in f if line.strip()]
                ans_set_counts[dc] = sum(len(b) for b in _CountingSetMatcher.calls)
            self.assertEqual(ans_results[2], ans_results[0])
            self.assertEqual(ans_results[100], ans_results[0])
            self.assertLess(ans_set_counts[100], ans_set_counts[2])
            self.assertLess(ans_set_counts[2], ans_set_counts[0])

    def test_two_phase_lexical_dispatch_and_fallback(self) -> None:
        r0 = "https://ror.org/021nxhr62"
        r1 = "https://ror.org/029chgv08"
        r2 = "https://ror.org/01h0zpd94"
        r3 = "https://ror.org/001aqnf71"
        r4 = "https://ror.org/01cwqze88"
        withdrawn_old = "https://ror.org/099old001"
        ror_rows = _sample_ror_rows()

        class _TwoPhaseStub:
            def __init__(self, inner, head_map, tail_map):
                self._inner = inner
                self.active_ids = inner.active_ids
                self.withdrawn = inner.withdrawn
                self.head_map = head_map
                self.tail_map = tail_map
                self.calls: list[dict] = []

            def generate_lexical_and_heuristic_candidates(
                self,
                record,
                focal_idx,
                mode,
                cap=48,
                sanitized=None,
                exclude_resolved_ids=None,
                needed_new=None,
                phase="full",
                seed_ordered=None,
            ):
                name = record["assertions"][focal_idx].get("funder_name")
                self.calls.append(
                    {
                        "name": name,
                        "mode": mode,
                        "phase": phase,
                        "exclude_resolved_ids": exclude_resolved_ids,
                        "needed_new": needed_new,
                        "seed_ordered": list(seed_ordered) if seed_ordered is not None else None,
                    }
                )
                if phase == "head":
                    return list(self.head_map.get(name, []))[:cap]
                if phase == "tail":
                    out = list(seed_ordered or ())
                    for rid in self.tail_map.get(name, []):
                        if rid not in out and len(out) < cap:
                            out.append(rid)
                    return out[:cap]
                return list(self.head_map.get(name, []))[:cap]

            def merge_and_shuffle_candidates(self, *args, **kwargs):
                return self._inner.merge_and_shuffle_candidates(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir, lookups_dir = _write_mini_ror_dir(tmp, ror_rows, withdrawn={withdrawn_old: r0})
            with (
                mock.patch.object(match, "_DenseRetriever", lambda *_a, **_kw: None),
                mock.patch.object(match, "SetMatcher", mock.MagicMock()),
            ):
                fm = match.FunderMatcher(
                    records_dir=rec_dir,
                    lookups_dir=lookups_dir,
                    retriever=None,
                    set_model=None,
                    dense_k=2,
                    cap=4,
                    workers=1,
                )

            # Backward-compatible fallback when cand_gen lacks `phase` in its signature.
            class _LegacyCandGenWrapper:
                def __init__(self, inner):
                    self._inner = inner
                    self.active_ids = inner.active_ids
                    self.withdrawn = inner.withdrawn

                def generate_lexical_and_heuristic_candidates(
                    self, record, focal_idx, mode, cap=48, sanitized=None, exclude_resolved_ids=None, needed_new=None
                ):
                    return self._inner.generate_lexical_and_heuristic_candidates(
                        record,
                        focal_idx,
                        mode,
                        cap=cap,
                        sanitized=sanitized,
                        exclude_resolved_ids=exclude_resolved_ids,
                        needed_new=needed_new,
                    )

                def merge_and_shuffle_candidates(self, *args, **kwargs):
                    return self._inner.merge_and_shuffle_candidates(*args, **kwargs)

            orig_cand_gen = fm.cand_gen
            legacy_gen = _LegacyCandGenWrapper(orig_cand_gen)
            fm.cand_gen = legacy_gen
            self.assertFalse(match._supports_two_phase(legacy_gen))
            norm_fb = match._normalize_item("National Science Foundation", 0, fm.blocked_fundrefs)
            plan_fb = fm._build_candidate_plan(norm_fb)
            lex_fb = fm._solve_lex_tasks(plan_fb)
            _, cands_fb = fm._finish_candidate_plan(plan_fb, lex_by_task=lex_fb, dense_hits=[[r0]])
            self.assertIn(r0, cands_fb[0])
            fm.cand_gen = orig_cand_gen

            # Install two-phase stub with cap=4, dense_k=2.
            stub = _TwoPhaseStub(
                fm.cand_gen,
                head_map={
                    "Satisfied": [r2, r3],          # dense=[withdrawn_old->r0, r1] (2) + novel [r2, r3] (2) == cap(4) -> NO tail
                    "NoTailSource": [r0],           # deficit, but Mode 1 -> NO tail
                    "DeficitStmt": [r0, r2],        # dense=[withdrawn_old->r0, r1] (2) + novel [r2] (1) = 3 < 4 -> TAIL
                    "DeficitVenue": [r1],           # dense=[r0, r1] (2) + novel 0 = 2 < 4 -> TAIL
                    "DeficitScheme": [r0],          # dense=[r0] (1) + novel 0 = 1 < 4 -> TAIL
                },
                tail_map={
                    "DeficitStmt": [r4],
                    "DeficitVenue": [r3, r4],
                    "DeficitScheme": [r2],
                },
            )
            fm.cand_gen = stub
            self.assertTrue(match._supports_two_phase(stub))

            inputs = [
                {
                    "record_id": "w_sat",
                    "funding_statement": "Supported by Satisfied.",
                    "work_context": {"venue": "Nature"},
                    "assertions": [{"assertion_idx": 0, "funder_name": "Satisfied", "funding_scheme": ["Prog"]}],
                },
                "NoTailSource",
                {
                    "record_id": "w_stmt",
                    "funding_statement": "Supported by NIH.",
                    "assertions": [{"assertion_idx": 0, "funder_name": "DeficitStmt"}],
                },
                {
                    "record_id": "w_venue",
                    "work_context": {"venue": "Journal of Science"},
                    "assertions": [{"assertion_idx": 0, "funder_name": "DeficitVenue"}],
                },
                {
                    "record_id": "w_scheme",
                    "assertions": [{"assertion_idx": 0, "funder_name": "DeficitScheme", "funding_scheme": ["Grant"]}],
                },
            ]
            norm_items = []
            for idx, item in enumerate(inputs):
                norm_items.extend(match._normalize_item(item, idx, fm.blocked_fundrefs))
            plan = fm._build_candidate_plan(norm_items)
            lex_head = fm._solve_lex_tasks(plan)
            self.assertEqual([c["phase"] for c in stub.calls], ["head"] * 5)

            dense_hits = [
                [withdrawn_old, r1, r4],  # Satisfied: dense_k=2 resolves to {r0, r1}
                [r0],                     # NoTailSource
                [withdrawn_old, r1, r3],  # DeficitStmt: dense_k=2 resolves to {r0, r1}
                [r0, r1],                 # DeficitVenue: {r0, r1}
                [r0],                     # DeficitScheme: {r0}
            ]
            stub.calls.clear()
            _, merged = fm._finish_candidate_plan(plan, lex_by_task=lex_head, dense_hits=dense_hits)

            # Only the 3 genuine deficit items invoked phase="tail".
            self.assertEqual([c["name"] for c in stub.calls], ["DeficitStmt", "DeficitVenue", "DeficitScheme"])
            self.assertTrue(all(c["phase"] == "tail" for c in stub.calls))
            self.assertEqual(stub.calls[0]["exclude_resolved_ids"], frozenset({r0, r1}))
            self.assertEqual(stub.calls[0]["needed_new"], 2)
            self.assertEqual(stub.calls[0]["seed_ordered"], [r0, r2])
            self.assertEqual(stub.calls[1]["exclude_resolved_ids"], frozenset({r0, r1}))
            self.assertEqual(stub.calls[1]["needed_new"], 2)
            self.assertEqual(stub.calls[2]["exclude_resolved_ids"], frozenset({r0}))
            self.assertEqual(stub.calls[2]["needed_new"], 3)
            # Merged pools include tail additions.
            self.assertIn(r4, merged[2])
            self.assertIn(r3, merged[3])
            self.assertIn(r2, merged[4])

            # Verify pool dispatch when _lex_pool is present and len(deficit_tasks) >= 2.
            pool_calls = []

            class _SpyPool:
                def map(self, fn, tasks, chunksize=1):
                    pool_calls.append((fn, len(tasks)))
                    prev_gen, prev_tp = match._WORKER_CAND_GEN, match._WORKER_TWO_PHASE
                    try:
                        match._WORKER_CAND_GEN = stub
                        match._WORKER_TWO_PHASE = True
                        return [fn(t) for t in tasks]
                    finally:
                        match._WORKER_CAND_GEN = prev_gen
                        match._WORKER_TWO_PHASE = prev_tp

            fm._lex_pool = _SpyPool()
            try:
                stub.calls.clear()
                _, merged_pool = fm._finish_candidate_plan(plan, lex_by_task=lex_head, dense_hits=dense_hits)
                self.assertEqual(merged_pool, merged)
                self.assertEqual(pool_calls, [(match._run_lex_tail_worker, 3)])

                # With only 1 deficit task, tail runs inline instead of dispatching to _lex_pool.
                pool_calls.clear()
                stub.calls.clear()
                norm_one = match._normalize_item(inputs[2], 0, fm.blocked_fundrefs)
                plan_one = fm._build_candidate_plan(norm_one)
                _, merged_one = fm._finish_candidate_plan(plan_one, lex_by_task=[[r0, r2]], dense_hits=[[withdrawn_old, r1]])
                self.assertEqual(pool_calls, [])
                self.assertEqual(len(stub.calls), 1)
                self.assertEqual(stub.calls[0]["phase"], "tail")
                self.assertIn(r4, merged_one[0])
            finally:
                fm._lex_pool = None

            # Verify _run_lex_worker honors _WORKER_TWO_PHASE flag.
            prev_gen, prev_tp = match._WORKER_CAND_GEN, match._WORKER_TWO_PHASE
            try:
                stub.calls.clear()
                match._WORKER_CAND_GEN = stub
                match._WORKER_TWO_PHASE = True
                match._run_lex_worker(plan["tasks"][0])
                self.assertEqual(stub.calls[-1]["phase"], "head")

                match._WORKER_CAND_GEN = legacy_gen
                match._WORKER_TWO_PHASE = False
                res_legacy = match._run_lex_worker(plan["tasks"][0])
                self.assertIsInstance(res_legacy, list)
            finally:
                match._WORKER_CAND_GEN = prev_gen
                match._WORKER_TWO_PHASE = prev_tp

    def test_early_resume_skips_model_loading(self) -> None:
        ror_rows = _sample_ror_rows()
        ror_nsf = "https://ror.org/021nxhr62"

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir, lookups_dir = _write_mini_ror_dir(tmp, ror_rows)

            # Multi-assertion work JSONL: 0 + 2 + 2 = 4 output rows.
            work_in = os.path.join(tmp, "works.jsonl")
            work_rows = [
                {"record_id": "w0", "assertions": []},
                {
                    "record_id": "w1",
                    "assertions": [
                        {"assertion_idx": 0, "funder_name": "NSF"},
                        {"assertion_idx": 1, "funder_name": "Wellcome Trust"},
                    ],
                },
                {
                    "record_id": "w2",
                    "assertions": [
                        {"assertion_idx": 0, "funder_name": "NSFC"},
                        {"assertion_idx": 1, "funder_name": "UKRI"},
                    ],
                },
            ]
            with open(work_in, "w", encoding="utf-8") as f:
                for r in work_rows:
                    f.write(json.dumps(r) + "\n")

            out_done = os.path.join(tmp, "out_done.jsonl")
            with open(out_done, "w", encoding="utf-8") as f:
                for rid in ("w1:0", "w1:1", "w2:0", "w2:1"):
                    f.write(json.dumps({"id": rid, "ror_ids": [ror_nsf], "p": [0.9]}) + "\n")

            # Run mode already complete -> FunderMatcher must NOT be instantiated.
            stderr_buf = io.StringIO()
            with (
                mock.patch.object(match, "FunderMatcher", side_effect=AssertionError("Should not load FunderMatcher")),
                contextlib.redirect_stderr(stderr_buf),
            ):
                rc = match.main(
                    [
                        "run",
                        "--input",
                        work_in,
                        "--records",
                        rec_dir,
                        "--lookups",
                        lookups_dir,
                        "--retriever",
                        "mock/ret",
                        "--set-model",
                        "mock/set",
                        "--out",
                        out_done,
                        "--resume",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("0 rows to do", stderr_buf.getvalue())

            # Candidates mode already complete -> FunderMatcher must NOT be instantiated.
            with mock.patch.object(match, "FunderMatcher", side_effect=AssertionError("Should not load FunderMatcher")):
                rc = match.main(
                    [
                        "candidates",
                        "--input",
                        work_in,
                        "--records",
                        rec_dir,
                        "--lookups",
                        lookups_dir,
                        "--retriever",
                        "mock/ret",
                        "--out",
                        out_done,
                        "--resume",
                    ]
                )
            self.assertEqual(rc, 0)

            # Answer mode already complete -> SetMatcher must NOT be loaded.
            cand_in = os.path.join(tmp, "cands.jsonl")
            ans_out = os.path.join(tmp, "ans.jsonl")
            with open(cand_in, "w", encoding="utf-8") as f:
                f.write(json.dumps({"id": "0", "query": "[TARGET] name: NSF", "candidates": [ror_nsf]}) + "\n")
            with open(ans_out, "w", encoding="utf-8") as f:
                f.write(json.dumps({"id": "0", "ror_ids": [ror_nsf], "p": [0.9]}) + "\n")
            with mock.patch.object(match, "SetMatcher", side_effect=AssertionError("Should not load SetMatcher")):
                rc = match.main(
                    [
                        "answer",
                        "--input",
                        cand_in,
                        "--records",
                        rec_dir,
                        "--lookups",
                        lookups_dir,
                        "--set-model",
                        "mock/set",
                        "--out",
                        ans_out,
                        "--resume",
                    ]
                )
            self.assertEqual(rc, 0)

            # Partial resume (3 of 4 expanded work rows done) processes only w2:1 without re-reading earlier rows.
            out_partial = os.path.join(tmp, "out_partial.jsonl")
            with open(out_partial, "w", encoding="utf-8") as f:
                for rid in ("w1:0", "w1:1", "w2:0"):
                    f.write(json.dumps({"id": rid, "ror_ids": [ror_nsf], "p": [0.9]}) + "\n")

            class _Ret:
                def __init__(self, *_a, **_kw):
                    pass

                def search(self, qs, k):
                    return [[ror_nsf] for _ in qs]

            class _Set:
                @classmethod
                def from_pretrained(cls, *_a, **_kw):
                    return cls()

                def predict(self, pairs, *_a, **_kw):
                    return [[(ror_nsf, 0.88)] for _ in pairs]

            with (
                mock.patch.object(match, "_DenseRetriever", _Ret),
                mock.patch.object(match, "SetMatcher", _Set),
            ):
                rc = match.main(
                    [
                        "run",
                        "--input",
                        work_in,
                        "--records",
                        rec_dir,
                        "--lookups",
                        lookups_dir,
                        "--retriever",
                        "mock/ret",
                        "--set-model",
                        "mock/set",
                        "--out",
                        out_partial,
                        "--resume",
                    ]
                )
            self.assertEqual(rc, 0)
            with open(out_partial, encoding="utf-8") as f:
                final_rows = [json.loads(line) for line in f if line.strip()]
            self.assertEqual([r["id"] for r in final_rows], ["w1:0", "w1:1", "w2:0", "w2:1"])
            self.assertEqual(final_rows[3]["p"], [0.88])

    def test_retriever_subcommand_atomic_vectors_and_card_config(self) -> None:
        import numpy as np
        import zipfile

        ror_rows = _sample_ror_rows()

        class _FakeVec:
            def __init__(self, arr):
                self.arr = np.asarray(arr, dtype=np.float32)
                self.shape = self.arr.shape
                self.device = types.SimpleNamespace(type="cpu")

            def cpu(self):
                return self

            def float(self):
                return self

            def half(self):
                return self

            def to(self, **_kw):
                return self

            def detach(self):
                return self

            def numpy(self):
                return self.arr

        saved_by_content: dict[bytes, dict] = {}
        save_names_seen: list[str] = []
        save_counter = 0

        class _FakeTorch:
            float16 = "fp16"
            float32 = "fp32"
            bfloat16 = "bf16"

            @staticmethod
            def device(name):
                return types.SimpleNamespace(type=str(name).split(":")[0])

            class cuda:
                @staticmethod
                def is_available():
                    return False

                @staticmethod
                def is_bf16_supported():
                    return False

            @staticmethod
            def save(obj, f):
                nonlocal save_counter
                save_counter += 1
                token = f"PT:{save_counter}".encode("ascii")
                if hasattr(f, "write"):
                    save_names_seen.append(f.name)
                    f.write(token)
                else:
                    save_names_seen.append(str(f))
                    with open(f, "wb") as fp:
                        fp.write(token)
                saved_by_content[token] = obj

            @staticmethod
            def load(path, map_location="cpu"):
                with open(path, "rb") as fp:
                    raw = fp.read()
                if raw == b"CORRUPT_ZIP":
                    raise zipfile.BadZipFile("truncated archive")
                if raw == b"MALFORMED":
                    return {"not_vectors": 1}
                if raw not in saved_by_content:
                    raise EOFError("unexpected truncated payload")
                return saved_by_content[raw]

        encoded_passages: list[list[str]] = []

        class _FakeST:
            def __init__(self, model_spec, device=None, model_kwargs=None):
                self.prompts = {"passage": "passage: ", "query": "query: "}
                self.max_seq_length = 128

            def float(self):
                return self

            def eval(self):
                return self

            def parameters(self):
                return [_FakeVec([1.0, 2.0])]

            def encode(self, texts, **_kw):
                encoded_passages.append(list(texts))
                return _FakeVec(np.ones((len(texts), 4), dtype=np.float32))

        fake_st_mod = types.ModuleType("sentence_transformers")
        fake_st_mod.SentenceTransformer = _FakeST

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir, lookups_dir = _write_mini_ror_dir(tmp, ror_rows)
            model_dir = os.path.join(tmp, "local_retriever")
            os.makedirs(model_dir, exist_ok=True)
            with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({}, f)

            # Default config (5, 8) produces exact backward-compatible 4-key dict.
            vec_default = os.path.join(tmp, "cache", "ror_vectors_default.pt")
            with mock.patch.dict(sys.modules, {"torch": _FakeTorch, "sentence_transformers": fake_st_mod}):
                rc0 = match.main(
                    [
                        "retriever",
                        "--records", rec_dir,
                        "--lookups", lookups_dir,
                        "--retriever", model_dir,
                        "--record-vectors", vec_default,
                    ]
                )
            self.assertEqual(rc0, 0)
            saved_default = _FakeTorch.load(vec_default)
            self.assertEqual(set(saved_default["key"].keys()), {"model", "weights", "records", "record_length"})

            # Non-default retriever_config.json encodes with custom card caps and records them in cache key.
            with open(os.path.join(model_dir, "retriever_config.json"), "w", encoding="utf-8") as f:
                json.dump({"max_other_names": 10, "relation_cap": 6}, f)

            vec_path = os.path.join(tmp, "cache", "ror_vectors.pt")
            encoded_passages.clear()
            save_names_seen.clear()
            stderr_buf = io.StringIO()
            with (
                mock.patch.dict(sys.modules, {"torch": _FakeTorch, "sentence_transformers": fake_st_mod}),
                mock.patch.object(match, "SetMatcher", side_effect=AssertionError("SetMatcher must not load")),
                contextlib.redirect_stderr(stderr_buf),
            ):
                rc = match.main(
                    [
                        "retriever",
                        "--records", rec_dir,
                        "--lookups", lookups_dir,
                        "--retriever", model_dir,
                        "--record-vectors", vec_path,
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(vec_path))
            self.assertEqual(len(save_names_seen), 1)
            tmp_base = os.path.basename(save_names_seen[0])
            self.assertTrue(tmp_base.startswith(".ror_vectors.pt.") and tmp_base.endswith(".tmp"))
            self.assertFalse(os.path.exists(save_names_seen[0]))
            self.assertIn("shape=(5, 4)", stderr_buf.getvalue())
            self.assertIn("NSF Alias 9", encoded_passages[0][0])
            self.assertNotIn("NSF Alias 10", encoded_passages[0][0])
            saved_custom = _FakeTorch.load(vec_path)
            self.assertEqual(saved_custom["key"]["card_relation_cap"], 6)
            self.assertEqual(saved_custom["key"]["card_max_other_names"], 10)

            # Warm cache hit verifies cache without re-encoding OR formatting any compact ROR cards.
            encoded_passages.clear()
            with (
                mock.patch.dict(sys.modules, {"torch": _FakeTorch, "sentence_transformers": fake_st_mod}),
                mock.patch.object(match, "SetMatcher", side_effect=AssertionError("SetMatcher must not load")),
                mock.patch.object(
                    dense_retriever,
                    "format_compact_ror_card",
                    side_effect=AssertionError("Warm cache hit must not format ROR cards"),
                ),
            ):
                rc2 = match.main(
                    [
                        "retriever",
                        "--records", rec_dir,
                        "--lookups", lookups_dir,
                        "--retriever", model_dir,
                        "--record-vectors", vec_path,
                    ]
                )
            self.assertEqual(rc2, 0)
            self.assertEqual(encoded_passages, [])

            # Changing card_max_other_names while reusing the SAME vec_path invalidates cache key and re-encodes!
            with open(os.path.join(model_dir, "retriever_config.json"), "w", encoding="utf-8") as f:
                json.dump({"card_max_other_names": 11}, f)
            encoded_passages.clear()
            with mock.patch.dict(sys.modules, {"torch": _FakeTorch, "sentence_transformers": fake_st_mod}):
                rc3 = match.main(
                    [
                        "retriever",
                        "--records", rec_dir,
                        "--lookups", lookups_dir,
                        "--retriever", model_dir,
                        "--record-vectors", vec_path,
                    ]
                )
            self.assertEqual(rc3, 0)
            self.assertEqual(len(encoded_passages), 1)
            self.assertIn("NSF Alias 10", encoded_passages[0][0])
            self.assertNotIn("NSF Alias 11", encoded_passages[0][0])
            saved_v3 = _FakeTorch.load(vec_path)
            self.assertEqual(saved_v3["key"]["card_max_other_names"], 11)
            self.assertEqual(saved_v3["key"]["card_relation_cap"], 5)

            # Corrupt ror_vectors.pt (BadZipFile or malformed dict) warns and rebuilds atomically.
            for bad_bytes in (b"CORRUPT_ZIP", b"MALFORMED"):
                with open(vec_path, "wb") as f:
                    f.write(bad_bytes)
                encoded_passages.clear()
                warn_buf = io.StringIO()
                with (
                    mock.patch.dict(sys.modules, {"torch": _FakeTorch, "sentence_transformers": fake_st_mod}),
                    contextlib.redirect_stderr(warn_buf),
                ):
                    rc_rec = match.main(
                        [
                            "retriever",
                            "--records", rec_dir,
                            "--lookups", lookups_dir,
                            "--retriever", model_dir,
                            "--record-vectors", vec_path,
                        ]
                    )
                self.assertEqual(rc_rec, 0)
                self.assertIn("warning: ignoring", warn_buf.getvalue())
                self.assertEqual(len(encoded_passages), 1)
                self.assertEqual(_FakeTorch.load(vec_path)["key"]["card_max_other_names"], 11)

            # Atomic save failure cleans up temp file and leaves existing target intact.
            before_bytes = open(vec_path, "rb").read()
            cache_dir = os.path.dirname(vec_path)
            before_files = set(os.listdir(cache_dir))

            def _failing_save(_obj, f):
                f.write(b"partial")
                raise OSError("disk full")

            with mock.patch.dict(sys.modules, {"torch": types.SimpleNamespace(save=_failing_save)}):
                with self.assertRaisesRegex(OSError, "disk full"):
                    match._atomic_torch_save({"x": 1}, vec_path)
            self.assertEqual(set(os.listdir(cache_dir)), before_files)
            self.assertEqual(open(vec_path, "rb").read(), before_bytes)

            # Missing --record-vectors or negative --dedup-cache fails argument validation.
            with self.assertRaises(SystemExit):
                match.main(["retriever", "--records", rec_dir, "--retriever", model_dir])
            with self.assertRaises(SystemExit):
                match.main(
                    ["retriever", "--records", rec_dir, "--retriever", model_dir, "--record-vectors", vec_path, "--dedup-cache", "-1"]
                )

    def test_async_writer_orjson_order_and_error_propagation(self) -> None:
        # Verify _dumps_line with both stdlib fallback and mocked orjson fast path.
        row = {"id": "1", "name": "Universite de Paris \u00e9", "p": [0.95]}
        with mock.patch.object(match_io, "_orjson", None):
            line_std = match._dumps_line(row)
        self.assertTrue(line_std.endswith("\n"))
        self.assertEqual(json.loads(line_std), row)

        fake_orjson = types.SimpleNamespace(dumps=lambda obj: json.dumps(obj, separators=(",", ":")).encode("utf-8"))
        with mock.patch.object(match_io, "_orjson", fake_orjson):
            line_fast = match._dumps_line(row)
        self.assertTrue(line_fast.endswith("\n"))
        self.assertEqual(json.loads(line_fast), row)

        # Verify exact row ordering across 5 chunks under async write jitter.
        ror_rows = _sample_ror_rows()
        ror_nsf = "https://ror.org/021nxhr62"

        class _Ret:
            def __init__(self, *_a, **_kw):
                pass

            def search(self, qs, k):
                return [[ror_nsf] for _ in qs]

        class _Set:
            @classmethod
            def from_pretrained(cls, *_a, **_kw):
                return cls()

            def predict(self, pairs, *_a, **_kw):
                return [[(ror_nsf, 0.9)] for _ in pairs]

        orig_write_sync = match._write_chunk_sync
        write_idx = 0

        def _jitter_write(f, out_rows):
            nonlocal write_idx
            write_idx += 1
            if write_idx % 2 == 1:
                time.sleep(0.02)
            return orig_write_sync(f, out_rows)

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir, lookups_dir = _write_mini_ror_dir(tmp, ror_rows)
            in_path = os.path.join(tmp, "in10.txt")
            out_path = os.path.join(tmp, "out10.jsonl")
            with open(in_path, "w", encoding="utf-8") as f:
                for i in range(10):
                    f.write(f"Funder {i}\n")

            with (
                mock.patch.object(match, "_DenseRetriever", _Ret),
                mock.patch.object(match, "SetMatcher", _Set),
                mock.patch.object(match_io, "_write_chunk_sync", _jitter_write),
            ):
                rc = match.main(
                    [
                        "run",
                        "--input",
                        in_path,
                        "--records",
                        rec_dir,
                        "--lookups",
                        lookups_dir,
                        "--retriever",
                        "mock/ret",
                        "--set-model",
                        "mock/set",
                        "--out",
                        out_path,
                        "--chunk-size",
                        "2",
                    ]
                )
            self.assertEqual(rc, 0)
            with open(out_path, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            self.assertEqual([r["id"] for r in rows], [str(i) for i in range(10)])

            # Mid-stream write failure propagates cleanly.
            calls = 0

            def _fail_first_write(f, out_rows):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise OSError("disk full mid-stream")
                return orig_write_sync(f, out_rows)

            out_err1 = os.path.join(tmp, "out_err1.jsonl")
            with (
                mock.patch.object(match, "_DenseRetriever", _Ret),
                mock.patch.object(match, "SetMatcher", _Set),
                mock.patch.object(match_io, "_write_chunk_sync", _fail_first_write),
            ):
                with self.assertRaisesRegex(OSError, "disk full mid-stream"):
                    match.main(
                        [
                            "run",
                            "--input",
                            in_path,
                            "--records",
                            rec_dir,
                            "--lookups",
                            lookups_dir,
                            "--retriever",
                            "mock/ret",
                            "--set-model",
                            "mock/set",
                            "--out",
                            out_err1,
                            "--chunk-size",
                            "2",
                        ]
                    )

            # Final-chunk write failure propagates cleanly on writer __exit__.
            out_err2 = os.path.join(tmp, "out_err2.jsonl")
            with (
                mock.patch.object(match, "_DenseRetriever", _Ret),
                mock.patch.object(match, "SetMatcher", _Set),
                mock.patch.object(match_io, "_write_chunk_sync", side_effect=OSError("final flush failed")),
            ):
                with self.assertRaisesRegex(OSError, "final flush failed"):
                    match.main(
                        [
                            "run",
                            "--input",
                            in_path,
                            "--records",
                            rec_dir,
                            "--lookups",
                            lookups_dir,
                            "--retriever",
                            "mock/ret",
                            "--set-model",
                            "mock/set",
                            "--out",
                            out_err2,
                            "--chunk-size",
                            "100",
                        ]
                    )

    def test_fork_cow_gc_freeze_and_worker_thread_caps(self) -> None:
        ror_rows = _sample_ror_rows()

        # Verify _init_lex_worker caps OMP_NUM_THREADS and torch threads.
        thread_calls: list[int] = []
        fake_torch = types.SimpleNamespace(set_num_threads=lambda n: thread_calls.append(n))
        prev_omp = os.environ.get("OMP_NUM_THREADS")
        prev_gen, prev_tp = match._WORKER_CAND_GEN, match._WORKER_TWO_PHASE
        sentinel_gen = object()
        match._FORK_CAND_GENS["test_key"] = sentinel_gen
        try:
            with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                match._init_lex_worker("test_key", "", "", None, frozenset())
            self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "1")
            self.assertEqual(thread_calls, [1])
            self.assertIs(match._WORKER_CAND_GEN, sentinel_gen)
            self.assertFalse(match._WORKER_TWO_PHASE)
        finally:
            match._FORK_CAND_GENS.pop("test_key", None)
            match._WORKER_CAND_GEN = prev_gen
            match._WORKER_TWO_PHASE = prev_tp
            if prev_omp is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = prev_omp

        # Verify gc.freeze() before fork pool creation and gc.unfreeze() on close().
        events: list[str] = []

        class _FakePool:
            def close(self):
                events.append("pool_close")

            def terminate(self):
                events.append("pool_terminate")

            def join(self):
                events.append("pool_join")

        class _FakeCtx:
            def Pool(self, **_kw):
                events.append("pool_create")
                return _FakePool()

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir, lookups_dir = _write_mini_ror_dir(tmp, ror_rows)
            with (
                mock.patch.object(match, "_can_use_fork", return_value=True),
                mock.patch.object(match.mp, "get_context", return_value=_FakeCtx()),
                mock.patch.object(match.gc, "freeze", side_effect=lambda: events.append("gc_freeze")),
                mock.patch.object(match.gc, "unfreeze", side_effect=lambda: events.append("gc_unfreeze")),
            ):
                with match.FunderMatcher(
                    records_dir=rec_dir,
                    lookups_dir=lookups_dir,
                    retriever=None,
                    set_model=None,
                    workers=2,
                ):
                    self.assertEqual(events, ["gc_freeze", "pool_create"])
                self.assertEqual(events, ["gc_freeze", "pool_create", "pool_close", "pool_join", "gc_unfreeze"])

                events.clear()
                with (
                    mock.patch.object(match, "SetMatcher", types.SimpleNamespace(from_pretrained=mock.MagicMock(side_effect=RuntimeError("boom")))),
                    self.assertRaisesRegex(RuntimeError, "boom"),
                ):
                    match.FunderMatcher(
                        records_dir=rec_dir,
                        lookups_dir=lookups_dir,
                        retriever=None,
                        set_model="mock/set",
                        workers=2,
                    )
                self.assertEqual(events, ["gc_freeze", "pool_create", "pool_terminate", "pool_join", "gc_unfreeze"])

                # Verify gc.collect() precedes gc.freeze() and refcount keeps CoW frozen across overlapping forked matchers.
                events.clear()
                self.assertEqual(match._FORK_FREEZE_COUNT, 0)
                with (
                    mock.patch.object(match.gc, "collect", side_effect=lambda: events.append("gc_collect")),
                ):
                    fm1 = match.FunderMatcher(
                        records_dir=rec_dir, lookups_dir=lookups_dir, retriever=None, set_model=None, workers=2
                    )
                    self.assertEqual(match._FORK_FREEZE_COUNT, 1)
                    self.assertEqual(events, ["gc_collect", "gc_freeze", "pool_create"])

                    fm2 = match.FunderMatcher(
                        records_dir=rec_dir, lookups_dir=lookups_dir, retriever=None, set_model=None, workers=2
                    )
                    self.assertEqual(match._FORK_FREEZE_COUNT, 2)
                    self.assertNotIn("gc_unfreeze", events)

                    fm1.close()
                    self.assertEqual(match._FORK_FREEZE_COUNT, 1)
                    self.assertNotIn("gc_unfreeze", events)
                    # Repeated close() on fm1 must be idempotent and never decrement refcount twice.
                    fm1.close()
                    self.assertEqual(match._FORK_FREEZE_COUNT, 1)
                    self.assertNotIn("gc_unfreeze", events)

                    fm2.close()
                    self.assertEqual(match._FORK_FREEZE_COUNT, 0)
                    self.assertEqual(events.count("gc_unfreeze"), 1)

    def test_txt_gz_single_process_parity_and_resume_single_blocked_load(self) -> None:
        ror_rows = _sample_ror_rows()
        ror_nsf = "https://ror.org/021nxhr62"
        ror_wt = "https://ror.org/029chgv08"

        class _Ret:
            def __init__(self, *_a, **_kw):
                pass

            def search(self, qs, k):
                return [[ror_wt if "Wellcome" in q else ror_nsf] for q in qs]

        class _Set:
            @classmethod
            def from_pretrained(cls, *_a, **_kw):
                return cls()

            def predict(self, pairs, *_a, **_kw):
                return [[(c[0], 0.92)] if c else [] for _, c in pairs]

        raw_lines = [
            "National Science Foundation",
            "",
            "Wellcome Trust",
            "National Science Foundation",
            "東京大学",
        ]
        raw_bytes = b"".join(s.encode("utf-8") + (b"\r\n" if i % 2 == 0 else b"\n") for i, s in enumerate(raw_lines))

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir, lookups_dir = _write_mini_ror_dir(tmp, ror_rows)
            in_txt = os.path.join(tmp, "in.txt")
            in_txt_gz = os.path.join(tmp, "in.txt.gz")
            with open(in_txt, "wb") as f:
                f.write(raw_bytes)
            with gzip.open(in_txt_gz, "wb") as gz:
                gz.write(raw_bytes)

            with (
                mock.patch.object(match, "_DenseRetriever", _Ret),
                mock.patch.object(match, "SetMatcher", _Set),
            ):
                for mode in ("candidates", "run"):
                    out_plain = os.path.join(tmp, f"{mode}_plain.jsonl")
                    out_gz = os.path.join(tmp, f"{mode}_gz.jsonl")
                    for inp, outp in ((in_txt, out_plain), (in_txt_gz, out_gz)):
                        argv = [
                            mode,
                            "--input", inp,
                            "--records", rec_dir,
                            "--lookups", lookups_dir,
                            "--retriever", "mock/ret",
                            "--out", outp,
                            "--chunk-size", "2",
                        ]
                        if mode == "run":
                            argv.extend(["--set-model", "mock/set"])
                        self.assertEqual(match.main(argv), 0)
                    self.assertEqual(open(out_plain, encoding="utf-8").read(), open(out_gz, encoding="utf-8").read())

                # Resume on .txt.gz input loads blocked_fundrefs only ONCE and finishes remaining rows.
                out_res = os.path.join(tmp, "resume_gz.jsonl")
                with open(out_res, "w", encoding="utf-8") as f:
                    f.write(json.dumps({"id": "0", "ror_ids": [ror_nsf], "p": [0.92]}) + "\n")
                    f.write(json.dumps({"id": "1", "ror_ids": [], "p": []}) + "\n")
                orig_load_blocked = match.load_all_blocked_fundref_ids
                with mock.patch.object(match, "load_all_blocked_fundref_ids", wraps=orig_load_blocked) as spy_blocked:
                    rc = match.main(
                        [
                            "run",
                            "--input", in_txt_gz,
                            "--records", rec_dir,
                            "--lookups", lookups_dir,
                            "--retriever", "mock/ret",
                            "--set-model", "mock/set",
                            "--out", out_res,
                            "--chunk-size", "2",
                            "--resume",
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(spy_blocked.call_count, 1)
                res_rows = [json.loads(line) for line in open(out_res, encoding="utf-8") if line.strip()]
                self.assertEqual([r["id"] for r in res_rows], ["0", "1", "2", "3", "4"])

    def test_has_tail_sources_delegation_and_chunk_wait_timing(self) -> None:
        import re

        ror_rows = _sample_ror_rows()
        ror_nsf = "https://ror.org/021nxhr62"
        ror_wt = "https://ror.org/029chgv08"

        # 1. Verify _resolve_tail_deficits delegates to cand_gen.has_tail_sources when present.
        with tempfile.TemporaryDirectory() as tmp:
            rec_dir, lookups_dir = _write_mini_ror_dir(tmp, ror_rows)
            fm = match.FunderMatcher(
                records_dir=rec_dir, lookups_dir=lookups_dir, retriever=None, set_model=None, cap=4, dense_k=2, workers=1
            )
            tail_calls = []
            orig_cand_gen = fm.cand_gen

            class _CustomTailGen:
                active_ids = orig_cand_gen.active_ids
                withdrawn = orig_cand_gen.withdrawn

                def has_tail_sources(self, rec, fidx, mode):
                    return False

                def generate_lexical_and_heuristic_candidates(
                    self, record, focal_idx, mode, cap=48, sanitized=None, exclude_resolved_ids=None, needed_new=None, phase="full", seed_ordered=None
                ):
                    tail_calls.append(phase)
                    return [ror_nsf]

                def merge_and_shuffle_candidates(self, *args, **kwargs):
                    return orig_cand_gen.merge_and_shuffle_candidates(*args, **kwargs)

            fm.cand_gen = _CustomTailGen()
            norm = match._normalize_item(
                {"record_id": "w1", "funding_statement": "Supported by NIH.", "assertions": [{"assertion_idx": 0, "funder_name": "NSF"}]},
                0,
                fm.blocked_fundrefs,
            )
            plan = fm._build_candidate_plan(norm)
            fm._finish_candidate_plan(plan, lex_by_task=[[ror_nsf]], dense_hits=[[ror_wt]])
            self.assertEqual(tail_calls, [])

            # 2. Verify chunk 1 reported duration includes next_future.result() wait time.
            class _Ret:
                def __init__(self, *_a, **_kw):
                    pass

                def search(self, qs, k):
                    return [[ror_nsf] for _ in qs]

            class _Set:
                @classmethod
                def from_pretrained(cls, *_a, **_kw):
                    return cls()

                def predict(self, pairs, *_a, **_kw):
                    return [[(ror_nsf, 0.9)] for _ in pairs]

            orig_solve = match.FunderMatcher._solve_lex_tasks

            def _slow_bg_solve(self_fm, p, abort_event=None):
                time.sleep(0.06)
                return orig_solve(self_fm, p, abort_event=abort_event)

            in_p = os.path.join(tmp, "timing.txt")
            out_p = os.path.join(tmp, "timing_out.jsonl")
            with open(in_p, "w", encoding="utf-8") as f:
                f.write("National Science Foundation\nWellcome Trust\n")

            err_buf = io.StringIO()
            with (
                mock.patch.object(match, "_DenseRetriever", _Ret),
                mock.patch.object(match, "SetMatcher", _Set),
                mock.patch.object(match.FunderMatcher, "_solve_lex_tasks", _slow_bg_solve),
                contextlib.redirect_stderr(err_buf),
            ):
                rc = match.main(
                    [
                        "run",
                        "--input", in_p,
                        "--records", rec_dir,
                        "--lookups", lookups_dir,
                        "--retriever", "mock/ret",
                        "--set-model", "mock/set",
                        "--out", out_p,
                        "--chunk-size", "1",
                    ]
                )
            self.assertEqual(rc, 0)
            dts = [float(m.group(1)) for m in re.finditer(r"in ([0-9.]+) s,", err_buf.getvalue())]
            self.assertEqual(len(dts), 2)
            # Chunk 1 waited on _slow_bg_solve (0.06s), so its recorded duration must reflect that wait.
            self.assertGreaterEqual(dts[1], 0.045)

    def test_can_use_fork_thread_cuda_platform_guards_and_spawn_fallback(self) -> None:
        fake_torch_uninit = types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=lambda: False))
        fake_torch_init = types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=lambda: True))

        with (
            mock.patch.object(match.sys, "platform", "linux"),
            mock.patch.object(match.mp, "get_all_start_methods", return_value=["fork", "spawn"]),
            mock.patch.object(match.threading, "active_count", return_value=1),
            mock.patch.dict(sys.modules, {"torch": fake_torch_uninit}),
        ):
            self.assertTrue(match._can_use_fork())

        with (
            mock.patch.object(match.sys, "platform", "linux"),
            mock.patch.object(match.mp, "get_all_start_methods", return_value=["fork", "spawn"]),
            mock.patch.object(match.threading, "active_count", return_value=1),
            mock.patch.dict(sys.modules, {"torch": fake_torch_init}),
        ):
            self.assertFalse(match._can_use_fork())

        with (
            mock.patch.object(match.sys, "platform", "darwin"),
            mock.patch.object(match.mp, "get_all_start_methods", return_value=["fork", "spawn"]),
            mock.patch.object(match.threading, "active_count", return_value=1),
            mock.patch.dict(sys.modules, {"torch": fake_torch_uninit}),
        ):
            self.assertFalse(match._can_use_fork())

        with (
            mock.patch.object(match.sys, "platform", "linux"),
            mock.patch.object(match.mp, "get_all_start_methods", return_value=["spawn"]),
            mock.patch.object(match.threading, "active_count", return_value=1),
            mock.patch.dict(sys.modules, {"torch": fake_torch_uninit}),
        ):
            self.assertFalse(match._can_use_fork())

        started = threading.Event()
        release = threading.Event()

        def _hold() -> None:
            started.set()
            release.wait(timeout=5.0)

        bg = threading.Thread(target=_hold, daemon=True)
        bg.start()
        try:
            self.assertTrue(started.wait(timeout=2.0))
            self.assertGreater(threading.active_count(), 1)
            with (
                mock.patch.object(match.sys, "platform", "linux"),
                mock.patch.object(match.mp, "get_all_start_methods", return_value=["fork", "spawn"]),
                mock.patch.dict(sys.modules, {"torch": fake_torch_uninit}),
            ):
                self.assertFalse(match._can_use_fork())

                contexts_requested: list[str] = []

                class _FakePool:
                    def close(self):
                        pass

                    def terminate(self):
                        pass

                    def join(self):
                        pass

                class _FakeCtx:
                    def Pool(self, **_kw):
                        return _FakePool()

                def _spy_get_context(method: str):
                    contexts_requested.append(method)
                    return _FakeCtx()

                with tempfile.TemporaryDirectory() as tmp:
                    rec_dir, lookups_dir = _write_mini_ror_dir(tmp, _sample_ror_rows())
                    with mock.patch.object(match.mp, "get_context", side_effect=_spy_get_context):
                        with match.FunderMatcher(
                            records_dir=rec_dir,
                            lookups_dir=lookups_dir,
                            retriever=None,
                            set_model=None,
                            workers=2,
                        ):
                            pass
                self.assertEqual(contexts_requested, ["spawn"])
        finally:
            release.set()
            bg.join(timeout=2.0)

    def test_multichunk_run_prefetch_uses_full_pass_and_matches_single_chunk(self) -> None:
        ror_rows = _sample_ror_rows()
        ror_nsf = "https://ror.org/021nxhr62"
        ror_wt = "https://ror.org/029chgv08"
        ror_nsfc = "https://ror.org/01h0zpd94"
        ror_ukri = "https://ror.org/001aqnf71"
        ror_nih = "https://ror.org/01cwqze88"

        class _SingleHitRetriever:
            def __init__(self, *_a, **_kw):
                pass

            def search(self, queries, k):
                return [[ror_nsfc] for _ in queries]

        class _OrderPreservingSetMatcher:
            @classmethod
            def from_pretrained(cls, *_a, **_kw):
                return cls()

            def predict(self, pairs, batch_size=32, batch_tokens=65536):
                return [[(rid, 0.95) for rid in cands] for _, cands in pairs]

        works = [
            {
                "record_id": "w0",
                "funding_statement": "Supported by National Science Foundation and Wellcome Trust.",
                "assertions": [{"assertion_idx": 0, "funder_name": "Unknown Org Alpha"}],
            },
            {
                "record_id": "w1",
                "funding_statement": "Supported by National Institutes of Health and Wellcome Trust.",
                "assertions": [{"assertion_idx": 0, "funder_name": "Unknown Org Beta"}],
            },
            {
                "record_id": "w2",
                "funding_statement": "Supported by UK Research and Innovation and NSFC.",
                "assertions": [{"assertion_idx": 0, "funder_name": "Unknown Org Gamma"}],
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir, lookups_dir = _write_mini_ror_dir(tmp, ror_rows)
            in_jsonl = os.path.join(tmp, "works.jsonl")
            with open(in_jsonl, "w", encoding="utf-8") as f:
                for row in works:
                    f.write(json.dumps(row) + "\n")

            def _run_cli(out_name: str, chunk_size: int, workers: int) -> list[dict]:
                out_p = os.path.join(tmp, out_name)
                rc = match.main(
                    [
                        "run",
                        "--input", in_jsonl,
                        "--records", rec_dir,
                        "--lookups", lookups_dir,
                        "--retriever", "mock/ret",
                        "--set-model", "mock/set",
                        "--out", out_p,
                        "--dense-k", "1",
                        "--cap", "4",
                        "--chunk-size", str(chunk_size),
                        "--workers", str(workers),
                    ]
                )
                self.assertEqual(rc, 0)
                with open(out_p, encoding="utf-8") as f:
                    return [json.loads(line) for line in f if line.strip()]

            with (
                mock.patch.object(match, "_DenseRetriever", _SingleHitRetriever),
                mock.patch.object(match, "SetMatcher", _OrderPreservingSetMatcher),
            ):
                rows_single = _run_cli("single.jsonl", chunk_size=100, workers=1)
                self.assertIn(ror_nsf, rows_single[0]["ror_ids"])
                self.assertIn(ror_wt, rows_single[0]["ror_ids"])
                self.assertIn(ror_nih, rows_single[1]["ror_ids"])
                self.assertIn(ror_ukri, rows_single[2]["ror_ids"])

                finish_flags_w1: list[bool] = []
                solve_flags_w1: list[bool] = []
                tail_calls_w1: list[int] = []
                orig_finish = match.FunderMatcher._finish_candidate_plan_unique
                orig_solve = match.FunderMatcher._solve_lex_tasks
                orig_tail = match.FunderMatcher._resolve_tail_deficits

                def _spy_finish(self_fm, plan, lex_by_task=None, dense_hits=None):
                    finish_flags_w1.append(bool(plan.get("two_phase", True)))
                    return orig_finish(self_fm, plan, lex_by_task=lex_by_task, dense_hits=dense_hits)

                def _spy_solve(self_fm, plan, abort_event=None):
                    solve_flags_w1.append(bool(plan.get("two_phase", True)))
                    return orig_solve(self_fm, plan, abort_event=abort_event)

                def _spy_tail(self_fm, sanitized_items, task_of_ukey, lex_by_task, dense_hits):
                    tail_calls_w1.append(len(finish_flags_w1) - 1)
                    return orig_tail(self_fm, sanitized_items, task_of_ukey, lex_by_task, dense_hits)

                with (
                    mock.patch.object(match.FunderMatcher, "_finish_candidate_plan_unique", _spy_finish),
                    mock.patch.object(match.FunderMatcher, "_solve_lex_tasks", _spy_solve),
                    mock.patch.object(match.FunderMatcher, "_resolve_tail_deficits", _spy_tail),
                ):
                    rows_multi_w1 = _run_cli("multi_w1.jsonl", chunk_size=1, workers=1)

                self.assertEqual(rows_multi_w1, rows_single)
                self.assertEqual(finish_flags_w1, [True, False, False])
                self.assertEqual(solve_flags_w1, [False, False])
                self.assertEqual(tail_calls_w1, [])

                pool_fns: list[object] = []
                finish_flags_pool: list[bool] = []
                tail_chunks_pool: list[int] = []
                pool_lock = threading.Lock()
                prev_omp = os.environ.get("OMP_NUM_THREADS")
                torch_mod = sys.modules.get("torch")
                prev_torch_threads = torch_mod.get_num_threads() if torch_mod is not None and hasattr(torch_mod, "get_num_threads") else None
                prev_gen, prev_tp = match._WORKER_CAND_GEN, match._WORKER_TWO_PHASE

                class _ImmediateAsync:
                    def __init__(self, result):
                        self._result = result

                    def ready(self) -> bool:
                        return True

                    def get(self):
                        return self._result

                class _SpyPool:
                    def map(self, fn, tasks, chunksize=1):
                        with pool_lock:
                            pool_fns.append(fn)
                            return [fn(t) for t in tasks]

                    def map_async(self, fn, tasks, chunksize=1):
                        return _ImmediateAsync(self.map(fn, tasks, chunksize=chunksize))

                    def close(self):
                        pass

                    def terminate(self):
                        pass

                    def join(self):
                        pass

                class _SpyCtx:
                    def Pool(self, processes, initializer=None, initargs=()):
                        if initializer is not None:
                            initializer(*initargs)
                        return _SpyPool()

                def _spy_finish_pool(self_fm, plan, lex_by_task=None, dense_hits=None):
                    finish_flags_pool.append(bool(plan.get("two_phase", True)))
                    return orig_finish(self_fm, plan, lex_by_task=lex_by_task, dense_hits=dense_hits)

                def _spy_tail_pool(self_fm, sanitized_items, task_of_ukey, lex_by_task, dense_hits):
                    tail_chunks_pool.append(len(finish_flags_pool) - 1)
                    return orig_tail(self_fm, sanitized_items, task_of_ukey, lex_by_task, dense_hits)

                try:
                    with (
                        mock.patch.object(match, "_can_use_fork", return_value=False),
                        mock.patch.object(match.mp, "get_context", return_value=_SpyCtx()),
                        mock.patch.object(match.FunderMatcher, "_finish_candidate_plan_unique", _spy_finish_pool),
                        mock.patch.object(match.FunderMatcher, "_resolve_tail_deficits", _spy_tail_pool),
                    ):
                        rows_multi_pool = _run_cli("multi_pool.jsonl", chunk_size=1, workers=2)
                finally:
                    match._WORKER_CAND_GEN = prev_gen
                    match._WORKER_TWO_PHASE = prev_tp
                    if prev_omp is None:
                        os.environ.pop("OMP_NUM_THREADS", None)
                    else:
                        os.environ["OMP_NUM_THREADS"] = prev_omp
                    if prev_torch_threads is not None:
                        torch_mod.set_num_threads(prev_torch_threads)

                self.assertEqual(rows_multi_pool, rows_single)
                self.assertEqual(finish_flags_pool, [True, False, False])
                self.assertEqual(tail_chunks_pool, [0])
                self.assertEqual(
                    pool_fns,
                    [match._run_lex_worker, match._run_lex_full_worker, match._run_lex_full_worker],
                )

                rows_multi_real_w2 = _run_cli("multi_real_w2.jsonl", chunk_size=1, workers=2)
                self.assertEqual(rows_multi_real_w2, rows_single)


if __name__ == "__main__":
    unittest.main()
