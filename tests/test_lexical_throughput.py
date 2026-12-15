"""Throughput and bit-exact parity tests for lexical screening, two-phase candidates, and Stage 1 caching."""
from __future__ import annotations

import argparse
import gzip
import inspect
import json
import os
import pickle
import re
import tempfile
import threading
import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from funder_set_point import candidates as candidates_mod
from funder_set_point import data_loader, stage1_retriever
from funder_set_point.candidates import FunderCandidateGenerator, _ranges, segments
from funder_set_point.data_loader import (
    MODES,
    ModeIsolatedCandidateGenerator,
    load_all_blocked_fundref_ids,
    sanitize_record_for_mode,
)
from funder_set_point.records import resolve_ror


def _write_gz_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as gz:
        for row in rows:
            gz.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: str, obj: object) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _make_rich_synthetic_dataset(root_dir: str) -> None:
    ror_rows = [
        {
            "ror_id": "https://ror.org/021nxhr62",
            "status": "active",
            "name": "National Science Foundation",
            "acronyms": ["NSF", "SHARED"],
            "labels": [{"v": "Fondation nationale pour la science", "lang": "fr"}],
            "aliases": ["U.S. National Science Foundation"],
            "places": [{"city": "Alexandria", "region": "Virginia", "country": "United States", "cc": "US"}],
            "types": ["funder", "government"],
            "fundref_ids": ["100000001"],
            "relations": {
                "parent": [{"id": "https://ror.org/00parent1", "name": "United States Federal Government"}],
                "child": [{"id": "https://ror.org/00child01", "name": "Directorate for Computer Science"}],
                "related": [],
                "predecessor": [],
                "successor": [],
            },
        },
        {
            "ror_id": "https://ror.org/00parent1",
            "status": "active",
            "name": "United States Federal Government",
            "acronyms": ["USFG"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Washington", "region": "District of Columbia", "country": "United States", "cc": "US"}],
            "types": ["government"],
            "fundref_ids": [],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/00child01",
            "status": "active",
            "name": "Directorate for Computer Science",
            "acronyms": ["DCS"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Alexandria", "region": "Virginia", "country": "United States", "cc": "US"}],
            "types": ["funder"],
            "fundref_ids": [],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/04kp2b655",
            "status": "active",
            "name": "University of Brighton",
            "acronyms": ["SHARED"],
            "labels": [],
            "aliases": ["Brighton University"],
            "places": [{"city": "Brighton", "region": "England", "country": "United Kingdom", "cc": "GB"}],
            "types": ["education"],
            "fundref_ids": [],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/029chgv08",
            "status": "active",
            "name": "Wellcome Trust",
            "acronyms": ["WT", "SHARED"],
            "labels": [],
            "aliases": ["Medical Research Charity"],
            "places": [{"city": "London", "region": "England", "country": "United Kingdom", "cc": "GB"}],
            "types": ["funder", "nonprofit"],
            "fundref_ids": ["100010269"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/034k14f91",
            "status": "active",
            "name": "Natural Science Foundation of Guangdong Province",
            "acronyms": ["GDNSF", "SHARED"],
            "labels": [{"v": "广东省自然科学基金", "lang": "zh"}],
            "aliases": [],
            "places": [{"city": "Guangzhou", "region": "Guangdong", "country": "China", "cc": "CN"}],
            "types": ["funder"],
            "fundref_ids": ["501100004826"],
            "relations": {
                "parent": [{"id": "https://ror.org/027s68j25", "name": "Ministry of Science and Technology"}],
                "child": [],
                "related": [],
                "predecessor": [],
                "successor": [],
            },
        },
        {
            "ror_id": "https://ror.org/027s68j25",
            "status": "active",
            "name": "Ministry of Science and Technology",
            "acronyms": ["MOST", "SHARED"],
            "labels": [],
            "aliases": ["Medical Research Charity"],
            "places": [{"city": "Beijing", "region": "Beijing", "country": "China", "cc": "CN"}],
            "types": ["government", "funder"],
            "fundref_ids": ["501100002855"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/01h0zpd94",
            "status": "active",
            "name": "National Natural Science Foundation of China",
            "acronyms": ["NSFC", "SHARED"],
            "labels": [{"v": "国家自然科学基金委员会", "lang": "zh"}],
            "aliases": [],
            "places": [{"city": "Beijing", "region": "Beijing", "country": "China", "cc": "CN"}],
            "types": ["funder", "government"],
            "fundref_ids": ["501100001809", "501100004826"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/0venue001",
            "status": "active",
            "name": "Alderbrook Polytechnic",
            "acronyms": ["APOLY"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Alderbrook", "region": "Oregon", "country": "United States", "cc": "US"}],
            "types": ["education"],
            "fundref_ids": [],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/0venue002",
            "status": "active",
            "name": "Kestrel Observatory Fund",
            "acronyms": ["KOF"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Kestrel", "region": "Alberta", "country": "Canada", "cc": "CA"}],
            "types": ["funder"],
            "fundref_ids": [],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/0venue003",
            "status": "active",
            "name": "Larkspur Academy",
            "acronyms": ["LARK"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Larkspur", "region": "Colorado", "country": "United States", "cc": "US"}],
            "types": ["education"],
            "fundref_ids": [],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/0venue004",
            "status": "active",
            "name": "Bramblewood Commercial Press",
            "acronyms": ["BCP"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Bramblewood", "region": "Wales", "country": "United Kingdom", "cc": "GB"}],
            "types": ["company"],
            "fundref_ids": [],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/0stmt0001",
            "status": "active",
            "name": "Cinderfall Foundation",
            "acronyms": ["CFF"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Zurich", "region": "Zurich", "country": "Switzerland", "cc": "CH"}],
            "types": ["funder"],
            "fundref_ids": [],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/0stmt0002",
            "status": "active",
            "name": "Solstice Endowment",
            "acronyms": ["SOL"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Oslo", "region": "Oslo", "country": "Norway", "cc": "NO"}],
            "types": ["funder"],
            "fundref_ids": [],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/0schem001",
            "status": "active",
            "name": "Meridian Fellowship Board",
            "acronyms": ["MFB"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Dublin", "region": "Leinster", "country": "Ireland", "cc": "IE"}],
            "types": ["funder"],
            "fundref_ids": [],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/0schem002",
            "status": "active",
            "name": "Horizon Catalyst Council",
            "acronyms": ["HCC"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Brussels", "region": "Brussels", "country": "Belgium", "cc": "BE"}],
            "types": ["funder"],
            "fundref_ids": [],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
    ]

    for i in range(80):
        ror_rows.append(
            {
                "ror_id": f"https://ror.org/09fill{i:03d}",
                "status": "active",
                "name": f"Filler Research Organization {i:03d} Ztoken{i:03d}",
                "acronyms": [f"FRO{i:02d}"],
                "labels": [],
                "aliases": [],
                "places": [{"city": "Boston", "region": "Massachusetts", "country": "United States", "cc": "US"}],
                "types": ["funder"],
                "fundref_ids": [],
                "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
            }
        )

    ror_dir = os.path.join(root_dir, "data", "ror_records")
    _write_gz_jsonl(os.path.join(ror_dir, "records.jsonl.gz"), ror_rows)
    _write_json(
        os.path.join(ror_dir, "withdrawn.json"),
        {
            "https://ror.org/0withdr01": "https://ror.org/021nxhr62",
            "https://ror.org/0withdr02": "https://ror.org/0schem002",
            "https://ror.org/0withdead": None,
        },
    )
    _write_json(
        os.path.join(ror_dir, "fundref_to_ror.json"),
        {
            "100000001": ["https://ror.org/021nxhr62"],
            "100010269": ["https://ror.org/029chgv08"],
            "501100004826": ["https://ror.org/034k14f91", "https://ror.org/01h0zpd94"],
        },
    )
    _write_json(os.path.join(ror_dir, "isni_to_ror.json"), {})
    _write_json(os.path.join(ror_dir, "grid_to_ror.json"), {})
    _write_json(os.path.join(ror_dir, "openalex_funder_to_ror.json"), {})

    lookups_dir = os.path.join(root_dir, "data", "lookups")
    _write_json(
        os.path.join(lookups_dir, "china_provincial_nsf_ror_review.json"),
        {
            "nsfc_01h0zpd94_fundref_cleanup_list": [
                {"fundref_id": "501100004826", "remove_from_01h0zpd94": True}
            ]
        },
    )
    _write_json(
        os.path.join(lookups_dir, "ambiguous_funder_names_ror.json"),
        {
            "ambiguous_names": {
                "MEC": {"distinct_ror_ids": ["https://ror.org/029chgv08", "https://ror.org/027s68j25"]},
                "M.E.C.": {"distinct_ror_ids": ["https://ror.org/029chgv08"]},
                "Ministerio de Educación y Ciencia": {"distinct_ror_ids": ["https://ror.org/029chgv08"]},
            }
        },
    )
    _write_json(
        os.path.join(lookups_dir, "scheme_to_ror_candidates.json"),
        {
            "schemes": {
                "special meridian program": [
                    "https://ror.org/0schem001",
                    "https://ror.org/0withdr02",
                    "https://ror.org/0withdead",
                    "https://ror.org/01h0zpd94",
                ],
                "qzxone; qzxtwo; qzxthree": [
                    "https://ror.org/0schem001",
                    "https://ror.org/0withdr02",
                    "https://ror.org/0stmt0002",
                    "https://ror.org/0venue002",
                ],
            }
        },
    )
    _write_json(os.path.join(lookups_dir, "nih_ic_to_ror.json"), {})
    _write_json(os.path.join(lookups_dir, "ukri_council_to_ror.json"), {})


def _reference_screen_searchsorted(gen: FunderCandidateGenerator, wins, gather_df: int = 25000):
    ids = [[gen.vocab[w] for w in T if w in gen.vocab] for T in wins]
    u = np.fromiter((x for i in ids for x in i), np.int64)
    if not len(u):
        return {}
    j = np.repeat(np.arange(len(ids)), [len(i) for i in ids])
    num = gen.pre_start[u + 1] - gen.pre_start[u]
    v = gen.pre_var[_ranges(gen.pre_start[u], num)]
    if not len(v):
        return {}
    win = np.repeat(j, num)
    length = gen.var_len[v]
    tok = gen.var_tok[_ranges(gen.var_start[v], length)]
    pair = np.repeat(np.arange(len(v)), length)
    keys = np.sort(j * len(gen.vocab) + u)
    key = win[pair] * len(gen.vocab) + tok
    hit = keys[np.minimum(np.searchsorted(keys, key), len(keys) - 1)] == key
    p, t = pair[hit], tok[hit]
    got = np.bincount(p, weights=gen.idf_of[t], minlength=len(v))
    gathered = np.bincount(p, weights=gen.df[t] <= gather_df, minlength=len(v)) > 0
    keep = gathered & (got >= gen.cut[v])
    return dict.fromkeys(zip(win[keep].tolist(), v[keep].tolist()))


def _reference_search_text(gen: FunderCandidateGenerator, s, context_ccs=frozenset(), k: int = 32):
    if not s or not str(s).strip():
        return []
    s = str(s).strip()
    scores = defaultdict(float)

    low = gen.tok.fold(s).lower()
    segs = segments(s)
    lookup_segs = list(
        dict.fromkeys(
            v
            for seg in segs
            for v in ([seg, re.sub(r"\s*\([^)]*\)", "", seg).strip()] if "(" in seg else [seg])
            if v
        )
    )

    for seg in lookup_segs:
        nv = " ".join(re.findall(r"[^\W_]+", gen.tok.fold(seg).lower()))
        if not nv:
            continue
        ex_ns = gen.exact_norm.get(nv)
        if ex_ns:
            ranked_ex = sorted(
                ex_ns,
                key=lambda n: (
                    -int(any(p in low for p in gen.places[n])),
                    -int(bool(gen.cc_of[n] & context_ccs)),
                    -int(gen.is_funder_or_gov[n]),
                    gen._tie(s, n),
                ),
            )
            for n in ranked_ex[:16]:
                place_hit = any(p in low for p in gen.places[n]) or bool(gen.cc_of[n] & context_ccs)
                bonus = 0.25 * place_hit + 0.12 * gen.is_funder_or_gov[n]
                scores[n] = max(scores[n], 1.35 + bonus)
        for rid in gen.variant_to_rors.get(nv, ())[:16]:
            n = gen.idx_by_id.get(rid)
            if n is not None:
                place_hit = any(p in low for p in gen.places[n]) or bool(gen.cc_of[n] & context_ccs)
                bonus = 0.25 * place_hit + 0.12 * gen.is_funder_or_gov[n]
                scores[n] = max(scores[n], 1.30 + bonus)
        for rid in gen.scheme_to_rors.get(nv, ())[:8]:
            n = gen.idx_by_id.get(rid)
            if n is not None:
                scores[n] = max(scores[n], 0.95)

    wins = [set(gen.tok.tokens(win)) for win in segs]
    for j, vi in _reference_screen_searchsorted(gen, wins):
        T = wins[j]
        n, t = gen.variants[vi]
        tot = sum(gen.idf.get(w, 0) for w in t)
        if tot <= 0:
            continue
        got = sum(gen.idf.get(w, 0) for w in t if w in T)
        if got < 4.2:
            continue
        cov = got / tot + 0.25 * (got >= tot - 1e-9)
        if cov >= 0.5:
            place_hit = any(p in low for p in gen.places[n]) or bool(gen.cc_of[n] & context_ccs)
            sc = cov + 0.15 * place_hit + 0.08 * gen.is_funder_or_gov[n]
            if sc > scores[n]:
                scores[n] = sc

    raw_toks = set(re.findall(r"[A-Za-z][A-Za-z0-9&\-]{1,11}", s))
    raw_toks |= {p for t in list(raw_toks) if "-" in t for p in t.split("-") if len(p) >= 2}
    raw_toks |= {d.replace(".", "") for d in re.findall(r"\b(?:[A-Z]\.){2,8}", s)}
    short_input = len(s.split()) <= 5

    for w in raw_toks:
        cand_ns = set()
        if w in gen.acr and any(c.isupper() for c in w):
            cand_ns |= gen.acr[w]
        elif short_input and len(w) >= 3 and w.lower() in gen.acr_lower:
            cand_ns |= gen.acr_lower[w.lower()]
        if not cand_ns:
            continue
        ranked_acr = sorted(
            cand_ns,
            key=lambda n: (
                -int(bool(gen.cc_of[n] & context_ccs)),
                -int(any(p in low for p in gen.places[n])),
                -int(gen.is_funder_or_gov[n]),
                gen._tie(s, n),
            ),
        )
        for rank_i, n in enumerate(ranked_acr[:14]):
            base = 0.88 if rank_i < 4 else 0.62
            sc = base + 0.15 * bool(gen.cc_of[n] & context_ccs) + 0.10 * gen.is_funder_or_gov[n]
            if sc > scores[n]:
                scores[n] = sc

    ranked = sorted(((-sc, gen._tie(s, n), n) for n, sc in scores.items()))
    return [gen.records[n]["ror_id"] for _, _, n in ranked[:k]]


def _run_two_phase_merge(
    cand_gen: ModeIsolatedCandidateGenerator,
    record: dict,
    focal_idx: int,
    mode: str,
    dense_ror_ids: list[str],
    dense_k: int = 32,
    cap: int = 48,
    seed: int = 1363,
) -> tuple[list[str], str, bool]:
    san_rec, san_idx = sanitize_record_for_mode(record, focal_idx, mode, cand_gen.blocked_fundrefs)
    head_ids = cand_gen.generate_lexical_and_heuristic_candidates(
        san_rec,
        san_idx,
        mode,
        cap=cap,
        sanitized=(san_rec, san_idx),
        phase="head",
    )

    dense_seen: set[str] = set()
    dense_limit = min(max(0, dense_k), cap)
    for rid in dense_ror_ids or ():
        if len(dense_seen) >= dense_limit:
            break
        rr = resolve_ror(rid, cand_gen.active_ids, cand_gen.withdrawn)
        if rr and rr not in dense_seen:
            dense_seen.add(rr)

    novel_in_head = sum(1 for rid in head_ids if rid not in dense_seen)
    ran_tail = False
    if len(dense_seen) + novel_in_head < cap and len(head_ids) < cap:
        ran_tail = True
        lex_ids = cand_gen.generate_lexical_and_heuristic_candidates(
            san_rec,
            san_idx,
            mode,
            cap=cap,
            sanitized=(san_rec, san_idx),
            exclude_resolved_ids=dense_seen,
            needed_new=cap - len(dense_seen),
            phase="tail",
            seed_ordered=head_ids,
        )
    else:
        lex_ids = head_ids

    merged, q_text = cand_gen.merge_and_shuffle_candidates(
        san_rec,
        san_idx,
        mode,
        dense_ror_ids=dense_ror_ids,
        dense_k=dense_k,
        cap=cap,
        seed=seed,
        shuffle=True,
        sanitized=(san_rec, san_idx),
        lex_ror_ids=lex_ids,
    )
    return merged, q_text, ran_tail


class TestLexicalThroughput(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        _make_rich_synthetic_dataset(self.root)
        self.blocked = load_all_blocked_fundref_ids(self.root)
        self.cand_gen = ModeIsolatedCandidateGenerator(self.root, blocked_fundrefs=self.blocked)
        self.gen = self.cand_gen.gen

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_screen_equivalence_across_window_counts_and_exception_cleanup(self) -> None:
        # Build token windows spanning 0, 1, 32, 64 (bit 63), and >64 (searchsorted fallback).
        sample_names = [r["name"] for r in self.gen.records[:80]]
        all_wins = [set(self.gen.tok.tokens(name)) for name in sample_names]

        self.assertNotIn("window_bits", inspect.signature(self.gen._screen).parameters)
        self.assertFalse(hasattr(self.gen, "_window_bits"))
        self.assertFalse(hasattr(self.gen, "_bit_flags"))

        for n_wins in (0, 1, 32, 64, 65, 80):
            wins = all_wins[:n_wins]
            got = self.gen._screen(wins)
            expected = _reference_screen_searchsorted(self.gen, wins)
            self.assertEqual(got, expected, f"_screen mismatch at n_wins={n_wins}")
            buf = getattr(self.gen._tls, "window_bits", None)
            if n_wins >= 1:
                self.assertIsNotNone(buf)
                self.assertTrue(np.all(buf == 0), f"Dirty tls.window_bits after n_wins={n_wins}")
            if n_wins >= 64:
                self.assertTrue(any(w_idx == 63 for w_idx in (j for j, _ in got)), "Window index 63 must match")
            if n_wins >= 65:
                self.assertTrue(any(w_idx == 64 for w_idx in (j for j, _ in got)), "Window index 64 must match")

        # Trigger an exception after bitwise_or.at has written non-zero bits into tls.window_bits.
        class _ExplodingFlags:
            def __init__(self, real_flags: np.ndarray):
                self._real = real_flags
                self.calls = 0

            def __getitem__(self, item):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("injected mid-screen failure")
                return self._real[item]

        with mock.patch.object(candidates_mod, "_BIT_FLAGS", _ExplodingFlags(candidates_mod._BIT_FLAGS)):
            with self.assertRaisesRegex(RuntimeError, "injected mid-screen failure"):
                self.gen._screen(all_wins[:16])
            self.assertTrue(np.all(self.gen._tls.window_bits == 0), "tls.window_bits must be zeroed in finally")

        # Subsequent queries remain bit-exact after mid-screen failure.
        self.assertEqual(self.gen._screen(all_wins[:16]), _reference_screen_searchsorted(self.gen, all_wins[:16]))

        # Pickling excludes thread-local scratch state and restores it cleanly on unpickle.
        state = self.gen.__getstate__()
        self.assertNotIn("_tls", state)
        self.assertNotIn("_window_bits", state)
        self.assertNotIn("_bit_flags", state)
        restored = pickle.loads(pickle.dumps(self.gen))
        self.assertIsInstance(restored._tls, threading.local)
        self.assertIsNone(getattr(restored._tls, "window_bits", None))
        self.assertEqual(
            restored.search_text("National Science Foundation", k=16),
            self.gen.search_text("National Science Foundation", k=16),
        )
        self.assertEqual(restored._tls.window_bits.shape, (len(restored.vocab),))
        self.assertEqual(restored._tls.window_bits.dtype, np.uint64)
        self.assertTrue(np.all(restored._tls.window_bits == 0))

    def test_var_tot_neumaier_parity_and_search_text_reference_equivalence(self) -> None:
        # Exact IEEE-754 float64 bit equality between precomputed var_tot and Python sum().
        ref_var_tot = np.array(
            [sum(self.gen.idf.get(w, 0) for w in t) for _, t in self.gen.variants],
            dtype=np.float64,
        )
        self.assertTrue(np.array_equal(self.gen.var_tot, ref_var_tot))

        # Construct a 1-ULP permutation sensitivity case where naive left-to-right float addition
        # diverges across token orders while Python 3.12 Neumaier sum() stays order-invariant.
        vals = [1e16, 1.0, 1.0, -1e16, 0.3, 0.7]
        naive_fwd = 0.0
        for x in vals:
            naive_fwd += x
        naive_rev = 0.0
        for x in reversed(vals):
            naive_rev += x
        self.assertNotEqual(naive_fwd, naive_rev)
        self.assertEqual(sum(vals), sum(reversed(vals)))

        # Verify search_text matches the unoptimized reference across diverse query shapes.
        queries = [
            ("National Science Foundation", frozenset()),
            ("National Science Foundation", frozenset({"US"})),
            ("Medical Research Charity", frozenset()),
            ("Medical Research Charity", frozenset({"CN"})),
            ("Medical Research Charity (London)", frozenset()),
            ("M.E.C. (Spain)", frozenset()),
            ("Ministerio de Educación y Ciencia (Spain)", frozenset()),
            ("广东省自然科学基金", frozenset({"CN"})),
            ("NSF", frozenset({"US"})),
            ("N.S.F.", frozenset({"US"})),
            ("SHARED", frozenset({"GB"})),
            ("shared", frozenset()),
            ("APOLY-KOF", frozenset({"US", "CA"})),
            ("Special Meridian Program", frozenset()),
            ("Filler Research Organization 015 Ztoken015 ; Filler Research Organization 025 Ztoken025", frozenset()),
            (" ; ".join(f"Filler Research Organization {i:03d} Ztoken{i:03d}" for i in range(72)), frozenset()),
        ]
        for query, ccs in queries:
            got = self.gen.search_text(query, context_ccs=ccs, k=34)
            expected = _reference_search_text(self.gen, query, context_ccs=ccs, k=34)
            self.assertEqual(got, expected, f"search_text mismatch for query={query!r}, ccs={ccs}")

    def test_two_phase_bit_exact_across_modes_overlaps_and_deficits(self) -> None:
        all_fillers = [f"https://ror.org/09fill{i:03d}" for i in range(80)]

        # Rich record with primary hits, parent/child relations, scheme, funding statement, venue, and withdrawn/blocked IDs.
        deficit_record = {
            "record_id": "work:deficit",
            "funding_statement": (
                "We acknowledge support from Cinderfall Foundation and Solstice Endowment "
                "alongside Filler Research Organization 070 Ztoken070."
            ),
            "assertions": [
                {
                    "assertion_idx": 0,
                    "funder_name": "National Science Foundation ; Directorate for Computer Science",
                    "asserted_funder_ids": [
                        {"type": "ror", "id": "https://ror.org/0withdr01", "asserted_by": "publisher"},
                        {"type": "fundref", "id": "501100004826", "asserted_by": "publisher"},
                    ],
                    "funding_scheme": ["Special Meridian Program", "Qzxone; Qzxtwo; Qzxthree"],
                    "award_ids": ["DMS-12345"],
                    "award_title": ["uob collaborative grant"],
                },
                {
                    "assertion_idx": 1,
                    "funder_name": "Wellcome Trust",
                    "asserted_funder_ids": [
                        {"type": "fundref", "id": "100010269", "asserted_by": "publisher"},
                        {"type": "fundref", "id": "501100004826", "asserted_by": "publisher"},
                    ],
                    "funding_scheme": [],
                    "award_ids": [],
                    "award_title": [],
                },
            ],
            "work_context": {
                "affiliation_countries": ["US", "GB"],
                "affiliation_rors": ["https://ror.org/04kp2b655", "https://ror.org/0withdr01"],
                "affiliation_strings": ["University of Brighton"],
                "venue": "alderbrook kestrel larkspur bramblewood",
                "title": "Two-phase parity check",
            },
        }

        # Non-deficit record whose primary_hits + subparts already yield >30 distinct lexical hits.
        rich_head_record = {
            "record_id": "work:rich_head",
            "funding_statement": "Supported by Cinderfall Foundation and Solstice Endowment.",
            "assertions": [
                {
                    "assertion_idx": 0,
                    "funder_name": " ; ".join(
                        f"Filler Research Organization {i:03d} Ztoken{i:03d}" for i in range(40, 62)
                    ),
                    "asserted_funder_ids": [],
                    "funding_scheme": ["Special Meridian Program"],
                    "award_ids": [],
                    "award_title": [
                        " ; ".join(
                            f"Filler Research Organization {i:03d} Ztoken{i:03d}" for i in range(62, 72)
                        )
                    ],
                }
            ],
            "work_context": {
                "affiliation_countries": ["US"],
                "affiliation_rors": ["https://ror.org/04kp2b655"],
                "venue": "alderbrook kestrel larkspur",
                "title": "Non-deficit parity check",
            },
        }

        for rec_tag, record in (("deficit", deficit_record), ("rich_head", rich_head_record)):
            for mode in MODES:
                san_rec, san_idx = sanitize_record_for_mode(record, 0, mode, self.blocked)
                full_unrestricted = self.cand_gen.generate_lexical_and_heuristic_candidates(
                    san_rec,
                    san_idx,
                    mode,
                    cap=48,
                    sanitized=(san_rec, san_idx),
                    phase="full",
                )
                for overlap in (0, 16, 32):
                    overlap_ids = full_unrestricted[:overlap]
                    # Inject a withdrawn ID into dense_hits to exercise withdrawn resolution in overlap counting.
                    non_overlap = [r for r in all_fillers if r not in set(full_unrestricted)]
                    dense_hits = list(overlap_ids)
                    if overlap == 16:
                        dense_hits.append("https://ror.org/0withdr01")
                    dense_hits.extend(non_overlap)
                    dense_hits = dense_hits[:32]

                    ref_early, ref_q = self.cand_gen.merge_and_shuffle_candidates(
                        record,
                        0,
                        mode,
                        dense_ror_ids=dense_hits,
                        dense_k=32,
                        cap=48,
                        seed=1363,
                        shuffle=True,
                        lex_ror_ids=None,
                    )
                    ref_full, _ = self.cand_gen.merge_and_shuffle_candidates(
                        record,
                        0,
                        mode,
                        dense_ror_ids=dense_hits,
                        dense_k=32,
                        cap=48,
                        seed=1363,
                        shuffle=True,
                        lex_ror_ids=full_unrestricted,
                    )
                    two_phase, tp_q, ran_tail = _run_two_phase_merge(
                        self.cand_gen,
                        record,
                        0,
                        mode,
                        dense_ror_ids=dense_hits,
                        dense_k=32,
                        cap=48,
                        seed=1363,
                    )
                    self.assertEqual(tp_q, ref_q)
                    self.assertEqual(
                        two_phase,
                        ref_early,
                        f"Two-phase != full(early) for {rec_tag}, mode={mode}, overlap={overlap}",
                    )
                    self.assertEqual(
                        two_phase,
                        ref_full,
                        f"Two-phase != full(unrestricted) for {rec_tag}, mode={mode}, overlap={overlap}",
                    )
                    if rec_tag == "rich_head" and overlap == 0:
                        self.assertFalse(ran_tail, f"rich_head with 0 overlap should skip tail in mode={mode}")
                    if rec_tag == "deficit" and mode == "statement_and_assertions":
                        self.assertTrue(ran_tail)
                        self.assertIn("https://ror.org/0stmt0001", two_phase)
                        self.assertIn("https://ror.org/0schem001", two_phase)
                    if rec_tag == "deficit" and mode == "funder_and_award":
                        self.assertIn("https://ror.org/0schem001", two_phase)
                        self.assertIn("https://ror.org/0schem002", two_phase)
                        self.assertNotIn("https://ror.org/0stmt0001", two_phase)
                    if rec_tag == "deficit" and mode == "work_metadata":
                        self.assertIn("https://ror.org/0venue001", two_phase)
                        self.assertNotIn("https://ror.org/0venue004", two_phase)

    def test_head_skips_tail_and_venue_inner_outer_early_exit(self) -> None:
        self.assertIn("qzxone qzxtwo qzxthree", self.gen.scheme_to_rors)
        # Two semicolons inside scheme prevent segments() from forming the full scheme key in head,
        # isolating data_loader's scheme_to_rors fallback to phase in ("full", "tail").
        record = {
            "record_id": "work:venue_break",
            "funding_statement": None,
            "assertions": [
                {
                    "assertion_idx": 0,
                    "funder_name": "ZzzNoDirectNameMatchQxz",
                    "funding_scheme": ["Qzxone; Qzxtwo; Qzxthree"],
                }
            ],
            "work_context": {
                "venue": "alderbrook kestrel larkspur bramblewood",
            },
        }
        dense_seen = {f"https://ror.org/09fill{i:03d}" for i in range(47)}

        seen_calls: list[str] = []
        orig_search = self.gen.search_text

        def _spy_search(s, *args, **kwargs):
            seen_calls.append(str(s))
            return orig_search(s, *args, **kwargs)

        try:
            self.gen.search_text = _spy_search

            # phase="head" skips venue searches and data_loader scheme_to_rors fallback.
            head_ids = self.cand_gen.generate_lexical_and_heuristic_candidates(
                record, 0, "work_metadata", cap=48, phase="head"
            )
            self.assertEqual(head_ids, [])
            self.assertEqual(seen_calls, ["ZzzNoDirectNameMatchQxz ; Qzxone; Qzxtwo; Qzxthree"])

            # With needed_new=1, venue_queries stops immediately after the first venue query satisfies needed_new.
            seen_calls.clear()
            tail_ids = self.cand_gen.generate_lexical_and_heuristic_candidates(
                record,
                0,
                "work_metadata",
                cap=48,
                exclude_resolved_ids=dense_seen,
                needed_new=1,
                phase="tail",
                seed_ordered=head_ids,
            )
            self.assertEqual(len(tail_ids), 1)
            self.assertEqual(len(seen_calls), 1, f"Expected 1 venue search_text call, got {seen_calls}")
            self.assertNotIn("https://ror.org/0schem001", tail_ids)

            # In Mode 2 (no venue), phase="tail" runs scheme_to_rors and stops early at needed_new=2.
            seen_calls.clear()
            mode2_head = self.cand_gen.generate_lexical_and_heuristic_candidates(
                record, 0, "funder_and_award", cap=48, phase="head"
            )
            self.assertEqual(mode2_head, [])
            mode2_tail = self.cand_gen.generate_lexical_and_heuristic_candidates(
                record,
                0,
                "funder_and_award",
                cap=48,
                exclude_resolved_ids=dense_seen,
                needed_new=2,
                phase="tail",
                seed_ordered=mode2_head,
            )
            self.assertEqual(mode2_tail, ["https://ror.org/0schem001", "https://ror.org/0schem002"])
        finally:
            self.gen.search_text = orig_search

        # Backward compatibility of generate_candidates() and invalid phase check.
        dict_rows = self.gen.generate_candidates(
            {"assertions": [{"funder_name": "National Science Foundation"}]}, 0, cap=10
        )
        id_rows = self.gen.generate_candidate_ids(
            {"assertions": [{"funder_name": "National Science Foundation"}]},
            0,
            cap=10,
            include_existing_label_hints=True,
        )
        self.assertEqual([r["ror_id"] for r in dict_rows], id_rows)
        with self.assertRaises(ValueError):
            self.gen.generate_candidate_ids(record, 0, phase="bogus")
        with self.assertRaises(ValueError):
            self.cand_gen.generate_lexical_and_heuristic_candidates(record, 0, "funder_string", phase="bogus")

    def test_stage1_cand_worker_no_double_lex_and_parity(self) -> None:
        work = {
            "record_id": "w_s1",
            "funding_statement": "Supported by Cinderfall Foundation and Solstice Endowment.",
            "assertions": [
                {
                    "assertion_idx": 0,
                    "funder_name": "National Science Foundation",
                    "funding_scheme": ["Special Meridian Program"],
                    "award_ids": [],
                    "award_title": [],
                    "asserted_funder_ids": [],
                }
            ],
            "work_context": {
                "affiliation_countries": ["US"],
                "affiliation_rors": ["https://ror.org/04kp2b655"],
                "venue": "alderbrook kestrel",
            },
        }
        dense_64 = [f"https://ror.org/09fill{i:03d}" for i in range(64)]

        orig_gen_lex = self.cand_gen.generate_lexical_and_heuristic_candidates
        call_count = 0

        def _counting_lex(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_gen_lex(*args, **kwargs)

        try:
            self.cand_gen.generate_lexical_and_heuristic_candidates = _counting_lex
            stage1_retriever._WORKER_CTX["cand_gen"] = self.cand_gen
            stage1_retriever._WORKER_CTX["works_by_id"] = {"w_s1": work}

            for mode in ("funder_string", "funder_and_award", "work_metadata", "statement_and_assertions"):
                # Eval split (compute_lex=True): lexical runs exactly once and merged_48 is bit-exact.
                stage1_retriever._WORKER_CTX["compute_lex"] = True
                call_count = 0
                lex_w, merged_w, q_w = stage1_retriever._cand_worker_task(
                    (work, 0, mode, dense_64, 32, 48, 1363)
                )
                self.assertEqual(call_count, 1, f"_cand_worker_task ran lexical {call_count} times")

                call_count = 0
                lex_f, merged_f, q_f = stage1_retriever._cand_fork_task(
                    ("w_s1", 0, mode, dense_64, 32, 48, 1363, True)
                )
                self.assertEqual(call_count, 1, f"_cand_fork_task ran lexical {call_count} times")

                ref_merged, ref_q = self.cand_gen.merge_and_shuffle_candidates(
                    work, 0, mode, dense_ror_ids=dense_64, dense_k=32, cap=48, seed=1363, shuffle=True
                )
                self.assertEqual(lex_w, lex_f)
                self.assertEqual(merged_w, ref_merged)
                self.assertEqual(merged_f, ref_merged)
                self.assertEqual(q_w, ref_q)
                self.assertEqual(q_f, ref_q)

                # Train split (compute_lex=False): lex_48 is [] but merged_48 still runs lexical merge.
                stage1_retriever._WORKER_CTX["compute_lex"] = False
                call_count = 0
                lex_tr_w, merged_tr_w, _ = stage1_retriever._cand_worker_task(
                    (work, 0, mode, dense_64, 32, 48, 1363)
                )
                self.assertEqual(lex_tr_w, [])
                self.assertEqual(call_count, 1)
                self.assertEqual(merged_tr_w, ref_merged)

                call_count = 0
                lex_tr_f, merged_tr_f, _ = stage1_retriever._cand_fork_task(
                    ("w_s1", 0, mode, dense_64, 32, 48, 1363, False)
                )
                self.assertEqual(lex_tr_f, [])
                self.assertEqual(call_count, 1)
                self.assertEqual(merged_tr_f, ref_merged)
        finally:
            self.cand_gen.generate_lexical_and_heuristic_candidates = orig_gen_lex
            stage1_retriever._WORKER_CTX.clear()

    def test_cache_extra_works_parallel_parity_and_fork_task(self) -> None:
        extra_path = os.path.join(self.root, "extra_works.jsonl.gz")
        extra_rows = [
            {
                "record_id": f"extra_work_{i}",
                "split_origin": "real_mined",
                "funding_statement": "Supported by Cinderfall Foundation and Solstice Endowment.",
                "hard_neg_rors": ["https://ror.org/027s68j25"],
                "assertions": [
                    {
                        "assertion_idx": 0,
                        "funder_name": "National Science Foundation" if i % 2 == 0 else "Wellcome Trust",
                        "funding_scheme": ["Special Meridian Program"],
                        "award_ids": [],
                        "award_title": [],
                        "asserted_funder_ids": [],
                        "is_trainable_focal": True,
                        "ror_labels": {
                            "status": "gold_human",
                            "named_ror_ids": [
                                "https://ror.org/021nxhr62" if i % 2 == 0 else "https://ror.org/029chgv08"
                            ],
                        },
                    }
                ],
                "work_context": {
                    "affiliation_countries": ["US", "GB"],
                    "venue": "alderbrook kestrel",
                },
            }
            for i in range(6)
        ]
        extra_rows.append(
            {
                "record_id": "flat_0",
                "mode": "funder_string",
                "query_text": "[TARGET] name: National Science Foundation",
                "funder_name": "National Science Foundation",
                "gold_ror_ids": ["https://ror.org/021nxhr62"],
                "hard_neg_rors": ["https://ror.org/01h0zpd94"],
                "sample_weight": 1.5,
            }
        )
        _write_gz_jsonl(extra_path, extra_rows)

        dense_pool = [f"https://ror.org/09fill{i:03d}" for i in range(64)]

        def _stub_dense(unique_q, *_a, **_kw):
            return {q: list(dense_pool) for q in unique_q}

        out_single = os.path.join(self.root, "extra_w1.jsonl.gz")
        out_multi = os.path.join(self.root, "extra_w2.jsonl.gz")

        def _make_args(out_path: str, workers: int) -> argparse.Namespace:
            return argparse.Namespace(
                root_dir=self.root,
                model_dir="unused",
                vectors_path="unused",
                extra_works_jsonl=[extra_path],
                out_path=out_path,
                out_candidates_dir=None,
                top_k_dense=64,
                dense_k=32,
                cap=48,
                seed=1363,
                query_max_tokens=384,
                batch_size=16,
                cache_format="jsonl.gz",
                workers=workers,
                device="cpu",
                limit=0,
            )

        res1 = stage1_retriever.run_cache_extra_works(_make_args(out_single, 1), dense_search_fn=_stub_dense)
        res2 = stage1_retriever.run_cache_extra_works(_make_args(out_multi, 2), dense_search_fn=_stub_dense)
        self.assertEqual(res1["rows"], res2["rows"])
        self.assertGreater(res1["rows"], 0)

        rows1 = list(stage1_retriever._iter_jsonl_gz(out_single))
        rows2 = list(stage1_retriever._iter_jsonl_gz(out_multi))
        self.assertEqual(rows1, rows2)

        # Also exercise _extra_cand_fork_task directly so the fork helper is verified on non-Linux hosts.
        items = stage1_retriever._prepare_extra_works_queries([extra_path], self.cand_gen)
        try:
            stage1_retriever._WORKER_CTX["cand_gen"] = self.cand_gen
            stage1_retriever._WORKER_CTX["extra_items"] = items
            merged_fork, hash_fork = stage1_retriever._extra_cand_fork_task((0, dense_pool, 32, 48, 1363))
        finally:
            stage1_retriever._WORKER_CTX.clear()
        self.assertEqual(merged_fork, rows1[0]["merged_cands_48"])
        self.assertEqual(hash_fork, rows1[0]["pool_hash"])

    def test_stage1_train_cpu_mask_deferred_sync_and_fused_adamw_fallback(self) -> None:
        train_rows_path = os.path.join(self.root, "train_rows.jsonl.gz")
        _write_gz_jsonl(
            train_rows_path,
            [
                {
                    "query": "[TARGET] name: National Science Foundation",
                    "pos": "https://ror.org/021nxhr62",
                    "pos_all": ["https://ror.org/021nxhr62", "https://ror.org/029chgv08"],
                    "negs": ["https://ror.org/09fill000", "https://ror.org/09fill001"],
                    "weight": 1.0,
                },
                {
                    "query": "[TARGET] name: Wellcome Trust",
                    "pos": "https://ror.org/029chgv08",
                    "pos_all": ["https://ror.org/029chgv08"],
                    "negs": ["https://ror.org/09fill002", "https://ror.org/09fill003"],
                    "weight": 1.0,
                },
            ],
        )

        class _DummyTok:
            def __call__(self, texts, padding=True, truncation=True, max_length=128, return_tensors="pt"):
                n = len(texts)
                ids = torch.ones((n, 4), dtype=torch.long)
                mask = torch.ones((n, 4), dtype=torch.long)
                return {"input_ids": ids, "attention_mask": mask}

            def save_pretrained(self, _dir):
                pass

        class _DummyHFModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding(8, 8)
                self.config = SimpleNamespace(hidden_size=8, use_cache=True)

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=self.emb(input_ids))

            def save_pretrained(self, save_dir, safe_serialization=True):
                os.makedirs(save_dir, exist_ok=True)
                torch.save(self.state_dict(), os.path.join(save_dir, "weights.pt"))

        class _DummyEncoder(torch.nn.Module):
            def __init__(self, _src, revision=None):
                super().__init__()
                self.m = _DummyHFModel()
                self.tok = _DummyTok()

            def forward(self, input_ids, attention_mask):
                h = self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
                mask = attention_mask.unsqueeze(-1).float()
                return torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1).clamp_min(1.0), dim=-1)

        out_dir = os.path.join(self.root, "stage1_out")
        args = argparse.Namespace(
            root_dir=self.root,
            train_rows=train_rows_path,
            extra_train_rows=None,
            base_train_weight_share=0.55,
            out_dir=out_dir,
            base_model="dummy-base",
            base_revision=None,
            init_model=None,
            query_max_tokens=32,
            record_max_tokens=32,
            batch_size=2,
            negatives=2,
            epochs=1,
            steps_per_epoch=3,
            lr=1e-3,
            weight_decay=0.01,
            temperature=0.05,
            seed=1363,
            gradient_checkpointing=False,
            encode_batch_size=32,
            save_dtype="float16",
            log_every=2,
            device="cpu",
            limit=0,
        )

        # Compare .item() sync counts at log_every=1 vs log_every=3 over 3 steps to verify
        # loss/acc accumulators only sync on logging intervals (4 fewer .item() calls).
        orig_item = torch.Tensor.item

        def _run_and_count_items(log_every: int, subdir: str) -> tuple[dict, int]:
            run_args = argparse.Namespace(**vars(args))
            run_args.log_every = log_every
            run_args.out_dir = os.path.join(self.root, subdir)
            item_calls = 0

            def _counting_item(self_t):
                nonlocal item_calls
                item_calls += 1
                return orig_item(self_t)

            with (
                mock.patch.object(stage1_retriever, "_build_encoder_class", return_value=_DummyEncoder),
                mock.patch("transformers.AutoModel.from_pretrained", side_effect=lambda _d: _DummyHFModel()),
                mock.patch.object(torch.Tensor, "item", _counting_item),
            ):
                res = stage1_retriever.run_train(run_args)
            return res, item_calls

        summary_every1, items_every1 = _run_and_count_items(1, "stage1_out_log1")
        summary, items_every3 = _run_and_count_items(3, "stage1_out")
        self.assertEqual(summary_every1["total_steps"], 3)
        self.assertEqual(summary["total_steps"], 3)
        self.assertEqual(items_every1 - items_every3, 4)
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "ror_vectors.pt")))
        with open(os.path.join(out_dir, "train_log.txt"), encoding="utf-8") as f:
            log_text = f.read()
        self.assertIn("step 3/3", log_text)
        self.assertNotIn("step 1/3", log_text)
        self.assertNotIn("step 2/3", log_text)

        # Verify CUDA fused=True AdamW attempt with clean TypeError fallback.
        fused_attempts: list[dict] = []
        real_adamw = torch.optim.AdamW

        def _fake_adamw(params, **kw):
            fused_attempts.append(dict(kw))
            if kw.get("fused"):
                raise TypeError("fused unsupported")
            return real_adamw(params, **kw)

        class _FakeCudaDev:
            type = "cuda"

            def __str__(self):
                return "cpu"

        orig_to = torch.Tensor.to
        orig_zeros = torch.zeros
        orig_arange = torch.arange
        orig_empty = torch.empty
        orig_tensor = torch.tensor

        real_cpu = torch.device("cpu")

        def _cpu_dev(d):
            return real_cpu if isinstance(d, _FakeCudaDev) else d

        class _CudaMockHFModel(_DummyHFModel):
            def to(self, *a, **kw):
                return self

            def half(self):
                return self

        class _CudaMockEncoder(_DummyEncoder):
            def __init__(self, _src, revision=None):
                torch.nn.Module.__init__(self)
                self.m = _CudaMockHFModel()
                self.tok = _DummyTok()

            def to(self, *a, **kw):
                return self

        with (
            mock.patch.object(stage1_retriever, "_build_encoder_class", return_value=_CudaMockEncoder),
            mock.patch("transformers.AutoModel.from_pretrained", side_effect=lambda _d: _CudaMockHFModel()),
            mock.patch("torch.device", return_value=_FakeCudaDev()),
            mock.patch("torch.cuda.manual_seed_all"),
            mock.patch("torch.cuda.get_device_name", return_value="MockGPU"),
            mock.patch("torch.cuda.empty_cache"),
            mock.patch("torch.autocast", return_value=mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None)),
            mock.patch("torch.optim.AdamW", side_effect=_fake_adamw),
            mock.patch.object(torch.Tensor, "to", lambda self_t, *a, **kw: orig_to(self_t, *(_cpu_dev(x) for x in a), **{k: _cpu_dev(v) if k == "device" else v for k, v in kw.items()})),
            mock.patch("torch.zeros", lambda *a, **kw: orig_zeros(*a, **{k: _cpu_dev(v) if k == "device" else v for k, v in kw.items()})),
            mock.patch("torch.arange", lambda *a, **kw: orig_arange(*a, **{k: _cpu_dev(v) if k == "device" else v for k, v in kw.items()})),
            mock.patch("torch.empty", lambda *a, **kw: orig_empty(*a, **{k: _cpu_dev(v) if k == "device" else v for k, v in kw.items()})),
            mock.patch("torch.tensor", lambda *a, **kw: orig_tensor(*a, **{k: _cpu_dev(v) if k == "device" else v for k, v in kw.items()})),
        ):
            args_cuda = argparse.Namespace(**vars(args))
            args_cuda.out_dir = os.path.join(self.root, "stage1_out_cuda_mock")
            args_cuda.steps_per_epoch = 1
            stage1_retriever.run_train(args_cuda)

        self.assertEqual(len(fused_attempts), 2)
        self.assertTrue(fused_attempts[0].get("fused"))
        self.assertNotIn("fused", fused_attempts[1])

    def test_concurrent_multithreaded_search_and_candidate_generation(self) -> None:
        queries = [
            ("National Science Foundation", frozenset({"US"})),
            ("Medical Research Charity", frozenset({"CN"})),
            ("Ministerio de Educación y Ciencia (Spain)", frozenset()),
            ("广东省自然科学基金", frozenset({"CN"})),
            ("SHARED", frozenset({"GB"})),
            ("APOLY-KOF", frozenset({"US", "CA"})),
            (" ; ".join(f"Filler Research Organization {i:03d} Ztoken{i:03d}" for i in range(24)), frozenset()),
            (" ; ".join(f"Filler Research Organization {i:03d} Ztoken{i:03d}" for i in range(24, 52)), frozenset()),
        ]
        records = [
            {
                "record_id": f"thr_rec_{idx}",
                "funding_statement": "Supported by Cinderfall Foundation and Solstice Endowment.",
                "assertions": [
                    {
                        "assertion_idx": 0,
                        "funder_name": q,
                        "funding_scheme": ["Special Meridian Program"],
                        "award_ids": [],
                        "award_title": ["uob grant"],
                        "asserted_funder_ids": [],
                    }
                ],
                "work_context": {
                    "affiliation_countries": list(ccs) or ["GB"],
                    "affiliation_strings": ["University of Brighton"],
                    "venue": "alderbrook kestrel",
                },
            }
            for idx, (q, ccs) in enumerate(queries)
        ]

        ref_search = [self.gen.search_text(q, context_ccs=ccs, k=24) for q, ccs in queries]
        ref_cands = [self.gen.generate_candidate_ids(rec, 0, cap=32) for rec in records]

        n_threads = 8
        barrier = threading.Barrier(n_threads)
        buf_ids_by_thread: list[int] = []
        buf_lock = threading.Lock()

        def _worker(tid: int) -> None:
            barrier.wait()
            for r_idx in range(12):
                offset = (tid + r_idx) % len(queries)
                for j in range(len(queries)):
                    idx = (offset + j) % len(queries)
                    q, ccs = queries[idx]
                    got_s = self.gen.search_text(q, context_ccs=ccs, k=24)
                    if got_s != ref_search[idx]:
                        raise AssertionError(f"thread {tid} search_text mismatch at idx={idx}: {got_s} != {ref_search[idx]}")
                    got_c = self.gen.generate_candidate_ids(records[idx], 0, cap=32)
                    if got_c != ref_cands[idx]:
                        raise AssertionError(
                            f"thread {tid} generate_candidate_ids mismatch at idx={idx}: {got_c} != {ref_cands[idx]}"
                        )
            buf = self.gen._tls.window_bits
            if not np.all(buf == 0):
                raise AssertionError(f"thread {tid} left dirty window_bits")
            with buf_lock:
                buf_ids_by_thread.append(id(buf))

        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            futs = [pool.submit(_worker, tid) for tid in range(n_threads)]
            for fut in futs:
                fut.result()

        self.assertEqual(len(set(buf_ids_by_thread)), n_threads)

    def test_uox_mode12_fast_bypass_and_has_tail_sources_across_modes(self) -> None:
        base_record = {
            "record_id": "work:uox_tail",
            "funding_statement": "Supported by Cinderfall Foundation.",
            "assertions": [
                {
                    "assertion_idx": 0,
                    "funder_name": "uob",
                    "funding_scheme": ["Special Meridian Program"],
                    "award_ids": [],
                    "award_title": ["uob collaborative grant"],
                    "asserted_funder_ids": [],
                }
            ],
            "work_context": {
                "affiliation_countries": ["GB"],
                "affiliation_strings": ["University of Brighton"],
                "venue": "alderbrook kestrel",
            },
        }

        fold_calls: list[str] = []
        orig_fold = self.gen.tok.fold

        def _spy_fold(s):
            fold_calls.append(str(s))
            return orig_fold(s)

        with (
            mock.patch.object(self.gen, "search_text", return_value=[]),
            mock.patch.object(self.gen.tok, "fold", side_effect=_spy_fold),
        ):
            for mode in ("funder_string", "funder_and_award"):
                fold_calls.clear()
                san_rec, san_idx = sanitize_record_for_mode(base_record, 0, mode, self.blocked)
                ids = self.gen.generate_candidate_ids(san_rec, san_idx, cap=48, phase="head")
                self.assertEqual(ids, [])
                self.assertEqual(
                    fold_calls,
                    [],
                    f"Mode {mode} must bypass UOX folding when ccs and work_context are empty",
                )

            # Mode 4 with affiliation_strings (even without ccs/venue) still triggers UOX matching.
            affil_only_rec = {
                "record_id": "work:uox_affil",
                "assertions": [{"assertion_idx": 0, "funder_name": "uob"}],
                "work_context": {"affiliation_strings": ["University of Brighton"]},
            }
            fold_calls.clear()
            ids_affil = self.gen.generate_candidate_ids(affil_only_rec, 0, cap=48, phase="head")
            self.assertIn("https://ror.org/04kp2b655", ids_affil)
            self.assertGreater(len(fold_calls), 0)

            # Mode 4 with a non-UOX target still folds target once but lazily skips affiliation_strings.
            non_uox_rec = {
                "record_id": "work:non_uox",
                "assertions": [{"assertion_idx": 0, "funder_name": "National Science Foundation"}],
                "work_context": {
                    "affiliation_countries": ["US"],
                    "affiliation_strings": ["Unfolded Affiliation String"],
                },
            }
            fold_calls.clear()
            self.gen.generate_candidate_ids(non_uox_rec, 0, cap=48, phase="head")
            self.assertEqual(fold_calls, ["National Science Foundation"])

        # Verify has_tail_sources across Modes 1-5 and individual signal combinations.
        bare_rec = {
            "record_id": "work:bare",
            "assertions": [{"assertion_idx": 0, "funder_name": "National Science Foundation"}],
        }
        scheme_only_rec = {
            "record_id": "work:scheme",
            "assertions": [
                {
                    "assertion_idx": 0,
                    "funder_name": "National Science Foundation",
                    "funding_scheme": ["Special Meridian Program"],
                }
            ],
        }
        venue_only_rec = {
            "record_id": "work:venue",
            "assertions": [{"assertion_idx": 0, "funder_name": "National Science Foundation"}],
            "work_context": {"venue": "alderbrook kestrel"},
        }
        stmt_only_rec = {
            "record_id": "work:stmt",
            "funding_statement": "Supported by Cinderfall Foundation.",
            "assertions": [{"assertion_idx": 0, "funder_name": "National Science Foundation"}],
        }

        for mode in MODES:
            san_bare, idx_bare = sanitize_record_for_mode(bare_rec, 0, mode, self.blocked)
            self.assertFalse(self.cand_gen.has_tail_sources(san_bare, idx_bare, mode))

            san_sch, idx_sch = sanitize_record_for_mode(scheme_only_rec, 0, mode, self.blocked)
            expected_sch = mode != "funder_string"
            self.assertEqual(self.cand_gen.has_tail_sources(san_sch, idx_sch, mode), expected_sch)

            san_ven, idx_ven = sanitize_record_for_mode(venue_only_rec, 0, mode, self.blocked)
            expected_ven = mode in ("work_metadata", "statement_and_assertions")
            self.assertEqual(self.cand_gen.has_tail_sources(san_ven, idx_ven, mode), expected_ven)

            san_stmt, idx_stmt = sanitize_record_for_mode(stmt_only_rec, 0, mode, self.blocked)
            expected_stmt = mode == "statement_and_assertions"
            self.assertEqual(self.cand_gen.has_tail_sources(san_stmt, idx_stmt, mode), expected_stmt)

        # Unsanitized Mode 1 with scheme still returns False; out-of-range san_idx returns False safely.
        self.assertFalse(self.cand_gen.has_tail_sources(scheme_only_rec, 0, "funder_string"))
        self.assertFalse(self.cand_gen.has_tail_sources(scheme_only_rec, 5, "funder_and_award"))
        self.assertFalse(self.cand_gen.has_tail_sources(scheme_only_rec, -1, "funder_and_award"))

    def test_can_use_fork_cuda_guard_extra_cand_no_reserialize_and_atomic_save(self) -> None:
        # _can_use_fork refuses fork on Linux when CUDA is initialized, and allows it when uninitialized.
        with (
            mock.patch.object(stage1_retriever.sys, "platform", "linux"),
            mock.patch.object(stage1_retriever.mp, "get_all_start_methods", return_value=["fork", "spawn"]),
            mock.patch.object(stage1_retriever.threading, "active_count", return_value=1),
            mock.patch("torch.cuda.is_initialized", return_value=True),
        ):
            self.assertFalse(stage1_retriever._can_use_fork())

        with (
            mock.patch.object(stage1_retriever.sys, "platform", "linux"),
            mock.patch.object(stage1_retriever.mp, "get_all_start_methods", return_value=["fork", "spawn"]),
            mock.patch.object(stage1_retriever.threading, "active_count", return_value=1),
            mock.patch("torch.cuda.is_initialized", return_value=False),
        ):
            self.assertTrue(stage1_retriever._can_use_fork())

        with (
            mock.patch.object(stage1_retriever.sys, "platform", "darwin"),
            mock.patch.object(stage1_retriever.mp, "get_all_start_methods", return_value=["fork", "spawn"]),
            mock.patch.object(stage1_retriever.threading, "active_count", return_value=1),
            mock.patch("torch.cuda.is_initialized", return_value=False),
        ):
            self.assertFalse(stage1_retriever._can_use_fork())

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
                mock.patch.object(stage1_retriever.sys, "platform", "linux"),
                mock.patch.object(stage1_retriever.mp, "get_all_start_methods", return_value=["fork", "spawn"]),
                mock.patch("torch.cuda.is_initialized", return_value=False),
            ):
                self.assertFalse(stage1_retriever._can_use_fork())
        finally:
            release.set()
            bg.join(timeout=2.0)

        # _init_fork_cand_worker clamps OMP_NUM_THREADS and torch CPU threads to 1.
        orig_omp = os.environ.get("OMP_NUM_THREADS")
        orig_threads = torch.get_num_threads()
        try:
            os.environ["OMP_NUM_THREADS"] = "8"
            with mock.patch("torch.set_num_threads") as mock_set_threads:
                stage1_retriever._init_fork_cand_worker()
            self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "1")
            mock_set_threads.assert_called_once_with(1)
        finally:
            if orig_omp is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = orig_omp
            torch.set_num_threads(orig_threads)

        # On Linux with CUDA already initialized, run_cache_extra_works falls back to spawn (never fork).
        extra_path = os.path.join(self.root, "extra_cuda_guard.jsonl.gz")
        _write_gz_jsonl(
            extra_path,
            [
                {
                    "record_id": "flat_cuda_0",
                    "mode": "funder_string",
                    "query_text": "[TARGET] name: National Science Foundation",
                    "funder_name": "National Science Foundation",
                    "gold_ror_ids": ["https://ror.org/021nxhr62"],
                    "hard_neg_rors": ["https://ror.org/01h0zpd94"],
                }
            ],
        )
        dense_pool = [f"https://ror.org/09fill{i:03d}" for i in range(64)]
        out_spawn = os.path.join(self.root, "extra_cuda_spawn.jsonl.gz")
        args_spawn = argparse.Namespace(
            root_dir=self.root,
            model_dir="unused",
            vectors_path="unused",
            extra_works_jsonl=[extra_path],
            out_path=out_spawn,
            out_candidates_dir=None,
            top_k_dense=64,
            dense_k=32,
            cap=48,
            seed=1363,
            query_max_tokens=384,
            batch_size=16,
            cache_format="jsonl.gz",
            workers=2,
            device="cpu",
            limit=0,
        )
        real_get_context = stage1_retriever.mp.get_context
        contexts_requested: list[str] = []

        def _spy_get_context(method: str):
            contexts_requested.append(method)
            return real_get_context(method)

        with (
            mock.patch.object(stage1_retriever.sys, "platform", "linux"),
            mock.patch.object(stage1_retriever.mp, "get_all_start_methods", return_value=["fork", "spawn"]),
            mock.patch("torch.cuda.is_initialized", return_value=True),
            mock.patch.object(stage1_retriever.mp, "get_context", side_effect=_spy_get_context),
        ):
            stage1_retriever.run_cache_extra_works(
                args_spawn,
                dense_search_fn=lambda uq, *_a, **_kw: {q: list(dense_pool) for q in uq},
            )
        self.assertEqual(contexts_requested, ["spawn"])

        # On Linux when CUDA is uninitialized, run_cache_extra_works opens its fork pool BEFORE dense_search_fn runs.
        events: list[str] = []

        class _DummyForkPool:
            def imap(self, fn, tasks, chunksize=1):
                events.append("imap")
                return [fn(t) for t in tasks]

            def close(self):
                events.append("close")

            def terminate(self):
                events.append("terminate")

            def join(self):
                events.append("join")

        def _fake_open_fork_pool(workers, worker_ctx):
            events.append("open_fork_pool")
            stage1_retriever._WORKER_CTX.clear()
            stage1_retriever._WORKER_CTX.update(worker_ctx)
            return _DummyForkPool(), False

        def _recording_dense(uq, *_a, **_kw):
            events.append("dense_search")
            return {q: list(dense_pool) for q in uq}

        args_fork = argparse.Namespace(**vars(args_spawn))
        args_fork.out_path = os.path.join(self.root, "extra_pre_cuda_fork.jsonl.gz")
        with (
            mock.patch.object(stage1_retriever, "_can_use_fork", return_value=True),
            mock.patch.object(stage1_retriever, "_open_fork_pool", side_effect=_fake_open_fork_pool),
        ):
            stage1_retriever.run_cache_extra_works(args_fork, dense_search_fn=_recording_dense)
        self.assertEqual(events, ["open_fork_pool", "dense_search", "imap", "close", "join"])
        self.assertEqual(stage1_retriever._WORKER_CTX, {})

        # _extra_cand_one forwards query_text into merge_and_shuffle_candidates (no redundant serialize_query).
        work = {
            "record_id": "w_no_reserialize",
            "assertions": [{"assertion_idx": 0, "funder_name": "National Science Foundation"}],
        }
        q_text = "[TARGET] name: National Science Foundation"
        with mock.patch.object(
            data_loader,
            "serialize_query",
            side_effect=AssertionError("serialize_query must not be called when query_text is forwarded"),
        ):
            merged, pool_hash = stage1_retriever._extra_cand_one(
                self.cand_gen,
                work,
                0,
                "funder_string",
                dense_pool,
                32,
                48,
                1363,
                ["https://ror.org/01h0zpd94"],
                ["https://ror.org/021nxhr62"],
                q_text,
            )
        self.assertEqual(pool_hash, q_text)
        self.assertIn("https://ror.org/01h0zpd94", merged)

        # _atomic_torch_save writes via unique NamedTemporaryFile, replaces atomically, and cleans up on error.
        vec_dir = os.path.join(self.root, "atomic_vecs")
        vec_path = os.path.join(vec_dir, "ror_vectors.pt")
        stage1_retriever._atomic_torch_save({"ror_ids": ["https://ror.org/021nxhr62"], "v": torch.ones(2)}, vec_path)
        self.assertTrue(os.path.isfile(vec_path))
        self.assertEqual(os.listdir(vec_dir), ["ror_vectors.pt"])
        loaded = torch.load(vec_path, map_location="cpu", weights_only=False)
        self.assertEqual(loaded["ror_ids"], ["https://ror.org/021nxhr62"])

        with mock.patch("torch.save", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                stage1_retriever._atomic_torch_save({"ror_ids": ["bad"]}, vec_path)
        self.assertEqual(os.listdir(vec_dir), ["ror_vectors.pt"])
        loaded_after = torch.load(vec_path, map_location="cpu", weights_only=False)
        self.assertEqual(loaded_after["ror_ids"], ["https://ror.org/021nxhr62"])

        # Verify run_eval_and_cache opens ONE pre-CUDA fork pool before model load and reuses it across all 5 splits,
        # and falls back cleanly to ONE spawn pool when torch.cuda.is_initialized() is True.
        splits_dir = os.path.join(self.root, "data", "splits")
        _write_json(os.path.join(splits_dir, "unseen_ror_ids.json"), {"active_unseen_rors": ["https://ror.org/029chgv08"]})
        sample_work = {
            "record_id": "eval_w0",
            "split_origin": "master_annotated",
            "assertions": [
                {
                    "assertion_idx": 0,
                    "funder_name": "National Science Foundation",
                    "asserted_funder_ids": [],
                    "funding_scheme": [],
                    "award_ids": [],
                    "award_title": [],
                    "is_trainable_focal": True,
                    "ror_labels": {"status": "gold_human", "named_ror_ids": ["https://ror.org/021nxhr62"]},
                }
            ],
        }
        sample_item = {
            "record_id": "eval_w0",
            "assertion_idx": 0,
            "mode": "funder_string",
            "query_text": "[TARGET] name: National Science Foundation",
            "gold_ror_ids": ["https://ror.org/021nxhr62"],
            "sample_weight": 1.0,
            "split_origin": "master_annotated",
            "discrete_split": "master_annotated",
            "label_status": "gold_human",
            "seq_no": -1,
            "num_occurrences": 1,
            "is_non_latin": False,
        }
        eval_events: list[str] = []

        class _EvalDummyPool:
            def __init__(self, label: str):
                self.label = label

            def imap(self, fn, tasks, chunksize=1):
                eval_events.append(f"{self.label}_imap")
                return [fn(t) for t in tasks]

            def close(self):
                eval_events.append(f"{self.label}_close")

            def terminate(self):
                eval_events.append(f"{self.label}_terminate")

            def join(self):
                eval_events.append(f"{self.label}_join")

        class _DummyEvalModel:
            def float(self):
                return self

            def to(self, _dev):
                eval_events.append("model_to_dev")
                return self

            def eval(self):
                return self

        def _fake_eval_open_fork(workers, worker_ctx):
            eval_events.append("open_fork_pool")
            stage1_retriever._WORKER_CTX.clear()
            stage1_retriever._WORKER_CTX.update(worker_ctx)
            return _EvalDummyPool("fork"), False

        vec_blob_eval = {"ror_ids": ["https://ror.org/021nxhr62"], "vectors": torch.ones((1, 4), dtype=torch.float32)}
        eval_args = argparse.Namespace(
            root_dir=self.root,
            model_dir=os.path.join(self.root, "dummy_model"),
            vectors_path=vec_path,
            out_eval_json=os.path.join(self.root, "eval_out.json"),
            out_candidates_dir=os.path.join(self.root, "eval_cands"),
            extra_works_jsonl=None,
            top_k_dense=64,
            dense_k=32,
            cap=48,
            seed=1363,
            query_max_tokens=128,
            batch_size=16,
            cache_format="jsonl.gz",
            workers=2,
            device="cpu",
            limit=0,
        )

        with (
            mock.patch.object(stage1_retriever, "_can_use_fork", return_value=True),
            mock.patch.object(stage1_retriever, "_open_fork_pool", side_effect=_fake_eval_open_fork),
            mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=object()),
            mock.patch("transformers.AutoModel.from_pretrained", return_value=_DummyEvalModel()),
            mock.patch("torch.load", return_value=vec_blob_eval),
            mock.patch.object(
                stage1_retriever,
                "_prepare_split_queries",
                side_effect=lambda *_a, **_kw: ({"eval_w0": sample_work}, [dict(sample_item)]),
            ),
            mock.patch.object(
                stage1_retriever,
                "_dense_search_unique_queries",
                side_effect=lambda uq, *_a, **_kw: {q: list(dense_pool) for q in uq},
            ),
        ):
            stage1_retriever.run_eval_and_cache(eval_args)

        self.assertEqual(eval_events[0], "open_fork_pool")
        self.assertEqual(eval_events[1], "model_to_dev")
        self.assertEqual(eval_events.count("open_fork_pool"), 1)
        self.assertEqual(eval_events.count("fork_imap"), 5)
        self.assertEqual(eval_events[-2:], ["fork_close", "fork_join"])
        self.assertEqual(stage1_retriever._WORKER_CTX, {})

        # When CUDA is already initialized on Linux, run_eval_and_cache never forks and reuses ONE spawn pool.
        eval_events.clear()
        spawn_pool_creations = 0

        class _FakeSpawnCtx:
            def Pool(self, processes, initializer=None, initargs=()):
                nonlocal spawn_pool_creations
                spawn_pool_creations += 1
                eval_events.append("open_spawn_pool")
                if initializer is not None:
                    initializer(*initargs)
                return _EvalDummyPool("spawn")

        eval_args_spawn = argparse.Namespace(**vars(eval_args))
        eval_args_spawn.out_eval_json = os.path.join(self.root, "eval_out_spawn.json")
        eval_args_spawn.out_candidates_dir = os.path.join(self.root, "eval_cands_spawn")
        try:
            with (
                mock.patch.object(stage1_retriever.sys, "platform", "linux"),
                mock.patch.object(stage1_retriever.mp, "get_all_start_methods", return_value=["fork", "spawn"]),
                mock.patch("torch.cuda.is_initialized", return_value=True),
                mock.patch.object(
                    stage1_retriever.mp,
                    "get_context",
                    side_effect=lambda m: _FakeSpawnCtx() if m == "spawn" else (_ for _ in ()).throw(AssertionError(f"unexpected context {m}")),
                ),
                mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=object()),
                mock.patch("transformers.AutoModel.from_pretrained", return_value=_DummyEvalModel()),
                mock.patch("torch.load", return_value=vec_blob_eval),
                mock.patch.object(
                    stage1_retriever,
                    "_prepare_split_queries",
                    side_effect=lambda *_a, **_kw: ({"eval_w0": sample_work}, [dict(sample_item)]),
                ),
                mock.patch.object(
                    stage1_retriever,
                    "_dense_search_unique_queries",
                    side_effect=lambda uq, *_a, **_kw: {q: list(dense_pool) for q in uq},
                ),
            ):
                stage1_retriever.run_eval_and_cache(eval_args_spawn)
        finally:
            stage1_retriever._WORKER_CTX.clear()

        self.assertEqual(spawn_pool_creations, 1)
        self.assertEqual(eval_events.count("spawn_imap"), 5)
        self.assertEqual(eval_events[-2:], ["spawn_close", "spawn_join"])


if __name__ == "__main__":
    unittest.main()
