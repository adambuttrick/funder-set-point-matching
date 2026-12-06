"""Unit tests for candidate generation, UoX initialisms, affil_ror slots, ROR cards, and mode isolation."""
from __future__ import annotations

import copy
import gzip
import json
import os
import tempfile
import unittest

from funder_set_point.data_loader import (
    MODES,
    ModeIsolatedCandidateGenerator,
    assign_work_cluster_folds,
    deterministic_shuffle_candidates,
    format_compact_ror_card,
    load_all_blocked_fundref_ids,
    load_benchmark_bundle,
    load_split_bundle,
    resolve_supervision_target,
    sanitize_record_for_mode,
    serialize_mode_query,
    short_ror_id,
)
from funder_set_point.splits import extract_work_keys


def _write_gz_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as gz:
        for row in rows:
            gz.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: str, obj: object) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _make_synthetic_dataset(root_dir: str) -> None:
    ror_rows = [
        {
            "ror_id": "https://ror.org/021nxhr62",
            "status": "active",
            "name": "National Science Foundation",
            "acronyms": ["NSF"],
            "labels": [{"v": "Fondation nationale pour la science", "lang": "fr"}],
            "aliases": ["U.S. National Science Foundation"],
            "places": [{"city": "Alexandria", "region": "Virginia", "country": "United States", "cc": "US"}],
            "types": ["funder", "government"],
            "fundref_ids": ["100000001"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/04kp2b655",
            "status": "active",
            "name": "University of Brighton",
            "acronyms": [],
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
            "acronyms": ["WT"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "London", "region": "England", "country": "United Kingdom", "cc": "GB"}],
            "types": ["funder", "nonprofit"],
            "fundref_ids": ["100010269"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/034k14f91",
            "status": "active",
            "name": "Natural Science Foundation of Guangdong Province",
            "acronyms": [],
            "labels": [{"v": "广东省自然科学基金", "lang": "zh"}],
            "aliases": [],
            "places": [{"city": "Guangzhou", "region": "Guangdong", "country": "China", "cc": "CN"}],
            "types": ["funder"],
            "fundref_ids": ["501100004826", "501100003453"],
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
            "acronyms": ["MOST"],
            "labels": [],
            "aliases": [],
            "places": [{"city": "Beijing", "region": "Beijing", "country": "China", "cc": "CN"}],
            "types": ["government", "funder"],
            "fundref_ids": ["501100002855"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
        {
            "ror_id": "https://ror.org/01h0zpd94",
            "status": "active",
            "name": "National Natural Science Foundation of China",
            "acronyms": ["NSFC"],
            "labels": [{"v": "国家自然科学基金委员会", "lang": "zh"}],
            "aliases": [],
            "places": [{"city": "Beijing", "region": "Beijing", "country": "China", "cc": "CN"}],
            "types": ["funder", "government"],
            "fundref_ids": ["501100001809", "501100004826"],
            "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
        },
    ]
    for i in range(50):
        ror_rows.append(
            {
                "ror_id": f"https://ror.org/09fill{i:03d}",
                "status": "active",
                "name": f"Filler Research Organization {i}",
                "acronyms": [f"FRO{i}"],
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
    _write_json(os.path.join(ror_dir, "withdrawn.json"), {})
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
    _write_json(os.path.join(lookups_dir, "ambiguous_funder_names_ror.json"), {})
    _write_json(
        os.path.join(lookups_dir, "scheme_to_ror_candidates.json"),
        {"general program": ["https://ror.org/01h0zpd94"]},
    )
    _write_json(os.path.join(lookups_dir, "nih_ic_to_ror.json"), {})
    _write_json(os.path.join(lookups_dir, "ukri_council_to_ror.json"), {})


class TestCandidatesAndLoaders(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        _make_synthetic_dataset(self.root)
        self.blocked = load_all_blocked_fundref_ids(self.root)
        self.cand_gen = ModeIsolatedCandidateGenerator(self.root, blocked_fundrefs=self.blocked)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_front_loaded_ror_card_and_omitted_fields(self) -> None:
        syn_row = {
            "ror_id": "https://ror.org/012345678",
            "name": "Example Funder",
            "acronyms": ["EF", "ef"],
            "places": [{"city": "Tokyo", "country": "Japan", "cc": "JP"}],
            "types": ["funder"],
            "status": "active",
            "fundref_ids": ["100000001"],
            "relations": {
                "parent": [
                    {"id": "https://ror.org/011111111", "name": "Parent 1"},
                    {"id": "https://ror.org/011111112", "name": "Parent 2"},
                    {"id": "https://ror.org/011111113", "name": "Parent 3"},
                    {"id": "https://ror.org/011111114", "name": "Parent 4"},
                ],
                "child": [{"id": "https://ror.org/022222222", "name": "Child Org"}],
                "related": [{"id": "https://ror.org/033333333", "name": "Related Org"}],
                "predecessor": [
                    {"id": "https://ror.org/044444441", "name": "Old 1"},
                    {"id": "https://ror.org/044444442", "name": "Old 2"},
                    {"id": "https://ror.org/044444443", "name": "Old 3"},
                ],
                "successor": [
                    {"id": "https://ror.org/055555551", "name": "New 1"},
                    {"id": "https://ror.org/055555552", "name": "New 2"},
                    {"id": "https://ror.org/055555553", "name": "New 3"},
                ],
            },
            "labels": [{"v": "EXAMPLE FUNDER", "lang": "en"}, {"v": "Fondation Exemple", "lang": "fr"}],
            "aliases": ["ef", "EF Global", "fondation exemple"],
        }
        card = format_compact_ror_card(syn_row, blocked_fundrefs=self.blocked)
        self.assertEqual(
            card,
            "[012345678] Example Funder | acr: EF | alt: Fondation Exemple; EF Global | "
            "loc: Tokyo, Japan (JP) | type: funder (active) | "
            "parent: Parent 1 (011111111); Parent 2 (011111112); Parent 3 (011111113) (+1 more) | "
            "predecessor: Old 1 (044444441); Old 2 (044444442) (+1 more) | "
            "successor: New 1 (055555551); New 2 (055555552) (+1 more)",
        )
        for forbidden in ("child:", "related:", "fundref:"):
            self.assertNotIn(forbidden, card)
        self.assertEqual(short_ror_id("HTTP://ROR.ORG/01CWQZE88/"), "01cwqze88")

    def test_idf_lexical_acronym_and_uox_initialisms(self) -> None:
        self.assertIn("https://ror.org/04kp2b655", self.cand_gen.gen.synth_uox_lower.get("uob", []))
        self.assertIn("https://ror.org/04kp2b655", self.cand_gen.gen.synth_uox_lower.get("ub", []))

        # Acronym lookup ("NSF")
        nsf_rec = {
            "record_id": "acr:1",
            "funding_statement": None,
            "work_context": None,
            "assertions": [
                {
                    "assertion_idx": 0,
                    "funder_name": "NSF",
                    "asserted_funder_ids": [],
                    "funding_scheme": [],
                    "award_ids": [],
                    "award_title": [],
                }
            ],
        }
        nsf_cands = self.cand_gen.generate_lexical_and_heuristic_candidates(nsf_rec, 0, "funder_string", cap=48)
        self.assertIn("https://ror.org/021nxhr62", nsf_cands)

        # UoX + venue candidate in Mode 4 vs Mode 1 isolation
        uob_rec = {
            "record_id": "uox:1",
            "funding_statement": None,
            "assertions": [
                {
                    "assertion_idx": 0,
                    "funder_name": "uob",
                    "asserted_funder_ids": [],
                    "funding_scheme": [],
                    "award_ids": [],
                    "award_title": [],
                }
            ],
            "work_context": {
                "venue": "bl.brighton",
                "title": "Marine survey in the UK",
            },
        }
        cands_m4 = self.cand_gen.generate_lexical_and_heuristic_candidates(uob_rec, 0, "work_metadata", cap=48)
        self.assertIn("https://ror.org/04kp2b655", cands_m4)

        cands_m1 = self.cand_gen.generate_lexical_and_heuristic_candidates(uob_rec, 0, "funder_string", cap=48)
        self.assertNotIn("https://ror.org/04kp2b655", cands_m1)

    def test_affil_ror_slot_reservation_and_mode_isolation(self) -> None:
        affil_rors = [
            "https://ror.org/04kp2b655",
            "https://ror.org/029chgv08",
            "https://ror.org/034k14f91",
            "https://ror.org/027s68j25",  # 4th is beyond reserved 3-slot cap
        ]
        record = {
            "record_id": "test:affil",
            "funding_statement": "Funded by NSF.",
            "assertions": [
                {
                    "assertion_idx": 0,
                    "funder_name": "National Science Foundation",
                    "asserted_funder_ids": [{"type": "fundref", "id": "100000001", "asserted_by": "publisher"}],
                    "funding_scheme": [],
                    "award_ids": ["DMS-123"],
                    "award_title": [],
                },
                {
                    "assertion_idx": 1,
                    "funder_name": "Ministry of Science and Technology",
                    "asserted_funder_ids": [{"type": "fundref", "id": "501100004826", "asserted_by": "publisher"}],
                    "funding_scheme": [],
                    "award_ids": [],
                    "award_title": [],
                },
            ],
            "work_context": {
                "affiliation_rors": affil_rors,
                "affiliation_countries": ["US"],
            },
        }
        affil_set = set(affil_rors)
        filler = [rid for rid in self.cand_gen.ror_by_id if rid not in affil_set][:48]

        for mode in ("work_metadata", "statement_and_assertions"):
            merged, q = self.cand_gen.merge_and_shuffle_candidates(
                record, 0, mode, dense_ror_ids=filler, dense_k=48, cap=48, shuffle=True
            )
            self.assertEqual(len(merged), 48)
            self.assertIn("[WORK]", q)
            for rr in affil_rors[:3]:
                self.assertIn(rr, merged)
            self.assertNotIn(affil_rors[3], merged)

        for iso_mode in ("funder_string", "funder_and_award", "assertion_set"):
            merged, q = self.cand_gen.merge_and_shuffle_candidates(
                record, 0, iso_mode, dense_ror_ids=filler, dense_k=48, cap=48, shuffle=True
            )
            self.assertNotIn("[WORK]", q)
            self.assertNotIn("[STATEMENT]", q)
            for rr in affil_rors:
                self.assertNotIn(rr, merged)

        # Blocked FundRef shortcut must never resolve
        self.assertIn("501100004826", self.blocked)
        self.assertEqual(
            self.cand_gen.gen._resolve_asserted_id({"type": "fundref", "id": "501100004826"}),
            [],
        )
        san3, _ = sanitize_record_for_mode(record, 0, "assertion_set", self.blocked)
        self.assertEqual(san3["assertions"][0]["asserted_funder_ids"], [])
        self.assertEqual(san3["assertions"][1]["asserted_funder_ids"], [])
        self.assertNotIn("100000001", serialize_mode_query(record, 0, "funder_and_award", self.blocked))

    def test_supervision_target_split_loader_folds_and_benchmark(self) -> None:
        lbl = {
            "named_ror_ids": ["https://ror.org/021nxhr62"],
            "ror_ids_target_only": [],
            "award_funder_ror_ids": ["https://ror.org/029chgv08"],
        }
        self.assertEqual(
            resolve_supervision_target(lbl, "funder_string", self.cand_gen.active_ids, self.cand_gen.withdrawn),
            [],
        )
        self.assertEqual(
            resolve_supervision_target(lbl, "work_metadata", self.cand_gen.active_ids, self.cand_gen.withdrawn),
            ["https://ror.org/021nxhr62"],
        )

        # Synthetic split + benchmark loading + work-cluster folds
        works = []
        focals = []
        for i in range(10):
            rid = f"w_{i}"
            works.append(
                {
                    "record_id": rid,
                    "split_origin": "master_annotated" if i < 5 else "matched_supplement",
                    "work_ids": {"doi": f"10.1000/cluster_{i // 2}"},
                    "assertions": [
                        {
                            "assertion_idx": 0,
                            "funder_name": "National Science Foundation",
                            "ror_labels": {"status": "funder_verified", "named_ror_ids": ["https://ror.org/021nxhr62"]},
                            "is_trainable_focal": True,
                        }
                    ],
                }
            )
            focals.append(
                {
                    "record_id": rid,
                    "assertion_idx": 0,
                    "sample_weight": 0.11 if i < 5 else 0.09,
                    "split_origin": "master_annotated" if i < 5 else "matched_supplement",
                }
            )
        _write_gz_jsonl(os.path.join(self.root, "data", "splits", "train_works.jsonl.gz"), works)
        _write_gz_jsonl(os.path.join(self.root, "data", "splits", "train_focal_assertions.jsonl.gz"), focals)

        quarantined = {("w_9", 0)}
        bundle = load_split_bundle(self.root, "train", quarantined_keys=quarantined)
        self.assertEqual(len(bundle["focal_entries"]), 9)
        folds = assign_work_cluster_folds(bundle["works_by_id"], bundle["focal_entries"], n_folds=3, seed="20261204")
        doi_folds: dict[str, set[int]] = {}
        for e in bundle["focal_entries"]:
            f = folds[(e["record_id"], e["assertion_idx"])]
            for wk in extract_work_keys(bundle["works_by_id"][e["record_id"]]):
                doi_folds.setdefault(wk, set()).add(f)
        self.assertTrue(all(len(fs) == 1 for fs in doi_folds.values()))

        bench_path = os.path.join(self.root, "data", "benchmarks", "benchmark_v2_16_aligned.jsonl")
        os.makedirs(os.path.dirname(bench_path), exist_ok=True)
        with open(bench_path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "seq_no": 1,
                        "input": "National Science Foundation",
                        "output_v2_16": ["https://ror.org/021nxhr62"],
                        "num_occurrences": 12,
                        "weight": 12.0,
                    }
                )
                + "\n"
            )
        bench = load_benchmark_bundle(self.root)
        self.assertEqual(len(bench), 1)
        self.assertEqual(bench[0]["gold_ror_ids"], ["https://ror.org/021nxhr62"])
        self.assertEqual(sorted(deterministic_shuffle_candidates(["a", "b", "c", "a"], "q", seed=1363)), ["a", "b", "c"])
        self.assertEqual(len(MODES), 5)


if __name__ == "__main__":
    unittest.main()
