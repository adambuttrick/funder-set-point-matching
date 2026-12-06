"""Unit tests for ROR normalization, manifest generation, Modes 1-5 serialization, and anti-leakage."""
from __future__ import annotations

import gzip
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

from funder_set_point import records
from funder_set_point.serialize import (
    MODES,
    available_views,
    best_available_mode,
    serialize_query,
)


class TestRecordsAndSerialize(unittest.TestCase):
    def test_normalize_fundref_and_resolve_ror(self) -> None:
        self.assertEqual(records.normalize_fundref("https://doi.org/10.13039/100000001"), "100000001")
        self.assertEqual(records.normalize_fundref("10.13039/501100001809"), "501100001809")
        self.assertEqual(records.normalize_fundref("doi:10.13039/100010269"), "100010269")
        self.assertEqual(records.normalize_fundref("100010269"), "100010269")
        self.assertIsNone(records.normalize_fundref(""))
        self.assertIsNone(records.normalize_fundref(None))

        active = {"https://ror.org/021nxhr62"}
        withdrawn = {"https://ror.org/000000001": "https://ror.org/021nxhr62"}
        self.assertEqual(records.resolve_ror("http://ror.org/021nxhr62", active, withdrawn), "https://ror.org/021nxhr62")
        self.assertEqual(records.resolve_ror("021nxhr62", active, withdrawn), "https://ror.org/021nxhr62")
        self.assertEqual(records.resolve_ror("https://ror.org/000000001", active, withdrawn), "https://ror.org/021nxhr62")
        self.assertIsNone(records.resolve_ror("https://ror.org/099999999", active, withdrawn))

    def test_records_main_builds_manifest_and_maps(self) -> None:
        ror_dump = [
            {
                "id": "https://ror.org/021nxhr62",
                "status": "active",
                "names": [
                    {"value": "National Science Foundation", "types": ["ror_display"]},
                    {"value": "NSF", "types": ["acronym"]},
                    {"value": "Fondation nationale pour la science", "types": ["label"], "lang": "fr"},
                    {"value": "U.S. National Science Foundation", "types": ["alias"]},
                ],
                "locations": [
                    {
                        "geonames_details": {
                            "name": "Alexandria",
                            "country_subdivision_name": "Virginia",
                            "country_name": "United States",
                            "country_code": "US",
                        }
                    }
                ],
                "types": ["funder", "government"],
                "external_ids": [
                    {"type": "fundref", "preferred": "10.13039/100000001", "all": ["10.13039/100000001"]},
                    {"type": "isni", "all": ["0000 0001 1958 7073"]},
                    {"type": "grid", "all": ["grid.431093.c"]},
                ],
                "relationships": [],
            },
            {
                "id": "https://ror.org/099999991",
                "status": "withdrawn",
                "names": [{"value": "Old NSF", "types": ["ror_display"]}],
                "locations": [],
                "types": ["funder"],
                "external_ids": [
                    {"type": "fundref", "preferred": "100000002", "all": ["100000002"]},
                ],
                "relationships": [{"type": "successor", "id": "https://ror.org/021nxhr62", "label": "National Science Foundation"}],
            },
        ]
        oa_rows = [
            {
                "openalex_id": "https://openalex.org/F4320306076",
                "display_name": "National Science Foundation",
                "ror_id": "https://ror.org/099999991",
                "crossref_funder_id": "10.13039/100000001",
                "classification": "funder",
                "classification_confidence": "high",
                "country_code": "US",
                "awards_count": "100",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ror_path = os.path.join(tmp, "ror.json")
            oa_path = os.path.join(tmp, "oa.jsonl")
            out_dir = os.path.join(tmp, "ror_records")
            with open(ror_path, "w", encoding="utf-8") as f:
                json.dump(ror_dump, f)
            with open(oa_path, "w", encoding="utf-8") as f:
                for row in oa_rows:
                    f.write(json.dumps(row) + "\n")

            with mock.patch.object(sys, "argv", ["records.py", "--ror", ror_path, "--openalex-funders", oa_path, "--out", out_dir]):
                records.main()

            for fn in (
                "records.jsonl.gz",
                "withdrawn.json",
                "fundref_to_ror.json",
                "isni_to_ror.json",
                "grid_to_ror.json",
                "openalex_funder_to_ror.json",
                "manifest.json",
            ):
                self.assertTrue(os.path.isfile(os.path.join(out_dir, fn)), f"Missing {fn}")

            with gzip.open(os.path.join(out_dir, "records.jsonl.gz"), "rt", encoding="utf-8") as gz:
                written = [json.loads(line) for line in gz if line.strip()]
            self.assertEqual(len(written), 1)
            self.assertEqual(written[0]["ror_id"], "https://ror.org/021nxhr62")
            self.assertEqual(written[0]["fundref_ids"], ["100000001"])

            with open(os.path.join(out_dir, "withdrawn.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f), {"https://ror.org/099999991": "https://ror.org/021nxhr62"})
            with open(os.path.join(out_dir, "fundref_to_ror.json"), encoding="utf-8") as f:
                fr_map = json.load(f)
            self.assertEqual(fr_map["100000001"], ["https://ror.org/021nxhr62"])
            self.assertEqual(fr_map["100000002"], ["https://ror.org/021nxhr62"])
            with open(os.path.join(out_dir, "openalex_funder_to_ror.json"), encoding="utf-8") as f:
                oa_map = json.load(f)
            self.assertEqual(oa_map["F4320306076"]["ror_id"], "https://ror.org/021nxhr62")
            with open(os.path.join(out_dir, "manifest.json"), encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual(manifest["counts"]["records_written"], 1)
            self.assertEqual(manifest["counts"]["distinct_fundref_ids"], 2)

    def test_modes_1_to_5_and_scheme_only(self) -> None:
        record = {
            "record_id": "test:1",
            "funding_statement": "Supported by NRF Korea (No. 2021R1A2C1001234) and Wellcome Trust (212345/Z/18/Z).",
            "assertions": [
                {
                    "assertion_idx": 0,
                    "funder_name": "NRF",
                    "asserted_funder_ids": [],
                    "funding_scheme": ["Basic Science Research Program"],
                    "award_ids": ["2021R1A2C1001234"],
                    "award_title": ["2D Transport"],
                },
                {
                    "assertion_idx": 1,
                    "funder_name": "Wellcome Trust",
                    "asserted_funder_ids": [
                        {"type": "fundref", "id": "100010269", "asserted_by": "publisher"},
                        {"type": "ror", "id": "https://ror.org/029chgv08", "asserted_by": "openalex"},
                    ],
                    "funding_scheme": [],
                    "award_ids": ["212345/Z/18/Z"],
                    "award_title": [],
                },
                {
                    "assertion_idx": 2,
                    "funder_name": None,
                    "asserted_funder_ids": [],
                    "funding_scheme": ["Horizon 2020 research and innovation programme"],
                    "award_ids": ["891234"],
                    "award_title": [],
                },
            ],
            "work_context": {
                "title": "Quantum transport in 2D heterostructures",
                "language": "en",
                "venue": "Physical Review B",
                "resource_type": "journal-article",
                "affiliation_countries": ["KR", "GB"],
                "affiliation_rors": ["https://ror.org/04h9pn542"],
                "affiliation_strings": ["Dept. of Physics, Seoul National University"],
            },
        }
        views0 = available_views(record, 0)
        self.assertEqual(list(views0.keys()), list(MODES))
        self.assertEqual(views0["funder_string"], "[TARGET] name: NRF")
        self.assertIn("award: 2021R1A2C1001234", views0["funder_and_award"])
        self.assertIn("title: 2D Transport", views0["funder_and_award"])
        self.assertIn("[SIBLINGS] name: Wellcome Trust ; id: fundref:100010269", views0["assertion_set"])
        self.assertIn("[WORK] cc: KR, GB ; affil_ror: https://ror.org/04h9pn542", views0["work_metadata"])
        self.assertIn("[STATEMENT] Supported by NRF Korea", views0["statement_and_assertions"])
        self.assertEqual(best_available_mode(record, 0), "statement_and_assertions")

        self.assertIsNone(serialize_query(record, 2, "funder_string"))
        self.assertEqual(
            serialize_query(record, 2, "funder_and_award"),
            "[TARGET] scheme: Horizon 2020 research and innovation programme ; award: 891234",
        )

    def test_upstream_id_anti_leakage_guard(self) -> None:
        record = {
            "record_id": "test:leak",
            "funding_statement": None,
            "assertions": [
                {
                    "assertion_idx": 0,
                    "funder_name": "Novo Nordisk Fonden",
                    "asserted_funder_ids": [
                        {"type": "ror", "id": "https://ror.org/04txyc737", "asserted_by": "openalex"},
                        {"type": "fundref", "id": "501100009708", "asserted_by": "publisher"},
                    ],
                    "funding_scheme": [],
                    "award_ids": ["NNF14CC0001"],
                    "award_title": [],
                },
                {
                    "assertion_idx": 1,
                    "funder_name": "Sibling Agency",
                    "asserted_funder_ids": [
                        {"type": "ror", "id": "https://ror.org/011111111", "asserted_by": "openalex"},
                        {"type": "openalex_funder", "id": "F123456", "asserted_by": "openalex"},
                        {"type": "fundref", "id": "100000001", "asserted_by": "crossref"},
                    ],
                    "funding_scheme": [],
                    "award_ids": [],
                    "award_title": [],
                },
            ],
        }
        q_upstream = serialize_query(record, 0, "assertion_set", allow_sibling_registry_ids=False)
        self.assertNotIn("04txyc737", q_upstream)
        self.assertNotIn("501100009708", q_upstream)
        self.assertNotIn("011111111", q_upstream)
        self.assertNotIn("F123456", q_upstream)
        self.assertIn("fundref:100000001", q_upstream)

        q_with_focal = serialize_query(record, 0, "funder_and_award", include_focal_ids=True)
        self.assertNotIn("04txyc737", q_with_focal)
        self.assertIn("fundref:501100009708", q_with_focal)


if __name__ == "__main__":
    unittest.main()
