"""Unit tests for lineage holdouts, work clustering, blend weights, grounding, and blocked FundRefs."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from funder_set_point.annotate import (
    audit_alignment_status,
    is_ror_grounded_in_target,
    load_blocked_fundref_ids,
    validate_strong_annotation,
)
from funder_set_point.splits import (
    assign_blend_weights,
    build_ror_lineage_components,
    cluster_records_by_work_identity,
    extract_work_keys,
    supported_modes_for_assertion,
    verify_split_leakage_invariants,
)


class TestSplitsAndAlignment(unittest.TestCase):
    def setUp(self) -> None:
        self.ror_by_id = {
            "https://ror.org/01parent0": {
                "ror_id": "https://ror.org/01parent0",
                "name": "Parent Foundation",
                "acronyms": ["PF"],
                "labels": [],
                "aliases": [],
                "places": [{"city": "New York", "region": "New York", "country": "United States", "cc": "US"}],
                "types": ["funder", "nonprofit"],
                "relations": {
                    "parent": [],
                    "child": [{"id": "https://ror.org/01child00", "name": "Child Fund"}],
                    "related": [],
                    "predecessor": [],
                    "successor": [],
                },
            },
            "https://ror.org/01child00": {
                "ror_id": "https://ror.org/01child00",
                "name": "Child Fund",
                "acronyms": ["CF"],
                "labels": [],
                "aliases": [],
                "places": [{"city": "New York", "region": "New York", "country": "United States", "cc": "US"}],
                "types": ["funder", "nonprofit"],
                "relations": {
                    "parent": [{"id": "https://ror.org/01parent0", "name": "Parent Foundation"}],
                    "child": [],
                    "related": [],
                    "predecessor": [],
                    "successor": [],
                },
            },
            "https://ror.org/02seen000": {
                "ror_id": "https://ror.org/02seen000",
                "name": "Seen National Agency",
                "acronyms": ["SNA"],
                "labels": [],
                "aliases": [],
                "places": [{"city": "Berlin", "region": "Berlin", "country": "Germany", "cc": "DE"}],
                "types": ["funder", "government"],
                "relations": {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []},
            },
        }

    def test_lineage_components_group_parent_child(self) -> None:
        comp_of, members_of = build_ror_lineage_components(self.ror_by_id)
        self.assertEqual(comp_of["https://ror.org/01parent0"], comp_of["https://ror.org/01child00"])
        self.assertNotEqual(comp_of["https://ror.org/01parent0"], comp_of["https://ror.org/02seen000"])
        self.assertEqual(len(members_of[comp_of["https://ror.org/01parent0"]]), 2)

    def test_work_clustering_and_key_extraction(self) -> None:
        r1 = {
            "record_id": "w1",
            "work_ids": {
                "doi": "https://doi.org/10.1000/ABC.1",
                "arxiv_id": "https://arxiv.org/abs/2401.00001v2",
                "pmid": None,
                "pmcid": None,
                "openalex_id": "https://openalex.org/W12345",
            },
            "funding_statement": "Supported by Seen National Agency under grant 99999.",
            "assertions": [],
        }
        r2 = {
            "record_id": "w2",
            "work_ids": {"doi": "10.1000/abc.1", "arxiv_id": None, "pmid": None, "pmcid": None, "openalex_id": None},
            "funding_statement": None,
            "assertions": [],
        }
        r3 = {
            "record_id": "w3",
            "work_ids": {"doi": "10.1000/other", "arxiv_id": None, "pmid": None, "pmcid": None, "openalex_id": None},
            "funding_statement": "Supported by Seen National Agency under grant 99999.",
            "assertions": [],
        }
        keys1 = extract_work_keys(r1)
        self.assertIn("doi:10.1000/abc.1", keys1)
        self.assertIn("arxiv:2401.00001", keys1)
        self.assertIn("oa:W12345", keys1)
        clusters = cluster_records_by_work_identity([r1, r2, r3])
        self.assertEqual(len(clusters), 1)
        self.assertEqual(sorted(clusters[0]), [0, 1, 2])

    def test_leakage_verifier_catches_parent_neighbor_and_doi_leak(self) -> None:
        unseen = {"https://ror.org/01child00"}
        clean_train = [
            {
                "record_id": "tr1",
                "work_ids": {"doi": "10.1000/tr1"},
                "work_context": {"affiliation_countries": ["US"], "affiliation_rors": [], "affiliation_strings": [], "venue": "J", "title": "T"},
                "funding_statement": None,
                "assertions": [
                    {
                        "assertion_idx": 0,
                        "funder_name": "Seen National Agency",
                        "asserted_funder_ids": [],
                        "funding_scheme": [],
                        "award_ids": ["G1"],
                        "award_title": [],
                        "ror_labels": {
                            "status": "silver_registry",
                            "named_ror_ids": ["https://ror.org/02seen000"],
                            "ror_ids_target_only": ["https://ror.org/02seen000"],
                        },
                        "is_trainable_focal": True,
                    }
                ],
            }
        ]
        unseen_split = [
            {
                "record_id": "un1",
                "work_ids": {"doi": "10.1000/un1"},
                "work_context": None,
                "funding_statement": None,
                "assertions": [
                    {
                        "assertion_idx": 0,
                        "funder_name": "Child Fund",
                        "asserted_funder_ids": [],
                        "funding_scheme": [],
                        "award_ids": [],
                        "award_title": [],
                        "ror_labels": {
                            "status": "silver_registry",
                            "named_ror_ids": ["https://ror.org/01child00"],
                            "ror_ids_target_only": ["https://ror.org/01child00"],
                        },
                        "is_trainable_focal": True,
                    }
                ],
            }
        ]
        self.assertEqual(
            verify_split_leakage_invariants({"train": clean_train, "unseen_organizations": unseen_split}, unseen, self.ror_by_id),
            [],
        )
        self.assertEqual(
            supported_modes_for_assertion(clean_train[0], 0),
            ["funder_string", "funder_and_award", "work_metadata"],
        )

        leaked_parent_train = [
            {
                "record_id": "tr_leak",
                "work_ids": {"doi": "10.1000/tr_leak"},
                "assertions": [
                    {
                        "assertion_idx": 0,
                        "funder_name": "Parent Foundation",
                        "asserted_funder_ids": [],
                        "ror_labels": {"status": "silver_registry", "named_ror_ids": ["https://ror.org/01parent0"]},
                        "is_trainable_focal": True,
                    }
                ],
            }
        ]
        errs = verify_split_leakage_invariants(
            {"train": leaked_parent_train, "unseen_organizations": unseen_split}, unseen, self.ror_by_id
        )
        self.assertTrue(any("touches unseen ROR or lineage neighbor" in e for e in errs))

        leaked_doi_train = [
            {
                "record_id": "tr_doi",
                "work_ids": {"doi": "10.1000/un1"},
                "assertions": [],
            }
        ]
        doi_errs = verify_split_leakage_invariants(
            {"train": leaked_doi_train, "unseen_organizations": unseen_split}, unseen, self.ror_by_id
        )
        self.assertTrue(any("doi:10.1000/un1" in e for e in doi_errs))

    def test_blend_weights_55_45(self) -> None:
        entries = [
            {"split_origin": "master_annotated"},
            {"split_origin": "master_annotated"},
            {"split_origin": "matched_supplement"},
            {"split_origin": "matched_supplement"},
            {"split_origin": "matched_supplement"},
        ]
        assign_blend_weights(entries, master_share=0.55)
        m_sum = sum(e["sample_weight"] for e in entries if e["split_origin"] == "master_annotated")
        s_sum = sum(e["sample_weight"] for e in entries if e["split_origin"] == "matched_supplement")
        self.assertAlmostEqual(m_sum, 0.55, places=6)
        self.assertAlmostEqual(s_sum, 0.45, places=6)

    def test_grounding_alignment_and_blocked_fundrefs(self) -> None:
        hubei_row = {
            "ror_id": "https://ror.org/018zra666",
            "name": "Natural Science Foundation of Hubei Province",
            "acronyms": [],
            "labels": [{"v": "湖北省自然科学基金", "lang": "zh"}],
            "aliases": [],
            "places": [{"city": "Wuhan", "region": "Hubei", "country": "China", "cc": "CN"}],
            "relations": {},
        }
        self.assertFalse(
            is_ror_grounded_in_target({"funder_name": "Natural Science Foundation of Hebei Province"}, hubei_row)
        )
        self.assertTrue(
            is_ror_grounded_in_target({"funder_name": "Natural Science Foundation of Hubei Province"}, hubei_row)
        )

        with tempfile.TemporaryDirectory() as tmp:
            cn_path = os.path.join(tmp, "china_review.json")
            fr_path = os.path.join(tmp, "fundref_to_ror.json")
            with open(cn_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "nsfc_01h0zpd94_fundref_cleanup_list": [
                            {"fundref_id": "501100004826", "remove_from_01h0zpd94": True},
                            {"fundref_id": "501100001809", "remove_from_01h0zpd94": False},
                        ]
                    },
                    f,
                )
            with open(fr_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "100000001": ["https://ror.org/021nxhr62"],
                        "999999999": ["https://ror.org/01parent0", "https://ror.org/01child00"],
                    },
                    f,
                )
            blocked = load_blocked_fundref_ids(cn_path, fr_path)
            self.assertIn("501100004826", blocked)
            self.assertIn("999999999", blocked)
            self.assertNotIn("501100001809", blocked)
            self.assertNotIn("100000001", blocked)

        cands = ["https://ror.org/01parent0", "https://ror.org/01child00"]
        ok = {
            "decision_class": "positive_multi",
            "mentions": [
                {"surface": "Parent Foundation", "kind": "ror_org_matched", "resolved_ror_id": "https://ror.org/01parent0"},
                {"surface": "Child Fund", "kind": "ror_org_matched", "resolved_ror_id": "https://ror.org/01child00"},
            ],
            "ror_ids": list(cands),
            "ror_ids_target_only": list(cands),
            "missing_candidate_search_terms": [],
            "confidence": "high",
            "rationale": "Both organizations are explicitly named.",
        }
        self.assertEqual(validate_strong_annotation(ok, cands), [])
        bad = dict(ok, ror_ids=["https://ror.org/099999999"])
        self.assertTrue(any("hallucinated" in e for e in validate_strong_annotation(bad, cands)))

        flags = audit_alignment_status(
            {"funder_name": "Parent Foundation, Child Fund", "asserted_funder_ids": [], "funding_scheme": [], "award_title": []},
            {"ror_ids": ["https://ror.org/01child00"], "ror_ids_target_only": ["https://ror.org/01child00"]},
            cands,
            self.ror_by_id,
        )
        self.assertTrue(flags)


if __name__ == "__main__":
    unittest.main()
