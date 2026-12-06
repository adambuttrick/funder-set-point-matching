"""Unit tests for teacher Platt calibration, Rule 2/4 guards, bare Mode 1 homonym zeroing, and assembly."""
from __future__ import annotations

import gzip
import json
import os
import tempfile
import unittest

from funder_set_point import teacher


def _write_gz_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as gz:
        for row in rows:
            gz.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: str, obj: object) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _write_gz_json(path: str, obj: object) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as gz:
        json.dump(obj, gz)


class TestTeacherAndAssembly(unittest.TestCase):
    def test_damped_platt_and_rule2_rule4_and_homonym_guards(self) -> None:
        xs = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]
        ys = [0, 0, 0, 1, 1, 1]
        a, b = teacher.fit_platt_damped(xs, ys)
        self.assertGreater(a, 0.0)
        self.assertLess(teacher._calibrate_p(0.1, a, b), 0.5)
        self.assertGreater(teacher._calibrate_p(0.9, a, b), 0.5)

        ror_nsf = "https://ror.org/021nxhr62"
        ror_nih = "https://ror.org/01cwqze88"
        ror_hosp = "https://ror.org/033333331"
        ror_moed = "https://ror.org/044444441"
        ror_by_id = {
            ror_nsf: {"ror_id": ror_nsf, "name": "National Science Foundation", "acronyms": ["NSF"], "labels": [], "aliases": [], "types": ["funder"]},
            ror_nih: {"ror_id": ror_nih, "name": "National Institutes of Health", "acronyms": ["NIH"], "labels": [], "aliases": [], "types": ["funder"]},
            ror_hosp: {"ror_id": ror_hosp, "name": "St. Jude Research Hospital", "acronyms": [], "labels": [], "aliases": [], "types": ["healthcare"]},
            ror_moed: {"ror_id": ror_moed, "name": "Ministry of Education", "acronyms": ["MOE"], "labels": [], "aliases": [], "types": ["government"]},
        }

        # Rule 2: bare funding scheme without an explicitly named org -> filtered
        self.assertTrue(
            teacher.is_rule2_or_rule4_teacher_hazard(
                "[TARGET] name: Horizon 2020 [WORK] cc: DE",
                {ror_nsf: 0.92},
                ror_by_id,
            )
        )
        self.assertFalse(
            teacher.is_rule2_or_rule4_teacher_hazard(
                "[TARGET] name: National Science Foundation Horizon 2020 [WORK] cc: US",
                {ror_nsf: 0.92},
                ror_by_id,
            )
        )

        # Rule 4: hospital/clinic wrapper when predicted ROR is not a matching healthcare/wrapper ROR
        self.assertTrue(
            teacher.is_rule2_or_rule4_teacher_hazard(
                "[TARGET] name: City General Hospital Research Fund",
                {ror_nsf: 0.88},
                ror_by_id,
            )
        )
        self.assertFalse(
            teacher.is_rule2_or_rule4_teacher_hazard(
                "[TARGET] name: St. Jude Research Hospital",
                {ror_hosp: 0.95},
                ror_by_id,
            )
        )

        # Bare Mode 1 homonym collision check
        homonyms = {teacher.normalize_text("Ministry of Education")}
        comp_of = {ror_moed: "c_moe", ror_nsf: "c_nsf"}
        self.assertEqual(
            teacher.is_bare_mode1_homonym_collision(
                "funder_string", "[TARGET] name: Ministry of Education", {ror_moed: 0.9}, comp_of, homonyms
            ),
            (True, "ambiguous_table"),
        )
        self.assertEqual(
            teacher.is_bare_mode1_homonym_collision(
                "work_metadata", "[TARGET] name: Ministry of Education [WORK] cc: CN", {ror_moed: 0.9}, comp_of, homonyms
            ),
            (False, None),
        )

    def test_single_file_and_shard_dir_loading_and_assemble(self) -> None:
        ror_nsf = "https://ror.org/021nxhr62"
        ror_nih = "https://ror.org/01cwqze88"
        ror_moed = "https://ror.org/044444441"
        ror_filler = "https://ror.org/099999999"

        with tempfile.TemporaryDirectory() as tmp:
            ror_dir = os.path.join(tmp, "data", "ror_records")
            _write_gz_jsonl(
                os.path.join(ror_dir, "records.jsonl.gz"),
                [
                    {"ror_id": ror_nsf, "status": "active", "name": "National Science Foundation", "acronyms": ["NSF"], "labels": [], "aliases": [], "places": [{"city": "Alexandria", "country": "United States", "cc": "US"}], "types": ["funder"], "fundref_ids": [], "relations": {}},
                    {"ror_id": ror_nih, "status": "active", "name": "National Institutes of Health", "acronyms": ["NIH"], "labels": [], "aliases": [], "places": [{"city": "Bethesda", "country": "United States", "cc": "US"}], "types": ["funder"], "fundref_ids": [], "relations": {}},
                    {"ror_id": ror_moed, "status": "active", "name": "Ministry of Education", "acronyms": [], "labels": [], "aliases": [], "places": [{"city": "Beijing", "country": "China", "cc": "CN"}], "types": ["government"], "fundref_ids": [], "relations": {}},
                    {"ror_id": ror_filler, "status": "active", "name": "Filler Org", "acronyms": [], "labels": [], "aliases": [], "places": [], "types": ["funder"], "fundref_ids": [], "relations": {}},
                ],
            )
            _write_json(os.path.join(ror_dir, "withdrawn.json"), {})
            _write_json(os.path.join(ror_dir, "fundref_to_ror.json"), {})
            _write_json(os.path.join(ror_dir, "isni_to_ror.json"), {})
            _write_json(os.path.join(ror_dir, "grid_to_ror.json"), {})
            _write_gz_json(
                os.path.join(tmp, "data", "splits", "ror_strata_metadata.json.gz"),
                {"ambiguous_homonym_norms": [teacher.normalize_text("Ministry of Education")]},
            )
            _write_json(os.path.join(tmp, "data", "splits", "unseen_ror_ids.json"), {"unseen_ror_ids": []})
            _write_gz_jsonl(os.path.join(tmp, "data", "splits", "val_works.jsonl.gz"), [])
            _write_gz_jsonl(os.path.join(tmp, "data", "splits", "test_works.jsonl.gz"), [])
            _write_gz_jsonl(os.path.join(tmp, "data", "splits", "unseen_organizations_works.jsonl.gz"), [])

            teacher_dir = os.path.join(tmp, "data", "teacher")
            _write_gz_jsonl(
                os.path.join(teacher_dir, "query_candidates.jsonl.gz"),
                [
                    {
                        "row_type": "unlabeled",
                        "item_idx": 0,
                        "item_id": "u0",
                        "mode": "work_metadata",
                        "query_text": "[TARGET] name: National Science Foundation [WORK] cc: US",
                        "candidate_ids": [ror_nsf, ror_nih, ror_filler],
                    },
                    {
                        "row_type": "unlabeled",
                        "item_idx": 1,
                        "item_id": "u1",
                        "mode": "funder_string",
                        "query_text": "[TARGET] name: Ministry of Education",
                        "candidate_ids": [ror_moed, ror_filler],
                    },
                ],
            )
            score_rows = [
                {"rid": "c0", "row_type": "calibration", "y": 1, "fold": 0, "p": 0.95},
                {"rid": "c1", "row_type": "calibration", "y": 0, "fold": 0, "p": 0.05},
                {"rid": "c2", "row_type": "calibration", "y": 1, "fold": 3, "p": 0.90},
                {"rid": "c3", "row_type": "calibration", "y": 0, "fold": 3, "p": 0.10},
                {"rid": "u_0_0", "row_type": "unlabeled", "item_idx": 0, "item_id": "u0", "mode": "work_metadata", "ror_id": ror_nsf, "p": 0.96},
                {"rid": "u_0_1", "row_type": "unlabeled", "item_idx": 0, "item_id": "u0", "mode": "work_metadata", "ror_id": ror_nih, "p": 0.02},
                {"rid": "u_0_2", "row_type": "unlabeled", "item_idx": 0, "item_id": "u0", "mode": "work_metadata", "ror_id": ror_filler, "p": 0.01},
                {"rid": "u_1_0", "row_type": "unlabeled", "item_idx": 1, "item_id": "u1", "mode": "funder_string", "ror_id": ror_moed, "p": 0.95},
                {"rid": "u_1_1", "row_type": "unlabeled", "item_idx": 1, "item_id": "u1", "mode": "funder_string", "ror_id": ror_filler, "p": 0.02},
            ]

            # 1. Single-file raw_scores.jsonl.gz mode
            single_scores = os.path.join(teacher_dir, "raw_scores.jsonl.gz")
            _write_gz_jsonl(single_scores, score_rows)
            self.assertEqual(teacher._load_score_files(single_scores), [single_scores])

            out_single = os.path.join(tmp, "out_single")
            args1 = teacher.build_parser().parse_args([
                "calibrate_and_assemble",
                "--root-dir", tmp,
                "--scores-path", single_scores,
                "--out-dir", out_single,
                "--no-mask-mentions",
            ])
            summary1 = teacher.run_calibrate_and_assemble(args1)
            self.assertIn("teacher_calibration", summary1["outputs"])
            for fn in ("teacher_calibration.json", "retriever_extra_rows.jsonl.gz", "stage2a_pretrain.jsonl.gz", "assemble_summary.json"):
                self.assertTrue(os.path.isfile(os.path.join(out_single, fn)), f"Missing {fn}")

            with gzip.open(os.path.join(out_single, "stage2a_pretrain.jsonl.gz"), "rt", encoding="utf-8") as gz:
                s2a_rows = [json.loads(line) for line in gz if line.strip()]
            u1_rows = [r for r in s2a_rows if r.get("s") == "[TARGET] name: Ministry of Education"]
            self.assertEqual(len(u1_rows), 1)
            self.assertEqual(u1_rows[0]["y"], [0.0] * len(u1_rows[0]["c"]))

            # 2. Shard directory mode (shard-00-of-02/scores.jsonl, shard-01-of-02/scores.jsonl)
            shard_dir = os.path.join(tmp, "shards")
            _write_jsonl(os.path.join(shard_dir, "shard-00-of-02", "scores.jsonl"), score_rows[:5])
            _write_jsonl(os.path.join(shard_dir, "shard-01-of-02", "scores.jsonl"), score_rows[5:])
            loaded_shards = teacher._load_score_files(shard_dir)
            self.assertEqual(len(loaded_shards), 2)

            out_shards = os.path.join(tmp, "out_shards")
            args2 = teacher.build_parser().parse_args([
                "calibrate_and_assemble",
                "--root-dir", tmp,
                "--prep-dir", teacher_dir,
                "--scores-path", shard_dir,
                "--out-dir", out_shards,
                "--retriever-only",
            ])
            teacher.run_calibrate_and_assemble(args2)
            self.assertTrue(os.path.isfile(os.path.join(out_shards, "retriever_extra_rows.jsonl.gz")))


if __name__ == "__main__":
    unittest.main()
