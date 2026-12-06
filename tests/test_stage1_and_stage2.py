"""Unit tests for Stage 1 retriever blending/InfoNCE and Stage 2 augmentations, guards, audit, and calibration."""
from __future__ import annotations

import gzip
import json
import os
import random
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from funder_set_point import stage1_retriever, stage2_set_model


def _write_gz_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as gz:
        for row in rows:
            gz.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: str, obj: object) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


class TestStage1AndStage2(unittest.TestCase):
    def test_stage1_blend_and_infonce_multi_positive_masking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_path = os.path.join(tmp, "base.jsonl.gz")
            extra_path = os.path.join(tmp, "extra.jsonl.gz")
            _write_gz_jsonl(
                base_path,
                [
                    {"query": "[TARGET] name: NSF", "pos": "r1", "pos_all": ["r1", "r2"], "negs": ["r3"], "weight": 0.5},
                    {"query": "[TARGET] name: NIH", "pos": "r2", "pos_all": ["r2"], "negs": ["r3"], "weight": 0.5},
                ],
            )
            _write_gz_jsonl(
                extra_path,
                [
                    {"query": "[TARGET] name: ERC", "pos": "r3", "weight": 1.0},
                ],
            )
            blended, meta = stage1_retriever.load_and_blend_train_rows(
                base_path,
                extra_train_rows_path=extra_path,
                base_train_weight_share=0.55,
                valid_ror_ids={"r1", "r2", "r3"},
            )
            self.assertEqual(meta["base_train_rows"], 2)
            self.assertEqual(meta["extra_train_rows"], 1)
            self.assertAlmostEqual(sum(r["weight"] for r in blended[:2]), 0.55, places=6)
            self.assertAlmostEqual(blended[2]["weight"], 0.45, places=6)

        # Multi-positive InfoNCE masking: secondary positives for the same query inside a batch are masked to -inf
        batch = [
            {"query": "q_multi", "pos": "r1", "pos_all": ["r1", "r2"], "negs": ["r3"]},
            {"query": "q_multi", "pos": "r2", "pos_all": ["r1", "r2"], "negs": ["r3"]},
        ]
        stride = 2
        pid = ["r1", "r3", "r2", "r3"]
        pos_by_query = {"q_multi": {"r1", "r2"}}
        where: dict[str, list[int]] = {}
        for j, x in enumerate(pid):
            where.setdefault(x, []).append(j)
        scores = np.zeros((2, 4), dtype=np.float32)
        mask = np.zeros_like(scores, dtype=bool)
        for i, r in enumerate(batch):
            gold_col = i * stride
            for x in pos_by_query[r["query"]]:
                for j in where.get(x, ()):
                    if j != gold_col:
                        mask[i, j] = True
        self.assertEqual(mask[0].tolist(), [False, False, True, False])
        self.assertEqual(mask[1].tolist(), [True, False, False, False])

    def test_select_epoch_modes_every_epoch_mode1(self) -> None:
        supported = ["funder_string", "funder_and_award", "assertion_set", "work_metadata", "statement_and_assertions"]
        for ep in range(4):
            chosen = stage2_set_model.select_epoch_modes(supported, ep)
            self.assertIn("funder_string", chosen)
            self.assertEqual(chosen[-1], supported[-1])
            expected_len = 2 if ep == 0 else 3
            self.assertEqual(len(chosen), expected_len)

        chosen_no_m1 = stage2_set_model.select_epoch_modes(["funder_and_award", "work_metadata"], 0)
        self.assertEqual(chosen_no_m1, ["funder_and_award", "work_metadata"])

    def test_mention_masking_nil_and_matched_supplement_neighbors(self) -> None:
        ror_nsf = "https://ror.org/021nxhr62"
        ror_child = "https://ror.org/033333331"
        ror_grandchild = "https://ror.org/033333332"
        ror_unrelated = "https://ror.org/033333333"
        ror_by_id = {
            ror_nsf: {
                "ror_id": ror_nsf,
                "name": "National Science Foundation",
                "acronyms": ["NSF"],
                "relations": {"child": [{"id": ror_child, "name": "Directorate for Engineering"}]},
            },
            ror_child: {
                "ror_id": ror_child,
                "name": "Directorate for Engineering",
                "acronyms": ["ENG"],
                "relations": {
                    "parent": [{"id": ror_nsf, "name": "National Science Foundation"}],
                    "child": [{"id": ror_grandchild, "name": "Division of Chemical Engineering"}],
                },
            },
            ror_grandchild: {
                "ror_id": ror_grandchild,
                "name": "Division of Chemical Engineering",
                "acronyms": [],
                "relations": {"parent": [{"id": ror_child, "name": "Directorate for Engineering"}]},
            },
            ror_unrelated: {
                "ror_id": ror_unrelated,
                "name": "Unrelated Foundation",
                "acronyms": ["UF"],
                "relations": {},
            },
        }
        mentions_fn = stage2_set_model.build_mention_tester(ror_by_id)

        # NIL rows never mask any candidate
        tr_nil = stage2_set_model.prepare_training_row(
            entry={"record_id": "nil_1", "assertion_idx": 0, "split_origin": "master_annotated", "named_ror_ids": []},
            cand_row={"query_text": "[TARGET] name: National Science Foundation", "merged_cands_48": [ror_nsf, ror_unrelated]},
            mode="funder_string",
            epoch_weight=1.0,
            ror_by_id=ror_by_id,
            seed=1363,
            train_positive_rors={ror_unrelated},
            mentions_fn=mentions_fn,
        )
        self.assertEqual(tr_nil["y"], [0.0, 0.0])
        self.assertNotIn("m", tr_nil)

        # matched_supplement 2-hop neighbor is masked even when in train_positive_rors
        tr_supp = stage2_set_model.prepare_training_row(
            entry={
                "record_id": "supp_2hop",
                "assertion_idx": 0,
                "split_origin": "matched_supplement",
                "named_ror_ids": [ror_grandchild],
                "ror_ids_target_only": [ror_grandchild],
            },
            cand_row={
                "query_text": "[TARGET] name: NSF Division of Chemical Engineering",
                "merged_cands_48": [ror_grandchild, ror_nsf, ror_unrelated],
            },
            mode="funder_string",
            epoch_weight=1.0,
            ror_by_id=ror_by_id,
            seed=1363,
            train_positive_rors={ror_nsf, ror_grandchild},
            mentions_fn=mentions_fn,
        )
        self.assertIn("m", tr_supp)
        self.assertEqual(tr_supp["m"][tr_supp["c"].index(ror_nsf)], 0)
        self.assertEqual(tr_supp["m"][tr_supp["c"].index(ror_grandchild)], 1)

    def test_apply_training_augmentations_and_twin_card_collision(self) -> None:
        ror_wt = "https://ror.org/029269480"
        ror_doe = "https://ror.org/01bj3aw27"
        ror_alt = "https://ror.org/099999999"
        ror_by_id = {
            ror_wt: {
                "ror_id": ror_wt,
                "name": "Wellcome Trust",
                "places": [{"city": "London", "region": "England", "country": "United Kingdom", "cc": "GB"}],
                "fundref_ids": ["100010269"],
                "relations": {"parent": [{"id": ror_alt, "name": "Wellcome Parent"}]},
            },
            ror_doe: {
                "ror_id": ror_doe,
                "name": "United States Department of Energy",
                "places": [{"city": "Washington", "region": "District of Columbia", "country": "United States", "cc": "US"}],
                "relations": {},
            },
            ror_alt: {
                "ror_id": ror_alt,
                "name": "Unrelated Foundation",
                "places": [{"city": "Boston", "region": "Massachusetts", "country": "United States", "cc": "US"}],
                "fundref_ids": ["100009999"],
                "relations": {},
            },
        }
        raw_cands = [ror_wt, ror_alt]

        # ~12% synthetic twin card collision on location-free bare Mode 1 queries
        twin_hits = 0
        for i in range(400):
            base_row = {
                "record_id": f"wt_{i}",
                "assertion_idx": 0,
                "mode": "funder_string",
                "s": "[TARGET] name: Wellcome Trust",
                "c": list(raw_cands),
                "y": [1.0, 0.0],
                "w": 1.0,
            }
            aug = stage2_set_model.apply_training_augmentations(base_row, raw_cands, ror_by_id, seed=1363, epoch_idx=0)
            aug2 = stage2_set_model.apply_training_augmentations(base_row, raw_cands, ror_by_id, seed=1363, epoch_idx=0)
            self.assertEqual(aug, aug2)
            twins = [c for c in aug["c"] if isinstance(c, str) and c.startswith("__twin__:")]
            if twins:
                twin_hits += 1
                self.assertEqual(len(twins), 1)
                self.assertTrue(twins[0].startswith(f"__twin__:{ror_wt}:"))
                self.assertEqual(aug["y"], [0.0] * len(aug["c"]))
                self.assertEqual(aug["m"], [1] * len(aug["c"]))
        self.assertGreater(twin_hits, 20)
        self.assertLess(twin_hits, 80)

        # Geo-qualified names never get twin collisions
        for geo_name in ("U.S. Department of Energy", "US Department of Energy"):
            for i in range(60):
                row = {
                    "record_id": f"geo_{i}",
                    "assertion_idx": 0,
                    "mode": "funder_string",
                    "s": f"[TARGET] name: {geo_name}",
                    "c": [ror_doe, ror_alt],
                    "y": [1.0, 0.0],
                    "w": 1.0,
                }
                aug = stage2_set_model.apply_training_augmentations(row, [ror_doe, ror_alt], ror_by_id, seed=1363, epoch_idx=0)
                self.assertFalse(any(str(c).startswith("__twin__:") for c in aug["c"]))

        # Packer tokenizes __twin__: cards with replaced loc: and stripped parent:/ID
        class _CharTok:
            cls_token_id = 1
            sep_token_id = 2
            pad_token_id = 0
            bos_token_id = None
            eos_token_id = None

            def __call__(self, texts, add_special_tokens=False, truncation=True, max_length=None):
                one = isinstance(texts, str)
                items = [texts] if one else texts
                ids = [[ord(c) for c in t][:max_length] for t in items]
                return {"input_ids": ids[0] if one else ids}

        record_texts = {
            ror_wt: "[029269480] Wellcome Trust | loc: London, England, United Kingdom, GB | type: nonprofit | parent: Wellcome Parent (099999999)",
            ror_alt: "[099999999] Unrelated Foundation | loc: Boston, US",
        }
        packer = stage2_set_model.Packer(_CharTok(), record_texts, query_max_tokens=128, card_max_tokens=200, max_tokens=1024)
        twin_cid = f"__twin__:{ror_wt}:Toronto, Ontario, Canada"
        decoded = "".join(chr(x) for x in packer._tokenize_twin_card(twin_cid))
        self.assertIn("loc: Toronto, Ontario, Canada", decoded)
        self.assertNotIn("London", decoded)
        self.assertNotIn("parent:", decoded)
        self.assertNotIn("[029269480]", decoded)

    def test_assign_training_blend_weights_real_mined_and_fallback(self) -> None:
        entries = [
            {"split_origin": "master_annotated"},
            {"split_origin": "real_mined"},
            {"split_origin": "matched_supplement"},
            {"split_origin": "synthetic_minimal_pair"},
        ]
        stage2_set_model.assign_training_blend_weights(entries, has_extra=True)
        self.assertAlmostEqual(entries[0]["sample_weight"] + entries[1]["sample_weight"], 0.65, places=6)
        self.assertAlmostEqual(entries[2]["sample_weight"], 0.23, places=6)
        self.assertAlmostEqual(entries[3]["sample_weight"], 0.12, places=6)

        fallback_entries = [
            {"split_origin": "master_annotated"},
            {"split_origin": "matched_supplement"},
        ]
        stage2_set_model.assign_training_blend_weights(fallback_entries, has_extra=False)
        self.assertAlmostEqual(fallback_entries[0]["sample_weight"], 0.55, places=6)
        self.assertAlmostEqual(fallback_entries[1]["sample_weight"], 0.45, places=6)

    def test_layer3_oof_audit_and_mode_conditioned_platt_lbfgs(self) -> None:
        zs = np.array([-4.0, -2.0, -0.5, 0.5, 1.5, 3.0, 4.5, 6.0], dtype=np.float64)
        ys = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        ws = np.ones_like(zs)
        a, b = stage2_set_model._fit_platt_lbfgs(zs, ys, ws)
        self.assertGreater(a, 0.0)
        self.assertLess(b, 0.0)

        ror_a = "https://ror.org/011111111"
        ror_b = "https://ror.org/022222222"
        with tempfile.TemporaryDirectory() as tmp:
            _write_gz_jsonl(
                os.path.join(tmp, "data/ror_records/records.jsonl.gz"),
                [
                    {"ror_id": ror_a, "name": "Alpha Fund", "acronyms": [], "relations": {}},
                    {"ror_id": ror_b, "name": "Beta Fund", "acronyms": [], "relations": {}},
                ],
            )
            _write_json(os.path.join(tmp, "data/ror_records/withdrawn.json"), {})
            _write_gz_jsonl(
                os.path.join(tmp, "data/splits/train_works.jsonl.gz"),
                [
                    {"record_id": "m1", "assertions": [{"assertion_idx": 0, "funder_name": "Alpha Fund"}], "work_ids": {"doi": "10.1/m1"}},
                    {"record_id": "m2", "assertions": [{"assertion_idx": 0, "funder_name": "Beta Fund"}], "work_ids": {"doi": "10.1/m2"}},
                    {"record_id": "s_fp", "assertions": [{"assertion_idx": 0, "funder_name": "Alpha Fund"}], "work_ids": {"doi": "10.1/sfp"}},
                ],
            )
            _write_gz_jsonl(
                os.path.join(tmp, "data/splits/train_focal_assertions.jsonl.gz"),
                [
                    {
                        "record_id": "m1",
                        "assertion_idx": 0,
                        "supported_modes": ["funder_string", "work_metadata"],
                        "split_origin": "master_annotated",
                        "discrete_split": "crossref_unmatched",
                        "label_status": "gold_human",
                        "sample_weight": 0.275,
                        "named_ror_ids": [ror_a],
                        "ror_ids_target_only": [ror_a],
                    },
                    {
                        "record_id": "m2",
                        "assertion_idx": 0,
                        "supported_modes": ["funder_string", "work_metadata"],
                        "split_origin": "master_annotated",
                        "discrete_split": "crossref_unmatched",
                        "label_status": "gold_human",
                        "sample_weight": 0.275,
                        "named_ror_ids": [ror_b],
                        "ror_ids_target_only": [ror_b],
                    },
                    {
                        "record_id": "s_fp",
                        "assertion_idx": 0,
                        "supported_modes": ["funder_string"],
                        "split_origin": "matched_supplement",
                        "discrete_split": "crossref_matched",
                        "label_status": "silver_registry",
                        "sample_weight": 0.05,
                        "named_ror_ids": [ror_b],
                        "ror_ids_target_only": [ror_b],
                    },
                ],
            )
            oof_dir = os.path.join(tmp, "oof")
            os.makedirs(oof_dir, exist_ok=True)
            pq.write_table(
                pa.Table.from_pylist([
                    {
                        "record_id": "m1", "assertion_idx": 0, "fold": 0, "mode": "funder_string",
                        "is_richest_mode": False, "split_origin": "master_annotated",
                        "discrete_split": "crossref_unmatched", "label_status": "gold_human",
                        "sample_weight": 0.475, "cands": [ror_a, ror_b], "gold_ror_ids": [ror_a],
                        "missed_gold": 0, "logits": [5.0, 1.0],
                    },
                    {
                        "record_id": "m2", "assertion_idx": 0, "fold": 0, "mode": "funder_string",
                        "is_richest_mode": False, "split_origin": "master_annotated",
                        "discrete_split": "crossref_unmatched", "label_status": "gold_human",
                        "sample_weight": 0.475, "cands": [ror_a, ror_b], "gold_ror_ids": [ror_b],
                        "missed_gold": 0, "logits": [1.0, 5.0],
                    },
                    {
                        "record_id": "m1", "assertion_idx": 0, "fold": 0, "mode": "work_metadata",
                        "is_richest_mode": True, "split_origin": "master_annotated",
                        "discrete_split": "crossref_unmatched", "label_status": "gold_human",
                        "sample_weight": 0.475, "cands": [ror_a, ror_b], "gold_ror_ids": [ror_a],
                        "missed_gold": 0, "logits": [1.5, -4.0],
                    },
                    {
                        "record_id": "m2", "assertion_idx": 0, "fold": 0, "mode": "work_metadata",
                        "is_richest_mode": True, "split_origin": "master_annotated",
                        "discrete_split": "crossref_unmatched", "label_status": "gold_human",
                        "sample_weight": 0.475, "cands": [ror_a, ror_b], "gold_ror_ids": [ror_b],
                        "missed_gold": 0, "logits": [-4.0, 1.5],
                    },
                    {
                        "record_id": "s_fp", "assertion_idx": 0, "fold": 0, "mode": "funder_string",
                        "is_richest_mode": True, "split_origin": "matched_supplement",
                        "discrete_split": "crossref_matched", "label_status": "silver_registry",
                        "sample_weight": 0.05, "cands": [ror_a, ror_b], "gold_ror_ids": [ror_b],
                        "missed_gold": 0, "logits": [6.0, -10.0],
                    },
                ]),
                os.path.join(oof_dir, "oof_fold_0.parquet"),
            )
            out_audit = os.path.join(oof_dir, "audit.json")
            out_manifest = os.path.join(oof_dir, "cleaned.json")
            out_platt = os.path.join(oof_dir, "platt.json")
            args = stage2_set_model.build_parser().parse_args([
                "audit_and_calibrate",
                "--root-dir", tmp,
                "--out-dir", oof_dir,
                "--n-folds", "1",
                "--oa-classified-csv", os.path.join(tmp, "missing.csv"),
                "--out-audit-json", out_audit,
                "--out-cleaned-manifest", out_manifest,
                "--out-platt-json", out_platt,
            ])
            stage2_set_model.cmd_audit_and_calibrate(args)
            with open(out_manifest, encoding="utf-8") as f:
                manifest = json.load(f)
            with open(out_platt, encoding="utf-8") as f:
                platt = json.load(f)
            quarantined = {tuple(k) for k in manifest["quarantined_keys"]}
            self.assertIn(("s_fp", 0), quarantined)
            self.assertNotIn(("m1", 0), quarantined)
            self.assertIn("calibration_by_mode", platt)
            self.assertLess(platt["calibration_by_mode"]["mode1"]["b"], 0.0)
            self.assertGreater(platt["calibration_by_mode"]["contextual"]["b"], 0.0)

        # Verify train_model_epochs uses pos_weight=1.0 for Mode 1 and pos_weight=2.0 for contextual modes
        recorded_pws = []

        class _FakeTensor:
            def __init__(self, data):
                self.arr = np.array(data, dtype=np.float32)

            @property
            def shape(self):
                return self.arr.shape

            def to(self, *_a, **_kw):
                return self

            def float(self):
                return self

            def expand_as(self, other):
                return _FakeTensor(np.broadcast_to(self.arr, other.arr.shape))

            def sum(self, dim=None):
                return _FakeTensor(self.arr.sum(axis=dim))

            def clamp_min(self, val):
                return _FakeTensor(np.maximum(self.arr, val))

            def mean(self):
                return _FakeTensor(self.arr.mean())

            def item(self):
                return float(self.arr)

            def backward(self):
                pass

            def __mul__(self, other):
                o = other.arr if isinstance(other, _FakeTensor) else other
                return _FakeTensor(self.arr * o)

            def __rmul__(self, other):
                return self.__mul__(other)

            def __truediv__(self, other):
                o = other.arr if isinstance(other, _FakeTensor) else other
                return _FakeTensor(self.arr / o)

            def __getitem__(self, item):
                return _FakeTensor(self.arr[item])

            def __setitem__(self, key, val):
                v = val.arr if isinstance(val, _FakeTensor) else val
                self.arr[key] = v

        def _fake_bce(inp, tgt, reduction="none", pos_weight=None):
            if pos_weight is not None:
                recorded_pws.append(pos_weight.arr.copy())
            return _FakeTensor(np.ones_like(inp.arr, dtype=np.float32))

        fake_F = SimpleNamespace(binary_cross_entropy_with_logits=_fake_bce)
        fake_torch = SimpleNamespace(
            float32=np.float32,
            bool=bool,
            bfloat16="bf16",
            tensor=lambda d, dtype=None, device=None: _FakeTensor(d),
            zeros=lambda shape, dtype=None: _FakeTensor(np.zeros(shape, dtype=dtype or np.float32)),
            optim=SimpleNamespace(
                AdamW=lambda *_a, **_kw: SimpleNamespace(step=lambda: None, zero_grad=lambda set_to_none=True: None),
                lr_scheduler=SimpleNamespace(LambdaLR=lambda *_a, **_kw: SimpleNamespace(step=lambda: None, get_last_lr=lambda: [1e-5])),
            ),
            autocast=lambda **_kw: mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None),
            nn=SimpleNamespace(utils=SimpleNamespace(clip_grad_norm_=lambda *_a: None)),
        )
        fake_nn_mod = SimpleNamespace(functional=fake_F)
        fake_torch.nn.functional = fake_F

        class _FakeModel:
            def parameters(self):
                return []

            def train(self):
                return None

            def __call__(self, ids, mask, seg, n):
                return _FakeTensor(np.zeros((2, n), dtype=np.float32))

        batch_rows = [
            {"mode": "funder_string", "s": "[TARGET] name: Alpha", "c": ["r1", "r2"], "y": [1.0, 0.0], "w": 1.0},
            {"mode": None, "s": "[TARGET] name: Beta [WORK] cc: US", "c": ["r1", "r2"], "y": [1.0, 0.0], "w": 1.0},
        ]
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "torch.nn": fake_nn_mod, "torch.nn.functional": fake_F}):
            stage2_set_model.train_model_epochs(
                model=_FakeModel(),
                packer=lambda items, dev, training=True: (None, None, None, 2),
                epoch_builders=lambda _ep: batch_rows,
                epochs=1,
                lr=1e-5,
                weight_decay=0.01,
                batch_size=4,
                rng=random.Random(1),
                dev=SimpleNamespace(type="cpu"),
                log=lambda _m: None,
                tag="test",
                pos_weight=2.0,
            )
        self.assertEqual(len(recorded_pws), 1)
        self.assertEqual(sorted(float(x[0]) for x in recorded_pws[0]), [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
