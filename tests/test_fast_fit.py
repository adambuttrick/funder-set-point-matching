"""Unit and end-to-end CPU tests for `fast_fit.py` and `jobs/fast_fit.sh`."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import random
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from sentence_transformers import SentenceTransformer
from sentence_transformers.models import Normalize, Pooling, Transformer as STTransformer
from tokenizers import Tokenizer as HFTokenizer, models, pre_tokenizers, processors
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

from types import SimpleNamespace
from funder_set_point import fast_bundle, fast_fit, fast_fit_data, stage2_set_model
from funder_set_point.data_loader import ModeIsolatedCandidateGenerator
from funder_set_point.fast_features import QueryRoutingMeta
from funder_set_point.hub_set_model import SetMatcher
from funder_set_point.candidates import FunderCandidateGenerator
from funder_set_point.data_loader import format_compact_ror_card
from funder_set_point.fast_bundle import FunderFastEngine, ensure_fast_cache, verify_fast_bundle
from funder_set_point.fast_features import NIH_UMBRELLA_ROR
from funder_set_point.fast_router import FunderBenefitRouter
from funder_set_point.fast_scorer import InteractionScorer

SEALED_ROR = "https://ror.org/088unseen0"
SEALED_NEIGHBOR_ROR = "https://ror.org/088nb0001"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_wordlevel_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    words = [
        "query", "passage", ":", ";", "|", "[", "]", "(", ")", ",", "TARGET", "SIBLINGS", "WORK", "STATEMENT",
        "name", "scheme", "award", "title", "cc", "affil_ror", "affil", "venue", "id",
        "national", "science", "foundation", "institutes", "health", "cancer", "institute",
        "environmental", "sciences", "department", "human", "services", "medical", "research",
        "council", "massachusetts", "technology", "legacy", "modern", "board", "uk", "innovation",
        "sealed", "unseen", "agency", "parent", "neighbor", "nsf", "nih", "nci", "niehs", "hhs",
        "mrc", "mit", "ukri", "us", "gb", "lk", "de", "alexandria", "colombo", "bethesda", "london",
        "berlin", "cambridge", "funded", "by", "grant", "horizon", "program", "study", "funder",
    ] + [f"q{i}" for i in range(40)]
    for w in words:
        vocab.setdefault(w, len(vocab))
        vocab.setdefault(w.lower(), len(vocab))
    tok_obj = HFTokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()
    tok_obj.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        special_tokens=[("<s>", 1), ("</s>", 2)],
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj, bos_token="<s>", eos_token="</s>", pad_token="<pad>",
        unk_token="<unk>", cls_token="<s>", sep_token="</s>",
    )
    tok.padding_side = "right"
    return tok


def _make_mini_records() -> list[dict]:
    empty_rel = {"parent": [], "child": [], "related": [], "predecessor": [], "successor": []}
    return [
        {
            "ror_id": "https://ror.org/021nxhr62", "status": "active", "name": "National Science Foundation",
            "acronyms": ["NSF"], "labels": [], "aliases": ["US NSF"],
            "places": [{"city": "Alexandria", "region": "Virginia", "country": "United States", "cc": "US"}],
            "types": ["funder", "government"], "relations": dict(empty_rel),
        },
        {
            "ror_id": "https://ror.org/04f525k22", "status": "active", "name": "National Science Foundation",
            "acronyms": ["NSF"], "labels": [], "aliases": ["NSF Sri Lanka"],
            "places": [{"city": "Colombo", "region": "Western", "country": "Sri Lanka", "cc": "LK"}],
            "types": ["funder", "government"], "relations": dict(empty_rel),
        },
        {
            "ror_id": "https://ror.org/033jnv181", "status": "active", "name": "Department of Health and Human Services",
            "acronyms": ["HHS"], "labels": [], "aliases": [],
            "places": [{"city": "Washington", "region": "District of Columbia", "country": "United States", "cc": "US"}],
            "types": ["funder", "government"],
            "relations": {**empty_rel, "child": [{"id": NIH_UMBRELLA_ROR, "name": "National Institutes of Health"}]},
        },
        {
            "ror_id": NIH_UMBRELLA_ROR, "status": "active", "name": "National Institutes of Health",
            "acronyms": ["NIH"], "labels": [], "aliases": [],
            "places": [{"city": "Bethesda", "region": "Maryland", "country": "United States", "cc": "US"}],
            "types": ["funder", "government"],
            "relations": {
                **empty_rel,
                "parent": [{"id": "https://ror.org/033jnv181", "name": "Department of Health and Human Services"}],
                "child": [
                    {"id": "https://ror.org/040gcmg81", "name": "National Cancer Institute"},
                    {"id": "https://ror.org/00j4k1h63", "name": "National Institute of Environmental Health Sciences"},
                ],
            },
        },
        {
            "ror_id": "https://ror.org/040gcmg81", "status": "active", "name": "National Cancer Institute",
            "acronyms": ["NCI"], "labels": [], "aliases": [],
            "places": [{"city": "Bethesda", "region": "Maryland", "country": "United States", "cc": "US"}],
            "types": ["funder", "healthcare"],
            "relations": {**empty_rel, "parent": [{"id": NIH_UMBRELLA_ROR, "name": "National Institutes of Health"}]},
        },
        {
            "ror_id": "https://ror.org/00j4k1h63", "status": "active",
            "name": "National Institute of Environmental Health Sciences", "acronyms": ["NIEHS"], "labels": [], "aliases": [],
            "places": [{"city": "Durham", "region": "North Carolina", "country": "United States", "cc": "US"}],
            "types": ["funder", "government"],
            "relations": {**empty_rel, "parent": [{"id": NIH_UMBRELLA_ROR, "name": "National Institutes of Health"}]},
        },
        {
            "ror_id": "https://ror.org/001aqnf71", "status": "active", "name": "UK Research and Innovation",
            "acronyms": ["UKRI"], "labels": [], "aliases": [],
            "places": [{"city": "Swindon", "region": "England", "country": "United Kingdom", "cc": "GB"}],
            "types": ["funder", "government"], "relations": dict(empty_rel),
        },
        {
            "ror_id": "https://ror.org/03x94j517", "status": "active", "name": "Medical Research Council",
            "acronyms": ["MRC"], "labels": [], "aliases": [],
            "places": [{"city": "London", "region": "England", "country": "United Kingdom", "cc": "GB"}],
            "types": ["funder", "nonprofit"], "relations": dict(empty_rel),
        },
        {
            "ror_id": "https://ror.org/042nb2s44", "status": "active", "name": "Massachusetts Institute of Technology",
            "acronyms": ["MIT"], "labels": [], "aliases": [],
            "places": [{"city": "Cambridge", "region": "Massachusetts", "country": "United States", "cc": "US"}],
            "types": ["education"], "relations": dict(empty_rel),
        },
        {
            "ror_id": "https://ror.org/099new002", "status": "active", "name": "Modern Research Board",
            "acronyms": ["MRB"], "labels": [], "aliases": [],
            "places": [{"city": "Berlin", "region": "Berlin", "country": "Germany", "cc": "DE"}],
            "types": ["funder"], "relations": dict(empty_rel),
        },
        {
            "ror_id": SEALED_ROR, "status": "active", "name": "Sealed Unseen Agency",
            "acronyms": ["SUA"], "labels": [], "aliases": [],
            "places": [{"city": "Zurich", "region": "Zurich", "country": "Switzerland", "cc": "CH"}],
            "types": ["funder"],
            "relations": {**empty_rel, "parent": [{"id": SEALED_NEIGHBOR_ROR, "name": "Sealed Neighbor Parent"}]},
        },
        {
            "ror_id": SEALED_NEIGHBOR_ROR, "status": "active", "name": "Sealed Neighbor Parent",
            "acronyms": ["SNP"], "labels": [], "aliases": [],
            "places": [{"city": "Zurich", "region": "Zurich", "country": "Switzerland", "cc": "CH"}],
            "types": ["funder"],
            "relations": {**empty_rel, "child": [{"id": SEALED_ROR, "name": "Sealed Unseen Agency"}]},
        },
    ]


def _make_tiny_retriever(out_dir: Path, tok: PreTrainedTokenizerFast, hidden_size: int = 32) -> Path:
    torch.manual_seed(42)
    cfg = XLMRobertaConfig(
        vocab_size=len(tok), hidden_size=hidden_size, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=hidden_size * 2, max_position_embeddings=192,
        pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
    )
    base = out_dir.parent / f"{out_dir.name}_base"
    XLMRobertaModel(cfg).save_pretrained(base)
    tok.save_pretrained(base)
    st = SentenceTransformer(
        modules=[STTransformer(str(base), max_seq_length=128), Pooling(hidden_size, pooling_mode_mean_tokens=True), Normalize()]
    )
    st.save(str(out_dir))
    (out_dir / "retriever_config.json").write_text(
        json.dumps({"relation_cap": 6, "max_other_names": 10, "record_length": 64, "query_length": 64}),
        encoding="utf-8",
    )
    return out_dir


def _make_tiny_set_model(out_dir: Path, tok: PreTrainedTokenizerFast, *, seed: int, hidden_size: int = 32, head_bias: float = -0.3) -> Path:
    torch.manual_seed(seed)
    cfg = BertConfig(
        vocab_size=len(tok), hidden_size=hidden_size, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=hidden_size * 2, max_position_embeddings=512, pad_token_id=tok.pad_token_id,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    BertModel(cfg).save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    head = torch.nn.Linear(hidden_size, 1)
    with torch.no_grad():
        head.bias.fill_(head_bias)
    save_file(
        {"weight": head.weight.detach().float().contiguous(), "bias": head.bias.detach().float().contiguous()},
        str(out_dir / "head.safetensors"),
    )
    (out_dir / "set_model_config.json").write_text(
        json.dumps({
            "query_max_tokens": 64, "card_max_tokens": 32, "max_tokens": 480, "threshold": 0.5,
            "calibration": {"a": 1.0, "b": 0.0},
            "calibration_by_mode": {"mode1": {"a": 0.9, "b": -0.05}, "contextual": {"a": 1.05, "b": -0.1}},
        }),
        encoding="utf-8",
    )
    return out_dir


def _write_jsonl_gz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class TestFastFitPrimitives(unittest.TestCase):
    def test_reserve_for_gate_determinism_and_rate(self) -> None:
        q = "[TARGET] name: National Science Foundation"
        expected = int.from_bytes(hashlib.sha256(q.strip().lower().encode("utf-8")).digest()[:8], "big") % 10 == 0
        self.assertEqual(fast_fit.reserve_for_gate(q), expected)
        self.assertEqual(fast_fit.reserve_for_gate("  " + q.upper() + "\n"), expected)
        n = 2000
        rate = sum(fast_fit.reserve_for_gate(f"[TARGET] name: Funder {i}") for i in range(n)) / n
        self.assertGreater(rate, 0.07)
        self.assertLess(rate, 0.13)

    def test_set_loss_masking_multi_positive_and_gradients(self) -> None:
        logits = torch.tensor(
            [[1.5, -1.0, 0.4, 2.0, 9.0], [0.2, 0.8, -0.5, -1.2, 5.0]],
            dtype=torch.float32, requires_grad=True,
        )
        # Slot 3 is mention-masked (-1.0), slot 4 is invalid padding.
        targets = torch.tensor([[1.0, 0.0, 1.0, -1.0, 1.0], [0.0, 1.0, 0.0, -1.0, 0.0]], dtype=torch.float32)
        valid = torch.tensor([[True, True, True, True, False], [True, True, True, True, False]])

        loss = fast_fit.set_loss(logits, targets, valid)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        assert logits.grad is not None
        self.assertTrue(torch.isfinite(logits.grad).all().item())
        # Masked (-1.0) and invalid slots must carry zero gradient.
        self.assertEqual(float(logits.grad[:, 3:].abs().max().item()), 0.0)
        self.assertGreater(float(logits.grad[:, :3].abs().max().item()), 0.0)

        # Mutating logits on masked/invalid slots must not change the scalar loss.
        logits_mut = logits.detach().clone()
        logits_mut[:, 3] = -25.0
        logits_mut[:, 4] = 42.0
        loss_mut = fast_fit.set_loss(logits_mut, targets, valid)
        self.assertAlmostEqual(float(loss.item()), float(loss_mut.item()), places=6)

        # Weighted loss with zero weight on row 1 matches row 0 unweighted loss.
        loss_r0 = fast_fit.set_loss(logits.detach()[:1], targets[:1], valid[:1])
        loss_w = fast_fit.set_loss(logits.detach(), targets, valid, row_weights=torch.tensor([3.0, 0.0]))
        self.assertAlmostEqual(float(loss_r0.item()), float(loss_w.item()), places=6)

        # Empty batch returns finite zero.
        empty = fast_fit.set_loss(torch.empty((0, 4)), torch.empty((0, 4)), torch.empty((0, 4), dtype=torch.bool))
        self.assertEqual(float(empty.item()), 0.0)

    def test_shortlist_twin_augmentation_preserves_width_and_zeros_labels(self) -> None:
        self.assertFalse(hasattr(fast_fit, "apply_shortlist_augmentations"))
        ror_by_id = {r["ror_id"]: dict(r) for r in _make_mini_records()}
        gold = "https://ror.org/040gcmg81"  # National Cancer Institute (US)
        ror_by_id[gold]["fundref_ids"] = ["100000054"]
        ror_by_id["https://ror.org/001aqnf71"]["fundref_ids"] = ["501100000265"]
        short_c = [gold, "https://ror.org/001aqnf71", "https://ror.org/03x94j517", "https://ror.org/042nb2s44"]

        triggered = None
        for idx in range(500):
            row = {
                "record_id": f"rec:{idx}", "assertion_idx": 0, "mode": "funder_string",
                "s": "[TARGET] name: National Cancer Institute",
                "c": list(short_c), "y": [1.0, 0.0, 0.0, 0.0], "m": [1, 0, 1, 1], "w": 1.0,
            }
            aug = stage2_set_model.apply_training_augmentations(row, short_c, ror_by_id, seed=1363, epoch_idx=0, preserve_width=True)
            if any(c.startswith("__twin__:") for c in aug["c"]):
                triggered = aug
                break

        self.assertIsNotNone(triggered)
        assert triggered is not None
        self.assertEqual(len(triggered["c"]), 4)
        self.assertIn(gold, triggered["c"])
        twins = [c for c in triggered["c"] if c.startswith(f"__twin__:{gold}:")]
        self.assertEqual(len(twins), 1)
        self.assertEqual(triggered["y"], [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(triggered["m"], [1, 1, 1, 1])
        self.assertEqual(len(set(triggered["c"]) & set(short_c)), 3)

        # Single-slot gold shortlist must skip twin injection when preserve_width=True.
        for idx in range(200):
            single_row = {
                "record_id": f"single:{idx}", "assertion_idx": 0, "mode": "funder_string",
                "s": "[TARGET] name: National Cancer Institute",
                "c": [gold], "y": [1.0], "w": 1.0, "gold_ror_ids": [gold],
            }
            aug_s = stage2_set_model.apply_training_augmentations(single_row, [gold], ror_by_id, seed=1363, epoch_idx=0, preserve_width=True)
            self.assertEqual(aug_s["c"], [gold])

        # Geo qualifier in [TARGET] name suppresses twin injection across all seeds.
        for idx in range(200):
            geo_row = {
                "record_id": f"rec:{idx}", "assertion_idx": 0, "mode": "funder_string",
                "s": "[TARGET] name: National Cancer Institute United States",
                "c": list(short_c), "y": [1.0, 0.0, 0.0, 0.0], "w": 1.0,
            }
            aug_geo = stage2_set_model.apply_training_augmentations(geo_row, short_c, ror_by_id, seed=1363, epoch_idx=0, preserve_width=True)
            self.assertFalse(any(c.startswith("__twin__:") for c in aug_geo["c"]))

        # Missed-gold positive shortlist (y all 0, non-empty gold_ror_ids) must NEVER receive NIL [WORK] bleed.
        for idx in range(200):
            missed_pos_row = {
                "record_id": f"missed:{idx}", "assertion_idx": 0, "mode": "work_metadata",
                "s": "[TARGET] name: National Cancer Institute [WORK] cc: US",
                "c": list(short_c[1:]), "y": [0.0, 0.0, 0.0], "w": 1.0, "gold_ror_ids": [gold],
            }
            aug_m = stage2_set_model.apply_training_augmentations(missed_pos_row, short_c[1:], ror_by_id, seed=1363, epoch_idx=0, preserve_width=True)
            self.assertNotIn("affil_ror:", aug_m["s"])

        # True NIL (y all 0, empty gold_ror_ids) DOES get [WORK] bleed picking from short_c.
        bleed_seen = False
        for idx in range(200):
            nil_row = {
                "record_id": f"nil:{idx}", "assertion_idx": 0, "mode": "work_metadata",
                "s": "[TARGET] name: Unknown Funder [WORK] cc: US",
                "c": list(short_c), "y": [0.0, 0.0, 0.0, 0.0], "w": 1.0, "gold_ror_ids": [],
            }
            aug_nil = stage2_set_model.apply_training_augmentations(nil_row, short_c, ror_by_id, seed=1363, epoch_idx=0, preserve_width=True)
            if "affil_ror:" in aug_nil["s"]:
                bleed_seen = True
                self.assertTrue(any(cid in aug_nil["s"] for cid in short_c))
                break
        self.assertTrue(bleed_seen)

        # Sibling ID perturbation must pick a non-gold distractor even when gold is last in cands,
        # and must fall back to strip_only when all candidates are gold.
        gold_last = ["https://ror.org/001aqnf71", "https://ror.org/03x94j517", gold]
        for idx in range(200):
            sib_row = {
                "record_id": f"sib:{idx}", "assertion_idx": 0, "mode": "assertion_set",
                "s": "[TARGET] name: National Cancer Institute [SIBLINGS] name: UKRI ; id: fundref:501100000265",
                "c": list(gold_last), "y": [0.0, 0.0, 1.0], "w": 1.0, "gold_ror_ids": [gold],
            }
            aug_sib = stage2_set_model.apply_training_augmentations(sib_row, gold_last, ror_by_id, seed=1363, epoch_idx=0, preserve_width=True)
            self.assertNotIn("100000054", aug_sib["s"])
            self.assertNotIn(gold, aug_sib["s"])
        for idx in range(200):
            all_gold_row = {
                "record_id": f"allg:{idx}", "assertion_idx": 0, "mode": "assertion_set",
                "s": "[TARGET] name: National Cancer Institute [SIBLINGS] name: UKRI ; id: fundref:501100000265",
                "c": [gold], "y": [1.0], "w": 1.0, "gold_ror_ids": [gold],
            }
            aug_ag = stage2_set_model.apply_training_augmentations(all_gold_row, [gold], ror_by_id, seed=1363, epoch_idx=0, preserve_width=True)
            self.assertNotIn("100000054", aug_ag["s"])
            self.assertNotIn(gold, aug_ag["s"])

    def test_parser_production_defaults(self) -> None:
        args = fast_fit.build_parser().parse_args([
            "--retriever-dir", "ret", "--fold0-set-model", "f0", "--final-set-model", "fin",
            "--train-candidates-parquet", "c.parquet", "--oof-dir", "oof",
            "--cleaned-manifest", "m.json", "--work-dir", "w", "--out-bundle-dir", "out",
        ])
        self.assertEqual((args.query_max_tokens, args.record_max_tokens, args.query_tokens, args.record_tokens), (384, 128, 96, 96))
        self.assertEqual((args.cap, args.dense_k, args.align_k, args.align_dense_k), (48, 32, 16, 8))
        self.assertEqual((args.scorer_s1_epochs, args.scorer_s1_lr, args.scorer_s1_batch), (4, 5e-4, 384))
        self.assertEqual((args.scorer_s2_epochs, args.scorer_s2_lr, args.scorer_s2_batch), (5, 1e-4, 256))
        self.assertEqual((args.gate_epochs, args.gate_lr, args.gate_batch), (14, 2e-3, 512))
        self.assertEqual((args.reviewer_s1_epochs, args.reviewer_s1_lr, args.reviewer_s1_keep), (1, 7e-6, 0.35))
        self.assertEqual((args.reviewer_s2_epochs, args.reviewer_s2_lr, args.calib_s2_epochs), (3, 3.5e-6, 2))
        self.assertEqual((args.reviewer_batch_tokens, args.reviewer_batch_size, args.pos_weight, args.card_id_dropout), (32768, 16, 2.0, 0.75))
        self.assertEqual((args.stage2a_limit, args.workers, args.device, args.seed), (0, 8, "auto", 1363))

    def test_clone_scorer_shares_table_without_mutating_source(self) -> None:
        sentinel_table = object()
        src = InteractionScorer(hidden_dim=16, table=sentinel_table, align_k=6, align_dense_k=3, lex_cap=10)
        clone = fast_fit._clone_scorer(src, sentinel_table, torch.device("cpu"))
        self.assertIs(clone.table, sentinel_table)
        with torch.no_grad():
            clone.model.head.bias.add_(5.0)
        self.assertFalse(torch.allclose(src.model.head.bias, clone.model.head.bias))

    def test_shell_job_syntax_and_executable(self) -> None:
        script = REPO_ROOT / "jobs" / "fast_fit.sh"
        self.assertTrue(script.is_file())
        self.assertTrue(os.access(script, os.X_OK), "jobs/fast_fit.sh must be executable")
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=res.stderr)


class TestFastFitEndToEndCPU(unittest.TestCase):
    def _build_fixture(self, tmp: Path) -> dict[str, Path]:
        root = tmp / "dataset"
        ror_dir = root / "data" / "ror_records"
        lookups_dir = root / "data" / "lookups"
        splits_dir = root / "data" / "splits"
        s2a_dir = root / "data" / "stage2a_pretrain"
        for d in (ror_dir, lookups_dir, splits_dir, s2a_dir):
            d.mkdir(parents=True, exist_ok=True)

        records = _make_mini_records()
        _write_jsonl_gz(ror_dir / "records.jsonl.gz", records)
        (ror_dir / "withdrawn.json").write_text("{}", encoding="utf-8")
        (ror_dir / "fundref_to_ror.json").write_text(
            json.dumps({"100000001": ["https://ror.org/021nxhr62"], "100000054": ["https://ror.org/040gcmg81"]}),
            encoding="utf-8",
        )
        (ror_dir / "isni_to_ror.json").write_text("{}", encoding="utf-8")
        (ror_dir / "grid_to_ror.json").write_text("{}", encoding="utf-8")
        (lookups_dir / "ambiguous_funder_names_ror.json").write_text(
            json.dumps({
                "ambiguous_names": {
                    "National Science Foundation": {"distinct_ror_ids": ["https://ror.org/021nxhr62", "https://ror.org/04f525k22"]},
                    "NSF": {"distinct_ror_ids": ["https://ror.org/021nxhr62", "https://ror.org/04f525k22"]},
                }
            }),
            encoding="utf-8",
        )
        (lookups_dir / "scheme_to_ror_candidates.json").write_text(
            json.dumps({"schemes": {"Horizon Program": {"ror_ids": ["https://ror.org/021nxhr62", "https://ror.org/03x94j517"]}}}),
            encoding="utf-8",
        )
        (lookups_dir / "nih_ic_to_ror.json").write_text(
            json.dumps({"CA": "https://ror.org/040gcmg81", "ES": "https://ror.org/00j4k1h63"}),
            encoding="utf-8",
        )
        (lookups_dir / "ukri_council_to_ror.json").write_text(json.dumps({"MR": "https://ror.org/03x94j517"}), encoding="utf-8")
        (splits_dir / "unseen_ror_ids.json").write_text(
            json.dumps({"all_sealed_unseen_ror_ids": [SEALED_ROR], "active_unseen_rors": [SEALED_ROR]}),
            encoding="utf-8",
        )
        _write_jsonl_gz(
            splits_dir / "ror_strata_metadata.json.gz",
            [{"ambiguous_homonym_norms": ["National Science Foundation", "NSF"]}],
        )

        tok = _build_wordlevel_tokenizer()
        ret_dir = _make_tiny_retriever(tmp / "retriever", tok)
        s2a_model = _make_tiny_set_model(tmp / "stage2a_model", tok, seed=101)
        fold0_model = _make_tiny_set_model(tmp / "fold0_model", tok, seed=202)
        final_model = _make_tiny_set_model(tmp / "final_model", tok, seed=303)

        public_rors = [r["ror_id"] for r in records if r["ror_id"] not in (SEALED_ROR, SEALED_NEIGHBOR_ROR)]
        # Stage 2A rows: mix of startlux_unlabeled (including Mode 1 homonym) + messy_synthetic (including multi-ROR & sealed/neighbor drops).
        s2a_rows = [
            {
                "record_id": "sl_hom", "assertion_idx": 0, "mode": "funder_string", "src": "startlux_unlabeled",
                "s": "[TARGET] name: National Science Foundation", "c": public_rors[:8],
                "y": [0.0] * 8, "m": [1] * 8, "w": 0.1,
            },
            {
                "record_id": "sl_ctx_1", "assertion_idx": 0, "mode": "work_metadata", "src": "startlux_unlabeled",
                "s": "[TARGET] name: National Cancer Institute [WORK] cc: US", "c": public_rors[:8],
                "y": [0.0, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0], "m": [1, 1, 1, 0, 1, 1, 1, 1], "w": 0.1,
            },
            {
                "record_id": "sl_sealed_drop", "assertion_idx": 0, "mode": "funder_string", "src": "startlux_unlabeled",
                "s": "[TARGET] name: Sealed Unseen Agency", "c": [SEALED_ROR, *public_rors[:7]],
                "y": [0.95] + [0.0] * 7, "m": [1] * 8, "w": 0.1,
            },
            {
                "record_id": "syn_sealed_direct", "assertion_idx": 0, "mode": "funder_string", "src": "messy_synthetic",
                "s": "[TARGET] name: Sealed Unseen Agency", "c": [SEALED_ROR, *public_rors[:7]],
                "y": [1.0] + [0.0] * 7, "m": [1] * 8, "w": 0.05,
            },
            {
                "record_id": "syn_sealed_neighbor", "assertion_idx": 0, "mode": "funder_string", "src": "messy_synthetic",
                "s": "[TARGET] name: Sealed Neighbor Parent", "c": [SEALED_NEIGHBOR_ROR, *public_rors[:7]],
                "y": [1.0] + [0.0] * 7, "m": [1] * 8, "w": 0.05,
            },
            {
                "record_id": "syn_multi", "assertion_idx": 0, "mode": "funder_string", "src": "messy_synthetic",
                "s": "[TARGET] name: NIEHS, NIH", "c": public_rors[:8],
                "y": [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0], "m": [1] * 8, "w": 0.05,
            },
        ]
        # Add enough varied queries so reserve_for_gate (~10%) populates both reserved and non-reserved splits.
        templates = [
            ("National Cancer Institute", "https://ror.org/040gcmg81"),
            ("Medical Research Council", "https://ror.org/03x94j517"),
            ("UK Research and Innovation", "https://ror.org/001aqnf71"),
            ("Modern Research Board", "https://ror.org/099new002"),
            ("Massachusetts Institute of Technology", "https://ror.org/042nb2s44"),
        ]
        for i in range(24):
            nm, g_rid = templates[i % len(templates)]
            q_s = f"[TARGET] name: {nm} q{i}" if i % 2 == 0 else f"[TARGET] name: {nm} [WORK] cc: US ; venue: study q{i}"
            mode = "funder_string" if i % 2 == 0 else "work_metadata"
            c_list = list(public_rors[:8])
            if g_rid not in c_list:
                c_list[-1] = g_rid
            s2a_rows.append({
                "record_id": f"syn_{i}", "assertion_idx": 0, "mode": mode, "src": "messy_synthetic",
                "s": q_s, "c": c_list, "y": [1.0 if r == g_rid else 0.0 for r in c_list], "m": [1] * len(c_list), "w": 0.05,
            })
        _write_jsonl_gz(s2a_dir / "train.jsonl.gz", s2a_rows)

        # Stage 2B works, focals, train_candidates.parquet, oof_fold_{0..4}.parquet, cleaned manifest, platt_params.json.
        works, focals, cand_rows = [], [], []
        oof_by_fold: dict[int, list[dict]] = {f: [] for f in range(5)}
        renorm_weights: dict[str, float] = {}
        quarantined_keys = [["work_q", 0]]

        specs = [
            # (record_id, fold, origin, fname, gold_m1, gold_ctx, modes, cc)
            ("w_f0_m1", 0, "master_annotated", "National Cancer Institute", ["https://ror.org/040gcmg81"], ["https://ror.org/040gcmg81"], ["funder_string", "work_metadata"], "US"),
            ("w_f0_m2", 0, "master_annotated", "Medical Research Council", ["https://ror.org/03x94j517"], ["https://ror.org/03x94j517"], ["funder_string", "statement_and_assertions"], "GB"),
            ("w_f0_nil", 0, "master_annotated", "National Science Foundation", [], ["https://ror.org/021nxhr62"], ["funder_string", "work_metadata"], "US"),
            ("w_f0_syn", 0, "synthetic_minimal_pair", "Modern Research Board", ["https://ror.org/099new002"], ["https://ror.org/099new002"], ["funder_string"], "DE"),
            ("work_q", 0, "matched_supplement", "UK Research and Innovation", ["https://ror.org/001aqnf71"], ["https://ror.org/001aqnf71"], ["funder_string"], "GB"),
        ]
        for i in range(20):
            fold = 1 + (i % 4)
            nm, g_rid = templates[i % len(templates)]
            is_multi = (i % 5 == 0)
            g_list = [NIH_UMBRELLA_ROR, "https://ror.org/00j4k1h63"] if is_multi else [g_rid]
            fn = "NIEHS, NIH" if is_multi else f"{nm} q{i}"
            origin = "master_annotated" if i % 3 != 0 else "matched_supplement"
            specs.append((f"w_tr_{i}", fold, origin, fn, g_list, g_list, ["funder_string", "work_metadata"], "US"))

        kept_specs = [sp for sp in specs if sp[0] != "work_q"]
        w_each = round(1.0 / len(kept_specs), 8)
        for rid, fold, origin, fn, g_m1, g_ctx, modes, cc in specs:
            works.append({
                "record_id": rid, "split_origin": origin, "work_ids": {"doi": f"10.1000/{rid}"},
                "funding_statement": f"Funded by {fn} in {cc}.",
                "assertions": [{"assertion_idx": 0, "funder_name": fn, "asserted_funder_ids": [], "funding_scheme": [], "award_ids": [], "award_title": [], "is_trainable_focal": True}],
                "work_context": {"affiliation_countries": [cc], "affiliation_rors": ["https://ror.org/042nb2s44"], "affiliation_strings": ["MIT"], "venue": "study"},
            })
            focals.append({
                "record_id": rid, "assertion_idx": 0, "split": "train", "split_origin": origin,
                "discrete_split": origin, "label_status": "gold_human",
                "named_ror_ids": g_ctx, "ror_ids_target_only": g_m1, "is_nil": not bool(g_ctx),
                "supported_modes": modes, "sample_weight": w_each,
            })
            if rid != "work_q":
                renorm_weights[f"{rid}::0"] = w_each
            for m in modes:
                if m == "funder_string":
                    q_t = f"[TARGET] name: {fn}"
                elif m == "work_metadata":
                    q_t = f"[TARGET] name: {fn} [WORK] cc: {cc} ; affil_ror: https://ror.org/042nb2s44 ; venue: study"
                else:
                    q_t = f"[TARGET] name: {fn} [WORK] cc: {cc} [STATEMENT] Funded by {fn} in {cc}."
                gold_m = g_m1 if m == "funder_string" else g_ctx
                pool = list(public_rors[:8])
                for g in gold_m:
                    if g not in pool:
                        pool[-1] = g
                cand_rows.append({
                    "record_id": rid, "assertion_idx": 0, "mode": m, "query_text": q_t,
                    "dense_top32": pool[:6], "merged_cands_48": pool, "gold_ror_ids": gold_m,
                    "sample_weight": w_each, "split_origin": origin,
                })
                oof_by_fold[fold].append({
                    "record_id": rid, "assertion_idx": 0, "fold": fold, "mode": m,
                    "is_richest_mode": (m == modes[-1]), "split_origin": origin,
                    "discrete_split": origin, "label_status": "gold_human", "sample_weight": w_each,
                    "cands": list(reversed(pool)), "gold_ror_ids": gold_m, "missed_gold": 0,
                    "logits": [2.5 if r in gold_m else -2.5 for r in reversed(pool)],
                })

        _write_jsonl_gz(splits_dir / "train_works.jsonl.gz", works)
        _write_jsonl_gz(splits_dir / "train_focal_assertions.jsonl.gz", focals)

        cand_pq = tmp / "train_candidates.parquet"
        pq.write_table(pa.Table.from_pylist(cand_rows), str(cand_pq))
        oof_dir = tmp / "oof"
        oof_dir.mkdir(parents=True, exist_ok=True)
        for f, rows in oof_by_fold.items():
            pq.write_table(pa.Table.from_pylist(rows), str(oof_dir / f"oof_fold_{f}.parquet"))

        cleaned_manifest = tmp / "cleaned_train_focal_manifest.json"
        cleaned_manifest.write_text(
            json.dumps({
                "quarantined_count": 1, "quarantined_keys": quarantined_keys,
                "quarantine_reasons": {"work_q::0": "test_quarantine"},
                "renormalized_weights": renorm_weights,
            }),
            encoding="utf-8",
        )
        platt_json = tmp / "platt_params.json"
        platt_json.write_text(
            json.dumps({
                "a": 0.95, "b": -0.05,
                "calibration_by_mode": {"mode1": {"a": 0.9, "b": -0.1}, "contextual": {"a": 1.0, "b": -0.05}},
                "threshold": 0.5,
            }),
            encoding="utf-8",
        )
        return {
            "root": root, "ror_dir": ror_dir, "lookups_dir": lookups_dir, "retriever": ret_dir,
            "s2a_model": s2a_model, "fold0_model": fold0_model, "final_model": final_model,
            "cand_pq": cand_pq, "oof_dir": oof_dir, "cleaned_manifest": cleaned_manifest, "platt_json": platt_json,
        }

    def test_end_to_end_pipeline_caches_engine_and_idempotent_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fx = self._build_fixture(tmp)
            work_dir = tmp / "fast_work"
            bundle_dir = tmp / "fast_bundle"
            cache_fp = tmp / "fast_cache.safetensors"
            cache_q = tmp / "fast_cache_int8.safetensors"

            # Intercept stage2a StartLux teacher probabilities so sl_sealed_drop deterministically hits sealed_unseen >= 0.5.
            orig_probs = fast_fit.SetMatcher.probabilities

            def _probs_with_sealed(self_sm, items, *a, **kw):
                out = orig_probs(self_sm, items, *a, **kw)
                for i, (q_text, cands) in enumerate(items):
                    if "Sealed Unseen Agency" in q_text:
                        out[i] = [(r, 0.92 if r == SEALED_ROR else 0.05) for r in cands]
                return out

            order_log: list[str] = []
            token_devices: list[str] = []
            orig_lex = fast_fit._compute_lexical_pools_pre_cuda
            orig_open = fast_fit._open_raw_index
            orig_chunks = fast_fit._build_aligned_chunks

            def _track_lex(*a, **kw):
                order_log.append("pre_cuda_lex")
                self.assertEqual(order_log, ["pre_cuda_lex"])
                self.assertEqual(torch.cuda.is_initialized(), cuda_init_before)
                return orig_lex(*a, **kw)

            def _track_open(*a, **kw):
                order_log.append("open_index")
                return orig_open(*a, **kw)

            token_pinned: list[bool] = []

            def _track_chunks(*a, **kw):
                batch_out, metas_out = orig_chunks(*a, **kw)
                token_devices.append(batch_out.tokens.device.type)
                token_pinned.append(bool(batch_out.tokens.is_pinned()))
                return batch_out, metas_out

            cli_args = [
                "--root-dir", str(fx["root"]),
                "--retriever-dir", str(fx["retriever"]),
                "--stage2a-teacher-model", str(fx["s2a_model"]),
                "--fold0-set-model", str(fx["fold0_model"]),
                "--final-set-model", str(fx["final_model"]),
                "--train-candidates-parquet", str(fx["cand_pq"]),
                "--oof-dir", str(fx["oof_dir"]),
                "--cleaned-manifest", str(fx["cleaned_manifest"]),
                "--stage2-platt-json", str(fx["platt_json"]),
                "--work-dir", str(work_dir),
                "--out-bundle-dir", str(bundle_dir),
                "--build-fast-cache", str(cache_fp),
                "--build-quantized-cache", str(cache_q),
                "--query-max-tokens", "64", "--record-max-tokens", "64",
                "--query-tokens", "16", "--record-tokens", "16",
                "--cap", "10", "--dense-k", "6", "--align-k", "6", "--align-dense-k", "3",
                "--scorer-s1-epochs", "1", "--scorer-s1-batch", "8",
                "--scorer-s2-epochs", "1", "--scorer-s2-batch", "8",
                "--gate-epochs", "2", "--gate-batch", "8",
                "--reviewer-s1-epochs", "1", "--reviewer-s1-keep", "0.5",
                "--reviewer-s2-epochs", "1", "--calib-s2-epochs", "1",
                "--reviewer-batch-size", "4", "--reviewer-batch-tokens", "2048",
                "--workers", "1", "--device", "cpu", "--seed", "1363",
            ]

            with (
                mock.patch.object(fast_fit.SetMatcher, "probabilities", _probs_with_sealed),
                mock.patch.object(fast_fit, "_compute_lexical_pools_pre_cuda", side_effect=_track_lex),
                mock.patch.object(fast_fit, "_open_raw_index", side_effect=_track_open),
                mock.patch.object(fast_fit, "_build_aligned_chunks", side_effect=_track_chunks),
            ):
                cuda_init_before = torch.cuda.is_initialized()
                summary = fast_fit.main(cli_args)

            # Pre-CUDA lexical pool ran strictly before opening the interaction index, and tokens stayed pageable on CPU.
            self.assertEqual(order_log[:2], ["pre_cuda_lex", "open_index"])
            self.assertEqual(len(token_devices), 2)
            self.assertTrue(all(d == "cpu" for d in token_devices))
            self.assertTrue(all(not p for p in token_pinned))
            self.assertFalse((work_dir / "raw_passage_cache.safetensors").exists())

            # Verify sealed unseen and 1-hop neighbor filtering on Stage 2A prepared parquet.
            s2a_prep = pq.read_table(str(work_dir / "stage2a_prepared.parquet")).to_pylist()
            self.assertGreater(len(s2a_prep), 15)
            for row in s2a_prep:
                self.assertNotIn("Sealed Unseen Agency", row["s"])
                self.assertNotIn("Sealed Neighbor Parent", row["s"])
                for rid, tv in zip(row["cands_48"], row["targets"], strict=True):
                    if rid == SEALED_ROR:
                        self.assertLess(tv, 0.0)
            s1_done = json.loads((work_dir / "step1_stage2a_distill.done").read_text(encoding="utf-8"))
            self.assertGreaterEqual(s1_done["counts"].get("dropped_sealed_startlux", 0), 1)
            self.assertGreaterEqual(s1_done["counts"].get("dropped_sealed_neighbor_synth", 0), 2)
            self.assertGreaterEqual(s1_done["counts"].get("startlux_homonym_zeroed", 0), 1)

            # Verify scorer checkpoints, fold-0 dual Platt calibration, reviewer, router, bundle, and caches.
            for ckpt in ("scorer_stage1.safetensors", "scorer_fold0.safetensors", "scorer.safetensors"):
                sc, meta = InteractionScorer.load(work_dir / ckpt, device="cpu")
                self.assertEqual(sc.hidden_dim, 32)
                self.assertEqual(int(meta["query_tokens"]), 16)

            cal = json.loads((work_dir / "calib_fold0" / "platt_params.json").read_text(encoding="utf-8"))
            self.assertGreater(cal["n_mode1_rows"], 0)
            self.assertGreater(cal["n_contextual_rows"], 0)
            for blk in (cal["calibration"], cal["calibration_by_mode"]["mode1"], cal["calibration_by_mode"]["contextual"]):
                self.assertTrue(math.isfinite(blk["a"]) and blk["a"] > 0.0)
                self.assertTrue(math.isfinite(blk["b"]))
            # Fold-0 calibration excluded synthetic_minimal_pair (w_f0_syn) and quarantined work_q -> 3 real fold0 assertions x 2 modes = 6 rows.
            self.assertEqual(cal["n_cal_rows"], 6)

            rt = FunderBenefitRouter.load(work_dir / "router.safetensors", scorer_sha=work_dir / "scorer.safetensors", reviewer_sha=work_dir / "reviewer.safetensors")
            self.assertEqual(rt.calibration_by_mode, cal["calibration_by_mode"])

            manifest = verify_fast_bundle(bundle_dir, fx["ror_dir"], allow_new_records=False)
            self.assertEqual(manifest["schema"], "funder-fast-v1")
            self.assertEqual(summary["schema"], "funder-fast-v1")
            self.assertTrue(cache_fp.is_file() and cache_q.is_file())
            self.assertFalse(ensure_fast_cache(bundle_dir, fx["ror_dir"], cache_fp, quantize_index=False, device="cpu", allow_new_records=False))
            self.assertFalse(ensure_fast_cache(bundle_dir, fx["ror_dir"], cache_q, quantize_index=True, device="cpu", allow_new_records=False))

            # Load produced bundle in FunderFastEngine and score Mode 1 and Mode 5 queries.
            records = _make_mini_records()
            card_texts = {r["ror_id"]: format_compact_ror_card(r) for r in records}
            gen = FunderCandidateGenerator(root_dir=str(fx["root"]), records_dir=str(fx["ror_dir"]), lookups_dir=str(fx["lookups_dir"]))
            engine = FunderFastEngine.from_pretrained(
                bundle_dir, records=records, records_dir=fx["ror_dir"], card_texts=card_texts,
                gen=gen, device="cpu", fast_cache=cache_fp, quantize_index=False, compile_reviewer=False,
            )
            q_m1 = "[TARGET] name: National Science Foundation"
            q_m5 = "[TARGET] name: National Cancer Institute [WORK] cc: US [STATEMENT] Funded by NCI."
            q_enc, dense_hits = engine.encode_and_retrieve([q_m1, q_m5], k=6)
            pools = [[r["ror_id"] for r in records[:10]], [r["ror_id"] for r in records[:10]]]
            out_full = engine.score_precomputed_pools([q_m1, q_m5], dense_hits, pools, modes=["funder_string", "statement_and_assertions"], query_enc=q_enc, return_full_48=True)
            self.assertEqual(len(out_full), 2)
            for row in out_full:
                self.assertIn(row["width"], (4, 8))
                self.assertGreater(len(row["shortlist"]), 0)
                self.assertEqual(len(row["full_probs"]), 10)
                self.assertTrue(all(math.isfinite(p) for p in row["full_probs"]))

            # Verify idempotent checkpoint resume skips steps 1..4 cleanly.
            with (
                mock.patch.object(fast_fit, "_step1_stage2a_distill", side_effect=AssertionError("step1 should skip")),
                mock.patch.object(fast_fit, "_step2_scorer", side_effect=AssertionError("step2 should skip")),
                mock.patch.object(fast_fit, "_step3_calib_fold0", side_effect=AssertionError("step3 should skip")),
                mock.patch.object(fast_fit, "_step4_reviewer", side_effect=AssertionError("step4 should skip")),
            ):
                resumed = fast_fit.main(cli_args)
            self.assertEqual(resumed["records_sha256"], summary["records_sha256"])

            # Verify upstream input_fingerprint invalidates Step 2+ (while still skipping Step 1!) when a Step 2 hyperparam changes.
            s2_before = json.loads((work_dir / "step2_scorer.done").read_text(encoding="utf-8"))["input_fingerprint"]
            cli_args_changed = [*cli_args, "--scorer-s2-lr", "0.0002"]
            with mock.patch.object(fast_fit, "_step1_stage2a_distill", side_effect=AssertionError("step1 should still skip")):
                rerun = fast_fit.main(cli_args_changed)
            s2_after = json.loads((work_dir / "step2_scorer.done").read_text(encoding="utf-8"))["input_fingerprint"]
            self.assertNotEqual(s2_before, s2_after)
            self.assertEqual(rerun["schema"], "funder-fast-v1")

            # Verify quantize_fast_cache fast-path hook is invoked when present on fast_bundle.
            q_calls: list[tuple[str, str]] = []
            def _fake_quant(src_p, dst_p):
                q_calls.append((str(src_p), str(dst_p)))
                return True
            parsed_args = fast_fit.build_parser().parse_args(cli_args)
            with (
                mock.patch.object(fast_bundle, "quantize_fast_cache", _fake_quant, create=True),
                mock.patch.object(fast_fit, "ensure_fast_cache", return_value=False) as mock_efc,
            ):
                c_res = fast_fit._ensure_bundle_caches(parsed_args, fx["ror_dir"], torch.device("cpu"))
            self.assertEqual(q_calls, [(str(cache_fp), str(cache_q))])
            self.assertTrue(c_res["quantized_cache"])
            self.assertEqual(mock_efc.call_count, 1)

    def test_stage2a_missed_gold_drop_teacher_guards_pos_weight_and_rule2_hazard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fx = self._build_fixture(tmp)
            tok = _build_wordlevel_tokenizer()

            # 1. Contextual pos_weight logit unbiasing on uncalibrated stage2a_teacher_model.
            uncal_dir = _make_tiny_set_model(tmp / "uncal_s2a", tok, seed=404)
            (uncal_dir / "set_model_config.json").write_text(
                json.dumps({"query_max_tokens": 64, "card_max_tokens": 32, "max_tokens": 480, "threshold": 0.5, "calibration": {"a": 1.0, "b": 0.0}}),
                encoding="utf-8",
            )
            records = _make_mini_records()
            card_texts = {r["ror_id"]: format_compact_ror_card(r) for r in records}
            teacher = SetMatcher(str(uncal_dir), record_texts=card_texts, device="cpu", compile=False)
            c2 = ["https://ror.org/021nxhr62", "https://ror.org/040gcmg81"]
            items = [
                ("[TARGET] name: National Science Foundation", c2),
                ("[TARGET] name: National Science Foundation [WORK] cc: US", c2),
            ]
            with mock.patch.object(teacher, "_raw_flat_scores", return_value=(np.zeros(4, dtype=np.float32), None, np.array([0, 2, 4]))):
                scored = fast_fit_data._score_stage2a_teacher_chunk(teacher, items, pos_weight=2.0, batch_size=4, batch_tokens=1024)
            self.assertAlmostEqual(scored[0][0][1], 0.5, places=5)
            self.assertAlmostEqual(scored[1][0][1], 1.0 / 3.0, places=5)

            # 2. Missing or final-identical --stage2a-teacher-model rejected when startlux_unlabeled rows exist.
            base_argv = [
                "--root-dir", str(fx["root"]), "--retriever-dir", str(fx["retriever"]),
                "--fold0-set-model", str(fx["fold0_model"]), "--final-set-model", str(fx["final_model"]),
                "--train-candidates-parquet", str(fx["cand_pq"]), "--oof-dir", str(fx["oof_dir"]),
                "--cleaned-manifest", str(fx["cleaned_manifest"]), "--work-dir", str(tmp / "w_err"),
                "--out-bundle-dir", str(tmp / "b_err"), "--device", "cpu", "--workers", "1",
            ]
            with self.assertRaisesRegex(ValueError, "--stage2a-teacher-model is required"):
                fast_fit.main(base_argv)
            with self.assertRaisesRegex(ValueError, "--stage2a-teacher-model is required"):
                fast_fit.main([*base_argv, "--stage2a-teacher-model", str(fx["final_model"])])

            # 3. Stage-1-missed non-StartLux positive row is DROPPED (never emitted as all-0.0 false NIL),
            #    and Rule 2 bare-scheme StartLux hazard is DROPPED (dropped_teacher_rule2_rule4 >= 1).
            pub_rors = [r["ror_id"] for r in records if r["ror_id"] not in (SEALED_ROR, SEALED_NEIGHBOR_ROR)]
            custom_s2a = tmp / "custom_s2a.jsonl.gz"
            _write_jsonl_gz(custom_s2a, [
                {
                    "record_id": "missed_gold_syn", "assertion_idx": 0, "mode": "funder_string", "src": "messy_synthetic",
                    "s": "[TARGET] name: Modern Research Board", "c": ["https://ror.org/099new002", pub_rors[0]],
                    "y": [1.0, 0.0], "m": [1, 1], "w": 0.1,
                },
                {
                    "record_id": "kept_pos_syn", "assertion_idx": 0, "mode": "funder_string", "src": "messy_synthetic",
                    "s": "[TARGET] name: National Cancer Institute", "c": ["https://ror.org/040gcmg81", pub_rors[0]],
                    "y": [1.0, 0.0], "m": [1, 1], "w": 0.1,
                },
                {
                    "record_id": "rule2_hazard_sl", "assertion_idx": 0, "mode": "funder_string", "src": "startlux_unlabeled",
                    "s": "[TARGET] name: Horizon 2020", "c": pub_rors[:4], "y": [0.0] * 4, "m": [1] * 4, "w": 0.1,
                },
            ])
            args = fast_fit.build_parser().parse_args([
                *base_argv, "--stage2a-teacher-model", str(uncal_dir), "--stage2a-rows", str(custom_s2a),
                "--cap", "2", "--dense-k", "1", "--query-max-tokens", "64", "--record-max-tokens", "64",
                "--query-tokens", "16", "--record-tokens", "16",
            ])
            (tmp / "w_s1").mkdir(parents=True, exist_ok=True)
            args.work_dir = str(tmp / "w_s1")
            cand_gen = ModeIsolatedCandidateGenerator(root_dir=str(fx["root"]), blocked_fundrefs=frozenset())
            cand_gen.gen.blocked_fundrefs = frozenset()
            ctx = SimpleNamespace(
                args=args, work_dir=Path(args.work_dir), dev=None, blocked_fundrefs=frozenset(), cand_gen=cand_gen,
                records=cand_gen.gen.records, ror_by_id=cand_gen.ror_by_id, card_texts=card_texts,
                sealed_unseen={SEALED_ROR}, sealed_and_neighbors={SEALED_ROR, SEALED_NEIGHBOR_ROR},
                mentions_fn=None, extra_aliases={},
            )

            def _force_pools(_san_rec, _san_idx, _mode, **_kw):
                qt = _kw.get("query_text") or ""
                if "Modern Research Board" in qt:
                    # Miss gold 099new002 intentionally!
                    return [pub_rors[0], pub_rors[1]], {}
                return ["https://ror.org/040gcmg81", pub_rors[0]], {}

            with (
                mock.patch.object(cand_gen, "merge_and_shuffle_candidates", side_effect=_force_pools),
                mock.patch.object(fast_fit_data, "_score_stage2a_teacher_chunk", return_value=[[("https://ror.org/040gcmg81", 0.91), (pub_rors[0], 0.05)]]),
            ):
                _, s1_stats = fast_fit._step1_stage2a_distill(ctx)
            self.assertEqual(s1_stats["counts"].get("dropped_missed_gold_synth"), 1)
            self.assertEqual(s1_stats["counts"].get("dropped_teacher_rule2_rule4"), 1)
            prep = pq.read_table(str(Path(args.work_dir) / "stage2a_prepared.parquet")).to_pylist()
            self.assertEqual(len(prep), 1)
            self.assertIn("National Cancer Institute", prep[0]["s"])

    def test_stage2b_sealed_masking_leak_free_fold0_and_reviewer_pos_weights(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fx = self._build_fixture(tmp)
            records = _make_mini_records()
            ror_by_id = {r["ror_id"]: r for r in records}
            cand_gen = ModeIsolatedCandidateGenerator(root_dir=str(fx["root"]), blocked_fundrefs=frozenset())
            cand_gen.gen.blocked_fundrefs = frozenset()

            # 1. _compute_stage2b_mask requires explicit `sealed` parameter (no default).
            with self.assertRaises(TypeError):
                fast_fit_data._compute_stage2b_mask("[TARGET] name: NCI", [SEALED_ROR], set(), "", ror_by_id, set(), None, {})

            # 2. _build_s2b_shortlist_rows masks sealed_unseen RORs (m == 0) in shortlist targets.
            pool = ["https://ror.org/040gcmg81", SEALED_ROR, "https://ror.org/001aqnf71", "https://ror.org/03x94j517"]
            s2b_by_key = {
                ("r1", 0, "funder_string"): {
                    "row_idx": 0, "query_text": "[TARGET] name: National Cancer Institute",
                    "cands_48": pool, "gold_ror_ids": ["https://ror.org/040gcmg81"], "split_origin": "master_annotated",
                }
            }
            probs = np.array([[0.9, 0.85, 0.2, 0.1]], dtype=np.float32)
            metas = [QueryRoutingMeta(False, True, False, (0, 1, 2, 3), (0, 1, 2, 3), (True, False, False, False))]
            focals = [{"record_id": "r1", "assertion_idx": 0, "supported_modes": ["funder_string"], "sample_weight": 1.0, "split_origin": "master_annotated"}]
            sl_rows = fast_fit_data._build_s2b_shortlist_rows(
                focals, s2b_by_key, probs, metas, ror_by_id,
                router=FunderBenefitRouter(), cand_gen=cand_gen, rng=random.Random(1363),
                seed=1363, sealed={SEALED_ROR}, augment=False,
            )
            self.assertEqual(len(sl_rows), 1)
            self.assertIn(SEALED_ROR, sl_rows[0]["c"])
            sealed_idx = sl_rows[0]["c"].index(SEALED_ROR)
            self.assertEqual(sl_rows[0]["m"][sealed_idx], 0)

            # 3. _load_stage2b_data builds strictly leak-free targets_fold0 (pure gold, ignoring OOF logits)
            #    while targets_final blends 0.75 * gold + 0.25 * oof_prob and masks sealed_unseen in both.
            c_rows = pq.read_table(str(fx["cand_pq"])).to_pylist()
            for r in c_rows:
                if r["record_id"] == "w_tr_1" and r["mode"] == "funder_string":
                    r["merged_cands_48"][-1] = SEALED_ROR
            pq.write_table(pa.Table.from_pylist(c_rows), str(fx["cand_pq"]))
            f1_p = fx["oof_dir"] / "oof_fold_2.parquet"
            f1_rows = pq.read_table(str(f1_p)).to_pylist()
            for r in f1_rows:
                if r["record_id"] == "w_tr_1" and r["mode"] == "funder_string":
                    r["logits"] = [8.0 for _ in r["cands"]]
            pq.write_table(pa.Table.from_pylist(f1_rows), str(f1_p))

            args = fast_fit.build_parser().parse_args([
                "--root-dir", str(fx["root"]), "--retriever-dir", str(fx["retriever"]),
                "--stage2a-teacher-model", str(fx["s2a_model"]),
                "--fold0-set-model", str(fx["fold0_model"]), "--final-set-model", str(fx["final_model"]),
                "--train-candidates-parquet", str(fx["cand_pq"]), "--oof-dir", str(fx["oof_dir"]),
                "--cleaned-manifest", str(fx["cleaned_manifest"]), "--stage2-platt-json", str(fx["platt_json"]),
                "--work-dir", str(tmp / "w_s2b"), "--out-bundle-dir", str(tmp / "b_s2b"),
                "--cap", "10", "--device", "cpu",
            ])
            ctx = SimpleNamespace(
                args=args, work_dir=Path(args.work_dir), dev=torch.device("cpu"), blocked_fundrefs=frozenset(),
                cand_gen=cand_gen, records=records, ror_by_id=ror_by_id,
                card_texts={r["ror_id"]: format_compact_ror_card(r) for r in records},
                sealed_unseen={SEALED_ROR}, sealed_and_neighbors={SEALED_ROR, SEALED_NEIGHBOR_ROR},
                mentions_fn=None, extra_aliases={},
            )
            fast_fit_data._load_stage2b_data(ctx)
            row_tr1 = ctx.s2b_by_key[("w_tr_1", 0, "funder_string")]
            gold_set = set(row_tr1["gold_ror_ids"])
            for cid, t0, tfin in zip(row_tr1["cands_48"], row_tr1["targets_fold0"], row_tr1["targets_final"], strict=True):
                if cid == SEALED_ROR:
                    self.assertEqual(t0, -1.0)
                    self.assertEqual(tfin, -1.0)
                elif cid in gold_set:
                    self.assertEqual(t0, 1.0)
                else:
                    # targets_fold0 must stay pure gold 0.0 despite +8.0 OOF logit; targets_final blends ~0.25!
                    self.assertEqual(t0, 0.0)
                    self.assertGreater(tfin, 0.2)

            # 4. _train_reviewer_stages passes pos_weight=1.0 for Stage 1 and args.pos_weight for Stage 2.
            s2a_sl = tmp / "s2a_sl.jsonl.gz"
            _write_jsonl_gz(s2a_sl, [{"s": "[TARGET] name: NCI", "c": pool[:2], "y": [0.8, 0.1], "w": 1.0, "mode": "funder_string"}])
            seen_pw: dict[str, float] = {}
            def _fake_train(**kw):
                seen_pw[kw["tag"]] = float(kw["pos_weight"])
                return {"steps": 1}
            with mock.patch.object(stage2_set_model, "train_model_epochs", side_effect=_fake_train):
                fast_fit._train_reviewer_stages(
                    ctx, str(fx["final_model"]), s2a_sl, focals, probs, metas,
                    FunderBenefitRouter(), set(), 1, "rev", 131,
                )
            self.assertEqual(seen_pw["rev_s1"], 1.0)
            self.assertEqual(seen_pw["rev_s2"], 2.0)


if __name__ == "__main__":
    unittest.main()
