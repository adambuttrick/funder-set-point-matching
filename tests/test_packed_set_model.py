"""Unit tests for packed SetModel kernels, double-buffered DMA staging, TrainPacker, and packed FA2 training."""
from __future__ import annotations

import contextlib
import copy
import math
import os
import pickle
import random
import sys
import tempfile
import threading
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from funder_set_point import evaluate_scorecard, hub_set_model, stage2_set_model


class _CharTokenizer:
    cls_token_id = 1
    sep_token_id = 2
    pad_token_id = 0
    bos_token_id = None
    eos_token_id = None

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, texts, add_special_tokens=False, truncation=True, max_length=None):
        one = isinstance(texts, str)
        items = [texts] if one else list(texts)
        self.calls.append(items)
        ids = [[3 + (ord(c) % 240) for c in t][:max_length] for t in items]
        return {"input_ids": ids[0] if one else ids}


class _TinyPackedLayer(nn.Module):
    """Sequence-isolated self-attention block with exact padded vs varlen packed parity."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.out = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def _attend_seq(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        scale = 1.0 / math.sqrt(self.hidden_size)
        attn = torch.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)
        return self.norm(x + self.out(attn @ v))

    def forward_padded(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(h)
        for b in range(h.shape[0]):
            length = int(mask[b].sum().item())
            if length > 0:
                out[b, :length] = self._attend_seq(h[b, :length])
        return out

    def forward(self, h: torch.Tensor, cu_seqlens=None, max_seqlen=None):
        chunks = []
        cu = cu_seqlens.tolist()
        for s, e in zip(cu[:-1], cu[1:]):
            chunks.append(self._attend_seq(h[s:e]))
        return (torch.cat(chunks, dim=0),)


class _TinyEmbeddings(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.tok_embeddings = nn.Embedding(vocab_size, hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.tok_embeddings(input_ids)


class _TinyPackedEncoder(nn.Module):
    """Minimal ModernBERT-shaped encoder supporting both padded `forward` and packed `encode_packed`."""

    def __init__(self, hidden_size: int = 16, vocab_size: int = 256, attn_impl: str = "flash_attention_2") -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            model_type="modernbert",
            _attn_implementation=attn_impl,
        )
        self.embeddings = _TinyEmbeddings(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_TinyPackedLayer(hidden_size)])
        self.final_norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.embeddings(input_ids)
        for layer in self.layers:
            h = layer.forward_padded(h, attention_mask)
        return SimpleNamespace(last_hidden_state=self.final_norm(h))


class TestPackedSetModel(unittest.TestCase):
    def test_cuda_amp_dtype_and_compile_model_alias(self) -> None:
        self.assertEqual(hub_set_model.cuda_amp_dtype(torch.device("cpu")), torch.float32)
        self.assertEqual(hub_set_model.cuda_amp_dtype("cpu"), torch.float32)
        self.assertEqual(hub_set_model.cuda_amp_dtype(SimpleNamespace(type="mps")), torch.float32)

        with mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True):
            self.assertEqual(hub_set_model.cuda_amp_dtype(torch.device("cuda")), torch.bfloat16)
            self.assertEqual(hub_set_model.cuda_amp_dtype("cuda:0"), torch.bfloat16)

        with mock.patch.object(torch.cuda, "is_bf16_supported", return_value=False):
            self.assertEqual(hub_set_model.cuda_amp_dtype(torch.device("cuda")), torch.float16)

        with tempfile.TemporaryDirectory() as tmp:
            import json
            import os

            with open(os.path.join(tmp, "set_model_config.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "query_max_tokens": 64,
                        "card_max_tokens": 32,
                        "max_tokens": 256,
                        "threshold": 0.5,
                        "calibration": {"a": 1.0, "b": 0.0},
                    },
                    f,
                )

            dummy_enc = _TinyPackedEncoder(hidden_size=8)
            head_sd = {
                "weight": torch.ones((1, 8), dtype=torch.float32),
                "bias": torch.zeros((1,), dtype=torch.float32),
            }
            seen_load_kwargs = []

            def _fake_load_encoder(path, **kw):
                seen_load_kwargs.append(kw)
                return copy.deepcopy(dummy_enc)

            with (
                mock.patch.object(hub_set_model, "load_encoder", side_effect=_fake_load_encoder),
                mock.patch.object(hub_set_model, "flash_attn_available", return_value=True),
                mock.patch("safetensors.torch.load_file", return_value=head_sd),
                mock.patch("transformers.AutoConfig.from_pretrained", return_value=SimpleNamespace(model_type="modernbert")),
                mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=_CharTokenizer()),
            ):
                records = {"https://ror.org/01": "[01] Alpha"}
                m1 = hub_set_model.SetMatcher(tmp, records, device="cpu", compile_model=False)
                self.assertFalse(m1.packed)
                self.assertEqual(seen_load_kwargs[-1]["dtype"], torch.float32)
                self.assertFalse(seen_load_kwargs[-1]["compile"])

                m2 = hub_set_model.SetMatcher.from_pretrained(tmp, records, device="cpu", compile_model=False)
                self.assertFalse(m2.packed)
                self.assertFalse(seen_load_kwargs[-1]["compile"])

    def test_packing_parity_int32_and_sliced_fp32_head_over_16384_tokens(self) -> None:
        torch.manual_seed(7)
        tok = _CharTokenizer()
        records = {
            "https://ror.org/01": "[01] Alpha Foundation | loc: Boston, US",
            "https://ror.org/02": "[02] Beta Research Council of Long Names | loc: London, GB",
            "https://ror.org/03": "[03] Gamma Institute",
            "https://ror.org/04": "[04] Delta National Center for Physics and Astronomy | loc: Tokyo, JP",
        }
        packer = hub_set_model.Packer(tok, records, query_max_tokens=40, card_max_tokens=24, max_tokens=90)
        self.assertEqual(packer.flat.dtype, np.int32)

        items = [
            ("[TARGET] name: Alpha Foundation", ["https://ror.org/01", "https://ror.org/02", "https://ror.org/03"]),
            ("[TARGET] name: Delta Center ; award: 999", ["https://ror.org/04", "https://ror.org/01"]),
            ("[TARGET] name: Gamma [WORK] cc: JP", ["https://ror.org/03", "https://ror.org/04", "https://ror.org/02", "https://ror.org/01"]),
        ]
        sel = [2, 0, 1]
        ordered_items = [items[i] for i in sel]

        ids_pad, mask_pad, seg_pad, n_max = packer(ordered_items, torch.device("cpu"))
        plan = packer.plan(items)
        ids_pk, cand_pk, cnt_pk, cu_pk, max_seqlen = packer.pack(plan, sel)

        self.assertEqual(ids_pk.dtype, np.int32)
        self.assertEqual(cand_pk.dtype, np.int32)
        self.assertEqual(cnt_pk.dtype, np.float32)
        self.assertEqual(cu_pk.dtype, np.int32)
        self.assertEqual(max_seqlen, int(mask_pad.sum(dim=1).max().item()))

        total_cands = int(sum(len(c) for _, c in ordered_items))
        cand_offset = 0
        for b, (_, cands) in enumerate(ordered_items):
            s_idx, e_idx = int(cu_pk[b]), int(cu_pk[b + 1])
            pad_len = int(mask_pad[b].sum().item())
            self.assertEqual(e_idx - s_idx, pad_len)
            self.assertEqual(ids_pk[s_idx:e_idx].tolist(), ids_pad[b, :pad_len].tolist())
            expected_cand = [
                cand_offset + int(v) if int(v) >= 0 else total_cands
                for v in seg_pad[b, :pad_len].tolist()
            ]
            self.assertEqual(cand_pk[s_idx:e_idx].tolist(), expected_cand)
            cand_offset += len(cands)

        model = hub_set_model.SetModel(_TinyPackedEncoder(hidden_size=16))
        model.eval()
        with torch.no_grad():
            z_pad = model(ids_pad, mask_pad, seg_pad, n_max)
            z_pad_flat = torch.cat([z_pad[b, :len(cands)] for b, (_, cands) in enumerate(ordered_items)])
            ids_t, cand_t, cnt_t, cu_t = packer._to_device((ids_pk, cand_pk, cnt_pk, cu_pk), torch.device("cpu"), 0)
            z_pk = model.forward_packed(ids_t, cand_t, cnt_t, cu_t, max_seqlen)
        self.assertTrue(torch.allclose(z_pk, z_pad_flat, rtol=1e-6, atol=1e-6))

        # Large packed batch (>16,384 tokens) to exercise sliced fp32 head in bf16/fp16 autocast + backward pass.
        big_items = [items[i % len(items)] for i in range(320)]
        big_plan = packer.plan(big_items)
        big_sel = list(range(len(big_items)))
        b_ids, b_cand, b_cnt, b_cu, b_max = packer.pack(big_plan, big_sel)
        self.assertGreater(len(b_ids), 16384)

        b_ids_t, b_cand_t, b_cnt_t, b_cu_t = packer._to_device((b_ids, b_cand, b_cnt, b_cu), torch.device("cpu"), 0)
        with torch.no_grad():
            h_fp32 = model.encode_packed(b_ids_t, b_cu_t, b_max)
            ref_fp32 = (
                torch.zeros(len(b_cnt_t) + 1, dtype=torch.float32)
                .index_add_(0, b_cand_t.long(), h_fp32 @ model.head.weight[0].float())[:-1]
                / b_cnt_t.float()
                + model.head.bias.float()
            )
            got_fp32 = model.forward_packed(b_ids_t, b_cand_t, b_cnt_t, b_cu_t, b_max)
        self.assertEqual(got_fp32.dtype, torch.float32)
        self.assertTrue(torch.allclose(got_fp32, ref_fp32, rtol=1e-6, atol=1e-6))

        for low_dtype in (torch.bfloat16, torch.float16):
            h_low = h_fp32.to(low_dtype).detach().requires_grad_(True)
            h_ref = h_low.detach().clone().requires_grad_(True)
            w_ref = model.head.weight[0].detach().float().clone().requires_grad_(True)
            bias_ref = model.head.bias.detach().float().clone().requires_grad_(True)

            model.zero_grad(set_to_none=True)
            with mock.patch.object(model, "encode_packed", return_value=h_low):
                # Under bf16 autocast, forward_packed must keep the head and accumulation in fp32.
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    z_sliced = model.forward_packed(b_ids_t, b_cand_t, b_cnt_t, b_cu_t, b_max)
            self.assertEqual(z_sliced.dtype, torch.float32)

            sums_ref = torch.zeros(len(b_cnt_t) + 1, dtype=torch.float32).index_add_(
                0, b_cand_t.long(), h_ref.float() @ w_ref
            )
            z_ref = sums_ref[:-1] / b_cnt_t.float() + bias_ref
            self.assertTrue(torch.allclose(z_sliced, z_ref, rtol=1e-6, atol=1e-6))

            weights = torch.linspace(0.1, 1.0, len(z_sliced), dtype=torch.float32)
            (z_sliced * weights).sum().backward()
            (z_ref * weights).sum().backward()
            self.assertTrue(torch.allclose(model.head.weight.grad[0], w_ref.grad, rtol=1e-5, atol=1e-5))
            self.assertTrue(torch.allclose(model.head.bias.grad, bias_ref.grad, rtol=1e-5, atol=1e-5))
            self.assertTrue(torch.allclose(h_low.grad.float(), h_ref.grad.float(), rtol=1e-5, atol=1e-5))

    def test_to_device_double_buffered_ring_growth_and_pickle(self) -> None:
        packer = hub_set_model.Packer(_CharTokenizer(), {"https://ror.org/01": "alpha"})

        # Non-CUDA path handles both numpy arrays and torch tensors.
        a_np = np.array([1, 2, 3], dtype=np.int32)
        b_pt = torch.tensor([4.0, 5.0], dtype=torch.float32)
        t_a, t_b = packer._to_device((a_np, b_pt), torch.device("cpu"), slot=0)
        self.assertEqual(t_a.dtype, torch.int32)
        self.assertEqual(t_a.tolist(), [1, 2, 3])
        self.assertEqual(t_b.tolist(), [4.0, 5.0])

        # CUDA ring path: verify 2-slot wraparound, pre-write event sync, geometric growth, and pickling.
        event_log: list[tuple[str, int]] = []
        created_events: list[object] = []

        class _FakeCudaEvent:
            def __init__(self) -> None:
                self.eid = len(created_events)
                self.sync_calls = 0
                self.record_calls = 0
                created_events.append(self)

            def synchronize(self) -> None:
                self.sync_calls += 1
                event_log.append(("sync", self.eid))

            def record(self, stream) -> None:
                self.record_calls += 1
                event_log.append(("record", self.eid))

            def __reduce__(self):
                raise TypeError("CUDA events are not picklable")

        allocs: list[tuple[int, torch.dtype, bool]] = []
        orig_empty = torch.empty

        class _PinnedSimTensor:
            """Lightweight wrapper recording non_blocking H2D copies from simulated pinned buffers."""

            def __init__(self, data: torch.Tensor) -> None:
                self._t = data

            @property
            def dtype(self):
                return self._t.dtype

            def numel(self) -> int:
                return self._t.numel()

            def __getitem__(self, item):
                return _PinnedSimTensor(self._t[item])

            def copy_(self, src: torch.Tensor):
                self._t.copy_(src)
                return self

            def reshape(self, *shape):
                return _PinnedSimTensor(self._t.reshape(*shape))

            def to(self, device, non_blocking=False):
                assert device.type == "cuda"
                assert non_blocking is True
                return self._t.clone()

        def _fake_empty(cap, dtype=None, pin_memory=False):
            allocs.append((int(cap), dtype, bool(pin_memory)))
            return _PinnedSimTensor(orig_empty(cap, dtype=dtype))

        fake_cuda = SimpleNamespace(
            device=lambda _dev: contextlib.nullcontext(),
            Event=_FakeCudaEvent,
            current_stream=lambda _dev: SimpleNamespace(cuda_stream=100),
            current_device=lambda: 0,
        )
        fake_dev = SimpleNamespace(type="cuda")

        step_sizes = [10, 12, 8, 15, 11, 22]
        outputs = []
        with (
            mock.patch.object(hub_set_model.torch, "cuda", fake_cuda),
            mock.patch.object(hub_set_model.torch, "empty", side_effect=_fake_empty),
        ):
            for step, n in enumerate(step_sizes):
                arr = np.arange(step * 100, step * 100 + n, dtype=np.int32)
                (out_t,) = packer._to_device((arr,), fake_dev, slot=step)
                outputs.append((arr, out_t))

        self.assertEqual(len(created_events), 2)
        # Slot 0 runs steps 0, 2, 4 -> syncs before steps 2 and 4; records after 0, 2, 4.
        self.assertEqual(created_events[0].sync_calls, 2)
        self.assertEqual(created_events[0].record_calls, 3)
        # Slot 1 runs steps 1, 3, 5 -> syncs before steps 3 and 5; records after 1, 3, 5.
        self.assertEqual(created_events[1].sync_calls, 2)
        self.assertEqual(created_events[1].record_calls, 3)
        self.assertEqual(
            event_log,
            [
                ("record", 0),
                ("record", 1),
                ("sync", 0),
                ("record", 0),
                ("sync", 1),
                ("record", 1),
                ("sync", 0),
                ("record", 0),
                ("sync", 1),
                ("record", 1),
            ],
        )
        # Allocations: step0=10, step1=12, step2=reuse(8<=10), step3=max(15,24)=24, step4=max(11,20)=20, step5=reuse(22<=24).
        self.assertEqual(
            allocs,
            [
                (10, torch.int32, True),
                (12, torch.int32, True),
                (24, torch.int32, True),
                (20, torch.int32, True),
            ],
        )
        for arr, out_t in outputs:
            self.assertEqual(out_t.tolist(), arr.tolist())

        # Pickling must succeed and drop unpicklable CUDA events.
        restored = pickle.loads(pickle.dumps(packer))
        self.assertIsInstance(restored._pin_tls, threading.local)
        self.assertIsNone(getattr(restored._pin_tls, "rings", None))

    def test_train_packer_card_id_dropout_and_dynamic_twins(self) -> None:
        ror_a = "https://ror.org/021nxhr62"
        ror_b = "https://ror.org/029chgv08"
        ror_c = "https://ror.org/01h0zpd94"
        records = {
            ror_a: "[021nxhr62] National Science Foundation | loc: Alexandria, US | fundref: 100000001 | parent: US Gov (000000001)",
            ror_b: "[029chgv08] Wellcome Trust | loc: London, GB | fundref: 100010269",
            ror_c: "[01h0zpd94] NSFC | loc: Beijing, CN | fundref: 501100001809",
        }
        tok = _CharTokenizer()
        packer = stage2_set_model.TrainPacker(
            tok, records, query_max_tokens=128, card_max_tokens=160, max_tokens=1024, card_id_dropout=0.75, seed=1363
        )
        self.assertEqual(packer.flat.dtype, np.int32)
        self.assertEqual(packer.n_cards, 3)
        self.assertEqual(len(packer.rlen), 6)

        # Inference plan() must only index normal cards 0..N-1.
        inf_plan = packer.plan([("[TARGET] name: NSF", [ror_a, ror_b])])
        self.assertTrue(np.all(inf_plan.c < 3))

        # Verify ~75% dropout rate on queries without IDs, and filtering of empty / all-masked rows.
        rows = [
            {"s": "[TARGET] name: National Science Foundation", "c": [ror_a, ror_b], "y": [1.0, 0.0], "w": 1.0}
            for _ in range(400)
        ]
        rows.append({"s": "[TARGET] name: Empty", "c": [], "y": [], "w": 1.0})
        rows.append({"s": "[TARGET] name: AllMasked", "c": [ror_a, ror_b], "y": [1.0, 0.0], "m": [0, 0], "w": 1.0})
        plan = packer.plan_epoch(rows, rng=random.Random(42))
        self.assertEqual(plan.n_rows, 400)
        dropped_rows = sum(1 for i in range(400) if plan.c[2 * i] >= 3)
        self.assertGreater(dropped_rows, 260)
        self.assertLess(dropped_rows, 340)

        # When short_id (case-insensitive) or full ror_id appears in query, that card keeps its ID even at dropout=1.0.
        packer_full_drop = stage2_set_model.TrainPacker(
            _CharTokenizer(), records, query_max_tokens=128, card_max_tokens=160, max_tokens=1024, card_id_dropout=1.0
        )
        id_rows = [
            {"s": "[TARGET] name: NSF [WORK] affil_ror: 021NXHR62", "c": [ror_a, ror_b], "y": [1.0, 0.0], "w": 1.0},
            {"s": f"[TARGET] name: Wellcome [WORK] affil_ror: {ror_b}", "c": [ror_a, ror_b], "y": [0.0, 1.0], "w": 1.0},
        ]
        id_plan = packer_full_drop.plan_epoch(id_rows, rng=random.Random(7))
        # Row 0: ror_a kept (<3), ror_b dropped (>=3).
        self.assertEqual(id_plan.c[0], packer_full_drop.rid[ror_a])
        self.assertEqual(id_plan.c[1], packer_full_drop.rid[ror_b] + 3)
        # Row 1: ror_a dropped (>=3), ror_b kept (<3).
        self.assertEqual(id_plan.c[2], packer_full_drop.rid[ror_a] + 3)
        self.assertEqual(id_plan.c[3], packer_full_drop.rid[ror_b])

        # Dynamic __twin__: candidates are batch-tokenized in one tok(...) call and packed at 2N..2N+T-1.
        twin1 = f"__twin__:{ror_a}:Toronto, Ontario, Canada"
        twin2 = f"__twin__:{ror_b}:Melbourne, Victoria, Australia"
        tok.calls.clear()
        twin_rows = [
            {"s": "[TARGET] name: National Science Foundation", "c": [ror_a, twin1], "y": [0.0, 0.0], "w": 1.0},
            {"s": "[TARGET] name: Wellcome Trust", "c": [twin2, ror_b, twin1], "y": [0.0, 0.0, 0.0], "w": 1.0},
        ]
        twin_plan = packer.plan_epoch(twin_rows, rng=random.Random(9))
        # Call 0: batch of both uncached twins; Call 1: batch of unique queries.
        self.assertEqual(len(tok.calls), 2)
        self.assertEqual(len(tok.calls[0]), 2)
        self.assertFalse(hasattr(twin_plan, "flat"))
        self.assertEqual(twin_plan.extra_flat.dtype, np.int32)
        self.assertEqual(twin_plan.c[1], 6)
        self.assertEqual(twin_plan.c[2], 7)
        self.assertEqual(twin_plan.c[4], 6)

        ids_pk, cand_pk, cnt_pk, cu_pk, _ = packer.pack(twin_plan, [0, 1])
        twin1_tokens = ids_pk[cand_pk == 1].tolist()
        twin2_tokens = ids_pk[cand_pk == 2].tolist()
        self.assertEqual(twin1_tokens, packer._tokenize_twin_card(twin1))
        self.assertEqual(twin2_tokens, packer._tokenize_twin_card(twin2))
        self.assertEqual(ids_pk[cand_pk == 4].tolist(), twin1_tokens)

        # Second epoch reuses _twin_cache without re-tokenizing twins.
        tok.calls.clear()
        packer.plan_epoch(twin_rows, rng=random.Random(10))
        self.assertEqual(len(tok.calls), 1)

    def test_packed_vs_padded_weighted_mode_pos_weight_masked_loss_and_grads(self) -> None:
        ror_a = "https://ror.org/01"
        ror_b = "https://ror.org/02"
        ror_c = "https://ror.org/03"
        ror_d = "https://ror.org/04"
        records = {
            ror_a: "[01] Alpha Foundation | loc: Boston, US | parent: Root (09)",
            ror_b: "[02] Beta Council | loc: London, GB",
            ror_c: "[03] Gamma Institute | loc: Paris, FR",
            ror_d: "[04] Delta Agency | loc: Tokyo, JP",
        }
        twin_a = f"__twin__:{ror_a}:Toronto, Ontario, Canada"
        rows = [
            {"mode": "funder_string", "s": "[TARGET] name: Alpha Foundation", "c": [ror_a, ror_b], "y": [1.0, 0.0], "w": 0.4},
            {"mode": None, "s": "[TARGET] name: Bare Unknown Org", "c": [ror_b, ror_c, ror_d], "y": [0.0, 0.0, 0.0], "w": 1.8},
            {"mode": "work_metadata", "s": "[TARGET] name: Alpha and Gamma [WORK] cc: US", "c": [ror_a, ror_b, ror_c, ror_d], "y": [1.0, 0.0, 1.0, 0.0], "m": [1, 0, 1, 1], "w": 2.5},
            {"mode": None, "s": "[TARGET] name: Beta [WORK] cc: GB", "c": [ror_b, ror_c, ror_d], "y": [1.0, 0.0, 0.0], "m": [1, 1, 0], "w": 0.7},
            {"mode": "statement_and_assertions", "s": "[TARGET] name: Delta [STATEMENT] Funded by Delta.", "c": [ror_a, ror_d, ror_c], "y": [0.0, 1.0, 0.0], "m": [0, 1, 0], "w": 3.1},
            {"mode": "funder_string", "s": "[TARGET] name: Alpha Foundation", "c": [ror_a, twin_a], "y": [0.0, 0.0], "m": [1, 1], "w": 1.2},
        ]

        packer = stage2_set_model.TrainPacker(
            _CharTokenizer(), records, query_max_tokens=80, card_max_tokens=48, max_tokens=512, card_id_dropout=0.0
        )
        dev = torch.device("cpu")

        for pos_weight_val in (2.0, 1.0):
            torch.manual_seed(123)
            base_model = hub_set_model.SetModel(_TinyPackedEncoder(hidden_size=16))
            model_pad = copy.deepcopy(base_model)
            model_pack = copy.deepcopy(base_model)
            model_pad.train()
            model_pack.train()

            # Exact padded reference loss & gradients from stage2_set_model.py.
            mean_w = max(sum(float(r["w"]) for r in rows) / len(rows), 1e-12)
            ids, mask, seg, n_max = packer([(r["s"], r["c"]) for r in rows], dev, training=True)
            y_pad, real_pad, w_pad = stage2_set_model._batch_targets(rows, n_max, dev)
            z_pad = model_pad(ids, mask, seg, n_max).float()
            if pos_weight_val != 1.0:
                row_pw = torch.tensor(
                    [
                        [
                            1.0
                            if (
                                r.get("mode") == "funder_string"
                                or (r.get("mode") is None and hub_set_model.is_bare_mode1_query(r["s"]))
                            )
                            else pos_weight_val
                        ]
                        for r in rows
                    ],
                    device=dev,
                    dtype=torch.float32,
                )
                elem_pad = F.binary_cross_entropy_with_logits(
                    z_pad, y_pad.float(), reduction="none", pos_weight=row_pw.expand_as(z_pad)
                )
            else:
                elem_pad = F.binary_cross_entropy_with_logits(z_pad, y_pad.float(), reduction="none")
            real_f = real_pad.float()
            query_loss = (elem_pad * real_f).sum(dim=1) / real_f.sum(dim=1).clamp_min(1.0)
            loss_pad = (query_loss * (w_pad / mean_w)).mean()
            loss_pad.backward()

            # Exact packed loss & gradients on the same mini-batch.
            plan = packer.plan_epoch(rows, rng=random.Random(0))
            sel = np.arange(len(rows), dtype=np.int64)
            ids_pk, cand_pk, cnt_pk, cu_pk, longest = packer.pack(plan, sel)
            ci = hub_set_model.ranges(plan.first[sel], plan.n[sel])
            keep = np.flatnonzero(plan.mask[ci]).astype(np.int64, copy=False)
            ci_keep = ci[keep]
            row_cw_base = (plan.row_w / mean_w) / np.maximum(plan.unmasked_cnt, 1.0)
            cw_keep = (np.repeat(row_cw_base, plan.n)[ci_keep] / float(len(sel))).astype(np.float32)
            y_keep = plan.targets[ci_keep]
            ids_t, cand_t, cnt_t, cu_t, y_t, idx_t, cw_t = packer._to_device(
                (ids_pk, cand_pk, cnt_pk, cu_pk, y_keep, keep, cw_keep), dev, 0
            )
            z_pk = model_pack.forward_packed(ids_t, cand_t, cnt_t, cu_t, longest)
            z_keep = z_pk.float().index_select(0, idx_t)
            if pos_weight_val != 1.0:
                pw_keep = np.repeat(np.where(plan.is_mode1, 1.0, pos_weight_val).astype(np.float32), plan.n)[ci_keep]
                (pw_t,) = packer._to_device((pw_keep,), dev, 1)
                elem_pk = F.binary_cross_entropy_with_logits(z_keep, y_t, pos_weight=pw_t, reduction="none")
            else:
                elem_pk = F.binary_cross_entropy_with_logits(z_keep, y_t, reduction="none")
            loss_pk = (elem_pk * cw_t).sum()
            loss_pk.backward()

            self.assertTrue(
                torch.allclose(loss_pk, loss_pad, rtol=1e-6, atol=1e-6),
                f"pos_weight={pos_weight_val}: loss_pk={loss_pk.item()} vs loss_pad={loss_pad.item()}",
            )
            for (name, p_pad), (_, p_pk) in zip(model_pad.named_parameters(), model_pack.named_parameters()):
                self.assertTrue(
                    torch.allclose(p_pk.grad, p_pad.grad, rtol=1e-6, atol=1e-6),
                    f"grad mismatch for {name} (pos_weight={pos_weight_val}): max diff {(p_pk.grad - p_pad.grad).abs().max().item()}",
                )

        # Full 2-epoch train_model_epochs parity when all rows fit in one step per epoch.
        torch.manual_seed(321)
        m_pad = hub_set_model.SetModel(_TinyPackedEncoder(hidden_size=16))
        m_pk = copy.deepcopy(m_pad)
        stats_pad = stage2_set_model.train_model_epochs(
            model=m_pad,
            packer=packer,
            epoch_builders=lambda _ep: rows,
            epochs=2,
            lr=1e-3,
            weight_decay=0.01,
            batch_size=32,
            rng=random.Random(55),
            dev=dev,
            log=lambda _m: None,
            tag="pad_test",
            log_every=1,
            pos_weight=2.0,
            packed=False,
        )
        stats_pk = stage2_set_model.train_model_epochs(
            model=m_pk,
            packer=packer,
            epoch_builders=lambda _ep: rows,
            epochs=2,
            lr=1e-3,
            weight_decay=0.01,
            batch_size=32,
            rng=random.Random(55),
            dev=dev,
            log=lambda _m: None,
            tag="pack_test",
            log_every=1,
            pos_weight=2.0,
            batch_tokens=40960,
            packed=True,
        )
        self.assertFalse(stats_pad["packed"])
        self.assertTrue(stats_pk["packed"])
        self.assertEqual(stats_pad["steps"], 2)
        self.assertEqual(stats_pk["steps"], 2)
        for (name, p_pad), (_, p_pk) in zip(m_pad.named_parameters(), m_pk.named_parameters()):
            self.assertTrue(
                torch.allclose(p_pk.detach(), p_pad.detach(), rtol=1e-5, atol=1e-5),
                f"weight mismatch after 2 epochs for {name}: max diff {(p_pk - p_pad).abs().max().item()}",
            )

        # Verify train_packed also works cleanly with a plain hub_set_model.Packer and logs steps cleanly.
        plain_rows = [r for r in rows if not any(str(c).startswith("__twin__:") for c in r["c"])]
        plain_packer = hub_set_model.Packer(
            _CharTokenizer(), records, query_max_tokens=80, card_max_tokens=48, max_tokens=512
        )
        m_plain = hub_set_model.SetModel(_TinyPackedEncoder(hidden_size=16))
        logs: list[str] = []
        plain_stats = stage2_set_model.train_packed(
            model=m_plain,
            packer=plain_packer,
            epoch_builders=plain_rows,
            epochs=1,
            lr=1e-3,
            batch_tokens=200,
            rng=random.Random(7),
            dev=dev,
            log=logs.append,
            tag="plain",
            log_every=1,
            pos_weight=2.0,
        )
        self.assertTrue(plain_stats["packed"])
        self.assertGreaterEqual(plain_stats["steps"], 1)
        self.assertTrue(any("plain step " in m for m in logs))

    def test_backward_compatible_imports_and_cli_flags(self) -> None:
        self.assertIs(stage2_set_model.SetModel, hub_set_model.SetModel)
        self.assertIs(stage2_set_model.SetMatcher, hub_set_model.SetMatcher)
        self.assertIs(stage2_set_model.score_padded, hub_set_model.scores)
        self.assertIs(stage2_set_model.score_packed, hub_set_model.packed_scores)
        self.assertIs(stage2_set_model._token_batches, hub_set_model.token_batches)
        self.assertIs(stage2_set_model.is_bare_mode1_query, hub_set_model.is_bare_mode1_query)
        self.assertIs(stage2_set_model.resolve_query_calibration, hub_set_model.resolve_query_calibration)
        self.assertIs(stage2_set_model.calibrate_prob, hub_set_model.calibrate_prob)
        self.assertIs(stage2_set_model.flash_attn_available, hub_set_model.flash_attn_available)
        self.assertIs(stage2_set_model.cuda_amp_dtype, hub_set_model.cuda_amp_dtype)
        self.assertIs(stage2_set_model.Packer, stage2_set_model.TrainPacker)
        self.assertTrue(issubclass(stage2_set_model.TrainPacker, hub_set_model.Packer))
        self.assertIsInstance(stage2_set_model.create_set_model(_TinyPackedEncoder(hidden_size=8)), hub_set_model.SetModel)

        self.assertIs(evaluate_scorecard.SetMatcher, hub_set_model.SetMatcher)
        self.assertIs(evaluate_scorecard.calibrate_prob, hub_set_model.calibrate_prob)
        self.assertIs(evaluate_scorecard.resolve_query_calibration, hub_set_model.resolve_query_calibration)

        parser = stage2_set_model.build_parser()
        a_2a = parser.parse_args(["pretrain_stage2a", "--pretrain-rows", "r.jsonl.gz", "--out-dir", "out"])
        self.assertEqual(a_2a.batch_tokens, 40960)
        self.assertFalse(a_2a.no_packed)

        a_fold = parser.parse_args(
            ["train_fold", "--fold", "0", "--candidates-dir", "c", "--out-dir", "out", "--no-packed", "--batch-tokens", "16384"]
        )
        self.assertEqual(a_fold.batch_tokens, 16384)
        self.assertTrue(a_fold.no_packed)

        a_fin = parser.parse_args(["train_final", "--candidates-dir", "c", "--out-dir", "out"])
        self.assertEqual(a_fin.batch_tokens, 40960)
        self.assertFalse(a_fin.no_packed)


    def test_flash_attn_available_sm80_capability_guard(self) -> None:
        fake_fa = types.ModuleType("flash_attn")
        with mock.patch.dict(sys.modules, {"flash_attn": fake_fa}):
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)),
            ):
                self.assertFalse(hub_set_model.flash_attn_available())
                self.assertFalse(hub_set_model.flash_attn_available("cuda"))
                self.assertFalse(hub_set_model.flash_attn_available(torch.device("cuda:0")))
                self.assertFalse(hub_set_model.flash_attn_available(SimpleNamespace(type="cuda", index=0)))

            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 0)),
            ):
                self.assertFalse(hub_set_model.flash_attn_available(torch.device("cuda:0")))

            for cap in ((8, 0), (8, 6), (9, 0)):
                with (
                    mock.patch.object(torch.cuda, "is_available", return_value=True),
                    mock.patch.object(torch.cuda, "get_device_capability", return_value=cap),
                ):
                    self.assertTrue(hub_set_model.flash_attn_available())
                    self.assertTrue(hub_set_model.flash_attn_available("cuda"))
                    self.assertTrue(hub_set_model.flash_attn_available(torch.device("cuda:0")))
                    self.assertTrue(hub_set_model.flash_attn_available(SimpleNamespace(type="cuda")))
                    self.assertFalse(hub_set_model.flash_attn_available("cpu"))
                    self.assertFalse(hub_set_model.flash_attn_available(torch.device("cpu")))
                    self.assertFalse(hub_set_model.flash_attn_available(SimpleNamespace(type="mps")))

            with mock.patch.object(torch.cuda, "is_available", return_value=False):
                self.assertTrue(hub_set_model.flash_attn_available())
                self.assertFalse(hub_set_model.flash_attn_available("cuda"))
                self.assertFalse(hub_set_model.flash_attn_available("cpu"))

            # Pre-Ampere T4 (sm_75) must disable packed training and fall back SetMatcher to fp16 padded SDPA.
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)),
                mock.patch.object(torch.cuda, "is_bf16_supported", return_value=False),
            ):
                self.assertFalse(
                    stage2_set_model._should_use_packed_training("dummy/model", None, torch.device("cuda:0"))
                )
                with tempfile.TemporaryDirectory() as tmp:
                    import json

                    with open(os.path.join(tmp, "set_model_config.json"), "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "query_max_tokens": 64,
                                "card_max_tokens": 32,
                                "max_tokens": 256,
                                "threshold": 0.5,
                                "calibration": {"a": 1.0, "b": 0.0},
                            },
                            f,
                        )
                    seen_kw = []

                    def _fake_load_enc(_path, **kw):
                        seen_kw.append(kw)
                        return _TinyPackedEncoder(hidden_size=8, attn_impl="sdpa")

                    head_sd = {
                        "weight": torch.ones((1, 8), dtype=torch.float32),
                        "bias": torch.zeros((1,), dtype=torch.float32),
                    }
                    with (
                        mock.patch.object(hub_set_model, "load_encoder", side_effect=_fake_load_enc),
                        mock.patch("safetensors.torch.load_file", return_value=head_sd),
                        mock.patch("transformers.AutoConfig.from_pretrained", return_value=SimpleNamespace(model_type="modernbert")),
                        mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=_CharTokenizer()),
                        mock.patch.object(hub_set_model.SetModel, "to", lambda self_m, _d: self_m),
                    ):
                        sm = hub_set_model.SetMatcher(
                            tmp, {"https://ror.org/01": "[01] Alpha"}, device="cuda:0", compile=True
                        )
                    self.assertFalse(sm.packed)
                    self.assertEqual(seen_kw[-1]["dtype"], torch.float16)
                    self.assertIsNone(seen_kw[-1]["attn_implementation"])
                    self.assertFalse(seen_kw[-1]["compile"])

    def test_to_device_mid_loop_exception_rearms_and_thread_stream_isolation(self) -> None:
        packer = hub_set_model.Packer(_CharTokenizer(), {"https://ror.org/01": "alpha"})

        # Part 1: mid-loop OOM on array k > 0 still arms event so next call syncs before overwrite.
        event_log: list[tuple[str, int]] = []
        created_events: list[object] = []

        class _TrackingEvent:
            def __init__(self) -> None:
                self.eid = len(created_events)
                created_events.append(self)

            def synchronize(self) -> None:
                event_log.append(("sync", self.eid))

            def record(self, _stream) -> None:
                event_log.append(("record", self.eid))

        orig_empty = torch.empty
        fail_on_call = {"target": -1, "count": 0}

        class _FlakyPinnedTensor:
            def __init__(self, data: torch.Tensor) -> None:
                self._t = data

            @property
            def dtype(self):
                return self._t.dtype

            def numel(self) -> int:
                return self._t.numel()

            def __getitem__(self, item):
                return _FlakyPinnedTensor(self._t[item])

            def copy_(self, src: torch.Tensor):
                self._t.copy_(src)
                return self

            def reshape(self, *shape):
                return _FlakyPinnedTensor(self._t.reshape(*shape))

            def to(self, device, non_blocking=False):
                fail_on_call["count"] += 1
                if fail_on_call["count"] == fail_on_call["target"]:
                    raise RuntimeError("CUDA out of memory")
                return self._t.clone()

        current_stream_holder = {"stream": SimpleNamespace(cuda_stream=101)}
        fake_cuda = SimpleNamespace(
            device=lambda _dev: contextlib.nullcontext(),
            Event=_TrackingEvent,
            current_stream=lambda _dev: current_stream_holder["stream"],
            current_device=lambda: 0,
        )
        fake_dev = SimpleNamespace(type="cuda", index=0)

        with (
            mock.patch.object(hub_set_model.torch, "cuda", fake_cuda),
            mock.patch.object(
                hub_set_model.torch,
                "empty",
                side_effect=lambda cap, dtype=None, pin_memory=False: _FlakyPinnedTensor(orig_empty(cap, dtype=dtype)),
            ),
        ):
            # Fail on 1st array before any DMA is enqueued -> event must NOT be recorded.
            fail_on_call["target"] = 1
            fail_on_call["count"] = 0
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                packer._to_device((np.array([1, 2], dtype=np.int32), np.array([3, 4], dtype=np.int32)), fake_dev, slot=0)
            self.assertEqual(event_log, [])

            # Fail on 2nd array after 1st array DMA succeeded -> event 0 MUST be recorded in finally.
            fail_on_call["target"] = 2
            fail_on_call["count"] = 0
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                packer._to_device((np.array([1, 2], dtype=np.int32), np.array([3, 4], dtype=np.int32)), fake_dev, slot=0)
            self.assertEqual(event_log, [("record", 0)])

            # Subsequent call on slot 0 MUST sync event 0 before overwriting pinned staging memory.
            fail_on_call["target"] = -1
            fail_on_call["count"] = 0
            out0, out1 = packer._to_device(
                (np.array([5, 6], dtype=np.int32), np.array([7, 8], dtype=np.int32)), fake_dev, slot=0
            )
            self.assertEqual(out0.tolist(), [5, 6])
            self.assertEqual(out1.tolist(), [7, 8])
            self.assertEqual(event_log, [("record", 0), ("sync", 0), ("record", 0)])

            # Switching CUDA stream on the same thread isolates pinned rings per stream.
            current_stream_holder["stream"] = SimpleNamespace(cuda_stream=202)
            (out_s2,) = packer._to_device((np.array([9, 10], dtype=np.int32),), fake_dev, slot=0)
            self.assertEqual(out_s2.tolist(), [9, 10])
            self.assertEqual(len(created_events), 4)
            self.assertEqual(event_log[-1], ("record", 2))

        # Part 2: concurrent threads sharing one Packer get isolated thread-local rings and buffers.
        thread_events_lock = threading.Lock()
        thread_events: list[tuple[int, int]] = []

        class _ThreadEvent:
            def __init__(self) -> None:
                self.tid = threading.get_ident()
                with thread_events_lock:
                    self.eid = len(thread_events)
                    thread_events.append((self.tid, self.eid))

            def synchronize(self) -> None:
                assert self.tid == threading.get_ident()

            def record(self, _stream) -> None:
                assert self.tid == threading.get_ident()

        class _PlainPinnedTensor:
            def __init__(self, data: torch.Tensor) -> None:
                self._t = data

            @property
            def dtype(self):
                return self._t.dtype

            def numel(self) -> int:
                return self._t.numel()

            def __getitem__(self, item):
                return _PlainPinnedTensor(self._t[item])

            def copy_(self, src: torch.Tensor):
                self._t.copy_(src)
                return self

            def reshape(self, *shape):
                return _PlainPinnedTensor(self._t.reshape(*shape))

            def to(self, _device, non_blocking=False):
                assert non_blocking is True
                return self._t.clone()

        mt_packer = hub_set_model.Packer(_CharTokenizer(), {"https://ror.org/01": "alpha"})
        mt_cuda = SimpleNamespace(
            device=lambda _dev: contextlib.nullcontext(),
            Event=_ThreadEvent,
            current_stream=lambda _dev: SimpleNamespace(cuda_stream=777),
            current_device=lambda: 0,
        )
        n_threads = 4
        barrier = threading.Barrier(n_threads)
        errors: list[BaseException] = []

        def _worker(tid_idx: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                for step in range(25):
                    base = tid_idx * 10000 + step * 10
                    arr = np.arange(base, base + 12, dtype=np.int32)
                    (got,) = mt_packer._to_device((arr,), fake_dev, slot=step)
                    if got.tolist() != arr.tolist():
                        raise AssertionError(f"Cross-thread corruption: {got.tolist()} != {arr.tolist()}")
            except BaseException as exc:
                errors.append(exc)

        with (
            mock.patch.object(hub_set_model.torch, "cuda", mt_cuda),
            mock.patch.object(
                hub_set_model.torch,
                "empty",
                side_effect=lambda cap, dtype=None, pin_memory=False: _PlainPinnedTensor(orig_empty(cap, dtype=dtype)),
            ),
        ):
            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=10.0)

        self.assertEqual(errors, [])
        self.assertEqual(len(thread_events), n_threads * 2)
        self.assertEqual(len({tid for tid, _ in thread_events}), n_threads)

    def test_set_model_forward_keeps_fp32_head_under_autocast(self) -> None:
        torch.manual_seed(11)
        packer = hub_set_model.Packer(_CharTokenizer(), {"https://ror.org/01": "Alpha", "https://ror.org/02": "Beta"})
        model = hub_set_model.SetModel(_TinyPackedEncoder(hidden_size=16))
        model.eval()
        ids, mask, seg, n_max = packer(
            [("[TARGET] name: Alpha", ["https://ror.org/01", "https://ror.org/02"])], torch.device("cpu")
        )
        with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            z = model(ids, mask, seg, n_max)
        self.assertEqual(z.dtype, torch.float32)

    def test_make_adamw_generator_fallback_on_runtime_error(self) -> None:
        linear = nn.Linear(4, 2)
        expected_params = list(linear.parameters())
        seen_calls: list[tuple[list[torch.nn.Parameter], dict]] = []

        def _fake_adamw(params, **kw):
            materialized = list(params)
            seen_calls.append((materialized, dict(kw)))
            if kw.get("fused"):
                raise RuntimeError("fused AdamW unsupported on this device")
            if not materialized:
                raise ValueError("optimizer got an empty parameter list")
            return SimpleNamespace(params=materialized, kwargs=kw)

        fake_torch = SimpleNamespace(optim=SimpleNamespace(AdamW=_fake_adamw))
        opt = stage2_set_model._make_adamw(
            fake_torch, (p for p in linear.parameters()), lr=1e-3, weight_decay=0.01, cuda=True
        )
        self.assertEqual(len(seen_calls), 2)
        self.assertTrue(seen_calls[0][1].get("fused"))
        self.assertNotIn("fused", seen_calls[1][1])
        self.assertEqual(len(opt.params), len(expected_params))
        for got_p, exp_p in zip(opt.params, expected_params):
            self.assertIs(got_p, exp_p)

        seen_calls.clear()
        opt_cpu = stage2_set_model._make_adamw(
            fake_torch, (p for p in linear.parameters()), lr=1e-3, weight_decay=0.01, cuda=False
        )
        self.assertEqual(len(seen_calls), 1)
        self.assertNotIn("fused", seen_calls[0][1])
        self.assertEqual(len(opt_cpu.params), len(expected_params))

    def test_optimizer_step_skips_scheduler_on_gradscaler_overflow(self) -> None:
        linear = nn.Linear(4, 1)
        opt_steps = 0
        sched_steps = 0

        class _FakeOpt:
            def step(self) -> None:
                nonlocal opt_steps
                opt_steps += 1

        class _FakeSched:
            def step(self) -> None:
                nonlocal sched_steps
                sched_steps += 1

        class _FakeScaler:
            def __init__(self, scale: float, overflow: bool) -> None:
                self._scale = scale
                self._overflow = overflow

            def scale(self, loss: torch.Tensor) -> torch.Tensor:
                return loss

            def unscale_(self, _opt) -> None:
                pass

            def get_scale(self) -> float:
                return self._scale

            def step(self, opt) -> None:
                if not self._overflow:
                    opt.step()

            def update(self) -> None:
                if self._overflow:
                    self._scale *= 0.5

        opt = _FakeOpt()
        sched = _FakeSched()

        # Overflow step: GradScaler halves scale -> sched.step() must be skipped.
        loss_overflow = linear(torch.ones(1, 4)).sum()
        overflow_scaler = _FakeScaler(scale=65536.0, overflow=True)
        stage2_set_model._optimizer_step(torch, loss_overflow, opt, sched, linear, overflow_scaler)
        self.assertEqual(opt_steps, 0)
        self.assertEqual(sched_steps, 0)
        self.assertEqual(overflow_scaler.get_scale(), 32768.0)

        # Clean scaled step: scale preserved -> sched.step() must advance.
        loss_ok = linear(torch.ones(1, 4)).sum()
        ok_scaler = _FakeScaler(scale=32768.0, overflow=False)
        stage2_set_model._optimizer_step(torch, loss_ok, opt, sched, linear, ok_scaler)
        self.assertEqual(opt_steps, 1)
        self.assertEqual(sched_steps, 1)

        # Unscaled step: always advances optimizer and scheduler.
        loss_plain = linear(torch.ones(1, 4)).sum()
        stage2_set_model._optimizer_step(torch, loss_plain, opt, sched, linear, None)
        self.assertEqual(opt_steps, 2)
        self.assertEqual(sched_steps, 2)

    def test_score_oof_rows_preserves_fp32_weights_bit_for_bit_and_uses_autocast(self) -> None:
        torch.manual_seed(17)
        records = {"https://ror.org/01": "[01] Alpha", "https://ror.org/02": "[02] Beta"}
        packer = stage2_set_model.TrainPacker(
            _CharTokenizer(), records, query_max_tokens=64, card_max_tokens=32, max_tokens=256, card_id_dropout=0.0
        )
        model = hub_set_model.SetModel(_TinyPackedEncoder(hidden_size=8, attn_impl="flash_attention_2"))
        self.assertTrue(stage2_set_model._is_fa2_modernbert(model))
        with torch.no_grad():
            for p in model.enc.parameters():
                p.add_(1.234567e-5)
        orig_enc_params = [p.detach().clone() for p in model.enc.parameters()]
        # Confirm bf16 round-trip would have destroyed mantissa bits.
        self.assertTrue(any(not torch.equal(p.to(torch.bfloat16).float(), p) for p in orig_enc_params))

        autocast_calls: list[tuple[str | None, object]] = []
        orig_autocast = torch.autocast

        @contextlib.contextmanager
        def _record_autocast(device_type=None, dtype=None, enabled=True, **kw):
            if enabled:
                autocast_calls.append((device_type, dtype))
                yield
            else:
                with orig_autocast(device_type="cpu", enabled=False):
                    yield

        def _cpu_to_device(arrays, _device, _slot=0):
            return tuple(torch.from_numpy(np.asarray(x)) for x in arrays)

        fake_cuda_dev = SimpleNamespace(type="cuda", index=0)
        items = [("[TARGET] name: Alpha", ["https://ror.org/01", "https://ror.org/02"])]
        with (
            mock.patch.object(stage2_set_model, "flash_attn_available", return_value=True),
            mock.patch.object(hub_set_model, "cuda_amp_dtype", return_value=torch.bfloat16),
            mock.patch.object(hub_set_model.torch, "autocast", side_effect=_record_autocast),
            mock.patch.object(packer, "_to_device", side_effect=_cpu_to_device),
        ):
            out = stage2_set_model.score_oof_rows(model, packer, items, fake_cuda_dev, batch_tokens=1024)

        self.assertEqual(len(out), 1)
        self.assertEqual(len(out[0]), 2)
        self.assertEqual(autocast_calls, [("cuda", torch.bfloat16)])
        for p, orig_p in zip(model.enc.parameters(), orig_enc_params):
            self.assertEqual(p.dtype, torch.float32)
            self.assertTrue(torch.equal(p, orig_p), "model.enc fp32 mantissa bits were altered during OOF scoring")

    def test_train_packer_zero_dropout_and_padded_list_epoch_builders(self) -> None:
        ror_a = "https://ror.org/021nxhr62"
        ror_b = "https://ror.org/029chgv08"
        records = {
            ror_a: "[021nxhr62] National Science Foundation | loc: Alexandria, US | fundref: 100000001",
            ror_b: "[029chgv08] Wellcome Trust | loc: London, GB | fundref: 100010269",
        }
        tok = _CharTokenizer()
        packer = stage2_set_model.TrainPacker(
            tok, records, query_max_tokens=64, card_max_tokens=64, max_tokens=256, card_id_dropout=0.0
        )
        # Only normal cards tokenized; self.flat/self.rlen are NOT doubled.
        self.assertEqual(len(tok.calls), 1)
        self.assertEqual(len(packer.rlen), 2)
        self.assertEqual(len(packer.flat), sum(len(t) for t in packer.ctok.values()))
        self.assertEqual(packer.ctok_id_dropped, {})

        # Dynamic twins still pack cleanly at N..N+T-1 without copying self.flat.
        twin_a = f"__twin__:{ror_a}:Toronto, Ontario, Canada"
        rows = [
            {"mode": "funder_string", "s": "[TARGET] name: National Science Foundation", "c": [ror_a, ror_b], "y": [1.0, 0.0], "w": 1.0},
            {"mode": "funder_string", "s": "[TARGET] name: Wellcome Trust", "c": [ror_b, twin_a], "y": [0.0, 0.0], "w": 1.0},
        ]
        plan = packer.plan_epoch(rows, rng=random.Random(3))
        self.assertFalse(hasattr(plan, "flat"))
        self.assertEqual(plan.extra_base, 2)
        self.assertEqual(plan.c[3], 2)
        ids_pk, cand_pk, _, _, _ = packer.pack(plan, [0, 1])
        self.assertEqual(ids_pk[cand_pk == 3].tolist(), packer._tokenize_twin_card(twin_a))

        # train_model_epochs(..., packed=False) accepts a plain list epoch_builders across multiple epochs.
        torch.manual_seed(42)
        model = hub_set_model.SetModel(_TinyPackedEncoder(hidden_size=8))
        stats = stage2_set_model.train_model_epochs(
            model=model,
            packer=packer,
            epoch_builders=rows,
            epochs=2,
            lr=1e-3,
            weight_decay=0.01,
            batch_size=2,
            rng=random.Random(9),
            dev=torch.device("cpu"),
            log=lambda _m: None,
            tag="padded_list",
            log_every=1,
            pos_weight=2.0,
            packed=False,
        )
        self.assertFalse(stats["packed"])
        self.assertEqual(stats["steps"], 2)

        # Atomic JSON & parquet writers replace target cleanly and leave no stray .tmp files.
        import json
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            jpath = os.path.join(tmp, "done.json")
            stage2_set_model._atomic_write_json(jpath, {"ok": True})
            with open(jpath, encoding="utf-8") as f:
                self.assertEqual(json.load(f), {"ok": True})

            ppath = os.path.join(tmp, "oof.parquet")
            stage2_set_model._atomic_write_parquet(ppath, pa.Table.from_pylist([{"a": 1, "b": "x"}]))
            self.assertEqual(pq.read_table(ppath).to_pylist(), [{"a": 1, "b": "x"}])

            # Failed atomic write must clean up its temporary file.
            with self.assertRaises(TypeError):
                stage2_set_model._atomic_write_json(os.path.join(tmp, "bad.json"), {"bad": object()})
            self.assertEqual(sorted(os.listdir(tmp)), ["done.json", "oof.parquet"])

        # All-twin batch also packs cleanly through TrainPacker._card_tokens.
        all_twin_rows = [
            {"mode": "funder_string", "s": "[TARGET] name: NSF", "c": [twin_a], "y": [0.0], "w": 1.0},
        ]
        all_twin_plan = packer.plan_epoch(all_twin_rows, rng=random.Random(5))
        ids_at, cand_at, _, _, _ = packer.pack(all_twin_plan, [0])
        self.assertEqual(ids_at[cand_at == 0].tolist(), packer._tokenize_twin_card(twin_a))

        # load_init_set_model forwards attn_implementation=None without forcing "sdpa" on init_model.
        seen_attn: list[object] = []

        def _fake_load_enc_tok(_name, base_revision=None, dtype=None, attn_implementation=None, compile_model=False):
            seen_attn.append(attn_implementation)
            return _TinyPackedEncoder(hidden_size=8, attn_impl="eager"), _CharTokenizer()

        with tempfile.TemporaryDirectory() as tmp:
            head_path = os.path.join(tmp, "head.safetensors")
            open(head_path, "wb").close()
            head_sd = {
                "weight": torch.ones((1, 8), dtype=torch.float32),
                "bias": torch.zeros((1,), dtype=torch.float32),
            }
            with (
                mock.patch.object(stage2_set_model, "load_encoder_and_tokenizer", side_effect=_fake_load_enc_tok),
                mock.patch("safetensors.torch.load_file", return_value=head_sd),
            ):
                stage2_set_model.load_init_set_model("base", None, init_model=tmp, attn_implementation=None)
        self.assertEqual(seen_attn, [None])


if __name__ == "__main__":
    unittest.main()
