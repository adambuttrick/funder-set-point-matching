"""Set-level E5 interaction scorer with Layer-8 token alignment and disagreement gate."""
from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import NamedTuple
import uuid

import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from funder_set_point.fast_encoder import dequantize_int8
from funder_set_point.fast_features import F_DENSE_RANK, F_LEX_RANK, F_TOTAL
from funder_set_point.hub_set_model import cuda_amp_dtype

FAST_SCORER_SCHEMA = "funder-e5-layer8-alignment-v1"
_SCORER_COMPILE_LOCK = threading.Lock()
_GATE_AMB_MAX_OFFSET = -2
_BIG_TIE_KEY = 1 << 60


def _save_safetensors_atomic(tensors: dict[str, torch.Tensor], path: str | os.PathLike, metadata: dict[str, str]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(tmp), metadata=metadata)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


class AlignedInputs(NamedTuple):
    """Per-query aligned candidate pool, 4-quarter query slots, tabular features, and Layer-8 query tokens."""

    index: torch.Tensor
    query: torch.Tensor
    features: torch.Tensor
    tokens: torch.Tensor
    ids: torch.Tensor

    def select(self, ix) -> AlignedInputs:
        out = []
        for t in self:
            if isinstance(ix, torch.Tensor) and ix.device != t.device:
                out.append(t[ix.to(t.device)])
            else:
                out.append(t[ix])
        return AlignedInputs(*out)

    @classmethod
    def join(cls, parts: list[AlignedInputs]) -> AlignedInputs:
        return cls(*(torch.cat(ts, dim=0) for ts in zip(*parts, strict=True)))


def alignment_columns(
    ranks: torch.Tensor, lex: torch.Tensor, valid: torch.Tensor,
    k: int = 16, dense_k: int = 8, lex_cap: int = 48, *, index: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select top-`k` columns prioritizing `dense_k` dense hits, then lexical hits, then remaining dense hits."""
    b, c = ranks.shape
    if k >= c:
        return torch.arange(c, device=ranks.device, dtype=torch.long).unsqueeze(0).expand(b, -1)
    r_i, l_i = ranks.long(), lex.long()
    priority = torch.where(
        r_i < dense_k,
        r_i,
        torch.where(l_i < lex_cap, dense_k + l_i, dense_k + lex_cap + r_i),
    )
    if index is not None:
        # Break priority ties by record index so selected columns do not depend on shuffled candidate order.
        priority = priority * (1 << 24) + index.clamp_min(0).long()
        sentinel = 1 << 60
    else:
        sentinel = dense_k + lex_cap + 1000
    return priority.masked_fill(~valid, sentinel).topk(min(k, c), largest=False).indices


def _pool_tokens(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    x = x.masked_fill(~mask[..., None], 0.0)
    mean = x.sum(-2) / mask.sum(-1, keepdim=True).clamp_min(1)
    peak = x.masked_fill(~mask[..., None], -1e4).amax(-2)
    return torch.cat((mean, peak.masked_fill(~mask.any(-1, keepdim=True), 0.0)), dim=-1)


class TokenAlignment(nn.Module):
    """Bidirectional token-level alignment over contextual E5 Layer-8 states."""

    def __init__(self, hidden_dim: int = 768, align_k: int = 16, align_dense_k: int = 8, lex_cap: int = 48):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.align_k = int(align_k)
        self.align_dense_k = int(align_dense_k)
        self.lex_cap = int(lex_cap)
        self.project = nn.Sequential(nn.Linear(self.hidden_dim, 128), nn.GELU(), nn.Linear(128, 64, bias=False))
        self.exact_bias = nn.Parameter(torch.tensor(1.0))
        self.query = nn.Sequential(nn.Linear(3 * 64 + 6, 64), nn.GELU())
        self.record = nn.Sequential(nn.Linear(3 * 64 + 4, 64), nn.GELU())
        self.out = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256))

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        if not torch.is_autocast_enabled(tokens.device.type) and tokens.dtype != self.project[0].weight.dtype:
            tokens = tokens.to(self.project[0].weight.dtype)
        x = self.project(tokens)
        return (8.0 * F.normalize(x, dim=-1, eps=1e-6)).to(x.dtype)

    def forward(self, batch: AlignedInputs, table, projected: torch.Tensor | None = None, projected_scale: torch.Tensor | None = None) -> torch.Tensor:
        device = batch.index.device
        b, total_c = batch.index.shape
        if b == 0 or total_c == 0:
            return batch.features.new_zeros((b, total_c, 256))

        all_cols = self.align_k >= total_c
        if all_cols:
            ix = batch.index
            cols = None
        else:
            cols = alignment_columns(
                batch.features[..., F_DENSE_RANK], batch.features[..., F_LEX_RANK], batch.index >= 0,
                k=self.align_k, dense_k=self.align_dense_k, lex_cap=self.lex_cap, index=batch.index,
            )
            ix = batch.index.gather(1, cols)

        safe = ix.clamp_min(0).long()
        ids = table.ids[safe]
        qmask = batch.ids >= 0
        rmask = (ids >= 0) & (ix >= 0).unsqueeze(-1)

        q_tokens = batch.tokens
        if q_tokens.device != device:
            q_tokens = q_tokens.to(device, non_blocking=True)
        q = self.encode(q_tokens.masked_fill(~qmask[..., None], 0))

        if projected is None:
            t_toks = table.tokens
            r_raw = t_toks[safe.cpu()].to(device, non_blocking=True) if t_toks.device != device else t_toks[safe]
            r = self.encode(r_raw)
        else:
            r = projected[safe]
            sc = (
                projected_scale[safe]
                if projected_scale is not None and projected_scale.ndim >= 1 and projected_scale.shape[0] == projected.shape[0]
                else projected_scale
            )
            r = dequantize_int8(r, sc, q.dtype)
        r = r.masked_fill(~rmask[..., None], 0)

        b, c, s, _ = r.shape
        t = q.size(1)
        scores = (q @ r.flatten(1, 2).transpose(1, 2)).view(b, t, c, s).transpose(1, 2) / 8.0
        pairs = qmask[:, None, :, None] & rmask[:, :, None, :]
        exact = (batch.ids[:, None, :, None] == ids[:, :, None, :]) & pairs
        scores = (scores + self.exact_bias * exact.to(scores.dtype)).masked_fill(~pairs, -1e4)

        q_to_r = scores.softmax(-1).masked_fill(~pairs, 0) @ r
        r_to_q = (scores.softmax(-2).masked_fill(~pairs, 0).transpose(-1, -2).flatten(1, 2) @ q).view_as(r)

        best = scores.amax(-1)
        gap = torch.zeros_like(best)
        if c > 1:
            top_a, top_b = best.topk(2, dim=1).values.split(1, dim=1)
            gap = (best - torch.where(best == top_a, top_b, top_a)).masked_fill((top_b < -100) | (best < -100), 0.0)
        qhits = exact.any(-1)
        qidf = table.idf[batch.ids.clamp_min(0).long()][:, None, :].expand_as(best)
        qinfo = torch.stack(
            (best.clamp_min(-10.0), gap, qhits.to(best.dtype), (qhits & (qhits.sum(1, keepdim=True) == 1)).to(best.dtype), qidf, (gap > 0).to(best.dtype) * qidf),
            dim=-1,
        )
        rinfo = torch.stack(
            (scores.amax(-2).clamp_min(-10.0), exact.any(-2).to(best.dtype), table.idf[ids.clamp_min(0).long()], (r * r_to_q).sum(-1) / 8.0),
            dim=-1,
        )

        source = q[:, None].expand(-1, c, -1, -1)
        left = self.query(torch.cat((source, source * q_to_r, (source - q_to_r).abs(), qinfo.to(q.dtype)), dim=-1))
        right = self.record(torch.cat((r, r * r_to_q, (r - r_to_q).abs(), rinfo.to(q.dtype)), dim=-1))
        evidence = self.out(torch.cat((_pool_tokens(left, pairs.any(-1)), _pool_tokens(right, pairs.any(-2))), dim=-1))
        evidence = evidence.masked_fill(~pairs.any((-1, -2)).unsqueeze(-1), 0.0)
        if all_cols or cols is None:
            return evidence
        return evidence.new_zeros(b, total_c, 256).scatter(1, cols[..., None].expand_as(evidence), evidence)


class _SetBlock(nn.Module):
    """Permutation-equivariant pre-LN self-attention block over the query and candidate set."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(256)
        self.qkv = nn.Linear(256, 3 * 256)
        self.out = nn.Linear(256, 256)
        self.ff = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, n, 3, 4, 64).transpose(1, 3).unbind(2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        x = x + self.out(y.transpose(1, 2).reshape(b, n, 256))
        return x + self.ff(x)


class InteractionModel(nn.Module):
    """Set-conditioned candidate scorer fusing 4-slot similarity, 88 tabular features, and Layer-8 alignment."""

    hidden_size = 256

    def __init__(self, feature_count: int = F_TOTAL, hidden_dim: int = 768, *, align_k: int = 16, align_dense_k: int = 8, lex_cap: int = 48):
        super().__init__()
        self.feature_count = int(feature_count)
        self.hidden_dim = int(hidden_dim)
        self.project = nn.Linear(self.hidden_dim, 64, bias=False)
        self.slot_bias = nn.Parameter(torch.zeros(4, 4))
        self.interaction = nn.Linear(4 * 2 * 64, 128)
        self.features = nn.Linear(self.feature_count + 4 * 4, 128)
        self.blocks = nn.ModuleList(_SetBlock() for _ in range(3))
        self.norm = nn.LayerNorm(self.hidden_size)
        self.head = nn.Linear(self.hidden_size, 1)
        self.alignment = TokenAlignment(hidden_dim=self.hidden_dim, align_k=align_k, align_dense_k=align_dense_k, lex_cap=lex_cap)

    def _slots(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_autocast_enabled(x.device.type) and x.dtype != self.project.weight.dtype:
            x = x.to(self.project.weight.dtype)
        y = self.project(x)
        return (8.0 * F.normalize(y, dim=-1, eps=1e-6)).to(y.dtype)

    def forward(self, query_slots: torch.Tensor, record_slots: torch.Tensor, features: torch.Tensor, mask: torch.Tensor, evidence: torch.Tensor | None = None, projected: bool = False) -> torch.Tensor:
        b, c = mask.shape
        if b == 0:
            return torch.empty((0, c), dtype=torch.float32, device=mask.device)
        query_slots = query_slots.masked_fill(~mask.any(1)[:, None, None], 0.0)
        record_slots = record_slots.masked_fill(~mask[:, :, None, None], 0.0)
        if not torch.is_autocast_enabled(query_slots.device.type):
            query_slots = query_slots.to(self.project.weight.dtype)
            record_slots = record_slots.to(self.project.weight.dtype)
        q = self._slots(query_slots)
        r = record_slots.to(q.dtype) if projected else self._slots(record_slots)

        sim = (r.flatten(1, 2) @ q.transpose(1, 2)).view(b, c, 4, 4) / 8.0
        weights = (sim + self.slot_bias).masked_fill(~query_slots.any(-1)[:, None, None, :], -1e4)
        aligned = (weights.flatten(1, 2).softmax(-1).to(q.dtype) @ q).view_as(r)
        aligned = aligned.masked_fill(~r.any(-1, keepdim=True), 0.0)
        pairs = torch.cat((r * aligned, (r - aligned).abs()), dim=-1)
        values = features.masked_fill(~mask.unsqueeze(-1), 0.0).to(sim.dtype)
        x = torch.cat((self.interaction(pairs.flatten(2)), self.features(torch.cat((values, sim.flatten(2)), dim=-1))), dim=-1)
        if evidence is not None:
            x = x + evidence.to(x.dtype)

        x = torch.cat((q.flatten(1).unsqueeze(1), x), dim=1)
        valid = F.pad(mask, (1, 0), value=True)
        for block in self.blocks:
            x = block(x, valid)
        hidden = self.norm(x[:, 1:]).masked_fill(~mask.unsqueeze(-1), 0.0)
        return self.head(hidden).squeeze(-1).float().masked_fill(~mask, -1e4)


class InteractionScorer(nn.Module):
    """Standardized InteractionModel plus disagreement risk gate and safetensors checkpointing."""

    def __init__(self, feature_count: int = F_TOTAL, hidden_dim: int = 768, *, table=None, align_k: int = 16, align_dense_k: int = 8, lex_cap: int = 48, compile: bool = False):
        super().__init__()
        self.feature_count = int(feature_count)
        self.hidden_dim = int(hidden_dim)
        self.table = table
        self.model = InteractionModel(self.feature_count, self.hidden_dim, align_k=align_k, align_dense_k=align_dense_k, lex_cap=lex_cap)
        self.projected_slots: torch.Tensor | None = None
        self.projected_tokens: torch.Tensor | None = None
        self.projected_tokens_scale: torch.Tensor | None = None
        self._compiled_model = None
        self._compile_requested = bool(compile)
        self._compile = self._compile_requested and os.environ.get("FUNDER_COMPILE_SCORER", "0") == "1"
        self.register_buffer("mean", torch.zeros(self.feature_count, dtype=torch.float32))
        self.register_buffer("scale", torch.ones(self.feature_count, dtype=torch.float32))
        self.gate = nn.Sequential(nn.Linear(2 * self.feature_count + 8, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    @torch.no_grad()
    def project_records(self, table=None) -> None:
        tbl = self.table if table is None else table
        if tbl is None or tbl.slots is None or tbl.tokens is None:
            raise ValueError("project_records requires raw slots and tokens on the interaction index")
        amp_dtype = cuda_amp_dtype(tbl.slots.device) if tbl.slots.is_cuda else torch.float32
        with torch.autocast("cuda", dtype=amp_dtype, enabled=tbl.slots.is_cuda):
            self.projected_slots = self.model._slots(tbl.slots.float())
            self.projected_tokens = torch.cat([self.model.alignment.encode(x) for x in tbl.tokens.split(2048)])
        self.projected_tokens_scale = None

    def standardized(self, batch: AlignedInputs) -> torch.Tensor:
        return ((batch.features.float() - self.mean) / self.scale).clamp(-8.0, 8.0)

    def forward(self, records: torch.Tensor | None, batch: AlignedInputs, *, table=None) -> torch.Tensor:
        tbl = self.table if table is None else table
        if tbl is None:
            raise ValueError("InteractionScorer requires an aligned interaction index table")
        if batch.index.size(0) == 0:
            return batch.features.new_empty((0, batch.index.size(1)), dtype=torch.float32)
        valid = batch.index >= 0
        amp_dtype = cuda_amp_dtype(batch.index.device) if batch.index.is_cuda else torch.float32
        with torch.autocast("cuda", dtype=amp_dtype, enabled=batch.index.is_cuda):
            cached = not self.training and self.projected_slots is not None
            extra = self.model.alignment(
                batch,
                tbl,
                self.projected_tokens if cached else None,
                self.projected_tokens_scale if cached else None,
            )
            ix = batch.index.clamp_min(0).long()
            if cached:
                slots = self.projected_slots[ix]
            else:
                if records is None:
                    raise ValueError("raw record slots required when projected_slots are not cached")
                slots = records[ix].float()
            model_fn = self.model
            if (
                not self.training
                and self._compile
                and os.environ.get("FUNDER_COMPILE_SCORER", "0") == "1"
                and batch.index.is_cuda
            ):
                if self._compiled_model is None:
                    with _SCORER_COMPILE_LOCK:
                        if self._compiled_model is None:
                            self._compiled_model = torch.compile(self.model, dynamic=True)
                model_fn = self._compiled_model
            return model_fn(batch.query.float(), slots, self.standardized(batch), valid, evidence=extra, projected=cached)

    def gate_inputs(self, batch: AlignedInputs, logits: torch.Tensor) -> torch.Tensor:
        valid = batch.index >= 0
        p = logits.float().sigmoid().masked_fill(~valid, 0.0)
        n, c = p.shape
        f_dim = len(self.mean)
        if n == 0:
            return logits.new_empty((0, 2 * f_dim + 8), dtype=torch.float32)
        std = self.standardized(batch)
        p_rank = p.masked_fill(~valid, -1.0)
        if c >= 2:
            lex_cap = self.model.alignment.lex_cap
            dense_r = batch.features[..., F_DENSE_RANK].long()
            lex_r = batch.features[..., F_LEX_RANK].long() if batch.features.shape[-1] > F_LEX_RANK else torch.zeros_like(dense_r)
            tie_key = (((lex_cap + 1) * dense_r + lex_r) * (1 << 24) + batch.index.clamp_min(0).long()).masked_fill(~valid, _BIG_TIE_KEY)
            t_ord = tie_key.argsort(dim=1)
            p_ord = p_rank.gather(1, t_ord).argsort(dim=1, descending=True, stable=True)
            ix = t_ord.gather(1, p_ord[:, :2])
            top = p_rank.gather(1, ix)
            feats = std.gather(1, ix[..., None].expand(-1, -1, f_dim)).flatten(1)
            first, second = top[:, 0].clamp_min(0.0), top[:, 1].clamp_min(0.0)
            # Check dense rank 0 rather than slot index 0 so gate inputs stay permutation-invariant.
            is_zero = (batch.features[..., F_DENSE_RANK].gather(1, ix[:, :1]).squeeze(1) == 0).float()
        elif c == 1:
            first, second = p[:, 0], p.new_zeros(n)
            f0 = std[:, 0]
            feats = torch.cat((f0, torch.zeros_like(f0)), dim=1)
            is_zero = (batch.features[:, 0, F_DENSE_RANK] == 0).float()
        else:
            first = second = is_zero = p.new_zeros(n)
            feats = p.new_zeros(n, 2 * f_dim)
        ambiguity = torch.minimum(p, 1.0 - p).masked_fill(~valid, 0.0)
        amb_max = ambiguity.amax(1) if c > 0 else p.new_zeros(n)
        stats = torch.stack((first, second, first - second, p.sum(1), (p >= 0.5).float().sum(1), ambiguity.sum(1), amb_max, is_zero), dim=1)
        return torch.cat((feats, stats), dim=1)

    def decisions(self, batch: AlignedInputs, logits: torch.Tensor, risk: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        probs = logits.float().sigmoid().masked_fill(~(batch.index >= 0), 0.0)
        if not risk:
            return probs, None
        x = self.gate_inputs(batch, logits)
        return probs, 0.75 * self.gate(x).flatten().sigmoid() + 0.25 * x[:, _GATE_AMB_MAX_OFFSET]

    @torch.no_grad()
    def score(self, records: torch.Tensor | None, batch: AlignedInputs, risk: bool = False, *, batch_size: int = 512, table=None) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.eval()
        if len(batch.index) == 0:
            empty_p = batch.features.new_empty((0, batch.index.size(1)), dtype=torch.float32)
            return (empty_p, batch.features.new_empty((0,), dtype=torch.float32)) if risk else (empty_p, None)
        logits = torch.cat(
            [self(records, batch.select(slice(i, i + batch_size)), table=table) for i in range(0, len(batch.index), batch_size)],
            dim=0,
        )
        return self.decisions(batch, logits, risk=risk)

    def save(self, path: str | os.PathLike, metadata: dict | None = None) -> Path:
        raw_meta = dict(metadata or {})
        meta = {
            "schema": FAST_SCORER_SCHEMA,
            "feature_count": str(self.feature_count),
            "hidden_dim": str(self.hidden_dim),
            "query_max_tokens": str(raw_meta.get("query_max_tokens", 384)),
            "record_max_tokens": str(raw_meta.get("record_max_tokens", 128)),
            "query_tokens": str(raw_meta.get("query_tokens", 96)),
            "record_tokens": str(raw_meta.get("record_tokens", 96)),
            "align_k": str(self.model.alignment.align_k),
            "align_dense_k": str(self.model.alignment.align_dense_k),
            "lex_cap": str(self.model.alignment.lex_cap),
            "records": str(raw_meta.get("records", "")),
            "weights": str(raw_meta.get("weights", "")),
        }
        for k, v in raw_meta.items():
            if k not in meta and v is not None:
                meta[str(k)] = str(v)
        return _save_safetensors_atomic(self.state_dict(), path, meta)

    @classmethod
    def load(cls, path: str | os.PathLike, device: str | torch.device | None = None, *, table=None, compile: bool = False) -> tuple[InteractionScorer, dict[str, str]]:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            if meta.get("schema") != FAST_SCORER_SCHEMA:
                raise ValueError(f"incompatible scorer schema: {meta.get('schema')!r}")
            scorer = cls(
                feature_count=int(meta.get("feature_count", F_TOTAL)),
                hidden_dim=int(meta.get("hidden_dim", 768)),
                table=table,
                align_k=int(meta.get("align_k", 16)),
                align_dense_k=int(meta.get("align_dense_k", 8)),
                lex_cap=int(meta.get("lex_cap", 48)),
                compile=compile,
            )
            scorer.load_state_dict({k: f.get_tensor(k) for k in f.keys()}, strict=True)
        if device is not None:
            scorer.to(device)
        scorer.eval().requires_grad_(False)
        return scorer, meta
