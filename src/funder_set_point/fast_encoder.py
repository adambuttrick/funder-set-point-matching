"""Frozen E5 interaction encoder producing pooled, slot, token, and Layer-8 contextual tensors."""
from __future__ import annotations

from collections import OrderedDict
import contextlib
from functools import lru_cache
import itertools
import os
import threading

import numpy as np
import torch
import torch.nn.functional as F

from funder_set_point.hub_set_model import cuda_amp_dtype

_DISALLOWED_POOLING_MODES = (
    "pooling_mode_cls_token",
    "pooling_mode_max_tokens",
    "pooling_mode_mean_sqrt_len_tokens",
    "pooling_mode_weightedmean_tokens",
    "pooling_mode_lasttoken",
)
_PIN_TRANSFERS: OrderedDict[tuple[int, int], _PinnedTransfer] = OrderedDict()
_PIN_LOCK = threading.Lock()
_MAX_PIN_TRANSFERS = 8


def _quantize_int8(x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-vector int8 quantization with fp16 scale along the last dimension."""
    xf = x.float()
    if valid_mask is not None:
        xf = xf.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
    scale = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-7).to(torch.float16)
    q = (xf / scale.float().clamp_min(1e-7)).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor:
    """Dequantize a symmetric int8 tensor with optional per-vector scale into `dtype`."""
    if scale is None:
        return q if q.dtype == dtype else q.to(dtype)
    return q.to(dtype) * scale.to(dtype)


class _PinnedTransfer:
    """Double-buffered pinned host staging for asynchronous H2D copies on CUDA."""

    def __init__(self, device: torch.device):
        self.device = device
        self._lock = threading.Lock()
        with torch.cuda.device(device):
            self._slots = [({}, torch.cuda.Event(), False), ({}, torch.cuda.Event(), False)]

    def sync_all(self) -> None:
        with self._lock:
            for idx, (bufs, ev, armed) in enumerate(self._slots):
                if armed:
                    ev.synchronize()
                    self._slots[idx] = (bufs, ev, False)

    def to_device(self, arrays, slot: int):
        with self._lock:
            idx = slot & 1
            bufs, ev, armed = self._slots[idx]
            if armed:
                ev.synchronize()
                self._slots[idx] = (bufs, ev, False)
            out, enqueued = [], False
            try:
                for key, arr in enumerate(arrays):
                    src = torch.from_numpy(np.ascontiguousarray(arr))
                    n, bkey = src.numel(), (key, src.dtype)
                    buf = bufs.get(bkey)
                    if buf is None or buf.numel() < n:
                        buf = torch.empty(max(n, buf.numel() * 2 if buf is not None else 0), dtype=src.dtype, pin_memory=True)
                        bufs[bkey] = buf
                    view = buf[:n].view(src.shape)
                    view.copy_(src)
                    enqueued = True
                    out.append(view.to(self.device, non_blocking=True))
            finally:
                if enqueued:
                    ev.record(torch.cuda.current_stream(self.device))
                    self._slots[idx] = (bufs, ev, True)
            return tuple(out)


def _to_device(arrays, device: torch.device, slot: int):
    if device.type != "cuda":
        return tuple(torch.from_numpy(np.ascontiguousarray(x)).to(device) for x in arrays)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    resolved = torch.device("cuda", dev_idx)
    cache_key = (dev_idx, torch.cuda.current_stream(resolved).cuda_stream)
    evicted = None
    with _PIN_LOCK:
        transfer = _PIN_TRANSFERS.get(cache_key)
        if transfer is not None:
            _PIN_TRANSFERS.move_to_end(cache_key)
        else:
            transfer = _PinnedTransfer(resolved)
            _PIN_TRANSFERS[cache_key] = transfer
            if len(_PIN_TRANSFERS) > _MAX_PIN_TRANSFERS:
                _, evicted = _PIN_TRANSFERS.popitem(last=False)
    if evicted is not None:
        evicted.sync_all()
    return transfer.to_device(arrays, slot)


def _get_flash_varlen_qkvpacked():
    try:
        from flash_attn import flash_attn_varlen_qkvpacked_func
        return flash_attn_varlen_qkvpacked_func
    except ImportError:
        return None


def _is_normalize_module(mod) -> bool:
    try:
        from sentence_transformers.models import Normalize
        return isinstance(mod, Normalize)
    except ImportError:
        return type(mod).__name__ == "Normalize"


def _can_use_unpadded_xlmr(model, device: torch.device, packed: bool) -> bool:
    dev = torch.device(device)
    if not packed or dev.type != "cuda" or torch.is_grad_enabled() or not torch.cuda.is_available():
        return False
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(dev)[0] < 8 or _get_flash_varlen_qkvpacked() is None:
        return False
    try:
        n_mods = len(model)
    except TypeError:
        return False
    if n_mods not in (2, 3) or (n_mods == 3 and not _is_normalize_module(model[2])):
        return False
    pool = model[1]
    if not getattr(pool, "pooling_mode_mean_tokens", False) or any(getattr(pool, m, False) for m in _DISALLOWED_POOLING_MODES):
        return False
    auto = getattr(model[0], "auto_model", None)
    cfg = getattr(auto, "config", None)
    if (
        auto is None or cfg is None or getattr(auto, "peft_config", None) is not None
        or getattr(cfg, "model_type", None) != "xlm-roberta"
        or getattr(cfg, "position_embedding_type", "absolute") != "absolute"
        or getattr(cfg, "is_decoder", False) or getattr(cfg, "add_cross_attention", False)
    ):
        return False
    emb, enc = getattr(auto, "embeddings", None), getattr(auto, "encoder", None)
    if (
        emb is None or enc is None or not getattr(enc, "layer", None)
        or getattr(emb, "project_in", None) is not None
        or not isinstance(getattr(emb, "padding_idx", None), int)
    ):
        return False
    w_dtype, w_dev = emb.word_embeddings.weight.dtype, emb.word_embeddings.weight.device
    if w_dtype not in (torch.float16, torch.bfloat16) or w_dev != dev:
        return False
    for layer in enc.layer:
        sa = getattr(getattr(layer, "attention", None), "self", None)
        if sa is None or not (0 < getattr(sa, "attention_head_size", 0) <= 256):
            return False
        linears = (
            getattr(sa, "query", None), getattr(sa, "key", None), getattr(sa, "value", None),
            getattr(getattr(layer.attention, "output", None), "dense", None),
            getattr(getattr(layer, "intermediate", None), "dense", None),
            getattr(getattr(layer, "output", None), "dense", None),
        )
        if any(type(lin) is not torch.nn.Linear or lin.weight.dtype != w_dtype or lin.weight.device != w_dev for lin in linears):
            return False
    return True


def _tensor_sig(t: torch.Tensor | None):
    return None if t is None else (t._version, t.data_ptr(), t.dtype, t.device, tuple(t.shape))


def _fused_qkv(self_attn):
    qw, kw, vw = self_attn.query.weight, self_attn.key.weight, self_attn.value.weight
    qb, kb, vb = self_attn.query.bias, self_attn.key.bias, self_attn.value.bias
    key = tuple(_tensor_sig(t) for t in (qw, kw, vw, qb, kb, vb))
    cached_w = getattr(self_attn, "_fsp_fused_qkv_w", None)
    if getattr(self_attn, "_fsp_fused_qkv_key", None) == key and cached_w is not None and cached_w.device == qw.device and cached_w.dtype == qw.dtype:
        return cached_w, getattr(self_attn, "_fsp_fused_qkv_b", None)
    w_qkv = torch.cat((qw, kw, vw), dim=0)
    b_qkv = None if (qb is None and kb is None and vb is None) else torch.cat(
        tuple(torch.zeros(w.shape[0], device=w.device, dtype=w.dtype) if b is None else b for w, b in ((qw, qb), (kw, kb), (vw, vb))),
        dim=0,
    )
    if "_fsp_fused_qkv_w" in self_attn._buffers:
        self_attn._fsp_fused_qkv_w, self_attn._fsp_fused_qkv_b = w_qkv, b_qkv
    else:
        self_attn.register_buffer("_fsp_fused_qkv_w", w_qkv, persistent=False)
        self_attn.register_buffer("_fsp_fused_qkv_b", b_qkv, persistent=False)
    self_attn._fsp_fused_qkv_key = key
    return w_qkv, b_qkv


def _unpadded_xlmr_forward(auto_model, flat_ids, flat_pos, cu_seqlens, max_seqlen, token_layer=None, attn_fn=None):
    attn_fn = attn_fn or _get_flash_varlen_qkvpacked()
    if attn_fn is None:
        raise RuntimeError("flash_attn_varlen_qkvpacked_func is not available")
    emb = auto_model.embeddings
    x = emb.LayerNorm(emb.word_embeddings(flat_ids) + emb.token_type_embeddings.weight[0] + emb.position_embeddings(flat_pos))
    total_tokens, layer_tokens = flat_ids.shape[0], None
    for idx, layer in enumerate(auto_model.encoder.layer):
        sa = layer.attention.self
        nh, hd = sa.num_attention_heads, sa.attention_head_size
        w_qkv, b_qkv = _fused_qkv(sa)
        qkv = F.linear(x, w_qkv, b_qkv).view(total_tokens, 3, nh, hd)
        attn_out = attn_fn(qkv, cu_seqlens, max_seqlen, 0.0).reshape(total_tokens, nh * hd)
        del qkv
        x = layer.attention.output.LayerNorm(layer.attention.output.dense(attn_out) + x)
        del attn_out
        inter = layer.intermediate.intermediate_act_fn(layer.intermediate.dense(x))
        x = layer.output.LayerNorm(layer.output.dense(inter) + x)
        del inter
        if token_layer is not None and idx + 1 == token_layer:
            layer_tokens = x
    return x, layer_tokens


def _encode_unpadded_xlmr(
    model, tokens, lengths, order, first, special_ids, projection,
    pooled, slots, vectors, token_ids, contextual, token_layer, token_limit, batch_tokens, *, attn_fn=None,
):
    auto = model[0].auto_model
    device, dtype, dim = pooled.device, pooled.dtype, pooled.shape[1]
    padding_idx = auto.embeddings.padding_idx
    t_range = torch.arange(token_limit, device=device)[None, :]
    proj_w = projection.float() * (dim ** -0.5)
    lengths_list = lengths.tolist()
    batches, cur, cur_tokens = [], [], 0
    for idx in order.tolist():
        length = lengths_list[idx]
        if cur and cur_tokens + length > batch_tokens:
            batches.append(cur)
            cur, cur_tokens = [], 0
        cur.append(idx)
        cur_tokens += length
    if cur:
        batches.append(cur)

    for step, part in enumerate(batches):
        bsz = len(part)
        lens_np = np.fromiter((lengths_list[i] for i in part), dtype=np.int32, count=bsz)
        cu_np = np.empty(bsz + 1, dtype=np.int32)
        cu_np[0] = 0
        np.cumsum(lens_np, out=cu_np[1:])
        total_tokens, max_seqlen = int(cu_np[-1]), int(lens_np.max())
        flat_ids_np = np.fromiter(itertools.chain.from_iterable(tokens[i] for i in part), dtype=np.int32, count=total_tokens)
        flat_ids, cu_seqlens, lens_t, dest = _to_device((flat_ids_np, cu_np, lens_np, np.asarray(part, dtype=np.int64)), device, step)

        seq_idx = torch.repeat_interleave(torch.arange(bsz, device=device, dtype=torch.int64), lens_t.to(torch.int64), output_size=total_tokens)
        tok_offset = torch.arange(total_tokens, device=device, dtype=torch.int32)
        rel_pos = tok_offset - cu_seqlens[seq_idx]

        # Exact XLM-R position IDs even if literal pad_token_id appears inside text.
        non_pad = (flat_ids != padding_idx).to(torch.int32)
        pos_cs = torch.cumsum(non_pad, dim=0, dtype=torch.int32)
        pos_base = torch.zeros(bsz, device=device, dtype=torch.int32)
        starts = cu_seqlens[1:-1].to(torch.int64) if bsz > 1 else None
        if bsz > 1:
            pos_base[1:] = pos_cs[starts - 1]
        flat_pos = (pos_cs - pos_base[seq_idx]) * non_pad + padding_idx

        x, layer_tokens = _unpadded_xlmr_forward(auto, flat_ids, flat_pos, cu_seqlens, max_seqlen, token_layer=token_layer, attn_fn=attn_fn)
        x_f = x.float()
        summed = torch.zeros((bsz, dim), device=device, dtype=torch.float32)
        summed.index_add_(0, seq_idx, x_f)
        pooled[dest] = F.normalize(summed / lens_t[:, None].float().clamp_min(1e-9), dim=1).to(dtype)

        content = (rel_pos >= first) & (rel_pos < (lens_t[seq_idx] - 1))
        for special in special_ids:
            content &= flat_ids != special
        content_cs = torch.cumsum(content.to(torch.int64), dim=0)
        content_base = torch.zeros(bsz, device=device, dtype=torch.int64)
        if bsz > 1:
            content_base[1:] = content_cs[starts - 1]
        rank = content_cs - content_base[seq_idx] - 1
        counts = content_cs[cu_seqlens[1:].to(torch.int64) - 1] - content_base

        quarter = (rank * 4) // counts[seq_idx].clamp_min(1)
        slot_sentinel = bsz * 4
        slot_sums = torch.zeros((slot_sentinel + 1, dim), device=device, dtype=torch.float32)
        slot_sums.index_add_(0, torch.where(content, seq_idx * 4 + quarter, slot_sentinel), x_f)
        slots[dest] = F.normalize(slot_sums[:slot_sentinel].view(bsz, 4, dim), dim=-1, eps=1e-6).to(dtype)
        del x_f, summed, slot_sums

        tok_sentinel = bsz * token_limit
        src_idx = torch.zeros((tok_sentinel + 1,), device=device, dtype=torch.int64)
        src_idx.scatter_(0, torch.where(content & (rank < token_limit), seq_idx * token_limit + rank, tok_sentinel), tok_offset.to(torch.int64))
        src_idx = src_idx[:tok_sentinel].view(bsz, token_limit)
        has_tok = t_range < counts[:, None]

        token_ids[dest] = flat_ids[src_idx].to(token_ids.dtype).masked_fill(~has_tok, -1)
        if total_tokens <= tok_sentinel:
            proj = F.normalize(x.float() @ proj_w, dim=-1, eps=1e-6).to(dtype)
            vectors[dest] = proj[src_idx].masked_fill(~has_tok.unsqueeze(-1), 0)
            del proj
        else:
            vectors[dest] = F.normalize(x[src_idx].float() @ proj_w, dim=-1, eps=1e-6).to(dtype).masked_fill(~has_tok.unsqueeze(-1), 0)
        if token_layer is not None and contextual is not None and layer_tokens is not None:
            contextual[dest] = layer_tokens[src_idx].to(dtype).masked_fill(~has_tok.unsqueeze(-1), 0)
        del x, layer_tokens


@lru_cache(maxsize=16)
def _projection(dim: int, device: torch.device, dtype: torch.dtype, out_dim: int = 128) -> torch.Tensor:
    """Deterministic Gaussian projection shared by queries and passages across any hidden size."""
    generator = torch.Generator().manual_seed(1363)
    return torch.randn(dim, out_dim, generator=generator).to(device=device, dtype=dtype)


def _resolve_prefix(model, prompt: str) -> str:
    if prompt in ("query", "passage"):
        prompts = getattr(model, "prompts", None) or {}
        return str(prompts[prompt]) if prompts.get(prompt) else f"{prompt}: "
    return str(prompt)


def _get_encoder_layers(model):
    auto = model[0].auto_model
    enc = getattr(auto, "encoder", None)
    return enc.layer if (enc is not None and hasattr(enc, "layer")) else getattr(auto, "layers", None)


@torch.no_grad()
def encode_interactions(
    model, texts: list[str], prompt: str, max_length: int, batch_size: int = 256,
    token_limit: int = 96, token_layer: int | None = 8, *, packed: bool | None = None, batch_tokens: int = 131072,
) -> tuple[torch.Tensor, ...]:
    """Encode texts once into pooled, 4-quarter slots, projected token vectors, token IDs, and Layer-K states."""
    model.eval()
    tok = model.tokenizer
    device = torch.device(getattr(model, "device", next(model.parameters()).device))
    if getattr(tok, "padding_side", "right") != "right":
        raise ValueError("interaction encoding requires right padding")
    if batch_size <= 0 or max_length < 2 or token_limit < 1 or batch_tokens <= 0:
        raise ValueError("invalid interaction encoder size")

    prefix, n = _resolve_prefix(model, prompt), len(texts)
    get_dim = getattr(model[0], "get_word_embedding_dimension", None)
    dim = int(get_dim()) if callable(get_dim) else int(model[0].auto_model.config.hidden_size)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pooled = torch.empty(n, dim, device=device, dtype=dtype)
    slots = pooled.new_empty(n, 4, dim)
    vectors = pooled.new_zeros(n, token_limit, 128)
    token_ids = torch.full((n, token_limit), -1, device=device, dtype=torch.int32)
    output: tuple[torch.Tensor, ...] = (pooled, slots, vectors, token_ids)

    layers, eff_layer, contextual = None, None, None
    if token_layer is not None:
        layers = _get_encoder_layers(model)
        if not layers or token_layer < 1:
            raise ValueError("invalid interaction token layer")
        eff_layer = min(int(token_layer), len(layers))
        contextual = pooled.new_zeros(n, token_limit, dim)
        output = (*output, contextual)
    if n == 0:
        return output

    strings = [prefix + text for text in texts]
    if getattr(model[0], "do_lower_case", False):
        strings, prefix = [s.lower() for s in strings], prefix.lower()
    prefix_stripped = prefix.strip()
    first = 1 + (len(tok(prefix_stripped, add_special_tokens=False)["input_ids"]) if prefix_stripped else 0)
    tokens = tok(strings, truncation="longest_first", max_length=max_length, return_attention_mask=False)["input_ids"]
    lengths = np.array([len(t) for t in tokens], dtype=np.int64)
    order = np.argsort(-lengths, kind="stable")
    projection = _projection(dim, device, torch.float32, out_dim=128)
    special_ids = tuple(getattr(tok, "all_special_ids", ()) or ())

    use_packed = (os.environ.get("FUNDER_E5_PACKED", "1") != "0") if packed is None else bool(packed)
    if _can_use_unpadded_xlmr(model, device, use_packed):
        _encode_unpadded_xlmr(
            model, tokens, lengths, order, first, special_ids, projection,
            pooled, slots, vectors, token_ids, contextual, eff_layer, token_limit, batch_tokens,
        )
        return output

    q_range = torch.arange(4, device=device)[None, :, None]
    t_range = torch.arange(token_limit, device=device)[None, :]
    capture: list[torch.Tensor] = []
    hook = (
        layers[eff_layer - 1].register_forward_hook(
            lambda _m, _args, out: capture.append(out[0] if isinstance(out, tuple) else out)
        )
        if eff_layer is not None and layers is not None
        else None
    )
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    proj_w = projection.float() * (dim ** -0.5)
    amp_dtype = cuda_amp_dtype(device) if device.type == "cuda" else torch.float32
    try:
        start, step = 0, 0
        while start < n:
            width = int(lengths[order[start]])
            size = max(1, min(4 * batch_size, batch_size * 96 // max(width, 1))) if device.type == "cuda" else batch_size
            part = order[start:start + size]
            start += len(part)
            bsz = len(part)
            ids_np = np.full((bsz, width), pad_id, dtype=np.int64)
            for row, i in enumerate(part):
                ids_np[row, :lengths[i]] = tokens[i]
            ids_t, lens_t, dest = _to_device((ids_np, lengths[part], part), device, step)
            step += 1
            pos = torch.arange(width, device=device)[None, :]
            amp_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" else contextlib.nullcontext()
            with amp_ctx:
                features = model({"input_ids": ids_t, "attention_mask": (pos < lens_t[:, None]).to(torch.int64)})
            pooled[dest] = F.normalize(features["sentence_embedding"].float(), dim=1).to(dtype)
            h = features["token_embeddings"].to(dtype)

            content = (pos >= first) & (pos < (lens_t[:, None] - 1))
            for special in special_ids:
                content &= ids_t != special
            rank = content.to(torch.int64).cumsum(1) - 1
            counts = content.sum(1, keepdim=True)
            quarter = torch.where(content, (rank * 4) // counts.clamp_min(1), -1)
            slots[dest] = F.normalize((quarter[:, None, :] == q_range).float() @ h.float(), dim=-1, eps=1e-6).to(dtype)

            src_idx = torch.zeros((bsz, token_limit + 1), device=device, dtype=torch.long)
            src_idx.scatter_(1, torch.where(content & (rank < token_limit), rank, token_limit), pos.expand(bsz, width))
            src_idx = src_idx[:, :token_limit]
            has_tok = t_range < counts
            token_ids[dest] = ids_t.gather(1, src_idx).to(token_ids.dtype).masked_fill(~has_tok, -1)
            gather_idx = src_idx.unsqueeze(-1).expand(-1, -1, dim)
            vectors[dest] = F.normalize(h.gather(1, gather_idx).float() @ proj_w, dim=-1, eps=1e-6).to(dtype).masked_fill(~has_tok.unsqueeze(-1), 0)
            if eff_layer is not None and contextual is not None:
                contextual[dest] = capture.pop().to(dtype).gather(1, gather_idx).masked_fill(~has_tok.unsqueeze(-1), 0)
            del features, h
    finally:
        if hook is not None:
            hook.remove()
    return output
