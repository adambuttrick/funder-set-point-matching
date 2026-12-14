"""Standalone inference module for the funder-to-ROR packed set cross-encoder.

The model reads a serialized funder query and all candidate ROR v2.16 records in one sequence:
`[CLS] query [SEP] record 1 [SEP] record 2 [SEP] ...`. A linear head scores each candidate from
the mean of its token hidden states, and Platt scaling converts raw logits into calibrated
probabilities `p = 1 / (1 + exp(-(a * score + b)))`. Predictions keep every candidate with
`p >= threshold` (0.5).

Example:
    m = SetMatcher.from_pretrained("adambuttrick/funder-set-point-set-model-mmbert-base")
    q = format_query("National Science Foundation", award_ids=["DMS-2101234"], work_countries=["US"])
    m.predict([(q, ["https://ror.org/021nxhr62", ...])])

This module has zero dependencies on the training repository and needs only `torch`,
`transformers`, `safetensors`, `huggingface_hub`, and `numpy`.
"""
import gzip
import itertools
import json
import math
import os
import threading
from types import SimpleNamespace

import numpy as np

try:
    import torch

    _NN_MODULE = torch.nn.Module
    _no_grad = torch.no_grad()
except ImportError:  # pragma: no cover - allows non-torch helpers in lightweight environments
    torch = None
    _NN_MODULE = object

    def _no_grad(fn):
        return fn


DEFAULT_REPO_ID = "adambuttrick/funder-set-point-set-model-mmbert-base"
DEFAULT_CARDS_FILENAME = "ror_v2_16/ror_cards.jsonl.gz"


def _require_torch():
    if torch is None:
        raise ModuleNotFoundError("No module named 'torch'")


def cuda_amp_dtype(device=None):
    """Return bf16 on bf16-capable CUDA, fp16 on older CUDA, and fp32 on non-CUDA devices."""
    _require_torch()
    if device is None:
        dev_type = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev_type = device.type if hasattr(device, "type") else str(device).split(":")[0]
    if dev_type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def _clean_list(values, cap=None):
    if not values:
        return []
    if isinstance(values, str):
        values = [values]
    out = []
    for v in values:
        if v is None:
            continue
        s = " ".join(str(v).split())
        if s and s not in out:
            out.append(s)
            if cap and len(out) >= cap:
                break
    return out


def _format_sibling_item(item):
    if item is None:
        return ""
    if isinstance(item, dict):
        parts = []
        s_name = " ".join(str(item.get("funder_name") or item.get("name") or "").split())
        if s_name:
            parts.append(f"name: {s_name}")

        raw_ids = item.get("asserted_funder_ids")
        if raw_ids is None:
            raw_ids = item.get("ids") if item.get("ids") is not None else item.get("id")
        if raw_ids:
            if isinstance(raw_ids, (str, dict)):
                raw_ids = [raw_ids]
            fmt_ids = []
            for entry in raw_ids:
                if isinstance(entry, dict):
                    val = " ".join(str(entry.get("id") or "").split())
                    if not val:
                        continue
                    kind = (entry.get("type") or "id").strip()
                    tag = f"{kind}:{val}"
                else:
                    tag = " ".join(str(entry).split())
                if tag and tag not in fmt_ids:
                    fmt_ids.append(tag)
            if fmt_ids:
                parts.append(f"id: {', '.join(fmt_ids)}")

        schemes = _clean_list(item.get("funding_scheme") or item.get("scheme"))
        if schemes:
            parts.append(f"scheme: {'; '.join(schemes)}")
        awards = _clean_list(item.get("award_ids") or item.get("award"))
        if awards:
            parts.append(f"award: {', '.join(awards)}")
        titles = _clean_list(item.get("award_title") or item.get("title"))
        if titles:
            parts.append(f"title: {'; '.join(titles)}")
        return " ; ".join(parts)

    s = " ".join(str(item).split())
    if not s:
        return ""
    if s.startswith("name:") or " ; " in s:
        return s
    return f"name: {s}"


def format_query(
    name="",
    scheme=None,
    award_ids=None,
    award_title=None,
    siblings=None,
    work_countries=None,
    work_affiliations=None,
    work_title=None,
    funding_statement=None,
    work_affiliation_rors=None,
    work_language=None,
    work_type=None,
    work_venue=None,
) -> str:
    """Format a Mode 1..5 query string matching `[TARGET] ... [SIBLINGS] ... [WORK] ... [STATEMENT] ...`."""
    sections = []

    target_parts = []
    clean_name = " ".join(str(name or "").split())
    if clean_name:
        target_parts.append(f"name: {clean_name}")
    schemes = _clean_list(scheme)
    if schemes:
        target_parts.append(f"scheme: {'; '.join(schemes)}")
    awards = _clean_list(award_ids)
    if awards:
        target_parts.append(f"award: {', '.join(awards)}")
    titles = _clean_list(award_title)
    if titles:
        target_parts.append(f"title: {'; '.join(titles)}")
    if target_parts:
        sections.append(f"[TARGET] {' ; '.join(target_parts)}")

    if siblings:
        sib_items = [siblings] if isinstance(siblings, (str, dict)) else siblings
        sib_strs = []
        for item in sib_items:
            formatted = _format_sibling_item(item)
            if formatted:
                sib_strs.append(formatted)
        if sib_strs:
            sections.append(f"[SIBLINGS] {' | '.join(sib_strs)}")

    work_parts = []
    ccs = _clean_list(work_countries, cap=8)
    if ccs:
        work_parts.append(f"cc: {', '.join(ccs)}")
    arors = _clean_list(work_affiliation_rors, cap=5)
    if arors:
        work_parts.append(f"affil_ror: {', '.join(arors)}")
    affils = _clean_list(work_affiliations, cap=3)
    if affils:
        work_parts.append(f"affil: {' | '.join(affils)}")
    clean_work_lang = " ".join(str(work_language or "").split())
    if clean_work_lang:
        work_parts.append(f"lang: {clean_work_lang}")
    clean_work_type = " ".join(str(work_type or "").split())
    if clean_work_type:
        work_parts.append(f"type: {clean_work_type}")
    clean_work_venue = " ".join(str(work_venue or "").split())
    if clean_work_venue:
        work_parts.append(f"venue: {clean_work_venue}")
    clean_work_title = " ".join(str(work_title or "").split())
    if clean_work_title:
        work_parts.append(f"title: {clean_work_title[:160]}")
    if work_parts:
        sections.append(f"[WORK] {' ; '.join(work_parts)}")

    stmt = " ".join(str(funding_statement or "").split())
    if stmt:
        sections.append(f"[STATEMENT] {stmt}")

    return " ".join(sections)


def _read_cards_file(path: str) -> dict[str, str]:
    opener = gzip.open if path.endswith(".gz") else open
    cards = {}
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            cards[row["ror_id"]] = row["text"]
    return cards


def load_ror_cards(
    path_or_repo: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_CARDS_FILENAME,
) -> dict[str, str]:
    """Load `{ror_id: text}` from a local `.jsonl.gz` file, a directory containing `filename`, or the Hub."""
    if os.path.isfile(path_or_repo):
        return _read_cards_file(path_or_repo)
    if os.path.isdir(path_or_repo):
        candidate = os.path.join(path_or_repo, filename)
        if os.path.isfile(candidate):
            return _read_cards_file(candidate)
        alt = os.path.join(path_or_repo, os.path.basename(filename))
        if os.path.isfile(alt):
            return _read_cards_file(alt)
        raise FileNotFoundError(f"Could not find {filename!r} in directory {path_or_repo!r}")

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(repo_id=path_or_repo, filename=filename)
    return _read_cards_file(downloaded)


class SetModel(_NN_MODULE):
    """An encoder and an fp32 linear head on the mean of each candidate's token states."""

    def __init__(self, encoder):
        _require_torch()
        super().__init__()
        self.enc = encoder
        self.head = torch.nn.Linear(encoder.config.hidden_size, 1)

    def forward(self, ids, mask, seg, n):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        with torch.autocast(device_type=ids.device.type, enabled=False):
            h = h.float()
            B, _, D = h.shape
            w = (seg >= 0).float().unsqueeze(-1)
            idx = (seg.clamp_min(0) + torch.arange(B, device=ids.device).unsqueeze(1) * n).view(-1)
            sums = torch.zeros(B * n, D, device=ids.device, dtype=torch.float32).index_add_(0, idx, (h * w).view(-1, D))
            cnt = torch.zeros(B * n, device=ids.device, dtype=torch.float32).index_add_(0, idx, w.view(-1))
            return self.head(sums / cnt.clamp_min(1.0).unsqueeze(-1)).view(B, n)

    def forward_packed(self, ids, cand, cnt, cu_seqlens, max_seqlen):
        """Score every candidate of a packed batch (`Packer.pack`)."""
        h = self.encode_packed(ids, cu_seqlens, max_seqlen)
        # Keep the head projection and candidate reduction in fp32 even under bf16/fp16 autocast.
        with torch.autocast(device_type=ids.device.type, enabled=False):
            if cand.dtype != torch.long:
                cand = cand.long()
            cnt_f = cnt.float()
            w = self.head.weight[0].float()
            sums = torch.zeros(len(cnt) + 1, device=ids.device, dtype=torch.float32)
            # Slice fp32 casts to cap transient memory on large packed batches without altering fp32 sums.
            for s in range(0, h.shape[0], 16384):
                e = s + 16384
                hs = h[s:e]
                sums.index_add_(0, cand[s:e], (hs if hs.dtype == torch.float32 else hs.float()) @ w)
            return sums[:-1] / cnt_f + self.head.bias.float()

    def encode_packed(self, ids, cu_seqlens, max_seqlen):
        """Final token states of a packed batch for a ModernBERT encoder using `flash_attention_2`."""
        enc = self.enc
        h = enc.embeddings(input_ids=ids)
        for layer in enc.layers:
            h = layer(h, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)[0]
        return enc.final_norm(h)


def flash_attn_available(device=None) -> bool:
    """Return True when `flash_attn` is importable and the target CUDA device is Ampere (`sm_80`) or newer."""
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return False
    if device is None:
        if torch is not None and torch.cuda.is_available():
            return torch.cuda.get_device_capability()[0] >= 8
        return True
    if torch is None:
        return False
    if hasattr(device, "type") and not isinstance(device, torch.device):
        if device.type != "cuda":
            return False
        idx = getattr(device, "index", None)
        dev = torch.device("cuda", idx) if idx is not None else torch.device("cuda")
    else:
        dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(dev)[0] >= 8


def load_encoder(name_or_path, revision=None, dtype=None, attn_implementation=None, compile=False):
    """Load the encoder in `dtype` (default fp32), using SDPA for ModernBERT unless overridden."""
    _require_torch()
    from transformers import AutoConfig, AutoModel

    if dtype is None:
        dtype = torch.float32
    conf = AutoConfig.from_pretrained(name_or_path, revision=revision)
    kw = {}
    if getattr(conf, "model_type", None) == "modernbert":
        kw = {"reference_compile": compile, "attn_implementation": attn_implementation or "sdpa"}
    elif attn_implementation:
        kw = {"attn_implementation": attn_implementation}
    try:
        return AutoModel.from_pretrained(name_or_path, revision=revision, dtype=dtype, **kw)
    except TypeError:
        return AutoModel.from_pretrained(name_or_path, revision=revision, torch_dtype=dtype, **kw)


def ranges(start, length):
    """Return the concatenation of `range(s, s + n)` for each `(s, n)` in `(start, length)`."""
    end = np.cumsum(length)
    return np.arange(end[-1] if len(end) else 0) + np.repeat(start - (end - length), length)


class Packer:
    """Packs `[CLS] query [SEP] card_0 [SEP] ... [SEP]` sequences; card texts are tokenized once."""

    def __init__(
        self,
        tok,
        record_texts,
        query_max_tokens=384,
        card_max_tokens=96,
        max_tokens=4992,
        string_max_tokens=None,
    ):
        q_max = string_max_tokens if string_max_tokens is not None else query_max_tokens
        self.tok = tok
        self.slen = q_max
        self.card = card_max_tokens
        self.max_len = max_tokens
        self.start = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
        self.sep = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.sep

        ids = list(record_texts)
        self.ctok = {}
        for s in range(0, len(ids), 8192):
            part = ids[s:s + 8192]
            enc = tok(
                [record_texts[x] for x in part],
                add_special_tokens=False,
                truncation=True,
                max_length=card_max_tokens,
            )["input_ids"]
            self.ctok.update(zip(part, enc))

        self.rid = {x: j for j, x in enumerate(self.ctok)}
        self.rlen = np.array([len(t) for t in self.ctok.values()], dtype=np.int64)
        self.off = np.cumsum(self.rlen) - self.rlen
        self.flat = np.fromiter(
            itertools.chain.from_iterable(self.ctok.values()),
            dtype=np.int32,
            count=int(self.rlen.sum()),
        )
        self._pin_tls = threading.local()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_pin_tls", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._pin_tls = threading.local()

    def __call__(self, items, device):
        """Pack `items` (`[(query_string, [candidate_ror_ids])]`) into padded tensors on `device`."""
        _require_torch()
        n = max(len(c) for _, c in items)
        q_batch = (
            self.tok(
                [t for t, _ in items],
                add_special_tokens=False,
                truncation=True,
                max_length=self.slen,
            )["input_ids"]
            if items
            else []
        )
        seqs, segs = [], []
        for (_, cands), q_toks in zip(items, q_batch):
            s = [self.start] + q_toks + [self.sep]
            per = max(1, min(self.card, (self.max_len - len(s)) // max(1, len(cands)) - 1))
            g = [-1] * len(s)
            for i, x in enumerate(cands):
                t = self.ctok[x][:per]
                s += t + [self.sep]
                g += [i] * len(t) + [-1]
            seqs.append(s)
            segs.append(g)
        T = max(len(s) for s in seqs)
        ids = torch.full((len(items), T), self.pad, dtype=torch.long)
        mask = torch.zeros((len(items), T), dtype=torch.long)
        seg = torch.full((len(items), T), -1, dtype=torch.long)
        for i, (s, g) in enumerate(zip(seqs, segs)):
            ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, :len(s)] = 1
            seg[i, :len(g)] = torch.tensor(g, dtype=torch.long)
        return ids.to(device), mask.to(device), seg.to(device), n

    def plan(self, items):
        """Compute packed sequence layout for `items` matching `__call__` token lengths."""
        st = (
            self.tok(
                [t for t, _ in items],
                add_special_tokens=False,
                truncation=True,
                max_length=self.slen,
            )["input_ids"]
            if items
            else []
        )
        n = np.fromiter((len(cs) for _, cs in items), dtype=np.int64, count=len(items))
        rid_get = self.rid.__getitem__
        c = np.fromiter((rid_get(x) for _, cs in items for x in cs), dtype=np.int64, count=int(n.sum()))
        head = np.fromiter((len(s) + 2 for s in st), dtype=np.int64, count=len(st))
        per = np.repeat(np.maximum(1, np.minimum(self.card, (self.max_len - head) // np.maximum(n, 1) - 1)), n)
        r = self.rlen[c]
        k = np.minimum(r, per)
        item = np.repeat(np.arange(len(n)), n)
        length = head + np.bincount(item, weights=k + 1, minlength=len(n)).astype(np.int64)
        return SimpleNamespace(st=st, n=n, first=np.cumsum(n) - n, c=c, k=k, length=length)

    def _card_tokens(self, p, c, k):
        flat = getattr(p, "flat", self.flat)
        off = getattr(p, "off", self.off)
        return flat[ranges(off[c], k)]

    def pack(self, p, sel):
        """Pack selected items `sel` from `plan` into flat unpadded arrays for `forward_packed`."""
        sel = np.asarray(sel, dtype=np.int64)
        n = p.n[sel]
        ci = ranges(p.first[sel], n)
        c, k = p.c[ci], p.k[ci]
        B, C = len(sel), len(c)
        heads = [[self.start] + p.st[i] + [self.sep] for i in sel]
        hl = np.array([len(h) for h in heads], dtype=np.int64)
        is_head = np.zeros(B + C, dtype=bool)
        is_head[np.arange(B) + np.cumsum(n) - n] = True
        size = np.empty(B + C, dtype=np.int64)
        size[is_head], size[~is_head] = hl, k + 1
        at = np.cumsum(size) - size
        ids = np.empty(int(size.sum()), dtype=np.int32)
        ids[ranges(at[is_head], hl)] = np.fromiter(
            itertools.chain.from_iterable(heads),
            dtype=np.int32,
            count=int(hl.sum()),
        )
        rec = ranges(at[~is_head], k)
        ids[rec] = self._card_tokens(p, c, k)
        ids[at[~is_head] + k] = self.sep
        cand = np.full(len(ids), C, dtype=np.int32)
        cand[rec] = np.repeat(np.arange(C, dtype=np.int32), k)
        length = p.length[sel]
        cu = np.zeros(B + 1, dtype=np.int32)
        np.cumsum(length, out=cu[1:])
        return ids, cand, np.maximum(k, 1).astype(np.float32), cu, int(length.max())

    def _to_device(self, arrays, device, slot=0):
        _require_torch()
        tensor_cls = getattr(torch, "Tensor", ())
        if device.type != "cuda":
            return tuple(
                (x if (tensor_cls and isinstance(x, tensor_cls)) else torch.from_numpy(np.asarray(x))).to(device)
                for x in arrays
            )
        # Per-thread, per-(device, stream) double-buffered pinned host buffers avoid allocator churn
        # and concurrent clobbering; sync the slot's H2D event before overwriting staging data.
        tls = getattr(self, "_pin_tls", None)
        if tls is None:
            tls = threading.local()
            self._pin_tls = tls
        stream = torch.cuda.current_stream(device)
        dev_idx = getattr(device, "index", None)
        if dev_idx is None:
            dev_idx = torch.cuda.current_device() if hasattr(torch.cuda, "current_device") else 0
        stream_key = (dev_idx, getattr(stream, "cuda_stream", stream))
        rings = getattr(tls, "rings", None)
        if rings is None:
            rings = {}
            tls.rings = rings
        slots = rings.get(stream_key)
        if slots is None:
            with torch.cuda.device(device):
                slots = [({}, torch.cuda.Event(), False), ({}, torch.cuda.Event(), False)]
            rings[stream_key] = slots
        idx = slot & 1
        bufs, ev, armed = slots[idx]
        if armed:
            ev.synchronize()
            slots[idx] = (bufs, ev, False)
        out = []
        enqueued = False
        try:
            for key, arr in enumerate(arrays):
                src = arr if (tensor_cls and isinstance(arr, tensor_cls)) else torch.from_numpy(np.asarray(arr))
                n = src.numel()
                buf = bufs.get(key)
                if buf is None or buf.dtype != src.dtype or buf.numel() < n:
                    cap = max(n, buf.numel() * 2 if (buf is not None and buf.dtype == src.dtype) else 0)
                    buf = torch.empty(cap, dtype=src.dtype, pin_memory=True)
                    bufs[key] = buf
                view = buf[:n]
                view.copy_(src.reshape(-1))
                gpu_t = view.reshape(src.shape).to(device, non_blocking=True)
                enqueued = True
                out.append(gpu_t)
        finally:
            if enqueued:
                ev.record(stream)
                slots[idx] = (bufs, ev, True)
        return tuple(out)


def _scores_from_flat(z_flat: np.ndarray, counts: np.ndarray) -> list[list[float]]:
    if len(counts) == 0:
        return []
    z_r = np.round(z_flat, 4).tolist()
    out: list[list[float]] = []
    at = 0
    for n_i in counts.tolist():
        out.append(z_r[at:at + n_i])
        at += n_i
    return out


@_no_grad
def _padded_flat_scores(model, packer, items, device, batch_size=32):
    _require_torch()
    model.eval()
    counts = np.fromiter((len(cs) for _, cs in items), dtype=np.int64, count=len(items))
    total = int(counts.sum())
    z_flat = np.empty(total, dtype=np.float64)
    if total == 0:
        return z_flat, counts
    item_start = np.zeros(len(items), dtype=np.int64)
    if len(items) > 1:
        np.cumsum(counts[:-1], out=item_start[1:])
    order = sorted(
        (i for i in range(len(items)) if counts[i] > 0),
        key=lambda i: len(items[i][1]) * 40 + len(items[i][0]),
    )
    amp_dtype = cuda_amp_dtype(device)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        ids, mask, seg, n = packer([items[i] for i in idx], device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            z = model(ids, mask, seg, n).float().cpu().numpy().astype(np.float64)
        for j, i in enumerate(idx):
            c_len = int(counts[i])
            st_i = int(item_start[i])
            z_flat[st_i:st_i + c_len] = z[j, :c_len]
    return z_flat, counts


@_no_grad
def scores(model, packer, items, device, batch_size=32):
    """Compute raw logits for each candidate of each item in padded batches, preserving item order."""
    z_flat, counts = _padded_flat_scores(model, packer, items, device, batch_size)
    return _scores_from_flat(z_flat, counts)


def token_batches(lengths, order, batch_tokens):
    """Split `order` into runs whose token lengths sum to at most `batch_tokens`."""
    out, cur, size = [], [], 0
    for i in order:
        if cur and size + lengths[i] > batch_tokens:
            out.append(cur)
            cur, size = [], 0
        cur.append(i)
        size += lengths[i]
    return out + [cur] if cur else out


@_no_grad
def _packed_flat_scores(model, packer, items, device, batch_tokens=65536):
    _require_torch()
    model.eval()
    p = packer.plan(items)
    total = int(p.n.sum())
    z_flat = np.empty(total, dtype=np.float64)
    if total == 0:
        return z_flat, p.n
    order = [i for i in np.argsort(-p.length, kind="stable").tolist() if p.n[i]]
    batches = token_batches(p.length.tolist(), order, batch_tokens)
    enc = getattr(model, "enc", None)
    enc_param = next(enc.parameters(), None) if enc is not None and hasattr(enc, "parameters") else None
    use_amp = device.type == "cuda" and enc_param is not None and enc_param.dtype == torch.float32
    amp_dtype = cuda_amp_dtype(device) if use_amp else torch.float32
    z_chunks = []
    for step, sel in enumerate(batches):
        ids, cand, cnt, cu, m = packer.pack(p, sel)
        ids, cand, cnt, cu = packer._to_device((ids, cand, cnt, cu), device, step)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                z_chunks.append(model.forward_packed(ids, cand, cnt, cu, m))
        else:
            z_chunks.append(model.forward_packed(ids, cand, cnt, cu, m))
    z_batched = torch.cat(z_chunks).float().cpu().numpy().astype(np.float64)
    batch_order = np.fromiter(itertools.chain.from_iterable(batches), dtype=np.int64)
    batch_n = p.n[batch_order]
    item_start = np.zeros(len(items), dtype=np.int64)
    if len(items) > 1:
        np.cumsum(p.n[:-1], out=item_start[1:])
    z_flat[ranges(item_start[batch_order], batch_n)] = z_batched
    return z_flat, p.n


@_no_grad
def packed_scores(model, packer, items, device, batch_tokens=65536):
    """Compute raw logits using unpadded FA2 packed batches of up to `batch_tokens` tokens."""
    z_flat, counts = _packed_flat_scores(model, packer, items, device, batch_tokens)
    return _scores_from_flat(z_flat, counts)


def is_bare_mode1_query(query_text: str) -> bool:
    """Return True when `query_text` is a bare Mode 1 (`funder_string`) query with no contextual sections."""
    s = " ".join(str(query_text or "").split())
    return not any(
        tok in s
        for tok in (
            " ; scheme:",
            " ; award:",
            " ; title:",
            " ; id:",
            "[TARGET] scheme:",
            "[TARGET] award:",
            "[TARGET] title:",
            "[TARGET] id:",
            "[SIBLINGS]",
            "[WORK]",
            "[STATEMENT]",
        )
    )


def resolve_query_calibration(cfg: dict, query_text: str, mode: str | None = None) -> tuple[float, float]:
    """Resolve mode-conditioned `(a, b)` Platt parameters from `cfg`, falling back to global `calibration`."""
    cal_by_mode = cfg.get("calibration_by_mode")
    if isinstance(cal_by_mode, dict):
        is_m1 = (mode == "funder_string") if mode is not None else is_bare_mode1_query(query_text)
        sub = cal_by_mode.get("mode1" if is_m1 else "contextual")
        if isinstance(sub, dict) and "a" in sub and "b" in sub:
            return float(sub["a"]), float(sub["b"])
    cal = cfg["calibration"]
    return float(cal["a"]), float(cal["b"])


def calibrate(z, a, b):
    """Convert raw logit `z` to calibrated probability `1 / (1 + exp(-(a * z + b)))`."""
    x = a * z + b
    if x >= 0:
        return round(1.0 / (1.0 + math.exp(-x)), 6)
    ex = math.exp(x)
    return round(ex / (1.0 + ex), 6)


calibrate_prob = calibrate


def model_folder(name_or_path, include_cards=True):
    """Return local folder path or download model files (plus optional ROR cards) from the Hub."""
    if os.path.isdir(name_or_path):
        return name_or_path
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.safetensors", "*.model", "*.txt"]
    if include_cards:
        patterns.append("ror_v2_16/*.jsonl.gz")
    return snapshot_download(name_or_path, allow_patterns=patterns)


class SetMatcher:
    """High-level inference wrapper for the funder-to-ROR packed set cross-encoder."""

    def __init__(self, path, record_texts=None, device=None, compile=True, compile_model=None):
        _require_torch()
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoTokenizer

        if compile_model is not None:
            compile = compile_model
        if record_texts is None:
            record_texts = load_ror_cards(path)

        with open(os.path.join(path, "set_model_config.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cuda = self.device.type == "cuda"
        conf = AutoConfig.from_pretrained(path)
        self.packed = cuda and getattr(conf, "model_type", None) == "modernbert" and flash_attn_available(self.device)
        self.model = SetModel(
            load_encoder(
                path,
                dtype=cuda_amp_dtype(self.device),
                attn_implementation="flash_attention_2" if self.packed else None,
                compile=self.packed and compile,
            )
        )
        head = load_file(os.path.join(path, "head.safetensors"))
        self.model.head.load_state_dict({k: v.float() for k, v in head.items()})
        self.model.to(self.device).eval()
        c = self.cfg
        q_max = c.get("query_max_tokens") or c.get("string_max_tokens") or 384
        self.packer = Packer(
            AutoTokenizer.from_pretrained(path),
            record_texts,
            query_max_tokens=q_max,
            card_max_tokens=c.get("card_max_tokens") if c.get("card_max_tokens") is not None else 96,
            max_tokens=c.get("max_tokens") if c.get("max_tokens") is not None else 4992,
        )

    @classmethod
    def from_pretrained(
        cls,
        name_or_path=DEFAULT_REPO_ID,
        record_texts=None,
        device=None,
        compile=True,
        compile_model=None,
        **kw,
    ):
        """Load from a local directory or Hugging Face Hub repository."""
        if compile_model is not None:
            compile = compile_model
        path = model_folder(name_or_path, include_cards=(record_texts is None))
        return cls(path, record_texts, device, compile=compile, **kw)

    def _raw_flat_scores(self, items, batch_size=32, batch_tokens=65536) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(z_flat, counts, offsets)` of raw fp64 logits in original item order."""
        if self.packed:
            z_flat, counts = _packed_flat_scores(self.model, self.packer, items, self.device, batch_tokens)
        else:
            z_flat, counts = _padded_flat_scores(self.model, self.packer, items, self.device, batch_size)
        offsets = np.zeros(len(items) + 1, dtype=np.int64)
        if len(items):
            np.cumsum(counts, out=offsets[1:])
        return z_flat, counts, offsets

    def _calibrated_flat_probs(
        self, items, batch_size=32, batch_tokens=65536
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z_flat, counts, offsets = self._raw_flat_scores(items, batch_size, batch_tokens)
        if len(z_flat) == 0:
            return np.empty(0, dtype=np.float64), counts, offsets

        z_r = np.round(z_flat, 4)
        cal_by_mode = self.cfg.get("calibration_by_mode")
        if (
            isinstance(cal_by_mode, dict)
            and isinstance(cal_by_mode.get("mode1"), dict)
            and isinstance(cal_by_mode.get("contextual"), dict)
            and "a" in cal_by_mode["mode1"]
            and "b" in cal_by_mode["mode1"]
            and "a" in cal_by_mode["contextual"]
            and "b" in cal_by_mode["contextual"]
        ):
            m1_a, m1_b = float(cal_by_mode["mode1"]["a"]), float(cal_by_mode["mode1"]["b"])
            ctx_a, ctx_b = float(cal_by_mode["contextual"]["a"]), float(cal_by_mode["contextual"]["b"])
            is_m1 = np.fromiter(
                (is_bare_mode1_query(q_text) for q_text, _ in items),
                dtype=bool,
                count=len(items),
            )
            a_vec = np.repeat(np.where(is_m1, m1_a, ctx_a), counts)
            b_vec = np.repeat(np.where(is_m1, m1_b, ctx_b), counts)
        elif not isinstance(cal_by_mode, dict):
            cal = self.cfg["calibration"]
            a_vec = float(cal["a"])
            b_vec = float(cal["b"])
        else:
            a_arr = np.empty(len(items), dtype=np.float64)
            b_arr = np.empty(len(items), dtype=np.float64)
            for idx, (q_text, _) in enumerate(items):
                a_i, b_i = resolve_query_calibration(self.cfg, q_text)
                a_arr[idx] = a_i
                b_arr[idx] = b_i
            a_vec = np.repeat(a_arr, counts)
            b_vec = np.repeat(b_arr, counts)

        logits = np.clip(a_vec * z_r + b_vec, -80.0, 80.0)
        p_flat = np.round(1.0 / (1.0 + np.exp(-logits)), 6)
        return p_flat, counts, offsets

    def scores(self, items, batch_size=32, batch_tokens=65536):
        """Return raw logits for each candidate of each item."""
        z_flat, counts, _ = self._raw_flat_scores(items, batch_size, batch_tokens)
        return _scores_from_flat(z_flat, counts)

    def probabilities(self, items, batch_size=32, batch_tokens=65536):
        """Return `[(ror_id, prob), ...]` for every candidate of each item."""
        p_flat, _, offsets = self._calibrated_flat_probs(items, batch_size, batch_tokens)
        p_list = p_flat.tolist()
        off_list = offsets.tolist()
        return [
            list(zip(cands, p_list[off_list[i]:off_list[i + 1]]))
            for i, (_, cands) in enumerate(items)
        ]

    def predict(self, items, batch_size=32, batch_tokens=65536):
        """Return `[(ror_id, prob), ...]` with `prob >= threshold` for each item."""
        t = float(self.cfg.get("threshold", 0.5))
        p_flat, _, offsets = self._calibrated_flat_probs(items, batch_size, batch_tokens)
        out = [[] for _ in items]
        if len(p_flat) == 0:
            return out
        keep_idx = np.flatnonzero(p_flat >= t)
        if len(keep_idx) == 0:
            return out
        off_list = offsets.tolist()
        item_idx = np.searchsorted(offsets[1:], keep_idx, side="right")
        for flat_pos, i, prob in zip(keep_idx.tolist(), item_idx.tolist(), p_flat[keep_idx].tolist()):
            out[i].append((items[i][1][flat_pos - off_list[i]], prob))
        return out
