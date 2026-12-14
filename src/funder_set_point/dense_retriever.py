"""Dense Stage 1 retriever with atomic vector caching, config-aware cache keys, and Hub fallback."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import tempfile
import zipfile

from funder_set_point.data_loader import format_compact_ror_card

_DEFAULT_CARD_RELATION_CAP = 5
_DEFAULT_CARD_MAX_OTHER_NAMES = 8


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _weights_sha256(model) -> str:
    h = hashlib.sha256()
    for p in list(model.parameters())[-4:]:
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def _load_retriever_config(model_name_or_path: str, model_spec: str = "", *, allow_hub: bool = False) -> dict:
    for base in (model_spec, model_name_or_path):
        if base and os.path.isdir(base):
            cfg_path = os.path.join(base, "retriever_config.json")
            if os.path.isfile(cfg_path):
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    with open(cfg_path, encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, dict):
                        return data
    if allow_hub and model_name_or_path and not os.path.exists(model_name_or_path):
        with contextlib.suppress(Exception):
            from huggingface_hub import hf_hub_download

            cfg_path = hf_hub_download(model_name_or_path, "retriever_config.json")
            with open(cfg_path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
    return {}


def _atomic_torch_save(payload: dict, path: str) -> None:
    import torch

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=parent,
            prefix=f".{os.path.basename(path)}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp = f.name
            torch.save(payload, f)
            f.flush()
            with contextlib.suppress(OSError):
                os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp is not None:
            with contextlib.suppress(OSError):
                if os.path.exists(tmp):
                    os.unlink(tmp)
        raise


def _safe_torch_load(path: str) -> dict | None:
    import torch

    try:
        saved = torch.load(path, map_location="cpu")
    except (EOFError, OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        print(
            f"warning: ignoring corrupt vector cache {path}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None
    if not isinstance(saved, dict) or "vectors" not in saved:
        print(
            f"warning: ignoring malformed vector cache {path}",
            file=sys.stderr,
            flush=True,
        )
        return None
    return saved


class _DenseRetriever:
    """SentenceTransformer dense retriever with `ror_vectors.pt` caching and Hub vector support."""

    def __init__(
        self,
        model_name_or_path: str,
        records: list[dict],
        records_dir: str,
        card_texts: dict[str, str] | None = None,
        device: str | None = None,
        batch_size: int = 512,
        record_length: int = 128,
        query_length: int = 384,
        vectors_path: str | None = None,
    ):
        import torch
        from sentence_transformers import SentenceTransformer

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model_spec = model_name_or_path
        local_vec_fallback = None
        if os.path.isdir(model_name_or_path):
            sub_model = os.path.join(model_name_or_path, "model")
            if not os.path.isfile(os.path.join(model_name_or_path, "config.json")) and os.path.isfile(
                os.path.join(sub_model, "config.json")
            ):
                model_spec = sub_model
            cand_vec = os.path.join(model_name_or_path, "ror_vectors.pt")
            if os.path.isfile(cand_vec):
                local_vec_fallback = cand_vec

        self.model = SentenceTransformer(model_spec, device=str(self.device), model_kwargs={"dtype": "auto"})
        if self.device.type != "cuda":
            self.model.float()
        self.model.eval()
        self.batch_size = batch_size
        self.query_length = query_length
        self.record_length = record_length

        self.ids = [r["ror_id"] for r in records]
        rec_file = os.path.join(records_dir, "records.jsonl.gz")
        ret_cfg = _load_retriever_config(model_name_or_path, model_spec, allow_hub=True)
        max_other = ret_cfg.get("card_max_other_names", ret_cfg.get("max_other_names"))
        rel_cap = ret_cfg.get("card_relation_cap", ret_cfg.get("relation_cap"))
        eff_rel = int(rel_cap) if rel_cap is not None else _DEFAULT_CARD_RELATION_CAP
        eff_other = int(max_other) if max_other is not None else _DEFAULT_CARD_MAX_OTHER_NAMES

        key: dict[str, object] = {
            "model": model_name_or_path,
            "weights": _weights_sha256(self.model),
            "records": _sha256_file(rec_file) if os.path.isfile(rec_file) else "",
            "record_length": record_length,
        }
        if (eff_rel, eff_other) != (_DEFAULT_CARD_RELATION_CAP, _DEFAULT_CARD_MAX_OTHER_NAMES):
            key["card_relation_cap"] = eff_rel
            key["card_max_other_names"] = eff_other

        vectors = None
        if vectors_path and os.path.isfile(vectors_path):
            saved = _safe_torch_load(vectors_path)
            if saved is not None and (
                saved.get("key") == key
                or ("key" not in saved and list(saved.get("ror_ids") or ()) == self.ids)
            ):
                vectors = saved["vectors"]
        elif vectors_path is None and local_vec_fallback is not None:
            saved = _safe_torch_load(local_vec_fallback)
            if saved is not None and (
                ("key" in saved and saved.get("key") == key)
                or ("key" not in saved and list(saved.get("ror_ids") or ()) == self.ids)
            ):
                vectors = saved["vectors"]

        if vectors is None and not os.path.exists(model_name_or_path):
            try:
                from huggingface_hub import hf_hub_download

                hub_vec_path = hf_hub_download(model_name_or_path, "ror_v2_16/ror_vectors.pt")
                saved = _safe_torch_load(hub_vec_path)
                if saved is not None and list(saved.get("ror_ids") or ()) == self.ids:
                    vectors = saved["vectors"]
                    if vectors_path:
                        _atomic_torch_save({"key": key, "ror_ids": self.ids, "vectors": vectors.cpu()}, vectors_path)
            except Exception:
                vectors = None

        if vectors is None:
            if (eff_rel, eff_other) != (_DEFAULT_CARD_RELATION_CAP, _DEFAULT_CARD_MAX_OTHER_NAMES) or card_texts is None:
                passage_texts = [
                    format_compact_ror_card(r, relation_cap=eff_rel, max_other_names=eff_other)
                    for r in records
                ]
            else:
                passage_texts = [card_texts[rid] for rid in self.ids]
            vectors = self._encode(passage_texts, "passage", record_length)
            if vectors_path:
                _atomic_torch_save({"key": key, "ror_ids": self.ids, "vectors": vectors.cpu()}, vectors_path)

        target_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.vectors = vectors.to(device=self.device, dtype=target_dtype)

    def _encode(self, texts: list[str], role: str, max_length: int):
        import torch

        if not texts:
            return torch.empty((0, self.vectors.shape[1] if hasattr(self, "vectors") else 768), device=self.device)
        self.model.max_seq_length = max_length
        prompts = getattr(self.model, "prompts", None) or {}
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
        with ctx:
            if role in prompts:
                v = self.model.encode(
                    texts,
                    prompt_name=role,
                    batch_size=self.batch_size,
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            else:
                prefix = f"{role}: "
                v = self.model.encode(
                    [prefix + t for t in texts],
                    batch_size=self.batch_size,
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
        return v.half() if v.device.type == "cuda" else v.float()

    def search(self, texts: list[str], k: int, chunk: int = 1024) -> list[list[str]]:
        import torch

        if not texts:
            return []
        q = self._encode(texts, "query", self.query_length)
        if q.dtype != self.vectors.dtype:
            q = q.to(self.vectors.dtype)
        top_k = min(k, len(self.ids))
        out: list[list[str]] = []
        with torch.no_grad():
            for s in range(0, len(texts), chunk):
                sim = q[s:s + chunk] @ self.vectors.T
                _, idx = sim.float().topk(top_k, dim=1)
                for row_idx in idx.cpu().tolist():
                    out.append([self.ids[j] for j in row_idx])
        return out
