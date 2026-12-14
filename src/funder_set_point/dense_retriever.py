"""Dense Stage 1 retriever with atomic vector caching, config-aware cache keys, and Hub fallback."""
from __future__ import annotations

import _codecs
import collections
import contextlib
import hashlib
import io
import json
import os
import pickle
import sys
import tempfile
import zipfile

from funder_set_point.data_loader import format_compact_ror_card

_DEFAULT_CARD_RELATION_CAP = 5
_DEFAULT_CARD_MAX_OTHER_NAMES = 8
_FINGERPRINT_CHUNK_BYTES = 65536
_STORAGE_ELEM_BYTES: dict[str, int] = {
    "HalfStorage": 2,
    "BFloat16Storage": 2,
    "FloatStorage": 4,
    "DoubleStorage": 8,
    "ByteStorage": 1,
    "CharStorage": 1,
    "ShortStorage": 2,
    "IntStorage": 4,
    "LongStorage": 8,
    "BoolStorage": 1,
    "UntypedStorage": 1,
}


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


def _resolve_model_spec(model_name_or_path: str) -> str:
    if model_name_or_path and os.path.isdir(model_name_or_path):
        sub_model = os.path.join(model_name_or_path, "model")
        if not os.path.isfile(os.path.join(model_name_or_path, "config.json")) and os.path.isfile(
            os.path.join(sub_model, "config.json")
        ):
            return sub_model
    return model_name_or_path


def _hf_cache_dir() -> str | None:
    cache_dir = os.environ.get("HF_HUB_CACHE")
    if cache_dir:
        return cache_dir
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return os.path.join(hf_home, "hub")
    return None


def _hub_cached_snapshot(repo_id: str) -> tuple[str | None, str | None]:
    if not repo_id or os.path.exists(repo_id):
        return None, None
    with contextlib.suppress(Exception):
        from huggingface_hub import try_to_load_from_cache

        cached_cfg = try_to_load_from_cache(repo_id, "config.json", cache_dir=_hf_cache_dir())
        if isinstance(cached_cfg, str) and os.path.isfile(cached_cfg):
            snap_dir = os.path.dirname(cached_cfg)
            return snap_dir, os.path.basename(snap_dir)
    return None, None


def _local_weight_files(model_spec: str) -> list[str]:
    if not model_spec or not os.path.isdir(model_spec):
        return []
    found: list[str] = []
    with contextlib.suppress(OSError):
        for name in sorted(os.listdir(model_spec)):
            if (
                name
                in (
                    "model.safetensors",
                    "model.safetensors.index.json",
                    "pytorch_model.bin",
                    "pytorch_model.bin.index.json",
                )
                or (name.startswith("model-") and name.endswith(".safetensors"))
                or (name.startswith("pytorch_model-") and name.endswith(".bin"))
            ):
                full = os.path.join(model_spec, name)
                if os.path.isfile(full):
                    found.append(full)
    return found


def _file_sample_fingerprint(path: str, chunk_bytes: int = _FINGERPRINT_CHUNK_BYTES) -> dict[str, object]:
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(chunk_bytes)
        if size > chunk_bytes:
            f.seek(max(0, size - chunk_bytes))
            tail = f.read(chunk_bytes)
        else:
            tail = head
        entry: dict[str, object] = {
            "name": os.path.basename(path),
            "size": size,
            "head_sha256": hashlib.sha256(head).hexdigest(),
            "tail_sha256": hashlib.sha256(tail).hexdigest(),
        }
        if size > 2 * chunk_bytes:
            f.seek((size - chunk_bytes) // 2)
            entry["mid_sha256"] = hashlib.sha256(f.read(chunk_bytes)).hexdigest()
    return entry


def _model_file_fingerprint(model_name_or_path: str) -> dict[str, object]:
    """Deterministic CPU-only model fingerprint without loading weights into PyTorch."""
    if model_name_or_path and os.path.isdir(model_name_or_path):
        model_spec = _resolve_model_spec(model_name_or_path)
        cfg_path = os.path.join(model_spec, "config.json")
        cfg_sha = _sha256_file(cfg_path) if os.path.isfile(cfg_path) else ""
        ret_cfg_sha = ""
        for base in (model_spec, model_name_or_path):
            cand = os.path.join(base, "retriever_config.json")
            if os.path.isfile(cand):
                ret_cfg_sha = _sha256_file(cand)
                break
        weights = [_file_sample_fingerprint(p) for p in _local_weight_files(model_spec)]
        return {
            "kind": "local",
            "config_sha256": cfg_sha,
            "retriever_config_sha256": ret_cfg_sha,
            "weights": weights,
        }
    _, commit = _hub_cached_snapshot(model_name_or_path)
    fp: dict[str, object] = {"hub_repo": model_name_or_path}
    if commit:
        fp["commit"] = commit
    return fp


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
    if model_name_or_path and not os.path.exists(model_name_or_path):
        snap_dir, _ = _hub_cached_snapshot(model_name_or_path)
        if snap_dir:
            cfg_path = os.path.join(snap_dir, "retriever_config.json")
            if os.path.isfile(cfg_path):
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    with open(cfg_path, encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, dict):
                        return data
        if allow_hub:
            with contextlib.suppress(Exception):
                from huggingface_hub import hf_hub_download

                cfg_path = hf_hub_download(model_name_or_path, "retriever_config.json")
                with open(cfg_path, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return data
    return {}


def _load_retriever_config_offline(model_name_or_path: str, model_spec: str) -> tuple[bool, dict]:
    """Load retriever_config.json without network; return (False, {}) for uncached Hub repos."""
    if os.path.isdir(model_name_or_path):
        return True, _load_retriever_config(model_name_or_path, model_spec, allow_hub=False)
    if os.path.exists(model_name_or_path):
        return False, {}
    snap_dir, _ = _hub_cached_snapshot(model_name_or_path)
    if not snap_dir:
        return False, {}
    with contextlib.suppress(Exception):
        from huggingface_hub import _CACHED_NO_EXIST, try_to_load_from_cache

        cached = try_to_load_from_cache(model_name_or_path, "retriever_config.json", cache_dir=_hf_cache_dir())
        if cached is _CACHED_NO_EXIST:
            return True, {}
        if isinstance(cached, str) and os.path.isfile(cached):
            with open(cached, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return True, data
    return False, {}


def _expected_card_caps(ret_cfg: dict) -> tuple[int, int]:
    max_other = ret_cfg.get("card_max_other_names", ret_cfg.get("max_other_names"))
    rel_cap = ret_cfg.get("card_relation_cap", ret_cfg.get("relation_cap"))
    eff_rel = int(rel_cap) if rel_cap is not None else _DEFAULT_CARD_RELATION_CAP
    eff_other = int(max_other) if max_other is not None else _DEFAULT_CARD_MAX_OTHER_NAMES
    return eff_rel, eff_other


def _key_matches_expected(
    saved_key: object,
    model_name_or_path: str,
    rec_sha: str,
    record_length: int,
    eff_rel: int,
    eff_other: int,
) -> bool:
    if not isinstance(saved_key, dict):
        return False
    expected_keys = {"model", "weights", "records", "record_length"}
    if (eff_rel, eff_other) != (_DEFAULT_CARD_RELATION_CAP, _DEFAULT_CARD_MAX_OTHER_NAMES):
        expected_keys.update({"card_relation_cap", "card_max_other_names"})
    if set(saved_key.keys()) != expected_keys:
        return False
    if saved_key.get("model") != model_name_or_path:
        return False
    if not rec_sha or saved_key.get("records") != rec_sha:
        return False
    saved_len = saved_key.get("record_length")
    if type(saved_len) is not int or saved_len != record_length:
        return False
    weights_sha = saved_key.get("weights")
    if not isinstance(weights_sha, str) or not weights_sha:
        return False
    if (eff_rel, eff_other) != (_DEFAULT_CARD_RELATION_CAP, _DEFAULT_CARD_MAX_OTHER_NAMES):
        saved_rel = saved_key.get("card_relation_cap")
        saved_other = saved_key.get("card_max_other_names")
        if type(saved_rel) is not int or saved_rel != eff_rel:
            return False
        if type(saved_other) is not int or saved_other != eff_other:
            return False
    return True


def _meta_path_for(vectors_path: str) -> str:
    return f"{vectors_path}.meta.json"


def _atomic_json_save(payload: dict, path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=f".{os.path.basename(path)}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp = f.name
            json.dump(payload, f, sort_keys=True)
            f.write("\n")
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


def _write_vectors_meta(
    vectors_path: str,
    key: dict[str, object],
    num_records: int,
    dim: int,
    model_name_or_path: str,
    *,
    vectors_size: int | None = None,
    model_fp: dict[str, object] | None = None,
) -> None:
    meta = {
        "key": key,
        "num_records": int(num_records),
        "dim": int(dim),
        "vectors_size": int(vectors_size if vectors_size is not None else os.path.getsize(vectors_path)),
        "model_fingerprint": model_fp if model_fp is not None else _model_file_fingerprint(model_name_or_path),
    }
    _atomic_json_save(meta, _meta_path_for(vectors_path))


def _ensure_vectors_meta(
    vectors_path: str,
    key: dict[str, object],
    num_records: int,
    dim: int,
    model_name_or_path: str,
) -> None:
    meta_path = _meta_path_for(vectors_path)
    with contextlib.suppress(OSError):
        vec_size = os.path.getsize(vectors_path)
        model_fp = _model_file_fingerprint(model_name_or_path)
        if os.path.isfile(meta_path):
            with contextlib.suppress(OSError, json.JSONDecodeError):
                with open(meta_path, encoding="utf-8") as f:
                    existing = json.load(f)
                if (
                    isinstance(existing, dict)
                    and existing.get("key") == key
                    and existing.get("num_records") == int(num_records)
                    and existing.get("dim") == int(dim)
                    and existing.get("vectors_size") == vec_size
                    and existing.get("model_fingerprint") == model_fp
                ):
                    return
        _write_vectors_meta(
            vectors_path,
            key,
            num_records,
            dim,
            model_name_or_path,
            vectors_size=vec_size,
            model_fp=model_fp,
        )


class _StorageTypeStub:
    __slots__ = ("name", "elem_bytes")

    def __init__(self, name: str, elem_bytes: int):
        self.name = name
        self.elem_bytes = elem_bytes


class _StorageStub:
    __slots__ = ("storage_type", "key", "location", "numel", "elem_bytes")

    def __init__(self, saved_id: object):
        if (
            not isinstance(saved_id, tuple)
            or len(saved_id) < 5
            or saved_id[0] != "storage"
            or not isinstance(saved_id[1], _StorageTypeStub)
        ):
            raise pickle.UnpicklingError(f"unsupported torch storage id: {saved_id!r}")
        self.storage_type = saved_id[1]
        self.key = str(saved_id[2])
        self.location = saved_id[3]
        self.numel = int(saved_id[4])
        self.elem_bytes = self.storage_type.elem_bytes


class _TensorStub:
    __slots__ = ("shape", "storage", "storage_offset")

    def __init__(self, shape: tuple[int, ...], storage: _StorageStub, storage_offset: int = 0):
        self.shape = shape
        self.storage = storage
        self.storage_offset = storage_offset


def _rebuild_tensor_stub(storage, storage_offset, size, stride, *_args, **_kwargs) -> _TensorStub:
    if not isinstance(storage, _StorageStub):
        raise pickle.UnpicklingError("expected _StorageStub in tensor rebuild")
    return _TensorStub(tuple(int(s) for s in size), storage, int(storage_offset))


class _TorchHeaderUnpickler(pickle.Unpickler):
    """Unpickles PyTorch archive data.pkl headers without loading torch or reading tensor storage bytes."""

    def find_class(self, module: str, name: str):
        if module == "torch._utils" and name in ("_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3"):
            return _rebuild_tensor_stub
        if module == "torch" and name in _STORAGE_ELEM_BYTES:
            return _StorageTypeStub(name, _STORAGE_ELEM_BYTES[name])
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "_codecs" and name == "encode":
            return _codecs.encode
        raise pickle.UnpicklingError(f"disallowed global {module}.{name}")

    def persistent_load(self, saved_id):
        return _StorageStub(saved_id)


def _local_model_newer_than(model_name_or_path: str, model_spec: str, ref_mtime_ns: int) -> bool:
    paths = list(_local_weight_files(model_spec))
    for p in (
        os.path.join(model_spec, "config.json"),
        os.path.join(model_spec, "retriever_config.json"),
        os.path.join(model_name_or_path, "retriever_config.json"),
    ):
        if os.path.isfile(p):
            paths.append(p)
    for p in paths:
        try:
            if os.stat(p).st_mtime_ns > ref_mtime_ns:
                return True
        except OSError:
            return True
    return False


def verify_vectors_fast(
    vectors_path: str | None,
    model_name_or_path: str,
    records_dir: str,
    record_length: int = 128,
) -> tuple[int, int] | None:
    """Verify cached ror_vectors.pt on CPU without loading SentenceTransformer or tensor payload.

    Returns (num_records, dim) on a verified hit, or None to trigger full _DenseRetriever validation.
    """
    if not vectors_path or not model_name_or_path or not records_dir:
        return None
    try:
        vec_stat = os.stat(vectors_path)
    except OSError:
        return None
    if not os.path.isfile(vectors_path) or vec_stat.st_size <= 0:
        return None
    if not zipfile.is_zipfile(vectors_path):
        return None

    rec_file = os.path.join(records_dir, "records.jsonl.gz")
    if not os.path.isfile(rec_file):
        return None

    is_local = os.path.isdir(model_name_or_path)
    model_spec = _resolve_model_spec(model_name_or_path) if is_local else model_name_or_path
    ok_cfg, ret_cfg = _load_retriever_config_offline(model_name_or_path, model_spec)
    if not ok_cfg:
        return None
    eff_rel, eff_other = _expected_card_caps(ret_cfg)

    try:
        rec_sha = _sha256_file(rec_file)
    except OSError:
        return None
    if not rec_sha:
        return None

    try:
        cur_fp = _model_file_fingerprint(model_name_or_path)
        with zipfile.ZipFile(vectors_path, "r") as zf:
            data_entries = [
                info
                for info in zf.infolist()
                if "/data/" in f"/{info.filename}" and not info.is_dir() and info.file_size > 0
            ]
            if not data_entries:
                return None
            for info in data_entries:
                if info.header_offset + info.compress_size > vec_stat.st_size:
                    return None
            total_data_bytes = sum(info.file_size for info in data_entries)

            meta_path = _meta_path_for(vectors_path)
            if os.path.isfile(meta_path):
                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
                if not isinstance(meta, dict):
                    return None
                if type(meta.get("vectors_size")) is not int or meta["vectors_size"] != vec_stat.st_size:
                    return None
                if not _key_matches_expected(
                    meta.get("key"), model_name_or_path, rec_sha, record_length, eff_rel, eff_other
                ):
                    return None
                if meta.get("model_fingerprint") != cur_fp:
                    return None
                num_records = meta.get("num_records")
                dim = meta.get("dim")
                if type(num_records) is not int or type(dim) is not int or num_records <= 0 or dim <= 0:
                    return None
                if total_data_bytes < num_records * dim * 2:
                    return None
                return num_records, dim

            # Without a sidecar, refuse local dirs whose weights/configs are newer than vectors_path
            # so in-place weight overwrites fall back to _weights_sha256.
            if is_local and _local_model_newer_than(model_name_or_path, model_spec, vec_stat.st_mtime_ns):
                return None

            pkl_infos = [
                info for info in zf.infolist() if info.filename == "data.pkl" or info.filename.endswith("/data.pkl")
            ]
            if len(pkl_infos) != 1:
                return None
            pkl_info = pkl_infos[0]
            prefix = pkl_info.filename[: -len("data.pkl")]
            saved = _TorchHeaderUnpickler(io.BytesIO(zf.read(pkl_info))).load()
            if not isinstance(saved, dict):
                return None
            saved_key = saved.get("key")
            if not _key_matches_expected(
                saved_key, model_name_or_path, rec_sha, record_length, eff_rel, eff_other
            ):
                return None
            vec_stub = saved.get("vectors")
            if not isinstance(vec_stub, _TensorStub) or len(vec_stub.shape) != 2:
                return None
            num_records, dim = vec_stub.shape
            if num_records <= 0 or dim <= 0:
                return None
            ror_ids = saved.get("ror_ids")
            if not isinstance(ror_ids, (list, tuple)) or len(ror_ids) != num_records:
                return None

            storage_info = zf.getinfo(f"{prefix}data/{vec_stub.storage.key}")
            elem_bytes = vec_stub.storage.elem_bytes
            min_bytes = max(
                vec_stub.storage.numel * elem_bytes,
                num_records * dim * elem_bytes,
                num_records * dim * 2,
            )
            if vec_stub.storage_offset < 0 or storage_info.file_size < min_bytes:
                return None
            if (vec_stub.storage_offset + num_records * dim) * elem_bytes > storage_info.file_size:
                return None
    except (OSError, zipfile.BadZipFile, EOFError, ValueError, KeyError, json.JSONDecodeError, pickle.UnpicklingError):
        return None

    with contextlib.suppress(OSError):
        _write_vectors_meta(
            vectors_path,
            saved_key,
            num_records,
            dim,
            model_name_or_path,
            vectors_size=vec_stat.st_size,
            model_fp=cur_fp,
        )
    return num_records, dim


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
        model_spec = _resolve_model_spec(model_name_or_path)
        local_vec_fallback = None
        if os.path.isdir(model_name_or_path):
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
        eff_rel, eff_other = _expected_card_caps(ret_cfg)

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
                if hasattr(vectors, "shape") and len(vectors.shape) == 2 and int(vectors.shape[0]) == len(self.ids):
                    _ensure_vectors_meta(vectors_path, key, len(self.ids), int(vectors.shape[1]), model_name_or_path)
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
                        if hasattr(vectors, "shape") and len(vectors.shape) == 2:
                            with contextlib.suppress(OSError):
                                _write_vectors_meta(
                                    vectors_path, key, len(self.ids), int(vectors.shape[1]), model_name_or_path
                                )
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
                if hasattr(vectors, "shape") and len(vectors.shape) == 2:
                    with contextlib.suppress(OSError):
                        _write_vectors_meta(
                            vectors_path, key, len(self.ids), int(vectors.shape[1]), model_name_or_path
                        )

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
