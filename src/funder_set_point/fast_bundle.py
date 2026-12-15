"""Fast inference bundle packaging, projected/raw interaction index, cache prewarming, and FunderFastEngine."""
from __future__ import annotations

import gzip, hashlib, json, math, os, shutil, sys, uuid
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from funder_set_point.candidates import FunderCandidateGenerator
from funder_set_point.data_loader import format_compact_ror_card
from funder_set_point.dense_retriever import (
    _DEFAULT_CARD_MAX_OTHER_NAMES, _DEFAULT_CARD_RELATION_CAP, _load_retriever_config, _weights_sha256,
)
from funder_set_point.fast_encoder import _quantize_int8, encode_interactions
from funder_set_point.fast_features import (
    F_TOTAL, QueryRoutingMeta, RelationIndex, compiled_interaction_features, extract_funder_features_batch,
)
from funder_set_point.fast_router import FunderBenefitRouter, overlay_reviewer_in_place
from funder_set_point.fast_scorer import (
    FAST_SCORER_SCHEMA, AlignedInputs, InteractionScorer, _save_safetensors_atomic,
)
from funder_set_point.hub_set_model import SetMatcher, cuda_amp_dtype, resolve_query_calibration
from funder_set_point.records import resolve_ror

FAST_BUNDLE_SCHEMA = "funder-fast-v1"
FAST_CACHE_SCHEMA = "funder-fast-projected-cache-v1"
FAST_RAW_CACHE_SCHEMA = "funder-fast-raw-cache-v1"
_BUILD_CHUNK = 4096
_PROJ_BASE_KEYS = frozenset({"retriever_vectors", "vec", "ids", "idf", "projected_slots", "projected_tokens"})
_PROJ_QUANT_KEYS = _PROJ_BASE_KEYS | {"vec_scale", "projected_tokens_scale"}
_RAW_CACHE_KEYS = frozenset({"slots", "vec", "ids", "idf", "tokens", "retriever_vectors"})
_REQUIRED_BUNDLE_FILES = (
    "scorer.safetensors", "reviewer.safetensors", "router.safetensors",
    "retriever/model.safetensors", "retriever/config.json",
    "set_model/model.safetensors", "set_model/head.safetensors",
    "set_model/config.json", "set_model/set_model_config.json",
)


def _hash_file(path: str | os.PathLike, *, decompress_gz: bool) -> str:
    p, h = os.fspath(path), hashlib.sha256()
    with (gzip.open if (decompress_gz and p.endswith(".gz")) else open)(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()

def file_sha256(path: str | os.PathLike) -> str:
    return _hash_file(path, decompress_gz=False)

def content_sha256(path: str | os.PathLike) -> str:
    return _hash_file(path, decompress_gz=True)


def _resolve_records_file(records_path: str | os.PathLike) -> Path:
    p = Path(records_path)
    if p.is_file():
        return p
    for name in ("records.jsonl.gz", "records.jsonl"):
        if (cand := p / name).is_file():
            return cand
    raise FileNotFoundError(f"could not locate records.jsonl(.gz) at {records_path!r}")


def _load_records(records_path: str | os.PathLike) -> list[dict]:
    rec_file = _resolve_records_file(records_path)
    with (gzip.open if str(rec_file).endswith(".gz") else open)(rec_file, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _resolve_retriever_spec(retriever_dir: str | os.PathLike) -> tuple[Path, Path]:
    base = Path(retriever_dir)
    sub = base / "model"
    return (base, sub) if (base.is_dir() and not (base / "config.json").is_file() and (sub / "config.json").is_file()) else (base, base)


def _retriever_card_params(retriever_dir: str | os.PathLike) -> tuple[int, int]:
    base, spec = _resolve_retriever_spec(retriever_dir)
    cfg = _load_retriever_config(str(base), str(spec), allow_hub=False)
    rel_cap = cfg.get("card_relation_cap", cfg.get("relation_cap"))
    max_other = cfg.get("card_max_other_names", cfg.get("max_other_names"))
    return (
        int(rel_cap) if rel_cap is not None else _DEFAULT_CARD_RELATION_CAP,
        int(max_other) if max_other is not None else _DEFAULT_CARD_MAX_OTHER_NAMES,
    )


def _copy_dir_files(src: Path, dst: Path, *, recursive: bool = True, skip_names: frozenset[str] = frozenset()) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src):
        rel_root = Path(root).relative_to(src)
        dirs[:] = [d for d in sorted(dirs) if recursive and not d.startswith(".") and d != "__pycache__"]
        for fname in sorted(files):
            if not fname.startswith(".") and not fname.endswith(".tmp") and fname not in skip_names:
                target = dst / rel_root / fname
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(Path(root) / fname, target)


def _write_json_atomic(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def package_fast_bundle(
    out_dir: str | os.PathLike, *, retriever_dir: str | os.PathLike, set_model_dir: str | os.PathLike,
    scorer_path: str | os.PathLike, reviewer_path: str | os.PathLike, router_path: str | os.PathLike,
    records_path: str | os.PathLike, extra_manifest: dict | None = None,
) -> Path:
    """Stage fast checkpoints, retriever, and set_model cleanly and atomically swap into `out_dir`."""
    out = Path(out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.parent / f".bundle.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    stage.mkdir(parents=True, exist_ok=False)
    try:
        for src, name in ((scorer_path, "scorer.safetensors"), (reviewer_path, "reviewer.safetensors"), (router_path, "router.safetensors")):
            shutil.copy2(src, stage / name)

        ret_base, ret_spec = _resolve_retriever_spec(retriever_dir)
        _copy_dir_files(ret_spec, stage / "retriever", recursive=True, skip_names=frozenset({"ror_vectors.pt"}))
        outer_ret_cfg = ret_base / "retriever_config.json"
        if outer_ret_cfg.is_file() and not (stage / "retriever" / "retriever_config.json").is_file():
            shutil.copy2(outer_ret_cfg, stage / "retriever" / "retriever_config.json")
        _copy_dir_files(Path(set_model_dir), stage / "set_model", recursive=False)

        sha_map = {
            fp.relative_to(stage).as_posix(): file_sha256(fp)
            for fp in sorted(stage.rglob("*"))
            if fp.is_file() and not any(part.startswith(".") for part in fp.relative_to(stage).parts)
            and not fp.name.endswith(".tmp") and fp.relative_to(stage).as_posix() != "manifest.json"
        }
        if missing := [req for req in _REQUIRED_BUNDLE_FILES if req not in sha_map]:
            raise FileNotFoundError(f"staged bundle missing required files: {missing}")
        manifest = {**(extra_manifest or {}), "schema": FAST_BUNDLE_SCHEMA, "records_sha256": content_sha256(_resolve_records_file(records_path)), "primary_seed": 1363, "sha256": sha_map}
        _write_json_atomic(manifest, stage / "manifest.json")

        if out.exists() or out.is_symlink():
            backup = out.parent / f".bundle_old.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            os.replace(out, backup)
            try:
                os.replace(stage, out)
            except BaseException:
                os.replace(backup, out)
                raise
            if backup.is_dir() and not backup.is_symlink():
                shutil.rmtree(backup, ignore_errors=True)
            else:
                backup.unlink(missing_ok=True)
        else:
            os.replace(stage, out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return out


def verify_fast_bundle(bundle_dir: str | os.PathLike, records_path: str | os.PathLike | None = None, *, allow_new_records: bool = True) -> dict:
    """Validate `manifest.json` schema, all file SHA-256 hashes, and optional records content hash."""
    folder = Path(bundle_dir) if os.path.exists(bundle_dir) else Path(__import__("huggingface_hub").snapshot_download(str(bundle_dir)))
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing manifest.json in {folder}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes = manifest.get("sha256")
    if manifest.get("schema") != FAST_BUNDLE_SCHEMA or not isinstance(hashes, dict):
        raise ValueError(f"invalid fast bundle manifest in {folder}")
    if missing := [req for req in _REQUIRED_BUNDLE_FILES if req not in hashes]:
        raise ValueError(f"manifest missing required files: {missing}")
    folder_resolved = folder.resolve()
    hf_blobs = (folder_resolved.parent.parent / "blobs") if folder_resolved.parent.name == "snapshots" else None
    for rel, expected in hashes.items():
        if not isinstance(rel, str) or not rel:
            raise ValueError(f"invalid manifest path entry: {rel!r}")
        rel_p = Path(rel)
        if rel_p.is_absolute() or ".." in rel_p.parts:
            raise ValueError(f"path traversal detected in manifest entry: {rel!r}")
        raw_path = folder / rel_p
        fpath = raw_path.resolve()
        in_bundle = fpath.is_relative_to(folder_resolved) or (
            hf_blobs is not None and raw_path.is_symlink() and fpath.is_relative_to(hf_blobs)
        )
        if not in_bundle or not fpath.is_file() or file_sha256(fpath) != expected:
            raise ValueError(f"{rel}: missing, outside bundle, or SHA-256 mismatch against manifest")

    out = dict(manifest, bundle_dir=str(folder))
    if records_path is not None:
        actual_sha = content_sha256(_resolve_records_file(records_path))
        expected_rec = manifest.get("records_sha256")
        if expected_rec and actual_sha != expected_rec:
            if not allow_new_records:
                raise ValueError(f"records SHA-256 mismatch: {actual_sha[:12]} != {str(expected_rec)[:12]}")
            print(f"warning: records hash differs from manifest ({actual_sha[:12]} != {str(expected_rec)[:12]})", file=sys.stderr, flush=True)
        out["actual_records_sha256"] = actual_sha
    return out


def inverse_frequency(ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Smoothed token IDF counting each token at most once per record."""
    if len(ids) == 0:
        return torch.ones(vocab_size, device=ids.device, dtype=torch.float32)
    tokens = ids.sort(dim=1).values
    first = tokens >= 0
    if tokens.size(1) > 1:
        first = first & torch.cat((torch.ones_like(first[:, :1]), tokens[:, 1:] != tokens[:, :-1]), dim=1)
    counts = torch.bincount(tokens[first].long(), minlength=vocab_size)
    return ((len(ids) + 1) / (counts.float() + 1.0)).log() + 1.0


def _module_sha256(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _feature_chunk_size(device: torch.device, query_tokens: int = 96, record_tokens: int = 96) -> int:
    if (raw := os.environ.get("FUNDER_STAGE1_CHUNK", "").strip()).isdigit() and int(raw) > 0:
        return int(raw)
    if device.type != "cuda" or not torch.cuda.is_available():
        return 512
    try:
        free_b, _ = torch.cuda.mem_get_info(device)
    except Exception:
        return 512
    wide = max(int(query_tokens), int(record_tokens)) > 48
    return (2048 if wide else 4096) if free_b >= 24 * (1 << 30) else (1024 if wide else 2048) if free_b >= 12 * (1 << 30) else 512


def _cache_key(
    schema: str, records_sha: str, weights_sha: str, record_tokens: int, record_max_tokens: int,
    relation_cap: int, max_other_names: int, device: torch.device | None = None, *, scorer_sha: str | None = None, quantize_index: bool | None = None,
) -> dict[str, str]:
    del device
    key = {
        "schema": schema, "records": records_sha, "weights": weights_sha,
        "record_tokens": str(record_tokens), "record_max_tokens": str(record_max_tokens),
        "relation_cap": str(relation_cap), "max_other_names": str(max_other_names),
    }
    if scorer_sha is not None:
        key["scorer"] = scorer_sha
    if quantize_index is not None:
        key["quantize"] = "1" if quantize_index else "0"
    return key


def _try_load_safetensors_cache(
    cache_path: str | os.PathLike | None, expected_key: dict[str, str],
    req_keys: set[str] | frozenset[str], device: str | torch.device = "cpu", *, load_tensors: bool = True,
) -> dict[str, torch.Tensor] | None:
    if not cache_path or not Path(cache_path).is_file():
        return None
    try:
        with safe_open(str(cache_path), framework="pt", device=str(device)) as f:
            if dict(f.metadata() or {}) != expected_key or not set(req_keys).issubset(set(f.keys())):
                print(f"rebuilding fast cache {cache_path} (metadata or tensor keys differ)", file=sys.stderr, flush=True)
                return None
            return {k: f.get_tensor(k) for k in req_keys} if load_tensors else {}
    except Exception as exc:
        print(f"warning: ignoring corrupt fast cache {cache_path}: {exc}", file=sys.stderr, flush=True)
        return None


def _quantize_tensor_chunked(x: torch.Tensor, valid_mask: torch.Tensor, chunk: int = _BUILD_CHUNK) -> tuple[torch.Tensor, torch.Tensor]:
    q_out = torch.empty(x.shape, dtype=torch.int8)
    sc_out = torch.empty((*x.shape[:-1], 1), dtype=torch.float16)
    for s in range(0, x.shape[0], chunk):
        e = min(s + chunk, x.shape[0])
        q_out[s:e], sc_out[s:e] = _quantize_int8(x[s:e], valid_mask=valid_mask[s:e])
    return q_out, sc_out


def quantize_fast_cache(src_cache_path: str | os.PathLike, dst_cache_path: str | os.PathLike) -> Path:
    """Quantize an unquantized projected `fast_cache.safetensors` to int8 on CPU without re-encoding."""
    with safe_open(str(src_cache_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        if meta.get("schema") != FAST_CACHE_SCHEMA:
            raise ValueError(f"incompatible fast cache schema: {meta.get('schema')!r}")
        if meta.get("quantize") == "1":
            raise ValueError(f"source cache {src_cache_path} is already quantized")
        if missing := sorted(_PROJ_BASE_KEYS - set(f.keys())):
            raise ValueError(f"source cache {src_cache_path} missing tensors: {missing}")
        ids = f.get_tensor("ids")
        valid_t = ids >= 0
        vec_q, vec_sc = _quantize_tensor_chunked(f.get_tensor("vec"), valid_t)
        pt_q, pt_sc = _quantize_tensor_chunked(f.get_tensor("projected_tokens"), valid_t)
        out_tensors = {
            "retriever_vectors": f.get_tensor("retriever_vectors"), "vec": vec_q, "vec_scale": vec_sc,
            "ids": ids, "idf": f.get_tensor("idf"), "projected_slots": f.get_tensor("projected_slots"),
            "projected_tokens": pt_q, "projected_tokens_scale": pt_sc,
        }
    out_meta = {**{k: v for k, v in meta.items() if k != "e5_packed"}, "quantize": "1"}
    return _save_safetensors_atomic(out_tensors, dst_cache_path, out_meta)


class FunderInteractionIndex:
    """Precomputed E5 passage table supporting streaming projected inference and raw training modes."""

    def __init__(
        self, retriever_dir: str | os.PathLike, records: list[dict], records_dir: str | os.PathLike | None = None,
        *, card_texts: dict[str, str] | None = None, scorer: InteractionScorer | None = None,
        cache_path: str | os.PathLike | None = None, quantize_index: bool = False, raw_mode: bool = False,
        device: str | torch.device | None = None, query_max_tokens: int = 384, record_max_tokens: int = 128,
        query_tokens: int = 96, record_tokens: int = 96, token_layer: int = 8,
        records_sha: str | None = None, weights_sha: str | None = None, scorer_sha: str | None = None, e5_model=None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.query_max_tokens, self.record_max_tokens = int(query_max_tokens), int(record_max_tokens)
        self.query_tokens, self.record_tokens = int(query_tokens), int(record_tokens)
        self.token_layer, self.quantize_index = int(token_layer), bool(quantize_index)
        self.raw_mode = bool(raw_mode or scorer is None)
        self._ror_ids = [r["ror_id"] for r in records]
        self.idx_by_id = {rid: i for i, rid in enumerate(self._ror_ids)}
        self.graph = RelationIndex(records, self.idx_by_id, self.device)
        self.slots = self.tokens = self.vec_scale = None

        _, ret_spec = _resolve_retriever_spec(retriever_dir)
        self.relation_cap, self.max_other_names = _retriever_card_params(retriever_dir)
        if e5_model is not None:
            self.model = e5_model
        else:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(str(ret_spec), device=str(self.device), model_kwargs={"dtype": "auto"})
        if self.device.type != "cuda":
            self.model.float()
        self.model.eval()
        self.records_sha = records_sha if records_sha is not None else (content_sha256(_resolve_records_file(records_dir)) if records_dir is not None else hashlib.sha256("\n".join(self._ror_ids).encode("utf-8")).hexdigest())
        self.weights_sha = weights_sha if weights_sha is not None else (file_sha256(ret_spec / "model.safetensors") if (ret_spec / "model.safetensors").is_file() else _weights_sha256(self.model))
        if (self.relation_cap, self.max_other_names) != (_DEFAULT_CARD_RELATION_CAP, _DEFAULT_CARD_MAX_OTHER_NAMES) or card_texts is None:
            passage_texts = [format_compact_ror_card(r, relation_cap=self.relation_cap, max_other_names=self.max_other_names) for r in records]
        else:
            passage_texts = [card_texts[rid] for rid in self._ror_ids]

        if not self.raw_mode and scorer is not None:
            self._init_projected(passage_texts, cache_path, scorer, scorer_sha or _module_sha256(scorer))
        else:
            self._init_raw(passage_texts, cache_path)

    @property
    def ror_ids(self) -> list[str]:
        return self._ror_ids

    def _encode_passage_chunks(self, passage_texts: list[str]):
        n = len(passage_texts)
        chunks = [(0, 0)] if n == 0 else [(s, min(s + _BUILD_CHUNK, n)) for s in range(0, n, _BUILD_CHUNK)]
        for start, end in chunks:
            out = encode_interactions(
                self.model, passage_texts[start:end], "passage: ", self.record_max_tokens,
                token_limit=self.record_tokens, token_layer=self.token_layer,
            )
            yield start, end, out

    def _init_projected(self, passage_texts: list[str], cache_path, scorer: InteractionScorer, scorer_sha: str) -> None:
        scorer.table = self
        scorer.eval()
        proj_key = _cache_key(
            FAST_CACHE_SCHEMA, self.records_sha, self.weights_sha, self.record_tokens, self.record_max_tokens,
            self.relation_cap, self.max_other_names, self.device, scorer_sha=scorer_sha, quantize_index=self.quantize_index,
        )
        vec_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        amp_dtype = cuda_amp_dtype(self.device) if self.device.type == "cuda" else torch.float32
        loaded = _try_load_safetensors_cache(cache_path, proj_key, _PROJ_QUANT_KEYS if self.quantize_index else _PROJ_BASE_KEYS, self.device)
        if loaded is not None:
            self.retriever_vectors = loaded["retriever_vectors"].to(vec_dtype)
            self.vec, self.ids, self.idf = loaded["vec"], loaded["ids"], loaded["idf"]
            scorer.projected_slots = loaded["projected_slots"].to(amp_dtype)
            scorer.projected_tokens = loaded["projected_tokens"]
            if self.quantize_index:
                self.vec_scale, scorer.projected_tokens_scale = loaded["vec_scale"], loaded["projected_tokens_scale"]
            else:
                self.vec, scorer.projected_tokens = self.vec.to(vec_dtype), scorer.projected_tokens.to(amp_dtype)
                self.vec_scale = scorer.projected_tokens_scale = None
            return

        n = len(passage_texts)
        vec_buf = ids_buf = slots_proj = toks_proj = vec_sc_buf = toks_sc_buf = rv_buf = None
        with torch.no_grad():
            for start, end, (pooled, slots_c, vec_c, ids_c, toks_c) in self._encode_passage_chunks(passage_texts):
                with torch.autocast("cuda", dtype=amp_dtype, enabled=self.device.type == "cuda"):
                    ps = scorer.model._slots(slots_c.float())
                    pt = torch.cat([scorer.model.alignment.encode(x) for x in toks_c.split(2048)], dim=0) if len(toks_c) else scorer.model.alignment.encode(toks_c)
                del slots_c, toks_c
                if self.quantize_index:
                    valid_t = ids_c >= 0
                    vec_c, vec_sc = _quantize_int8(vec_c, valid_mask=valid_t)
                    pt, pt_sc = _quantize_int8(pt, valid_mask=valid_t)
                if ids_buf is None:
                    s_len = ids_c.shape[1]
                    ids_buf, slots_proj = torch.empty((n, s_len), device=self.device, dtype=torch.int32), torch.empty((n, 4, ps.shape[-1]), device=self.device, dtype=ps.dtype)
                    rv_buf, vec_buf = torch.empty((n, pooled.shape[-1]), device=self.device, dtype=pooled.dtype), torch.empty((n, s_len, vec_c.shape[2]), device=self.device, dtype=vec_c.dtype)
                    toks_proj = torch.empty((n, s_len, pt.shape[-1]), device=self.device, dtype=pt.dtype)
                    if self.quantize_index:
                        vec_sc_buf, toks_sc_buf = torch.empty((n, s_len, 1), device=self.device, dtype=torch.float16), torch.empty((n, s_len, 1), device=self.device, dtype=torch.float16)
                if end > start:
                    ids_buf[start:end], slots_proj[start:end], rv_buf[start:end] = ids_c.to(torch.int32), ps, pooled
                    vec_buf[start:end], toks_proj[start:end] = vec_c, pt
                    if self.quantize_index:
                        vec_sc_buf[start:end], toks_sc_buf[start:end] = vec_sc, pt_sc
                del pooled, ids_c, vec_c, ps, pt
        self.vec, self.ids, self.vec_scale, self.retriever_vectors = vec_buf, ids_buf, vec_sc_buf, rv_buf
        scorer.projected_slots, scorer.projected_tokens, scorer.projected_tokens_scale = slots_proj, toks_proj, toks_sc_buf
        self.idf = inverse_frequency(self.ids, len(self.model.tokenizer))
        if cache_path:
            tensors = {"retriever_vectors": self.retriever_vectors, "vec": self.vec, "ids": self.ids, "idf": self.idf, "projected_slots": scorer.projected_slots, "projected_tokens": scorer.projected_tokens}
            if self.quantize_index:
                tensors["vec_scale"], tensors["projected_tokens_scale"] = self.vec_scale, scorer.projected_tokens_scale
            _save_safetensors_atomic(tensors, cache_path, proj_key)

    def _init_raw(self, passage_texts: list[str], cache_path) -> None:
        raw_key = _cache_key(
            FAST_RAW_CACHE_SCHEMA, self.records_sha, self.weights_sha, self.record_tokens,
            self.record_max_tokens, self.relation_cap, self.max_other_names, self.device,
        )
        vec_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        loaded = _try_load_safetensors_cache(cache_path, raw_key, _RAW_CACHE_KEYS, self.device)
        if loaded is not None:
            self.slots, self.vec, self.ids, self.idf = loaded["slots"].to(vec_dtype), loaded["vec"].to(vec_dtype), loaded["ids"], loaded["idf"]
            self.tokens, self.retriever_vectors = loaded["tokens"].to(vec_dtype), loaded["retriever_vectors"].to(vec_dtype)
            return

        n = len(passage_texts)
        slots_buf = vec_buf = ids_buf = toks_buf = rv_buf = None
        for start, end, (pooled, slots_c, vec_c, ids_c, toks_c) in self._encode_passage_chunks(passage_texts):
            if ids_buf is None:
                slots_buf, vec_buf = torch.empty((n, *slots_c.shape[1:]), device=self.device, dtype=slots_c.dtype), torch.empty((n, *vec_c.shape[1:]), device=self.device, dtype=vec_c.dtype)
                ids_buf, toks_buf = torch.empty((n, ids_c.shape[1]), device=self.device, dtype=torch.int32), torch.empty((n, *toks_c.shape[1:]), device=self.device, dtype=toks_c.dtype)
                rv_buf = torch.empty((n, pooled.shape[-1]), device=self.device, dtype=pooled.dtype)
            if end > start:
                slots_buf[start:end], vec_buf[start:end], ids_buf[start:end], toks_buf[start:end], rv_buf[start:end] = slots_c, vec_c, ids_c.to(torch.int32), toks_c, pooled
            del pooled, slots_c, vec_c, ids_c, toks_c
        self.slots, self.vec, self.ids, self.tokens, self.retriever_vectors = slots_buf, vec_buf, ids_buf, toks_buf, rv_buf
        self.idf = inverse_frequency(self.ids, len(self.model.tokenizer))
        if cache_path:
            _save_safetensors_atomic({"slots": self.slots, "vec": self.vec, "ids": self.ids, "idf": self.idf, "tokens": self.tokens, "retriever_vectors": self.retriever_vectors}, cache_path, raw_key)

    @torch.no_grad()
    def encode_queries_and_dense_top_k(self, query_texts: list[str], k: int = 32, batch_size: int = 256) -> tuple[dict, list[list[str]]]:
        """Encode queries once and return `(query_enc, dense_top_k)`."""
        pooled, slots, vec, ids, tokens = encode_interactions(
            self.model, query_texts, "query: ", self.query_max_tokens,
            batch_size=batch_size, token_limit=self.query_tokens, token_layer=self.token_layer,
        )
        query_enc = {"pooled": pooled, "slots": slots, "vec": vec, "ids": ids, "tokens": tokens}
        if not query_texts or self.retriever_vectors.size(0) == 0 or k <= 0:
            return query_enc, [[] for _ in query_texts]
        q = pooled if pooled.dtype == self.retriever_vectors.dtype else pooled.to(self.retriever_vectors.dtype)
        top_k = min(int(k), self.retriever_vectors.size(0))
        out: list[list[str]] = []
        for s in range(0, len(query_texts), 1024):
            _, idx = (q[s:s + 1024] @ self.retriever_vectors.T).float().topk(top_k, dim=1)
            out.extend([self._ror_ids[j] for j in row] for row in idx.cpu().tolist())
        return query_enc, out

    def _iter_feature_chunks(self, query_enc: dict, cand_idx_np: np.ndarray, d_rank_np: np.ndarray, l_rank_np: np.ndarray, extra_np: np.ndarray, cap: int, *, trim_dynamic: bool):
        q_pooled, q_slots, q_vec, q_ids, q_toks = query_enc["pooled"], query_enc["slots"], query_enc["vec"], query_enc["ids"], query_enc["tokens"]
        if q_pooled.dtype != self.retriever_vectors.dtype:
            q_pooled = q_pooled.to(self.retriever_vectors.dtype)
        bsz, q_len = cand_idx_np.shape[0], q_ids.shape[1]
        trim_lens = ((q_ids >= 0) * torch.arange(1, q_len + 1, device=q_ids.device)).amax(1).cpu().tolist() if (trim_dynamic and q_len > 8) else None
        step = _feature_chunk_size(self.device, q_len, self.record_tokens)
        for s in range(0, bsz, step):
            sel = slice(s, min(s + step, bsz))
            ix = torch.from_numpy(cand_idx_np[sel]).to(self.device, dtype=torch.long)
            dr, lr = torch.from_numpy(d_rank_np[sel]).to(self.device), torch.from_numpy(l_rank_np[sel]).to(self.device)
            ex = torch.from_numpy(extra_np[sel]).to(self.device, dtype=torch.float32)
            scores = (self.retriever_vectors[ix.clamp_min(0)] @ q_pooled[sel, :, None]).squeeze(-1) if self.retriever_vectors.size(0) else q_pooled.new_zeros(ix.shape)
            if trim_lens is not None:
                t_eff = min(q_len, max(8, ((max(trim_lens[sel], default=0) + 7) // 8) * 8))
                vec_s, ids_s, toks_s = q_vec[sel, :t_eff], q_ids[sel, :t_eff], q_toks[sel, :t_eff]
            else:
                vec_s, ids_s, toks_s = q_vec[sel], q_ids[sel], q_toks[sel]
            f_base = compiled_interaction_features(vec_s, ids_s, self.vec, self.ids, ix, scores, dr, lr, self.idf, rvec_scale=self.vec_scale, dense_k=32, lex_cap=cap)
            feats = torch.cat((f_base, self.graph.features(ix, f_base, lex_cap=cap), ex), dim=-1).masked_fill_(~(ix >= 0).unsqueeze(-1), 0.0)
            yield AlignedInputs(ix, q_slots[sel], feats, toks_s, ids_s)

    @torch.no_grad()
    def build_aligned_inputs(
        self, query_enc: dict, query_texts: list[str], dense_top32: list[list[str]], cands_48: list[list[str]],
        gen: FunderCandidateGenerator, modes: list[str | None] | None = None, *, cap: int = 48,
        offload_tokens_cpu: bool = False, blocked_fundrefs: frozenset[str] | None = None,
    ) -> tuple[AlignedInputs, list[QueryRoutingMeta]]:
        """Assemble `AlignedInputs` (88-dim features + query tensors) and routing metadata for training or scoring."""
        cand_idx_np, d_rank_np, l_rank_np, extra_np, metas = extract_funder_features_batch(
            gen, query_texts, dense_top32, cands_48, modes=modes, cap=cap, blocked_fundrefs=blocked_fundrefs
        )
        if not query_texts:
            v_dt, dim = self.retriever_vectors.dtype, self.retriever_vectors.shape[1]
            tok_dev = torch.device("cpu") if offload_tokens_cpu else self.device
            return AlignedInputs(
                torch.empty((0, cap), device=self.device, dtype=torch.long), torch.empty((0, 4, dim), device=self.device, dtype=v_dt),
                torch.empty((0, cap, F_TOTAL), device=self.device, dtype=torch.float32),
                torch.empty((0, self.query_tokens, dim), device=tok_dev, dtype=v_dt), torch.empty((0, self.query_tokens), device=self.device, dtype=torch.int32),
            ), []
        parts = list(self._iter_feature_chunks(query_enc, cand_idx_np, d_rank_np, l_rank_np, extra_np, cap, trim_dynamic=False))
        out_toks = query_enc["tokens"].detach().cpu() if offload_tokens_cpu else query_enc["tokens"]
        return AlignedInputs(torch.cat([p.index for p in parts]), query_enc["slots"], torch.cat([p.features for p in parts]), out_toks, query_enc["ids"]), metas

    @torch.no_grad()
    def score_candidates(
        self, query_enc: dict, query_texts: list[str], dense_top32: list[list[str]], cands_48: list[list[str]],
        gen: FunderCandidateGenerator, scorer: InteractionScorer, modes: list[str | None] | None = None,
        *, cap: int = 48, risk: bool = False, blocked_fundrefs: frozenset[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, list[QueryRoutingMeta]]:
        """Score candidate pools with dynamic per-subchunk `t_eff` query token trimming."""
        scorer.eval()
        cand_idx_np, d_rank_np, l_rank_np, extra_np, metas = extract_funder_features_batch(
            gen, query_texts, dense_top32, cands_48, modes=modes, cap=cap, blocked_fundrefs=blocked_fundrefs
        )
        valid_np = cand_idx_np >= 0
        if not query_texts:
            return np.empty((0, cap), dtype=np.float32), (np.empty((0,), dtype=np.float32) if risk else None), valid_np, []
        probs_parts, risk_parts = [], []
        for part in self._iter_feature_chunks(query_enc, cand_idx_np, d_rank_np, l_rank_np, extra_np, cap, trim_dynamic=True):
            p_chunk, r_chunk = scorer.decisions(part, scorer(self.slots, part, table=self), risk=risk)
            probs_parts.append(p_chunk.cpu().numpy())
            if risk and r_chunk is not None:
                risk_parts.append(r_chunk.cpu().numpy())
        return np.concatenate(probs_parts, axis=0).astype(np.float32), (np.concatenate(risk_parts, axis=0).astype(np.float32) if risk else None), valid_np, metas


def ensure_fast_cache(
    bundle_dir: str | os.PathLike, records_dir: str | os.PathLike, cache_path: str | os.PathLike,
    *, quantize_index: bool = False, device: str | torch.device | None = None, allow_new_records: bool = True,
) -> bool:
    """Validate or build a projected `--fast-cache` file; return False immediately on CPU metadata hit."""
    manifest = verify_fast_bundle(bundle_dir, records_dir, allow_new_records=allow_new_records)
    folder, hashes = Path(manifest["bundle_dir"]), manifest["sha256"]
    scorer_path = folder / "scorer.safetensors"
    with safe_open(str(scorer_path), framework="pt", device="cpu") as f:
        s_meta = dict(f.metadata() or {})
    if s_meta.get("schema") != FAST_SCORER_SCHEMA:
        raise ValueError(f"incompatible scorer schema: {s_meta.get('schema')!r}")

    rec_tokens, rec_max_tokens = int(s_meta.get("record_tokens", 96)), int(s_meta.get("record_max_tokens", 128))
    q_tokens, q_max_tokens = int(s_meta.get("query_tokens", 96)), int(s_meta.get("query_max_tokens", 384))
    eff_rel, eff_other = _retriever_card_params(folder / "retriever")
    target_dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    proj_key = _cache_key(
        FAST_CACHE_SCHEMA, manifest["actual_records_sha256"], hashes["retriever/model.safetensors"],
        rec_tokens, rec_max_tokens, eff_rel, eff_other, target_dev,
        scorer_sha=hashes["scorer.safetensors"], quantize_index=quantize_index,
    )
    cp = Path(cache_path)
    if _try_load_safetensors_cache(cp, proj_key, _PROJ_QUANT_KEYS if quantize_index else _PROJ_BASE_KEYS, "cpu", load_tensors=False) is not None:
        return False

    scorer, _ = InteractionScorer.load(scorer_path, device=target_dev)
    FunderInteractionIndex(
        folder / "retriever", _load_records(records_dir), records_dir, scorer=scorer, cache_path=cp,
        quantize_index=quantize_index, device=target_dev, query_max_tokens=q_max_tokens,
        record_max_tokens=rec_max_tokens, query_tokens=q_tokens, record_tokens=rec_tokens,
        records_sha=manifest["actual_records_sha256"], weights_sha=hashes["retriever/model.safetensors"],
        scorer_sha=hashes["scorer.safetensors"],
    )
    return True


class FunderFastEngine:
    """End-to-end fast Funder inference engine combining E5 index, InteractionScorer, Router, and overlaid Reviewer."""

    def __init__(
        self, *, index: FunderInteractionIndex, scorer: InteractionScorer, router: FunderBenefitRouter,
        reviewer: SetMatcher, gen: FunderCandidateGenerator, manifest: dict,
        blocked_fundrefs: frozenset[str] | None = None,
    ):
        self.index, self.scorer, self.router, self.reviewer, self.gen, self.manifest = index, scorer, router, reviewer, gen, manifest
        self.blocked_fundrefs = frozenset(getattr(gen, "blocked_fundrefs", frozenset()) if blocked_fundrefs is None else blocked_fundrefs)

    @classmethod
    def from_pretrained(
        cls, bundle_dir: str | os.PathLike, *, records: list[dict], records_dir: str | os.PathLike,
        card_texts: dict[str, str], gen: FunderCandidateGenerator, device: str | torch.device | None = None,
        fast_cache: str | os.PathLike | None = None, quantize_index: bool = False,
        compile_reviewer: bool = True, allow_new_records: bool = True,
        blocked_fundrefs: frozenset[str] | None = None,
    ) -> FunderFastEngine:
        manifest = verify_fast_bundle(bundle_dir, records_dir, allow_new_records=allow_new_records)
        folder, hashes = Path(manifest["bundle_dir"]), manifest["sha256"]
        file_hashes = {os.fspath(folder / k): v for k, v in hashes.items()}
        target_dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        scorer, s_meta = InteractionScorer.load(folder / "scorer.safetensors", device=target_dev)
        router = FunderBenefitRouter.load(folder / "router.safetensors", scorer_sha=hashes["scorer.safetensors"], reviewer_sha=hashes["reviewer.safetensors"])
        index = FunderInteractionIndex(
            folder / "retriever", records, records_dir, card_texts=card_texts, scorer=scorer,
            cache_path=fast_cache, quantize_index=quantize_index, device=target_dev,
            query_max_tokens=int(s_meta.get("query_max_tokens", 384)), record_max_tokens=int(s_meta.get("record_max_tokens", 128)),
            query_tokens=int(s_meta.get("query_tokens", 96)), record_tokens=int(s_meta.get("record_tokens", 96)),
            records_sha=manifest["actual_records_sha256"], weights_sha=hashes["retriever/model.safetensors"],
            scorer_sha=hashes["scorer.safetensors"],
        )
        reviewer = SetMatcher(str(folder / "set_model"), record_texts=card_texts, device=str(target_dev), compile=compile_reviewer)
        overlay_reviewer_in_place(
            reviewer, folder / "reviewer.safetensors", set_model_dir=folder / "set_model",
            scorer_sha=hashes["scorer.safetensors"], calibration=router.calibration,
            calibration_by_mode=router.calibration_by_mode, threshold=router.policy.threshold, file_hashes=file_hashes,
        )
        return cls(index=index, scorer=scorer, router=router, reviewer=reviewer, gen=gen, manifest=manifest, blocked_fundrefs=blocked_fundrefs)

    def encode_and_retrieve(self, query_texts: list[str], k: int = 32, batch_size: int = 256) -> tuple[dict, list[list[str]]]:
        return self.index.encode_queries_and_dense_top_k(query_texts, k=k, batch_size=batch_size)

    def _canon_rid(self, rid: str) -> str | None:
        if rid in self.gen.idx_by_id:
            return rid
        rr = resolve_ror(rid, self.gen.active_ids, self.gen.withdrawn)
        return rr if (rr is not None and rr in self.gen.idx_by_id) else None

    @torch.no_grad()
    def _backfill_missing_dense_top32(self, q_pooled: torch.Tensor, sub_dense: list[list[str]]) -> None:
        empty_pos = [k for k, row in enumerate(sub_dense) if not row]
        if not empty_pos or self.index.retriever_vectors.size(0) == 0:
            return
        q = q_pooled if q_pooled.dtype == self.index.retriever_vectors.dtype else q_pooled.to(self.index.retriever_vectors.dtype)
        top_k = min(32, self.index.retriever_vectors.size(0))
        for s in range(0, len(empty_pos), 1024):
            pos_chunk = empty_pos[s:s + 1024]
            idx_t = torch.as_tensor(pos_chunk, dtype=torch.long, device=q.device)
            _, top_idx = (q.index_select(0, idx_t) @ self.index.retriever_vectors.T).float().topk(top_k, dim=1)
            for k_pos, r_idxs in zip(pos_chunk, top_idx.cpu().tolist(), strict=True):
                sub_dense[k_pos] = [self.index.ror_ids[j] for j in r_idxs]

    def score_precomputed_pools(
        self, query_texts: list[str], dense_top32: list[list[str]], cands_48: list[list[str]],
        modes: list[str | None] | None = None, *, query_enc: dict | None = None,
        batch_size: int = 32, batch_tokens: int = 65536, return_full_48: bool = False, seed: int = 1363,
        cap: int | None = None, sub_batch_size: int = 4096,
    ) -> list[dict]:
        """Score candidate pools through InteractionScorer -> FunderBenefitRouter -> Reviewer."""
        n = len(query_texts)
        if n == 0:
            return []
        eff_cap = max(int(cap or 48), max((len(c) for c in cands_48), default=0), 1)
        step = max(1, int(sub_batch_size))
        probs_parts, valid_parts, metas = [], [], []
        for start in range(0, n, step):
            end = min(start + step, n)
            sub_q, sub_c = query_texts[start:end], cands_48[start:end]
            sub_dense = [list(d) if d else [] for d in dense_top32[start:end]]
            sub_modes = modes[start:end] if modes is not None else None
            sub_enc = (
                dict(zip(("pooled", "slots", "vec", "ids", "tokens"), encode_interactions(
                    self.index.model, sub_q, "query: ", self.index.query_max_tokens,
                    token_limit=self.index.query_tokens, token_layer=self.index.token_layer,
                )))
                if query_enc is None else {k: v[start:end] for k, v in query_enc.items()}
            )
            self._backfill_missing_dense_top32(sub_enc["pooled"], sub_dense)
            p_part, _, v_part, m_part = self.index.score_candidates(
                sub_enc, sub_q, sub_dense, sub_c, self.gen, self.scorer,
                modes=sub_modes, cap=eff_cap, risk=False, blocked_fundrefs=self.blocked_fundrefs,
            )
            del sub_enc
            probs_parts.append(p_part); valid_parts.append(v_part); metas.extend(m_part)
        query_enc = None
        probs, valid_mask = np.concatenate(probs_parts, axis=0), np.concatenate(valid_parts, axis=0)

        widths = self.router.choose_widths(probs, valid_mask, metas)
        shortlists = [
            self.router.assemble_shortlist(
                cands_48[i], probs[i], int(widths[i]), metas[i], query_texts[i],
                gen=self.gen, valid_mask_row=valid_mask[i], seed=seed,
            )
            if int(widths[i]) > 0 else []
            for i in range(n)
        ]

        review_idx = [i for i in range(n) if shortlists[i]]
        sl_probs_by_i, sl_logits_by_i = {}, {}
        if review_idx:
            z_flat, _, offsets = self.reviewer._raw_flat_scores([(query_texts[i], shortlists[i]) for i in review_idx], batch_size=batch_size, batch_tokens=batch_tokens)
            z_r, off_list = np.round(z_flat, 4), offsets.tolist()
            for pos, i in enumerate(review_idx):
                zs = z_r[off_list[pos]:off_list[pos + 1]]
                a_i, b_i = resolve_query_calibration(self.reviewer.cfg, query_texts[i], mode=modes[i] if modes is not None else None)
                sl_probs_by_i[i] = np.round(1.0 / (1.0 + np.exp(-np.clip(a_i * zs + b_i, -80.0, 80.0))), 6).tolist()
                sl_logits_by_i[i] = zs.tolist()

        threshold = float(self.reviewer.cfg.get("threshold", self.router.policy.threshold))
        return [
            self._format_pool_row(
                cands_48[i], probs[i], valid_mask[i], shortlists[i], int(widths[i]),
                sl_probs_by_i.get(i), sl_logits_by_i.get(i), threshold, return_full_48,
            )
            for i in range(n)
        ]

    def _format_pool_row(
        self, cands: list[str], p_row: np.ndarray, v_row: np.ndarray, sl: list[str], w_i: int,
        sl_p: list[float] | None, sl_z: list[float] | None, threshold: float, return_full_48: bool,
    ) -> dict:
        canons = [self._canon_rid(rid) for rid in cands]
        if sl_p is not None and sl_z is not None:
            kept = [(rid, float(pv)) for rid, pv in zip(sl, sl_p) if pv >= threshold]
        elif w_i == 0:
            kept, seen_k = [], set()
            for j, canon in enumerate(canons):
                if canon is not None and j < p_row.size and bool(v_row[j]) and p_row[j] >= threshold and canon not in seen_k:
                    seen_k.add(canon)
                    kept.append((canon, round(float(p_row[j]), 6)))
        else:
            kept = []
        row: dict = {"ror_ids": [r for r, _ in kept], "probabilities": [pv for _, pv in kept], "shortlist": sl, "width": w_i}
        if not return_full_48:
            return row
        if sl_p is not None and sl_z is not None:
            p_map, z_map = dict(zip(sl, sl_p)), dict(zip(sl, sl_z))
            row["full_probs"] = [
                float(p_map[c]) if (c is not None and c in p_map) else (
                    round(min(0.4999, 0.45 * float(p_row[j])), 6) if (j < p_row.size and bool(v_row[j])) else 0.0
                )
                for j, c in enumerate(canons)
            ]
            row["full_logits"] = [float(z_map[c]) if (c is not None and c in z_map) else -6.0 for c in canons]
        elif w_i == 0:
            fp = [round(float(p_row[j]), 6) if (j < p_row.size and bool(v_row[j])) else 0.0 for j in range(len(cands))]
            row["full_probs"] = fp
            row["full_logits"] = [
                round(math.log(max(1e-6, min(1.0 - 1e-6, pv)) / (1.0 - max(1e-6, min(1.0 - 1e-6, pv)))), 4)
                if (j < p_row.size and bool(v_row[j])) else -6.0
                for j, pv in enumerate(fp)
            ]
        else:
            row["full_probs"], row["full_logits"] = [0.0] * len(cands), [-6.0] * len(cands)
        return row
