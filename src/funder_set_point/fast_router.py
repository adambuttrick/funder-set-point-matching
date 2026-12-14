"""Benefit router, competitor-twin/compound shortlist assembly, and in-place mmBERT reviewer overlay."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from funder_set_point.data_loader import deterministic_shuffle_candidates
from funder_set_point.fast_features import QueryRoutingMeta
from funder_set_point.fast_scorer import _save_safetensors_atomic
from funder_set_point.records import resolve_ror

FAST_ROUTER_SCHEMA = "funder-review-benefit-v1"
FAST_REVIEWER_SCHEMA = "funder-mmbert-reviewer-v1"
_REVIEWER_AUX_FILES = ("config.json", "set_model_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def _sha256_path(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _resolve_sha(val: str | os.PathLike, file_hashes: dict[str, str] | None = None) -> str:
    s = os.fspath(val)
    if file_hashes and s in file_hashes:
        return file_hashes[s]
    if os.path.isfile(s):
        return _sha256_path(s)
    return str(s)


def _validate_cal_pair(cal: dict) -> dict[str, float]:
    if not isinstance(cal, dict) or "a" not in cal or "b" not in cal:
        raise ValueError(f"invalid Platt calibration dict: {cal!r}")
    a, b = float(cal["a"]), float(cal["b"])
    if not (math.isfinite(a) and math.isfinite(b) and a > 0.0):
        raise ValueError(f"invalid Platt calibration values: a={a}, b={b}")
    return {"a": a, "b": b}


def _validate_cal_by_mode(cal_by_mode: dict) -> dict[str, dict[str, float]]:
    if not isinstance(cal_by_mode, dict) or not cal_by_mode:
        raise ValueError("calibration_by_mode must be a non-empty dict")
    return {str(k): _validate_cal_pair(v) for k, v in cal_by_mode.items()}


@dataclass(frozen=True)
class FunderPolicy:
    """Routing and shortlist assembly thresholds. Default keeps 0% width-0 bypass."""

    width: int = 8
    short_width: int = 4
    short_below: float = 0.10
    extra_prob_keep: float = 0.50
    threshold: float = 0.50
    bypass_top_above: float = 2.0
    bypass_nil_below: float = -1.0


_POLICY_FIELDS = {f.name for f in fields(FunderPolicy)}


def _swap_into_tail(selected: list[int], selected_set: set[int], protected: set[int], new_slot: int) -> bool:
    for pos in range(len(selected) - 1, -1, -1):
        victim = selected[pos]
        if victim not in protected:
            selected_set.discard(victim)
            selected[pos] = new_slot
            selected_set.add(new_slot)
            protected.add(new_slot)
            return True
    return False


def summarize_router_telemetry(
    widths: list[int] | np.ndarray,
    shortlist_lens: list[int] | np.ndarray,
    elapsed_seconds: float,
    *,
    short_width: int = 4,
    wide_width: int = 8,
) -> dict[str, int | float]:
    """Summarize per-query routing widths, shortlist lengths, and throughput."""
    w_arr = np.asarray(widths, dtype=np.int64).reshape(-1)
    sl_arr = np.asarray(shortlist_lens, dtype=np.int64).reshape(-1)
    if w_arr.size != sl_arr.size:
        raise ValueError(f"widths ({w_arr.size}) and shortlist_lens ({sl_arr.size}) must have equal length")
    n_q = int(w_arr.size)
    short_w, wide_w = int(short_width), int(wide_width)
    m4_mask = (w_arr == 4) | ((short_w != wide_w) & (w_arr == short_w))
    m8_mask = (~m4_mask) & ((w_arr == 8) | ((w_arr == wide_w) & (w_arr > 0)))
    m4_q = int(m4_mask.sum())
    m8_q = int(m8_mask.sum())
    elapsed = max(float(elapsed_seconds), 1e-9)
    return {
        "n_queries": n_q,
        "m4_queries": m4_q,
        "m8_queries": m8_q,
        "m4_fraction": round(m4_q / n_q, 6) if n_q else 0.0,
        "mean_shortlist_width": round(float(sl_arr.sum()) / n_q, 4) if n_q else 0.0,
        "elapsed_seconds": round(elapsed, 4),
        "queries_per_second": round(n_q / elapsed, 2) if n_q else 0.0,
    }


class FunderBenefitRouter:
    """Select per-query review widths (`M in {4, 8}`) and assemble twin/parent-child-preserving shortlists."""

    def __init__(self, policy: FunderPolicy | None = None, calibration: dict[str, float] | None = None, calibration_by_mode: dict[str, dict[str, float]] | None = None):
        self.policy = FunderPolicy() if policy is None else policy
        self.calibration = _validate_cal_pair(calibration) if calibration is not None else None
        self.calibration_by_mode = _validate_cal_by_mode(calibration_by_mode) if calibration_by_mode is not None else None

    def choose_widths(self, probs: np.ndarray, valid_mask: np.ndarray, metas: list[QueryRoutingMeta]) -> np.ndarray:
        """Return `int32 [B]` review widths (`width` on high-risk/forced-wide queries, else `short_width`)."""
        p_arr = np.asarray(probs, dtype=np.float64)
        v_arr = np.asarray(valid_mask, dtype=bool)
        bsz = len(metas)
        widths = np.empty(bsz, dtype=np.int32)
        pol = self.policy
        for i in range(bsz):
            vp = p_arr[i][v_arr[i]]
            if vp.size == 0:
                top, runner_up = 0.0, 0.0
            elif vp.size == 1:
                top, runner_up = float(vp[0]), 0.0
            else:
                top2 = np.partition(vp, -2)[-2:]
                runner_up, top = float(min(top2[0], top2[1])), float(max(top2[0], top2[1]))
            if metas[i].force_wide or runner_up >= pol.short_below:
                w = pol.width
            else:
                w = pol.short_width
            if not metas[i].force_wide and (
                (top > pol.bypass_top_above and runner_up < pol.short_below)
                or top < pol.bypass_nil_below
            ):
                w = 0
            widths[i] = w
        return widths

    def assemble_shortlist(
        self, cands_48: list[str], probs_row: np.ndarray, width: int, meta: QueryRoutingMeta,
        query_text: str, *, gen=None, parent_child_lookup=None,
        valid_mask_row: np.ndarray | None = None, seed: int = 1363,
    ) -> list[str]:
        """Assemble a deterministically shuffled shortlist retaining homonym twins and compound relatives."""
        p = np.asarray(probs_row[:len(cands_48)], dtype=np.float64)
        n = int(p.size)
        if n == 0 or width <= 0:
            return []
        eff_gen = gen if gen is not None else parent_child_lookup
        idx_by_id = getattr(eff_gen, "idx_by_id", None) if eff_gen is not None else None
        ror_ids_arr = getattr(eff_gen, "ror_ids", None) if eff_gen is not None else None
        active_ids = getattr(eff_gen, "active_ids", None) if eff_gen is not None else None
        withdrawn = getattr(eff_gen, "withdrawn", None) if eff_gen is not None else None
        pnorm_arr = getattr(eff_gen, "primary_norm_id", None) if eff_gen is not None else None
        v_mask = np.asarray(valid_mask_row[:n], dtype=bool) if valid_mask_row is not None else None

        def _resolve_slot(rid: str) -> tuple[int | None, str | None]:
            if not isinstance(idx_by_id, dict):
                return None, rid
            idx = idx_by_id.get(rid)
            rr = rid
            if idx is None and active_ids is not None and withdrawn is not None:
                rr = resolve_ror(rid, active_ids, withdrawn)
                idx = idx_by_id.get(rr) if rr else None
            if idx is None:
                return None, None
            canon = ror_ids_arr[idx] if (ror_ids_arr is not None and 0 <= idx < len(ror_ids_arr)) else rr
            return idx, canon

        raw_order = np.argsort(-p, kind="mergesort").tolist()
        order: list[int] = []
        seen_canon: set[str] = set()
        canon_by_slot: dict[int, str] = {}
        idx_by_slot: dict[int, int | None] = {}
        for slot in raw_order:
            if v_mask is not None and (slot >= v_mask.size or not v_mask[slot]):
                continue
            idx, canon = _resolve_slot(cands_48[slot])
            if canon is None or canon in seen_canon:
                continue
            seen_canon.add(canon)
            canon_by_slot[slot] = canon
            idx_by_slot[slot] = idx
            order.append(slot)
        if not order:
            return []

        k_keep = min(int(width), len(order))
        selected: list[int] = list(order[:k_keep])
        selected_set = set(selected)
        extra_keep = self.policy.extra_prob_keep
        for slot in order[k_keep:]:
            if p[slot] >= extra_keep:
                selected.append(slot)
                selected_set.add(slot)

        top0 = order[0]
        protected: set[int] = {top0} | {s for s in selected if p[s] >= extra_keep}

        g0 = meta.cand_group_ids[top0] if top0 < len(meta.cand_group_ids) else 0
        lin0 = meta.cand_lineage_ids[top0] if top0 < len(meta.cand_lineage_ids) else -1
        idx0 = idx_by_slot[top0]
        pnorm0 = int(pnorm_arr[idx0]) if (idx0 is not None and pnorm_arr is not None) else -1

        def _is_twin(slot: int) -> bool:
            if slot == top0:
                return False
            lin_s = meta.cand_lineage_ids[slot] if slot < len(meta.cand_lineage_ids) else -1
            if lin0 >= 0 and lin_s >= 0 and lin_s == lin0:
                return False
            g_s = meta.cand_group_ids[slot] if slot < len(meta.cand_group_ids) else 0
            if g0 > 0 and g_s == g0:
                return True
            if pnorm0 >= 0 and pnorm_arr is not None:
                idx_s = idx_by_slot[slot]
                if idx_s is not None and int(pnorm_arr[idx_s]) == pnorm0:
                    return True
            return False

        # Competitor-twin guarantee: keep at least 1 (or 2 when shortlist >= 6) distinct-lineage homonym twin.
        if g0 > 0 or pnorm0 >= 0:
            want_twins = 2 if len(selected) >= 6 else 1
            existing_twins: list[int] = []
            twin_lins: set[int] = {lin0} if lin0 >= 0 else set()
            for s in selected:
                if _is_twin(s):
                    lin_s = meta.cand_lineage_ids[s] if s < len(meta.cand_lineage_ids) else -1
                    if lin_s < 0 or lin_s not in twin_lins:
                        existing_twins.append(s)
                        if lin_s >= 0:
                            twin_lins.add(lin_s)
                        if len(existing_twins) >= want_twins:
                            break
            for s in existing_twins[:want_twins]:
                protected.add(s)
            need = want_twins - len(existing_twins)
            if need > 0:
                added = 0
                for slot in order:
                    if slot not in selected_set and _is_twin(slot):
                        lin_s = meta.cand_lineage_ids[slot] if slot < len(meta.cand_lineage_ids) else -1
                        if lin_s >= 0 and lin_s in twin_lins:
                            continue
                        if _swap_into_tail(selected, selected_set, protected, slot):
                            if lin_s >= 0:
                                twin_lins.add(lin_s)
                            added += 1
                            if added >= need:
                                break

        # Compound parent/child guarantee: keep highest-scoring grounded parent/child of top0.
        if meta.is_compound and eff_gen is not None and idx0 is not None:
            parent_of = getattr(eff_gen, "parent_idx_of", None)
            child_of = getattr(eff_gen, "child_idx_of", None)
            if parent_of is not None and child_of is not None:
                rel_idxs = set(parent_of[idx0]) | set(child_of[idx0])
                if rel_idxs:
                    has_rel = False
                    for s in selected:
                        idx_s = idx_by_slot[s]
                        if idx_s in rel_idxs and (s < len(meta.cand_lex_hit) and meta.cand_lex_hit[s]):
                            protected.add(s)
                            has_rel = True
                    if not has_rel:
                        for slot in order:
                            if slot in selected_set:
                                continue
                            if slot < len(meta.cand_lex_hit) and meta.cand_lex_hit[slot]:
                                idx_s = idx_by_slot[slot]
                                if idx_s in rel_idxs:
                                    _swap_into_tail(selected, selected_set, protected, slot)
                                    break

        return deterministic_shuffle_candidates([canon_by_slot[i] for i in selected], query_text, seed=seed)

    def save(self, path: str | os.PathLike, scorer_sha: str | os.PathLike, reviewer_sha: str | os.PathLike) -> Path:
        meta = {
            "schema": FAST_ROUTER_SCHEMA,
            "scorer": _resolve_sha(scorer_sha),
            "reviewer": _resolve_sha(reviewer_sha),
            "policy": json.dumps(asdict(self.policy), sort_keys=True),
        }
        if self.calibration is not None:
            meta["calibration"] = json.dumps(self.calibration, sort_keys=True)
        if self.calibration_by_mode is not None:
            meta["calibration_by_mode"] = json.dumps(self.calibration_by_mode, sort_keys=True)
        return _save_safetensors_atomic({}, path, meta)

    @classmethod
    def load(cls, path: str | os.PathLike, scorer_sha: str | os.PathLike | None = None, reviewer_sha: str | os.PathLike | None = None) -> FunderBenefitRouter:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
        if meta.get("schema") != FAST_ROUTER_SCHEMA:
            raise ValueError(f"incompatible router schema: {meta.get('schema')!r}")
        if scorer_sha is not None and meta.get("scorer") != _resolve_sha(scorer_sha):
            raise ValueError("router scorer hash mismatch")
        if reviewer_sha is not None and meta.get("reviewer") != _resolve_sha(reviewer_sha):
            raise ValueError("router reviewer hash mismatch")
        raw_pol = json.loads(meta.get("policy", "{}"))
        if not isinstance(raw_pol, dict) or not set(raw_pol).issubset(_POLICY_FIELDS):
            raise ValueError(f"invalid router policy fields: {raw_pol!r}")
        policy = FunderPolicy(**raw_pol)
        cal = _validate_cal_pair(json.loads(meta["calibration"])) if "calibration" in meta else None
        cal_mode = (
            _validate_cal_by_mode(json.loads(meta["calibration_by_mode"]))
            if "calibration_by_mode" in meta
            else None
        )
        return cls(policy=policy, calibration=cal, calibration_by_mode=cal_mode)


def _reviewer_dtype(name: str) -> torch.dtype:
    return torch.bfloat16 if name.startswith("enc.") else torch.float32


def _reviewer_metadata(set_model_dir: str | os.PathLike, scorer_sha: str | os.PathLike, *, file_hashes: dict[str, str] | None = None) -> dict[str, str]:
    folder = Path(set_model_dir)
    meta = {
        "schema": FAST_REVIEWER_SCHEMA,
        "scorer": _resolve_sha(scorer_sha, file_hashes),
        "encoder": _resolve_sha(folder / "model.safetensors", file_hashes),
        "head": _resolve_sha(folder / "head.safetensors", file_hashes),
    }
    for name in _REVIEWER_AUX_FILES:
        p = folder / name
        if p.is_file():
            meta[name] = _resolve_sha(p, file_hashes)
    return meta


def new_reviewer(teacher_matcher, *, freeze_embeddings: bool = True):
    """Clone a trainable fp32 `SetModel` from a `SetMatcher` or `SetModel`, optionally freezing `enc.embeddings`."""
    base_model = teacher_matcher.model if hasattr(teacher_matcher, "model") else teacher_matcher
    student = deepcopy(base_model)
    student.requires_grad_(True)
    if freeze_embeddings:
        emb = getattr(getattr(student, "enc", None), "embeddings", None)
        if emb is not None:
            emb.requires_grad_(False)
    student.float().train()
    return student


def save_reviewer(set_model, path: str | os.PathLike, set_model_dir: str | os.PathLike, scorer_sha: str | os.PathLike) -> Path:
    """Atomically save non-embedding reviewer weights (`enc.*` in bf16, `head.*` in fp32) with integrity hashes."""
    model = set_model.model if hasattr(set_model, "model") else set_model
    meta = _reviewer_metadata(set_model_dir, scorer_sha)
    weights = {
        name: p.detach().to(device="cpu", dtype=_reviewer_dtype(name)).contiguous()
        for name, p in model.named_parameters()
        if not name.startswith("enc.embeddings.")
    }
    return _save_safetensors_atomic(weights, path, meta)


@torch.no_grad()
def overlay_reviewer_in_place(
    set_matcher, reviewer_path: str | os.PathLike, *, set_model_dir: str | os.PathLike | None = None,
    scorer_sha: str | os.PathLike | None = None, calibration: dict[str, float] | None = None,
    calibration_by_mode: dict[str, dict[str, float]] | None = None, threshold: float = 0.5,
    file_hashes: dict[str, str] | None = None,
):
    """Validate and overlay `reviewer.safetensors` weights in place onto `set_matcher.model`, updating calibration."""
    model = set_matcher.model if hasattr(set_matcher, "model") else set_matcher
    with safe_open(str(reviewer_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        if meta.get("schema") != FAST_REVIEWER_SCHEMA:
            raise ValueError(f"incompatible reviewer schema: {meta.get('schema')!r}")
        if scorer_sha is not None and meta.get("scorer") != _resolve_sha(scorer_sha, file_hashes):
            raise ValueError("reviewer scorer hash mismatch")
        if set_model_dir is not None:
            expected_meta = _reviewer_metadata(set_model_dir, meta["scorer"], file_hashes=file_hashes)
            if meta != expected_meta:
                raise ValueError("reviewer checkpoint does not match base set_model_dir")

        expected = {name: p for name, p in model.named_parameters() if not name.startswith("enc.embeddings.")}
        if set(f.keys()) != set(expected.keys()):
            raise ValueError("reviewer weights do not match model parameter keys")
        loaded: dict[str, torch.Tensor] = {}
        for name, param in expected.items():
            tensor = f.get_tensor(name)
            if tensor.shape != param.shape or tensor.dtype != _reviewer_dtype(name):
                raise ValueError(f"reviewer tensor mismatch for {name}: got {tensor.shape}/{tensor.dtype}")
            loaded[name] = tensor

    for name, tensor in loaded.items():
        model.get_parameter(name).copy_(tensor)
    if hasattr(model, "head"):
        model.head.float()
    model.requires_grad_(False)
    model.eval()

    if hasattr(set_matcher, "cfg") and isinstance(set_matcher.cfg, dict):
        if calibration is not None:
            set_matcher.cfg["calibration"] = _validate_cal_pair(calibration)
        if calibration_by_mode is not None:
            set_matcher.cfg["calibration_by_mode"] = _validate_cal_by_mode(calibration_by_mode)
        elif calibration is not None:
            set_matcher.cfg.pop("calibration_by_mode", None)
        if threshold is not None:
            set_matcher.cfg["threshold"] = float(threshold)
    return set_matcher
