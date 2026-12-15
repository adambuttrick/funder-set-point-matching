"""Mode-isolated data loaders, compact ROR cards, and hard-negative mining for Stage 1 & Stage 2 training."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import re
from collections import defaultdict

from funder_set_point.annotate import load_blocked_fundref_ids
from funder_set_point.candidates import FunderCandidateGenerator
from funder_set_point.records import (
    default_root_dir,
    normalize_fundref,
    resolve_benchmark_path,
    resolve_lookup_path,
    resolve_ror,
)
from funder_set_point.serialize import (
    MODES,
    UPSTREAM_ID_ASSERTION_SOURCES,
    best_available_mode,
    serialize_query,
)
from funder_set_point.splits import cluster_records_by_work_identity

_SPLIT_FILE_MAP = {
    "train": ("train_works.jsonl.gz", "train_focal_assertions.jsonl.gz"),
    "val": ("val_works.jsonl.gz", "val_focal_assertions.jsonl.gz"),
    "test": ("test_works.jsonl.gz", "test_focal_assertions.jsonl.gz"),
    "unseen_organizations": ("unseen_organizations_works.jsonl.gz", "unseen_focal_assertions.jsonl.gz"),
}

_FUNDREF_AID_TYPES = frozenset({"fundref", "doi", "crossref funder id"})
_WORD_RE = re.compile(r"[^\W_]+")


def short_ror_id(ror_id: str) -> str:
    """Extract the 9-character lowercase ROR identifier code from a ROR URL or ID."""
    if not ror_id:
        return ""
    return str(ror_id).strip().rstrip("/").rsplit("/", 1)[-1].lower()


def load_all_blocked_fundref_ids(
    root_dir: str | None = None,
    records_dir: str | None = None,
    lookups_dir: str | None = None,
) -> frozenset[str]:
    """Load the complete set of blocked/conflated FundRef IDs for `root_dir`."""
    root = root_dir or default_root_dir()
    ror_dir = records_dir or os.path.join(root, "data", "ror_records")
    china_review = resolve_lookup_path(
        root,
        "china_provincial_nsf_ror_review.json",
        legacy_subdir="non_western_funders",
        lookups_dir=lookups_dir,
        records_dir=ror_dir,
    )
    return load_blocked_fundref_ids(
        china_review_json_path=china_review,
        fundref_to_ror_path=os.path.join(ror_dir, "fundref_to_ror.json"),
    )


def _is_blocked_fundref_aid(aid: dict, blocked_fundrefs: frozenset[str]) -> bool:
    if not blocked_fundrefs or not isinstance(aid, dict):
        return False
    kind = str(aid.get("type") or "").strip().lower()
    val = str(aid.get("id") or "").strip()
    if not val:
        return False
    if kind in _FUNDREF_AID_TYPES or "10.13039/" in val.lower():
        nf = normalize_fundref(val)
        return val in blocked_fundrefs or (bool(nf) and nf in blocked_fundrefs)
    return False


def _resolve_dedup_rors(ror_ids, active_ids: set[str], withdrawn: dict[str, str | None]) -> list[str]:
    out = []
    seen = set()
    for r in ror_ids or ():
        if not r:
            continue
        rr = r if r in active_ids else resolve_ror(r, active_ids, withdrawn)
        if rr and rr not in seen:
            seen.add(rr)
            out.append(rr)
    return out


def format_compact_ror_card(
    ror_row: dict,
    blocked_fundrefs: frozenset[str] = frozenset(),
    relation_cap: int = 5,
    max_other_names: int = 8,
) -> str:
    """Format a compact ROR v2.16 card front-loading identity fields (`name`, `acr`, `alt`) and lineage relations."""
    del blocked_fundrefs  # Raw FundRef IDs are omitted from cards; parameter retained for caller compatibility.
    name = str(ror_row.get("name") or "").strip()
    segs = [f"[{short_ror_id(ror_row['ror_id'])}] {name}"]

    acronyms: list[str] = []
    seen_acr: set[str] = set()
    for a in ror_row.get("acronyms") or []:
        val = str(a).strip() if a else ""
        if val and val.casefold() not in seen_acr:
            seen_acr.add(val.casefold())
            acronyms.append(val)
    if acronyms:
        segs.append(f"acr: {', '.join(acronyms[:6])}")

    other: list[str] = []
    seen_names = {name.casefold()} | seen_acr
    for x in ror_row.get("labels") or []:
        val = str(x.get("v") if isinstance(x, dict) else x or "").strip()
        if val and val.casefold() not in seen_names:
            seen_names.add(val.casefold())
            other.append(val)
    for x in ror_row.get("aliases") or []:
        val = str(x or "").strip()
        if val and val.casefold() not in seen_names:
            seen_names.add(val.casefold())
            other.append(val)
    if other and max_other_names > 0:
        segs.append(f"alt: {'; '.join(other[:max_other_names])}")

    place_strs = []
    for p in (ror_row.get("places") or [])[:2]:
        city_country = ", ".join(str(v).strip() for v in (p.get("city"), p.get("country")) if v and str(v).strip())
        cc = str(p.get("cc") or "").strip().upper()
        if city_country and cc:
            place_strs.append(f"{city_country} ({cc})")
        elif city_country:
            place_strs.append(city_country)
        elif cc:
            place_strs.append(f"({cc})")
    if place_strs:
        segs.append(f"loc: {'; '.join(place_strs)}")

    types = [str(t).strip() for t in (ror_row.get("types") or []) if t and str(t).strip()]
    status = ror_row.get("status") or "active"
    segs.append(f"type: {', '.join(types)} ({status})" if types else f"type: ({status})")

    rels = ror_row.get("relations") or {}
    lineage_caps = (
        ("parent", min(relation_cap, 3)),
        ("predecessor", min(relation_cap, 2)),
        ("successor", min(relation_cap, 2)),
    )
    for kind, rel_limit in lineage_caps:
        if rel_limit <= 0:
            continue
        items = rels.get(kind) or []
        if items:
            shown = "; ".join(f"{x['name']} ({short_ror_id(x['id'])})" for x in items[:rel_limit])
            more = f" (+{len(items) - rel_limit} more)" if len(items) > rel_limit else ""
            segs.append(f"{kind}: {shown}{more}")

    return " | ".join(segs)


def _sanitize_assertion(
    assertion: dict,
    *,
    is_focal: bool,
    mode: str,
    blocked_fundrefs: frozenset[str],
) -> dict:
    if mode == "funder_string":
        return {
            "assertion_idx": 0,
            "funder_name": assertion.get("funder_name"),
            "asserted_funder_ids": [],
            "funding_scheme": [],
            "award_ids": [],
            "award_title": [],
            "ror_labels": {"status": "unassigned"},
            "is_trainable_focal": bool(assertion.get("is_trainable_focal")),
        }

    if is_focal:
        kept_ids = []
    else:
        kept_ids = []
        for aid in assertion.get("asserted_funder_ids") or []:
            if not isinstance(aid, dict) or not aid.get("id"):
                continue
            src = str(aid.get("asserted_by") or "").strip().lower()
            if src not in UPSTREAM_ID_ASSERTION_SOURCES:
                continue
            if _is_blocked_fundref_aid(aid, blocked_fundrefs):
                continue
            kept_ids.append(dict(aid))

    return {
        "assertion_idx": 0 if mode == "funder_and_award" else assertion.get("assertion_idx"),
        "funder_name": assertion.get("funder_name"),
        "asserted_funder_ids": kept_ids,
        "funding_scheme": list(assertion.get("funding_scheme") or []),
        "award_ids": list(assertion.get("award_ids") or []),
        "award_title": list(assertion.get("award_title") or []),
        "ror_labels": {"status": "unassigned"},
        "is_trainable_focal": bool(assertion.get("is_trainable_focal")),
    }


def sanitize_record_for_mode(
    record: dict,
    focal_idx: int,
    mode: str,
    blocked_fundrefs: frozenset[str] = frozenset(),
) -> tuple[dict, int]:
    """Return a non-mutating copy of `record` strictly isolated to fields visible under `mode`."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode!r}")
    assertions = record.get("assertions") or []
    if not (0 <= focal_idx < len(assertions)):
        raise IndexError(f"focal_idx {focal_idx} out of range for {len(assertions)} assertions")

    if mode in ("funder_string", "funder_and_award"):
        new_assertions = [
            _sanitize_assertion(
                assertions[focal_idx],
                is_focal=True,
                mode=mode,
                blocked_fundrefs=blocked_fundrefs,
            )
        ]
        new_focal_idx = 0
    else:
        new_assertions = [
            _sanitize_assertion(
                a,
                is_focal=(j == focal_idx),
                mode=mode,
                blocked_fundrefs=blocked_fundrefs,
            )
            for j, a in enumerate(assertions)
        ]
        new_focal_idx = focal_idx

    raw_wc = record.get("work_context")
    if mode in ("work_metadata", "statement_and_assertions") and isinstance(raw_wc, dict):
        work_context = dict(raw_wc)
    else:
        work_context = None

    funding_statement = record.get("funding_statement") if mode == "statement_and_assertions" else None
    statement_language = record.get("statement_language") if mode == "statement_and_assertions" else None

    sanitized = {
        "record_id": record.get("record_id"),
        "source_track": record.get("source_track"),
        "source_name": record.get("source_name"),
        "license": record.get("license"),
        "work_ids": dict(record["work_ids"]) if isinstance(record.get("work_ids"), dict) else record.get("work_ids"),
        "statement_language": statement_language,
        "funding_statement": funding_statement,
        "assertions": new_assertions,
        "split_origin": record.get("split_origin"),
        "work_context": work_context,
    }
    return sanitized, new_focal_idx


def serialize_mode_query(
    record: dict,
    focal_idx: int,
    mode: str,
    blocked_fundrefs: frozenset[str] = frozenset(),
) -> str | None:
    """Sanitize `record` for `mode` and serialize `[TARGET]` / `[SIBLINGS]` / `[WORK]` / `[STATEMENT]`."""
    san_rec, san_idx = sanitize_record_for_mode(record, focal_idx, mode, blocked_fundrefs)
    return serialize_query(san_rec, san_idx, mode=mode, include_focal_ids=False)


def resolve_supervision_target(
    focal_entry: dict,
    mode: str,
    active_ids: set[str],
    withdrawn: dict[str, str | None],
) -> list[str]:
    """Resolve mode-appropriate gold ROR IDs from a focal assertion entry or `ror_labels` dict."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode!r}")

    if mode == "funder_string":
        target_only = focal_entry.get("ror_ids_target_only")
        raw_ids = target_only if target_only is not None else (focal_entry.get("named_ror_ids") or [])
    else:
        raw_ids = focal_entry.get("named_ror_ids") or []

    return _resolve_dedup_rors(raw_ids, active_ids, withdrawn)


def deterministic_shuffle_candidates(ror_ids: list[str], query_text: str, seed: int = 1363) -> list[str]:
    """Deduplicate `ror_ids` preserving initial order, then shuffle deterministically by `(seed, query_text)`."""
    out = list(dict.fromkeys(r for r in ror_ids if r))
    random.Random(f"{seed}:{query_text}").shuffle(out)
    return out


class _BlockedAwareResolver:
    """Picklable wrapper suppressing blocked FundRef IDs before delegating to `_resolve_asserted_id`."""

    def __init__(self, orig_resolve, blocked_fundrefs: frozenset[str]):
        self._orig_resolve = orig_resolve
        self._blocked_fundrefs = blocked_fundrefs

    def __call__(self, aid):
        if _is_blocked_fundref_aid(aid, self._blocked_fundrefs):
            return []
        return self._orig_resolve(aid)


class ModeIsolatedCandidateGenerator:
    """Mode-isolated wrapper around `FunderCandidateGenerator` with blocked-FundRef suppression."""

    def __init__(
        self,
        root_dir: str | None = None,
        blocked_fundrefs: frozenset[str] | None = None,
        records_dir: str | None = None,
        lookups_dir: str | None = None,
    ):
        self.root_dir = root_dir or default_root_dir()
        self.blocked_fundrefs = (
            blocked_fundrefs
            if blocked_fundrefs is not None
            else load_all_blocked_fundref_ids(
                self.root_dir,
                records_dir=records_dir,
                lookups_dir=lookups_dir,
            )
        )
        self.gen = FunderCandidateGenerator(
            root_dir=self.root_dir,
            records_dir=records_dir,
            lookups_dir=lookups_dir,
        )
        self.gen._resolve_asserted_id = _BlockedAwareResolver(
            self.gen._resolve_asserted_id, self.blocked_fundrefs
        )
        self.ror_by_id = self.gen.ror_by_id
        self.active_ids = self.gen.active_ids
        self.withdrawn = self.gen.withdrawn

    def has_tail_sources(self, san_rec: dict, san_idx: int, mode: str) -> bool:
        """Return True when `phase='tail'` could inspect statement, venue, or scheme candidates."""
        if san_rec.get("funding_statement"):
            return True
        if (san_rec.get("work_context") or {}).get("venue"):
            return True
        if mode in ("funder_and_award", "assertion_set", "work_metadata", "statement_and_assertions"):
            assertions = san_rec.get("assertions") or ()
            if 0 <= san_idx < len(assertions) and (assertions[san_idx].get("funding_scheme") or ()):
                return True
        return False

    def generate_lexical_and_heuristic_candidates(
        self,
        record: dict,
        focal_idx: int,
        mode: str,
        cap: int = 48,
        sanitized: tuple[dict, int] | None = None,
        exclude_resolved_ids: set[str] | frozenset[str] | None = None,
        needed_new: int | None = None,
        phase: str = "full",
        seed_ordered: list[str] | None = None,
    ) -> list[str]:
        """Generate up to `cap` mode-isolated candidate ROR IDs for `(record, focal_idx)`."""
        if phase not in ("full", "head", "tail"):
            raise ValueError(f"Unknown phase: {phase!r}")
        if cap <= 0 or (phase != "tail" and needed_new is not None and needed_new <= 0):
            return []
        san_rec, san_idx = (
            sanitized
            if sanitized is not None
            else sanitize_record_for_mode(record, focal_idx, mode, self.blocked_fundrefs)
        )
        out = self.gen.generate_candidate_ids(
            san_rec,
            san_idx,
            cap=cap,
            include_existing_label_hints=False,
            exclude_resolved_ids=exclude_resolved_ids,
            needed_new=needed_new,
            active_ids=self.active_ids,
            withdrawn_map=self.withdrawn,
            phase=phase,
            seed_ordered=seed_ordered,
        )
        if phase == "head":
            return out[:cap]

        if mode in ("funder_and_award", "assertion_set", "work_metadata", "statement_and_assertions") and len(out) < cap:
            seen = set(out)
            new_count = (
                len(out)
                if exclude_resolved_ids is None
                else sum(1 for r in out if r not in exclude_resolved_ids)
            )
            if needed_new is None or new_count < needed_new:
                active_ids = self.active_ids
                withdrawn = self.withdrawn
                for sch in san_rec["assertions"][san_idx].get("funding_scheme") or []:
                    nk = " ".join(_WORD_RE.findall(self.gen.tok.fold(sch).lower()))
                    for rid in self.gen.scheme_to_rors.get(nk, ()):
                        if len(out) >= cap or (needed_new is not None and new_count >= needed_new):
                            break
                        rr = rid if rid in active_ids else resolve_ror(rid, active_ids, withdrawn)
                        if rr and rr not in seen:
                            seen.add(rr)
                            out.append(rr)
                            if exclude_resolved_ids is None or rr not in exclude_resolved_ids:
                                new_count += 1
                    if len(out) >= cap or (needed_new is not None and new_count >= needed_new):
                        break

        return out[:cap]

    def merge_and_shuffle_candidates(
        self,
        record: dict,
        focal_idx: int,
        mode: str,
        dense_ror_ids=(),
        dense_k: int = 32,
        cap: int = 48,
        seed: int = 1363,
        shuffle: bool = True,
        query_text: str | None = None,
        sanitized: tuple[dict, int] | None = None,
        lex_ror_ids=None,
    ) -> tuple[list[str], str]:
        """Merge dense retriever hits and lexical/heuristic candidates, then optionally shuffle deterministically."""
        san_rec, san_idx = (
            sanitized
            if sanitized is not None
            else sanitize_record_for_mode(record, focal_idx, mode, self.blocked_fundrefs)
        )
        if query_text is None:
            query_text = serialize_query(san_rec, san_idx, mode=mode, include_focal_ids=False) or ""
        if cap <= 0:
            return [], query_text

        active_ids = self.active_ids
        withdrawn = self.withdrawn
        merged: list[str] = []
        seen: set[str] = set()
        dense_limit = min(max(0, dense_k), cap)
        for rid in dense_ror_ids or ():
            if len(merged) >= dense_limit:
                break
            if not rid:
                continue
            rr = rid if rid in active_ids else resolve_ror(rid, active_ids, withdrawn)
            if rr and rr not in seen:
                seen.add(rr)
                merged.append(rr)

        if len(merged) < cap:
            lex_cands = (
                lex_ror_ids
                if lex_ror_ids is not None
                else self.generate_lexical_and_heuristic_candidates(
                    san_rec,
                    san_idx,
                    mode,
                    cap=cap,
                    sanitized=(san_rec, san_idx),
                    exclude_resolved_ids=seen,
                    needed_new=cap - len(merged),
                )
            )
            for rid in lex_cands:
                if len(merged) >= cap:
                    break
                if not rid:
                    continue
                rr = rid if rid in active_ids else resolve_ror(rid, active_ids, withdrawn)
                if rr and rr not in seen:
                    seen.add(rr)
                    merged.append(rr)

        if mode in ("work_metadata", "statement_and_assertions"):
            raw_affil_rors = (san_rec.get("work_context") or {}).get("affiliation_rors") or []
            affil_rors = _resolve_dedup_rors(raw_affil_rors, self.active_ids, self.withdrawn)[: min(3, cap)]
            missing_affil = [rr for rr in affil_rors if rr not in seen]
            if missing_affil:
                affil_set = set(affil_rors)
                need_drop = max(0, len(merged) + len(missing_affil) - cap)
                if need_drop > 0:
                    kept: list[str] = []
                    for rr in reversed(merged):
                        if need_drop > 0 and rr not in affil_set:
                            need_drop -= 1
                            continue
                        kept.append(rr)
                    kept.reverse()
                    merged = kept
                for rr in missing_affil:
                    if len(merged) < cap and rr not in seen:
                        seen.add(rr)
                        merged.append(rr)

        if shuffle:
            merged = deterministic_shuffle_candidates(merged, query_text, seed=seed)
        return merged, query_text

    def mine_hard_negatives(
        self,
        record: dict,
        focal_idx: int,
        mode: str,
        gold_ror_ids,
        k: int = 12,
    ) -> list[str]:
        """Mine up to `k` mode-isolated hard negatives mixing relation neighbors, homonyms, and lexical confusers."""
        if k <= 0:
            return []
        san_rec, san_idx = sanitize_record_for_mode(record, focal_idx, mode, self.blocked_fundrefs)
        gold_resolved = _resolve_dedup_rors(gold_ror_ids, self.active_ids, self.withdrawn)
        gold_set = set(gold_ror_ids or ()) | set(gold_resolved)

        lex_cands = [
            r
            for r in self.generate_lexical_and_heuristic_candidates(
                san_rec, san_idx, mode, cap=48, sanitized=(san_rec, san_idx)
            )
            if r not in gold_set
        ]

        fname = san_rec["assertions"][san_idx].get("funder_name") or ""
        nv = " ".join(_WORD_RE.findall(self.gen.tok.fold(fname).lower()))
        homonym_cands = [
            r
            for r in _resolve_dedup_rors(self.gen.variant_to_rors.get(nv, ()), self.active_ids, self.withdrawn)
            if r not in gold_set
        ]

        rel_raw = []
        for g in gold_resolved:
            rrow = self.ror_by_id.get(g)
            if not rrow:
                continue
            rels = rrow.get("relations") or {}
            for kind in ("parent", "child", "related"):
                for item in rels.get(kind) or []:
                    if item.get("id"):
                        rel_raw.append(item["id"])
        rel_cands = [
            r
            for r in _resolve_dedup_rors(rel_raw, self.active_ids, self.withdrawn)
            if r not in gold_set
        ]

        out: list[str] = []
        seen: set[str] = set()

        def _try_add(rid: str) -> bool:
            if len(out) >= k or rid in seen:
                return False
            seen.add(rid)
            out.append(rid)
            return True

        rel_top = rel_cands[:3]
        hom_top = homonym_cands[:3]
        lex_idx = 0
        for idx in range(max(len(rel_top), len(hom_top))):
            if len(out) >= k:
                break
            if idx < len(rel_top):
                _try_add(rel_top[idx])
            if idx < len(hom_top):
                _try_add(hom_top[idx])
            while lex_idx < len(lex_cands) and lex_cands[lex_idx] in seen:
                lex_idx += 1
            if lex_idx < len(lex_cands):
                _try_add(lex_cands[lex_idx])
                lex_idx += 1

        for pool in (lex_cands, homonym_cands, rel_cands):
            for rid in pool:
                if len(out) >= k:
                    break
                _try_add(rid)
            if len(out) >= k:
                break

        return out[:k]


def load_split_bundle(
    root_dir: str,
    split_name: str,
    quarantined_keys: set[tuple[str, int]] | None = None,
) -> dict:
    """Load split works and trainable focal assertion entries, excluding quarantined and non-trainable rows."""
    if split_name not in _SPLIT_FILE_MAP:
        raise ValueError(f"Unknown split_name: {split_name!r}")
    works_fn, focal_fn = _SPLIT_FILE_MAP[split_name]
    splits_dir = os.path.join(root_dir, "data", "splits")

    works_by_id: dict[str, dict] = {}
    with gzip.open(os.path.join(splits_dir, works_fn), "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            works_by_id[rec["record_id"]] = rec

    qset = quarantined_keys or set()
    focal_entries: list[dict] = []
    with gzip.open(os.path.join(splits_dir, focal_fn), "rt", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            rid = entry["record_id"]
            aidx = entry["assertion_idx"]
            if (rid, aidx) in qset:
                continue
            work = works_by_id.get(rid)
            if work is None:
                continue
            assertions = work.get("assertions") or []
            if not (0 <= aidx < len(assertions)):
                continue
            assertion = assertions[aidx]
            if assertion.get("is_trainable_focal") is not True:
                continue
            if (assertion.get("ror_labels") or {}).get("status", "unassigned") == "unassigned":
                continue
            focal_entries.append(entry)

    return {
        "split": split_name,
        "works_by_id": works_by_id,
        "focal_entries": focal_entries,
    }


def assign_work_cluster_folds(
    works_by_id: dict[str, dict],
    focal_entries: list[dict],
    n_folds: int = 5,
    seed: str = "20261204",
) -> dict[tuple[str, int], int]:
    """Assign each indivisible composite work cluster deterministically to a balanced fold."""
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    if not focal_entries:
        return {}

    entries_by_rid: dict[str, list[dict]] = defaultdict(list)
    for entry in focal_entries:
        entries_by_rid[entry["record_id"]].append(entry)

    ref_rids = sorted(entries_by_rid)
    work_list = [works_by_id[rid] for rid in ref_rids]
    clusters = cluster_records_by_work_identity(work_list)

    cluster_infos = []
    for c_indices in clusters:
        c_rids = [ref_rids[i] for i in c_indices]
        canonical_id = min(c_rids)
        c_entries = [e for rid in c_rids for e in entries_by_rid[rid]]
        master_count = 0
        master_weight = 0.0
        total_weight = 0.0
        for e in c_entries:
            w = float(e.get("sample_weight", 0.0))
            total_weight += w
            origin = e.get("split_origin") or works_by_id[e["record_id"]].get("split_origin")
            if origin == "master_annotated":
                master_count += 1
                master_weight += w
        digest = hashlib.sha256(f"{seed}:{canonical_id}".encode("utf-8")).hexdigest()
        cluster_infos.append((
            -int(master_count > 0),
            -len(c_entries),
            digest,
            master_weight,
            total_weight,
            c_entries,
        ))

    cluster_infos.sort(key=lambda item: (item[0], item[1], item[2]))

    fold_master_weight = [0.0] * n_folds
    fold_supp_weight = [0.0] * n_folds
    fold_total_count = [0] * n_folds
    assignments: dict[tuple[str, int], int] = {}

    for neg_has_master, _, _, m_weight, t_weight, c_entries in cluster_infos:
        s_weight = t_weight - m_weight
        if neg_has_master < 0:
            best_fold = min(
                range(n_folds),
                key=lambda f: (fold_master_weight[f], fold_total_count[f], f),
            )
        else:
            best_fold = min(
                range(n_folds),
                key=lambda f: (fold_supp_weight[f], fold_total_count[f], f),
            )
        fold_master_weight[best_fold] += m_weight
        fold_supp_weight[best_fold] += s_weight
        fold_total_count[best_fold] += len(c_entries)
        for e in c_entries:
            assignments[(e["record_id"], e["assertion_idx"])] = best_fold

    return assignments


def load_benchmark_bundle(root_dir: str | None = None) -> list[dict]:
    """Load the ROR-v2.16-aligned Crossref benchmark wrapped as Mode-1 canonical records."""
    root = root_dir or default_root_dir()
    ror_dir = os.path.join(root, "data", "ror_records")
    with open(os.path.join(ror_dir, "withdrawn.json"), encoding="utf-8") as f:
        withdrawn = json.load(f)

    active_ids: set[str] = set()
    with gzip.open(os.path.join(ror_dir, "records.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            active_ids.add(row["ror_id"])

    bench_path = resolve_benchmark_path(root, "benchmark_v2_16_aligned.jsonl")
    out: list[dict] = []
    with open(bench_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            seq_no = int(row["seq_no"])
            gold_ror_ids = _resolve_dedup_rors(row.get("output_v2_16") or [], active_ids, withdrawn)
            record = {
                "record_id": f"bench_{seq_no}",
                "source_track": "benchmark",
                "source_name": "benchmark_v2_16_aligned",
                "license": None,
                "work_ids": {},
                "statement_language": None,
                "funding_statement": None,
                "assertions": [
                    {
                        "assertion_idx": 0,
                        "funder_name": row["input"],
                        "asserted_funder_ids": [],
                        "funding_scheme": [],
                        "award_ids": [],
                        "award_title": [],
                        "ror_labels": {"status": "unassigned"},
                        "is_trainable_focal": True,
                    }
                ],
                "split_origin": "benchmark",
                "work_context": None,
            }
            out.append({
                "seq_no": seq_no,
                "record": record,
                "focal_idx": 0,
                "gold_ror_ids": gold_ror_ids,
                "weight": float(row.get("weight", 0.0)),
                "num_occurrences": int(row.get("num_occurrences", 1)),
                "nil_class": row.get("nil_class"),
                "raw_row": row,
            })
    return out
