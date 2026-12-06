"""Leak-free ROR lineage-cluster and composite work-cluster split builder.

Implements the training/validation/test/unseen_organizations split invariants:
  1. Lineage-cluster holdout (`unseen_organizations`): Connected components of ROR v2.16 under
     `parent`, `child`, `predecessor`, and `successor` relations (restricted to self-contained
     components of size <= 40 and OpenAlex works < 100,000 so national umbrella ministries stay
     in seen splits) are deterministically sampled at ~12.5% of active RORs across volume, type,
     and vintage strata. Every work mentioning any unseen ROR ID in a positive assertion or
     resolved sibling ID routes exclusively to `unseen_organizations`, guaranteeing zero
     parent/child/successor card leakage into `train`.
  2. Composite work-cluster grouping: Union-Find across normalized `(doi, arxiv_id, pmid, pmcid,
     openalex_id, funding_statement >= 30 chars)` deduplicates matched-frame works and keeps
     multi-view works in the same split.
  3. Matched-frame quarantine & cap-per-ROR blending: Only aligned assertions become trainable
     focal targets; non-compliant assertions are quarantined (`is_trainable_focal = False`).
     Trainable matched-frame supplements are assigned explicit `sample_weight` so
     `master_annotated` and `matched_supplement` follow the configured training blend.
"""
import hashlib
import re
import unicodedata
from collections import defaultdict

from funder_set_point.records import normalize_fundref
from funder_set_point.serialize import MODES, serialize_query


def normalize_doi(raw):
    if not raw:
        return None
    s = str(raw).strip().lower()
    for pfx in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
        if s.startswith(pfx):
            s = s[len(pfx):].strip()
            break
    return s if s else None


def normalize_arxiv(raw):
    if not raw:
        return None
    s = str(raw).strip().lower()
    for pfx in ("https://arxiv.org/abs/", "http://arxiv.org/abs/", "arxiv:"):
        if s.startswith(pfx):
            s = s[len(pfx):].strip()
            break
    s = re.sub(r"v\d+$", "", s)
    return s if s else None


def normalize_openalex_work(raw):
    if not raw:
        return None
    s = str(raw).strip().rstrip("/").rsplit("/", 1)[-1].upper()
    return s if s.startswith("W") and len(s) > 2 else None


def normalize_statement_key(stmt):
    if not stmt:
        return None
    t = unicodedata.normalize("NFKC", str(stmt)).casefold()
    norm = " ".join(re.sub(r"[^\w]+", " ", t, flags=re.UNICODE).split())
    if len(norm) < 30:
        return None
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def extract_work_keys(record):
    """Extract composite deduplication keys for one canonical work record."""
    keys = []
    wids = record.get("work_ids") or {}
    doi = normalize_doi(wids.get("doi"))
    if doi:
        keys.append(f"doi:{doi}")
    arx = normalize_arxiv(wids.get("arxiv_id"))
    if arx:
        keys.append(f"arxiv:{arx}")
    pmid = str(wids.get("pmid") or "").strip()
    if pmid:
        keys.append(f"pmid:{pmid}")
    pmcid = str(wids.get("pmcid") or "").strip().upper()
    if pmcid:
        keys.append(f"pmcid:{pmcid}")
    oaid = normalize_openalex_work(wids.get("openalex_id"))
    if oaid:
        keys.append(f"oa:{oaid}")
    sk = normalize_statement_key(record.get("funding_statement"))
    if sk:
        keys.append(f"stmt:{sk}")
    return keys


def build_ror_lineage_components(ror_by_id):
    """Build Union-Find connected components across parent, child, predecessor, and successor."""
    parent = {rid: rid for rid in ror_by_id}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for rid, row in ror_by_id.items():
        rels = row.get("relations") or {}
        for kind in ("parent", "child", "predecessor", "successor"):
            for item in rels.get(kind) or []:
                tid = item.get("id")
                if tid in ror_by_id:
                    union(rid, tid)

    comp_of = {}
    members_of = defaultdict(list)
    for rid in sorted(ror_by_id):
        root = find(rid)
        comp_of[rid] = root
        members_of[root].append(rid)
    return comp_of, dict(members_of)


def select_unseen_ror_clusters(
    active_rors,
    ror_by_id,
    comp_of,
    members_of,
    oa_works_by_ror=None,
    created_year_by_ror=None,
    target_ror_fraction=0.125,
    max_cluster_size=40,
    max_cluster_works=100_000,
    seed="unseen_lineage",
):
    """Deterministically hold out self-contained ROR lineage clusters targeting `target_ror_fraction` of `active_rors`."""
    oa_works_by_ror = oa_works_by_ror or {}
    created_year_by_ror = created_year_by_ror or {}
    active_set = set(active_rors)

    active_clusters = sorted({comp_of[r] for r in active_set if r in comp_of})
    eligible_by_stratum = defaultdict(list)
    ineligible_clusters = []

    for cid in active_clusters:
        members = members_of[cid]
        if len(members) > max_cluster_size:
            ineligible_clusters.append((cid, "cluster_size_gt_max"))
            continue
        tot_w = sum(oa_works_by_ror.get(m, 0) for m in members)
        if tot_w >= max_cluster_works:
            ineligible_clusters.append((cid, "cluster_works_ge_max"))
            continue

        active_members = [m for m in members if m in active_set]
        if tot_w >= 10_000:
            w_bin = "head_10k_99k"
        elif tot_w >= 1_000:
            w_bin = "upper_torso"
        elif tot_w >= 100:
            w_bin = "lower_torso"
        elif tot_w >= 1:
            w_bin = "tail"
        else:
            w_bin = "zero_oa"

        lead = ror_by_id[active_members[0]]
        tset = set(lead.get("types") or [])
        if "company" in tset:
            t_bin = "company"
        elif "government" in tset:
            t_bin = "government"
        elif "education" in tset:
            t_bin = "education"
        elif "healthcare" in tset:
            t_bin = "healthcare"
        else:
            t_bin = "nonprofit_or_other"

        v_bin = "2026+" if any(created_year_by_ror.get(m, "") >= "2026" for m in active_members) else "pre_2026"
        h = hashlib.sha256(f"{seed}:{cid}".encode("utf-8")).hexdigest()
        eligible_by_stratum[(w_bin, t_bin, v_bin)].append((h, cid, len(active_members)))

    total_active_count = len(active_set)
    eligible_active_count = sum(
        cnt for items in eligible_by_stratum.values() for _, _, cnt in items
    )
    if eligible_active_count == 0:
        return set(), set()

    within_rate = min(0.95, (target_ror_fraction * total_active_count) / eligible_active_count)

    unseen_clusters = set()
    unseen_rors = set()
    for stratum, items in sorted(eligible_by_stratum.items()):
        items_sorted = sorted(items)
        stratum_active = sum(cnt for _, _, cnt in items_sorted)
        target_stratum = round(within_rate * stratum_active)
        acc = 0
        for _, cid, cnt in items_sorted:
            if acc >= target_stratum and target_stratum > 0:
                break
            if target_stratum == 0:
                continue
            unseen_clusters.add(cid)
            unseen_rors.update(members_of[cid])
            acc += cnt

    return unseen_rors, unseen_clusters


def cluster_records_by_work_identity(records):
    """Group `records` into indivisible work clusters via Union-Find over composite work keys."""
    n = len(records)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    first_by_key = {}
    for idx, rec in enumerate(records):
        for k in extract_work_keys(rec):
            prev = first_by_key.get(k)
            if prev is None:
                first_by_key[k] = idx
            else:
                union(idx, prev)

    clusters = defaultdict(list)
    for idx in range(n):
        clusters[find(idx)].append(idx)
    return list(clusters.values())


FUNDREF_OVERRIDES = {
    "501100004731": ["https://ror.org/04aqat463"],  # Zhejiang Provincial Natural Science Foundation
    "501100006410": ["https://ror.org/03q3s7962"],  # Huizhou University
}


def record_mentions_any_ror(record, ror_set, fundref_to_ror=None, isni_to_ror=None, grid_to_ror=None):
    """Return True if any assertion label or upstream sibling/focal ID on `record` touches `ror_set`."""
    if not ror_set:
        return False
    fundref_to_ror = fundref_to_ror or {}
    isni_to_ror = isni_to_ror or {}
    grid_to_ror = grid_to_ror or {}
    for a in record.get("assertions") or []:
        lbl = a.get("ror_labels") or {}
        for field in ("named_ror_ids", "ror_ids_target_only", "award_funder_ror_ids"):
            for r in lbl.get(field) or []:
                if r in ror_set:
                    return True
        for aid in a.get("asserted_funder_ids") or []:
            val = str(aid.get("id") or "").strip()
            kind = (aid.get("type") or "").lower()
            if kind == "ror" or "ror.org/" in val.lower():
                code = val.rstrip("/").rsplit("/", 1)[-1].lower()
                if f"https://ror.org/{code}" in ror_set:
                    return True
            elif kind in ("fundref", "doi") or "10.13039/" in val.lower():
                nf = normalize_fundref(val)
                targets = FUNDREF_OVERRIDES.get(nf) or fundref_to_ror.get(nf or "", ())
                for rr in targets:
                    if rr in ror_set:
                        return True
            elif kind == "isni":
                clean_isni = re.sub(r"[^0-9Xx]", "", val).upper()
                for rr in isni_to_ror.get(clean_isni, ()):
                    if rr in ror_set:
                        return True
            elif kind == "grid":
                for rr in grid_to_ror.get(val.lower(), ()):
                    if rr in ror_set:
                        return True
    return False


def supported_modes_for_assertion(record, focal_idx):
    """Return all non-degenerate variable-context modes available for `(record, focal_idx)`."""
    assertions = record.get("assertions") or []
    focal = assertions[focal_idx]
    out = []
    if (focal.get("funder_name") or "").strip():
        out.append("funder_string")
    if serialize_query(record, focal_idx, "funder_and_award", include_focal_ids=False):
        out.append("funder_and_award")
    if len(assertions) > 1:
        out.append("assertion_set")
    wc = record.get("work_context")
    if wc and any(wc.get(k) for k in ("affiliation_countries", "affiliation_rors", "affiliation_strings", "venue", "title")):
        out.append("work_metadata")
    if (record.get("funding_statement") or "").strip():
        out.append("statement_and_assertions")
    return [m for m in MODES if m in out]


def assign_blend_weights(focal_entries, master_share=0.55):
    """Assign normalized `sample_weight` so `master_annotated` sums to `master_share` and `matched_supplement` to `1 - master_share`."""
    master_items = [e for e in focal_entries if e["split_origin"] == "master_annotated"]
    supp_items = [e for e in focal_entries if e["split_origin"] == "matched_supplement"]

    if master_items and supp_items:
        w_m = master_share / len(master_items)
        w_s = (1.0 - master_share) / len(supp_items)
        for e in master_items:
            e["sample_weight"] = round(w_m, 10)
        for e in supp_items:
            e["sample_weight"] = round(w_s, 10)
    elif master_items:
        w_m = 1.0 / len(master_items)
        for e in master_items:
            e["sample_weight"] = round(w_m, 10)
    elif supp_items:
        w_s = 1.0 / len(supp_items)
        for e in supp_items:
            e["sample_weight"] = round(w_s, 10)
    return focal_entries


def verify_split_leakage_invariants(
    split_records_by_name,
    unseen_ror_ids,
    ror_by_id,
    fundref_to_ror=None,
    isni_to_ror=None,
    grid_to_ror=None,
):
    """Return list of invariant violation strings across `train`, `val`, `test`, and `unseen_organizations`."""
    errors = []

    key_owner = {}
    for sname, recs in split_records_by_name.items():
        for rec in recs:
            for k in extract_work_keys(rec):
                prev = key_owner.get(k)
                if prev is not None and prev != sname:
                    errors.append(f"work key {k} appears in both {prev} and {sname}")
                else:
                    key_owner[k] = sname

    lineage_neighbors_of_unseen = set(unseen_ror_ids)
    for ur in unseen_ror_ids:
        row = ror_by_id.get(ur)
        if not row:
            continue
        rels = row.get("relations") or {}
        for kind in ("parent", "child", "predecessor", "successor"):
            for item in rels.get(kind) or []:
                if item.get("id"):
                    lineage_neighbors_of_unseen.add(item["id"])

    for sname in ("train", "val", "test"):
        for rec in split_records_by_name.get(sname, ()):
            if record_mentions_any_ror(
                rec,
                lineage_neighbors_of_unseen,
                fundref_to_ror=fundref_to_ror,
                isni_to_ror=isni_to_ror,
                grid_to_ror=grid_to_ror,
            ):
                errors.append(f"record {rec.get('record_id')} in {sname} touches unseen ROR or lineage neighbor")
                if len(errors) >= 20:
                    return errors

    for sname, recs in split_records_by_name.items():
        for rec in recs:
            for a in rec.get("assertions") or []:
                if a.get("is_trainable_focal"):
                    lbl = a.get("ror_labels") or {}
                    if lbl.get("status") == "unassigned" or lbl.get("named_ror_ids") is None:
                        errors.append(f"trainable focal assertion on {rec.get('record_id')} in {sname} has unassigned label")
                        if len(errors) >= 20:
                            return errors

    return errors
