"""Deterministic variable-context serialization for funder-to-ROR matching.

Supports five input regimes on a single canonical record:
  - Mode 1 ('funder_string'):            focal funder_name only
  - Mode 2 ('funder_and_award'):         focal funder_name + upstream asserted IDs + funding_scheme + award_ids + title
  - Mode 3 ('assertion_set'):            Mode 2 + sibling structured assertions on the same work
  - Mode 4 ('work_metadata'):            Mode 3 + work-level metadata (author affiliations/countries, venue, lang, type)
  - Mode 5 ('statement_and_assertions'): Mode 4 (or subset) + raw unstructured funding_statement

Anti-leakage guard: focal `[TARGET]` serialization includes `asserted_funder_ids` ONLY when `asserted_by` comes from an
upstream work metadata deposit (`publisher`, `crossref`, `datacite`, `author`, `depositor`, `zenodo`), stripping IDs
copied from target registries or post-hoc matchers (`openalex`, `nwo_api`, `snsf`, `funder_registry`, etc.).
"""

MODES = (
    "funder_string",
    "funder_and_award",
    "assertion_set",
    "work_metadata",
    "statement_and_assertions",
)
UPSTREAM_ID_ASSERTION_SOURCES = frozenset({
    "publisher",
    "crossref",
    "datacite",
    "author",
    "depositor",
    "zenodo",
    "crossref_publisher",
    "crossref_depositor",
})


def _clean_list(values, cap=None):
    if not values:
        return []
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


def format_asserted_ids(asserted_ids, upstream_only=True):
    if not asserted_ids:
        return []
    out = []
    for item in asserted_ids:
        if not item or not item.get("id"):
            continue
        src = (item.get("asserted_by") or "").strip().lower()
        if upstream_only and src not in UPSTREAM_ID_ASSERTION_SOURCES:
            continue
        kind = (item.get("type") or "id").strip()
        val = " ".join(str(item["id"]).split())
        tag = f"{kind}:{val}"
        if tag not in out:
            out.append(tag)
    return out


def format_assertion_fields(assertion, include_awards=True, include_ids=True, upstream_ids_only=True):
    parts = []
    name = " ".join(str(assertion.get("funder_name") or "").split())
    if name:
        parts.append(f"name: {name}")
    if include_ids:
        ids = format_asserted_ids(assertion.get("asserted_funder_ids"), upstream_only=upstream_ids_only)
        if ids:
            parts.append(f"id: {', '.join(ids)}")
    if include_awards:
        schemes = _clean_list(assertion.get("funding_scheme"))
        if schemes:
            parts.append(f"scheme: {'; '.join(schemes)}")
        awards = _clean_list(assertion.get("award_ids"))
        if awards:
            parts.append(f"award: {', '.join(awards)}")
        titles = _clean_list(assertion.get("award_title"))
        if titles:
            parts.append(f"title: {'; '.join(titles)}")
    return " ; ".join(parts)


def format_work_context(wc):
    if not wc or not isinstance(wc, dict):
        return None
    parts = []
    ccs = _clean_list(wc.get("affiliation_countries"), cap=8)
    if ccs:
        parts.append(f"cc: {', '.join(ccs)}")
    arors = _clean_list(wc.get("affiliation_rors"), cap=5)
    if arors:
        parts.append(f"affil_ror: {', '.join(arors)}")
    astrs = _clean_list(wc.get("affiliation_strings"), cap=3)
    if astrs:
        parts.append(f"affil: {' | '.join(astrs)}")
    lang = " ".join(str(wc.get("language") or "").split())
    if lang:
        parts.append(f"lang: {lang}")
    rtype = " ".join(str(wc.get("resource_type") or "").split())
    if rtype:
        parts.append(f"type: {rtype}")
    venue = " ".join(str(wc.get("venue") or "").split())
    if venue:
        parts.append(f"venue: {venue}")
    title = " ".join(str(wc.get("title") or "").split())
    if title:
        parts.append(f"title: {title[:160]}")
    return " ; ".join(parts) if parts else None


def best_available_mode(record, focal_idx=0):
    """Pick the richest available context mode for matching or evaluating a record."""
    if record.get("funding_statement"):
        return "statement_and_assertions"
    wc = record.get("work_context") or {}
    if any(
        wc.get(k)
        for k in ("affiliation_countries", "affiliation_rors", "affiliation_strings", "venue", "title", "language")
    ):
        return "work_metadata"
    assns = record.get("assertions") or []
    if len(assns) > 1:
        return "assertion_set"
    if assns:
        focal = assns[focal_idx] if 0 <= focal_idx < len(assns) else assns[0]
        if focal.get("award_ids") or focal.get("funding_scheme") or focal.get("award_title"):
            return "funder_and_award"
    return "funder_string"


def serialize_query(record, focal_idx, mode, include_focal_ids=False, allow_sibling_registry_ids=True):
    """Serialize one focal assertion of `record` under `mode`.

    By default (`include_focal_ids=False`), focal `[TARGET]` omits `asserted_funder_ids` so matched Crossref/DataCite
    records train and evaluate the true unmatched-funder task (no focal ROR or Funder Registry ID at inference time),
    while `[SIBLINGS]` retains co-funder IDs. Pass `include_focal_ids=True` for unmapped-FundRef, ISNI/GRID, or
    noisy-ID verification inputs.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode!r}")
    assertions = record.get("assertions") or []
    if not (0 <= focal_idx < len(assertions)):
        raise IndexError(f"focal_idx {focal_idx} out of range for {len(assertions)} assertions")

    focal = assertions[focal_idx]
    if mode == "funder_string":
        name = " ".join(str(focal.get("funder_name") or "").split())
        return f"[TARGET] name: {name}" if name else None

    target_str = format_assertion_fields(
        focal,
        include_awards=True,
        include_ids=include_focal_ids,
        upstream_ids_only=True,
    )
    sections = []
    if target_str:
        sections.append(f"[TARGET] {target_str}")

    if mode in ("assertion_set", "work_metadata", "statement_and_assertions") and len(assertions) > 1:
        sibs = []
        for idx, sib in enumerate(assertions):
            if idx == focal_idx:
                continue
            s = format_assertion_fields(
                sib,
                include_awards=True,
                include_ids=True,
                upstream_ids_only=not allow_sibling_registry_ids,
            )
            if s:
                sibs.append(s)
        if sibs:
            sections.append(f"[SIBLINGS] {' | '.join(sibs)}")

    if mode in ("work_metadata", "statement_and_assertions"):
        w_str = format_work_context(record.get("work_context"))
        if w_str:
            sections.append(f"[WORK] {w_str}")

    if mode == "statement_and_assertions":
        stmt = " ".join(str(record.get("funding_statement") or "").split())
        if stmt:
            sections.append(f"[STATEMENT] {stmt}")

    return " ".join(sections) if sections else None


def available_views(record, focal_idx):
    """Return {mode: serialized_text} for every distinct non-empty mode available on (record, focal_idx)."""
    out = {}
    seen_texts = set()
    for m in MODES:
        q = serialize_query(record, focal_idx, m)
        if q and q not in seen_texts:
            out[m] = q
            seen_texts.add(q)
    return out
