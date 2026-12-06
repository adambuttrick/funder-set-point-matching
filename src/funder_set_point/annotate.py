"""Alignment rules, grounding checks, blocked FundRef IDs, and homonym/bare-scheme loaders.

Loads canonical prompt assets from `src/funder_set_point/prompts/` and enforces one unified
annotation standard across `unassigned`, `silver_registry`, `funder_verified`, `award_verified`,
`nil_verified`, and `gold_human` records.
"""
import csv
import json
import math
import os
import re
import unicodedata
from collections import defaultdict

from funder_set_point.records import normalize_fundref

PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts")
STARTLUX_QUESTION_PATH = os.path.join(PROMPTS_DIR, "startlux_question.txt")

COMPOUND_SEP_RE = re.compile(
    r"(\||∣|;|/|\band\b|\bwith\b|\bthrough\b|\bunder\b|\bfunded\s+by\b|\by\s+por\b|\bund\b|\bet\b)",
    re.I,
)
FUNC_STOPWORDS = frozenset({
    "the", "of", "for", "and", "in", "on", "to", "at", "by", "de", "la", "el", "del", "da", "do",
    "dos", "das", "et", "du", "des", "und", "fur", "für", "van", "von", "a", "an", "le", "les",
})
MORPH_CANON = {
    "sciences": "science",
    "institutes": "institute",
    "universities": "university",
    "educational": "education",
    "departmental": "department",
    "programmes": "program",
    "programme": "program",
    "projects": "project",
    "funds": "fund",
    "centres": "center",
    "centre": "center",
    "centers": "center",
    "laboratories": "laboratory",
    "organisations": "organization",
    "organisation": "organization",
    "organizations": "organization",
    "fondation": "foundation",
    "fundacion": "foundation",
    "fundacao": "foundation",
    "stiftung": "foundation",
}
BARE_SCHEME_ACRONYMS = frozenset({
    "erdf", "esf", "feder", "fse", "labex", "equipex", "idex", "pnrr", "kakenhi",
})
GEO_GENERIC_WORDS = frozenset({
    "city", "state", "states", "province", "county", "district", "region", "prefecture",
    "north", "south", "east", "west", "central", "northern", "southern", "eastern", "western",
    "united", "republic", "kingdom", "federal", "islands", "island", "autonomous",
    "municipality", "municipal", "metropolitan", "national", "international",
})
CONFUSABLE_GEO_TOKENS = frozenset({
    "hebei", "hubei", "shanxi", "shaanxi", "henan", "hunan", "jiangsu", "jiangxi",
    "guangdong", "guangxi", "shandong", "liaoning", "jilin", "heilongjiang", "sichuan",
    "yunnan", "guizhou", "fujian", "zhejiang", "anhui", "hainan", "gansu", "qinghai",
    "ningxia", "xinjiang", "beijing", "tianjin", "shanghai", "chongqing",
    "austria", "australia", "sweden", "switzerland", "slovakia", "slovenia",
    "niger", "nigeria", "uruguay", "paraguay", "iran", "iraq", "georgia", "indiana", "india",
})
SUBENTITY_OR_TRUST_RE = re.compile(
    r"\b(program|programme|scheme|kakenhi|grant|stiftelsen|stiftelse|stiftung|fondation|"
    r"foundation|fund|fonds|fondo|trust|endowment|scholarship|fellowship|award|prize|"
    r"laboratory|lab|center|centre|centro|zentrum|institute|institut|instituto)\b",
    re.I,
)

# Misattributed / parent-conflated / scheme-conflated FundRef IDs surfaced in ROR v2.16 audit
EXTRA_BLOCKED_FUNDREFS = frozenset({
    "501100004826",  # Beijing Municipal NSF (conflated onto 034k14f91)
    "501100005089",  # Beijing Municipal NSF alt (conflated onto 034k14f91)
    "501100021171",  # Guangdong Basic & Applied Basic Research Foundation (conflated onto 00tjzgn92)
    "100007471",     # Applied Basic Research Foundation of Yunnan (wrongly on 030jhb479)
    "501100005146",  # Basic Research Programs of Sichuan (conflated onto MOST 027s68j25)
    "501100012226",  # Fundamental Research Funds for the Central Universities (scheme on MOF 02jnxpg76)
    "501100012429",  # Central Universities in China (conflated onto MOF 02jnxpg76)
    "501100018594",  # Central University Basic Research Fund of China (scheme on MOF 02jnxpg76)
    "501100013804",  # National University's Basic Research Foundation of China (scheme on MOF 02jnxpg76)
    "100007541",     # Agro-Industry R&D Special Fund of China (scheme on MOF 02jnxpg76)
    "501100007819",  # Shanxi Normal University (misplaced on Shaanxi Normal University 0170z8493)
    "501100008240",  # Department of Health of Hebei Province (misplaced on Hubei 018zra666)
    "501100019489",  # People's Government of Shanxi Province (misplaced on Shaanxi 03f546a26)
    "100016082",     # Jiangxi Province HRSS Dept (misplaced on Jiangsu HRSS Dept 02kv0wv09)
})


def _norm_text(s):
    if not s:
        return ""
    t = unicodedata.normalize("NFKC", str(s)).casefold()
    return " ".join(re.sub(r"[^\w]+", " ", t, flags=re.UNICODE).split())


def _fold_expand_text(s):
    """Accent-folded, abbreviation-expanded normalization preserving organizational head nouns."""
    if not s:
        return ""
    raw = str(s)
    raw = re.sub(r"\bU\.?\s*S\.?\s*A\.?\b", "United States", raw)
    raw = re.sub(r"\bU\.?\s*S\.?\b", "United States", raw)
    raw = re.sub(r"\bU\.?\s*K\.?\b", "United Kingdom", raw)
    folded = "".join(
        ch for ch in unicodedata.normalize("NFKD", raw) if not unicodedata.combining(ch)
    ).casefold()
    words = re.sub(r"[^\w]+", " ", folded, flags=re.UNICODE).split()
    return " ".join(MORPH_CANON.get(w, w) for w in words)


def load_startlux_question():
    with open(STARTLUX_QUESTION_PATH, encoding="utf-8") as f:
        return f.read().strip()


def load_blocked_fundref_ids(china_review_json_path=None, fundref_to_ror_path=None):
    blocked = set(EXTRA_BLOCKED_FUNDREFS)
    if china_review_json_path and os.path.exists(china_review_json_path):
        with open(china_review_json_path, encoding="utf-8") as f:
            rev = json.load(f)
        for item in rev.get("nsfc_01h0zpd94_fundref_cleanup_list") or []:
            if item.get("remove_from_01h0zpd94"):
                nf = normalize_fundref(item.get("fundref_id"))
                if nf:
                    blocked.add(nf)
    if fundref_to_ror_path and os.path.exists(fundref_to_ror_path):
        with open(fundref_to_ror_path, encoding="utf-8") as f:
            fr_map = json.load(f)
        for fid, rors in fr_map.items():
            if len(rors) > 1:
                blocked.add(normalize_fundref(fid))
    return frozenset(x for x in blocked if x)


def load_ambiguous_funder_names(ambiguous_json_path=None, ror_by_id=None, benchmark_jsonl_path=None):
    """Load normalized funder names/acronyms that map to >=2 independent ROR lineages."""
    out = set()
    comp_of = {}
    if ror_by_id:
        parent = {rid: rid for rid in ror_by_id}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for rid, row in ror_by_id.items():
            rels = row.get("relations") or {}
            for kind in ("parent", "child", "predecessor", "successor"):
                for item in rels.get(kind) or []:
                    tid = item.get("id")
                    if tid in parent:
                        ra, rb = find(rid), find(tid)
                        if ra != rb:
                            parent[rb] = ra
        comp_of = {rid: find(rid) for rid in ror_by_id}

        prim_comps = defaultdict(set)
        acr_comps = defaultdict(set)
        for rid, row in ror_by_id.items():
            if row.get("status") != "active":
                continue
            if "funder" not in (row.get("types") or ()) and not (row.get("fundref_ids") or ()):
                continue
            rname = str(row.get("name") or "")
            if re.search(r"\b(london|bonn|washington|tokyo|beijing|brussels|paris|strasbourg)\s*(?:office)?$", rname, re.I):
                continue
            cid = comp_of[rid]
            pn = _norm_text(rname)
            if pn:
                prim_comps[pn].add(cid)
            for ac in row.get("acronyms") or []:
                na = _norm_text(ac)
                if na:
                    acr_comps[na].add(cid)
        for nm, cids in prim_comps.items():
            if len(cids) >= 2:
                out.add(nm)
        for ac, cids in acr_comps.items():
            if len(cids) >= 2:
                out.add(ac)

    if ambiguous_json_path and os.path.exists(ambiguous_json_path):
        with open(ambiguous_json_path, encoding="utf-8") as f:
            data = json.load(f)
        for name, info in (data.get("ambiguous_names") or {}).items():
            rlist = info.get("distinct_ror_ids") or []
            if len(rlist) >= 2:
                if comp_of:
                    cids = {comp_of.get(r, r) for r in rlist}
                    if len(cids) < 2:
                        continue
                nn = _norm_text(name)
                if nn:
                    out.add(nn)

    if benchmark_jsonl_path and os.path.exists(benchmark_jsonl_path):
        with open(benchmark_jsonl_path, encoding="utf-8") as f:
            for line in f:
                b = json.loads(line)
                if b.get("nil_class") == "context_dependent_bare_homonym" or b.get("base_nil_class") == "context_dependent_bare_homonym":
                    nn = _norm_text(b.get("input"))
                    if nn:
                        out.add(nn)

    return frozenset(out)


def load_known_bare_schemes(classified_csv_path=None, ror_by_id=None):
    """Load normalized names of bare funding schemes (excluding standalone ROR organizations)."""
    active_primary_names = set()
    if ror_by_id:
        for row in ror_by_id.values():
            if row.get("status") == "active":
                active_primary_names.add(_fold_expand_text(row.get("name")))
    schemes = set(BARE_SCHEME_ACRONYMS)
    if classified_csv_path and os.path.exists(classified_csv_path):
        with open(classified_csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("classification") == "funding_scheme":
                    fn = _fold_expand_text(row.get("display_name"))
                    if fn and fn not in active_primary_names:
                        schemes.add(fn)
    return frozenset(schemes)


def load_verified_multilingual_aliases(classified_csv_path=None, ror_by_id=None):
    """Load single-ROR OpenAlex organizational alternate_titles (non-scheme, non-sub-entity, non-acronym)."""
    extra_by_ror = defaultdict(list)
    if not classified_csv_path or not os.path.exists(classified_csv_path):
        return {}
    valid = set(ror_by_id.keys()) if ror_by_id else None
    with open(classified_csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("classification") != "funder":
                continue
            rid = (row.get("ror_id") or "").strip()
            if not rid or (valid is not None and rid not in valid):
                continue
            rrow = ror_by_id.get(rid) if ror_by_id else None
            own_text = ""
            own_geo_toks = set()
            if rrow:
                own_names = [rrow["name"]] + [x["v"] for x in (rrow.get("labels") or [])] + list(rrow.get("aliases") or [])
                own_text = _fold_expand_text(" ".join(own_names))
                place_words = " ".join(
                    str(p.get(k) or "") for p in (rrow.get("places") or []) for k in ("city", "region", "country")
                )
                own_geo_toks = set(_fold_expand_text(own_text + " " + place_words).split()) & CONFUSABLE_GEO_TOKENS
                disp_geo_toks = set(_fold_expand_text(row.get("display_name") or "").split()) & CONFUSABLE_GEO_TOKENS
                if disp_geo_toks - own_geo_toks:
                    continue
            for alt in (row.get("alternate_titles") or "").split("|"):
                a = alt.strip()
                if len(a) < 8 or len(a.split()) < 2:
                    continue
                if re.search(r"\b(program|programme|scheme|kakenhi|grant|project|plan)\b", a, re.I):
                    continue
                if own_geo_toks and ((set(_fold_expand_text(a).split()) & CONFUSABLE_GEO_TOKENS) - own_geo_toks):
                    continue
                sub_hits = {m.group(1).lower() for m in SUBENTITY_OR_TRUST_RE.finditer(a)}
                if sub_hits and own_text:
                    own_hits = {m.group(1).lower() for m in SUBENTITY_OR_TRUST_RE.finditer(own_text)}

                    def _canon_kind(s):
                        if s in {"stiftelsen", "stiftelse", "stiftung", "fondation", "foundation", "fund", "fonds", "fondo", "trust", "endowment"}:
                            return "foundation_or_trust"
                        if s in {"center", "centre", "centro", "zentrum"}:
                            return "center"
                        if s in {"institute", "institut", "instituto"}:
                            return "institute"
                        if s in {"laboratory", "lab"}:
                            return "lab"
                        return s

                    if {_canon_kind(x) for x in sub_hits} - {_canon_kind(x) for x in own_hits}:
                        continue
                extra_by_ror[rid].append(a)
    return dict(extra_by_ror)


def build_exact_ror_name_index(ror_by_id):
    """Map normalized full organization names/labels/aliases (>=8 chars) to sets of ROR IDs."""
    idx = defaultdict(set)
    for rid, row in ror_by_id.items():
        for nm in [row["name"]] + [x["v"] for x in (row.get("labels") or [])] + list(row.get("aliases") or []):
            nn = _norm_text(nm)
            if len(nn) >= 8:
                idx[nn].add(rid)
    return dict(idx)


def format_candidate_card(ror_row, blocked_fundrefs=frozenset(), relation_cap=6):
    """Format one ROR v2.16 record card with explicit relation ROR IDs and cleaned FundRef IDs."""
    rid = ror_row["ror_id"]
    acrs = "; ".join(ror_row.get("acronyms") or [])
    other = [
        f"{x['v']} ({x['lang']})" if x.get("lang") else x["v"]
        for x in (ror_row.get("labels") or [])
    ] + list(ror_row.get("aliases") or [])
    places = "; ".join(
        ", ".join(v for v in (p.get("city"), p.get("region"), p.get("country"), p.get("cc")) if v)
        for p in (ror_row.get("places") or [])
    )
    types = ", ".join(ror_row.get("types") or [])
    status = ror_row.get("status") or "active"
    clean_frs = [f for f in (ror_row.get("fundref_ids") or []) if f not in blocked_fundrefs][:4]

    segs = [f"[{rid}] {ror_row['name']}"]
    if acrs:
        segs.append(f"acronyms: {acrs}")
    if other:
        segs.append(f"other_names: {'; '.join(other[:8])}")
    if places:
        segs.append(f"places: {places}")
    if types:
        segs.append(f"types: {types}")
    segs.append(f"status: {status}")
    if clean_frs:
        segs.append(f"fundref: {'; '.join(clean_frs)}")

    rels = ror_row.get("relations") or {}
    for kind in ("parent", "child", "related", "predecessor", "successor"):
        items = rels.get(kind) or []
        if items:
            shown = "; ".join(f"{x['name']} ({x['id']})" for x in items[:relation_cap])
            more = f" (+{len(items) - relation_cap} more)" if len(items) > relation_cap else ""
            segs.append(f"{kind}: {shown}{more}")
    return " | ".join(segs)


def validate_strong_annotation(resp, candidate_ids):
    """Validate structured response invariants against the candidate card pool."""
    errors = []
    cand_set = set(candidate_ids)
    req_keys = (
        "decision_class",
        "mentions",
        "ror_ids",
        "ror_ids_target_only",
        "missing_candidate_search_terms",
        "confidence",
        "rationale",
    )
    for k in req_keys:
        if k not in resp:
            errors.append(f"missing required field: {k}")
    if errors:
        return errors

    rors = resp["ror_ids"]
    rors_t = resp["ror_ids_target_only"]
    dclass = resp["decision_class"]
    miss = resp["missing_candidate_search_terms"]

    if len(rors) != len(set(rors)):
        errors.append("ror_ids contains duplicates")
    for r in rors:
        if r not in cand_set:
            errors.append(f"hallucinated ror_id not in candidate cards: {r}")
    for r in rors_t:
        if r not in cand_set:
            errors.append(f"hallucinated ror_ids_target_only not in candidate cards: {r}")

    if dclass == "positive_single" and len(rors) != 1:
        errors.append(f"positive_single requires len(ror_ids)==1, got {len(rors)}")
    elif dclass == "positive_multi" and len(rors) < 2:
        errors.append(f"positive_multi requires len(ror_ids)>=2, got {len(rors)}")
    elif dclass.startswith("nil_") and len(rors) != 0:
        errors.append(f"{dclass} requires ror_ids==[], got {rors}")
    elif dclass == "candidate_miss_suspect" and not miss:
        errors.append("candidate_miss_suspect requires non-empty missing_candidate_search_terms")
    if dclass != "candidate_miss_suspect" and miss:
        errors.append("missing_candidate_search_terms must be empty unless decision_class=='candidate_miss_suspect'")

    return errors


def _extract_ror_geo_tokens(ror_row):
    """Extract proper place/region/country tokens from `ror_row['places']` plus confusable geo names."""
    geo = set(CONFUSABLE_GEO_TOKENS)
    for p in ror_row.get("places") or []:
        for k in ("city", "region", "country"):
            val = p.get(k)
            if val:
                for w in _fold_expand_text(val).split():
                    if len(w) >= 4 and w not in GEO_GENERIC_WORDS and w not in FUNC_STOPWORDS:
                        geo.add(w)
    return geo


def is_ror_grounded_in_target(assertion, ror_row, extra_aliases=()):
    """Check whether [TARGET] (`funder_name`, `funding_scheme`, `award_title`) lexically grounds `ror_row`."""
    parts = [assertion.get("funder_name") or ""]
    parts.extend(assertion.get("funding_scheme") or [])
    parts.extend(assertion.get("award_title") or [])
    raw_target = " ; ".join(p for p in parts if p)
    norm_target = _fold_expand_text(raw_target)
    if not norm_target:
        return False

    for acr in ror_row.get("acronyms") or []:
        if len(acr) >= 2 and re.search(rf"(?<!\w){re.escape(acr)}(?!\w)", raw_target):
            return True
        na = _fold_expand_text(acr)
        if len(na) >= 3 and re.search(rf"(?<!\w){re.escape(na)}(?!\w)", norm_target):
            return True

    base_names = (
        [ror_row["name"]]
        + [x["v"] for x in (ror_row.get("labels") or [])]
        + list(ror_row.get("aliases") or [])
        + list(extra_aliases or ())
    )
    expanded_names = list(base_names)
    for nm in base_names:
        no_paren = re.sub(r"\s*\([^)]*\)\s*$", "", str(nm)).strip()
        if len(no_paren) >= 4 and no_paren != nm:
            expanded_names.append(no_paren)
        no_us = re.sub(r"^(?:united\s+states|u\.?\s*s\.?|the)\s+", "", str(nm), flags=re.I).strip()
        if len(no_us.split()) >= 3 and no_us != nm:
            expanded_names.append(no_us)

    ror_geo_tokens = _extract_ror_geo_tokens(ror_row)
    target_tokens = set(norm_target.split())
    for nm in expanded_names:
        nn = _fold_expand_text(nm)
        if not nn:
            continue
        if f" {nn} " in f" {norm_target} ":
            return True
        if any("\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff" or "\uac00" <= ch <= "\ud7af" for ch in str(nm)):
            compact_nm = re.sub(r"\s+", "", str(nm))
            compact_tg = re.sub(r"\s+", "", raw_target)
            if len(compact_nm) >= 3 and compact_nm in compact_tg:
                return True
        req_toks = [t for t in nn.split() if len(t) >= 2 and t not in FUNC_STOPWORDS]
        if not req_toks:
            continue
        if any((t in ror_geo_tokens) and (t not in target_tokens) for t in req_toks):
            continue
        matched = sum(1 for t in req_toks if t in target_tokens)
        needed = len(req_toks) if len(req_toks) <= 3 else math.ceil(0.80 * len(req_toks))
        if matched >= needed:
            return True
    return False


def _explicit_phrase_or_acronym_in_text(raw_text, norm_text, ror_row):
    """Strict phrase/acronym check used to detect a second (parent/child) ROR explicitly named in [TARGET]."""
    for acr in ror_row.get("acronyms") or []:
        if len(acr) >= 2 and re.search(rf"(?<!\w){re.escape(acr)}(?!\w)", raw_text):
            return True
    all_names = [ror_row["name"]] + [x["v"] for x in (ror_row.get("labels") or [])] + list(ror_row.get("aliases") or [])
    for nm in all_names:
        nn = _norm_text(nm)
        if len(nn) >= 6 and re.search(rf"(?<!\w){re.escape(nn)}(?!\w)", norm_text):
            return True
        if any("\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff" or "\uac00" <= ch <= "\ud7af" for ch in nm):
            compact_nm = re.sub(r"\s+", "", nm)
            compact_tg = re.sub(r"\s+", "", raw_text)
            if len(compact_nm) >= 4 and compact_nm in compact_tg:
                return True
    return False


def _strip_ror_spans(fname, ror_row):
    """Remove the matched ROR's own official names/aliases/acronyms from `fname` before compound separator checks."""
    rem = _norm_text(fname)
    candidates = sorted(
        [ror_row["name"]] + [x["v"] for x in (ror_row.get("labels") or [])] + list(ror_row.get("aliases") or []),
        key=lambda x: len(x or ""),
        reverse=True,
    )
    for nm in candidates:
        nn = _norm_text(nm)
        if nn:
            rem = re.sub(rf"(?<!\w){re.escape(nn)}(?!\w)", " ", rem)
    for acr in ror_row.get("acronyms") or []:
        na = _norm_text(acr)
        if na:
            rem = re.sub(rf"(?<!\w){re.escape(na)}(?!\w)", " ", rem)
    return " ".join(rem.split())


def audit_alignment_status(
    assertion,
    ror_by_id,
    blocked_fundrefs=frozenset(),
    ambiguous_norm_names=frozenset(),
    known_bare_schemes=frozenset(),
    extra_aliases_by_ror=None,
    exact_ror_name_index=None,
):
    """Classify whether an assertion's existing label is aligned or must be re-annotated.

    Returns dict:
      {
        "action": "aligned_keep" | "reannotate_*",
        "reason": str,
        "mode1_nil_override": bool,
      }
    """
    lbl = assertion.get("ror_labels") or {}
    status = lbl.get("status") or "unassigned"
    fname = assertion.get("funder_name") or ""
    norm_fname = _norm_text(fname)
    folded_fname = _fold_expand_text(fname)
    mode1_nil_override = bool(norm_fname and norm_fname in ambiguous_norm_names)

    if status == "unassigned":
        return {"action": "reannotate_unassigned", "reason": "status is unassigned", "mode1_nil_override": mode1_nil_override}

    for aid in assertion.get("asserted_funder_ids") or []:
        if (aid.get("type") or "").lower() in ("fundref", "doi"):
            nf = normalize_fundref(aid.get("id"))
            if nf in blocked_fundrefs:
                return {
                    "action": "reannotate_blocked_fundref",
                    "reason": f"carries blocked/conflated FundRef {nf}",
                    "mode1_nil_override": mode1_nil_override,
                }

    if status == "nil_verified":
        return {"action": "aligned_keep", "reason": "verified NIL", "mode1_nil_override": True}

    if (
        folded_fname
        and folded_fname in known_bare_schemes
        and not (assertion.get("funding_scheme") or assertion.get("award_title"))
    ):
        return {
            "action": "reannotate_bare_scheme",
            "reason": f"funder_name '{fname}' is a bare funding scheme/program",
            "mode1_nil_override": True,
        }

    named_rors = lbl.get("named_ror_ids")
    award_rors = lbl.get("award_funder_ror_ids")

    if status == "award_verified" and not named_rors:
        return {
            "action": "reannotate_implied_award_only",
            "reason": "award_verified lacks explicit named_ror_ids (zero implied inference rule)",
            "mode1_nil_override": mode1_nil_override,
        }

    active_rors = named_rors if named_rors is not None else (award_rors or [])
    if not active_rors:
        return {"action": "reannotate_empty_positive", "reason": f"{status} has empty ROR list", "mode1_nil_override": mode1_nil_override}

    extra_aliases_by_ror = extra_aliases_by_ror or {}
    for ror_id in active_rors:
        rrow = ror_by_id.get(ror_id)
        if not rrow:
            return {"action": "reannotate_unknown_ror", "reason": f"unknown ROR {ror_id}", "mode1_nil_override": mode1_nil_override}
        if not is_ror_grounded_in_target(assertion, rrow, extra_aliases=extra_aliases_by_ror.get(ror_id, ())):
            return {
                "action": "reannotate_ungrounded_label",
                "reason": f"labeled ROR {ror_id} ({rrow['name']}) not lexically grounded in [TARGET]",
                "mode1_nil_override": mode1_nil_override,
            }

    if len(active_rors) == 1:
        rid0 = active_rors[0]
        rrow = ror_by_id[rid0]
        residual_norm = _strip_ror_spans(fname, rrow)
        if residual_norm:
            rels = rrow.get("relations") or {}
            neighbor_ids = set()
            for rel_kind in ("parent", "child", "related"):
                for rel_item in rels.get(rel_kind) or []:
                    nid = rel_item.get("id")
                    if nid:
                        neighbor_ids.add((rel_kind, nid))
                        nrow = ror_by_id.get(nid)
                        if nrow and rel_kind in ("parent", "child"):
                            for g_item in (nrow.get("relations") or {}).get(rel_kind) or []:
                                if g_item.get("id"):
                                    neighbor_ids.add((f"2hop_{rel_kind}", g_item["id"]))
            for rel_kind, nid in neighbor_ids:
                if nid == rid0:
                    continue
                rel_row = ror_by_id.get(nid)
                if rel_row and _explicit_phrase_or_acronym_in_text(fname, residual_norm, rel_row):
                    return {
                        "action": "reannotate_parent_child_pair",
                        "reason": f"[TARGET] also mentions {rel_kind} {nid} ({rel_row['name']})",
                        "mode1_nil_override": mode1_nil_override,
                    }
            if exact_ror_name_index and ("," in fname or " - " in fname or ":" in fname):
                for seg in re.split(r",|\s-\s|:", fname):
                    ns = _norm_text(seg)
                    if len(ns) >= 8 and ns in exact_ror_name_index and (exact_ror_name_index[ns] - {rid0}):
                        return {
                            "action": "reannotate_compound_single_id",
                            "reason": f"comma/dash segment '{seg.strip()}' matches another ROR organization",
                            "mode1_nil_override": mode1_nil_override,
                        }
            if ("|" in fname or "∣" in fname or ";" in fname) or COMPOUND_SEP_RE.search(residual_norm):
                return {
                    "action": "reannotate_compound_single_id",
                    "reason": "single ROR ID with residual text on compound/multi-part funder_name",
                    "mode1_nil_override": mode1_nil_override,
                }

    return {"action": "aligned_keep", "reason": "grounded and single-standard compliant", "mode1_nil_override": mode1_nil_override}
