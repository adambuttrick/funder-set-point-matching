"""Query parsing, O(cap) permutation-equivariant Funder features, token interaction features, and ROR graph features."""
from __future__ import annotations

import math
import os
import re
import threading
from typing import NamedTuple

import numpy as np
import torch

from funder_set_point.candidates import (
    FunderCandidateGenerator, NIH_GRANT_IC_RE, UKRI_GRANT_RE, _ACR_DOT_RE, _ACR_TOKEN_RE,
    _COMPOUND_SPLIT_RE, _FUNDREF_INLINE_RE, _PAREN_RE, _ROR_INLINE_RE, _WORD_RE, segments,
)
from funder_set_point.data_loader import _is_blocked_fundref_aid
from funder_set_point.fast_encoder import dequantize_int8
from funder_set_point.hub_set_model import is_bare_mode1_query
from funder_set_point.records import normalize_fundref, resolve_ror
from funder_set_point.serialize import MODES

F_BASE, F_GRAPH = 48, 12
EX_MODE_OFFSET = 0
EX_TARGET_CHAR_FRAC = len(MODES)
EX_IS_COMPOUND = 6
EX_EXACT_NORM_FULL = 7
EX_EXACT_NORM_SEG = 8
EX_EXACT_NORM_LINEAGES = 9
EX_VARIANT_HIT = 10
EX_AMBIGUOUS_HIT = 11
EX_AMBIGUOUS_LINEAGES = 12
EX_ACR_CASE_HIT = 13
EX_ACR_LOWER_HIT = 14
EX_ACR_BUCKET_SIZE = 15
EX_IDF_COV = 16
EX_IDF_FULL = 17
EX_SCHEME_HIT = 18
EX_GRANT_IC_HIT = 19
EX_GRANT_UMBRELLA_HIT = 20
EX_INLINE_ID_HIT = 21
EX_WORK_AFFIL_ROR_HIT = 22
EX_CC_MATCH_WORK = 23
EX_CC_CONFLICT_WORK = 24
EX_PLACE_OR_STMT_HIT = 25
EX_SIBLING_HIT = 26
EX_IS_FUNDER_OR_GOV = 27
F_EXTRA = EX_IS_FUNDER_OR_GOV + 1
assert F_EXTRA == 28
F_TOTAL = F_BASE + F_GRAPH + F_EXTRA
F_POOLED, F_DENSE_RANK, F_DENSE_RR, F_LEX_RANK, F_LEX_RR, F_REC_EXACT_IDF = 0, 1, 2, 3, 4, 32
NIH_UMBRELLA_ROR, UKRI_UMBRELLA_ROR = "https://ror.org/01cwqze88", "https://ror.org/001aqnf71"

_SECTION_RE = re.compile(r"(?:^|\s)\[(TARGET|SIBLINGS|WORK|STATEMENT)\](?=\s|$)")
_SECTION_RANK = {"TARGET": 0, "SIBLINGS": 1, "WORK": 2, "STATEMENT": 3}
_TARGET_FIELD_RE = re.compile(r"\s+;\s+(?=(?:name|id|scheme|award|title):\s*)")
_WORK_FIELD_RE = re.compile(r"\s+;\s+(?=(?:cc|affil_ror|affil|lang|type|venue|title):\s*)")
_SIB_ID_RE = re.compile(r"(?:(?:ror|fundref|isni|grid|doi):[^\s,;|]+|10\.13039/[A-Za-z0-9._-]+|ror\.org/[0-9a-z]{9})", re.I)
_MODE_TO_IDX = {m: i for i, m in enumerate(MODES)}
_BIG_TIE_KEY = 1 << 60


ParsedQuery = NamedTuple("ParsedQuery", [
    ("mode", str), ("mode_idx", int), ("funder_name", str), ("schemes", tuple[str, ...]),
    ("awards", tuple[str, ...]), ("titles", tuple[str, ...]), ("target_str", str),
    ("sibling_ids", tuple[str, ...]), ("sibling_text", str), ("work_ccs", frozenset[str]),
    ("work_affil_rors", tuple[str, ...]), ("work_affil_text", str), ("work_venue", str),
    ("statement", str), ("target_char_frac", float),
])
QueryRoutingMeta = NamedTuple("QueryRoutingMeta", [
    ("force_wide", bool), ("is_bare_mode1", bool), ("is_compound", bool),
    ("cand_group_ids", tuple[int, ...]), ("cand_lineage_ids", tuple[int, ...]), ("cand_lex_hit", tuple[bool, ...]),
])


def _split_kv(section: str, field_re: re.Pattern[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in field_re.split(section.strip()) if section else ():
        if ":" in part:
            k, v = part.split(":", 1)
            if (k := k.strip().lower()) and (v := v.strip()):
                out[k] = v
    return out


def _split_items(val: str, sep: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in val.split(sep) if x.strip()) if val else ()


def parse_serialized_query(query_text: str, mode: str | None = None) -> ParsedQuery:
    """Parse canonical `[TARGET]/[SIBLINGS]/[WORK]/[STATEMENT]` query text or a bare funder string."""
    s = str(query_text or "")
    found, max_rank = [], -1
    for m in _SECTION_RE.finditer(s):
        if (rank := _SECTION_RANK[m.group(1)]) > max_rank:
            found.append((m.group(1), m.start(), m.end()))
            max_rank = rank
    if not found:
        fn = " ".join(s.split())
        em = mode if mode in _MODE_TO_IDX else "funder_string"
        return ParsedQuery(em, _MODE_TO_IDX[em], fn, (), (), (), fn, (), "", frozenset(), (), "", "", "", 1.0 if fn else 0.0)

    sections, target_raw = {}, ""
    for i, (tag, start, end) in enumerate(found):
        nxt = found[i + 1][1] if i + 1 < len(found) else len(s)
        sections[tag] = s[end:nxt].strip()
        if tag == "TARGET":
            target_raw = s[start:nxt].strip()

    t_sec = sections.get("TARGET", "")
    tf = _split_kv(t_sec, _TARGET_FIELD_RE)
    fn = tf.get("name", "" if tf else t_sec)
    schemes, awards, titles = _split_items(tf.get("scheme", ""), ";"), _split_items(tf.get("award", ""), ","), _split_items(tf.get("title", ""), ";")
    target_str = " ; ".join(p for p in (fn, *schemes, *titles) if p)
    sib_text = sections.get("SIBLINGS", "")
    sib_ids = tuple(dict.fromkeys(
        t for t in (
            [tok for seg in sib_text.split(" | ") for tok in _split_items(_split_kv(seg, _TARGET_FIELD_RE).get("id", ""), ",")]
            + [m.strip().rstrip(".,;)") for m in _SIB_ID_RE.findall(sib_text)]
        ) if t
    )) if sib_text else ()
    wf = _split_kv(sections.get("WORK", ""), _WORK_FIELD_RE)
    work_ccs = frozenset(c.upper() for c in _split_items(wf.get("cc", ""), ",") if len(c) == 2 and c.isalpha())
    has_aw = any(k in tf for k in ("scheme", "award", "title", "id")) or any(tok in t_sec for tok in (" ; scheme:", " ; award:", " ; title:", " ; id:"))
    em = (
        mode if mode in _MODE_TO_IDX else
        "statement_and_assertions" if "STATEMENT" in sections else
        "work_metadata" if "WORK" in sections else
        "assertion_set" if "SIBLINGS" in sections else
        "funder_and_award" if has_aw else "funder_string"
    )
    return ParsedQuery(
        em, _MODE_TO_IDX[em], fn, schemes, awards, titles, target_str, sib_ids, sib_text, work_ccs,
        _split_items(wf.get("affil_ror", ""), ","), wf.get("affil", ""), wf.get("venue", ""),
        sections.get("STATEMENT", ""), len(target_raw) / max(1, len(s)),
    )


def _parse_id_entry(tok: str) -> dict[str, str]:
    low = tok.lower()
    for pfx in ("ror:", "fundref:", "isni:", "grid:", "doi:"):
        if low.startswith(pfx):
            return {"type": "fundref" if pfx == "doi:" else pfx[:-1], "id": tok[len(pfx):].strip(), "asserted_by": "publisher"}
    kind = "fundref" if "10.13039/" in low else ("ror" if "ror.org/" in low else "id")
    val = (tok if low.startswith("http") else f"https://{tok}") if kind == "ror" else tok
    return {"type": kind, "id": val, "asserted_by": "publisher"}


def reconstruct_sanitized_record(parsed: ParsedQuery) -> tuple[dict, int]:
    """Reconstruct a minimal sanitized `(record, 0)` from `ParsedQuery` for lexical candidate generation."""
    assertions = [{
        "assertion_idx": 0, "funder_name": parsed.funder_name, "asserted_funder_ids": [],
        "funding_scheme": list(parsed.schemes), "award_ids": list(parsed.awards),
        "award_title": list(parsed.titles), "ror_labels": {"status": "unassigned"}, "is_trainable_focal": True,
    }]
    for sib_i, seg in enumerate(parsed.sibling_text.split(" | ") if parsed.sibling_text else (), start=1):
        sf = _split_kv(seg, _TARGET_FIELD_RE)
        assertions.append({
            "assertion_idx": sib_i, "funder_name": sf.get("name", "" if sf else seg.strip()),
            "asserted_funder_ids": [_parse_id_entry(x) for x in _split_items(sf.get("id", ""), ",")],
            "funding_scheme": list(_split_items(sf.get("scheme", ""), ";")),
            "award_ids": list(_split_items(sf.get("award", ""), ",")),
            "award_title": list(_split_items(sf.get("title", ""), ";")),
            "ror_labels": {"status": "unassigned"}, "is_trainable_focal": False,
        })
    wc = {"affiliation_countries": sorted(parsed.work_ccs), "affiliation_rors": list(parsed.work_affil_rors),
          "affiliation_strings": list(_split_items(parsed.work_affil_text, " | ")), "venue": parsed.work_venue or None} if (
        parsed.work_ccs or parsed.work_affil_rors or parsed.work_affil_text or parsed.work_venue
        or parsed.mode in ("work_metadata", "statement_and_assertions")
    ) else None
    return {"record_id": None, "statement_language": None, "funding_statement": parsed.statement or None, "assertions": assertions, "work_context": wc}, 0


def _norm_str(gen: FunderCandidateGenerator, text: str) -> str:
    return " ".join(_WORD_RE.findall(gen.tok.fold(text).lower())) if text else ""


def _resolve_idx(gen: FunderCandidateGenerator, rid: str) -> int | None:
    if (idx := gen.idx_by_id.get(rid)) is not None:
        return idx
    rr = resolve_ror(rid, gen.active_ids, gen.withdrawn)
    return gen.idx_by_id.get(rr) if rr else None


def _max_variant_idf_cov(gen: FunderCandidateGenerator, idx: int, tok_ids: set[int]) -> float:
    if not tok_ids:
        return 0.0
    best = 0.0
    for vi in gen.rec_var_ids[int(gen.rec_var_offsets[idx]):int(gen.rec_var_offsets[idx + 1])].tolist():
        if (tot := float(gen.var_tot[vi])) <= 0.0:
            continue
        vs = int(gen.var_start[vi])
        cov = sum(float(gen.idf_of[t]) for t in gen.var_tok[vs:vs + int(gen.var_len[vi])].tolist() if t in tok_ids) / tot
        if cov > best:
            best = cov
            if best >= 0.9999:
                return 1.0
    return min(best, 1.0)


def _distinct_lineages(gen: FunderCandidateGenerator, idxs) -> int:
    return len({int(gen.lineage_comp_id[i]) for i in idxs}) if idxs else 0


def _normalize_blocked_fundrefs(blocked_fundrefs) -> frozenset[str]:
    if not blocked_fundrefs:
        return frozenset()
    out: set[str] = set()
    for raw in blocked_fundrefs:
        s = str(raw).strip()
        if s:
            out.add(s)
            if nf := normalize_fundref(s):
                out.add(nf)
    return frozenset(out)


def _looks_like_acronym(token: str) -> bool:
    return bool(token) and (
        sum(c.isupper() for c in token) >= 2
        or (token[0].isupper() and any(c.isdigit() for c in token))
    )


def _query_lookup_sets(
    gen: FunderCandidateGenerator,
    parsed: ParsedQuery,
    nv: str,
    blocked_fundrefs: frozenset[str] = frozenset(),
):
    ex_seg_lin: dict[int, int] = {}
    if parsed.target_str:
        for seg in dict.fromkeys(v for seg in segments(parsed.target_str) for v in ([seg, _PAREN_RE.sub("", seg).strip()] if "(" in seg else [seg]) if v):
            if (snv := _norm_str(gen, seg)) and snv != nv and (sns := gen.exact_norm.get(snv)):
                slin = _distinct_lineages(gen, sns)
                for idx_s in sns:
                    if slin > ex_seg_lin.get(idx_s, 0):
                        ex_seg_lin[idx_s] = slin

    funder_name = parsed.funder_name.strip()
    raw_acr = set(_ACR_TOKEN_RE.findall(funder_name)) if funder_name else set()
    raw_acr |= {p for t in list(raw_acr) if "-" in t for p in t.split("-") if len(p) >= 2}
    raw_acr |= {d.replace(".", "") for d in _ACR_DOT_RE.findall(funder_name)} if funder_name else set()
    single_token_name = len(funder_name.split()) == 1
    acr_case_sz, acr_low_sz, acr_multi_groups = {}, {}, []
    for w in sorted(raw_acr):
        if _looks_like_acronym(w) and w in gen.acr:
            bkt, dst = gen.acr[w], acr_case_sz
        elif single_token_name and 2 <= len(w) <= 10 and w.lower() in gen.acr_lower:
            bkt, dst = gen.acr_lower[w.lower()], acr_low_sz
        else:
            bkt, dst = None, None
        if bkt is not None and dst is not None:
            for i in bkt:
                dst[i] = max(dst.get(i, 0), len(bkt))
            if _distinct_lineages(gen, bkt) >= 2:
                acr_multi_groups.append(bkt)

    scheme_idxs = {i for sk in (nv, *(_norm_str(gen, sc) for sc in parsed.schemes)) if sk for rr in gen.scheme_to_rors.get(sk, ()) if (i := _resolve_idx(gen, rr)) is not None}
    grant_ic, grant_umb = set(), set()
    for aw in parsed.awards:
        if m_nih := NIH_GRANT_IC_RE.search(aw):
            if (iu := _resolve_idx(gen, NIH_UMBRELLA_ROR)) is not None:
                grant_umb.add(iu)
            if (ic_rr := gen.nih_ic_to_ror.get(m_nih.group(1).upper())) and ic_rr != NIH_UMBRELLA_ROR and (ii := _resolve_idx(gen, ic_rr)) is not None:
                grant_ic.add(ii)
        if m_ukri := UKRI_GRANT_RE.search(aw):
            if (iu := _resolve_idx(gen, UKRI_UMBRELLA_ROR)) is not None:
                grant_umb.add(iu)
            pref = m_ukri.group(1).upper()
            grant_ic.update(ii for ku, rru in gen.ukri_prefix_to_ror.items() if ku.startswith(pref) and rru != UKRI_UMBRELLA_ROR and (ii := _resolve_idx(gen, rru)) is not None)

    inline_idxs = set()
    if parsed.target_str:
        for m in _FUNDREF_INLINE_RE.findall(parsed.target_str):
            entry = {"type": "fundref", "id": m}
            if _is_blocked_fundref_aid(entry, blocked_fundrefs):
                continue
            inline_idxs.update(i for rr in gen._resolve_asserted_id(entry) if (i := _resolve_idx(gen, rr)) is not None)
        inline_idxs.update(i for m in _ROR_INLINE_RE.findall(parsed.target_str) if (i := _resolve_idx(gen, "https://" + m.lower())) is not None)

    sib_lin, sib_ccs = set(), set()
    for stok in parsed.sibling_ids:
        entry = _parse_id_entry(stok)
        if _is_blocked_fundref_aid(entry, blocked_fundrefs):
            continue
        for rr in gen._resolve_asserted_id(entry):
            if (si := _resolve_idx(gen, rr)) is not None:
                sib_lin.add(int(gen.lineage_comp_id[si]))
                sib_ccs |= gen.cc_of[si]
    return ex_seg_lin, acr_case_sz, acr_low_sz, acr_multi_groups, scheme_idxs, grant_ic, grant_umb, inline_idxs, sib_lin, sib_ccs


def extract_funder_features_batch(
    gen: FunderCandidateGenerator, query_texts: list[str], dense_top32_lists: list[list[str]],
    cands_48_lists: list[list[str]], modes: list[str | None] | None = None, *, cap: int = 48,
    blocked_fundrefs: frozenset[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[QueryRoutingMeta]]:
    """Extract O(cap) permutation-equivariant Funder features, ranks, and routing metadata."""
    bsz = len(query_texts)
    cand_indices = np.full((bsz, cap), -1, dtype=np.int64)
    dense_ranks = np.full((bsz, cap), 32, dtype=np.int32)
    lex_ranks = np.full((bsz, cap), cap, dtype=np.int32)
    extra_feats = np.zeros((bsz, cap, F_EXTRA), dtype=np.float32)
    metas: list[QueryRoutingMeta] = []
    if bsz == 0:
        return cand_indices, dense_ranks, lex_ranks, extra_feats, metas

    lin_arr, pnorm_arr, vocab = gen.lineage_comp_id, gen.primary_norm_id, gen.vocab
    mode_seq = modes if modes is not None else [None] * bsz
    eff_blocked = _normalize_blocked_fundrefs(
        getattr(gen, "blocked_fundrefs", frozenset()) if blocked_fundrefs is None else blocked_fundrefs
    )

    for b, (q_text, d_list, c_list, mode_in) in enumerate(zip(query_texts, dense_top32_lists, cands_48_lists, mode_seq, strict=True)):
        parsed = parse_serialized_query(q_text, mode=mode_in)
        is_compound = bool(_COMPOUND_SPLIT_RE.search(parsed.funder_name)) if parsed.funder_name else False
        nv = _norm_str(gen, parsed.funder_name)
        dense_rank_by_idx: dict[int, int] = {}
        for r_pos, drid in enumerate(d_list[:32]):
            if (d_idx := _resolve_idx(gen, drid)) is not None and d_idx not in dense_rank_by_idx:
                dense_rank_by_idx[d_idx] = r_pos

        ex_full_ns = tuple(gen.exact_norm.get(nv, ())) if nv else ()
        ex_full_set, ex_full_lin = set(ex_full_ns), _distinct_lineages(gen, ex_full_ns)
        var_idxs = {i for r in gen.variant_to_rors.get(nv, ()) if (i := _resolve_idx(gen, r)) is not None} if nv else set()
        amb_ns = gen.ambiguous_name_rors.get(nv, ()) if nv else ()
        amb_set, amb_lin = set(amb_ns), _distinct_lineages(gen, amb_ns)
        ex_seg_lin, acr_case_sz, acr_low_sz, acr_multi_groups, scheme_idxs, grant_ic, grant_umb, inline_idxs, sib_lin, sib_ccs = _query_lookup_sets(
            gen, parsed, nv, eff_blocked
        )
        affil_idxs = {i for r in parsed.work_affil_rors if (i := _resolve_idx(gen, r)) is not None}
        target_toks = {vocab[w] for w in gen.tok.tokens(parsed.target_str) if w in vocab} if parsed.target_str else set()
        stmt_toks = {vocab[w] for w in gen.tok.tokens(parsed.statement[:1200]) if w in vocab} if parsed.statement else set()
        place_blob = " ".join(gen.tok.fold(p).lower() for p in (parsed.target_str, parsed.work_affil_text, parsed.statement[:1200]) if p)

        pool_idxs, pnorm_lin = [], {}
        for c_i, rid in enumerate(c_list[:cap]):
            idx = _resolve_idx(gen, rid)
            pool_idxs.append(-1 if idx is None else idx)
            if idx is not None:
                cand_indices[b, c_i], dense_ranks[b, c_i] = idx, dense_rank_by_idx.get(idx, 32)
                if (pn := int(pnorm_arr[idx])) >= 0:
                    pnorm_lin.setdefault(pn, set()).add(int(lin_arr[idx]))

        pool_set = {i for i in pool_idxs if i >= 0}
        homonym_pnorms = {pn for pn, ls in pnorm_lin.items() if len(ls) >= 2}
        q_name_union = ex_full_set | amb_set | var_idxs
        q_name_multi, scheme_multi = _distinct_lineages(gen, q_name_union) >= 2, _distinct_lineages(gen, scheme_idxs) >= 2
        acr_force_wide = bool(acr_multi_groups) and (
            parsed.mode == "funder_string"
            or any(_distinct_lineages(gen, [i for i in bkt if i in pool_set]) >= 2 for bkt in acr_multi_groups)
        )
        force_wide = bool(
            parsed.mode == "statement_and_assertions" or is_compound or amb_set or ex_full_lin >= 2
            or _distinct_lineages(gen, var_idxs) >= 2 or acr_force_wide
            or (scheme_idxs and parsed.mode in ("funder_string", "funder_and_award")) or homonym_pnorms
        )

        lex_scored, grp_ids, lin_ids, lex_hits = [], [], [], []
        for c_i, idx in enumerate(pool_idxs):
            if idx < 0:
                grp_ids.append(0); lin_ids.append(-1); lex_hits.append(False)
                continue
            ex_full, ex_seg = float(idx in ex_full_set), float(idx in ex_seg_lin)
            ex_lin = ex_full_lin if ex_full else ex_seg_lin.get(idx, 0)
            var_h, amb_h = float(idx in var_idxs), float(idx in amb_set)
            ac_sz, al_sz = acr_case_sz.get(idx, 0), acr_low_sz.get(idx, 0)
            ac_h, al_h, acr_sz = float(ac_sz > 0), float(al_sz > 0), max(ac_sz, al_sz)
            idf_cov = _max_variant_idf_cov(gen, idx, target_toks)
            idf_full = float(idf_cov >= 0.999)
            sch_h, gic_h, gumb_h, inl_h, aff_h = float(idx in scheme_idxs), float(idx in grant_ic), float(idx in grant_umb), float(idx in inline_idxs), float(idx in affil_idxs)
            cc_c = gen.cc_of[idx]
            cc_match, cc_conf = float(bool(parsed.work_ccs and (cc_c & parsed.work_ccs))), float(bool(parsed.work_ccs and cc_c and not (cc_c & parsed.work_ccs)))
            place_h = bool(place_blob and any(pl in place_blob for pl in gen.places[idx]))
            stmt_h = (_max_variant_idf_cov(gen, idx, stmt_toks) >= 0.75) if stmt_toks else False
            sib_h = float(int(lin_arr[idx]) in sib_lin or bool(cc_c & sib_ccs))

            row = extra_feats[b, c_i]
            row[EX_MODE_OFFSET + parsed.mode_idx] = 1.0
            row[EX_TARGET_CHAR_FRAC] = parsed.target_char_frac
            row[EX_IS_COMPOUND] = float(is_compound)
            row[EX_EXACT_NORM_FULL] = ex_full
            row[EX_EXACT_NORM_SEG] = ex_seg
            row[EX_EXACT_NORM_LINEAGES] = math.log1p(ex_lin) if ex_lin else 0.0
            row[EX_VARIANT_HIT] = var_h
            row[EX_AMBIGUOUS_HIT] = amb_h
            row[EX_AMBIGUOUS_LINEAGES] = math.log1p(amb_lin) if amb_h else 0.0
            row[EX_ACR_CASE_HIT] = ac_h
            row[EX_ACR_LOWER_HIT] = al_h
            row[EX_ACR_BUCKET_SIZE] = math.log1p(acr_sz) if acr_sz else 0.0
            row[EX_IDF_COV] = idf_cov
            row[EX_IDF_FULL] = idf_full
            row[EX_SCHEME_HIT] = sch_h
            row[EX_GRANT_IC_HIT] = gic_h
            row[EX_GRANT_UMBRELLA_HIT] = gumb_h
            row[EX_INLINE_ID_HIT] = inl_h
            row[EX_WORK_AFFIL_ROR_HIT] = aff_h
            row[EX_CC_MATCH_WORK] = cc_match
            row[EX_CC_CONFLICT_WORK] = cc_conf
            row[EX_PLACE_OR_STMT_HIT] = float(place_h or stmt_h)
            row[EX_SIBLING_HIT] = sib_h
            row[EX_IS_FUNDER_OR_GOV] = float(gen.is_funder_or_gov[idx])

            lex_strength = (
                1.35 * ex_full + 1.15 * ex_seg * (1.0 - ex_full) + 1.30 * var_h + 1.25 * inl_h + 1.10 * gic_h
                + 0.95 * sch_h + 0.85 * ac_h + 0.65 * al_h * (1.0 - ac_h) + 0.55 * gumb_h
                + (idf_cov if idf_cov >= 0.5 else 0.0) + 0.25 * idf_full + 0.45 * aff_h + (0.30 if stmt_h else 0.0)
            )
            target_lex_hit = bool(
                ex_full or ex_seg or var_h or amb_h or ac_h or al_h
                or idf_cov >= 0.65 or sch_h or gic_h or inl_h
            )
            lex_hits.append(target_lex_hit)
            if lex_strength > 0.0:
                lex_scored.append((-round(lex_strength, 6), idx, c_i))
            gid = 1 if (q_name_multi and idx in q_name_union) else next((g_off for g_off, bkt in enumerate(acr_multi_groups, start=2) if idx in bkt), 0)
            if gid == 0 and scheme_multi and idx in scheme_idxs:
                gid = 500
            if gid == 0 and (pn := int(pnorm_arr[idx])) in homonym_pnorms:
                gid = 10000 + pn
            grp_ids.append(gid)
            lin_ids.append(int(lin_arr[idx]))

        lex_scored.sort(key=lambda item: (item[0], item[1]))
        for rank_i, (_, _, c_i) in enumerate(lex_scored):
            lex_ranks[b, c_i] = rank_i
        metas.append(QueryRoutingMeta(force_wide, is_bare_mode1_query(q_text), is_compound, tuple(grp_ids), tuple(lin_ids), tuple(lex_hits)))
    return cand_indices, dense_ranks, lex_ranks, extra_feats, metas


def _margin(values: torch.Tensor) -> torch.Tensor:
    if values.shape[-1] == 1:
        return torch.zeros_like(values)
    best, second = values.topk(2, dim=-1).values.split(1, dim=-1)
    return torch.where((second > -2) & (values > -2), values - torch.where(values == best, second, best), 0.0)


def _summaries(sim, exact, bigrams, valid, weights, count, total):
    mean, low, strong = sim.sum(-1) / count, sim.masked_fill(~valid, 2.0).amin(-1), sim >= 0.75
    overlap, matched, pairs = exact.sum(-1, dtype=torch.float32), weights * exact, (valid[..., 1:] & valid[..., :-1]).sum(-1, dtype=torch.float32)
    return [
        mean, (sim * weights).sum(-1) / total, low.masked_fill(low == 2.0, 0.0), ((sim * sim).sum(-1) / count - mean.square()).clamp_min(0.0),
        (sim >= 0.5).sum(-1, dtype=torch.float32) / count, strong.sum(-1, dtype=torch.float32) / count, (strong * weights).sum(-1) / total,
        overlap / count, matched.sum(-1) / total, matched.amax(-1), sim.masked_fill(exact, 0.0).sum(-1) / (count - overlap).clamp_min(1.0),
        bigrams.sum(-1, dtype=torch.float32) / pairs.clamp_min(1.0),
    ]


@torch.no_grad()
def interaction_features(
    qvec: torch.Tensor, qids: torch.Tensor, rvec: torch.Tensor, rids: torch.Tensor, index: torch.Tensor,
    scores: torch.Tensor, ranks: torch.Tensor, lex: torch.Tensor, idf: torch.Tensor,
    *, rvec_scale: torch.Tensor | None = None, dense_k: int = 32, lex_cap: int = 48,
) -> torch.Tensor:
    """Return `[B, C, 48]` float32 token-interaction features, strictly permutation-equivariant."""
    b, c = index.shape
    if not b or not c:
        return scores.new_zeros((b, c, F_BASE), dtype=torch.float32)
    t, s, valid, safe_idx = qids.shape[1], rids.shape[1], index >= 0, index.clamp_min(0).long()
    ix = safe_idx.reshape(-1)
    rid = rids.index_select(0, ix).reshape(b, c, s).masked_fill(~valid.unsqueeze(-1), -1)
    qmask, rmask = (qids >= 0).unsqueeze(1), rid >= 0
    qw, rw = idf[qids.clamp_min(0).long()].float().unsqueeze(1) * qmask, idf[rid.clamp_min(0).long()].float() * rmask
    qn, rn, qi, ri = qmask.sum(-1, dtype=torch.float32), rmask.sum(-1, dtype=torch.float32), qw.sum(-1), rw.sum(-1)

    pooled = scores.float().masked_fill(~valid, -2.0)
    gap = _margin(pooled)
    mean = pooled.masked_fill(~valid, 0.0).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
    ranks_i, lex_i, ranks_f, lex_f = ranks.long(), lex.long(), ranks.float(), lex.float()
    features = [
        pooled, ranks_f, (ranks_f < dense_k) / (1.0 + ranks_f), lex_f, (lex_f < lex_cap) / (1.0 + lex_f),
        gap, pooled - mean, gap.amax(1, keepdim=True).expand_as(pooled), qn.expand_as(pooled), rn, qi.expand_as(pooled), ri,
    ]
    qn, rn, qi, ri = qn.clamp_min(1.0), rn.clamp_min(1.0), qi.clamp_min(1e-8), ri.clamp_min(1e-8)

    records = rvec.index_select(0, ix)
    sc = (
        rvec_scale.index_select(0, ix)
        if rvec_scale is not None and rvec_scale.ndim >= 1 and rvec_scale.shape[0] == rvec.shape[0]
        else rvec_scale
    )
    records = dequantize_int8(records, sc, qvec.dtype)
    pairs = torch.bmm(qvec, records.reshape(b, c * s, -1).transpose(1, 2)).view(b, t, c, s)
    pairs.masked_fill_((~qmask).transpose(1, 2).unsqueeze(-1) | (~rmask).unsqueeze(1), -2.0)
    qmax, rmax = pairs.amax(-1).float(), pairs.amax(1).float()
    del pairs, records
    margin, peak = _margin(qmax).transpose(1, 2), qmax.amax(1)
    qsim, rsim = qmax.masked_fill(qmax == -2.0, 0.0).transpose(1, 2).contiguous(), rmax.masked_fill(rmax == -2.0, 0.0)

    exact = qids[:, :, None, None] == rid.masked_fill(~rmask, -2)[:, None]
    bigrams = exact[:, 1:, :, 1:] & exact[:, :-1, :, :-1]
    qhit, rhit, qbi, rbi = exact.any(-1).transpose(1, 2).contiguous(), exact.any(1), bigrams.any(-1).transpose(1, 2), bigrams.any(1)
    del exact, bigrams

    features.extend(_summaries(qsim, qhit, qbi, qmask, qw, qn, qi))
    features.extend(_summaries(rsim, rhit, rbi, rmask, rw, rn, ri))
    wins, best_margin, shared = margin > 0, margin.masked_fill(~qmask, -3.0).amax(-1), qhit.sum(1, keepdim=True, dtype=torch.float32)
    unique = qw * (qhit & (shared == 1))
    # Break pooled ties by (dense_rank, lex_rank, record_idx) for strict permutation equivariance.
    tie_key = ((lex_cap + 1) * ranks_i + lex_i) * (1 << 24) + safe_idx
    leader = tie_key.masked_fill((~valid) | (pooled != pooled.amax(1, keepdim=True)), _BIG_TIE_KEY).argmin(1)[:, None, None].expand(b, 1, t)
    features.extend([
        peak.masked_fill(peak == -2.0, 0.0), best_margin.masked_fill(best_margin == -3.0, 0.0),
        (qw * margin.clamp_min(0.0)).sum(-1) / qi, wins.sum(-1, dtype=torch.float32) / qn, (qw * wins).sum(-1) / qi,
        (qw * margin).sum(-1) / qi, unique.sum(-1) / qi, unique.amax(-1), (qhit * (qw / shared.clamp_min(1.0))).sum(-1) / qi,
        (qw * (qhit & ~qhit.gather(1, leader))).sum(-1) / qi, (qw * (qsim - qsim.gather(1, leader)).clamp_min(0.0)).sum(-1) / qi,
        (qw * (~qhit & (shared > 0))).sum(-1) / qi,
    ])
    return torch.stack(features, dim=-1).masked_fill_(~valid.unsqueeze(-1), 0.0)


_COMPILED_FEATS, _COMPILE_FAILED, _COMPILE_LOCK = None, False, threading.Lock()


def compiled_interaction_features(qvec, qids, rvec, rids, index, scores, ranks, lex, idf, *, rvec_scale=None, dense_k: int = 32, lex_cap: int = 48, compile_enabled: bool = True) -> torch.Tensor:
    global _COMPILED_FEATS, _COMPILE_FAILED
    if compile_enabled and not _COMPILE_FAILED and qvec.is_cuda and index.shape[0] >= 64 and index.shape[1] > 0 and not torch.is_grad_enabled() and os.environ.get("FUNDER_COMPILE_FEATURES", "0") == "1":
        try:
            with _COMPILE_LOCK:
                if _COMPILED_FEATS is None and not _COMPILE_FAILED:
                    _COMPILED_FEATS = torch.compile(interaction_features, dynamic=True)
            if _COMPILED_FEATS is not None:
                return _COMPILED_FEATS(qvec, qids, rvec, rids, index, scores, ranks, lex, idf, rvec_scale=rvec_scale, dense_k=dense_k, lex_cap=lex_cap)
        except Exception:
            with _COMPILE_LOCK:
                _COMPILE_FAILED, _COMPILED_FEATS = True, None
    return interaction_features(qvec, qids, rvec, rids, index, scores, ranks, lex, idf, rvec_scale=rvec_scale, dense_k=dense_k, lex_cap=lex_cap)


class RelationIndex:
    """Sparse ROR parent/child graph aligned with record order."""

    def __init__(self, records: list[dict], idx_by_id: dict[str, int], device, *, lex_cap: int = 48):
        self.lex_cap, self.stride = int(lex_cap), len(records) + 1
        edges: set[tuple[int, int]] = set()
        for i, rec in enumerate(records):
            rels = rec.get("relations") or {}
            pairs = (((k, x.get("id") if isinstance(x, dict) else x) for k in ("parent", "child") for x in (rels.get(k) or ()))
                     if isinstance(rels, dict) else ((x.get("type"), x.get("id")) for x in rels if isinstance(x, dict)) if isinstance(rels, list) else ())
            for kind, tid in pairs:
                if kind in ("parent", "child") and (other := idx_by_id.get(tid)) is not None and other != i:
                    edges.add((i + 1, other + 1) if kind == "parent" else (other + 1, i + 1))
        keys = np.array(sorted(c * self.stride + p for c, p in edges), dtype=np.int64)
        parents = np.bincount(keys // self.stride, minlength=self.stride) if len(keys) else np.zeros(self.stride, dtype=np.int64)
        children = np.bincount(keys % self.stride, minlength=self.stride) if len(keys) else np.zeros(self.stride, dtype=np.int64)
        self.degree = torch.from_numpy(np.log1p(np.column_stack([parents, children])).astype(np.float32)).to(device)
        self.keys = torch.from_numpy(np.append(keys, self.stride * self.stride)).to(device)

    def relation(self, index: torch.Tensor) -> torch.Tensor:
        if self.keys.numel() <= 1:
            return torch.zeros((*index.shape, index.shape[-1]), dtype=torch.int8, device=index.device)
        ix = index.long() + 1
        key = ix[:, :, None] * self.stride + ix[:, None, :]
        parent = (self.keys[torch.searchsorted(self.keys, key)] == key).to(torch.int8)
        return parent - parent.transpose(1, 2)

    @torch.no_grad()
    def features(self, index: torch.Tensor, features: torch.Tensor, *, lex_cap: int | None = None) -> torch.Tensor:
        if not index.numel() or self.keys.numel() <= 1:
            return features.new_zeros((*index.shape, F_GRAPH), dtype=torch.float32)
        eff_cap, rel, f = self.lex_cap if lex_cap is None else int(lex_cap), self.relation(index), features.float()
        score = f[:, None, :, F_POOLED]
        tie_key = (((eff_cap + 1) * f[..., F_DENSE_RANK].long() + f[..., F_LEX_RANK].long()) * (1 << 24) + index.clamp_min(0).long())[:, None, :]
        out = [self.degree[index.long() + 1]]
        for sign in (1, -1):
            linked = rel == sign
            count, best = linked.sum(-1, dtype=torch.float32), torch.where(linked, score, -2.0).amax(-1)
            col = torch.where(linked & (score == best.unsqueeze(-1)), tie_key, _BIG_TIE_KEY).argmin(-1)
            dense, lex = f[..., F_DENSE_RR].gather(1, col) - f[..., F_DENSE_RR], f[..., F_LEX_RR].gather(1, col) - f[..., F_LEX_RR]
            out.append(torch.stack([count, best, dense, lex, f[..., F_REC_EXACT_IDF].gather(1, col)], dim=-1).masked_fill_((count == 0).unsqueeze(-1), 0.0))
        return torch.cat(out, dim=-1).masked_fill_(~(index >= 0).unsqueeze(-1), 0.0)
