"""Stage 1 multi-signal ROR v2.16 candidate generator for annotation and retrieval merging.

Adapts the MIT-licensed numpy IDF + prefix-screened lexical & acronym index from
`ror-set-point-matching` (`src/ror_set_point/inference/lexical.py`, Copyright (c) 2026 OurResearch)
and augments it with funder-specific candidate signals:
  1. IDF-weighted lexical name/label/alias window search over [TARGET] (and [STATEMENT] spans).
  2. Case-sensitive + short-query case-folded acronym lookup, prioritized by [WORK]/[SIBLINGS] country and ROR funder/government type.
  3. Homonym & variant table lookup (`ambiguous_funder_names_ror.json`).
  4. Funding scheme & award-prefix lookup (`scheme_to_ror_candidates.json`, `nih_ic_to_ror.json`, `ukri_council_to_ror.json`).
  5. Upstream identifier hints (`fundref_to_ror.json`, `isni_to_ror.json`, `grid_to_ror.json`, plus Zhejiang `501100004731 -> 04aqat463` and Huizhou `501100006410 -> 03q3s7962` overrides).
  6. ROR relation expansion (`parent` and `child` of top hits) so hierarchical strings (`"NIEHS, NIH"`, `"HHS | NIH | NCI"`) always have every named level in the candidate pool.
"""
import gzip
import hashlib
import json
import math
import os
import re
import threading
import unicodedata
from collections import defaultdict

import numpy as np

from funder_set_point.records import (
    default_root_dir,
    normalize_fundref,
    resolve_lookup_path,
    resolve_ror,
)

FUNDREF_OVERRIDES = {
    "501100004731": ["https://ror.org/04aqat463"],  # Zhejiang Provincial Natural Science Foundation
    "501100006410": ["https://ror.org/03q3s7962"],  # Huizhou University
}

NIH_GRANT_IC_RE = re.compile(
    r"\b(?:\d[A-Z]\d{2}|[A-Z]\d{2}|[A-Z]{2}\d)[\s\-]*([A-Z]{2})\s*\d{5,6}\b"
)
UKRI_GRANT_RE = re.compile(r"\b(MR|EP|BB|NE|ES|AH|ST)/[A-Z0-9]+", re.I)

_UOX_STOPWORDS = frozenset({
    "of", "the", "and", "for", "in", "at", "de", "d", "du", "des",
    "di", "degli", "studi", "da", "do", "dos", "und",
})
_UOX_PATTERNS = (
    (re.compile(r"^university\s+of\s+(.+)$", re.I), "o"),
    (re.compile(r"^universite\s+(?:de\s+|d['’]\s*|du\s+|des\s+)(.+)$", re.I), "d"),
    (re.compile(r"^universidad\s+(?:de\s+|del\s+)(.+)$", re.I), "d"),
    (re.compile(r"^universidade\s+(?:de\s+|da\s+|do\s+|dos\s+)(.+)$", re.I), "d"),
    (re.compile(r"^universita\s+(?:degli\s+studi\s+di\s+|di\s+)(.+)$", re.I), "d"),
    (re.compile(r"^universitat\s+(.+)$", re.I), ""),
)
_WORD_RE = re.compile(r"[^\W_]+")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_SEG_SPLIT_RE = re.compile(r"[;,\n|∣/]|\s-\s")
_SEG_OF_RE = re.compile(r"\band\b|\bof\s+the\b|\bof\b", re.I)
_PAREN_RE = re.compile(r"\s*\([^)]*\)")
_ALPHA4_RE = re.compile(r"[a-z]{4,}")
_ALPHA_RE = re.compile(r"[a-z]+")
_SHORT_ACR_RE = re.compile(r"^[A-Za-z0-9\-]+$")
_ACR_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9&\-]{1,11}")
_ACR_DOT_RE = re.compile(r"\b(?:[A-Z]\.){2,8}")
_NON_ISNI_RE = re.compile(r"[^0-9Xx]")
_COMPOUND_SPLIT_RE = re.compile(r"\||∣|/|;|,|\band\b|&", re.I)
_UOX_WORD_RE = re.compile(r"\b[A-Za-z]{2,6}\b")
_UOX_DOT_RE = re.compile(r"\b(?:[A-Za-z]\.){2,6}")
_FUNDREF_INLINE_RE = re.compile(r"10\.13039/[A-Za-z0-9._-]+")
_ROR_INLINE_RE = re.compile(r"ror\.org/[0-9a-z]{9}", re.I)

_GENERIC_VENUE_TOKENS = frozenset({
    "zenodo", "figshare", "dryad", "dataverse", "mendeley", "crossref", "datacite",
    "journal", "data", "repo", "repository", "university", "press",
})

_BIT_FLAGS = np.uint64(1) << np.arange(64, dtype=np.uint64)

BIT_FUNDER = 1
BIT_GOV = 2
BIT_EDU = 4
BIT_HEALTH = 8
BIT_COMPANY = 16
BIT_NONPROFIT = 32
BIT_ACTIVE = 64


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))


class Tokenizer:
    """Folded, lowercased words with funder/affiliation abbreviation expansion and CJK character bigrams."""

    def __init__(self):
        self.abbr = {
            "univ": "university", "universidad": "university", "universidade": "university",
            "universite": "university", "universita": "university", "universitat": "university",
            "universitaet": "university", "universiteit": "university", "uniwersytet": "university",
            "inst": "institute", "institut": "institute", "instituto": "institute", "istituto": "institute",
            "dept": "department", "dep": "department", "depto": "department",
            "hosp": "hospital", "hop": "hospital", "hopital": "hospital",
            "natl": "national", "nat": "national", "nacional": "national", "nationale": "national",
            "nazionale": "national",
            "sci": "science", "sciences": "science", "technol": "technology", "tech": "technology",
            "lab": "laboratory", "labs": "laboratory", "laboratories": "laboratory",
            "ctr": "center", "cent": "center", "centre": "center", "centro": "center", "zentrum": "center",
            "res": "research", "med": "medical", "coll": "college", "sch": "school", "acad": "academy",
            "fac": "faculty", "engn": "engineering", "eng": "engineering", "agr": "agricultural",
            "fdn": "foundation", "found": "foundation", "fnd": "foundation", "stiftung": "foundation",
            "fondation": "foundation", "fundacion": "foundation", "fundacao": "foundation",
            "min": "ministry", "minist": "ministry", "ministerio": "ministry", "ministere": "ministry",
            "fed": "federal", "govt": "government", "gov": "government", "intl": "international",
            "int": "international", "assoc": "association", "soc": "society", "corp": "corporation",
            "comm": "commission", "counc": "council", "admin": "administration", "auth": "authority",
            "muni": "municipal", "municipality": "municipal",
            "labour": "labor", "programme": "program", "organisation": "organization", "defence": "defense",
            "st": "saint", "ste": "saint", "mt": "mount", "&": "and", "und": "and", "et": "and", "y": "and",
        }
        self.stop = {
            "of", "the", "and", "de", "la", "le", "les", "des", "du", "di", "del", "della", "der", "die",
            "das", "fur", "for", "in", "at", "da", "do", "dos", "e", "i", "a", "an", "en", "van", "von",
            "by", "with", "under", "from", "to", "on",
        }
        self.cjk = _CJK_RE
        self.fold_table = str.maketrans({
            "ı": "i", "ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D",
            "ß": "ss", "æ": "ae", "œ": "oe", "\u2019": "", "'": "", "`": "",
        })

    def fold(self, s):
        s = unicodedata.normalize("NFKD", str(s).translate(self.fold_table))
        return "".join(c for c in s if not unicodedata.combining(c))

    def tokens_from_low(self, low_s: str):
        s = low_s.replace("&", " and ")
        cjk_search = self.cjk.search
        abbr_get = self.abbr.get
        stop = self.stop
        merged = []
        for w in _WORD_RE.findall(s):
            is_single = len(w) == 1 and not cjk_search(w)
            if is_single and merged and merged[-1][1]:
                merged[-1] = (merged[-1][0] + w, True)
            else:
                merged.append((w, is_single))
        out = []
        for w, _ in merged:
            if cjk_search(w):
                chars = list(w)
                out += [x + y for x, y in zip(chars, chars[1:])] or chars
                continue
            w = abbr_get(w, w)
            if w in stop:
                continue
            if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
                w = w[:-1]
            out.append(w)
        return out

    def tokens(self, s):
        return self.tokens_from_low(self.fold(s).lower())


def segments(s):
    s_str = str(s)
    parts = [p for p in _SEG_SPLIT_RE.split(s_str) if p.strip()]
    wins = [s_str] + parts + [parts[i] + " " + parts[i + 1] for i in range(len(parts) - 1)]
    sub_of = [p.strip() for p in _SEG_OF_RE.split(s_str) if len(p.strip()) >= 4]
    wins += sub_of + [sub_of[i] + " of " + sub_of[i + 1] for i in range(len(sub_of) - 1)]
    return list(dict.fromkeys(w for w in wins if w.strip())) or [s_str]


def _ranges(start, length):
    end = np.cumsum(length)
    return np.arange(end[-1] if len(end) else 0) + np.repeat(start - (end - length), length)


class FunderCandidateGenerator:
    """High-recall Stage 1 candidate generator over all ROR v2.16 records."""

    def __init__(
        self,
        root_dir: str | None = None,
        records_dir: str | None = None,
        lookups_dir: str | None = None,
    ):
        self.root_dir = root_dir or default_root_dir()
        self.ror_dir = records_dir or os.path.join(self.root_dir, "data", "ror_records")
        self.lookups_dir = lookups_dir
        self.tok = Tokenizer()

        with open(os.path.join(self.ror_dir, "withdrawn.json"), encoding="utf-8") as f:
            self.withdrawn = json.load(f)
        with open(os.path.join(self.ror_dir, "fundref_to_ror.json"), encoding="utf-8") as f:
            self.fundref_to_ror = json.load(f)
        with open(os.path.join(self.ror_dir, "isni_to_ror.json"), encoding="utf-8") as f:
            self.isni_to_ror = json.load(f)
        with open(os.path.join(self.ror_dir, "grid_to_ror.json"), encoding="utf-8") as f:
            self.grid_to_ror = json.load(f)

        self.records = []
        self.ror_ids = []
        self.ror_by_id = {}
        self.idx_by_id = {}
        self.places = []
        self.cc_of = []
        self.is_funder_or_gov = []
        self.is_edu_or_funder = []
        self.name_alpha_tokens = []
        self.variants = []
        self.acr = defaultdict(set)
        self.acr_lower = defaultdict(set)
        self.exact_norm = defaultdict(list)
        synth_uox_lower: dict[str, list[str]] = defaultdict(list)
        seen_uox_pairs: set[tuple[str, str]] = set()
        primary_norm_vocab: dict[str, int] = {}
        primary_norm_ids: list[int] = []
        type_masks: list[int] = []
        vocab = {}

        with gzip.open(os.path.join(self.ror_dir, "records.jsonl.gz"), "rt", encoding="utf-8") as f:
            for n, line in enumerate(f):
                r = json.loads(line)
                rid = r["ror_id"]
                self.records.append(r)
                self.ror_ids.append(rid)
                self.ror_by_id[rid] = r
                self.idx_by_id[rid] = n
                place_vals = tuple(
                    dict.fromkeys(
                        self.tok.fold(p).lower()
                        for x in (r.get("places") or [])
                        for p in (x.get("city"), x.get("region"), x.get("country"))
                        if p
                    )
                )
                self.places.append(place_vals)
                self.cc_of.append(
                    frozenset((x.get("cc") or "").upper() for x in (r.get("places") or []) if x.get("cc"))
                )
                rtypes = {str(t).lower() for t in (r.get("types") or [])}
                self.is_funder_or_gov.append(bool(rtypes & {"funder", "government"}))
                self.is_edu_or_funder.append(bool(rtypes & {"education", "funder"}))
                type_masks.append(
                    (BIT_FUNDER if "funder" in rtypes else 0)
                    | (BIT_GOV if "government" in rtypes else 0)
                    | (BIT_EDU if "education" in rtypes else 0)
                    | (BIT_HEALTH if "healthcare" in rtypes else 0)
                    | (BIT_COMPANY if "company" in rtypes else 0)
                    | (BIT_NONPROFIT if "nonprofit" in rtypes else 0)
                    | (BIT_ACTIVE if (r.get("status") or "active").lower() == "active" else 0)
                )
                pnorm = " ".join(_WORD_RE.findall(self.tok.fold(r.get("name") or "").lower()))
                primary_norm_ids.append(primary_norm_vocab.setdefault(pnorm, len(primary_norm_vocab)) if pnorm else -1)

                names = list(
                    dict.fromkeys([r["name"]] + [x["v"] for x in (r.get("labels") or [])] + list(r.get("aliases") or []))
                )
                alpha_toks = set()
                for pv in place_vals:
                    alpha_toks.update(_ALPHA4_RE.findall(pv))
                for v in names:
                    clean_v = _PAREN_RE.sub("", str(v)).strip()
                    folded_v = self.tok.fold(clean_v).lower()
                    alpha_toks.update(_ALPHA4_RE.findall(folded_v))
                    stripped_v = _strip_accents(clean_v)
                    for pat, conn in _UOX_PATTERNS:
                        m = pat.match(stripped_v)
                        if not m:
                            continue
                        tail = _strip_accents(m.group(1)).lower()
                        tail_toks = [w for w in _ALPHA_RE.findall(tail) if w not in _UOX_STOPWORDS]
                        if not tail_toks:
                            continue
                        init = "".join(w[0] for w in tail_toks)
                        cands = [f"u{init}"]
                        if conn:
                            cands.append(f"u{conn}{init}")
                        for code in cands:
                            if 2 <= len(code) <= 6 and (code, rid) not in seen_uox_pairs:
                                seen_uox_pairs.add((code, rid))
                                synth_uox_lower[code].append(rid)
                self.name_alpha_tokens.append(frozenset(alpha_toks))

                for v in names + [_PAREN_RE.sub("", v) for v in names if "(" in v]:
                    low_v = self.tok.fold(v).lower()
                    nv = " ".join(_WORD_RE.findall(low_v))
                    if nv and n not in self.exact_norm[nv]:
                        self.exact_norm[nv].append(n)
                    t = tuple(dict.fromkeys(self.tok.tokens_from_low(low_v)))
                    if t:
                        self.variants.append((n, t))
                        for w in t:
                            vocab.setdefault(w, len(vocab))
                for x in set(r.get("acronyms") or []):
                    if len(x) >= 2:
                        self.acr[x].add(n)
                        self.acr_lower[x.lower()].add(n)

        self.synth_uox_lower: dict[str, list[str]] = dict(synth_uox_lower)
        self.active_ids = set(self.ror_by_id)
        self.primary_norm_id = np.array(primary_norm_ids, dtype=np.int32)
        self.type_mask = np.array(type_masks, dtype=np.uint16)
        self._build_lineage_indices()
        self.ambiguous_name_rors: dict[str, tuple[int, ...]] = {}
        self._tls = threading.local()
        self._build_screen_arrays(vocab)
        self._load_funder_tables()

    def _build_lineage_indices(self):
        n_recs = len(self.records)
        parent_sets: list[set[int]] = [set() for _ in range(n_recs)]
        child_sets: list[set[int]] = [set() for _ in range(n_recs)]
        uf = list(range(n_recs))

        def find(x: int) -> int:
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    uf[rb] = ra
                else:
                    uf[ra] = rb

        idx_get = self.idx_by_id.get
        for n, r in enumerate(self.records):
            rels = r.get("relations") or {}
            if isinstance(rels, dict):
                pairs = (
                    (k, item.get("id") if isinstance(item, dict) else item)
                    for k in ("parent", "child", "predecessor", "successor")
                    for item in (rels.get(k) or ())
                )
            elif isinstance(rels, list):
                pairs = ((item.get("type"), item.get("id")) for item in rels if isinstance(item, dict))
            else:
                pairs = ()
            for kind, tid in pairs:
                if kind not in ("parent", "child", "predecessor", "successor"):
                    continue
                m = idx_get(tid)
                if m is None or m == n:
                    continue
                union(n, m)
                if kind == "parent":
                    parent_sets[n].add(m)
                    child_sets[m].add(n)
                elif kind == "child":
                    child_sets[n].add(m)
                    parent_sets[m].add(n)

        self.parent_idx_of = [tuple(sorted(s)) for s in parent_sets]
        self.child_idx_of = [tuple(sorted(s)) for s in child_sets]
        self.lineage_comp_id = np.array([find(i) for i in range(n_recs)], dtype=np.int32)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_tls", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._tls = threading.local()

    def _build_screen_arrays(self, vocab):
        n = len(self.variants)
        tok = np.fromiter((vocab[w] for _, t in self.variants for w in t), np.int64)
        length = np.fromiter((len(t) for _, t in self.variants), np.int64, n)
        start = np.cumsum(length) - length
        df = np.bincount(tok, minlength=len(vocab))
        self.idf = {w: math.log(n / int(d)) for w, d in zip(vocab, df)}
        idf = np.fromiter(self.idf.values(), float, len(vocab))
        var = np.repeat(np.arange(n), length)
        w = idf[tok]
        tot = np.bincount(var, weights=w, minlength=n)
        cut = np.maximum(4.2, tot / 2) - 1e-6
        o = np.lexsort((-w, var))
        rank = np.arange(len(o)) - start[var]
        rest, done = np.empty(len(o)), np.zeros(n)
        for r in range(int(length.max(initial=0))):
            at = np.flatnonzero(rank == r)
            v = var[at]
            rest[at] = tot[v] - done[v]
            done[v] += w[o[at]]
        pre = rest >= cut[var]
        pt, pv = tok[o][pre], var[pre]
        self.vocab = vocab
        self.pre_var = pv[np.argsort(pt, kind="stable")].astype(np.int32)
        self.pre_start = np.concatenate([[0], np.cumsum(np.bincount(pt, minlength=len(vocab)))])
        self.var_tok, self.var_start, self.var_len = tok.astype(np.int32), start, length
        idf_get = self.idf.get
        # Use Python sum() rather than np.bincount so float64 tie-breaking matches search_text() bit-for-bit.
        self.var_tot = np.fromiter(
            (sum([idf_get(w, 0.0) for w in t]) for _, t in self.variants),
            np.float64,
            n,
        )
        self.df, self.idf_of, self.cut = df, idf, cut
        n_recs = len(self.records)
        self.var_rec = np.fromiter((rec_i for rec_i, _ in self.variants), np.int32, n)
        rec_counts = (
            np.bincount(self.var_rec, minlength=n_recs).astype(np.int32)
            if n
            else np.zeros(n_recs, dtype=np.int32)
        )
        self.rec_var_offsets = np.empty(n_recs + 1, dtype=np.int32)
        self.rec_var_offsets[0] = 0
        np.cumsum(rec_counts, out=self.rec_var_offsets[1:])
        self.rec_var_ids = np.argsort(self.var_rec, kind="stable").astype(np.int32) if n else np.empty(0, dtype=np.int32)

    def _lookup_path(self, filename: str, legacy_subdir: str) -> str:
        return resolve_lookup_path(
            self.root_dir,
            filename,
            legacy_subdir=legacy_subdir,
            lookups_dir=self.lookups_dir,
            records_dir=self.ror_dir,
        )

    def _load_funder_tables(self):
        self.variant_to_rors = defaultdict(list)
        self.ambiguous_name_rors = {}
        amb_p = self._lookup_path("ambiguous_funder_names_ror.json", "openalex_graph")
        if os.path.exists(amb_p):
            amb_map: dict[str, list[int]] = defaultdict(list)
            with open(amb_p, encoding="utf-8") as f:
                amb = json.load(f)
            for name, info in (amb.get("ambiguous_names") or {}).items():
                nv = " ".join(_WORD_RE.findall(self.tok.fold(name).lower()))
                is_short_acr = 2 <= len(name) <= 12 and bool(_SHORT_ACR_RE.match(name))
                for ror in info.get("distinct_ror_ids") or []:
                    rr = resolve_ror(ror, self.active_ids, self.withdrawn)
                    if rr and rr not in self.variant_to_rors[nv]:
                        self.variant_to_rors[nv].append(rr)
                    if rr:
                        n_idx = self.idx_by_id.get(rr)
                        if n_idx is not None:
                            if nv and n_idx not in amb_map[nv]:
                                amb_map[nv].append(n_idx)
                            if is_short_acr:
                                self.acr[name].add(n_idx)
                                self.acr_lower[name.lower()].add(n_idx)
            self.ambiguous_name_rors = {k: tuple(v) for k, v in amb_map.items()}

        oa_f_p = os.path.join(self.ror_dir, "openalex_funder_to_ror.json")
        if os.path.exists(oa_f_p):
            with open(oa_f_p, encoding="utf-8") as f:
                oa_f = json.load(f)
            for info in oa_f.values():
                if not isinstance(info, dict):
                    continue
                rr = resolve_ror(info.get("ror_id"), self.active_ids, self.withdrawn)
                nm = info.get("name")
                if rr and nm:
                    nv = " ".join(_WORD_RE.findall(self.tok.fold(nm).lower()))
                    if nv and rr not in self.variant_to_rors[nv]:
                        self.variant_to_rors[nv].append(rr)
                    if len(nm) <= 12 and _SHORT_ACR_RE.match(nm):
                        n_idx = self.idx_by_id.get(rr)
                        if n_idx is not None:
                            self.acr[nm].add(n_idx)
                            self.acr_lower[nm.lower()].add(n_idx)

        self.scheme_to_rors = defaultdict(list)
        sch_p = self._lookup_path("scheme_to_ror_candidates.json", "openalex_graph")
        if os.path.exists(sch_p):
            with open(sch_p, encoding="utf-8") as f:
                sch = json.load(f)
            entries = sch.get("schemes") if isinstance(sch, dict) else sch
            if isinstance(entries, dict):
                iterable = entries.items()
            elif isinstance(entries, list):
                iterable = ((x.get("scheme") or x.get("name"), x) for x in entries if isinstance(x, dict))
            else:
                iterable = ()
            for k, v in iterable:
                if not k:
                    continue
                nk = " ".join(_WORD_RE.findall(self.tok.fold(k).lower()))
                cands = v.get("ror_ids") or v.get("candidates") or [] if isinstance(v, dict) else v
                for c in cands[:6]:
                    rid = c.get("ror_id") if isinstance(c, dict) else c
                    rr = resolve_ror(rid, self.active_ids, self.withdrawn)
                    if rr and rr not in self.scheme_to_rors[nk]:
                        self.scheme_to_rors[nk].append(rr)

        self.nih_ic_to_ror = {}
        nih_p = self._lookup_path("nih_ic_to_ror.json", "direct_funders")
        if os.path.exists(nih_p):
            with open(nih_p, encoding="utf-8") as f:
                nih_d = json.load(f)
            items = nih_d.get("mappings") or nih_d.get("ics") or nih_d
            if isinstance(items, dict):
                for k, v in items.items():
                    rid = v.get("ror_id") if isinstance(v, dict) else v
                    rr = resolve_ror(rid, self.active_ids, self.withdrawn)
                    if rr:
                        self.nih_ic_to_ror[k.upper()] = rr
            elif isinstance(items, list):
                for v in items:
                    if isinstance(v, dict):
                        rr = resolve_ror(v.get("ror_id"), self.active_ids, self.withdrawn)
                        for k in (v.get("ic_code"), v.get("acronym"), v.get("two_letter_code")):
                            if k and rr:
                                self.nih_ic_to_ror[str(k).upper()] = rr

        self.ukri_prefix_to_ror = {}
        ukri_p = self._lookup_path("ukri_council_to_ror.json", "direct_funders")
        if os.path.exists(ukri_p):
            with open(ukri_p, encoding="utf-8") as f:
                ukri_d = json.load(f)
            items = ukri_d.get("councils") or ukri_d
            if isinstance(items, dict):
                for k, v in items.items():
                    rid = v.get("ror_id") if isinstance(v, dict) else v
                    rr = resolve_ror(rid, self.active_ids, self.withdrawn)
                    if rr:
                        self.ukri_prefix_to_ror[k.upper()] = rr
            elif isinstance(items, list):
                for v in items:
                    if isinstance(v, dict):
                        rr = resolve_ror(v.get("ror_id"), self.active_ids, self.withdrawn)
                        for k in (v.get("acronym"), v.get("grant_prefix")) + tuple(v.get("grant_prefixes") or []):
                            if k and rr:
                                self.ukri_prefix_to_ror[str(k).upper().rstrip("/")] = rr

    def _screen(self, wins, gather_df=25000):
        vocab = self.vocab
        ids = [[vocab[w] for w in T if w in vocab] for T in wins]
        u = np.fromiter((x for i in ids for x in i), np.int64)
        if not len(u):
            return {}
        j = np.repeat(np.arange(len(ids)), [len(i) for i in ids])
        num = self.pre_start[u + 1] - self.pre_start[u]
        v = self.pre_var[_ranges(self.pre_start[u], num)]
        if not len(v):
            return {}
        win = np.repeat(j, num)
        length = self.var_len[v]
        tok = self.var_tok[_ranges(self.var_start[v], length)]
        pair = np.repeat(np.arange(len(v)), length)
        if 1 <= len(wins) <= 64:
            tls = self._tls
            buf = getattr(tls, "window_bits", None)
            if buf is None or len(buf) != len(vocab):
                buf = np.zeros(len(vocab), dtype=np.uint64)
                tls.window_bits = buf
            flags = _BIT_FLAGS
            # Reset touched bits in finally so an interrupted call cannot poison later queries.
            try:
                np.bitwise_or.at(buf, u, flags[j])
                hit = (buf[tok] & flags[win[pair]]) != 0
            finally:
                buf[u] = 0
        else:
            keys = np.sort(j * len(vocab) + u)
            key = win[pair] * len(vocab) + tok
            hit = keys[np.minimum(np.searchsorted(keys, key), len(keys) - 1)] == key
        p, t = pair[hit], tok[hit]
        got = np.bincount(p, weights=self.idf_of[t], minlength=len(v))
        gathered = np.bincount(p, weights=self.df[t] <= gather_df, minlength=len(v)) > 0
        keep = gathered & (got >= self.cut[v])
        return dict.fromkeys(zip(win[keep].tolist(), v[keep].tolist()))

    def _tie(self, s, n):
        return hashlib.blake2b(f"{s}\0{self.ror_ids[n]}".encode(), digest_size=8).digest()

    def search_text(self, s, context_ccs=frozenset(), k=32):
        """Search free text `s` with IDF lexical + exact + acronym matching, returning up to `k` ROR IDs."""
        if not s or not str(s).strip():
            return []
        s = str(s).strip()
        scores: dict[int, float] = {}

        tok = self.tok
        fold = tok.fold
        places = self.places
        cc_of = self.cc_of
        is_funder_or_gov = self.is_funder_or_gov
        idx_by_id = self.idx_by_id

        low = fold(s).lower()
        segs = segments(s)
        low_by_seg = {s: low}
        for seg in segs:
            if seg not in low_by_seg:
                low_by_seg[seg] = fold(seg).lower()

        lookup_segs = list(
            dict.fromkeys(
                v
                for seg in segs
                for v in ([seg, _PAREN_RE.sub("", seg).strip()] if "(" in seg else [seg])
                if v
            )
        )

        for seg in lookup_segs:
            low_seg = low_by_seg.get(seg)
            if low_seg is None:
                low_seg = fold(seg).lower()
            nv = " ".join(_WORD_RE.findall(low_seg))
            if not nv:
                continue
            ex_ns = self.exact_norm.get(nv)
            if ex_ns:
                if len(ex_ns) == 1:
                    n = ex_ns[0]
                    fg = is_funder_or_gov[n]
                    place_hit = bool(cc_of[n] & context_ccs) or any(p in low for p in places[n])
                    bonus = 0.25 * place_hit + 0.12 * fg
                    sc = 1.35 + bonus
                    if sc > scores.get(n, 0.0):
                        scores[n] = sc
                else:
                    ex_scored = []
                    for n in ex_ns:
                        p_hit = any(p in low for p in places[n])
                        c_hit = bool(cc_of[n] & context_ccs)
                        fg = is_funder_or_gov[n]
                        ex_scored.append((-int(p_hit), -int(c_hit), -int(fg), self._tie(s, n), n, p_hit or c_hit, fg))
                    ex_scored.sort(key=lambda item: item[:4])
                    for _, _, _, _, n, place_hit, fg in ex_scored[:16]:
                        bonus = 0.25 * place_hit + 0.12 * fg
                        sc = 1.35 + bonus
                        if sc > scores.get(n, 0.0):
                            scores[n] = sc
            for rid in self.variant_to_rors.get(nv, ())[:16]:
                n = idx_by_id.get(rid)
                if n is not None:
                    fg = is_funder_or_gov[n]
                    if 1.30 + (0.25 + 0.12 * fg) > scores.get(n, 0.0):
                        place_hit = bool(cc_of[n] & context_ccs) or any(p in low for p in places[n])
                        bonus = 0.25 * place_hit + 0.12 * fg
                        sc = 1.30 + bonus
                        if sc > scores.get(n, 0.0):
                            scores[n] = sc
            for rid in self.scheme_to_rors.get(nv, ())[:8]:
                n = idx_by_id.get(rid)
                if n is not None and 0.95 > scores.get(n, 0.0):
                    scores[n] = 0.95

        tokens_from_low = tok.tokens_from_low
        wins = [set(tokens_from_low(low_by_seg[win])) for win in segs]
        idf_get = self.idf.get
        variants = self.variants
        var_tot = self.var_tot
        for j, vi in self._screen(wins):
            T = wins[j]
            n, t = variants[vi]
            tot = var_tot.item(vi)
            if tot <= 0:
                continue
            got = sum([idf_get(w, 0.0) for w in t if w in T])
            if got < 4.2:
                continue
            cov = got / tot + 0.25 * (got >= tot - 1e-9)
            if cov >= 0.5:
                fg = is_funder_or_gov[n]
                if cov + 0.15 + 0.08 * fg > scores.get(n, 0.0):
                    place_hit = bool(cc_of[n] & context_ccs) or any(p in low for p in places[n])
                    sc = cov + 0.15 * place_hit + 0.08 * fg
                    if sc > scores.get(n, 0.0):
                        scores[n] = sc

        raw_toks = set(_ACR_TOKEN_RE.findall(s))
        raw_toks |= {p for t in list(raw_toks) if "-" in t for p in t.split("-") if len(p) >= 2}
        raw_toks |= {d.replace(".", "") for d in _ACR_DOT_RE.findall(s)}
        short_input = len(s.split()) <= 5

        for w in raw_toks:
            cand_ns = None
            if w in self.acr and any(c.isupper() for c in w):
                cand_ns = self.acr[w]
            elif short_input and len(w) >= 3:
                wl = w.lower()
                if wl in self.acr_lower:
                    cand_ns = self.acr_lower[wl]
            if not cand_ns:
                continue
            if len(cand_ns) <= 4:
                for n in cand_ns:
                    sc = 0.88 + 0.15 * bool(cc_of[n] & context_ccs) + 0.10 * is_funder_or_gov[n]
                    if sc > scores.get(n, 0.0):
                        scores[n] = sc
            else:
                ranked_acr = sorted(
                    cand_ns,
                    key=lambda n: (
                        -int(bool(cc_of[n] & context_ccs)),
                        -int(any(p in low for p in places[n])),
                        -int(is_funder_or_gov[n]),
                        self._tie(s, n),
                    ),
                )
                for rank_i, n in enumerate(ranked_acr[:14]):
                    base = 0.88 if rank_i < 4 else 0.62
                    sc = base + 0.15 * bool(cc_of[n] & context_ccs) + 0.10 * is_funder_or_gov[n]
                    if sc > scores.get(n, 0.0):
                        scores[n] = sc

        ranked = sorted(((-sc, self._tie(s, n), n) for n, sc in scores.items()))
        return [self.ror_ids[n] for _, _, n in ranked[:k]]

    def _context_countries(self, record):
        ccs = set()
        wc = record.get("work_context") or {}
        for cc in wc.get("affiliation_countries") or []:
            if cc:
                ccs.add(str(cc).upper())
        for aror in wc.get("affiliation_rors") or []:
            n = self.idx_by_id.get(aror)
            if n is not None:
                ccs |= self.cc_of[n]
        for sib in record.get("assertions") or []:
            for aid in sib.get("asserted_funder_ids") or []:
                for rr in self._resolve_asserted_id(aid):
                    n = self.idx_by_id.get(rr)
                    if n is not None:
                        ccs |= self.cc_of[n]
        return frozenset(ccs)

    def _resolve_asserted_id(self, aid):
        t = (aid.get("type") or "").lower()
        val = (aid.get("id") or "").strip()
        if not val:
            return []
        if t == "ror" or "ror.org/" in val.lower():
            rr = resolve_ror(val, self.active_ids, self.withdrawn)
            return [rr] if rr else []
        if t in ("fundref", "doi") or "10.13039/" in val.lower():
            nf = normalize_fundref(val)
            if nf in FUNDREF_OVERRIDES:
                return list(FUNDREF_OVERRIDES[nf])
            return [
                rr
                for r in self.fundref_to_ror.get(nf or "", ())
                if (rr := resolve_ror(r, self.active_ids, self.withdrawn))
            ]
        if t == "isni":
            clean = _NON_ISNI_RE.sub("", val).upper()
            return [
                rr
                for r in self.isni_to_ror.get(clean, ())
                if (rr := resolve_ror(r, self.active_ids, self.withdrawn))
            ]
        if t == "grid":
            return [
                rr
                for r in self.grid_to_ror.get(val, ())
                if (rr := resolve_ror(r, self.active_ids, self.withdrawn))
            ]
        return []

    def generate_candidate_ids(
        self,
        record: dict,
        focal_idx: int,
        cap: int = 48,
        include_existing_label_hints: bool = False,
        exclude_resolved_ids: set[str] | frozenset[str] | None = None,
        needed_new: int | None = None,
        active_ids: set[str] | frozenset[str] | None = None,
        withdrawn_map: dict[str, str | None] | None = None,
        phase: str = "full",
        seed_ordered: list[str] | None = None,
    ) -> list[str]:
        """Return up to `cap` resolved deduplicated candidate ROR IDs for `(record, focal_idx)`."""
        if phase not in ("full", "head", "tail"):
            raise ValueError(f"Unknown phase: {phase!r}")
        if cap <= 0:
            return []

        eff_active = self.active_ids if active_ids is None else active_ids
        eff_withdrawn = self.withdrawn if withdrawn_map is None else withdrawn_map
        ordered: list[str] = []
        seen: set[str] = set()
        new_count = 0

        def _needed_satisfied() -> bool:
            return needed_new is not None and new_count >= needed_new

        def add_id(rid: str) -> None:
            nonlocal new_count
            if not rid or len(ordered) >= cap:
                return
            rr = rid if rid in eff_active else resolve_ror(rid, eff_active, eff_withdrawn)
            if rr and rr not in seen:
                seen.add(rr)
                ordered.append(rr)
                if exclude_resolved_ids is None or rr not in exclude_resolved_ids:
                    new_count += 1

        wc = record.get("work_context") or {}
        venue_tokens: list[str] | None = None

        def _get_venue_tokens() -> list[str]:
            nonlocal venue_tokens
            if venue_tokens is None:
                venue_str = str(wc.get("venue") or "")
                venue_tokens = (
                    list(
                        dict.fromkeys(
                            t
                            for t in _ALPHA4_RE.findall(self.tok.fold(venue_str).lower())
                            if t not in _GENERIC_VENUE_TOKENS
                        )
                    )
                    if venue_str
                    else []
                )
            return venue_tokens

        if phase == "tail":
            if seed_ordered:
                for rid in seed_ordered:
                    add_id(rid)
            if len(ordered) >= cap or _needed_satisfied():
                return ordered[:cap]
            stmt = record.get("funding_statement")
            vt = _get_venue_tokens()
            if not stmt and not vt:
                return ordered[:cap]
            ccs = self._context_countries(record)
        else:
            assertions = record.get("assertions") or []
            focal = assertions[focal_idx]
            ccs = self._context_countries(record)

            t_parts = [focal.get("funder_name") or ""]
            t_parts.extend(focal.get("funding_scheme") or [])
            t_parts.extend(focal.get("award_title") or [])
            target_str = " ; ".join(p for p in t_parts if p and str(p).strip())

            primary_hits = self.search_text(target_str, context_ccs=ccs, k=34) if target_str else []
            for rid in primary_hits[:28]:
                add_id(rid)

            fname = focal.get("funder_name") or ""
            if any(sep in fname for sep in ("|", "∣", "/", ";", " and ", " & ", ",")):
                subparts = [p.strip() for p in _COMPOUND_SPLIT_RE.split(fname) if len(p.strip()) >= 2]
                for sp in subparts[:6]:
                    for rid in self.search_text(sp, context_ccs=ccs, k=6):
                        add_id(rid)

            if target_str and len(ordered) < cap and (ccs or wc.get("venue") or wc.get("affiliation_strings")):
                folded_target = self.tok.fold(target_str)
                short_toks = list(
                    dict.fromkeys(
                        t.lower()
                        for t in (
                            _UOX_WORD_RE.findall(folded_target)
                            + [d.replace(".", "") for d in _UOX_DOT_RE.findall(str(target_str))]
                        )
                        if 2 <= len(t) <= 6
                    )
                )
                if any(stok in self.synth_uox_lower for stok in short_toks):
                    affil_tokens = {
                        t
                        for s in (wc.get("affiliation_strings") or [])
                        for t in _ALPHA4_RE.findall(self.tok.fold(str(s)).lower())
                        if t not in _GENERIC_VENUE_TOKENS
                    }
                    ctx_name_tokens = set(_get_venue_tokens()) | affil_tokens
                    if ccs or ctx_name_tokens:
                        uox_matches: list[tuple[int, int, int, bytes, str]] = []
                        for stok in short_toks:
                            for rid in self.synth_uox_lower.get(stok, ()):
                                if rid in seen:
                                    continue
                                n = self.idx_by_id.get(rid)
                                if n is None:
                                    continue
                                cc_hit = bool(self.cc_of[n] & ccs)
                                tok_hit = bool(self.name_alpha_tokens[n] & ctx_name_tokens)
                                if cc_hit or tok_hit:
                                    uox_matches.append((
                                        -int(tok_hit),
                                        -int(cc_hit),
                                        -int(self.is_funder_or_gov[n]),
                                        self._tie(target_str, n),
                                        rid,
                                    ))
                        uox_matches.sort()
                        for _, _, _, _, rid in uox_matches:
                            if len(ordered) >= cap:
                                break
                            add_id(rid)

            for m in _FUNDREF_INLINE_RE.findall(target_str):
                for rr in self._resolve_asserted_id({"type": "fundref", "id": m}):
                    add_id(rr)
            for m in _ROR_INLINE_RE.findall(target_str):
                add_id("https://" + m.lower())

            for aw in focal.get("award_ids") or []:
                aws = str(aw)
                m_nih = NIH_GRANT_IC_RE.search(aws)
                if m_nih:
                    add_id("https://ror.org/01cwqze88")
                    ic = m_nih.group(1).upper()
                    if ic in self.nih_ic_to_ror:
                        add_id(self.nih_ic_to_ror[ic])
                m_ukri = UKRI_GRANT_RE.search(aws)
                if m_ukri:
                    add_id("https://ror.org/001aqnf71")
                    pref = m_ukri.group(1).upper()
                    for k, rr in self.ukri_prefix_to_ror.items():
                        if k.startswith(pref):
                            add_id(rr)

            for aid in focal.get("asserted_funder_ids") or []:
                for rr in self._resolve_asserted_id(aid):
                    add_id(rr)
            if include_existing_label_hints:
                lbl = focal.get("ror_labels") or {}
                for field in ("named_ror_ids", "award_funder_ror_ids"):
                    for r in lbl.get(field) or []:
                        add_id(r)

            # In "head", run relation expansion and remaining primary hits unconditionally because
            # add_id only appends and downstream merging consumes candidates left-to-right up to cap.
            if phase == "head" or not _needed_satisfied():
                target_lower = target_str.lower()
                seed_for_rels = list(ordered[:12])
                for rid in seed_for_rels:
                    rrow = self.ror_by_id.get(rid)
                    if not rrow:
                        continue
                    rels = rrow.get("relations") or {}
                    for p_item in (rels.get("parent") or [])[:4]:
                        add_id(p_item["id"])
                    if len(ordered) < cap - 6:
                        for c_item in (rels.get("child") or [])[:2]:
                            if c_item["name"].lower() in target_lower:
                                add_id(c_item["id"])

                for rid in primary_hits[28:]:
                    add_id(rid)

            if phase == "head":
                return ordered[:cap]
            stmt = record.get("funding_statement")

        if stmt and len(ordered) < cap and not _needed_satisfied():
            for rid in self.search_text(stmt[:1200], context_ccs=ccs, k=10):
                add_id(rid)
        if len(ordered) < cap and not _needed_satisfied():
            vt = _get_venue_tokens()
            if vt:
                venue_queries = ([" ".join(vt[:4])] if len(vt) > 1 else []) + vt[:4]
                for vq in venue_queries:
                    if len(ordered) >= cap or _needed_satisfied():
                        break
                    for rid in self.search_text(vq, context_ccs=ccs, k=10):
                        if len(ordered) >= cap or _needed_satisfied():
                            break
                        n = self.idx_by_id.get(rid)
                        if n is not None and self.is_edu_or_funder[n]:
                            add_id(rid)

        return ordered[:cap]

    def generate_candidates(
        self,
        record,
        focal_idx,
        cap=48,
        include_existing_label_hints=True,
        exclude_resolved_ids=None,
        needed_new=None,
        active_ids=None,
        withdrawn_map=None,
    ):
        """Return up to `cap` candidate ROR v2.16 record dicts for `(record, focal_idx)`."""
        ids = self.generate_candidate_ids(
            record,
            focal_idx,
            cap=cap,
            include_existing_label_hints=include_existing_label_hints,
            exclude_resolved_ids=exclude_resolved_ids,
            needed_new=needed_new,
            active_ids=active_ids,
            withdrawn_map=withdrawn_map,
        )
        return [self.ror_by_id[rid] for rid in ids]
