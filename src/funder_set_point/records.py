"""Build canonical ROR v2.16 records and funder identifier maps.

Reads a ROR v2 JSON dump (and optional OpenAlex funders CSV/JSONL), then writes:
  records.jsonl.gz            Active and inactive ROR records with FundRef IDs and model text.
  withdrawn.json              Single-successor resolution chains for withdrawn ROR IDs.
  fundref_to_ror.json         Crossref Funder ID (digits, e.g. '100000001') -> list of resolved ROR IDs.
  isni_to_ror.json            Normalized ISNI -> list of resolved ROR IDs.
  grid_to_ror.json            Normalized GRID -> list of resolved ROR IDs.
  openalex_funder_to_ror.json OpenAlex F-id -> {ror_id, classification, confidence, name, fundref}.
  manifest.json               Input hashes and record counts.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import os


def default_root_dir() -> str:
    """Return 'dataset' when ./dataset/data exists, else the current working directory."""
    return "dataset" if os.path.isdir(os.path.join("dataset", "data")) else os.getcwd()


def resolve_lookup_path(
    root_dir: str,
    filename: str,
    legacy_subdir: str | None = None,
    lookups_dir: str | None = None,
    records_dir: str | None = None,
) -> str:
    """Resolve a lookup table path checking `lookups_dir` and `data/lookups/` before legacy paths."""
    candidates: list[str] = []
    if lookups_dir:
        candidates.append(os.path.join(lookups_dir, filename))
    if records_dir:
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(records_dir)), "lookups", filename))
    candidates.append(os.path.join(root_dir, "data", "lookups", filename))
    if legacy_subdir:
        candidates.append(os.path.join(root_dir, "data", "sourcing", legacy_subdir, filename))
    else:
        candidates.append(os.path.join(root_dir, "data", "sourcing", filename))
    for path in candidates:
        if os.path.exists(path):
            return path
    return os.path.join(root_dir, "data", "lookups", filename)


def resolve_benchmark_path(root_dir: str, filename: str = "benchmark_v2_16_aligned.jsonl") -> str:
    """Resolve a benchmark file checking `data/benchmarks/` first, then `data/annotations/`."""
    primary = os.path.join(root_dir, "data", "benchmarks", filename)
    if os.path.exists(primary):
        return primary
    legacy = os.path.join(root_dir, "data", "annotations", filename)
    if os.path.exists(legacy):
        return legacy
    return primary


def parse_quarantined_keys(data) -> set[tuple[str, int]]:
    """Parse quarantined `(record_id, assertion_idx)` keys from a file path, dict, or list."""
    if isinstance(data, (str, os.PathLike)) and os.path.isfile(data):
        with open(data, encoding="utf-8") as f:
            data = json.load(f)
    if isinstance(data, list):
        raw_items = data
    elif isinstance(data, dict):
        raw_items = data.get("quarantined_keys")
        if raw_items is None:
            raw_items = data.get("merged_quarantined_keys")
        raw_items = raw_items or []
    else:
        raw_items = []

    out: set[tuple[str, int]] = set()
    for item in raw_items:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            out.add((str(item[0]), int(item[1])))
        elif isinstance(item, str) and "::" in item:
            rid, idx_str = item.rsplit("::", 1)
            out.add((rid, int(idx_str)))
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def normalize_fundref(raw):
    if not raw:
        return None
    s = str(raw).strip()
    for prefix in (
        "https://doi.org/10.13039/",
        "http://doi.org/10.13039/",
        "http://dx.doi.org/10.13039/",
        "https://dx.doi.org/10.13039/",
        "doi:10.13039/",
        "10.13039/",
    ):
        if s.lower().startswith(prefix):
            s = s[len(prefix):].strip()
            break
    return s if s else None


def successors(recs, counts):
    by = {r["id"]: r for r in recs}
    out = {}
    for r in recs:
        if r["status"] != "withdrawn":
            continue
        x, hops = r, 0
        while x["status"] == "withdrawn" and hops < 10:
            nxt = [y["id"] for y in r_rels(x) if y["type"] == "successor" and y["id"] in by]
            if len(nxt) != 1:
                x = None
                break
            x, hops = by[nxt[0]], hops + 1
        end = x if x is not None and x["status"] != "withdrawn" else None
        out[r["id"]] = end["id"] if end else None
        counts["withdrawn_to_" + (end["status"] if end else "none")] += 1
    return out


def r_rels(r):
    return r.get("relationships") or []


def extract_fundrefs(r):
    preferred = []
    all_ids = []
    for ext in r.get("external_ids") or []:
        if ext.get("type") == "fundref":
            p = normalize_fundref(ext.get("preferred"))
            if p and p not in preferred:
                preferred.append(p)
            for v in ext.get("all") or []:
                nv = normalize_fundref(v)
                if nv and nv not in all_ids:
                    all_ids.append(nv)
    for p in preferred:
        if p not in all_ids:
            all_ids.insert(0, p)
    return preferred, all_ids


def record_row(r, name_of, cap):
    kinds = ("parent", "child", "related", "predecessor", "successor")
    names = r["names"]
    display = next(n["value"] for n in names if "ror_display" in n["types"])
    acronyms = [n["value"] for n in names if "acronym" in n["types"]]
    labels = [{"v": n["value"], "lang": n["lang"]} for n in names if "label" in n["types"] and n["value"] != display]
    aliases = [n["value"] for n in names if "alias" in n["types"]]
    places = []
    for loc in r.get("locations") or []:
        g = loc.get("geonames_details") or {}
        places.append({
            "city": g.get("name"),
            "region": g.get("country_subdivision_name"),
            "country": g.get("country_name"),
            "cc": g.get("country_code"),
        })
    rel = {k: [] for k in kinds}
    for x in r_rels(r):
        if x["type"] in rel:
            rel[x["type"]].append({"id": x["id"], "name": name_of.get(x["id"], x["label"])})
    preferred_fr, all_fr = extract_fundrefs(r)
    other = [f"{x['v']} ({x['lang']})" if x["lang"] else x["v"] for x in labels] + aliases
    parts = [
        display,
        "; ".join(acronyms),
        "; ".join(other),
        "; ".join(", ".join(v for v in (p["city"], p["region"], p["country"]) if v) for p in places),
        ", ".join(r.get("types") or []),
        r["status"],
    ]
    if all_fr:
        parts.append(f"fundref: {'; '.join(all_fr[:cap])}")
    for k in kinds:
        if rel[k]:
            more = f" (+{len(rel[k]) - cap} more)" if len(rel[k]) > cap else ""
            parts.append(f"{k}: {'; '.join(x['name'] for x in rel[k][:cap])}{more}")
    return {
        "ror_id": r["id"],
        "status": r["status"],
        "name": display,
        "acronyms": acronyms,
        "labels": labels,
        "aliases": aliases,
        "places": places,
        "types": r.get("types") or [],
        "fundref_preferred": preferred_fr,
        "fundref_ids": all_fr,
        "relations": rel,
        "text": " | ".join(p for p in parts if p),
    }


def resolve_ror(ror_id, active_ids, withdrawn_map):
    if not ror_id:
        return None
    s = ror_id.strip()
    if not s.startswith("https://ror.org/"):
        if s.startswith("http://ror.org/"):
            s = "https://ror.org/" + s.rsplit("/", 1)[-1]
        elif "/" not in s and len(s) == 9:
            s = "https://ror.org/" + s
    if s in active_ids:
        return s
    if s in withdrawn_map:
        return withdrawn_map[s]
    return None


def _load_openalex_funder_rows(path: str):
    opener = gzip.open if path.endswith(".gz") else open
    if path.endswith(".jsonl") or path.endswith(".jsonl.gz"):
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    yield json.loads(s)
    else:
        with opener(path, "rt", encoding="utf-8") as f:
            yield from csv.DictReader(f)


def main():
    ap = argparse.ArgumentParser(description="Build canonical ROR v2.16 records and funder identifier maps.")
    ap.add_argument("--ror", required=True, help="Path to ROR v2 JSON dump")
    ap.add_argument("--openalex-funders", default=None, help="Optional OpenAlex funders CSV or JSONL(.gz)")
    ap.add_argument("--out", required=True, help="Output directory for ROR records and maps")
    ap.add_argument("--relation-cap", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(args.ror, encoding="utf-8") as f:
        recs = json.load(f)

    name_of = {r["id"]: next(n["value"] for n in r["names"] if "ror_display" in n["types"]) for r in recs}
    counts = collections.Counter(f"ror_{r['status']}" for r in recs)
    withdrawn_map = successors(recs, counts)

    active_ids = {r["id"] for r in recs if r["status"] in ("active", "inactive")}
    fundref_map = collections.defaultdict(list)
    isni_map = collections.defaultdict(list)
    grid_map = collections.defaultdict(list)

    rec_path = os.path.join(args.out, "records.jsonl.gz")
    written = 0
    with gzip.open(rec_path, "wt", encoding="utf-8") as gz:
        for r in recs:
            resolved = resolve_ror(r["id"], active_ids, withdrawn_map)
            _, all_fr = extract_fundrefs(r)
            if resolved:
                for fid in all_fr:
                    if resolved not in fundref_map[fid]:
                        fundref_map[fid].append(resolved)
                for ext in r.get("external_ids") or []:
                    etype = ext.get("type")
                    if etype == "isni":
                        for val in ext.get("all") or []:
                            k = "".join(str(val).split()).upper()
                            if k and resolved not in isni_map[k]:
                                isni_map[k].append(resolved)
                    elif etype == "grid":
                        for val in ext.get("all") or []:
                            k = str(val).strip().lower()
                            if k and resolved not in grid_map[k]:
                                grid_map[k].append(resolved)
            if r["status"] not in ("active", "inactive"):
                continue
            row = record_row(r, name_of, args.relation_cap)
            if "funder" in row["types"]:
                counts["records_with_funder_type"] += 1
            if row["fundref_ids"]:
                counts["records_with_fundref"] += 1
            gz.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    counts["records_written"] = written
    counts["distinct_fundref_ids"] = len(fundref_map)
    counts["ambiguous_fundref_ids"] = sum(1 for v in fundref_map.values() if len(v) > 1)
    counts["distinct_isni_ids"] = len(isni_map)
    counts["distinct_grid_ids"] = len(grid_map)

    with open(os.path.join(args.out, "withdrawn.json"), "w", encoding="utf-8") as f:
        json.dump(withdrawn_map, f, indent=2, sort_keys=True)

    with open(os.path.join(args.out, "fundref_to_ror.json"), "w", encoding="utf-8") as f:
        json.dump(dict(sorted(fundref_map.items())), f, indent=2, sort_keys=True)

    with open(os.path.join(args.out, "isni_to_ror.json"), "w", encoding="utf-8") as f:
        json.dump(dict(sorted(isni_map.items())), f, indent=2, sort_keys=True)

    with open(os.path.join(args.out, "grid_to_ror.json"), "w", encoding="utf-8") as f:
        json.dump(dict(sorted(grid_map.items())), f, indent=2, sort_keys=True)

    oa_map = {}
    inputs_manifest = {
        "ror": {"file": os.path.basename(args.ror), "sha256": sha256_file(args.ror)},
    }
    if args.openalex_funders:
        for row in _load_openalex_funder_rows(args.openalex_funders):
            raw_oid = str(row.get("openalex_id") or row.get("id") or "")
            oid = raw_oid.rsplit("/", 1)[-1]
            if not oid:
                continue
            ids_block = row.get("ids") if isinstance(row.get("ids"), dict) else {}
            raw_ror = row.get("ror_id") or ids_block.get("ror")
            resolved = resolve_ror(raw_ror, active_ids, withdrawn_map)
            fr = normalize_fundref(row.get("crossref_funder_id") or row.get("fundref_id") or ids_block.get("fundref"))
            cls = row.get("classification") or ""
            if cls:
                counts[f"openalex_class_{cls}"] += 1
            if resolved:
                counts["openalex_with_resolved_ror"] += 1
            else:
                counts["openalex_without_resolved_ror"] += 1
            awards_raw = row.get("awards_count") if row.get("awards_count") is not None else row.get("works_count")
            oa_map[oid] = {
                "openalex_id": raw_oid,
                "display_name": row.get("display_name") or row.get("name") or "",
                "ror_id": resolved,
                "raw_ror_id": raw_ror or None,
                "fundref_id": fr,
                "classification": cls,
                "classification_confidence": row.get("classification_confidence"),
                "country_code": row.get("country_code") or None,
                "awards_count": int(awards_raw) if awards_raw else 0,
            }
        inputs_manifest["openalex_funders"] = {
            "file": os.path.basename(args.openalex_funders),
            "sha256": sha256_file(args.openalex_funders),
        }

    with open(os.path.join(args.out, "openalex_funder_to_ror.json"), "w", encoding="utf-8") as f:
        json.dump(oa_map, f, indent=2, sort_keys=True)

    manifest = {
        "inputs": inputs_manifest,
        "outputs": {
            fn: sha256_file(os.path.join(args.out, fn))
            for fn in (
                "records.jsonl.gz",
                "withdrawn.json",
                "fundref_to_ror.json",
                "isni_to_ror.json",
                "grid_to_ror.json",
                "openalex_funder_to_ror.json",
            )
        },
        "counts": dict(sorted(counts.items())),
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
