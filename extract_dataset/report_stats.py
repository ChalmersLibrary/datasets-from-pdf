"""Summarise extraction CSVs (one per year) into per-year and total statistics.

Usage:
    python -m extract_dataset.report_stats outfiles/cth [--out report.csv]

Each CSV has one row per dataset mention (or a single empty row for a file
without any). Counts are of unique files ("file" column) and of dataset rows.

Categories (a file is counted if at least one of its rows matches):
  das_found       das_found == 1
  any_id_or_url   identifier or url present (data)
  doi             a DOI in identifier or url (data)
  url             url present that is not a DOI link (data)
  other_id        identifier present that is not a DOI (data)
  open            is_open == 1, any type (data, code or supplementary)
    open_data         open, data
    open_code         open, is_code == 1
    open_supp         open, is_supplementary == 1
  nonopen         is_open == 0, any type (e.g. "available upon request")
  unknown         is_open empty, any type (open status unknown)

"data" means rows that are neither code nor supplementary material.

--authors-only restricts all dataset/code categories to rows with
created_by_authors == 1 (code and supplementary included). "files" and
"das_found" stay file-level (unfiltered).
"""

import argparse
import fnmatch
import glob
import os
import re

import pandas as pd

DOI_RE = r"10\.\d{4,9}/\S+"

COLUMNS = [
    "das_found", "any_id_or_url", "doi", "url", "other_id",
    "open", "open_data", "open_code", "open_supp", "nonopen", "unknown",
]


def flags(d: pd.DataFrame, authors_only: bool = False) -> pd.DataFrame:
    ident = d["identifier"].fillna("").astype(str).str.strip()
    url = d["url"].fillna("").astype(str).str.strip()
    keep = (d["created_by_authors"] == 1) if authors_only else True
    is_code = (d["is_code"] == 1) & keep
    is_supp = (d["is_supplementary"] == 1) & keep
    data = (d["is_code"] != 1) & (d["is_supplementary"] != 1) & keep
    has_name = d["name"].notna() & keep

    is_open = d["is_open"] == 1
    ident_doi = ident.str.contains(DOI_RE, regex=True)
    url_doi = url.str.contains(DOI_RE, regex=True)

    return pd.DataFrame({
        "file": d["file"],
        "dataset": has_name,
        "das_found": d["das_found"] == 1,
        "any_id_or_url": data & ((ident != "") | (url != "")),
        "doi": data & (ident_doi | url_doi),
        "url": data & (url != "") & ~url_doi,
        "other_id": data & (ident != "") & ~ident_doi,
        "open": has_name & is_open,
        "open_data": data & has_name & is_open,
        "open_code": is_code & is_open,
        "open_supp": is_supp & is_open,
        "nonopen": has_name & (d["is_open"] == 0),
        "unknown": has_name & d["is_open"].isna(),
    })


def summarise(f: pd.DataFrame) -> dict:
    per_file = f.groupby("file")[COLUMNS + ["dataset"]].any()
    row = {"files": len(per_file), "files_with_datasets": int(per_file["dataset"].sum())}
    for c in COLUMNS:
        row[f"files_{c}"] = int(per_file[c].sum())
    row["dataset_rows"] = int(f["dataset"].sum())
    for c in COLUMNS[1:]:
        row[f"rows_{c}"] = int(f[c].sum())
    return row


def build_table(folder: str, authors_only: bool = False, exclude=(),
                combine: dict | None = None) -> pd.DataFrame:
    """One column per year plus "Total". `combine` maps an extra column name to a
    list of years to pool, e.g. {"2022-2025": ["2022", "2023", "2024", "2025"]}."""
    frames, rows = {}, {}
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        if any(fnmatch.fnmatch(os.path.basename(path), pat) for pat in exclude):
            continue
        # e.g. cth_2022.csv, kth_2021_pdf_part_0000.csv (parts grouped by year),
        # kth_upto2020_pdf_part_0000.csv
        year = re.match(r"[^_]+_((?:upto)?(?:19|20)\d{2})(?:_.*)?\.csv$", os.path.basename(path))
        if not year:  # skip non-yearly files, e.g. earlier reports
            continue
        label = year.group(1)
        f = flags(pd.read_csv(path), authors_only)
        f["file"] = label + "/" + f["file"].astype(str)
        frames.setdefault(label, []).append(f)
    for label in sorted(frames, key=lambda l: (not l.startswith("upto"), l)):
        rows[label] = summarise(pd.concat(frames[label]))
    for name, years in (combine or {}).items():
        rows[name] = summarise(pd.concat([f for y in years for f in frames.get(y, [])]))
    rows["Total"] = summarise(pd.concat([f for fs in frames.values() for f in fs]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", help="write the table to this CSV")
    ap.add_argument("--authors-only", action="store_true",
                    help="only count datasets/code with created_by_authors == 1")
    ap.add_argument("--exclude", action="append", default=[], metavar="PATTERN",
                    help="skip CSV files whose name matches this glob, e.g. '*upto2020*' "
                         "(can be repeated)")
    args = ap.parse_args()

    table = build_table(args.folder, args.authors_only, args.exclude)
    print(table.to_string())
    if args.out:
        table.to_csv(args.out)


if __name__ == "__main__":
    main()
