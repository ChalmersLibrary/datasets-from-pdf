"""Compare report_stats output for several sources (e.g. CTH and KTH) in one Excel file.

Usage:
    python -m extract_dataset.compare_reports comparison.xlsx \\
        CTH=outfiles/cth KTH=outfiles/kth/10831997 --exclude '*upto2020*'

Sheets:
  Summary        2022-2025 (years every source has in full) and all years, both filters
  All data       per year, all data/code/supplementary mentions
  Authors only   per year, only mentions with created_by_authors == 1
Counts are files (papers); "%" is the share of all files in that column.
"""

import argparse

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .report_stats import build_table

COMMON = "2022-2025"
COMMON_YEARS = ["2022", "2023", "2024", "2025"]

LABELS = {
    "files": "Files total",
    "files_with_datasets": "Files with any data, code or supplementary",
    "files_das_found": "Data availability statement found",
    "files_any_id_or_url": "Data with identifier or URL",
    "files_doi": "   DOI",
    "files_url": "   URL (not a DOI link)",
    "files_other_id": "   Other identifier",
    "files_open": "Open (data, code or supplementary)",
    "files_open_data": "   Data",
    "files_open_code": "   Code",
    "files_open_supp": "   Supplementary",
    "files_nonopen": "Non-open (any type)",
    "files_unknown": "Unknown status",
}


def side_by_side(tables: dict, periods: list) -> pd.DataFrame:
    """Columns: (period, source, n|%), rows: metrics."""
    cols = {}
    for period in periods:
        for src, t in tables.items():
            if period not in t:
                continue
            n = t.loc[list(LABELS), period]
            cols[(period, src, "n")] = n
            cols[(period, src, "%")] = (100 * n / n["files"]).round(1) if n["files"] else n * 0
    df = pd.DataFrame(cols)
    df.index = [LABELS[i] for i in df.index]
    return df


def write_sheet(wb, name: str, df: pd.DataFrame, note: str):
    ws = wb.create_sheet(name)
    bold = Font(bold=True)
    grey = PatternFill("solid", fgColor="EEEEEE")
    ws.cell(1, 1, note).font = Font(italic=True)
    # three header rows: period / source / n|%
    for j, (period, src, kind) in enumerate(df.columns, start=2):
        ws.cell(3, j, period).font = bold
        ws.cell(4, j, src).font = bold
        ws.cell(5, j, "Files" if kind == "n" else "%").font = bold
        for r in (3, 4, 5):
            ws.cell(r, j).alignment = Alignment(horizontal="center")
    ws.cell(5, 1, "Metric").font = bold
    for i, (label, values) in enumerate(df.iterrows(), start=6):
        c = ws.cell(i, 1, label)
        if not label.startswith(" "):
            c.font = bold
        for j, v in enumerate(values, start=2):
            cell = ws.cell(i, j, None if pd.isna(v) else float(v) if df.columns[j - 2][2] == "%" else int(v))
            if df.columns[j - 2][2] == "%":
                cell.number_format = "0.0"
                cell.fill = grey
    # merge period headers
    start = 2
    periods = [c[0] for c in df.columns]
    for j in range(2, len(periods) + 2):
        if j == len(periods) + 1 or periods[j - 1] != periods[start - 2]:
            if j > start:
                ws.merge_cells(start_row=3, start_column=start, end_row=3, end_column=j)
            start = j + 1
    ws.column_dimensions["A"].width = 44
    for j in range(2, len(df.columns) + 2):
        ws.column_dimensions[get_column_letter(j)].width = 8
    ws.freeze_panes = "B6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="output .xlsx")
    ap.add_argument("sources", nargs="+", metavar="NAME=FOLDER")
    ap.add_argument("--exclude", action="append", default=[], metavar="PATTERN")
    args = ap.parse_args()

    sources = dict(s.split("=", 1) for s in args.sources)
    all_t, auth_t = {}, {}
    for name, folder in sources.items():
        all_t[name] = build_table(folder, False, args.exclude, {COMMON: COMMON_YEARS})
        auth_t[name] = build_table(folder, True, args.exclude, {COMMON: COMMON_YEARS})

    years = sorted({c for t in all_t.values() for c in t.columns if c not in (COMMON, "Total")})
    per_year = years + [COMMON, "Total"]

    summary = pd.concat(
        {"All data": side_by_side(all_t, [COMMON, "Total"]),
         "Authors only": side_by_side(auth_t, [COMMON, "Total"])}, axis=1)
    summary.columns = [(f"{p} – {f}", s, k) for f, p, s, k in summary.columns]

    wb = Workbook()
    wb.remove(wb.active)
    write_sheet(wb, "Summary", summary,
                f"{COMMON}: years every source has in full. "
                "Authors only = created_by_authors == 1. % = share of all files.")
    write_sheet(wb, "All data", side_by_side(all_t, per_year),
                "All data, code and supplementary mentions. % = share of all files.")
    write_sheet(wb, "Authors only", side_by_side(auth_t, per_year),
                "Only mentions with created_by_authors == 1. % = share of all files.")
    wb.save(args.out)

    pd.set_option("display.width", 250)
    print(summary.to_string())


if __name__ == "__main__":
    main()
