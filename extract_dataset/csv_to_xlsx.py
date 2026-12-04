"""Rebuild an .xlsx output file from the CSV output of the same run.

Use it when the xlsx was damaged (e.g. "ParseError: not well-formed (invalid token)" from
characters that are invalid in XML, written by older versions). The CSV is written before the
xlsx for each PDF, so it holds every row.

    python -m extract_dataset.csv_to_xlsx results/output.csv results/output_rebuilt.xlsx
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from .cli import _CSV_COLUMNS, _OPENALEX_COLUMNS, _append_xlsx_rows, _check_header, _clean_values

_INT_COLUMNS = {"id", "das_found", "ocr_page_count", "created_by_authors", "is_open", "is_code",
                "is_supplementary", "prompt_tokens", "completion_tokens"}
_FLOAT_COLUMNS = {"response_time"}


def _convert(column: str, value: str):
    if value == "":
        return None
    if column in _INT_COLUMNS:
        return int(value)
    if column in _FLOAT_COLUMNS:
        return float(value)
    return value


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 1
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if dst.exists():
        print(f"error: {dst} already exists; give a new file name", file=sys.stderr)
        return 1
    with src.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = _OPENALEX_COLUMNS if reader.fieldnames == _OPENALEX_COLUMNS else _CSV_COLUMNS
        _check_header(src, reader.fieldnames or [], columns)
        rows = [{k: _convert(k, v) for k, v in row.items()} for row in reader]
    _append_xlsx_rows(dst, _clean_values(rows), columns)
    print(f"wrote {len(rows)} rows to {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
