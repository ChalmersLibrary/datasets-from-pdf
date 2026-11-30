from __future__ import annotations

import csv
import json
import os
import re
import signal
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import asdict, fields
from pathlib import Path

from .models import Dataset, extract_datasets_from_pdf
from .usage import LLMUsage
from .llm_http import FatalLLMError
from . import ollama, vllm_api
from .ollama import default_model
from .vllm_api import default_model as vllm_default_model

_DATASET_FIELDS = [f.name for f in fields(Dataset)]
_USAGE_FIELDS = ["response_time", "prompt_tokens", "completion_tokens"]
_CSV_COLUMNS = ["id", "file", "paper_doi", "das_found", "ocr_page_count"] + _DATASET_FIELDS + ["vlm"] + _USAGE_FIELDS
# With --openalex-export an "openalex_id" column follows "file".
_OPENALEX_COLUMNS = _CSV_COLUMNS[:2] + ["openalex_id"] + _CSV_COLUMNS[2:]
_OPENALEX_FILE_RE = re.compile(r"(W\d+)", re.IGNORECASE)


def _columns(openalex: bool) -> list[str]:
    return _OPENALEX_COLUMNS if openalex else _CSV_COLUMNS


def _openalex_id(pdf: Path) -> str | None:
    """"W3210272413.pdf" -> "https://openalex.org/W3210272413" (None if the name is not an OpenAlex work id)."""
    m = _OPENALEX_FILE_RE.match(pdf.stem)
    if not m:
        print(f"[warn] {pdf.name}: file name does not start with an OpenAlex work id (W…); "
              f"openalex_id left empty", file=sys.stderr)
        return None
    return f"https://openalex.org/{m.group(1).upper()}"


# ---------------------------------------------------------------------------
# Stopping cleanly on Ctrl-C / SIGTERM (sent by SLURM at the time limit)
# ---------------------------------------------------------------------------

_stop_signal: int | None = None
_defer_depth = 0


def _on_stop_signal(signum, frame) -> None:
    global _stop_signal
    _stop_signal = signum
    if _defer_depth:
        print(f"[warn] {signal.Signals(signum).name} received; stopping after the current "
              f"results have been written", file=sys.stderr)
        return
    raise KeyboardInterrupt


@contextmanager
def _defer_stop():
    """Delay Ctrl-C/SIGTERM until the block is done, so one PDF's results are never half-written
    (e.g. in the CSV but not in the xlsx)."""
    global _defer_depth
    _defer_depth += 1
    try:
        yield
    finally:
        _defer_depth -= 1
    if _stop_signal is not None and not _defer_depth:
        raise KeyboardInterrupt


def _stop_exit_code() -> int:
    return 128 + (_stop_signal or signal.SIGINT)        # 130 for Ctrl-C, 143 for SIGTERM


def _stop_name() -> str:
    return signal.Signals(_stop_signal).name if _stop_signal else "SIGINT"


class OutputError(RuntimeError):
    """Results could not be written (disk full, file locked, unreadable xlsx …); a batch should stop."""


# Characters not allowed in XML 1.0, and so not in .xlsx files: control characters other than
# tab/newline/CR, U+FFFE/U+FFFF, and lone surrogates (half an emoji, e.g. from a "\ud83d" escape
# in the model's JSON). Without lxml, openpyxl writes them anyway and the workbook can then no
# longer be opened ("ParseError: not well-formed (invalid token)"). Lone surrogates also make
# writing UTF-8 (CSV/JSON) fail.
_XML_INVALID = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _clean_values(obj):
    """Recursively make values safe to write: True/False -> 1/0, and in strings characters that
    are invalid in XML removed and line breaks/runs of whitespace (PDF layout, not content)
    collapsed to single spaces, so each dataset is one line in the CSV.
    None and other values are left unchanged."""
    if isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, str):
        return " ".join(_XML_INVALID.sub("", obj).split())
    if isinstance(obj, dict):
        return {k: _clean_values(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_values(v) for v in obj]
    return obj


def _result_rows(file_id: int, pdf: Path, paper_doi: str | None, das_found: bool,
                 ocr_pages: list[int], datasets: list[Dataset], vlm: str,
                 llm_usage: LLMUsage, openalex_id: str | None = None) -> list[dict]:
    """One row per dataset (or a single empty row if none were found).

    Usage columns are per-paper totals over all LLM calls, repeated on each row.
    The writers pick the columns they need, so openalex_id is ignored without --openalex-export.
    """
    base = {"id": file_id, "file": pdf.name, "openalex_id": openalex_id, "paper_doi": paper_doi,
            "das_found": das_found, "ocr_page_count": len(ocr_pages)}
    tail = {"vlm": vlm, **llm_usage.as_dict()}
    if datasets:
        rows = [{**base, **asdict(d), **tail} for d in datasets]
    else:
        rows = [{**base, **{k: None for k in _DATASET_FIELDS}, **tail}]
    return _clean_values(rows)


def _check_header(path: Path, header, columns: list[str] = _CSV_COLUMNS) -> None:
    header = list(header)
    if header == columns:
        return
    if header == _OPENALEX_COLUMNS:
        raise RuntimeError(f"{path} has an openalex_id column; add --openalex-export or use a new output file")
    if header == _CSV_COLUMNS:
        raise RuntimeError(f"{path} has no openalex_id column; drop --openalex-export or use a new output file")
    raise RuntimeError(
            f"{path} has different columns than this version writes "
            f"(it was created by an older version of this tool); "
            f"use a new output file")


def _append_csv_rows(csv_path: Path, rows: list[dict], columns: list[str] = _CSV_COLUMNS) -> None:
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    if not write_header:
        with csv_path.open(newline="", encoding="utf-8") as f:
            _check_header(csv_path, next(csv.reader(f), []), columns)
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def _append_xlsx_rows(xlsx_path: Path, rows: list[dict], columns: list[str] = _CSV_COLUMNS) -> None:
    try:
        from openpyxl import Workbook, load_workbook
    except ImportError:
        raise RuntimeError("--xlsx-output requires openpyxl (pip install openpyxl)")
    if xlsx_path.exists() and xlsx_path.stat().st_size > 0:
        wb = load_workbook(xlsx_path)
        ws = wb.active
        _check_header(xlsx_path, next(ws.iter_rows(min_row=1, max_row=1, values_only=True), ()), columns)
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = "datasets"
        ws.append(columns)
        ws.freeze_panes = "A2"
    for row in rows:
        ws.append([row.get(c) for c in columns])
    # Save to a temp file and rename it over the original, so a job killed mid-save
    # (e.g. at the SLURM time limit) never leaves a corrupted workbook behind.
    tmp = xlsx_path.with_name(f".{xlsx_path.name}.tmp")
    try:
        wb.save(tmp)
        os.replace(tmp, xlsx_path)
    finally:
        tmp.unlink(missing_ok=True)


def _already_processed(pdfs: list[Path], args) -> set[str]:
    """Names of the PDFs that are already in every output given (for --resume).

    A PDF counts as done only if it is in all of --csv-output, --xlsx-output and --out, so a
    PDF whose results reached only some of them is processed again.
    """
    done_per_output: list[set[str]] = []
    if args.csv_output:
        names: set[str] = set()
        if args.csv_output.exists() and args.csv_output.stat().st_size > 0:
            with args.csv_output.open(newline="", encoding="utf-8") as f:
                names = {row["file"] for row in csv.DictReader(f) if row.get("file")}
        done_per_output.append(names)
    if args.xlsx_output:
        names = set()
        if args.xlsx_output.exists() and args.xlsx_output.stat().st_size > 0:
            from openpyxl import load_workbook
            wb = load_workbook(args.xlsx_output, read_only=True)
            col = _columns(args.openalex_export).index("file")
            for row in wb.active.iter_rows(min_row=2, values_only=True):
                if row and len(row) > col and row[col]:
                    names.add(str(row[col]))
            wb.close()
        done_per_output.append(names)
    if args.out:
        done_per_output.append({p.name for p in pdfs if (args.out / (p.stem + ".json")).exists()})
    return set.intersection(*done_per_output) if done_per_output else set()


def _extract_zip_pdfs(zip_path: Path, dest: Path) -> list[Path]:
    """Extract all PDFs from zip_path into dest and return their paths (sorted by name)."""
    pdfs = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir() or not name.lower().endswith(".pdf"):
                continue
            if name.startswith("__MACOSX/") or Path(name).name.startswith("._"):
                continue
            try:
                # ZipFile.extract sanitises absolute paths and ".." components.
                pdfs.append(Path(zf.extract(info, dest)))
            except (zipfile.BadZipFile, RuntimeError, OSError, NotImplementedError) as exc:
                # RuntimeError: encrypted member; NotImplementedError: unsupported compression
                print(f"[warn] skipping {name} in ZIP: {exc}", file=sys.stderr)
    return sorted(pdfs, key=lambda p: p.name.lower())


def _process_one(pdf: Path, args, file_id: int = 1) -> list[str]:
    """Process one PDF and write its results. file_id is its sequence number in the batch
    (first output column). Returns the sections whose LLM extraction failed (empty if all
    went well); raises if the PDF could not be processed at all."""
    datasets, ocr_pages, das_found, paper_doi, llm_usage, failed_sections = extract_datasets_from_pdf(
        pdf,
        model=args.model,
        include_references=not args.no_references,
        ocr_fallback=not args.no_ocr,
        enrich_urls=args.enrich_urls,
        backend=args.backend,
    )

    openalex_id = _openalex_id(pdf) if args.openalex_export else None
    output = {
        "id": file_id,
        "file": pdf.name,
        **({"openalex_id": openalex_id} if args.openalex_export else {}),
        "paper_doi": paper_doi,
        "das_found": das_found,
        "ocr_pages": ocr_pages,
        "failed_sections": failed_sections,
        **llm_usage.as_dict(),
        "datasets": [{**asdict(d), "vlm": args.model} for d in datasets],
    }
    text = json.dumps(_clean_values(output), indent=2, ensure_ascii=False)

    if not args.out and not args.quiet:
        print(text)

    rows = _result_rows(file_id, pdf, paper_doi, das_found, ocr_pages, datasets, args.model, llm_usage,
                        openalex_id)
    columns = _columns(args.openalex_export)
    with _defer_stop():
        target = None
        try:
            if args.out:
                target = out_path = Path(args.out)
                if out_path.is_dir():
                    target = out_path = out_path / (pdf.stem + ".json")
                out_path.write_text(text, encoding="utf-8")
                print(f"[info] wrote {out_path}", file=sys.stderr)
            if args.csv_output:
                target = args.csv_output
                _append_csv_rows(args.csv_output, rows, columns)
                print(f"[info] appended to {args.csv_output}", file=sys.stderr)
            if args.xlsx_output:
                target = args.xlsx_output
                _append_xlsx_rows(args.xlsx_output, rows, columns)
                print(f"[info] appended to {args.xlsx_output}", file=sys.stderr)
        except Exception as exc:
            # The same problem would hit every following PDF, so this is not a per-PDF error.
            raise OutputError(f"cannot write results to {target}: {type(exc).__name__}: {exc}") from exc

    return failed_sections


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(
        description="Extract dataset references from a scientific article PDF."
    )
    ap.add_argument("pdf", type=Path, nargs="?",
                    help="Path to the PDF file")
    ap.add_argument("--batch-dir", type=Path, default=None,
                    help="Process all PDFs in this directory")
    ap.add_argument("--input-zip", type=Path, default=None,
                    help="Process all PDFs inside this ZIP file (incl. sub-folders)")
    ap.add_argument("--backend", choices=["ollama", "vllm"], default="ollama",
                    help="LLM backend: local Ollama or a vLLM (OpenAI-compatible) server (default: ollama)")
    ap.add_argument("--model", default=None,
                    help=f"Model name (default: {default_model} for ollama, "
                         f"{vllm_default_model} for vllm)")
    ap.add_argument("--no-ocr", action="store_true",
                    help="Disable OCR fallback for image-based pages")
    ap.add_argument("--no-references", action="store_true",
                    help="Skip scanning the references section")
    ap.add_argument("--enrich-urls", action="store_true",
                    help="Fetch external URLs/DOIs from results and re-query the model to enrich records")
    ap.add_argument("--out", type=Path, default=None,
                    help="Write JSON to this file (single) or directory (batch) instead of stdout")
    ap.add_argument("--csv-output", type=Path, default=None,
                    help="Append results to this CSV file (one row per dataset)")
    ap.add_argument("--xlsx-output", type=Path, default=None,
                    help="Append results to this Excel (.xlsx) file (one row per dataset)")
    ap.add_argument("-q", "--quiet", action="store_true",
                    help="Do not print the JSON output to the screen")
    ap.add_argument("--max-consecutive-errors", type=int, default=5, metavar="N",
                    help="Stop a batch after N PDFs in a row have failed (default: 5, 0 = never stop)")
    ap.add_argument("--openalex-export", action="store_true",
                    help='Input PDFs are named by OpenAlex work id ("W123456.pdf"): add an '
                         'openalex_id column ("https://openalex.org/W123456") after "file"')
    ap.add_argument("--resume", action="store_true",
                    help="Batch: skip PDFs whose results are already in the output files "
                         "(--csv-output, --xlsx-output and/or --out), e.g. after an interrupted run")
    ap.add_argument("--no-server-check", action="store_true",
                    help="Do not check at start-up that the LLM server is reachable and serves the model")
    args = ap.parse_args()
    if args.model is None:
        args.model = vllm_default_model if args.backend == "vllm" else default_model

    sources = [x for x in (args.pdf, args.batch_dir, args.input_zip) if x]
    if len(sources) > 1:
        print("error: specify only one of: a pdf, --batch-dir or --input-zip", file=sys.stderr)
        return 1
    if not sources:
        ap.print_help()
        return 1
    if args.xlsx_output and args.xlsx_output.suffix.lower() != ".xlsx":
        print("error: --xlsx-output file must have a .xlsx extension", file=sys.stderr)
        return 1

    # Fail early (before any LLM calls) on problems with the output files.
    try:
        for path in (args.csv_output, args.xlsx_output):
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
        if args.out and args.pdf:            # single PDF: --out may be a file in a new folder
            (args.out if args.out.suffix == "" else args.out.parent).mkdir(parents=True, exist_ok=True)
        if args.csv_output and args.csv_output.exists() and args.csv_output.stat().st_size > 0:
            with args.csv_output.open(newline="", encoding="utf-8") as f:
                _check_header(args.csv_output, next(csv.reader(f), []), _columns(args.openalex_export))
        if args.xlsx_output and args.xlsx_output.exists() and args.xlsx_output.stat().st_size > 0:
            from openpyxl import load_workbook
            wb = load_workbook(args.xlsx_output, read_only=True)
            _check_header(args.xlsx_output, next(wb.active.iter_rows(min_row=1, max_row=1, values_only=True), ()),
                          _columns(args.openalex_export))
            wb.close()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ImportError:
        print("error: --xlsx-output requires openpyxl (pip install openpyxl)", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error: cannot use output file: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if args.resume and args.pdf:
        print("error: --resume only applies to --batch-dir and --input-zip", file=sys.stderr)
        return 1
    if args.resume and not (args.csv_output or args.xlsx_output or args.out):
        print("error: --resume needs --csv-output, --xlsx-output or --out to see what is done",
              file=sys.stderr)
        return 1
    if args.input_zip and not args.input_zip.is_file():
        print(f"error: {args.input_zip} not found", file=sys.stderr)
        return 1
    if args.input_zip and not zipfile.is_zipfile(args.input_zip):
        print(f"error: {args.input_zip} is not a valid ZIP file", file=sys.stderr)
        return 1
    if args.batch_dir and not args.batch_dir.is_dir():
        print(f"error: {args.batch_dir} is not a directory", file=sys.stderr)
        return 1
    if args.pdf and not args.pdf.is_file():
        print(f"error: {args.pdf} not found", file=sys.stderr)
        return 1

    signal.signal(signal.SIGINT, _on_stop_signal)
    signal.signal(signal.SIGTERM, _on_stop_signal)
    try:
        if not args.no_server_check:
            # Fail before any PDF work on a wrong URL, a rejected API key or a model the server lacks.
            backend = vllm_api if args.backend == "vllm" else ollama
            try:
                backend.check_server(args.model)
            except FatalLLMError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
        return _run(args)
    except KeyboardInterrupt:
        print(f"[warn] stopped by {_stop_name()}", file=sys.stderr)
        return _stop_exit_code()


def _run(args) -> int:
    if args.input_zip:
        with tempfile.TemporaryDirectory(prefix="extract_dataset_") as tmp:
            pdfs = _extract_zip_pdfs(args.input_zip, Path(tmp))
            if not pdfs:
                print(f"[info] no PDF files found in {args.input_zip}", file=sys.stderr)
                return 0
            return _process_batch(pdfs, args)

    if args.batch_dir:
        pdfs = sorted(args.batch_dir.glob("*.pdf"))
        if not pdfs:
            print(f"[info] no PDF files found in {args.batch_dir}", file=sys.stderr)
            return 0
        return _process_batch(pdfs, args)

    try:
        failed_sections = _process_one(args.pdf, args)
    except FatalLLMError as exc:
        print(f"error: LLM server rejected the request: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"error: {args.pdf.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if failed_sections:
        print(f"[warn] {args.pdf.name}: results are incomplete, LLM extraction failed for: "
              f"{', '.join(failed_sections)}", file=sys.stderr)
        return 1
    return 0


def _process_batch(pdfs: list[Path], args) -> int:
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    # Numbering is by position in the full sorted list, so ids stay the same across resumed runs.
    todo = list(enumerate(pdfs, 1))
    if args.resume:
        done_names = _already_processed(pdfs, args)
        todo = [(i, pdf) for i, pdf in todo if pdf.name not in done_names]
        print(f"[info] resume: {len(pdfs) - len(todo)} of {len(pdfs)} PDFs already processed, "
              f"{len(todo)} to go", file=sys.stderr)
    resumed_skip = len(pdfs) - len(todo)

    succeeded = 0
    failed: list[str] = []
    partial: list[str] = []
    consecutive = 0
    rc = 0
    attempted = 0
    for i, pdf in todo:
        print(f"[info] processing {i}/{len(pdfs)}: {pdf.name}", file=sys.stderr)
        try:
            failed_sections = _process_one(pdf, args, file_id=i)
        except KeyboardInterrupt:
            print(f"[warn] stopped by {_stop_name()} while processing {pdf.name} "
                  f"(its results were not written); re-run with --resume to continue",
                  file=sys.stderr)
            rc = _stop_exit_code()
            break
        except FatalLLMError as exc:
            # Bad API key, unknown model, wrong URL … every remaining PDF would fail the same way.
            print(f"error: LLM server rejected the request, stopping batch: {exc}", file=sys.stderr)
            attempted += 1
            failed.append(pdf.name)
            rc = 2
            break
        except OutputError as exc:
            print(f"error: {pdf.name}: {exc}; stopping batch", file=sys.stderr)
            attempted += 1
            failed.append(pdf.name)
            rc = 2
            break
        except Exception as exc:
            print(f"error: {pdf.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            failed_sections = None
        attempted += 1
        if failed_sections is not None:
            succeeded += 1
            consecutive = 0
            if failed_sections:
                partial.append(f"{pdf.name} ({', '.join(failed_sections)})")
            continue
        failed.append(pdf.name)
        consecutive += 1
        if args.max_consecutive_errors and consecutive >= args.max_consecutive_errors:
            print(f"error: {consecutive} PDFs in a row failed, stopping batch "
                  f"(see errors above; change with --max-consecutive-errors)", file=sys.stderr)
            rc = 2
            break

    not_processed = len(todo) - attempted
    print(f"[info] done: {succeeded} succeeded"
          + (f" ({len(partial)} incomplete)" if partial else "")
          + f", {len(failed)} failed"
          + (f", {not_processed} not processed" if not_processed else "")
          + (f", {resumed_skip} skipped (already processed)" if resumed_skip else ""),
          file=sys.stderr)
    if partial:
        print("[info] incomplete files (LLM failed for a section): " + "; ".join(partial), file=sys.stderr)
    if failed:
        print("[info] failed files: " + ", ".join(failed), file=sys.stderr)
    if rc:
        return rc
    return 1 if failed or partial else 0
