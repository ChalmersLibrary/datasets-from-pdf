# datasets-from-pdf
Proof-of-concept app to try and extract data availability information from a published paper in PDF format, by using Python, [Ollama LLM](https://ollama.com/) and/or a vLLM - such as [LiteLLM API](https://docs.litellm.ai/docs/) - chatbot. Using another (external) API service would work, but might require some changes to the code.      

The app will try and extract the text from the PDF (or OCR if text extraction fails). It will then look for data and/or code information in Data Availability Statement (similair) or References sections (see *sections.py*) and analyze the results. The response is returned as JSON and can also be written to a CSV file (see below).   
The prompts (`EXTRACT_PROMPT` and `ENRICH_PROMPT`) can be modified in *extract_dataset/models.py*; they are used by both backends.

**Requirements**  
- Ollama LLM (latest version, installed and running locally or boxed)   
*or*   
- Access to a vLLM service (hosting a suitable model)
- Models (tested): qwen3.5 (default), gemma-4-31B, Qwen3.6-35B (much better, but require a more resources) or qwen2.M5:7b (faster but probably less efficient)
- PyMuPDF (for data extraction)
- Tesseract (recommended, OCR fallback for image PDF:s, require PyMuPDF >= 1.19).   

**Installation (Ollama)**    

Install Ollama (latest version for your o/s, if not using vLLM)   
 [download and installation instructions](https://ollama.com/download)  

Start Ollama    
```
ollama serve 
```   
Download the model   
```
ollama pull qwen3.5:latest
```    
Install python dependencies    
```
pip install pymupdf requests
```   

Install Tesseract (for OCR, recommended)    
[download and installation instructions](https://tesseract-ocr.github.io/tessdoc/Installation.html)    

Test
``` 
ollama run qwen3.5 "Please print Hello world! to the screen"
```    
       

**Usage**    

- single PDF    
```
python -m main paper.pdf
```

- single PDF with vLLM   
```
python -m main --backend vllm pdfs/paper.pdf 
```   

- batch, JSON written as output    
```
python -m main --batch-dir ./pdf_files
```

- batch, output written to a CSV file (JSON to screen)       
```
python -m main --batch-dir ./pdf_files --csv-output ./results/output.csv
```    

- batch, output written to an Excel file, no JSON to screen
```
python -m main --batch-dir ./pdf_files --xlsx-output ./results/output.xlsx --quiet
```

- PDFs read from a ZIP file, output written to CSV and Excel
```
python -m main --input-zip ./zipdir/my_files.zip --csv-output ./results/output.csv --xlsx-output ./results/output.xlsx
```

- batch, JSON files written to a separate output dir    
```
python -m main --batch-dir ./pdf_files --out ./results   
``` 

- use the vLLM API     
```
python -m main paper.pdf --backend vllm      
```   

- batch vLLM, output written to a CSV file (JSON to screen)       
```
python -m main --batch-dir ./pdf_files --csv-output ./results/output.csv --backend vllm    
```    

- batch vLLM, files read from ZIP and output written to a MS Excel file (without printing JSON to screen)       
```
python -m main --input-zip ./pdf_files/files.zip --xlsx-output ./results/output.xlsx --backend vllm --quiet       
``` 
    
**Arguments**

| Argument | Description |
|---|---|
| `pdf` | Path to the PDF file |
| `--backend` | default: ollama, use *vllm* to use the vLLM version |    
| `--batch-dir` | Path to directory containing PDF:s for batch processing |
| `--input-zip` | Path to a ZIP file containing PDF:s for batch processing (sub-folders included) |
| `--out` | Path to output directory (if not current) |
| `--csv-output` | Path to output CSV file (incl. directory + file name); appended to if it exists |
| `--xlsx-output` | Path to output Excel file (incl. directory + file name, `.xlsx`); appended to if it exists |
| `--openalex-export` | If pdf files are exported from Open Alex (i.e. *W123456.pdf*) the column *openalex_id* will be added to output. |   
| `-q`, `--quiet` | Do not print JSON output to the screen |
| `--max-consecutive-errors N` | Stop a batch after N PDFs in a row have failed (default: 5, 0 = never). A batch also stops at once if the LLM server rejects the API key or model (401/403/404). Temporary errors (timeouts, dropped connections, 429, 5xx) are first retried `VLLM_RETRIES` times (default 4, set in `.env`) |
| `--resume` | Batch: skip PDFs that are already in the output (`--csv-output`, `--xlsx-output` and/or `--out`; with several, a PDF must be in all of them). Use it to continue a run that was stopped, e.g. by the SLURM time limit. PDFs are matched by file name and keep the same `id` as in the first run |
| `--no-server-check` | Skip the start-up check (see below) |
| `--model MODEL` | Ollama model name (default: `qwen3.5`) |
| `--enrich-urls` | Try and also extract metadata from found data publications for more correct output (slower) |
| `--no-ocr` | Disable OCR fallback for image-based pages |
| `--no-references` | Skip scanning the references section |
     
**Errors and interrupted runs**

- Before the first PDF, the tool checks that the LLM server is reachable, accepts the API key and serves `--model` (`/v1/models` for vLLM/LiteLLM, `/api/tags` for Ollama). If not, it stops with exit code 2.
- If the LLM call fails for one section (e.g. the reference list is longer than the model's context), the datasets from the other section are still written. The PDF is reported as *incomplete* and the section is listed in `failed_sections` in the JSON output. If every section fails, the PDF counts as failed.
- Ctrl-C or SIGTERM (which SLURM sends at the time limit) stops the run after the current results have been written, so a PDF never ends up in the CSV but not in the Excel file. The summary is printed, and the exit code is 130 (Ctrl-C) or 143 (SIGTERM). Run the same command with `--resume` to continue.
- If the results cannot be written (disk full, unreadable xlsx …), the batch stops with exit code 2 instead of failing every following PDF.
- An xlsx file made by older versions may fail to open with `ParseError: not well-formed (invalid token)`. Rebuild it from the CSV of the same run (which holds every row): `python -m extract_dataset.csv_to_xlsx results/output.csv results/output_rebuilt.xlsx`
- Exit codes: 0 = all OK, 1 = some PDFs failed or are incomplete, 2 = batch stopped (LLM server problem or too many failures in a row).

**Response (dataset, JSON)**

| Field | Description |
|---|---|    
| id | sequence number of the PDF in this run (1, 2, 3 …), the same on all rows from one PDF; matches the `processing N/M` log lines (integer) |
| file | PDF file name (string) |   
| openalex_id | optional, see *Arguments* above (string) |   
| paper_doi | PDF (paper) DOI as read from the file (if available) (string) |   
| name | short descriptive name of the dataset (string, or null) |
| repository | where it is hosted, e.g. "Zenodo", "Figshare", "GenBank", "Dryad", "GitHub", "institutional repository" (string, or null) |
| identifier | DOI, accession number, or similar persistent ID (string, or null) |
| url | URL (if present) (string, or null) |    
| license | License information (if present) (string, or null) |
| created_by_authors | 1 if the authors created/generated this dataset in this study, 0 if they reused an existing dataset, null if unclear |
| source_section | "data_availability" or "references" |
| is_open | 1 if data seems to be openly accessible, 0 otherwise, null if unclear |
| is_code | 1 if dataset seems to be software code, 0 otherwise |
| is_supplementary | 1 if dataset seems to be a supplement to the paper, 0 otherwise |
| notes | short quote (max ~200 chars) from the text that supports this entry |
| vlm | model used for the extraction, e.g. "qwen3.5" (string) |
| response_time | total seconds spent waiting for the LLM for this paper, summed over all calls (number) |
| prompt_tokens | total prompt (input) tokens for this paper, summed over all calls (integer, or null if not reported by the server) |
| completion_tokens | total completion (output) tokens for this paper, summed over all calls (integer, or null if not reported by the server) |    

**Sample output (json, paper)**   

```
% python -m main "pdf_files/test.pdf --enrich-urls"             
[info] Extracted 125749 chars from PDF (OCR on 0 page(s))
[info] Found Data Availability section (3737 chars)
[info] No References section found.
[info] Fetching https://doi.org/10.5281/zenodo.123456
[info] Fetching https://github.com/MeaningOfLifeLab/First_project/
{
  "id": 1,
  "pdf": "pdf_files/test.pdf",
  "paper_doi": "10.1016/j.jss.2022.xxx",
  "das_found": 1,
  "ocr_pages": [],
  "response_time": "12.2",
  "prompt_tokens": 2417,
  "completion_tokens": 658,
  "datasets": [
    {
      "name": "Stimuli recordings and study data",
      "repository": "Zenodo",
      "identifier": "10.5281/zenodo.123456",
      "url": "https://doi.org/10.5281/zenodo.123456",
      "license": "CC-BY-4.0",
      "created_by_authors": 1,
      "source_section": "data_availability_statement",
      "notes": "All stimuli recordings and the data that support the ﬁndings of this study are openly available in Zenodo at https://doi.org/10.5281/zenodo.123456",
      "is_open": 1,
      "is_code": 0,
      "is_supplementary": 0
    },
    {
      "name": "R script for figure generation",
      "repository": "GitHub",
      "url": "https://github.com/MeaningOfLifeLab/First_project/",
      "license": "MIT",
      "created_by_authors": 1,
      "source_section": "data_availability_statement",
      "notes": "R script for ﬁgure generation is also provided in the github repository at https://github.com/MeaningOfLifeLab/First_project/",
      "is_open": 1,
      "is_code": 1,
      "is_supplementary": 0
    }
  ]
}
```
 
