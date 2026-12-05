---
title: Hazard Lens
emoji: 🦺
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Pre-task safety briefing from past accident reports
---

# Hazard Lens: pre-task safety warnings from accident reports (Case 5)

Turns free-text OSHA construction accident reports into structured causes, and warns a site team
before work starts with similar past accidents and the controls those reports say were missing.
Every claim in a warning is quoted from a real report, and everything runs on your own server.

Code: https://github.com/cherry51015/hazard-lens

## Results

Extraction, accuracy on 149 hand-labelled test records (95% bootstrap interval for the LLM):

| Field | Keyword baseline | LLM (Qwen2.5-7B, 4-bit) |
|---|---|---|
| cause | 0.77 | 0.93 (0.89–0.97) |
| activity | 0.48 | 0.57 (0.48–0.65) |
| equipment | 0.71 | 0.84 (0.78–0.89) |
| missing control | 0.80 | 0.88 (0.82–0.93) |

A second LLM run with a task step for activity scored 0.90 / 0.58 / 0.84 / 0.87, so I kept the first run
(details in `NOTES.md` and `results/error_analysis.md`).

Pre-task warning, 20 test queries judged for relevance:

| Method | Precision@3 | nDCG@3 |
|---|---|---|
| BM25 | 0.88 | 0.79 |
| Embeddings | 0.90 | 0.78 |
| Hybrid (RRF) | 0.92 | 0.84 |
| Hybrid + re-ranker (used in the demo) | 0.92 | 0.83 |

Slides: `Case5_presentation.pptx`.

## Setup

1. Download the dataset from Kaggle:
   https://www.kaggle.com/datasets/ruqaiyaship/osha-accident-and-injury-data-1517
   and put `OSHA HSE DATA_ALL ABSTRACTS 15-17_FINAL.csv` in `data/raw/`.
2. Install and run:

```
pip install -r requirements.txt
python data.py        # load, keep construction, clean, lock the 150 test records
python schema.py      # create the blank labelling sheets (never overwrites)
python baseline.py    # keyword baseline on every record
python evaluate.py    # agreement, baseline vs LLM scores, OSHA check, error list -> results/
python analyze.py     # Task 3: activity-cause pairs, deaths vs serious injuries -> results/
python retrieve.py "Shuttering for a bridge pier at 8 m height with a crane working nearby"
python retrieve.py --evaluate   # 20 test queries: judging sheet, then precision@3 / nDCG@3
```

## Demo: pre-task warning

```
pip install -r requirements.txt
uvicorn app:app --port 8000
```

Open http://localhost:8000, type tomorrow's planned work in one sentence and press **Show me the risks**,
or click one of the example jobs.
The API itself is at http://localhost:8000/docs:

| Endpoint | What it does |
|---|---|
| `POST /warn` | `{"query": "..."}` → the 3 most similar past accidents (quoted, with record IDs) and the controls those reports say were missing |
| `GET /record/{record_id}` | One full report with its labels, e.g. `/record/R00012` |
| `GET /examples` | Example searches shown on the page |
| `GET /health` | Is the service ready |

Start-up takes about 30 seconds (loading the models). The first start downloads two open-weight models
(about 1.5 GB in total) from Hugging Face; after that it runs offline. A new query takes about 5 seconds on
a laptop CPU; the example searches answer at once. No GPU is needed: the labels are read from the saved `data/llm_predictions.csv`.

With Docker (the same image runs the Hugging Face Space). The models are downloaded while building, so the
container starts offline:

```
docker build -t hazard-lens .
docker run -p 7860:7860 hazard-lens
```

Then open http://localhost:7860. It needs about 3 GB of memory.

## LLM extraction on Google Colab (one time only)

The output, `data/llm_predictions.csv`, is saved in this repo, so you do **not** need to rerun this
to use the demo. These steps are for reproducing it.

1. **Put the files on Google Drive.** In Drive create a folder `case5`, and inside it upload:
   `schema.py`, `extract.py`, and a subfolder `data/` containing `reports.parquet`.
2. **Open a new Colab notebook** → Runtime → Change runtime type → **T4 GPU**.
3. **Cell 1: connect Drive and go to the folder**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   %cd /content/drive/MyDrive/case5
   ```
4. **Cell 2: install the 4-bit library**
   ```python
   !pip install -q -U bitsandbytes accelerate transformers
   ```
5. **Cell 3: quick test on 20 records** (the first run also downloads the model, ~5 GB)
   ```python
   !python extract.py --limit 20 --out data/test_run.csv
   import pandas as pd; pd.read_csv('data/test_run.csv').head(20)
   ```
   Check that the labels look sensible and `valid_json` is True.
6. **Cell 4: full run** (all 1,076 records; expect roughly 45–90 minutes on a T4)
   ```python
   !python extract.py --out data/llm_predictions.csv
   ```
   If Colab disconnects, run cells 1, 2 and 4 again. Saved records are skipped, so it continues
   where it stopped. Results are on Drive, so nothing is lost.
7. **Download** `data/llm_predictions.csv` from Drive into this repo's `data/` folder.

**Kaggle instead of Colab.** If Colab's free GPU limit runs out, a Kaggle notebook works the same way:
upload `schema.py`, `extract.py` and `data/reports.parquet` as a Kaggle dataset, set the accelerator to
**GPU T4 x2** (TPU and CPU are far too slow), copy the files to `/kaggle/working` (the input folder is
read-only), and use **Save Version → Save & Run All** so the output is kept when the session ends.
Download the file from the version's **Output** tab.

## Files

| File | What it does |
|---|---|
| `data.py` | Load, filter to construction, clean, split off the 150 test records, lock the coded fields |
| `schema.py` | The label scheme (single source), value checks, the LLM prompt, labelling sheets |
| `baseline.py` | Keyword-rule baseline, with the words that triggered each label |
| `extract.py` | LLM extraction with Qwen2.5-7B-Instruct (4-bit), JSON checked against the scheme, resumable |
| `evaluate.py` | Kappa, accuracy / macro-F1 with bootstrap intervals, confusion matrices, OSHA consistency, LLM error list |
| `analyze.py` | Task 3: which activity-cause pairs come up most, death share with intervals |
| `app.py` | The demo: FastAPI service for the pre-task warning |
| `frontend/index.html` | The demo page (one file, calls the API) |
| `Dockerfile` | Container for the demo, used for the Hugging Face Space |
| `retrieve.py` | Task 4: pre-task warning (BM25 + embeddings + re-ranker), quotes 3 past accidents and their missing controls |
| `data/test_queries.csv` | The 20 test queries for the warning tool |
| `results/error_analysis.md` | What the LLM gets wrong and why |
| `results/risk_analysis.md` | What the data can and cannot say about risk |
| `design_multilingual.md` | Task 5: adapting the system to Rodic's near-misses in English, Hindi and Marathi |
| `labelling_guide.md` | Rules and examples for hand labelling |
| `NOTES.md` | Every assumption and decision, and every tool / AI assistant used |
| `Case5_presentation.pptx` | The slides |
