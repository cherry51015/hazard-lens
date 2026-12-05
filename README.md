# Hazard Lens: pre-task safety warnings from accident reports (Case 5)

Type tomorrow's planned work in one sentence. Hazard Lens shows the 3 most similar real construction
accidents, the dangers they share, and the safety controls those reports say were missing. Every line is
quoted from a real OSHA report with its record ID, and everything runs on your own machine with
open-weight models.

- **Slides:** [`Case5_presentation.pptx`](Case5_presentation.pptx)
- **Every decision and assumption:** [`NOTES.md`](NOTES.md)

## Run the demo (4 commands)

```
git clone https://github.com/cherry51015/hazard-lens
cd hazard-lens
pip install -r requirements.txt
uvicorn app:app --port 8000
```

Open http://localhost:8000, type the planned work (or click an example) and press **Show me the risks**.

- No GPU and no data download needed: the extracted labels and search index are in the repo.
- The first start downloads two small open-weight models (about 1.5 GB), then it runs offline.
- Start-up takes about 30 seconds. A new search takes about 5 seconds on a laptop CPU; the examples answer at once.
- With Docker instead: `docker build -t hazard-lens .` then `docker run -p 7860:7860 hazard-lens`, and open http://localhost:7860.

## Results

**1. Extraction:** 149 hand-labelled test reports (bootstrap 95% interval for the LLM).

| Field | Keyword baseline | LLM (Qwen2.5-7B, 4-bit) |
|---|---|---|
| Cause | 77% | **93%** (89–97%) |
| Activity | 48% | **57%** (48–65%) |
| Equipment | 71% | **84%** (78–89%) |
| Missing control | 80% | **88%** (82–93%) |

**2. Pre-task warning:** 20 test queries; 136 results judged without knowing which method found them.

| Method | Precision@3 | nDCG@3 | Queries with no useful result |
|---|---|---|---|
| BM25 (words) | 0.88 | 0.79 | 0 |
| Embeddings (meaning) | 0.90 | 0.78 | 0 |
| Hybrid (both, RRF) | **0.92** | **0.84** | 0 |
| Hybrid + re-ranker (used in the demo) | **0.92** | 0.83 | 0 |

**3. Label quality:** a second person labelled 50 of the 150 test reports independently.

| Field | Agreement | Cohen's kappa |
|---|---|---|
| Cause | 100% | 1.00 |
| Activity | 96% | 0.96 |
| Equipment | 100% | 1.00 |
| Missing control | 98% | 0.95 |

## Key findings

- **The LLM beats keyword rules on every field**, by up to 16 points (cause 77% → 93%).
- **Making the model quote its evidence was the biggest win.** The code keeps a missing control only if the
  quote is really in the report and contains a failure word (not, no, without, unguarded…). This took
  missing-control accuracy from **48% to 88%** and removed invented quotes such as "was not tied off".
- **Words + meaning beats either alone** for search. Every test query gets at least one useful report in its top 3.
- **What the reports show:** 71% of the 1,067 reports are deaths. Roofing + fall is the most common pair
  (144 reports), and road work + struck by has a death share of 0.86, which matters for a road builder.
- **What they cannot show:** how risky an activity is. There are no worker-hours in the data, so "most
  reports" is not "most dangerous" ([`results/risk_analysis.md`](results/risk_analysis.md)).

## How I got here: main decisions

| Decision | Why | Outcome |
|---|---|---|
| Locked 150 random test reports before labelling anything | No peeking at the test set | All scores are on unseen reports |
| Input is the narrative only; OSHA's coded fields opened only after the system was built | The short OSHA headlines often give away the cause | Coded fields used only as a consistency check (my answer key agrees with them on 83%) |
| Qwen2.5-7B-Instruct, 4-bit | Open-weight, commercial licence, fits a free T4 GPU, so the data never leaves our server | 1,076 reports in about 92 minutes, 99.6% valid JSON |
| Evidence check on every label | Without it the model named a control for almost every fall | Missing control 48% → 88% |
| Second full run with a "copy the task first" step for activity | Activity was the weakest field | 0.57 → 0.58, but cause fell 0.93 → 0.90, so I kept run 1 (both are scored) |
| Hybrid search (BM25 + bge embeddings, RRF) + bge re-ranker | Exact site words and meaning both matter | Best precision@3 (0.92), plus a match score that flags weak matches |
| Warning built from a template, no text generation | Every claim must come from a real report | Zero made-up claims |
| Removed 9 near-duplicate accidents | The same accident was filed twice | 1,067 accidents in the analysis and the search |

## Honest limits

- **Activity is the weakest field (57%).** It is not that the model can't read the task: when the report
  names the task, it gets **71%** right (the baseline gets 54%). The misses come from the 38 test reports that
  never say what the worker was doing. There the model names a trade from the place ("fell onto a concrete
  floor" → concrete work) instead of saying "not stated". My two labellers agreed 96% of the time, so the
  labels themselves are clear. Fix next: merge the trades with blurry edges and label more non-test reports.
- US data from 2015–2017: the patterns carry over to Indian sites, the numbers do not.
- The search results were judged by one person, on 20 queries.
- Many reports never say which control was missing, so the warning says so instead of guessing.

## Reproduce the full pipeline

Put `OSHA HSE DATA_ALL ABSTRACTS 15-17_FINAL.csv` from the
[Kaggle dataset](https://www.kaggle.com/datasets/ruqaiyaship/osha-accident-and-injury-data-1517) in `data/raw/`, then:

```
python data.py        # load, keep construction, clean, lock the 150 test records
python baseline.py    # keyword baseline on every record
python evaluate.py    # agreement, baseline vs LLM scores, OSHA check, error list -> results/
python analyze.py     # activity-cause pairs, death shares -> results/
python retrieve.py --evaluate   # 20 test queries: precision@3 / nDCG@3
```

The LLM step (`extract.py`) needs a GPU. Its output, `data/llm_predictions.csv`, is already in the repo.

<details>
<summary>Running the LLM extraction on Google Colab or Kaggle</summary>

1. In Google Drive create a folder `case5` with `schema.py`, `extract.py` and `data/reports.parquet`.
2. Open a Colab notebook → Runtime → Change runtime type → **T4 GPU**, then run:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   %cd /content/drive/MyDrive/case5
   !pip install -q -U bitsandbytes accelerate transformers
   !python extract.py --limit 20 --out data/test_run.csv   # quick check first
   !python extract.py --out data/llm_predictions.csv       # all records, about 1.5 hours
   ```
   If Colab disconnects, run it again: saved records are skipped.
3. Copy `data/llm_predictions.csv` back into this repo's `data/` folder.

On Kaggle: upload the same three files as a dataset, choose **GPU T4 x2**, copy them to `/kaggle/working`
(the input folder is read-only), and use **Save Version → Save & Run All** so the output is kept.
</details>

## Files

| File | What it does |
|---|---|
| `data.py` | Load, filter to construction, clean, split off the 150 test records, lock the coded fields |
| `schema.py` | The label scheme, value checks, the LLM prompt, labelling sheets |
| `baseline.py` | Keyword-rule baseline |
| `extract.py` | LLM extraction with Qwen2.5-7B-Instruct (4-bit) and the evidence check |
| `evaluate.py` | Kappa, accuracy / macro-F1 with bootstrap intervals, confusion matrices, OSHA check, error list |
| `analyze.py` | Activity-cause pairs and death shares |
| `retrieve.py` | Pre-task warning search (BM25 + embeddings + re-ranker) and its evaluation |
| `app.py`, `frontend/index.html` | The demo: FastAPI service and the one-page site |
| `Dockerfile` | Container for the demo |
| `labels/` | My 150 hand labels and the second labeller's 50 |
| `labelling_guide.md` | Rules and examples for labelling |
| `results/` | All scores, confusion matrices, judgements, [error analysis](results/error_analysis.md) and [risk analysis](results/risk_analysis.md) |
| `design_multilingual.md` | Adapting the system to near-misses in English, Hindi and Marathi |
| `NOTES.md` | Every assumption and decision, and every tool used |
