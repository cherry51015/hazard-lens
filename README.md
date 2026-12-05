# Hazard Lens: pre-task safety warnings from accident reports (Case 5)

**Know the risk before work starts.** Type tomorrow's planned work in one sentence, for example
*"Digging a trench"*. Hazard Lens answers in seconds with a safety briefing built from real construction
accidents: the main dangers, a checklist of the safety steps those reports say were missing, and the
3 most similar accidents quoted word for word with their record IDs. Nothing in it is made up, and it all
runs on your own machine with open-weight models.

| ▶ [Watch the demo video](https://drive.google.com/file/d/13hkpMGlB2wDBcCjswPkWBkxHKJFOYBCv/view?usp=sharing) | 📊 [Slides](https://docs.google.com/presentation/d/1A71S7h2BU4qezqP82Fv-vM-6xD5KgXIJ/edit?usp=sharing) | 🚀 [Run it in 4 commands](#run-the-demo) | 📝 [Every decision](NOTES.md) |
|---|---|---|---|

![The safety briefing for "Working in a trench to connect a sewer pipe"](docs/demo.png)

## Highlights

| | |
|---|---|
| **93%** | of accident causes read correctly from free text by the LLM (keyword rules: 77%) |
| **48% → 88%** | missing-control accuracy after I made the model quote its evidence |
| **92%** | of the top-3 search results judged useful on 20 test queries; no query came back without a useful match |
| **0** | made-up claims: every line of a warning is a quote from a real report, with its ID |
| **0.95–1.00** | Cohen's kappa between me and a second labeller, so the answer key is solid |
| **100% local** | open-weight models (Qwen2.5-7B, bge), no data leaves the server |

## The problem, and what I built

Site teams run a toolbox talk before risky work, but the talk is the same every day and workers stop
listening. Thousands of real accident stories exist, but they are free text that nobody can search or count.
Safety data is sensitive, so everything has to run on our own server.

I built it in three steps:

1. **Extract.** An open-weight LLM reads each of the 1,076 OSHA construction reports and fills in four
   fields: cause, activity, equipment and the missing safety control. It must quote its evidence, and my code
   checks that quote.
2. **Search.** Tomorrow's planned work is matched to the most similar past accidents, using both the words
   (BM25) and the meaning (embeddings), then re-ranked.
3. **Warn.** A one-page safety briefing: the dangers seen in the 10 closest accidents, the controls those
   reports say were missing (with their own words), and the 3 closest reports in full.

```mermaid
flowchart LR
    A[1,076 OSHA<br>accident reports] --> B[Qwen2.5-7B<br>extracts 4 fields]
    B --> C{Evidence check:<br>quote in report +<br>failure word?}
    C -->|yes| D[Label kept]
    C -->|no| E[Set to unclear]
    F[Planned work,<br>one sentence] --> G[BM25 + embeddings<br>+ re-ranker]
    D --> G
    G --> H[Safety briefing:<br>dangers, checklist,<br>3 quoted accidents]
```

## Run the demo

You need Python 3.10 or newer. No GPU and no data download: the extracted labels and the search index are in the repo.

```
git clone https://github.com/cherry51015/hazard-lens
cd hazard-lens
pip install -r requirements.txt
uvicorn app:app --port 8000
```

Open **http://localhost:8000**, type the planned work (or click one of the example jobs) and press
**Show me the risks**.

- The first start downloads two small open-weight models (about 1.5 GB), then it runs offline.
- Start-up takes about 30 seconds. A new search takes about 5 seconds on a laptop CPU; the example jobs answer at once.
- Good first searches: *Digging a trench*, *Lifting steel beams with a mobile crane*, *Road crew working behind a reversing dump truck*.
- With Docker instead: `docker build -t hazard-lens .` then `docker run -p 7860:7860 hazard-lens`, and open http://localhost:7860.

The API is documented at http://localhost:8000/docs:

| Endpoint | What it does |
|---|---|
| `POST /warn` | `{"query": "..."}` → dangers, missing controls and the 3 closest accidents, all quoted with record IDs |
| `GET /record/{record_id}` | One full report with its labels, e.g. `/record/R00012` |
| `GET /examples` | The example jobs shown on the page |
| `GET /health` | Is the service ready |

## How it works

### 1. Data: 4,847 rows → 1,076 construction reports → 150 locked test reports
- Kept the rows OSHA coded as construction, removed duplicates, and fixed 186 narratives that repeated their own ending.
- Drew 150 test reports at random with a fixed seed and **locked them before labelling anything**.
- The model only sees the narrative. OSHA's short headlines and coded fields often give away the cause, so I
  kept them in a separate file and opened them only after the system was built, as a consistency check.
- Later I found 9 accidents filed twice under different IDs and removed them, leaving 1,067 for the analysis and the search.

### 2. Labels: a small scheme, labelled by hand, checked by a second person
| Field | Values | Rule |
|---|---|---|
| Cause | 6 (fall from height, struck by, caught in, electrocution…) | Follows OSHA's own event types |
| Activity | 13 (roofing, trenching, road work, steel erection…) | The worker's task, not the place |
| Equipment | 10 (ladder, scaffold, crane, vehicle…) | "None" is not "not stated" |
| Missing control | 9 (fall protection, cave-in protection…) | Only if the report says it was missing; otherwise "unclear" |

I labelled all 150 test reports following [`labelling_guide.md`](labelling_guide.md); a second person labelled
50 of them on their own. Agreement: cause 100%, activity 96%, equipment 100%, missing control 98%.

### 3. Extraction: an open-weight LLM that must show its evidence
- **Model:** Qwen2.5-7B-Instruct in 4-bit. It is open-weight with a commercial licence and fits a free T4 GPU.
  It labelled all 1,076 reports in about 92 minutes, with valid JSON 99.6% of the time.
- **Evidence check:** for each missing control the model must quote the exact words. My code keeps the label
  only if the quote really is in the report **and** contains a failure word (not, no, without, removed,
  unguarded…). Without this check the model named a control for nearly every fall, and even invented quotes
  such as "was not tied off" in reports that never say it.
- **Baseline:** keyword rules, with the words that triggered each label, so the two can be compared field by field.

A real test report (R03854): *"A crane was picking up a 5 ton generator and **2 of 4 synthetic web slings broke**,
flipping the generator … onto the employee."* The LLM labels it struck by / material handling / crane /
load securing and quotes the bold words; the keyword rules get 1 of the 4 fields right.

### 4. Search: words + meaning + a re-ranker
- **BM25** catches exact site words (trench, asphalt); **bge-base embeddings** catch the meaning when the words
  differ. The two lists are merged with reciprocal rank fusion, and a **bge-reranker-base** cross-encoder re-reads the top 20.
- Indian site words are expanded to the US words in the reports (shuttering → formwork, hydra → crane).
- A match score below 0.05 is shown as a weak match, so the user knows when the reports don't cover the job.

### 5. The warning: a template, not generated text
The briefing is filled from the retrieved reports only, so every claim can be traced to a record ID. If no
report states a missing control, the briefing says so instead of guessing.

## Results

**Extraction:** 149 hand-labelled test reports; 95% bootstrap interval for the LLM.

| Field | Keyword baseline | LLM (Qwen2.5-7B, 4-bit) |
|---|---|---|
| Cause | 77% | **93%** (89–97%) |
| Activity | 48% | **57%** (48–65%) |
| Equipment | 71% | **84%** (78–89%) |
| Missing control | 80% | **88%** (82–93%) |
| Missing control, macro-F1 | 0.29 | **0.59** |

**Pre-task warning:** 20 test queries; 136 results judged without knowing which method found them
(2 = same work and hazard, 1 = partly useful, 0 = not useful).

| Method | Precision@3 | nDCG@3 | Queries with no useful result |
|---|---|---|---|
| BM25 (words) | 0.88 | 0.79 | 0 |
| Embeddings (meaning) | 0.90 | 0.78 | 0 |
| Hybrid (both, RRF) | **0.92** | **0.84** | 0 |
| Hybrid + re-ranker (used in the demo) | **0.92** | 0.83 | 0 |

**OSHA's own codes as a check:** my answer key agrees with OSHA's event type on 83% of test reports, and the
LLM agrees on 82% of all reports. They are a check, not the truth: OSHA codes some chains of events differently.

All numbers, intervals and confusion matrices are in [`results/`](results); the errors are explained in
[`results/error_analysis.md`](results/error_analysis.md).

## What the data says, and what it cannot say

| Activity + cause | Reports |
|---|---|
| Roofing + fall | 144 |
| Material handling + fall | 80 |
| Framing + fall | 61 |
| Material handling + struck by | 61 |
| Steel erection + fall | 58 |
| Trenching + caught in | 53 |

- 71% of the 1,067 reports are deaths; OSHA only requires the most serious cases to be reported.
- Share of deaths by cause: electrocution 0.89, caught in 0.73, struck by 0.71, fall from height 0.66.
- **Road work + struck by has a death share of 0.86.** Road work is Rodic's core business, so this is the
  pair I would put first in a toolbox talk.
- **Counts are not risk.** Risk needs exposure (worker-hours per activity) and this file has none, so roofing
  tops the list partly because a lot of people do roofing. The reports are good for one thing: showing which
  accident patterns repeat and which controls were missing. That is exactly what a toolbox talk needs.
  Full write-up: [`results/risk_analysis.md`](results/risk_analysis.md).

## How I got here: main decisions

| Decision | Why | Outcome |
|---|---|---|
| Locked the test set before labelling | No peeking at test data | All scores are on unseen reports |
| Narrative only as input | OSHA headlines give away the cause | A fair test of reading free text |
| Qwen2.5-7B, 4-bit | Open-weight, runs on our own server and a free GPU | 1,076 reports in about 92 minutes |
| Evidence check on every label | The model over-claimed missing controls | Missing control 48% → 88% |
| Second full run with a "copy the task first" step for activity | Activity was the weakest field | 0.57 → 0.58, but cause fell 0.93 → 0.90, so I kept run 1 (both are scored) |
| Hybrid search + re-ranker | Site words and meaning both matter | Best precision@3, plus a weak-match flag |
| Template warning, no text generation | Every claim must come from a real report | Zero made-up claims |
| Removed 9 accidents filed twice | Duplicates inflate counts and search results | 1,067 clean accidents |

## Honest limits

- **Activity is the weakest field (57%).** When the report names the task, the model gets **71%** right
  (keyword rules: 54%). The misses are mostly the 38 test reports that never say what the worker was doing:
  the model names a trade from the place ("fell onto a concrete floor" → concrete work) instead of "not
  stated". My two labellers agreed 96% on activity, so the labels themselves are clear. Next I would merge the
  trades with blurry edges and label more non-test reports.
- US data from 2015–2017: the accident patterns carry over to Indian sites, the numbers do not.
- The search results were judged by one person, on 20 queries.
- Many reports never say which control was missing, so the warning says so instead of guessing.

## For Rodic's own sites

How I would adapt this to near-misses written in English, Hindi and Marathi, with only a few hundred records
(full answer: [`design_multilingual.md`](design_multilingual.md)):

1. **Multilingual models:** extract from the original text with no translation first; search with
   multilingual embeddings (bge-m3) so a Hindi query finds an English or Marathi report.
2. **Test, don't train:** use the few hundred records as a locked test set labelled by Hindi and Marathi
   speakers, with scores per language.
3. **A three-language site glossary** (shuttering, paad, hydra…) plus Hindi and Marathi failure words for the evidence check.
4. **Own reports first:** Rodic's near-misses before OSHA's, quoted in the original language.

Rodic knows its own worker-hours, so near-misses per 1,000 hours would finally give a real risk rate, which the OSHA data never can.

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
| `results/` | All scores, confusion matrices, judgements, error analysis and risk analysis |
| `design_multilingual.md` | Adapting the system to near-misses in English, Hindi and Marathi |
| `NOTES.md` | Every assumption and decision, and every tool used |
| `Case5_presentation.pptx` | The slides (also on [Google Slides](https://docs.google.com/presentation/d/1A71S7h2BU4qezqP82Fv-vM-6xD5KgXIJ/edit?usp=sharing)) |

Data: [OSHA Accident and Injury Data 2015–2017](https://www.kaggle.com/datasets/ruqaiyaship/osha-accident-and-injury-data-1517) (Kaggle).
