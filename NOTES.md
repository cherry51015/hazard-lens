# Notes: assumptions and tools used

The assignment rules ask to write down every assumption and every tool / AI assistant used.
This file keeps both lists up to date as the project grows.

## Data source
- File used: `OSHA HSE DATA_ALL ABSTRACTS 15-17_FINAL.csv` (place it in `data/raw/`)
- OSHA Accident and Injury Data (2015–2017), Kaggle:
  https://www.kaggle.com/datasets/ruqaiyaship/osha-accident-and-injury-data-1517
  (link taken from the assignment PDF)

## Assumptions
1. **Test set.** No list of test record IDs was received from the panel; only the assignment PDF.
   Following the rule "write down your assumption and continue", I picked 150 records at random
   with `SEED = 42` from the cleaned data (`data/test_ids.csv`). If the panel sends IDs, put them in
   `data/panel_test_ids.csv` and rerun `python data.py`; the code will use them instead.
2. **Record IDs.** OSHA's report number `summary_nr` is not fully unique (2 repeats after cleaning),
   so each row gets our own ID like `R00001` from its row position in the original Kaggle CSV
   (before cleaning). Same file gives the same IDs. `summary_nr` is kept next to it as a reference
   so any case can be looked up on osha.gov.
3. **Construction only (corrected).** I first assumed the file was construction-only. Reading a
   sample showed it is not: it also has factories, sawmills, farms, warehouses, offices.
   OSHA fills `Construction End Use` and `Project Type` only for construction cases, so a row is kept
   if either is filled. Checked on non-test rows: filled rows read as construction (roofs, trenches,
   steel decking, cranes); rows with both blank read as general industry. This keeps 1,082 of 4,847 rows.
   The coded fields are used here only as a yes/no filter applied by code to every row; their values
   for the test records are never read. The test set was redrawn after this filter (before any labelling).
4. **Cleaning.** Construction rows: 1,082. Kept after cleaning: 1,076 (150 test, 926 non-test).
   - Narratives with fewer than 10 words are dropped (none left after the filter).
   - 6 duplicate narratives (ignoring case and spacing) dropped, keeping the first.
   - **Repeated tails removed.** 186 narratives in the raw file end with a copy of their own last words
     (an artefact of the OSHA export, e.g. "...shock and died. long handle. Employee received electrical
     shock and died."). `remove_repeated_tail` in `data.py` drops the copy. I checked a sample of the
     removed text by hand: every removal was a true duplicate.
     OSHA often stores one row per injured worker for the same accident, so the same abstract
     repeats. Keeping one copy means each accident is counted and retrieved once.
     Side effect: for multi-worker accidents we keep the coded fields of the first worker only.
   - Narratives are short (median about 60 words). Cheap to run through a 7B LLM.
5. **Locking the coded fields.** The OSHA coded fields are saved in a separate file
   (`data/coded_fields.parquet`) that only `evaluate.py` and `analyze.py` open, after the system is built.
   `data.py` prints column names and counts only, never values. Value lists below were checked
   on the **non-test rows only**. One exception, also non-test only: `baseline.py` reads OSHA's
   `Event type` for the 926 non-test rows as a development check while writing the rules
   (it filters out test rows in code before comparing).
6. **"Death or hospitalisation" (Task 3).** `Degree of Injury` has only two values: Fatal and
   Nonfatal. There is no separate hospitalised code. Since 2015 OSHA only requires employers to
   report fatalities, in-patient hospitalisations, amputations and eye losses, so nonfatal cases in
   this file are serious injuries, mostly hospitalisations. Task 3 will therefore use Fatal vs
   Nonfatal (serious), and say this clearly.
7. **Dataset skew.** About 61% of non-test records in the full file are fatal; in the construction
   subset it is 71% (759 of 1,067, Phase 6). The file over-represents the most
   serious outcomes, which is one more reason the counts cannot measure risk (Task 3).
8. **Inputs to our system.** Only the narrative (`Abstract Text`) is used as input.
   `Event Description` and `Event Keywords` are short OSHA-written headlines that often name the
   cause directly, so they stay locked with the coded fields to keep the extraction test fair.

## Label scheme decisions (Phase 2)
Full definitions: `schema.py` (single source) and `labelling_guide.md` (rules and examples).
Values were chosen by reading about 40 random **non-test** construction narratives and counting keywords.

1. **Four fields, one value each:** cause (6 values), activity (13), equipment (10), missing control (9).
2. **Cause values follow OSHA's `Event type`** (Fall from elevation, Struck-by, Caught in or between,
   Shock), so the consistency check in Phase 5 is a clean one-to-one comparison
   (`OSHA_EVENT_TYPE_TO_CAUSE` in `schema.py`).
3. **Separate "none", "other" and "not stated"** for equipment, and "other" vs "not stated" for activity.
   "No equipment involved" and "the report doesn't say" are different facts.
4. **Missing control defaults to `unclear`.** A control is labelled only if the report states it was
   missing, not used or failed. An accident happening is not evidence on its own.
5. **"Training" was dropped as a control value.** Reports almost never state a training gap directly,
   so it would mostly be guessed. Where a report names a physical control, that is labelled instead.
6. **`road_work` is its own activity**, since road and highway work is Rodic's core business.
7. **Prompt examples** (4 records in `schema.py`) and guide examples are all non-test records;
   `schema.py` refuses to run if one of them is in the test set.
8. **Second labeller sheet:** 50 of the 150 test records, picked at random with seed 42 and shuffled.

## Baseline decisions (Phase 3)
1. **Keyword rules, not TF-IDF + logistic regression.** Logistic regression needs labelled training
   data, and our only hand labels are the 150 test records. Training on them would make the test
   meaningless. Keyword rules need no training data.
2. **First match wins.** Each field has an ordered list of (label, pattern) rules. Order encodes the
   guide's tie-breaks, e.g. electrocution is checked before fall (shock usually starts the chain).
3. **Every prediction is explained.** `data/baseline_predictions.csv` stores the exact words that
   triggered each label (`cause_evidence`, etc.), which helps the error analysis.
4. **Equipment none vs not_stated:** if no equipment word matched but the cause is known → `none`;
   if the cause is also unclear → `not_stated`.
5. **Missing control is strict:** only phrases that say a control was missing / not used / failed.
   About 90% of records come out `unclear`, which is expected under the guide.
6. **Development check (non-test only):** cause agrees with OSHA `Event type` on 72% of the 926
   non-test records (67% before one round of fixes). Falls 412/461 and electrocution 47/55 are strong;
   caught-in vs struck-by is the main confusion. Part of that is a definition difference: OSHA codes
   some trench collapses as struck-by, while our guide labels every collapse caught-in/between.
   I stopped tuning after one round on purpose, to keep the baseline simple and avoid overfitting.
7. **Known weaknesses** (for the error analysis): keywords cannot tell context, e.g. "roof" anywhere
   in the text gives `roofing` even if the worker was an electrician nearby; "fell" matches objects
   that fell as well as people.

## LLM extraction decisions (Phase 4)
1. **Model: Qwen2.5-7B-Instruct, 4-bit (NF4).** Open-weight with a licence that allows commercial use,
   strong at following JSON instructions for its size, and small enough for a free Colab T4
   (and for a modest on-premise server). Safety data must stay on Rodic's own server, so no API models.
2. **Greedy decoding** (`do_sample=False`, i.e. temperature 0): the same report always gets the same labels.
3. **Prompt is built from `schema.py`** (field definitions + the strict missing-control rule + 4 non-test
   examples), so it can never drift from the labelling guide's values.
4. **Validation:** the first `{...}` in the answer is parsed as JSON and every value is checked against
   the scheme. If invalid, one retry with a short reminder; if still invalid, fallback values and
   `valid_json = False`. The raw model output is kept in the CSV for the error analysis.
5. **Run on all 1,076 records**, not just the test set, because retrieval needs labels for every record.
   Results are saved every 20 records and the run resumes after a disconnect. Batches of 2: the prompt
   is about 1,700 tokens, and batches of 8 ran out of memory on the T4. If a batch still runs out of
   memory, its reports are run one at a time.
6. **Missing control must be quoted (added after the 20-record test run).** On 20 non-test records the
   model picked a missing control for 12, and about 7 of those were guesses: a ladder slip labelled
   fall_protection, a backing truck labelled traffic_control, openings never said to be unprotected.
   So the model now also returns `evidence`: the exact words saying the control was missing or failed.
   `extract.py` keeps the control only if the quote really appears in the narrative (checked sentence by
   sentence, since the model sometimes reorders two sentences) **and** contains a failure word such as
   not, no, without, missing, removed, failed, gave way, unguarded, uncovered (`FAILURE_WORDS`).
   Otherwise it is set to `unclear` (`control_dropped = True`). The second test run showed why both
   parts are needed: the model still quoted words that only describe the accident ("fell through a roof
   opening", "leaned the ladder onto a power line"). With both checks, all 13 controls in the 20-record
   test matched my own reading of the reports. The quote is saved in `control_evidence`, which also gives the
   warning tool a grounded sentence to show. Tuned on non-test records only.
7. **Full run.** All 1,076 records in about 92 minutes on a T4; valid JSON on 99.6% (4 answers had a
   misspelt activity such as "rooning" and got the fallback `not_stated`); 24 needed the retry.
8. **Evidence check widened once, from non-test records (check v2).** Reading the test errors showed the
   check also threw out real controls. To avoid tuning on the test set, I read only the **non-test** records
   whose control was dropped and fixed what they showed: the model often writes "detached / disconnected /
   unhooked his lanyard" or "came loose", and joins report fragments with commas. So those words (and the
   same "un-" family: unattached, unclipped, unanchored, unbraced) were added, and the quote is now checked
   piece by piece split at commas too. No new run was needed: `python extract.py --recheck` re-applies the
   check to the saved raw answers. 15 records changed (12 non-test, 3 test). Missing control accuracy went
   from 0.86 with the first version of the check to 0.88; the other fields did not change.
   Some failures still slip past (e.g. "operated outside of its load chart"); I left them rather than
   adding words seen only in test records.
9. **Activity fix: a "task" step (second full run).** Activity was the weakest field (57%). Half its errors
   were reports that never say what the worker was doing, where the model named a trade from the place
   (a roof → roofing, a concrete floor → concrete_masonry). So the model now first copies the worker's own
   task from the report (`task`), then picks the activity from that task only. If it finds no task,
   `extract.py` sets activity to `not_stated` (`activity_changed = True`). One non-test example was added
   to the prompt (R00444, "climbing a ladder" → no task → not_stated).
   **Honest note:** this change was designed after reading the test-set errors, so its test score is a
   little optimistic. To limit that, I made one change only, decided before seeing any new scores, and
   report both runs side by side.
   A 20-record trial (19 of them non-test) showed the model leaving the task empty too often: it missed
   tasks written before the accident ("working to level the exterior wall panels", R00056) and treated
   "climbing a ladder with a packet of roofing shingles" (R00037) as no task. I added one sentence to the
   task rule for these two cases, using the non-test records only, before the full run.
   **Outcome: it did not help, so I kept the first run.** The second run took 59.8 minutes on Kaggle for the
   last 416 records (GPU T4 x2; Colab hit its GPU limit after 640), valid JSON on 99.4%. On the 149 test records:
   activity 0.57 → 0.58, cause 0.93 → 0.90, equipment 0.84 → 0.84, missing control 0.88 → 0.87. Every
   difference has a 95% interval that includes zero (cause: −0.08 to +0.01). What happened:
   - Activity: 17 records fixed, 15 broken. The empty-task rule fixed 13 records whose task really is not
     stated, but in 8 others the model missed a task that is in the report (R00028, R00957, R04144), and
     the rule then forced `not_stated`.
   - Cause: 3 fixed, 8 broken, 7 of them falls now labelled caught-in-between or struck-by (R02241, R02616).
     I only changed the task wording, so this is a side effect of a longer prompt, not of the cause rules.
   - Without the evidence check, missing control rose from 0.48 to 0.67, but after the check the two runs
     are the same.
   So `data/llm_predictions.csv` is the first run, and the
   second run is kept as `data/llm_predictions_v2.csv` and scored next to it as `llm_run2` in
   `results/scores.csv`. A targeted prompt fix traded one kind of error for another; a better route for
   activity is in `results/error_analysis.md`.
10. **Cached output** (`data/llm_predictions.csv`) is committed, so the demo needs no GPU.

## Evaluation decisions (Phase 5)
1. **Answer key** = `labels/labels_main.csv` after review, 149 records (R01709 left out as a duplicate of R01708).
2. **Metrics:** accuracy with a 95% bootstrap interval (1,000 resamples, seed 42), macro-F1 over the values
   present in the key, and macro-F1 without `unclear` / `not_stated` (a system can look good by mostly
   answering "unclear"). Per-value precision/recall/F1 and confusion matrices are in `results/`.
   LLM minus baseline is also bootstrapped on the same resamples.
3. **Ablation:** the LLM is also scored without the evidence check (`llm_no_check`), from the same raw answers.
4. **Metrics written by hand** in `evaluate.py` (kappa, F1, bootstrap) so every step is visible and there is
   no extra dependency.
5. **OSHA codes are a consistency check only.** Cause is compared with `Event type`; the answer key itself
   agrees 83%, so the codes are not treated as ground truth. Missing control vs `Human Factor` is only a
   cross-table: the two schemes do not line up.
6. **Inter-labeller agreement is very high** (round 1, 50 records: kappa 1.00 cause, 0.96 activity,
   1.00 equipment, 0.95 missing control; only 3 of 200 field decisions differ). Independent labellers
   usually agree far less on a 13-value field like activity, so this number needs to be read with how the
   second sheet was produced in mind (see "Label review").

## Risk analysis decisions (Phase 6, Task 3)
1. **Outcome:** OSHA's `Degree of Injury` (Fatal / Nonfatal), opened by `analyze.py` only after the system
   was built and evaluated. It reads no other coded field.
2. **Labels:** the LLM's labels on all records, not a mix of hand and LLM labels, so every record is
   counted the same way. A check on the 149 test records compares the death share by cause with my hand
   labels vs the LLM's (`results/label_check.csv`).
3. **"Most often"** = number of reports, since every record is already a death or a serious injury.
   The death share is shown next to it with a 95% Wilson interval (written by hand; it behaves well for
   small groups).
4. **Only pairs with at least 10 reports and a stated activity are ranked.** Smaller groups are kept in
   `results/outcome_by_pair.csv` but not ranked.
5. **Why the data cannot measure risk** is written up in `results/risk_analysis.md`.

## Pre-task warning decisions (Phase 7, Task 4)
1. **Search: BM25 + embeddings, merged, then re-ranked.** BM25 catches exact site words ("trench",
   "asphalt"); `BAAI/bge-base-en-v1.5` embeddings catch meaning when the words differ. The two top-50 lists
   are merged with reciprocal rank fusion (no weights to tune), and the top 20 are re-scored by
   `BAAI/bge-reranker-base`, which reads the query and the narrative together. All open-weight and run on
   CPU, so the tool runs on Rodic's own server. Narrative embeddings are cached in `data/embeddings.npy`.
2. **Search uses the narrative text only**, not the LLM labels, so label errors cannot hide a record.
3. **Indian / British site words** ("shuttering", "staging", "JCB", "hydra", "tipper") are added to the
   query with their US words (formwork, scaffold, backhoe, crane, dump truck). The first test query
   ("Shuttering for a bridge pier...") returned only crane accidents because no US report says
   "shuttering". A short fixed list, written before judging any results.
4. **No text is generated.** The warning is a template: each of the 3 records is quoted with its record
   ID (opening and closing sentences if long, so the outcome is always shown), with its labels. A missing
   control is shown only when the extraction step found a quote in the report saying it was missing,
   and that quote is shown. So every claim comes from a retrieved record.
5. **Most reports do not say which control was missing**, so many warnings have none for the top 3.
   The warning then says so, and also scans the next 7 closest reports for stated controls, each listed
   with its record ID and quote and marked as less similar.
   **Hazards seen vs controls documented as missing (kept apart on purpose).** The first version only
   listed the 3 reports, so it did not tell the site team what to watch for. The warning now opens with
   "Hazards seen in similar past accidents": the causes of the 10 closest reports (from their labels), each
   with how many of the 3 closest and the next 7 show it, the record IDs, the equipment involved and how
   many of those reports describe a death. That is what happened in those reports, not a list of controls.
   "Controls the reports say were missing" stays separate and quoted only. If none is stated, the warning
   says so and claims none; I did not add "standard" controls, since they would not come from the records.
   **Match score and reason.** Each report shows the re-ranker's score (0 to 1) and the query words it shares
   with the report (site words included; "matched by meaning" if none). If the best score is below 0.1 the
   warning says the match is weak. The brief's own example ("Shuttering for a bridge pier...") is flagged weak:
   no US report describes pier formwork with a crane nearby, and the warning should say so rather than look
   more certain than it is. The cut-off is 0.05, set from my relevance judgements (see below).
6. **Evaluation: 20 test queries** (`data/test_queries.csv`), written as typical Rodic work (roads,
   bridges, trenches, cranes, scaffolds, plus a few outside construction's usual list). For each query
   the top 3 from four methods (BM25, embeddings, hybrid, hybrid + re-ranker) are pooled into one sheet,
   shuffled and without the method name (`results/retrieval_judgements.csv`), so I judge each result
   without knowing which method found it: 2 = same work and same hazard, 1 = partly useful, 0 = not useful.
   Scores: precision@3 (share of the top 3 judged 1 or 2) and nDCG@3 (rewards 2s ranked higher).
7. **Judging.** I marked all 131 rows, then re-read them once against the 2 / 1 / 0 rules and changed 7 marks
   where I had been inconsistent (e.g. two near-identical trench cave-ins marked 0 and 1 for the power-line
   query). Marks then: 67 × 2, 47 × 1, 17 × 0. After the duplicate clean-up, 5 more rows were judged (Q14, Q19),
   giving 136 rows: 70 × 2, 49 × 1, 17 × 0.
8. **Results (20 queries):**

   | Method | Precision@3 | nDCG@3 | Queries with no useful result |
   |---|---|---|---|
   | BM25 | 0.88 | 0.79 | 0 |
   | Embeddings | 0.90 | 0.78 | 0 |
   | Hybrid (fusion) | 0.92 | 0.84 | 0 |
   | Hybrid + re-ranker (used) | 0.92 | 0.83 | 0 |

   Every query gets at least one useful report in its top 3. Hybrid beats either method alone; the re-ranker
   does not add to it here (nDCG 0.83 vs 0.84), and 20 queries cannot separate those two. (Scores after the
   8 duplicate accidents were removed and the 5 new results they brought in were judged; before that the
   re-ranker was 0.85.) I kept it because it gives the
   match score shown in the warning.
9. **Weak-match cut-off from the judgements.** At 0.1, two queries with good results (night paving 0.07,
   rebar 0.06) were flagged weak, so it is 0.05. Only the shuttering query (0.02, results judged partly useful)
   and off-topic queries fall below it. The re-ranker's scores are low for long, multi-part queries, so the
   score is a rough signal, not a probability. Set on the same 20 queries it is shown on, so not tested on new ones.
10. **Near-duplicates removed.** While judging I found R00136 and R00157 are the same accident written twice (same
   garage, same two ladders, same injury). The clean-up only removed exact duplicates, so I compared every pair of
   narratives by embedding similarity. Above 0.95, 11 pairs came up: 8 are the same accident (same date, time and
   events, often word for word) and 3 are different accidents that are just written alike (ladder and roofing
   falls). The 8 second copies are listed in `DUPLICATES` in `analyze.py`, `retrieve.py` and `evaluate.py`, next to
   R01709, so the analysis and the search use 1,067 records. None of the 8 pairs had both copies in the test set.
   Dropping R00157 changed the Q14 results, so 5 new search results were added to the judging sheet.

## Demo decisions (Phase 8)
1. **FastAPI**, three endpoints: `POST /warn`, `GET /record/{id}`, `GET /health`, plus a one-page HTML form at
   `/` so a safety officer can use it without the API docs. No Gradio: a plain page needs no extra package.
   The page is one file, `frontend/index.html` (HTML, CSS and a little JavaScript, no framework, nothing loaded
   from the internet). It only calls the API, so all logic stays in `retrieve.py`.
2. **The API returns data, not just text** (`find_similar` in `retrieve.py`): each accident's record ID, quote,
   labels and the control quote, so another system (a site app, a toolbox-talk sheet) can use it.
   The command line prints the same warning as text (`format_warning`).
3. **No GPU at run time.** The LLM labels are computed once and saved; the service only searches.
   Models load once at start-up (about 30 s). A new query takes about 5 s on my laptop CPU, almost all of it the
   re-ranker. It scores the 20 reports one at a time: in a batch every report is padded to the longest one, which
   took 10 s for the same scores. Answers are kept in memory, and the example searches on the page are worked out
   at start-up, so clicking an example answers at once. Re-ranking fewer than 20 would be faster again, but the
   judged scores above were measured with 20, so I kept it.
4. **Works offline.** If both models are already downloaded, `retrieve.py` switches Hugging Face to offline
   mode, so the service never calls the internet (needed on Rodic's own server, and it also avoids a failure
   I hit with an expired Hugging Face login).
5. **Input checks:** the query must be 5–300 characters and at least two words; an unknown record ID returns 404.
6. **Page written for a site engineer, not a developer.** Plain words ("Main dangers", "Check before work
   starts", "Very close match") instead of scores and label names; the raw match score is still shown on hover.
   The example searches are everyday road, bridge and building jobs, each with a close match (closest report
   above 0.6), listed once in `app.py` (`EXAMPLES`) and served at `GET /examples`. Full reports open on the
   page, and a briefing can be printed or shared as a link (`/?q=...`).

## Results (Phase 5, test set, 149 records)
| Field | Baseline accuracy | LLM accuracy (95% interval) | LLM macro-F1 | LLM without evidence check |
|---|---|---|---|---|
| cause | 0.77 | 0.93 (0.89–0.97) | 0.92 | 0.93 |
| activity | 0.48 | 0.57 (0.48–0.65) | 0.54 | 0.57 |
| equipment | 0.71 | 0.84 (0.78–0.89) | 0.68 | 0.84 |
| missing control | 0.80 | 0.88 (0.82–0.93) | 0.59 | 0.48 |

The second run (task step, see LLM decision 9) scored 0.90 / 0.58 / 0.84 / 0.87 on the same four fields,
so the first run is the one used everywhere. Full error analysis: `results/error_analysis.md`.

## Labelling guide revisions
1. **Guardrails / railings (added after the first labelling pass).** Question raised while labelling:
   "a rusted railing failed: equipment_setup?" Decision: a guardrail is itself a fall protection
   control, so a guardrail, railing or hole cover that broke, gave way, was dislodged or was missing →
   `fall_protection`. Also made explicit: never label a control because something else (e.g. a harness)
   *might* have helped if the report does not say it was missing. Both label sheets to be re-checked
   against this rule (rows affected: R02959, R02754, R03232, R04827 in the main sheet).
2. **Moving vs working on equipment (added during labelling).** Moving or carrying anything, including
   electrical gear → `material_handling`; connecting/wiring it → `electrical_work`.
3. **Building parts are not equipment (added during labelling).** Railings, balconies, decks, floors and
   skylights are not equipment. Equipment being carried or headed to, but not part of the fall, does not count.
4. Rules 1–3 came from questions I hit while labelling. Both sheets were re-checked against them.
5. **Rules added after the review pass** (see "Label review" below): run over by a vehicle → struck_by;
   hand into a blade → caught_in_between vs tool hits person → struck_by; thrown from a vehicle in a
   crash → other; power line contact → unclear unless distance/de-energizing is stated; circuit
   energized during work → electrical_safety; machine overturned with no reason given → unclear.

## Label review (round 1 → final)
1. **Round 1 is frozen.** Both sheets as first submitted are saved unchanged in `labels/round1/`.
   **Inter-labeller agreement (Cohen's kappa) is computed on round 1 only**, because those are the two
   independent passes. Agreement measured after a shared review would be inflated.
2. **Review pass.** After round 1, I re-read every row of both sheets for meaning (not keywords) and
   flagged rows that looked wrong, inconsistent with similar rows, or not supported by the narrative.
   Main sheet: 38 of 150 flagged; second sheet: 11 of 50.
3. **Final labels on flagged rows.** I re-labelled the flagged rows against the updated guide.
   Main sheet: 36 rows changed (40 field values); second sheet: 11 rows changed (12 field values);
   R01708/R01709 kept as they were. Every changed row's `notes` says
   "REVIEW CHANGED field: old -> new. Why: ..." so each change can be traced. The reviewed main sheet
   (`labels/labels_main.csv`) is the answer key for scoring the baseline and the LLM. About a quarter
   of answer-key rows were set in this review, not in the first pass; the round-1 sheets are kept unchanged.
   The LLM prompt includes the guide's main tie-break rules (`TIE_BREAK_RULES` in `schema.py`), so the
   model is scored against rules it was actually given.
4. **Near-duplicate found in the test set:** R01708 and R01709 are the same accident (identical text,
   times 11:00 vs 11:15), so the exact-duplicate check in `data.py` missed them. Handled in evaluation
   by counting the pair once; the split is left unchanged so no labels are lost.

## Columns in the raw data
29 columns, 4,847 rows. Full list: `results/columns_overview.csv`. Most coded fields come in pairs
(a number code and its text label, e.g. `event_type` / `Event type`).

| Column | What it holds | Use in this project |
|---|---|---|
| `summary_nr` | OSHA report number | Reference shown next to our record ID |
| `Abstract Text` | The accident narrative | **The only input** to baseline, LLM and retrieval |
| `Event Date` | Date of accident | Not used |
| `Event Description`, `Event Keywords` | Short OSHA headline and keywords | Locked (would leak the answer) |
| `Event type` | Fall (from elevation), Struck-by, Caught in or between, Shock, ... (14 values) | **Consistency check for cause** |
| `Human Factor` | e.g. Safety Devices Removed, Lockout/Tagout Procedure Malfunction, Lack of Protective Equipment (18 values) | **Partial consistency check for missing control** |
| `Degree of Injury` | Fatal / Nonfatal | Task 3 severity |
| `Nature of Injury`, `Part of Body` | Injury details | Light check (e.g. electric shock vs electrocution) |
| `Construction End Use`, `Project Type` | Building/road/bridge etc., new/repair/demolition | About 77% blank; light check for activity only |
| `Environmental Factor`, `Task Assigned`, `Building Stories`, `Project Cost`, `hazsub`, `fat_cause` | Other codes | Not planned for use |
| `fall_ht` | Fall height | Only one value in the whole file, so useless |

## Tools and AI assistants used
| Tool | Where it was used |
|---|---|
| Python 3.12, pandas, pyarrow | Data loading, cleaning, saving (`data.py`) |
| Google Colab and Kaggle notebooks (T4 GPU) | Running the LLM over all records (`extract.py`); Kaggle for the second run after Colab's GPU limit |
| rank-bm25, sentence-transformers, FastAPI, uvicorn | Retrieval (`retrieve.py`) and the demo service (`app.py`) |
| python-pptx, PowerPoint | Building and checking the slides |
| Claude Code (Anthropic) | Planning, drafting code and documentation, reviewed and edited by me |
