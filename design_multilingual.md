# Task 5: Adapting the system to Rodic's own near-miss reports

**Situation:** our sites record near-misses in a mix of English, Hindi and Marathi, and there are only a
few hundred records. How would I adapt the system?

**Short answer:** keep the design (fixed label scheme, an open-weight LLM that must quote its evidence,
search that only shows what is in the records), and change four things:
1. switch to multilingual models,
2. use the few hundred records for testing and examples, not for training,
3. add a site-word glossary in all three languages,
4. put Rodic's own near-misses first in the warning.

## 1. What the data will look like
- **Short, informal, mixed text.** For example: "Staging ka plank loose tha, worker ka pair slip hua, harness
  laga tha" (Hindi in Roman script mixed with English). The same report may use Devanagari, Roman script
  or both, with spelling that changes from person to person.
- **Indian site words:** shuttering, staging, hydra, JCB, tipper, bitumen, and their Hindi / Marathi words.
- **No injury.** A near-miss has no outcome to code, so the scheme needs a field for what *could* have
  happened.
- **Few hundred records:** far too few to train a model, but enough to test one properly and to pick good
  examples.

## 2. Label scheme: same fields, two additions
- Keep cause, activity, equipment and missing control, with the **same English values**. Then OSHA reports
  and Rodic reports can be counted and searched together, whatever language they were written in.
- Add **`event_type`**: near-miss / first aid / injury.
- Add **`potential_severity`**: what could have happened (minor / serious / fatal). It is judged from the
  text, with its own rules in the labelling guide.
- Re-read about 50 reports (from the development part, not the test part) before fixing the activity list.
  Indian road and bridge work may need values the OSHA data did not (e.g. `shuttering_formwork`,
  `bar_bending`, `piling`).

## 3. Extraction: direct, in the original language
- **Model:** an open-weight multilingual instruction model run on our own server. Qwen2.5-7B (used here)
  handles Hindi reasonably; Marathi is weaker. So I would first compare two or three open models on the
  same Rodic test set (for example Qwen2.5-7B, Llama-3.1-8B and an Indic-focused model such as
  Sarvam-1), and pick on per-language scores, not on reputation.
- **No translation before extraction.** The model reads the original text and answers with the English
  label values. Translating first loses words (site slang, code-mixing) and adds a second error source.
- **The evidence rule stays, in the original language.** The model must quote the words that say a control
  was missing, and the code checks that the quote is really in the report. The list of failure words is
  extended with Hindi and Marathi words for "not / no / without / broken / missing" (for example: nahi,
  nahin, bina, tuta, gayab; Marathi nahi, vina, tutla), in both Devanagari and Roman script. This check
  was the biggest gain in this project (missing control 48% → 88%), so it is worth keeping in every language.
- **Text clean-up before the model:** standard Unicode form, one spelling for common words, and the
  glossary from section 5. No other preprocessing.
- **Few-shot examples per language:** 2 Hindi, 2 Marathi and 2 English examples in the prompt, taken from the
  development records.

## 4. Using only a few hundred records properly
- **Split them before anything else:** about 150 as a locked test set (stratified by language and site),
  and the rest for development (prompt examples, glossary, rule checks). The same rule I followed here:
  never tune on the test set.
- **Label the test set twice**, with a Hindi speaker and a Marathi speaker among the labellers, and report
  agreement **per language**. If two people cannot agree on a Marathi report, the model cannot be judged on it.
- **Report scores per language** (English / Hindi / Marathi / mixed), with bootstrap intervals. With ~50
  records per language the intervals will be wide, and the report should say so.
- **Keep the keyword baseline,** with the glossary words added. It is cheap, it shows whether the LLM is
  worth running at all, and it works when the GPU server is down.
- **No fine-tuning at first.** A few hundred records are not enough, and a fine-tuned model is harder to
  check. Once the tool is in use and safety officers have corrected about 1,000 labels (section 7), a small
  LoRA fine-tune becomes worth testing against the prompt-only model.

## 5. A site glossary in three languages
One short table, kept by the safety team: the site word in English / Hindi / Marathi (both scripts) → the
standard English term. For example: shuttering → formwork, staging / paad (पाड़, Hindi) → scaffold, hydra → mobile crane,
tipper → dump truck. It is used in three places:
- the text clean-up before extraction,
- the keyword baseline,
- query expansion in search (`retrieve.py` already does this for English site words).

It is cheap, easy to check, and fixes errors that no model will fix on its own.

## 6. Search and warnings in any language
- **Multilingual embeddings:** replace `bge-base-en-v1.5` with a multilingual model such as `BAAI/bge-m3`
  or `intfloat/multilingual-e5-large`, and the re-ranker with a multilingual one (`bge-reranker-v2-m3`).
  Then a query typed in Hindi finds an English OSHA report or a Marathi near-miss with the same meaning.
- **BM25** does not work across languages, so it runs on the glossary-normalised text, and on an English
  machine translation kept next to each record (open model, e.g. IndicTrans2). The translation is only
  used for search and for reading, never as evidence.
- **Rodic's own records first.** The warning shows the closest Rodic near-misses first (same company, same
  methods, same sites), then OSHA accidents as a second section. Each result is marked with its source and
  language.
- **Quotes stay in the original language,** with the machine translation underneath, clearly marked as a
  translation. A safety officer can then check the translation against the original.
- **Output in the reader's language:** the fixed parts of the warning (headings, control names) are a
  template, translated once by a person. Only the quotes vary, and those are never generated.

## 7. Keeping it working
- **Correction loop:** a "wrong label" button in the demo. Corrections go into a review sheet, become new
  development examples, and grow the test set over time.
- **Monthly check:** re-score the locked test set after any model, prompt or glossary change, and keep the
  old scores (as done here: the second LLM run is scored next to the first in `results/scores.csv`).
- **Privacy:** near-miss reports name workers, supervisors and sites. Names and phone numbers are removed
  before indexing, and everything runs on Rodic's own server, as the brief requires.
- **Measuring risk becomes possible.** Unlike the OSHA file (see `results/risk_analysis.md`), Rodic knows its
  own exposure: worker-hours per site and activity. With near-misses counted the same way on every site,
  near-misses per 1,000 hours per activity is a real rate, which the OSHA reports could never give.

## 8. Risks I would watch
| Risk | What I would do |
|---|---|
| Weak Marathi extraction | Per-language scores; if Marathi is poor, translate Marathi only before extraction and compare |
| Roman-script Hindi spelled many ways | Glossary + spelling clean-up; test the evidence check on Roman-script reports specifically |
| Too few records per language for clear scores | Report intervals; grow the test set from the correction loop |
| Vague reports ("worker almost fell") | `unclear` stays the default; the warning says the report does not state the control |
| Voice notes instead of text on some sites | An open speech model (e.g. Whisper) to transcribe first, then the same pipeline; checked separately |
