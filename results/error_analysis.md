# Error analysis: LLM vs answer key (149 test records)

Source: `results/llm_errors.csv` (every test record where the LLM got at least one field wrong,
with the baseline's answer and the narrative next to it). Produced by `python evaluate.py`.

| Field | LLM wrong | Main pattern |
|---|---|---|
| activity | 64 | Picks a trade from the **place** instead of saying the task is not stated |
| equipment | 24 | Never answers `not_stated` or `other`; falls back to `none` |
| missing_control | 18 | After the evidence check: mostly `unclear` where the key has a control |
| cause | 10 | Collapses and chains of events |

## 1. Activity: the model guesses a trade (64 errors)
- **32 of the 64** are records where the answer key says `not_stated` or `other`. The model gave one
  of those two values only 8 times. It prefers to name a trade.
- It labels the **place, not the task**: "fell from a stepladder onto the concrete floor" →
  `concrete_masonry`; "on the roof installing fascia board" → `roofing` (key: `framing_carpentry`, R01235);
  "walking on the roof moving a power unit" → `roofing` (key: `material_handling`, R00235).
- 13 values with blurry edges (finishing vs framing vs roofing) make this the hardest field. The baseline
  is worse (48%) for the same reason: keywords also name the place.
- I tried the two-step prompt (first copy the worker's own task, then pick the trade from it; NOTES.md,
  LLM decision 9) in a second full run. It fixed 17 test records and broke 15: it found the
  `not_stated` cases, but it also missed tasks that are in the report (R00028, R00957, R04144) and then had
  to say `not_stated`. Activity went 0.57 → 0.58, and cause dropped 0.93 → 0.90 as a side effect, so I kept
  the first run.
- What I would try next: merge the trades with blurry edges (finishing / framing / roofing) into fewer
  values, and label a few hundred more non-test records to measure activity on, instead of tuning the prompt
  further against these 149.

## 2. Equipment: no "not stated" (24 errors)
- In all 1,076 records the model never answered `not_stated` or `other`. When the report is vague, or the
  equipment is unusual (an oven, a wooden box), it answers `none`.
- A few lift/crane mix-ups: a "sky lift" raising a transformer labelled `aerial_lift` (key: `crane`, R01962).

## 3. Missing control: the evidence check matters most here
- **Without the check** the model picked a control for most falls and crashes, and scored **48%**.
  It quoted words that only describe the accident ("fell through a roof opening") or invented a quote
  ("was not tied off" in reports that never say it: R00012, R00796, R03127, R04193, R04324).
- **With the check** (quote must be in the report and contain a failure word) it scores **88%**.
- Remaining misses: the quote was reworded ("the table saw was unguarded" vs "an unguarded table saw",
  R00174), or the failure is described without a failure word ("operated outside of its load chart",
  R00206; "the cabinet was energized during work", R00388). These are left as they are: the check was
  widened once, using non-test records only (see NOTES.md), and not tuned on the test set.

## 4. Cause: collapses and chains (10 errors)
- Structure collapse → the model says fall or struck-by (R00496 garage roof fell onto him → `fall_from_height`).
- Chains: "overcome by an oxygen deficient atmosphere and fell 10 feet" → `fall_from_height`
  (key: `other`, the first harmful event, R03730). "Thrown from the basket when the lift overturned" →
  `struck_by` (key: `fall_from_height`, R04709).
- Vehicle crashes split between `struck_by` and `other` (R03402, R04733). The guide's rule here is a choice;
  a reasonable person could code these as struck-by, as OSHA often does.

## 5. OSHA codes are a check, not the truth
- The answer key itself agrees with OSHA's `Event type` on only 83% of test records. Most differences are
  definitions: OSHA codes some trench collapses as struck-by, and many crashes as struck-by, while the guide
  labels collapses `caught_in_between` and crashes `other`.
- So the LLM's 82% agreement with OSHA on all 1,067 records is in line with the answer key's own 83%.
