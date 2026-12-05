"""
evaluate.py - Phase 5: how good are the labels?

This script and analyze.py are the only ones that open data/coded_fields.parquet (OSHA's own codes),
and they run after the baseline and the LLM were finished.

It answers four questions:
  1. Agreement:   do two labellers agree? (Cohen's kappa on the 50 shared records,
                  round 1 only, before any review)
  2. Extraction:  how do the keyword baseline and the LLM score against the
                  answer key (labels/labels_main.csv), field by field?
                  (also the LLM without the evidence check, to show what the check adds)
  3. Consistency: does each system's cause agree with OSHA's coded 'Event type'?
                  (a check, not the truth: OSHA codes some things differently)
  4. Errors:      every test record the LLM got wrong, saved for reading by hand.

R01708 and R01709 are the same accident, so R01709 is left out of every score.

Run:  python evaluate.py
Writes to results/:
  agreement.csv, scores.csv, per_class_<field>.csv, confusion_<system>_<field>.csv,
  osha_consistency.csv, control_vs_human_factor.csv, llm_errors.csv
"""

import os
import random

import pandas as pd

import schema
from extract import parse_answer
from schema import LABEL_FIELDS

RESULTS_DIR = "results"
ANSWER_KEY = "labels/labels_main.csv"
ROUND1_MAIN = "labels/round1/labels_main_round1.csv"
ROUND1_SECOND = "labels/round1/labels_second_round1.csv"
BASELINE_FILE = "data/baseline_predictions.csv"
LLM_FILE = "data/llm_predictions.csv"
LLM_RUN2_FILE = "data/llm_predictions_v2.csv"   # second run, with the task step (kept for comparison)
CODED_FILE = "data/coded_fields.parquet"

DUPLICATES = [            # the same accident written twice; the first copy is kept
    "R01709", "R00157", "R01658", "R02180", "R02395", "R02505", "R03253", "R03853", "R04229",
]                         # (pairs listed in analyze.py)
BOOTSTRAP_ROUNDS = 1000
SEED = 42

# Values that mean "the report doesn't say". Macro-F1 is also shown without them,
# because a system can score well just by answering 'unclear' most of the time.
DONT_KNOW = {"unclear", "not_stated"}


# ---------------- Small metric functions (written out so each step is visible) ----------------
def accuracy(truth, pred):
    matches = sum(1 for t, p in zip(truth, pred) if t == p)
    return matches / len(truth)


def cohen_kappa(a, b):
    """Agreement between two labellers, corrected for the agreement expected by chance."""
    n = len(a)
    observed = accuracy(a, b)
    values = set(a) | set(b)
    expected = sum((list(a).count(v) / n) * (list(b).count(v) / n) for v in values)
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def per_class_scores(truth, pred):
    """Precision, recall and F1 for every value that appears in the truth or the predictions."""
    rows = []
    for value in sorted(set(truth) | set(pred)):
        true_pos = sum(1 for t, p in zip(truth, pred) if t == value and p == value)
        predicted = sum(1 for p in pred if p == value)
        actual = sum(1 for t in truth if t == value)
        precision = true_pos / predicted if predicted else 0.0
        recall = true_pos / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"value": value, "support": actual, "predicted": predicted,
                     "precision": precision, "recall": recall, "f1": f1})
    return pd.DataFrame(rows)


def macro_f1(truth, pred, skip=()):
    """Average F1 over the values that really occur in the answer key (minus any in skip)."""
    scores = per_class_scores(truth, pred)
    scores = scores[(scores["support"] > 0) & (~scores["value"].isin(skip))]
    return scores["f1"].mean() if len(scores) else float("nan")


def bootstrap_interval(truth, pred, rounds=BOOTSTRAP_ROUNDS, seed=SEED):
    """95% interval for accuracy: resample the test records with replacement."""
    rng = random.Random(seed)
    n = len(truth)
    results = []
    for _ in range(rounds):
        picks = [rng.randrange(n) for _ in range(n)]
        results.append(accuracy([truth[i] for i in picks], [pred[i] for i in picks]))
    results.sort()
    return results[int(0.025 * rounds)], results[int(0.975 * rounds) - 1]


def bootstrap_difference(truth, pred_a, pred_b, rounds=BOOTSTRAP_ROUNDS, seed=SEED):
    """95% interval for accuracy(b) - accuracy(a) on the same resampled records."""
    rng = random.Random(seed)
    n = len(truth)
    results = []
    for _ in range(rounds):
        picks = [rng.randrange(n) for _ in range(n)]
        t = [truth[i] for i in picks]
        results.append(accuracy(t, [pred_b[i] for i in picks]) - accuracy(t, [pred_a[i] for i in picks]))
    results.sort()
    return results[int(0.025 * rounds)], results[int(0.975 * rounds) - 1]


# ---------------- Loading ----------------
def load_labels(path):
    sheet = schema.read_sheet(path)
    sheet = sheet[~sheet["record_id"].isin(DUPLICATES)]
    return sheet.set_index("record_id")[LABEL_FIELDS]


def load_systems(test_ids):
    baseline = pd.read_csv(BASELINE_FILE).set_index("record_id")[LABEL_FIELDS]
    llm = pd.read_csv(LLM_FILE).set_index("record_id")

    # The same LLM answers WITHOUT the code checks (evidence and task), to show what they add
    no_check = pd.DataFrame([parse_answer(str(llm.loc[i, "raw_output"]))[0] for i in test_ids], index=test_ids)

    systems = {
        "baseline": baseline.loc[test_ids],
        "llm": llm.loc[test_ids, LABEL_FIELDS],
        "llm_no_check": no_check[LABEL_FIELDS],
    }

    # The second run (task step for activity), scored next to the main run
    if os.path.exists(LLM_RUN2_FILE):
        run2 = pd.read_csv(LLM_RUN2_FILE).set_index("record_id")
        systems["llm_run2"] = run2.loc[test_ids, LABEL_FIELDS]

    return systems, llm


# ---------------- 1. Agreement between labellers ----------------
def labeller_agreement():
    main = load_labels(ROUND1_MAIN)
    second = load_labels(ROUND1_SECOND)
    shared = [i for i in second.index if i in main.index]

    rows = []
    for field in LABEL_FIELDS:
        a = list(main.loc[shared, field])
        b = list(second.loc[shared, field])
        rows.append({"field": field, "records": len(shared),
                     "percent_agree": accuracy(a, b), "cohen_kappa": cohen_kappa(a, b)})
    return pd.DataFrame(rows)


# ---------------- 2. Baseline and LLM vs the answer key ----------------
def score_systems(key, systems):
    score_rows = []
    for field in LABEL_FIELDS:
        truth = list(key[field])
        per_class_tables = []

        for name, predictions in systems.items():
            pred = list(predictions[field])
            low, high = bootstrap_interval(truth, pred)
            score_rows.append({
                "field": field, "system": name,
                "accuracy": accuracy(truth, pred), "accuracy_low": low, "accuracy_high": high,
                "macro_f1": macro_f1(truth, pred),
                "macro_f1_without_unclear": macro_f1(truth, pred, skip=DONT_KNOW),
            })

            table = per_class_scores(truth, pred)
            table.insert(0, "system", name)
            per_class_tables.append(table)

            confusion = pd.crosstab(pd.Series(truth, name="answer_key"), pd.Series(pred, name=name))
            confusion.to_csv(os.path.join(RESULTS_DIR, f"confusion_{name}_{field}.csv"))

        pd.concat(per_class_tables).to_csv(os.path.join(RESULTS_DIR, f"per_class_{field}.csv"), index=False)

        diff_low, diff_high = bootstrap_difference(truth, list(systems["baseline"][field]), list(systems["llm"][field]))
        llm_row = [r for r in score_rows if r["field"] == field and r["system"] == "llm"][0]
        llm_row["llm_minus_baseline_low"] = diff_low
        llm_row["llm_minus_baseline_high"] = diff_high

        if "llm_run2" in systems:
            run2_low, run2_high = bootstrap_difference(truth, list(systems["llm"][field]), list(systems["llm_run2"][field]))
            llm_row["run2_minus_llm_low"] = run2_low
            llm_row["run2_minus_llm_high"] = run2_high

    return pd.DataFrame(score_rows)


# ---------------- 3. Consistency with OSHA's own codes ----------------
def osha_cause(event_type):
    return schema.OSHA_EVENT_TYPE_TO_CAUSE.get(event_type, "other")


def osha_consistency(key, systems, llm_all, coded):
    coded = coded.set_index("record_id")
    rows = []

    test_ids = list(key.index)
    osha_test = [osha_cause(e) for e in coded.loc[test_ids, "Event type"]]
    sources = {"answer_key": key, "baseline": systems["baseline"], "llm": systems["llm"]}
    for name, labels in sources.items():
        rows.append({"records": "test (149)", "system": name,
                     "agrees_with_osha_event_type": accuracy(osha_test, list(labels["cause"]))})

    # The LLM labelled every record, so it can also be checked on all of them
    all_ids = [i for i in llm_all.index if i not in DUPLICATES]
    osha_all = [osha_cause(e) for e in coded.loc[all_ids, "Event type"]]
    rows.append({"records": f"all ({len(all_ids)})", "system": "llm",
                 "agrees_with_osha_event_type": accuracy(osha_all, list(llm_all.loc[all_ids, "cause"]))})

    # Missing control vs OSHA's 'Human Factor': only a rough check, the two schemes don't line up
    control_table = pd.crosstab(coded.loc[all_ids, "Human Factor"].fillna("blank"),
                                llm_all.loc[all_ids, "missing_control"])
    control_table.to_csv(os.path.join(RESULTS_DIR, "control_vs_human_factor.csv"))

    return pd.DataFrame(rows)


# ---------------- 4. LLM errors for reading by hand ----------------
def llm_errors(key, systems, llm_all):
    narratives = pd.read_parquet("data/reports.parquet").set_index("record_id")["narrative"]
    rows = []
    for record_id in key.index:
        wrong = [f for f in LABEL_FIELDS if key.loc[record_id, f] != systems["llm"].loc[record_id, f]]
        if not wrong:
            continue
        row = {"record_id": record_id, "wrong_fields": ", ".join(wrong)}
        for field in LABEL_FIELDS:
            row[f"{field}_key"] = key.loc[record_id, field]
            row[f"{field}_llm"] = systems["llm"].loc[record_id, field]
            row[f"{field}_baseline"] = systems["baseline"].loc[record_id, field]
        if "task" in llm_all.columns:
            row["task"] = llm_all.loc[record_id, "task"]
        row["control_evidence"] = llm_all.loc[record_id, "control_evidence"]
        row["control_dropped"] = llm_all.loc[record_id, "control_dropped"]
        row["narrative"] = narratives[record_id]
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)

    key = load_labels(ANSWER_KEY)
    systems, llm_all = load_systems(list(key.index))
    coded = pd.read_parquet(CODED_FILE)
    print(f"Answer key: {len(key)} test records (R01709 left out as a duplicate of R01708)\n")

    agreement = labeller_agreement()
    agreement.to_csv(os.path.join(RESULTS_DIR, "agreement.csv"), index=False)
    print("1. Agreement between labellers (round 1, independent)")
    print(agreement.round(2).to_string(index=False), "\n")

    scores = score_systems(key, systems)
    scores.to_csv(os.path.join(RESULTS_DIR, "scores.csv"), index=False)
    print("2. Baseline and LLM vs the answer key")
    print(scores.round(2).to_string(index=False), "\n")

    consistency = osha_consistency(key, systems, llm_all, coded)
    consistency.to_csv(os.path.join(RESULTS_DIR, "osha_consistency.csv"), index=False)
    print("3. Cause vs OSHA's coded Event type")
    print(consistency.round(2).to_string(index=False), "\n")

    errors = llm_errors(key, systems, llm_all)
    errors.to_csv(os.path.join(RESULTS_DIR, "llm_errors.csv"), index=False, encoding="utf-8-sig")
    print(f"4. LLM got at least one field wrong on {len(errors)} of {len(key)} records -> results/llm_errors.csv")
    print(errors["wrong_fields"].str.split(", ").explode().value_counts().to_string())


if __name__ == "__main__":
    main()
