"""
analyze.py - Phase 6 (Task 3): what the data can and cannot say.

Question: which activity-cause pairs most often end in death or hospitalisation?

Every record in this file is already a death or a serious injury: since 2015 OSHA only
requires employers to report fatalities, in-patient hospitalisations, amputations and eye
losses. So "most often" here means "how many reports", and the useful split inside the
file is Fatal vs Nonfatal (serious) from OSHA's coded 'Degree of Injury'.

Labels: the LLM's labels on all records (data/llm_predictions.csv). As a check, the same
numbers are also computed on the 149 test records with my hand labels, to see whether
label errors change the picture.

Runs after the system is built and evaluated, so it may open the coded fields. It reads
only 'Degree of Injury'.

Run:  python analyze.py
Writes to results/:
  outcome_by_cause.csv, outcome_by_activity.csv, outcome_by_pair.csv,
  top_pairs.csv, label_check.csv
"""

import math
import os

import pandas as pd

RESULTS_DIR = "results"
LLM_FILE = "data/llm_predictions.csv"
ANSWER_KEY = "labels/labels_main.csv"
CODED_FILE = "data/coded_fields.parquet"

DUPLICATES = [            # the same accident written twice; the first copy is kept
    "R01709",   # = R01708
    "R00157",   # = R00136 (same ladder fall, dates differ by two days)
    "R01658",   # = R01657
    "R02180",   # = R02179
    "R02395",   # = R02393 (test record)
    "R02505",   # = R02504
    "R03253",   # = R03252
    "R03853",   # = R03854 (test record, so the test copy is kept)
    "R04229",   # = R04228
]
MIN_REPORTS = 10          # a pair needs at least this many reports to be ranked
TOP_N = 10


def wilson_interval(hits, n, z=1.96):
    """95% interval for a share (hits out of n). Behaves well for small n, unlike +/- 2 standard errors."""
    if n == 0:
        return 0.0, 0.0
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def most_common_control(controls):
    """Most often stated missing control in a group, ignoring 'unclear'. Empty if none is stated."""
    stated = controls[controls != "unclear"]
    if stated.empty:
        return "", 0
    counts = stated.value_counts()
    return counts.index[0], int(counts.iloc[0])


def outcome_table(df, group_cols):
    """Reports, fatal count and fatal share (with interval) for each group."""
    rows = []
    for key, group in df.groupby(group_cols):
        key = key if isinstance(key, tuple) else (key,)
        n = len(group)
        fatal = int(group["fatal"].sum())
        low, high = wilson_interval(fatal, n)
        control, control_n = most_common_control(group["missing_control"])
        row = dict(zip(group_cols, key))
        row.update({
            "reports": n,
            "share_of_all_reports": round(n / len(df), 3),
            "fatal": fatal,
            "nonfatal_serious": n - fatal,
            "fatal_share": round(fatal / n, 2),
            "fatal_share_low": round(low, 2),
            "fatal_share_high": round(high, 2),
            "top_missing_control": control,
            "top_missing_control_reports": control_n,
        })
        rows.append(row)
    return pd.DataFrame(rows).sort_values("reports", ascending=False).reset_index(drop=True)


def load_records():
    llm = pd.read_csv(LLM_FILE)
    coded = pd.read_parquet(CODED_FILE)[["record_id", "Degree of Injury"]]
    df = llm.merge(coded, on="record_id", how="left")
    df = df[~df["record_id"].isin(DUPLICATES)].copy()
    missing = df["Degree of Injury"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} records have no Degree of Injury, check {CODED_FILE}")
    df["fatal"] = df["Degree of Injury"].str.strip().eq("Fatal")
    return df


def label_check(df):
    """On the test records: fatal share by cause with my hand labels vs the LLM's labels."""
    key = pd.read_csv(ANSWER_KEY)[["record_id", "cause", "activity"]]
    key = key[~key["record_id"].isin(DUPLICATES)]
    test = df[df["record_id"].isin(key["record_id"])]
    hand = test.drop(columns=["cause", "activity"]).merge(key, on="record_id")

    rows = []
    for cause in sorted(set(hand["cause"]) | set(test["cause"])):
        h = hand[hand["cause"] == cause]
        m = test[test["cause"] == cause]
        rows.append({
            "cause": cause,
            "hand_reports": len(h),
            "hand_fatal_share": round(h["fatal"].mean(), 2) if len(h) else None,
            "llm_reports": len(m),
            "llm_fatal_share": round(m["fatal"].mean(), 2) if len(m) else None,
        })
    return pd.DataFrame(rows), len(test)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = load_records()
    n = len(df)
    fatal = int(df["fatal"].sum())
    print(f"Records: {n}  fatal: {fatal} ({fatal / n:.0%})  nonfatal (serious): {n - fatal}")

    by_cause = outcome_table(df, ["cause"])
    by_activity = outcome_table(df, ["activity"])
    by_pair = outcome_table(df, ["activity", "cause"])
    by_cause.to_csv(f"{RESULTS_DIR}/outcome_by_cause.csv", index=False)
    by_activity.to_csv(f"{RESULTS_DIR}/outcome_by_activity.csv", index=False)
    by_pair.to_csv(f"{RESULTS_DIR}/outcome_by_pair.csv", index=False)

    # Rank pairs with a known activity and enough reports to say something.
    known = by_pair[(by_pair["activity"] != "not_stated") & (by_pair["reports"] >= MIN_REPORTS)]
    top = known.head(TOP_N)
    top.to_csv(f"{RESULTS_DIR}/top_pairs.csv", index=False)

    not_stated = by_activity.loc[by_activity["activity"] == "not_stated", "reports"].sum()
    small = (by_pair["reports"] < MIN_REPORTS).sum()
    print(f"Activity not stated in {not_stated} reports ({not_stated / n:.0%}); "
          f"{small} of {len(by_pair)} pairs have fewer than {MIN_REPORTS} reports.\n")

    cols = ["cause", "reports", "fatal", "fatal_share", "fatal_share_low", "fatal_share_high"]
    print("By cause:")
    print(by_cause[cols].to_string(index=False))

    cols = ["activity", "cause", "reports", "fatal", "fatal_share", "fatal_share_low",
            "fatal_share_high", "top_missing_control"]
    print(f"\nTop {TOP_N} activity-cause pairs by number of reports (all are deaths or serious injuries):")
    print(top[cols].to_string(index=False))

    check, test_n = label_check(df)
    check.to_csv(f"{RESULTS_DIR}/label_check.csv", index=False)
    print(f"\nCheck on {test_n} test records: fatal share by cause, hand labels vs LLM labels")
    print(check.to_string(index=False))


if __name__ == "__main__":
    main()
