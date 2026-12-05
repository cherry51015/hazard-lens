"""
data.py - Phase 1: load, clean and lock the OSHA accident data.

What this file does, in order:
  1. Loads the raw OSHA CSV from data/raw/
  2. Prints every column (names, how many are filled, how many unique values)
     so we know what coded fields exist. It does NOT print any values,
     so we never peek at the test records' coded fields.
  3. Keeps only construction cases (the Kaggle file also has factories, farms, etc.),
     then cleans the narratives: trims spaces, drops empty / very short ones,
     drops exact duplicate narratives.
  4. Picks the 150 test records (panel IDs if we ever get them,
     otherwise a random sample with SEED = 42).
  5. Saves the data in two separate files:
       - reports.parquet      -> record_id, narrative, is_test   (used by everything)
       - coded_fields.parquet -> record_id + OSHA's coded columns (test rows are opened only by
                                 evaluate.py and analyze.py, after the system is built;
                                 baseline.py uses non-test rows as a development check)
     Keeping coded fields in their own file is how we "lock" them away.

Run:  python data.py
"""

import os
import re

import pandas as pd


# ---------------- Settings ----------------
RAW_DIR = "data/raw"            # put the Kaggle CSV here
OUT_DIR = "data"
RESULTS_DIR = "results"

TEXT_COLUMN = "Abstract Text"   # the column that holds the accident narrative
ID_COLUMN = None                # no fully unique ID column exists, so we create one (see make_record_ids)
OSHA_NUMBER_COLUMN = "summary_nr"  # OSHA's own report number, kept as a reference

# OSHA only fills these two columns for construction cases (see keep_construction)
END_USE_COLUMN = "Construction End Use"
PROJECT_TYPE_COLUMN = "Project Type"

TEST_SIZE = 150
SEED = 42
MIN_WORDS = 10                  # narratives shorter than this are too thin to label

# If the panel ever sends test IDs, put them in this file (one column: record_id)
# and they will be used instead of the random sample.
PANEL_IDS_FILE = "data/panel_test_ids.csv"


# ---------------- Step 1: load ----------------
def find_raw_csv():
    """Return the path of the single CSV file inside data/raw/."""
    if not os.path.isdir(RAW_DIR):
        raise SystemExit(f"Folder {RAW_DIR}/ not found. Create it and put the Kaggle CSV inside.")

    csv_files = [f for f in os.listdir(RAW_DIR) if f.lower().endswith(".csv")]

    if len(csv_files) == 0:
        raise SystemExit(f"No CSV file found in {RAW_DIR}/. Download the OSHA dataset from Kaggle first.")
    if len(csv_files) > 1:
        raise SystemExit(f"More than one CSV in {RAW_DIR}/: {csv_files}. Keep only the main one.")

    return os.path.join(RAW_DIR, csv_files[0])


def load_raw(path):
    """Read the CSV. Old government exports are often not UTF-8, so fall back to latin-1."""
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")

    # Drop the leftover pandas index column some Kaggle files have ("Unnamed: 0")
    leftover_cols = [c for c in df.columns if c.startswith("Unnamed")]
    df = df.drop(columns=leftover_cols)

    print(f"Loaded {len(df)} rows and {len(df.columns)} columns from {path}")
    return df


# ---------------- Step 2: look at the columns ----------------
def describe_columns(df):
    """
    Print and save a summary of every column: name, filled count, unique count.
    We deliberately do not print example values, so the test records'
    coded fields stay unseen.
    """
    rows = []
    for col in df.columns:
        rows.append({
            "column": col,
            "filled": int(df[col].notna().sum()),
            "unique_values": int(df[col].nunique()),
            "dtype": str(df[col].dtype),
        })

    summary = pd.DataFrame(rows)
    print("\nColumns in the raw data:")
    print(summary.to_string(index=False))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary.to_csv(os.path.join(RESULTS_DIR, "columns_overview.csv"), index=False)
    return summary


# ---------------- Step 3: IDs and cleaning ----------------
def make_record_ids(df):
    """
    Give every row a stable ID like R00001, based on its row position in the
    original Kaggle file. Same file -> same IDs, so anyone can reproduce them.
    We do this BEFORE any cleaning so the IDs always point back to the raw file.
    """
    if ID_COLUMN is not None:
        df["record_id"] = df[ID_COLUMN].astype(str)
    else:
        df["record_id"] = [f"R{i:05d}" for i in range(1, len(df) + 1)]
    return df


def keep_construction(df):
    """
    The Kaggle file is NOT construction-only: it also has factories, sawmills,
    farms, warehouses and offices. OSHA fills in 'Construction End Use' and
    'Project Type' only for construction cases, so we keep a row if either
    one is filled in.

    This uses the coded fields only as a yes/no filter, applied by code to every
    row the same way. We never read their values for the test records.
    """
    has_end_use = df[END_USE_COLUMN].fillna("").str.strip() != ""
    has_project_type = df[PROJECT_TYPE_COLUMN].fillna("").str.strip() != ""
    is_construction = has_end_use | has_project_type

    print(f"\nConstruction filter: keeping {is_construction.sum()} of {len(df)} rows "
          f"(dropping {(~is_construction).sum()} non-construction rows)")
    return df[is_construction].copy()


def remove_repeated_tail(text):
    """
    Many OSHA narratives end with a copy of their own last words, e.g.
    '...and died. long handle. Employee received electrical shock and died.'
    If the end of the text is an exact repeat of the words just before it,
    drop the repeat. We only look at tails of 15+ characters so we never cut
    a normal short repetition like 'very very'.
    """
    longest_tail = len(text) // 2
    for tail_length in range(longest_tail, 14, -1):
        tail = text[-tail_length:].strip()
        before = text[:-tail_length].rstrip()
        if before.endswith(tail):
            return before
    return text


def clean_text(text):
    """Trim the narrative, squeeze spaces / line breaks, and drop a repeated tail."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text).strip()

    # Repeat until nothing changes, in case the tail was copied more than once.
    shorter = remove_repeated_tail(text)
    while shorter != text:
        text = shorter
        shorter = remove_repeated_tail(text)
    return text


def clean_reports(df):
    """Keep only rows with a usable narrative, and remove duplicate narratives."""
    if TEXT_COLUMN not in df.columns:
        raise SystemExit(
            f"Narrative column '{TEXT_COLUMN}' not found.\n"
            f"Available columns: {list(df.columns)}\n"
            f"Update TEXT_COLUMN at the top of data.py."
        )

    start_count = len(df)
    df["narrative"] = df[TEXT_COLUMN].apply(clean_text)

    # 1. Empty or very short narratives: nothing useful to label or search.
    word_counts = df["narrative"].str.split().str.len()
    too_short = word_counts < MIN_WORDS
    print(f"\nDropping {too_short.sum()} rows with fewer than {MIN_WORDS} words")
    df = df[~too_short]

    # 2. Duplicate narratives. OSHA often has one row per injured worker for the
    #    same accident, so the same abstract appears several times. We keep the
    #    first copy so each accident is counted and searched only once.
    #    Compare in lowercase so small case differences don't hide a duplicate.
    lowered = df["narrative"].str.lower()
    is_duplicate = lowered.duplicated(keep="first")
    print(f"Dropping {is_duplicate.sum()} duplicate narratives")
    df = df[~is_duplicate]

    print(f"Kept {len(df)} of {start_count} rows after cleaning")
    return df.reset_index(drop=True)


# ---------------- Step 4: pick the test set ----------------
def pick_test_ids(df):
    """Use the panel's IDs if that file exists, otherwise sample 150 with a fixed seed."""
    if os.path.exists(PANEL_IDS_FILE):
        panel_ids = pd.read_csv(PANEL_IDS_FILE)["record_id"].astype(str).tolist()
        missing = [i for i in panel_ids if i not in set(df["record_id"])]
        if missing:
            print(f"WARNING: {len(missing)} panel IDs are not in the cleaned data: {missing[:10]}")
        print(f"\nUsing {len(panel_ids)} test IDs from {PANEL_IDS_FILE}")
        return panel_ids

    sample = df.sample(n=TEST_SIZE, random_state=SEED)
    print(f"\nNo panel IDs found. Picked {TEST_SIZE} random test records with seed {SEED}")
    return sample["record_id"].tolist()


# ---------------- Step 5: save ----------------
def save_outputs(df, test_ids):
    test_ids_set = set(test_ids)
    df["is_test"] = df["record_id"].isin(test_ids_set)

    # File 1: text only. Every later step (baseline, LLM, retrieval) reads this.
    # summary_nr is OSHA's own report number. It is not a coded field, just a
    # reference, so we keep it here: anyone can look the case up on osha.gov.
    # (It is not fully unique in the raw data, so record_id stays our main key.)
    reports = df[["record_id", OSHA_NUMBER_COLUMN, "narrative", "is_test"]]
    reports.to_parquet(os.path.join(OUT_DIR, "reports.parquet"), index=False)

    # File 2: OSHA's own coded fields, kept apart. Only evaluate.py opens this,
    # and only after the system is built.
    coded_cols = [c for c in df.columns
                  if c not in ("narrative", "is_test", TEXT_COLUMN, OSHA_NUMBER_COLUMN)]
    coded = df[coded_cols]
    coded.to_parquet(os.path.join(OUT_DIR, "coded_fields.parquet"), index=False)

    # File 3: the list of test IDs, so the split is written down and reviewable.
    pd.DataFrame({"record_id": test_ids}).to_csv(os.path.join(OUT_DIR, "test_ids.csv"), index=False)

    # File 4: the 150 test narratives on their own, ready for hand labelling.
    test_texts = reports[reports["is_test"]][["record_id", "narrative"]]
    test_texts.to_csv(os.path.join(OUT_DIR, "test_narratives.csv"), index=False)

    print("\nSaved:")
    print(f"  data/reports.parquet       {len(reports)} records ({df['is_test'].sum()} test)")
    print(f"  data/coded_fields.parquet  {len(coded_cols)} coded columns (locked until evaluation)")
    print(f"  data/test_ids.csv          {len(test_ids)} IDs")
    print(f"  data/test_narratives.csv   narratives to hand-label")


def main():
    path = find_raw_csv()
    df = load_raw(path)
    describe_columns(df)

    df = make_record_ids(df)
    df = keep_construction(df)
    df = clean_reports(df)

    test_ids = pick_test_ids(df)
    save_outputs(df, test_ids)


if __name__ == "__main__":
    main()
