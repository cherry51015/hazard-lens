"""
extract.py - Phase 4: label every accident report with an open-weight LLM.

Model: Qwen2.5-7B-Instruct, loaded in 4-bit so it fits on a free Colab T4 GPU.
The same model can run on Rodic's own server; no data leaves the machine.

How it works:
  1. Read the narratives from data/reports.parquet.
  2. For each one, build the prompt from schema.py (field definitions + 4 examples).
  3. Generate with greedy decoding (no randomness), so the same input always
     gives the same answer.
  4. Pull the JSON out of the answer and check every value against schema.py.
     If the JSON is broken, ask once more with a short reminder. If it is still
     broken, the fields get their fallback values and valid_json = False.
  5. Save to a CSV every few batches. If Colab disconnects, run the same
     command again: records already in the file are skipped.

The output file is committed to the repo, so nobody needs a GPU to run the demo.

Run (on Colab, see README):
  python extract.py --limit 20                    # quick test on 20 records
  python extract.py --out /content/drive/MyDrive/case5/llm_predictions.csv
"""

import argparse
import json
import os
import re
import time

import pandas as pd

from schema import LABEL_FIELDS, build_prompt, clean_labels, is_valid


# ---------------- Settings ----------------
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_OUT = "data/llm_predictions.csv"
BATCH_SIZE = 2           # the prompt is long (~1,700 tokens); 8 at a time ran out of memory on a T4
SAVE_EVERY = 10          # save to disk every 10 batches (20 records)
MAX_NEW_TOKENS = 200     # the JSON answer plus two short quotes (task and evidence)

SYSTEM_MESSAGE = "You are a careful construction safety analyst. You answer with JSON only."
RETRY_REMINDER = ("Your previous answer was not valid. Reply with ONLY one JSON object with the keys "
                  "cause, task, activity, equipment, missing_control, evidence, using only the allowed values.")


# ---------------- Reading the model's answer ----------------
def parse_answer(text):
    """
    Find the first {...} block in the model's text and read it as JSON.
    Returns (labels, ok, evidence, task):
      labels   -> dict with all four fields set to allowed values
      ok       -> True only if the JSON was readable AND every value was allowed
      evidence -> the words the model quoted for missing_control ("" if none)
      task     -> the words the model quoted for the worker's task ("" if none),
                  or None if the answer has no task key (answers from the first run)
    """
    found = re.search(r"\{.*?\}", text, re.DOTALL)
    if not found:
        return clean_labels({}), False, "", None

    try:
        raw = json.loads(found.group(0))
    except json.JSONDecodeError:
        return clean_labels({}), False, "", None

    if not isinstance(raw, dict):
        return clean_labels({}), False, "", None

    all_allowed = all(is_valid(field, raw.get(field, "")) for field in LABEL_FIELDS)
    evidence = raw.get("evidence", "")
    if not isinstance(evidence, str):
        evidence = ""
    task = raw.get("task")
    if task is not None and not isinstance(task, str):
        task = ""
    if isinstance(task, str):
        task = task.strip()
    return clean_labels(raw), all_allowed, evidence.strip(), task


def squash(text):
    """Lowercase and collapse spaces, so a quote can be found in the narrative."""
    return " ".join(text.lower().split())


# Words that say a control was missing or failed (golden rule 3 of the labelling guide).
# "collapsed" is left out on purpose: "the trench collapsed" describes the accident, not a missing control.
FAILURE_WORDS = re.compile(
    r"\b(not|no|without|never|lack\w*|missing|removed|fail\w*|broke|broken|gave way|dislodged|"
    r"detached|disconnected|came loose|defective|inadequate|improper\w*|"
    r"un(guarded|protected|covered|secured|shored|barricaded|tied|hooked|attached|clipped|anchored|braced))\b"
)


def check_control_evidence(labels, evidence, narrative):
    """
    A missing control is kept only if the model quoted words that
      1. really are in the report, and
      2. say something was missing or failed (a failure word).
    The quote is checked piece by piece (split at full stops, commas and
    semicolons), because the model sometimes joins or reorders parts of the report.
    Returns True if the control was changed to unclear.
    """
    if labels["missing_control"] == "unclear":
        return False

    text = squash(narrative)
    for piece in re.split(r"[.,;]\s+", evidence):
        piece = squash(piece).rstrip(".,;")
        if piece and piece in text and FAILURE_WORDS.search(piece):
            return False

    labels["missing_control"] = "unclear"
    return True


def check_task(labels, task):
    """
    The model says what the worker's task was before picking the activity.
    If it found no task in the report, the activity can only be not_stated.
    Returns True if the activity was changed.
    """
    if task is None:                      # first-run answers have no task: leave them alone
        return False
    if task == "" and labels["activity"] != "not_stated":
        labels["activity"] = "not_stated"
        return True
    return False


def apply_checks(labels, evidence, task, narrative):
    """Run both checks and return the extra columns saved for each record."""
    control_dropped = check_control_evidence(labels, evidence, narrative)
    activity_changed = check_task(labels, task)
    return {
        "task": task if task is not None else "",
        "control_evidence": evidence,
        "control_dropped": control_dropped,
        "activity_changed": activity_changed,
    }


# ---------------- Loading the model (GPU only) ----------------
def load_model():
    """Load Qwen in 4-bit. Imports are here so the rest of the file runs without a GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    four_bit = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,   # T4 has no bfloat16
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.padding_side = "left"   # needed for batched generation with decoder-only models
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=four_bit, device_map="auto")
    model.eval()
    print(f"Model loaded. GPU memory in use: {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    return tokenizer, model


def make_chat_text(tokenizer, narrative, retry=False):
    """Wrap the prompt in Qwen's chat format."""
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": build_prompt(narrative)},
    ]
    if retry:
        messages.append({"role": "user", "content": RETRY_REMINDER})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate(tokenizer, model, chat_texts):
    """Run one batch through the model and return the decoded answers."""
    import torch

    inputs = tokenizer(chat_texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,                      # greedy = temperature 0
            pad_token_id=tokenizer.eos_token_id,
        )
    # Keep only the newly generated tokens, not the prompt
    new_tokens = outputs[:, inputs["input_ids"].shape[1]:]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


# ---------------- Main loop ----------------
def load_done(out_path):
    """Read what was already saved, so a restarted run continues where it stopped."""
    if os.path.exists(out_path):
        done = pd.read_csv(out_path, dtype=str)
        print(f"Found {len(done)} records already in {out_path}, skipping them")
        return done
    return pd.DataFrame()


def generate_safely(tokenizer, model, chat_texts):
    """Run a batch; if the GPU runs out of memory, free it and do the reports one at a time."""
    import torch

    try:
        return generate(tokenizer, model, chat_texts)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("  out of GPU memory on this batch, running its reports one at a time")
        return [generate(tokenizer, model, [text])[0] for text in chat_texts]


def label_batch(tokenizer, model, batch):
    """Label one batch of reports. Returns a list of result rows."""
    chat_texts = [make_chat_text(tokenizer, n) for n in batch["narrative"]]
    answers = generate_safely(tokenizer, model, chat_texts)

    rows = []
    for (_, report), answer in zip(batch.iterrows(), answers):
        labels, ok, evidence, task = parse_answer(answer)
        retried = False

        if not ok:
            # One retry, with a reminder. Greedy decoding would otherwise repeat the same answer.
            retried = True
            retry_answer = generate(tokenizer, model, [make_chat_text(tokenizer, report["narrative"], retry=True)])[0]
            labels, ok, evidence, task = parse_answer(retry_answer)
            answer = retry_answer

        checks = apply_checks(labels, evidence, task, report["narrative"])

        row = {"record_id": report["record_id"]}
        row.update(labels)
        row.update(checks)
        row["valid_json"] = ok
        row["retried"] = retried
        row["raw_output"] = answer.strip()
        rows.append(row)
    return rows


def save(done, new_rows, out_path):
    combined = pd.concat([done, pd.DataFrame(new_rows)], ignore_index=True)
    folder = os.path.dirname(out_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    combined.to_csv(out_path, index=False)
    return combined


def recheck(out_path):
    """
    Re-read the saved raw model answers and apply parse_answer and both checks
    again. Needs no GPU: used when a check itself is changed after a run.
    """
    saved = pd.read_csv(out_path, dtype={"raw_output": str})
    narratives = pd.read_parquet("data/reports.parquet").set_index("record_id")["narrative"]
    for i, row in saved.iterrows():
        labels, ok, evidence, task = parse_answer(str(row["raw_output"]))
        checks = apply_checks(labels, evidence, task, narratives[row["record_id"]])
        for field in LABEL_FIELDS:
            saved.at[i, field] = labels[field]
        for column, value in checks.items():
            saved.at[i, column] = value
    saved.to_csv(out_path, index=False)
    print(f"Rechecked {len(saved)} records in {out_path}. Controls kept: "
          f"{(saved['missing_control'] != 'unclear').sum()}, dropped: {saved['control_dropped'].sum()}")


def main():
    parser = argparse.ArgumentParser(description="Label accident reports with Qwen2.5-7B-Instruct")
    parser.add_argument("--out", default=DEFAULT_OUT, help="where to save the predictions CSV")
    parser.add_argument("--limit", type=int, default=None, help="only label the first N records (for a test run)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="reports per batch (lower it if the GPU runs out of memory)")
    parser.add_argument("--recheck", action="store_true", help="re-apply the evidence check to a saved file (no GPU)")
    args = parser.parse_args()
    batch_size = args.batch_size

    if args.recheck:
        recheck(args.out)
        return

    reports = pd.read_parquet("data/reports.parquet")
    if args.limit:
        reports = reports.head(args.limit)

    done = load_done(args.out)
    if len(done) > 0:
        reports = reports[~reports["record_id"].isin(set(done["record_id"]))]
    print(f"{len(reports)} records left to label")
    if len(reports) == 0:
        return

    print(f"Loading {MODEL_NAME} in 4-bit ...")
    tokenizer, model = load_model()

    new_rows = []
    start = time.time()
    batch_starts = range(0, len(reports), batch_size)

    for batch_number, i in enumerate(batch_starts, start=1):
        batch = reports.iloc[i:i + batch_size]
        new_rows.extend(label_batch(tokenizer, model, batch))

        if batch_number % SAVE_EVERY == 0 or batch_number == len(batch_starts):
            done = save(done, new_rows, args.out)
            new_rows = []
            minutes = (time.time() - start) / 60
            print(f"  saved {len(done)} records  ({minutes:.1f} min so far)")

    valid_share = (done["valid_json"].astype(str) == "True").mean()
    print(f"\nDone. {len(done)} records in {args.out}. Valid JSON on first or second try: {valid_share:.1%}")


if __name__ == "__main__":
    main()
