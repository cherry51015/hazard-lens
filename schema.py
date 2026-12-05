"""
schema.py - Phase 2: the label scheme. The ONE place where label values live.

Everything else reads from here:
  - the hand-labelling sheets (labels/labels_main.csv, labels/labels_second.csv)
  - the check that catches typos in those sheets
  - the baseline and the LLM, whose answers must use these exact values
  - the LLM prompt (built from the definitions below, so it never goes out of sync)

To add or rename a label, edit FIELDS below and nothing else.

Run:
  python schema.py          -> creates the blank labelling sheets (never overwrites)
  python schema.py check    -> checks the sheets for blanks and invalid values
"""

import os
import sys

import pandas as pd


# ---------------- The four fields and their allowed values ----------------
# Each value has a one-line definition. The full rules and examples are in
# labelling_guide.md; keep the two in step.

FIELDS = {
    "cause": {
        "fall_from_height": "Fell to a lower level: from a roof, ladder, scaffold, lift, edge, or through an opening or skylight.",
        "struck_by": "Hit by a moving or falling object or vehicle: falling material, swinging load, vehicle, equipment bucket, flying debris.",
        "caught_in_between": "Crushed, pinned or buried: trench or structure collapse, caught between objects, pulled into machinery, pinned by an overturned machine.",
        "electrocution": "Electric shock or contact with an energized part or power line. Use this even if a fall or burn followed.",
        "other": "A clear cause that is none of the above: fall on the same level, heat, drowning, explosion, fire, inhalation, struck against a fixed object.",
        "unclear": "The report does not say how the injury happened.",
    },
    "activity": {
        "roofing": "Installing, repairing, inspecting or cleaning a roof, roof deck, gutters on a roof, or skylights.",
        "framing_carpentry": "Wood framing, trusses, joists, walls, floors, sheathing, stairs, carpentry.",
        "steel_erection": "Structural steel, iron work, metal decking, precast concrete erection.",
        "concrete_masonry": "Concrete pouring or pumping, formwork/shuttering, rebar, block or brick laying, plastering.",
        "excavation_trenching": "Digging, trenching, work inside an excavation, laying pipes or utilities in a trench.",
        "electrical_work": "Wiring, panels, conduit, lighting, utility poles, power line work.",
        "demolition": "Tearing down or dismantling structures or parts of them.",
        "road_work": "Road, highway or bridge deck work: paving, milling, compacting, line work, setting up or removing traffic control.",
        "material_handling": "Lifting, moving, loading, unloading or rigging materials, including crane lifts.",
        "finishing": "Painting, siding, drywall, insulation, fireproofing, flooring, windows, cleaning of a building.",
        "equipment_operation": "Driving or operating a vehicle or heavy machine was the task itself (not lifting a load).",
        "other": "A clear activity that is none of the above.",
        "not_stated": "The report does not say what work was being done.",
    },
    "equipment": {
        "ladder": "Any ladder: step, extension, fixed.",
        "scaffold": "Scaffold, scaffold plank, pump jack, mast climber, or a work platform built on site.",
        "aerial_lift": "Scissor lift, boom lift, bucket truck, or a forklift-raised platform used to lift a worker.",
        "crane": "Crane, hoist, derrick, or their load and rigging.",
        "heavy_equipment": "Excavator, backhoe, loader, bulldozer, skid steer, roller, forklift (moving material), other earthmoving machines.",
        "vehicle": "Truck, dump truck, pickup, car, utility vehicle, or a public vehicle entering the work zone.",
        "power_tool": "Hand-held or bench power tools: saws, nail guns, drills, grinders, torches, sprayers.",
        "none": "The report describes what happened and no equipment played a part (e.g. fell off a roof edge).",
        "other": "Equipment played a part but it is none of the above.",
        "not_stated": "The report is too vague to tell whether any equipment was involved.",
    },
    "missing_control": {
        "fall_protection": "Report states no harness / not tied off, no guardrail, or an unprotected edge, opening or skylight.",
        "cave_in_protection": "Report states a trench or excavation had no or poor shoring, sloping, benching or trench box.",
        "electrical_safety": "Report states work on parts that should have been de-energized or locked out, or too close to power lines.",
        "machine_guarding_lockout": "Report states moving machine parts were unguarded, or a machine was not locked out before work on it.",
        "traffic_control": "Report states missing traffic control, barriers, spotter or backup alarm for vehicles or mobile equipment.",
        "load_securing": "Report states a load or material was not secured, braced or rigged properly, or a worker was under a suspended load.",
        "equipment_setup": "Report states equipment, a scaffold or a platform was defective, improvised, overloaded, misused, or without rollover protection / seatbelt.",
        "ppe": "Report states other personal protective equipment was missing: hard hat, eye protection, gloves, respirator.",
        "unclear": "The report does not state which control was missing or failed. DEFAULT: use this unless the report says so.",
    },
}

LABEL_FIELDS = list(FIELDS.keys())

# What to use when a value is missing or invalid (e.g. a bad LLM answer).
FALLBACK_VALUE = {
    "cause": "unclear",
    "activity": "not_stated",
    "equipment": "not_stated",
    "missing_control": "unclear",
}

# OSHA's own 'Event type' codes mapped to our cause values.
# Used ONLY in evaluate.py, as the consistency check the case asks for.
OSHA_EVENT_TYPE_TO_CAUSE = {
    "Fall (from elevation)": "fall_from_height",
    "Struck-by": "struck_by",
    "Caught in or between": "caught_in_between",
    "Shock": "electrocution",
    # Everything else (Fall (same level), Struck against, Inhalation, ...) is 'other'
}


# ---------------- Checking a value ----------------
def normalise_value(text):
    """Turn 'Fall From Height ' or 'fall-from-height' into 'fall_from_height'."""
    if not isinstance(text, str):
        return ""
    text = text.strip().lower()
    text = text.replace("-", "_").replace("/", "_").replace(" ", "_")
    while "__" in text:
        text = text.replace("__", "_")
    return text


def is_valid(field, value):
    return normalise_value(value) in FIELDS[field]


def clean_labels(labels):
    """
    Take a dict like {'cause': 'Struck by', 'activity': 'roofing', ...}
    and return a dict with every field set to a valid value.
    Invalid or missing values become the field's fallback value.
    """
    cleaned = {}
    for field in LABEL_FIELDS:
        value = normalise_value(labels.get(field, ""))
        if value in FIELDS[field]:
            cleaned[field] = value
        else:
            cleaned[field] = FALLBACK_VALUE[field]
    return cleaned


# ---------------- The LLM prompt ----------------
# Worked examples for the LLM. All are from the NON-test records (checked in
# check_examples_not_in_test). Their labels follow labelling_guide.md.
PROMPT_EXAMPLES = [
    {
        "record_id": "R04517",
        "narrative": "At approximately 11:45 p.m. on September 9, 2015, an employee was run over by a dump truck and killed while involved in an asphalt milling operation.",
        "labels": {"cause": "struck_by", "activity": "road_work", "equipment": "vehicle", "missing_control": "unclear"},
        "task": "involved in an asphalt milling operation",
    },
    {
        "record_id": "R00099",
        "narrative": "At 12:15 p.m. on May 7, 2017, an employee was stretching a protective membrane over the top of a commercial roof structure. The employee fell approximately 28 feet from the roof and struck the ground. The employee was killed as a result of their injuries.",
        "labels": {"cause": "fall_from_height", "activity": "roofing", "equipment": "none", "missing_control": "unclear"},
        "task": "stretching a protective membrane over the top of a commercial roof structure",
    },
    {
        "record_id": "R03091",
        "narrative": "At approximately 6:30 a.m. on July 29, 2016, Employee #1, an electrician, was assembling a main electrical panel while standing on the second step of a 4 foot stepladder. While pulling wires through a conduit above the panel he made contact with energized electrical components and fell from the step ladder. He was hospitalized and later died due to his electrocution.",
        "labels": {"cause": "electrocution", "activity": "electrical_work", "equipment": "ladder", "missing_control": "unclear"},
        "task": "assembling a main electrical panel",
    },
    {
        "record_id": "R00883",
        "narrative": "At approximately 8:00 a.m. on March 14, 2017, an employee jumped into a trench to probe for a buried sewer pipe. The trench collapsed injuring the employee. The employee suffered a sprained right ankle, twisted right knee and strained back. The employee was hospitalized. Factors contributing to this incident were the fact that the employees did not install the proper shoring into this trench prior to entering.",
        "labels": {"cause": "caught_in_between", "activity": "excavation_trenching", "equipment": "none", "missing_control": "cave_in_protection"},
        "task": "probe for a buried sewer pipe",
        "evidence": "did not install the proper shoring",
    },
    {
        # Added for the activity fix: climbing a ladder is not a task, so activity is not_stated.
        "record_id": "R00444",
        "narrative": "At approximately 10:30 a.m. on April 10, 2017, an employee was climbing a ladder. The employee fell from ladder. The employee suffered from head injuries and was killed.",
        "labels": {"cause": "fall_from_height", "activity": "not_stated", "equipment": "ladder", "missing_control": "unclear"},
        "task": "",
    },
]


def describe_fields_for_prompt():
    """Write the field definitions as plain text for the prompt."""
    lines = []
    for field, values in FIELDS.items():
        lines.append(f"{field}:")
        for value, meaning in values.items():
            lines.append(f"  - {value}: {meaning}")
        lines.append("")
    return "\n".join(lines)


# The main tie-break rules from labelling_guide.md, so the model follows the same
# rules as the hand labels it is scored against. Keep these in sync with the guide.
TIE_BREAK_RULES = (
    "- cause: a chain of events -> label the first harmful event (a shock that caused a fall = electrocution).\n"
    "- cause: a trench or structure collapse -> caught_in_between. A single falling object -> struck_by.\n"
    "- cause: an overturned machine pinning the operator -> caught_in_between.\n"
    "- cause: run over or backed over by a vehicle or machine -> struck_by, even if it says crushed.\n"
    "- cause: a hand or body went into a running blade -> caught_in_between; "
    "the tool moved and hit the person -> struck_by.\n"
    "- cause: thrown from a vehicle or trailer in a crash -> other.\n"
    "- activity: label the trade task, not the place. Moving or carrying anything -> material_handling. "
    "Operating a machine as part of a trade goes to that trade. "
    "If the worker's own task is not stated -> not_stated.\n"
    "- equipment: only equipment that was part of how the injury happened. Railings, floors, roofs, "
    "skylights and power lines are not equipment. A lift raising a load (not a worker) -> crane.\n"
    "- missing_control: a guardrail, railing or hole cover that failed, gave way or was missing -> fall_protection.\n"
    "- missing_control: power line contact -> unclear, unless the report says the distance was not kept "
    "or the line should have been de-energized. A circuit live while being worked on -> electrical_safety.\n"
    "- missing_control: a machine or lift overturned with no reason given -> unclear.\n"
    "- missing_control: never pick a control just because it might have helped.\n"
)


# Activity was the weakest field: the model named a trade from the PLACE (roof, concrete floor)
# even when the report never said what the worker was doing. So it first copies the task, then
# picks the activity from that task. extract.py sets activity to not_stated if the task is empty.
TASK_RULES = (
    "- task: before choosing activity, copy the words from the report that say what work the injured "
    "worker was doing (their job task). Not where they were, not how they got hurt. Walking, climbing, "
    "standing or 'working on a site' is not a task. Read the whole report: the task is often in the first "
    "sentence, before the accident ('was working to level the wall panels'). Carrying or moving material "
    "while climbing or walking is a task ('climbing a ladder with a packet of shingles'). Only if no task "
    "is stated anywhere is task an empty string.\n"
    "- activity: choose it from the task only, never from the place (a roof, a concrete floor, a trench "
    "nearby). If task is empty -> not_stated. If the task fits none of the listed trades -> other.\n"
)


def build_prompt(narrative):
    """Build the full extraction prompt for one accident narrative."""
    examples_text = ""
    for example in PROMPT_EXAMPLES:
        answer = example["labels"]
        examples_text += (
            f"Report: {example['narrative']}\n"
            f'Answer: {{"cause": "{answer["cause"]}", "task": "{example.get("task", "")}", '
            f'"activity": "{answer["activity"]}", '
            f'"equipment": "{answer["equipment"]}", "missing_control": "{answer["missing_control"]}", '
            f'"evidence": "{example.get("evidence", "")}"}}\n\n'
        )

    prompt = (
        "You label construction accident reports. Read the report and pick exactly one value "
        "for each of the four fields below. Use only the values listed.\n\n"
        f"{describe_fields_for_prompt()}"
        "Rules:\n"
        "- Base every answer only on what the report says. Do not guess.\n"
        "- missing_control: choose a control ONLY if the report states it was missing, not used or failed. "
        "An accident happening is not evidence on its own. Otherwise answer unclear.\n"
        "- evidence: copy the exact words from the report that say the control was missing, not used, "
        "removed or failed (e.g. 'not tied off', 'unguarded', 'no shoring'). Words that only describe "
        "the accident (e.g. 'fell through an opening') are not evidence. "
        "If missing_control is unclear, evidence is an empty string.\n"
        "- If several apply, pick the one that most directly led to the injury.\n"
        f"{TASK_RULES}"
        f"{TIE_BREAK_RULES}"
        "- Reply with one JSON object and nothing else.\n\n"
        f"{examples_text}"
        f"Report: {narrative}\n"
        "Answer:"
    )
    return prompt


# ---------------- Labelling sheets ----------------
LABELS_DIR = "labels"
MAIN_SHEET = os.path.join(LABELS_DIR, "labels_main.csv")      # main labeller: all 150 test records
SECOND_SHEET = os.path.join(LABELS_DIR, "labels_second.csv")  # second labeller: 50 of them
SECOND_LABELLER_COUNT = 50
SEED = 42


def check_examples_not_in_test():
    """The prompt examples must never be test records, or the test would be unfair."""
    test_ids = set(pd.read_csv("data/test_ids.csv")["record_id"])
    for example in PROMPT_EXAMPLES:
        if example["record_id"] in test_ids:
            raise SystemExit(f"Prompt example {example['record_id']} is a test record. Replace it.")


def make_label_sheets():
    """Create the two blank sheets. Never overwrite: they may already hold hours of labels."""
    os.makedirs(LABELS_DIR, exist_ok=True)
    test_texts = pd.read_csv("data/test_narratives.csv")

    blank = test_texts[["record_id", "narrative"]].copy()
    for field in LABEL_FIELDS:
        blank[field] = ""
    blank["notes"] = ""

    if os.path.exists(MAIN_SHEET):
        print(f"{MAIN_SHEET} already exists, not touching it.")
    else:
        # utf-8-sig so Excel opens it with the right characters
        blank.to_csv(MAIN_SHEET, index=False, encoding="utf-8-sig")
        print(f"Created {MAIN_SHEET} with {len(blank)} records")

    if os.path.exists(SECOND_SHEET):
        print(f"{SECOND_SHEET} already exists, not touching it.")
    else:
        # A random 50, in a shuffled order, so the second labeller's sheet
        # does not line up row-by-row with yours.
        second = blank.sample(n=SECOND_LABELLER_COUNT, random_state=SEED)
        second.to_csv(SECOND_SHEET, index=False, encoding="utf-8-sig")
        print(f"Created {SECOND_SHEET} with {len(second)} records")


def read_sheet(path):
    """Read a labelling sheet. Excel sometimes re-saves CSVs in its own encoding."""
    try:
        return pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1252", dtype=str)


def check_sheet(path):
    """Print how many rows are done, and every blank or invalid value."""
    if not os.path.exists(path):
        print(f"{path}: not found (run python schema.py first)")
        return

    sheet = read_sheet(path)
    problems = []
    done_rows = 0

    for _, row in sheet.iterrows():
        row_ok = True
        for field in LABEL_FIELDS:
            value = row.get(field)
            if not isinstance(value, str) or value.strip() == "":
                row_ok = False
            elif not is_valid(field, value):
                row_ok = False
                problems.append(f"  {row['record_id']}  {field} = '{value}' is not an allowed value")
        if row_ok:
            done_rows += 1

    print(f"\n{path}: {done_rows} of {len(sheet)} rows fully labelled")
    if problems:
        print("Invalid values (fix these):")
        for line in problems:
            print(line)


def print_scheme():
    for field, values in FIELDS.items():
        print(f"\n{field}: " + ", ".join(values.keys()))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check_sheet(MAIN_SHEET)
        check_sheet(SECOND_SHEET)
        return

    check_examples_not_in_test()
    make_label_sheets()
    print_scheme()


if __name__ == "__main__":
    main()
