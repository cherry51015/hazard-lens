"""
baseline.py - Phase 3: the simple method the LLM has to beat.

Keyword rules, no training. For each field we go through a list of
(label, pattern) rules in order and take the FIRST one that matches.
If nothing matches, the field gets its fallback value (unclear / not_stated).

Why keyword rules and not TF-IDF + logistic regression?
  Logistic regression needs labelled training data. Our only hand labels are
  the 150 TEST records, and training on them would make the test meaningless.
  Keyword rules need no training data and every decision can be explained:
  for each prediction we also save the exact words that triggered it.

Rules were written by reading NON-test narratives only.

Run:  python baseline.py
Output: data/baseline_predictions.csv  (every record: 4 labels + the matched words)
"""

import re

import pandas as pd

from schema import FALLBACK_VALUE, LABEL_FIELDS, OSHA_EVENT_TYPE_TO_CAUSE, clean_labels


# ---------------- The rules ----------------
# Each rule is (label, regex). ORDER MATTERS: the first match wins, so the
# more specific / more decisive rules come first.

CAUSE_RULES = [
    # Electric shock first: it usually starts the chain (shock -> fall).
    ("electrocution", r"electrocut|electric(al)? shock|\bshocked\b|received a shock|arc flash|contacted? (an? )?(energized|overhead|power|electrical)"),
    # Collapses, pinning, entanglement.
    # ("buried" only as "was/were buried", so "a buried sewer pipe" does not count.)
    ("caught_in_between", r"cave[- ]?in|(trench|excavation|wall|face|structure|building|ceiling)( \w+)? (partially )?collapsed|"
                          r"wall of the (trench|excavation)|\bcaught[- ](in|between|under)|\bpinned\b|\btrapped\b|"
                          r"(was|were|became) (partially )?buried|\bengulfed\b|crushed between|pulled (in|into|between)|"
                          r"entangle|\btangled\b|rolled over|overturned|tipped over"),
    # Hit by something moving or falling.
    ("struck_by", r"struck by|was struck|hit by|was hit|run over|ran over|backed over|"
                  r"(struck|striking|hit|hitting) (him|her|the employee|employee)|kicked back|"
                  r"fell on (him|her|top of)|landed on (him|her)"),
    # Falls to a lower level.
    ("fall_from_height", r"\bfell\b|\bfalling (from|off|through)\b|fall from|fall of|fell through|\bfall(ing)? to\b|to fall\b"),
    # Clear causes outside the four main ones, including medical events.
    ("other", r"heat (stroke|exhaustion|illness)|drown|explosion|exploded|\bfire\b|\bburns?\b|inhal|asphyxia|carbon monoxide|"
              r"struck against|tripped|slipped|chest pain|heart attack|cardiac|medical condition|unresponsive|"
              r"(employee|he|she) collapsed"),
]

ACTIVITY_RULES = [
    ("demolition", r"demoli|tearing down|tear down|dismantl"),
    ("excavation_trenching", r"trench|excavat|sewer|water main|water line|storm drain|manhole|digging|\bdig\b"),
    ("roofing", r"\broof|shingle|skylight"),
    ("electrical_work", r"electrician|wiring|conduit|electrical panel|breaker|junction box|light fixture|lineman|utility pole|"
                        r"power pole|transformer|switch ?gear"),
    ("steel_erection", r"steel erect|iron ?worker|metal deck|decking|steel beam|structural steel|girder|precast|steel joist"),
    ("concrete_masonry", r"pour(ing)? concrete|concrete (pour|pump|truck|form|wall|block|slab)|pumping concrete|form ?work|"
                         r"\bforms\b|rebar|mason|brick|cinder block|block wall|plaster|stucco|shotcrete|grout|bull float"),
    ("framing_carpentry", r"\bfram(ing|er|ed)\b|truss|\bjoists?\b|carpent|sheathing|\bstuds?\b|plywood"),
    ("finishing", r"paint|siding|drywall|insulation|fireproof|flooring|window|gutter|\btile|pressure wash|caulk|stain(ing)?\b"),
    ("road_work", r"highway|roadway|interstate|paving|asphalt|milling|road construction|flagger|traffic control|lane closure|"
                  r"traffic cones?|work zone|road work|bridge deck"),
    ("material_handling", r"unload|loading|rigging|rigger|carrying|lifting (a|the|materials?)|moving (a|the|materials?)|"
                          r"\bhoist(ing)?\b|crane (was )?lift"),
    ("equipment_operation", r"(operating|driving|drove|operated) (a|an|the|his|her) "),
]

EQUIPMENT_RULES = [
    ("aerial_lift", r"scissors? lift|boom lift|aerial lift|aerial device|man ?lift|bucket truck|cherry picker|"
                    r"articulat\w* boom|lift basket"),
    ("scaffold", r"scaffold|pump ?jack|mast[- ]climb|work platform|\bplanks?\b"),
    ("ladder", r"ladder"),
    ("crane", r"\bcrane|\bhoist|derrick|rigging|\bsling"),
    ("heavy_equipment", r"excavator|backhoe|loader|bulldozer|\bdozer|skid[- ]?steer|bobcat|\broller\b|compactor|fork ?lift|"
                        r"grader|trencher|telehandler|\blull\b|milling machine|paver"),
    ("vehicle", r"truck|vehicle|\bcars?\b|pickup|trailer|\bvan\b|tractor|semi\b"),
    ("power_tool", r"\bsaw\b|nail ?gun|nailer|\bdrill|grinder|torch|jackhammer|chipping hammer|sprayer|spray(ing)? wand|"
                   r"power tool|welding"),
]

# Missing control: STRICT. Only phrases that say a control was missing,
# not used or failed. An accident on its own is never enough.
CONTROL_RULES = [
    ("cave_in_protection", r"no shoring|not shored|lack of shoring|without shoring|proper shoring|inadequate (shoring|sloping)|"
                           r"unprotected (trench|excavation)|not (properly )?sloped|no trench box|without (a )?trench box|"
                           r"no (protective|cave-in) (system|protection)"),
    ("fall_protection", r"not tied[- ]off|wasn't tied|was not tied|no fall protection|without fall protection|"
                        r"fall protection (was|were) not|not (wearing|using) (a |his |her |any )?(harness|fall protection|personal fall)|"
                        r"unhooked|removed (his|her|the) harness|unprotected (edge|side|opening|floor|roof|hole)|"
                        r"unguarded (opening|edge|catwalk|skylight|floor|hole|side)|no guard ?rails?|"
                        r"guard ?rails? (was|were|had been) (not|removed|missing)|uncovered (hole|opening|skylight)"),
    ("electrical_safety", r"not de-?energized|without de-?energiz|had not been de-?energized|while (it was )?energized|"
                          r"live (wire|circuit|line|electrical)|too close to (the |an )?(overhead )?(power|energized)|"
                          r"minimum (approach )?distance"),
    ("machine_guarding_lockout", r"unguarded (machine|sprocket|belt|chain|blade|rotating|moving|shaft|pulley|auger|point)|"
                                 r"guard (was|had been) removed|without (a |the )?guard\b|not locked out|lock(ed)?[- ]?out|tag[- ]?out"),
    ("traffic_control", r"no (flagger|spotter|backup alarm|back-up alarm|traffic control)|without (a )?(spotter|flagger)|"
                        r"back-?up alarm (was|did) not|not barricaded|no barricade"),
    ("load_securing", r"not (properly )?secured|unsecured|not (properly )?braced|improperly rigged|not properly rigged|"
                      r"rigging failed|under (a|the) suspended load|not tied down"),
    ("equipment_setup", r"makeshift|improvised|defective|malfunction|not attached to|overloaded|"
                        r"(platform|scaffold|plank|ladder|brake|brakes) (failed|broke|collapsed|gave way)|"
                        r"not wearing (a |his |her )?seat ?belt|seat ?belt (was )?not|no (rollover|roll-over) protect"),
    ("ppe", r"not wearing (a |his |her )?(hard hat|helmet|safety glasses|eye protection|gloves|respirator)|"
            r"without (a )?(hard hat|respirator|eye protection)|no hard hat"),
]

RULES_BY_FIELD = {
    "cause": CAUSE_RULES,
    "activity": ACTIVITY_RULES,
    "equipment": EQUIPMENT_RULES,
    "missing_control": CONTROL_RULES,
}


# ---------------- Applying the rules ----------------
def first_match(text, rules):
    """Return (label, matched words) for the first rule that matches, or (None, '')."""
    for label, pattern in rules:
        found = re.search(pattern, text)
        if found:
            return label, found.group(0)
    return None, ""


def predict(narrative):
    """
    Label one narrative. Returns (labels, evidence):
      labels   -> {'cause': ..., 'activity': ..., 'equipment': ..., 'missing_control': ...}
      evidence -> the words that triggered each label ('' if the fallback was used)
    """
    text = narrative.lower()
    labels = {}
    evidence = {}

    for field in LABEL_FIELDS:
        label, words = first_match(text, RULES_BY_FIELD[field])
        labels[field] = label if label else FALLBACK_VALUE[field]
        evidence[field] = words

    # Equipment: 'none' vs 'not_stated'. If no equipment word matched but the
    # report clearly says how the injury happened, then no equipment played a
    # part ('none'). If even the cause is unclear, we can't tell ('not_stated').
    if evidence["equipment"] == "" and labels["cause"] != "unclear":
        labels["equipment"] = "none"

    return clean_labels(labels), evidence


def predict_all(reports):
    rows = []
    for _, report in reports.iterrows():
        labels, evidence = predict(report["narrative"])
        row = {"record_id": report["record_id"]}
        for field in LABEL_FIELDS:
            row[field] = labels[field]
            row[field + "_evidence"] = evidence[field]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------- A quick sanity check on NON-test rows ----------------
def check_cause_on_non_test(predictions, reports):
    """
    Compare our cause with OSHA's own 'Event type' code, on NON-test rows only.
    This is a development check to catch broken rules. The real evaluation on
    the 150 test records happens later in evaluate.py, against the hand labels.
    """
    non_test_ids = set(reports.loc[~reports["is_test"], "record_id"])
    coded = pd.read_parquet("data/coded_fields.parquet", columns=["record_id", "Event type"])
    coded = coded[coded["record_id"].isin(non_test_ids)]   # never touch test rows

    merged = predictions.merge(coded, on="record_id")
    merged["osha_cause"] = merged["Event type"].map(OSHA_EVENT_TYPE_TO_CAUSE).fillna("other")

    agree = (merged["cause"] == merged["osha_cause"]).mean()
    print(f"\nDev check (non-test rows only, n={len(merged)}): "
          f"cause agrees with OSHA 'Event type' on {agree:.0%} of records")
    print(pd.crosstab(merged["osha_cause"], merged["cause"], rownames=["OSHA"], colnames=["baseline"]))
    return merged


def main():
    pd.set_option("display.width", 200)        # print wide tables in full
    pd.set_option("display.max_columns", None)
    reports = pd.read_parquet("data/reports.parquet")
    predictions = predict_all(reports)
    predictions.to_csv("data/baseline_predictions.csv", index=False)
    print(f"Saved data/baseline_predictions.csv ({len(predictions)} records)")

    print("\nHow often each label was predicted (all records):")
    for field in LABEL_FIELDS:
        print(f"\n{field}:")
        print(predictions[field].value_counts().to_string())

    check_cause_on_non_test(predictions, reports)


if __name__ == "__main__":
    main()
