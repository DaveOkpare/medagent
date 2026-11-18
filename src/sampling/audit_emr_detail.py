"""Granular inconsistencies in the EMR that the cohort checks in `viz/` do not cover.

These are defects of depth and consistency rather than of clinical safety: an admission charted as
though it were an instant, an investigation with two names, a stay whose notes name no day. Run this
before and after a refinement pass to see what moved.

Usage:
    python src/sampling/audit_emr_detail.py
"""
import json, re, sys, collections, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

COHORTS = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}
ADMITTED = ("Inpatient Ward", "ICU / Intensive Care", "Surgical Inpatient Ward / Operating Room")
# A day of the stay, however the note writes it. The corpus names one in digits 1,670 times and in
# words fourteen -- "On day one the patient arrived", "the fourth postoperative day" -- and 511 more
# sit immediately after a literal backslash-n where a newline belongs, which glues the `n` to the
# `D` so that a word boundary can never match. All three are the note naming its day.
A_DAY_IN_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                  "eight": 8, "nine": 9, "ten": 10, "first": 1, "second": 2, "third": 3,
                  "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
                  "tenth": 10}
_ORDINAL = "|".join(A_DAY_IN_WORDS)
_OPENS_A_DAY = r"(?:\bday|(?<=\\n)day|(?<=\\N)day)"
DAY_MARKER = re.compile(rf"{_OPENS_A_DAY}\s*\d|\bday\s+(?:{_ORDINAL})\b"
                        rf"|\b(?:{_ORDINAL})\s+(?:post[\s\u2011-]?operative\s+)?day\b", re.I)
# How a discharge summary states the observations the patient arrived with. The two phrases a
# summary uses for the readings themselves -- "Arrival observations: BP 117/76 mmHg", "Initial
# observations at 06:00 were BP 136/85 mmHg" -- are anchors of their own: both sit in a sentence
# after the one that says "Day 1 - Admission to the medical ward.", and a pattern that cannot
# cross a full stop reads neither.
ON_ARRIVAL = re.compile(
    r"(?:day\s*1|on arrival|arrival observations|initial observations|admission|admitted"
    r"|presented|presentation)[^.]{0,160}?\d", re.I)
DAY_MENTION = re.compile(rf"{_OPENS_A_DAY}\s*(\d{{1,2}})\b|\bday\s+({_ORDINAL})\b"
                         rf"|\b({_ORDINAL})\s+(?:post[\s\u2011-]?operative\s+)?day\b", re.I)


def the_days_named_in(body: str) -> set:
    """Every day of the stay a passage names, in digits or in words.

    Args:
        body: The note's prose.

    Returns:
        The day numbers named.
    """
    named = set()
    for found in DAY_MENTION.finditer(body):
        written = next(one for one in found.groups() if one)
        named.add(int(written) if written.isdigit() else A_DAY_IN_WORDS[written.lower()])
    return named
ASSERTS_CHARTING = re.compile(r"(?:hourly|\d-?hourly|four-?hourly|regular)\s+observations|observations?\s+(?:and|were|charted)|fluid balance chart", re.I)
SYNONYMS = {"Full Blood Count": "Complete Blood Count", "Renal Function Panel": "Basic Metabolic Panel",
            "Urinalysis (Dipstick)": "Urinalysis", "Liver Function Tests": "Liver Function Panel"}
findings = collections.Counter(); examples = collections.defaultdict(list)


def _carries_a_measurement(panel: dict) -> bool:
    """Whether a report holds a number, as against a positive or a negative.

    A rapid test is repeated at every antenatal visit and reads the same each time, which is a patient
    with no infection rather than a copied panel; only a measured value reused to the digit is one.
    """
    return any(re.search(r"\d", str(metric.get("observed_value") or ""))
               for metric in panel.get("metrics") or [])

def flag(code, detail):
    findings[code] += 1
    if len(examples[code]) < 3: examples[code].append(detail)

for cohort, (pf, ef) in COHORTS.items():
    patients = {p["mrn_no"]: p for p in read(ROOT/"src/data"/pf)}
    emr = read(ROOT/"src/data"/ef)
    for mrn, events in emr.items():
        patient = patients.get(mrn) or {}
        seen_vitals, seen_labs = collections.Counter(), collections.Counter()
        by_day = collections.Counter()
        for e in events:
            meta, note = e["metadata"], e["note"]["note"]
            where, tag = meta["setting"], f"{cohort}:{mrn}:X{meta['event_index']}"
            filled = {k: str(v or "").strip() for k, v in note.items()}
            body = " ".join(filled.values())

            # --- the admission has no chart behind it
            if where in ADMITTED or e["note"]["note_type"].startswith(("ICU", "Inpatient", "Surgical")):
                if not e.get("observation_chart"):
                    flag("admission carries a single vitals snapshot, no chart", tag)
                if ASSERTS_CHARTING.search(body) and not e.get("observation_chart"):
                    flag("note asserts observations were charted but shows none", tag)
                panels = [p["panel_name"] for p in e.get("lab_results") or []]
                undated = [p["panel_name"] for p in e.get("lab_results") or [] if not p.get("day")]
                if len(panels) != len(set(panels)) and len(undated) != len(set(undated)):
                    flag("same panel repeated with no day to tell the results apart", tag)
                elif panels and not any(p.get("day") for p in e.get("lab_results") or []):
                    flag("admission labs are a single point in time, not a series", tag)
                if not DAY_MARKER.search(filled.get("daily_notes", "") + filled.get("hospital_course_narrative", "")):
                    flag("multi-day stay whose notes name no day", tag)
            if e["note"]["note_type"].startswith("Surgical") and not filled.get("operative_log"):
                flag("operative note with an empty operative log", tag)
            if e["note"]["note_type"].startswith("Hospital Discharge"):
                # A summary opening "Day 1: arrived from home, BP 120/76" states the arrival
                # observations; requiring the word "admission" refuses the thing being asked for.
                if not ON_ARRIVAL.search(body):
                    flag("discharge summary that never says how the patient was on arrival", tag)
                named = the_days_named_in(body)
                if len(named) < 2:
                    flag("discharge summary that never walks through the days of the stay", tag)
                nights = e.get("length_of_stay_days") or 0
                if named and nights and max(named) < nights:
                    flag("discharge summary that stops before the stay does", tag)

            # --- metadata
            if e["note"]["author_role"].get("facility_tier") in (None, "None"):
                flag("note author has no facility tier", tag)
            if bool(meta.get("is_condition_related")) != bool(meta.get("linked_condition")):
                flag("is_condition_related disagrees with linked_condition", tag)
            if where == "ICU / Intensive Care" and meta["severity"] in ("Stable", "Mild"):
                flag("ICU bed for a stable or mild presentation", tag)
            age_then = float(patient.get("age") or 0) - (days_ago(meta["date_offset"]) or 0)/365.25
            if age_then < -0.01:
                flag("encounter dated before the patient was born", f"{tag} age {age_then:.1f}")

            # --- repetition across the patient's own record
            vitals = json.dumps(e.get("vitals") or {}, sort_keys=True)
            seen_vitals[vitals] += 1
            for panel in e.get("lab_results") or []:
                if _carries_a_measurement(panel):
                    seen_labs[json.dumps(panel, sort_keys=True)] += 1
            by_day[meta["date_offset"]] += 1

            # --- residual prose defects
            if re.search(r"\bfor since\b|\bfor about \d+ hours ago\b", body, re.I):
                flag("duration phrase reads ungrammatically", tag)
        for vitals, n in seen_vitals.items():
            if n > 1 and vitals != "{}":
                flag("identical vitals reused across a patient's encounters", f"{cohort}:{mrn} x{n}")
        for panel, n in seen_labs.items():
            if n > 2:
                flag("identical lab panel and values reused 3+ times for one patient", f"{cohort}:{mrn} x{n}")
        for offset, n in by_day.items():
            if n > 2:
                flag("three or more encounters on the same date offset", f"{cohort}:{mrn} {offset} x{n}")

# --- corpus-wide naming consistency
for cohort, (pf, ef) in COHORTS.items():
    emr = read(ROOT/"src/data"/ef)
    drugs = collections.Counter(o["drug_name"] for evs in emr.values() for e in evs for o in e.get("medications") or [])
    folded = collections.defaultdict(set)
    for name in drugs: folded[name.lower()].add(name)
    for lower, spellings in folded.items():
        if len(spellings) > 1:
            flag("one drug written with two different capitalisations", f"{cohort}: {sorted(spellings)}")
    panels = collections.Counter(p["panel_name"] for evs in emr.values() for e in evs for p in e.get("lab_results") or [])
    for canonical, alias in SYNONYMS.items():
        if panels.get(canonical) and panels.get(alias):
            flag("two names in use for one investigation", f"{cohort}: {canonical} x{panels[canonical]} vs {alias} x{panels[alias]}")

print(f"{'count':>7}  finding")
print("-"*104)
for code, n in findings.most_common():
    print(f"{n:7d}  {code}")
    for detail in examples[code]: print(f"           e.g. {detail}")
