"""Move the two doses the corpus wrote against the wrong body.

Both were found by invariants written for the drug-order class, and both are decidable from
the corpus's own conventions rather than from outside them.

PT000096's plan states the rule and then breaks it: "IV phenytoin loading dose 20 mg/kg
(~1000 mg)" for a patient of 65 kg, where 20 mg/kg is 1,300 mg. All 32 other phenytoin
loading doses in the corpus sit between 19.2 and 20.5 mg/kg.

EV000194 gives a 33.7 kg child the 80 mg of artemether-lumefantrine the corpus reserves for
35 kg and above. Its own 134 orders follow the weight bands exactly -- 20 mg under 15 kg,
40 mg to 24, 60 mg to 34, 80 mg above -- and a 30.7 kg child two bands down from this one
takes the 60 mg this record owes.

A dose has three homes: the order line, the sentence of the plan that restates it, and the
profile's medication highlight. PT000096's highlights name no dose, so that row carries
`None` where there is no highlight to follow it into.
"""

import json
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

from data import corpus_files

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
PROFILE_FILES = {"train": "patients.json", "eval": "patient_eval.json"}


class AsADoseIsSettled(NamedTuple):
    """One order's dose, with the sentence of the plan and the highlight that restate it."""

    mrn: str
    at: int
    drug_name: str
    was: float
    instead: float
    said: str
    read_as: str
    in_the_highlight: Optional[str]


AS_A_DOSE_IS_SETTLED: Dict[str, AsADoseIsSettled] = {
    "train": AsADoseIsSettled(
        "PT000096", 9, "phenytoin", 1000.0, 1300.0,
        "loading dose 20 mg/kg (≈1000 mg)",
        "loading dose 20 mg/kg (≈1300 mg)", None),
    "eval": AsADoseIsSettled(
        "EV000194", 12, "artemether/lumefantrine", 80.0, 60.0,
        "artemether/lumefantrine 80 mg", "artemether/lumefantrine 60 mg",
        "artemether/lumefantrine 80 mg twice daily"),
}
THE_PLAN = "plan"
MEDICATION_HIGHLIGHTS = "medication_highlights"


def _in_the_chart(cohort: str, row: AsADoseIsSettled) -> Dict[str, int]:
    """Move the dose in the order line and in the sentence of the plan that restates it."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = json.loads(path.read_text(encoding="utf-8"))
    moved: Dict[str, int] = {}
    for event in charts.get(row.mrn) or ():
        if event["metadata"]["event_index"] != row.at:
            continue
        for order in event.get("medications") or ():
            if order.get("drug_name") == row.drug_name and order.get("dosage") == row.was:
                order["dosage"] = row.instead
                moved["the order"] = 1
        body = (event.get("note") or {}).get("note") or {}
        said = body.get(THE_PLAN)
        if isinstance(said, str) and row.said in said:
            body[THE_PLAN] = said.replace(row.said, row.read_as)
            moved["the plan restating it"] = said.count(row.said)
    if moved:
        corpus_files.write(path, charts)
    return moved


def _restated(highlights: List[str], row: AsADoseIsSettled) -> int:
    """Rewrite each medication highlight that quotes the dose being moved, in place."""
    rewritten = 0
    for where, line in enumerate(highlights):
        if line == row.in_the_highlight:
            highlights[where] = line.replace(row.said, row.read_as)
            rewritten += 1
    return rewritten


def _in_the_profile(cohort: str, row: AsADoseIsSettled) -> Dict[str, int]:
    """Move the dose in the profile's medication highlight for that visit."""
    if row.in_the_highlight is None:
        return {}
    path = DATA_DIR / PROFILE_FILES[cohort]
    profiles = json.loads(path.read_text(encoding="utf-8"))
    moved: Dict[str, int] = {}
    for profile in profiles:
        if profile.get("mrn_no") != row.mrn:
            continue
        for planned in profile.get("expected_event_timeline") or ():
            if planned.get("event_index") != row.at:
                continue
            highlights = (planned.get("key_highlights") or {}).get(MEDICATION_HIGHLIGHTS) or []
            if rewritten := _restated(highlights, row):
                moved["the highlight restating it"] = rewritten
    if moved:
        corpus_files.write(path, profiles)
    return moved


def _cohort(cohort: str) -> Dict[str, int]:
    """Move one cohort's dose in all three of the homes that hold it."""
    row = AS_A_DOSE_IS_SETTLED[cohort]
    return {**_in_the_chart(cohort, row), **_in_the_profile(cohort, row)}


def main() -> Dict[str, Dict[str, int]]:
    """Move both doses.

    Returns:
        What moved in each cohort, empty where nothing did.
    """
    return {cohort: moved for cohort in CHART_FILES if (moved := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
