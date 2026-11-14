"""Let a ketoacidosis be coded for the diabetes its own record carries.

ICD-10 codes ketoacidosis by the diabetes it complicates: E10.1 in type 1, E11.1 in type 2.
The corpus knows the distinction and writes both -- 36 of its ketoacidoses are E11.1, named
"Diabetic ketoacidosis (type 2 diabetes mellitus with ketoacidosis)" and the like -- so this
is a slip in the records that name the complication without its type, not a convention.

22 of them are coded E10.1 in a record that names type 2 diabetes and never names type 1.
Two of those records code a second ketoacidosis correctly in another visit, and PT000494's
own note writes "(E11.1)" beside the metadata that says E10.1, so the direction is the
record's own.

Three notes quote the code in prose, and those move with it.

A type is read only off a diabetes diagnosis: nine records carry "Multibacillary leprosy with
type 1 reaction and neuritis", which says nothing about anyone's diabetes.

Two neighbouring codes are a convention and are left whole. The corpus has no E10.4 at all:
all 42 of its diabetic neuropathies are E11.4, PT000265's type 1 patient included. And all 15
of its Stevens-Johnson records are L51.1, the 12 named as an overlap with toxic epidermal
necrolysis among them, where ICD-10 would separate the overlap as L51.3.

Usage:
    python src/sampling/let_a_ketoacidosis_be_coded_for_its_own_diabetes.py
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

from data import corpus_files

from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
IN_TYPE_ONE_DIABETES = "E10.1"
IN_TYPE_TWO_DIABETES = "E11.1"
A_KETOACIDOSIS = re.compile(r"(?i)ketoacidosis|\bDKA\b")
TYPE_ONE = re.compile(r"(?i)\btype\s*1\b|\btype\s*i\b|insulin[- ]dependent")
TYPE_TWO = re.compile(r"(?i)\btype\s*2\b|\btype\s*ii\b|non[- ]insulin")
# A type is read only off a diabetes diagnosis. Nine records carry "Multibacillary leprosy with
# type 1 reaction and neuritis", which says nothing about anyone's diabetes.
A_DIABETES = re.compile(r"(?i)diabet|\bDM\b|\bDKA\b")


class AsACodeIsQuoted(NamedTuple):
    """One note that writes the code in its prose as well as in its metadata."""

    mrn: str
    at: int
    field: str


AS_A_CODE_IS_QUOTED: Tuple[AsACodeIsQuoted, ...] = (
    AsACodeIsQuoted("PT000431", 17, "assessment"),
    AsACodeIsQuoted("EV000026", 6, "assessment"),
    AsACodeIsQuoted("EV000039", 9, "assessment"),
)


def names_type_two_only(events: List[Dict[str, Any]]) -> bool:
    """Report whether a record names type 2 diabetes and never names type 1."""
    named = [diagnosis["name"] for event in events
             for diagnosis in event["metadata"]["diagnoses"]
             if A_DIABETES.search(diagnosis["name"])]
    return (any(TYPE_TWO.search(name) for name in named)
            and not any(TYPE_ONE.search(name) for name in named))


def coded_for_type_two(event: Dict[str, Any]) -> int:
    """Recode each of a visit's ketoacidoses for type 2 diabetes, in place.

    Returns:
        How many codes moved, which is nought once the visit has settled.
    """
    moved = 0
    for diagnosis in event["metadata"]["diagnoses"]:
        if (diagnosis.get("icd10_code") == IN_TYPE_ONE_DIABETES
                and A_KETOACIDOSIS.search(diagnosis["name"])):
            diagnosis["icd10_code"] = IN_TYPE_TWO_DIABETES
            moved += 1
    return moved


def quoted_for_type_two(events: List[Dict[str, Any]], row: AsACodeIsQuoted) -> int:
    """Rewrite the one note field that quotes the code, in place.

    Returns:
        How many times the quoted code moved, which is nought once it has settled.
    """
    event = next((one for one in events
                  if one["metadata"]["event_index"] == row.at), None)
    body = ((event or {}).get("note") or {}).get("note") or {}
    said = body.get(row.field)
    if not isinstance(said, str) or IN_TYPE_ONE_DIABETES not in said:
        return 0
    body[row.field] = said.replace(IN_TYPE_ONE_DIABETES, IN_TYPE_TWO_DIABETES)
    return said.count(IN_TYPE_ONE_DIABETES)


def _cohort(cohort: str) -> Dict[str, int]:
    """Recode one cohort's ketoacidoses, and the prose of the notes that quote them."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    counted = {"a code read against the record's own type": 0, "a note quoting it": 0}
    for mrn, events in charts.items():
        if not names_type_two_only(events):
            continue
        for event in events:
            counted["a code read against the record's own type"] += coded_for_type_two(event)
        for row in AS_A_CODE_IS_QUOTED:
            if row.mrn == mrn:
                counted["a note quoting it"] += quoted_for_type_two(events, row)
    written = {because: count for because, count in counted.items() if count}
    if written:
        corpus_files.write(path, charts)
    return written


def main() -> Dict[str, Dict[str, int]]:
    """Recode every ketoacidosis the record's own diabetes settles.

    Returns:
        What moved in each cohort, empty where nothing did.
    """
    return {cohort: written for cohort in CHART_FILES if (written := _cohort(cohort))}


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
