"""Keeping a child's vocabulary out of an adult's record.

A visit records one body. Where a centile, a feed or a head circumference turns up in the record of
a grown man or woman, what is written is somebody else's visit -- and the corpus has had four such,
each with the note corrected to the adult and the planned summary above it left as the child's.

Words that read as a child's but are not are left out of this: an adult's mid-upper arm
circumference is a standard nutritional measure, a ventilator and a sedative infusion are weaned,
an adult patient is often accompanied by their own adult child, and a woman who has just given
birth is breastfeeding an infant, and her own feeds are what a mastitis note means by "during
feeds". A mother on an anticonvulsant is told to watch her own infant for poor weight gain, so
that phrase is not a marker either.
"""

import json
import pathlib
import re

import pytest

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = (("patients.json", "emr.json"), ("patient_eval.json", "emr_eval.json"))
GROWN_UP_YEARS = 18
A_CHILDS_MEASURE = re.compile(
    r"\b(\d+(?:st|nd|rd|th)\s+centile|percentile for (?:age|weight)|"
    r"growth chart|immunisation schedule for (?:age|infants)|road[- ]to[- ]health|"
    r"head circumference|screening of a child)\b", re.I)


@pytest.fixture(scope="module")
def grown_ups():
    """Every adult's record: their biodata, their visits, and what is written in both."""
    held = []
    for patient_file, emr_file in COHORTS:
        emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
        for patient in json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8")):
            if (patient.get("age") or 0) < GROWN_UP_YEARS:
                continue
            held.append((patient, emr.get(patient["mrn_no"]) or []))
    return held


def test_no_adults_timeline_measures_them_as_a_child(grown_ups):
    for patient, _encounters in grown_ups:
        for entry in patient.get("expected_event_timeline") or ():
            found = A_CHILDS_MEASURE.search(json.dumps(entry, ensure_ascii=False))
            assert found is None, (f"{patient['mrn_no']} ({patient['age']}) "
                                   f"visit {entry.get('event_index')}: {found.group(0)}")


def test_no_adults_note_measures_them_as_a_child(grown_ups):
    for patient, encounters in grown_ups:
        for encounter in encounters:
            for field, written in ((encounter.get("note") or {}).get("note") or {}).items():
                if not isinstance(written, str):
                    continue
                found = A_CHILDS_MEASURE.search(written)
                assert found is None, (f"{patient['mrn_no']} ({patient['age']}) "
                                       f"visit {encounter['metadata']['event_index']} {field}: "
                                       f"{found.group(0)}")


def test_no_man_is_breastfeeding(grown_ups):
    nursing = re.compile(r"\bbreastfe\w*\b", re.I)
    for patient, encounters in grown_ups:
        if patient.get("sex") != "M":
            continue
        for encounter in encounters:
            for field, written in ((encounter.get("note") or {}).get("note") or {}).items():
                if not isinstance(written, str):
                    continue
                for found in nursing.finditer(written):
                    said = written[max(0, found.start() - 60):found.end() + 60]
                    assert "partner" in said or "wife" in said or "mother of" in said, (
                        f"{patient['mrn_no']} visit {encounter['metadata']['event_index']} "
                        f"{field}: {said.strip()}")
