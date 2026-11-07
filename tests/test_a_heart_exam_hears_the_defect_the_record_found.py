"""A heart exam hears the defect the record found.

Covers `let_a_heart_exam_hear_the_defect_the_record_found`: the two records holding an unrepaired
ventricular septal defect, and the twenty-three the broad detector returned that a reading of the
lesion refutes.
"""

import functools
import json
import re
from pathlib import Path

import pytest

from sampling.let_a_heart_exam_hear_the_defect_the_record_found import (
    A_HEART_EXAM_SETTLED,
    AHeartExamSettled,
    settled,
    the_cohort_of,
    the_visit_at,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": "emr.json", "eval": "emr_eval.json"}

NO_MURMUR = re.compile(r"no murmur|without murmur", re.I)
A_SEPTAL_DEFECT = re.compile(r"ventricular septal defect|\bVSD\b", re.I)
CLOSED = re.compile(r"surgically closed|device closure|closure of the", re.I)


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _the_visit(row):
    return the_visit_at(_cohort(the_cohort_of(row.mrn))[row.mrn], row.at)


def _the_passage(row):
    return ((_the_visit(row).get("note") or {}).get("note") or {}).get(row.field) or ""


def _the_passages(event):
    note = (event.get("note") or {}).get("note") or {}
    for key, value in note.items():
        if isinstance(value, str):
            yield key, value
        elif isinstance(value, list):
            for index, item in enumerate(value):
                if isinstance(item, str):
                    yield f"{key}[{index}]", item


def _positions(mrn, pattern):
    """The list positions of one record's visits whose note matches, in order."""
    return [position for position, event in enumerate(_cohort(the_cohort_of(mrn))[mrn])
            if any(pattern.search(passage) for _, passage in _the_passages(event))]


def test_the_roster_is_the_class_that_was_measured():
    assert len(A_HEART_EXAM_SETTLED) == 5
    assert {row.mrn for row in A_HEART_EXAM_SETTLED} == {"PT000369", "PT000064"}


@pytest.mark.parametrize("row", A_HEART_EXAM_SETTLED, ids=lambda row: f"{row.mrn}-{row.field}")
def test_every_row_reads_the_way_the_record_found_it(row):
    passage = _the_passage(row)
    assert row.was not in passage
    assert row.instead in passage


def test_the_closure_is_recorded_once():
    """An operation this corpus carries as reported history is stated once, not re-performed."""
    closures = [(position, field) for position, event
                in enumerate(_cohort("train")["PT000369"])
                for field, passage in _the_passages(event) if CLOSED.search(passage)]
    assert len(closures) == 1


def test_the_closure_comes_before_every_note_that_hears_no_murmur():
    closed_at = _positions("PT000369", CLOSED)
    silent = _positions("PT000369", NO_MURMUR)
    diagnosed_at = _positions("PT000369", A_SEPTAL_DEFECT)[0]
    assert len(closed_at) == 1
    # The one note before the diagnosis is free to hear nothing.
    assert [one for one in silent if one > diagnosed_at and one < closed_at[0]] == []


def test_the_defect_stays_on_the_problem_list():
    """A repaired defect is still congenital heart disease, so the listing does not move."""
    records = json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))
    record = next(one for one in records if one["mrn_no"] == "PT000369")
    assert "Congenital heart disease" in record["medical_conditions"]


def test_the_well_child_check_no_longer_calls_the_heart_unremarkable():
    objective = _the_passage(AHeartExamSettled("PT000064", 4, "objective", "", ""))
    assert "Cardiovascular, respiratory, abdominal and neurological examinations" not in objective
    assert "pansystolic murmur" in objective


def test_the_well_child_check_agrees_with_the_visit_beside_it():
    """Its sibling visit grades the weight below the 3rd centile and the visit is the same day."""
    events = _cohort("train")["PT000064"]
    cardiology = the_visit_at(events, 3)
    routine = the_visit_at(events, 4)
    assert ((cardiology.get("metadata") or {}).get("date_offset")
            in ("-91 days", "-3 months"))
    assert ((routine.get("metadata") or {}).get("date_offset") in ("-91 days", "-3 months"))
    assert (cardiology.get("vitals") or {}).get("weight_kg") == (
        (routine.get("vitals") or {}).get("weight_kg"))
    whole = " ".join(passage for _, passage in _the_passages(routine))
    assert "without abnormal findings" not in whole
    assert "3rd centile" in whole


@pytest.mark.parametrize("mrn,words", [
    ("PT000098", "no mitral stenosis"),
    ("PT000278", "no mitral stenosis"),
    ("PT000301", "no mitral stenosis"),
])
def test_a_negated_lesion_is_not_a_lesion(mrn, words):
    """Nine of the detector's records matched the words inside a denial."""
    assert any(words in passage for event in _cohort("train")[mrn]
               for _, passage in _the_passages(event))
    assert _positions(mrn, A_SEPTAL_DEFECT) == []


@pytest.mark.parametrize("mrn,least", [("PT000124", 8), ("PT000136", 5)])
def test_functional_regurgitation_is_recorded_where_it_is_heard(mrn, least):
    """These records hold murmur sentences of their own, so a quiet visit is variation."""
    heard = _positions(mrn, re.compile(r"murmur", re.I))
    audible = _positions(mrn, re.compile(r"(?<!no )(?:systolic|holosystolic) murmur", re.I))
    assert len(heard) >= least
    assert len(audible) >= 3


def test_a_row_already_written_is_not_written_twice():
    row = A_HEART_EXAM_SETTLED[0]
    event = json.loads(json.dumps(_the_visit(row)))
    assert settled(event, row) is False


def test_a_row_whose_words_are_gone_is_refused():
    row = AHeartExamSettled("PT000369", 7, "objective",
                            "Cardiovascular: a fourth heart sound.", "Cardiovascular: normal.")
    event = json.loads(json.dumps(_the_visit(row)))
    with pytest.raises(ValueError, match="not once"):
        settled(event, row)
