"""A household header answers to the notes written under it.

The sociocultural header is a claim about the patient's life today, and the notes are written
against that same life. Where the two disagree the header is the weaker of them: a note names a
person in the room, a child missing school, a spouse at the bedside, while the header is a field
somebody filled once.

Thirty-one records say the patient's children are grown. One of them -- a trachoma record whose
notes have several of his children sharing his conjunctival changes and missing school because of
them -- denied its own notes across three visits. The other thirty are consistent, which is what
makes the class worth a guard rather than a sweep: the phrase itself is ordinary, and only the
notes decide whether it is true of this patient.

A grandchild is not a counter-example. A grown child's child is exactly who a grandparent lives
with, so only a child of the patient's own counts, and only where the note places that child in a
school-aged life rather than merely mentioning one exists.
"""

import json
import pathlib
import re

import pytest

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}
THE_HEADER_SAYS_THE_CHILDREN_ARE_GROWN = re.compile(
    r"children (?:are )?grown|grown(?:-up)? children", re.I)
# A child of the patient's own. A grandchild is whose a grown child's is, so it is excluded.
A_CHILD_OF_THE_PATIENT = re.compile(
    r"\b(?:his|her|their) (?:young |small |youngest |school[- ]aged )?"
    r"(?:child|children|son|daughter|sons|daughters|kids)\b", re.I)
# What places that child in a school-aged life rather than merely saying one exists.
STILL_AT_SCHOOL = re.compile(r"missed school|at school|school[- ]aged|in school|schooling", re.I)
BETWEEN_SENTENCES = re.compile(r"(?<=[.;])\s+")


@pytest.fixture(scope="module")
def cohorts():
    """Every cohort's charts and records, keyed by cohort."""
    loaded = {}
    for cohort, (chart_name, record_name) in COHORTS.items():
        charts = json.loads((DATA_DIR / chart_name).read_text(encoding="utf-8"))
        records = json.loads((DATA_DIR / record_name).read_text(encoding="utf-8"))
        loaded[cohort] = (charts, {one["mrn_no"]: one for one in records})
    return loaded


def the_passages_of(visit):
    """Every written field of a visit's note, with the key it sits under."""
    for field, written in ((visit.get("note") or {}).get("note") or {}).items():
        if isinstance(written, str):
            yield field, written


def a_school_aged_child_of(charts, mrn):
    """Every sentence of a chart placing a child of the patient's own still at school."""
    for visit in charts.get(mrn) or []:
        for field, written in the_passages_of(visit):
            for sentence in BETWEEN_SENTENCES.split(written):
                if A_CHILD_OF_THE_PATIENT.search(sentence) and STILL_AT_SCHOOL.search(sentence):
                    at = (visit.get("metadata") or {}).get("event_index")
                    yield f"{mrn} visit {at} .{field}: {sentence.strip()}"


def a_grown_children_header_its_notes_deny(cohorts):
    """Every header calling the children grown whose own notes still have one at school."""
    for cohort, (charts, records) in cohorts.items():
        for mrn, record in records.items():
            household = json.dumps(record.get("sociocultural") or {}, ensure_ascii=False)
            if not THE_HEADER_SAYS_THE_CHILDREN_ARE_GROWN.search(household):
                continue
            for denial in a_school_aged_child_of(charts, mrn):
                yield f"[{cohort}] {denial}"


def test_a_grown_children_header_is_not_denied_by_its_own_notes(cohorts):
    """No header calls the children grown while a note still has one at school."""
    denied = sorted(a_grown_children_header_its_notes_deny(cohorts))
    assert not denied, "\n".join(denied)


def test_the_class_is_still_worth_guarding(cohorts):
    """The phrase is still in use, so the guard above is measuring something."""
    carried = [mrn for cohort, (_, records) in cohorts.items() for mrn, record in records.items()
               if THE_HEADER_SAYS_THE_CHILDREN_ARE_GROWN.search(
                   json.dumps(record.get("sociocultural") or {}, ensure_ascii=False))]
    assert carried, "no record says the children are grown, so this guard has nothing to check"
