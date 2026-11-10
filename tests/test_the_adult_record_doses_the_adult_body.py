"""Each record whose prose was a child's case worn by an adult now reads as the adult.

Covers `let_the_adult_record_dose_the_adult_body`. The pass had no test of its own, so this one
pins what it rewrote: every hand-read passage, every order it put on an adult dose, and the words
no one of these records should still be wearing.
"""

import json
import pathlib
import re

import pytest

from sampling.let_the_adult_record_dose_the_adult_body import (
    AS_THE_ADULT_BODY_MEASURES,
    AS_THE_ADULT_IS_PRESCRIBED,
    AS_THE_RECORD_SHOULD_READ,
    THE_RECORDS_REWRITTEN,
    however_it_is_written,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
RECORDS_REWRITTEN = 14
AN_ADULT_IS = 18
# What none of these records should still call its patient, now each reads as the adult it holds.
A_CHILDS_WORD = ("the child", "a child", "diabetic child", "paediatric clinic",
                 "pediatric clinic", "with parents", "Parent reports")
# How far a note's stated age may sit from the profile's: a visit years back states the age the
# patient was then, and the corpus's own oldest gap is the nineteen months of EV000479.
A_RECORD_AGES_BY = 3


def _charts():
    both = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return both


def _profiles():
    held = {}
    for name in ("patients.json", "patient_eval.json"):
        for record in json.loads((DATA_DIR / name).read_text(encoding="utf-8")):
            held[record["mrn_no"]] = record
    return held


def test_the_roster_is_the_class_that_was_rewritten():
    assert len(THE_RECORDS_REWRITTEN) == RECORDS_REWRITTEN


@pytest.mark.parametrize("mrn", THE_RECORDS_REWRITTEN)
def test_every_rewritten_record_is_a_record_the_cohort_holds(mrn):
    """A row naming a record that has gone would silently stop rewriting anything."""
    assert mrn in _charts(), mrn


@pytest.mark.parametrize("mrn", THE_RECORDS_REWRITTEN)
def test_every_rewritten_record_holds_an_adult(mrn):
    """The biodata is what licenses the rewrite, so it is asserted rather than assumed."""
    profile = _profiles()[mrn]
    assert profile["age"] >= AN_ADULT_IS, (mrn, profile["age"])


@pytest.mark.parametrize("mrn", sorted(AS_THE_RECORD_SHOULD_READ))
def test_every_passage_reads_the_adult_way_and_not_the_old_way(mrn):
    written = json.dumps([visit.get("note") for visit in _charts()[mrn]], ensure_ascii=False)
    for field, was, instead in AS_THE_RECORD_SHOULD_READ[mrn]:
        assert however_it_is_written(instead).search(written), (mrn, field, instead)
        assert not however_it_is_written(was).search(written), (mrn, field, was)


@pytest.mark.parametrize("mrn", sorted(AS_THE_ADULT_IS_PRESCRIBED))
def test_every_order_sits_at_the_adult_dose_its_prose_states(mrn):
    for drug, dosage, unit, frequency in AS_THE_ADULT_IS_PRESCRIBED[mrn]:
        # The pass names a drug by the part of it the orders share, so "adrenaline" reaches
        # "adrenaline (epinephrine) 1:1000" and "sodium chloride" reaches "sodium chloride 0.9%".
        orders = [one for visit in _charts()[mrn] for one in visit.get("medications") or ()
                  if drug.lower() in (one.get("drug_name") or "").lower()]
        assert orders, (mrn, drug)
        for order in orders:
            assert order["dosage"] == dosage, (mrn, drug, order["dosage"])
            assert order["dosage_unit"] == unit, (mrn, drug, order["dosage_unit"])
            if frequency is not None:
                assert order["frequency"] == frequency, (mrn, drug)


@pytest.mark.parametrize("mrn", THE_RECORDS_REWRITTEN)
def test_no_rewritten_record_still_addresses_a_child(mrn):
    written = json.dumps([visit.get("note") for visit in _charts()[mrn]], ensure_ascii=False)
    assert [word for word in A_CHILDS_WORD if word in written] == [], mrn


@pytest.mark.parametrize("mrn", sorted(AS_THE_ADULT_BODY_MEASURES))
def test_a_paediatric_measure_with_no_adult_meaning_is_gone(mrn):
    """A mid-upper-arm circumference is severe wasting in a toddler and nothing in an adult."""
    for measure, value in AS_THE_ADULT_BODY_MEASURES[mrn].items():
        for visit in _charts()[mrn]:
            assert (visit.get("vitals") or {}).get(measure) == value, (mrn, measure)


@pytest.mark.parametrize("mrn", sorted(AS_THE_RECORD_SHOULD_READ))
def test_no_rewritten_passage_states_an_age_the_record_denies(mrn):
    """A row's own replacement text ages with the record: EV000479's read 88 after a pass made
    the visit's narrative say 86, which is what nineteen months before an eighty-eighth birthday
    makes him, and the row had silently stopped meaning anything.
    """
    profile = _profiles()[mrn]
    written = " ".join(instead for _, _, instead in AS_THE_RECORD_SHOULD_READ[mrn])
    for stated in re.findall(r"(\d{1,3})[\s\u2011-]year[\s\u2011-]old", written):
        assert abs(int(stated) - profile["age"]) <= A_RECORD_AGES_BY, (mrn, stated, profile["age"])


def test_a_record_with_more_than_one_visit_is_read_at_every_visit():
    """PT001095's paediatric bolus sits on its second visit, which `events[0]` never reached."""
    chart = _charts()["PT001095"]
    assert len(chart) > 1
    for visit in chart:
        for order in visit.get("medications") or ():
            if "dextrose" in (order.get("drug_name") or "").lower():
                assert order["dosage"] == 150.0, visit["metadata"]["event_index"]
    written = json.dumps([visit.get("note") for visit in chart], ensure_ascii=False)
    assert "2\u202fmL/kg" not in written
    assert "0.26\u202fg/kg" in written or "0.26 g/kg" in written
