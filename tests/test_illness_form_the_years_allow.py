"""Naming the form of an illness a patient's years allow."""

from pathlib import Path
from typing import Any, Dict

from data.corpus_files import read
from sampling.let_the_illness_take_the_form_the_years_allow import (
    THE_FORM_THE_YEARS_ALLOW,
    TheFormItTakes,
    named_for_its_form,
    renamed_for,
)


def visit(event: int, *conditions: str, note: Dict[str, str] = None) -> Dict[str, Any]:
    return {"metadata": {"event_index": event,
                         "diagnoses": [{"name": name, "icd10_code": "X00"} for name in conditions]},
            "note": {"note": dict(note or {})}}


def test_the_diagnosis_takes_the_form_the_years_allow() -> None:
    form = THE_FORM_THE_YEARS_ALLOW[("PT000429", 10)]
    given = visit(10, form.was)
    assert named_for_its_form("PT000429", given, None)[f"{form.was} -> {form.instead}"] == 1
    assert given["metadata"]["diagnoses"][0]["name"] == form.instead


def test_a_code_is_changed_only_where_the_form_takes_a_new_one() -> None:
    given = visit(6, THE_FORM_THE_YEARS_ALLOW[("EV000160", 6)].was)
    named_for_its_form("EV000160", given, None)
    assert given["metadata"]["diagnoses"][0]["icd10_code"] == "B50.8"
    kept = visit(10, THE_FORM_THE_YEARS_ALLOW[("PT000429", 10)].was)
    named_for_its_form("PT000429", kept, None)
    assert kept["metadata"]["diagnoses"][0]["icd10_code"] == "X00"


def test_the_note_follows_the_diagnosis() -> None:
    form = THE_FORM_THE_YEARS_ALLOW[("PT000088", 11)]
    given = visit(11, form.was, note={"assessment": form.in_the_note[0][0]})
    changed = named_for_its_form("PT000088", given, None)
    assert changed["the note followed the diagnosis"] == 1
    assert given["note"]["note"]["assessment"] == form.in_the_note[0][1]


def test_the_plan_entry_follows_the_diagnosis() -> None:
    form = THE_FORM_THE_YEARS_ALLOW[("PT000429", 10)]
    given = visit(10, form.was)
    timeline = [{"event_index": 10, "encounter_summary": f"Admitted with {form.was}."}]
    named_for_its_form("PT000429", given, timeline)
    assert form.instead in timeline[0]["encounter_summary"]


def test_a_visit_in_no_table_is_left_alone() -> None:
    given = visit(10, "Primary spontaneous pneumothorax")
    assert named_for_its_form("PT000999", given, None) == {}
    assert given["metadata"]["diagnoses"][0]["name"] == "Primary spontaneous pneumothorax"


def test_naming_it_twice_changes_nothing_the_second_time() -> None:
    form = THE_FORM_THE_YEARS_ALLOW[("PT000429", 10)]
    given = visit(10, form.was, note={"assessment": form.in_the_note[0][0]})
    assert named_for_its_form("PT000429", given, None)
    assert named_for_its_form("PT000429", given, None) == {}


def test_every_form_names_something_different() -> None:
    for (mrn, event), form in THE_FORM_THE_YEARS_ALLOW.items():
        assert form.was != form.instead, (mrn, event)
        for was, instead in form.in_the_note:
            assert was and was != instead, (mrn, event)


def test_every_sentence_in_the_table_was_or_is_in_the_corpus() -> None:
    """The narrow no-break space is easy to lose, and a pattern that lost it matches nothing."""
    records = {}
    for cohort in ("emr.json", "emr_eval.json"):
        records.update(read(Path(f"src/data/{cohort}")))
    for (mrn, event), form in THE_FORM_THE_YEARS_ALLOW.items():
        written = " ".join(
            str(value) for encounter in records.get(mrn) or []
            if int((encounter.get("metadata") or {}).get("event_index") or 0) == event
            for value in ((encounter.get("note") or {}).get("note") or {}).values()
            if isinstance(value, str))
        assert written, f"{mrn} has no visit {event}"
        for was, instead in form.in_the_note:
            assert was in written or instead in written, f"{mrn} event {event}: {was[:50]!r}"


def test_an_empty_record_is_no_trouble() -> None:
    patient = {"mrn_no": "PT000429"}
    assert renamed_for(patient, None) == {}
    assert renamed_for(patient, []) == {}
    assert renamed_for(patient, [{"metadata": {}}]) == {}
