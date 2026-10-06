"""The visit index: one line per encounter, so the right visit is found before it is fetched."""

from datetime import datetime
from types import SimpleNamespace

from sandbox.api import A_PLAN_LINE, _planned_at, encounter_records, visit_summary


def note(**written) -> SimpleNamespace:
    fields = {field: None for field in ("plan", "reason", "post_discharge_plan")}
    return SimpleNamespace(**{**fields, **written})


def event(**changed) -> SimpleNamespace:
    standing = {"id": 41, "occurred_at": datetime(2025, 4, 30), "event_index": 3,
                "date_offset": "-8 months", "setting": "Outpatient Clinic",
                "severity": "Moderate", "acuity": "Acute / New Presentation",
                "linked_condition": "Pulmonary tuberculosis",
                "diagnoses": [SimpleNamespace(name="Pulmonary tuberculosis", icd10_code="A15.0")],
                "note": note(plan="Start the intensive phase."), "vitals": None,
                "lab_results": [object(), object()], "imaging_results": [object()],
                "medications": [object(), object(), object()]}
    return SimpleNamespace(**{**standing, **changed})


# ---- what the plan line is read from ---------------------------------------------------------------


def test_a_soap_note_s_plan_is_the_plan():
    assert _planned_at(note(plan="Start the intensive phase.")) == "Start the intensive phase."


def test_a_ward_note_s_reason_is_its_plan():
    assert _planned_at(note(reason="Admitted for seizure control.")) == "Admitted for seizure control."


def test_a_discharge_summary_s_own_plan_is_read():
    assert _planned_at(note(post_discharge_plan="Amoxicillin for 5 days.")) == "Amoxicillin for 5 days."


def test_a_note_that_decides_nothing_has_no_plan_line():
    assert _planned_at(note()) is None


def test_a_visit_without_a_note_has_no_plan_line():
    assert _planned_at(None) is None


def test_a_long_plan_is_cut_to_a_line():
    written = _planned_at(note(plan="word " * 200))
    assert len(written) <= A_PLAN_LINE + 3 and written.endswith("...")


def test_a_plan_is_cut_between_words():
    assert ".." not in _planned_at(note(plan="word " * 200)).replace("...", "")


def test_a_plan_written_over_several_lines_comes_back_as_one():
    assert _planned_at(note(plan="1. Start therapy.\n2. Review in\n   two weeks.")) == (
        "1. Start therapy. 2. Review in two weeks.")


# ---- what one line of the index carries ------------------------------------------------------------


def test_the_index_names_the_visit_by_an_id_that_survives_a_migration():
    """Not its place in a timeline: an encounter_id and a datetime are what a database keeps."""
    row = visit_summary(event())
    assert row["encounter_id"] == 41 and row["occurred_at"] == datetime(2025, 4, 30)


def test_the_index_carries_the_diagnoses_a_reader_would_choose_on():
    assert visit_summary(event())["diagnoses"] == [
        {"name": "Pulmonary tuberculosis", "icd10_code": "A15.0"}]


def test_the_index_says_how_much_hangs_off_the_visit():
    assert visit_summary(event())["holds"] == {"lab_results": 2, "imaging_results": 1,
                                               "medications": 3, "vitals": False}


def test_the_plan_can_be_left_off_to_make_the_index_cheaper():
    assert "plan" not in visit_summary(event(), with_plan=False)


def test_the_plan_is_carried_by_default():
    assert visit_summary(event())["plan"] == "Start the intensive phase."


def test_the_index_carries_no_note_body():
    """The point is to cost less than the record, so nothing long travels in it."""
    assert "note" not in visit_summary(event()) and "lab_results" not in visit_summary(event())


def test_a_visit_with_nothing_hanging_off_it_still_appears():
    summary = visit_summary(event(lab_results=[], imaging_results=[], medications=[]))
    assert summary["holds"] == {"lab_results": 0, "imaging_results": 0, "medications": 0,
                                "vitals": False}


def test_a_visit_with_no_diagnosis_recorded_still_appears():
    assert visit_summary(event(diagnoses=[]))["diagnoses"] == []


# ---- what hangs off an encounter, fetched on its own -------------------------------------------------


def bare() -> SimpleNamespace:
    """An encounter with nothing hanging off it, so the serialisers have nothing to walk."""
    return event(lab_results=[], imaging_results=[], medications=[])


def test_the_records_are_named_by_the_same_encounter_id():
    assert encounter_records(bare())["encounter_id"] == 41


def test_the_records_carry_no_note():
    """The note is the other fetch; most questions about a visit are answered by it alone."""
    assert "note" not in encounter_records(bare())


def test_an_encounter_without_observations_still_answers():
    assert encounter_records(bare())["vitals"] is None


def test_the_records_carry_what_was_prescribed_and_imaged():
    held = encounter_records(event(imaging_results=[], medications=[], lab_results=[]))
    assert held["imaging_results"] == [] and held["medications"] == []
