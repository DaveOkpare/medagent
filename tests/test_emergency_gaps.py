"""The visits a record needs and does not hold, where a suspicion of cancer is never answered."""

import semantic_checks as checks

from sampling.emergency_gaps import (
    A_CLINIC_REVIEW,
    DAYS_AFTER_THE_SUSPICION,
    STILL_BEING_WORKED_UP_WITHIN,
    _for_unresolved_suspicions,
    _suspicions_left_open,
)

PATIENT = {"mrn_no": "PT1", "age": 44, "sex": "F", "weight_kg": 62.0, "height_cm": 160.0,
           "medical_conditions": ["Hypertension"], "expected_event_timeline": []}


def visit(index: int, offset: str, condition: str, diagnosis: str, note: str = "Reviewed.") -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": offset,
                         "linked_condition": condition, "is_condition_related": True,
                         "setting": "Outpatient Clinic", "acuity": "Routine", "severity": "Moderate",
                         "diagnoses": [{"name": diagnosis}]},
            "vitals": {"weight_kg": 62.0}, "note": {"note": {"assessment": note}},
            "lab_results": [], "medications": []}


def record(*events: dict) -> checks.PatientRecord:
    return checks.build_record(PATIENT, list(events), {})


SUSPICION = "Neck lymphadenopathy suspicious for malignancy or tuberculosis"


def test_a_suspicion_nothing_ever_answers_is_found():
    left = _suspicions_left_open(record(
        visit(8, "-240 days", "New lump or mass, triage", SUSPICION),
        visit(9, "-120 days", "Hypertension", "Essential hypertension")))
    assert [open_one.index for open_one in left] == [8]


def test_a_suspicion_a_later_biopsy_answers_is_left_alone():
    left = _suspicions_left_open(record(
        visit(8, "-240 days", "New lump or mass, triage", SUSPICION),
        visit(9, "-200 days", "New lump or mass, triage", "Tuberculous lymphadenitis",
              note="Excision biopsy shows caseating granulomas.")))
    assert left == []


def test_a_suspicion_a_later_visit_withdraws_is_left_alone():
    left = _suspicions_left_open(record(
        visit(8, "-240 days", "New lump or mass, triage", SUSPICION),
        visit(9, "-200 days", "New lump or mass, triage", "Reactive lymphadenopathy",
              note="No evidence of malignancy.")))
    assert left == []


def test_an_answer_that_came_before_the_suspicion_does_not_answer_it():
    """The record counts days backwards, and a result from a year earlier answers nothing."""
    left = _suspicions_left_open(record(
        visit(3, "-600 days", "New lump or mass, triage", "Reactive lymphadenopathy",
              note="Biopsy benign."),
        visit(8, "-240 days", "New lump or mass, triage", SUSPICION)))
    assert [open_one.index for open_one in left] == [8]


def test_a_suspicion_raised_this_week_is_still_being_worked_up():
    left = _suspicions_left_open(record(
        visit(8, f"-{STILL_BEING_WORKED_UP_WITHIN - 10} days", "New lump or mass, triage", SUSPICION)))
    assert left == []


def test_the_same_suspicion_raised_twice_needs_one_answer():
    left = _suspicions_left_open(record(
        visit(8, "-240 days", "New lump or mass, triage", SUSPICION),
        visit(9, "-210 days", "New lump or mass, triage", SUSPICION)))
    assert [open_one.index for open_one in left] == [9]


def test_a_record_raising_no_suspicion_needs_nothing():
    assert _suspicions_left_open(record(
        visit(1, "-240 days", "Hypertension", "Essential hypertension"))) == []


def test_a_breast_lump_suspicious_for_carcinoma_counts():
    left = _suspicions_left_open(record(
        visit(7, "-240 days", "Breast cancer / breast lump evaluation",
              "Breast mass suspicious for carcinoma")))
    assert [open_one.index for open_one in left] == [7]


# ---- the visit that answers it --------------------------------------------------------------------


def test_the_answering_visit_follows_the_suspicion_by_about_a_biopsy():
    episodes = list(_for_unresolved_suspicions("PT1", PATIENT, record(
        visit(8, "-240 days", "New lump or mass, triage", SUSPICION)), []))
    assert episodes[0].date_offset == f"-{240 - DAYS_AFTER_THE_SUSPICION} days"


def test_the_answering_visit_is_numbered_after_the_ones_already_planned():
    patient = PATIENT | {"expected_event_timeline": [{"event_index": 17}]}
    episodes = list(_for_unresolved_suspicions("PT1", patient, record(
        visit(8, "-240 days", "New lump or mass, triage", SUSPICION)), []))
    assert episodes[0].event_index == 18


def test_the_answering_visit_says_what_it_has_to_report():
    episodes = list(_for_unresolved_suspicions("PT1", PATIENT, record(
        visit(8, "-240 days", "New lump or mass, triage", SUSPICION)), []))
    assert "nothing on file ever answers it" in episodes[0].account
    assert "reports the result" in episodes[0].account


def test_the_answering_visit_quotes_the_suspicion_as_the_visit_worded_it():
    """The plan is told what was suspected, not just which condition the visit was filed under."""
    episodes = list(_for_unresolved_suspicions("PT1", PATIENT, record(
        visit(8, "-240 days", "New lump or mass, triage", SUSPICION)), []))
    assert SUSPICION in episodes[0].account


def test_the_answering_visit_is_a_review_rather_than_an_emergency():
    episodes = list(_for_unresolved_suspicions("PT1", PATIENT, record(
        visit(8, "-240 days", "New lump or mass, triage", SUSPICION)), []))
    assert episodes[0].severity == "Moderate"
    assert episodes[0].segment_nodes == ()


def test_a_record_with_nothing_open_asks_for_no_visit():
    assert list(_for_unresolved_suspicions("PT1", PATIENT, record(
        visit(1, "-240 days", "Hypertension", "Essential hypertension")), [])) == []


def test_a_visit_answering_a_suspicion_is_a_clinic_review_not_an_emergency():
    """The plan cannot tell from the condition alone, so the episode says which it is."""
    episodes = list(_for_unresolved_suspicions("PT1", PATIENT, record(
        visit(8, "-240 days", "New lump or mass, triage", SUSPICION)), []))
    assert episodes[0].setting == A_CLINIC_REVIEW
    assert "what_kind_of_visit_this_is" in episodes[0].as_brief()
    assert episodes[0].as_brief()["what_kind_of_visit_this_is"] == A_CLINIC_REVIEW


def test_an_episode_is_an_emergency_unless_it_says_otherwise():
    from sampling.emergency_gaps import AN_EMERGENCY, Episode

    episode = Episode(mrn="PT1", segment_nodes=("n1",), condition="Sepsis", severity="Severe",
                      account="an ambulance was called", event_index=3, date_offset="-10 days")
    assert episode.setting == AN_EMERGENCY


def test_a_report_the_visit_ordered_answers_it_even_if_the_note_does_not_say_so():
    """The answer may appear only as the name of the report that found it."""
    answering = visit(9, "-200 days", "New lump or mass, triage", "Tuberculous cervical lymphadenitis")
    answering["lab_results"] = [{"panel_name": "Fine Needle Aspiration Cytology", "day": 1,
                                 "metrics": []}]
    assert _suspicions_left_open(record(
        visit(8, "-240 days", "New lump or mass, triage", SUSPICION), answering)) == []


def test_a_named_lymphadenitis_answers_a_suspicious_node():
    assert _suspicions_left_open(record(
        visit(8, "-240 days", "New lump or mass, triage", SUSPICION),
        visit(9, "-200 days", "New lump or mass, triage", "Tuberculous cervical lymphadenitis"))) == []


def test_a_later_visit_raising_the_same_suspicion_answers_nothing():
    """Repeating the question is not answering it, whatever else that visit investigated."""
    repeated = visit(9, "-200 days", "New lump or mass, triage", SUSPICION,
                     note="Fine needle aspiration arranged.")
    left = _suspicions_left_open(record(
        visit(8, "-240 days", "New lump or mass, triage", SUSPICION), repeated))
    assert [open_one.index for open_one in left] == [9]
