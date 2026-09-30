"""Recording the cancer operation a plan arranged and the record never carried out."""

import pytest

from sampling.record_the_cancer_operation import (
    first_visit_that_could_report_it,
    operation_named_in,
    record_for_patient,
    when_it_was_arranged,
)


def visit(index: int, offset: str, **fields) -> dict:
    """One encounter dated by offset whose note says that."""
    return {"metadata": {"event_index": index, "date_offset": offset}, "note": {"note": dict(fields)}}


ARRANGED = "Squamous cell carcinoma of the neck. Plan: wide local excision with 6 mm margins."


# ---- what the plan calls the operation ------------------------------------------------------------


@pytest.mark.parametrize(("written", "operation"), [
    ("refer for radical hysterectomy or chemoradiation", "radical hysterectomy"),
    ("refer to the urology oncology team for evaluation of radical cystectomy", "radical cystectomy"),
    ("Surgical management: wide local excision with 6 mm clinical margins", "wide local excision"),
    ("Refer to colorectal surgery for definitive resection", "definitive resection"),
    ("Arrange mastectomy and axillary sampling", "mastectomy"),
])
def test_the_operation_is_called_what_the_plan_calls_it(written, operation):
    assert operation_named_in(written) == operation


def test_a_plan_that_names_no_operation_is_called_what_it_is():
    assert operation_named_in("refer urgently for definitive therapy") == "definitive operation"


# ---- which records have the gap -------------------------------------------------------------------


def test_an_operation_arranged_and_never_carried_out_is_found():
    events = [visit(1, "-6 months", assessment=ARRANGED), visit(2, "-3 months", subjective="Attends for diabetes.")]
    assert when_it_was_arranged(events) == 0


def test_a_theatre_note_for_the_tumour_closes_the_gap():
    events = [visit(1, "-6 months", assessment=ARRANGED),
              visit(2, "-5 months", assessment="Neck carcinoma", operative_log="Wide local excision performed.")]
    assert when_it_was_arranged(events) is None


def test_a_later_visit_referring_back_to_the_operation_closes_the_gap():
    events = [visit(1, "-6 months", assessment=ARRANGED),
              visit(2, "-2 months", assessment="Prior carcinoma of the neck remains excised and healed.")]
    assert when_it_was_arranged(events) is None


def test_a_record_that_arranges_nothing_has_no_gap():
    assert when_it_was_arranged([visit(1, "-6 months", assessment="Carcinoma under surveillance.")]) is None


# ---- when the record can report it ----------------------------------------------------------------


def test_the_visit_that_reports_it_is_far_enough_after_to_have_the_histology():
    """An operation and its histology take a fortnight, so the same day's visit cannot report them."""
    events = [visit(1, "-2 months", assessment=ARRANGED), visit(2, "-2 months", subjective="Same day."),
              visit(3, "-1 month", subjective="A month later.")]
    assert first_visit_that_could_report_it(events, 0) == 2


def test_a_record_that_stops_too_soon_after_says_nothing():
    """The operation is simply still pending, which is what an unfinished record should say."""
    events = [visit(1, "-2 weeks", assessment=ARRANGED), visit(2, "-14 days", subjective="Same day.")]
    assert first_visit_that_could_report_it(events, 0) is None
    assert not record_for_patient(events)


# ---- writing it into the record -------------------------------------------------------------------


def test_the_operation_is_recorded_at_the_end_of_the_interval_history():
    """It goes after what is written, because these fields open with a label or a diary line."""
    events = [visit(1, "-6 months", assessment=ARRANGED),
              visit(2, "-3 months", subjective="Subjective: attends for diabetes review.")]
    assert record_for_patient(events)
    written = events[1]["note"]["note"]["subjective"]
    assert written.startswith("Subjective: attends for diabetes review.")
    assert written.endswith("The wide local excision arranged at that visit has since been carried out, "
                            "and histology confirmed the tumour was removed with clear margins.")


def test_recording_it_twice_changes_nothing_more():
    events = [visit(1, "-6 months", assessment=ARRANGED), visit(2, "-3 months", subjective="Attends for review.")]
    record_for_patient(events)
    assert not record_for_patient(events)


def test_a_visit_with_nothing_written_is_not_given_a_field_of_its_own():
    events = [visit(1, "-6 months", assessment=ARRANGED), visit(2, "-3 months", subjective="   ")]
    assert not record_for_patient(events)
