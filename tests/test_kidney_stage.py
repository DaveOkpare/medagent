"""Stopping a kidney getting better after the record has staged its disease."""

from data.derived_results import filtration_rate
from sampling.hold_the_kidney_to_its_stage import (
    THE_BEST_RATE_EACH_STAGE_ALLOWS,
    coded_stage,
    held,
    the_worst_stage_reached_by,
    the_creatinine_for,
)

PATIENT = {"mrn_no": "PT1", "age": 64, "sex": "F"}


def visit(index: int, offset: str, creatinines: list, diagnosis: str = "Hypertension",
          rate: str = None) -> dict:
    metrics = [{"name": "Creatinine", "observed_value": written} for written in creatinines]
    if rate is not None:
        metrics.append({"name": "Estimated Glomerular Filtration Rate", "observed_value": rate})
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": offset,
                         "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {"assessment": "Reviewed."}},
            "lab_results": [{"panel_name": "Electrolytes and Renal Function", "day": 1,
                             "metrics": metrics}]}


def creatinines(event: dict) -> list:
    return [float(m["observed_value"].split()[0])
            for m in event["lab_results"][0]["metrics"] if m["name"] == "Creatinine"]


def rate_of(event: dict) -> float:
    return float(event["lab_results"][0]["metrics"][-1]["observed_value"].split()[0])


STAGE_FOUR = "Chronic kidney disease stage 4"
STAGE_THREE = "CKD stage 3 secondary to hypertension"


# ---- which stage the record commits to -----------------------------------------------------------


def test_a_coded_stage_is_read_however_the_record_words_it():
    assert coded_stage(visit(1, "-1 year", [], STAGE_FOUR)) == 4
    assert coded_stage(visit(1, "-1 year", [], STAGE_THREE)) == 3
    assert coded_stage(visit(1, "-1 year", [], "Stage 5 chronic kidney disease")) == 5


def test_stages_one_and_two_say_nothing_about_the_rate():
    """Those are defined by damage with a rate that is still normal, so there is nothing to hold."""
    assert coded_stage(visit(1, "-1 year", [], "Chronic kidney disease stage 2")) is None


def test_a_record_coding_no_stage_commits_to_nothing():
    assert coded_stage(visit(1, "-1 year", [], "Hypertension")) is None
    events = [visit(1, "-1 year", ["90 umol/L"])]
    assert the_worst_stage_reached_by(events)[id(events[0])] is None


def test_each_visit_is_held_to_the_worst_stage_reached_by_then():
    """A kidney cannot get better than a stage it has reached. It can get worse, and this one does,
    so the earlier visit is judged by stage 3 and not by the stage 4 found two years later."""
    earlier = visit(1, "-3 years", [], STAGE_THREE)
    later = visit(2, "-1 year", [], STAGE_FOUR)
    reached = the_worst_stage_reached_by([earlier, later])
    assert reached[id(earlier)] == 3
    assert reached[id(later)] == 4


def test_a_visit_before_anything_was_staged_is_judged_by_nothing():
    """A dip there is an acute injury, which the record is entitled to show recovering."""
    before = visit(1, "-5 years", ["300 umol/L"])
    staged = visit(2, "-1 year", [], STAGE_FOUR)
    reached = the_worst_stage_reached_by([before, staged])
    assert reached[id(before)] is None
    assert reached[id(staged)] == 4


def test_a_stage_already_reached_is_not_undone_by_a_later_milder_coding():
    """Scarring does not unscar, so a later visit coding stage 3 does not lift a stage 4 record."""
    worse = visit(1, "-3 years", [], STAGE_FOUR)
    milder = visit(2, "-1 year", [], STAGE_THREE)
    reached = the_worst_stage_reached_by([worse, milder])
    assert reached[id(worse)] == 4
    assert reached[id(milder)] == 4


# ---- the creatinine a stage allows ---------------------------------------------------------------


def test_the_creatinine_is_found_for_the_rate_the_stage_allows():
    wanted = THE_BEST_RATE_EACH_STAGE_ALLOWS[4]
    found = the_creatinine_for(wanted, PATIENT)
    assert abs(filtration_rate(found, 64, "F") - wanted) < 0.5


def test_a_worse_stage_needs_a_higher_creatinine():
    assert the_creatinine_for(THE_BEST_RATE_EACH_STAGE_ALLOWS[5], PATIENT) > the_creatinine_for(
        THE_BEST_RATE_EACH_STAGE_ALLOWS[3], PATIENT)


def test_a_patient_whose_rate_cannot_be_computed_yields_no_creatinine():
    assert the_creatinine_for(29.0, {"mrn_no": "PT1", "age": 0, "sex": ""}) is None


# ---- holding the readings ------------------------------------------------------------------------


def test_a_working_kidney_after_the_staging_visit_is_brought_back_to_the_stage():
    events = [visit(1, "-2 years", ["185 umol/L"], STAGE_FOUR),
              visit(2, "-1 year", ["88 umol/L"], rate="105 mL/min/1.73m2")]
    assert held(PATIENT, events)
    assert filtration_rate(creatinines(events[1])[0], 64, "F") <= THE_BEST_RATE_EACH_STAGE_ALLOWS[4]


def test_the_rate_beside_it_follows_the_creatinine():
    events = [visit(1, "-2 years", ["185 umol/L"], STAGE_FOUR),
              visit(2, "-1 year", ["88 umol/L"], rate="105 mL/min/1.73m2")]
    held(PATIENT, events)
    assert rate_of(events[1]) <= THE_BEST_RATE_EACH_STAGE_ALLOWS[4]


def test_a_dip_before_the_staging_visit_is_left_alone():
    """An acute injury on top of chronic disease really does fall and recover."""
    events = [visit(1, "-4 years", ["60 umol/L"], rate="110 mL/min/1.73m2"),
              visit(2, "-2 years", ["185 umol/L"], STAGE_FOUR)]
    held(PATIENT, events)
    assert creatinines(events[0]) == [60.0]


def test_a_reading_already_inside_the_stage_is_left_alone():
    events = [visit(1, "-2 years", ["185 umol/L"], STAGE_FOUR),
              visit(2, "-1 year", ["200 umol/L"])]
    held(PATIENT, events)
    assert creatinines(events[1]) == [200.0]


def test_a_run_of_readings_does_not_come_back_as_one_figure_repeated():
    events = [visit(1, "-2 years", ["185 umol/L"], STAGE_FOUR),
              visit(2, "-1 year", ["53 umol/L", "53 umol/L", "53 umol/L", "53 umol/L"])]
    held(PATIENT, events)
    assert len(set(creatinines(events[1]))) > 1


def test_every_reading_in_a_held_run_stays_inside_the_stage():
    events = [visit(1, "-2 years", ["185 umol/L"], STAGE_FOUR),
              visit(2, "-1 year", ["106 umol/L", "53 umol/L", "40 umol/L"])]
    held(PATIENT, events)
    for value in creatinines(events[1]):
        assert filtration_rate(value, 64, "F") <= THE_BEST_RATE_EACH_STAGE_ALLOWS[4]


def test_a_unit_the_report_used_is_the_unit_it_keeps():
    events = [visit(1, "-2 years", ["2.1 mg/dL"], STAGE_FOUR),
              visit(2, "-1 year", ["1.0 mg/dL"])]
    held(PATIENT, events)
    assert events[1]["lab_results"][0]["metrics"][0]["observed_value"].endswith("mg/dL")


def test_a_transplanted_record_is_left_alone():
    """A transplant is the one thing that does bring a kidney back."""
    events = [visit(1, "-2 years", ["185 umol/L"], STAGE_FOUR),
              visit(2, "-1 year", ["88 umol/L"], "Functioning renal transplant")]
    assert held(PATIENT, events) == []


def test_a_rate_above_what_a_laboratory_reports_is_brought_back_to_it():
    events = [visit(1, "-2 years", ["185 umol/L"], STAGE_FOUR),
              visit(2, "-1 year", ["200 umol/L"], rate="214 mL/min/1.73m2")]
    held(PATIENT, events)
    assert rate_of(events[1]) <= 120


def test_holding_twice_changes_nothing_more():
    def once() -> list:
        events = [visit(1, "-2 years", ["185 umol/L"], STAGE_FOUR),
                  visit(2, "-1 year", ["88 umol/L"], rate="105 mL/min/1.73m2")]
        held(PATIENT, events)
        held(PATIENT, events)
        return creatinines(events[1])

    first = once()
    assert first == once()
