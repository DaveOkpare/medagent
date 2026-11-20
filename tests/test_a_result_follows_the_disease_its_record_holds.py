"""A positive infection test stands only where the record behind it holds the disease.

Covers `let_a_result_follow_the_disease_its_record_holds`.
"""

from functools import lru_cache
from pathlib import Path

from data.corpus_files import read
from sampling.let_a_result_follow_the_disease_its_record_holds import (
    COHORT_FILES,
    DISEASES,
    RESULTS_MOVED,
    RESULTS_ON_A_VISIT_THAT_NEVER_SAYS_THE_DISEASE,
    RESULTS_THE_RECORD_HOLDS,
    AsTheResultIsMoved,
    the_disease_a_result_looks_for,
    the_house_answers,
    the_negative_answer,
    the_record_holds,
    the_result_moved,
    the_results_to_move,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
MALARIA = next(disease for disease in DISEASES if disease.name == "malaria")
HIV = next(disease for disease in DISEASES if disease.name == "HIV")
RDT = "Malaria Rapid Diagnostic Test"
HRP2 = "P. falciparum HRP2 antigen"
ANSWERS = {(RDT, HRP2): "Negative"}


def _metric(answer="Positive", name=HRP2, reference="Negative"):
    return {"name": name, "observed_value": answer, "reference_range": reference,
            "is_abnormal": True}


def _visit(index, offset, text="", metric=None):
    panels = [{"panel_name": RDT, "metrics": [metric]}] if metric else []
    return {"metadata": {"event_index": index, "date_offset": offset, "diagnoses": [],
                         "linked_condition": ""},
            "note": {"note": {"plan": text}}, "medications": [], "lab_results": panels}


def _patient(conditions=()):
    return {"mrn_no": "X", "medical_conditions": list(conditions), "expected_event_timeline": []}


@lru_cache(maxsize=None)
def _cohorts():
    """Each cohort's patients and charts."""
    return {cohort: (read(DATA_DIR / patients_file), read(DATA_DIR / chart_file))
            for cohort, (patients_file, chart_file) in COHORT_FILES.items()}


def test_a_positive_malaria_test_is_a_finding_of_malaria():
    panel = {"panel_name": RDT}
    assert the_disease_a_result_looks_for(panel, _metric()) is MALARIA


def test_a_negative_answer_is_not_a_finding():
    assert the_disease_a_result_looks_for({"panel_name": RDT}, _metric("Negative")) is None


def test_a_surface_antibody_is_immunity_and_not_an_infection():
    panel = {"panel_name": "Hepatitis B Serology"}
    assert the_disease_a_result_looks_for(panel, _metric(name="Anti-HBs")) is None


def test_an_answer_that_names_its_organism_is_read_as_that_organism():
    panel = {"panel_name": "Stool Microscopy"}
    metric = _metric("positive for Vibrio cholerae", name="Ova and parasites")
    assert the_disease_a_result_looks_for(panel, metric).name == "cholera"


def test_a_visit_that_says_the_disease_holds_it():
    visit = _visit(1, "-1 month", "Malaria rapid test positive, started artemether.")
    assert the_record_holds(_patient(), [visit], visit, MALARIA)


def test_a_visit_that_never_says_it_does_not_hold_it_alone():
    visit = _visit(1, "-1 month", "A painless scrotal swelling.", _metric())
    assert not the_record_holds(_patient(), [visit], visit, MALARIA)


def test_another_visit_within_the_window_holds_an_episodic_disease():
    here, other = _visit(1, "-40 days"), _visit(2, "-30 days", "Uncomplicated malaria.")
    assert the_record_holds(_patient(), [here, other], here, MALARIA)


def test_another_visit_outside_the_window_does_not():
    here, other = _visit(1, "-1 year"), _visit(2, "-30 days", "Uncomplicated malaria.")
    assert not the_record_holds(_patient(), [here, other], here, MALARIA)


def test_a_visit_exactly_a_window_away_holds_the_disease():
    here = _visit(1, "-60 days")
    assert the_record_holds(_patient(), [here, _visit(2, "-30 days", "malaria")], here, MALARIA)


def test_a_visit_a_day_past_the_window_does_not():
    here = _visit(1, "-61 days")
    assert not the_record_holds(_patient(), [here, _visit(2, "-30 days", "malaria")], here, MALARIA)


def test_a_disease_the_body_keeps_is_held_by_the_problem_list():
    here = _visit(1, "-1 year")
    assert the_record_holds(_patient(["HIV/AIDS, new diagnosis"]), [here], here, HIV)


def test_a_disease_the_body_keeps_is_held_by_a_visit_years_away():
    here, other = _visit(1, "-1 year"), _visit(2, "-6 years", "on antiretroviral therapy")
    assert the_record_holds(_patient(), [here, other], here, HIV)


def test_the_negative_answer_is_the_house_answer_when_there_is_one():
    assert the_negative_answer({"panel_name": RDT}, _metric(), ANSWERS) == "Negative"


def test_the_negative_answer_falls_back_on_a_range_that_is_a_word():
    panel = {"panel_name": "Dengue NS1 Antigen"}
    assert the_negative_answer(panel, _metric(name="NS1 antigen", reference="Negative"), {}) == "Negative"


def test_a_range_that_is_a_figure_or_not_applicable_is_no_answer():
    panel = {"panel_name": "X"}
    assert the_negative_answer(panel, _metric(reference="4-11"), {}) is None
    assert the_negative_answer(panel, _metric(reference="Not applicable"), {}) is None


def test_the_house_answer_is_the_commonest_non_positive_one_and_needs_three():
    visit_of = lambda answer, flag: {"lab_results": [{"panel_name": RDT, "metrics": [
        {"name": HRP2, "observed_value": answer, "is_abnormal": flag}]}]}
    chart = {"X": [visit_of("Negative", False)] * 3 + [visit_of("Positive", True)]}
    assert the_house_answers(iter([chart])) == {(RDT, HRP2): "Negative"}
    assert the_house_answers(iter([{"X": [visit_of("Negative", False)] * 2}])) == {}


def test_moving_a_result_writes_the_answer_and_clears_the_flag():
    visit = _visit(1, "-1 month", metric=_metric())
    patient = _patient()
    row = AsTheResultIsMoved("X", 1, "malaria", RDT, HRP2, "Positive", "Negative")
    assert the_result_moved(patient, visit, row) == 1
    metric = visit["lab_results"][0]["metrics"][0]
    assert (metric["observed_value"], metric["is_abnormal"]) == ("Negative", False)


def test_moving_a_result_restates_the_planned_highlight_that_quoted_it():
    visit = _visit(1, "-1 month", metric=_metric())
    patient = _patient()
    patient["expected_event_timeline"] = [{"event_index": 1, "key_highlights": {
        "lab_highlights": [f"{RDT}: {HRP2} Positive"]}}]
    row = AsTheResultIsMoved("X", 1, "malaria", RDT, HRP2, "Positive", "Negative")
    assert the_result_moved(patient, visit, row) == 2
    assert patient["expected_event_timeline"][0]["key_highlights"]["lab_highlights"] == [
        f"{RDT}: {HRP2} Negative"]


def test_a_result_already_moved_is_not_moved_again():
    visit = _visit(1, "-1 month", metric=_metric("Negative"))
    row = AsTheResultIsMoved("X", 1, "malaria", RDT, HRP2, "Positive", "Negative")
    assert the_result_moved(_patient(), visit, row) == 0


def test_a_standing_positive_in_a_patient_with_the_disease_is_not_moved():
    visit = _visit(1, "-1 year", metric=_metric("Reactive", name="HIV-1/2 antibody"))
    visit["lab_results"][0]["panel_name"] = "HIV Rapid Test"
    answers = {("HIV Rapid Test", "HIV-1/2 antibody"): "Non-reactive"}
    assert the_results_to_move(_patient(["HIV/AIDS"]), [visit], answers) == []


def test_no_positive_result_in_the_corpus_stands_on_a_record_that_lacks_the_disease():
    answers = the_house_answers(iter(chart for _, chart in _cohorts().values()))
    found = []
    for patients, charts in _cohorts().values():
        for patient in patients:
            found.extend(the_results_to_move(patient, charts.get(patient["mrn_no"]) or [], answers))
    assert found == []


def test_the_house_answers_are_read_from_a_corpus_of_the_size_the_audit_trusts():
    patients, _ = _cohorts()["train"]
    assert len(patients) > 1000


def test_the_census_the_docstring_states_adds_up():
    assert RESULTS_MOVED + RESULTS_THE_RECORD_HOLDS == RESULTS_ON_A_VISIT_THAT_NEVER_SAYS_THE_DISEASE
