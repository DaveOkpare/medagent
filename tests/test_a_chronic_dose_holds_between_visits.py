"""A chronic dose holds between visits unless a visit says it changed.

Covers `let_a_chronic_dose_hold_between_visits`.
"""

from pathlib import Path

from data.corpus_files import read
from sampling.let_a_chronic_dose_hold_between_visits import correct

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _order(drug="lisinopril", dosage=20.0, unit="mg", route="oral", frequency="once daily", duration="indefinite"):
    return {"drug_name": drug, "dosage": dosage, "dosage_unit": unit, "route": route, "frequency": frequency,
            "duration": duration}


def _visit(event_index, days_ago, plan, *orders):
    return {"metadata": {"event_index": event_index, "date_offset": f"-{days_ago} days"}, "medications": list(orders),
            "note": {"note": {"subjective": "", "objective": "", "assessment": "", "plan": plan}}}


def _dose(visit):
    return visit["medications"][0]["dosage"]


def test_a_dose_that_falls_with_no_change_said_takes_the_earlier_dose_in_the_order_and_the_plan():
    earlier = _visit(20, 60, "increase lisinopril to 20 mg daily", _order(dosage=20.0))
    later = _visit(22, 30, "Continue lisinopril 10 mg orally once daily", _order(dosage=10.0))
    assert correct({"expected_event_timeline": []}, [earlier, later]) == {
        "orders carrying the earlier dose on": 1, "passages restated with them": 1}
    assert _dose(later) == 20.0
    assert later["note"]["note"]["plan"] == "Continue lisinopril 20 mg orally once daily"


def test_the_timeline_line_that_quotes_the_old_dose_follows():
    earlier = _visit(1, 60, "", _order(dosage=20.0))
    later = _visit(2, 30, "", _order(dosage=10.0))
    entry = {"event_index": 2, "encounter_summary": "continued on lisinopril 10 mg daily", "key_highlights": {}}
    correct({"expected_event_timeline": [entry]}, [earlier, later])
    assert entry["encounter_summary"] == "continued on lisinopril 20 mg daily"


def test_a_fall_the_later_note_says_is_left():
    earlier = _visit(1, 60, "", _order(dosage=20.0))
    later = _visit(2, 30, "Reduce lisinopril to 10 mg because of hypotension", _order(dosage=10.0))
    assert correct({"expected_event_timeline": []}, [earlier, later]) == {}
    assert _dose(later) == 10.0


def test_a_rise_is_a_titration_and_is_left():
    earlier = _visit(1, 60, "", _order(dosage=10.0))
    later = _visit(2, 30, "Continue lisinopril 20 mg", _order(dosage=20.0))
    assert correct({"expected_event_timeline": []}, [earlier, later]) == {}


def test_two_visits_more_than_sixty_days_apart_are_not_a_drift():
    earlier = _visit(1, 200, "", _order(dosage=20.0))
    later = _visit(2, 30, "Continue lisinopril 10 mg", _order(dosage=10.0))
    assert correct({"expected_event_timeline": []}, [earlier, later]) == {}


def test_a_drug_whose_route_or_frequency_changed_is_not_the_same_prescription():
    earlier = _visit(1, 60, "", _order("furosemide", 80.0, route="intravenous"))
    later = _visit(2, 30, "Continue furosemide 40 mg", _order("furosemide", 40.0))
    assert correct({"expected_event_timeline": []}, [earlier, later]) == {}


def test_insulin_and_quetiapine_are_left_to_their_indications():
    for drug in ("insulin glargine", "quetiapine"):
        earlier = _visit(1, 60, "", _order(drug, 300.0))
        later = _visit(2, 30, f"Continue {drug} 50 mg", _order(drug, 50.0))
        assert correct({"expected_event_timeline": []}, [earlier, later]) == {}


def test_a_chart_that_fell_in_two_steps_comes_back_in_one_pass():
    first, second, third = (_visit(1, 90, "", _order(dosage=40.0)), _visit(2, 60, "", _order(dosage=20.0)),
                            _visit(3, 30, "", _order(dosage=10.0)))
    correct({"expected_event_timeline": []}, [third, first, second])
    assert [_dose(v) for v in (first, second, third)] == [40.0, 40.0, 40.0]


def test_a_second_run_changes_nothing():
    visits = [_visit(1, 60, "", _order(dosage=20.0)), _visit(2, 30, "Continue lisinopril 10 mg", _order(dosage=10.0))]
    correct({"expected_event_timeline": []}, visits)
    assert correct({"expected_event_timeline": []}, visits) == {}


def test_no_stored_chart_silently_lowers_a_dose_within_sixty_days():
    import copy

    stale = []
    for patients_file, charts_file in (("patients.json", "emr.json"), ("patient_eval.json", "emr_eval.json")):
        charts = read(DATA_DIR / charts_file)
        for patient in read(DATA_DIR / patients_file):
            chart = charts.get(patient["mrn_no"]) or []
            if correct(copy.deepcopy(patient), copy.deepcopy(chart)):
                stale.append(patient["mrn_no"])
    assert stale == []
