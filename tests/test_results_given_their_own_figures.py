"""Stopping two patients sharing an abnormal result without making either say something else."""

from typing import Any, Dict, List

from sampling.give_each_result_its_own_figures import (
    a_grade_redrawn,
    redrawn,
    redrawn_result,
    signatures_shared_across,
    the_reference_of,
    the_rungs_of,
    the_signature_of,
)

PATIENT = {"mrn_no": "PT1", "age": 44, "sex": "F", "weight_kg": 61.0, "height_cm": 160.0}


def metric(name: str, value: str, reference: str, abnormal: bool = True) -> Dict[str, Any]:
    return {"name": name, "observed_value": value, "reference_range": reference,
            "is_abnormal": abnormal}


def panel(name: str, *metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {"panel_name": name, "metrics": list(metrics)}


def visit(*panels: Dict[str, Any]) -> Dict[str, Any]:
    return {"metadata": {"mrn_no": "PT1", "event_index": 1, "date_offset": "-1 month",
                         "diagnoses": [{"name": "Sepsis"}]},
            "note": {"note": {"objective": "Reviewed."}}, "lab_results": list(panels)}


def drawn(name: str, value: str, reference: str, key: str = "PT1:1:0") -> str:
    return redrawn_result(metric(name, value, reference), key)


# ---- what the finding is, kept ------------------------------------------------------------------


def test_a_derangement_stays_on_the_side_of_normal_it_was_on() -> None:
    assert float(drawn("ALT", "186 U/L", "7-56 U/L").split()[0]) > 56.0
    assert float(drawn("Albumin", "30 g/L", "35-50 g/L").split()[0]) < 35.0


def test_a_mild_derangement_does_not_become_a_gross_one() -> None:
    got = float(drawn("Potassium", "6.8 mmol/L", "3.5-5.0 mmol/L").split()[0])
    assert 6.0 < got < 7.6


def test_a_gross_derangement_does_not_become_a_mild_one() -> None:
    """An alanine transaminase of 1,800 is a hepatitis; one of 60 is a note to repeat it."""
    got = float(drawn("ALT", "1800 U/L", "7-56 U/L").split()[0])
    assert got > 900.0


def test_a_figure_a_thousandfold_above_normal_stays_there() -> None:
    got = drawn("White cells", "4,600 cells/uL (neutrophils)", "<5 cells/uL")
    assert float(got.split()[0].replace(",", "")) > 1000.0


def test_the_unit_and_the_wording_after_the_figure_survive() -> None:
    assert drawn("White cells", "4,600 cells/uL (neutrophils)", "<5 cells/uL").endswith(
        "cells/uL (neutrophils)")


def test_a_titre_keeps_its_order_of_magnitude_or_close() -> None:
    got = drawn("HBV DNA", "2.4 x10^6 IU/mL", "Not detected")
    assert "x10^" in got
    assert 5 <= int(got.split("x10^")[1].split()[0]) <= 7


def test_a_blood_count_in_the_same_notation_is_not_a_titre() -> None:
    """Moving the exponent of a white cell count turns a leucocytosis into a fatal leucopenia."""
    got = drawn("White Blood Cell Count", "14.4 x10^9/L", "4.0-11.0 x10^9/L")
    assert "x10^9" in got
    assert 11.0 < float(got.split()[0]) < 17.0


def test_a_grade_moves_by_one_step_at_most() -> None:
    for share in (0.0, 0.5, 0.99):
        assert a_grade_redrawn("2+", share) in ("1+", "2+", "3+")


def test_a_grade_never_falls_out_of_recording_the_finding() -> None:
    assert a_grade_redrawn("1+", 0.0) == "1+"
    assert a_grade_redrawn("4+", 0.99) == "4+"


def test_a_qualitative_result_is_never_touched() -> None:
    assert drawn("Nitrites", "Positive", "Negative") is None
    assert drawn("HBsAg", "Positive", "Negative") is None
    assert drawn("Gram stain", "Gram-positive diplococci", "No organisms") is None


# ---- what gets redrawn at all ------------------------------------------------------------------


def test_only_the_panels_two_patients_share_are_redrawn() -> None:
    shared = panel("Liver Function Tests", metric("ALT", "186 U/L", "7-56 U/L"),
                   metric("AST", "210 U/L", "10-40 U/L"), metric("GGT", "184 U/L", "8-61 U/L"))
    alone = panel("Liver Function Tests", metric("ALT", "99 U/L", "7-56 U/L"),
                  metric("AST", "88 U/L", "10-40 U/L"), metric("GGT", "77 U/L", "8-61 U/L"))
    signatures = {the_signature_of(shared)}
    assert redrawn(dict(PATIENT), [visit(shared)], signatures) == 1
    assert redrawn(dict(PATIENT), [visit(alone)], signatures) == 0


def test_a_panel_with_too_few_abnormal_results_is_not_a_fingerprint() -> None:
    assert the_signature_of(panel("Liver Function Tests",
                                  metric("ALT", "186 U/L", "7-56 U/L"),
                                  metric("AST", "99 U/L", "10-40 U/L", abnormal=False))) is None


def test_a_normal_result_in_a_shared_panel_is_left_alone() -> None:
    shared = panel("Coagulation Screen", metric("INR", "1.8", "0.8-1.2"),
                   metric("Prothrombin Time", "19 s", "11-13 s"),
                   metric("Activated partial thromboplastin time", "48 s", "25-35 s"),
                   metric("Fibrinogen", "3.0 g/L", "2-4 g/L", abnormal=False))
    encounters = [visit(shared)]
    redrawn(dict(PATIENT), encounters, {the_signature_of(shared)})
    assert shared["metrics"][3]["observed_value"] == "3.0 g/L"


def test_the_red_cell_lines_belong_to_the_blood_count_pass() -> None:
    shared = panel("Full Blood Count", metric("Haematocrit", "34.2 %", "36-46 %"),
                   metric("Hemoglobin", "11.4 g/dL", "11.5-16.5 g/dL"),
                   metric("Red Blood Cell Count", "3.7 x10^12/L", "4.2-5.4 x10^12/L"))
    encounters = [visit(shared)]
    redrawn(dict(PATIENT), encounters, {the_signature_of(shared)})
    assert [str(m["observed_value"]) for m in shared["metrics"]] == [
        "34.2 %", "11.4 g/dL", "3.7 x10^12/L"]


def test_a_panel_two_cohorts_share_is_found_across_them_both() -> None:
    shared = panel("Liver Function Tests", metric("ALT", "186 U/L", "7-56 U/L"),
                   metric("AST", "210 U/L", "10-40 U/L"), metric("GGT", "184 U/L", "8-61 U/L"))
    train = {"PT1": [visit(shared)]}
    other = {"EV1": [visit(panel("Liver Function Tests", *[dict(m) for m in shared["metrics"]]))]}
    assert the_signature_of(shared) in signatures_shared_across([train, other])


def test_a_panel_only_one_patient_has_is_not_shared() -> None:
    only = panel("Liver Function Tests", metric("ALT", "186 U/L", "7-56 U/L"),
                 metric("AST", "210 U/L", "10-40 U/L"), metric("GGT", "184 U/L", "8-61 U/L"))
    assert signatures_shared_across([{"PT1": [visit(only)]}]) == set()


# ---- reading a reference range ------------------------------------------------------------------


def test_a_reference_range_is_read_either_way_it_is_written() -> None:
    assert the_reference_of(metric("ALT", "186 U/L", "7-56 U/L")) == (7.0, 56.0)
    assert the_reference_of(metric("White cells", "99", "<5 cells/uL")) == (0.0, 5.0)
    assert the_reference_of(metric("HBsAg", "Positive", "Negative")) is None


def test_the_rungs_run_from_nothing_to_far_above_normal() -> None:
    rungs = the_rungs_of((7.0, 56.0))
    assert rungs[0] == 0.0
    assert 7.0 in rungs and 56.0 in rungs
    assert rungs[-1] > 56.0 * 1000


def test_an_empty_record_redraws_nothing() -> None:
    assert redrawn(dict(PATIENT), [], set()) == 0
