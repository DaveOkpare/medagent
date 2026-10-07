"""Making a creatinine give the filtration rate printed beside it."""

from typing import Any, Dict, List, Optional

from sampling.hold_the_creatinine_to_its_rate import (
    in_milligrams_per_decilitre,
    is_serum_creatinine,
    settled,
    the_creatinine_giving,
)

ADULT = {"mrn_no": "PT1", "age": 44, "sex": "F", "height_cm": 160.0, "weight_kg": 61.0}
CHILD = {"mrn_no": "PT2", "age": 4, "sex": "M", "height_cm": 100.0, "weight_kg": 16.0}


def visit(rate: float, creatinine: str, name: str = "Creatinine") -> Dict[str, Any]:
    return {"metadata": {"mrn_no": "PT1", "date_offset": "-1 month", "diagnoses": []},
            "note": {"note": {"objective": "Reviewed."}},
            "lab_results": [{"panel_name": "Electrolytes and Renal Function", "metrics": [
                {"name": "eGFR (CKD-EPI)", "observed_value": f"{rate:g} mL/min/1.73m2"},
                {"name": name, "observed_value": creatinine}]}]}


def creatinine_of(encounter: Dict[str, Any]) -> str:
    return str(encounter["lab_results"][0]["metrics"][1]["observed_value"])


def implied_rate(encounter: Dict[str, Any], patient: Dict[str, Any]) -> float:
    """The filtration rate the creatinine now in the record gives."""
    from data.derived_results import _filtration_for
    from sampling.hold_the_creatinine_to_its_rate import MICROMOLES_PER_MG_PER_DL

    written = creatinine_of(encounter)
    figure = float(written.split()[0])
    umol = figure * MICROMOLES_PER_MG_PER_DL if in_milligrams_per_decilitre(written, figure) else figure
    return _filtration_for(umol, patient)


def test_a_creatinine_that_cannot_give_that_rate_is_recomputed() -> None:
    encounters = [visit(81.0, "6.6 mg/dL")]
    assert settled(dict(ADULT), encounters) == 1
    assert abs(implied_rate(encounters[0], dict(ADULT)) - 81.0) < 1.0


def test_the_recomputed_creatinine_is_in_the_range_a_body_reaches() -> None:
    """Dividing by the conversion factor twice wrote a creatinine of 550 as 0.1 mg/dL."""
    encounters = [visit(12.0, "0.9 mg/dL")]
    settled(dict(ADULT), encounters)
    assert 3.0 < float(creatinine_of(encounters[0]).split()[0]) < 20.0


def test_a_creatinine_in_micromoles_is_recomputed_in_micromoles() -> None:
    encounters = [visit(12.0, "90 umol/L")]
    assert settled(dict(ADULT), encounters) == 1
    assert abs(implied_rate(encounters[0], dict(ADULT)) - 12.0) < 1.0
    assert float(creatinine_of(encounters[0]).split()[0]) > 100.0


def test_a_creatinine_that_already_agrees_is_left_alone() -> None:
    encounters = [visit(71.0, "90 umol/L")]
    assert settled(dict(ADULT), encounters) == 0
    assert creatinine_of(encounters[0]) == "90 umol/L"


def test_the_unit_the_report_used_is_kept() -> None:
    encounters = [visit(81.0, "6.6 mg/dL")]
    settled(dict(ADULT), encounters)
    assert "mg/dL" in creatinine_of(encounters[0])


def test_a_child_is_measured_against_their_height_not_the_adult_equation() -> None:
    adult = the_creatinine_giving(60.0, dict(ADULT))
    child = the_creatinine_giving(60.0, dict(CHILD))
    assert adult is not None and child is not None and adult != child


def test_a_rate_nothing_can_give_recomputes_nothing() -> None:
    assert the_creatinine_giving(0.0, dict(ADULT)) is None


def test_a_urine_albumin_to_creatinine_ratio_is_not_a_serum_creatinine() -> None:
    assert not is_serum_creatinine("Urine albumin/creatinine ratio", "3.2 mg/mmol")
    assert not is_serum_creatinine("Protein/creatinine ratio", "0.4 g/g")
    assert is_serum_creatinine("Creatinine", "90 umol/L")
    assert is_serum_creatinine("Creatinine (serum)", "1.2 mg/dL")


def test_a_ratio_is_left_alone_even_beside_a_filtration_rate() -> None:
    encounters = [visit(81.0, "3.2 mg/mmol", name="Urine albumin/creatinine ratio")]
    assert settled(dict(ADULT), encounters) == 0
    assert creatinine_of(encounters[0]) == "3.2 mg/mmol"


def test_a_creatinine_with_no_unit_is_read_by_its_magnitude() -> None:
    """Nothing alive has 2.0 micromoles per litre, so an unlabelled 2.0 is milligrams."""
    assert in_milligrams_per_decilitre("2.0", 2.0)
    assert not in_milligrams_per_decilitre("90", 90.0)
    assert in_milligrams_per_decilitre("1.2 mg/dL", 1.2)
    assert not in_milligrams_per_decilitre("90 umol/L", 90.0)


def test_a_record_with_no_renal_panel_recomputes_nothing() -> None:
    bare = {"metadata": {"mrn_no": "PT1", "date_offset": "-1 month", "diagnoses": []},
            "note": {"note": {}}, "lab_results": []}
    assert settled(dict(ADULT), [bare]) == 0


def test_an_empty_record_recomputes_nothing() -> None:
    assert settled(dict(ADULT), []) == 0
