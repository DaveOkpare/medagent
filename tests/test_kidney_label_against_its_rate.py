"""Making a kidney label say what the figure beside it says."""

from typing import Any, Dict, List, Optional

from sampling.hold_the_kidney_label_to_its_rate import (
    METFORMIN_NEEDS_FILTRATION_ABOVE,
    WHAT_IT_MEANT,
    _chronic_baseline,
    restated_stage,
    settled,
    stage_holds,
    the_stage_for,
)

CHRONIC = "Chronic kidney disease, stage 3b"
INJURED = "Acute kidney injury on chronic kidney disease"


def visit(offset: str, rate: Optional[float], diagnosis: str,
          drugs: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    panels = [] if rate is None else [
        {"panel_name": "Renal function",
         "metrics": [{"name": "eGFR", "observed_value": f"{rate:g} mL/min/1.73m2"}]}]
    return {"metadata": {"date_offset": offset, "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {"assessment": diagnosis}},
            "medications": drugs or [], "lab_results": panels}


def test_a_stage_follows_the_rate_measured_beside_it() -> None:
    assert restated_stage("Chronic kidney disease, stage 3", 17.0) == "Chronic kidney disease, stage 4"


def test_a_stage_the_rate_agrees_with_is_left_alone() -> None:
    assert restated_stage("Chronic kidney disease, stage 4", 17.0) == "Chronic kidney disease, stage 4"


def test_the_word_beside_a_stage_moves_with_the_stage() -> None:
    restated = restated_stage("Chronic kidney disease, stage 2 (mildly decreased)", 17.0)
    assert "stage 4" in restated
    assert "(severe)" in restated


def test_each_boundary_rate_falls_in_the_stage_it_defines() -> None:
    assert the_stage_for(90.0) == "1"
    assert the_stage_for(89.0) == "2"
    assert the_stage_for(60.0) == "2"
    assert the_stage_for(59.0) == "3a"
    assert the_stage_for(45.0) == "3a"
    assert the_stage_for(44.0) == "3b"
    assert the_stage_for(30.0) == "3b"
    assert the_stage_for(29.0) == "4"
    assert the_stage_for(15.0) == "4"
    assert the_stage_for(14.0) == "5"
    assert the_stage_for(0.0) == "5"


def test_a_stage_named_without_its_half_covers_both_halves() -> None:
    assert stage_holds("3", 59.0)
    assert stage_holds("3", 30.0)
    assert not stage_holds("3", 29.0)


def test_a_visit_coding_an_injury_is_staged_on_the_chronic_baseline() -> None:
    """Staging a kidney on an acute dip names a stage it is not in once the injury passes."""
    counts = settled(visit("-12 months", 8.0, "Chronic kidney disease, stage 3"), baseline=20.0)
    assert counts["stages restated"] >= 1


def test_without_an_injury_a_visit_is_staged_on_its_own_reading() -> None:
    encounter = visit("-12 months", 8.0, "Chronic kidney disease, stage 3")
    settled(encounter, baseline=20.0)
    assert "stage 5" in encounter["metadata"]["diagnoses"][0]["name"]


def test_the_baseline_is_the_worst_chronic_reading_before_the_visit() -> None:
    encounters = [visit("-24 months", 40.0, CHRONIC), visit("-18 months", 25.0, CHRONIC),
                  visit("-12 months", 8.0, INJURED)]
    assert _chronic_baseline(encounters)[2] == 25.0


def test_an_acute_reading_never_becomes_the_baseline() -> None:
    encounters = [visit("-24 months", 25.0, CHRONIC), visit("-18 months", 8.0, INJURED),
                  visit("-12 months", 25.0, CHRONIC)]
    assert _chronic_baseline(encounters)[2] == 25.0


def test_the_first_visit_has_no_baseline_behind_it() -> None:
    assert _chronic_baseline([visit("-24 months", 25.0, CHRONIC)])[0] is None


def test_metformin_is_withdrawn_where_the_kidney_cannot_clear_it() -> None:
    encounter = visit("-14 days", METFORMIN_NEEDS_FILTRATION_ABOVE - 1.0, CHRONIC,
                      [{"drug_name": "metformin", "dosage": 1000.0, "dosage_unit": "mg"}])
    assert settled(encounter)["drugs withdrawn"] == 1
    assert encounter["medications"][0]["drug_name"] == "insulin glargine"


def test_metformin_is_kept_where_the_kidney_still_clears_it() -> None:
    encounter = visit("-14 days", METFORMIN_NEEDS_FILTRATION_ABOVE, CHRONIC,
                      [{"drug_name": "metformin", "dosage": 1000.0, "dosage_unit": "mg"}])
    assert settled(encounter)["drugs withdrawn"] == 0
    assert encounter["medications"][0]["drug_name"] == "metformin"


def test_a_visit_reporting_no_rate_withdraws_nothing() -> None:
    encounter = visit("-14 days", None, CHRONIC,
                      [{"drug_name": "metformin", "dosage": 1000.0, "dosage_unit": "mg"}])
    assert settled(encounter)["drugs withdrawn"] == 0


def test_a_garbled_kidney_label_standing_alone_becomes_what_it_meant() -> None:
    encounter = visit("-12 months", 25.0, "Chronic kidney disease flare with acute kidney injury flare (hip)")
    settled(encounter)
    assert encounter["metadata"]["diagnoses"][0]["name"] == WHAT_IT_MEANT


def test_a_garbled_kidney_label_beside_a_real_one_is_a_duplicate_and_goes() -> None:
    encounter = visit("-12 months", 35.0, CHRONIC)
    encounter["metadata"]["diagnoses"].append(
        {"name": "Chronic kidney disease flare with acute kidney injury flare (hip)"})
    assert settled(encounter)["garbled labels removed"] == 1
    assert [item["name"] for item in encounter["metadata"]["diagnoses"]] == [CHRONIC]


def test_a_prescription_naming_a_class_is_given_the_drug_it_meant() -> None:
    encounter = visit("-12 months", 25.0, CHRONIC,
                      [{"drug_name": "an ACE inhibitor", "dosage": 500.0, "dosage_unit": "mg"}])
    assert settled(encounter)["drugs named"] == 1
    assert encounter["medications"][0] == {"drug_name": "lisinopril", "dosage": 10.0, "dosage_unit": "mg"}
