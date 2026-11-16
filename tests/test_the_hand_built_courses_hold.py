"""Each hand-built clinical course holds: the figures follow the labels, and nothing drifts back.

These four records were corrected visit by visit rather than by a rule, so what a test can pin
down is the shape each course must keep: a filtration that only falls, one antiretroviral regimen,
an insulin dose that moves, an illness that is diagnosed before it is treated.
"""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.corpus_files import read

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
_GAP = r"[\s  ]*"


def _emr(mrn: str) -> List[Dict[str, Any]]:
    """One patient's visits, as the corpus holds them."""
    return read(DATA_DIR / "emr.json")[mrn]


def _patient(mrn: str) -> Dict[str, Any]:
    """One patient's entry, as the corpus holds it."""
    return next(entry for entry in
                read(DATA_DIR / "patients.json")
                if entry["mrn_no"] == mrn)


def _said(encounter: Dict[str, Any]) -> str:
    """Everything one visit says, as one string to search."""
    return json.dumps(encounter, ensure_ascii=False)


def _by_index(mrn: str) -> Dict[int, Dict[str, Any]]:
    """One patient's visits, keyed by event index."""
    return {visit["metadata"]["event_index"]: visit for visit in _emr(mrn)}


def test_a_staged_kidney_reports_the_rate_its_stage_allows():
    from sampling.let_the_kidney_stage_and_its_figures_agree import THE_COURSE

    allowed = {"3a": (45, 59), "3b": (30, 44), "4": (15, 29), "5": (0, 14)}
    for index, visit in THE_COURSE.items():
        if not visit.rate_now:
            continue
        floor, ceiling = allowed[visit.stage_now]
        assert floor <= int(visit.rate_now) <= ceiling, f"E{index} stage {visit.stage_now}"


def test_a_failing_kidney_does_not_recover_between_visits():
    visits = _by_index("PT000173")
    rates = [(index, float(re.search(rf"(\d+){_GAP}mL/min/1\.73", _said(visits[index])).group(1)))
             for index in (4, 5, 6, 7, 8, 9, 10)]
    assert rates == sorted(rates, key=lambda seen: -seen[1]), rates
    # The acute injury at 24 months is the last point her filtration is ever above ten.
    assert all(rate <= 12 for _index, rate in
               [(index, float(re.search(rf"(\d+){_GAP}mL/min/1\.73", _said(visit)).group(1)))
                for index, visit in visits.items()
                if index > 12 and re.search(rf"\d+{_GAP}mL/min/1\.73", _said(visit))])


def test_one_antiretroviral_regimen_runs_through_the_record():
    from sampling.let_the_virus_stay_suppressed_as_the_record_says import (
        THE_KIDNEY_RULES_OUT_TENOFOVIR_FROM,
    )

    for index, visit in _by_index("PT000173").items():
        ordered = {str(order.get("drug_name")).lower() for order in visit.get("medications") or []}
        if index >= THE_KIDNEY_RULES_OUT_TENOFOVIR_FROM:
            assert not any("tenofovir" in name for name in ordered), f"E{index}"
            assert "emtricitabine" not in ordered and "efavirenz" not in ordered, f"E{index}"
        if any("abacavir" == name for name in ordered):
            assert "lamivudine" in ordered and "dolutegravir" in ordered, f"E{index}"


def test_a_suppressed_virus_is_not_called_failed():
    said = json.dumps(_emr("PT000173"), ensure_ascii=False)
    for claimed in ("unsuppressed", "advanced HIV", "Pneumocystis", "HIV/AIDS with CD4"):
        assert claimed not in said, claimed


def test_an_illness_is_diagnosed_before_it_is_treated():
    visits = _by_index("PT000494")
    # The ketoacidosis of two years ago is her presentation, so nothing before it may call the
    # diabetes or the kidney disease established.
    for index in (5, 7, 9, 13):
        assert "chronic kidney disease stage 1" not in _said(visits[index]).lower(), f"E{index}"
    assert "missed her insulin doses during the illness" not in _said(visits[5])
    assert visits[9]["metadata"]["severity"] == "Moderate"


def test_the_two_crises_do_not_read_alike():
    visits = _by_index("PT000494")
    for figure in ("38.2", "7.11", "101/64"):
        assert figure in _said(visits[5]), figure
        assert figure not in _said(visits[9]), figure


def test_lithium_stops_where_the_kidney_rules_it_out():
    from sampling.let_the_mood_regimen_follow_one_course import (
        THE_KIDNEY_RULES_OUT_LITHIUM_FROM,
    )

    for index, visit in _by_index("PT000494").items():
        if index < THE_KIDNEY_RULES_OUT_LITHIUM_FROM:
            continue
        ordered = {str(order.get("drug_name")).lower() for order in visit.get("medications") or []}
        assert not any("lithium" in name for name in ordered), f"E{index}"
        assert "within safe ranges for continued lithium use" not in _said(visit), f"E{index}"


def test_a_titration_that_is_promised_happens():
    visits = _by_index("PT000494")
    for index, expected in ((8, 25.0), (10, 100.0), (11, 200.0), (25, 200.0)):
        doses = [order["dosage"] for order in visits[index].get("medications") or []
                 if "lamotrigine" in str(order.get("drug_name")).lower()]
        assert doses == [expected], f"E{index}: {doses}"


def test_an_insulin_dose_moves_with_the_pregnancy_it_is_for():
    from sampling.let_the_insulin_follow_the_control_it_is_for import HOW_MANY_UNITS

    visits = _by_index("PT000348")
    for index, units in HOW_MANY_UNITS.items():
        ordered = [order["dosage"] for order in visits[index].get("medications") or []
                   if "glargine" in str(order.get("drug_name")).lower()]
        assert ordered == [float(units)], f"E{index}: {ordered}"
    # The dose peaks in the third trimester and falls after the delivery.
    assert int(HOW_MANY_UNITS[17]) > int(HOW_MANY_UNITS[14]) > int(HOW_MANY_UNITS[11])
    assert int(HOW_MANY_UNITS[20]) < int(HOW_MANY_UNITS[17])


def test_no_antiviral_is_given_in_the_pregnancy_it_has_no_data_for():
    visits = _by_index("PT000348")
    assert not visits[13].get("medications")
    assert "current guidance permits use in second trimester" not in _said(visits[13])
    # Read without regard to case: the drug is what this pins, and `let_a_drug_be_spelled_one_way`
    # put this order to the capital its five siblings use.
    ordered = {str(order.get("drug_name")).lower() for order in visits[26].get("medications") or []}
    assert "sofosbuvir/velpatasvir" in ordered


def test_a_pancreatitis_is_not_blamed_on_a_drink_she_does_not_take():
    visits = _by_index("PT000389")
    said = _said(visits[14])
    assert "alcohol" in said, "the note should say she does not drink, not go silent on it"
    for claimed in ("heavy alcohol consumption", "alcohol-related", "addiction support",
                    "History of breast cancer"):
        assert claimed not in said, claimed
    summaries = " ".join(str(entry.get("encounter_summary") or "")
                         for entry in _patient("PT000389")["expected_event_timeline"])
    assert "after heavy alcohol intake" not in summaries


def test_a_tuberculosis_has_a_visit_that_started_it():
    from sampling.let_the_illness_fit_the_life_it_happened_in import (
        THE_ADMISSION_THAT_FOUND_IT,
    )

    found = _by_index("PT000389")[THE_ADMISSION_THAT_FOUND_IT]
    assert any("A15" in str(entry.get("icd10_code"))
               for entry in found["metadata"]["diagnoses"])
    assert any("rifampicin" in str(order.get("drug_name"))
               for order in found.get("medications") or [])
    assert "Xpert MTB/RIF" in _said(found)
    # The review two months later is the switch to the continuation phase, not the fifth month.
    assert "five months into therapy" not in _said(_by_index("PT000389")[19])


def test_a_childs_fluid_order_stays_with_the_children():
    from sampling.let_the_childs_fluid_order_stay_with_the_children import (
        A_CHILDS_FLUID_ORDER,
        A_CHILD_IS_UNDER,
    )

    for cohort in ("patients.json", "patient_eval.json"):
        for patient in read(DATA_DIR / cohort):
            if (patient.get("age") or 0) >= A_CHILD_IS_UNDER:
                for entry in patient.get("expected_event_timeline") or []:
                    assert A_CHILDS_FLUID_ORDER not in str(entry.get("encounter_summary") or ""), (
                        patient["mrn_no"])
