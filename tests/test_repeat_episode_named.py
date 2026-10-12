"""Naming a second episode of a once-in-a-lifetime illness what a second episode is."""

from typing import Any, Dict, List

import pytest

from sampling.let_a_repeat_episode_be_named_as_one import (
    ACTIVE_PULMONARY_TB,
    A_COMA_OF_HYPOTHYROIDISM,
    A_SEPARATE_COMA_IS_AFTER_DAYS,
    A_SEPARATE_TB_EPISODE_IS_AFTER_DAYS,
    HYPOTHYROIDISM_UNSPECIFIED,
    MYXOEDEMA_COMA_CODED,
    WHAT_A_LATER_EPISODE_DESCRIBES,
    is_an_episode_of,
    renamed_for,
    said_to_be_a_relapse,
    the_episodes_after_the_first,
    the_later_coma_renamed,
)

TB = "Bacteriologically confirmed drug-susceptible pulmonary tuberculosis"
COMA = "Myxoedema coma"


def visit(event: int, days: float, *conditions: str, code: str = "A15.0",
          note: Dict[str, str] = None) -> Dict[str, Any]:
    return {"metadata": {"event_index": event, "date_offset": f"-{days:g} days",
                         "diagnoses": [{"name": name, "icd10_code": code} for name in conditions]},
            "note": {"note": dict(note or {})}}


def names(encounters: List[Dict[str, Any]]) -> List[str]:
    return [d["name"] for e in encounters for d in e["metadata"]["diagnoses"]]


@pytest.mark.parametrize("name", [TB, "Active Pulmonary Tuberculosis",
                                  "Clinically diagnosed pulmonary tuberculosis"])
def test_an_active_case_is_an_episode(name: str) -> None:
    assert is_an_episode_of(ACTIVE_PULMONARY_TB, {"name": name})


@pytest.mark.parametrize("name", [
    "Pulmonary tuberculosis, treatment completed", "Post-tuberculosis lung disease",
    "Chronic cough with suspected pulmonary tuberculosis", "Chronic cough, tuberculosis excluded",
    "Tuberculosis screening of a child household contact", "Latent tuberculosis infection",
])
def test_a_sequel_a_workup_or_a_screening_is_not_an_episode(name: str) -> None:
    assert not is_an_episode_of(ACTIVE_PULMONARY_TB, {"name": name})


def test_a_single_episode_has_nothing_after_it() -> None:
    encounters = [visit(1, 1000, TB)]
    assert the_episodes_after_the_first(ACTIVE_PULMONARY_TB, 270.0, encounters) == []


def test_a_course_reviewed_monthly_stays_one_episode() -> None:
    encounters = [visit(1, 330, TB), visit(2, 302, TB), visit(3, 210, TB), visit(4, 150, TB),
                  visit(5, 120, TB)]
    assert the_episodes_after_the_first(ACTIVE_PULMONARY_TB, 270.0, encounters) == []
    assert said_to_be_a_relapse(encounters) == 0


def test_each_visit_is_measured_against_the_episode_it_would_join() -> None:
    encounters = [visit(1, 1020, TB), visit(2, 420, TB), visit(3, 330, TB)]
    assert said_to_be_a_relapse(encounters) == 1
    assert names(encounters)[1].startswith("Relapse of")
    assert names(encounters)[2] == TB


def test_a_later_episode_is_named_a_relapse_in_the_corpuss_own_words() -> None:
    encounters = [visit(1, 1470, TB), visit(2, 240, TB)]
    said_to_be_a_relapse(encounters)
    assert names(encounters)[1] == f"Relapse of {TB[0].lower()}{TB[1:]}"


@pytest.mark.parametrize("already", [
    "Pulmonary tuberculosis, relapse",
    "Bacteriologically confirmed drug‑susceptible pulmonary tuberculosis, relapse (moderate)",
    "Relapse, bacteriologically confirmed drug-susceptible pulmonary tuberculosis",
])
def test_an_episode_already_named_a_relapse_is_not_renamed_again(already: str) -> None:
    encounters = [visit(1, 1470, TB), visit(2, 240, already)]
    assert said_to_be_a_relapse(encounters) == 0
    assert names(encounters)[1] == already


def test_naming_relapses_twice_changes_nothing_the_second_time() -> None:
    encounters = [visit(1, 1470, TB), visit(2, 240, TB)]
    assert said_to_be_a_relapse(encounters) == 1
    assert said_to_be_a_relapse(encounters) == 0


def test_the_first_coma_stays_and_the_second_is_renamed() -> None:
    encounters = [visit(1, 360, COMA, code=MYXOEDEMA_COMA_CODED),
                  visit(2, 56, COMA, code=MYXOEDEMA_COMA_CODED)]
    assert the_later_coma_renamed(encounters, None) == 1
    assert names(encounters) == [COMA, WHAT_A_LATER_EPISODE_DESCRIBES]
    assert encounters[1]["metadata"]["diagnoses"][0]["icd10_code"] == HYPOTHYROIDISM_UNSPECIFIED
    assert encounters[0]["metadata"]["diagnoses"][0]["icd10_code"] == MYXOEDEMA_COMA_CODED


def test_two_comas_inside_two_months_are_one_episode() -> None:
    encounters = [visit(1, 60, COMA, code=MYXOEDEMA_COMA_CODED),
                  visit(2, 20, COMA, code=MYXOEDEMA_COMA_CODED)]
    assert A_SEPARATE_COMA_IS_AFTER_DAYS == 60.0
    assert the_later_coma_renamed(encounters, None) == 0


def test_the_prose_and_the_code_move_with_the_name() -> None:
    encounters = [visit(1, 360, COMA, code=MYXOEDEMA_COMA_CODED),
                  visit(2, 56, COMA, code=MYXOEDEMA_COMA_CODED,
                        note={"admission_diagnosis": f"{COMA} (E03.5)",
                              "discharge_diagnosis": f"{COMA}, resolved",
                              "hospital_course_narrative": f"She was diagnosed with {COMA.lower()} "
                                                           f"and given levothyroxine."})]
    the_later_coma_renamed(encounters, None)
    written = encounters[1]["note"]["note"]
    assert written["admission_diagnosis"] == f"{WHAT_A_LATER_EPISODE_DESCRIBES} (E03.9)"
    assert written["discharge_diagnosis"] == f"{WHAT_A_LATER_EPISODE_DESCRIBES}, resolved"
    assert "severe decompensated hypothyroidism" in written["hospital_course_narrative"]
    assert "coma" not in written["hospital_course_narrative"]
    assert "coma" in encounters[0]["metadata"]["diagnoses"][0]["name"].lower()


def test_the_plan_entry_is_renamed_with_the_visit() -> None:
    encounters = [visit(1, 360, COMA, code=MYXOEDEMA_COMA_CODED),
                  visit(2, 56, COMA, code=MYXOEDEMA_COMA_CODED)]
    timeline = [{"event_index": 2, "encounter_summary": f"She was admitted with {COMA.lower()}.",
                 "key_highlights": {"diagnosis_highlights": [COMA]}}]
    the_later_coma_renamed(encounters, timeline)
    assert "coma" not in timeline[0]["encounter_summary"].lower()
    assert timeline[0]["key_highlights"]["diagnosis_highlights"] == [
        WHAT_A_LATER_EPISODE_DESCRIBES]


def test_the_coma_is_found_however_it_is_spelt() -> None:
    for spelling in ("Myxoedema coma", "Myxedema coma", "Myx‑oedema coma"):
        assert A_COMA_OF_HYPOTHYROIDISM.search(spelling), spelling


def test_the_tb_interval_outlasts_a_treatment_course() -> None:
    assert A_SEPARATE_TB_EPISODE_IS_AFTER_DAYS > 180.0


def test_a_visit_with_an_unreadable_date_is_skipped() -> None:
    encounters = [visit(1, 1470, TB), {"metadata": {"event_index": 2, "date_offset": "sometime",
                                                    "diagnoses": [{"name": TB}]}}]
    assert said_to_be_a_relapse(encounters) == 0


def test_an_empty_record_is_no_trouble() -> None:
    assert renamed_for(None) == {}
    assert renamed_for([]) == {}
    assert renamed_for([{"metadata": {}}]) == {}
