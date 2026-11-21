"""A kidney diagnosis carries the code of the stage its own name gives.

Covers `let_a_kidney_diagnosis_carry_the_code_of_its_stage`.
"""

from pathlib import Path

from data.corpus_files import read
from sampling.let_a_kidney_diagnosis_carry_the_code_of_its_stage import (
    correct, the_code_a_name_gives, the_visit_settled)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _visit(name, code, note=""):
    return {"metadata": {"event_index": 1, "diagnoses": [{"name": name, "icd10_code": code}]},
            "note": {"note": {"assessment": note}}}


def test_a_conservatively_managed_stage_five_is_n18_5_and_not_the_dialysis_code():
    assert the_code_a_name_gives("Stage 5 chronic kidney disease managed conservatively without dialysis",
                                 "N18.6") == "N18.5"


def test_a_stage_four_named_diagnosis_coded_as_dialysis_is_n18_4():
    assert the_code_a_name_gives("Stage 4 chronic kidney disease managed conservatively without dialysis",
                                 "N18.6") == "N18.4"


def test_stage_three_a_and_b_are_n18_3_whatever_they_were_coded():
    assert the_code_a_name_gives("Chronic kidney disease, stage 3b", "N18.4") == "N18.3"
    assert the_code_a_name_gives("Chronic kidney disease, stage 3a", "N18.9") == "N18.3"


def test_a_dialysed_stage_five_keeps_the_dialysis_code():
    assert the_code_a_name_gives("Stage 5 Chronic Kidney Disease on Dialysis", "N18.6") is None
    assert the_code_a_name_gives("Stage 5 Chronic Kidney Disease on Hemodialysis", "N18.6") is None


def test_a_right_code_a_nameless_stage_and_another_chapter_are_left_alone():
    assert the_code_a_name_gives("Chronic kidney disease, stage 4", "N18.4") is None
    assert the_code_a_name_gives("Chronic kidney disease", "N18.4") is None
    assert the_code_a_name_gives("Stage 4 hypertension", "I10") is None


def test_a_note_that_quotes_the_old_code_quotes_the_new_one():
    visit = _visit("Chronic kidney disease, stage 3a", "N18.9", "1. Chronic kidney disease, stage 3a (N18.9) - stable")
    assert the_visit_settled({"expected_event_timeline": []}, visit) == 1
    assert visit["note"]["note"]["assessment"] == "1. Chronic kidney disease, stage 3a (N18.3) - stable"
    assert the_visit_settled({"expected_event_timeline": []}, visit) == 0


def test_no_stored_kidney_diagnosis_carries_a_code_its_stage_denies():
    wrong = [(mrn, visit["metadata"]["event_index"]) for charts_file in ("emr.json", "emr_eval.json")
             for mrn, chart in read(DATA_DIR / charts_file).items() for visit in chart
             for diagnosis in visit["metadata"]["diagnoses"]
             if the_code_a_name_gives(str(diagnosis["name"]), str(diagnosis.get("icd10_code")))]
    assert wrong == []


def test_correct_tallies_by_record():
    assert correct({}, [_visit("Chronic kidney disease, stage 3b", "N18.4")]) == {
        "kidney diagnoses given the code of their stage": 1}
