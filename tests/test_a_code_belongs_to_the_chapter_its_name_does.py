"""A code belongs to the chapter its own diagnosis name does.

Seven diagnosis names were coded in more than one ICD-10 chapter. Five were coded from a chapter
their name has nothing to do with — a kidney injury as a sickle cell crisis, a fracture as its own
compartment syndrome, a limb pain as an otological implant, a bacterial pneumonia as pneumocystosis —
and two, the viral conjunctivitis and the HIV pair, are right either way and stay.
"""

import json
import pathlib
import re
from collections import defaultdict

from sampling.let_a_code_belong_to_the_chapter_its_name_does import (
    ACUTE_KIDNEY_FAILURE,
    AS_NEEDED_FOR_PAIN,
    AS_THE_CODE_READS,
    AS_THE_PASSAGE_READS,
    A_BACTERIAL_PNEUMONIA,
    A_CRISIS_THAT_IS_NOT_ONE,
    A_FRACTURE_OF_THE_FOREARM_SHAFT,
    A_FRACTURE_OF_THE_TIBIAL_SHAFT,
    NAMES_CODED_IN_TWO_CHAPTERS,
    OF_THOSE_BOTH_CODES_ARE_RIGHT_FOR,
    PAIN_IN_LIMB,
    THE_RECORDS_WITH_NO_CRISIS,
    the_codes_settled,
    the_durations_settled,
    the_passage_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
# The names that honestly carry codes from more than one chapter. Each states a mechanism rather
# than a diagnosis, so what was injured is settled per record by
# `let_an_injury_be_coded_for_the_injury`: a fall is a bruised hip, a bruised elbow, or no injury at
# all, and a multiple dog bite is one leg or a leg and a face.
THE_NAMES_LEFT_CODED_TWO_WAYS = {
    "injuries from a fall",
    "unspecified fall",
    "severe multiple dog bite injuries requiring rabies post exposure prophylaxis",
}
IT_IS_SICKLE_CELL = re.compile(r"sickle|HbSS|vaso[‐-―\- ]?occlusive", re.IGNORECASE)


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _the_names_coded_in_two_chapters():
    """Every diagnosis name in the corpus whose codes span more than one ICD chapter."""
    held = defaultdict(set)
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for encounters in emr.values():
            for encounter in encounters:
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                    name = " ".join(re.sub(r"[^a-z0-9 ]", " ",
                                           str(diagnosis.get("name") or "").lower()).split())
                    code = str(diagnosis.get("icd10_code") or "")
                    if name and code:
                        held[name].add(code[0])
    return {name for name, letters in held.items() if len(letters) > 1}


def test_only_the_names_both_codes_are_right_for_are_still_coded_two_ways():
    assert _the_names_coded_in_two_chapters() == THE_NAMES_LEFT_CODED_TWO_WAYS


def test_the_class_the_docstring_counted_splits_the_way_it_says():
    assert NAMES_CODED_IN_TWO_CHAPTERS == 7
    assert OF_THOSE_BOTH_CODES_ARE_RIGHT_FOR == 3


def test_every_name_still_coded_two_ways_states_a_mechanism_not_a_diagnosis():
    for name in THE_NAMES_LEFT_CODED_TWO_WAYS:
        assert any(word in name for word in ("fall", "bite", "crash", "collision")), name


def test_the_conjunctivitis_and_the_hiv_names_are_no_longer_coded_two_ways():
    settled = _the_names_coded_in_two_chapters()
    assert "acute viral conjunctivitis" not in settled
    assert not any("hiv" in one for one in settled)


def test_no_code_from_the_wrong_chapter_is_left():
    for row in AS_THE_CODE_READS:
        _, emr = _cohort(row.cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                    if str(diagnosis.get("name") or "") != row.name:
                        continue
                    assert diagnosis["icd10_code"] != row.was, f"{mrn} {row.name}"


def test_every_kidney_injury_is_coded_acute_kidney_failure():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                    if str(diagnosis.get("name") or "").lower().startswith(
                            "acute kidney injury on chronic"):
                        assert diagnosis["icd10_code"] == ACUTE_KIDNEY_FAILURE, mrn


def test_every_fracture_is_coded_for_the_bone_not_the_compartment():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                    name = str(diagnosis.get("name") or "")
                    if "fracture" not in name.lower():
                        continue
                    assert not str(diagnosis.get("icd10_code") or "").startswith("T79"), mrn


def test_the_tibial_and_forearm_fractures_take_their_own_codes():
    _, main = _cohort("main")
    _, evaluation = _cohort("eval")
    for encounters in main.values():
        for encounter in encounters:
            for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                if diagnosis.get("name") == "Tibial fracture with compartment syndrome":
                    assert diagnosis["icd10_code"] == A_FRACTURE_OF_THE_TIBIAL_SHAFT
    for encounters in evaluation.values():
        for encounter in encounters:
            for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                if diagnosis.get("name") == "Closed forearm fracture with compartment syndrome":
                    assert diagnosis["icd10_code"] == A_FRACTURE_OF_THE_FOREARM_SHAFT


def test_the_residual_limb_pain_and_the_pneumonia_take_their_own_codes():
    _, emr = _cohort("main")
    found = set()
    for encounters in emr.values():
        for encounter in encounters:
            for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                if diagnosis.get("name") == "Prosthetic-related residual limb pain":
                    assert diagnosis["icd10_code"] == PAIN_IN_LIMB
                    found.add(PAIN_IN_LIMB)
                if diagnosis.get("name") == "Severe community-acquired pneumonia":
                    assert diagnosis["icd10_code"] == A_BACTERIAL_PNEUMONIA
                    found.add(A_BACTERIAL_PNEUMONIA)
    assert found == {PAIN_IN_LIMB, A_BACTERIAL_PNEUMONIA}


def test_no_order_names_a_crisis_in_a_record_that_has_none():
    for record in THE_RECORDS_WITH_NO_CRISIS:
        _, emr = _cohort(record.cohort)
        for encounter in emr[record.mrn]:
            for order in encounter.get("medications") or ():
                assert "crisis" not in str(order.get("duration") or "").lower()


def test_the_records_the_crisis_was_taken_from_really_have_no_sickle_cell():
    for record in THE_RECORDS_WITH_NO_CRISIS:
        patients, emr = _cohort(record.cohort)
        patient = next(one for one in patients if str(one["mrn_no"]) == record.mrn)
        registry = " ".join(str(one) for one in patient.get("medical_conditions") or ())
        assert not IT_IS_SICKLE_CELL.search(registry), record.mrn
        said = json.dumps(emr[record.mrn], ensure_ascii=False)
        assert not IT_IS_SICKLE_CELL.search(said), record.mrn


def test_a_record_that_really_has_a_crisis_keeps_the_wording():
    kept = 0
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for encounters in emr.values():
            for encounter in encounters:
                for order in encounter.get("medications") or ():
                    if "crisis" in str(order.get("duration") or "").lower():
                        kept += 1
    assert kept == 4


def test_every_prose_mention_of_a_sickle_cell_code_is_in_a_sickle_cell_record():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            said = json.dumps(encounters, ensure_ascii=False)
            if "D57.0" not in said and "D57.1" not in said:
                continue
            assert IT_IS_SICKLE_CELL.search(said), mrn


def test_the_passage_quoting_the_code_follows_it():
    for row in AS_THE_PASSAGE_READS:
        _, emr = _cohort(row.cohort)
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        written = ((encounter.get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written
        assert row.was not in written


def test_a_diagnosis_of_another_name_is_left_alone():
    encounters = [{"metadata": {"event_index": 1,
                                "diagnoses": [{"name": "Something else", "icd10_code": "D57.0"}]}}]
    assert the_codes_settled(encounters, AS_THE_CODE_READS[0]) == 0
    assert encounters[0]["metadata"]["diagnoses"][0]["icd10_code"] == "D57.0"


def test_a_diagnosis_already_moved_is_left_alone():
    row = AS_THE_CODE_READS[0]
    encounters = [{"metadata": {"event_index": 1,
                                "diagnoses": [{"name": row.name,
                                               "icd10_code": ACUTE_KIDNEY_FAILURE}]}}]
    assert the_codes_settled(encounters, row) == 0


def test_a_record_with_no_orders_is_left_alone():
    assert the_durations_settled([]) == 0
    assert the_durations_settled([{"metadata": {"event_index": 1}}]) == 0


def test_a_duration_that_is_not_the_crisis_wording_is_left_alone():
    encounters = [{"metadata": {"event_index": 1},
                   "medications": [{"drug_name": "morphine", "duration": "48 hours"}]}]
    assert the_durations_settled(encounters) == 0


def test_a_duration_moves_once():
    encounters = [{"metadata": {"event_index": 1},
                   "medications": [{"drug_name": "morphine",
                                    "duration": A_CRISIS_THAT_IS_NOT_ONE}]}]
    assert the_durations_settled(encounters) == 1
    assert the_durations_settled(encounters) == 0
    assert encounters[0]["medications"][0]["duration"] == AS_NEEDED_FOR_PAIN


def test_a_record_without_the_visit_is_left_alone():
    assert the_passage_settled([], AS_THE_PASSAGE_READS[0]) == 0
