"""The antiretroviral backbone is one a failed kidney allows.

Twenty-five orders gave tenofovir alafenamide below a clearance of fifteen. Eleven moved to
abacavir; fourteen stayed, because in three of the six records the tenofovir is also treating a
hepatitis B, which abacavir does not touch and whose withdrawal causes a flare.
"""

import json
import pathlib
import re

from sampling.let_the_backbone_be_one_a_failed_kidney_allows import (
    AS_THE_RECITAL_READS,
    AS_THE_SCREEN_READS,
    A_DOSE_OF_IT,
    IT_IS_THE_ALAFENAMIDE_ALONE,
    THE_ALAFENAMIDE_IS_WITHDRAWN_UNDER,
    THE_DRUG_A_FAILED_KIDNEY_ALLOWS,
    it_carries_hepatitis_b,
    the_backbones_a_failed_kidney_forbids,
    the_passage_settled,
)
from sampling.let_a_dose_be_one_the_kidney_can_clear import the_filtration_rate_at

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
# The records whose tenofovir is also their hepatitis B treatment, which keep it.
WHOSE_TENOFOVIR_TREATS_A_HEPATITIS = {"PT000054", "PT000082", "PT000295"}


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def test_no_order_the_clearance_forbids_is_left_outside_a_hepatitis_record():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        assert the_backbones_a_failed_kidney_forbids(patients, emr) == []


def test_the_hepatitis_records_keep_the_drug_that_treats_it():
    kept = set()
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            mrn = str(patient["mrn_no"])
            encounters = emr.get(mrn) or []
            if not it_carries_hepatitis_b(patient, encounters):
                continue
            for encounter in encounters:
                for order in encounter.get("medications") or ():
                    if IT_IS_THE_ALAFENAMIDE_ALONE.match(
                            str(order.get("drug_name") or "").strip()):
                        kept.add(mrn)
    assert WHOSE_TENOFOVIR_TREATS_A_HEPATITIS <= kept, WHOSE_TENOFOVIR_TREATS_A_HEPATITIS - kept


def test_every_switched_record_now_orders_the_drug_the_kidney_allows():
    for row in AS_THE_SCREEN_READS:
        patients, emr = _cohort(row.cohort)
        held = {str(one["mrn_no"]): one for one in patients}
        encounters = emr[row.mrn]
        assert not it_carries_hepatitis_b(held[row.mrn], encounters), row.mrn
        found = False
        for encounter in encounters:
            rate = the_filtration_rate_at(encounters, encounter)
            if rate is None or rate >= THE_ALAFENAMIDE_IS_WITHDRAWN_UNDER:
                continue
            for order in encounter.get("medications") or ():
                if str(order.get("drug_name") or "").lower() \
                        == THE_DRUG_A_FAILED_KIDNEY_ALLOWS:
                    assert float(order["dosage"]) == A_DOSE_OF_IT
                    found = True
        assert found, row.mrn


def test_every_switched_record_records_the_hypersensitivity_screen():
    for row in AS_THE_SCREEN_READS:
        _, emr = _cohort(row.cohort)
        visit = next(one for one in emr[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        written = str(visit["note"]["note"][row.field])
        assert "HLA-B*5701" in written, (row.mrn, row.at)


AN_ALAFENAMIDE = re.compile(r"tenofovir[\s  ]+alafenamide", re.IGNORECASE)


def test_no_switched_record_still_recites_the_drug_it_replaced():
    for row in AS_THE_SCREEN_READS:
        patients, emr = _cohort(row.cohort)
        held = {str(one["mrn_no"]): one for one in patients}
        encounters = emr[row.mrn]
        for encounter in encounters:
            rate = the_filtration_rate_at(encounters, encounter)
            if rate is None or rate >= THE_ALAFENAMIDE_IS_WITHDRAWN_UNDER:
                continue
            assert not AN_ALAFENAMIDE.search(
                json.dumps(encounter.get("note"), ensure_ascii=False)), (
                    row.mrn, encounter["metadata"]["event_index"])
            entry = next((one for one in held[row.mrn]["expected_event_timeline"]
                          if one["event_index"] == encounter["metadata"]["event_index"]), None)
            for one in ((entry or {}).get("key_highlights") or {}).get(
                    "medication_highlights") or ():
                assert not AN_ALAFENAMIDE.search(str(one)), (row.mrn, one)


def test_a_passage_keeps_the_space_and_case_it_was_written_with():
    assert the_passage_settled("Tenofovir alafenamide 25 mg once daily") \
        == "Abacavir 600 mg once daily"
    assert the_passage_settled("tenofovir alafenamide 25 mg") == "abacavir 600 mg"
    assert the_passage_settled("on tenofovir alafenamide and lamivudine") \
        == "on abacavir and lamivudine"


def test_a_combination_name_follows_the_drug_it_holds():
    assert the_passage_settled("tenofovir alafenamide/lamivudine/dolutegravir") \
        == "abacavir/lamivudine/dolutegravir"


def test_a_passage_naming_no_tenofovir_is_left_alone():
    assert the_passage_settled("abacavir 600 mg and lamivudine 50 mg") \
        == "abacavir 600 mg and lamivudine 50 mg"


def test_a_problem_list_naming_the_hepatitis_is_enough_to_keep_the_drug():
    assert it_carries_hepatitis_b({"medical_conditions": ["Chronic Hepatitis B"]}, [])


def test_an_assessment_naming_the_antigen_is_enough():
    assert it_carries_hepatitis_b(
        {"medical_conditions": []},
        [{"note": {"note": {"assessment": "cirrhosis secondary to HBsAg positive infection"}}}])


def test_a_serology_merely_ordered_is_not_carriage():
    assert not it_carries_hepatitis_b(
        {"medical_conditions": []},
        [{"note": {"note": {"plan": "send hepatitis B and C serology to guide management"}}}])

def test_the_threshold_is_the_drugs_own_licence_not_a_study_figure():
    # The label withholds the alafenamide form below thirty for anyone not on chronic
    # haemodialysis. This pass first used fifteen, which left six records on it at rates of
    # sixteen to twenty-nine.
    assert THE_ALAFENAMIDE_IS_WITHDRAWN_UNDER == 30.0


def test_no_record_without_a_hepatitis_keeps_the_alafenamide_below_the_threshold():
    from sampling.let_a_dose_be_one_the_kidney_can_clear import the_filtration_rate_at
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            encounters = emr.get(str(patient["mrn_no"])) or []
            if it_carries_hepatitis_b(patient, encounters):
                continue
            for encounter in encounters:
                rate = the_filtration_rate_at(encounters, encounter)
                if rate is None or rate >= THE_ALAFENAMIDE_IS_WITHDRAWN_UNDER:
                    continue
                for order in encounter.get("medications") or ():
                    assert not IT_IS_THE_ALAFENAMIDE_ALONE.match(
                        str(order.get("drug_name") or "")), (
                        f"{patient['mrn_no']} visit "
                        f"{(encounter.get('metadata') or {}).get('event_index')} at {rate}")


def test_every_switching_record_states_the_hypersensitivity_screen():
    for row in AS_THE_SCREEN_READS:
        _, emr = _cohort(row.cohort if hasattr(row, "cohort") else "main")
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        written = ((encounter.get("note") or {}).get("note") or {})[row.field]
        assert "HLA-B*5701" in written, row.mrn


def test_no_screen_clause_renames_itself_on_a_rerun():
    # The prose rule renames "tenofovir alafenamide"; a clause written with that phrase would be
    # rewritten to "the abacavir is exchanged for abacavir" on the next run.
    for row in AS_THE_SCREEN_READS:
        assert "tenofovir alafenamide" not in row.screen, row.mrn


def test_every_recital_the_roster_names_has_followed():
    for row in AS_THE_RECITAL_READS:
        _, emr = _cohort(row.cohort)
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        written = ((encounter.get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written, f"{row.mrn} visit {row.at}"
        assert row.was not in written, f"{row.mrn} visit {row.at}"
