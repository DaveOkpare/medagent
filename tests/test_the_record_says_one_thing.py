"""What the latest reviewer round left behind, pinned so none of it can come back.

Covers the faults no check in `viz/build_graph.py` owns: header prose written for another patient, a
background listing a disease nobody has, a note looking back past a child's birth, a drug that does
not exist, a dose the patient's own weight contradicts, and two admissions claiming one night.
"""

import copy
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "viz"))

import semantic_checks as checks
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_the_background_list_only_what_the_record_holds import (
    the_backgrounds_settled, the_conditions_the_record_accounts_for)
from sampling.let_the_bone_drug_be_one_the_kidney_allows import (
    A_BISPHOSPHONATE_IS_WITHHELD_UNDER, the_filtration_rate_now)
from sampling.let_the_child_be_the_age_the_record_makes_them import (
    AN_INTERVAL, A_CHILD_IS_UNDER, AS_CLOSE_AS_A_NOTE_GETS_IT, the_age_at)
from sampling.let_the_header_be_written_for_this_record import (
    A_FIRST_VISIT, MORE_THAN_ONE_CONVERSATION, the_record_screened_for_hiv_and_found_nothing,
    the_record_treats_hiv)
from sampling.let_no_two_stays_hold_the_same_night import (
    A_BED, it_is_the_same_admission_escalating, the_stays_in)

DATA_DIR = ROOT / "src" / "data"
COHORTS = (("patients.json", "emr.json", "session_seeds.json"),
           ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))
HE = re.compile(r"\b(his|him|himself|he)\b", re.IGNORECASE)
SHE = re.compile(r"\b(her|hers|herself|she)\b", re.IGNORECASE)
AN_INVENTED_DRUG = re.compile(r"denosumabate", re.IGNORECASE)
A_WEEKLY_BISPHOSPHONATE = re.compile(r"alendronate", re.IGNORECASE)
# What a milligram order of an inhaled anticholinergic would be: a thousand times the dose.
TIOTROPIUM_IS_MEASURED_IN = ("mcg", "µg")
NIFEDIPINE_REACHES_AT_MOST = 90.0


@pytest.fixture(scope="module")
def cohorts():
    return [tuple(json.loads((DATA_DIR / name).read_text(encoding="utf-8")) for name in files)
            for files in COHORTS]


def _prose(encounter):
    return [written for written in ((encounter.get("note") or {}).get("note") or {}).values()
            if isinstance(written, str)]


def test_no_stigma_note_is_written_about_the_other_sex(cohorts):
    """A stigma note is about the patient from end to end, so its pronouns are theirs."""
    for patients, _, _ in cohorts:
        for patient in patients:
            written = (patient.get("sociocultural") or {}).get("stigma_sensitivity")
            if not isinstance(written, str):
                continue
            wrong = SHE if patient["sex"] == "M" else HE
            assert not wrong.search(written), f"{patient['mrn_no']}: {written}"


def test_no_record_claims_a_first_visit_over_earlier_ones(cohorts):
    """"First time using this service" cannot stand on a record holding earlier conversations."""
    for patients, _, seeds in cohorts:
        for patient in patients:
            sessions = (seeds.get(patient["mrn_no"]) or {}).get("sessions") or []
            if len(sessions) <= MORE_THAN_ONE_CONVERSATION:
                continue
            for field in ("occupation", "proxy_details", "disposition"):
                written = patient.get(field)
                if isinstance(written, str):
                    assert not A_FIRST_VISIT.search(written), f"{patient['mrn_no']} {field}"


def test_no_problem_list_claims_an_hiv_the_record_screened_out(cohorts):
    """HIV stays on a list only where something other than the list says the patient has it."""
    for patients, emr, seeds in cohorts:
        for patient in patients:
            if not any("hiv" in held.lower() for held in patient["medical_conditions"]):
                continue
            mrn = patient["mrn_no"]
            encounters = emr.get(mrn) or []
            if not the_record_screened_for_hiv_and_found_nothing(encounters):
                continue
            assert the_record_treats_hiv(encounters, seeds.get(mrn) or {}), mrn


# The three clauses the background pass reports rather than cuts, all of which are right as they
# stand: a denial ("no prior history of chronic hypertension"), a laboratory finding ("the lipid
# profile shows dyslipidaemia") and a list of cardiovascular risk factors, which is not a problem
# list. The count is pinned so no fourth slips in behind them.
HOW_MANY_CLAUSES_WANT_A_READING = 3


def test_no_background_names_a_disease_the_record_never_holds(cohorts):
    """The rule is settled: the pass has nothing left to take out of any background.

    The pass itself is the measure, rather than a second reading of the same rule written here: it
    knows that an item naming two illnesses stays while the record holds either of them, and that
    portal hypertension is not the hypertension a problem list means.
    """
    reported = []
    for patients, emr, _ in cohorts:
        for patient in patients:
            encounters = copy.deepcopy(emr.get(patient["mrn_no"]) or [])
            held = the_conditions_the_record_accounts_for(patient, encounters)
            changed, loose = the_backgrounds_settled(encounters, held)
            assert not changed, f"{patient['mrn_no']}: {changed} backgrounds still to prune"
            reported += [f"{patient['mrn_no']} {one}" for one in loose]
    assert len(reported) == HOW_MANY_CLAUSES_WANT_A_READING, f"{len(reported)}: {reported}"


def test_no_note_looks_back_past_a_childs_birth(cohorts):
    """A child cannot recall an episode from before they were born."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            if float(patient.get("age") or 0) >= A_CHILD_IS_UNDER:
                continue
            for encounter in emr.get(patient["mrn_no"]) or ():
                age = the_age_at(patient, encounter)
                for written in _prose(encounter):
                    for match in AN_INTERVAL.finditer(written):
                        assert AN_INTERVAL.search(match.group(0))
                        counted = match.group(1)
                        if not counted:
                            continue
                        years = int(counted) * {"year": 365.25, "month": 30.4, "week": 7.0,
                                                "day": 1.0}[match.group(2).lower()] / 365.25
                        assert years <= age + AS_CLOSE_AS_A_NOTE_GETS_IT, \
                            f"{patient['mrn_no']} aged {age:.2f}: {match.group(0)}"


def test_no_note_prescribes_a_drug_that_does_not_exist(cohorts):
    """"Denosumabate" is a merge of two drug names and is not one of them."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for written in _prose(encounter):
                    assert not AN_INVENTED_DRUG.search(written), mrn
                for order in encounter.get("medications") or ():
                    assert not AN_INVENTED_DRUG.search(order["drug_name"]), mrn


def test_no_failing_kidney_is_given_a_weekly_bisphosphonate(cohorts):
    """A record whose latest eGFR withholds a bisphosphonate does not order one."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            rate = the_filtration_rate_now(encounters)
            if rate is None or rate >= A_BISPHOSPHONATE_IS_WITHHELD_UNDER:
                continue
            for encounter in encounters:
                for order in encounter.get("medications") or ():
                    assert not A_WEEKLY_BISPHOSPHONATE.search(order["drug_name"]), \
                        f"{mrn} at eGFR {rate}"


def test_every_artesunate_dose_is_within_reach_of_the_weight(cohorts):
    """Artesunate is 2.4 mg/kg, or 3 mg/kg under twenty kilograms, so no dose is wildly off it."""
    for patients, emr, _ in cohorts:
        held = {patient["mrn_no"]: patient for patient in patients}
        for mrn, encounters in emr.items():
            if mrn not in held:
                continue
            for encounter in encounters:
                weight = (encounter.get("vitals") or {}).get("weight_kg") or held[mrn]["weight_kg"]
                for order in encounter.get("medications") or ():
                    if "artesunate" not in order["drug_name"].lower() or not weight:
                        continue
                    per_kg = order["dosage"] / weight
                    assert 1.6 <= per_kg <= 4.5, \
                        f"{mrn} E{encounter['metadata']['event_index']}: {per_kg:.1f} mg/kg"


def test_no_inhaled_anticholinergic_is_ordered_in_milligrams(cohorts):
    """Tiotropium is micrograms: a milligram order is a thousandfold overdose."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for order in encounter.get("medications") or ():
                    if "tiotropium" in order["drug_name"].lower():
                        assert order["dosage_unit"] in TIOTROPIUM_IS_MEASURED_IN, mrn
                    if "nifedipine" in order["drug_name"].lower():
                        assert order["dosage"] <= NIFEDIPINE_REACHES_AT_MOST, mrn


def test_no_two_stays_hold_the_same_night(cohorts):
    """A patient is in one bed at a time, unless the second record is the first escalating."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            stays = the_stays_in(encounters)
            for earlier, later in zip(stays, stays[1:]):
                start = abs(days_ago(str(earlier["metadata"]["date_offset"])) or 0)
                nights = earlier.get("length_of_stay_days") or 1
                arrival = abs(days_ago(str(later["metadata"]["date_offset"])) or 0)
                if arrival <= start - nights:
                    continue
                assert it_is_the_same_admission_escalating(earlier, later), \
                    (f"{mrn}: E{earlier['metadata']['event_index']} for {nights} nights, then "
                     f"E{later['metadata']['event_index']} {start - arrival:.0f} days later")


def test_the_settings_a_patient_is_kept_in_are_ordered_by_intensity():
    """The transfer rule reads the setting's position, so the order has to mean something."""
    assert A_BED == ("Inpatient Ward", "ICU / Intensive Care")


def test_no_segment_claims_a_condition_the_record_cannot_account_for(cohorts):
    """A life-threatening presentation names an illness the record holds somewhere."""
    for patients, emr, seeds in cohorts:
        for patient in patients:
            mrn = patient["mrn_no"]
            view = checks.build_record(patient, list(emr.get(mrn) or []), seeds.get(mrn) or {})
            held = [encounter.diagnosis_text for encounter in view.encounters] + list(view.conditions)
            for segment in view.segments:
                if segment.severity != "Life Threatening" or not segment.linked:
                    continue
                assert any(checks.same_condition(segment.condition, one) for one in held), \
                    f"{mrn} {segment.label}: {segment.condition}"
