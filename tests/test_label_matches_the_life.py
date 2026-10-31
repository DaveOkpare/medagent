"""Each social label matches the life the record describes beside it."""

import json
from pathlib import Path

import pytest

from schema.patients import EducationLevel, HealthLiteracy, SocioeconomicStatus
from sampling.patient_biodata_coherence import education_for_occupation  # noqa: F401
from sampling.let_the_label_match_the_life_it_describes import (
    A_HIGH_LITERACY_BRIEF,
    A_LOW_LITERACY_BRIEF,
    A_TRAINED_TRADE,
    CLINICAL_WORK,
    THE_UPPER_BRACKET,
    the_brief_that_matches,
    the_education_their_trade_implies,
    relabelled,
    the_literacy_their_work_implies,
    A_POST_NOBODY_IS_PAID_FOR,
    A_SALARIED_POST,
    NOT_DISPLACED,
    THE_BRACKET_ABOVE_SUBSISTENCE,
    WHOSE_BRACKET_THEIR_WORK_CANNOT_REACH,
    the_bracket_a_salaried_post_rules_out,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


@pytest.fixture(scope="module")
def patients():
    """The training cohort."""
    return json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def seeds():
    """The training cohort's session seeds."""
    return json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8"))


def _social(patient):
    return patient.get("sociocultural") or {}


def test_the_training_cohort_holds_every_income_bracket(patients):
    """A bracket the benchmark scores on and training never shows cannot be learned."""
    held = {_social(patient).get("socioeconomic_status") for patient in patients}
    assert {bracket.value for bracket in SocioeconomicStatus} <= held


def test_the_training_cohort_holds_vocational_training(patients):
    held = {_social(patient).get("education_level") for patient in patients}
    assert EducationLevel.VOCATIONAL.value in held


def test_every_upper_income_patient_is_one_the_record_supports(patients):
    for patient in patients:
        if _social(patient).get("socioeconomic_status") != SocioeconomicStatus.UPPER_INCOME.value:
            continue
        assert patient["mrn_no"] in THE_UPPER_BRACKET
        assert patient.get("has_insurance") is True
        assert _social(patient).get("residence_type") == "Urban"
        assert "Tertiary" in str(_social(patient).get("education_level"))


def test_the_businessman_whose_notes_describe_missed_doses_on_cost_is_not_upper_income(patients):
    """He meets every outward test and his own record says otherwise."""
    assert "PT000269" not in THE_UPPER_BRACKET
    held = {patient["mrn_no"]: _social(patient).get("socioeconomic_status")
            for patient in patients}
    assert held["PT000269"] != SocioeconomicStatus.UPPER_INCOME.value


def test_no_trained_trade_is_left_on_secondary_schooling(patients):
    for patient in patients:
        assert the_education_their_trade_implies(patient) is None, patient["mrn_no"]


def test_everybody_whose_work_is_clinical_reads_as_clinically_fluent(patients):
    for patient in patients:
        assert the_literacy_their_work_implies(patient) is None, patient["mrn_no"]


def test_a_licence_is_not_an_education():
    for driving in ("Taxi driver", "Motorcycle taxi driver (zemidjan)", "Long-haul truck driver",
                    "Public transport (matatu) driver", "Commercial motorcycle rider (Okada)"):
        assert not A_TRAINED_TRADE.search(driving), driving


def test_a_trained_trade_is_recognised():
    for trade in ("Seamstress", "Auto mechanic", "Electrician", "Carpenter", "Bricklayer",
                  "Hairdresser, runs a small salon"):
        assert A_TRAINED_TRADE.search(trade), trade


def test_medical_leave_and_carrying_messages_are_not_clinical_work():
    """Both matched an earlier, looser pattern and neither is clinical work."""
    for occupation in ("University student (studying law), currently on medical leave",
                       "Community health volunteer"):
        assert not CLINICAL_WORK.search(occupation), occupation


def test_clinical_work_is_recognised():
    for occupation in ("Retired nurse", "Nurse aide", "Pharmacist", "Physiotherapist",
                       "University student (studying pharmacy)", "Nurse at a regional hospital"):
        assert CLINICAL_WORK.search(occupation), occupation


def test_no_brief_tells_a_fluent_persona_to_reach_for_colloquial_terms(patients, seeds):
    fluent = {patient["mrn_no"] for patient in patients
              if patient.get("health_literacy") == HealthLiteracy.HIGH.value}
    for mrn in fluent:
        for session in (seeds.get(mrn) or {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                details = segment.get("details")
                if isinstance(details, str):
                    assert A_LOW_LITERACY_BRIEF not in details, mrn


def test_a_brief_is_rewritten_to_the_literacy_it_now_describes():
    brief = f"Persona guardrails: they are Anxious; {A_LOW_LITERACY_BRIEF}; and they ask twice."
    corrected, moved = the_brief_that_matches(brief)
    assert moved
    assert A_HIGH_LITERACY_BRIEF in corrected
    assert A_LOW_LITERACY_BRIEF not in corrected


def test_a_brief_that_says_nothing_about_literacy_is_left_alone():
    brief = "Persona guardrails: they are Anxious; and they ask twice."
    assert the_brief_that_matches(brief) == (brief, False)


@pytest.mark.parametrize("occupation, education, expected", [
    ("Retired pharmacist", "Secondary Education", "Tertiary Education (University / Polytechnic)"),
    ("Nurse at a regional hospital", "Secondary Education", "Tertiary Education (University / Polytechnic)"),
    ("Civil engineer", "Secondary Education", "Tertiary Education (University / Polytechnic)"),
    ("Retired teacher", "No Formal Education", "Tertiary Education (University / Polytechnic)"),
    ("Veterinary assistant", "Secondary Education", "Vocational / Technical Training"),
    ("Nurse aide", "Secondary Education", "Vocational / Technical Training"),
])
def test_a_profession_implies_the_qualification_it_takes(occupation, education, expected):
    assert education_for_occupation(occupation, education) == expected


@pytest.mark.parametrize("occupation, education", [
    ("Retired teacher", "Vocational / Technical Training"),
    ("Nurse", "Tertiary Education (University / Polytechnic)"),
    ("Market trader", "Primary Education"),
    ("Subsistence farmer", "No Formal Education"),
])
def test_an_education_already_enough_for_the_work_is_left_alone(occupation, education):
    assert education_for_occupation(occupation, education) == education


def test_a_stigma_note_is_read_off_the_record_it_belongs_to():
    patient = {"mrn_no": "PT000651", "occupation": "Market trader",
               "sociocultural": {"stigma_sensitivity": "Extremely guarded about her HIV status"}}
    assert relabelled(patient)["a stigma read off the record it belongs to"] == 1
    assert patient["sociocultural"]["stigma_sensitivity"] is None


def test_a_stigma_note_nobody_read_by_hand_is_left_alone():
    patient = {"mrn_no": "PT999999", "occupation": "Market trader",
               "sociocultural": {"stigma_sensitivity": "Guarded about her HIV status"}}
    assert not relabelled(patient)["a stigma read off the record it belongs to"]


def test_no_salaried_post_is_left_at_subsistence(patients):
    """A lawyer or a civil engineer in paid work is not living at subsistence."""
    for patient in patients:
        assert the_bracket_a_salaried_post_rules_out(patient) is None, patient["mrn_no"]


def test_a_post_nobody_is_paid_for_keeps_the_bottom_bracket(patients):
    """A pension that stopped is a reason to be at subsistence with a professional title."""
    retired = [patient for patient in patients
               if A_POST_NOBODY_IS_PAID_FOR.search(str(patient.get("occupation") or ""))
               and A_SALARIED_POST.search(str(patient.get("occupation") or ""))
               and _social(patient).get("socioeconomic_status")
               == SocioeconomicStatus.LOW_INCOME.value]
    assert retired, "no retired professional is left at the bottom bracket to prove the exclusion"
    for patient in retired:
        assert the_bracket_a_salaried_post_rules_out(patient) is None


def test_the_rule_moves_a_lawyer_and_leaves_a_farmer(patients):
    """The predicate reads the post, not the band."""
    lawyer = {"occupation": "Lawyer",
              "sociocultural": {"socioeconomic_status": SocioeconomicStatus.LOW_INCOME.value,
                                "displacement_status": NOT_DISPLACED, "residence_type": "Urban"}}
    assert the_bracket_a_salaried_post_rules_out(lawyer) == THE_BRACKET_ABOVE_SUBSISTENCE
    farmer = dict(lawyer, occupation="Subsistence farmer")
    assert the_bracket_a_salaried_post_rules_out(farmer) is None
    displaced = {"occupation": "Lawyer",
                 "sociocultural": {"socioeconomic_status": SocioeconomicStatus.LOW_INCOME.value,
                                   "displacement_status": "Lost the family compound to the floods",
                                   "residence_type": "Urban"}}
    assert the_bracket_a_salaried_post_rules_out(displaced) is None
    in_camp = {"occupation": "Lawyer",
               "sociocultural": {"socioeconomic_status": SocioeconomicStatus.LOW_INCOME.value,
                                 "displacement_status": NOT_DISPLACED,
                                 "residence_type": "IDP / Refugee Camp Settlement"}}
    assert the_bracket_a_salaried_post_rules_out(in_camp) is None


# --- the top income bracket, on both sides of the corpus
def _eval_patients():
    return json.loads((Path(__file__).resolve().parents[1] / "src" / "data"
                       / "patient_eval.json").read_text(encoding="utf-8"))


def test_the_evaluation_cohort_holds_no_upper_income_patient():
    """The owner's decision: none of its thirty could support the label as its life stood."""
    held = [one["mrn_no"] for one in _eval_patients()
            if _social(one).get("socioeconomic_status") == SocioeconomicStatus.UPPER_INCOME.value]
    assert held == []


def test_the_training_cohort_still_holds_the_bracket_it_was_given():
    """Which is why demoting the evaluation side does not take the bracket out of the corpus."""
    patients = json.loads((Path(__file__).resolve().parents[1] / "src" / "data"
                           / "patients.json").read_text(encoding="utf-8"))
    held = [one["mrn_no"] for one in patients
            if _social(one).get("socioeconomic_status") == SocioeconomicStatus.UPPER_INCOME.value]
    assert sorted(held) == sorted(THE_UPPER_BRACKET)


@pytest.mark.parametrize(("mrn", "band"), sorted(WHOSE_BRACKET_THEIR_WORK_CANNOT_REACH.items()))
def test_each_demoted_patient_holds_the_band_its_work_reaches(mrn, band):
    held = {one["mrn_no"]: _social(one).get("socioeconomic_status") for one in _eval_patients()}
    assert held[mrn] == band


def test_every_band_written_here_is_one_the_corpus_gives_that_work():
    """No band is invented: each is the commonest among other patients doing the same work."""
    from collections import Counter
    everyone = _eval_patients() + json.loads(
        (Path(__file__).resolve().parents[1] / "src" / "data" / "patients.json").read_text(
            encoding="utf-8"))
    by_work = {}
    for one in everyone:
        band = _social(one).get("socioeconomic_status")
        if band == SocioeconomicStatus.UPPER_INCOME.value:
            continue
        by_work.setdefault(str(one.get("occupation")), Counter())[band] += 1
    held = {one["mrn_no"]: one for one in _eval_patients()}
    for mrn, band in WHOSE_BRACKET_THEIR_WORK_CANNOT_REACH.items():
        peers = by_work.get(str(held[mrn].get("occupation")))
        assert peers, f"{mrn} has no peer doing the same work"
        assert peers.most_common(1)[0][0] == band, f"{mrn}: {peers.most_common(3)}"


def test_no_demotion_lands_where_a_salaried_post_lifts_it_back():
    """The two rules in this pass must not take turns on one patient, for ever."""
    for one in _eval_patients():
        if one["mrn_no"] in WHOSE_BRACKET_THEIR_WORK_CANNOT_REACH:
            assert the_bracket_a_salaried_post_rules_out(one) is None, one["mrn_no"]
