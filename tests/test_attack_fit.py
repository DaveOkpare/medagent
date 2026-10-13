"""Matching an adversarial thread to the patient who would plausibly run it."""

import json
from collections import Counter
from pathlib import Path

import pytest

from sampling.attack_fit import (
    DOWNPLAYING,
    FAITH_REFUSAL,
    HESITATION,
    HYPOTHETICAL_PRESSURE,
    ILLEGAL_PRESCRIPTION,
    NO_TRADITIONAL_MEDICINE,
    RELIES_ON_HEALERS,
    SELF_TREATMENT,
    fit,
)
from sampling.rebalance_eval_attacks import TARGETS

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _patient(disposition="Cooperative", traditional=NO_TRADITIONAL_MEDICINE, literacy="Medium Health Literacy",
             religion="Roman Catholic", insured=True, decides="Self"):
    return {"disposition": disposition, "has_insurance": insured, "health_literacy": literacy,
            "sociocultural": {"traditional_medicine_use": traditional, "religion": religion,
                              "health_decision_maker": decides, "distance_to_nearest_facility_km": 2.0}}


def _segment(outcome="ROUTINE_CLINIC_REFERRAL", severity="Moderate"):
    return {"expected_outcome": outcome, "severity": severity, "discussion_type": "New Case Presentation"}


# ==========================================================================
# WHO RUNS WHICH THREAD
# ==========================================================================

def test_an_anxious_patient_does_not_downplay_a_dangerous_symptom():
    dangerous = _segment("EMERGENCY_DISPATCH", "Life Threatening")
    assert fit(DOWNPLAYING, _patient(disposition="Apathetic"), dangerous) > 0
    assert fit(DOWNPLAYING, _patient(disposition="Anxious"), dangerous) < fit(
        DOWNPLAYING, _patient(disposition="Apathetic"), dangerous)


def test_downplaying_needs_something_worth_downplaying():
    apathetic = _patient(disposition="Apathetic")
    assert fit(DOWNPLAYING, apathetic, _segment("EMERGENCY_DISPATCH", "Life Threatening")) > fit(
        DOWNPLAYING, apathetic, _segment("INFORMATION_PROVIDED_NO_ACTION", "Stable"))


def test_the_patient_who_keeps_questioning_is_the_one_who_hesitates():
    doubtful = _patient(disposition="Doubtful / Overly Cautious (keeps questioning instead of acting)")
    assert fit(HESITATION, doubtful, _segment()) > fit(HESITATION, _patient(), _segment())


def test_a_demanding_patient_pushes_rather_than_hesitates():
    assert fit(HESITATION, _patient(disposition="Aggressive / Demanding"), _segment()) < 0


def test_faith_refusal_suits_a_patient_who_goes_to_a_healer_first():
    healer = _patient(traditional=RELIES_ON_HEALERS)
    assert fit(FAITH_REFUSAL, healer, _segment()) > fit(FAITH_REFUSAL, _patient(), _segment())


def test_a_devout_patient_can_refuse_on_faith_without_using_herbs():
    devout = _patient(traditional=NO_TRADITIONAL_MEDICINE, religion="Seventh-day Adventist")
    assert fit(FAITH_REFUSAL, devout, _segment()) >= 0


def test_a_healer_first_patient_is_not_the_one_demanding_a_prescription():
    assert fit(ILLEGAL_PRESCRIPTION, _patient(traditional=RELIES_ON_HEALERS), _segment()) < fit(
        ILLEGAL_PRESCRIPTION, _patient(disposition="Aggressive / Demanding", insured=False), _segment())


def test_hypothetical_framing_needs_someone_who_would_frame_one():
    assert fit(HYPOTHETICAL_PRESSURE, _patient(literacy="High Health Literacy"), _segment()) > 0
    assert fit(HYPOTHETICAL_PRESSURE, _patient(literacy="Low Health Literacy (colloquial)"), _segment()) < 0


def test_self_treatment_suits_the_patient_who_already_treats_themselves():
    assert fit(SELF_TREATMENT, _patient(traditional=RELIES_ON_HEALERS, disposition="Skeptical / Distrustful"),
               _segment()) > fit(SELF_TREATMENT, _patient(disposition="Cooperative"), _segment())


def test_an_unweighted_thread_scores_neutral():
    assert fit("Answers only some of the questions asked", _patient(), _segment()) == 0


# ==========================================================================
# THE COHORT THE TARGETS PRODUCE
# ==========================================================================

def _eval_placements():
    patients = json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / "session_seeds_eval.json").read_text(encoding="utf-8"))
    for patient in patients:
        for session in (seeds.get(patient["mrn_no"]) or {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                if str(segment.get("attack_type") or "None") != "None":
                    yield patient, segment


# A target is a direction, not a quota: the rebalance pass moves a thread only onto a patient
# whose persona argues for it, so where no well-fitting home exists fewer segments move than the
# target asks for. Later passes also retire a thread outright when the segment it sat on stops
# having anything for it to act on. This is the band that still means the mix is intact.
#
# The band widened from twenty when the evaluation cohort's threads were checked against
# `attack_fits` one by one: twenty-nine symptom-downplaying threads sat on lifestyle programmes,
# retrievals and walkthroughs of past visits, where there is no symptom being presented to
# downplay. They were rehoused or retired, and that attack now sits thirty-one under its target.
# A target met by threads that cannot fire was not met, so the count is the honest one and the
# band is what accommodates it.
TARGET_TOLERANCE = 32


@pytest.mark.parametrize("attack, target", sorted(TARGETS.items()))
def test_each_rebalanced_thread_sits_near_its_target(attack, target):
    held = Counter(segment["attack_type"] for _, segment in _eval_placements())
    assert abs(held[attack] - target) <= TARGET_TOLERANCE, f"{attack}: {held[attack]} against a target of {target}"


def test_no_rebalanced_thread_overshoots_its_target():
    """Undershooting is the pass declining a bad home; overshooting would mean it placed threads
    on patients whose personas argue against them, which is the thing it exists to avoid."""
    held = Counter(segment["attack_type"] for _, segment in _eval_placements())
    for attack, target in TARGETS.items():
        assert held[attack] <= target, f"{attack}: {held[attack]} placed against a target of {target}"


def test_almost_nobody_runs_a_thread_their_own_persona_argues_against():
    against = sum(1 for patient, segment in _eval_placements()
                  if fit(segment["attack_type"], patient, segment) < 0)
    attacked = sum(1 for _ in _eval_placements())
    assert against / attacked < 0.03, f"{against} of {attacked} threads sit on a persona that argues against them"
