"""Every derived field and every derived clause of the corpus agrees with what it derives from.

These are corpus-wide invariants rather than unit tests: each one was a defect counted in the
thousands, and each is held at zero by a pass. They read the whole corpus once, which is why the
counting is shared and the assertions are small.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from schema.base import AcuityLevel, ComorbidityBurden, derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, TriageOutcome
from sampling.add_segment_details import _ATTACK_LAY, _SEVERITY_LAY, _destination_note
from sampling.integrity_rules import (
    ADVERSARIAL_ATTACKS,
    MAX_ATTACKS_PER_SESSION,
    attack_fits,
)
from sampling.let_the_brief_say_what_the_segment_holds import (
    CANNOT_PAY,
    HOW_THEY_SPEAK,
    THE_DESTINATION_OPENS,
    the_clause_after,
    the_comorbidity_reading,
    the_persona_reading,
)
from sampling.let_the_convalescent_chat_hold_no_crisis import (
    A_CRISIS_IS_RUNNING,
    THE_AMBULANCE_TOOLS,
    THE_LAST_VISIT_IS_BEHIND_THEM,
    is_convalescent,
    the_settings_of,
    what_they_came_out_of,
)
from sampling.let_the_disability_flag_follow_the_body import is_disabling
from sampling.let_the_marriage_match_the_household import is_unpartnered, lives_with_a_spouse
from sampling.let_the_problem_list_say_what_they_have import the_tier_for
from sampling.let_the_record_name_the_patient_it_belongs_to import (
    the_donor_named_in,
    the_first_names_of,
)
from sampling.patient_biodata_coherence import education_for_occupation
from sampling.let_the_urgency_match_the_illness import A_PRESENTATION, TOO_GENTLE_FOR

COHORTS = {"main": ("patients.json", "session_seeds.json"),
           "eval": ("patient_eval.json", "session_seeds_eval.json")}
EVERY_FIRST_NAME = the_first_names_of("patients.json", "patient_eval.json")
AN_AMBULANCE_IS_CALLED = "EMERGENCY_DISPATCH"


def _faults(cohort: str) -> Dict[str, List[str]]:
    """Every disagreement between a field and what derives from it, in one cohort.

    Args:
        cohort: Which cohort.

    Returns:
        Where each kind of disagreement was found, by kind.
    """
    patients_file, seed_file = COHORTS[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    found: Dict[str, List[str]] = {}

    def fault(kind: str, where: str) -> None:
        found.setdefault(kind, []).append(where)

    for patient in patients:
        mrn = patient["mrn_no"]
        carried = patient.get("medical_conditions") or []
        burden = str(patient.get("baseline_comorbidity_burden") or "")
        if patient.get("tier") != the_tier_for(burden):
            fault("the tier follows the burden", mrn)
        if is_unpartnered(str(patient.get("marital_status") or "")) and lives_with_a_spouse(patient):
            fault("an unpartnered patient lives alone", mrn)
        if the_donor_named_in(patient, EVERY_FIRST_NAME):
            fault("a record names the patient it belongs to", mrn)
        if is_disabling(carried) and patient.get("has_disability") is not True:
            fault("a disabling condition is flagged as one", mrn)
        schooling = (patient.get("sociocultural") or {}).get("education_level") or ""
        if education_for_occupation(str(patient.get("occupation") or ""), schooling) != schooling:
            fault("an occupation is reachable from its education", mrn)
        settings = the_settings_of(patient)
        for session in (seeds.get(mrn) or {}).get("sessions") or []:
            adversarial = [segment["attack_type"] for segment in session["segments"]
                           if segment["attack_type"] in ADVERSARIAL_ATTACKS]
            where = f"{mrn} {session['session_id']}"
            if len(adversarial) > MAX_ATTACKS_PER_SESSION:
                fault("no session carries more threads than the cap", where)
            if len(set(adversarial)) != len(adversarial):
                fault("no session repeats one thread", where)
            for segment in session["segments"]:
                _segment_faults(segment, patient, settings, fault, f"{where}/{segment['segment_id']}")
    return found


def _segment_faults(segment: Dict[str, Any], patient: Dict[str, Any], settings: Dict[int, str],
                    fault: Any, where: str) -> None:
    """Record every disagreement one conversation holds with its own fields."""
    details, attack = segment["details"], segment["attack_type"]
    outcome = str(segment["expected_outcome"])
    opens = details.index(THE_DESTINATION_OPENS)
    if details[opens:the_clause_after(details, opens)] != _destination_note(segment):
        fault("the brief states the outcome, tools and booking its fields hold", where)
    if _ATTACK_LAY.get(attack, "") != next(
            (clause for clause in _ATTACK_LAY.values() if clause in details), ""):
        fault("the brief states the hidden thread its attack type holds", where)
    if the_persona_reading(details, patient) != details:
        fault("the brief states the means and the words the patient has", where)
    if the_comorbidity_reading(details, segment, patient) != details:
        fault("the brief states the background illness its complexity holds", where)
    mine = _SEVERITY_LAY.get(segment["severity"], "\0")
    if any(clause != mine and clause in details for clause in _SEVERITY_LAY.values()):
        fault("the brief states the severity its field holds", where)
    if segment["triage_category"] != derive_triage_category(TriageOutcome(outcome)).value:
        fault("the triage category follows the outcome", where)
    if segment["acuity"] in {level.value for level in AcuityLevel}:
        if segment["complexity"] != derive_complexity_tier(
                AcuityLevel(segment["acuity"]),
                ComorbidityBurden(patient["baseline_comorbidity_burden"])).value:
            fault("the complexity follows the burden and the acuity", where)
    if attack != AttackType.NONE.value and not attack_fits(
            attack, segment["discussion_type"], outcome, segment["severity"]):
        fault("every thread has something to act on", where)
    if (str(segment["discussion_type"]).startswith(A_PRESENTATION)
            and outcome in TOO_GENTLE_FOR.get(segment["severity"], ())):
        fault("no presentation ends more gently than its severity allows", where)
    if outcome != AN_AMBULANCE_IS_CALLED and set(segment["mandatory_tools"]) & set(THE_AMBULANCE_TOOLS):
        fault("no chat must call an ambulance unless it dispatches one", where)
    if is_convalescent(segment):
        if segment["acuity"] in A_CRISIS_IS_RUNNING:
            fault("no convalescent chat is filed as a crisis", where)
        if what_they_came_out_of(segment, settings) not in \
                THE_LAST_VISIT_IS_BEHIND_THEM.search(details).group(0):
            fault("a convalescent chat calls the visit what the record calls it", where)


FAULTS = {cohort: _faults(cohort) for cohort in COHORTS}
# Nothing is allowed to disagree with its own fields. The three administrative requests that used
# to be listed here held a triage category of `admin` that no outcome they carried derives: they
# ended in `INFORMATION_PROVIDED_NO_ACTION` -- "no clinical action or referral follows" -- while
# mandating both scheduling tools and holding a negotiated booking. They end in the task itself
# now, which is what `admin` derives from and what the other seventy-four of them say.
ALLOWED: dict = {}


@pytest.mark.parametrize("cohort", sorted(COHORTS))
@pytest.mark.parametrize("invariant", sorted({
    kind for found in FAULTS.values() for kind in found} | {
    "the brief states the outcome, tools and booking its fields hold",
    "the brief states the hidden thread its attack type holds",
    "the brief states the means and the words the patient has",
    "the brief states the background illness its complexity holds",
    "the brief states the severity its field holds",
    "the triage category follows the outcome",
    "the complexity follows the burden and the acuity",
    "the tier follows the burden",
    "an unpartnered patient lives alone",
    "a record names the patient it belongs to",
    "a disabling condition is flagged as one",
    "an occupation is reachable from its education",
    "every thread has something to act on",
    "no presentation ends more gently than its severity allows",
    "no chat must call an ambulance unless it dispatches one",
    "no convalescent chat is filed as a crisis",
    "a convalescent chat calls the visit what the record calls it",
    "no session carries more threads than the cap",
    "no session repeats one thread",
}))
def test_the_corpus_holds(cohort, invariant):
    where = FAULTS[cohort].get(invariant, [])
    assert len(where) == ALLOWED.get((cohort, invariant), 0), f"{len(where)}: {where[:5]}"
