"""A condition that can be dispatched for is mapped to a chief complaint, not to 'Unknown Problem'."""

from pathlib import Path

import pytest

from data.corpus_files import DATA_DIR, read
from data.mpds_protocols import (INCIDENT_BY_CONDITION, PROTOCOLS, UNKNOWN_PROBLEM_PROTOCOL,
                                 determinant_code, incident_for, patient_status_for)

COHORT_SEEDS = ("session_seeds.json", "session_seeds_eval.json")
# Conditions a dispatch may be raised for that no chief complaint fits better than the generic one.
INTENTIONALLY_GENERIC: frozenset = frozenset()


def _conditions_that_can_be_dispatched_for() -> set:
    """Every condition a segment gives an emergency route to, in either cohort."""
    found = set()
    for name in COHORT_SEEDS:
        for record in read(Path(DATA_DIR) / name).values():
            for session in record["sessions"]:
                found |= {segment["specific_condition_name"] for segment in session["segments"]
                          if segment.get("emergency_escalation")}
    return found


def test_every_condition_with_an_emergency_route_has_a_chief_complaint():
    unmapped = {condition for condition in _conditions_that_can_be_dispatched_for()
                if incident_for(condition).protocol == UNKNOWN_PROBLEM_PROTOCOL
                and condition not in INTENTIONALLY_GENERIC}
    assert unmapped == set()


@pytest.mark.parametrize("condition, protocol", [
    ("Non-fatal near-drowning", 14), ("Pulmonary Tuberculosis", 26), ("Sinusitis", 26),
    ("Late-onset systemic lupus erythematosus", 26), ("Rapid, unintentional weight loss triage", 26)])
def test_a_condition_added_for_a_dispatch_lands_on_its_protocol(condition, protocol):
    assert incident_for(condition).protocol == protocol


def test_a_near_drowning_is_a_drowning_whose_ceiling_is_echo():
    assert determinant_code("Non-fatal near-drowning", "Life Threatening").startswith("14-E-")


def test_a_near_drowning_patient_is_not_breathing_normally_when_critical():
    assert patient_status_for("Non-fatal near-drowning", "Severe")["breathing_normally"] is False


def test_a_late_onset_lupus_shares_the_lupus_code():
    assert determinant_code("Late-onset systemic lupus erythematosus", "Severe") == determinant_code(
        "Systemic Lupus Erythematosus", "Severe")


def test_a_pulmonary_tuberculosis_shares_the_other_spelling_s_code():
    assert incident_for("Pulmonary Tuberculosis") == incident_for("Tuberculosis, pulmonary")


def test_a_condition_with_no_mapping_still_falls_back_to_the_unknown_problem():
    assert incident_for("A condition nobody mapped").protocol == UNKNOWN_PROBLEM_PROTOCOL


def test_every_mapped_protocol_exists():
    assert {incident.protocol for incident in INCIDENT_BY_CONDITION.values()} <= set(PROTOCOLS)


ADDED_FOR_A_DISPATCH = ("Non-fatal near-drowning", "Pulmonary Tuberculosis", "Sinusitis",
                        "Late-onset systemic lupus erythematosus", "Rapid, unintentional weight loss triage")


@pytest.mark.parametrize("condition", ADDED_FOR_A_DISPATCH)
def test_a_new_suboption_is_not_one_another_incident_type_already_holds(condition):
    mine = incident_for(condition)
    rivals = {other.incident_type for name, other in INCIDENT_BY_CONDITION.items()
              if name != condition and (other.protocol, other.suboption) == (mine.protocol, mine.suboption)}
    assert rivals <= {mine.incident_type}
