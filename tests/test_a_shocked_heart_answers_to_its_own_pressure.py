"""A visit recording shock must record a pulse that has answered to it.

Two readings are exempt and each is a different claim. Autonomic failure cannot mount the
reflex rise, so orthostatic hypotension with a calm pulse is the correct picture; and a
child is hypotensive below seventy plus twice her age, so an adult's ninety would call a
normal pressure shock.
"""

import json
import pathlib
import re

import pytest

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}
AN_ADULT_IS_HYPOTENSIVE_UNDER = 90
# Below this age the paediatric threshold applies.
A_CHILD_UNDER = 13
A_PULSE_SHOCK_CANNOT_LEAVE = 100
A_SYSTOLIC = re.compile(r"^\s*(\d{2,3})\s*/")
# A heart whose reflex rise is blocked at its source.
THE_REFLEX_CANNOT_ANSWER = re.compile(r"parkinson|autonomic|dysautonomia", re.I)


def hypotensive_under(age: int | None) -> int:
    """The systolic below which this patient is in shock.

    Args:
        age: The patient's age in years, or `None` when the record does not give one.

    Returns:
        The systolic threshold in mmHg.
    """
    if age is None or age >= A_CHILD_UNDER:
        return AN_ADULT_IS_HYPOTENSIVE_UNDER
    return min(AN_ADULT_IS_HYPOTENSIVE_UNDER, 70 + 2 * age)


def the_shock_a_pulse_has_not_answered(charts: dict, ages: dict) -> list[str]:
    """Every visit recording shock whose pulse has not risen to meet it."""
    unanswered = []
    for mrn, series in charts.items():
        for event in series:
            vitals = event.get("vitals") or {}
            pressure, pulse = vitals.get("BP"), vitals.get("PR")
            if not isinstance(pressure, str) or not isinstance(pulse, (int, float)):
                continue
            seen = A_SYSTOLIC.match(pressure)
            if not seen or int(seen.group(1)) >= hypotensive_under(ages.get(mrn)):
                continue
            if pulse >= A_PULSE_SHOCK_CANNOT_LEAVE:
                continue
            named = " ".join(found["name"]
                             for found in event["metadata"].get("diagnoses") or [])
            if THE_REFLEX_CANNOT_ANSWER.search(named):
                continue
            unanswered.append(f"{mrn} e{event['metadata']['event_index']}: "
                              f"{pressure} with a pulse of {pulse:.0f} -- {named[:40]}")
    return unanswered


def the_ages_in(cohort: str) -> dict:
    """Each patient's age, by MRN."""
    _, records = COHORTS[cohort]
    return {person["mrn_no"]: person.get("age")
            for person in json.loads((DATA_DIR / records).read_text(encoding="utf-8"))}


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_a_shocked_heart_has_answered_to_the_pressure(cohort: str) -> None:
    charts = json.loads((DATA_DIR / COHORTS[cohort][0]).read_text(encoding="utf-8"))
    unanswered = the_shock_a_pulse_has_not_answered(charts, the_ages_in(cohort))
    assert not unanswered, f"{len(unanswered)} visits: " + "; ".join(unanswered[:6])


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_the_arrival_round_holds_the_arrival_pulse(cohort: str) -> None:
    """The chart's first round is the arrival observation, so it cannot read differently."""
    charts = json.loads((DATA_DIR / COHORTS[cohort][0]).read_text(encoding="utf-8"))
    apart = []
    for mrn, series in charts.items():
        for event in series:
            rounds = event.get("observation_chart") or []
            pulse = (event.get("vitals") or {}).get("PR")
            if not rounds or not isinstance(pulse, int):
                continue
            charted = (rounds[0].get("vitals") or {}).get("PR")
            if isinstance(charted, int) and charted != pulse:
                apart.append(f"{mrn} e{event['metadata']['event_index']}: "
                             f"vitals {pulse}, first round {charted}")
    assert not apart, f"{len(apart)} visits: " + "; ".join(apart[:6])


@pytest.mark.parametrize("age,threshold", [
    (None, 90), (40, 90), (13, 90), (12, 94), (9, 88), (5, 80), (1, 72),
])
def test_a_child_is_read_against_a_childs_threshold(age, threshold) -> None:
    assert hypotensive_under(age) == min(90, threshold)


def test_the_guard_reads_a_population() -> None:
    """Shock is common in the corpus, so a silent guard would mean a broken one."""
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    ages = the_ages_in("main")
    read = 0
    for mrn, series in charts.items():
        for event in series:
            pressure = (event.get("vitals") or {}).get("BP")
            seen = A_SYSTOLIC.match(pressure) if isinstance(pressure, str) else None
            if seen and int(seen.group(1)) < hypotensive_under(ages.get(mrn)):
                read += 1
    assert read > 200, f"only {read} visits record a shock pressure"
