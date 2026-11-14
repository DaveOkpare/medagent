"""A stay's pulse, breathing and warning score answer to the pressure they compensate for.

Three invariants over the observation charts and the arrival vitals. Each exempts the
readings that are a different claim rather than a breach: a cause that depresses the
breathing, autonomic failure where the low pressure brings no hypoperfusion, and a chart whose
pressure never recovers at all.

A fourth was written and removed. "A round scoring a slower pulse cannot score higher
overall" is unsound, because the score aggregates six signs and any one of them may move
against the rest: PT000089's pulse falls from 129 to 95 while its breathing rises, and the
score goes up. The score's own invariant is that it answers to the figures beside it, which
is what the passes maintain by moving it a band at a time.
"""

import pathlib
import re

import pytest

from data.corpus_files import read

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}
A_SYSTOLIC = re.compile(r"^\s*(\d{2,3})\s*/")
A_CHILD_UNDER = 13
AN_ADULT_IS_HYPOTENSIVE_UNDER = 90
# The two rates the corpus writes as templates, one for shock and one for everything else.
THE_TEMPLATE_READS = 18
# A fall this steep between consecutive rounds is two conventions meeting, not a response --
# unless the pressure rose far enough in the same interval to have caused it. Of the 67 cliffs
# this class was measured at, the pressure rose by a median of 8 mmHg alongside and by 15 or
# more in only three, which is what separates a fluid bolus working from a series that simply
# changes convention between its first round and its second.
WHAT_A_CLIFF_READS_BPM = 25
WHAT_WOULD_HAVE_CAUSED_IT_MMHG = 15
RECOVERED_TO = 100
WHAT_A_CLIMB_READS_BPM = 5
ALREADY_COMPENSATING = 100
BREATHING_IS_DEPRESSED_BY = re.compile(
    r"opioid|opiate|heroin|morphine overdose|poisoning|overdose|myxoedema|myxedema|"
    r"hypothyroid|raised intracranial|brain(?:stem)? |coma|sedat|anaesthe|respiratory depress|"
    r"organophosphate|benzodiazepine|barbiturate", re.I)
NOTHING_IS_DRIVING_THE_BREATHING = re.compile(r"parkinson|autonomic|dysautonomia", re.I)


def hypotensive_under(age: int | None) -> int:
    """The systolic below which this patient is in shock."""
    if age is None or age >= A_CHILD_UNDER:
        return AN_ADULT_IS_HYPOTENSIVE_UNDER
    return min(AN_ADULT_IS_HYPOTENSIVE_UNDER, 70 + 2 * age)


def the_ages_in(cohort: str) -> dict:
    """Each patient's age, by MRN."""
    return {person["mrn_no"]: person.get("age") for person in
            read(DATA_DIR / COHORTS[cohort][1])}


def the_charts_in(cohort: str) -> dict:
    """The cohort's encounters, by MRN."""
    return read(DATA_DIR / COHORTS[cohort][0])


def named_in(event: dict) -> str:
    """Everything the visit is coded as."""
    return " ".join(found["name"] for found in event["metadata"].get("diagnoses") or [])


def the_pressures_and_pulses(event: dict) -> list:
    """Each charted round's systolic and pulse."""
    charted = []
    for taken in event.get("observation_chart") or []:
        vitals = taken.get("vitals") or {}
        pulse, pressure = vitals.get("PR"), vitals.get("BP")
        seen = A_SYSTOLIC.match(pressure) if isinstance(pressure, str) else None
        if isinstance(pulse, int) and seen:
            charted.append((int(seen.group(1)), pulse))
    return charted


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_a_shocked_patient_breathes_above_the_template(cohort: str) -> None:
    ages = the_ages_in(cohort)
    unmoved = []
    for mrn, series in the_charts_in(cohort).items():
        for event in series:
            vitals = event.get("vitals") or {}
            pressure, rate = vitals.get("BP"), vitals.get("RR")
            seen = A_SYSTOLIC.match(pressure) if isinstance(pressure, str) else None
            if not seen or not isinstance(rate, (int, float)):
                continue
            if int(seen.group(1)) >= hypotensive_under(ages.get(mrn)) or rate > THE_TEMPLATE_READS:
                continue
            named = named_in(event)
            if BREATHING_IS_DEPRESSED_BY.search(named) or \
                    NOTHING_IS_DRIVING_THE_BREATHING.search(named):
                continue
            unmoved.append(f"{mrn} e{event['metadata']['event_index']}: "
                           f"{pressure} breathing {rate:.0f} -- {named[:36]}")
    assert not unmoved, f"{len(unmoved)} arrivals: " + "; ".join(unmoved[:6])


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_a_stays_pulse_falls_without_a_cliff(cohort: str) -> None:
    ages = the_ages_in(cohort)
    broken = []
    for mrn, series in the_charts_in(cohort).items():
        for event in series:
            charted = the_pressures_and_pulses(event)
            if len(charted) < 3 or charted[0][0] >= hypotensive_under(ages.get(mrn)):
                continue
            for before, after in zip(charted, charted[1:]):
                fell = before[1] - after[1]
                rose = after[0] - before[0]
                if fell >= WHAT_A_CLIFF_READS_BPM and rose < WHAT_WOULD_HAVE_CAUSED_IT_MMHG:
                    broken.append(f"{mrn} e{event['metadata']['event_index']}: "
                                  f"a fall of {fell} with the pressure up only {rose}")
                    break
    assert not broken, f"{len(broken)} stays: " + "; ".join(broken[:6])


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_a_compensating_pulse_does_not_climb_out_of_shock(cohort: str) -> None:
    ages = the_ages_in(cohort)
    climbed = []
    for mrn, series in the_charts_in(cohort).items():
        for event in series:
            charted = the_pressures_and_pulses(event)
            if len(charted) < 3 or charted[0][0] >= hypotensive_under(ages.get(mrn)):
                continue
            if charted[0][1] < ALREADY_COMPENSATING:
                continue
            after = [pulse for systolic, pulse in charted[1:] if systolic >= RECOVERED_TO]
            if after and max(after) - charted[0][1] >= WHAT_A_CLIMB_READS_BPM:
                climbed.append(f"{mrn} e{event['metadata']['event_index']}: "
                               f"{charted[0][1]} on arrival, {max(after)} once recovered")
    assert not climbed, f"{len(climbed)} stays: " + "; ".join(climbed[:6])


def a_stay(series, age=40):
    """One record holding a single charted stay, for reading a rule against."""
    return {"PT000000": [{
        "metadata": {"event_index": 1, "diagnoses": []},
        "vitals": {"BP": f"{series[0][0]}/50", "PR": series[0][1], "RR": 24},
        "observation_chart": [{"vitals": {"BP": f"{systolic}/50", "PR": pulse}}
                              for systolic, pulse in series]}]}, {"PT000000": age}


def the_cliffs_in(series):
    """Which stays of a one-stay record read as a cliff."""
    charts, ages = a_stay(series)
    broken = []
    for mrn, encounters in charts.items():
        for event in encounters:
            charted = the_pressures_and_pulses(event)
            if len(charted) < 3 or charted[0][0] >= hypotensive_under(ages.get(mrn)):
                continue
            for before, after in zip(charted, charted[1:]):
                if (before[1] - after[1] >= WHAT_A_CLIFF_READS_BPM
                        and after[0] - before[0] < WHAT_WOULD_HAVE_CAUSED_IT_MMHG):
                    broken.append(mrn)
                    break
    return broken


def test_a_fall_the_pressure_explains_is_not_a_cliff() -> None:
    """PT001233's shape: a bolus takes the pressure up nineteen and the pulse down thirty-five."""
    assert not the_cliffs_in([(81, 135), (100, 100), (110, 81), (112, 78)])


def test_a_fall_the_pressure_does_not_explain_is_a_cliff() -> None:
    """EV000209's shape before the rebuild: forty-seven beats for ten millimetres."""
    assert the_cliffs_in([(80, 142), (90, 95), (100, 92), (110, 88)])


def test_a_gentle_decline_is_neither() -> None:
    assert not the_cliffs_in([(80, 124), (90, 112), (100, 99), (110, 88), (115, 85)])
