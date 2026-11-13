"""No child's chart rests below a rate a child of that age can hold.

A paediatric recovery series used to start at a correctly raised reading and decline toward an
adult's resting rate, so its tail landed below anything a child of that age could be. PT000019 is
sixteen days old and his chart ran a pulse of 157 down to 86 and a respiratory rate of 52 down to
24. `let_a_childs_chart_rest_where_a_child_rests` rescaled sixty-three charts and five single
visits, keeping each admission reading and the shape of each decline and landing the tail on the
resting rate the corpus's own well children of that age hold.

This test carries both readings of the result. The hard one is an invariant: no reading anywhere in
a paediatric record sits below the lowest resting rate a child of that band can hold, except one
that is a finding rather than a drift. The soft one is a census against the tenth percentile of the
corpus's own well-child readings, which is stricter than physiology and still passed by 711 pulses
and 409 rates -- an ill child legitimately rests below where a well one does, so that figure is
recorded rather than driven to nought.

PT000362's visit 15 is the one exemption, and it is named so nobody lifts it: a respiratory rate of
8 in an accidental paediatric drug overdose graded life-threatening, stated in the note beside a
pulse of 138 and a pressure of 80/50. That is respiratory depression, which is the diagnosis.
"""

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR

THE_CHARTS = {"train": json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8")),
              "eval": json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8"))}
THE_RECORDS = {"train": json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8")),
               "eval": json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))}
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")
DAYS_PER_YEAR = 365.25
DAYS_PER_MONTH = 30.44
DAYS_PER_WEEK = 7
WHEN_CHILDHOOD_ENDS = 18
# The age bands a child's resting rates are read in, by the age each one ends at.
THE_BANDS_A_CHILD_RESTS_IN = ((0.25, "under 3 months"), (1, "3-12 months"), (3, "1-3 years"),
                              (6, "3-6 years"), (12, "6-12 years"), (18, "12-18 years"))
# A well child at an outpatient clinic, which is where a resting rate can be read from.
AS_A_WELL_VISIT_IS_GRADED = ("Mild", "Stable")
AS_AN_OUTPATIENT_SETTING_IS_NAMED = "Outpatient"
A_WELL_READING_WORTH_A_FLOOR = 5
# What the corpus holds against the tenth percentile of its own well-child readings, which is
# stricter than physiology: an ill child rests below where a well one does.
# Rebuilding the 69 shock stays' pulse series moved this by one. Two rounds of a stay whose own
# chart already ran to 73 came to rest at 78 and 79 against the 82 a six-to-twelve-year-old holds
# (PT000741's tenth reading and EV000209's fifth), and PT000012's arrival left the count
# altogether when its pulse rose from 76 to the figure its pressure of 87/53 asks for.
PULSES_BELOW_THE_FLOOR = 711
RATES_BELOW_THE_FLOOR = 409
# Distinct patients. A child who crosses a band between visits is one patient, not two.
PATIENTS_WITH_A_READING_BELOW_THE_FLOOR = 120
# Readings that breach a physiological limit on purpose, as the diagnosis beside them says.
AS_A_FINDING_RATHER_THAN_A_DRIFT = {("PT000136", 22), ("PT000362", 15), ("PT000100", 7)}
# The one paediatric visit allowed under its own floor, and why.
AS_RESPIRATORY_DEPRESSION_IS_RECORDED = ("PT000362", 15)


def the_figure_in(written):
    """The number in a recorded reading, or `None` where it holds none."""
    found = A_FIGURE.search(str(written if written is not None else ""))
    return float(found.group(0)) if found else None


def the_age_at(event, age_now):
    """The patient's age on the day of one visit."""
    offset = str((event.get("metadata") or {}).get("date_offset") or "")
    counted = the_figure_in(offset) or 0.0
    if "month" in offset:
        counted *= DAYS_PER_MONTH
    elif "year" in offset:
        counted *= DAYS_PER_YEAR
    elif "week" in offset:
        counted *= DAYS_PER_WEEK
    return max(0.0, age_now + counted / DAYS_PER_YEAR)


def the_band_of(age):
    """The age band a child's resting rates are read in, or `None` once they are grown."""
    return next((named for ends, named in THE_BANDS_A_CHILD_RESTS_IN if age < ends), None)


def the_childrens_visits():
    """Every visit of a patient under eighteen, with the band and the age at it."""
    for cohort, chart in THE_CHARTS.items():
        ages = {one["mrn_no"]: the_figure_in(one.get("age")) or 0.0
                for one in THE_RECORDS[cohort]}
        for mrn, events in chart.items():
            if mrn not in ages:
                continue
            for event in events:
                age = the_age_at(event, ages[mrn])
                band = the_band_of(age)
                if band is not None and age < WHEN_CHILDHOOD_ENDS:
                    yield mrn, event, band


def the_readings_of(event):
    """Every pulse and respiratory rate of one visit, from its block and from its chart."""
    places = [event.get("vitals") or {}]
    places += [row.get("vitals") or {} for row in event.get("observation_chart") or []]
    for vitals in places:
        yield the_figure_in(vitals.get("PR")), the_figure_in(vitals.get("RR"))


def the_floors_of_each_band():
    """The tenth percentile of the corpus's own well-child readings, by band."""
    well = defaultdict(lambda: ([], []))
    for _, event, band in the_childrens_visits():
        metadata = event["metadata"]
        if (metadata.get("severity") not in AS_A_WELL_VISIT_IS_GRADED
                or AS_AN_OUTPATIENT_SETTING_IS_NAMED not in str(metadata.get("setting"))):
            continue
        pulse, rate = next(the_readings_of(event))
        if pulse is not None:
            well[band][0].append(pulse)
        if rate is not None:
            well[band][1].append(rate)
    return {band: (round(statistics.quantiles(pulses, n=10)[0]),
                   round(statistics.quantiles(rates, n=10)[0]))
            for band, (pulses, rates) in well.items()
            if len(pulses) >= A_WELL_READING_WORTH_A_FLOOR
            and len(rates) >= A_WELL_READING_WORTH_A_FLOOR}


def the_readings_below_the_floor():
    """Every paediatric reading under the floor its own age band rests at."""
    floors = the_floors_of_each_band()
    pulses = rates = 0
    patients = set()
    for mrn, event, band in the_childrens_visits():
        if band not in floors:
            continue
        pulse_floor, rate_floor = floors[band]
        for pulse, rate in the_readings_of(event):
            if pulse is not None and pulse < pulse_floor:
                pulses += 1
                patients.add(mrn)
            if rate is not None and rate < rate_floor:
                rates += 1
                patients.add(mrn)
    return pulses, rates, patients


def test_every_band_has_enough_well_readings_to_set_a_floor():
    floors = the_floors_of_each_band()
    assert set(floors) == {named for _, named in THE_BANDS_A_CHILD_RESTS_IN}


def test_a_floor_falls_as_a_child_grows():
    """A younger child rests faster, so the floors have to run downwards."""
    floors = the_floors_of_each_band()
    ordered = [floors[named] for _, named in THE_BANDS_A_CHILD_RESTS_IN]
    assert [pulse for pulse, _ in ordered] == sorted((pulse for pulse, _ in ordered), reverse=True)
    assert [rate for _, rate in ordered] == sorted((rate for _, rate in ordered), reverse=True)


def test_the_census_of_readings_below_the_floor_is_what_it_was_measured_to_be():
    pulses, rates, patients = the_readings_below_the_floor()
    assert pulses == PULSES_BELOW_THE_FLOOR
    assert rates == RATES_BELOW_THE_FLOOR
    assert len(patients) == PATIENTS_WITH_A_READING_BELOW_THE_FLOOR


def test_no_child_rests_below_a_rate_a_child_of_that_age_can_hold():
    """The invariant the rescale established, with its one named exemption."""
    from sampling.let_a_childs_chart_rest_where_a_child_rests import THE_FLOOR_OF_EACH_BAND

    under = []
    for mrn, event, band in the_childrens_visits():
        at = (event.get("metadata") or {}).get("event_index")
        if (mrn, at) == AS_RESPIRATORY_DEPRESSION_IS_RECORDED:
            continue
        pulse_floor, rate_floor = THE_FLOOR_OF_EACH_BAND[band]
        for pulse, rate in the_readings_of(event):
            if (pulse is not None and pulse < pulse_floor) or (rate is not None
                                                               and rate < rate_floor):
                under.append((mrn, at, band, pulse, rate))
    assert under == []


def test_the_one_depressed_rate_is_still_in_the_record():
    """An exemption that has gone would make the invariant above quietly stricter."""
    from sampling.let_a_childs_chart_rest_where_a_child_rests import THE_FLOOR_OF_EACH_BAND

    mrn, at = AS_RESPIRATORY_DEPRESSION_IS_RECORDED
    event = next(one for one in THE_CHARTS["train"][mrn]
                 if (one.get("metadata") or {}).get("event_index") == at)
    rate = the_figure_in((event.get("vitals") or {}).get("RR"))
    assert rate is not None
    assert rate < THE_FLOOR_OF_EACH_BAND["3-6 years"][1]


def test_the_corpus_reads_a_well_infant_the_way_a_well_infant_reads():
    """The floors are worth something only if the well readings they come from are plausible."""
    floors = the_floors_of_each_band()
    assert floors["under 3 months"][0] >= 110
    assert floors["under 3 months"][1] >= 30
    assert floors["12-18 years"][0] <= 90


@pytest.mark.parametrize("mrn, at", sorted(AS_A_FINDING_RATHER_THAN_A_DRIFT))
def test_a_rate_that_is_a_finding_is_still_in_the_record(mrn, at):
    """Respiratory depression and severe tachypnoea are the diagnosis, not a drift to clamp."""
    for cohort, chart in THE_CHARTS.items():
        if mrn in chart:
            event = next(one for one in chart[mrn]
                         if (one.get("metadata") or {}).get("event_index") == at)
            assert the_figure_in((event.get("vitals") or {}).get("RR")) is not None
            return
    raise AssertionError(f"{mrn} is in neither cohort")
