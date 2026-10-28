"""Every blood pressure holds a pulse pressure a cuff can read.

Covers `let_a_blood_pressure_hold_a_pulse_pressure_a_cuff_can_read`, and carries the reading it
rests on: across 33,987 readings the corpus keeps a median pulse pressure of 42 mmHg and a first
percentile of 27, so a gap of one, two or three is not a reading.

The floor asserted here is 15, which is the band this corpus's own shock presentations occupy --
nine records hold a reading between 15 and 19 and each is a genuinely narrow pressure in a
collapsed patient, so the census of those is recorded rather than driven to nought.
"""

import json
import re
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_blood_pressure_hold_a_pulse_pressure_a_cuff_can_read import (
    AS_THE_PRESSURE_IS_WIDENED, CHART_FILES, RECORD_FILES, THE_NARROWEST_A_CUFF_REPORTS,
    the_plan_followed, the_plan_item_at, the_pulse_pressure_of, the_visit_at, the_vitals_of,
    widened)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
THE_RECORDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
               for cohort, filename in RECORD_FILES.items()}
A_READING_IN_PROSE = re.compile(r"(?<!\d)(\d{2,3})\s*/\s*(\d{2,3})(?!\d)")
A_READING_WORTH_TRUSTING = 20000
# Readings between the floor and twenty: a narrow pressure in a collapsed patient, which stays.
# Nine records held one before this pass, and the widened readings join them at their own floor.
NARROW_BUT_A_READING = 29
EVERY_ROW = [(cohort, row) for cohort, rows in AS_THE_PRESSURE_IS_WIDENED.items() for row in rows]


def the_readings_of(cohort):
    """Every blood pressure one chart observes, from each visit's block and chart rows."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for vitals in the_vitals_of(event):
                pressure = the_pulse_pressure_of(vitals.get("BP"))
                if pressure is not None:
                    yield mrn, at, vitals["BP"], pressure


def test_the_audit_reads_the_readings_rather_than_finding_none():
    counted = sum(1 for cohort in THE_CHARTS for _ in the_readings_of(cohort))
    assert counted >= A_READING_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_reading_holds_a_pulse_pressure_a_cuff_cannot_report(cohort):
    impossible = [(mrn, at, written, pressure)
                  for mrn, at, written, pressure in the_readings_of(cohort)
                  if pressure < THE_NARROWEST_A_CUFF_REPORTS]
    assert impossible == []


def test_the_census_of_narrow_but_real_readings_is_what_it_was_measured_to_be():
    """A narrow pulse pressure is what shock looks like, so these are counted, not clamped."""
    narrow = [(mrn, at) for cohort in THE_CHARTS
              for mrn, at, _, pressure in the_readings_of(cohort)
              if THE_NARROWEST_A_CUFF_REPORTS <= pressure < 20]
    assert len(narrow) == NARROW_BUT_A_READING


def test_the_corpus_keeps_its_pulse_pressures_wide():
    """The floor is worth something only if the distribution it sits under is plausible."""
    pressures = [pressure for cohort in THE_CHARTS
                 for _, _, _, pressure in the_readings_of(cohort)]
    assert statistics.median(pressures) >= 35
    assert statistics.quantiles(pressures, n=100)[0] >= 20


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "was", row))
def test_every_widened_reading_keeps_its_own_systolic(cohort, row):
    """The systolic is what the note argues from, so only the diastolic moves."""
    assert row.was.split("/")[0] == row.instead.split("/")[0]
    assert the_pulse_pressure_of(row.instead) >= THE_NARROWEST_A_CUFF_REPORTS
    assert the_pulse_pressure_of(row.was) < THE_NARROWEST_A_CUFF_REPORTS


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "was", row))
def test_every_measured_reading_is_already_widened(cohort, row):
    assert widened(the_visit_at(THE_CHARTS[cohort][row.mrn], row.at), row) == 0


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "was", row))
def test_every_measured_plan_summary_already_quotes_the_new_reading(cohort, row):
    record = next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == row.mrn)
    item = the_plan_item_at(record, row.at)
    assert the_plan_followed(item, row) == 0
    if row.planned:
        assert row.instead in item["encounter_summary"]


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "was", row))
def test_no_prose_of_a_widened_visit_still_quotes_the_old_reading(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    written = json.dumps(event, ensure_ascii=False)
    assert not re.search(rf"(?<!\d){re.escape(row.was)}(?!\d)", written)


def test_a_widened_series_still_rises_as_its_patient_is_resuscitated():
    """EV000193's diastolics now climb with its systolics rather than tracking them."""
    event = the_visit_at(THE_CHARTS["eval"]["EV000193"], 8)
    diastolics = [int(vitals["BP"].split("/")[1]) for vitals in the_vitals_of(event)[1:]]
    assert diastolics == sorted(diastolics)


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "was", row))
def test_every_prose_quotation_of_a_widened_reading_followed_it(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    note = (event.get("note") or {}).get("note") or {}
    charted = {vitals.get("BP") for vitals in the_vitals_of(event)}
    for written in note.values():
        for found in A_READING_IN_PROSE.finditer(str(written)):
            assert found.group(0).replace(" ", "") in charted


def test_a_pulse_pressure_is_read_from_a_reading_and_nothing_else():
    assert the_pulse_pressure_of("120/80") == 40
    assert the_pulse_pressure_of(" 90 / 60 ") == 30
    assert the_pulse_pressure_of("Not stated") is None
    assert the_pulse_pressure_of(None) is None


def test_a_reading_is_widened_once_and_then_left_alone():
    row = AS_THE_PRESSURE_IS_WIDENED["eval"][0]
    event = {"vitals": {"BP": row.was},
             "observation_chart": [{"vitals": {"BP": row.was}}],
             "note": {"note": {"daily_notes": f"Arrival: BP {row.was} mmHg.",
                               "observations": f"a nadir BP {row.was} mmHg"}}}
    assert widened(event, row) == row.times
    assert event["vitals"]["BP"] == row.instead
    assert row.was not in json.dumps(event)
    assert widened(event, row) == 0


def test_a_visit_holding_the_reading_the_wrong_number_of_times_is_refused():
    row = AS_THE_PRESSURE_IS_WIDENED["eval"][0]
    event = {"vitals": {"BP": row.was}, "note": {"note": {}}}
    with pytest.raises(ValueError, match="places"):
        widened(event, row)


def test_a_longer_number_holding_the_reading_is_not_touched():
    """A systolic of 149 over 38 must not be read as the 49 over 38 inside it."""
    row = AS_THE_PRESSURE_IS_WIDENED["eval"][0]
    event = {"vitals": {"BP": "149/38"}, "note": {"note": {"observations": "BP 149/38 mmHg"}}}
    assert widened(event, row) == 0
    assert event["vitals"]["BP"] == "149/38"
