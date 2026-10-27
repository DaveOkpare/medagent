"""A glucose a note calls normal sits inside the range printed beside it.

Covers `let_a_glucose_be_inside_the_range_it_is_called_normal_against`: eight notes stated 3.1 to
3.8 mmol/L and labelled it normal against a printed 3.9-7.8, three of them in a stroke or delirium
workup whose point was to exclude a metabolic cause.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_glucose_be_inside_the_range_it_is_called_normal_against import (
    AS_THE_NOTE_READS, AsTheNoteReads, the_note_corrected)

THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
BESIDE = chr(0x202F)
A_DASH = "|".join(re.escape(dash) for dash in ("-", "‑", "–", "−"))
# A glucose with its own range and its own verdict in one parenthesis. "abnormal" is not a verdict
# of normality, so the lookbehind keeps it out.
CALLED_NORMAL = re.compile(
    r"glucose[^0-9a-zA-Z]{0,14}(\d+(?:\.\d+)?)[\s" + BESIDE + r"]*mmol/L\s*"
    r"\((?:reference\s*)?(?:(\d+(?:\.\d+)?)(?:" + A_DASH + r")(\d+(?:\.\d+)?))?"
    r"[^)]{0,18}?(?<!ab)(norm\w*)\)", re.I)
A_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
NOTE_FIELDS = ("subjective", "objective", "assessment", "plan")
# The band this corpus prints beside a random glucose when it prints none of its own.
AS_A_RANDOM_GLUCOSE_READS = (3.9, 7.8)


def _the_notes():
    """Every note of either cohort, with the record and visit that hold it."""
    for chart in THE_CHARTS.values():
        for mrn, visits in chart.items():
            for visit in visits:
                yield mrn, visit["metadata"]["event_index"], visit["note"]["note"]


def test_no_glucose_called_normal_sits_outside_its_printed_range():
    for mrn, event_index, body in _the_notes():
        for field in NOTE_FIELDS:
            for called in CALLED_NORMAL.finditer(str(body.get(field) or "")):
                said = float(called.group(1))
                low = float(called.group(2)) if called.group(2) else AS_A_RANDOM_GLUCOSE_READS[0]
                high = float(called.group(3)) if called.group(3) else AS_A_RANDOM_GLUCOSE_READS[1]
                assert low <= said <= high, (
                    f"{mrn} event {event_index} [{field}]: {called.group(0)}")


def test_every_corrected_passage_reads_its_correction():
    for chart in THE_CHARTS.values():
        for mrn, readings in AS_THE_NOTE_READS.items():
            if mrn not in chart:
                continue
            for reading in readings:
                visit = next(v for v in chart[mrn]
                             if v["metadata"]["event_index"] == reading.event_index)
                written = str(visit["note"]["note"][reading.field])
                assert reading.instead in written, f"{mrn} event {reading.event_index}"
                assert reading.was not in written, f"{mrn} event {reading.event_index}"


def test_every_corrected_figure_is_a_draw_of_its_own_visit():
    for chart in THE_CHARTS.values():
        for mrn, readings in AS_THE_NOTE_READS.items():
            if mrn not in chart:
                continue
            for reading in readings:
                visit = next(v for v in chart[mrn]
                             if v["metadata"]["event_index"] == reading.event_index)
                drawn = [float(A_NUMBER.search(str(metric.get("observed_value"))).group())
                         for panel in visit.get("lab_results") or []
                         for metric in panel.get("metrics") or []
                         if "lucose" in str(metric.get("name"))
                         and A_NUMBER.search(str(metric.get("observed_value") or ""))]
                said = float(A_NUMBER.search(reading.instead).group())
                assert any(abs(said - measured) < 0.1 for measured in drawn), (
                    f"{mrn} event {reading.event_index}: wrote {said} for draws {drawn}")


def test_a_figure_called_abnormal_is_not_read_as_a_claim_of_normality():
    written = "CSF Glucose: 0.4 mmol/L (abnormal)"
    assert not CALLED_NORMAL.search(written)


def test_no_row_replaces_a_passage_with_one_that_contains_it():
    for mrn, readings in AS_THE_NOTE_READS.items():
        for reading in readings:
            assert reading.was not in reading.instead, f"{mrn} event {reading.event_index}"


def test_a_note_that_does_not_read_its_passage_is_refused():
    visits = [{"metadata": {"event_index": 4}, "note": {"note": {"objective": "Nothing here."}}}]
    reading = AsTheNoteReads(4, "objective", "glucose 3.8 mmol/L", "glucose 5.6 mmol/L")
    with pytest.raises(ValueError, match="does not read"):
        the_note_corrected(visits, reading)


def test_a_note_already_corrected_is_left_alone():
    visits = [{"metadata": {"event_index": 4},
               "note": {"note": {"objective": "Bedside glucose 5.6 mmol/L."}}}]
    reading = AsTheNoteReads(4, "objective", "glucose 3.8 mmol/L", "glucose 5.6 mmol/L")
    assert the_note_corrected(visits, reading) == 0


def test_a_passage_written_twice_is_corrected_twice():
    visits = [{"metadata": {"event_index": 4},
               "note": {"note": {"objective": "glucose 3.8 mmol/L, then glucose 3.8 mmol/L."}}}]
    reading = AsTheNoteReads(4, "objective", "glucose 3.8 mmol/L", "glucose 5.6 mmol/L")
    assert the_note_corrected(visits, reading) == 2
    assert "3.8" not in visits[0]["note"]["note"]["objective"]


def test_a_visit_the_chart_does_not_hold_is_refused():
    reading = AsTheNoteReads(99, "objective", "a", "b")
    with pytest.raises(ValueError, match="no event 99"):
        the_note_corrected([{"metadata": {"event_index": 4}, "note": {"note": {}}}], reading)
