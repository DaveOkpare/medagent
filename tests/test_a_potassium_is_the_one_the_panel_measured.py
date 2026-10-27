"""A note's potassium is one the panel drew at that visit.

Covers `let_a_potassium_be_the_one_the_panel_measured`: eight notes stated a figure outside the
reference range their own sentence calls normal, five of them copied from the analyte printed
beside them -- a urea of 2.5, a urea of 5.2, a lactate of 8.6.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_potassium_be_the_one_the_panel_measured import (
    AS_THE_NOTE_READS, AsTheNoteReads, the_note_corrected)

THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
BESIDE = chr(0x202F)
STATES_A_POTASSIUM = re.compile(
    r"(?:potassium|\bK\+|\bK⁺|\bK\b)[^0-9a-zA-Z]{0,14}(\d+(?:\.\d+)?)[\s" + BESIDE
    + r"]*(?:mmol/L|mEq/L)", re.I)
# A comparator or a change word before the figure makes it a threshold, not a result.
A_THRESHOLD = re.compile(
    r"(>|<|≥|≤|rise|increas|drop|fall|above|below|exceed|more than|less than|target|"
    r"aim|threshold|worsen|keep)", re.I)
A_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
NOTE_FIELDS = ("subjective", "objective", "assessment", "plan")
# How far a stated figure may sit from the nearest draw of its own visit: a visit that draws twice
# across treatment reports both, and prose rounds.
A_DIFFERENT_MEASUREMENT_FROM = 0.8


def _the_draws(visit):
    """Every potassium the laboratory measured at this visit."""
    return [float(A_NUMBER.search(str(metric.get("observed_value"))).group())
            for panel in visit.get("lab_results") or []
            for metric in panel.get("metrics") or []
            if "otassium" in str(metric.get("name"))
            and A_NUMBER.search(str(metric.get("observed_value") or ""))]


def _the_stated_potassiums():
    """Every potassium a note states as a result, with the draws of its own visit."""
    for chart in THE_CHARTS.values():
        for mrn, visits in chart.items():
            for visit in visits:
                drawn = _the_draws(visit)
                if not drawn:
                    continue
                for field in NOTE_FIELDS:
                    written = str(visit["note"]["note"].get(field) or "")
                    for stated in STATES_A_POTASSIUM.finditer(written):
                        lead = written[max(0, stated.start() - 50):stated.start() + 20]
                        if A_THRESHOLD.search(lead):
                            continue
                        yield mrn, visit["metadata"]["event_index"], float(stated.group(1)), drawn


def test_every_stated_potassium_is_a_draw_of_its_own_visit():
    for mrn, event_index, said, drawn in _the_stated_potassiums():
        assert min(abs(said - measured) for measured in drawn) < A_DIFFERENT_MEASUREMENT_FROM, (
            f"{mrn} event {event_index}: note {said} against draws {drawn}")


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


def test_no_corrected_note_reads_a_figure_outside_the_range_printed_beside_it():
    stated_with_range = re.compile(
        r"potassium[^0-9a-zA-Z]{0,14}(\d+(?:\.\d+)?)[\s" + BESIDE
        + r"]*mmol/L[,\s]*\(?(?:reference\s*)?(\d+(?:\.\d+)?)‑(\d+(?:\.\d+)?)\)?", re.I)
    for chart in THE_CHARTS.values():
        for mrn, readings in AS_THE_NOTE_READS.items():
            if mrn not in chart:
                continue
            for reading in readings:
                visit = next(v for v in chart[mrn]
                             if v["metadata"]["event_index"] == reading.event_index)
                written = str(visit["note"]["note"][reading.field])
                for quoted in stated_with_range.finditer(written):
                    said, low, high = (float(quoted.group(position)) for position in (1, 2, 3))
                    assert low <= said <= high, (
                        f"{mrn} event {reading.event_index}: {said} against {low}-{high}")


def test_no_row_replaces_a_passage_with_one_that_contains_it():
    for mrn, readings in AS_THE_NOTE_READS.items():
        for reading in readings:
            assert reading.was not in reading.instead, f"{mrn} event {reading.event_index}"


def test_a_note_that_does_not_read_its_passage_is_refused():
    visits = [{"metadata": {"event_index": 3}, "note": {"note": {"objective": "Nothing here."}}}]
    reading = AsTheNoteReads(3, "objective", "K 8.6 mmol/L", "K 4.5 mmol/L")
    with pytest.raises(ValueError, match="does not read"):
        the_note_corrected(visits, reading)


def test_a_note_already_corrected_is_left_alone():
    visits = [{"metadata": {"event_index": 3},
               "note": {"note": {"objective": "Electrolytes: K 4.5 mmol/L."}}}]
    reading = AsTheNoteReads(3, "objective", "K 8.6 mmol/L", "K 4.5 mmol/L")
    assert the_note_corrected(visits, reading) == 0


def test_a_visit_the_chart_does_not_hold_is_refused():
    reading = AsTheNoteReads(99, "objective", "a", "b")
    with pytest.raises(ValueError, match="no event 99"):
        the_note_corrected([{"metadata": {"event_index": 3}, "note": {"note": {}}}], reading)
