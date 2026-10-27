"""Every creatinine and haemoglobin a note states is a reading its own visit took.

Covers `let_a_figure_be_a_reading_its_visit_took`, and carries the audit itself: a stated figure is
held to within forty per cent of some reading the visit made, with a guard that excludes a
threshold to watch for, a baseline from the history, and a measurement repeated later in the day.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_figure_be_a_reading_its_visit_took import (
    AS_THE_NOTE_READS, AsTheNoteReads, the_note_corrected)

THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
BESIDE = chr(0x202F)
A_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
NOTE_FIELDS = ("subjective", "objective", "assessment", "plan")
MICROMOLES_PER_MILLIGRAM_PER_DECILITRE = 88.4
# How far a stated figure may sit from the nearest reading of its visit. Prose rounds, and an
# admission that draws twice reports both, so the gap that means a different measurement is wide.
A_DIFFERENT_MEASUREMENT_BEYOND = 0.4
# A comparator between the analyte's name and the figure, as in "creatinine >0.3 mg/dL".
A_COMPARATOR = re.compile(r"[<>≥≤≈]")
# What the analyte's own clause says when the figure is not a result of this visit: a threshold to
# watch for, a baseline carried from the history, or a measurement repeated later in the day.
NOT_A_READING_OF_THIS_VISIT = re.compile(
    r"(rise|increas|drop|fall|above|below|exceed|more than|less than|target|aim|threshold|"
    r"worsen|keep|once|until|if\b|baseline|review|repeat)", re.I)
# Where one analyte's clause ends, so the comparator of the analyte before it is not read as this
# one's: "PSA total 2.9 ng/mL (reference <4.0 ng/mL); Creatinine 82 umol/L" states a creatinine.
A_CLAUSE_ENDS_AT = (";", ",", ".", "\n", "(", ")")

STATES_A_CREATININE = re.compile(
    r"creatinine([^0-9a-zA-Z]{0,14})(\d+(?:\.\d+)?)[\s" + BESIDE
    + r"]*(mg/dL|µmol/L|umol/L|μmol/L)", re.I)
STATES_A_HAEMOGLOBIN = re.compile(
    r"(?:ha?emoglobin|\bHb)([^0-9a-zA-Z]{0,14})(\d+(?:\.\d+)?)[\s" + BESIDE + r"]*(g/dL)", re.I)


def _is_a_creatinine(name: str) -> bool:
    """Whether a metric name is a serum creatinine rather than a ratio or a urine one."""
    return "reatinin" in name and not any(
        word in name.lower() for word in ("ratio", "urine", "albumin", "clearance", "protein"))


def _is_a_haemoglobin(name: str) -> bool:
    """Whether a metric name is the haemoglobin rather than a mean cell one or an HbA1c."""
    return "emoglobin" in name and "Mean" not in name and "A1c" not in name


ANALYTES = (("creatinine", STATES_A_CREATININE, _is_a_creatinine, True),
            ("haemoglobin", STATES_A_HAEMOGLOBIN, _is_a_haemoglobin, False))


def _in_milligrams(figure: float, unit: str) -> float:
    """One creatinine in milligrams per decilitre, whichever unit it was written in."""
    return (figure / MICROMOLES_PER_MILLIGRAM_PER_DECILITRE
            if "mol" in unit.lower() else figure)


def the_clause_before(written: str, start: int) -> str:
    """The words of this analyte's own clause, bounded by the nearest separator before it."""
    cut = max(written.rfind(separator, 0, start) for separator in A_CLAUSE_ENDS_AT)
    return written[cut + 1:start] if cut >= 0 else written[:start]


def states_a_result(written: str, stated: re.Match) -> bool:
    """Whether this figure is this visit's own result rather than a threshold or a baseline.

    Args:
        written: The note field.
        stated: The match, whose first group is the gap between the analyte's name and the figure.

    Returns:
        `True` if the figure is a result of this visit.
    """
    return not (A_COMPARATOR.search(stated.group(1))
                or NOT_A_READING_OF_THIS_VISIT.search(the_clause_before(written, stated.start())))


def _the_readings(visit, belongs, in_milligrams):
    """Every reading of one analyte this visit's panels hold."""
    found = []
    for panel in visit.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            written = str(metric.get("observed_value") or "")
            if belongs(str(metric.get("name") or "")) and A_NUMBER.search(written):
                figure = float(A_NUMBER.search(written).group())
                found.append(_in_milligrams(figure, written) if in_milligrams else figure)
    return found


def test_every_stated_figure_is_a_reading_its_own_visit_took():
    for chart in THE_CHARTS.values():
        for mrn, visits in chart.items():
            for visit in visits:
                for name, pattern, belongs, in_milligrams in ANALYTES:
                    readings = _the_readings(visit, belongs, in_milligrams)
                    if not readings:
                        continue
                    for field in NOTE_FIELDS:
                        written = str(visit["note"]["note"].get(field) or "")
                        for stated in pattern.finditer(written):
                            if not states_a_result(written, stated):
                                continue
                            said = (_in_milligrams(float(stated.group(2)), stated.group(3))
                                    if in_milligrams else float(stated.group(2)))
                            gap = min(abs(said - reading) for reading in readings)
                            spread = gap / max(said, max(readings))
                            assert spread <= A_DIFFERENT_MEASUREMENT_BEYOND, (
                                f"{mrn} event {visit['metadata']['event_index']} [{field}] "
                                f"{name}: {said:g} against {[round(x, 1) for x in readings]}")


def test_a_baseline_from_the_history_is_not_read_as_this_visit_s_result():
    written = ("chronic kidney disease (baseline creatinine ≈2.0 mg/dL) and long-standing "
               "hypertension")
    stated = STATES_A_CREATININE.search(written)
    assert stated is not None
    assert not states_a_result(written, stated)


def test_a_measurement_repeated_later_in_the_day_is_not_read_as_the_arrival_result():
    written = "Day 0, 12:00 – Review haemoglobin: 6.8 g/dL – repeat transfusion if falling."
    stated = STATES_A_HAEMOGLOBIN.search(written)
    assert stated is not None
    assert not states_a_result(written, stated)


def test_a_result_printed_after_another_analyte_s_comparator_is_still_a_result():
    written = ("PSA total 2.9 ng/mL (reference <4.0 ng/mL, normal); "
               "Creatinine 82 µmol/L (53‑106, normal)")
    stated = STATES_A_CREATININE.search(written)
    assert stated is not None
    assert states_a_result(written, stated)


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


def test_no_row_replaces_a_passage_with_one_that_contains_it():
    for mrn, readings in AS_THE_NOTE_READS.items():
        for reading in readings:
            assert reading.was not in reading.instead, f"{mrn} event {reading.event_index}"


def test_a_note_that_does_not_read_its_passage_is_refused():
    visits = [{"metadata": {"event_index": 6}, "note": {"note": {"objective": "Nothing here."}}}]
    reading = AsTheNoteReads(6, "objective", "creatinine 2.1 mg/dL", "creatinine 7.6 mg/dL")
    with pytest.raises(ValueError, match="does not read"):
        the_note_corrected(visits, reading)


def test_a_note_already_corrected_is_left_alone():
    visits = [{"metadata": {"event_index": 6},
               "note": {"note": {"objective": "Labs: creatinine 7.6 mg/dL today."}}}]
    reading = AsTheNoteReads(6, "objective", "creatinine 2.1 mg/dL", "creatinine 7.6 mg/dL")
    assert the_note_corrected(visits, reading) == 0


def test_a_visit_the_chart_does_not_hold_is_refused():
    reading = AsTheNoteReads(99, "objective", "a", "b")
    with pytest.raises(ValueError, match="no event 99"):
        the_note_corrected([{"metadata": {"event_index": 6}, "note": {"note": {}}}], reading)
