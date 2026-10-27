"""A note states the renal figures the panel drawn at the same visit holds.

Covers `let_a_note_state_the_renal_figures_its_panel_holds`: thirty-three notes stated a normal
creatinine for a patient in kidney failure, several of them in the same sentence as an eGFR of
three to eight that no normal creatinine produces.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_note_state_the_renal_figures_its_panel_holds import (
    AS_THE_NOTE_READS, AS_THE_TIMELINE_READS, AsTheNoteReads, the_note_corrected)

THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
THE_ROSTERS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
               for name in ("patients", "patient_eval")}
BESIDE = chr(0x202F)
STATES_A_CREATININE = re.compile(
    r"creatinine[^0-9a-zA-Z]{0,14}(\d+(?:\.\d+)?)[\s" + BESIDE + r"]*"
    r"(mg/dL|µmol/L|umol/L|μmol/L)", re.I)
# A comparator or a change word before the figure makes it a threshold to watch for, not a result.
A_THRESHOLD = re.compile(
    r"(>|<|≥|≤|rise|rising|risen|increase|increasing|drop|fall|falling|above|below|"
    r"exceed|more than|less than|target|aim|threshold|by at least|worsen)", re.I)
A_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
NOTE_FIELDS = ("subjective", "objective", "assessment", "plan")
# Where kidney failure starts, and where a figure stops being a plausible reading for it.
A_FAILING_KIDNEY_FROM = 3.0
A_WORKING_KIDNEY_BELOW = 2.0
MICROMOLES_PER_MILLIGRAM_PER_DECILITRE = 88.4


def _in_milligrams(figure: float, unit: str) -> float:
    """One creatinine in milligrams per decilitre, whichever unit it was written in."""
    return (figure / MICROMOLES_PER_MILLIGRAM_PER_DECILITRE
            if "mol" in unit.lower() else figure)


def _the_panel_creatinine(visit):
    """The creatinine the laboratory sent back for this visit, in milligrams per decilitre."""
    for panel in visit.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            name = str(metric.get("name") or "")
            written = str(metric.get("observed_value") or "")
            if "reatinine" in name and not any(
                    word in name.lower() for word in
                    ("ratio", "urine", "albumin", "clearance", "protein")):
                if A_NUMBER.search(written):
                    return _in_milligrams(float(A_NUMBER.search(written).group()), written)
    return None


def _the_stated_creatinines():
    """Every creatinine a note states as a result, with the panel beside it."""
    for chart in THE_CHARTS.values():
        for mrn, visits in chart.items():
            for visit in visits:
                panel = _the_panel_creatinine(visit)
                body = visit.get("note", {}).get("note", {})
                for field in NOTE_FIELDS:
                    written = str(body.get(field) or "")
                    for stated in STATES_A_CREATININE.finditer(written):
                        before = written[max(0, stated.start()):stated.start() + 24]
                        lead = written[max(0, stated.start() - 60):stated.start()]
                        if A_THRESHOLD.search(lead + before):
                            continue
                        said = _in_milligrams(float(stated.group(1)), stated.group(2))
                        yield mrn, visit["metadata"]["event_index"], said, panel


def test_no_note_reads_a_working_kidney_beside_a_failing_panel():
    for mrn, event_index, said, panel in _the_stated_creatinines():
        if panel is None:
            continue
        assert not (panel >= A_FAILING_KIDNEY_FROM and said < A_WORKING_KIDNEY_BELOW), (
            f"{mrn} event {event_index}: note {said:.2f} vs panel {panel:.2f} mg/dL")


def test_every_corrected_note_reads_its_correction():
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


def test_every_corrected_figure_is_the_panels_own():
    for chart in THE_CHARTS.values():
        for mrn, readings in AS_THE_NOTE_READS.items():
            if mrn not in chart:
                continue
            for reading in readings:
                stated = STATES_A_CREATININE.search(reading.instead)
                if stated is None:
                    continue
                visit = next(v for v in chart[mrn]
                             if v["metadata"]["event_index"] == reading.event_index)
                panel = _the_panel_creatinine(visit)
                said = _in_milligrams(float(stated.group(1)), stated.group(2))
                assert abs(said - panel) <= 0.02 * panel, (
                    f"{mrn} event {reading.event_index}: wrote {said:.2f} for a panel of "
                    f"{panel:.2f} mg/dL")


def test_every_timeline_quotation_follows_its_note():
    for roster in THE_ROSTERS.values():
        for patient in roster:
            for reading in AS_THE_TIMELINE_READS.get(patient["mrn_no"], ()):
                entries = [entry for entry in patient["expected_event_timeline"]
                           if entry.get("event_index") == reading.event_index]
                assert entries, patient["mrn_no"]
                for entry in entries:
                    assert reading.was not in str(entry.get("encounter_summary") or "")


def test_a_threshold_is_not_read_as_a_result():
    written = ("Return if any of the following occur: a rapid rise in serum creatinine "
               "(>0.3 mg/dL within 2 weeks) or new oedema.")
    assert STATES_A_CREATININE.search(written)
    stated = STATES_A_CREATININE.search(written)
    assert A_THRESHOLD.search(written[max(0, stated.start() - 60):stated.start() + 24])


def test_a_note_that_does_not_read_its_passage_is_refused():
    visits = [{"metadata": {"event_index": 4}, "note": {"note": {"objective": "Nothing here."}}}]
    reading = AsTheNoteReads(4, "objective", "creatinine 82 µmol/L", "creatinine 700 µmol/L")
    with pytest.raises(ValueError, match="does not read"):
        the_note_corrected(visits, reading)


def test_a_note_already_corrected_is_left_alone():
    visits = [{"metadata": {"event_index": 4},
               "note": {"note": {"objective": "Creatinine 700 µmol/L today."}}}]
    reading = AsTheNoteReads(4, "objective", "Creatinine 82 µmol/L", "Creatinine 700 µmol/L")
    assert the_note_corrected(visits, reading) == 0


def test_a_visit_the_chart_does_not_hold_is_refused():
    reading = AsTheNoteReads(99, "objective", "a", "b")
    with pytest.raises(ValueError, match="no event 99"):
        the_note_corrected([{"metadata": {"event_index": 4}, "note": {"note": {}}}], reading)
