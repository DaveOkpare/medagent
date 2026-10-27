"""A note quotes the blood count drawn at its own visit, and argues from that one.

Covers `let_a_note_quote_the_blood_count_it_was_given`: fifteen notes stated a haemoglobin four
grams a decilitre or more from the panel beside them, and most of them argued from the misquotation
-- "persistent anaemia (Hb 8.9 g/dL)" at a count of 14.8, "no evidence of anaemia" at a sickle cell
count of 6.0.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_note_quote_the_blood_count_it_was_given import (
    AS_THE_NOTE_READS, AS_THE_TIMELINE_READS, AsTheNoteReads, AsTheTimelineReads,
    the_highlight_corrected, the_note_corrected)

THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
THE_ROSTERS = {name: {patient["mrn_no"]: patient for patient in
                      json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))}
               for name in ("patients", "patient_eval")}
BESIDE = chr(0x202F)
STATES_A_HAEMOGLOBIN = re.compile(
    r"(?:ha?emoglobin|\bHb)[^0-9a-zA-Z]{0,14}(\d+(?:\.\d+)?)[\s" + BESIDE + r"]*g/dL", re.I)
# A comparator or a change word before the figure makes it a threshold, not a result.
A_THRESHOLD = re.compile(
    r"(>|<|≥|≤|rise|rising|risen|increase|drop|fall|falling|above|below|exceed|"
    r"more than|less than|target|aim|threshold|worsen|transfus)", re.I)
A_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
NOTE_FIELDS = ("subjective", "objective", "assessment", "plan")
AS_HAEMOGLOBIN_IS_NAMED = ("Hemoglobin", "Haemoglobin")
# The gap that made a note and its panel two different measurements.
A_DIFFERENT_COUNT_FROM = 4.0


def _the_visits():
    """Every corrected visit, with its patient and the chart that holds it."""
    for chart, roster in ((THE_CHARTS["emr"], THE_ROSTERS["patients"]),
                          (THE_CHARTS["emr_eval"], THE_ROSTERS["patient_eval"])):
        for mrn, readings in AS_THE_NOTE_READS.items():
            if mrn not in chart:
                continue
            for event_index in sorted({reading.event_index for reading in readings}):
                visit = next(v for v in chart[mrn]
                             if v["metadata"]["event_index"] == event_index)
                yield mrn, roster[mrn], visit


def _the_panel_haemoglobin(visit):
    """The haemoglobin the laboratory sent back for this visit."""
    for panel in visit.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if str(metric.get("name")) in AS_HAEMOGLOBIN_IS_NAMED:
                found = A_NUMBER.search(str(metric.get("observed_value") or ""))
                if found:
                    return float(found.group())
    return None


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


def test_no_corrected_note_states_a_different_count_from_its_panel():
    for mrn, _, visit in _the_visits():
        panel = _the_panel_haemoglobin(visit)
        assert panel is not None, mrn
        for field in NOTE_FIELDS:
            written = str(visit["note"]["note"].get(field) or "")
            for stated in STATES_A_HAEMOGLOBIN.finditer(written):
                lead = written[max(0, stated.start() - 60):stated.start() + 24]
                if A_THRESHOLD.search(lead):
                    continue
                assert abs(float(stated.group(1)) - panel) < A_DIFFERENT_COUNT_FROM, (
                    f"{mrn} event {visit['metadata']['event_index']} [{field}]: "
                    f"{stated.group(1)} against a panel of {panel}")


def test_no_corrected_note_names_an_anaemia_its_count_denies():
    """An anaemia stated with a figure beside it -- "anaemia (Hb 9.5 g/dL)" -- names its own count.

    A bare word is not checked: a plan that says "if symptoms of anaemia persist" is a precaution
    rather than a claim about today, and reading it as one is how a predicate over-reports.
    """
    named = re.compile(r"an[ae]emia\s*\((?:Hb|ha?emoglobin)[^0-9]{0,4}"
                       r"(\d+(?:\.\d+)?)[\s" + BESIDE + r"]*g/dL\)", re.I)
    for mrn, _, visit in _the_visits():
        panel = _the_panel_haemoglobin(visit)
        for field in NOTE_FIELDS:
            for claimed in named.finditer(str(visit["note"]["note"].get(field) or "")):
                assert float(claimed.group(1)) == panel, (
                    f"{mrn} event {visit['metadata']['event_index']}: {claimed.group(0)}")
                assert panel < 11.5, (
                    f"{mrn} event {visit['metadata']['event_index']}: {claimed.group(0)}")


def test_no_corrected_timeline_reads_from_the_figure_its_note_has_lost():
    for roster in THE_ROSTERS.values():
        for mrn, readings in AS_THE_TIMELINE_READS.items():
            if mrn not in roster:
                continue
            for reading in readings:
                entries = [entry for entry in roster[mrn]["expected_event_timeline"]
                           if entry.get("event_index") == reading.event_index]
                assert entries, mrn
                for entry in entries:
                    assert reading.was not in json.dumps(entry, ensure_ascii=False), (
                        f"{mrn} event {reading.event_index}")


def test_a_note_that_does_not_read_its_passage_is_refused():
    visits = [{"metadata": {"event_index": 3}, "note": {"note": {"objective": "Nothing here."}}}]
    reading = AsTheNoteReads(3, "objective", "Hb 8.9 g/dL", "Hb 13.3 g/dL")
    with pytest.raises(ValueError, match="does not read"):
        the_note_corrected(visits, reading)


def test_a_note_already_corrected_is_left_alone():
    visits = [{"metadata": {"event_index": 3},
               "note": {"note": {"objective": "Labs: Hb 13.3 g/dL today."}}}]
    reading = AsTheNoteReads(3, "objective", "Hb 8.9 g/dL", "Hb 13.3 g/dL")
    assert the_note_corrected(visits, reading) == 0


def test_a_visit_the_chart_does_not_hold_is_refused():
    reading = AsTheNoteReads(99, "objective", "a", "b")
    with pytest.raises(ValueError, match="no event 99"):
        the_note_corrected([{"metadata": {"event_index": 3}, "note": {"note": {}}}], reading)


def test_a_highlight_is_replaced_only_where_it_reads_exactly():
    reading = AsTheTimelineReads(7, "lab_highlights", "Full Blood Count: within normal limits",
                                 "Full Blood Count: Hemoglobin 6 g/dL")
    entry = {"event_index": 7, "key_highlights": {"lab_highlights": [
        "Full Blood Count: within normal limits", "Random Blood Glucose: within normal limits"]}}
    assert the_highlight_corrected(entry, reading) == 1
    assert entry["key_highlights"]["lab_highlights"] == [
        "Full Blood Count: Hemoglobin 6 g/dL", "Random Blood Glucose: within normal limits"]
    assert the_highlight_corrected(entry, reading) == 0
