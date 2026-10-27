"""A bleeding ulcer's note, its reasoning and its transfusion read from the count it caused.

Covers `let_a_bleed_be_read_from_the_count_it_caused`: eight emergency visits recorded a
haemoglobin of 3.0 to 9.0 g/dL while their notes read 11.8 to 13.1, their assessments argued from
that figure, and their plans offered a transfusion "if haemoglobin falls below 7 g/dL" that six of
them were already below.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "viz"))

import clinical_rules
from data.corpus_files import DATA_DIR
from sampling.let_a_bleed_be_read_from_the_count_it_caused import (
    AS_A_TRANSFUSION_IS_HIGHLIGHTED, AS_A_TRANSFUSION_IS_ORDERED, AS_THE_NOTE_READS,
    AS_THE_TIMELINE_READS, WHERE_THE_TRANSFUSION_WAS_GIVEN, the_transfusion_highlighted,
    the_transfusion_ordered)

THE_CHART = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
THE_ROSTER = {patient["mrn_no"]: patient for patient in
              json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
BESIDE = chr(0x202F)
STATES_A_HAEMOGLOBIN = re.compile(
    r"(?:Ha?emoglobin|\bHb|haemoglobin)[^0-9a-zA-Z]{0,14}(\d+(?:\.\d+)?)[\s" + BESIDE + r"]*g/dL")
A_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
NOTE_FIELDS = ("subjective", "objective", "assessment", "plan")
AS_HAEMOGLOBIN_IS_NAMED = ("Hemoglobin", "Haemoglobin")
# What a note said while its own count read 3.0 to 9.0 g/dL.
AS_A_NORMAL_COUNT_WAS_READ = (
    "remains above the usual transfusion threshold", "remains above the transfusion threshold",
    "within reference range), white cell count 10.4", "no clinically significant anaemia",
    "low‑normal, indicating early blood loss", "remains within acceptable range",
    "indicates mild anaemia but is not yet critically low")
# A conditional transfusion, which cannot stand where the patient is already below it.
AS_A_CONDITIONAL_TRANSFUSION_READS = re.compile(
    r"transfus\w*[^.;•\n]{0,60}(?:falls? below|falls? <|if it falls)", re.I)


def _the_visits():
    """Every corrected visit, with the patient that owns it."""
    for mrn, readings in AS_THE_NOTE_READS.items():
        for event_index in sorted({reading.event_index for reading in readings}):
            visit = next(v for v in THE_CHART[mrn]
                         if v["metadata"]["event_index"] == event_index)
            yield mrn, THE_ROSTER[mrn], visit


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
    for mrn, readings in AS_THE_NOTE_READS.items():
        for reading in readings:
            visit = next(v for v in THE_CHART[mrn]
                         if v["metadata"]["event_index"] == reading.event_index)
            written = str(visit["note"]["note"][reading.field])
            assert reading.instead in written, f"{mrn} event {reading.event_index}"


def test_no_row_replaces_a_passage_with_one_that_contains_it():
    """A replacement holding its own anchor fires again on the next run."""
    for mrn, readings in AS_THE_NOTE_READS.items():
        for reading in readings:
            assert reading.was not in reading.instead, f"{mrn} event {reading.event_index}"
    for mrn, readings in AS_THE_TIMELINE_READS.items():
        for reading in readings:
            assert reading.was not in reading.instead, f"{mrn} event {reading.event_index}"


def test_every_corrected_note_states_the_count_it_was_given():
    for mrn, _, visit in _the_visits():
        panel = _the_panel_haemoglobin(visit)
        assert panel is not None, mrn
        for field in NOTE_FIELDS:
            written = str(visit["note"]["note"].get(field) or "")
            for stated in STATES_A_HAEMOGLOBIN.finditer(written):
                lead = written[max(0, stated.start() - 40):stated.start()]
                if re.search(r"(falls|below|above|keep|<)", lead, re.I):
                    continue
                assert abs(float(stated.group(1)) - panel) < 0.1, (
                    f"{mrn} event {visit['metadata']['event_index']} [{field}]: "
                    f"{stated.group(1)} against a panel of {panel}")


def test_every_coded_bleed_arrives_anaemic():
    for mrn, _, visit in _the_visits():
        assert _the_panel_haemoglobin(visit) < clinical_rules.NORMAL_HAEMOGLOBIN_FROM, mrn


def test_no_corrected_note_still_reads_a_normal_count():
    for mrn, _, visit in _the_visits():
        prose = " ".join(str(visit["note"]["note"].get(field) or "") for field in NOTE_FIELDS)
        for claim in AS_A_NORMAL_COUNT_WAS_READ:
            assert claim not in prose, (
                f"{mrn} event {visit['metadata']['event_index']}: {claim}")


def test_a_visit_already_below_its_threshold_transfuses_rather_than_waits():
    for mrn, _, visit in _the_visits():
        event_index = visit["metadata"]["event_index"]
        ordered = [str(order.get("drug_name")) for order in visit.get("medications") or []]
        transfused = event_index in WHERE_THE_TRANSFUSION_WAS_GIVEN.get(mrn, ())
        assert (AS_A_TRANSFUSION_IS_ORDERED["drug_name"] in ordered) == transfused, (
            f"{mrn} event {event_index}: {ordered}")
        if not transfused:
            continue
        plan = str(visit["note"]["note"].get("plan") or "")
        assert not AS_A_CONDITIONAL_TRANSFUSION_READS.search(plan), (
            f"{mrn} event {event_index} still offers a conditional transfusion")


def test_every_planned_visit_follows_its_note():
    for mrn, patient, visit in _the_visits():
        event_index = visit["metadata"]["event_index"]
        for entry in patient["expected_event_timeline"]:
            if entry.get("event_index") != event_index:
                continue
            assert "Full Blood Count: within normal limits" not in json.dumps(
                entry, ensure_ascii=False), f"{mrn} event {event_index}"
            named = AS_A_TRANSFUSION_IS_HIGHLIGHTED in (
                (entry.get("key_highlights") or {}).get("medication_highlights") or [])
            assert named == (event_index in WHERE_THE_TRANSFUSION_WAS_GIVEN.get(mrn, ())), (
                f"{mrn} event {event_index}")


def test_ordering_the_transfusion_twice_orders_it_once():
    visits = [{"metadata": {"event_index": 4}, "medications": []}]
    assert the_transfusion_ordered(visits, 4) == 1
    assert the_transfusion_ordered(visits, 4) == 0
    assert len(visits[0]["medications"]) == 1


def test_highlighting_the_transfusion_twice_names_it_once():
    entry = {"event_index": 4}
    assert the_transfusion_highlighted(entry) == 1
    assert the_transfusion_highlighted(entry) == 0
    assert entry["key_highlights"]["medication_highlights"] == [AS_A_TRANSFUSION_IS_HIGHLIGHTED]


def test_a_visit_the_chart_does_not_hold_is_refused():
    with pytest.raises(ValueError, match="no event 99"):
        the_transfusion_ordered([{"metadata": {"event_index": 4}}], 99)
