"""A note's renal line reads the panel drawn at the same visit.

Covers `let_the_renal_line_read_the_panel_it_sits_under`: the corpus default "creatinine 82 umol/L,
urea 4.6 mmol/L, potassium 4.1 mmol/L, sodium 138 mmol/L", called normal, in sixteen notes whose
panels hold something else -- including four creatinines an audit had suppressed because the
analyte printed before them carried a comparator of its own.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_the_renal_line_read_the_panel_it_sits_under import (
    AS_THE_NOTE_READS, AsTheNoteReads, the_note_corrected)

THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
BESIDE = chr(0x202F)
STATES_A_CREATININE = re.compile(
    r"creatinine([^0-9a-zA-Z]{0,14})(\d+(?:\.\d+)?)[\s" + BESIDE
    + r"]*(mg/dL|µmol/L|umol/L|μmol/L)", re.I)
A_COMPARATOR = re.compile(r"[<>≥≤]")
A_CHANGE = re.compile(
    r"(rise|increas|drop|fall|above|below|exceed|more than|less than|target|aim|threshold|"
    r"worsen|keep|once|until|if\b)", re.I)
A_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
NOTE_FIELDS = ("subjective", "objective", "assessment", "plan")
MICROMOLES_PER_MILLIGRAM_PER_DECILITRE = 88.4
# Where kidney failure starts, and where a figure stops being a plausible reading for it.
A_FAILING_KIDNEY_FROM = 3.0
A_WORKING_KIDNEY_BELOW = 2.0
# Separators that bound one analyte's clause, so the comparator of the analyte before it is not
# read as this one's.
A_CLAUSE_ENDS_AT = (";", ",", ".", "\n", "(", ")")


def _in_milligrams(figure: float, unit: str) -> float:
    """One creatinine in milligrams per decilitre, whichever unit it was written in."""
    return (figure / MICROMOLES_PER_MILLIGRAM_PER_DECILITRE
            if "mol" in unit.lower() else figure)


def the_clause_before(written: str, start: int) -> str:
    """The words of this analyte's own clause, bounded by the nearest separator before it."""
    cut = max(written.rfind(separator, 0, start) for separator in A_CLAUSE_ENDS_AT)
    return written[cut + 1:start] if cut >= 0 else written[:start]


def is_a_threshold(written: str, stated: re.Match) -> bool:
    """Whether this figure is a threshold to watch for rather than a result.

    A comparator may sit between the analyte's name and the figure ("creatinine >0.3 mg/dL") or the
    clause may ask for a change ("a rise in creatinine"). Nothing earlier in the sentence counts:
    the "<4.0" of a PSA printed first is not this creatinine's.

    Args:
        written: The note field.
        stated: The match, whose first group is the gap between the name and the figure.

    Returns:
        `True` if the figure is a threshold.
    """
    return bool(A_COMPARATOR.search(stated.group(1))
                or A_CHANGE.search(the_clause_before(written, stated.start())))


def _the_draws(visit):
    """Every serum creatinine the laboratory measured at this visit, in mg/dL."""
    found = []
    for panel in visit.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            name = str(metric.get("name") or "")
            written = str(metric.get("observed_value") or "")
            if ("reatinin" in name and A_NUMBER.search(written)
                    and not any(word in name.lower() for word in
                                ("ratio", "urine", "albumin", "clearance", "protein"))):
                found.append(_in_milligrams(float(A_NUMBER.search(written).group()), written))
    return found


def test_no_note_reads_a_working_kidney_where_its_panel_is_in_failure():
    for chart in THE_CHARTS.values():
        for mrn, visits in chart.items():
            for visit in visits:
                drawn = _the_draws(visit)
                if not drawn or max(drawn) < A_FAILING_KIDNEY_FROM:
                    continue
                for field in NOTE_FIELDS:
                    written = str(visit["note"]["note"].get(field) or "")
                    for stated in STATES_A_CREATININE.finditer(written):
                        if is_a_threshold(written, stated):
                            continue
                        said = _in_milligrams(float(stated.group(2)), stated.group(3))
                        assert said >= A_WORKING_KIDNEY_BELOW, (
                            f"{mrn} event {visit['metadata']['event_index']} [{field}]: "
                            f"{stated.group(0)} against draws {[round(x, 1) for x in drawn]}")


def test_a_comparator_belonging_to_the_analyte_before_does_not_hide_this_one():
    written = ("PSA total 2.9 ng/mL (reference <4.0 ng/mL, normal); "
               "Creatinine 82 µmol/L (53‑106, normal)")
    stated = STATES_A_CREATININE.search(written)
    assert stated is not None
    assert not is_a_threshold(written, stated)


def test_a_comparator_of_this_analyte_still_hides_it():
    written = "Return if a rapid rise in serum creatinine (>0.3 mg/dL within 2 weeks) occurs"
    stated = STATES_A_CREATININE.search(written)
    assert stated is not None
    assert is_a_threshold(written, stated)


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


def test_every_corrected_sodium_is_a_draw_of_its_own_visit():
    states_a_sodium = re.compile(
        r"(?:[Ss]odium|\bNa\+|\bNa⁺)[^0-9a-zA-Z]{0,14}(\d+(?:\.\d+)?)[\s" + BESIDE
        + r"]*mmol/L")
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
                         if "odium" in str(metric.get("name"))
                         and A_NUMBER.search(str(metric.get("observed_value") or ""))]
                for stated in states_a_sodium.finditer(reading.instead):
                    assert any(abs(float(stated.group(1)) - measured) < 0.5
                               for measured in drawn), (
                        f"{mrn} event {reading.event_index}: wrote {stated.group(1)} "
                        f"for draws {drawn}")


def test_no_row_replaces_a_passage_with_one_that_contains_it():
    for mrn, readings in AS_THE_NOTE_READS.items():
        for reading in readings:
            assert reading.was not in reading.instead, f"{mrn} event {reading.event_index}"


def test_a_note_that_does_not_read_its_passage_is_refused():
    visits = [{"metadata": {"event_index": 5}, "note": {"note": {"objective": "Nothing here."}}}]
    reading = AsTheNoteReads(5, "objective", "Sodium 136 mmol/L", "Sodium 131 mmol/L")
    with pytest.raises(ValueError, match="does not read"):
        the_note_corrected(visits, reading)


def test_a_note_already_corrected_is_left_alone():
    visits = [{"metadata": {"event_index": 5},
               "note": {"note": {"objective": "Sodium 131 mmol/L (low)."}}}]
    reading = AsTheNoteReads(5, "objective", "Sodium 136 mmol/L", "Sodium 131 mmol/L")
    assert the_note_corrected(visits, reading) == 0


def test_a_visit_the_chart_does_not_hold_is_refused():
    reading = AsTheNoteReads(99, "objective", "a", "b")
    with pytest.raises(ValueError, match="no event 99"):
        the_note_corrected([{"metadata": {"event_index": 5}, "note": {"note": {}}}], reading)
