"""Every panel carries a name, and every panel listed was run.

Covers `let_a_panel_carry_the_name_its_indication_gives`, and carries the audit itself: in neither
cohort is a panel left without a name, and no panel is listed with neither a name nor a result.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_panel_carry_the_name_its_indication_gives import (
    COHORT_FILES, has_no_name, named, the_highlights_that_name_a_test, the_name_and_when,
    the_panels_that_were_run)

THE_CHARTS = {cohort: json.loads((DATA_DIR / chart).read_text(encoding="utf-8"))
              for cohort, (_, chart) in COHORT_FILES.items()}
THE_RECORDS = {cohort: json.loads((DATA_DIR / seeds).read_text(encoding="utf-8"))
               for cohort, (seeds, _) in COHORT_FILES.items()}
A_PANEL_WORTH_TRUSTING = {"train": 10000, "eval": 2000}


def the_panels_of(cohort):
    """Every panel in one chart, with the patient and visit it was drawn at."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for panel in event.get("lab_results") or []:
                yield mrn, at, panel


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_panels_rather_than_finding_none(cohort):
    assert len(list(the_panels_of(cohort))) >= A_PANEL_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_panel_is_left_without_a_name(cohort):
    nameless = [(mrn, at, panel.get("indication"), len(panel.get("metrics") or []))
                for mrn, at, panel in the_panels_of(cohort) if has_no_name(panel)]
    assert nameless == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_panel_is_listed_with_neither_a_name_nor_a_result(cohort):
    empty = [(mrn, at, panel.get("indication")) for mrn, at, panel in the_panels_of(cohort)
             if has_no_name(panel) and not (panel.get("metrics") or [])]
    assert empty == []


@pytest.mark.parametrize("written", ["None", "none", "", "   ", None])
def test_a_panel_says_it_has_no_name_in_each_of_its_ways(written):
    assert has_no_name({"panel_name": written})


def test_a_named_panel_is_not_nameless():
    assert has_no_name({"panel_name": "Full Blood Count"}) is False


@pytest.mark.parametrize("indication, expected", [
    ("Electrolytes and Renal Function – 0 h",
     ("Electrolytes and Renal Function", "0 h")),
    ("Full Blood Count – Day 1", ("Full Blood Count", "Day 1")),
    ("Arterial Blood Gas - Arrival", ("Arterial Blood Gas", "Arrival")),
])
def test_an_indication_naming_a_panel_and_a_draw_is_read_apart(indication, expected):
    assert the_name_and_when(indication) == expected


def test_an_indication_naming_only_a_reason_names_no_panel():
    assert the_name_and_when("Routine baseline screening") is None


def test_a_panel_takes_the_name_and_keeps_the_draw():
    panel = {"panel_name": "None", "indication": "Full Blood Count – Day 2",
             "metrics": [{"name": "Hb"}]}
    assert named(panel) == "a panel named by its own indication"
    assert panel["panel_name"] == "Full Blood Count"
    assert panel["indication"] == "Day 2"


def test_a_panel_whose_indication_names_no_panel_keeps_its_indication():
    panel = {"panel_name": "None", "indication": "Initial assessment", "metrics": [{"name": "Hb"}]}
    assert named(panel) is None
    assert panel["indication"] == "Initial assessment"


def test_a_nameless_panel_with_no_result_is_dropped():
    event = {"lab_results": [{"panel_name": "Full Blood Count", "metrics": [{"name": "Hb"}]},
                             {"panel_name": "None", "indication": "Routine", "metrics": []}]}
    assert the_panels_that_were_run(event) == 1
    assert [panel["panel_name"] for panel in event["lab_results"]] == ["Full Blood Count"]


def test_a_named_panel_with_no_result_is_kept():
    event = {"lab_results": [{"panel_name": "Blood Culture", "metrics": []}]}
    assert the_panels_that_were_run(event) == 0
    assert len(event["lab_results"]) == 1


def test_a_visit_with_no_panels_drops_nothing():
    assert the_panels_that_were_run({}) == 0
    assert the_panels_that_were_run({"lab_results": []}) == 0


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_highlight_names_no_test_at_all(cohort):
    nameless = [(patient["mrn_no"], entry.get("event_index"), line)
                for patient in THE_RECORDS[cohort]
                for entry in patient.get("expected_event_timeline") or []
                for line in (entry.get("key_highlights") or {}).get("lab_highlights") or []
                if has_no_name({"panel_name": line.split(":", 1)[0]})]
    assert nameless == []


def test_a_highlight_naming_no_test_is_dropped_with_its_panel():
    entry = {"key_highlights": {"lab_highlights": [
        "Full Blood Count: repeated through the stay", "None: repeated through the stay"]}}
    assert the_highlights_that_name_a_test(entry) == 1
    assert entry["key_highlights"]["lab_highlights"] == [
        "Full Blood Count: repeated through the stay"]


def test_an_entry_whose_highlights_all_name_a_test_is_left_alone():
    entry = {"key_highlights": {"lab_highlights": ["Full Blood Count: within normal limits"]}}
    assert the_highlights_that_name_a_test(entry) == 0


def test_an_entry_with_no_highlights_drops_nothing():
    assert the_highlights_that_name_a_test({}) == 0
    assert the_highlights_that_name_a_test({"key_highlights": {"lab_highlights": []}}) == 0
