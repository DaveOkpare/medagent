"""No note opens with the builder's own date offset."""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sampling.let_a_note_open_the_way_a_clinician_wrote_it import (
    AS_A_REWRITE_IS_REPORTED,
    AS_THE_LABEL_BECOMES_A_CLAUSE,
    A_BUILD_STEP_AS_A_LABEL,
    settled,
    the_label_cut,
    the_label_rewritten,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}


def _read(filename: str) -> Any:
    """One corpus file."""
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


THE_RECORDS = {cohort: _read(patients) for cohort, (patients, _emr) in COHORT_FILES.items()}
THE_VISITS = {cohort: _read(emr) for cohort, (_patients, emr) in COHORT_FILES.items()}


def _as_a_visit(**fields: str) -> Dict[str, Any]:
    """One visit whose note holds the given fields."""
    return {"metadata": {"event_index": 1}, "note": {"note": dict(fields)}}


@pytest.mark.parametrize("written", [
    "Visit: -54 months (outpatient clinic). The patient was informed.",
    "Visit date: -1 month. Khaled reports a steady taper.",
    "Visit -3 weeks (outpatient clinic). Theoneste reports feeling well.",
    "Date of encounter: -16 months (routine outpatient review). Vitals on arrival: BP 118/76.",
    "Visit date: -7 years (outpatient routine follow‑up). The patient reports feeling well.",
    "Visit: -3 weeks (Outpatient Clinic). Enock reports home readings.",
])
def test_every_spelling_of_the_label_is_cut(written: str) -> None:
    visit = _as_a_visit(subjective=written)
    assert the_label_cut(visit) == 1
    left = visit["note"]["note"]["subjective"]
    assert not A_BUILD_STEP_AS_A_LABEL.search(left)
    assert left[0].isupper(), left


def test_the_cut_keeps_every_sentence_after_the_label() -> None:
    """The body stops at the label's own full stop, so what follows is never taken with it."""
    visit = _as_a_visit(subjective=("Visit: -54 months (outpatient clinic). One sentence. "
                                    "And a second. And a third."))
    assert the_label_cut(visit) == 1
    assert visit["note"]["note"]["subjective"] == "One sentence. And a second. And a third."


def test_cutting_twice_cuts_once() -> None:
    visit = _as_a_visit(subjective="Visit: -5 weeks. She reports feeling well.")
    assert the_label_cut(visit) == 1
    assert the_label_cut(visit) == 0


def test_a_label_on_a_line_of_its_own_inside_a_field_is_cut() -> None:
    visit = _as_a_visit(daily_notes="Day 1 stable.\nVisit: -2 months (clinic). Reviewed today.")
    assert the_label_cut(visit) == 1
    assert "Visit: -2 months" not in visit["note"]["note"]["daily_notes"]
    assert "Day 1 stable." in visit["note"]["note"]["daily_notes"]


@pytest.mark.parametrize("written", [
    "- 15 months ago: Severe inpatient admission for bipolar depression.",
    "She was seen 12 months ago and reported no symptoms.",
    "Review in 4 weeks or sooner if symptoms worsen.",
    "Follow‑up in six months for chronic disease review.",
    "Collateral: None; patient declined involvement of family.",
    "Imaging: None performed.",
])
def test_an_interval_a_note_properly_states_is_left_alone(written: str) -> None:
    """A bullet counting back from today is how a note states an interval; the corpus holds 300."""
    visit = _as_a_visit(subjective=written)
    assert the_label_cut(visit) == 0
    assert visit["note"]["note"]["subjective"] == written


def test_a_visit_with_no_note_reports_nothing() -> None:
    assert the_label_cut({}) == 0
    assert the_label_cut({"note": {}}) == 0


def test_the_label_holding_a_clause_becomes_that_clause() -> None:
    mrn, at, field, written, instead = AS_THE_LABEL_BECOMES_A_CLAUSE[0]
    visit = {"metadata": {"event_index": at}, "note": {"note": {field: written + " the rest."}}}
    assert the_label_rewritten(visit, field, written, instead) == 1
    assert visit["note"]["note"][field] == instead + " the rest."
    assert the_label_rewritten(visit, field, written, instead) == 0


def test_a_stale_rewrite_row_raises_rather_than_passing_silently() -> None:
    visit = {"metadata": {"event_index": 1}, "note": {"note": {"subjective": "Something else."}}}
    with pytest.raises(ValueError):
        the_label_rewritten(visit, "subjective", "Visit: -1 month.", "At this visit,")


def test_a_rewrite_row_on_a_field_the_visit_lacks_raises() -> None:
    visit = {"metadata": {"event_index": 1}, "note": {"note": {}}}
    with pytest.raises(ValueError):
        the_label_rewritten(visit, "subjective", "Visit: -1 month.", "At this visit,")


def test_a_record_with_no_visits_reports_nothing() -> None:
    assert settled({"mrn_no": "PT000045"}, []) == {}
    assert settled({}, []) == {}


def test_every_repair_name_is_distinct_and_gates_the_write() -> None:
    assert len(AS_A_REWRITE_IS_REPORTED) == len(set(AS_A_REWRITE_IS_REPORTED)) == 2


def test_no_rewrite_row_turns_a_passage_into_itself() -> None:
    for _mrn, _at, _field, written, instead in AS_THE_LABEL_BECOMES_A_CLAUSE:
        assert written != instead


def test_the_rewritten_labels_keep_what_no_field_holds() -> None:
    """Each of the two states something `date_offset` and `setting` do not."""
    clauses = [instead for _mrn, _at, _field, _written, instead
               in AS_THE_LABEL_BECOMES_A_CLAUSE]
    assert any("amputation" in clause for clause in clauses)
    assert all(not A_BUILD_STEP_AS_A_LABEL.search(clause) for clause in clauses)


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_note_in_the_corpus_opens_with_a_build_step(cohort: str) -> None:
    labelled = [(mrn, visit["metadata"]["event_index"], field)
                for mrn, chart in THE_VISITS[cohort].items() for visit in chart
                for field, written in ((visit.get("note") or {}).get("note") or {}).items()
                if isinstance(written, str) and A_BUILD_STEP_AS_A_LABEL.search(written)]
    assert labelled == []


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_summary_carries_a_build_step_either(cohort: str) -> None:
    labelled = [(profile["mrn_no"], planned.get("event_index"))
                for profile in THE_RECORDS[cohort]
                for planned in profile.get("expected_event_timeline") or ()
                if A_BUILD_STEP_AS_A_LABEL.search(str(planned.get("encounter_summary") or ""))]
    assert labelled == []


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_the_notes_still_state_the_intervals_a_note_may_state(cohort: str) -> None:
    """The refusal, as a count: cutting the labels must not have touched these."""
    an_interval = re.compile(r"\d{1,3}\s?(?:month|year|week|day)s? ago\b", re.I)
    stated = sum(len(an_interval.findall(written))
                 for chart in THE_VISITS[cohort].values() for visit in chart
                 for written in ((visit.get("note") or {}).get("note") or {}).values()
                 if isinstance(written, str))
    assert stated >= 100


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_the_corpus_leaves_this_pass_nothing_to_report(cohort: str) -> None:
    """The whole report, not only the repairs: a settled corpus answers with an empty dict."""
    reported: Dict[str, int] = {}
    for record in THE_RECORDS[cohort]:
        for name, how_many in settled(record,
                                      THE_VISITS[cohort].get(record["mrn_no"]) or []).items():
            reported[name] = reported.get(name, 0) + how_many
    assert reported == {}, reported
