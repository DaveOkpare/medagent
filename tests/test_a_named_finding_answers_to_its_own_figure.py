"""Every named finding in a note answers to the figure stated beside it.

Covers `let_a_named_finding_answer_to_its_own_figure`, and carries the audit itself: no clause in
either cohort names an abnormality and then prints the measurement that denies it. The refusals
are tested too, because the words this pass must leave alone outnumber the ones it repairs.
"""

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_named_finding_answer_to_its_own_figure import (
    AS_THE_FINDING_ANSWERS_TO_ITS_FIGURE, A_PRESSURE_CLAIMED, BESIDE,
    THE_WORDS_A_FIGURE_CAN_DENY, AsTheWordIsJudged, _as_the_word_reads, as_a_note_writes_it,
    the_figure_denies, the_finding_answered, the_findings_a_figure_denies, the_prose_of,
    the_pressures_a_reading_denies, the_sentence_around, the_visit_at)

THE_CHARTS = {"train": "emr", "eval": "emr_eval"}
# How few word-and-figure pairs in a cohort would mean the audit reads nothing rather than finds
# nothing. The charts hold 639 of them and the eval charts 150.
A_READING_WORTH_TRUSTING = {"train": 550, "eval": 120}


def the_chart(cohort):
    """One cohort's charts, as the corpus holds them."""
    return json.loads((DATA_DIR / f"{THE_CHARTS[cohort]}.json").read_text(encoding="utf-8"))


def the_prose_in(chart):
    """Every written field of every note in one chart, with the visit it belongs to."""
    for mrn, events in chart.items():
        for event in events:
            for field, written in the_prose_of(event):
                yield mrn, (event.get("metadata") or {}).get("event_index"), field, written


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_named_finding_is_denied_by_the_figure_beside_it(cohort):
    denied = [(mrn, at, field, read)
              for mrn, at, field, written in the_prose_in(the_chart(cohort))
              for read in the_findings_a_figure_denies(written)]
    assert denied == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_pressure_word_is_denied_by_the_reading_beside_it(cohort):
    denied = [(mrn, at, field, read)
              for mrn, at, field, written in the_prose_in(the_chart(cohort))
              for read in the_pressures_a_reading_denies(written)]
    assert denied == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_findings_rather_than_finding_none(cohort):
    pairs = 0
    for _, _, _, written in the_prose_in(the_chart(cohort)):
        pairs += len(A_PRESSURE_CLAIMED.findall(written))
        for row in THE_WORDS_A_FIGURE_CAN_DENY:
            pairs += len(_as_the_word_reads(row).findall(written))
    assert pairs >= A_READING_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_pass_has_settled(cohort):
    chart = the_chart(cohort)
    unsettled = [f"{row.mrn} e{row.at}"
                 for row in AS_THE_FINDING_ANSWERS_TO_ITS_FIGURE[cohort]
                 if the_finding_answered(
                     copy.deepcopy(the_visit_at(chart[row.mrn], row.at)), row)]
    assert unsettled == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_row_names_a_visit_holding_the_field_it_repairs(cohort):
    chart = the_chart(cohort)
    missing = []
    for row in AS_THE_FINDING_ANSWERS_TO_ITS_FIGURE[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None or row.field not in dict(the_prose_of(event)):
            missing.append(f"{row.mrn} e{row.at}")
    assert missing == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_row_says_why_the_chart_supports_its_reading(cohort):
    unexplained = [f"{row.mrn} e{row.at}"
                   for row in AS_THE_FINDING_ANSWERS_TO_ITS_FIGURE[cohort]
                   if len(row.because.split()) < 5]
    assert unexplained == []


def test_a_sodium_inside_its_band_is_no_longer_called_hyponatraemia():
    event = the_visit_at(the_chart("train")["PT000491"], 5)
    course = event["note"]["note"]["hospital_course_narrative"]
    assert "a sodium at the lower limit of normal" in course
    assert "hyponatraemia" not in course


def test_a_pulse_of_ninety_is_no_longer_called_tachycardic():
    event = the_visit_at(the_chart("train")["PT000431"], 10)
    course = event["note"]["note"]["hospital_course_narrative"]
    assert f"tachypnoeic (RR{BESIDE}27{BESIDE}/min) and hypoxic" in course


def test_a_pressure_in_range_is_called_what_it_is():
    event = the_visit_at(the_chart("train")["PT000218"], 15)
    course = event["note"]["note"]["hospital_course_narrative"]
    assert "and normotensive (BP 128/78)" in course
    # The tachycardia beside it is the chart's own 110 bpm and must survive the repair.
    assert f"tachycardic (PR{BESIDE}110)" in course


def test_a_problem_list_headed_for_the_opposite_finding_is_renamed():
    event = the_visit_at(the_chart("train")["PT000406"], 16)
    course = event["note"]["note"]["hospital_course_narrative"]
    assert "Glycaemic control" in course
    assert "3.1" not in course


def test_a_standing_diagnosis_of_hypertension_is_not_a_claim_about_today():
    sentence = "Essential hypertension - well controlled on current regimen (BP 118/76 mmHg)."
    assert list(the_pressures_a_reading_denies(sentence)) == []


def test_a_pressure_hypertensive_at_the_diastolic_is_left_alone():
    assert list(the_pressures_a_reading_denies("Hypertension: BP 131/94 mmHg today.")) == []


def test_a_pressure_in_the_low_normal_band_is_left_alone():
    sentence = "On arrival he was mildly hypotensive (BP 101/64 mmHg) and drowsy."
    assert list(the_pressures_a_reading_denies(sentence)) == []


def test_a_pressure_truly_denied_by_its_reading_is_read_as_denied():
    sentence = "On arrival she was mildly hypertensive (BP 120/73 mmHg) and febrile."
    assert [read[0] for read in the_pressures_a_reading_denies(sentence)] == ["hypertensive"]


def test_a_fasting_glucose_is_judged_against_its_own_threshold():
    sentence = "Modest hyperglycaemia (fasting glucose 110 mg/dL) noted."
    assert list(the_findings_a_figure_denies(sentence)) == []


def test_a_finding_the_sentence_says_is_gone_is_not_a_claim():
    sentence = "Hypoglycaemia resolved (glucose 5.2 mmol/L) after the dextrose bolus."
    assert list(the_findings_a_figure_denies(sentence)) == []


def test_a_progression_states_the_figure_it_ends_at():
    sentence = ("Vitals progressed from borderline tachycardia and low normal BP to stable "
                "normotension and HR 70 bpm by Day 3.")
    assert list(the_findings_a_figure_denies(sentence)) == []


def test_a_finding_truly_denied_by_its_figure_is_read_as_denied():
    sentence = "Full blood count showed mild leukocytosis (WBC 8.9 x10^9/L)."
    assert [read[0] for read in the_findings_a_figure_denies(sentence)] == ["leukocytosis"]


def test_a_figure_between_the_word_and_its_own_is_not_read_as_its_own():
    sentence = "He was tachycardic (119 bpm) at 06:00 and later had a pulse of 78 bpm."
    assert list(the_findings_a_figure_denies(sentence)) == []


def test_a_figure_on_its_bound_does_not_deny_its_word():
    low = AsTheWordIsJudged("x", "y", "mmol/L", None, 135, 1)
    assert the_figure_denies(136, low) is True
    assert the_figure_denies(135, low) is False
    high = AsTheWordIsJudged("x", "y", "bpm", 100, None, 5)
    assert the_figure_denies(95, high) is True
    assert the_figure_denies(96, high) is False


def test_a_sentence_is_cut_at_the_stops_either_side_of_its_word():
    written = "First one. Second has leukocytosis here. Third one."
    assert the_sentence_around(written, written.index("leukocytosis")) == (
        " Second has leukocytosis here")


def test_a_word_at_the_very_start_keeps_the_sentence_it_opens():
    written = "Leukocytosis noted today. Next."
    assert the_sentence_around(written, 0) == "Leukocytosis noted today"


def test_a_field_with_no_stop_after_the_word_runs_to_its_end():
    assert the_sentence_around("Leukocytosis noted", 0) == "Leukocytosis noted"


def test_a_dash_and_a_unit_are_written_the_way_a_note_prints_them():
    assert as_a_note_writes_it("A -- 7 mmol/L") == f"A – 7{BESIDE}mmol/L"


def test_a_note_field_that_is_not_written_prose_is_skipped():
    event = {"note": {"note": {"course": "a sentence", "stay_days": 5, "blank": ""}}}
    assert dict(the_prose_of(event)) == {"course": "a sentence"}
