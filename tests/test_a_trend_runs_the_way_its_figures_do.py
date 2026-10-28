"""Every trend in a hospital course runs the way its own two figures do.

Covers `let_a_trend_run_the_way_its_figures_do`, and carries the audit itself: no clause in either
cohort states a direction and then states two figures that go the other way.
"""

import copy
import re
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_trend_run_the_way_its_figures_do import (
    THE_SCALES_A_WORD_IS_READ_ON, the_scale_its_word_denies,
    AS_THE_TREND_IS_REDRAWN, BESIDE, FROM_ONE_FIGURE_TO_ANOTHER, THE_COURSE_OF_THE_STAY,
    as_the_notes_write_it, the_clause_stating, the_course_of, the_direction_its_figures_deny,
    the_figure_read, the_sentences_of, the_trend_redrawn, the_visit_at)

THE_CHARTS = {"train": "emr", "eval": "emr_eval"}
# How few `from ... to ...` readings in a cohort would mean the audit below is reading nothing at
# all rather than finding nothing wrong. The charts hold 482 of them and the eval charts 73.
A_READING_WORTH_TRUSTING = {"train": 400, "eval": 60}


def the_chart(cohort):
    """One cohort's charts, as the corpus holds them."""
    return json.loads((DATA_DIR / f"{THE_CHARTS[cohort]}.json").read_text(encoding="utf-8"))


def the_courses_of(chart):
    """Every hospital course in one chart, with the patient and visit it was written at."""
    for mrn, events in chart.items():
        for event in events:
            body = the_course_of(event)
            if body is not None:
                yield mrn, (event.get("metadata") or {}).get("event_index"), body


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_trend_claims_a_direction_its_own_figures_deny(cohort):
    denied = []
    for mrn, at, body in the_courses_of(the_chart(cohort)):
        for sentence in the_sentences_of(body[THE_COURSE_OF_THE_STAY]):
            read = the_direction_its_figures_deny(sentence)
            if read is not None:
                denied.append((mrn, at, read))
    assert denied == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_trends_rather_than_finding_none(cohort):
    readings = sum(len(FROM_ONE_FIGURE_TO_ANOTHER.findall(sentence))
                   for _, _, body in the_courses_of(the_chart(cohort))
                   for sentence in the_sentences_of(body[THE_COURSE_OF_THE_STAY]))
    assert readings >= A_READING_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_pass_has_settled(cohort):
    chart = the_chart(cohort)
    unsettled = [f"{row.mrn} e{row.at}" for row in AS_THE_TREND_IS_REDRAWN[cohort]
                 if the_trend_redrawn(copy.deepcopy(the_course_of(
                     the_visit_at(chart[row.mrn], row.at))), row)]
    assert unsettled == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_row_names_a_visit_that_states_a_hospital_course(cohort):
    chart = the_chart(cohort)
    missing = [f"{row.mrn} e{row.at}" for row in AS_THE_TREND_IS_REDRAWN[cohort]
               if the_course_of(the_visit_at(chart.get(row.mrn) or [], row.at) or {}) is None]
    assert missing == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_row_says_why_the_figures_it_writes_are_the_records(cohort):
    unexplained = [f"{row.mrn} e{row.at}" for row in AS_THE_TREND_IS_REDRAWN[cohort]
                   if len(row.because.split()) < 5]
    assert unexplained == []


def test_a_platelet_count_that_rose_no_longer_says_it_declined():
    body = the_course_of(the_visit_at(the_chart("train")["PT000004"], 19))
    assert "Platelets rose modestly from 150" in body[THE_COURSE_OF_THE_STAY]


def test_a_creatinine_drawn_five_times_at_one_figure_says_it_did_not_move():
    body = the_course_of(the_visit_at(the_chart("train")["PT001375"], 1))
    assert "creatinine remained at 0.24" in body[THE_COURSE_OF_THE_STAY]


def test_a_corrected_clause_is_stated_the_same_way_twice_in_one_record():
    body = the_course_of(the_visit_at(the_chart("train")["PT000393"], 1))
    course = body[THE_COURSE_OF_THE_STAY]
    assert "creatinine steady at 0.60" in course
    assert "Creat 0.90" not in course


def test_a_figure_is_written_beside_its_unit():
    assert as_the_notes_write_it("CRP fell to 74 mg/L") == f"CRP fell to 74{BESIDE}mg/L"


def test_a_figures_thousands_are_written_the_same_way():
    assert as_the_notes_write_it("13 444 /uL") == f"13{BESIDE}444{BESIDE}/µL"


def test_a_unit_is_spelled_the_way_a_chart_prints_it():
    assert as_the_notes_write_it("23 umol/L") == f"23{BESIDE}µmol/L"
    assert as_the_notes_write_it("11.5 x10^9/L") == f"11.5{BESIDE}×10⁹/L"


def test_a_word_that_is_not_a_unit_keeps_its_ordinary_space():
    assert as_the_notes_write_it("fell to 3 by the evening") == "fell to 3 by the evening"


def test_a_fall_its_figures_deny_is_read_as_one():
    read = the_direction_its_figures_deny("Creatinine fell from 23 umol/L to 37 umol/L.")
    assert read is not None and read[0] == "a fall"


def test_a_rise_its_figures_deny_is_read_as_one():
    read = the_direction_its_figures_deny("Haemoglobin rose from 10.8 g/dL to 10.7 g/dL.")
    assert read is not None and read[0] == "a rise"


def test_a_direction_its_figures_bear_out_is_not_read_as_a_contradiction():
    assert the_direction_its_figures_deny("CRP fell from 267 mg/L to 74 mg/L.") is None


def test_two_equal_figures_state_no_direction_at_all():
    assert the_direction_its_figures_deny("INR fell from 1.2 to 1.2 overnight.") is None


def test_a_clause_stating_both_a_rise_and_a_fall_is_left_alone():
    sentence = "Output rose and then fell from 600 mL to 400 mL."
    assert the_direction_its_figures_deny(sentence) is None


def test_a_direction_in_a_neighbouring_clause_is_not_read_as_this_ones():
    sentence = ("Monitoring showed a gradual fall in white cells, with creatinine moving "
                "from 0.5 mg/dL to 0.9 mg/dL.")
    assert the_direction_its_figures_deny(sentence) is None


def test_one_sentence_may_state_a_rise_and_a_fall_of_its_own():
    sentence = ("White cell count rose from 11.5 to 14.4 and CRP fell from 267 mg/L "
                "to 74 mg/L at 48 h.")
    assert the_direction_its_figures_deny(sentence) is None


def test_a_thousands_separator_is_not_read_as_two_figures():
    assert the_figure_read(f"1{BESIDE}200") == 1200.0
    assert the_figure_read("13,444") == 13444.0


def test_a_clause_is_cut_back_to_the_last_break_before_its_trend():
    sentence = "Sodium rose; creatinine fell from 0.6 to 0.9 mg/dL."
    assert the_clause_stating(sentence, sentence.index("from")).strip() == "creatinine fell"


def test_a_trend_with_no_clause_break_before_it_keeps_the_whole_sentence():
    sentence = "Creatinine fell from 0.6 to 0.9 mg/dL."
    assert the_clause_stating(sentence, sentence.index("from")) == "Creatinine fell "


def test_a_course_with_no_sentences_reads_as_none_of_them():
    assert the_sentences_of("") == ()
    assert the_sentences_of("   \n ") == ()


def test_a_visit_the_record_does_not_number_is_not_found():
    assert the_visit_at([{"metadata": {"event_index": 2}}], 3) is None


def test_a_note_that_states_no_hospital_course_offers_none():
    assert the_course_of({"note": {"note": {"subjective": "well"}}}) is None
    assert the_course_of({}) is None


# A floor under the scale audit, so that a run reading no scales cannot report no faults. A scale
# is named in every kind of note, not only in a hospital course, so this audit reads them all.
A_SCALE_WORTH_TRUSTING = {"train": 25, "eval": 10}


def the_sentences_written_of(chart):
    """Every sentence of every note in one chart, with the patient and visit it was written at."""
    for mrn, events in chart.items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for field in ((event.get("note") or {}).get("note") or {}).values():
                if isinstance(field, str):
                    for sentence in the_sentences_of(field):
                        yield mrn, at, sentence


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_scales_rather_than_finding_none(cohort):
    read = sum(1 for _, _, sentence in the_sentences_written_of(the_chart(cohort))
               for scale in THE_SCALES_A_WORD_IS_READ_ON
               if re.search(scale.named, sentence, re.I) and "from" in sentence.lower())
    assert read >= A_SCALE_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_scale_moves_against_the_word_beside_it(cohort):
    denied = [(mrn, at, the_scale_its_word_denies(sentence))
              for mrn, at, sentence in the_sentences_written_of(the_chart(cohort))
              if the_scale_its_word_denies(sentence) is not None]
    assert denied == []


def test_a_rising_early_warning_score_is_not_an_improvement():
    denied = the_scale_its_word_denies("His early warning score improved from 2 to 3 overnight.")
    assert denied is not None
    assert denied[0] == "an early warning score called an improvement"


def test_a_rising_glasgow_coma_score_is_an_improvement():
    assert the_scale_its_word_denies("GCS improved from 10 to 14 by the second day.") is None


def test_a_falling_pain_score_is_an_improvement():
    assert the_scale_its_word_denies("Pain improved from 8 to 3 after the block.") is None


def test_a_rising_pain_score_is_not_an_improvement():
    assert the_scale_its_word_denies("Pain improved from 3 to 8 after the block.") is not None


def test_a_saturation_read_on_different_oxygen_is_not_two_readings_of_one_scale():
    assert the_scale_its_word_denies(
        "SpO2 improved from 97 % on supplemental O2 to 96 % on room air.") is None


def test_a_claim_is_read_inside_its_own_clause():
    assert the_scale_its_word_denies("SpO2 improved from 95 % and RR fell to 18.") is None


def test_a_scale_without_a_direction_word_is_left_alone():
    assert the_scale_its_word_denies("Early warning score went from 2 to 3.") is None


def test_a_scale_that_did_not_move_is_left_alone():
    assert the_scale_its_word_denies("Pain improved from 4 to 4 overnight.") is None


def test_every_scale_names_which_way_better_runs():
    assert all(scale.better_is in (-1, 1) for scale in THE_SCALES_A_WORD_IS_READ_ON)
