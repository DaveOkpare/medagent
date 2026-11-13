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
    AN_ADULT_FROM, AS_THE_FINDING_ANSWERS_TO_ITS_FIGURE, A_PRESSURE_CLAIMED,
    A_PULSE_CLAIMED, A_PULSE_IS_DENIED_AT, BESIDE, THE_WORDS_A_FIGURE_CAN_DENY,
    AsTheWordIsJudged, _as_the_word_reads, as_a_note_writes_it, the_figure_denies,
    the_finding_answered, the_findings_a_figure_denies, the_prose_of,
    the_pressures_a_reading_denies, the_pulses_a_figure_denies, the_sentence_around,
    the_visit_at)

THE_CHARTS = {"train": "emr", "eval": "emr_eval"}
THE_PROFILES = {"train": "patients", "eval": "patient_eval"}
# A paediatric claim the pass leaves alone, because a well child's pulse reaches these figures.
# PT000604's was the twenty-third and is the one the pass repairs, because its 72 bpm appears
# nowhere in the record and so needs no paediatric band to decide.
A_PAEDIATRIC_CLAIM_LEFT_ALONE = 22
# An adult claim between the denial line and a hundred, where the hedged word is ordinary clinical
# language. PT000112's 95 bpm was the tenth and is repaired, its figure being absent too. The eight
# remaining all read 99 or 100; PT000266's 92 was the ninth, and `mild tachycardia` is not a hedge
# at that distance, so `let_a_rate_word_answer_to_the_figure_beside_it` corrected it by hand.
# Two more left the band rather than the corpus: PT001027 and PT001039 each hedged a 99 beside a
# pressure of 80/50, and `let_a_shocked_heart_answer_to_its_own_pressure` gave both the pulse that
# pressure asks for, so their notes now read 116 and 132 and need no hedge at all.
A_CLAIM_ON_THE_THRESHOLD_LEFT_ALONE = 6
# How few word-and-figure pairs in a cohort would mean the audit reads nothing rather than finds
# nothing. The charts hold 639 of them and the eval charts 150.
A_READING_WORTH_TRUSTING = {"train": 550, "eval": 120}
# How few pressure pairs would mean the name was never made optional. The named-only pattern read
# 293 across both cohorts and the widened one reads 519.
A_PRESSURE_PAIR_WORTH_TRUSTING = {"train": 380, "eval": 90}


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
def test_no_adult_pressure_word_is_denied_by_the_reading_beside_it(cohort):
    ages = the_ages_in(cohort)
    denied = [(mrn, at, field, read)
              for mrn, at, field, written in the_prose_in(the_chart(cohort))
              for read in the_pressures_a_reading_denies(written, ages.get(mrn))]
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
    assert list(the_pressures_a_reading_denies(sentence, 40)) == []


def test_a_pressure_hypertensive_at_the_diastolic_is_left_alone():
    assert list(the_pressures_a_reading_denies("Hypertension: BP 131/94 mmHg today.",
                                               40)) == []


def test_a_pressure_in_the_low_normal_band_is_left_alone():
    sentence = "On arrival he was mildly hypotensive (BP 101/64 mmHg) and drowsy."
    assert list(the_pressures_a_reading_denies(sentence, 40)) == []


def test_a_pressure_truly_denied_by_its_reading_is_read_as_denied():
    sentence = "On arrival she was mildly hypertensive (BP 120/73 mmHg) and febrile."
    assert [read[0] for read in the_pressures_a_reading_denies(sentence, 40)] == ["hypertensive"]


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


def the_ages_in(cohort):
    """Every record's age in one cohort."""
    profiles = json.loads(
        (DATA_DIR / f"{THE_PROFILES[cohort]}.json").read_text(encoding="utf-8"))
    return {one["mrn_no"]: one.get("age") for one in profiles}


def test_a_pulse_word_is_read_with_no_measurement_name_in_front_of_its_figure():
    """The reading the table above cannot make, because it looks for the name between the two."""
    assert list(the_findings_a_figure_denies("She was tachycardic (85 bpm) on arrival.")) == []
    read = list(the_pulses_a_figure_denies("She was tachycardic (85 bpm) on arrival.", 40))
    assert [(word, pulse) for word, pulse, _sentence in read] == [("tachycardic", 85.0)]


@pytest.mark.parametrize("written", [
    "mildly tachycardic (85 bpm)",
    "tachycardic 85 bpm,",
    "tachycardia (PR 85 bpm)",
    "tachycardia up to 85 bpm",
    "tachycardic (pulse of 85 bpm)",
    "tachycardia 85 beats per minute",
])
def test_every_spelling_of_the_claim_is_read(written):
    assert [pulse for _word, pulse, _sentence in the_pulses_a_figure_denies(written, 40)] == [85.0]


def test_a_pulse_that_bears_the_word_out_is_not_read():
    assert list(the_pulses_a_figure_denies("She was tachycardic (118 bpm).", 40)) == []


def test_a_pulse_on_the_threshold_is_not_read():
    """A hundred is where the word becomes ordinary, so the margin stops below it."""
    read = f"She was mildly tachycardic ({A_PULSE_IS_DENIED_AT + 1:.0f} bpm)."
    assert list(the_pulses_a_figure_denies(read, 40)) == []


def test_a_childs_pulse_is_not_read_at_all():
    """A well infant's pulse reaches a hundred and sixty, so the adult bound would deny it."""
    written = "He was tachycardic (85 bpm) on arrival."
    assert list(the_pulses_a_figure_denies(written, AN_ADULT_FROM - 1)) == []
    assert list(the_pulses_a_figure_denies(written, 0.25)) == []
    assert list(the_pulses_a_figure_denies(written, None)) == []
    assert list(the_pulses_a_figure_denies(written, AN_ADULT_FROM)) != []


def test_a_resolved_or_denied_pulse_claim_is_not_read():
    assert list(the_pulses_a_figure_denies(
        "The tachycardia resolved (PR 85 bpm) by the evening.", 40)) == []
    assert list(the_pulses_a_figure_denies(
        "There was no tachycardia (85 bpm) at any round.", 40)) == []


def test_a_pulse_claim_read_from_a_progression_is_not_read():
    """A sentence carrying a pulse from one state to another states the second figure."""
    assert list(the_pulses_a_figure_denies(
        "Vitals progressed from tachycardic (125 bpm) to 85 bpm by Day 3.", 40)) == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_adult_pulse_word_is_denied_by_the_figure_beside_it(cohort):
    ages = the_ages_in(cohort)
    denied = [(mrn, at, field, read)
              for mrn, at, field, written in the_prose_in(the_chart(cohort))
              for read in the_pulses_a_figure_denies(written, ages.get(mrn))]
    assert denied == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_pulse_reading_reads_the_claims_rather_than_finding_none(cohort):
    """A claim the regex cannot see would make the audit above vacuous."""
    claims = sum(len(A_PULSE_CLAIMED.findall(written))
                 for _, _, _, written in the_prose_in(the_chart(cohort)))
    assert claims >= 10


def test_the_paediatric_claims_the_corpus_keeps_are_still_there():
    """The refusal is the point: these are the top of a normal band, not a contradiction.

    A two-month-old at 157 bpm in septic shock and a five-year-old at 132 with a spreading
    cellulitis are both reasonably called tachycardic, so the pass does not read a child at all
    and the claims have to still be there.
    """
    kept = 0
    for cohort in THE_CHARTS:
        ages = the_ages_in(cohort)
        for mrn, _at, _field, written in the_prose_in(the_chart(cohort)):
            age = ages.get(mrn)
            if age is not None and age < AN_ADULT_FROM:
                kept += len(A_PULSE_CLAIMED.findall(written))
    assert kept == A_PAEDIATRIC_CLAIM_LEFT_ALONE


def test_the_adult_claims_on_the_threshold_are_still_there():
    """99 and 100 bpm, where a hedged word is how a clinician writes it."""
    on_the_line = 0
    for cohort in THE_CHARTS:
        ages = the_ages_in(cohort)
        for mrn, _at, _field, written in the_prose_in(the_chart(cohort)):
            if (ages.get(mrn) or 0) < AN_ADULT_FROM:
                continue
            on_the_line += sum(1 for found in A_PULSE_CLAIMED.finditer(written)
                               if A_PULSE_IS_DENIED_AT < float(found.group(2)) <= 100)
    assert on_the_line == A_CLAIM_ON_THE_THRESHOLD_LEFT_ALONE


def test_a_pressure_word_is_read_with_no_measurement_name_in_front_of_its_reading():
    """The reading the named form could not make, which is the commonest spelling in the notes."""
    sentence = "On arrival she was febrile, hypertensive (116/76 mmHg) and in pain."
    assert [read[0] for read in the_pressures_a_reading_denies(sentence, 40)] == ["hypertensive"]


def test_a_self_denying_pressure_phrase_is_read_as_denied():
    """"hypertensive within normal limits" is two claims, and the second is the record's."""
    sentence = "She was hypertensive within normal limits (120/76 mmHg), heart rate 78 bpm."
    assert [read[0] for read in the_pressures_a_reading_denies(sentence, 40)] == ["hypertensive"]


def test_a_pressure_target_is_not_a_reading():
    """"aim for BP <130/80" measures nothing, so it cannot deny the heading above it."""
    for sentence in ("Hypertension: Reinforce low-salt diet, aim for BP <130/80 mmHg.",
                     "Hypertension: target BP 130/80 mmHg.",
                     "Hypotension: keep BP above 100/60 mmHg.",
                     "Hypertension: maintain BP below 140/90 mmHg."):
        assert list(the_pressures_a_reading_denies(sentence, 40)) == [], sentence


def test_a_childs_pressure_is_not_read_at_all():
    """A well two-year-old runs at 90/55, which the adult bound would call hypotensive."""
    sentence = "He was hypotensive (118/76 mmHg) on arrival."
    assert list(the_pressures_a_reading_denies(sentence, AN_ADULT_FROM - 1)) == []
    assert list(the_pressures_a_reading_denies(sentence, 2)) == []
    assert list(the_pressures_a_reading_denies(sentence, None)) == []
    assert list(the_pressures_a_reading_denies(sentence, AN_ADULT_FROM)) != []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_pressure_reading_reads_more_pairs_than_the_named_form_did(cohort):
    """The widening is the point: a minimum that the named-only pattern could not have met."""
    pairs = sum(len(A_PRESSURE_CLAIMED.findall(written))
                for _, _, _, written in the_prose_in(the_chart(cohort)))
    assert pairs >= A_PRESSURE_PAIR_WORTH_TRUSTING[cohort]


def test_no_record_calls_a_pressure_hypertensive_within_normal_limits():
    """The phrase denies itself, and the corpus wrote it in exactly two records."""
    for cohort in THE_CHARTS:
        said = [(mrn, at) for mrn, at, _field, written in the_prose_in(the_chart(cohort))
                if "hypertensive within normal limits" in written.lower()]
        assert said == [], said
