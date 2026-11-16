"""Every age in prose is the age its own patient was at the visit describing it.

Covers `let_a_note_give_the_age_the_patient_was`, and carries the audit itself over all four places
an age is written: a visit's note, a plan's encounter summary and a session brief, in both cohorts.

A record states an age today and dates every visit by an offset, so the age at a visit is derivable
and the prose is answerable to it. A note may give either whole year that day falls in, because the
corpus writes both, and the audit reads both idioms the corpus uses -- the age in words and the age
beside the patient's own name.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_a_note_give_the_age_the_patient_was import (
    AGES_A_BRIEF_GIVES,
    AGES_A_NOTE_GIVES_IN_MONTHS,
    AGES_A_NOTE_GIVES_IN_YEARS,
    AND_COMPLETES_IT,
    AS_THE_AGE_IS_GIVEN,
    CHART_FILES,
    MONTHS_IN_A_YEAR,
    NOTES_GIVING_AN_AGE_THE_VISIT_DENIES,
    OF_THOSE_EIGHTY_AT_A_WHOLE_YEARS_OFFSET,
    OF_THOSE_FORGIVEN_BY_A_TOLERANCE_OF_A_YEAR_AND_A_HALF,
    OF_THOSE_FOUND_BY_READING_THE_WORDS,
    OF_THOSE_INSIDE_A_SPAN_IT_QUOTES,
    OF_THOSE_WRITTEN_BESIDE_THE_PATIENTS_NAME,
    PLAN_SUMMARIES_KEEPING_TODAYS_AGE,
    AS_THE_PLAN_READS,
    RECORD_FILES,
    THE_CORPUS_ENTERS_THE_YEAR,
    WHEN_AN_AGE_IS_WRITTEN_IN_MONTHS,
    WITHIN_MONTHS,
    given,
    planned,
    the_age_at,
    the_ages_a_note_gives,
    the_ages_a_note_gives_in_months,
    the_ages_a_note_may_give,
    the_ages_a_passage_gives,
    the_figure_in,
    outside_what_it_quotes,
    the_visit_at,
    the_years_of,
)

THE_CHARTS = {cohort: read(DATA_DIR / filename) for cohort, filename in CHART_FILES.items()}
THE_RECORDS = {cohort: read(DATA_DIR / filename) for cohort, filename in RECORD_FILES.items()}
THE_SEEDS = {"train": read(DATA_DIR / "session_seeds.json"),
             "eval": read(DATA_DIR / "session_seeds_eval.json")}
AN_AGE_WORTH_TRUSTING = 2000
A_ROW = [(cohort, row) for cohort in sorted(AS_THE_AGE_IS_GIVEN)
         for row in AS_THE_AGE_IS_GIVEN[cohort]]
EVERY_ROW = pytest.mark.parametrize("cohort,row", A_ROW,
                                    ids=[f"{row.mrn}-v{row.at}" for _, row in A_ROW])
# EV000187 is thirteen months old, and the months audit reads the one row written that way.
A_ROW_IN_YEARS = [pair for pair in A_ROW if "month" not in pair[1].instead]
EVERY_ROW_IN_YEARS = pytest.mark.parametrize(
    "cohort,row", A_ROW_IN_YEARS,
    ids=[f"{row.mrn}-v{row.at}" for _, row in A_ROW_IN_YEARS])


def the_first_name(cohort, mrn):
    """The first name the record gives, which the shorter age idiom is written beside."""
    for patient in THE_RECORDS[cohort]:
        if patient["mrn_no"] == mrn:
            return str(patient.get("name") or "").split()[0] or "\x00"
    return "\x00"


def every_age_of(cohort):
    """Each age a cohort's notes give, with the years that visit's own day allows."""
    ages = {one["mrn_no"]: the_figure_in(one.get("age")) or 0.0 for one in THE_RECORDS[cohort]}
    names = {one["mrn_no"]: str(one.get("name") or "").split()[0] or "\x00"
             for one in THE_RECORDS[cohort]}
    for mrn, events in THE_CHARTS[cohort].items():
        if mrn not in ages:
            continue
        for event in events:
            age = the_age_at(event, ages[mrn])
            at = (event.get("metadata") or {}).get("event_index")
            for field, written, said in the_ages_a_note_gives(names[mrn], event):
                yield mrn, at, field, written, said, the_ages_a_note_may_give(age), age


# ==========================================================================
# THE AUDIT, OVER ALL FOUR PLACES AN AGE IS WRITTEN
# ==========================================================================

@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_notes_rather_than_finding_none(cohort):
    counted = sum(1 for _ in every_age_of(cohort))
    assert counted >= (AN_AGE_WORTH_TRUSTING if cohort == "train" else 1)


def test_the_notes_give_as_many_ages_as_were_measured():
    assert sum(1 for cohort in THE_CHARTS for _ in every_age_of(cohort)) \
        == AGES_A_NOTE_GIVES_IN_YEARS


def test_the_notes_give_as_many_infant_ages_in_months_as_were_measured():
    """The months reading is the smaller one, and a regex change could silence it unnoticed."""
    counted = sum(1 for cohort in THE_CHARTS
                  for events in THE_CHARTS[cohort].values()
                  for event in events
                  for _ in the_ages_a_note_gives_in_months(event))
    assert counted == AGES_A_NOTE_GIVES_IN_MONTHS


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_note_gives_an_age_its_own_visit_denies(cohort):
    wrong = [(mrn, at, field, written, may_give, round(age, 2))
             for mrn, at, field, written, said, may_give, age in every_age_of(cohort)
             if said not in may_give]
    assert wrong == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_note_gives_an_infants_age_in_months_its_own_visit_denies(cohort):
    ages = {one["mrn_no"]: the_figure_in(one.get("age")) or 0.0 for one in THE_RECORDS[cohort]}
    wrong = []
    for mrn, events in THE_CHARTS[cohort].items():
        if mrn not in ages:
            continue
        for event in events:
            age = the_age_at(event, ages[mrn])
            if age >= WHEN_AN_AGE_IS_WRITTEN_IN_MONTHS:
                continue
            wrong += [(mrn, written, round(age, 2))
                      for _, written, months in the_ages_a_note_gives_in_months(event)
                      if abs(months / MONTHS_IN_A_YEAR - age) > WITHIN_MONTHS]
    assert wrong == []


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_plan_summary_gives_an_age_its_own_visit_denies(cohort):
    wrong = []
    for patient in THE_RECORDS[cohort]:
        now = the_figure_in(patient.get("age")) or 0.0
        first = str(patient.get("name") or "").split()[0] or "\x00"
        for item in patient.get("expected_event_timeline") or []:
            age = max(0.0, now + the_years_of(item.get("planned_date_offset")))
            may_give = the_ages_a_note_may_give(age)
            wrong += [(patient["mrn_no"], item["event_index"], written, may_give)
                      for written, said in the_ages_a_passage_gives(
                          first, str(item.get("encounter_summary") or ""))
                      if said not in may_give]
    assert wrong == []


def every_age_a_brief_gives(cohort):
    """Each age a cohort's briefs give, with the session's own day and whether it is quoted."""
    by_mrn = {one["mrn_no"]: one for one in THE_RECORDS[cohort]}
    for mrn, seed in THE_SEEDS[cohort].items():
        if mrn not in by_mrn:
            continue
        now = the_figure_in(by_mrn[mrn].get("age")) or 0.0
        first = str(by_mrn[mrn].get("name") or "").split()[0] or "\x00"
        for session in seed.get("sessions") or []:
            may_give = the_ages_a_note_may_give(
                max(0.0, now + the_years_of(session.get("date_offset"))))
            for segment in session.get("segments") or []:
                details = str(segment.get("details") or "")
                in_its_own_voice = {written for written, _
                                    in the_ages_a_passage_gives(
                                        first, outside_what_it_quotes(details))}
                for written, said in the_ages_a_passage_gives(first, details):
                    yield (mrn, session.get("session_id"), written, said, may_give,
                           written in in_its_own_voice)


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_no_brief_gives_an_age_in_its_own_voice_that_its_session_denies(cohort):
    """An age inside a span the brief quotes answers to the visit, which the plan audit reads."""
    wrong = [(mrn, session, written, may_give)
             for mrn, session, written, said, may_give, its_own in every_age_a_brief_gives(cohort)
             if its_own and said not in may_give]
    assert wrong == []


def test_a_brief_gives_an_age_only_inside_the_summary_it_quotes():
    """The denominator, so a brief that starts naming an age in its own voice is noticed."""
    given = [row for cohort in THE_SEEDS for row in every_age_a_brief_gives(cohort)]
    assert len(given) == AGES_A_BRIEF_GIVES
    assert sum(1 for row in given if not row[5]) == OF_THOSE_INSIDE_A_SPAN_IT_QUOTES


def test_a_quoted_span_is_blanked_without_moving_what_follows_it():
    passage = 'He said "she is a 52-year-old nurse" and a 41-year-old waited.'
    blanked = outside_what_it_quotes(passage)
    assert len(blanked) == len(passage)
    assert [age for _, age in the_ages_a_passage_gives("Nobody", passage)] == [52, 41]
    assert [age for _, age in the_ages_a_passage_gives("Nobody", blanked)] == [41]


def test_the_plural_idiom_is_read_beside_a_name_and_counted_once():
    """The corpus writes "Njoroge Kamau, 94 years old"; the words pattern stays singular so that
    the two readings cannot both claim the same age."""
    beside = "Njoroge Kamau, 94 years old and retired from teaching, presents."
    assert [age for _, age in the_ages_a_passage_gives("Njoroge", beside)] == [94]
    assert [age for _, age in the_ages_a_passage_gives("Nobody", beside)] == []


def test_an_age_a_plan_reaches_towards_is_not_a_claim_about_the_day():
    """A mammogram arranged "when she reaches 35 years of age" dates nothing."""
    assert [age for _, age in the_ages_a_passage_gives(
        "Nobody", "A mammogram when she reaches 35 years of age.")] == []


# ==========================================================================
# EVERY ROW
# ==========================================================================

@EVERY_ROW
def test_each_note_reads_as_the_row_settles_it(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort].get(row.mrn) or [], row.at)
    assert row.instead in ((event.get("note") or {}).get("note") or {}).get(row.field, "")


@EVERY_ROW
def test_each_row_consumed_the_clause_it_replaced(cohort, row):
    """A replacement still holding its own anchor would fire again on the next run."""
    assert row.was not in row.instead


@EVERY_ROW
def test_every_measured_note_already_gives_the_age_it_should(cohort, row):
    assert given(the_visit_at(THE_CHARTS[cohort].get(row.mrn) or [], row.at), row) is False


@EVERY_ROW_IN_YEARS
def test_each_new_age_is_one_the_visits_own_day_allows(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort].get(row.mrn) or [], row.at)
    ages = {one["mrn_no"]: the_figure_in(one.get("age")) or 0.0 for one in THE_RECORDS[cohort]}
    may_give = the_ages_a_note_may_give(the_age_at(event, ages[row.mrn]))
    said = [age for _, age in the_ages_a_passage_gives(
        the_first_name(cohort, row.mrn), row.instead)]
    assert said, f"{row.mrn}: the row's own clause no longer reads as an age"
    assert set(said) <= set(may_give)


def test_the_roster_is_the_size_the_three_readings_measured():
    assert sum(len(rows) for rows in AS_THE_AGE_IS_GIVEN.values()) \
        == NOTES_GIVING_AN_AGE_THE_VISIT_DENIES
    assert (OF_THOSE_FOUND_BY_READING_THE_WORDS
            + OF_THOSE_WRITTEN_BESIDE_THE_PATIENTS_NAME
            + OF_THOSE_FORGIVEN_BY_A_TOLERANCE_OF_A_YEAR_AND_A_HALF
            == NOTES_GIVING_AN_AGE_THE_VISIT_DENIES)
    assert (OF_THOSE_EIGHTY_AT_A_WHOLE_YEARS_OFFSET
            <= OF_THOSE_FORGIVEN_BY_A_TOLERANCE_OF_A_YEAR_AND_A_HALF)


def test_both_roundings_are_in_use_so_the_guard_admits_both():
    """A guard insisting on the years completed would report the notes that enter the year."""
    assert THE_CORPUS_ENTERS_THE_YEAR > 0
    assert AND_COMPLETES_IT > 0
    assert THE_CORPUS_ENTERS_THE_YEAR + AND_COMPLETES_IT < AGES_A_NOTE_GIVES_IN_YEARS


# ==========================================================================
# WHAT THE GUARD READS, AND WHAT IT DECLINES TO READ
# ==========================================================================

@pytest.mark.parametrize("offset, years", [("-18 months", -1.5), ("-545 days", -1.49),
                                           ("-2 years", -2.0), ("-7 weeks", -0.134),
                                           ("", 0.0), (None, 0.0)])
def test_an_offset_is_read_in_whatever_unit_it_is_written_in(offset, years):
    assert the_years_of(offset) == pytest.approx(years, abs=0.01)


def test_an_age_at_a_visit_never_goes_below_nothing():
    assert the_age_at({"metadata": {"date_offset": "-20 years"}}, 2.0) == 0.0


def test_a_birthday_leaves_one_year_and_a_part_year_leaves_two():
    assert the_ages_a_note_may_give(55.0) == (55, 55)
    assert the_ages_a_note_may_give(56.1) == (56, 57)


@pytest.mark.parametrize("hyphen", ["-", "‐", "‑", "‒", "–", " "])
def test_an_age_is_read_whichever_hyphen_the_corpus_wrote_it_with(hyphen):
    """The non-breaking hyphen is the corpus's usual one, and reading only ASCII missed them all."""
    passage = f"The patient, a 29{hyphen}year{hyphen}old male, presents."
    assert [age for _, age in the_ages_a_passage_gives("Nobody", passage)] == [29]


def test_an_age_beside_the_patients_own_name_is_read():
    assert [age for _, age in the_ages_a_passage_gives(
        "Grace", "Grace Bassey, 57, presented to the primary health centre.")] == [57]


def test_a_threshold_the_note_reasons_about_is_not_an_age():
    """EV000321's assessment puts his decompensation in an adult over 40; he is forty-four."""
    event = the_visit_at(THE_CHARTS["eval"].get("EV000321") or [], 1)
    assert "over 40 years old" in event["note"]["note"]["assessment"]
    assert 40 not in [age for _, _, age in the_ages_a_note_gives("Oumarou", event)]


def test_an_age_already_passed_is_not_a_claim_about_the_day():
    assert [age for _, age in the_ages_a_passage_gives(
        "Nobody", "Diagnosed at 18 years old, she now reports breathlessness.")] == []


def test_a_duration_running_to_an_age_sits_outside_the_note():
    """PT000196 is three and takes penicillin prophylaxis until five, in the medication list."""
    event = the_visit_at(THE_CHARTS["train"].get("PT000196") or [], 1)
    assert any("until 5 years old" in str(order.get("duration"))
               for order in event["medications"])
    assert [age for _, _, age in the_ages_a_note_gives("Kwabena", event)] == []


def test_a_relatives_age_is_left_where_the_note_gives_one():
    """The audit reads the figure; the roster decides, and a relative's age is not on it."""
    passage = "Her 3-year-old granddaughter waited outside."
    assert [age for _, age in the_ages_a_passage_gives("Nobody", passage)] == [3]
    assert "granddaughter" not in {row.was for rows in AS_THE_AGE_IS_GIVEN.values()
                                   for row in rows}


def test_an_age_is_written_once_and_then_left_alone():
    row = AS_THE_AGE_IS_GIVEN["train"][0]
    event = {"note": {"note": {row.field: f"The son reports that his {row.was} father fell."}}}
    assert given(event, row) is True
    written = event["note"]["note"][row.field]
    assert row.instead in written
    assert written.startswith("The son reports")
    assert written.endswith("father fell.")
    assert given(event, row) is False


def test_a_note_that_does_not_state_the_age_is_refused():
    row = AS_THE_AGE_IS_GIVEN["train"][0]
    with pytest.raises(ValueError, match="times, not once"):
        given({"note": {"note": {row.field: "The son reports a fall."}}}, row)


# ==========================================================================
# THE ONE PLAN SUMMARY THAT KEPT TODAY'S AGE
# ==========================================================================

def the_planned_visit(cohort, row):
    """The timeline entry one plan row names."""
    for patient in THE_RECORDS[cohort]:
        if patient["mrn_no"] == row.mrn:
            return next(item for item in patient.get("expected_event_timeline") or []
                        if item.get("event_index") == row.at)
    raise AssertionError(f"{row.mrn} is no longer in {cohort}")


@pytest.mark.parametrize("cohort,row",
                         [(cohort, row) for cohort in sorted(AS_THE_PLAN_READS)
                          for row in AS_THE_PLAN_READS[cohort]],
                         ids=[f"{row.mrn}-ev{row.at}" for rows in AS_THE_PLAN_READS.values()
                              for row in rows])
def test_each_plan_summary_reads_as_its_row_settles_it(cohort, row):
    assert row.instead in the_planned_visit(cohort, row)["encounter_summary"]
    assert row.was not in the_planned_visit(cohort, row)["encounter_summary"]
    assert planned(the_planned_visit(cohort, row), row) is False


def test_the_plan_roster_is_the_size_it_was_measured_as():
    assert sum(len(rows) for rows in AS_THE_PLAN_READS.values()) \
        == PLAN_SUMMARIES_KEEPING_TODAYS_AGE


def test_the_plan_summary_took_the_age_its_own_note_already_gave():
    """PT000843's note gave fifty-one while the plan beside it kept today's fifty-two."""
    row = AS_THE_PLAN_READS["train"][0]
    event = the_visit_at(THE_CHARTS["train"].get(row.mrn) or [], row.at)
    in_the_note = [age for _, _, age in the_ages_a_note_gives(
        the_first_name("train", row.mrn), event)]
    assert in_the_note == [51]
    assert "51-year-old" in the_planned_visit("train", row)["encounter_summary"]
