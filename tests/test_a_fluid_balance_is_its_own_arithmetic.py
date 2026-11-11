"""Every fluid balance is the intake less the output recorded beside it.

Covers `let_a_fluid_balance_be_its_own_arithmetic`, and carries the audit itself: in neither cohort
does a fluid balance row hold a balance its own four figures do not make.

It also pins the reading the pass rests on -- that the balance is a day's ledger and not a running
total. Of the charts with more than one readable row, not one matches cumulative arithmetic on every
row, so there is a single convention to hold to.

And it pins which day a chart may run to, because that one reads as a fault and is not.
`length_of_stay_days` is "Nights in the bed, for an admission", so four nights span five calendar
days: the admission day through the discharge day. 151 charts run to nights plus one and 1,509 stop
at the nights, and both are right -- a patient discharged in the morning may have no full day's
ledger. 127 of the 151 last rows say so themselves ("Ready for discharge", "Final day, discharge
preparation"), no chart anywhere runs more than one day past the nights, and no note states the stay
in days against a chart that runs longer. `let_a_sample_be_drawn_on_a_day_of_the_stay` already holds
samples to the same bound, for the same reason.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_fluid_balance_be_its_own_arithmetic import (
    CHART_FILES, CLOSE_ENOUGH, WHAT_COMES_OUT, WHAT_GOES_IN, WHAT_MAY_BE_NOTHING,
    WHERE_THE_BALANCE_IS, balanced, it_is_its_own_arithmetic, the_balance_of, the_figure_in,
    the_rows_that_are_not_their_own_arithmetic)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
A_ROW_WORTH_TRUSTING = {"train": 4000, "eval": 900}
# A chart may hold a ledger for the morning after the last night, which is the stay's own last day.
# The same bound `let_a_sample_be_drawn_on_a_day_of_the_stay` holds a dated sample to.
A_DAY_AFTER_THE_LAST_NIGHT = 1
# How many charts take that last day, against how many stop at the nights. Neither is the fault it
# looks like, so both are counted and the ratio is left alone.
A_CHART_TAKING_THE_DISCHARGE_DAY = 151
A_LAST_ROW_NAMING_ITS_DISCHARGE = 127
# How such a row names itself. 118 say "discharge" outright and nine more use one of the others,
# which is why the count is read against this vocabulary and not against the one word.
IT_IS_THE_DISCHARGE_DAY = re.compile(
    r"discharg\w*|final day|ready to go|\bhome\b|transition", re.I)


def the_rows_of(cohort):
    """Every fluid balance row of one chart, with the patient and visit it was charted at."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for row in event.get("fluid_balance") or []:
                yield mrn, at, row


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_rows_rather_than_finding_none(cohort):
    assert len(list(the_rows_of(cohort))) >= A_ROW_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_balance_is_the_intake_less_the_output(cohort):
    adrift = [(mrn, at, row.get("day"), row.get(WHERE_THE_BALANCE_IS), the_balance_of(row))
              for mrn, at, row in the_rows_of(cohort) if not it_is_its_own_arithmetic(row)]
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_row_carries_the_figures_it_cannot_leave_out(cohort):
    """Only the other-losses figure may be blank, and blank there means nothing was lost."""
    short = [(mrn, at, sorted(row)) for mrn, at, row in the_rows_of(cohort)
             if any(the_figure_in(row.get(field)) is None
                    for field in WHAT_GOES_IN + WHAT_COMES_OUT + (WHERE_THE_BALANCE_IS,))]
    assert short == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_a_blank_other_losses_is_read_as_nothing_lost(cohort):
    blank = [row for _, _, row in the_rows_of(cohort)
             if the_figure_in(row.get(WHAT_MAY_BE_NOTHING)) is None]
    assert blank
    assert all(it_is_its_own_arithmetic(row) for row in blank)


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_chart_keeps_a_running_total_instead(cohort):
    """A cumulative chart would satisfy a different invariant, and none does."""
    cumulative = []
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            rows = event.get("fluid_balance") or []
            if len(rows) < 2:
                continue
            running = 0.0
            matched = 0
            for row in rows:
                made = the_balance_of(row)
                written = the_figure_in(row.get(WHERE_THE_BALANCE_IS))
                if made is None or written is None:
                    matched = -1
                    break
                running += made
                matched += abs(running - written) <= CLOSE_ENOUGH
            # A chart whose every balance is nought satisfies both readings and says nothing
            # about which one the corpus keeps.
            if matched == len(rows) and any(the_balance_of(row) for row in rows):
                cumulative.append((mrn, (event.get("metadata") or {}).get("event_index")))
    assert cumulative == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_other_losses_figure_is_negative(cohort):
    """An estimated loss is a loss; the pass refuses to close arithmetic by inventing one."""
    assert not [(mrn, at) for mrn, at, row in the_rows_of(cohort)
                if (the_figure_in(row.get("other_losses_ml")) or 0) < 0]


def test_a_balance_is_recomputed_once_and_then_left_alone():
    event = {"fluid_balance": [{"day": 1, "oral_intake_ml": 1000, "intravenous_intake_ml": 0,
                                "urine_output_ml": 1000, "other_losses_ml": 0,
                                WHERE_THE_BALANCE_IS: 2000}]}
    assert balanced(event) == 1
    assert event["fluid_balance"][0][WHERE_THE_BALANCE_IS] == 0
    assert balanced(event) == 0


def test_a_sign_turned_round_is_turned_back():
    event = {"fluid_balance": [{"day": 1, "oral_intake_ml": 0, "intravenous_intake_ml": 1000,
                                "urine_output_ml": 500, "other_losses_ml": 0,
                                WHERE_THE_BALANCE_IS: -500}]}
    assert balanced(event) == 1
    assert event["fluid_balance"][0][WHERE_THE_BALANCE_IS] == 500


def test_a_row_missing_a_figure_it_needs_is_left_exactly_as_it_is():
    row = {"day": 1, "oral_intake_ml": None, "intravenous_intake_ml": 500,
           "urine_output_ml": 100, "other_losses_ml": 0, WHERE_THE_BALANCE_IS: 999}
    event = {"fluid_balance": [row]}
    assert the_balance_of(row) is None
    assert it_is_its_own_arithmetic(row) is True
    assert balanced(event) == 0
    assert row[WHERE_THE_BALANCE_IS] == 999


def test_a_visit_with_no_fluid_balance_is_left_alone():
    assert balanced({}) == 0
    assert the_rows_that_are_not_their_own_arithmetic({}) == ()


def test_a_row_leaving_out_its_other_losses_is_still_checked():
    event = {"fluid_balance": [{"day": 1, "oral_intake_ml": 1800, "intravenous_intake_ml": 500,
                                "urine_output_ml": 1500, "other_losses_ml": None,
                                WHERE_THE_BALANCE_IS: -200}]}
    assert balanced(event) == 1
    assert event["fluid_balance"][0][WHERE_THE_BALANCE_IS] == 800


def test_a_balance_within_half_a_millilitre_is_close_enough():
    row = {"oral_intake_ml": 1000, "intravenous_intake_ml": 0, "urine_output_ml": 999.7,
           "other_losses_ml": 0, WHERE_THE_BALANCE_IS: 0.3}
    assert it_is_its_own_arithmetic(row) is True


def test_a_whole_balance_is_written_as_a_whole_number():
    event = {"fluid_balance": [{"oral_intake_ml": 500, "intravenous_intake_ml": 500,
                                "urine_output_ml": 300, "other_losses_ml": 100,
                                WHERE_THE_BALANCE_IS: 1}]}
    balanced(event)
    written = event["fluid_balance"][0][WHERE_THE_BALANCE_IS]
    assert written == 600
    assert isinstance(written, int)


@pytest.mark.parametrize("written, figure", [(500, 500.0), ("500 mL", 500.0), (-130, -130.0),
                                             (None, None), ("not recorded", None)])
def test_a_figure_is_read_through_the_words_around_it(written, figure):
    assert the_figure_in(written) == figure


def the_charted_stays_of(cohort):
    """Every admission with both a stay length and a readable fluid chart."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            nights = event.get("length_of_stay_days")
            days = [row.get("day") for row in event.get("fluid_balance") or []
                    if isinstance(row.get("day"), int)]
            if isinstance(nights, int) and nights and days:
                yield mrn, (event.get("metadata") or {}).get("event_index"), nights, days, event


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_chart_runs_past_the_morning_after_the_last_night(cohort):
    """Four nights reach day five and no further; a day six nobody was there for is the fault."""
    past = [(mrn, at, nights, max(days))
            for mrn, at, nights, days, _event in the_charted_stays_of(cohort)
            if max(days) > nights + A_DAY_AFTER_THE_LAST_NIGHT]
    assert past == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_chart_starts_before_the_admission_day(cohort):
    first = [(mrn, at, min(days))
             for mrn, at, _nights, days, _event in the_charted_stays_of(cohort)
             if min(days) < 1]
    assert first == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_a_charts_days_run_without_a_gap_or_a_repeat(cohort):
    """A ledger is one row a day, so the days it holds are consecutive and distinct."""
    broken = [(mrn, at, days)
              for mrn, at, _nights, days, _event in the_charted_stays_of(cohort)
              if days != list(range(min(days), min(days) + len(days)))]
    assert broken == []


def test_the_charts_taking_the_discharge_day_say_so_themselves():
    """The refutation, as a count: these read as a fault and are the stay's own last day.

    `length_of_stay_days` is nights, so a chart reaching nights-plus-one covers the admission day
    through the discharge day. The last row's own note is the evidence, and most of them give it.
    """
    taking = naming = 0
    for cohort in THE_CHARTS:
        for _mrn, _at, nights, days, event in the_charted_stays_of(cohort):
            if max(days) != nights + A_DAY_AFTER_THE_LAST_NIGHT:
                continue
            taking += 1
            last = next(row for row in event["fluid_balance"] if row.get("day") == max(days))
            if IT_IS_THE_DISCHARGE_DAY.search(str(last.get("notes") or "")):
                naming += 1
    assert taking == A_CHART_TAKING_THE_DISCHARGE_DAY
    assert naming == A_LAST_ROW_NAMING_ITS_DISCHARGE


def test_no_note_states_the_stay_in_days_against_a_chart_that_runs_longer():
    """The other way the convention could have been wrong, which no record takes."""
    a_stay_in_days = re.compile(
        r"(?:stay\w*|admitted|admission|inpatient)[^.;\n]{0,40}?(\d{1,2})[\s ]*days?\b",
        re.I)
    contradicted = []
    for cohort in THE_CHARTS:
        for mrn, at, nights, days, event in the_charted_stays_of(cohort):
            if max(days) <= nights:
                continue
            for written in ((event.get("note") or {}).get("note") or {}).values():
                if not isinstance(written, str):
                    continue
                for found in a_stay_in_days.finditer(written):
                    if int(found.group(1)) == nights:
                        contradicted.append((mrn, at, found.group(0)))
    assert contradicted == []
