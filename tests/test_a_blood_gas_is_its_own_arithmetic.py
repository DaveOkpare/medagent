"""An arrival blood gas is the arithmetic of the figures beside it.

Covers `let_a_blood_gas_be_its_own_arithmetic`, and carries the census the repair was measured
against: of the 673 panels stating a pH, a carbon dioxide and a bicarbonate together, the three the
roster names were the ones whose own base excess settled which side had moved.
"""

import sys
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from data.lab_values import reading
from sampling.let_a_blood_gas_be_its_own_arithmetic import (
    AS_THE_GAS_READS, AS_THE_HIGHLIGHT_QUOTES_IT, AS_THE_NOTE_STATES_IT, CHART_FILES,
    RECORD_FILES, WHERE_THE_HIGHLIGHTS_ARE, WHAT_PLASMA_CAN_HOLD,
    WHAT_THE_EQUATION_ALLOWS, as_millimetres_of_mercury, the_acidity_of, the_three_of,
    the_visit_at, what_the_equation_denies)

THE_CHARTS = {cohort: read(DATA_DIR / name) for cohort, name in CHART_FILES.items()}
# What the corpus holds today: the panels that state all three, and the ones still disagreeing.
PANELS_STATING_ALL_THREE = 673
PANELS_THE_EQUATION_STILL_DENIES = 4
GASES_THE_ROSTER_MOVED = 5


def every_gas() -> Iterator[Tuple[str, str, int, Dict[str, Any]]]:
    """Every panel of both cohorts stating a pH, a carbon dioxide and a bicarbonate."""
    for cohort, charts in THE_CHARTS.items():
        for mrn, visits in charts.items():
            for visit in visits:
                at = (visit.get("metadata") or {}).get("event_index")
                for panel in visit.get("lab_results") or []:
                    if all(the_three_of(panel)):
                        yield cohort, mrn, at, panel


def test_the_audit_reads_the_panels_rather_than_finding_none() -> None:
    assert sum(1 for _ in every_gas()) == PANELS_STATING_ALL_THREE


def test_the_roster_names_as_many_gases_as_were_measured() -> None:
    assert sum(len(rows) for rows in AS_THE_GAS_READS.values()) == GASES_THE_ROSTER_MOVED


def test_no_gas_the_roster_named_still_denies_its_own_arithmetic() -> None:
    """The invariant: each repaired panel now agrees with its own figures."""
    for cohort, rows in AS_THE_GAS_READS.items():
        for row in rows:
            visit = the_visit_at(THE_CHARTS[cohort].get(row.mrn), row.at)
            assert visit is not None, f"{row.mrn} has no visit {row.at}"
            apart = [what_the_equation_denies(panel) for panel in visit["lab_results"]
                     if all(the_three_of(panel))]
            worst = max((gap for gap in apart if gap is not None), default=0.0)
            assert worst <= WHAT_THE_EQUATION_ALLOWS, f"{row.mrn} e{row.at} is {worst:.2f} apart"


def test_every_reading_the_roster_moved_now_reads_the_new_way() -> None:
    for cohort, rows in AS_THE_GAS_READS.items():
        for row in rows:
            visit = the_visit_at(THE_CHARTS[cohort].get(row.mrn), row.at)
            written = [str(one.get("observed_value") or "") for panel in visit["lab_results"]
                       for one in panel.get("metrics") or []]
            assert row.acidity_was not in written or row.acidity_instead in written
            assert row.bicarbonate_was not in written, f"{row.mrn} keeps {row.bicarbonate_was}"
            assert row.bicarbonate_instead in written, f"{row.mrn} lacks {row.bicarbonate_instead}"


def test_the_note_states_the_gas_its_panel_holds() -> None:
    for cohort, rows in AS_THE_NOTE_STATES_IT.items():
        for mrn, at, field, was, instead in rows:
            visit = the_visit_at(THE_CHARTS[cohort].get(mrn), at)
            said = ((visit.get("note") or {}).get("note") or {}).get(field) or ""
            assert was not in said, f"{mrn} e{at} {field} still states {was!r}"
            assert instead in said, f"{mrn} e{at} {field} does not state {instead!r}"


def test_every_highlight_quotes_the_gas_its_panel_now_holds() -> None:
    """The figure's third home: a lab highlight states it as well as the panel and the note."""
    for cohort, rows in AS_THE_HIGHLIGHT_QUOTES_IT.items():
        if not rows:
            continue
        held = {one["mrn_no"]: one for one in read(DATA_DIR / RECORD_FILES[cohort])}
        for mrn, at, was, instead in rows:
            said = [one for entry in (held[mrn].get("expected_event_timeline") or [])
                    if entry.get("event_index") == at
                    for one in (entry.get("key_highlights") or {}).get(
                        WHERE_THE_HIGHLIGHTS_ARE) or []]
            assert was not in said, f"{mrn} e{at} still quotes {was!r}"
            assert instead in said, f"{mrn} e{at} does not quote {instead!r}"


def test_no_panel_the_rule_covers_still_denies_its_own_arithmetic() -> None:
    """The rule's own condition: nothing is left that it would recompute."""
    from sampling.let_a_blood_gas_be_its_own_arithmetic import (
        WHOSE_OUTCOME_REFUSES_THE_ARITHMETIC, the_acidity_its_figures_ask_for)
    waiting = [f"{mrn} e{at} [{cohort}]" for cohort, mrn, at, panel in every_gas()
               if (mrn, at) not in WHOSE_OUTCOME_REFUSES_THE_ARITHMETIC
               and the_acidity_its_figures_ask_for(panel) is not None]
    assert not waiting, waiting[:5]


def test_the_census_of_panels_the_equation_denies_is_unchanged() -> None:
    """The four left alone are recorded, so a later repair can be compared with this one.

    Each states a bicarbonate its own base excess does not agree with, so nothing in the panel
    says which side moved -- except PT000793's, whose outcome refuses the arithmetic.
    """
    denied = [f"{mrn} e{at} [{cohort}]" for cohort, mrn, at, panel in every_gas()
              if (gap := what_the_equation_denies(panel)) is not None
              and gap > WHAT_THE_EQUATION_ALLOWS]
    assert len(denied) == PANELS_THE_EQUATION_STILL_DENIES, denied[:6]


def test_no_bicarbonate_is_one_plasma_cannot_hold() -> None:
    """83.7 and 68.1 were not severe readings. A severe alkalosis reaches the middle forties."""
    held = [(mrn, at, cohort, reading(one.get("observed_value")))
            for cohort, mrn, at, panel in every_gas()
            for one in (the_three_of(panel)[2],) if one]
    beyond = [f"{mrn} e{at} holds {figure} [{cohort}]" for mrn, at, cohort, figure in held
              if figure is not None and figure > WHAT_PLASMA_CAN_HOLD]
    assert not beyond, beyond[:5]


@pytest.mark.parametrize("written, mmhg", [
    ("7.4 kPa", 55.5), ("30 mmHg", 30.0), ("5.5 kPa", 41.3), ("45 mmHg", 45.0),
])
def test_a_carbon_dioxide_is_read_in_whichever_unit_it_is_written(written: str,
                                                                 mmhg: float) -> None:
    assert as_millimetres_of_mercury(written) == pytest.approx(mmhg, abs=0.1)


def test_the_equation_gives_the_acidity_its_figures_imply() -> None:
    assert the_acidity_of(21.0, 55.5) == pytest.approx(7.20, abs=0.01)
    assert the_acidity_of(22.0, 55.5) == pytest.approx(7.22, abs=0.01)
    assert the_acidity_of(23.0, 55.5) == pytest.approx(7.24, abs=0.01)
    assert the_acidity_of(0.0, 55.5) is None
