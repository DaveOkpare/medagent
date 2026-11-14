"""A panel reports what its own visit found, and a visit holds only the panels it drew.

Covers `let_a_panel_report_what_its_own_visit_found`.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from data.lab_values import reading
from sampling.let_a_panel_report_what_its_own_visit_found import (
    AS_THE_PANEL_BELONGS_ELSEWHERE, AS_THE_RESULT_READS, CHART_FILES, the_visit_at,
    what_a_panel_holds)

THE_CHARTS = {cohort: read(DATA_DIR / name) for cohort, name in CHART_FILES.items()}


def test_every_reading_the_roster_moved_now_reads_what_its_visit_found() -> None:
    for cohort, rows in AS_THE_RESULT_READS.items():
        for row in rows:
            visit = the_visit_at(THE_CHARTS[cohort].get(row.mrn), row.at)
            assert visit is not None, f"{row.mrn} has no visit {row.at}"
            written = [str(metric.get("observed_value") or "")
                       for panel in visit["lab_results"]
                       for metric in panel.get("metrics") or []
                       if str(metric.get("name") or "") == row.measures]
            assert written, f"{row.mrn} e{row.at} no longer reports {row.measures}"
            assert row.was not in written, f"{row.mrn} e{row.at} still reads {row.was!r}"
            assert row.instead in written, f"{row.mrn} e{row.at} does not read {row.instead!r}"


def test_a_reading_naming_an_organism_is_flagged() -> None:
    for cohort, rows in AS_THE_RESULT_READS.items():
        for row in rows:
            visit = the_visit_at(THE_CHARTS[cohort].get(row.mrn), row.at)
            for panel in visit["lab_results"]:
                for metric in panel.get("metrics") or []:
                    if str(metric.get("observed_value") or "") == row.instead:
                        assert metric.get("is_abnormal") is True, f"{row.mrn} leaves it normal"


def test_no_visit_still_holds_a_panel_belonging_to_another() -> None:
    for cohort, rows in AS_THE_PANEL_BELONGS_ELSEWHERE.items():
        for row in rows:
            visit = the_visit_at(THE_CHARTS[cohort].get(row.mrn), row.at)
            assert visit is not None, f"{row.mrn} has no visit {row.at}"
            carrying = [panel for panel in visit["lab_results"]
                        if str(panel.get("panel_name") or "") == row.panel
                        and what_a_panel_holds(panel) == row.holds]
            assert not carrying, f"{row.mrn} e{row.at} still carries {row.panel!r}"


def test_the_visit_that_drew_each_panel_still_holds_it() -> None:
    """Dropping a copy must lose nothing, so the original is checked where it was drawn."""
    for cohort, rows in AS_THE_PANEL_BELONGS_ELSEWHERE.items():
        for row in rows:
            drawn = the_visit_at(THE_CHARTS[cohort].get(row.mrn), row.drawn_at)
            assert drawn is not None, f"{row.mrn} has no visit {row.drawn_at}"
            titled, figures = row.drawn_as
            held = [panel for panel in drawn["lab_results"]
                    if str(panel.get("panel_name") or "") == titled
                    and what_a_panel_holds(panel) == figures]
            assert held, f"{row.mrn} e{row.drawn_at} no longer holds {titled!r}"


def test_the_dyslipidaemia_visit_states_one_albumin_and_one_cholesterol() -> None:
    """What made the copies wrong: the visit stated each figure twice, and far apart."""
    visit = the_visit_at(THE_CHARTS["train"].get("PT000458"), 14)
    for measures, allowed in (("Albumin", 40.0), ("Total cholesterol", 5.9)):
        held = {reading(metric.get("observed_value")) for panel in visit["lab_results"]
                for metric in panel.get("metrics") or []
                if str(metric.get("name") or "") == measures}
        assert held == {allowed}, f"{measures} reads {sorted(held)}"


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_the_rosters_name_no_row_twice(cohort: str) -> None:
    seen = [(row.mrn, row.at, row.measures, row.was) for row in AS_THE_RESULT_READS[cohort]]
    assert len(seen) == len(set(seen))
    panels = [(row.mrn, row.at, row.panel, row.holds)
              for row in AS_THE_PANEL_BELONGS_ELSEWHERE[cohort]]
    assert len(panels) == len(set(panels))
