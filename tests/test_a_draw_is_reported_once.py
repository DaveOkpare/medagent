"""One undated draw is reported once in a visit, and a series across days is left as a series.

Covers `let_a_draw_be_reported_once`, and carries the split the repair rests on: a panel repeated
with no day either time is a copy, and a panel repeated under a day is another draw -- including
where both draws read the same, which is what a stable patient or a corrected one looks like.
"""

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

from data.corpus_files import DATA_DIR, read
from sampling.let_a_draw_be_reported_once import (
    CHART_FILES, WHAT_THE_CENSUS_FOUND, WHAT_TELLS_ONE_DRAW_FROM_ANOTHER, as_one_draw,
    is_one_draw_written_twice, the_copies_in, the_draws_of)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

THE_CHARTS = {cohort: read(DATA_DIR / name) for cohort, name in CHART_FILES.items()}
# What the corpus holds today, so a redraw that loses panels is caught as a number.
PANELS_IN_THE_CORPUS = 37319
# Panels sharing a name and every figure: 571 before the sweep, 570 after the one copy went. Every
# one of these is another draw that read the same, told apart by the day it names.
SERIAL_REPEATS_LEFT_ALONE = 570
# The one copy the corpus held, and the visit it was written into twice.
WHOSE_DIPSTICK_WAS_WRITTEN_TWICE = ("PT000184", 14)


def every_visit() -> Iterator[Tuple[str, str, Dict[str, Any]]]:
    """Every visit of both cohorts holding lab panels."""
    for cohort, charts in THE_CHARTS.items():
        for mrn, visits in charts.items():
            for visit in visits:
                if visit.get("lab_results"):
                    yield cohort, mrn, visit


def test_the_audit_reads_the_panels_rather_than_finding_none() -> None:
    assert sum(len(visit["lab_results"]) for _c, _m, visit in every_visit()) == PANELS_IN_THE_CORPUS


def test_no_visit_reports_one_undated_draw_twice() -> None:
    """The invariant: nothing in either cohort holds two undated panels nothing tells apart."""
    doubled = [f"{mrn} e{(visit.get('metadata') or {}).get('event_index')} "
               f"holds {the_copies_in(visit)} copy/copies [{cohort}]"
               for cohort, mrn, visit in every_visit() if the_copies_in(visit)]
    assert not doubled, doubled[:5]


def test_the_dipstick_that_was_written_twice_is_written_once() -> None:
    """The one case the class came to: a screen for infection, reported once."""
    mrn, at = WHOSE_DIPSTICK_WAS_WRITTEN_TWICE
    visit = next(one for one in THE_CHARTS["train"][mrn]
                 if (one.get("metadata") or {}).get("event_index") == at)
    dipsticks = [panel for panel in visit["lab_results"]
                 if str(panel.get("panel_name") or "") == "Urinalysis (Dipstick)"]
    assert len(dipsticks) == 1
    assert any(str(metric.get("name")) == "Specific Gravity" for metric in dipsticks[0]["metrics"])


def test_a_series_across_days_is_still_a_series() -> None:
    """The repair must not have swept a repeat that the day it names tells apart."""
    repeats = 0
    for _cohort, _mrn, visit in every_visit():
        held = defaultdict(int)
        for panel in visit["lab_results"]:
            held[(str(panel.get("panel_name") or ""),
                  tuple(sorted((str(one.get("name") or ""),
                                str(one.get("observed_value") or ""))
                               for one in panel.get("metrics") or ())))] += 1
        repeats += sum(count - 1 for count in held.values() if count > 1)
    assert repeats == SERIAL_REPEATS_LEFT_ALONE


def test_two_sticks_that_agree_on_one_day_are_two_sticks() -> None:
    """The class this was first measured as: a bedside glucose charted six times in a day."""
    visit = next(one for one in THE_CHARTS["train"]["PT000031"]
                 if (one.get("metadata") or {}).get("event_index") == 11)
    readings = [metric["observed_value"]
                for panel in visit["lab_results"] for metric in panel["metrics"]
                if str(panel.get("panel_name")) == "Capillary Blood Glucose"]
    assert readings.count("81 mg/dL") == 3
    assert the_copies_in(visit) == 0


def test_a_blood_culture_reported_on_two_days_is_two_cultures() -> None:
    """The clearest of the repeats left alone: both say no growth, and both are real."""
    found = False
    for _cohort, _mrn, visit in every_visit():
        cultures = [panel for panel in visit["lab_results"]
                    if str(panel.get("panel_name") or "") == "Blood Culture"]
        if len({panel.get("day") for panel in cultures}) > 1:
            found = True
            assert the_copies_in(visit) == 0
    assert found, "no stay reports a blood culture on more than one day"


def test_a_draw_is_told_from_another_by_every_field_a_panel_has() -> None:
    assert WHAT_TELLS_ONE_DRAW_FROM_ANOTHER == ("panel_name", "specimen", "indication", "day",
                                                "clock_time")
    one = {"panel_name": "Glucose", "day": 2, "metrics": [{"name": "Glucose",
                                                           "observed_value": "7 mmol/L"}]}
    same = {"panel_name": "Glucose", "day": 2, "metrics": [{"name": "Glucose",
                                                            "observed_value": "7 mmol/L"}]}
    later = {"panel_name": "Glucose", "day": 3, "metrics": [{"name": "Glucose",
                                                             "observed_value": "7 mmol/L"}]}
    assert as_one_draw(one) == as_one_draw(same)
    assert as_one_draw(one) != as_one_draw(later)


def test_only_a_group_that_names_no_day_is_one_draw_copied() -> None:
    """The whole of the narrowing, as a unit: a day makes a second panel a second draw."""
    undated = {"panel_name": "Urinalysis (Dipstick)"}
    dated = {"panel_name": "Glucose", "day": 2}
    assert is_one_draw_written_twice([undated, dict(undated)]) is True
    assert is_one_draw_written_twice([dated, dict(dated)]) is False
    assert is_one_draw_written_twice([undated]) is False
    assert is_one_draw_written_twice([undated, dated]) is False


def test_keeping_one_of_each_draw_keeps_the_first_and_the_order() -> None:
    event = {"lab_results": [{"panel_name": "A"}, {"panel_name": "B"},
                             {"panel_name": "A"}, {"panel_name": "A", "day": 2}]}
    kept = the_draws_of(event)
    assert [panel["panel_name"] for panel in kept] == ["A", "B", "A"]
    assert [panel.get("day") for panel in kept] == [None, None, 2]


def test_a_dated_series_is_never_thinned() -> None:
    """Three identical dated draws read back as three."""
    event = {"lab_results": [{"panel_name": "A", "day": day} for day in (1, 1, 2)]}
    assert the_draws_of(event) == event["lab_results"]
    assert the_copies_in(event) == 0


def test_a_visit_with_no_copies_reads_back_exactly_as_it_was() -> None:
    event = {"lab_results": [{"panel_name": "A", "day": 1}, {"panel_name": "A", "day": 2}]}
    assert the_draws_of(event) == event["lab_results"]
    assert the_copies_in(event) == 0


def test_the_census_is_the_one_copy_the_corpus_held() -> None:
    assert WHAT_THE_CENSUS_FOUND == {"train": 1, "eval": 0}
