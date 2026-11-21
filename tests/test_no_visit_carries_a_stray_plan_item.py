"""No visit carries a stray plan item.

Covers `let_no_visit_carry_a_stray_plan_item`.
"""

from pathlib import Path

from data.corpus_files import read
from sampling.let_no_visit_carry_a_stray_plan_item import (
    THE_STRAY_KEY, correct, the_stray_key_removed)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def test_a_visit_carrying_the_key_loses_it_and_nothing_else():
    visit = {"metadata": {"event_index": 1}, "_plan_item": {"event_index": 1}, "note": {}}
    assert the_stray_key_removed(visit) == 1
    assert visit == {"metadata": {"event_index": 1}, "note": {}}


def test_a_key_holding_an_empty_value_is_removed_too():
    visit = {THE_STRAY_KEY: {}}
    assert the_stray_key_removed(visit) == 1 and visit == {}


def test_a_visit_without_the_key_is_left_alone():
    visit = {"metadata": {"event_index": 1}}
    assert the_stray_key_removed(visit) == 0 and visit == {"metadata": {"event_index": 1}}


def test_a_second_run_changes_nothing():
    visits = [{THE_STRAY_KEY: {"event_index": 1}}, {"metadata": {}}]
    assert correct({}, visits) == {"visits carrying a stray plan item": 1}
    assert correct({}, visits) == {}


def test_no_stored_visit_carries_a_stray_plan_item():
    stray = [(mrn, visit["metadata"]["event_index"]) for charts_file in ("emr.json", "emr_eval.json")
             for mrn, chart in read(DATA_DIR / charts_file).items() for visit in chart
             if THE_STRAY_KEY in visit]
    assert stray == []
