"""A deficit sits opposite the lesion its own record shows.

PT000456's imaging and coding put the infarct in the right MCA territory, so the weakness is
left-sided; three of its eleven visits mirrored that. PT001102's left MCA infarct weakened the
right side of the face, which is correct, but the forehead is innervated from both hemispheres and
a cortical stroke spares it.
"""

import functools
import json
import pathlib
import re

import pytest

from sampling.let_a_deficit_sit_opposite_the_lesion_its_record_shows import (
    AS_THE_SIDE_READS,
    VISITS_EXAMINING_THE_SIDE_THE_LESION_GIVES,
    VISITS_MIRRORING_IT,
    the_side_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}
WEAKENS_THE_RIGHT = re.compile(r"right[\s‑-]?(sided\s+)?(haemipar|hemipar|hemiplegi)", re.I)
A_LESION_ON_THE_LEFT = re.compile(r"left[\s‑-]?(sided\s+|hemispheric\s+)?"
                                  r"(MCA|middle cerebral|ischaemic stroke|cerebrovascular)", re.I)


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _the_visit(row):
    return next(one for one in _cohort(row.cohort)[row.mrn]
                if (one.get("metadata") or {}).get("event_index") == row.at)


def _every_passage(mrn, cohort):
    for encounter in _cohort(cohort)[mrn]:
        body = (encounter.get("note") or {}).get("note") or {}
        for field, written in body.items():
            if isinstance(written, str):
                yield (encounter.get("metadata") or {}).get("event_index"), field, written


def test_every_moved_passage_reads_the_side_the_record_gives():
    for row in AS_THE_SIDE_READS:
        written = ((_the_visit(row).get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written, (row.mrn, row.at, row.field)
        assert row.was not in written, (row.mrn, row.at, row.field)


def test_no_visit_of_the_post_stroke_record_weakens_the_right_side():
    for at, field, written in _every_passage("PT000456", "main"):
        assert not WEAKENS_THE_RIGHT.search(written), (at, field)


def test_no_visit_of_the_post_stroke_record_puts_the_lesion_on_the_left():
    for at, field, written in _every_passage("PT000456", "main"):
        assert not A_LESION_ON_THE_LEFT.search(written), (at, field)


def test_the_cortical_droop_spares_the_forehead():
    written = ((_the_visit(AS_THE_SIDE_READS[-1]).get("note") or {}).get("note") or {})["objective"]
    assert "sparing the forehead" in written
    assert "upper and lower face" not in written


def test_a_settled_passage_moves_nothing():
    for row in AS_THE_SIDE_READS:
        assert the_side_settled(_cohort(row.cohort)[row.mrn], row) == 0, (row.mrn, row.at)


def test_a_field_holding_neither_reading_is_refused():
    row = AS_THE_SIDE_READS[0]
    encounters = [{"metadata": {"event_index": row.at},
                   "note": {"note": {row.field: "Reviewed, stable."}}}]
    with pytest.raises(ValueError, match="does not say"):
        the_side_settled(encounters, row)


def test_a_visit_that_is_not_there_is_refused():
    row = AS_THE_SIDE_READS[0]
    with pytest.raises(ValueError, match="has no visit"):
        the_side_settled([{"metadata": {"event_index": row.at + 500}}], row)


def test_the_census_counts_the_visits_on_each_side():
    moved = {(row.mrn, row.at) for row in AS_THE_SIDE_READS if row.mrn == "PT000456"}
    assert len(moved) == VISITS_MIRRORING_IT
    examined = {at for at, _, written in _every_passage("PT000456", "main")
                if re.search(r"left[\s‑-]?(sided\s+)?(haemipar|hemipar|facial|side weakness|"
                             r"upper and lower limb strength|lower extremity)", written, re.I)}
    assert len(examined) == VISITS_EXAMINING_THE_SIDE_THE_LESION_GIVES
