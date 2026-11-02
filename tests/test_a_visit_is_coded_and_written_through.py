"""A visit is coded, and written, all the way through.

Two plans stopped before their own sentence ended, one review claimed a result the visit five days
before it had taken, and one visit was coded for how the injury happened rather than what
happened.
"""

import functools
import json
import pathlib
import re

import pytest

from sampling.let_a_visit_be_coded_and_written_through import (
    AS_THE_INJURY_IS_CODED,
    AS_THE_PASSAGE_READS,
    PASSAGES_STOPPING_SHORT,
    the_injury_settled,
    the_passage_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}
# A preposition with no object, which the two corrected plans were the only real instances of.
A_BARE_PREPOSITION = re.compile(r"(?<!as )\b(after|before|during|within|between|from|until|"
                                r"exceeding|alongside|towards|onto|unless)\s*[;.](?!\d)")
AN_EMPTY_ITEM = re.compile(r"(?:\d+\.|[•\-])\s*[A-Z][A-Za-z /‑-]{0,34}:\s*(?:\.|$)")
AN_EXTERNAL_CAUSE = re.compile(r"^[VWXY]\d")


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _the_visit(row):
    return next(one for one in _cohort(row.cohort)[row.mrn]
                if (one.get("metadata") or {}).get("event_index") == row.at)


def _every_diagnosis():
    for cohort in COHORTS:
        for mrn, encounters in _cohort(cohort).items():
            for encounter in encounters:
                coded = (encounter.get("metadata") or {}).get("diagnoses") or ()
                yield mrn, (encounter.get("metadata") or {}).get("event_index"), coded


def test_every_moved_passage_finishes_its_sentence():
    for row in AS_THE_PASSAGE_READS:
        written = ((_the_visit(row).get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written, (row.mrn, row.at, row.field)
        assert row.was not in written, (row.mrn, row.at, row.field)


def test_no_plan_leaves_an_item_empty():
    for cohort in COHORTS:
        for mrn, encounters in _cohort(cohort).items():
            for encounter in encounters:
                body = (encounter.get("note") or {}).get("note") or {}
                for field, written in body.items():
                    if isinstance(written, str):
                        assert not AN_EMPTY_ITEM.search(written), (mrn, field)


def test_the_corrected_plans_are_the_only_bare_prepositions_that_were_real():
    """The rest of the sweep's hits are ordinary English, so the count is what it was measured at."""
    bare = 0
    for cohort in COHORTS:
        for encounters in _cohort(cohort).values():
            for encounter in encounters:
                body = (encounter.get("note") or {}).get("note") or {}
                for written in body.values():
                    if isinstance(written, str):
                        bare += len(A_BARE_PREPOSITION.findall(written))
    stopped = [row for row in AS_THE_PASSAGE_READS if A_BARE_PREPOSITION.search(row.was)]
    assert len(stopped) == PASSAGES_STOPPING_SHORT - 1
    assert bare > 0


def test_the_eradication_review_credits_the_visit_that_took_the_antigen():
    row = next(one for one in AS_THE_PASSAGE_READS if one.field == "objective")
    body = (_the_visit(row).get("note") or {}).get("note") or {}
    assert "taken at the last visit" in body["objective"]
    assert "taken at the last visit" in body["assessment"]


def test_the_hiv_codes_another_pass_deferred_are_still_there():
    """B20, B20.9 and B24 are all codable rubrics in the WHO classification this corpus uses.

    `let_a_diagnosis_label_agree_with_its_code` left the eight on B20.9 and B24 for that reason,
    and B24 is in fact the rubric for HIV disease with no specified resulting condition, so
    normalising them onto the majority's bare B20 would assert a classification policy rather
    than fix a fault.
    """
    deferred = {diagnosis["icd10_code"] for _, _, coded in _every_diagnosis()
                for diagnosis in coded if diagnosis["icd10_code"] in {"B20.9", "B24"}}
    assert deferred == {"B20.9", "B24"}


def test_no_visit_is_coded_only_for_how_the_injury_happened():
    for mrn, at, coded in _every_diagnosis():
        if not coded:
            continue
        if all(AN_EXTERNAL_CAUSE.match(diagnosis["icd10_code"]) for diagnosis in coded):
            raise AssertionError((mrn, at, [one["icd10_code"] for one in coded]))


def test_the_injury_is_coded_before_the_cause_that_made_it():
    row = AS_THE_INJURY_IS_CODED[0]
    coded = (_the_visit(row).get("metadata") or {}).get("diagnoses") or []
    assert coded[0]["icd10_code"] == row.code
    assert any(AN_EXTERNAL_CAUSE.match(one["icd10_code"]) for one in coded[1:])


def test_a_settled_record_moves_nothing():
    for row in AS_THE_PASSAGE_READS:
        assert the_passage_settled(_cohort(row.cohort)[row.mrn], row) == 0, (row.mrn, row.at)
    for row in AS_THE_INJURY_IS_CODED:
        assert the_injury_settled(_cohort(row.cohort)[row.mrn], row) == 0, row.mrn


def test_a_field_holding_neither_reading_is_refused():
    row = AS_THE_PASSAGE_READS[0]
    encounters = [{"metadata": {"event_index": row.at},
                   "note": {"note": {row.field: "Reviewed and discharged."}}}]
    with pytest.raises(ValueError, match="does not say"):
        the_passage_settled(encounters, row)
