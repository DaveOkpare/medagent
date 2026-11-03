"""Both of the injuries a diagnosis names carry a code.

Twenty-six visits name a splenic injury and a femoral shaft fracture in one templated diagnosis and
coded only the spleen.
"""

import functools
import json
import pathlib
import re

import pytest

from sampling.let_both_named_injuries_be_coded import (
    AS_THE_FRACTURE_IS_NAMED,
    AS_THE_POLYTRAUMA_IS_NAMED,
    THE_CODE_FOR_THE_FEMUR,
    THE_CODE_FOR_THE_SPLEEN,
    VISITS_CODING_A_POLYTRAUMA_AS_MULTIPLE_INJURIES,
    WHOSE_SECOND_INJURY_IS_UNCODED,
    the_second_injury_coded,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}
# Unspecified multiple injuries, the other way this corpus codes a collision.
AS_MULTIPLE_INJURIES = "T07"
NAMES_A_FRACTURE = re.compile(r"fracture", re.IGNORECASE)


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
                yield mrn, (encounter.get("metadata") or {}), \
                    (encounter.get("metadata") or {}).get("diagnoses") or ()


def test_every_polytrauma_visit_codes_both_injuries():
    for mrn, _, coded in _every_diagnosis():
        if not any(one["name"] == AS_THE_POLYTRAUMA_IS_NAMED for one in coded):
            continue
        carried = {one["icd10_code"] for one in coded}
        assert THE_CODE_FOR_THE_SPLEEN in carried, mrn
        assert THE_CODE_FOR_THE_FEMUR in carried, mrn


def test_the_fracture_code_follows_the_injury_it_joins():
    for row in WHOSE_SECOND_INJURY_IS_UNCODED:
        coded = (_the_visit(row).get("metadata") or {}).get("diagnoses") or []
        where = [one["icd10_code"] for one in coded]
        assert where.index(THE_CODE_FOR_THE_FEMUR) == where.index(THE_CODE_FOR_THE_SPLEEN) + 1, \
            (row.mrn, row.at, where)


def test_the_fracture_is_named_the_way_the_corpus_names_it():
    for row in WHOSE_SECOND_INJURY_IS_UNCODED:
        coded = (_the_visit(row).get("metadata") or {}).get("diagnoses") or []
        named = next(one["name"] for one in coded
                     if one["icd10_code"] == THE_CODE_FOR_THE_FEMUR)
        assert named == AS_THE_FRACTURE_IS_NAMED
        assert NAMES_A_FRACTURE.search(named)


def test_the_other_way_the_corpus_codes_a_collision_is_left_alone():
    """Three visits code a polytrauma as unspecified multiple injuries, which is not overruled."""
    counted = sum(1 for _, _, coded in _every_diagnosis() for one in coded
                  if one["icd10_code"] == AS_MULTIPLE_INJURIES)
    assert counted == VISITS_CODING_A_POLYTRAUMA_AS_MULTIPLE_INJURIES


def test_a_settled_visit_moves_nothing():
    for row in WHOSE_SECOND_INJURY_IS_UNCODED:
        assert the_second_injury_coded(_cohort(row.cohort)[row.mrn], row) == 0, (row.mrn, row.at)


def test_a_visit_without_the_polytrauma_is_refused():
    row = WHOSE_SECOND_INJURY_IS_UNCODED[0]
    encounters = [{"metadata": {"event_index": row.at,
                                "diagnoses": [{"name": "Malaria", "icd10_code": "B50.9"}]}}]
    with pytest.raises(ValueError, match="does not carry the polytrauma"):
        the_second_injury_coded(encounters, row)


def test_a_visit_that_is_not_there_is_refused():
    row = WHOSE_SECOND_INJURY_IS_UNCODED[0]
    with pytest.raises(ValueError, match="has no visit"):
        the_second_injury_coded([{"metadata": {"event_index": row.at + 500}}], row)


def test_the_census_counts_every_visit_that_named_a_second_injury():
    named = {(mrn, metadata.get("event_index")) for mrn, metadata, coded in _every_diagnosis()
             if any(one["name"] == AS_THE_POLYTRAUMA_IS_NAMED for one in coded)}
    assert len(named) == len(WHOSE_SECOND_INJURY_IS_UNCODED)
