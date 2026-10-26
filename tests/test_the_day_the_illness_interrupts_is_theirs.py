"""Keeping the day an illness interrupts the day the patient's own occupation gives them.

Two clauses of a brief come from the patient's working life: what the illness is costing them and
what made them ask today. Both are literals from that working life's own pool, so a brief quoting
another pool is describing a life the record does not give this patient -- a software developer
whose cooking is piling up, a marketing manager losing money at a market stall.
"""

import json
import pathlib

import pytest

from data.presentation_axes import COST_OF_IT, WorkLife, _PROMPTED_BY_WORK_LIFE, work_life_of
from sampling.let_the_day_the_illness_interrupts_be_theirs import (
    THE_POOLS_A_WORKING_LIFE_DECIDES,
    the_clause_in_their_own_life,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = (("patients.json", "session_seeds.json"), ("patient_eval.json", "session_seeds_eval.json"))


def test_a_clause_is_carried_across_at_its_own_position():
    written = f"and {COST_OF_IT[WorkLife.MARKET][1]} today"
    settled = the_clause_in_their_own_life(COST_OF_IT, written, WorkLife.OFFICE)
    assert settled == f"and {COST_OF_IT[WorkLife.OFFICE][1]} today"


def test_a_brief_already_in_the_right_life_is_left_alone():
    written = f"and {COST_OF_IT[WorkLife.OFFICE][2]} today"
    assert the_clause_in_their_own_life(COST_OF_IT, written, WorkLife.OFFICE) == written


def test_carrying_a_clause_across_twice_changes_nothing_the_second_time():
    written = f"{COST_OF_IT[WorkLife.HOME][0]}; {_PROMPTED_BY_WORK_LIFE[WorkLife.HOME][0]}"
    once = the_clause_in_their_own_life(COST_OF_IT, written, WorkLife.ROAD)
    assert the_clause_in_their_own_life(COST_OF_IT, once, WorkLife.ROAD) == once


def test_the_pools_are_parallel_so_a_position_means_the_same_in_each():
    for pool in THE_POOLS_A_WORKING_LIFE_DECIDES:
        assert len(pool) == len(WorkLife)
        assert len({len(clauses) for clauses in pool.values()}) == 1


@pytest.mark.parametrize("patients_file,seeds_file", COHORTS)
def test_no_brief_quotes_a_working_life_its_patient_does_not_have(patients_file, seeds_file):
    patients = {one["mrn_no"]: one for one in
                json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    borrowed = []
    for mrn, record in seeds.items():
        patient = patients.get(mrn)
        if patient is None:
            continue
        theirs = work_life_of(patient.get("occupation") or "", float(patient["age"]))
        for session in record.get("sessions") or ():
            for segment in session.get("segments") or ():
                brief = segment.get("details") or ""
                for pool in THE_POOLS_A_WORKING_LIFE_DECIDES:
                    for life, clauses in pool.items():
                        if life is theirs:
                            continue
                        borrowed += [(mrn, patient["occupation"], theirs.name, life.name, clause)
                                     for clause in clauses if clause in brief]
    assert not borrowed, borrowed[:5]
