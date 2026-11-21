"""A stored dispatch payload is what its patient and its protocol earn.

Covers `let_a_dispatch_payload_carry_its_own_patient_and_protocol`: which fields it names as stale,
that a rebuilt payload settles on a second run, and that no stored payload in either cohort differs
from the derived one.
"""

import copy
from functools import lru_cache
from pathlib import Path

import pytest

from data.corpus_files import read
from sampling.apply_escalation_routes import expected_dispatch_payload
from sampling.let_a_dispatch_payload_carry_its_own_patient_and_protocol import (
    COHORT_FILES,
    payloads_in,
    payloads_settled,
    stale_fields,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


@lru_cache(maxsize=None)
def _cohort(name):
    seeds_file, patients_file = COHORT_FILES[name]
    return read(DATA_DIR / seeds_file), {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}


def _one_dispatch():
    seeds, people = _cohort("train")
    for mrn, record in seeds.items():
        for _segment, _payload in payloads_in(record):
            return people[mrn], copy.deepcopy(record)
    raise LookupError("the corpus holds no dispatch")


def test_a_payload_the_builder_would_write_is_not_stale():
    patient, record = _one_dispatch()
    segment, stored = next(payloads_in(record))
    assert stale_fields(stored, expected_dispatch_payload(patient, segment)) == ()


def test_a_callback_number_that_is_not_the_patients_is_named():
    patient, record = _one_dispatch()
    segment, stored = next(payloads_in(record))
    stored["phone_number"] = "+000 00 000 0000"
    assert stale_fields(stored, expected_dispatch_payload(patient, segment)) == ("phone_number",)


def test_an_address_and_a_determinant_are_named_separately():
    patient, record = _one_dispatch()
    segment, stored = next(payloads_in(record))
    stored["location"]["address"] = "Plot 1, Nowhere"
    stored["mpds_code"] = "32-D-1"
    assert set(stale_fields(stored, expected_dispatch_payload(patient, segment))) == {"address", "mpds_code"}


def test_a_stale_payload_is_rebuilt_and_a_second_run_changes_nothing():
    patient, record = _one_dispatch()
    segment, stored = next(payloads_in(record))
    stored["phone_number"] = "+000 00 000 0000"
    assert payloads_settled(patient, record) == {"phone_number": 1}
    assert stored["phone_number"] == patient["phone_number"]
    assert payloads_settled(patient, record) == {}


def test_a_record_with_no_dispatch_has_nothing_to_settle():
    seeds, people = _cohort("train")
    mrn, record = next((mrn, record) for mrn, record in seeds.items() if not list(payloads_in(record)))
    assert payloads_settled(people[mrn], copy.deepcopy(record)) == {}


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_stored_payload_differs_from_the_derived_one(cohort):
    seeds, people = _cohort(cohort)
    stale = [(mrn, segment["segment_id"]) for mrn, record in seeds.items()
             for segment, stored in payloads_in(record)
             if stale_fields(stored, expected_dispatch_payload(people[mrn], segment))]
    assert stale == []
