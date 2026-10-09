"""Keeping the evaluation cohort's assistants out of the training cohort."""

import collections
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from sampling.let_the_eval_cohort_have_its_own_assistants import (
    exchanged_for_their_own,
    given_their_own_assistants,
    the_identities_in,
    the_identities_nobody_holds,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def identity(number: int) -> Dict[str, Any]:
    return {"identity_id": f"AID-{number:04d}", "assistant_name": f"Afya{number}",
            "company_name": f"Afya{number} Health", "tone": "Warm and reassuring"}


def seeds(*assigned: int) -> Dict[str, Any]:
    return {f"EV{index:06d}": {"assistant_identity": identity(number)}
            for index, number in enumerate(assigned, start=1)}


def held(seeds_of_a_cohort: Dict[str, Any]) -> collections.Counter:
    return collections.Counter(json.dumps(record.get("assistant_identity"), sort_keys=True)
                               for record in seeds_of_a_cohort.values())


# ---- the pass itself -----------------------------------------------------------------------------


def test_the_identities_a_cohort_holds_are_counted_once_each() -> None:
    assert the_identities_in(seeds(1, 2, 2, 3)) == {"AID-0001", "AID-0002", "AID-0003"}


def test_a_record_with_no_assistant_holds_no_identity() -> None:
    assert the_identities_in({"EV000001": {}}) == set()


def test_a_spare_identity_is_one_neither_cohort_holds() -> None:
    pool = [identity(number) for number in range(1, 6)]
    spare = list(the_identities_nobody_holds(pool, {"AID-0002", "AID-0004"}))
    assert [one["identity_id"] for one in spare] == ["AID-0001", "AID-0003", "AID-0005"]


def test_each_shared_identity_is_exchanged_for_a_different_spare() -> None:
    instead = exchanged_for_their_own({"AID-0001", "AID-0002"},
                                      iter([identity(9), identity(10)]))
    assert {one["identity_id"] for one in instead.values()} == {"AID-0009", "AID-0010"}


def test_a_pool_with_too_few_spares_is_an_error_rather_than_a_reused_identity() -> None:
    with pytest.raises(RuntimeError, match="AID-0002"):
        exchanged_for_their_own({"AID-0001", "AID-0002"}, iter([identity(9)]))


def test_only_the_patients_behind_a_shared_assistant_move() -> None:
    cohort = seeds(1, 2, 3)
    moved = given_their_own_assistants(cohort, {"AID-0002": identity(9)})
    assert moved == 1
    assert the_identities_in(cohort) == {"AID-0001", "AID-0009", "AID-0003"}


def test_patients_sharing_an_assistant_move_together() -> None:
    """Several evaluation patients may be registered with one product, which is true of real
    ones; exchanging a patient at a time would break those groups apart."""
    cohort = seeds(1, 1, 1, 2)
    given_their_own_assistants(cohort, {"AID-0001": identity(9)})
    assert sorted(held(cohort).values()) == [1, 3]


def test_an_exchange_gives_each_record_its_own_copy() -> None:
    """A shared dict would make a later edit to one patient's assistant show up on another's."""
    cohort = seeds(1, 1)
    given_their_own_assistants(cohort, {"AID-0001": identity(9)})
    first, second = (record["assistant_identity"] for record in cohort.values())
    assert first == second and first is not second


def test_a_cohort_with_nothing_shared_does_not_move() -> None:
    cohort = seeds(1, 2)
    assert given_their_own_assistants(cohort, {}) == 0


# ---- the invariant, asserted against the stored cohorts ------------------------------------------


@pytest.fixture(scope="module")
def stored() -> List[Dict[str, Any]]:
    return [json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
            for name in ("session_seeds.json", "session_seeds_eval.json")]


@pytest.mark.parametrize("field", ["identity_id", "assistant_name", "company_name"])
def test_no_assistant_is_registered_in_both_cohorts(stored: List[Dict[str, Any]],
                                                    field: str) -> None:
    """An evaluation patient behind an assistant the training cohort taught is leakage: a model
    scored on them is being asked about a product it was fitted to."""
    train, evaluation = ({(record.get("assistant_identity") or {}).get(field)
                          for record in cohort.values()} for cohort in stored)
    assert not (train & evaluation) - {None}


def test_every_stored_record_has_an_assistant(stored: List[Dict[str, Any]]) -> None:
    for cohort in stored:
        assert all(record.get("assistant_identity") for record in cohort.values())
