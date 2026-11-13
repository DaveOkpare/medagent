"""A drug is given by a route it exists in.

Covers `let_a_drug_be_given_by_a_route_it_exists_in`: nine prose statements giving a
parenteral-only drug by mouth, and the thirteen sentences where the word "oral" belongs to the
other drug beside it.
"""

import functools
import json
import re
from pathlib import Path

import pytest

from sampling.let_a_drug_be_given_by_a_route_it_exists_in import (
    AS_THE_COURSE_IS_COMPLETED,
    AN_ORAL_COURSE_ORDERED,
    A_ROUTE_SETTLED,
    ARouteSettled,
    ordered,
    settled,
    the_cohort_of,
    the_visit_at,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": "emr.json", "eval": "emr_eval.json"}

# Drugs with no oral formulation at all. Matched on a word boundary that a hyphen also closes,
# because `cloxacillin` sits inside the oral flucloxacillin and `artemether` inside the oral
# artemether-lumefantrine.
NO_ORAL_FORM = ("ceftriaxone", "artesunate", "ampicillin", "gentamicin", "benzylpenicillin",
                "benzathine", "ceftazidime", "cefotaxime", "insulin", "oxytocin",
                "magnesium sulfate", "magnesium sulphate", "vancomycin", "meropenem",
                "streptomycin", "adrenaline", "epinephrine", "ketamine")
BY_NAME = {drug: re.compile(rf"(?<![a-z-]){re.escape(drug)}(?![a-z-])", re.I)
           for drug in NO_ORAL_FORM}
BY_MOUTH = re.compile(
    r"(?:oral(?:ly)?|by mouth|\bPO\b)\s{0,3}(?:[a-z/-]+\s){0,2}?(%s)"
    r"|(%s)\s+(?:[0-9.]+\s*m?g\s+)?(?:oral(?:ly)?|by mouth|\bPO\b)"
    % ("|".join(NO_ORAL_FORM), "|".join(NO_ORAL_FORM)), re.I)


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _the_visit(row):
    return the_visit_at(_cohort(the_cohort_of(row.mrn))[row.mrn], row.at)


def _the_passage(row):
    return ((_the_visit(row).get("note") or {}).get("note") or {}).get(row.field) or ""


def _the_passages(event):
    note = (event.get("note") or {}).get("note") or {}
    for key, value in note.items():
        if isinstance(value, str):
            yield key, value
        elif isinstance(value, list):
            for index, item in enumerate(value):
                if isinstance(item, str):
                    yield f"{key}[{index}]", item


def test_no_order_gives_a_parenteral_only_drug_an_oral_route():
    """The order census is the one the pass was built on, and it is nought."""
    wrong = [(mrn, (event.get("metadata") or {}).get("event_index"), order.get("drug_name"))
             for cohort in COHORTS
             for mrn, events in _cohort(cohort).items()
             for event in events
             for order in event.get("medications") or ()
             if "oral" in (order.get("route") or "").lower()
             and any(pattern.search(order.get("drug_name") or "")
                     for pattern in BY_NAME.values())]
    assert wrong == []


def test_the_combination_therapy_is_still_an_oral_order():
    """Artemether-lumefantrine is a tablet, and `artemether` sits inside the injectable.

    Pinning every order rather than a count, because the count moves whenever the corpus
    gains a malaria order and says nothing about the substring the pass had to guard.
    """
    combinations = [order for cohort in COHORTS for events in _cohort(cohort).values()
                    for event in events for order in event.get("medications") or ()
                    if "artemether" in (order.get("drug_name") or "").lower()]
    assert combinations
    assert [order for order in combinations
            if "oral" not in (order.get("route") or "").lower()] == []


def test_the_roster_is_the_class_that_was_measured():
    assert len(A_ROUTE_SETTLED) == 9
    assert len(AN_ORAL_COURSE_ORDERED) == 2


@pytest.mark.parametrize("row", A_ROUTE_SETTLED, ids=lambda row: f"{row.mrn}-{row.at}")
def test_every_sentence_names_a_route_the_drug_exists_in(row):
    passage = _the_passage(row)
    assert row.was not in passage
    assert row.instead in passage


@pytest.mark.parametrize("row", A_ROUTE_SETTLED, ids=lambda row: f"{row.mrn}-{row.at}")
def test_no_rewritten_sentence_still_gives_a_parenteral_drug_by_mouth(row):
    assert BY_MOUTH.search(_the_passage(row)) is None


@pytest.mark.parametrize("mrn,words", [
    ("PT000002", "ceftriaxone 2 g IV od"),
    ("PT000266", "ceftriaxone 2 g IV od"),
    ("PT000290", "streptomycin 1 g IM daily"),
    ("PT001289", "streptomycin 1 g IM od"),
    ("PT000035", "a second oral agent or insulin"),
    ("PT000250", "insulin glargine 8 units subcutaneously"),
])
def test_the_sentence_whose_oral_belongs_to_the_other_drug_is_left_whole(mrn, words):
    """Thirteen hits say the parenteral route in as many words; none of them moves."""
    assert any(words in passage for event in _cohort("train")[mrn]
               for _, passage in _the_passages(event))


@pytest.mark.parametrize("row", AN_ORAL_COURSE_ORDERED, ids=lambda row: row.mrn)
def test_the_oral_course_the_plan_names_is_ordered_once(row):
    orders = _the_visit(row).get("medications") or []
    named = [one for one in orders if one.get("drug_name") == row.order["drug_name"]]
    assert len(named) == 1
    assert named[0]["route"] == "oral"
    assert named[0]["dosage"] == AS_THE_COURSE_IS_COMPLETED["dosage"]


@pytest.mark.parametrize("row", AN_ORAL_COURSE_ORDERED, ids=lambda row: row.mrn)
def test_the_plan_that_names_the_oral_course_names_the_drug_ordered(row):
    plan = ((_the_visit(row).get("note") or {}).get("note") or {}).get("post_discharge_plan") or ""
    assert row.order["drug_name"] in plan.lower()


def test_a_row_already_written_is_not_written_twice():
    row = A_ROUTE_SETTLED[0]
    event = json.loads(json.dumps(_the_visit(row)))
    assert settled(event, row) is False


def test_an_order_already_recorded_is_not_recorded_twice():
    row = AN_ORAL_COURSE_ORDERED[0]
    event = json.loads(json.dumps(_the_visit(row)))
    assert ordered(event, row) is False


def test_a_row_whose_words_are_gone_is_refused():
    row = ARouteSettled("PT000005", 23, "daily_notes",
                        "oral benzylpenicillin", "intramuscular benzylpenicillin")
    event = json.loads(json.dumps(_the_visit(row)))
    with pytest.raises(ValueError, match="not once"):
        settled(event, row)
