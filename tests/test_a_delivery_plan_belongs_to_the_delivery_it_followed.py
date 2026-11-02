"""No delivery note holds the vocabulary of the other mode of delivery.

Covers `let_a_delivery_plan_belong_to_the_delivery_it_followed`, and carries three audits: no
caesarean record delivers an anterior shoulder, no vaginal delivery's record mentions a uterine
incision or an abdominal wound, and no note body of four hundred characters or more is shared by
two patients except the eclampsia delivery protocol, which is the same care whoever receives it.
"""

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_delivery_plan_belong_to_the_delivery_it_followed import (
    AS_A_CAESAREAN_DELIVERS, AS_A_SHOULDER_IS_DELIVERED, AS_THE_PLAN_FOLLOWS_THE_DELIVERY,
    CHART_FILES, WHERE_THE_PLAN_IS, followed, it_was_a_caesarean, the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
A_DELIVERY = re.compile(r"caesarean|cesarean|vaginal delivery", re.I)
WHAT_ONLY_A_VAGINAL_BIRTH_HAS = re.compile(
    r"\b(anterior shoulder|perineal (?:tear|care|repair|suture)|episiotomy|"
    r"perineum (?:is )?intact|second stage of labour)\b", re.I)
WHAT_ONLY_A_CAESAREAN_HAS = re.compile(
    r"\b(uterine incision|lower segment|abdominal (?:wound|dressing|incision)|"
    r"laparotomy wound)\b", re.I)
A_BODY_LONG_ENOUGH_TO_BE_WRITTEN_ONCE = 400
# Distinct bodies of that length, which is every one of them once none is shared.
LONG_BODIES_IN_THE_CORPUS = 22318
A_DELIVERY_WORTH_TRUSTING = {"train": 8, "eval": 1}


def the_deliveries_of(cohort):
    """Every visit whose own diagnoses say a baby was delivered at it."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            named = " ".join(diagnosis.get("name") or "" for diagnosis
                             in (event.get("metadata") or {}).get("diagnoses") or [])
            if A_DELIVERY.search(named):
                yield mrn, (event.get("metadata") or {}).get("event_index"), event


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_deliveries_rather_than_finding_none(cohort):
    assert len(list(the_deliveries_of(cohort))) >= A_DELIVERY_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_caesarean_record_holds_the_vocabulary_of_a_vaginal_birth(cohort):
    crossed = [(mrn, at, field, found.group(0))
               for mrn, at, event in the_deliveries_of(cohort) if it_was_a_caesarean(event)
               for field, written in (((event.get("note") or {}).get("note") or {})).items()
               if isinstance(written, str)
               for found in WHAT_ONLY_A_VAGINAL_BIRTH_HAS.finditer(written)]
    assert crossed == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_vaginal_delivery_holds_the_vocabulary_of_a_caesarean(cohort):
    crossed = [(mrn, at, field, found.group(0))
               for mrn, at, event in the_deliveries_of(cohort) if not it_was_a_caesarean(event)
               for field, written in (((event.get("note") or {}).get("note") or {})).items()
               if isinstance(written, str)
               for found in WHAT_ONLY_A_CAESAREAN_HAS.finditer(written)]
    assert crossed == []


def test_no_long_note_body_is_shared_by_two_patients():
    """No note body of four hundred characters or more is written twice.

    Three records shared the eclampsia delivery plan word for word while one of them was a vaginal
    birth and two were caesareans. The sentence about the oxytocin now says what each mode can
    say, and `let_a_ward_note_be_written_in_the_wards_own_shape` has since rewritten all three as
    discharge summaries, which puts that plan into a course narrative naming each patient's own
    infant, weight, Apgars, blood loss and haemoglobin. None of the corpus's 22,318 long bodies is
    now shared.
    """
    seen = defaultdict(set)
    for cohort in THE_CHARTS:
        for mrn, events in THE_CHARTS[cohort].items():
            for event in events:
                for written in (((event.get("note") or {}).get("note") or {})).values():
                    if (isinstance(written, str)
                            and len(written) >= A_BODY_LONG_ENOUGH_TO_BE_WRITTEN_ONCE):
                        seen[hashlib.sha1(written.encode()).hexdigest()].add((cohort, mrn))
    assert not [sorted(holders) for holders in seen.values() if len(holders) > 1]
    assert len(seen) == LONG_BODIES_IN_THE_CORPUS


@pytest.mark.parametrize("cohort", sorted(AS_THE_PLAN_FOLLOWS_THE_DELIVERY))
def test_every_measured_plan_already_follows_its_own_delivery(cohort):
    chart = THE_CHARTS[cohort]
    assert all(followed(the_visit_at(chart.get(row.mrn) or [], row.at)) is False
               for row in AS_THE_PLAN_FOLLOWS_THE_DELIVERY[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_THE_PLAN_FOLLOWS_THE_DELIVERY))
def test_every_measured_visit_is_a_caesarean(cohort):
    chart = THE_CHARTS[cohort]
    assert all(it_was_a_caesarean(the_visit_at(chart.get(row.mrn) or [], row.at))
               for row in AS_THE_PLAN_FOLLOWS_THE_DELIVERY[cohort])


@pytest.mark.parametrize("named, caesarean", [
    ("Emergency caesarean section", True),
    ("Elective Cesarean Section", True),
    ("Induced vaginal delivery", False),
    ("Spontaneous vaginal delivery at term", False),
    ("", False),
])
def test_a_visit_says_itself_how_the_baby_was_delivered(named, caesarean):
    event = {"metadata": {"diagnoses": [{"name": named}] if named else []}}
    assert it_was_a_caesarean(event) is caesarean


def test_a_plan_is_written_once_and_then_left_alone():
    event = {"metadata": {"event_index": 1, "diagnoses": [{"name": "Emergency caesarean section"}]},
             "note": {"note": {WHERE_THE_PLAN_IS:
                               f"Keep observations four-hourly. {AS_A_SHOULDER_IS_DELIVERED} "
                               "Paracetamol 1 g six-hourly."}}}
    assert followed(event) is True
    written = event["note"]["note"][WHERE_THE_PLAN_IS]
    assert AS_A_CAESAREAN_DELIVERS in written
    assert written.startswith("Keep observations four-hourly.")
    assert written.endswith("Paracetamol 1 g six-hourly.")
    assert followed(event) is False


def test_a_vaginal_delivery_is_refused():
    event = {"metadata": {"event_index": 1, "diagnoses": [{"name": "Induced vaginal delivery"}]},
             "note": {"note": {WHERE_THE_PLAN_IS: AS_A_SHOULDER_IS_DELIVERED}}}
    with pytest.raises(ValueError, match="not a caesarean"):
        followed(event)


def test_a_caesarean_plan_saying_neither_sentence_is_refused():
    event = {"metadata": {"event_index": 1, "diagnoses": [{"name": "Emergency caesarean section"}]},
             "note": {"note": {WHERE_THE_PLAN_IS: "Keep observations four-hourly."}}}
    with pytest.raises(ValueError, match="no part of the note says"):
        followed(event)
