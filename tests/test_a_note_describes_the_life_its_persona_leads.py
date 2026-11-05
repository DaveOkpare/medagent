"""A note describes the life its persona leads.

Covers `let_a_note_describe_the_life_its_persona_leads`. The corpus checks read each note against
its own patient's `occupation`; the rest pin the roster's shape, because the wording is per record
and a mistyped span would silently do nothing.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_note_describe_the_life_its_persona_leads import (
    A_TRADE_THE_PERSONA_IS_NOT,
    settled,
    the_event_index_of,
    the_trade_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
TRADES = frozenset((
    "hairdresser", "marketing coordinator", "teacher", "tailor", "farmer", "driver", "nurse",
    "trader", "fisherman", "fisherwoman", "mechanic", "bricklayer", "clerk", "seamstress",
    "carpenter", "welder", "shopkeeper", "accountant", "engineer", "lawyer", "banker",
    "security guard", "domestic worker", "cleaner", "miner", "soldier", "pharmacist",
    "architect", "barber", "butcher", "baker"))
# Two names for one trade, which are not a contradiction.
SAME = {"miner": ("mineworker",), "trader": ("trading",), "farmer": ("farming",),
        "driver": ("driving",), "nurse": ("nursing",), "tailor": ("tailoring",)}
A_TRADE = re.compile(
    r"(?:works as|working as|employed as|year[‑\- ]old)[^.]{0,35}?\b("
    + "|".join(sorted(TRADES, key=len, reverse=True)) + r")\b", re.I)
# The three whose persona names no trade at all, where the trade came out rather than being swapped.
NO_LONGER_WORKING = {"PT000747", "PT000917", "PT001042"}


@pytest.fixture(scope="module")
def charts():
    both = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return both


@pytest.fixture(scope="module")
def records():
    both = {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    both.update({one["mrn_no"]: one for one in
                 json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))})
    return both


def the_visit_at(chart, event_index):
    return next(one for one in chart if one["metadata"]["event_index"] == event_index)


def the_prose_of(visit):
    return " ".join(str(one) for one in visit["note"]["note"].values() if isinstance(one, str))


# ---- the corpus ---------------------------------------------------------------------------------

@pytest.mark.parametrize("row", A_TRADE_THE_PERSONA_IS_NOT,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_the_trade_the_persona_is_not_is_gone(charts, row):
    assert row.was not in the_prose_of(the_visit_at(charts[row.mrn], row.event_index))


@pytest.mark.parametrize("row", A_TRADE_THE_PERSONA_IS_NOT,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_the_life_the_persona_leads_is_there(charts, row):
    assert row.instead in the_prose_of(the_visit_at(charts[row.mrn], row.event_index))


@pytest.mark.parametrize("row", A_TRADE_THE_PERSONA_IS_NOT,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_the_replacement_names_the_patients_own_occupation(records, row):
    """Each replacement has to carry a word of the occupation field, or it is somebody else's."""
    own = (records[row.mrn].get("occupation") or "").lower()
    if row.mrn in NO_LONGER_WORKING:
        return
    words = {one.strip("(),/") for one in own.split() if len(one) > 4}
    assert any(word[:6] in row.instead.lower() for word in words), (own, row.instead)


@pytest.mark.parametrize("mrn", sorted(NO_LONGER_WORKING))
def test_a_persona_who_no_longer_works_is_given_no_trade(records, mrn):
    """"A 70-year-old Guinean no-longer-working" is not a sentence, so the trade comes out."""
    own = (records[mrn].get("occupation") or "").lower()
    assert "no longer working" in own or "out-of-school" in own
    row = next(one for one in A_TRADE_THE_PERSONA_IS_NOT if one.mrn == mrn)
    assert not any(trade in row.instead.lower() for trade in TRADES)


def test_no_note_in_the_corpus_names_a_trade_its_persona_is_not(charts, records):
    """The invariant the pass closes, read back off the corpus."""
    off = []
    for mrn, patient in records.items():
        own = (patient.get("occupation") or "").lower()
        elsewhere = {one for one in TRADES
                     if one not in own and not any(s in own for s in SAME.get(one, ()))}
        for visit in charts.get(mrn) or ():
            prose = the_prose_of(visit).lower()
            if not any(trade in prose for trade in elsewhere):
                continue
            for said in A_TRADE.findall(prose):
                if said in elsewhere:
                    off.append(f"{mrn} ev{visit['metadata']['event_index']} {said}")
                    break
    assert off == [], off[:12]


def test_the_pass_reports_nothing_against_the_corpus_as_it_stands(charts, records):
    for mrn in {row.mrn for row in A_TRADE_THE_PERSONA_IS_NOT}:
        assert settled(records[mrn], charts[mrn]) == {}


# ---- the roster ---------------------------------------------------------------------------------

def test_the_roster_names_each_visit_once():
    named = [(row.mrn, row.event_index) for row in A_TRADE_THE_PERSONA_IS_NOT]
    assert len(named) == len(set(named)) == 42


def test_no_replacement_contains_the_trade_it_replaces():
    """What makes the pass settle: a second run finds nothing left to rewrite."""
    for row in A_TRADE_THE_PERSONA_IS_NOT:
        assert row.was not in row.instead


def test_every_row_says_what_the_persona_records():
    for row in A_TRADE_THE_PERSONA_IS_NOT:
        assert row.because and row.because[0].islower()


def test_no_span_is_so_short_it_could_match_another_sentence():
    for row in A_TRADE_THE_PERSONA_IS_NOT:
        assert len(row.was) >= 8, row


# ---- the helpers --------------------------------------------------------------------------------

A_ROW = A_TRADE_THE_PERSONA_IS_NOT[0]


def test_a_trade_is_rewritten_in_whichever_field_holds_it():
    visit = {"note": {"note": {"hospital_course_narrative": f"a man, {A_ROW.was}, attended"}}}
    assert the_trade_settled(visit, A_ROW) == 1
    assert A_ROW.instead in visit["note"]["note"]["hospital_course_narrative"]


def test_a_trade_already_settled_is_reported_once_only():
    visit = {"note": {"note": {"subjective": A_ROW.was}}}
    assert the_trade_settled(visit, A_ROW) == 1
    assert the_trade_settled(visit, A_ROW) == 0


def test_a_visit_that_does_not_hold_the_trade_is_left_alone():
    visit = {"note": {"note": {"subjective": "nothing of the sort"}}}
    assert the_trade_settled(visit, A_ROW) == 0


def test_a_visit_carrying_no_note_is_left_alone():
    assert the_trade_settled({}, A_ROW) == 0


def test_the_event_index_is_read_from_a_metadata_nested_under_the_note():
    assert the_event_index_of({"note": {"metadata": {"event_index": 22}}}) == 22


def test_a_patient_the_roster_does_not_name_is_left_alone():
    assert settled({"mrn_no": "PT000001"}, [{"metadata": {"event_index": 1}}]) == {}
