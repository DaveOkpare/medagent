"""Oxytocin runs by a route it can run by, and follows the birth it is given for."""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sampling.let_a_uterotonic_be_given_by_a_route_it_can_take import (
    AS_A_REWRITE_IS_REPORTED,
    AS_THE_BOLUS_IS_READ,
    AS_THE_BOLUS_READS,
    AS_THE_HIGHLIGHT_READS,
    AS_THE_INFUSION_READS,
    AS_THE_ORDER_IS_SPLIT,
    AS_THE_UTEROTONIC_FOLLOWS_THE_DELIVERY,
    A_HIGHLIGHT_OF_THE_IMPOSSIBLE_ROW,
    A_RATE_BY_A_ROUTE_WITH_NONE,
    settled,
    the_highlight_repointed,
    the_impossible_order_in,
    the_order_split,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
THE_UTEROTONIC = "oxytocin"
# The route by which a continuous infusion can be run at all.
AN_INFUSION_RUNS_BY = "intravenous"
# The visits this pass addresses, and the three whose uterotonic also had to move.
A_VISIT_ADDRESSED = 8
AN_OBSTRUCTED_LABOUR_MOVED = {"PT000805", "PT000811", "PT001255"}


def _read(filename: str) -> Any:
    """One corpus file."""
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


THE_RECORDS = {cohort: _read(patients) for cohort, (patients, _emr) in COHORT_FILES.items()}
THE_VISITS = {cohort: _read(emr) for cohort, (_patients, emr) in COHORT_FILES.items()}


def _the_cohort_of(mrn: str) -> str:
    """Which cohort a record belongs to."""
    return "eval" if mrn.startswith("EV") else "main"


def _the_visit(mrn: str, index: int) -> Dict[str, Any]:
    """One visit of the corpus, by record and event index."""
    return next(one for one in THE_VISITS[_the_cohort_of(mrn)][mrn]
                if one["metadata"]["event_index"] == index)


def _the_planned_visit(mrn: str, index: int) -> Dict[str, Any]:
    """One planned visit of the corpus, by record and event index."""
    profile = next(one for one in THE_RECORDS[_the_cohort_of(mrn)] if one["mrn_no"] == mrn)
    return next(one for one in profile["expected_event_timeline"]
                if one["event_index"] == index)


def _the_orders_of(encounter: Dict[str, Any], drug: str) -> List[Dict[str, Any]]:
    """Every order of one drug a visit holds."""
    return [order for order in encounter.get("medications") or ()
            if drug in str(order.get("drug_name") or "").lower()]


def _an_impossible_visit() -> Dict[str, Any]:
    """One visit holding the order that cannot be given."""
    return {"metadata": {"event_index": 1},
            "note": {"note": {}},
            "medications": [{"drug_name": "cefazolin", "dosage": 2.0, "dosage_unit": "g",
                             "route": "intravenous", "frequency": "once only",
                             "duration": "single dose", "adherence_status_verified": True},
                            {"drug_name": "oxytocin", "dosage": 10, "dosage_unit": "units/hour",
                             "route": "intramuscular", "frequency": "continuous infusion",
                             "duration": "single dose then 40 IU in 1 L infusion over 4 hours",
                             "adherence_status_verified": True}]}


def test_the_impossible_order_is_found_where_it_stands() -> None:
    assert the_impossible_order_in(_an_impossible_visit()) == 1


def test_a_visit_with_no_such_order_reports_none() -> None:
    assert the_impossible_order_in({"medications": []}) is None
    assert the_impossible_order_in({}) is None


def test_a_correct_bolus_is_not_read_as_the_impossible_order() -> None:
    """The house row shares the drug and the route, and differs only in what it claims."""
    assert the_impossible_order_in({"medications": [dict(AS_THE_BOLUS_READS)]}) is None


def test_the_split_leaves_the_bolus_and_the_infusion_in_its_place() -> None:
    visit = _an_impossible_visit()
    assert the_order_split(visit) == 1
    assert visit["medications"][1] == AS_THE_BOLUS_READS
    assert visit["medications"][2] == AS_THE_INFUSION_READS


def test_the_split_leaves_the_other_orders_where_they_were() -> None:
    visit = _an_impossible_visit()
    the_order_split(visit)
    assert visit["medications"][0]["drug_name"] == "cefazolin"
    assert len(visit["medications"]) == 3


def test_splitting_twice_splits_once() -> None:
    visit = _an_impossible_visit()
    assert the_order_split(visit) == 1
    assert the_order_split(visit) == 0
    assert len(_the_orders_of(visit, THE_UTEROTONIC)) == 2


def test_the_bolus_and_the_infusion_are_separate_objects_per_visit() -> None:
    """Two visits sharing one dict would have one visit's later edit reach the other."""
    first, second = _an_impossible_visit(), _an_impossible_visit()
    the_order_split(first)
    the_order_split(second)
    assert first["medications"][1] is not second["medications"][1]


def test_the_infusion_runs_by_a_route_an_infusion_can_run_by() -> None:
    assert AS_THE_INFUSION_READS["route"] == AN_INFUSION_RUNS_BY
    assert AS_THE_INFUSION_READS["frequency"] == "continuous infusion"


def test_the_bolus_claims_a_dose_and_not_a_rate() -> None:
    """`units/hour` is what made the row impossible; an international unit is an amount."""
    assert AS_THE_BOLUS_READS["dosage_unit"] == "IU"
    assert "hour" not in AS_THE_BOLUS_READS["dosage_unit"]
    assert AS_THE_BOLUS_READS["frequency"] == "once only"


def test_the_two_orders_carry_the_keys_an_order_carries() -> None:
    """A key no other order has would fail the corpus's own key-set check."""
    carried = {"drug_name", "dosage", "dosage_unit", "route", "frequency", "duration",
               "adherence_status_verified"}
    assert set(AS_THE_BOLUS_READS) == set(AS_THE_INFUSION_READS) == carried


def test_the_highlight_is_repointed_at_the_bolus() -> None:
    profile = {"expected_event_timeline": [
        {"event_index": 1,
         "key_highlights": {"medication_highlights": [A_HIGHLIGHT_OF_THE_IMPOSSIBLE_ROW]}}]}
    assert the_highlight_repointed(profile, 1) == 1
    quoted = profile["expected_event_timeline"][0]["key_highlights"]["medication_highlights"]
    assert quoted == [AS_THE_HIGHLIGHT_READS]


def test_repointing_a_highlight_twice_repoints_it_once() -> None:
    profile = {"expected_event_timeline": [
        {"event_index": 1,
         "key_highlights": {"medication_highlights": [A_HIGHLIGHT_OF_THE_IMPOSSIBLE_ROW]}}]}
    assert the_highlight_repointed(profile, 1) == 1
    assert the_highlight_repointed(profile, 1) == 0


def test_a_highlight_of_another_visit_is_left_alone() -> None:
    profile = {"expected_event_timeline": [
        {"event_index": 2,
         "key_highlights": {"medication_highlights": [A_HIGHLIGHT_OF_THE_IMPOSSIBLE_ROW]}}]}
    assert the_highlight_repointed(profile, 1) == 0


def test_a_profile_planning_no_visit_reports_nothing() -> None:
    assert the_highlight_repointed({}, 1) == 0
    assert the_highlight_repointed({"expected_event_timeline": [{"event_index": 1}]}, 1) == 0


def test_a_record_with_no_visits_reports_nothing() -> None:
    """The empty record, which every roster-driven pass has to survive."""
    assert settled({"mrn_no": "PT000811"}, []) == {}
    assert settled({}, []) == {}


def test_every_repair_name_is_distinct_and_gates_the_write() -> None:
    """A name outside the tuple would make its repair and throw it away."""
    assert len(AS_A_REWRITE_IS_REPORTED) == len(set(AS_A_REWRITE_IS_REPORTED)) == 4


def test_the_roster_addresses_every_visit_once() -> None:
    assert len(AS_THE_ORDER_IS_SPLIT) == len(set(AS_THE_ORDER_IS_SPLIT)) == A_VISIT_ADDRESSED


def test_every_prose_row_belongs_to_a_visit_the_roster_splits() -> None:
    """A passage only reads wrong because the order it restates did."""
    split = set(AS_THE_ORDER_IS_SPLIT)
    for rows in (AS_THE_BOLUS_IS_READ, AS_THE_UTEROTONIC_FOLLOWS_THE_DELIVERY):
        assert {(mrn, at) for mrn, at, *_rest in rows} <= split


def test_no_prose_row_rewrites_a_passage_into_itself() -> None:
    for rows in (AS_THE_BOLUS_IS_READ, AS_THE_UTEROTONIC_FOLLOWS_THE_DELIVERY):
        for mrn, at, field, written, instead in rows:
            assert written != instead, (mrn, at, field)


def test_the_obstructed_labours_are_the_ones_whose_uterotonic_moved() -> None:
    moved = {mrn for mrn, _at, _field, _was, _instead
             in AS_THE_UTEROTONIC_FOLLOWS_THE_DELIVERY}
    assert moved == AN_OBSTRUCTED_LABOUR_MOVED


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_visit_runs_an_infusion_into_a_muscle(cohort: str) -> None:
    """A drug pushed into a muscle arrives at once; it cannot be titrated by the hour."""
    impossible = [(mrn, visit["metadata"]["event_index"], order["drug_name"])
                  for mrn, chart in THE_VISITS[cohort].items() for visit in chart
                  for order in visit.get("medications") or ()
                  if all(order.get(key) == value
                         for key, value in A_RATE_BY_A_ROUTE_WITH_NONE.items())]
    assert impossible == []


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_every_continuous_drug_infusion_runs_into_a_vein(cohort: str) -> None:
    """The house convention, which the eight impossible rows were the only exception to.

    Oxygen is the one thing the corpus runs continuously by another route: it is a gas charted at
    a flow in litres a minute, inhaled or by nasal cannula, so it is read out of the census.
    """
    elsewhere = {str(order.get("route") or "").lower()
                 for chart in THE_VISITS[cohort].values() for visit in chart
                 for order in visit.get("medications") or ()
                 if str(order.get("frequency") or "").lower() == "continuous infusion"
                 and "oxygen" not in str(order.get("drug_name") or "").lower()}
    assert elsewhere == {AN_INFUSION_RUNS_BY}


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_a_uterotonic_bolus_is_a_dose_and_an_infusion_is_a_rate(cohort: str) -> None:
    """Which side the rate belongs to, which the impossible row had the wrong way round.

    A bolus is the units given and cannot be a rate; a continuous infusion must answer "over what
    period?", which `let_the_infusion_be_charted_at_its_rate` holds the whole corpus to. The row
    this pass split carried a rate on an intramuscular bolus, so each half had one of the two.
    """
    for mrn, chart in THE_VISITS[cohort].items():
        for visit in chart:
            for order in _the_orders_of(visit, THE_UTEROTONIC):
                unit = str(order.get("dosage_unit") or "")
                where = (mrn, visit["metadata"]["event_index"], unit)
                if order.get("frequency") == "continuous infusion":
                    assert "/" in unit, where
                else:
                    assert "/" not in unit, where


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_uterotonic_infusion_is_left_without_a_rate(cohort: str) -> None:
    """The corpus's own predicate, which is what caught the first version of this split."""
    from sampling.let_the_infusion_be_charted_at_its_rate import it_is_charted_without_a_rate

    unrated = [(mrn, visit["metadata"]["event_index"])
               for mrn, chart in THE_VISITS[cohort].items() for visit in chart
               for order in _the_orders_of(visit, THE_UTEROTONIC)
               if it_is_charted_without_a_rate(order)]
    assert unrated == []


def test_the_infusion_is_brought_onto_its_rate_without_splitting_again() -> None:
    """A visit already split, whose infusion was written as a plain amount."""
    from sampling.let_a_uterotonic_be_given_by_a_route_it_can_take import (
        the_infusion_charted_at_its_rate,
    )

    visit = {"metadata": {"event_index": 1}, "note": {"note": {}},
             "medications": [dict(AS_THE_BOLUS_READS),
                             dict(AS_THE_INFUSION_READS, dosage=40.0, dosage_unit="IU")]}
    assert the_infusion_charted_at_its_rate(visit) == 1
    assert visit["medications"][1] == AS_THE_INFUSION_READS
    assert the_infusion_charted_at_its_rate(visit) == 0


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_passage_writes_the_uterotonic_as_an_hourly_rate(cohort: str) -> None:
    """The prose restated the order, so the order's unit had to come out of the prose too."""
    an_hourly_uterotonic = re.compile(
        r"oxytocin[^.;\n]{0,40}units?/hour|units?/hour[^.;\n]{0,40}oxytocin", re.I)
    written = [(mrn, visit["metadata"]["event_index"], field)
               for mrn, chart in THE_VISITS[cohort].items() for visit in chart
               for field, held in ((visit.get("note") or {}).get("note") or {}).items()
               if isinstance(held, str) and an_hourly_uterotonic.search(held)]
    assert written == []


def test_every_split_visit_now_holds_the_bolus_and_the_infusion() -> None:
    for mrn, at in AS_THE_ORDER_IS_SPLIT:
        orders = _the_orders_of(_the_visit(mrn, at), THE_UTEROTONIC)
        assert orders == [AS_THE_BOLUS_READS, AS_THE_INFUSION_READS], (mrn, at)


def test_every_split_visit_quotes_the_bolus_in_its_plan() -> None:
    for mrn, at in AS_THE_ORDER_IS_SPLIT:
        quoted = _the_planned_visit(mrn, at)["key_highlights"]["medication_highlights"]
        assert AS_THE_HIGHLIGHT_READS in quoted, (mrn, at)
        assert A_HIGHLIGHT_OF_THE_IMPOSSIBLE_ROW not in quoted, (mrn, at)


def test_no_obstructed_labour_gives_its_uterotonic_before_the_delivery() -> None:
    """A uterotonic driven against an obstruction is how a uterus ruptures.

    The test reads the order of the two clauses within the day-one note: the caesarean has to be
    named before the oxytocin that follows it.
    """
    for mrn in sorted(AN_OBSTRUCTED_LABOUR_MOVED):
        at = next(index for record, index in AS_THE_ORDER_IS_SPLIT if record == mrn)
        written = _the_visit(mrn, at)["note"]["note"]["daily_notes"]
        given = written.lower().index("oxytocin 10")
        delivered = written.lower().index("caesarean")
        assert delivered < given, mrn
        assert "withheld while the labour was obstructed" in written, mrn


def test_the_house_bolus_rows_elsewhere_are_untouched() -> None:
    """Nine visits already wrote the bolus correctly, and this pass is not about them."""
    elsewhere = [(mrn, visit["metadata"]["event_index"])
                 for cohort in COHORT_FILES
                 for mrn, chart in THE_VISITS[cohort].items() for visit in chart
                 for order in _the_orders_of(visit, THE_UTEROTONIC)
                 if order.get("frequency") == "once only"
                 and (mrn, visit["metadata"]["event_index"]) not in AS_THE_ORDER_IS_SPLIT]
    assert len(elsewhere) == 9


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_the_corpus_leaves_this_pass_nothing_to_report(cohort: str) -> None:
    """The whole report, not only the repairs: a settled corpus answers with an empty dict."""
    reported: Dict[str, int] = {}
    for record in THE_RECORDS[cohort]:
        for name, how_many in settled(record,
                                      THE_VISITS[cohort].get(record["mrn_no"]) or []).items():
            reported[name] = reported.get(name, 0) + how_many
    assert reported == {}, reported
