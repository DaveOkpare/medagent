"""One analgesic stands once in each list, under one name and under its own ceiling."""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sampling.let_one_analgesic_be_ordered_once import (
    AS_A_DUPLICATE_ORDER_IS_DROPPED,
    AS_A_REWRITE_IS_REPORTED,
    AS_THE_HIGHLIGHT_OF_A_DROPPED_ORDER_GOES,
    AS_THE_ONE_NAME_IS_WRITTEN,
    AS_THE_PROSE_NAMES_ONE_REGIMEN,
    A_DAILY_CEILING_MG,
    THE_AMERICAN_NAME,
    THE_NAME_THE_CORPUS_KEEPS,
    settled,
    the_duplicate_dropped,
    the_highlight_dropped,
    the_one_name_written,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# How often a repeating order is taken in a day, for the ceiling arithmetic.
A_DAY_HOLDS = {"every 4 hours": 6, "every 6 hours": 4, "four times daily": 4,
               "every 8 hours": 3, "three times daily": 3, "every 12 hours": 2,
               "twice daily": 2, "once daily": 1, "at night": 1, "every morning": 1}
# Twenty-seven visits ordered one oral analgesic twice.
A_VISIT_ADDRESSED = 27
# A pairing that is correct prescribing rather than a duplicate: a loading dose, a bolus with its
# infusion, or an as-needed rescue beside a regular order.
A_PAIRING_LEFT_ALONE = re.compile(r"once only|single|stat\b|loading|continuous infusion", re.I)
AS_NEEDED = re.compile(r"as needed|prn\b|when required", re.I)


def _read(filename: str) -> Any:
    """One corpus file."""
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


THE_RECORDS = {cohort: _read(patients) for cohort, (patients, _emr) in COHORT_FILES.items()}
THE_VISITS = {cohort: _read(emr) for cohort, (_patients, emr) in COHORT_FILES.items()}


def _as_a_visit(orders: List[Dict[str, Any]], plan: str = "", index: int = 1) -> Dict[str, Any]:
    """One visit holding some orders and a plan."""
    return {"metadata": {"event_index": index},
            "note": {"note": {"plan": plan}},
            "medications": list(orders)}


def _an_order(name: str, dose: float, frequency: str, route: str = "oral") -> Dict[str, Any]:
    """One order, in the shape the corpus writes."""
    return {"drug_name": name, "dosage": dose, "dosage_unit": "mg",
            "frequency": frequency, "duration": "as needed", "route": route}


def _the_visit(mrn: str, index: int) -> Dict[str, Any]:
    """One visit of the corpus, by record and event index."""
    cohort = "eval" if mrn.startswith("EV") else "main"
    return next(one for one in THE_VISITS[cohort][mrn]
                if one["metadata"]["event_index"] == index)


def _the_oral_orders_of(encounter: Dict[str, Any], drug: str) -> List[Dict[str, Any]]:
    """Every oral order of one drug in a visit, however it is spelt."""
    return [order for order in encounter.get("medications") or ()
            if drug in str(order.get("drug_name") or "").lower()
            and str(order.get("route") or "").lower() == "oral"]


def test_the_duplicate_named_by_a_row_is_the_one_dropped() -> None:
    """Dose and frequency together pick one of two orders of the same drug."""
    encounter = _as_a_visit([_an_order("paracetamol", 500.0, "every 6 hours"),
                             _an_order("paracetamol", 1000.0, "three times daily")])
    assert the_duplicate_dropped(encounter, "paracetamol", 1000.0, "three times daily") == 1
    assert [order["dosage"] for order in encounter["medications"]] == [500.0]


def test_dropping_a_duplicate_twice_drops_one() -> None:
    """The applier is idempotent, which is what lets the pass be re-run."""
    encounter = _as_a_visit([_an_order("paracetamol", 500.0, "every 6 hours"),
                             _an_order("paracetamol", 1000.0, "three times daily")])
    assert the_duplicate_dropped(encounter, "paracetamol", 1000.0, "three times daily") == 1
    assert the_duplicate_dropped(encounter, "paracetamol", 1000.0, "three times daily") == 0
    assert len(encounter["medications"]) == 1


def test_an_order_by_another_route_is_not_the_duplicate() -> None:
    """An intravenous dose beside an oral one is a step-down, not a double."""
    encounter = _as_a_visit([_an_order("paracetamol", 1000.0, "three times daily", "intravenous"),
                             _an_order("paracetamol", 500.0, "every 6 hours")])
    assert the_duplicate_dropped(encounter, "paracetamol", 1000.0, "three times daily") == 0
    assert len(encounter["medications"]) == 2


def test_an_order_at_another_dose_is_not_the_duplicate() -> None:
    """A row is answered by one order, not by whichever shares the drug's name."""
    encounter = _as_a_visit([_an_order("paracetamol", 500.0, "three times daily")])
    assert the_duplicate_dropped(encounter, "paracetamol", 1000.0, "three times daily") == 0
    assert len(encounter["medications"]) == 1


def test_the_american_name_is_brought_onto_the_one_the_corpus_keeps() -> None:
    """One list, one name for one drug."""
    encounter = _as_a_visit([_an_order(THE_AMERICAN_NAME, 500.0, "as needed")])
    assert the_one_name_written(encounter, None) == 1
    assert encounter["medications"][0]["drug_name"] == THE_NAME_THE_CORPUS_KEEPS
    assert encounter["medications"][0]["frequency"] == "as needed"


def test_a_renamed_order_takes_the_frequency_its_own_plan_gives() -> None:
    """PT000399 e7's plan reads "1 g PO q6h PRN", which the order did not say."""
    encounter = _as_a_visit([_an_order("Acetaminophen", 1000.0, "as needed")])
    assert the_one_name_written(encounter, "every 6 hours") == 1
    assert encounter["medications"][0]["drug_name"] == "paracetamol"
    assert encounter["medications"][0]["frequency"] == "every 6 hours"


def test_renaming_twice_renames_once() -> None:
    """The applier is idempotent on the name as well as on the list."""
    encounter = _as_a_visit([_an_order(THE_AMERICAN_NAME, 500.0, "as needed")])
    assert the_one_name_written(encounter, None) == 1
    assert the_one_name_written(encounter, None) == 0


def test_a_visit_off_the_roster_keeps_both_its_orders() -> None:
    """The pass reads its roster, so a visit not on it is not rewritten."""
    encounter = _as_a_visit([_an_order("paracetamol", 500.0, "every 6 hours"),
                             _an_order("paracetamol", 1000.0, "three times daily")])
    assert settled({"mrn_no": "PT999999"}, [encounter]) == {}
    assert len(encounter["medications"]) == 2


def test_a_record_with_no_visits_reports_nothing() -> None:
    """The empty record, which every roster-driven pass has to survive."""
    assert settled({"mrn_no": "PT000183"}, []) == {}
    assert settled({}, []) == {}


def test_every_repair_name_is_distinct_and_gates_the_write() -> None:
    """A name outside the tuple would make its repair and throw it away."""
    assert len(AS_A_REWRITE_IS_REPORTED) == len(set(AS_A_REWRITE_IS_REPORTED)) == 4


def test_the_roster_addresses_every_doubled_visit_once() -> None:
    """A visit listed twice for the same order would drop two."""
    addressed = list(AS_A_DUPLICATE_ORDER_IS_DROPPED)
    assert len(addressed) == len(set(addressed))
    assert len({(mrn, index) for mrn, index, *_rest in addressed}) == A_VISIT_ADDRESSED


def test_every_rename_row_belongs_to_a_visit_that_also_drops_a_duplicate() -> None:
    """A list is renamed because it held both names at once, not for its spelling."""
    dropping = {(mrn, index) for mrn, index, *_rest in AS_A_DUPLICATE_ORDER_IS_DROPPED}
    for mrn, index, _frequency in AS_THE_ONE_NAME_IS_WRITTEN:
        assert (mrn, index) in dropping, f"{mrn} e{index}"


def test_no_prose_row_rewrites_a_passage_into_itself() -> None:
    """A row whose two sides agree would count a repair it never made."""
    for mrn, index, _field, written, instead in AS_THE_PROSE_NAMES_ONE_REGIMEN:
        assert written != instead, f"{mrn} e{index}"


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
@pytest.mark.parametrize("drug", sorted(A_DAILY_CEILING_MG))
def test_no_visit_puts_one_analgesic_on_two_standing_schedules(cohort: str,
                                                                drug: str) -> None:
    """Corpus-wide: one oral analgesic keeps one standing schedule, however the two are spelt.

    Two schedules the patient is meant to take every day cannot both be followed, which is the
    fault. Three pairings are not that and are read as one order: a loading dose with its
    maintenance dose, a bolus with its infusion, and a regular order with an as-needed rescue
    beside it, which is ordinary prescribing as long as the pair stays under the day's ceiling --
    and the ceiling is what the test below holds it to.
    """
    for mrn, encounters in THE_VISITS[cohort].items():
        for encounter in encounters:
            standing = [order for order in _the_oral_orders_of(encounter, drug)
                        if not A_PAIRING_LEFT_ALONE.search(
                            f"{order.get('frequency')} {order.get('duration')}")
                        and not AS_NEEDED.search(str(order.get("frequency") or ""))]
            assert len(standing) <= 1, (
                f"{mrn} E{encounter['metadata'].get('event_index')}: "
                f"{[(one.get('drug_name'), one.get('dosage'), one.get('frequency')) for one in standing]}")


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_visit_orders_one_drug_under_both_of_its_names(cohort: str) -> None:
    """A duplicate check on the name alone misses the synonym, so this reads both."""
    for mrn, encounters in THE_VISITS[cohort].items():
        for encounter in encounters:
            names = {str(order.get("drug_name") or "").lower()
                     for order in encounter.get("medications") or ()}
            held = " ".join(names)
            assert not (THE_AMERICAN_NAME in held
                        and re.search(rf"(?<!\({THE_NAME_THE_CORPUS_KEEPS})"
                                      rf"\b{THE_NAME_THE_CORPUS_KEEPS}\b",
                                      held.replace(f"({THE_NAME_THE_CORPUS_KEEPS})", ""))), (
                f"{mrn} E{encounter['metadata'].get('event_index')}: {sorted(names)}")


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
@pytest.mark.parametrize("drug", sorted(A_DAILY_CEILING_MG))
def test_no_visit_prescribes_more_of_an_analgesic_than_a_day_allows(cohort: str,
                                                                    drug: str) -> None:
    """Four grams of paracetamol is the hepatotoxic threshold and 2.4 g the ibuprofen ceiling."""
    for mrn, encounters in THE_VISITS[cohort].items():
        for encounter in encounters:
            a_day = 0.0
            for order in _the_oral_orders_of(encounter, drug):
                frequency = str(order.get("frequency") or "")
                if A_PAIRING_LEFT_ALONE.search(f"{frequency} {order.get('duration')}"):
                    continue
                times = A_DAY_HOLDS.get(frequency.lower())
                dose = order.get("dosage")
                if times is None or not isinstance(dose, (int, float)):
                    continue
                if str(order.get("dosage_unit") or "").lower() != "mg":
                    continue
                a_day += float(dose) * times
            assert a_day <= A_DAILY_CEILING_MG[drug], (
                f"{mrn} E{encounter['metadata'].get('event_index')}: {a_day:.0f} mg of {drug}")


def test_every_rostered_visit_now_holds_one_order_of_its_analgesic() -> None:
    """Read the roster back against the corpus, visit by visit."""
    for mrn, index, drug, _dose, _frequency in AS_A_DUPLICATE_ORDER_IS_DROPPED:
        standing = [order for order in _the_oral_orders_of(_the_visit(mrn, index), drug)
                    if not A_PAIRING_LEFT_ALONE.search(
                        f"{order.get('frequency')} {order.get('duration')}")]
        assert len(standing) == 1, f"{mrn} e{index}: {len(standing)} orders of {drug}"


@pytest.mark.parametrize("mrn,index", [("PT000020", 7), ("PT000022", 24)])
def test_a_regular_order_with_an_as_needed_one_beside_it_is_left_alone(mrn: str,
                                                                       index: int) -> None:
    """The two pairings this pass does not touch, and why: both stay under four grams.

    PT000020 e7 writes 650 mg as needed with 500 mg once daily, and PT000022 e24 writes 1,000 mg
    three times daily with 500 mg as needed. Neither can reach the ceiling, and a rescue dose
    beside a regular one is how analgesia is actually prescribed.
    """
    encounter = _the_visit(mrn, index)
    orders = _the_oral_orders_of(encounter, "paracetamol")
    assert len(orders) == 2
    assert any(AS_NEEDED.search(str(order.get("frequency") or "")) for order in orders)


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_the_corpus_leaves_this_pass_nothing_to_report(cohort: str) -> None:
    """The whole report, not only the repairs: a settled corpus answers with an empty dict."""
    reported: Dict[str, int] = {}
    for record in THE_RECORDS[cohort]:
        for name, how_many in settled(record,
                                      THE_VISITS[cohort].get(record["mrn_no"]) or []).items():
            reported[name] = reported.get(name, 0) + how_many
    assert reported == {}, reported


def _as_a_profile(at: int, highlights: List[str]) -> Dict[str, Any]:
    """One profile planning a single visit with some medication highlights."""
    return {"mrn_no": "PT000183",
            "expected_event_timeline": [
                {"event_index": at, "key_highlights": {"medication_highlights": list(highlights)}}]}


def test_the_highlight_of_a_dropped_order_goes() -> None:
    profile = _as_a_profile(18, ["paracetamol 1000\u202fmg three times daily",
                                 "paracetamol 1000 mg four times daily"])
    assert the_highlight_dropped(profile, 18, "paracetamol 1000\u202fmg three times daily") == 1
    left = profile["expected_event_timeline"][0]["key_highlights"]["medication_highlights"]
    assert left == ["paracetamol 1000 mg four times daily"]


def test_dropping_a_highlight_twice_drops_it_once() -> None:
    profile = _as_a_profile(18, ["paracetamol 1000\u202fmg three times daily"])
    assert the_highlight_dropped(profile, 18, "paracetamol 1000\u202fmg three times daily") == 1
    assert the_highlight_dropped(profile, 18, "paracetamol 1000\u202fmg three times daily") == 0


def test_a_highlight_of_another_visit_is_left_alone() -> None:
    """The row names its visit, so a line of the same words elsewhere in the plan stays."""
    profile = _as_a_profile(17, ["paracetamol 1000\u202fmg three times daily"])
    assert the_highlight_dropped(profile, 18, "paracetamol 1000\u202fmg three times daily") == 0


def test_a_profile_that_plans_no_visit_reports_nothing() -> None:
    assert the_highlight_dropped({}, 18, "paracetamol 1000\u202fmg three times daily") == 0
    assert the_highlight_dropped({"expected_event_timeline": [{"event_index": 18}]}, 18, "x") == 0


def test_every_highlight_row_belongs_to_a_visit_that_drops_a_duplicate() -> None:
    """A highlight only goes because the order it quoted did."""
    dropped = {(mrn, index) for mrn, index, *_rest in AS_A_DUPLICATE_ORDER_IS_DROPPED}
    assert {(mrn, at) for mrn, at, _line in AS_THE_HIGHLIGHT_OF_A_DROPPED_ORDER_GOES} <= dropped


def test_every_visit_that_lost_a_highlight_still_quotes_the_order_that_stands() -> None:
    """Nothing is left unquoted: each of those visits kept a highlight for its one regimen."""
    for mrn, at, _line in AS_THE_HIGHLIGHT_OF_A_DROPPED_ORDER_GOES:
        cohort = "eval" if mrn.startswith("EV") else "main"
        profile = next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == mrn)
        planned = next(one for one in profile["expected_event_timeline"]
                       if one["event_index"] == at)
        quoted = planned["key_highlights"]["medication_highlights"]
        standing = _the_oral_orders_of(_the_visit(mrn, at), "paracetamol")
        assert len(standing) == 1
        assert any(f"{standing[0]['dosage']:g} mg" in re.sub(r"[\u202f\u00a0]", " ", line)
                   and str(standing[0]["frequency"]) in line for line in quoted)
