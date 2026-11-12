"""The adult orders that carried a child's dose now carry an adult's."""

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import pytest

from sampling.let_an_adults_order_be_written_at_an_adults_dose import (
    ADULT_ORDERS_BELOW_THEIR_DRUGS_LOWEST_ADULT_STRENGTH,
    AS_THE_ORDER_READS,
    AS_THE_PASSAGE_READS,
    COHORT_FILES,
    ADULT_ORDERS_AT_A_FIGURE_THEIR_DRUG_IS_NOT_DISPENSED_IN,
    AS_THE_HIGHLIGHT_READS,
    PILOT_EXTRACT,
    THE_SAME_HIGHLIGHTS_IN_THE_PILOT_EXTRACT,
    A_BODY_DOSED_BY_WEIGHT_IS_UNDER,
    HIGHLIGHTS_THIS_PASS_MOVES,
    OF_THOSE_PARACETAMOL,
    OF_THOSE_PARACETAMOL_TOO,
    ORDERS_THIS_PASS_MOVES,
    PASSAGES_THIS_PASS_MOVES,
    RECORDS_THEY_SIT_IN,
    THE_DOSE_PASSES_STOP_AT,
    correct,
    the_order_as_a_highlight,
    the_pilot_corrected,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
AN_ADULT = 18.0
# The lowest strength each of these drugs is dispensed in for an adult, in milligrams.
THE_LOWEST_ADULT_STRENGTH = {"paracetamol": 500.0, "metronidazole": 400.0, "ibuprofen": 200.0,
                             "flucloxacillin": 500.0, "ferrous sulfate": 100.0,
                             "co-trimoxazole": 480.0}
# The doses each drug is dispensed in, in milligrams, for the drugs this pass names.
THE_DISPENSABLE_DOSES = {"paracetamol": {500.0, 650.0, 1000.0},
                         "metronidazole": {200.0, 400.0, 500.0, 750.0, 800.0, 1000.0, 1500.0},
                         "ibuprofen": {200.0, 400.0, 600.0, 800.0},
                         "flucloxacillin": {250.0, 500.0, 1000.0},
                         "ferrous sulfate": {100.0, 200.0, 325.0},
                         "co-trimoxazole": {480.0, 960.0, 1920.0},
                         "amoxicillin": {250.0, 500.0, 750.0, 1000.0},
                         "amoxicillin/clavulanate": {375.0, 625.0, 875.0, 1000.0, 1200.0},
                         "ceftriaxone": {250.0, 500.0, 1000.0, 2000.0},
                         "hydrocortisone": {50.0, 100.0, 200.0, 500.0},
                         "magnesium sulfate": {1000.0, 2000.0, 4000.0, 5000.0}}
A_FIGURE_IN_A_HIGHLIGHT = re.compile(r"([\d.]+)\s*(mg|g|mcg|µg|mL)\b")
IN_MILLIGRAMS = {"mg": 1.0, "g": 1000.0, "mcg": 0.001, "µg": 0.001}
A_YEAR_IN = {"year": 1.0, "month": 1 / 12, "week": 1 / 52, "day": 1 / 365.25}
AN_OFFSET = re.compile(r"-?(\d+(?:\.\d+)?)\s*(year|month|week|day)s?")
A_PER_KILOGRAM_RATE = re.compile(r"mg[\s  ]*(?:·|/)?[\s  ]*kg")


def years_before(offset: Any) -> float:
    """How long before the present a visit's date offset puts it."""
    return sum(float(size) * A_YEAR_IN[unit] for size, unit in AN_OFFSET.findall(str(offset or "")))


@pytest.fixture(scope="module")
def cohorts() -> Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Each cohort's chart keyed by record number, and its roster keyed the same way."""
    loaded = {}
    for cohort, (patient_file, emr_file) in COHORT_FILES.items():
        emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
        roster = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
        loaded[cohort] = (emr, {patient["mrn_no"]: patient for patient in roster})
    return loaded


def every_order(cohorts: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]]) -> Iterator[Tuple[str, int, float, Dict[str, Any]]]:
    """Every order in both cohorts, with the record it belongs to and the age it was written at."""
    for emr, roster in cohorts.values():
        for mrn, encounters in emr.items():
            header = float((roster.get(mrn) or {}).get("age") or 0)
            for visit in encounters:
                at = header - years_before((visit.get("metadata") or {}).get("date_offset"))
                for order in visit.get("medications") or []:
                    yield mrn, visit["metadata"]["event_index"], at, order


def in_milligrams(order: Dict[str, Any]) -> Optional[float]:
    """An order's dose in milligrams, or `None` where it is not written in a mass unit."""
    dose = order.get("dosage")
    unit = str(order.get("dosage_unit") or "")
    if unit not in IN_MILLIGRAMS or not isinstance(dose, (int, float)):
        return None
    return float(dose) * IN_MILLIGRAMS[unit]


def the_visit(encounters: Any, event_index: int) -> Optional[Dict[str, Any]]:
    """One record's visit by its event index."""
    return next((one for one in encounters if one["metadata"]["event_index"] == event_index), None)


def the_note(visit: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """One visit's note fields."""
    return ((visit or {}).get("note") or {}).get("note") or {}


def test_the_pass_settles() -> None:
    """Running it again corrects nothing, in either cohort."""
    for cohort in COHORT_FILES:
        assert sum(correct(cohort, dry_run=True).values()) == 0


def test_the_census_matches_the_roster() -> None:
    """The counts the docstring states are the counts the rosters hold."""
    orders = sum(len(rows) for rows in AS_THE_ORDER_READS.values())
    passages = sum(len(rows) for rows in AS_THE_PASSAGE_READS.values())
    highlights = sum(len(rows) for rows in AS_THE_HIGHLIGHT_READS.values())
    assert (orders, passages, highlights) == (ORDERS_THIS_PASS_MOVES, PASSAGES_THIS_PASS_MOVES,
                                              HIGHLIGHTS_THIS_PASS_MOVES)
    assert len(AS_THE_ORDER_READS) == RECORDS_THEY_SIT_IN


def test_no_adult_order_sits_below_its_drugs_lowest_adult_strength(cohorts) -> None:
    """The class the pass was built for is empty."""
    left = [(mrn, event_index, order.get("drug_name"), dose)
            for mrn, event_index, at, order in every_order(cohorts)
            if at >= AN_ADULT
            and (dose := in_milligrams(order)) is not None
            and dose < THE_LOWEST_ADULT_STRENGTH.get(
                str(order.get("drug_name") or "").lower(), 0.0)]
    assert left == []


def test_paracetamol_was_the_bulk_of_both_halves_of_the_class() -> None:
    """Twenty-three of the forty below the tablet and twenty-five of the thirty-five unfillable."""
    paracetamol = [drug for rows in AS_THE_ORDER_READS.values() for _, drug, _ in rows
                   if drug.lower() == "paracetamol"]
    assert len(paracetamol) == OF_THOSE_PARACETAMOL + OF_THOSE_PARACETAMOL_TOO
    assert ADULT_ORDERS_BELOW_THEIR_DRUGS_LOWEST_ADULT_STRENGTH > OF_THOSE_PARACETAMOL
    assert ADULT_ORDERS_AT_A_FIGURE_THEIR_DRUG_IS_NOT_DISPENSED_IN > OF_THOSE_PARACETAMOL_TOO


def test_no_adult_is_ordered_paracetamol_below_a_single_tablet(cohorts) -> None:
    """Paracetamol was the bulk of the class; no adult is under 500 mg anywhere."""
    for mrn, event_index, at, order in every_order(cohorts):
        if at < AN_ADULT or str(order.get("drug_name") or "").lower() != "paracetamol":
            continue
        dose = in_milligrams(order)
        assert dose is None or dose >= 500.0, f"{mrn} visit {event_index} orders {dose} mg"


def test_every_moved_dose_is_one_the_corpus_gives_adults(cohorts) -> None:
    """Each target is a dose this corpus already orders for an adult, not an invented figure."""
    given: Dict[str, set] = {}
    for _, _, at, order in every_order(cohorts):
        if at < AN_ADULT:
            continue
        dose = in_milligrams(order)
        if dose is not None:
            given.setdefault(str(order.get("drug_name") or "").lower(), set()).add(dose)
    for emr, _ in cohorts.values():
        for mrn, rows in AS_THE_ORDER_READS.items():
            if mrn not in emr:
                continue
            for event_index, drug, _ in rows:
                order = next((one for one in the_visit(emr[mrn], event_index)["medications"]
                              if str(one.get("drug_name") or "") == drug), None)
                dose = in_milligrams(order or {})
                if dose is None:
                    continue
                assert dose in given.get(drug.lower(), set()), f"{mrn} {event_index} {drug} {dose}"


def test_the_pass_moved_no_childs_order(cohorts) -> None:
    """Every visit it touched belongs to an adult, so it took no dose the dose passes own."""
    ages = {(mrn, event_index): at for mrn, event_index, at, _ in every_order(cohorts)}
    for mrn, rows in AS_THE_ORDER_READS.items():
        for event_index, _, _ in rows:
            at = ages.get((mrn, event_index))
            assert at is None or at >= THE_DOSE_PASSES_STOP_AT, f"{mrn} visit {event_index} at {at}"


def test_a_childs_per_kilogram_dose_is_untouched(cohorts) -> None:
    """The odd co-amoxiclav figures belong to children who are dosed correctly."""
    found = {(mrn, event_index): in_milligrams(order)
             for mrn, event_index, at, order in every_order(cohorts)
             if at < AN_ADULT and "clavulan" in str(order.get("drug_name") or "").lower()}
    assert found[("PT000196", 15)] == 218.75
    assert found[("PT000026", 3)] == 550.0
    assert found[("PT000105", 11)] == 750.0


def test_every_moved_passage_reads_the_new_figure(cohorts) -> None:
    """No passage still holds what it said, and each holds what it says instead."""
    for cohort, (emr, _) in cohorts.items():
        for mrn, rows in AS_THE_PASSAGE_READS.items():
            if mrn not in emr:
                continue
            for event_index, field, was, instead in rows:
                written = str(the_note(the_visit(emr[mrn], event_index)).get(field) or "")
                assert was not in written, f"{mrn} visit {event_index} {field} still says it"
                assert instead in written, f"{mrn} visit {event_index} {field} lacks the new text"


def test_no_adults_note_states_a_paediatric_rate_beside_its_dose(cohorts) -> None:
    """The three parentheticals that printed a child's rate against an adult's weight are gone."""
    emr, _ = cohorts["main"]
    stated = str(the_note(the_visit(emr["PT000987"], 1)).get("daily_notes") or "")
    assert not A_PER_KILOGRAM_RATE.search(stated)
    plan = str(the_note(the_visit(emr["PT001445"], 1)).get("plan") or "")
    assert not A_PER_KILOGRAM_RATE.search(plan)


def test_the_timeline_renders_the_order_each_moved_visit_holds(cohorts) -> None:
    """Every highlight naming a moved drug states the dose that visit now orders."""
    for emr, roster in cohorts.values():
        for mrn, rows in AS_THE_ORDER_READS.items():
            patient = roster.get(mrn)
            if patient is None or mrn not in emr:
                continue
            for event_index, drug, _ in rows:
                visit = the_visit(emr[mrn], event_index)
                orders = [one for one in (visit or {}).get("medications") or []
                          if str(one.get("drug_name") or "") == drug]
                for entry in patient.get("expected_event_timeline") or []:
                    if entry.get("event_index") != event_index:
                        continue
                    stated = (entry.get("key_highlights") or {}).get("medication_highlights") or []
                    charted = {in_milligrams(order) for order in orders}
                    for said in [one for one in stated if str(one).startswith(drug + " ")]:
                        figure = A_FIGURE_IN_A_HIGHLIGHT.search(str(said)[len(drug):])
                        if figure is None or figure.group(2) == "mL":
                            continue
                        quoted = float(figure.group(1)) * IN_MILLIGRAMS[figure.group(2)]
                        assert quoted in charted, f"{mrn} visit {event_index}: {said!r} vs {charted}"


def test_the_record_that_states_its_own_dose_elsewhere_now_agrees(cohorts) -> None:
    """PT000118's metoprolol at visit 7 reads what the same record reads at visit 17."""
    emr, _ = cohorts["main"]
    doses = {}
    for visit in emr["PT000118"]:
        for order in visit.get("medications") or []:
            if str(order.get("drug_name") or "") == "metoprolol tartrate":
                doses[visit["metadata"]["event_index"]] = (order.get("dosage"),
                                                           order.get("frequency"))
    assert doses[7] == doses[17]


def test_the_eval_record_matches_the_plan_written_beside_it(cohorts) -> None:
    """EV000488's four orders now state the figures its own plan states."""
    emr, _ = cohorts["eval"]
    visit = the_visit(emr["EV000488"], 1)
    doses = {str(order.get("drug_name") or ""): in_milligrams(order)
             for order in visit.get("medications") or []}
    assert doses["ceftriaxone"] == 2000.0
    assert doses["dexamethasone"] == 10.0
    assert doses["paracetamol"] == 1000.0
    bolus = next(order for order in visit["medications"]
                 if "fluid bolus" in str(order.get("drug_name") or ""))
    assert bolus["dosage"] == 1290


def test_the_whole_asthma_bundle_is_an_adults(cohorts) -> None:
    """PT001447's four nebuliser and steroid orders were a child's bundle entire."""
    emr, _ = cohorts["main"]
    visit = the_visit(emr["PT001447"], 1)
    doses = {str(order.get("drug_name") or ""): in_milligrams(order)
             for order in visit.get("medications") or []}
    assert doses["salbutamol nebulised"] == 5.0
    assert doses["ipratropium nebulised"] == 0.5
    assert doses["hydrocortisone"] == 100.0
    assert doses["magnesium sulfate"] == 2000.0


def test_the_rate_written_into_a_dose_field_is_a_dose(cohorts) -> None:
    """EV000009's ivermectin held its own per-kilogram rate; it now holds a dose in tablets."""
    emr, _ = cohorts["eval"]
    visit = the_visit(emr["EV000009"], 10)
    order = next(one for one in visit["medications"]
                 if "vermectin" in str(one.get("drug_name") or ""))
    assert in_milligrams(order) == 9.0
    assert in_milligrams(order) % 3 == 0


def test_no_adult_order_states_a_figure_its_drug_is_not_dispensed_in(cohorts) -> None:
    """The second half of the class -- an unfillable figure -- is empty for the drugs named."""
    left = [(mrn, event_index, order.get("drug_name"), dose)
            for mrn, event_index, at, order in every_order(cohorts)
            if at >= AN_ADULT
            and str(order.get("drug_name") or "").lower() in THE_DISPENSABLE_DOSES
            and (dose := in_milligrams(order)) is not None
            and dose not in THE_DISPENSABLE_DOSES[str(order.get("drug_name") or "").lower()]]
    assert left == []


def test_the_census_of_the_unfillable_figures_is_what_the_pass_counted() -> None:
    """Thirty-five orders stated a figure their drug is not dispensed in."""
    named = {(mrn, event_index, drug) for mrn, rows in AS_THE_ORDER_READS.items()
             for event_index, drug, _ in rows if drug.lower() in THE_DISPENSABLE_DOSES}
    assert len(named) >= ADULT_ORDERS_AT_A_FIGURE_THEIR_DRUG_IS_NOT_DISPENSED_IN


def test_a_light_body_is_dosed_to_its_weight_not_rounded_up(cohorts) -> None:
    """Paracetamol in an adult under fifty kilograms goes to the tablet, not to a gram."""
    emr, roster = cohorts["eval"]
    for mrn, event_index in (("EV000194", 5), ("EV000199", 4), ("EV000060", 11)):
        visit = the_visit(emr[mrn], event_index)
        weight = (visit.get("vitals") or {}).get("weight_kg")
        assert weight is not None and weight < A_BODY_DOSED_BY_WEIGHT_IS_UNDER
        order = next(one for one in visit["medications"]
                     if str(one.get("drug_name") or "").lower() == "paracetamol")
        assert in_milligrams(order) == 500.0


def test_a_weight_based_intravenous_regimen_is_left_alone(cohorts) -> None:
    """Aciclovir 700 mg eight-hourly is ten milligrams a kilogram intravenously, not a stray tablet."""
    kept = [order for _, _, at, order in every_order(cohorts)
            if at >= AN_ADULT and str(order.get("drug_name") or "").lower() == "aciclovir"
            and in_milligrams(order) == 700.0]
    assert len(kept) == 30
    assert {str(order.get("route")) for order in kept} == {"intravenous"}
    assert {str(order.get("frequency")) for order in kept} == {"every 8 hours"}


def test_the_strengths_that_are_real_tablets_are_left_alone(cohorts) -> None:
    """Paracetamol 650 mg and co-amoxiclav 875 mg are dispensed, so they did not move.

    Two of the nine paracetamols left here have since come down, for a reason this pass does not
    read: PT000020 and PT000818 both carry cirrhosis, and 650 mg six-hourly is 2.6 g a day where
    a failing liver takes two. A dispensable strength is still the wrong dose for that liver, and
    500 mg is dispensable too.
    """
    doses: Dict[str, int] = {}
    for _, _, at, order in every_order(cohorts):
        if at < AN_ADULT:
            continue
        name = str(order.get("drug_name") or "").lower()
        if (name, in_milligrams(order)) in {("paracetamol", 650.0),
                                            ("amoxicillin/clavulanate", 875.0)}:
            doses[name] = doses.get(name, 0) + 1
    assert doses == {"paracetamol": 7, "amoxicillin/clavulanate": 2}


def test_the_highlight_that_named_no_order_now_names_one(cohorts) -> None:
    """PT000887's timeline quoted 0.75 g where no order of that visit ever held it."""
    emr, roster = cohorts["main"]
    assert "PT000887" in AS_THE_HIGHLIGHT_READS
    visit = the_visit(emr["PT000887"], 1)
    charted = {the_order_as_a_highlight(order) for order in visit["medications"]}
    entry = next(one for one in roster["PT000887"]["expected_event_timeline"]
                 if one.get("event_index") == 1)
    stated = (entry.get("key_highlights") or {}).get("medication_highlights") or []
    for said in [one for one in stated if str(one).startswith("amoxicillin/clavulanate")]:
        assert said in charted


def test_every_moved_highlight_renders_an_order_of_its_visit(cohorts) -> None:
    """No rostered highlight still states its old figure, and each now names a charted order."""
    for emr, roster in cohorts.values():
        for mrn, rows in AS_THE_HIGHLIGHT_READS.items():
            patient = roster.get(mrn)
            if patient is None or mrn not in emr:
                continue
            for event_index, was, instead in rows:
                visit = the_visit(emr[mrn], event_index)
                charted = {the_order_as_a_highlight(order) for order in visit["medications"]}
                entry = next(one for one in patient["expected_event_timeline"]
                             if one.get("event_index") == event_index)
                stated = (entry.get("key_highlights") or {}).get("medication_highlights") or []
                assert was not in stated, f"{mrn} visit {event_index} still states it"
                assert instead in stated and instead in charted, f"{mrn} visit {event_index}"


def test_the_pilot_extract_holds_the_same_highlights() -> None:
    """The extract keeps its own copy of each timeline, so the moved highlights moved there too."""
    held = json.loads((DATA_DIR / PILOT_EXTRACT).read_text(encoding="utf-8"))
    stale, current = 0, 0
    for session in held:
        patient = session.get("patient") or {}
        for event_index, was, instead in AS_THE_HIGHLIGHT_READS.get(patient.get("mrn_no"), ()):
            for entry in patient.get("expected_event_timeline") or []:
                if entry.get("event_index") != event_index:
                    continue
                stated = (entry.get("key_highlights") or {}).get("medication_highlights") or []
                stale += was in stated
                current += instead in stated
    assert stale == 0
    assert current == THE_SAME_HIGHLIGHTS_IN_THE_PILOT_EXTRACT


def test_the_pilot_extract_settles() -> None:
    """Running the pass again moves nothing in the extract."""
    assert the_pilot_corrected(dry_run=True) == 0
