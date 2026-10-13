"""The treatment each record prescribes is one the patient could obtain."""

import json
import re
from pathlib import Path

import pytest

from schema.EMR import DosageUnit, Frequency, Route
from sampling.let_the_treatment_be_one_they_can_obtain import (
    AN_INSULIN_MISTYPED,
    A_DIRECT_ORAL_ANTICOAGULANT,
    CANNOT_OBTAIN_A_DOAC,
    CANNOT_OBTAIN_IMMUNOGLOBULIN,
    INSTEAD_OF_LINAGLIPTIN,
    INSTEAD_OF_REMDESIVIR,
    WARFARIN,
    rewritten,
    said_once,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = ("emr.json", "emr_eval.json")
AN_ENOXAPARIN = re.compile(r"enoxaparin", re.I)
IMMUNOGLOBULIN_OR_LINAGLIPTIN_OR_REMDESIVIR = re.compile(
    r"\bIVIG\b|intravenous immunoglobulin|immune globulin|linagliptin|remdesivir", re.I)


@pytest.fixture(scope="module")
def records():
    """Both cohorts' records, keyed by file name."""
    return {name: json.loads((DATA_DIR / name).read_text(encoding="utf-8")) for name in COHORTS}


def _orders(encounter):
    return encounter.get("medications") or []


def _passages(encounter):
    return (((encounter.get("note") or {}).get("note")) or {}).items()


def _visits(records):
    for emr in records.values():
        for mrn, encounters in emr.items():
            for encounter in encounters:
                yield mrn, encounter


def test_nobody_who_cannot_obtain_a_doac_is_ordered_one(records):
    ordered = {mrn for mrn, encounter in _visits(records)
               for order in _orders(encounter)
               if A_DIRECT_ORAL_ANTICOAGULANT.search(str(order.get("drug_name") or ""))}
    assert ordered.isdisjoint(CANNOT_OBTAIN_A_DOAC)


def test_no_note_names_a_doac_for_somebody_who_cannot_obtain_one(records):
    named = {mrn for mrn, encounter in _visits(records)
             for _field, written in _passages(encounter)
             if isinstance(written, str) and A_DIRECT_ORAL_ANTICOAGULANT.search(written)}
    assert named.isdisjoint(CANNOT_OBTAIN_A_DOAC)


def test_the_patients_whose_cover_pays_for_a_doac_keep_it(records):
    """Only the orders out of reach were substituted, not every order of the drug. PT000357 is
    absent because her own record used warfarin at more of her visits than apixaban, and the
    records that named two or three anticoagulants now name one."""
    ordered = {mrn for mrn, encounter in _visits(records)
               for order in _orders(encounter)
               if A_DIRECT_ORAL_ANTICOAGULANT.search(str(order.get("drug_name") or ""))}
    assert ordered == {"PT000124", "PT000220", "PT000274", "PT000278", "PT000288", "PT000453"}


def test_no_record_names_two_anticoagulants(records):
    """Six records carried two or three across one timeline with nothing explaining the change."""
    anticoagulant = re.compile(r"\b(apixaban|rivaroxaban|warfarin|dabigatran|edoxaban)\b", re.I)
    for name, emr in records.items():
        for mrn, encounters in emr.items():
            held = {anticoagulant.search(str(order.get("drug_name") or "")).group(1).lower()
                    for encounter in encounters for order in _orders(encounter)
                    if anticoagulant.search(str(order.get("drug_name") or ""))}
            assert len(held) <= 1, f"{name} {mrn} {sorted(held)}"


def test_no_part_of_a_record_names_a_drug_the_patient_was_taken_off(records):
    """The note is one of several places a record names a drug; the rest were left behind."""
    for name, emr in records.items():
        for mrn in CANNOT_OBTAIN_A_DOAC:
            if mrn not in emr:
                continue
            assert not A_DIRECT_ORAL_ANTICOAGULANT.search(
                json.dumps(emr[mrn], ensure_ascii=False)), f"{name} {mrn}"


def test_no_visit_carries_two_anticoagulants(records):
    for mrn, encounter in _visits(records):
        warfarin = [order for order in _orders(encounter)
                    if re.search(r"\bwarfarin\b", str(order.get("drug_name") or ""), re.I)]
        assert len(warfarin) <= 1, mrn


def test_every_substituted_order_uses_a_unit_route_and_frequency_the_schema_allows():
    """The schema rejected a new unit once; this is the test that would have caught it."""
    units = {unit.value for unit in DosageUnit}
    routes = {route.value for route in Route}
    frequencies = {frequency.value for frequency in Frequency}
    substitutions = (WARFARIN, *INSTEAD_OF_LINAGLIPTIN.values(),
                     *INSTEAD_OF_REMDESIVIR.values(), *AN_INSULIN_MISTYPED.values())
    for should in substitutions:
        assert should.unit in units, should
        assert should.route in routes, should
        assert should.frequency in frequencies, should


def test_warfarin_replaced_every_doac_order_it_was_meant_to(records):
    carried = {mrn for mrn, encounter in _visits(records)
               for order in _orders(encounter)
               if re.search(r"\bwarfarin\b", str(order.get("drug_name") or ""), re.I)}
    assert set(CANNOT_OBTAIN_A_DOAC) - carried == {"PT000058", "PT000119", "PT000197", "PT000434"}


def test_a_withdrawn_immunoglobulin_leaves_the_supportive_care_standing(records):
    """Withdrawing the course must not leave the visit treating nothing."""
    for (mrn, event), _sentences in CANNOT_OBTAIN_IMMUNOGLOBULIN.items():
        for other, encounter in _visits(records):
            if other != mrn or (encounter.get("metadata") or {}).get("event_index") != event:
                continue
            names = [str(order.get("drug_name") or "") for order in _orders(encounter)]
            assert any(AN_ENOXAPARIN.search(name) for name in names), mrn
            assert not any(IMMUNOGLOBULIN_OR_LINAGLIPTIN_OR_REMDESIVIR.search(name)
                           for name in names), mrn


def test_no_linagliptin_or_remdesivir_is_ordered_anywhere(records):
    for mrn, encounter in _visits(records):
        for order in _orders(encounter):
            assert not re.search(r"linagliptin|remdesivir", str(order.get("drug_name") or ""),
                                 re.I), mrn


def test_the_insulin_is_counted_in_units_and_is_not_swallowed(records):
    for (mrn, event), should in AN_INSULIN_MISTYPED.items():
        for other, encounter in _visits(records):
            if other != mrn or (encounter.get("metadata") or {}).get("event_index") != event:
                continue
            for order in _orders(encounter):
                if "isophane" in str(order.get("drug_name") or "").lower():
                    assert order["dosage_unit"] == should.unit
                    assert order["route"] == should.route


def test_no_note_claims_a_national_programme_supplies_immunoglobulin_free(records):
    """No scheme in these countries does, and one note said so."""
    for mrn, encounter in _visits(records):
        for _field, written in _passages(encounter):
            if isinstance(written, str):
                assert "supplies IVIG at no cost" not in written, mrn


def test_said_once_collapses_a_sentence_a_rewrite_repeated():
    assert said_once("A. B. B. B. C.", "B.") == "A. B. C."


def test_said_once_leaves_a_sentence_said_only_once():
    assert said_once("A. B. C.", "B.") == "A. B. C."


def test_said_once_leaves_a_passage_that_does_not_hold_the_sentence():
    assert said_once("A. C.", "B.") == "A. C."


def test_a_rewrite_that_appends_to_what_it_matches_settles_in_one_run():
    """The bug this guards: a replacement opening with its own pattern appended on every run."""
    sentences = (("the rate is controlled.", "the rate is controlled. The cirrhosis matters."),)
    holder = {"assessment": "On review the rate is controlled."}
    first = rewritten(holder, sentences)
    once = holder["assessment"]
    second = rewritten(holder, sentences)
    assert first == 1
    assert second == 0
    assert holder["assessment"] == once
    assert once.count("The cirrhosis matters.") == 1
