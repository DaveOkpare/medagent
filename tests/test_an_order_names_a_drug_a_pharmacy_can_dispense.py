"""Every order names a drug rather than its class, by a route that drug comes in."""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sampling.let_an_order_name_a_drug_a_pharmacy_can_dispense import (
    AS_A_REWRITE_IS_REPORTED,
    AS_THE_DRUG_IS_ORDERED,
    AS_THE_HIGHLIGHT_NAMES_THE_DRUG,
    AS_THE_PROSE_NAMES_THE_DRUG,
    AS_THE_ROUTE_READS,
    A_ROUTE_IT_HAS_NO_FORM_FOR,
    THE_CLASS_ORDERED,
    THE_DRUG_WITH_NO_INFUSION,
    as_the_prose_names_the_drug,
    settled,
    the_highlights_named,
    the_order_named,
    the_route_corrected,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# A name that is a class of drugs and so can carry no dose. Each is one the corpus writes a member
# of somewhere, which is what makes the repair readable off the record.
A_CLASS_AND_NOT_A_DRUG = re.compile(
    r"^(?:an?\s+)?(?:ACE[\s‑-]*inhibitor|ACEi|erythropoietin[\s‑-]*stimulating agent"
    r"|beta[\s‑-]*blocker|calcium[\s‑-]*channel blocker|statin|loop diuretic|thiazide"
    r"|proton[\s‑-]*pump inhibitor|NSAID|antihypertensive|antibiotic)s?$", re.I)
# The ACE inhibitor dose no member of the class reaches: lisinopril and enalapril stop at 40 and
# captopril at 150.
AN_ACE_INHIBITOR_STOPS_AT_MG = 150


def _read(filename: str) -> Any:
    """One corpus file."""
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


THE_RECORDS = {cohort: _read(patients) for cohort, (patients, _emr) in COHORT_FILES.items()}
THE_VISITS = {cohort: _read(emr) for cohort, (_patients, emr) in COHORT_FILES.items()}


def _as_a_visit(orders: list, plan: str = "") -> Dict[str, Any]:
    """One visit holding some orders and a plan."""
    return {"metadata": {"event_index": 1}, "note": {"note": {"plan": plan}},
            "medications": list(orders)}


def test_the_class_named_order_becomes_the_drug() -> None:
    visit = _as_a_visit([{"drug_name": THE_CLASS_ORDERED, "dosage": 1.0, "dosage_unit": "mg",
                          "route": "oral", "frequency": "once daily", "duration": "indefinite",
                          "adherence_status_verified": True}])
    assert the_order_named(visit) == 1
    assert visit["medications"][0] == AS_THE_DRUG_IS_ORDERED


def test_naming_the_order_twice_names_it_once() -> None:
    visit = _as_a_visit([dict(AS_THE_DRUG_IS_ORDERED)])
    assert the_order_named(visit) == 0


def test_the_drug_is_dosed_in_the_unit_it_is_measured_in() -> None:
    """Epoetin is a protein measured in international units, never in milligrams."""
    assert AS_THE_DRUG_IS_ORDERED["dosage_unit"] == "IU"
    assert AS_THE_DRUG_IS_ORDERED["route"] == "subcutaneous"


def test_the_two_orders_carry_the_keys_an_order_carries() -> None:
    carried = {"drug_name", "dosage", "dosage_unit", "route", "frequency", "duration",
               "adherence_status_verified"}
    assert set(AS_THE_DRUG_IS_ORDERED) == carried


def test_the_route_becomes_one_the_drug_comes_in() -> None:
    visit = _as_a_visit([{"drug_name": THE_DRUG_WITH_NO_INFUSION, "dosage": 30.0,
                          "dosage_unit": "mL", "route": A_ROUTE_IT_HAS_NO_FORM_FOR,
                          "frequency": "every 6 hours", "duration": "until resolved",
                          "adherence_status_verified": True}])
    assert the_route_corrected(visit) == 1
    assert visit["medications"][0]["route"] == AS_THE_ROUTE_READS
    assert the_route_corrected(visit) == 0


def test_an_oral_order_of_the_same_drug_is_left_alone() -> None:
    visit = _as_a_visit([{"drug_name": THE_DRUG_WITH_NO_INFUSION, "dosage": 30.0,
                          "dosage_unit": "mL", "route": "oral", "frequency": "twice daily",
                          "duration": "indefinite", "adherence_status_verified": True}])
    assert the_route_corrected(visit) == 0


@pytest.mark.parametrize("written,instead", [
    ("Continue erythropoietin‑stimulating agent 1 mg PO daily",
     "Continue epoetin alfa 4000 IU subcutaneously once weekly"),
    ("erythropoietin-stimulating agent 1 mg orally once daily",
     "epoetin alfa 4000 IU subcutaneously once weekly"),
    ("erythropoietin‑stimulating agent 1 mg once daily",
     "epoetin alfa 4000 IU subcutaneously once weekly"),
    ("adherence to her erythropoietin‑stimulating agent",
     "adherence to her epoetin alfa"),
    ("maintain ACE inhibitor 500 mg PO daily", "maintain lisinopril 10 mg PO daily"),
    ("the ACE‑inhibitor 500 mg daily", "the lisinopril 10 mg daily"),
    ("Start IV lactulose 30 mL", "Start oral lactulose 30 mL"),
])
def test_every_spelling_of_the_class_is_brought_onto_the_drug(written: str,
                                                              instead: str) -> None:
    assert as_the_prose_names_the_drug(written) == instead


def test_the_article_the_class_took_goes_with_it() -> None:
    """"an erythropoietin-stimulating agent" is correct English; "an epoetin alfa" is not."""
    assert as_the_prose_names_the_drug(
        "therapy with an ACE inhibitor and an erythropoietin‑stimulating agent is appropriate"
    ) == "therapy with an ACE inhibitor and epoetin alfa is appropriate"
    assert as_the_prose_names_the_drug(
        "her current regimen of an ACE inhibitor 500 mg orally once daily"
    ) == "her current regimen of lisinopril 10 mg orally once daily"


def test_a_passage_naming_no_class_is_returned_unchanged() -> None:
    for written in ("Continue lisinopril 10 mg PO daily.", "oral lactulose 30 mL", ""):
        assert as_the_prose_names_the_drug(written) == written


def test_a_bare_class_mention_without_a_dose_is_left_as_written() -> None:
    """"her ACE inhibitor" claims no dose and is how a clinician writes it."""
    for written in ("adherence to her ACE inhibitor and paracetamol",
                    "therapy with an ACE inhibitor is appropriate"):
        assert "ACE inhibitor" in as_the_prose_names_the_drug(written)


def test_the_highlight_names_the_drug() -> None:
    written, instead = AS_THE_HIGHLIGHT_NAMES_THE_DRUG[0]
    profile = {"expected_event_timeline": [
        {"event_index": 1, "key_highlights": {"medication_highlights": [written]}}]}
    assert the_highlights_named(profile) == 1
    quoted = profile["expected_event_timeline"][0]["key_highlights"]["medication_highlights"]
    assert quoted == [instead]
    assert the_highlights_named(profile) == 0


def test_a_profile_planning_no_visit_reports_nothing() -> None:
    assert the_highlights_named({}) == 0
    assert the_highlights_named({"expected_event_timeline": [{"event_index": 1}]}) == 0


def test_a_record_with_no_visits_reports_nothing() -> None:
    assert settled({"mrn_no": "PT000051"}, []) == {}
    assert settled({}, []) == {}


def test_a_record_off_the_roster_is_not_read() -> None:
    """The two records are named, so another record's own wording is never rewritten."""
    visit = _as_a_visit([{"drug_name": THE_CLASS_ORDERED, "dosage": 1.0, "dosage_unit": "mg",
                          "route": "oral", "frequency": "once daily", "duration": "indefinite",
                          "adherence_status_verified": True}])
    assert settled({"mrn_no": "PT000001"}, [visit]) == {}


def test_every_repair_name_is_distinct_and_gates_the_write() -> None:
    assert len(AS_A_REWRITE_IS_REPORTED) == len(set(AS_A_REWRITE_IS_REPORTED)) == 4


def test_no_prose_rule_rewrites_a_passage_into_itself() -> None:
    for pattern, instead in AS_THE_PROSE_NAMES_THE_DRUG:
        assert pattern != instead


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_order_is_named_for_a_class_rather_than_a_drug(cohort: str) -> None:
    """A class name cannot carry a dose, because no two members share one."""
    named = [(mrn, visit["metadata"]["event_index"], order.get("drug_name"))
             for mrn, chart in THE_VISITS[cohort].items() for visit in chart
             for order in visit.get("medications") or ()
             if A_CLASS_AND_NOT_A_DRUG.match(str(order.get("drug_name") or "").strip())]
    assert named == []


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_insulin_is_read_as_a_class(cohort: str) -> None:
    """`insulin glargine` is a drug; reading only the first word would condemn 230 orders."""
    insulins = [order.get("drug_name")
                for chart in THE_VISITS[cohort].values() for visit in chart
                for order in visit.get("medications") or ()
                if "insulin" in str(order.get("drug_name") or "").lower()]
    assert insulins
    assert not [name for name in insulins if A_CLASS_AND_NOT_A_DRUG.match(str(name).strip())]


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_passage_doses_an_ace_inhibitor_past_the_class_maximum(cohort: str) -> None:
    a_dosed_class = re.compile(
        r"ACE[\s‑-]*inhibitors?[\s  ]*\(?[\s  ]*"
        r"(\d+(?:\.\d+)?)[\s  ]*mg\b", re.I)
    past = [(mrn, visit["metadata"]["event_index"], found.group(1))
            for mrn, chart in THE_VISITS[cohort].items() for visit in chart
            for written in ((visit.get("note") or {}).get("note") or {}).values()
            if isinstance(written, str)
            for found in a_dosed_class.finditer(written)
            if float(found.group(1)) > AN_ACE_INHIBITOR_STOPS_AT_MG]
    assert past == []


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_lactulose_is_ordered_into_a_vein(cohort: str) -> None:
    """Lactulose acidifies the colon, which an infusion never reaches."""
    infused = [(mrn, visit["metadata"]["event_index"])
               for mrn, chart in THE_VISITS[cohort].items() for visit in chart
               for order in visit.get("medications") or ()
               if THE_DRUG_WITH_NO_INFUSION in str(order.get("drug_name") or "").lower()
               and str(order.get("route") or "").lower() == A_ROUTE_IT_HAS_NO_FORM_FOR]
    assert infused == []


def test_the_renamed_record_now_holds_the_house_row() -> None:
    orders = [order for visit in THE_VISITS["main"]["PT000051"]
              for order in visit.get("medications") or ()
              if "epoetin" in str(order.get("drug_name") or "").lower()]
    assert len(orders) == 13
    assert all(order == AS_THE_DRUG_IS_ORDERED for order in orders)


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_the_corpus_leaves_this_pass_nothing_to_report(cohort: str) -> None:
    """The whole report, not only the repairs: a settled corpus answers with an empty dict."""
    reported: Dict[str, int] = {}
    for record in THE_RECORDS[cohort]:
        for name, how_many in settled(record,
                                      THE_VISITS[cohort].get(record["mrn_no"]) or []).items():
            reported[name] = reported.get(name, 0) + how_many
    assert reported == {}, reported
