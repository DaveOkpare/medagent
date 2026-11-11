"""Every hyperosmolar hyperglycaemic state carries the fluid its own notes prescribe.

Covers `let_a_hyperosmolar_state_be_rehydrated`. Fifty-four visits code a hyperosmolar
hyperglycaemic state and fifty-three ordered a single litre of 0.9% sodium chloride across the
whole day -- nine to eleven millilitres per kilogram against a deficit of a hundred and upwards.

The notes are the side that was right. Fifty-one discuss the rehydration and prescribe it properly
("1 L 0.9% normal saline bolus administered, followed by 250 mL/h"), and exactly one agreed with
the order beside it. So the regimen written here is the record's own, not a figure imposed on it,
and the tests check it against the record rather than against a rule.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_a_hyperosmolar_state_be_rehydrated import (
    as_the_report_reads,
    AS_THE_OLD_ORDER_READS, A_SALINE, COHORT_FILES, DATA_DIR, ENOUGH_PER_KILOGRAM, THE_FIRST_HOUR,
    THE_HIGHLIGHTS, THE_HOURS_AFTER, it_is_a_hyperosmolar_state, it_is_already_prescribed_for,
    settled, the_prose_restated, the_rehydration_set, the_saline_orders, the_volume_ordered)

THE_CHARTS = {cohort: json.loads((DATA_DIR / files[1]).read_text(encoding="utf-8"))
              for cohort, files in COHORT_FILES.items()}
THE_RECORDS = {cohort: json.loads((DATA_DIR / files[0]).read_text(encoding="utf-8"))
               for cohort, files in COHORT_FILES.items()}
A_HYPEROSMOLAR_VISIT_IN_THE_CORPUS = 54
A_CHART_WORTH_TRUSTING = 1900


def every_hyperosmolar_visit():
    """Each visit in the corpus coding a hyperosmolar hyperglycaemic state."""
    for cohort, charts in THE_CHARTS.items():
        for mrn, encounters in charts.items():
            for encounter in encounters:
                if it_is_a_hyperosmolar_state(encounter):
                    yield cohort, mrn, encounter


def test_the_audit_reads_the_charts_rather_than_finding_none() -> None:
    assert sum(len(charts) for charts in THE_CHARTS.values()) >= A_CHART_WORTH_TRUSTING


def test_the_corpus_holds_the_visits_the_pass_reasoned_about() -> None:
    assert len(list(every_hyperosmolar_visit())) == A_HYPEROSMOLAR_VISIT_IN_THE_CORPUS


def test_no_hyperosmolar_state_is_left_on_a_litre_a_day() -> None:
    adrift = []
    for _, mrn, encounter in every_hyperosmolar_visit():
        weight = (encounter.get("vitals") or {}).get("weight_kg")
        if not it_is_already_prescribed_for(encounter, weight):
            adrift.append(f"{mrn} E{encounter['metadata'].get('event_index')}")
    assert adrift == [], adrift


def test_no_note_still_quotes_a_litre_across_the_day() -> None:
    adrift = []
    for _, mrn, encounter in every_hyperosmolar_visit():
        for field, value in ((encounter.get("note") or {}).get("note") or {}).items():
            if isinstance(value, str) and AS_THE_OLD_ORDER_READS.search(value):
                adrift.append(f"{mrn} {field}")
    assert adrift == [], adrift


def test_every_rehydrated_visit_carries_both_phases() -> None:
    for _, mrn, encounter in every_hyperosmolar_visit():
        orders = the_saline_orders(encounter)
        if len(orders) != 2:
            continue
        assert {one["dosage"] for one in orders} == {THE_FIRST_HOUR["dosage"],
                                                     THE_HOURS_AFTER["dosage"]}, mrn


def a_state(volume: float = 1000.0, frequency: str = "every 24 hours",
            weight: float = 95.0) -> dict:
    """One hyperosmolar state with a single standing order against it."""
    return {"metadata": {"event_index": 1, "severity": "Severe",
                         "diagnoses": [{"name": "Hyperosmolar hyperglycemic state (HHS)"}]},
            "vitals": {"weight_kg": weight},
            "note": {"note": {"plan": "Sodium chloride 0.9% 1000 mL IV over the first 24 h."}},
            "medications": [{"drug_name": "sodium chloride 0.9%", "dosage": volume,
                             "dosage_unit": "mL", "frequency": frequency}]}


def test_a_hyperosmolar_state_is_what_the_pass_reads() -> None:
    assert it_is_a_hyperosmolar_state(a_state()) is True


def test_another_emergency_is_not() -> None:
    other = a_state()
    other["metadata"]["diagnoses"] = [{"name": "Diabetic ketoacidosis"}]
    assert it_is_a_hyperosmolar_state(other) is False


def test_what_an_order_delivers_in_a_day_counts_its_schedule() -> None:
    assert the_volume_ordered(a_state()) == 1000.0
    assert the_volume_ordered(a_state(frequency="every 4 hours")) == 6000.0


def test_a_litre_a_day_is_not_a_prescription_for_ninety_five_kilograms() -> None:
    assert it_is_already_prescribed_for(a_state(), 95.0) is False


def test_six_litres_a_day_is_one() -> None:
    assert it_is_already_prescribed_for(a_state(frequency="every 4 hours"), 95.0) is True
    assert the_volume_ordered(a_state(frequency="every 4 hours")) / 95.0 >= ENOUGH_PER_KILOGRAM


def test_a_visit_with_no_weight_is_left_for_a_reading_by_hand() -> None:
    assert it_is_already_prescribed_for(a_state(), None) is True


def test_the_two_phases_are_the_bolus_and_the_hourly_rate() -> None:
    encounter = a_state()
    assert the_rehydration_set(encounter) == 2
    orders = the_saline_orders(encounter)
    assert [one["dosage"] for one in orders] == [1000.0, 250.0]
    assert orders[0]["frequency"] == "once only"
    assert orders[1]["frequency"] == "every hour"


def test_rehydrating_twice_writes_nothing_the_second_time() -> None:
    encounter = a_state()
    the_rehydration_set(encounter)
    assert the_rehydration_set(encounter) == 0


def test_a_note_agreeing_with_the_old_order_is_reworded() -> None:
    encounter = a_state()
    assert the_prose_restated(encounter) == 1
    assert "over the first 24 h" not in encounter["note"]["note"]["plan"]
    assert "250 mL hourly" in encounter["note"]["note"]["plan"]


def test_a_note_already_prescribing_properly_is_left_alone() -> None:
    encounter = a_state()
    encounter["note"]["note"]["plan"] = "1 L 0.9% normal saline bolus, followed by 250 mL/h."
    assert the_prose_restated(encounter) == 0


def test_one_visit_is_settled_in_place_with_its_highlights() -> None:
    patient = {"mrn_no": "PT000001", "expected_event_timeline": [
        {"event_index": 1, "key_highlights": {
            "medication_highlights": ["sodium chloride 0.9% 1000 mL every 24 hours"]}}]}
    encounter = a_state()
    report = settled(patient, [encounter])
    assert report["an order written to the standard the notes discuss"] == 2
    assert patient["expected_event_timeline"][0]["key_highlights"][
        "medication_highlights"] == list(THE_HIGHLIGHTS)


def test_a_state_already_prescribed_for_is_reported_and_untouched() -> None:
    encounter = a_state(frequency="every 4 hours")
    assert settled({}, [encounter]) == {
        "a hyperosmolar state already prescribed for, left alone": 1}
    assert len(the_saline_orders(encounter)) == 1


def test_the_saline_words_cover_what_the_corpus_orders() -> None:
    assert "sodium chloride" in A_SALINE and "saline" in A_SALINE


def test_the_report_tells_a_repair_from_a_record_left_alone() -> None:
    """A census counter is not unfinished work, so "nothing to repair" has to read as empty."""
    report = as_the_report_reads({"a thing mended": 2,
                                  "a record already right, left alone": 7})
    assert report == {"repaired": {"a thing mended": 2},
                      "left alone": {"a record already right": 7}}


def test_a_report_with_nothing_in_it_reads_as_settled() -> None:
    assert as_the_report_reads({}) == {"repaired": {}, "left alone": {}}


def test_a_report_of_only_census_counters_still_reads_as_settled() -> None:
    """Which is the state the corpus is in: every such record is already right."""
    report = as_the_report_reads({"a record already right, left alone": 7})
    assert report["repaired"] == {}
    assert report["left alone"]
