"""Letting a visit list each diagnosis and each order once."""

from typing import Any, Dict

from sampling.let_a_visit_list_each_thing_once import (
    AN_ORDER_IS,
    deduplicated_for,
    listed_once,
)


def visit(*, diagnoses: list = None, medications: list = None) -> Dict[str, Any]:
    return {"metadata": {"event_index": 1, "diagnoses": list(diagnoses or [])},
            "medications": list(medications or [])}


def order(drug: str, dosage: float = 10.0) -> Dict[str, Any]:
    return {"drug_name": drug, "dosage": dosage, "dosage_unit": "mg", "route": "oral",
            "frequency": "once daily", "duration": "indefinite"}


def test_a_diagnosis_coded_twice_is_listed_once() -> None:
    given = visit(diagnoses=[{"name": "Asthma"}, {"name": "Asthma"}])
    assert deduplicated_for([given])["a diagnosis coded twice"] == 1
    assert given["metadata"]["diagnoses"] == [{"name": "Asthma"}]


def test_the_first_copy_is_the_one_kept() -> None:
    given = visit(diagnoses=[{"name": "Asthma", "icd10_code": "J45.9"},
                             {"name": "asthma", "icd10_code": "J46"}])
    deduplicated_for([given])
    assert given["metadata"]["diagnoses"] == [{"name": "Asthma", "icd10_code": "J45.9"}]


def test_two_different_diagnoses_both_stay() -> None:
    given = visit(diagnoses=[{"name": "Asthma"}, {"name": "Eczema"}])
    assert deduplicated_for([given]) == {}
    assert len(given["metadata"]["diagnoses"]) == 2


def test_two_diagnoses_sharing_one_code_both_stay() -> None:
    given = visit(diagnoses=[{"name": "Thyroid storm", "icd10_code": "E05.0"},
                             {"name": "Graves disease", "icd10_code": "E05.0"}])
    assert deduplicated_for([given]) == {}
    assert len(given["metadata"]["diagnoses"]) == 2


def test_the_identical_order_written_twice_is_listed_once() -> None:
    given = visit(medications=[order("lisinopril"), order("lisinopril")])
    assert deduplicated_for([given])["an order written twice"] == 1
    assert len(given["medications"]) == 1


def test_a_loading_dose_and_its_maintenance_both_stay() -> None:
    given = visit(medications=[order("pantoprazole", 80.0), order("pantoprazole", 8.0)])
    assert deduplicated_for([given]) == {}
    assert len(given["medications"]) == 2


def test_the_order_of_what_is_kept_is_the_order_it_was_written() -> None:
    items = [{"name": "A"}, {"name": "B"}, {"name": "A"}, {"name": "C"}]
    assert listed_once(items, lambda d: d["name"]) == [{"name": "A"}, {"name": "B"},
                                                       {"name": "C"}]


def test_an_order_is_the_same_order_on_every_field_a_chart_carries() -> None:
    assert set(AN_ORDER_IS) == {"drug_name", "dosage", "dosage_unit", "route", "frequency",
                                "duration"}


def test_an_empty_record_is_no_trouble() -> None:
    assert listed_once(None, lambda d: d) == []
    assert listed_once([], lambda d: d) == []
    assert deduplicated_for(None) == {}
    assert deduplicated_for([]) == {}
    assert deduplicated_for([{"metadata": {}}]) == {}
    assert deduplicated_for([visit()]) == {}
