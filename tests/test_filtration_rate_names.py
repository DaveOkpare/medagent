"""The name a laboratory gives the filtration assay, which it gives a dozen ways."""

import pytest

from sampling.hold_the_kidney_on_its_level import A_FILTRATION_RATE


@pytest.mark.parametrize("name", [
    "eGFR",
    "Estimated Glomerular Filtration Rate",
    "Estimated glomerular filtration rate (eGFR)",
    "Estimated Glomerular Filtration Rate (eGFR)",
    "Estimated GFR",
    "Estimated GFR (eGFR)",
    "eGFR (CKD-EPI)",
    "eGFR (CKD‑EPI)",
    "eGFR (MDRD)",
    "eGFR (mL/min/1.73m2)",
    "eGFR (calculated)",
    "eGFR (estimated)",
    "eGFR (estimated glomerular filtration rate)",
])
def test_every_name_the_corpus_gives_this_assay_is_read_as_one(name: str) -> None:
    assert A_FILTRATION_RATE.match(name)


@pytest.mark.parametrize("name", [
    "Creatinine",
    "Serum creatinine",
    "Urine protein/GFR ratio",
    "Creatinine clearance",
    "GFR category",
])
def test_another_measurement_is_not_read_as_a_filtration_rate(name: str) -> None:
    assert not A_FILTRATION_RATE.match(name)


def test_the_equation_appended_to_the_name_is_not_part_of_it() -> None:
    """Anchoring the name to its end hid 234 readings from every kidney rule."""
    assert A_FILTRATION_RATE.match("eGFR (CKD-EPI)")
    assert A_FILTRATION_RATE.match("eGFR")
