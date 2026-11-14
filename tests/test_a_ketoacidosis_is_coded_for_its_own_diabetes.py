"""A ketoacidosis is coded for the diabetes its own record carries.

Covers `let_a_ketoacidosis_be_coded_for_its_own_diabetes`: 22 diagnoses coded E10.1 in records
that name type 2 diabetes and never name type 1, and the three notes that quote the code.
"""

import json
import pathlib

import pytest

from sampling.let_a_ketoacidosis_be_coded_for_its_own_diabetes import (
    AS_A_CODE_IS_QUOTED,
    A_KETOACIDOSIS,
    IN_TYPE_ONE_DIABETES,
    IN_TYPE_TWO_DIABETES,
    TYPE_ONE,
    TYPE_TWO,
    names_type_two_only,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}


def the_charts(cohort: str) -> dict:
    """Read one cohort's records, keyed by MRN."""
    return json.loads((DATA_DIR / CHART_FILES[cohort]).read_text(encoding="utf-8"))


def every_ketoacidosis(cohort: str):
    """Yield each ketoacidosis diagnosis beside the record and visit that carry it."""
    for mrn, series in the_charts(cohort).items():
        for event in series:
            for diagnosis in event["metadata"]["diagnoses"]:
                if A_KETOACIDOSIS.search(diagnosis["name"]):
                    yield mrn, event["metadata"]["event_index"], diagnosis, series


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_no_type_two_record_codes_its_ketoacidosis_for_type_one(cohort):
    """E10.1 is ketoacidosis in type 1, and these records name only type 2."""
    miscoded = [f"{mrn} e{at} {diagnosis['name']!r} {diagnosis['icd10_code']}"
                for mrn, at, diagnosis, series in every_ketoacidosis(cohort)
                if diagnosis.get("icd10_code") == IN_TYPE_ONE_DIABETES
                and names_type_two_only(series)]
    assert not miscoded, "\n".join(miscoded)


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_the_code_a_diagnosis_names_is_the_code_it_carries(cohort):
    """Where the diagnosis itself names the type, the code has to agree with it."""
    crossed = []
    for mrn, at, diagnosis, _series in every_ketoacidosis(cohort):
        code, name = diagnosis.get("icd10_code"), diagnosis["name"]
        if TYPE_TWO.search(name) and code == IN_TYPE_ONE_DIABETES:
            crossed.append(f"{mrn} e{at} {name!r} is {code}")
        if TYPE_ONE.search(name) and code == IN_TYPE_TWO_DIABETES:
            crossed.append(f"{mrn} e{at} {name!r} is {code}")
    assert not crossed, "\n".join(crossed)


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_a_type_one_ketoacidosis_keeps_its_own_code(cohort):
    """The guard above is not a rule that every ketoacidosis is E11.1."""
    assert any(diagnosis.get("icd10_code") == IN_TYPE_ONE_DIABETES
               for _mrn, _at, diagnosis, _series in every_ketoacidosis(cohort))


@pytest.mark.parametrize("row", AS_A_CODE_IS_QUOTED, ids=lambda row: f"{row.mrn}-{row.at}")
def test_every_note_quoting_the_code_quotes_the_one_its_record_carries(row):
    """A code written into the prose is a second copy, and it moves with the first."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    event = next(one for one in the_charts(cohort)[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    said = event["note"]["note"][row.field]
    assert IN_TYPE_ONE_DIABETES not in said
    assert IN_TYPE_TWO_DIABETES in said
