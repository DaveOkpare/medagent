"""Corpus invariants for the three rules that read a result or a stage.

Each of these is what a pass settles to zero. They are asserted over the corpus as well, because a
later hand correction can put back what a rule took out without the rule ever running again.
"""

import json
import pathlib
import re

import pytest

from sampling.let_each_result_be_flagged_by_its_own_range import the_answer_found_something
from sampling.let_the_drug_be_one_the_patient_can_take import (
    NITROFURANTOIN_IS_PRESCRIBED,
    THE_KIDNEY_ITSELF_IS_INFECTED,
)
from sampling.let_the_kidney_be_staged_once import (
    A_STAGED_KIDNEY_IS_CODED,
    THE_CODE_FOR_EACH_STAGE,
    the_stage_named_in,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = ("emr.json", "emr_eval.json")


@pytest.fixture(scope="module")
def visits():
    """Every visit in both cohorts, as (record number, the visit)."""
    held = []
    for name in COHORTS:
        for mrn, encounters in json.loads((DATA_DIR / name).read_text(encoding="utf-8")).items():
            held.extend((mrn, encounter) for encounter in encounters)
    return held


def test_no_staged_kidney_is_coded_as_another_stage(visits):
    for mrn, encounter in visits:
        for diagnosis in encounter["metadata"].get("diagnoses") or ():
            stage = the_stage_named_in(str(diagnosis.get("name") or ""))
            if stage is None or diagnosis.get("icd10_code") not in A_STAGED_KIDNEY_IS_CODED:
                continue
            assert diagnosis["icd10_code"] == THE_CODE_FOR_EACH_STAGE[stage], (
                f"{mrn} visit {encounter['metadata']['event_index']}: "
                f"{diagnosis['name']} coded {diagnosis['icd10_code']}")


def test_no_qualitative_result_contradicts_its_own_flag(visits):
    for mrn, encounter in visits:
        for panel in encounter.get("lab_results") or ():
            for metric in panel.get("metrics") or ():
                found = the_answer_found_something(metric.get("observed_value"),
                                                   metric.get("reference_range"))
                if found is None:
                    continue
                assert bool(metric.get("is_abnormal")) is found, (
                    f"{mrn} visit {encounter['metadata']['event_index']}: {panel['panel_name']} "
                    f"{metric['name']} {metric['observed_value']} against "
                    f"{metric['reference_range']}")


def test_no_pyelonephritis_is_prescribed_nitrofurantoin(visits):
    """It is concentrated in the urine and reaches almost no tissue, and the kidney is the tissue
    infected. A culture reporting the organism sensitive to it is not a prescription."""
    for mrn, encounter in visits:
        coded = " ; ".join(str(diagnosis.get("name") or "")
                           for diagnosis in encounter["metadata"].get("diagnoses") or ())
        if not THE_KIDNEY_ITSELF_IS_INFECTED.search(coded):
            continue
        for order in encounter.get("medications") or ():
            assert "nitrofurantoin" not in str(order.get("drug_name") or "").lower(), (
                f"{mrn} visit {encounter['metadata']['event_index']}")
        for field, written in ((encounter.get("note") or {}).get("note") or {}).items():
            if not isinstance(written, str):
                continue
            found = NITROFURANTOIN_IS_PRESCRIBED.search(written)
            assert found is None, (f"{mrn} visit {encounter['metadata']['event_index']} "
                                   f"{field}: {found.group(0)}")


def test_no_summary_says_a_duration_twice():
    """`for since this morning` is a template's duration filled with an onset."""
    for name in ("patients.json", "patient_eval.json"):
        for patient in json.loads((DATA_DIR / name).read_text(encoding="utf-8")):
            for entry in patient.get("expected_event_timeline") or ():
                assert "for since " not in json.dumps(entry, ensure_ascii=False), patient["mrn_no"]
