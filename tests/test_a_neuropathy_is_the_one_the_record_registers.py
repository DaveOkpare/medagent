"""PT000465's neuropathy is the one her record registers.

Her problem list holds "Peripheral neuropathy, non-diabetic" and three visits in the middle of the
record diagnosed the diabetic kind instead, ordered metformin and argued from an HbA1c of 9.8 per
cent, while five glucose measurements taken outside those three visits are normal -- two of them in
the same visits as a duplicate panel reporting the diabetic figures.
"""

import functools
import json
import pathlib
import re

import pytest

from sampling.let_a_neuropathy_be_the_one_the_record_registers import (
    AS_A_DIAGNOSIS_NAMES_IT,
    AS_A_RESULT_IS_READ,
    AS_THE_NAME_IS_WRITTEN,
    AS_THE_RECORD_REGISTERS_IT,
    GLUCOSE_MEASUREMENTS_OUTSIDE_THE_RUN_THAT_ARE_NORMAL,
    THE_CODE_THE_DIABETIC_RUN_USES,
    THE_CODE_THE_RECORD_USES,
    THE_DRUG_NO_LONGER_INDICATED,
    THE_PANEL_THE_RESULTS_SIT_IN,
    VISITS_DIAGNOSING_THE_DIABETIC_KIND,
    WHOSE_RECORD_IT_IS,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
# The visits that had been diagnosing the diabetic kind.
THE_RUN = (7, 8, 9)
# A glucose in millimoles that a non-diabetic record can hold.
A_NORMAL_GLUCOSE = 7.8
A_NORMAL_HBA1C = 6.5
# "non-diabetic" is the name the record registers, so the word has to be read with what precedes
# it. The hyphen is the non-breaking one in some of the prose.
THE_DIABETIC_KIND = re.compile(r"(?<!non-)(?<!non\u2011)diabetic", re.I)


@functools.lru_cache(maxsize=None)
def _chart():
    """Read the one record's chart once."""
    return json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))[WHOSE_RECORD_IT_IS]


@functools.lru_cache(maxsize=None)
def _patient():
    """Read the one record's header once."""
    return next(one for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))
                if one["mrn_no"] == WHOSE_RECORD_IT_IS)


@functools.lru_cache(maxsize=None)
def _seed():
    """Read the one record's sessions once."""
    return json.loads((DATA_DIR / "session_seeds.json").read_text(
        encoding="utf-8"))[WHOSE_RECORD_IT_IS]


def _visit(at):
    return next(one for one in _chart() if one["metadata"]["event_index"] == at)


def test_the_problem_list_is_what_the_repair_answered_to():
    """The whole repair rests on the registered condition, so the test states it."""
    assert AS_THE_RECORD_REGISTERS_IT in _patient()["medical_conditions"]
    assert not any(THE_DIABETIC_KIND.search(one) for one in _patient()["medical_conditions"])


def test_no_visit_diagnoses_the_diabetic_kind():
    """Neither the name nor the code it was carried under is left anywhere in the chart."""
    named = [(one["metadata"]["event_index"], diagnosis)
             for one in _chart()
             for diagnosis in one["metadata"].get("diagnoses") or ()
             if THE_DIABETIC_KIND.search(diagnosis["name"])
             or diagnosis.get("icd10_code") == THE_CODE_THE_DIABETIC_RUN_USES]
    assert named == []


@pytest.mark.parametrize("at", THE_RUN)
def test_each_visit_of_the_run_reads_as_the_record_registers_it(at):
    """Diagnosis name, code and linked condition all moved together."""
    metadata = _visit(at)["metadata"]
    assert [one["name"] for one in metadata["diagnoses"]] == [AS_A_DIAGNOSIS_NAMES_IT]
    assert metadata["diagnoses"][0]["icd10_code"] == THE_CODE_THE_RECORD_USES
    assert metadata["linked_condition"] == AS_THE_RECORD_REGISTERS_IT


@pytest.mark.parametrize("at", THE_RUN)
def test_no_visit_of_the_run_still_orders_the_glucose_lowering_drug(at):
    """A record with no diabetes orders nothing for it."""
    ordered = [one["drug_name"] for one in _visit(at).get("medications") or ()]
    assert not any(THE_DRUG_NO_LONGER_INDICATED in one.lower() for one in ordered)
    assert ordered, f"visit {at} should still hold its other orders"


def test_the_drug_is_gone_from_the_whole_record():
    """Including the planned highlights, which quoted it at all three visits."""
    assert THE_DRUG_NO_LONGER_INDICATED not in json.dumps(_chart()).lower()
    assert THE_DRUG_NO_LONGER_INDICATED not in json.dumps(_patient()).lower()


def test_every_glucose_and_hba1c_in_the_record_is_normal():
    """The figures are what made the diabetes arguable, so none is left outside its band."""
    outside = []
    for one in _chart():
        for panel in one.get("lab_results") or ():
            for metric in panel.get("metrics") or ():
                value = str(metric.get("observed_value") or "")
                found = re.match(r"([\d.]+)\s*(mmol/L|%)", value)
                if not found or "glucose" not in str(metric.get("name") or "").lower() \
                        and "hba1c" not in str(metric.get("name") or "").lower():
                    continue
                figure, unit = float(found.group(1)), found.group(2)
                bound = A_NORMAL_GLUCOSE if unit == "mmol/L" else A_NORMAL_HBA1C
                if figure > bound:
                    outside.append((one["metadata"]["event_index"], metric["name"], value))
                assert metric["is_abnormal"] is False, (metric["name"], value)
    assert outside == []


def test_the_two_self_contradicting_visits_agree_with_themselves():
    """E12 and E13 each held a normal glucose and a diabetic one in the same consultation."""
    for at in (12, 13):
        figures = [str(metric["observed_value"])
                   for panel in _visit(at)["lab_results"]
                   for metric in panel.get("metrics") or ()
                   if "glucose" in str(metric.get("name") or "").lower()]
        assert len(figures) >= 2, at
        millimoles = [float(re.match(r"([\d.]+)", one).group(1)) for one in figures
                      if "mmol/L" in one]
        assert max(millimoles) - min(millimoles) < 1.0, (at, figures)


def test_each_replaced_figure_was_the_one_the_record_denied():
    """The roster names the figure it replaced, and none of them is still there."""
    assert len(AS_A_RESULT_IS_READ) == 10
    held = {(row.at, row.metric): row.instead for row in AS_A_RESULT_IS_READ}
    for one in _chart():
        at = one["metadata"]["event_index"]
        for panel in one.get("lab_results") or ():
            if panel.get("panel_name") != THE_PANEL_THE_RESULTS_SIT_IN:
                continue
            for metric in panel.get("metrics") or ():
                expected = held.get((at, metric["name"]))
                if expected is not None:
                    assert metric["observed_value"] == expected


def test_no_indication_presumes_a_disease_the_record_does_not_hold():
    """An indication that rules the diabetes out is right, and the record's first visit does:
    "Rule out diabetic neuropathy as a cause of symptoms". What cannot stand is an indication
    that takes it as given, or that names the drug it was ordered for.
    """
    said = [panel.get("indication") or ""
            for one in _chart() for panel in one.get("lab_results") or ()]
    assert not any(re.search(r"known diabetic|glycaemic control|metformin", one, re.I)
                   for one in said)


def test_no_note_argues_from_a_disease_the_record_does_not_hold():
    """The prose argued from the HbA1c at all three visits, and in a plan's two items."""
    written = " ".join(value
                       for one in _chart()
                       for value in ((one.get("note") or {}).get("note") or {}).values()
                       if isinstance(value, str))
    for forbidden in ("diabetic peripheral neuropathy", "metformin", "glycaemic control",
                      "diabetes management", "glucose‑lowering agent"):
        assert forbidden not in written.lower(), forbidden


def test_the_name_is_gone_from_the_conversations_in_both_its_cases():
    """Sentence case is a diagnosis and a summary; title case is a topic and a sibling list."""
    blob = json.dumps(_seed()) + json.dumps(_patient()) + json.dumps(_chart())
    for was, _ in AS_THE_NAME_IS_WRITTEN:
        assert was not in blob, was


def test_the_segment_that_only_asks_about_diabetes_is_left_alone():
    """Asking about diabetes risk asserts nothing about the asker, so its topic stays."""
    titles = [segment.get("specific_condition_name")
              for session in _seed().get("sessions") or ()
              for segment in session.get("segments") or ()]
    assert "Blood glucose screening for diabetes risk" in titles


def test_the_census_the_docstring_states():
    """Three visits, two contradicting themselves, five normal glucoses outside the run."""
    assert len(THE_RUN) == VISITS_DIAGNOSING_THE_DIABETIC_KIND
    normal = [str(metric["observed_value"])
              for one in _chart() if one["metadata"]["event_index"] not in THE_RUN
              for panel in one.get("lab_results") or ()
              if panel.get("panel_name") != THE_PANEL_THE_RESULTS_SIT_IN
              for metric in panel.get("metrics") or ()
              if "glucose" in str(metric.get("name") or "").lower()
              and re.match(r"[\d.]+", str(metric["observed_value"]))]
    assert len(normal) == GLUCOSE_MEASUREMENTS_OUTSIDE_THE_RUN_THAT_ARE_NORMAL
