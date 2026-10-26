"""Flagging a result reported on a ladder rather than as a figure or a plain yes.

A dipstick and a microscopy report an amount in words: negative, trace, one plus, two plus; none
seen, few, moderate, many, numerous. The corpus had decided every rung but one -- it flagged none
of its negatives and equivocals and all of its results of one plus and above -- while flagging
fifty-five per cent of its traces and eighteen per cent of its fews.

Which way a little goes is the analyte's to say. A healthy urine holds a few red cells and a trace
of protein; ketones, bacteria, ova and sugar do not belong in it at all, so any amount of them is a
finding.
"""

import json
import pathlib
import re

import pytest

from sampling.let_each_result_be_flagged_by_its_own_range import (
    AS_THE_RANGE_SHOULD_READ,
    A_LITTLE_ON_THE_LADDER,
    IT_IS_NOT_BACK_YET,
    MORE_THAN_A_LITTLE_ON_THE_LADDER,
    NOTHING_ON_THE_LADDER,
    the_flag_a_metric_deserves,
    the_rung_found_something,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = ("emr.json", "emr_eval.json")
A_RANGE_THAT_NAMES_AN_ABNORMAL_RESULT = frozenset({"positive", "detected", "reactive", "seen",
                                                   "present", "abnormal"})


def _metric(value, name="Protein", reference="Negative", abnormal=False):
    return {"name": name, "observed_value": value, "reference_range": reference,
            "is_abnormal": abnormal}


def _metrics(emr_file):
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    for mrn, encounters in emr.items():
        for encounter in encounters:
            for panel in encounter.get("lab_results") or ():
                for metric in panel.get("metrics") or ():
                    yield f"{mrn} E{encounter['metadata']['event_index']}", metric


@pytest.mark.parametrize("rung", sorted(NOTHING_ON_THE_LADDER))
def test_nothing_on_the_ladder_is_never_a_finding(rung):
    assert the_rung_found_something(_metric(rung)) is False
    assert the_rung_found_something(_metric(rung, name="Bacteria")) is False


@pytest.mark.parametrize("rung", sorted(MORE_THAN_A_LITTLE_ON_THE_LADDER))
def test_more_than_a_little_is_always_a_finding(rung):
    assert the_rung_found_something(_metric(rung)) is True
    assert the_rung_found_something(_metric(rung, name="Bacteria")) is True


@pytest.mark.parametrize("rung", sorted(A_LITTLE_ON_THE_LADDER))
def test_a_little_of_what_a_healthy_specimen_holds_is_not_a_finding(rung):
    for analyte in ("Protein", "Urine Protein (dipstick)", "Blood", "Blood (RBC)", "RBC",
                    "Red blood cells (microscopy)", "White Blood Cells", "WBC", "Leukocytes",
                    "Epithelial cells", "Pus cells"):
        assert the_rung_found_something(_metric(rung, name=analyte)) is False, analyte


@pytest.mark.parametrize("rung", sorted(A_LITTLE_ON_THE_LADDER))
def test_a_little_of_what_does_not_belong_there_is_a_finding(rung):
    for analyte in ("Ketones", "Serum Ketones", "Bacteria", "Urine Bacteria (microscopy)",
                    "Schistosoma haematobium ova", "Ova and parasites", "Urine Glucose"):
        assert the_rung_found_something(_metric(rung, name=analyte)) is True, analyte


def test_a_value_that_is_not_a_rung_is_left_to_the_other_readers():
    assert the_rung_found_something(_metric("12.4 g/dL")) is None
    assert the_rung_found_something(_metric("Escherichia coli")) is None


def test_the_rungs_do_not_overlap():
    assert not NOTHING_ON_THE_LADDER & A_LITTLE_ON_THE_LADDER
    assert not A_LITTLE_ON_THE_LADDER & MORE_THAN_A_LITTLE_ON_THE_LADDER
    assert not NOTHING_ON_THE_LADDER & MORE_THAN_A_LITTLE_ON_THE_LADDER


@pytest.mark.parametrize("said", ["Pending", "Result pending", "no growth (pending)",
                                  "Pending (sample sent to reference lab)", "Ordered (pending)",
                                  "Awaiting result"])
def test_a_result_still_in_the_laboratory_is_not_abnormal(said):
    assert IT_IS_NOT_BACK_YET.search(said)
    assert the_flag_a_metric_deserves(_metric(said, abnormal=True)) is False


def test_a_result_inside_its_numeric_range_is_not_re_read_by_the_word_readers():
    """Each reader is asked only where the one before it could not read the pair."""
    inside = {"name": "Haemoglobin", "observed_value": "13.0 g/dL",
              "reference_range": "11.5-16.5 g/dL", "is_abnormal": True}
    assert the_flag_a_metric_deserves(inside) is False


def test_a_result_outside_its_numeric_range_is_a_finding():
    outside = {"name": "Haemoglobin", "observed_value": "8.0 g/dL",
               "reference_range": "11.5-16.5 g/dL", "is_abnormal": False}
    assert the_flag_a_metric_deserves(outside) is True


def test_incoagulable_blood_keeps_the_flag_its_own_range_gives_it():
    """"No clot after 20 minutes" against "Clots within 20 minutes" is the abnormal answer."""
    clotting = _metric("No clot after 20 minutes (incoagulable)",
                       name="Whole blood clotting time",
                       reference="Clots within 20 minutes", abnormal=True)
    assert the_flag_a_metric_deserves(clotting) is not False


def test_each_range_written_down_is_replaced_by_a_different_one():
    for mrn, rows in AS_THE_RANGE_SHOULD_READ.items():
        for event, analyte, was, instead in rows:
            assert was != instead, f"{mrn}: {analyte}"
            assert was.lower() in A_RANGE_THAT_NAMES_AN_ABNORMAL_RESULT, f"{mrn}: {was}"
            assert isinstance(event, int) and analyte


@pytest.mark.parametrize("emr_file", COHORTS)
def test_every_rung_is_flagged_the_way_its_analyte_reads_it(emr_file):
    adrift = [f"{where}: {metric.get('name')} {metric.get('observed_value')!r} "
              f"flagged {metric.get('is_abnormal')}"
              for where, metric in _metrics(emr_file)
              if the_rung_found_something(metric) is not None
              and not IT_IS_NOT_BACK_YET.search(str(metric.get("observed_value") or ""))
              and bool(metric.get("is_abnormal")) != the_rung_found_something(metric)]
    assert not adrift, adrift[:6]


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_result_still_in_the_laboratory_is_flagged_abnormal(emr_file):
    flagged = [f"{where}: {metric.get('name')} {metric.get('observed_value')!r}"
               for where, metric in _metrics(emr_file)
               if IT_IS_NOT_BACK_YET.search(str(metric.get("observed_value") or ""))
               and metric.get("is_abnormal")]
    assert not flagged, flagged


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_range_states_an_abnormal_result(emr_file):
    inverted = [f"{where}: {metric.get('name')} judged against "
                f"{metric.get('reference_range')!r}"
                for where, metric in _metrics(emr_file)
                if str(metric.get("reference_range") or "").strip().lower()
                in A_RANGE_THAT_NAMES_AN_ABNORMAL_RESULT]
    assert not inverted, inverted


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_organism_isolated_on_a_sterile_culture_is_flagged_normal(emr_file):
    from sampling.let_each_result_be_flagged_by_its_own_range import the_answer_found_something
    missed = [f"{where}: {metric.get('name')} {metric.get('observed_value')!r}"
              for where, metric in _metrics(emr_file)
              if the_answer_found_something(metric.get("observed_value"),
                                            metric.get("reference_range")) is True
              and not metric.get("is_abnormal")]
    assert not missed, missed[:6]


def test_a_culture_that_grew_an_organism_is_abnormal_whatever_its_range_says():
    from sampling.let_each_result_be_flagged_by_its_own_range import the_culture_grew_something
    for reference in ("-", "N/A", "Not stated", ""):
        grew = _metric("Escherichia coli", name="Organism", reference=reference)
        assert the_culture_grew_something(grew) is True, reference
        assert the_flag_a_metric_deserves(grew) is True, reference


def test_a_growth_below_the_significant_count_is_not_a_finding():
    from sampling.let_each_result_be_flagged_by_its_own_range import the_culture_grew_something
    contamination = _metric("E. coli <10^3 CFU/mL", name="Growth",
                            reference="No significant growth")
    assert the_culture_grew_something(contamination) is False
    assert the_flag_a_metric_deserves(contamination) is False


def test_a_significant_count_is_a_finding():
    from sampling.let_each_result_be_flagged_by_its_own_range import the_culture_grew_something
    assert the_culture_grew_something(
        _metric("Escherichia coli 10^5 CFU/mL", name="Growth", reference="No growth")) is True


def test_a_result_naming_no_organism_is_left_to_the_other_readers():
    from sampling.let_each_result_be_flagged_by_its_own_range import the_culture_grew_something
    assert the_culture_grew_something(_metric("No growth", name="Organism")) is None
    assert the_culture_grew_something(_metric("O Rh positive", name="Blood group",
                                              reference="Not applicable")) is None


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_culture_growing_a_pathogen_is_flagged_normal(emr_file):
    from sampling.let_each_result_be_flagged_by_its_own_range import the_culture_grew_something
    missed = [f"{where}: {metric.get('name')} {metric.get('observed_value')!r}"
              for where, metric in _metrics(emr_file)
              if the_culture_grew_something(metric) is True and not metric.get("is_abnormal")]
    assert not missed, missed[:6]
