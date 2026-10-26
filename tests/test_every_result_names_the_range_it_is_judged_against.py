"""Giving a laboratory result the reference range it is judged against.

A flag is a reading of a value against a range, so eighteen hundred and fifty-two results judged
against "Not stated", "Not applicable", a bare dash, "N/A" or "Positive/Negative" could not be read
at all. Each range here comes from the record that needed it: the analyte's own range in another of
that patient's panels, or the corpus's where it agrees with itself about it, or the plain fact that
a sensitivity and a blood group have no normal value.

Nothing is borrowed across a unit, across the kind of question being asked, or over the top of the
flag the result already carries.
"""

import json
import pathlib
from collections import Counter

import pytest

from sampling.let_every_result_name_the_range_it_is_judged_against import (
    AS_THE_ANALYTE_IS_NAMED,
    AS_THE_RESULT_SHOULD_READ,
    IT_HAS_NO_NORMAL_VALUE,
    NOBODY_WROTE_ONE_DOWN,
    NO_NORMAL_VALUE_EXISTS,
    THE_COHORT_AGREES_ENOUGH,
    _it_contradicts_the_flag_already_set,
    it_answers_the_same_kind_of_question,
    it_names_no_range,
    the_analyte_of,
    the_band_of,
    the_measure_of,
    the_range_agreed_on,
    the_range_for,
    the_range_the_flag_answers_to,
    the_specimen_of,
    they_are_the_same_band,
    the_ranges_printed_in,
    the_unit_of,
    they_are_reported_in_one_unit,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = ("emr.json", "emr_eval.json")


def _metric(value, name="Creatinine", reference="Not stated", abnormal=False):
    return {"name": name, "observed_value": value, "reference_range": reference,
            "is_abnormal": abnormal}


def _visit(*metrics, panel="Renal Panel"):
    return {"metadata": {"event_index": 1},
            "lab_results": [{"panel_name": panel, "metrics": list(metrics)}]}


def _measured(metric, panel="Renal Panel"):
    return (the_measure_of({"panel_name": panel}, metric), metric)


def _metrics(emr_file):
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    for mrn, encounters in emr.items():
        for encounter in encounters:
            for panel in encounter.get("lab_results") or ():
                for metric in panel.get("metrics") or ():
                    yield f"{mrn} E{encounter['metadata']['event_index']}", metric


@pytest.mark.parametrize("placeholder", ["Not stated", "Not applicable", "N/A", "n/a", "-", "",
                                          "Positive/Negative", "Positive or Negative", "Pending",
                                          "  NOT STATED  "])
def test_a_placeholder_names_no_range(placeholder):
    assert it_names_no_range(placeholder)


@pytest.mark.parametrize("reference", ["None", "Nil", "Negative", "0.6-1.3 mg/dL", "<5 mg/L",
                                        "No growth", "None seen"])
def test_a_range_a_reader_can_use_is_not_a_placeholder(reference):
    assert not it_names_no_range(reference)


def test_an_analyte_is_read_under_the_name_the_corpus_knows_it_by():
    assert the_analyte_of({"name": "K⁺"}) == "potassium"
    assert the_analyte_of({"name": "  Hct "}) == "haematocrit"
    assert the_analyte_of({"name": "Creatinine"}) == "creatinine"


def test_every_spelling_written_down_maps_to_a_different_name():
    for said, instead in AS_THE_ANALYTE_IS_NAMED.items():
        assert said != instead and instead == instead.strip().lower(), said


@pytest.mark.parametrize("stated, unit", [
    ("110 umol/L", "umol/l"), ("0.6-1.2 mg/dL", "mg/dl"), ("7.38", ""), ("Negative", ""),
    ("95-100 %", "%"), ("70-140 mg/dL (fasting <100 mg/dL)", "mg/dl"), ("2", ""),
])
def test_the_unit_a_figure_is_reported_in(stated, unit):
    assert the_unit_of(stated) == unit


def test_a_range_in_another_unit_is_never_borrowed():
    assert not they_are_reported_in_one_unit("110 umol/L", "0.6-1.2 mg/dL")
    assert they_are_reported_in_one_unit("110 umol/L", "60-110 umol/L")


def test_a_range_stating_no_unit_may_still_be_borrowed():
    assert they_are_reported_in_one_unit("0.9 mg/dL", "0.6-1.3")
    assert they_are_reported_in_one_unit("Negative", "None seen")


def test_a_measured_result_is_not_judged_against_a_word():
    """A urine glucose is negative or it is not; a blood glucose is eighty-one mg/dL."""
    assert not it_answers_the_same_kind_of_question("81 mg/dL", "Negative")
    assert not it_answers_the_same_kind_of_question("Negative", "70-99 mg/dL")
    assert it_answers_the_same_kind_of_question("81 mg/dL", "70-99 mg/dL")
    assert it_answers_the_same_kind_of_question("Negative", "Negative")


@pytest.mark.parametrize("reference, band", [
    ("0.6-1.3 mg/dL", ("span", 0.6, 1.3)),
    ("0.6‑1.3 mg/dL", ("span", 0.6, 1.3)),
    ("<5 mg/L", ("bound", "<", 5.0)),
    ("2", ("figures", "2")),
    ("Negative", ("words", "negative")),
])
def test_the_band_a_range_states(reference, band):
    assert the_band_of(reference) == band


def test_two_spellings_of_one_band_are_one_band():
    assert the_band_of("135-145 mmol/L") == the_band_of("135–145 mmol/L")


def test_a_range_the_record_agrees_on_is_borrowed():
    printed = Counter({"135-145 mmol/L": 9, "135–145 mmol/L": 1})
    assert the_range_agreed_on("138 mmol/L", printed) == "135-145 mmol/L"


def test_a_range_the_record_does_not_agree_on_is_not_borrowed():
    printed = Counter({"12.0-16.0 g/dL": 5, "13.5-17.5 g/dL": 5})
    assert the_range_agreed_on("14.0 g/dL", printed) is None


def test_a_bare_number_is_not_a_range():
    """Nineteen "Units issued" carry a range of "2", which is a count that leaked into it."""
    assert the_range_agreed_on("2", Counter({"2": 10})) is None


def test_the_spelling_that_names_the_results_own_unit_is_preferred():
    printed = Counter({"0.6-1.3": 7, "0.6-1.3 mg/dL": 3})
    assert the_range_agreed_on("0.9 mg/dL", printed) == "0.6-1.3 mg/dL"


def test_an_analyte_with_no_normal_value_says_so():
    for analyte in ("Sensitive to", "Sensitivity", "Susceptibility", "ABO/Rh group", "Rh D",
                    "Blood group", "Units issued", "Units cross-matched", "HER2"):
        assert IT_HAS_NO_NORMAL_VALUE.search(analyte.lower()), analyte
        assert the_range_for(_measured(_metric("x", name=analyte)), {}, {}) \
            == NO_NORMAL_VALUE_EXISTS


def test_an_analyte_that_does_have_a_normal_value_is_not_called_not_applicable():
    for analyte in ("Creatinine", "Haemoglobin", "Protein", "Organism", "Lactate"):
        assert not IT_HAS_NO_NORMAL_VALUE.search(analyte.lower()), analyte


def test_the_patients_own_range_is_preferred_to_the_corpus():
    mine = {"blood|creatinine": Counter({"53-106 umol/L": 4})}
    theirs = {"blood|creatinine": Counter({"60-110 umol/L": 400})}
    assert the_range_for(_measured(_metric("80 umol/L")), mine, theirs) == "53-106 umol/L"


def test_the_corpus_is_asked_where_the_patient_states_nothing():
    theirs = {"blood|creatinine": Counter({"60-110 umol/L": 400})}
    assert the_range_for(_measured(_metric("80 umol/L")), {}, theirs) == "60-110 umol/L"


def test_a_written_report_borrows_no_range_from_another_patient():
    theirs = {"blood|report": Counter({"Clear lungs": 40})}
    assert the_range_for(_measured(_metric("Patchy opacity", name="Report")), {}, theirs) is None


def test_nothing_is_written_where_the_record_states_no_range():
    assert the_range_for(_measured(_metric("80 umol/L")), {}, {}) is None


def test_a_range_the_flag_disagrees_with_is_not_written():
    normal = _metric("3.6 mg/dL", abnormal=False)
    assert _it_contradicts_the_flag_already_set(normal, "0.6-1.3 mg/dL")
    abnormal = _metric("3.6 mg/dL", abnormal=True)
    assert not _it_contradicts_the_flag_already_set(abnormal, "0.6-1.3 mg/dL")


def test_a_range_nothing_can_be_read_from_does_not_contradict_a_flag():
    assert not _it_contradicts_the_flag_already_set(_metric("Negative"), "Not applicable")


def test_the_ranges_a_record_prints_skip_its_placeholders():
    printed = the_ranges_printed_in([_visit(_metric("80 umol/L", reference="53-106 umol/L"),
                                            _metric("90 umol/L", reference="Not stated"))])
    assert printed == {"blood|creatinine": Counter({"53-106 umol/L": 1})}


def test_the_agreement_threshold_is_the_one_the_pass_reads():
    assert 0.5 < THE_COHORT_AGREES_ENOUGH <= 1.0


@pytest.mark.parametrize("emr_file", COHORTS)
def test_every_result_says_one_of_three_things_about_its_range(emr_file):
    odd = [f"{where}: {metric.get('name')} judged against {metric.get('reference_range')!r}"
           for where, metric in _metrics(emr_file)
           if it_names_no_range(metric.get("reference_range"))
           and str(metric.get("reference_range") or "").strip()
           not in (NO_NORMAL_VALUE_EXISTS, NOBODY_WROTE_ONE_DOWN)]
    assert not odd, odd[:8]


@pytest.mark.parametrize("emr_file", COHORTS)
def test_only_an_analyte_with_no_normal_value_is_called_not_applicable(emr_file):
    wrong = [f"{where}: {metric.get('name')}" for where, metric in _metrics(emr_file)
             if str(metric.get("reference_range") or "").strip() == NO_NORMAL_VALUE_EXISTS
             and not IT_HAS_NO_NORMAL_VALUE.search(the_analyte_of(metric))]
    assert not wrong, wrong[:8]


@pytest.mark.parametrize("panel, specimen", [
    ("Arterial Blood Gas", "gas"), ("ABG", "gas"), ("Urinalysis (Dipstick)", "urine"),
    ("Urine Culture and Sensitivity", "urine"),
    ("Cerebrospinal Fluid Analysis", "cerebrospinal fluid"), ("CSF Analysis", "cerebrospinal fluid"),
    ("Stool Microscopy", "stool"), ("Ascitic Fluid Analysis", "body fluid"),
    ("Full Blood Count", "blood"), ("Serum Ketones", "blood"), ("Blood Ketones", "blood"),
])
def test_the_specimen_a_panel_names(panel, specimen):
    assert the_specimen_of({"panel_name": panel}) == specimen


def test_the_specimen_is_part_of_what_a_result_measures():
    """A pH is 7.35 to 7.45 in arterial blood and 5.0 to 8.0 in urine."""
    gas = the_measure_of({"panel_name": "Arterial Blood Gas"}, {"name": "pH"})
    urine = the_measure_of({"panel_name": "Urinalysis (Dipstick)"}, {"name": "pH"})
    assert gas != urine


def test_a_urine_band_is_never_borrowed_for_an_arterial_ph():
    printed = {the_measure_of({"panel_name": "Urinalysis"}, {"name": "pH"}):
               Counter({"5.0-8.0": 1000})}
    arterial = _measured(_metric("7.30", name="pH"), panel="Arterial Blood Gas")
    assert the_range_for(arterial, {}, printed) is None


def test_the_band_the_flag_answers_to_is_taken_where_one_exists():
    """A white cell count of 11.5 flagged normal is a child's, and that band is printed."""
    printed = Counter({"4.0-11.0 x10^9/L": 400, "5-15 x10^9/L": 9})
    child = _metric("11.5 x10^9/L", name="White cell count", abnormal=False)
    assert the_range_the_flag_answers_to(child, printed) == "5-15 x10^9/L"


def test_a_band_without_an_explicit_unit_never_answers_for_the_flag():
    """A unit-less "3.9-7.8" is millimoles, and a glucose of 92 mg/dL is not in it."""
    printed = Counter({"3.9-7.8": 100})
    assert the_range_the_flag_answers_to(_metric("92 mg/dL", name="Glucose"), printed) is None


def test_no_band_answers_for_a_flag_nothing_supports():
    printed = Counter({"4.0-11.0 x10^9/L": 400})
    adrift = _metric("13.8 x10^9/L", name="White cell count", abnormal=False)
    assert the_range_the_flag_answers_to(adrift, printed) is None


def test_each_misfiled_result_is_replaced_by_a_different_one():
    for mrn, rows in AS_THE_RESULT_SHOULD_READ.items():
        for event, analyte, was, value, reference in rows:
            assert was != value and isinstance(event, int) and analyte, mrn
            assert not any(character.isdigit() for character in value), f"{mrn}: {value}"


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_result_is_judged_against_a_range_its_own_flag_denies(emr_file):
    adrift = [f"{where}: {metric.get('name')} {metric.get('observed_value')!r} against "
              f"{metric.get('reference_range')!r} flagged {metric.get('is_abnormal')}"
              for where, metric in _metrics(emr_file)
              if _it_contradicts_the_flag_already_set(metric, str(metric.get("reference_range")))]
    assert not adrift, adrift[:6]


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_dipstick_result_is_judged_against_another_specimens_range(emr_file):
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    mismatched = []
    for mrn, encounters in emr.items():
        for encounter in encounters:
            for panel in encounter.get("lab_results") or ():
                specimen = the_specimen_of(panel)
                for metric in panel.get("metrics") or ():
                    analyte = the_analyte_of(metric)
                    reference = str(metric.get("reference_range") or "")
                    figures = any(character.isdigit() for character in reference)
                    if analyte == "glucose" and specimen == "urine" and figures:
                        mismatched.append(f"{mrn}: urine glucose against {reference!r}")
                    if analyte == "ph" and specimen == "gas" and reference.startswith(("5.0", "4.5",
                                                                                       "5-")):
                        mismatched.append(f"{mrn}: arterial pH against {reference!r}")
    assert not mismatched, mismatched[:6]


@pytest.mark.parametrize("emr_file", COHORTS)
def test_the_pass_has_settled(emr_file):
    """No result still carries a placeholder the record itself could replace."""
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    in_the_corpus = the_ranges_printed_in([encounter for encounters in emr.values()
                                           for encounter in encounters])
    unsettled = []
    for mrn, encounters in emr.items():
        in_this_record = the_ranges_printed_in(encounters)
        for encounter in encounters:
            for panel in encounter.get("lab_results") or ():
                for metric in panel.get("metrics") or ():
                    if not it_names_no_range(metric.get("reference_range")):
                        continue
                    measured = (the_measure_of(panel, metric), metric)
                    reference = the_range_for(measured, in_this_record, in_the_corpus)
                    if reference is None:
                        continue
                    if str(metric.get("reference_range") or "").strip() != reference:
                        unsettled.append(f"{mrn}: {metric.get('name')} -> {reference}")
    assert not unsettled, unsettled[:8]


def test_two_bands_a_step_apart_are_one_band():
    """A potassium of 3.5-5.1 and one of 3.5-5.0 are the same range, reported a step apart."""
    assert they_are_the_same_band(the_band_of("3.5-5.1 mmol/L"), the_band_of("3.5-5.0 mmol/L"))
    assert they_are_the_same_band(the_band_of("98-106 mmol/L"), the_band_of("98-107 mmol/L"))
    assert they_are_the_same_band(the_band_of("<5 mg/L"), the_band_of("<6 mg/L"))


def test_two_bands_further_apart_than_a_step_are_two_bands():
    assert not they_are_the_same_band(the_band_of("150-400 x10^9/L"),
                                      the_band_of("150-450 x10^9/L"))
    assert not they_are_the_same_band(the_band_of("12.0-16.0 g/dL"),
                                      the_band_of("13.5-17.5 g/dL"))
    assert not they_are_the_same_band(the_band_of("3.5-5.0"), the_band_of("3.5-5.2"))


def test_a_bound_and_a_span_are_never_one_band():
    assert not they_are_the_same_band(the_band_of("<2.0 mmol/L"), the_band_of("0.5-2.0 mmol/L"))


def test_a_word_band_is_compared_as_it_is_written():
    assert they_are_the_same_band(the_band_of("Negative"), the_band_of("negative"))
    assert not they_are_the_same_band(the_band_of("Negative"), the_band_of("No growth"))


def test_a_range_the_corpus_agrees_on_only_a_step_apart_is_borrowed():
    printed = Counter({"3.5-5.1 mmol/L": 64, "3.5-5.0 mmol/L": 35})
    assert the_range_agreed_on("4.1 mmol/L", printed) == "3.5-5.1 mmol/L"


def test_a_range_the_corpus_splits_between_two_real_bands_is_not_borrowed():
    printed = Counter({"150-400 x10^9/L": 64, "150-450 x10^9/L": 36})
    assert the_range_agreed_on("250 x10^9/L", printed) is None
