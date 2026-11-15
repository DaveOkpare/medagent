"""A report's own numbers hold together.

Covers `let_a_panel_agree_with_its_own_arithmetic`: the non-HDL cholesterol is the total less the HDL,
a count-form differential adds to its white cell count, a haematocrit is not written in litres per
litre, a one-parameter blood count is a haemoglobin, and no report repeats an earlier one of its visit.
"""

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from data.emr_refinement_seeds import canonical_panel
from sampling.audit_clinical_correlation import failing_relationships
from sampling.let_a_panel_agree_with_its_own_arithmetic import (
    EMR_FILES, a_creatinine_alone, a_haemoglobin_alone, settled, the_hdl_left_room_for_the_ldl,
    the_differential_settled, the_haematocrit_unit_settled, the_lipid_panel_settled,
    the_prose_restated)

THE_CHARTS = {cohort: read(DATA_DIR / name) for cohort, name in EMR_FILES.items()}


def _metric(name, written, reference="", abnormal=False):
    return {"name": name, "observed_value": written, "reference_range": reference, "is_abnormal": abnormal}


def _panels(cohort):
    for mrn, visits in THE_CHARTS[cohort].items():
        for visit in visits:
            for panel in visit.get("lab_results") or []:
                yield mrn, visit, panel


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_report_contradicts_its_own_arithmetic(cohort):
    broken = [(mrn, visit["metadata"]["event_index"], says)
              for mrn, visit, panel in _panels(cohort)
              for says in failing_relationships(canonical_panel(panel["panel_name"]),
                                                panel.get("metrics") or [])]
    assert broken == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_blood_count_of_one_parameter_is_called_a_full_one(cohort):
    thin = [(mrn, visit["metadata"]["event_index"]) for mrn, visit, panel in _panels(cohort)
            if canonical_panel(panel["panel_name"]) == "Full Blood Count"
            and len(panel.get("metrics") or []) == 1]
    assert thin == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_pass_has_nothing_left_to_do(cohort):
    visits = [visit for held in THE_CHARTS[cohort].values() for visit in copy.deepcopy(held)]
    assert dict(settled(visits)) == {}


def test_a_non_hdl_is_written_again_from_the_total_and_the_hdl():
    metrics = [_metric("Total cholesterol", "6.5 mmol/L"), _metric("HDL cholesterol", "0.5 mmol/L"),
               _metric("Non-HDL Cholesterol", "5.6 mmol/L", "<3.4 mmol/L", True)]
    was, now, _ = the_lipid_panel_settled(metrics)
    assert (was, now) == ("5.6 mmol/L", "6.0 mmol/L")


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_ldl_exceeds_the_non_hdl_it_is_part_of(cohort):
    from data.lab_panels import parameter_named
    from data.lab_values import reading
    over = []
    for mrn, visit, panel in _panels(cohort):
        if canonical_panel(panel["panel_name"]) != "Fasting Lipid Profile":
            continue
        held = {}
        for metric in panel["metrics"]:
            held.setdefault(parameter_named(metric["name"], "Fasting Lipid Profile"), reading(metric["observed_value"]))
        ldl, non_hdl = held.get("Low-Density Lipoprotein Cholesterol"), held.get("Non-HDL Cholesterol")
        if ldl is not None and non_hdl is not None and ldl > non_hdl + 0.05:
            over.append((mrn, visit["metadata"]["event_index"]))
    assert over == []


def _lipids(total, ldl, hdl, fats, non_hdl):
    return [_metric("Total cholesterol", f"{total} mmol/L"), _metric("LDL cholesterol", f"{ldl} mmol/L"),
            _metric("HDL cholesterol", f"{hdl} mmol/L"), _metric("Triglycerides", f"{fats} mmol/L"),
            _metric("Non-HDL Cholesterol", f"{non_hdl} mmol/L")]


def test_an_hdl_too_high_for_its_ldl_is_written_again_and_the_non_hdl_follows():
    metrics = _lipids(6.1, 4.4, 1.8, 2.8, 4.3)
    was_hdl, now_hdl, was_non, now_non = the_hdl_left_room_for_the_ldl(metrics)
    assert (was_hdl, was_non) == ("1.8 mmol/L", "4.3 mmol/L")
    assert float(now_non.split()[0]) >= 4.4


def test_an_hdl_is_never_written_below_a_plausible_floor():
    metrics = _lipids(6.1, 5.6, 2.0, 6.8, 4.1)
    new_hdl = float(the_hdl_left_room_for_the_ldl(metrics)[1].split()[0])
    assert 0.3 <= new_hdl <= 0.5


def test_a_panel_whose_ldl_fits_is_left_alone():
    assert the_hdl_left_room_for_the_ldl(_lipids(5.9, 3.0, 1.1, 1.5, 4.8)) is None


def test_a_non_hdl_that_agrees_is_left_alone():
    metrics = [_metric("Total cholesterol", "5.9 mmol/L"), _metric("HDL cholesterol", "1.1 mmol/L"),
               _metric("Non-HDL Cholesterol", "4.8 mmol/L")]
    assert the_lipid_panel_settled(metrics) is None


def test_milligram_lipids_keep_their_whole_numbers():
    metrics = [_metric("Total cholesterol", "190 mg/dL"), _metric("HDL cholesterol", "49 mg/dL"),
               _metric("Non-HDL Cholesterol", "120 mg/dL")]
    assert the_lipid_panel_settled(metrics)[1] == "141 mg/dL"


def test_counts_that_overshoot_the_white_cell_count_become_its_shares():
    metrics = [_metric("White Blood Cell Count", "7.1 x10^9/L"), _metric("Neutrophils", "5.34 x10^9/L"),
               _metric("Lymphocytes", "2.67 x10^9/L"), _metric("Monocytes", "0.45 x10^9/L"),
               _metric("Eosinophils", "0.27 x10^9/L"), _metric("Basophils", "0.18 x10^9/L")]
    moved = the_differential_settled(metrics)
    assert [word for word, _, _ in moved] == ["neutrophil", "lymphocyte", "monocyte", "eosinophil",
                                              "basophil"]
    total = sum(float(metric["observed_value"].split()[0]) for metric in metrics[1:])
    assert abs(total - 7.1) < 0.1
    assert metrics[1]["observed_value"].endswith("x10^9/L")


def test_a_count_naming_blasts_is_left_to_a_reader():
    metrics = [_metric("White Blood Cell Count", "48 x10^9/L"), _metric("Neutrophils", "10 x10^9/L"),
               _metric("Lymphocytes", "5 x10^9/L"), _metric("Monocytes", "1 x10^9/L"),
               _metric("Eosinophils", "0.5 x10^9/L"), _metric("Basophils", "0.1 x10^9/L"),
               _metric("Blasts", "62 %")]
    assert the_differential_settled(metrics) == []


def test_a_haematocrit_written_in_litres_per_litre_but_numbered_as_a_percentage_is_a_percentage():
    metrics = [_metric("Haematocrit", "45.4 L/L")]
    assert the_haematocrit_unit_settled(metrics)
    assert metrics[0]["observed_value"] == "45.4 %"


def test_a_haematocrit_that_is_a_real_fraction_is_left_alone():
    metrics = [_metric("Haematocrit", "0.45 L/L")]
    assert not the_haematocrit_unit_settled(metrics)


def test_a_blood_count_of_one_haemoglobin_is_a_haemoglobin():
    panel = {"panel_name": "Full Blood Count", "metrics": [_metric("Hemoglobin", "13.9 g/dL")]}
    assert a_haemoglobin_alone(panel)
    assert panel["panel_name"] == "Haemoglobin"


def test_a_renal_panel_of_one_creatinine_is_a_renal_function():
    panel = {"panel_name": "Renal Function Panel", "metrics": [_metric("Serum Creatinine", "1.0 mg/dL")]}
    assert a_creatinine_alone(panel)
    assert panel["panel_name"] == "Renal Function"


def test_the_haematocrit_range_is_written_in_the_unit_its_value_now_is():
    metrics = [_metric("Haematocrit", "45.4 L/L", "36-46 L/L")]
    assert the_haematocrit_unit_settled(metrics)
    assert (metrics[0]["observed_value"], metrics[0]["reference_range"]) == ("45.4 %", "36-46 %")


def test_a_quoted_count_is_restated_where_it_is_quoted_once():
    visit = {"note": {"objective": "Neutrophils 5.34 x10^9/L and lymphocytes 2.67 x10^9/L."}}
    assert the_prose_restated(visit, [("neutrophil", "5.34 x10^9/L", "4.26 x10^9/L")]) == 1
    assert "Neutrophils 4.26" in visit["note"]["objective"]
    assert "lymphocytes 2.67" in visit["note"]["objective"]
