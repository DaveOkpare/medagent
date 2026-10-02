"""Stopping one patient's abnormal laboratory report from being another's to the decimal place."""

from sampling.redraw_the_shared_panel import (
    SHARED_BY_AT_LEAST,
    _kept_abnormal,
    _reference_bounds,
    Restated,
    _a_step_along,
    _follow_the_haemoglobin,
    _follow_the_neutrophils,
    _redraw,
    _restate_the_reports,
    _restate_throughout,
    _restated_text,
    abnormal_fingerprint,
    analyte_for,
    band_holding,
    redraw_panel,
    shared_fingerprints,
)

PATIENT = {"mrn_no": "PT1", "age": 44, "sex": "M", "medical_conditions": ["Pneumonia"]}


def metric(name: str, written: str, abnormal: bool = True) -> dict:
    return {"name": name, "observed_value": written, "is_abnormal": abnormal}


def panel(*metrics, name: str = "Full Blood Count") -> dict:
    return {"panel_name": name, "day": 1, "metrics": list(metrics)}


def visit(index: int, *panels) -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": "-3 months",
                         "diagnoses": [{"name": "Community acquired pneumonia"}]},
            "note": {"note": {"assessment": "Admitted for management."}},
            "lab_results": list(panels)}


def figure(written: str) -> float:
    return float(written.split()[0])


# ---- which results this sweep reasons about -------------------------------------------------------


def test_a_known_measurement_is_recognised_and_an_unknown_one_is_not():
    assert analyte_for("White Blood Cell Count") is not None
    assert analyte_for("Serum Ferritin") is None


def test_each_value_is_placed_in_the_band_of_its_own_clinical_class():
    """A marked leucocytosis and a mild one are different claims and keep to different bands."""
    white_cells = analyte_for("WBC")
    assert band_holding(white_cells, 18.6) == (16.0, 24.5)
    assert band_holding(white_cells, 12.8) == (11.2, 15.0)


def test_a_value_in_no_band_is_one_this_sweep_leaves_alone():
    assert band_holding(analyte_for("WBC"), 60.0) is None


def test_the_haemoglobin_bands_are_the_severities_of_anaemia():
    haemoglobin = analyte_for("Haemoglobin")
    assert band_holding(haemoglobin, 6.4) == (5.2, 7.9)
    assert band_holding(haemoglobin, 9.5) == (8.0, 10.8)
    assert band_holding(haemoglobin, 11.2) == (10.9, 11.4)


# ---- which reports count as shared ----------------------------------------------------------------


def test_three_abnormal_results_identify_a_report_and_two_do_not():
    three = panel(metric("WBC", "18.6 x10^9/L"), metric("Neutrophils", "80 %"),
                  metric("Lymphocytes", "12 %"))
    two = panel(metric("WBC", "18.6 x10^9/L"), metric("Neutrophils", "80 %"))
    assert abnormal_fingerprint(three) is not None
    assert abnormal_fingerprint(two) is None


def test_a_normal_result_is_not_part_of_a_fingerprint():
    """Normal results cluster honestly between patients, so they identify nothing."""
    mixed = panel(metric("WBC", "18.6 x10^9/L"), metric("Neutrophils", "80 %"),
                  metric("Lymphocytes", "12 %"), metric("Platelet Count", "240 x10^9/L", False))
    assert dict(abnormal_fingerprint(mixed)).keys() == {"WBC", "Neutrophils", "Lymphocytes"}


def test_a_result_that_is_not_measured_is_not_part_of_a_fingerprint():
    categorical = panel(metric("WBC", "18.6 x10^9/L"), metric("Neutrophils", "80 %"),
                        metric("Blood Culture", "Positive"))
    assert abnormal_fingerprint(categorical) is None


def _cohort(sharers: int) -> tuple:
    patients = [{"mrn_no": f"PT{number}"} for number in range(sharers)]
    emr = {f"PT{number}": [visit(1, panel(metric("WBC", "18.6 x10^9/L"),
                                          metric("Neutrophils", "80 %"),
                                          metric("Lymphocytes", "12 %")))]
           for number in range(sharers)}
    return patients, emr


def test_a_report_held_by_enough_patients_is_shared():
    assert shared_fingerprints(*_cohort(SHARED_BY_AT_LEAST))


def test_a_report_held_by_one_patient_fewer_is_not_shared():
    assert not shared_fingerprints(*_cohort(SHARED_BY_AT_LEAST - 1))


def test_one_patient_holding_a_report_many_times_does_not_make_it_shared():
    """The count is of patients, not of reports: a patient's own repeat visits are their own."""
    patients = [{"mrn_no": "PT1"}]
    repeated = [visit(index, panel(metric("WBC", "18.6 x10^9/L"), metric("Neutrophils", "80 %"),
                                   metric("Lymphocytes", "12 %")))
                for index in range(SHARED_BY_AT_LEAST + 2)]
    assert not shared_fingerprints(patients, {"PT1": repeated})


# ---- redrawing one result -------------------------------------------------------------------------


def test_a_result_is_redrawn_inside_its_own_band():
    white_cells = metric("WBC", "18.6 x10^9/L")
    _redraw(white_cells, analyte_for("WBC"), "PT1|1|FBC|WBC")
    assert 16.0 <= figure(white_cells["observed_value"]) <= 24.5


def test_a_redraw_keeps_the_unit_the_report_wrote():
    white_cells = metric("WBC", "18.6 x10^9/L")
    _redraw(white_cells, analyte_for("WBC"), "PT1|1|FBC|WBC")
    assert white_cells["observed_value"].endswith("x10^9/L")


def test_a_redraw_keeps_the_precision_the_report_wrote():
    sodium = metric("Sodium", "133 mmol/L")
    _redraw(sodium, analyte_for("Sodium"), "PT1|1|U&E|Sodium")
    assert "." not in sodium["observed_value"].split()[0]


def test_a_redraw_always_moves_the_figure():
    """A band as narrow as mild anaemia holds six figures, so a draw can land where it started."""
    haemoglobin = metric("Haemoglobin", "11.2 g/dL")
    restated = _redraw(haemoglobin, analyte_for("Haemoglobin"), "PT000287|2|Full Blood Count|Hemoglobin")
    assert restated is not None
    assert haemoglobin["observed_value"] != "11.2 g/dL"


def test_a_step_along_a_band_is_taken_from_the_figure_as_written():
    """Stepping from 11.15 reaches 11.25, and both are written to one decimal as 11.2."""
    assert round(_a_step_along(11.15, (10.9, 11.4), metric("Haemoglobin", "11.2 g/dL")), 1) == 11.3


def test_a_step_at_the_top_of_a_band_turns_back_inside_it():
    assert round(_a_step_along(11.4, (10.9, 11.4), metric("Haemoglobin", "11.4 g/dL")), 1) == 11.3


def test_the_same_report_is_redrawn_to_the_same_figure_twice():
    def once() -> str:
        white_cells = metric("WBC", "18.6 x10^9/L")
        _redraw(white_cells, analyte_for("WBC"), "PT1|1|FBC|WBC")
        return white_cells["observed_value"]

    assert once() == once()


def test_a_result_outside_every_band_is_left_alone():
    ferritin = metric("WBC", "60.0 x10^9/L")
    assert _redraw(ferritin, analyte_for("WBC"), "PT1|1|FBC|WBC") is None
    assert ferritin["observed_value"] == "60.0 x10^9/L"


# ---- what follows from a redrawn result -----------------------------------------------------------


def test_the_haematocrit_and_red_cell_count_move_with_the_haemoglobin():
    """They are scaled, so the cell indices, which are ratios of the three, read as they did."""
    report = panel(metric("Haemoglobin", "9.5 g/dL"), metric("Haematocrit", "28.5 %"),
                   metric("Red Blood Cell Count", "3.35 x10^12/L"))
    _follow_the_haemoglobin(report, 0.9)
    assert figure(report["metrics"][1]["observed_value"]) == 25.7
    assert figure(report["metrics"][2]["observed_value"]) == 3.02


def test_scaling_the_trio_together_preserves_the_cell_concentration():
    report = panel(metric("Haemoglobin", "9.5 g/dL"), metric("Haematocrit", "28.5 %"))
    before = 9.5 / 28.5
    _follow_the_haemoglobin(report, 0.9)
    after = 9.5 * 0.9 / figure(report["metrics"][1]["observed_value"])
    assert round(before, 2) == round(after, 2)


def test_the_lymphocytes_take_what_the_neutrophils_leave():
    report = panel(metric("Neutrophils", "74 %"), metric("Lymphocytes", "12 %"),
                   metric("Monocytes", "5 %"), metric("Eosinophils", "2 %"),
                   metric("Basophils", "1 %"))
    _follow_the_neutrophils(report)
    assert figure(report["metrics"][1]["observed_value"]) == 18


def test_the_differential_is_given_room_when_the_report_names_no_other_cells():
    report = panel(metric("Neutrophils", "74 %"), metric("Lymphocytes", "12 %"))
    _follow_the_neutrophils(report)
    assert figure(report["metrics"][1]["observed_value"]) == 18


def test_a_report_without_lymphocytes_leaves_the_differential_alone():
    report = panel(metric("Neutrophils", "74 %"))
    assert _follow_the_neutrophils(report) == []


def test_redrawing_a_blood_count_moves_the_whole_count_together():
    report = panel(metric("WBC", "18.6 x10^9/L"), metric("Neutrophils", "80 %"),
                   metric("Lymphocytes", "12 %"))
    changed = redraw_panel(PATIENT, visit(1, report), report)
    assert {restated.aliases[-1] for restated in changed} == {"wbc", "neutrophils", "lymphocytes"}


# ---- restating the words that quote a figure ------------------------------------------------------

WHITE_CELLS = Restated(("wbc", "white blood cell count", "leukocytosis"), "x10^9/L", "18.6", "21.4")


def test_a_figure_is_restated_where_its_own_unit_follows_it():
    assert _restated_text("a marked leukocytosis (18.6 ×10⁹/L) and pyuria",
                          [WHITE_CELLS]) == "a marked leukocytosis (21.4 ×10⁹/L) and pyuria"


def test_a_report_and_a_note_may_write_the_same_unit_differently():
    """The report says x10^9/L where the note says ×10⁹/L."""
    assert "21.4" in _restated_text("WCC 18.6 ×10⁹/L", [WHITE_CELLS])


def test_a_figure_is_restated_where_the_measurement_is_named_before_it():
    assert _restated_text("Laboratory: WBC 18.6 (elevated)",
                          [WHITE_CELLS]) == "Laboratory: WBC 21.4 (elevated)"


def test_a_measurement_named_in_the_plural_is_still_recognised():
    neutrophils = Restated(("neutrophil",), "%", "80", "84")
    assert _restated_text("neutrophils 80 %", [neutrophils]) == "neutrophils 84 %"


def test_a_percentage_belonging_to_another_measurement_is_left_alone():
    """A saturation and a differential are both written in per cent, so the unit decides nothing."""
    neutrophils = Restated(("neutrophil",), "%", "80", "84")
    assert _restated_text("oxygen saturation 80 %", [neutrophils]) == "oxygen saturation 80 %"


def test_a_figure_beyond_another_figure_is_not_taken_for_the_one_named():
    """"creatinine 486 umol/L and CD4 486 cells/uL" names one measurement and then another."""
    creatinine = Restated(("creatinine",), "umol/L", "486", "452")
    restated = _restated_text("creatinine of 486 µmol/L and CD4 486 cells/uL", [creatinine])
    assert restated == "creatinine of 452 µmol/L and CD4 486 cells/uL"


def test_a_longer_figure_sharing_the_opening_digits_is_left_alone():
    assert _restated_text("WBC 18.65 x10^9/L", [WHITE_CELLS]) == "WBC 18.65 x10^9/L"


def test_the_timelines_laboratory_highlights_are_restated():
    highlights = ["Full Blood Count: White Blood Cell Count 18.6 x10^9/L"]
    _restate_throughout(highlights, [WHITE_CELLS])
    assert highlights == ["Full Blood Count: White Blood Cell Count 21.4 x10^9/L"]


def test_the_reports_themselves_are_left_to_the_redraw():
    """The redraw has already written the report, so restating words must not touch it again."""
    event = visit(1, panel(metric("WBC", "18.6 x10^9/L")))
    assert _restate_throughout(event, [WHITE_CELLS]) == 0
    assert event["lab_results"][0]["metrics"][0]["observed_value"] == "18.6 x10^9/L"


def test_a_copy_of_a_report_is_matched_on_the_measurement_as_well_as_the_figure():
    """A creatinine of 486 is not a cell count of 486."""
    creatinine = Restated(("creatinine",), "umol/L", "486", "452")
    event = visit(1, panel(metric("Creatinine", "486 umol/L"), metric("CD4 Count", "486 cells/uL"),
                           name="Electrolytes and Renal Function"))
    assert _restate_the_reports(event, [creatinine]) == 1
    assert event["lab_results"][0]["metrics"][0]["observed_value"] == "452 umol/L"
    assert event["lab_results"][0]["metrics"][1]["observed_value"] == "486 cells/uL"


# ---- a deranged result stays deranged -------------------------------------------------------------


def ranged(name: str, written: str, reference: str) -> dict:
    return {"name": name, "observed_value": written, "reference_range": reference,
            "is_abnormal": True}


def test_a_span_and_a_ceiling_are_both_read():
    assert _reference_bounds(ranged("Potassium", "3.4 mmol/L", "3.5-5.1 mmol/L")) == (3.5, 5.1)
    assert _reference_bounds(ranged("CRP", "46 mg/L", "<5 mg/L")) == (None, 5.0)
    assert _reference_bounds(ranged("INR", "1.6", "0.8-1.2")) == (0.8, 1.2)


def test_a_result_stating_no_range_is_left_as_drawn():
    assert _kept_abnormal({"name": "WBC", "observed_value": "18.6 x10^9/L"}, 21.4, 18.6) == 21.4


def test_a_low_result_is_held_below_the_range_it_sits_under():
    """A band's edge can meet a range's edge: a hypokalaemia drawn at 3.5 would read normal."""
    potassium = ranged("Potassium", "3.4 mmol/L", "3.5-5.1 mmol/L")
    assert _kept_abnormal(potassium, 3.5, 3.4) == 3.4


def test_a_high_result_is_held_above_the_range_it_sits_over():
    neutrophils = ranged("Neutrophils", "80 %", "40-75 %")
    assert _kept_abnormal(neutrophils, 72, 80) == 76.0


def test_a_result_drawn_further_from_normal_is_left_where_it_was_drawn():
    neutrophils = ranged("Neutrophils", "80 %", "40-75 %")
    assert _kept_abnormal(neutrophils, 88, 80) == 88


def test_a_result_that_was_already_normal_is_not_pushed_out_of_range():
    """The guard holds a derangement; it does not create one."""
    lymphocytes = ranged("Lymphocytes", "30 %", "20-40 %")
    assert _kept_abnormal(lymphocytes, 32, 30) == 32


def test_a_redrawn_hypokalaemia_never_reads_normal():
    potassium = ranged("Potassium", "3.4 mmol/L", "3.5-5.1 mmol/L")
    for seed in range(40):
        settled = dict(potassium)
        _redraw(settled, analyte_for("Potassium"), f"PT{seed}|1|U&E|Potassium")
        assert figure(settled["observed_value"]) < 3.5


def test_a_redrawn_neutrophilia_never_reads_normal():
    for seed in range(40):
        settled = ranged("Neutrophils", "80 %", "40-75 %")
        _redraw(settled, analyte_for("Neutrophils"), f"PT{seed}|1|FBC|Neutrophils")
        assert figure(settled["observed_value"]) > 75
