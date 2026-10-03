"""Stopping one patient's laboratory figure from being hundreds of other patients' figure."""

from sampling.vary_the_shared_reading import (
    SHARED_BY_AT_LEAST,
    analyte_of,
    band_holding,
    factor_for,
    moved,
    shared_figures,
)

PATIENT = {"mrn_no": "PT1", "age": 54, "sex": "F", "height_cm": 160.0}


def metric(name: str, written: str, abnormal: bool = True) -> dict:
    return {"name": name, "observed_value": written, "is_abnormal": abnormal,
            "reference_range": "11.5-16.5 g/dL" if "aemoglobin" in name else ""}


def panel(*metrics, name: str = "Full Blood Count", day: int = 1) -> dict:
    return {"panel_name": name, "day": day, "metrics": list(metrics)}


def visit(index: int, *panels) -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": f"-{index} months",
                         "diagnoses": [{"name": "Anaemia"}]},
            "note": {"note": {"assessment": "Reviewed."}}, "lab_results": list(panels)}


def figure(event: dict, panel_index: int = 0, metric_index: int = 0) -> float:
    return float(event["lab_results"][panel_index]["metrics"][metric_index]["observed_value"].split()[0])


# ---- which measurements this sweep reasons about --------------------------------------------------


def test_the_five_wide_ranged_measurements_are_recognised():
    assert analyte_of("Creatinine")[0] == "creatinine"
    assert analyte_of("Haemoglobin")[0] == "haemoglobin"
    assert analyte_of("Serum Urea")[0] == "urea"
    assert analyte_of("White Blood Cell Count")[0] == "white cell count"
    assert analyte_of("CRP")[0] == "CRP"


def test_a_measurement_with_few_reportable_values_is_not_one_of_them():
    """A basophil count has to repeat: there are only a handful of figures to report."""
    assert analyte_of("Basophils") is None
    assert analyte_of("Bicarbonate") is None


# ---- the clinical classes ------------------------------------------------------------------------


def test_each_figure_is_placed_in_the_class_that_already_holds_it():
    assert band_holding("haemoglobin", 6.4) == (3.0, 7.9)
    assert band_holding("haemoglobin", 9.4) == (8.0, 10.9)
    assert band_holding("haemoglobin", 11.2) == (11.0, 11.9)
    assert band_holding("white cell count", 18.6) == (15.1, 25.0)
    assert band_holding("creatinine", 486.0) == (401.0, 700.0)


def test_a_figure_outside_every_class_is_one_this_sweep_leaves_alone():
    assert band_holding("haemoglobin", 22.0) is None


# ---- which figures are shared ---------------------------------------------------------------------


def _cohort(sharers: int) -> dict:
    return {f"PT{number}": [visit(1, panel(metric("Haemoglobin", "11.2 g/dL")))]
            for number in range(sharers)}


def test_a_figure_enough_patients_hold_is_shared():
    assert ("haemoglobin", "11.2 g/dL") in shared_figures(_cohort(SHARED_BY_AT_LEAST))


def test_a_figure_one_patient_fewer_holds_is_not_shared():
    assert shared_figures(_cohort(SHARED_BY_AT_LEAST - 1)) == {}


def test_the_threshold_is_where_the_viewers_own_rule_on_copied_reports_fires():
    import clinical_rules as rules

    assert SHARED_BY_AT_LEAST == rules.ABNORMAL_COPY_MIN_PATIENTS


def test_a_normal_figure_is_never_counted_as_shared():
    """Normal results cluster honestly; it is the abnormal ones repeating that is a tell."""
    emr = {f"PT{n}": [visit(1, panel(metric("Haemoglobin", "13.2 g/dL", abnormal=False)))]
           for n in range(20)}
    assert shared_figures(emr) == {}


def test_one_patient_holding_a_figure_many_times_does_not_make_it_shared():
    repeated = [visit(index, panel(metric("Haemoglobin", "11.2 g/dL"))) for index in range(20)]
    assert shared_figures({"PT1": repeated}) == {}


# ---- the factor ----------------------------------------------------------------------------------


def test_the_factor_keeps_the_figure_inside_its_own_class():
    found = factor_for("PT1", "haemoglobin", metric("Haemoglobin", "11.2 g/dL"))
    assert 11.0 <= 11.2 * found <= 11.9


def test_a_figure_in_no_class_yields_no_factor():
    assert factor_for("PT1", "haemoglobin", metric("Haemoglobin", "22.0 g/dL")) is None


def test_a_figure_written_per_litre_is_read_in_the_unit_the_classes_use():
    """220 g/L is 22.0 g/dL, and 112 g/L is 11.2, which is where the classes are written."""
    assert factor_for("PT1", "haemoglobin", metric("Haemoglobin", "112 g/L")) is not None
    assert factor_for("PT1", "haemoglobin", metric("Haemoglobin", "220 g/L")) is None


def test_two_patients_are_given_different_factors():
    one = factor_for("PT1", "haemoglobin", metric("Haemoglobin", "11.2 g/dL"))
    other = factor_for("PT2", "haemoglobin", metric("Haemoglobin", "11.2 g/dL"))
    assert one != other


def test_the_same_patient_is_given_the_same_factor_twice():
    assert (factor_for("PT1", "urea", metric("Urea", "12.0 mmol/L"))
            == factor_for("PT1", "urea", metric("Urea", "12.0 mmol/L")))


# ---- moving a record ------------------------------------------------------------------------------

SHARED = {("haemoglobin", "11.2 g/dL"): 120}


def test_a_record_holding_a_shared_figure_is_moved():
    events = [visit(1, panel(metric("Haemoglobin", "11.2 g/dL")))]
    assert moved("PT1", PATIENT, events, SHARED)
    assert figure(events[0]) != 11.2


def test_a_record_holding_no_shared_figure_is_left_alone():
    events = [visit(1, panel(metric("Haemoglobin", "9.9 g/dL")))]
    assert moved("PT1", PATIENT, events, SHARED) == []
    assert figure(events[0]) == 9.9


def test_the_moved_figure_stays_in_its_own_clinical_class():
    events = [visit(1, panel(metric("Haemoglobin", "11.2 g/dL")))]
    moved("PT1", PATIENT, events, SHARED)
    assert 11.0 <= figure(events[0]) <= 11.9


def test_a_records_whole_trajectory_keeps_its_shape():
    """One factor serves the record, so a haemoglobin that was rising still rises by its own steps."""
    events = [visit(1, panel(metric("Haemoglobin", "11.2 g/dL"))),
              visit(2, panel(metric("Haemoglobin", "11.5 g/dL"))),
              visit(3, panel(metric("Haemoglobin", "11.8 g/dL")))]
    moved("PT1", PATIENT, events, SHARED)
    settled = [figure(event) for event in events]
    assert settled == sorted(settled)


def test_a_reading_the_factor_would_carry_out_of_its_class_is_held_in_it():
    """A factor drawn for a mild anaemia must not read a severe one as moderate."""
    events = [visit(1, panel(metric("Haemoglobin", "11.2 g/dL"))),
              visit(2, panel(metric("Haemoglobin", "6.4 g/dL")))]
    moved("PT1", PATIENT, events, SHARED)
    assert 3.0 <= figure(events[1]) <= 7.9


def test_a_reading_is_never_carried_across_its_own_reference_range():
    events = [visit(1, panel(metric("Haemoglobin", "11.2 g/dL")))]
    moved("PT1", PATIENT, events, SHARED)
    assert figure(events[0]) < 11.5


def test_the_haematocrit_and_red_cell_count_move_with_the_haemoglobin():
    report = panel(metric("Haemoglobin", "11.2 g/dL"), metric("Haematocrit", "33.6 %"),
                   metric("Red Blood Cell Count", "4.0 x10^12/L"))
    events = [visit(1, report)]
    moved("PT1", PATIENT, events, SHARED)
    ratio = figure(events[0]) / 11.2
    assert figure(events[0], metric_index=1) == round(33.6 * ratio, 1)


def test_the_cell_concentration_reads_exactly_as_it_did():
    """Scaling the trio together is what leaves the indices, each a ratio of them, untouched."""
    report = panel(metric("Haemoglobin", "11.2 g/dL"), metric("Haematocrit", "33.6 %"))
    events = [visit(1, report)]
    moved("PT1", PATIENT, events, SHARED)
    before = round(11.2 / 33.6, 3)
    after = round(figure(events[0]) / figure(events[0], metric_index=1), 3)
    assert abs(before - after) <= 0.002


def test_a_record_is_moved_the_same_way_twice():
    def once() -> float:
        events = [visit(1, panel(metric("Haemoglobin", "11.2 g/dL")))]
        moved("PT1", PATIENT, events, SHARED)
        return figure(events[0])

    assert once() == once()


def test_the_haematocrit_is_derived_from_the_concentration_the_panel_states():
    """Deriving it, rather than scaling it, is what keeps the panel true to itself."""
    report = panel(metric("Haemoglobin", "11.2 g/dL"), metric("Haematocrit", "33.6 %"),
                   metric("Mean Cell Haemoglobin Concentration", "33.3 g/dL"))
    events = [visit(1, report)]
    moved("PT1", PATIENT, events, SHARED)
    settled = figure(events[0])
    assert figure(events[0], metric_index=1) == round(settled * 100.0 / 33.3, 1)


def test_the_red_cell_count_is_derived_from_the_cell_haemoglobin_the_panel_states():
    report = panel(metric("Haemoglobin", "11.2 g/dL"),
                   metric("Red Blood Cell Count", "4.0 x10^12/L"),
                   metric("Mean Cell Haemoglobin", "28.0 pg"))
    events = [visit(1, report)]
    moved("PT1", PATIENT, events, SHARED)
    settled = figure(events[0])
    assert figure(events[0], metric_index=1) == round(settled * 10.0 / 28.0, 1)


def test_a_panel_stating_no_indices_falls_back_to_scaling():
    report = panel(metric("Haemoglobin", "11.2 g/dL"), metric("Haematocrit", "33.6 %"))
    events = [visit(1, report)]
    moved("PT1", PATIENT, events, SHARED)
    assert figure(events[0], metric_index=1) == round(33.6 * figure(events[0]) / 11.2, 1)


def test_a_haemoglobin_written_per_litre_derives_a_haematocrit_in_per_cent():
    """141 g/L is 14.1 g/dL, and deriving from the larger figure wrote a haematocrit of 400%."""
    report = panel({"name": "Haemoglobin", "observed_value": "141 g/L", "is_abnormal": True,
                    "reference_range": "115-165 g/L"},
                   metric("Haematocrit", "42.0 %"),
                   metric("Mean Cell Haemoglobin Concentration", "35 g/dL"))
    events = [visit(1, report)]
    moved("PT1", PATIENT, events, {("haemoglobin", "141 g/L"): 30})
    assert 20.0 <= figure(events[0], metric_index=1) <= 60.0


def test_an_index_outside_what_a_cell_can_hold_derives_nothing():
    """A concentration of 22 g/dL is not a figure to put a haematocrit at."""
    report = panel(metric("Haemoglobin", "11.2 g/dL"), metric("Haematocrit", "33.6 %"),
                   metric("Mean Cell Haemoglobin Concentration", "22 g/dL"))
    events = [visit(1, report)]
    moved("PT1", PATIENT, events, SHARED)
    assert figure(events[0], metric_index=1) == round(33.6 * figure(events[0]) / 11.2, 1)
