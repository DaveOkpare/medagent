"""Giving a bleed and a sepsis the blood count the diagnosis demands."""

from sampling.match_the_count_to_the_diagnosis import (
    AFTER_A_BLEED,
    IN_SEPSIS,
    bled,
    says_a_bleed,
    says_sepsis,
    septic,
)

PATIENT = {"mrn_no": "PT1", "age": 44, "sex": "M", "medical_conditions": ["Peptic ulcer disease"]}


def visit(index: int, diagnosis: str, panels: list) -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": "-3 months",
                         "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {"assessment": "Admitted for management."}}, "lab_results": panels}


def panel(day, *metrics) -> dict:
    return {"panel_name": "Full Blood Count", "day": day,
            "metrics": [{"name": name, "observed_value": written} for name, written in metrics]}


def reading(event: dict, panel_index: int = 0, metric_index: int = 0) -> float:
    written = event["lab_results"][panel_index]["metrics"][metric_index]["observed_value"]
    return float(written.split()[0].replace(",", ""))


# ---- which diagnoses assert a deranged count ------------------------------------------------------


def test_a_bleeding_ulcer_asserts_a_bleed():
    assert says_a_bleed(["Bleeding peptic ulcer"])
    assert says_a_bleed(["Incomplete miscarriage with haemorrhage"])


def test_a_diagnosis_coded_without_haemorrhage_is_not_a_bleed():
    """ICD-10 codes peptic ulcer both ways, and the negated form is the commoner one."""
    assert not says_a_bleed(["Chronic peptic ulcer disease, unspecified site, "
                             "without hemorrhage or perforation"])


def test_a_bleed_inside_the_skull_is_not_counted():
    """The cranium is a closed space: that bleed kills without touching the haemoglobin."""
    assert not says_a_bleed(["Spontaneous intracerebral haemorrhage"])
    assert not says_a_bleed(["Subarachnoid haemorrhage"])


def test_a_bleed_beside_a_negated_one_still_counts():
    assert says_a_bleed(["Peptic ulcer, site unspecified, without hemorrhage", "Variceal bleed"])


def test_sepsis_is_read_in_its_several_spellings():
    assert says_sepsis(["Sepsis without an identified source"])
    assert says_sepsis(["Septic shock"])
    assert says_sepsis(["Septicaemia"])
    assert not says_sepsis(["Septic arthritis of the left knee"])


# ---- dropping the haemoglobin of a bleed ----------------------------------------------------------


def test_a_bleed_presenting_with_a_normal_haemoglobin_is_redrawn_into_its_band():
    events = [visit(1, "Bleeding peptic ulcer", [panel(None, ("Hemoglobin", "12.4 g/dL"))])]
    assert bled(PATIENT, events) == 1
    assert AFTER_A_BLEED[0] <= reading(events[0]) <= AFTER_A_BLEED[1]


def test_a_bleed_already_anaemic_is_left_alone():
    events = [visit(1, "Bleeding peptic ulcer", [panel(None, ("Hemoglobin", "7.1 g/dL"))])]
    assert bled(PATIENT, events) == 0
    assert reading(events[0]) == 7.1


def test_a_haemoglobin_of_exactly_eleven_is_redrawn():
    """Eleven is the bottom of the normal range, so it still contradicts the bleed."""
    events = [visit(1, "Bleeding peptic ulcer", [panel(None, ("Hemoglobin", "11.0 g/dL"))])]
    assert bled(PATIENT, events) == 1


def test_an_intracranial_bleed_keeps_its_normal_haemoglobin():
    events = [visit(1, "Subarachnoid haemorrhage", [panel(1, ("Hemoglobin", "13.1 g/dL"))])]
    assert bled(PATIENT, events) == 0
    assert reading(events[0]) == 13.1


def test_the_haematocrit_follows_the_redrawn_haemoglobin():
    events = [visit(1, "Bleeding peptic ulcer",
                    [panel(None, ("Hemoglobin", "12.4 g/dL"), ("Haematocrit", "37.2 %"))])]
    bled(PATIENT, events)
    assert reading(events[0], metric_index=1) == round(reading(events[0]) * 3.0, 1)


def test_a_transfused_rise_across_the_admission_is_kept():
    events = [visit(1, "Bleeding peptic ulcer",
                    [panel(1, ("Hemoglobin", "12.4 g/dL")), panel(3, ("Hemoglobin", "14.4 g/dL"))])]
    assert bled(PATIENT, events) == 2
    assert reading(events[0], panel_index=1) > reading(events[0], panel_index=0)


def test_a_bleed_reporting_no_presenting_draw_is_left_alone():
    """A count drawn on day three says nothing about what the patient arrived with."""
    events = [visit(1, "Bleeding peptic ulcer", [panel(3, ("Hemoglobin", "12.4 g/dL"))])]
    assert bled(PATIENT, events) == 0


def test_a_bleed_reporting_no_blood_count_is_left_alone():
    events = [visit(1, "Bleeding peptic ulcer", [panel(1, ("Sodium", "138 mmol/L"))])]
    assert bled(PATIENT, events) == 0


def test_a_bleed_reporting_no_laboratory_results_is_left_alone():
    events = [visit(1, "Bleeding peptic ulcer", [])]
    assert bled(PATIENT, events) == 0


# ---- raising the white count of a sepsis ----------------------------------------------------------


def test_a_sepsis_presenting_with_a_normal_white_count_is_redrawn_into_its_band():
    events = [visit(1, "Sepsis without an identified source",
                    [panel(1, ("White Blood Cell Count", "8.9 x10^9/L"))])]
    assert septic(PATIENT, events) == 1
    assert IN_SEPSIS[0] <= reading(events[0]) <= IN_SEPSIS[1]


def test_a_leucopenic_sepsis_is_left_alone():
    """Severe sepsis genuinely consumes the white cells, so a low count is the finding."""
    events = [visit(1, "Septic shock", [panel(1, ("White Blood Cell Count", "2.8 x10^9/L"))])]
    assert septic(PATIENT, events) == 0
    assert reading(events[0]) == 2.8


def test_a_white_count_of_exactly_four_is_left_alone():
    """Four is the bottom of the normal range, and at that level the patient is leucopenic."""
    events = [visit(1, "Septic shock", [panel(1, ("White Blood Cell Count", "4.0 x10^9/L"))])]
    assert septic(PATIENT, events) == 0


def test_a_white_count_of_exactly_eleven_is_redrawn():
    events = [visit(1, "Septic shock", [panel(1, ("White Blood Cell Count", "11.0 x10^9/L"))])]
    assert septic(PATIENT, events) == 1


def test_an_already_raised_white_count_is_left_alone():
    events = [visit(1, "Septic shock", [panel(1, ("White Blood Cell Count", "18.2 x10^9/L"))])]
    assert septic(PATIENT, events) == 0


def test_the_fall_across_a_treated_admission_is_kept():
    """A white count coming down over five days is recovery. Only where it starts was wrong."""
    days = [panel(day, ("White Blood Cell Count", f"{value} x10^9/L"))
            for day, value in ((1, 8.9), (2, 8.5), (3, 7.8), (4, 7.5), (5, 7.2))]
    events = [visit(1, "Sepsis without an identified source", days)]
    assert septic(PATIENT, events) == 5
    settled = [reading(events[0], panel_index=index) for index in range(5)]
    assert settled == sorted(settled, reverse=True)
    assert IN_SEPSIS[0] <= settled[0] <= IN_SEPSIS[1]


def test_a_count_reported_per_microlitre_is_written_back_that_way():
    events = [visit(1, "Septic shock", [panel(1, ("White Blood Cell Count", "8,900 /mm3"))])]
    assert septic(PATIENT, events) == 1
    written = events[0]["lab_results"][0]["metrics"][0]["observed_value"]
    assert written.endswith("/mm3")
    assert IN_SEPSIS[0] <= reading(events[0]) / 1000 <= IN_SEPSIS[1]


def test_a_sepsis_reporting_no_presenting_draw_is_left_alone():
    events = [visit(1, "Septic shock", [panel(4, ("White Blood Cell Count", "8.9 x10^9/L"))])]
    assert septic(PATIENT, events) == 0


# ---- the redraw is reproducible -------------------------------------------------------------------


def test_the_same_visit_is_redrawn_to_the_same_figure_twice():
    def once() -> float:
        events = [visit(7, "Bleeding peptic ulcer", [panel(None, ("Hemoglobin", "12.4 g/dL"))])]
        bled(PATIENT, events)
        return reading(events[0])

    assert once() == once()


def test_two_visits_of_one_patient_need_not_share_a_figure():
    events = [visit(index, "Bleeding peptic ulcer", [panel(None, ("Hemoglobin", "12.4 g/dL"))])
              for index in (3, 11)]
    bled(PATIENT, events)
    assert reading(events[0]) != reading(events[1])


def test_a_redrawn_reading_is_marked_abnormal():
    events = [visit(1, "Bleeding peptic ulcer", [panel(None, ("Hemoglobin", "12.4 g/dL"))])]
    bled(PATIENT, events)
    assert events[0]["lab_results"][0]["metrics"][0]["is_abnormal"] is True
