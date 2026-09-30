"""Giving a laboratory panel several patients share values of its own."""

from collections import Counter

from sampling.vary_shared_lab_panels import (_crosses_its_range, _moved_value, _requoted,
                                             vary_panels)

PATIENT = {"mrn_no": "PT2", "age": 50, "sex": "F"}


def _metric(name: str, value: str, reference_range: str = "", abnormal: bool = False) -> dict:
    return {"name": name, "observed_value": value, "reference_range": reference_range,
            "is_abnormal": abnormal}


def _event(panel: str, metrics: list[dict], note: str = "") -> dict:
    return {"metadata": {"event_index": 1},
            "lab_results": [{"panel_name": panel, "specimen": "Whole Blood / Serum", "metrics": metrics}],
            "note": {"note": {"assessment": note}}}


def _copied(event: dict, first_holder: str = "PT1") -> dict:
    import semantic_checks as checks
    return {checks.panel_fingerprint(event["lab_results"][0]): [first_holder, "PT2"]}


def test_the_first_record_holding_a_panel_keeps_its_values():
    event = _event("Coagulation Screen", [_metric("INR", "1.4")])
    assert vary_panels({"mrn_no": "PT1"}, [event], _copied(event), Counter()) == 0
    assert event["lab_results"][0]["metrics"][0]["observed_value"] == "1.4"


def test_a_later_record_is_moved_onto_its_own_values():
    """Most records move; an offset of zero is a real outcome for a few of them."""
    moved = 0
    for number in range(1, 9):
        event = _event("Coagulation Screen", [_metric("INR", "1.4"), _metric("Prothrombin Time", "13.2 s")])
        patient = {"mrn_no": f"PT{number}", "age": 50, "sex": "F"}
        moved += vary_panels(patient, [event], _copied(event), Counter())
    assert moved >= 6


def test_a_qualitative_result_reads_the_same_in_every_record():
    event = _event("HIV Rapid Test", [_metric("HIV 1/2 antibody", "Non-reactive")])
    vary_panels(PATIENT, [event], _copied(event), Counter())
    assert event["lab_results"][0]["metrics"][0]["observed_value"] == "Non-reactive"


def test_a_move_that_would_cross_the_reference_range_is_refused():
    assert _crosses_its_range("3.4 mmol/L", "3.6 mmol/L", "3.5-5.1 mmol/L")


def test_a_move_that_stays_on_the_same_side_of_the_range_is_allowed():
    assert not _crosses_its_range("3.4 mmol/L", "3.3 mmol/L", "3.5-5.1 mmol/L")


def test_a_value_the_move_would_normalize_stays_abnormal():
    metrics = [_metric("Potassium", "3.4 mmol/L", "3.5-5.1 mmol/L", abnormal=True)]
    event = _event("Electrolytes and Renal Function", metrics)
    vary_panels(PATIENT, [event], _copied(event), Counter())
    assert event["lab_results"][0]["metrics"][0]["is_abnormal"] is True


def test_the_non_hdl_cholesterol_follows_the_values_it_is_computed_from():
    metrics = [_metric("Total Cholesterol", "6.4 mmol/L"), _metric("High-Density Lipoprotein Cholesterol", "1.2 mmol/L"),
               _metric("Non-HDL Cholesterol", "5.2 mmol/L")]
    event = _event("Fasting Lipid Profile", metrics)
    vary_panels(PATIENT, [event], _copied(event), Counter())
    total, good, other = (float(metric["observed_value"].split()[0]) for metric in event["lab_results"][0]["metrics"])
    assert abs(other - (total - good)) <= 0.3


def test_a_panel_whose_arithmetic_would_not_hold_is_left_as_recorded():
    metrics = [_metric("Haemoglobin", "13.0 g/dL"), _metric("Haematocrit", "20 %"),
               _metric("Red Blood Cell Count", "4.5 x10^12/L")]
    event = _event("Full Blood Count", metrics)
    tally: Counter = Counter()
    assert vary_panels(PATIENT, [event], _copied(event), tally) == 0
    assert event["lab_results"][0]["metrics"][1]["observed_value"] == "20 %"
    assert tally["a panel left as recorded, because its own arithmetic would not hold"] == 1


def test_a_figure_the_note_quotes_is_restated_with_the_result():
    event = _event("Coagulation Screen", [_metric("INR", "1.4")], note="INR 1.4 on admission.")
    vary_panels(PATIENT, [event], _copied(event), Counter())
    restated = event["lab_results"][0]["metrics"][0]["observed_value"]
    assert f"INR {restated}" in event["note"]["note"]["assessment"]


def test_a_number_the_analyte_does_not_introduce_is_left_alone():
    assert _requoted("Seen on ward 34. ALT 34 U/L.", "ALT", "34 U/L", "38 U/L") == \
        "Seen on ward 34. ALT 38 U/L."


def test_a_moved_value_keeps_its_precision_and_its_unit():
    moved = _moved_value("13.5 g/dL", "seed")
    assert moved.endswith(" g/dL")
    assert len(moved.split()[0].split(".")[1]) == 1


def test_a_thousands_separator_survives_the_move():
    assert "," in _moved_value("4,800 cells/uL", "seed")


def test_a_result_with_no_number_is_not_moved():
    assert _moved_value("Purulent", "seed") is None
