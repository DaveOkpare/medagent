"""The bloods a ward sends on arrival, drawn from the patient rather than a template."""

from data.screening_bloods import band_for, screen_for


def _patient(**overrides) -> dict:
    return {"mrn_no": "PT1", "age": 40, "sex": "F"} | overrides


def _event(index: int, condition: str, diagnosis: str = "") -> dict:
    return {"metadata": {"event_index": index, "linked_condition": condition,
                         "diagnoses": [{"name": diagnosis or condition, "icd10_code": ""}]}}


def test_a_womans_haemoglobin_band_sits_below_a_mans():
    assert band_for("Haemoglobin", 40, "F")[0] < band_for("Haemoglobin", 40, "M")[0]


def test_a_childs_band_is_the_childs():
    assert band_for("Haemoglobin", 5, "M") == (10.5, 13.5)
    assert band_for("Creatinine", 5, "M")[1] < band_for("Creatinine", 40, "M")[1]


def test_an_ordinary_admission_gets_that_patients_own_normal():
    screen = screen_for(_patient(), _event(1, "Scabies"))
    assert not any(metric["is_abnormal"] for metric in screen["metrics"])


def test_a_systemic_illness_moves_the_blood_the_way_it_moves_it():
    """Not every unwell patient derangees every value, but the direction is the illness's own."""
    ordinary = screen_for(_patient(), _event(1, "Scabies"))
    unwell = screen_for(_patient(), _event(1, "Cholera", "Severe dehydration with hypovolaemic shock"))
    def value(screen, name):
        return float(next(m["observed_value"] for m in screen["metrics"] if m["name"] == name).split()[0])
    assert value(unwell, "Haemoglobin") < value(ordinary, "Haemoglobin")
    assert value(unwell, "White cell count") > value(ordinary, "White cell count")
    assert value(unwell, "Creatinine") > value(ordinary, "Creatinine")
    assert any(metric["is_abnormal"] for metric in unwell["metrics"])


def test_a_pneumonia_behind_a_chickenpox_still_counts_as_systemic():
    screen = screen_for(_patient(), _event(1, "Chickenpox", "Varicella pneumonia"))
    assert any(metric["is_abnormal"] for metric in screen["metrics"])


def test_two_patients_do_not_share_a_screen():
    first = screen_for(_patient(mrn_no="PT1"), _event(1, "Scabies"))
    second = screen_for(_patient(mrn_no="PT2"), _event(1, "Scabies"))
    assert [m["observed_value"] for m in first["metrics"]] != [m["observed_value"] for m in second["metrics"]]


def test_two_visits_of_one_patient_do_not_share_a_screen():
    first = screen_for(_patient(), _event(1, "Scabies"))
    second = screen_for(_patient(), _event(2, "Scabies"))
    assert [m["observed_value"] for m in first["metrics"]] != [m["observed_value"] for m in second["metrics"]]


def test_the_same_visit_draws_the_same_screen_every_time():
    assert screen_for(_patient(), _event(1, "Scabies")) == screen_for(_patient(), _event(1, "Scabies"))


def test_every_result_carries_a_range_and_a_unit():
    for metric in screen_for(_patient(), _event(1, "Scabies"))["metrics"]:
        assert metric["reference_range"]
        assert metric["observed_value"].split()[-1]
