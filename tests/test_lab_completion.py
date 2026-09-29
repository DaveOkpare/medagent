"""Completing a laboratory report: what is protected, what is derived, and what is refused."""

from jobs.lab_completion.parse_batch_output import rejection, settled

COMPLETE_FBC = (
    ("Haemoglobin", "12.0 g/dL", "12-15 g/dL"), ("Haematocrit", "36 %", "36-46 %"),
    ("Red Blood Cell Count", "4.0 x10^12/L", "3.8-4.8 x10^12/L"),
    ("Mean Cell Volume", "90 fL", "80-100 fL"), ("Mean Cell Haemoglobin", "30 pg", "27-32 pg"),
    ("Mean Cell Haemoglobin Concentration", "33 g/dL", "32-36 g/dL"),
    ("Red Cell Distribution Width", "13 %", "11.5-14.5 %"),
    ("White Blood Cell Count", "7.0 x10^9/L", "4.0-11.0 x10^9/L"),
    ("Neutrophils", "62 %", "40-75 %"), ("Lymphocytes", "28 %", "20-45 %"),
    ("Monocytes", "6 %", "2-10 %"), ("Eosinophils", "3 %", "1-6 %"),
    ("Basophils", "1 %", "0-2 %"), ("Platelet Count", "250 x10^9/L", "150-400 x10^9/L"),
)


def metric(name, value, band, abnormal=False):
    """One reported result."""
    return {"name": name, "observed_value": value, "reference_range": band, "is_abnormal": abnormal}


def panel(*metrics, name="Full Blood Count"):
    """One laboratory report."""
    return {"panel_name": name, "specimen": "Whole Blood / Serum", "metrics": list(metrics)}


def complete(**changes):
    """A complete full blood count, with any parameter overridden."""
    return panel(*[metric(held, changes.get(held, value), band) for held, value, band in COMPLETE_FBC])


def short_record(*metrics):
    """An encounter whose report carries only those results."""
    return {"metadata": {"mrn_no": "PT000001", "event_index": 1, "acuity": "Acute / New Presentation",
                         "linked_condition": "Malaria", "diagnoses": [{"name": "Uncomplicated malaria"}]},
            "vitals": {"BP": "118/76", "PR": 80}, "lab_results": [panel(*metrics)]}


AS_RECORDED = (metric("Hb", "12.0 g/dL", "12-15 g/dL"),
               metric("Platelets", "250 x10^9/L", "150-400 x10^9/L"))


# ---- what a good completion looks like -------------------------------------------------------------


def test_a_complete_report_keeping_every_recorded_value_is_accepted():
    assert rejection(settled([complete()]), short_record(*AS_RECORDED)) is None


def test_a_recorded_result_renamed_to_the_panels_own_name_is_not_a_loss():
    """The completion is asked to name each parameter as the panel names it, so `Platelets` comes
    back as `Platelet Count`; keying on the written name would read that as the result dropped."""
    assert rejection(settled([complete()]), short_record(*AS_RECORDED)) is None


# ---- what is protected ----------------------------------------------------------------------------


def test_changing_a_recorded_value_is_refused():
    reported = settled([complete(Haemoglobin="9.1 g/dL")])
    assert "changed or dropped" in str(rejection(reported, short_record(*AS_RECORDED)))


def test_dropping_a_recorded_result_is_refused():
    reported = settled([panel(*[metric(held, value, band) for held, value, band in COMPLETE_FBC
                                if held != "Platelet Count"])])
    assert rejection(reported, short_record(*AS_RECORDED)) is not None


def test_returning_a_different_number_of_panels_is_refused():
    assert rejection(settled([complete(), complete()]), short_record(*AS_RECORDED)) is not None


# ---- what is derived rather than refused ------------------------------------------------------------


def test_an_abnormal_flag_is_computed_rather_than_taken_on_trust():
    """The flag is whether the value falls outside the range beside it, so it is not a reason to refuse."""
    reported = settled([panel(*[metric(held, value, band, abnormal=True)
                                for held, value, band in COMPLETE_FBC])])
    settled_flags = {held["name"]: held["is_abnormal"] for held in reported[0]["metrics"]}
    assert settled_flags["Haemoglobin"] is False and settled_flags["Neutrophils"] is False
    assert rejection(reported, short_record(*AS_RECORDED)) is None


def test_a_result_written_as_an_exponent_keeps_the_flag_it_came_with():
    """`4.0 x10^12/L` does not compare as a plain number, so unflagging it would be a guess."""
    reported = settled([panel(*[metric(held, value, band, abnormal=True)
                                for held, value, band in COMPLETE_FBC])])
    settled_flags = {held["name"]: held["is_abnormal"] for held in reported[0]["metrics"]}
    assert settled_flags["Red Blood Cell Count"] is True


def test_a_result_genuinely_outside_its_range_is_flagged():
    reported = settled([complete(Haemoglobin="12.0 g/dL", Neutrophils="90 %")])
    settled_flags = {held["name"]: held["is_abnormal"] for held in reported[0]["metrics"]}
    assert settled_flags["Neutrophils"] is True


def test_a_panel_named_another_way_is_settled_to_the_records_name():
    reported = settled([panel(*[metric(held, value, band) for held, value, band in COMPLETE_FBC],
                              name="Complete Blood Count")])
    assert reported[0]["panel_name"] == "Full Blood Count"


def test_a_specimen_named_as_a_request_form_names_it_is_settled():
    reported = settled([{"panel_name": "Full Blood Count", "specimen": "Whole Blood", "metrics": []}])
    assert reported[0]["specimen"] == "Whole Blood / Serum"


# ---- what the numbers have to satisfy --------------------------------------------------------------


def test_a_differential_that_does_not_add_to_a_hundred_is_refused():
    reported = settled([complete(Neutrophils="20 %")])
    assert "adds to a hundred" in str(rejection(reported, short_record(*AS_RECORDED)))


def test_a_haematocrit_unrelated_to_its_haemoglobin_is_refused():
    reported = settled([complete(Haematocrit="55 %")])
    assert "three times the haemoglobin" in str(rejection(reported, short_record(*AS_RECORDED)))


def test_a_panel_still_short_of_its_parameters_is_refused():
    reported = settled([panel(*AS_RECORDED)])
    assert "still reports none of" in str(rejection(reported, short_record(*AS_RECORDED)))


def test_a_metric_with_no_value_is_refused():
    reported = settled([panel(*[metric(held, value, band) for held, value, band in COMPLETE_FBC],
                              *[{"name": "Extra"}])])
    assert "would not validate" in str(rejection(reported, short_record(*AS_RECORDED)))
