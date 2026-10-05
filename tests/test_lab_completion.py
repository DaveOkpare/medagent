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


def panel(*metrics, name="Full Blood Count", report_id=None):
    """One laboratory report, carrying the place in the visit it came from when it is an answer."""
    held = {"panel_name": name, "specimen": "Whole Blood / Serum", "metrics": list(metrics)}
    return {"report_id": report_id, **held} if report_id is not None else held


def complete(report_id=0, **changes):
    """A complete full blood count as an answer, with any parameter overridden."""
    return panel(*[metric(held, changes.get(held, value), band) for held, value, band in COMPLETE_FBC],
                 report_id=report_id)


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
                                if held != "Platelet Count"], report_id=0)])
    assert rejection(reported, short_record(*AS_RECORDED)) is not None


def test_a_report_that_does_not_say_which_it_is_is_refused():
    """A monitored admission holds the same test several times, so a report has to name its place."""
    nameless = settled([panel(*[metric(held, value, band) for held, value, band in COMPLETE_FBC])])
    assert rejection(nameless, short_record(*AS_RECORDED)) is not None


def test_a_report_claiming_a_place_the_visit_does_not_have_is_refused():
    assert rejection(settled([complete(report_id=7)]), short_record(*AS_RECORDED)) is not None


def test_only_the_reports_handed_back_are_judged():
    """The visit's other reports were asked for in another request; refusing over them would be wrong."""
    record = short_record(*AS_RECORDED)
    record["lab_results"].append(panel(metric("Sodium", "138 mmol/L", "135-145 mmol/L"),
                                       name="Electrolytes and Renal Function"))
    assert rejection(settled([complete(report_id=0)]), record) is None


# ---- what is derived rather than refused ------------------------------------------------------------


def test_an_abnormal_flag_is_computed_rather_than_taken_on_trust():
    """The flag is whether the value falls outside the range beside it, so it is not a reason to refuse."""
    reported = settled([panel(*[metric(held, value, band, abnormal=True)
                                for held, value, band in COMPLETE_FBC], report_id=0)])
    settled_flags = {held["name"]: held["is_abnormal"] for held in reported[0]["metrics"]}
    assert settled_flags["Haemoglobin"] is False and settled_flags["Neutrophils"] is False
    assert rejection(reported, short_record(*AS_RECORDED)) is None


def test_a_result_written_on_its_range_s_own_scale_is_judged():
    """`4.0 x10^12/L` against `3.8-4.8 x10^12/L` is two numbers on one scale: it reads as it looks."""
    reported = settled([panel(*[metric(held, value, band, abnormal=True)
                                for held, value, band in COMPLETE_FBC], report_id=0)])
    settled_flags = {held["name"]: held["is_abnormal"] for held in reported[0]["metrics"]}
    assert settled_flags["Red Blood Cell Count"] is False


def test_a_result_on_another_scale_than_its_range_keeps_the_flag_it_came_with():
    """`2.5 x10^5` is larger than `2,000` and does not read that way, so unflagging it would guess."""
    reported = settled([panel(metric("Viral Load", "2.5 x10^5 copies/mL", "< 2,000 copies/mL",
                                     abnormal=True), report_id=0)])
    assert reported[0]["metrics"][0]["is_abnormal"] is True


def test_a_result_genuinely_outside_its_range_is_flagged():
    reported = settled([complete(Haemoglobin="12.0 g/dL", Neutrophils="90 %")])
    settled_flags = {held["name"]: held["is_abnormal"] for held in reported[0]["metrics"]}
    assert settled_flags["Neutrophils"] is True


def test_a_panel_named_another_way_is_settled_to_the_records_name():
    reported = settled([panel(*[metric(held, value, band) for held, value, band in COMPLETE_FBC],
                              name="Complete Blood Count", report_id=0)])
    assert reported[0]["panel_name"] == "Full Blood Count"


def test_a_specimen_named_as_a_request_form_names_it_is_settled():
    reported = settled([{"panel_name": "Full Blood Count", "specimen": "Whole Blood", "metrics": []}])
    assert reported[0]["specimen"] == "Whole Blood / Serum"


# ---- what the numbers have to satisfy --------------------------------------------------------------


def test_a_differential_that_adds_up_to_nothing_is_refused():
    reported = settled([complete(Neutrophils="20 %")])
    assert "adds to the whole" in str(rejection(reported, short_record(*AS_RECORDED)))


def test_a_haematocrit_unrelated_to_its_haemoglobin_is_refused():
    reported = settled([complete(Haematocrit="55 %")])
    assert "three times the haemoglobin" in str(rejection(reported, short_record(*AS_RECORDED)))


def test_a_panel_still_short_of_its_parameters_is_refused():
    reported = settled([panel(*AS_RECORDED, report_id=0)])
    assert "still reports none of" in str(rejection(reported, short_record(*AS_RECORDED)))


def test_a_metric_with_no_value_is_refused():
    reported = settled([panel(*[metric(held, value, band) for held, value, band in COMPLETE_FBC],
                              *[{"name": "Extra"}], report_id=0)])
    assert "would not validate" in str(rejection(reported, short_record(*AS_RECORDED)))
