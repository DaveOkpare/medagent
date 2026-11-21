"""A malaria rapid test is positive where its own assessment names it positive.

Covers `let_a_malaria_test_be_positive_where_its_assessment_names_it_positive`.
"""

from sampling.let_a_malaria_test_be_positive_where_its_assessment_names_it_positive import (
    correct, the_notes_positive_test, the_tests_of_the_visit_settled)


def _visit(assessment, observed="Negative", name="Malaria Rapid Diagnostic Test (RDT)", plan=""):
    metric = {"name": name, "observed_value": observed, "reference_range": "Negative", "is_abnormal": False}
    return {"metadata": {"event_index": 2},
            "note": {"note": {"assessment": assessment, "plan": plan}},
            "lab_results": [{"panel_name": "Malaria Diagnostics", "metrics": [metric]}]}


def _metric(visit):
    return visit["lab_results"][0]["metrics"][0]


def test_an_assessment_that_calls_the_test_positive_moves_the_panel():
    visit = _visit("Positive malaria RDT in a febrile patient from an endemic area fulfills criteria")
    assert the_tests_of_the_visit_settled(visit) == 1
    assert (_metric(visit)["observed_value"], _metric(visit)["is_abnormal"]) == ("Positive", True)


def test_the_other_word_order_is_read_too():
    assert the_notes_positive_test(_visit("In an endemic setting a positive malaria rapid diagnostic test and fever"))


def test_an_assessment_that_never_calls_it_positive_leaves_the_test_negative():
    visit = _visit("Presumptive treatment for uncomplicated malaria on clinical grounds")
    assert the_tests_of_the_visit_settled(visit) == 0
    assert _metric(visit)["observed_value"] == "Negative"


def test_a_conditional_or_a_denial_is_not_a_positive_test():
    assert not the_notes_positive_test(_visit("Treat if the RDT is positive malaria RDT result"))
    assert not the_notes_positive_test(_visit("No positive malaria RDT was obtained"))


def test_a_parasite_density_is_not_a_rapid_test():
    visit = _visit("Positive malaria RDT with falling density", name="Parasite density")
    assert the_tests_of_the_visit_settled(visit) == 0


def test_the_timeline_highlight_follows_and_a_second_run_settles():
    visit = _visit("Positive malaria RDT in a febrile patient")
    entry = {"event_index": 2, "key_highlights": {"lab_highlights": [
        "Malaria Diagnostics: Malaria Rapid Diagnostic Test (RDT) Negative"]}}
    patient = {"expected_event_timeline": [entry]}
    assert correct(patient, [visit]) == {"malaria rapid tests written positive": 1,
                                         "highlights written positive": 1}
    assert entry["key_highlights"]["lab_highlights"] == [
        "Malaria Diagnostics: Malaria Rapid Diagnostic Test (RDT) Positive"]
    assert correct(patient, [visit]) == {}
