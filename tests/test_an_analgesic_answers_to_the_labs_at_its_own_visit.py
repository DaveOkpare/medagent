"""An analgesic answers to the labs at its own visit.

Covers `let_an_analgesic_answer_to_the_labs_at_its_own_visit`. The checks read the chart rather than
the roster: the visit's own creatinine series, the orders standing when it was written, and every
field of the note, the nursing chart and the discharge plan that names a drug.
"""

import json
import pathlib
import re

import pytest

from sampling.let_an_analgesic_answer_to_the_labs_at_its_own_visit import (
    AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
    A_READING_ITS_OWN_SERIES_REFUTES,
    THE_DOSE_A_SWAP_LEFT_BEHIND,
    AN_ANTIINFLAMMATORY_IS_OFF_THE_TABLE,
    THE_CLOPIDOGREL_IT_WOULD_MEET,
    THE_SENTENCES_THAT_NAME_IT,
    _rewritten,
    restated,
    settled,
    the_event_index_of,
    the_dose_restated,
    the_highlight_restated,
    the_interaction_named,
    the_order_for,
    the_order_replaced,
    the_reading_restated,
)
from sampling.let_the_drug_be_one_the_patient_can_take import SYSTEMIC

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
AN_NSAID = ("ibuprofen", "diclofenac", "ketorolac", "naproxen", "indomethacin", "indometacin",
            "celecoxib", "meloxicam", "piroxicam", "mefenamic", "aceclofenac")
# Aspirin is left out of both lists: at antiplatelet dose it is the thinner and at analgesic dose
# the NSAID, and the corpus settles which by the dose rather than by the name.
A_STANDING_THINNER = ("clopidogrel", "warfarin", "apixaban", "rivaroxaban", "dabigatran",
                      "heparin", "enoxaparin", "ticagrelor", "prasugrel")
STANDING = ("indefinite", "long-term", "long term", "ongoing", "lifelong")
BAND = re.compile(r"([\d.]+)\s*-\s*([\d.]+)")
FIGURE = re.compile(r"([\d.]+)")
# The nine that stay beside a standing thinner: eight post-stroke patients given an oral or
# intramuscular NSAID for an unrelated injury, which is a warning the corpus applies uniformly, and
# one topical gel. Neither of the two the pass moved is among them any longer.
AN_NSAID_BESIDE_A_THINNER = 8
# The four that stay above a creatinine band, each answered by its own record: two renal colics,
# where the NSAID is the first-choice treatment and the notes say "to ensure safe NSAID use" and
# "renal function is preserved", and two readings a few units over a band. PT000135's lone
# 245 umol/L was the fifth, and it was the reading that moved rather than the drug.
AN_NSAID_ABOVE_A_CREATININE_BAND = {"PT000322 ev2", "PT000466 ev17", "PT001263 ev1",
                                    "PT001454 ev1"}
# The two status migrainosus admissions that keep their ketorolac, because their own kidneys are
# measured and normal: PT000874's creatinine runs 67 to 59 and PT001272's second admission 0.52 to
# 0.38 mg/dL. The drug is a real migraine treatment where the kidneys allow it.
A_MIGRAINOSUS_ADMISSION_KEEPING_ITS_NSAID = {"PT000874 ev1", "PT001272 ev2"}


@pytest.fixture(scope="module")
def charts():
    both = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return both


@pytest.fixture(scope="module")
def records():
    both = {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    both.update({one["mrn_no"]: one for one in
                 json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))})
    return both


def the_visit_at(chart, event_index):
    """The one visit of a chart that is a given planned event."""
    return next((visit for visit in chart if visit["metadata"]["event_index"] == event_index), None)


def the_drugs_of(visit):
    """Every drug name one visit orders, in lower case."""
    return [str(order.get("drug_name", "")).lower() for order in visit.get("medications") or []]


def orders_an_nsaid(visit):
    """Whether one visit orders any anti-inflammatory."""
    return any(nsaid in drug for drug in the_drugs_of(visit) for nsaid in AN_NSAID)


def orders_a_systemic_nsaid(visit):
    """Whether one visit orders an anti-inflammatory by a route that reaches the kidney.

    A gel is the anti-inflammatory a raised creatinine does not argue with, so a visit holding
    only a topical one is not a visit whose kidney has to answer for the drug.
    """
    return any(nsaid in str(order.get("drug_name", "")).lower()
               and SYSTEMIC.search(str(order.get("route") or ""))
               for order in visit.get("medications") or []
               for nsaid in AN_NSAID)


def names_a_standing_thinner(visit):
    """Whether one visit orders a blood thinner meant to keep running after it."""
    return any(name in str(order.get("drug_name", "")).lower()
               and any(word in str(order.get("duration", "")).lower() for word in STANDING)
               for order in visit.get("medications") or []
               for name in A_STANDING_THINNER)


def a_thinner_was_standing(chart, event_index):
    """Whether any visit at or before a given one left a thinner running."""
    return any(names_a_standing_thinner(visit) for visit in chart
               if visit["metadata"]["event_index"] <= event_index)


def the_creatinine_is_raised(visit):
    """Whether any creatinine of one visit sits above the top of the band printed beside it.

    The corpus's own `is_abnormal` flag will not do: PT000133's 42 umol/L is flagged because it is
    below its band, and a low creatinine is no reason to withhold anything.
    """
    for panel in visit.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if "reatinine" not in metric.get("name", ""):
                continue
            band = BAND.search(str(metric.get("reference_range", "")))
            seen = FIGURE.search(str(metric.get("observed_value", "")))
            if band and seen and float(seen.group(1)) > float(band.group(2)):
                return True
    return False


# ---- the swap ----------------------------------------------------------------------------------

@pytest.mark.parametrize("row", AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_the_visit_no_longer_orders_the_drug_its_labs_forbid(charts, row):
    visit = the_visit_at(charts[row.mrn], row.event_index)
    assert not any(row.was in drug for drug in the_drugs_of(visit))


@pytest.mark.parametrize("row", AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_the_visit_orders_the_drug_its_labs_allow(charts, row):
    visit = the_visit_at(charts[row.mrn], row.event_index)
    ordered = next(order for order in visit["medications"] if order["drug_name"] == row.instead)
    assert (ordered["dosage"], ordered["dosage_unit"], ordered["frequency"]) == (
        row.dosage, row.dosage_unit, row.frequency)


@pytest.mark.parametrize("row", AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_the_replacement_keeps_the_vein_the_order_it_replaced_used(charts, row):
    visit = the_visit_at(charts[row.mrn], row.event_index)
    ordered = next(order for order in visit["medications"] if order["drug_name"] == row.instead)
    assert ordered["route"] == "intravenous"


@pytest.mark.parametrize("row", AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_the_replacement_runs_as_long_as_the_antiemetic_beside_it(charts, row):
    visit = the_visit_at(charts[row.mrn], row.event_index)
    durations = {order["drug_name"]: order["duration"] for order in visit["medications"]}
    assert durations[row.instead] == durations["metoclopramide"]


@pytest.mark.parametrize("row", AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_the_antiemetic_keeps_its_own_eight_hourly_schedule(charts, row):
    visit = the_visit_at(charts[row.mrn], row.event_index)
    antiemetic = next(order for order in visit["medications"]
                      if order["drug_name"] == "metoclopramide")
    assert antiemetic["frequency"] == "every 8 hours"


@pytest.mark.parametrize("row", AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_the_replacement_is_not_itself_an_antiinflammatory(row):
    assert not any(nsaid in row.instead.lower() for nsaid in AN_NSAID)


@pytest.mark.parametrize("row", AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_the_fluids_and_the_antiemetic_are_left_alone(charts, row):
    visit = the_visit_at(charts[row.mrn], row.event_index)
    assert {"sodium chloride 0.9%", "metoclopramide"} <= set(the_drugs_of(visit))


# ---- the reason, read from the chart rather than the roster -------------------------------------

@pytest.mark.parametrize("row", AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_the_visit_measured_a_creatinine_above_its_own_band(charts, row):
    assert the_creatinine_is_raised(the_visit_at(charts[row.mrn], row.event_index))


@pytest.mark.parametrize("row", AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_every_row_gives_the_reading_that_forbids_the_drug(row):
    assert "creatinine" in row.because


def test_only_the_two_charts_holding_a_clopidogrel_name_the_interaction(charts):
    standing = {(row.mrn, row.event_index) for row in AN_ANALGESIC_THE_SAME_VISIT_FORBIDS
                if a_thinner_was_standing(charts[row.mrn], row.event_index)}
    assert standing == set(THE_CLOPIDOGREL_IT_WOULD_MEET)


# ---- the sentences that name it -----------------------------------------------------------------

@pytest.mark.parametrize("row", AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_no_field_of_the_visit_still_names_an_antiinflammatory(charts, row):
    written = json.dumps(the_visit_at(charts[row.mrn], row.event_index), ensure_ascii=False).lower()
    assert not any(nsaid in written for nsaid in AN_NSAID)


@pytest.mark.parametrize("row", AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_no_field_of_the_visit_still_names_the_class(charts, row):
    written = json.dumps(the_visit_at(charts[row.mrn], row.event_index), ensure_ascii=False)
    assert "NSAID" not in written


@pytest.mark.parametrize("row", AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_the_narrative_names_the_drug_the_orders_name(charts, row):
    note = the_visit_at(charts[row.mrn], row.event_index)["note"]["note"]
    assert row.instead in note["hospital_course_narrative"].lower()


@pytest.mark.parametrize("row", AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_the_discharge_plan_sends_the_patient_home_on_the_same_drug(charts, row):
    plan = the_visit_at(charts[row.mrn], row.event_index)["note"]["note"]["post_discharge_plan"]
    assert row.instead in plan.lower()


@pytest.mark.parametrize("row", AN_ANALGESIC_THE_SAME_VISIT_FORBIDS,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_the_timeline_highlights_the_drug_the_visit_gave(records, row):
    entry = next(one for one in records[row.mrn]["expected_event_timeline"]
                 if one["event_index"] == row.event_index)
    highlights = entry["key_highlights"]["medication_highlights"]
    assert row.highlight in highlights
    assert not any(row.was in said.lower() for said in highlights)


@pytest.mark.parametrize("mrn,index", sorted(THE_CLOPIDOGREL_IT_WOULD_MEET))
def test_the_plan_says_what_an_antiinflammatory_would_have_met(charts, mrn, index):
    plan = the_visit_at(charts[mrn], index)["note"]["note"]["post_discharge_plan"]
    assert AN_ANTIINFLAMMATORY_IS_OFF_THE_TABLE.format(
        pronoun=THE_CLOPIDOGREL_IT_WOULD_MEET[(mrn, index)]) in plan


def test_no_plan_names_the_interaction_without_a_clopidogrel_standing(charts):
    for row in AN_ANALGESIC_THE_SAME_VISIT_FORBIDS:
        if (row.mrn, row.event_index) in THE_CLOPIDOGREL_IT_WOULD_MEET:
            continue
        plan = the_visit_at(charts[row.mrn], row.event_index)["note"]["note"]["post_discharge_plan"]
        assert "clopidogrel" not in plan


def test_the_nursing_chart_never_contradicts_the_orders(charts):
    for row in AN_ANALGESIC_THE_SAME_VISIT_FORBIDS:
        visit = the_visit_at(charts[row.mrn], row.event_index)
        for line in visit.get("observation_chart") or []:
            assert row.was not in line["nursing_note"].lower()


# ---- what the pass closes, and what it leaves whole ---------------------------------------------

def test_no_visit_orders_an_nsaid_where_its_own_creatinine_and_a_thinner_both_forbid_it(charts):
    """The class this pass closes: the drug, the raised creatinine and the thinner on one page."""
    offenders = [f"{mrn} ev{visit['metadata']['event_index']}"
                 for mrn, chart in charts.items() for visit in chart
                 if orders_an_nsaid(visit) and the_creatinine_is_raised(visit)
                 and a_thinner_was_standing(chart, visit["metadata"]["event_index"])]
    assert offenders == []


def a_status_migrainosus_visit(visit):
    """Whether a visit is one of the corpus's status migrainosus admissions."""
    return any("migrainosus" in dx["name"].lower() for dx in visit["metadata"]["diagnoses"])


def test_only_the_migrainosus_admissions_with_sound_kidneys_keep_their_nsaid(charts):
    """The template the pass rewrites; the two it leaves measured their kidneys and found them well."""
    kept = {f"{mrn} ev{visit['metadata']['event_index']}"
            for mrn, chart in charts.items() for visit in chart
            if a_status_migrainosus_visit(visit) and orders_an_nsaid(visit)}
    assert kept == A_MIGRAINOSUS_ADMISSION_KEEPING_ITS_NSAID


def test_no_migrainosus_admission_keeping_its_nsaid_has_a_raised_creatinine(charts):
    for named in A_MIGRAINOSUS_ADMISSION_KEEPING_ITS_NSAID:
        mrn, index = named.split(" ev")
        assert not the_creatinine_is_raised(the_visit_at(charts[mrn], int(index)))


# ---- the dose an earlier swap left behind, and the reading a series refutes ----------------------

@pytest.mark.parametrize("mrn,index", sorted(THE_DOSE_A_SWAP_LEFT_BEHIND))
def test_no_note_still_carries_a_dose_no_weight_explains(charts, mrn, index):
    written = json.dumps(the_visit_at(charts[mrn], index), ensure_ascii=False)
    assert "paracetamol 30" not in written
    assert "paracetamol 400" not in written


@pytest.mark.parametrize("mrn,index", sorted(THE_DOSE_A_SWAP_LEFT_BEHIND))
def test_the_note_names_the_dose_its_own_order_carries(charts, mrn, index):
    visit = the_visit_at(charts[mrn], index)
    ordered = next(order for order in visit["medications"]
                   if order["drug_name"] == "paracetamol")
    assert (ordered["dosage"], ordered["dosage_unit"]) == (1000.0, "mg")
    assert "paracetamol 1\u202fg" in json.dumps(visit, ensure_ascii=False)


@pytest.mark.parametrize("row", A_READING_ITS_OWN_SERIES_REFUTES,
                         ids=lambda row: f"{row.mrn}-{row.event_index}-{row.metric}")
def test_the_reading_its_own_series_refutes_is_gone(charts, row):
    written = json.dumps(the_visit_at(charts[row.mrn], row.event_index), ensure_ascii=False)
    assert row.was not in written
    assert row.instead in written


@pytest.mark.parametrize("row", A_READING_ITS_OWN_SERIES_REFUTES,
                         ids=lambda row: f"{row.mrn}-{row.event_index}-{row.metric}")
def test_the_replacement_reading_sits_inside_the_band_printed_beside_it(charts, row):
    visit = the_visit_at(charts[row.mrn], row.event_index)
    moved = [metric for panel in visit["lab_results"] for metric in panel["metrics"]
             if metric["name"] == row.metric and metric["observed_value"] == row.instead]
    assert moved and all(metric["is_abnormal"] is False for metric in moved)


@pytest.mark.parametrize("row", A_READING_ITS_OWN_SERIES_REFUTES,
                         ids=lambda row: f"{row.mrn}-{row.event_index}-{row.metric}")
def test_the_replacement_reading_agrees_with_the_rest_of_the_series(charts, row):
    """What makes it the figure that moves: every other reading of the analyte sits near it."""
    elsewhere = [float(FIGURE.search(metric["observed_value"]).group(1))
                 for visit in charts[row.mrn] for panel in visit.get("lab_results") or []
                 for metric in panel.get("metrics") or []
                 if metric["name"] == row.metric and "umol" in metric["observed_value"]]
    assert elsewhere and max(elsewhere) - min(elsewhere) < 50


def test_the_dose_restated_reports_nothing_on_a_visit_with_no_note():
    assert the_dose_restated({}, (("a", "b"),)) == 0


def test_the_dose_restated_reports_nothing_the_second_time():
    visit = {"note": {"note": {"plan": "paracetamol 400 mg"}}}
    said = (("paracetamol 400 mg", "paracetamol 1 g"),)
    assert the_dose_restated(visit, said) == 1
    assert the_dose_restated(visit, said) == 0


def test_the_reading_restated_reports_nothing_when_the_figure_is_not_there():
    row = A_READING_ITS_OWN_SERIES_REFUTES[0]
    panel = {"lab_results": [{"metrics": [{"name": "Creatinine", "observed_value": "80 umol/L"}]}]}
    assert the_reading_restated(panel, row) is False


def test_the_reading_restated_leaves_another_analyte_alone():
    row = A_READING_ITS_OWN_SERIES_REFUTES[0]
    panel = {"lab_results": [{"metrics": [{"name": "Sodium", "observed_value": row.was}]}]}
    assert the_reading_restated(panel, row) is False


def test_the_nsaids_above_a_creatinine_band_their_own_records_answer_for_are_left(charts):
    """Five readings the record itself explains; the pass moves a drug, not a lab."""
    kept = {f"{mrn} ev{visit['metadata']['event_index']}"
            for mrn, chart in charts.items() for visit in chart
            if orders_a_systemic_nsaid(visit) and the_creatinine_is_raised(visit)}
    assert kept == AN_NSAID_ABOVE_A_CREATININE_BAND


def test_the_nsaids_the_corpus_gives_beside_a_thinner_are_left_where_they_are(charts):
    """A warning the corpus applies uniformly stays; only the rows it contradicts were moved."""
    kept = [f"{mrn} ev{visit['metadata']['event_index']}"
            for mrn, chart in charts.items() for visit in chart
            if orders_an_nsaid(visit)
            and a_thinner_was_standing(chart, visit["metadata"]["event_index"])]
    assert len(kept) == AN_NSAID_BESIDE_A_THINNER, kept


# ---- the roster and its rules -------------------------------------------------------------------

def test_the_roster_names_each_visit_once():
    named = [(row.mrn, row.event_index) for row in AN_ANALGESIC_THE_SAME_VISIT_FORBIDS]
    assert len(named) == len(set(named))


def test_no_replacement_contains_the_span_it_replaces():
    """What makes the pass settle: a second run can find no span left to rewrite."""
    for was, instead in THE_SENTENCES_THAT_NAME_IT:
        assert was not in instead


def test_the_shared_schedule_rules_come_before_the_bare_drug_name():
    """A sentence giving one interval to both drugs must be matched before the drug alone is."""
    spans = [was for was, _ in THE_SENTENCES_THAT_NAME_IT]
    assert spans.index("metoclopramide 10 mg and ketorolac 30 mg every eight hours") \
        < spans.index("ketorolac 30 mg")


def test_the_dose_bearing_spans_come_before_the_bare_drug_name():
    spans = [was for was, _ in THE_SENTENCES_THAT_NAME_IT]
    assert spans.index("ketorolac 30 mg q8h") < spans.index("ketorolac")


# ---- the helpers -------------------------------------------------------------------------------

def test_restated_reaches_a_nursing_note_nested_under_a_list():
    visit = {"observation_chart": [{"nursing_note": "Ketorolac administered."}]}
    assert restated(visit) == 1
    assert visit["observation_chart"][0]["nursing_note"] == "Paracetamol administered."


def test_restated_reports_nothing_on_a_visit_already_rewritten():
    visit = {"observation_chart": [{"nursing_note": "Paracetamol administered."}]}
    assert restated(visit) == 0


def test_restated_leaves_a_string_that_names_no_analgesic():
    visit = {"note": {"note": {"plan": "review in four weeks"}}}
    assert restated(visit) == 0
    assert visit["note"]["note"]["plan"] == "review in four weeks"


def test_restated_rewrites_a_bare_string_inside_a_list_with_ordinary_spaces():
    visit = {"highlights": ["ketorolac 30 mg"]}
    assert restated(visit) == 1
    assert visit["highlights"] == ["paracetamol 1 g"]


def test_a_shared_interval_sentence_separates_the_two_drugs():
    said = ("metoclopramide 10 mg and ketorolac 30 mg every eight hours was the regimen")
    assert _rewritten(said) == ("metoclopramide 10 mg every eight hours and paracetamol "
                                "1 g every six hours was the regimen")


def test_a_sentence_carrying_the_drugs_own_interval_moves_it_too():
    assert _rewritten("ketorolac 30 mg q8h") == "paracetamol 1 g q6h"


def test_the_class_name_becomes_the_plain_one():
    assert _rewritten("limit NSAIDs to ten days") == "limit analgesics to ten days"


def test_rewriting_twice_changes_nothing_the_second_time():
    once = _rewritten("Ketorolac 30 mg q8h and ibuprofen 400 mg after")
    assert _rewritten(once) == once


def test_the_order_replaced_reports_nothing_when_the_drug_is_not_there():
    row = AN_ANALGESIC_THE_SAME_VISIT_FORBIDS[0]
    assert the_order_replaced({"medications": [{"drug_name": "metoclopramide"}]}, row) is False


def test_the_order_replaced_reports_nothing_on_a_visit_with_no_orders():
    assert the_order_replaced({}, AN_ANALGESIC_THE_SAME_VISIT_FORBIDS[0]) is False


def test_the_replacement_order_falls_back_to_the_vein_when_no_route_is_named():
    row = AN_ANALGESIC_THE_SAME_VISIT_FORBIDS[0]
    assert the_order_for(row, {"drug_name": "ketorolac"})["route"] == "intravenous"


def test_the_replacement_order_keeps_whatever_the_order_it_replaces_settled():
    row = AN_ANALGESIC_THE_SAME_VISIT_FORBIDS[0]
    kept = the_order_for(row, {"drug_name": "ketorolac", "duration": "24 hours",
                               "route": "intramuscular", "adherence_status_verified": True})
    assert (kept["duration"], kept["route"], kept["adherence_status_verified"]) == (
        "24 hours", "intramuscular", True)


def test_the_highlight_reports_nothing_for_an_event_the_timeline_does_not_plan():
    row = AN_ANALGESIC_THE_SAME_VISIT_FORBIDS[0]
    assert the_highlight_restated({"expected_event_timeline": []}, row) is False


def test_the_highlight_reports_nothing_when_no_highlight_names_the_drug():
    row = AN_ANALGESIC_THE_SAME_VISIT_FORBIDS[0]
    timeline = [{"event_index": row.event_index,
                 "key_highlights": {"medication_highlights": ["metoclopramide 10 mg"]}}]
    assert the_highlight_restated({"expected_event_timeline": timeline}, row) is False


def test_no_interaction_is_named_on_a_visit_whose_patient_has_no_thinner():
    row = next(row for row in AN_ANALGESIC_THE_SAME_VISIT_FORBIDS
               if (row.mrn, row.event_index) not in THE_CLOPIDOGREL_IT_WOULD_MEET)
    note = {"note": {"note": {"post_discharge_plan": "take it at onset"}}}
    assert the_interaction_named(note, row) is False
    assert note["note"]["note"]["post_discharge_plan"] == "take it at onset"


def test_no_interaction_is_named_on_a_note_type_that_has_no_discharge_plan():
    row = AN_ANALGESIC_THE_SAME_VISIT_FORBIDS[1]
    assert the_interaction_named({"note": {"note": {"subjective": "headache"}}}, row) is False


def test_the_interaction_is_named_once_however_often_the_pass_runs():
    row = AN_ANALGESIC_THE_SAME_VISIT_FORBIDS[1]
    visit = {"note": {"note": {"post_discharge_plan": "take it at onset."}}}
    assert the_interaction_named(visit, row) is True
    assert the_interaction_named(visit, row) is False


def test_the_event_index_is_read_from_a_metadata_nested_under_the_note():
    assert the_event_index_of({"note": {"metadata": {"event_index": 4}}}) == 4


def test_no_event_index_is_invented_for_a_visit_that_carries_none():
    assert the_event_index_of({"note": {}}) is None


def test_a_patient_the_roster_does_not_name_is_left_alone():
    assert settled({"mrn_no": "PT000001"}, [{"metadata": {"event_index": 19}}]) == {}


def test_the_pass_reports_nothing_against_the_corpus_as_it_stands(charts, records):
    for row in AN_ANALGESIC_THE_SAME_VISIT_FORBIDS:
        assert settled(records[row.mrn], charts[row.mrn]) == {}
