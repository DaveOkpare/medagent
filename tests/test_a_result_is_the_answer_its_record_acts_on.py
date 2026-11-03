"""A result is the answer the record around it goes on to act on.

Four HIV screens in a hepatitis B record came back reactive and the record then treated the
patient as negative for thirteen visits; a hepatitis C genotype was stored as the one its own
assessment contradicts; two phenobarbital orders were written on darbepoetin's route and unit.
"""

import functools
import json
import pathlib
import re

import pytest

from sampling.let_a_result_be_the_answer_its_record_acts_on import (
    AS_A_RESULT_IS_READ,
    AS_A_SUMMARY_READS,
    AS_THE_CORPUS_ANSWERS_THE_SCREEN,
    AS_THE_ORDER_READS,
    AS_THE_PASSAGE_READS,
    SCREENS_ANSWERED_AGAINST_THEIR_RECORD,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}
PATIENTS = {"main": "patients.json", "eval": "patient_eval.json"}
# What a record has to name for a reactive screen to be a result it acts on.
NAMES_HIV = re.compile(r"antiretroviral|\bART\b|dolutegravir|efavirenz|nevirapine|lopinavir|"
                       r"\bB20\b|\bB24\b|CD4|HIV[- ]positive|HIV infection|HIV disease|"
                       r"HIV status|HIV care|HIV treatment|seropositive", re.I)


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=None)
def _patients(cohort):
    """Read one cohort's headers once."""
    return {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / PATIENTS[cohort]).read_text(encoding="utf-8"))}


def _the_visit(cohort, mrn, at):
    return next(one for one in _cohort(cohort)[mrn]
                if (one.get("metadata") or {}).get("event_index") == at)


def _metric(cohort, row):
    panel = next(one for one in _the_visit(cohort, row.mrn, row.at)["lab_results"]
                 if one.get("panel_name") == row.panel)
    return next(one for one in panel["metrics"] if one.get("name") == row.metric)


@pytest.mark.parametrize("row", AS_A_RESULT_IS_READ, ids=lambda row: f"{row.mrn}-{row.at}")
def test_each_result_reads_the_answer_its_record_acts_on(row):
    """The stored value and its flag both moved."""
    metric = _metric(row.cohort, row)
    assert metric["observed_value"] == row.instead
    assert metric["is_abnormal"] is row.abnormal


def test_no_reactive_screen_sits_in_a_record_that_names_no_hiv():
    """The fault the pass was written for is gone from both cohorts."""
    left = []
    for cohort in COHORTS:
        for mrn, encounters in _cohort(cohort).items():
            if NAMES_HIV.search(json.dumps(encounters)):
                continue
            for encounter in encounters:
                for panel in encounter.get("lab_results") or ():
                    named = str(panel.get("panel_name") or "")
                    for metric in panel.get("metrics") or ():
                        if "HIV" not in named + str(metric.get("name") or ""):
                            continue
                        if re.match(r"Reactive|Positive",
                                    str(metric.get("observed_value") or ""), re.I):
                            left.append((mrn, encounter["metadata"]["event_index"]))
    assert left == []


def test_the_screens_corrected_are_the_whole_class():
    """Five screens, which is what the corpus held."""
    screens = [row for row in AS_A_RESULT_IS_READ if row.panel == "HIV Rapid Test"]
    assert len(screens) == SCREENS_ANSWERED_AGAINST_THEIR_RECORD
    assert {row.instead for row in screens} == {AS_THE_CORPUS_ANSWERS_THE_SCREEN}


def test_no_indication_still_asks_to_confirm_a_suppression_the_record_lacks():
    """A panel cannot ask to confirm what its record never records."""
    panels = [panel
              for encounter in _cohort("main")["PT000696"]
              for panel in encounter.get("lab_results") or ()]
    assert not any("HIV suppression" in str(panel.get("indication") or "") for panel in panels)


def test_a_genotype_reads_one_way_through_the_record():
    """A hepatitis C genotype does not change, so every visit reporting one agrees."""
    reported = set()
    for encounter in _cohort("main")["PT000218"]:
        for panel in encounter.get("lab_results") or ():
            for metric in panel.get("metrics") or ():
                if "genotype" in str(metric.get("name") or "").lower():
                    reported.add(re.sub(r"^Genotype\s*", "",
                                        str(metric.get("observed_value"))).strip())
    assert reported == {"1b"}


@pytest.mark.parametrize("row", AS_THE_ORDER_READS, ids=lambda row: f"{row.mrn}-{row.at}")
def test_each_order_carries_the_dose_the_record_continues(row):
    """The order reads the drug, dose, route and schedule the record continues it at."""
    orders = [one for one in _the_visit(row.cohort, row.mrn, row.at)["medications"]
              if one["drug_name"] == row.was]
    assert orders == [row.instead]


def test_no_phenobarbital_is_given_on_another_drugs_route():
    """Phenobarbital is an oral drug dosed in milligrams, throughout both cohorts."""
    written = {(order.get("dosage_unit"), order.get("route"), order.get("frequency"))
               for cohort in COHORTS
               for encounters in _cohort(cohort).values()
               for encounter in encounters
               for order in encounter.get("medications") or ()
               if "phenobarb" in (order.get("drug_name") or "").lower()}
    assert all(unit == "mg" and route in {"oral", "intravenous", "intramuscular"}
               for unit, route, _ in written), written


@pytest.mark.parametrize("row", AS_THE_PASSAGE_READS, ids=lambda row: f"{row.mrn}-{row.at}")
def test_no_corrected_passage_still_reads_the_way_its_record_denies(row):
    """Each rewritten passage is gone and its replacement is there."""
    body = (_the_visit(row.cohort, row.mrn, row.at).get("note") or {}).get("note")
    assert row.was not in body[row.field]
    assert row.instead in body[row.field]


def test_no_fasting_target_runs_downwards():
    """A steady-state target ascends. A trajectory target does not, and PT000150's hyperglycaemic
    emergency legitimately aims "for 14-12 mmol/L before transition to sub-Q insulin", so the test
    asks only about the fasting targets a patient is sent home on.
    """
    descending = []
    for cohort in COHORTS:
        for mrn, encounters in _cohort(cohort).items():
            for encounter in encounters:
                body = (encounter.get("note") or {}).get("note")
                if not isinstance(body, dict):
                    continue
                for written in body.values():
                    if not isinstance(written, str):
                        continue
                    for found in re.finditer(
                            r"fasting (?:blood )?glucose[^.;\n]{0,30}?"
                            r"(\d+(?:\.\d+)?)\s*[-‐-―]\s*(\d+(?:\.\d+)?)\s*[  ]?mmol/L",
                            written, re.I):
                        if float(found.group(1)) > float(found.group(2)):
                            descending.append((mrn, encounter["metadata"]["event_index"],
                                               found.group(0)))
    assert descending == []


@pytest.mark.parametrize("row", AS_A_SUMMARY_READS, ids=lambda row: f"{row.mrn}-{row.at}")
def test_a_summary_and_the_brief_quoting_it_read_alike(row):
    """A brief quotes its summary, so a duration corrected in one is corrected in both."""
    patient = _patients(row.cohort)[row.mrn]
    entry = next(one for one in patient["expected_event_timeline"]
                 if one.get("event_index") == row.at)
    assert row.instead in entry["encounter_summary"]
    seeds = json.loads((DATA_DIR / ("session_seeds.json" if row.cohort == "main"
                                    else "session_seeds_eval.json")).read_text(encoding="utf-8"))
    briefs = [segment.get("details") or ""
              for session in seeds[row.mrn].get("sessions") or ()
              for segment in session.get("segments") or ()]
    assert not any(row.was in brief for brief in briefs)


def test_the_duration_corrected_outlasts_the_earlier_visits_that_chart_it():
    """PT000256's neuropathy is charted sixteen months before the visit that claimed four."""
    charted = [one["metadata"]["event_index"] for one in _cohort("main")["PT000256"]
               if re.search(r"neuropath", json.dumps(one.get("note") or {}), re.I)]
    assert min(charted) == 1
