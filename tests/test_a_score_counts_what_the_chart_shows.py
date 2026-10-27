"""A CURB-65 score counts the chart it is written on, and a language is one somebody speaks.

CURB-65 gives a point each for confusion, a urea above 7 mmol/L, a respiratory rate of 30 or more,
a systolic below 90 or a diastolic of 60 or less, and an age of 65 or over. Confusion is the one
criterion a chart does not hold as a figure, so a stated score is read against the other four as
the floor it cannot go below and that floor plus one as its ceiling.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_score_count_what_the_chart_shows import (
    AS_THE_LANGUAGE_READS, AS_THE_SCORE_READS, CURB, the_score_the_chart_shows,
    the_stated_score, the_urea_in)

THE_COHORTS = (("patients", "emr"), ("patient_eval", "emr_eval"))


def _loaded(name):
    return json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _the_scored_visits():
    """Every visit whose prose states a CURB-65 score, with the patient's age at it."""
    for patient_file, emr_file in THE_COHORTS:
        emr = _loaded(emr_file)
        for patient in _loaded(patient_file):
            for visit in emr.get(patient["mrn_no"]) or []:
                stated = the_stated_score(visit)
                if stated is not None:
                    yield patient["mrn_no"], visit, float(patient["age"]), stated


def test_no_stated_score_counts_more_than_the_chart_and_a_confusion():
    """Four of the five criteria are figures the chart holds; the fifth can add one point."""
    examined = 0
    for mrn, visit, age, stated in _the_scored_visits():
        examined += 1
        floor = the_score_the_chart_shows(age, visit)
        assert floor <= stated <= floor + 1, (
            f"{mrn} e{visit['metadata']['event_index']}: states {stated}, chart shows {floor}")
    assert examined > 30, f"only {examined} stated scores examined"


def test_a_rate_below_thirty_is_not_a_point():
    """The criterion is 30 or more, and four notes scored a rate of 24 to 29."""
    for mrn, visit, age, _ in _the_scored_visits():
        written = str((visit["note"]["note"]).get("assessment") or "")
        if f"{CURB}" not in written:
            continue
        rate = float((visit.get("vitals") or {}).get("RR") or 0)
        if rate >= 30:
            continue
        assert not re.search(r"R(?:R|espiratory rate)[^.)]{0,6}(?:>|≥)[^.)]{0,4}(?:20|30)",
                             written), f"{mrn} e{visit['metadata']['event_index']}"


def test_the_urea_is_read_from_the_panel_that_measured_it():
    for mrn, visit, _, _ in _the_scored_visits():
        urea = the_urea_in(visit)
        assert urea is None or 0.0 < urea < 100.0, mrn


def test_each_corrected_score_reads_the_number_the_chart_supports():
    for mrn, rows in AS_THE_SCORE_READS.items():
        for event_index, field, was, instead in rows:
            written = None
            for _, emr_file in THE_COHORTS:
                for visit in _loaded(emr_file).get(mrn) or []:
                    if visit["metadata"]["event_index"] == event_index:
                        written = (visit["note"]["note"]).get(field)
            assert isinstance(written, str), f"{mrn} e{event_index}"
            assert instead in written, f"{mrn} e{event_index}"
            assert was not in written, f"{mrn} e{event_index} still reads the old bracket"


# A nationality used as a language. "an Ethiopian female" is the nationality and is left alone.
AS_A_LANGUAGE = re.compile(r"(?:in|into|speaks|speaking)\s+Ethiopian\b|Ethiopian language", re.I)


def test_no_note_offers_a_leaflet_in_a_nationality():
    """There is no Ethiopian language; Nigerian Pidgin and Cameroonian Pidgin are real ones."""
    examined = 0
    for _, emr_file in THE_COHORTS:
        for mrn, visits in _loaded(emr_file).items():
            for visit in visits:
                for written in (visit.get("note") or {}).get("note", {}).values():
                    if not isinstance(written, str):
                        continue
                    examined += 1
                    assert not AS_A_LANGUAGE.search(written), \
                        f"{mrn} e{visit['metadata']['event_index']}"
    assert examined > 10_000, f"only {examined} passages examined"


def test_the_language_offered_is_the_one_the_header_records():
    for mrn in AS_THE_LANGUAGE_READS:
        for patient_file, _ in THE_COHORTS:
            for patient in _loaded(patient_file):
                if patient["mrn_no"] == mrn:
                    assert patient["language"] == ["Somali"], mrn
