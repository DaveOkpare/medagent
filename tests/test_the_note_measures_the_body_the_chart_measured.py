"""Keeping a note's weight, height and body-mass index the ones its own chart measured.

A weight and a height are measurements: each is recorded in the encounter's `vitals`, and a note
quoting a different figure is quoting the template it was built from -- 165, 175, 162, 170 and 155
centimetres, 78, 85, 95 and 68 kilograms. A body-mass index is not a measurement at all but
arithmetic on those two, recorded nowhere except the sentence that states it, so when it disagrees
with them it is the index that is wrong.

Two statures go the other way: a note that records a four-centimetre loss beside the figure is the
measurement, and the chart still holding the height before it is the stale side.
"""

import json
import re
import pathlib

import pytest

from sampling.let_the_note_weigh_the_body_the_chart_weighed import (
    AS_THE_LINE_RESTATES_THE_CHART_ROW,
    A_CHILDS_CASE_IN_AN_ADULT_RECORD,
    IT_IS_A_TARGET_OR_A_CRITERION,
    IT_IS_READ_AGAINST_A_GROWTH_CHART,
    STATES_A_BODY_MASS_INDEX,
    THE_SAME_BODY_WITHIN_CM,
    THE_SAME_BODY_WITHIN_INDEX,
    the_body_mass_index_of,
    the_index_corrected,
    the_statures_corrected,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = ("emr.json", "emr_eval.json")


def _measured_visits(emr_file):
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    for mrn, encounters in emr.items():
        if mrn in A_CHILDS_CASE_IN_AN_ADULT_RECORD:
            continue
        for encounter in encounters:
            vitals = encounter.get("vitals") or {}
            weight, height = vitals.get("weight_kg"), vitals.get("height_cm")
            if not (weight and height):
                continue
            where = f"{mrn} E{encounter['metadata']['event_index']}"
            for field, written in ((encounter.get("note") or {}).get("note") or {}).items():
                if isinstance(written, str):
                    yield where, field, written, weight, height


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_note_quotes_a_height_its_own_chart_contradicts(emr_file):
    quoting = [f"{where} [{field}]" for where, field, written, _, height
               in _measured_visits(emr_file)
               if the_statures_corrected(written, height) != written]
    assert not quoting, quoting[:5]


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_body_mass_index_contradicts_the_weight_and_height_beside_it(emr_file):
    stated = [f"{where} [{field}]" for where, field, written, weight, height
              in _measured_visits(emr_file)
              if the_index_corrected(written, weight, height) != written]
    assert not stated, stated[:5]


def test_a_height_within_a_centimetre_of_the_chart_is_left_alone():
    assert the_statures_corrected("height 170 cm.", 170.4) == "height 170 cm."
    assert the_statures_corrected("height 170 cm.", 164.8) == "height 164.8 cm."


@pytest.mark.parametrize("written", ["Fundal height measures 24 cm, consistent with dates.",
                                     "MUAC 27 cm and head circumference 40 cm.",
                                     "The wound margin measured 12 cm across.",
                                     "height 174 cm (4 cm loss since last visit)."])
def test_another_measurement_in_centimetres_is_not_read_as_a_stature(written):
    assert the_statures_corrected(written, 160.0) == written


@pytest.mark.parametrize("written", ["Keep the BMI below 30.", "Target BMI < 25.",
                                     "BMI remains >30 despite diet.",
                                     "BMI‑for‑age z‑score –1.8.",
                                     "aim to reduce BMI to 25 over six months."])
def test_a_target_or_a_growth_chart_is_not_a_statement_of_the_index(written):
    assert the_index_corrected(written, 95.0, 165.0) == written


def test_an_index_stated_beside_its_unit_is_corrected_and_the_unit_kept():
    assert the_index_corrected("Obesity (BMI ≈ 37.8 kg/m²).", 80.0, 150.0) == (
        "Obesity (BMI ≈ 35.6 kg/m²).")


def test_the_index_is_the_arithmetic_of_the_two_measurements():
    assert round(the_body_mass_index_of(80.0, 150.0), 1) == 35.6
    assert THE_SAME_BODY_WITHIN_CM == 1.0
    assert THE_SAME_BODY_WITHIN_INDEX == 1.0


@pytest.mark.parametrize("emr_file", COHORTS)
def test_every_index_the_pass_leaves_standing_is_a_target_or_a_growth_chart(emr_file):
    """A figure that disagrees with the measurements and is left alone has to say why.

    "Maintain weight within BMI 18.5-24.9" and "aim for BMI 22-24" are instructions, and a
    BMI-for-age z-score is read against a growth chart. Those are the only reasons a stated figure
    may sit outside the measured one.
    """
    unexplained = []
    for where, field, written, weight, height in _measured_visits(emr_file):
        index = the_body_mass_index_of(weight, height)
        for found in STATES_A_BODY_MASS_INDEX.finditer(written):
            said = float(found.group("figure"))
            if abs(said - index) <= THE_SAME_BODY_WITHIN_INDEX:
                continue
            before = written[max(0, found.start() - 30):found.start()]
            around = written[max(0, found.start() - 60):found.end() + 20]
            if (IT_IS_A_TARGET_OR_A_CRITERION.search(found.group("between"))
                    or IT_IS_A_TARGET_OR_A_CRITERION.search(before)
                    or IT_IS_READ_AGAINST_A_GROWTH_CHART.search(around)):
                continue
            unexplained.append(f"{where} [{field}] {said} against {index:.1f}")
    assert not unexplained, unexplained[:5]


@pytest.mark.parametrize("emr_file", COHORTS)
def test_correcting_twice_changes_nothing_the_second_time(emr_file):
    for where, field, written, weight, height in _measured_visits(emr_file):
        once = the_index_corrected(the_statures_corrected(written, height), weight, height)
        assert the_index_corrected(the_statures_corrected(once, height), weight, height) == once, where


A_READING_THE_LINE_RESTATES = ("BP", "PR", "Temp_celsius", "RR", "oxygen_saturation_pct")
# How many of them a line must hold before it is the chart's own row written out.
IT_RESTATES_THE_ROW_AT = 5


def _every_chart():
    both = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return both


def test_a_line_restating_the_chart_row_holds_the_chart_weight():
    """Each of these notes quotes its visit's whole row, so its weight is the chart's too."""
    charts = _every_chart()
    for mrn, at, was, instead in AS_THE_LINE_RESTATES_THE_CHART_ROW:
        visit = next(one for one in charts[mrn]
                     if (one.get("metadata") or {}).get("event_index") == at)
        written = visit["note"]["note"]["objective"]
        assert instead in written, (mrn, at)
        assert was not in written, (mrn, at)
        # The weight it now states is the stored one.
        stored = (visit.get("vitals") or {}).get("weight_kg")
        assert f"{stored:g}\u202fkg" in instead, (mrn, at, stored)


def test_the_line_that_was_rewritten_restates_every_other_reading_exactly():
    """What licenses the rewrite: the rest of the line is the chart, figure for figure."""
    charts = _every_chart()
    for mrn, at, _, _ in AS_THE_LINE_RESTATES_THE_CHART_ROW:
        visit = next(one for one in charts[mrn]
                     if (one.get("metadata") or {}).get("event_index") == at)
        written = visit["note"]["note"]["objective"].replace("\u202f", " ")
        vitals = visit.get("vitals") or {}
        held = [name for name in A_READING_THE_LINE_RESTATES
                if vitals.get(name) is not None and str(vitals[name]) in written]
        assert len(held) == IT_RESTATES_THE_ROW_AT, (mrn, at, held)


def test_the_drift_these_rows_correct_is_under_a_kilogram():
    """A larger gap is a different question, which the ten-kilogram rule is there to ask."""
    weight = re.compile(r"(\d+(?:\.\d+)?)\s*kg")
    for _, _, was, instead in AS_THE_LINE_RESTATES_THE_CHART_ROW:
        before, after = (weight.search(one.replace("\u202f", " ")) for one in (was, instead))
        assert before and after, (was, instead)
        assert abs(float(before.group(1)) - float(after.group(1))) < 1.0, (was, instead)
