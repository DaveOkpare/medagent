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
    AS_THE_RATE_FOLLOWS_THE_BODY,
    A_CHILDS_CASE_IN_AN_ADULT_RECORD,
    A_MEASURED_WEIGHT,
    TheBodyTheChartWeighed,
    IT_IS_A_TARGET_OR_A_CRITERION,
    IT_IS_READ_AGAINST_A_GROWTH_CHART,
    STATES_A_BODY_MASS_INDEX,
    THE_SAME_BODY_WITHIN_CM,
    THE_SAME_BODY_WITHIN_INDEX,
    the_arrival_weight_corrected,
    the_body_mass_index_of,
    the_body_weighed_at,
    the_index_corrected,
    the_statures_corrected,
    the_template_weights_corrected,
    the_weights_corrected,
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


def _as_the_prose_reads(written: str) -> TheBodyTheChartWeighed:
    """A body of 60.0 kg weighed at 1.65 m, last weighed at 58.0, for reading one sentence."""
    return TheBodyTheChartWeighed(60.0, 58.0, 165.0)


def test_a_figure_states_the_weighing_its_own_visit_took():
    """The commonest case, and the one the rule is built to leave alone."""
    assert TheBodyTheChartWeighed(60.0, None, None).is_a_weighing("60.0")


def test_a_figure_states_the_weighing_rounded_to_the_precision_the_prose_used():
    """A note writes "53 kg" for a chart of 52.7, which is the scale read to the nearest kilogram."""
    weighed = TheBodyTheChartWeighed(52.7, None, None)
    assert weighed.is_a_weighing("53")
    assert not weighed.is_a_weighing("52.8")


def test_a_figure_states_the_weighing_the_record_took_before_it():
    """A note may quote the last weighing: the body does not change between two clinic visits."""
    assert TheBodyTheChartWeighed(60.0, 58.0, None).is_a_weighing("58.0")
    assert not TheBodyTheChartWeighed(60.0, 58.0, None).is_a_weighing("55.0")


def test_a_figure_states_no_weighing_when_the_record_took_only_one():
    """With nothing before it, only this visit's reading is a weighing."""
    assert not TheBodyTheChartWeighed(60.0, None, None).is_a_weighing("58.0")


def test_the_last_weighing_is_the_most_recent_one_before_this_visit():
    """The offsets are written in mixed units, and the records do not list them in order."""
    events = (
        {"metadata": {"date_offset": "-8 years"}, "vitals": {"weight_kg": 50.0}},
        {"metadata": {"date_offset": "-3 weeks"}, "vitals": {"weight_kg": 60.0}},
        {"metadata": {"date_offset": "-75 months"}, "vitals": {"weight_kg": 55.0}},
    )
    assert the_body_weighed_at(events, events[1]).at_the_last_weighing_kg == 55.0
    assert the_body_weighed_at(events, events[2]).at_the_last_weighing_kg == 50.0
    assert the_body_weighed_at(events, events[0]).at_the_last_weighing_kg is None


def test_a_visit_with_no_date_reads_every_other_weighing_as_earlier():
    """An unreadable offset cannot order the record, so nothing is ruled out as later."""
    events = (
        {"metadata": {"date_offset": None}, "vitals": {"weight_kg": 60.0}},
        {"metadata": {"date_offset": "-3 weeks"}, "vitals": {"weight_kg": 55.0}},
    )
    assert the_body_weighed_at(events, events[0]).at_the_last_weighing_kg == 55.0


def test_a_past_tense_weighing_is_a_measured_weight():
    """"She weighed 78 kg" is the commonest voice these notes use, and carried forty-seven figures."""
    found = A_MEASURED_WEIGHT.search("On arrival she weighed 78 kg and was alert.")
    assert found and found.group("figure") == "78"


def test_every_voice_the_notes_weigh_in_is_matched():
    """Each of the five spellings the corpus writes states a weight the chart answers for."""
    for sentence in ("He weighs 52.3 kg.", "Weight 52.3 kg, height 160 cm.",
                     "She weighed 52.3 kg today.", "weighing 52.3 kg at the clinic",
                     "a weight of 52.3 kg on the ward scale"):
        found = A_MEASURED_WEIGHT.search(sentence)
        assert found and found.group("figure") == "52.3", sentence


def test_a_dialysis_session_may_write_two_weights_and_keep_both():
    """The chart holds one of the pair, so the other is the session's companion figure."""
    written = "Post-dialysis: BP 132/78 mmHg, weight 55.5 kg (pre-dialysis weight 60.0 kg)."
    assert the_weights_corrected(written, _as_the_prose_reads(written)) == written


def test_a_target_dry_weight_is_an_instruction_and_not_a_reading():
    """Nothing was weighed: the figure is what the dialysis prescription is aiming at."""
    written = "Initiate thrice-weekly haemodialysis, target dry weight 55 kg."
    assert the_weights_corrected(written, _as_the_prose_reads(written)) == written


def test_a_baseline_quoted_after_the_reading_is_not_the_reading():
    """"a slight reduction from her baseline weight of 58.5 kg" compares, and does not measure."""
    written = ("She weighs 60.0 kg and measures 165 cm, a slight reduction from her baseline "
               "weight of 58.5 kg.")
    assert the_weights_corrected(written, _as_the_prose_reads(written)) == written


def test_a_reference_written_after_a_reading_does_not_exempt_the_reading():
    """"Weight 70.0 kg (baseline 68 kg)" states today's weight first, and it answers to the chart."""
    written = "Weight 70.0 kg (baseline 68 kg). General: febrile."
    assert the_weights_corrected(written, _as_the_prose_reads(written)) == \
        "Weight 60.0 kg (baseline 68 kg). General: febrile."


def test_the_weight_a_baby_was_born_at_is_not_the_mothers_visit_weight():
    """A birth weight is the figure the record starts from, and no chart row contradicts it."""
    written = "Mother reports that Zanele, born at 33 weeks gestation weighing 1.8 kg, is 6 days old."
    assert the_weights_corrected(written, _as_the_prose_reads(written)) == written


def test_only_the_arrival_weight_of_a_stay_answers_to_the_chart():
    """The chart's weight is the admission reading, and the later days are weighed on their own."""
    written = ("Day 1 (06:00): On arrival she weighed 70.0 kg. Day 3: Diuresis continued, "
               "weight 58.5 kg.")
    assert the_arrival_weight_corrected(written, _as_the_prose_reads(written)) == (
        "Day 1 (06:00): On arrival she weighed 60.0 kg. Day 3: Diuresis continued, "
        "weight 58.5 kg.")


def test_a_narrative_that_starts_on_a_later_day_keeps_its_first_weight():
    """Nothing in it is the arrival reading, so the chart answers for none of its figures."""
    written = "Day 3: Clinical status stable, weight 70.0 kg, no ascites."
    assert the_arrival_weight_corrected(written, _as_the_prose_reads(written)) == written


def test_a_day_marker_after_a_literal_backslash_still_marks_a_later_day():
    """This corpus writes a literal backslash and `n` between days, leaving no word boundary."""
    written = "Day 1 - arrival.\\nDay 2 - stable, weight 70.0 kg."
    assert the_arrival_weight_corrected(written, _as_the_prose_reads(written)) == written


def test_a_stay_keeps_no_weight_ten_kilograms_from_the_body_admitted():
    """Whatever day the line describes, no day of it took a reading that far from the chart's."""
    written = "Day 4: discharged home, weight 45.0 kg."
    assert the_template_weights_corrected(written, _as_the_prose_reads(written)) == \
        "Day 4: discharged home, weight 60.0 kg."


def test_a_later_day_within_ten_kilograms_keeps_the_weight_it_measured():
    """The five days PT000220 walks down from 66.1 to 64.5 kg are the diuresis, not a drift."""
    written = "Day 5: euvolaemic, weight 58.5 kg, walking independently."
    assert the_template_weights_corrected(written, _as_the_prose_reads(written)) == written


def test_an_index_beside_a_corrected_weight_is_computed_from_the_chart_again():
    """An index describes the body the weight names, so it follows the weight that moved."""
    written = "Weight 70.0 kg, height 165 cm, BMI 25.7 kg/m2."
    assert the_weights_corrected(written, _as_the_prose_reads(written)) == \
        "Weight 60.0 kg, height 165 cm, BMI 22.0 kg/m2."


def test_every_rate_restating_a_fixed_dose_is_the_chart_body_arithmetic():
    """A vaccine's volume is fixed, so the rate beside it is the dose over the stored weight."""
    charts = _every_chart()
    volume_over_weight = re.compile(
        r"(\d+(?:\.\d+)?)\s*mL[^.;]{0,40}?≈?\s*(\d+(?:\.\d+)?)\s*mL/kg")
    for mrn, at, was, instead in AS_THE_RATE_FOLLOWS_THE_BODY:
        visit = next(one for one in charts[mrn]
                     if (one.get("metadata") or {}).get("event_index") == at)
        stored = (visit.get("vitals") or {}).get("weight_kg")
        found = volume_over_weight.search(instead.replace(" ", " "))
        assert found, instead
        dose, rate = float(found.group(1)), float(found.group(2))
        assert abs(dose / stored - rate) < 0.001, (mrn, at, dose, rate, stored)


def test_no_rate_row_leaves_its_passage_behind():
    """A row whose words have gone silently stops correcting anything."""
    charts = _every_chart()
    for mrn, at, was, instead in AS_THE_RATE_FOLLOWS_THE_BODY:
        visit = next(one for one in charts[mrn]
                     if (one.get("metadata") or {}).get("event_index") == at)
        written = " ".join(one for one in visit["note"]["note"].values() if isinstance(one, str))
        assert instead in written, (mrn, at, instead)
        assert was not in written, (mrn, at, was)
