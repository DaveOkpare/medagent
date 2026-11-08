"""A preterm infant's charted weight follows the birth weight their own note states.

Three notes state a birth weight. PT000388 and PT000064 are consistent with the weight charted
beside them; PT000454 was charted at 3.5 kg six days after a stated birth weight of 1.8 kg.
"""

import functools
import json
import pathlib
import re

import pytest

from sampling.let_the_preterm_weight_follow_its_stated_birth_weight import (
    AS_CHARTED,
    A_FIRST_VISIT_PLAN_SETTLED,
    A_NOTE_HIGHLIGHT_SETTLED,
    A_PASSAGE_SETTLED,
    A_SUMMARY_SETTLED,
    A_WEIGHT_CHARTED,
    DATED,
    WHAT_THE_PROFILE_WEIGHS_NOW,
    WHOSE_WEIGHT_IT_IS,
    the_dose_settled,
    the_note_highlight_settled,
    the_passage_settled,
    the_planned_visit_at,
    the_summary_settled,
    the_visit_at,
    the_weight_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}
VISITS_THE_WEIGHT_MOVED = 3
SENTENCES_QUOTING_IT = 7
PLAN_WORDS_A_FIRST_VISIT_CANNOT_USE = 3
# What her note states she was born at, and the day of life each visit is dated to.
BORN_WEIGHING_KG = 1.8
A_VISIT_IS_DAYS_OLD = {1: 6, 2: 7, 3: 21}
# A preterm infant is grown at 15 to 20 grams a kilogram a day, so below that is suboptimal.
THE_RATE_A_PRETERM_IS_GROWN_AT = 15.0
# World Health Organization weight-for-age, girls, at three weeks.
THE_THIRD_CENTILE_AT_THREE_WEEKS_KG = 2.7
# What a preterm infant is supplemented iron at, in milligrams a kilogram a day.
AN_IRON_DOSE_FOR_A_PRETERM = (2.0, 4.0)
THE_ANTIPYRETIC_RULE_MG_PER_KG = 15.0
WHAT_ROUNDING_A_WHOLE_MILLIGRAM_ALLOWS = 1.0
# Every infant a note gives a birth weight, and the gain no newborn exceeds.
A_NOTE_STATING_A_BIRTH_WEIGHT = re.compile(
    r"born\s+at\s+\d{2}\s*weeks?[^.;]{0,40}?weighing\s+(\d+(?:\.\d+)?)\s*kg", re.I)
AN_AGE_IN_DAYS = re.compile(r"is\s+now\s+(\d{1,2})\s*(day|days|week|weeks)[\s‑-]*old", re.I)
A_DAY_PER = {"day": 1, "days": 1, "week": 7, "weeks": 7}
THE_FASTEST_A_NEWBORN_GAINS_G_PER_KG_DAY = 40.0


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts and profiles once: each chart is tens of megabytes."""
    chart_file, profile_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / profile_file).read_text(encoding="utf-8")))


def _hers():
    chart, profiles = _cohort("train")
    profile = next(one for one in profiles if one["mrn_no"] == WHOSE_WEIGHT_IT_IS)
    return chart[WHOSE_WEIGHT_IT_IS], profile


def _passage(at, field):
    events, _ = _hers()
    return ((the_visit_at(events, at).get("note") or {}).get("note") or {}).get(field) or ""


def _figure_after(text, words):
    return float(re.search(rf"{words}\s*(\d+(?:\.\d+)?)", text).group(1))


def test_the_roster_is_the_class_that_was_measured():
    assert len(A_WEIGHT_CHARTED) == VISITS_THE_WEIGHT_MOVED
    assert len(A_PASSAGE_SETTLED) == SENTENCES_QUOTING_IT
    assert len(A_FIRST_VISIT_PLAN_SETTLED) == PLAN_WORDS_A_FIRST_VISIT_CANNOT_USE


@pytest.mark.parametrize("at,weighs", A_WEIGHT_CHARTED, ids=lambda one: str(one))
def test_every_visit_charts_the_weight_the_birth_weight_gives(at, weighs):
    events, _ = _hers()
    assert (the_visit_at(events, at).get("vitals") or {}).get("weight_kg") == weighs


@pytest.mark.parametrize("row", A_PASSAGE_SETTLED, ids=lambda row: f"{row.at}-{row.field}")
def test_every_sentence_quotes_the_charted_weight(row):
    assert row.instead in _passage(row.at, row.field)
    assert row.was not in _passage(row.at, row.field)


def test_no_visit_still_charts_the_weight_the_birth_weight_forbids():
    events, _ = _hers()
    assert AS_CHARTED not in [(one.get("vitals") or {}).get("weight_kg") for one in events]


def test_the_profile_weighs_what_the_last_visit_leads_to():
    events, profile = _hers()
    assert profile["weight_kg"] == WHAT_THE_PROFILE_WEIGHS_NOW
    assert profile["weight_kg"] > max(A_WEIGHT_CHARTED, key=lambda one: one[0])[1]


@pytest.mark.parametrize("at,weighs", A_WEIGHT_CHARTED, ids=lambda one: str(one))
def test_every_charted_weight_is_a_suboptimal_gain_from_birth(at, weighs):
    """Her mother reports slow gain and her assessment calls the growth suboptimal."""
    rate = (weighs - BORN_WEIGHING_KG) * 1000 / A_VISIT_IS_DAYS_OLD[at] / BORN_WEIGHING_KG
    assert 0 < rate < THE_RATE_A_PRETERM_IS_GROWN_AT


def test_the_stated_rate_is_the_arithmetic_of_the_first_visit():
    stated = _figure_after(_passage(1, "objective"), "gain")
    charted = dict(A_WEIGHT_CHARTED)[1]
    rate = (charted - BORN_WEIGHING_KG) * 1000 / A_VISIT_IS_DAYS_OLD[1] / BORN_WEIGHING_KG
    assert abs(stated - rate) <= 1.0


def test_the_third_centile_claim_is_true_of_the_weight_beside_it():
    assert "below the 3rd centile for age" in _passage(3, "objective")
    assert dict(A_WEIGHT_CHARTED)[3] < THE_THIRD_CENTILE_AT_THREE_WEEKS_KG


def test_the_visit_is_dated_by_its_own_day_not_by_the_infants_age():
    events, profile = _hers()
    assert (the_visit_at(events, 3).get("metadata") or {}).get("date_offset") == DATED
    planned = next(one for one in profile["expected_event_timeline"] if one["event_index"] == 3)
    assert planned["planned_date_offset"] == DATED
    assert "3‑week‑old" in _passage(3, "subjective")


def test_the_antipyretic_is_its_own_rule_on_the_charted_weight():
    events, _ = _hers()
    order = next(one for one in the_visit_at(events, 3)["medications"]
                 if one["drug_name"] == "paracetamol")
    wanted = THE_ANTIPYRETIC_RULE_MG_PER_KG * dict(A_WEIGHT_CHARTED)[3]
    assert abs(order["dosage"] - wanted) <= WHAT_ROUNDING_A_WHOLE_MILLIGRAM_ALLOWS
    assert f"≈{order['dosage']:g} mg" in _passage(3, "plan")


def test_the_highlight_quotes_the_order_it_was_built_from():
    events, profile = _hers()
    order = next(one for one in the_visit_at(events, 3)["medications"]
                 if one["drug_name"] == "paracetamol")
    planned = next(one for one in profile["expected_event_timeline"] if one["event_index"] == 3)
    highlights = planned["key_highlights"]["medication_highlights"]
    assert f"paracetamol {order['dosage']:g} mg {order['frequency']}" in highlights


def test_the_iron_is_inside_the_range_a_preterm_is_supplemented_at():
    """At 3.5 kg the sentence read 1.4 mg/kg/day, below the range; at 1.9 kg it is inside it."""
    stated = _figure_after(_passage(2, "plan"), "≈")
    per_kg = _figure_after(_passage(2, "plan").split("ferrous")[1], "≈")
    least, most = AN_IRON_DOSE_FOR_A_PRETERM
    assert least <= per_kg <= most
    assert stated > per_kg


def test_each_per_kilogram_figure_is_the_arithmetic_of_the_charted_weight():
    plan, charted = _passage(2, "plan"), dict(A_WEIGHT_CHARTED)[2]
    assert abs(_figure_after(plan, "≈") - 400.0 / charted) <= 1.0
    assert abs(_figure_after(plan.split("ferrous")[1], "≈") - 5.0 / charted) <= 0.1


def test_the_heights_are_left_whole():
    """One figure carried across visits close together is this corpus's convention."""
    events, _ = _hers()
    assert {(one.get("vitals") or {}).get("height_cm") for one in events} == {45.8}


def test_the_sibling_record_on_the_same_template_is_left_alone():
    """PT000388 states the same birth weight and its chart already agrees with it."""
    chart, _ = _cohort("train")
    assert [(one.get("vitals") or {}).get("weight_kg") for one in chart["PT000388"]] == \
        [4.0, 4.0, 4.6, 4.6]


def test_no_note_states_a_birth_weight_its_chart_cannot_have_come_from():
    read = 0
    for cohort in COHORTS:
        chart, _ = _cohort(cohort)
        for mrn, events in chart.items():
            for event in events:
                body = (event.get("note") or {}).get("note") or {}
                text = " ".join(one for one in body.values() if isinstance(one, str))
                stated = A_NOTE_STATING_A_BIRTH_WEIGHT.search(text)
                aged = AN_AGE_IN_DAYS.search(text)
                charted = (event.get("vitals") or {}).get("weight_kg")
                if not (stated and aged and charted):
                    continue
                read += 1
                born = float(stated.group(1))
                days = float(aged.group(1)) * A_DAY_PER[aged.group(2).lower()]
                ceiling = born * (1 + THE_FASTEST_A_NEWBORN_GAINS_G_PER_KG_DAY / 1000 * days)
                assert charted <= ceiling, (mrn, charted, ceiling)
    assert read


def test_a_weight_already_charted_is_not_charted_twice():
    at, weighs = A_WEIGHT_CHARTED[0]
    assert the_weight_settled({"vitals": {"weight_kg": weighs}}, weighs) is False


def test_a_weight_that_is_neither_figure_is_refused():
    _, weighs = A_WEIGHT_CHARTED[0]
    with pytest.raises(ValueError):
        the_weight_settled({"vitals": {"weight_kg": 9.9}}, weighs)


def test_a_sentence_already_written_is_not_written_twice():
    row = A_PASSAGE_SETTLED[0]
    assert the_passage_settled({"note": {"note": {row.field: row.instead}}}, row) is False


def test_a_sentence_whose_words_are_gone_is_refused():
    row = A_PASSAGE_SETTLED[0]
    with pytest.raises(ValueError):
        the_passage_settled({"note": {"note": {row.field: "nothing of the sort"}}}, row)


def test_a_visit_with_no_such_order_is_refused():
    with pytest.raises(ValueError):
        the_dose_settled({"medications": [{"drug_name": "ferrous sulfate", "dosage": 5.0}]})


def test_every_brief_summary_quotes_the_charted_weight():
    """`extract_details_context` hands these to the brief generator unaltered."""
    _, profile = _hers()
    for row in A_SUMMARY_SETTLED:
        summary = the_planned_visit_at(profile, row.at)["encounter_summary"]
        assert row.instead in summary
        assert row.was not in summary


def test_every_brief_highlight_quotes_the_charted_weight():
    _, profile = _hers()
    for row in A_NOTE_HIGHLIGHT_SETTLED:
        highlights = the_planned_visit_at(profile, row.at)["key_highlights"]["note_highlights"]
        assert row.instead in highlights
        assert row.was not in highlights


def test_no_brief_of_hers_still_quotes_the_weight_the_birth_weight_forbids():
    _, profile = _hers()
    for planned in profile["expected_event_timeline"]:
        whole = json.dumps(planned, ensure_ascii=False)
        assert f"{AS_CHARTED:g} kg" not in whole, planned["event_index"]
        assert "2.1 kg (gain 18" not in whole, planned["event_index"]


def test_each_brief_states_the_day_of_life_its_own_visit_is_dated_to():
    _, profile = _hers()
    for at, days in A_VISIT_IS_DAYS_OLD.items():
        summary = the_planned_visit_at(profile, at)["encounter_summary"]
        if "old," not in summary:
            continue
        said = re.search(r"now (\d+) (day|week)s? old", summary)
        assert said, at
        counted = int(said.group(1)) * (1 if said.group(2) == "day" else 7)
        assert counted == days, (at, counted, days)


def test_the_leaked_clause_states_the_figures_its_own_visit_charts():
    """Its blood pressure was visit 2's already; its weight and temperature were not."""
    events, profile = _hers()
    summary = the_planned_visit_at(profile, 2)["encounter_summary"]
    vitals = the_visit_at(events, 2)["vitals"]
    assert f"weight {vitals['weight_kg']:g} kg" in summary
    assert f"temperature {vitals['Temp_celsius']:g} \u00b0C" in summary
    assert f"blood pressure {vitals['BP']} mmHg" in summary


def test_a_summary_already_written_is_not_written_twice():
    row = A_SUMMARY_SETTLED[0]
    assert the_summary_settled({"encounter_summary": row.instead}, row) is False


def test_a_summary_whose_words_are_gone_is_refused():
    row = A_SUMMARY_SETTLED[0]
    with pytest.raises(ValueError):
        the_summary_settled({"encounter_summary": "nothing of the sort"}, row)


def test_a_highlight_already_written_is_not_written_twice():
    row = A_NOTE_HIGHLIGHT_SETTLED[0]
    planned = {"key_highlights": {"note_highlights": [row.instead]}}
    assert the_note_highlight_settled(planned, row) is False


def test_a_planned_visit_the_timeline_lacks_is_refused():
    with pytest.raises(ValueError):
        the_planned_visit_at({"expected_event_timeline": []}, 1)


@pytest.mark.parametrize("row", A_FIRST_VISIT_PLAN_SETTLED, ids=lambda row: repr(row.was)[:28])
def test_the_first_visit_commences_what_it_does_not_continue(row):
    assert row.instead in _passage(row.at, row.field)
    assert row.was not in _passage(row.at, row.field)


def test_the_first_visit_no_longer_asks_for_what_it_has_just_started():
    """Its own fourth item asked for both supplements "from 2 weeks of age"."""
    plan = _passage(1, "plan")
    assert "from 2\u202fweeks of age" not in plan
    assert "Continue cholecalciferol" not in plan
    assert "Continue ferrous sulfate" not in plan
    for drug in ("cholecalciferol", "ferrous sulfate"):
        assert f"Commence {drug}" in plan


def test_the_second_visit_does_continue_them():
    """It is a day later, so by then there is something to continue."""
    plan = _passage(2, "plan")
    assert "Continue cholecalciferol" in plan
    assert "Continue ferrous sulfate" in plan


def test_both_supplements_are_ordered_at_the_visit_that_commences_them():
    events, _ = _hers()
    ordered = {str(one["drug_name"]).lower() for one in the_visit_at(events, 1)["medications"]}
    assert {"cholecalciferol", "ferrous sulfate"} <= ordered
