"""A child's growth record says what the chart beside it measured.

Four notes called a weight "below the 3rd centile for age" against a weight at or above the
median, two called a length appropriate for an age its own third centile is above, and four visits
carried the profile's current height into a visit months earlier.
"""

import functools
import json
import pathlib
import re

import pytest

from data.lab_values import outside_range
from sampling.let_a_childs_growth_record_agree_with_its_chart import (
    A_CLAIM_SETTLED,
    A_DOSE_SETTLED,
    A_FALL_WORTH_READING_CM,
    A_FIGURE_SETTLED,
    A_QUOTED_FIGURE_SETTLED,
    A_RATE_SCALED_WITH_ITS_HEIGHT,
    IT_IS_A_FILTRATION_RATE,
    the_claim_settled,
    the_dose_settled,
    the_cohort_of,
    the_figure_settled,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}
CLAIMS_THE_CHART_REFUTED = 13
SENTENCES_QUOTING_A_MOVED_FIGURE = 8
FIGURES_TAKEN_FROM_THE_PROFILE = 7
DOSES_RECOMPUTED_FROM_A_MOVED_WEIGHT = 3
RATES_SCALED_WITH_A_HEIGHT = 2
GROWING_AGE_YEARS = 18
WHAT_ROUNDING_TO_A_WHOLE_RATE_ALLOWS = 1.0
A_DAY_PER = {"day": 1, "days": 1, "week": 7, "weeks": 7,
             "month": 30.4, "months": 30.4, "year": 365.0, "years": 365.0}
AN_OFFSET = re.compile(r"(-?\d+(?:\.\d+)?)\s*(day|days|week|weeks|month|months|year|years)")
# The doses PT000100's visit 7 computes, which rest on a weight this pass does not move.
A_DOSE_RESTING_ON_AN_UNMOVED_WEIGHT = ("≈186 mL", "2 mg/kg")
# A weight said to be below a centile, as distinct from a length said to be. The charset
# readmits a full stop before a digit, or it cannot cross the "2.1" of the weight itself.
A_WEIGHT_BELOW_A_CENTILE = re.compile(
    r"[Ww]eight(?:(?!length)(?:[^.;]|\.(?=\d))){0,40}below the 3rd centile", re.I)


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts and profiles once: each chart is tens of megabytes."""
    chart_file, profile_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / profile_file).read_text(encoding="utf-8")))


def _days_back(offset):
    found = AN_OFFSET.search(offset or "")
    return abs(float(found.group(1))) * A_DAY_PER[found.group(2)] if found else None


def _children():
    for cohort in COHORTS:
        chart, profiles = _cohort(cohort)
        for profile in profiles:
            age, mrn = profile.get("age"), str(profile["mrn_no"])
            if isinstance(age, (int, float)) and age <= GROWING_AGE_YEARS and mrn in chart:
                yield cohort, mrn, profile, chart[mrn]


def _heights_in_order(events):
    measured = [(-_days_back(one["metadata"].get("date_offset")),
                 one["metadata"]["event_index"], (one.get("vitals") or {}).get("height_cm"))
                for one in events if _days_back(one["metadata"].get("date_offset")) is not None
                and (one.get("vitals") or {}).get("height_cm")]
    return sorted(measured)


def _the_passage(mrn, at, field):
    events = _cohort(the_cohort_of(mrn))[0][mrn]
    return ((the_visit_at(events, at).get("note") or {}).get("note") or {}).get(field) or ""


def _the_vitals(mrn, at):
    events = _cohort(the_cohort_of(mrn))[0][mrn]
    return the_visit_at(events, at).get("vitals") or {}


def test_the_roster_is_the_class_that_was_measured():
    assert len(A_CLAIM_SETTLED) == CLAIMS_THE_CHART_REFUTED
    assert len(A_QUOTED_FIGURE_SETTLED) == SENTENCES_QUOTING_A_MOVED_FIGURE
    assert len(A_FIGURE_SETTLED) == FIGURES_TAKEN_FROM_THE_PROFILE
    assert len(A_RATE_SCALED_WITH_ITS_HEIGHT) == RATES_SCALED_WITH_A_HEIGHT
    assert len(A_DOSE_SETTLED) == DOSES_RECOMPUTED_FROM_A_MOVED_WEIGHT


@pytest.mark.parametrize("row", (*A_CLAIM_SETTLED, *A_QUOTED_FIGURE_SETTLED),
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.field}")
def test_every_claim_reads_the_way_the_chart_measures(row):
    assert row.instead in _the_passage(row.mrn, row.at, row.field)
    assert row.was not in _the_passage(row.mrn, row.at, row.field)


@pytest.mark.parametrize("row", A_FIGURE_SETTLED,
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.metric}")
def test_every_figure_is_the_one_its_neighbours_give(row):
    assert _the_vitals(row.mrn, row.at).get(row.metric) == row.instead


@pytest.mark.parametrize("row", A_FIGURE_SETTLED,
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.metric}")
def test_no_moved_figure_is_still_the_profiles_own(row):
    _, profiles = _cohort(the_cohort_of(row.mrn))
    profile = next(one for one in profiles if one["mrn_no"] == row.mrn)
    if row.metric in profile:
        assert _the_vitals(row.mrn, row.at)[row.metric] != profile[row.metric]


def test_no_childs_charted_height_falls_between_visits():
    for _, mrn, _, events in _children():
        measured = _heights_in_order(events)
        for (_, before, taller), (_, after, shorter) in zip(measured, measured[1:]):
            assert shorter >= taller - A_FALL_WORTH_READING_CM, (mrn, before, after)


def test_no_visit_holds_a_profile_height_a_later_visit_undercuts():
    for _, mrn, profile, events in _children():
        measured = _heights_in_order(events)
        for position, (_, at, height) in enumerate(measured):
            later = [one[2] for one in measured[position + 1:]]
            if not later or height != profile.get("height_cm"):
                continue
            assert min(later) >= height - A_FALL_WORTH_READING_CM, (mrn, at)


def test_a_sub_centimetre_fall_is_measurement_variation_not_a_fault():
    """Eleven such falls remain against 685 rises, which is how a child is measured twice."""
    assert A_FALL_WORTH_READING_CM == 2.0
    falls = sum(1 for _, _, _, events in _children()
                for (_, _, taller), (_, _, shorter) in zip(_heights_in_order(events),
                                                            _heights_in_order(events)[1:])
                if shorter < taller)
    assert falls


@pytest.mark.parametrize("mrn,at,was,instead", A_RATE_SCALED_WITH_ITS_HEIGHT,
                         ids=lambda one: str(one))
def test_every_moved_rate_is_scaled_with_the_height_it_was_computed_from(mrn, at, was, instead):
    moved = next(one for one in A_FIGURE_SETTLED
                 if (one.mrn, one.at, one.metric) == (mrn, at, "height_cm"))
    wanted = was * moved.instead / moved.was
    reported = [float(re.match(r"\d+", str(metric["observed_value"])).group(0))
                for panel in the_visit_at(_cohort(the_cohort_of(mrn))[0][mrn], at)["lab_results"]
                for metric in panel.get("metrics") or ()
                if IT_IS_A_FILTRATION_RATE.search(str(metric.get("name") or ""))]
    assert reported
    for rate in reported:
        assert abs(rate - wanted) <= WHAT_ROUNDING_TO_A_WHOLE_RATE_ALLOWS, (mrn, rate, wanted)
        assert rate == instead


@pytest.mark.parametrize("mrn,at,was,instead", A_RATE_SCALED_WITH_ITS_HEIGHT,
                         ids=lambda one: str(one))
def test_every_moved_rate_is_flagged_against_its_own_band(mrn, at, was, instead):
    for panel in the_visit_at(_cohort(the_cohort_of(mrn))[0][mrn], at)["lab_results"]:
        for metric in panel.get("metrics") or ():
            if not IT_IS_A_FILTRATION_RATE.search(str(metric.get("name") or "")):
                continue
            assert bool(metric.get("is_abnormal")) == outside_range(
                str(metric["observed_value"]), str(metric["reference_range"])), mrn


def test_no_infant_note_calls_a_weight_below_a_centile_its_chart_puts_above_it():
    """The claim survives in one record only, and `let_the_preterm_weight_...` made it true there."""
    claimed = [(mrn, one["metadata"]["event_index"], (one.get("vitals") or {}).get("weight_kg"))
               for _, mrn, profile, events in _children() if (profile.get("age") or 9) < 1.0
               for one in events
               if A_WEIGHT_BELOW_A_CENTILE.search(" ".join(
                   text for text in ((one.get("note") or {}).get("note") or {}).values()
                   if isinstance(text, str)))]
    assert [one[0] for one in claimed] == ["PT000454"]
    assert claimed[0][2] < 2.7


def test_the_heart_failure_stays_where_the_faltering_went():
    """A large shunt at two months is the tachypnoea, the murmur and the hepatomegaly."""
    for mrn, at in (("PT000064", 3), ("PT000225", 2)):
        whole = " ".join(text for text in
                         ((the_visit_at(_cohort("train")[0][mrn], at).get("note") or {})
                          .get("note") or {}).values() if isinstance(text, str))
        assert "early heart failure" in whole
        assert "failure to thrive" not in whole.split("referral")[0]
        assert "hepatomegaly" in whole.lower()


def test_the_well_child_check_agrees_with_the_cardiology_note_beside_it():
    assert "above the 50th centile for age" in _the_passage("PT000064", 3, "objective")
    assert "above the 50th centile for her age" in _the_passage("PT000064", 4, "objective")


# The rule each of PT000064's visit-6 orders states in its own sentence.
A_RULE_THE_SENTENCE_STATES = {"ceftriaxone": 75.0, "paracetamol": 15.0, "Ringer's lactate": 20.0}
WHAT_A_WARD_ROUNDS_A_DOSE_TO = 0.08


@pytest.mark.parametrize("row", A_DOSE_SETTLED, ids=lambda row: f"{row.mrn}-{row.at}-{row.drug}")
def test_every_recomputed_dose_is_its_own_rule_on_the_charted_weight(row):
    """Each sentence states a per-kilogram rule, and the order now reads it off the chart."""
    event = the_visit_at(_cohort(the_cohort_of(row.mrn))[0][row.mrn], row.at)
    order = next(one for one in event["medications"]
                 if str(one["drug_name"]).lower() == row.drug.lower())
    assert order["dosage"] == row.instead
    wanted = A_RULE_THE_SENTENCE_STATES[row.drug] * event["vitals"]["weight_kg"]
    assert abs(order["dosage"] - wanted) <= WHAT_A_WARD_ROUNDS_A_DOSE_TO * wanted


def test_every_recomputed_dose_is_the_figure_its_own_sentence_quotes():
    """An order and the sentence beside it name one dose, which they did not before."""
    plan = _the_passage("PT000064", 6, "plan")
    for drug, dose in (("ceftriaxone", 500), ("paracetamol", 100)):
        assert f"{drug} {dose}\u202fmg" in plan.replace("IV ", "")
    assert "150\u202fmL" not in plan
    assert "130\u202fmL" in plan


def test_the_baseline_weight_is_the_one_the_record_had_recorded():
    """Its note calls the figure a baseline, and a baseline is a weight already in the chart."""
    events = _cohort(the_cohort_of("PT000064"))[0]["PT000064"]
    charted = [(one["metadata"]["event_index"], (one.get("vitals") or {}).get("weight_kg"))
               for one in events]
    at_six = dict(charted)[6]
    assert "Weight 6.6\u202fkg (baseline)" in _the_passage("PT000064", 6, "objective")
    assert at_six == 6.6
    assert at_six in [weight for at, weight in charted if at < 6]


def test_the_doses_resting_on_an_unmoved_weight_are_untouched():

    """PT000100's weight is monotone, so only its height and head move."""
    plan = _the_passage("PT000100", 7, "plan")
    assert all(words in plan for words in A_DOSE_RESTING_ON_AN_UNMOVED_WEIGHT)
    assert _the_vitals("PT000100", 7)["weight_kg"] == 9.3


def test_a_claim_already_written_is_not_written_twice():
    row = A_CLAIM_SETTLED[0]
    assert the_claim_settled({"note": {"note": {row.field: row.instead}}}, row) is False


def test_a_claim_whose_words_are_gone_is_refused():
    row = A_CLAIM_SETTLED[0]
    with pytest.raises(ValueError):
        the_claim_settled({"note": {"note": {row.field: "nothing of the sort"}}}, row)


def test_a_figure_already_charted_is_not_charted_twice():
    row = A_FIGURE_SETTLED[0]
    assert the_figure_settled({"vitals": {row.metric: row.instead}}, row) is False


def test_a_figure_that_is_neither_measurement_is_refused():
    row = A_FIGURE_SETTLED[0]
    with pytest.raises(ValueError):
        the_figure_settled({"vitals": {row.metric: 1.0}}, row)


def test_the_cohort_is_read_off_the_record_prefix():
    assert the_cohort_of("EV000001") == "eval"
    assert the_cohort_of("PT000064") == "train"
