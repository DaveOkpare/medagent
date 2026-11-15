"""A note's weight category is the one the body mass index beside it names.

327 clauses name a category next to their own index. 306 agree with the World Health
Organization's bands; of the 21 that did not, 18 restate a registered "Obesity" on the patient's
problem list and three compute the category from the index alone.
"""

import functools
import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_the_weight_category_be_the_one_the_index_names import (
    A_CATEGORY_SETTLED,
    WHERE_THE_PLAN_SUMS_IT_UP,
    settled,
    the_passage_holding,
    the_plan_item_at,
    the_category_of,
    the_cohort_of,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}
CLAUSES_THE_INDEX_RENAMES = 8
A_REGISTERED_OBESITY = "Obesity"
# The patients whose clause was left whole because their problem list carries the condition.
RESTATING_THE_PROBLEM_LIST = ("PT000200", "PT000222", "PT000227", "PT000321", "PT000323",
                              "PT000364", "PT000369", "PT000469", "PT000472")
# Grown with the seventy-five patients `let_a_serial_catastrophe_go_to_its_own_patient`
# minted to take the surplus severe presentations off the records carrying too many. The
# count is the population's rather than a new kind of fault.
PATIENTS_LISTED_OBESE = 98
LISTED_OBESE_WHO_REACH_THE_BAND = 72
A_CATEGORY_WORD = (r"(?:morbid\s+)?(?:obesity|obese|overweight|underweight"
                   r"|normal\s+weight|normal\s+BMI)")
A_CLAUSE_APART = r"(?:[^;\n.]|\.(?=\d)){0,45}?"
A_CATEGORY_BESIDE_ITS_INDEX = re.compile(
    rf"(?P<before>{A_CATEGORY_WORD}){A_CLAUSE_APART}"
    rf"BMI\s*(?:of\s*|=\s*|:\s*)?(?P<right>\d{{2}}(?:\.\d)?)(?![\d.])"
    rf"|BMI\s*(?:of\s*|=\s*|:\s*)?(?P<left>\d{{2}}(?:\.\d)?)(?![\d.])"
    rf"{A_CLAUSE_APART}(?P<after>{A_CATEGORY_WORD})", re.I)
A_WORD_MEANS = {"obesity": "obese", "obese": "obese", "overweight": "overweight",
                "underweight": "underweight", "normal weight": "normal", "normal bmi": "normal"}


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts and profiles once: each chart is tens of megabytes."""
    chart_file, profile_file = COHORTS[cohort]
    return (read(DATA_DIR / chart_file),
            read(DATA_DIR / profile_file))


def _conditions(cohort, mrn):
    _, profiles = _cohort(cohort)
    profile = next((one for one in profiles if one["mrn_no"] == mrn), None)
    return (profile or {}).get("medical_conditions") or []


def _written(row):
    """One row's passage, wherever it lives: the visit's note or the plan item's summary."""
    chart, profiles = _cohort(the_cohort_of(row.mrn))
    record = next((one for one in profiles if one["mrn_no"] == row.mrn), {})
    holder = the_passage_holding(the_visit_at(chart[row.mrn], row.at),
                                 the_plan_item_at(record, row.at), row.field)
    return holder.get(row.field) or ""


def _claimed(match):
    word = match.group("before") or match.group("after")
    return A_WORD_MEANS[re.sub(r"\s+", " ", word.lower()).replace("morbid ", "")]


def _stated_categories():
    for cohort in COHORTS:
        chart, _ = _cohort(cohort)
        for mrn, events in chart.items():
            for event in events:
                for field, text in ((event.get("note") or {}).get("note") or {}).items():
                    if not isinstance(text, str):
                        continue
                    for match in A_CATEGORY_BESIDE_ITS_INDEX.finditer(text):
                        index = float(match.group("right") or match.group("left"))
                        yield cohort, mrn, event, field, index, _claimed(match)


def test_the_roster_is_the_class_that_was_measured():
    assert len(A_CATEGORY_SETTLED) == CLAUSES_THE_INDEX_RENAMES


@pytest.mark.parametrize("index,category", [
    (17.0, "underweight"), (18.4, "underweight"), (18.5, "normal"), (24.9, "normal"),
    (25.0, "overweight"), (29.9, "overweight"), (30.0, "obese"), (41.0, "obese"), (0.0, "underweight"),
])
def test_the_bands_are_the_published_ones_at_every_boundary(index, category):
    assert the_category_of(index) == category


@pytest.mark.parametrize("row", A_CATEGORY_SETTLED,
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.field}")
def test_every_row_reads_the_band_its_index_names(row):
    written = _written(row)
    assert row.instead in written
    assert row.was not in written


@pytest.mark.parametrize("row", A_CATEGORY_SETTLED,
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.field}")
def test_no_moved_row_had_the_condition_on_its_problem_list(row):
    assert A_REGISTERED_OBESITY not in _conditions(the_cohort_of(row.mrn), row.mrn)


@pytest.mark.parametrize("mrn", RESTATING_THE_PROBLEM_LIST)
def test_a_clause_restating_a_registered_condition_is_left_whole(mrn):
    assert A_REGISTERED_OBESITY in _conditions(the_cohort_of(mrn), mrn)


def test_the_problem_list_is_supported_by_the_charts_that_carry_it():
    """72 of the 80 listed obese reach an index of 30 somewhere, which makes the restating sound."""
    listed, reached = 0, 0
    for cohort in COHORTS:
        chart, profiles = _cohort(cohort)
        for profile in profiles:
            if A_REGISTERED_OBESITY not in (profile.get("medical_conditions") or []):
                continue
            listed += 1
            peaks = [(one.get("vitals") or {}).get("weight_kg", 0)
                     / (((one.get("vitals") or {}).get("height_cm") or 1) / 100) ** 2
                     for one in chart.get(profile["mrn_no"], ())
                     if (one.get("vitals") or {}).get("height_cm")]
            reached += bool(peaks) and max(peaks) >= 30.0
    assert (listed, reached) == (PATIENTS_LISTED_OBESE, LISTED_OBESE_WHO_REACH_THE_BAND)


def test_no_category_disagrees_with_its_index_unless_the_problem_list_supplies_it():
    for cohort, mrn, _, field, index, claimed in _stated_categories():
        if claimed == the_category_of(index):
            continue
        assert A_REGISTERED_OBESITY in _conditions(cohort, mrn), (mrn, field, index, claimed)


def test_the_corpus_agrees_with_its_own_bands_far_more_often_than_not():
    agree = sum(1 for _, _, _, _, index, claimed in _stated_categories()
                if claimed == the_category_of(index))
    disagree = sum(1 for _, _, _, _, index, claimed in _stated_categories()
                   if claimed != the_category_of(index))
    assert agree > 10 * disagree


def test_the_demoted_category_took_its_weight_loss_target_with_it():
    """At an index inside the normal range the plan asks for the weight to be held."""
    events = _cohort("train")[0]["PT000684"]
    plan = ((the_visit_at(events, 1).get("note") or {}).get("note") or {})["plan"]
    assert "weight loss" not in plan
    assert "hold her current weight" in plan


def test_a_row_already_written_is_not_written_twice():
    row = A_CATEGORY_SETTLED[0]
    assert settled({row.field: row.instead}, row) is False


def test_a_row_whose_words_are_gone_is_refused():
    row = A_CATEGORY_SETTLED[0]
    with pytest.raises(ValueError):
        settled({row.field: "nothing of the sort"}, row)


@pytest.mark.parametrize("row", A_CATEGORY_SETTLED,
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.field}")
def test_the_index_each_row_names_is_the_one_its_own_passage_states(row):
    """A row's index is what licenses its word, so the passage has to still state it."""
    if row.field == WHERE_THE_PLAN_SUMS_IT_UP:
        assert f"BMI {row.index:g}" in _written(row), row.mrn
    assert the_category_of(row.index) != "obese" or "obes" in row.instead.lower()


def test_the_plans_copy_is_found_where_the_notes_is_not():
    """A summary row reads the plan item, which is a different holder from the note."""
    row = next(one for one in A_CATEGORY_SETTLED
               if one.field == WHERE_THE_PLAN_SUMS_IT_UP)
    chart, profiles = _cohort(the_cohort_of(row.mrn))
    record = next(one for one in profiles if one["mrn_no"] == row.mrn)
    holder = the_passage_holding(the_visit_at(chart[row.mrn], row.at),
                                 the_plan_item_at(record, row.at), row.field)
    assert holder.get("event_index") == row.at


def test_the_cohort_is_read_off_the_record_prefix():
    assert the_cohort_of("EV000001") == "eval"
    assert the_cohort_of("PT000050") == "train"
