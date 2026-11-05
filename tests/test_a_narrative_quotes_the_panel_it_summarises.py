"""A narrative quotes the panel it summarises.

Covers `let_a_narrative_quote_the_panel_it_summarises`. The corpus checks read each narrative back
against the panels of its own visit; the rest are built from synthetic visits, because what has to
hold is which quotes the pass declines to move.
"""

import json
import pathlib

import pytest

from sampling.let_a_narrative_quote_the_panel_it_summarises import (
    CLOSE_ENOUGH,
    HOW_A_NARRATIVE_WRITES_IT,
    THE_NARRATIVE,
    WHERE_A_COURSE_IS_REPORTED,
    agrees,
    plainly,
    quoted,
    the_figures_to_move,
    the_panels_by_day,
    what_each_day_quotes,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
# The two quotes that gave their own words the lie, and what their panels measured.
A_SODIUM_CALLED_NORMALISED = ("PT000322", 6, "140")
A_POTASSIUM_CALLED_NORMAL = ("PT000908", 1, "3.6")


@pytest.fixture(scope="module")
def charts():
    both = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return both


def a_visit(day_panels, narrative, analyte="Creatinine"):
    """One synthetic visit: a narrative, and the dated panels it is prose about."""
    return {"note": {"note": {THE_NARRATIVE: narrative}},
            "lab_results": [{"day": day, "metrics": [{"name": analyte, "observed_value": value}
                                                     for value in values]}
                            for day, values in day_panels]}


# ---- the corpus ---------------------------------------------------------------------------------

def test_no_narrative_quotes_a_figure_its_own_days_panel_settles_otherwise(charts):
    """The invariant the pass closes, read back off the corpus."""
    off = []
    for mrn, chart in charts.items():
        for visit in chart:
            if the_figures_to_move(visit):
                off.append(f"{mrn} ev{visit['metadata']['event_index']}")
    assert off == [], off[:10]


@pytest.mark.parametrize("mrn,index,figure",
                         [A_SODIUM_CALLED_NORMALISED, A_POTASSIUM_CALLED_NORMAL])
def test_a_quote_that_gave_its_own_words_the_lie_now_reads_as_its_panel_does(
        charts, mrn, index, figure):
    visit = next(one for one in charts[mrn] if one["metadata"]["event_index"] == index)
    assert figure in visit["note"]["note"][THE_NARRATIVE]


def test_every_narrative_the_pass_touched_still_reads_as_prose(charts):
    """A rewrite by offset would show up as a figure run into the word beside it."""
    for chart in charts.values():
        for visit in chart:
            narrative = ((visit.get("note") or {}).get("note") or {}).get(THE_NARRATIVE)
            if isinstance(narrative, str):
                assert "mmol/Lmmol" not in narrative
                assert "umol/Lumol" not in narrative


# ---- which quotes the pass declines to move -----------------------------------------------------

def test_a_figure_its_panel_settles_is_moved():
    visit = a_visit([(3, ["149 umol/L"])], "Day 3 - creatinine 122 umol/L today.")
    assert quoted(visit) == 1
    assert "creatinine 149 umol/L" in visit["note"]["note"][THE_NARRATIVE]


def test_a_day_sampled_twice_with_different_results_is_left_alone():
    """Nothing says which of the two draws the sentence restates."""
    visit = a_visit([(3, ["149 umol/L", "120 umol/L"])], "Day 3 - creatinine 122 umol/L today.")
    assert quoted(visit) == 0


def test_a_day_sampled_twice_with_the_same_result_is_still_settled():
    visit = a_visit([(3, ["149 umol/L", "149 umol/L"])], "Day 3 - creatinine 122 umol/L today.")
    assert quoted(visit) == 1


def test_a_day_that_quotes_the_analyte_twice_is_left_alone():
    """A narrative tracking an analyte by the clock holds a series the panel does not."""
    visit = a_visit([(2, ["607 umol/L"])],
                    "Day 2 (06:00) creatinine 465 umol/L. Day 2 (18:00) creatinine 450 umol/L.")
    assert quoted(visit) == 0


def test_two_blocks_of_one_day_are_gathered_together():
    quotes = what_each_day_quotes("Day 1 (06:00) creatinine 90 umol/L."
                                 " Day 1 (18:00) creatinine 80 umol/L.")
    assert len(quotes[(1, "Creatinine")]) == 2


def test_a_unit_the_panel_does_not_use_is_left_alone():
    visit = a_visit([(3, ["149 umol/L"])], "Day 3 - creatinine 1.4 mg/dL today.")
    assert quoted(visit) == 0


def test_a_micro_sign_spelled_either_way_is_the_same_unit():
    assert plainly("µmol/L") == plainly("μmol/L") == "umol/l"


def test_a_narrow_no_break_space_between_figure_and_unit_is_read():
    visit = a_visit([(3, ["149 umol/L"])], "Day 3 - creatinine 122 umol/L today.")
    assert quoted(visit) == 1


def test_a_dose_is_not_read_as_a_result():
    """"vitamin K 10 mg" is an order, and reading it as a potassium invents a lethal one."""
    visit = a_visit([(1, ["4.2 mmol/L"])], "Day 1 - vitamin K 10 mg was given.", "Potassium")
    assert quoted(visit) == 0


def test_a_potassium_in_millimoles_per_litre_is_read():
    visit = a_visit([(1, ["4.2 mmol/L"])], "Day 1 - K 7.3 mmol/L measured.", "Potassium")
    assert quoted(visit) == 1
    assert "K 4.2 mmol/L" in visit["note"]["note"][THE_NARRATIVE]


def test_a_figure_outside_a_day_block_is_left_alone():
    visit = a_visit([(3, ["149 umol/L"])], "On arrival creatinine was 122 umol/L.")
    assert quoted(visit) == 0


def test_a_day_with_no_panel_of_its_own_is_left_alone():
    visit = a_visit([(3, ["149 umol/L"])], "Day 4 - creatinine 122 umol/L today.")
    assert quoted(visit) == 0


def test_an_undated_panel_settles_nothing():
    visit = {"note": {"note": {THE_NARRATIVE: "Day 3 - creatinine 122 umol/L."}},
             "lab_results": [{"metrics": [{"name": "Creatinine", "observed_value": "149 umol/L"}]}]}
    assert quoted(visit) == 0


# ---- the tolerance ------------------------------------------------------------------------------

def test_a_twentieth_away_reads_as_agreement():
    assert agrees("95", "100") is True


def test_further_than_a_twentieth_does_not():
    assert agrees("94", "100") is False


def test_the_tolerance_is_proportional_and_not_absolute():
    """Five units is agreement on a hundred and a contradiction on ten."""
    assert agrees("105", "100") is True
    assert agrees("15", "10") is False


def test_a_rounding_the_corpus_makes_is_left_alone():
    visit = a_visit([(3, ["0.50 mg/dL"])], "Day 3 - creatinine 0.5 mg/dL today.")
    assert quoted(visit) == 0


def test_the_tolerance_is_the_twentieth_the_docstring_counts():
    assert CLOSE_ENOUGH == 0.05


# ---- what the pass leaves untouched -------------------------------------------------------------

def test_no_panel_figure_is_moved():
    visit = a_visit([(3, ["149 umol/L"])], "Day 3 - creatinine 122 umol/L today.")
    quoted(visit)
    assert visit["lab_results"][0]["metrics"][0]["observed_value"] == "149 umol/L"


def test_no_flag_or_band_is_touched():
    visit = a_visit([(3, ["149 umol/L"])], "Day 3 - creatinine 122 umol/L today.")
    visit["lab_results"][0]["metrics"][0].update({"is_abnormal": True,
                                                  "reference_range": "60-110 umol/L"})
    quoted(visit)
    metric = visit["lab_results"][0]["metrics"][0]
    assert (metric["is_abnormal"], metric["reference_range"]) == (True, "60-110 umol/L")


def test_a_field_that_does_not_report_a_course_is_not_touched():
    visit = a_visit([(3, ["149 umol/L"])], "Day 3 - creatinine 122 umol/L today.")
    visit["note"]["note"]["discharge_condition"] = "Day 3 - creatinine 122 umol/L at discharge"
    quoted(visit)
    assert visit["note"]["note"]["discharge_condition"] == (
        "Day 3 - creatinine 122 umol/L at discharge")


def test_an_analyte_the_pass_does_not_read_is_left_alone():
    visit = a_visit([(3, ["11.5 g/dL"])], "Day 3 - haemoglobin 9.0 g/dL today.", "Haemoglobin")
    assert quoted(visit) == 0


def test_the_pass_reads_only_the_three_analytes_its_docstring_names():
    assert set(HOW_A_NARRATIVE_WRITES_IT) == {"Sodium", "Potassium", "Creatinine"}


# ---- several figures in one narrative -----------------------------------------------------------

def test_several_figures_in_one_narrative_all_move():
    visit = a_visit([(1, ["70 umol/L"]), (2, ["132 umol/L"]), (3, ["73 umol/L"])],
                    "Day 1 - creatinine 132 umol/L. Day 2 - creatinine 73 umol/L."
                    " Day 3 - creatinine 61 umol/L.")
    assert quoted(visit) == 3
    written = visit["note"]["note"][THE_NARRATIVE]
    assert "Day 1 - creatinine 70 umol/L" in written
    assert "Day 2 - creatinine 132 umol/L" in written
    assert "Day 3 - creatinine 73 umol/L" in written


def test_the_prose_around_a_moved_figure_is_left_whole():
    visit = a_visit([(3, ["149 umol/L"])],
                    "Day 3 - patient ambulating; creatinine 122 umol/L; discharge planned.")
    quoted(visit)
    assert visit["note"]["note"][THE_NARRATIVE] == (
        "Day 3 - patient ambulating; creatinine 149 umol/L; discharge planned.")


def test_a_figure_of_a_different_width_does_not_disturb_the_offsets():
    """The replacement is shorter than what it replaces, and the later text still lands."""
    visit = a_visit([(1, ["9 umol/L"]), (2, ["7 umol/L"])],
                    "Day 1 - creatinine 1234 umol/L. Day 2 - creatinine 5678 umol/L. End.")
    assert quoted(visit) == 2
    assert visit["note"]["note"][THE_NARRATIVE] == (
        "Day 1 - creatinine 9 umol/L. Day 2 - creatinine 7 umol/L. End.")


def test_the_pass_reports_nothing_the_second_time():
    visit = a_visit([(3, ["149 umol/L"])], "Day 3 - creatinine 122 umol/L today.")
    assert quoted(visit) == 1
    assert quoted(visit) == 0


def test_a_visit_with_no_narrative_is_left_alone():
    visit = {"note": {"note": {"subjective": "Day 3 - creatinine 122 umol/L"}},
             "lab_results": [{"day": 3, "metrics": [{"name": "Creatinine",
                                                     "observed_value": "149 umol/L"}]}]}
    assert quoted(visit) == 0


def test_a_ward_notes_daily_notes_are_read_too():
    """A ward note keeps its course in another field, and the same quotes clash there."""
    visit = a_visit([(3, ["149 umol/L"])], "")
    visit["note"]["note"] = {"daily_notes": "Day 3 - creatinine 122 umol/L today."}
    assert quoted(visit) == 1
    assert "creatinine 149 umol/L" in visit["note"]["note"]["daily_notes"]


def test_an_intensive_care_notes_observations_are_read_too():
    visit = a_visit([(3, ["149 umol/L"])], "")
    visit["note"]["note"] = {"observations": "Day 3 - creatinine 122 umol/L today."}
    assert quoted(visit) == 1


def test_two_fields_of_one_visit_both_move():
    visit = a_visit([(3, ["149 umol/L"])], "Day 3 - creatinine 122 umol/L today.")
    visit["note"]["note"]["daily_notes"] = "Day 3 - creatinine 100 umol/L on the ward."
    assert quoted(visit) == 2


def test_a_plan_is_not_read_because_its_figure_may_be_a_threshold():
    """"Recheck if creatinine exceeds 150" is something to act on, not something measured."""
    visit = a_visit([(3, ["149 umol/L"])], "")
    visit["note"]["note"] = {"plan": "Day 3 - recheck if creatinine 150 umol/L is exceeded."}
    assert quoted(visit) == 0


def test_the_fields_read_are_the_three_the_docstring_counts():
    assert WHERE_A_COURSE_IS_REPORTED == ("hospital_course_narrative", "daily_notes",
                                          "observations")


def test_the_panels_are_gathered_by_the_day_they_carry():
    visit = a_visit([(1, ["70 umol/L"]), (2, ["132 umol/L"])], "")
    gathered = the_panels_by_day(visit)
    assert gathered[1]["Creatinine"] == [("70", "umol/L")]
    assert gathered[2]["Creatinine"] == [("132", "umol/L")]
