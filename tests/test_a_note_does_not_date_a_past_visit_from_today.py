"""No note dates an earlier visit from today instead of from its own day.

Covers `let_a_note_not_date_a_past_visit_from_today`. A note is written at its visit, so an
interval in it counts from that day. Sixty-two claims named an earlier visit and gave the note's
own `date_offset` instead of the gap to that visit, and the figure came out rather than being
rewritten: the visit a note means by "the last visit" is not decidable from a record whose
patients carry many unrelated visits days apart.

The tests hold both halves -- that no claim restates its note's own offset any more, and that a
claim matching a gap the record does hold is left alone.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_a_note_not_date_a_past_visit_from_today import (
    A_VISIT_RECALLED, COHORT_FILES, DATA_DIR, DAYS_IN, OLD_ENOUGH_TO_TELL, _when,
    it_matches_no_gap_the_record_holds, it_restates_the_notes_own_offset, the_gaps_behind, the_interval_dropped, the_note_settled,
    the_recap_of)

THE_CHARTS = {cohort: json.loads((DATA_DIR / files[1]).read_text(encoding="utf-8"))
              for cohort, files in COHORT_FILES.items()}
A_CHART_WORTH_TRUSTING = 1900


def test_the_audit_reads_the_charts_rather_than_finding_none() -> None:
    assert sum(len(charts) for charts in THE_CHARTS.values()) >= A_CHART_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_note_dates_an_earlier_visit_by_its_own_offset(cohort: str) -> None:
    adrift = []
    for mrn, encounters in THE_CHARTS[cohort].items():
        for encounter in encounters:
            when = _when(encounter)
            if when is None or when < OLD_ENOUGH_TO_TELL:
                continue
            gaps = the_gaps_behind(encounters, when)
            for field, value in ((encounter.get("note") or {}).get("note") or {}).items():
                if not isinstance(value, str):
                    continue
                for said in A_VISIT_RECALLED.finditer(value):
                    figure = float(said.group(2)) * DAYS_IN[said.group(3).lower()]
                    if it_restates_the_notes_own_offset(figure, when, gaps):
                        adrift.append(f"{mrn} E{encounter['metadata'].get('event_index')} {field}")
    assert adrift == [], adrift


def a_visit(index: int, offset: str) -> dict:
    """One dated visit."""
    return {"metadata": {"event_index": index, "date_offset": offset}, "note": {"note": {}}}


def test_a_claim_restating_the_notes_own_age_is_caught() -> None:
    assert it_restates_the_notes_own_offset(450.0, 455.0, [55.0]) is True


def test_a_claim_matching_a_gap_the_record_holds_is_not_caught() -> None:
    assert it_restates_the_notes_own_offset(55.0, 455.0, [55.0]) is False


def test_a_claim_matching_both_is_left_to_the_record() -> None:
    """Where the note's age and a real gap agree, the figure may be right, so it stays."""
    assert it_restates_the_notes_own_offset(450.0, 455.0, [450.0]) is False


def test_a_claim_matching_nothing_is_left_alone() -> None:
    assert it_restates_the_notes_own_offset(200.0, 455.0, [55.0]) is False


def test_the_tolerance_is_proportional_not_absolute() -> None:
    """Thirty days out of 1,530 is the same claim; thirty out of forty is a different one."""
    assert it_restates_the_notes_own_offset(1500.0, 1530.0, []) is True
    assert it_restates_the_notes_own_offset(10.0, 40.0, []) is False


def test_the_figure_comes_out_and_the_clause_stays() -> None:
    passage = "He notes no new symptoms since his previous review 51 months ago."
    assert the_interval_dropped(passage, 1530.0, []) == (
        "He notes no new symptoms since his previous review.", 1)


def test_a_bracketed_interval_takes_its_brackets_with_it() -> None:
    passage = "He was well at the last visit (44 months ago) and has not returned."
    assert the_interval_dropped(passage, 1320.0, []) == (
        "He was well at the last visit and has not returned.", 1)


def test_a_passage_naming_no_visit_is_left_alone() -> None:
    passage = "He reports a cough for 3 months and fever 2 days ago."
    assert the_interval_dropped(passage, 400.0, []) == (passage, 0)


def test_a_day_nought_heading_is_the_corpus_stating_its_own_offset_on_purpose() -> None:
    passage = "Day 0 (8 months ago): she attended the clinic review 8 months ago."
    settled, dropped = the_interval_dropped(passage, 240.0, [])
    assert "Day 0 (8 months ago)" in settled
    assert dropped == 0


def test_two_claims_in_one_passage_both_come_out() -> None:
    passage = ("Well since the last visit 15 months ago, and unchanged from "
               "the previous review 15 months ago.")
    settled, dropped = the_interval_dropped(passage, 450.0, [])
    assert dropped == 2
    assert "months ago" not in settled


def test_a_note_too_young_to_tell_is_left_alone() -> None:
    """Under a month the note's own age and the gap behind it cannot be told apart."""
    encounter = a_visit(2, "-10 days")
    encounter["note"]["note"]["subjective"] = "Well since the last visit 10 days ago."
    assert the_note_settled(encounter, [encounter], {}) == 0


def test_a_note_with_no_date_is_passed_over() -> None:
    encounter = {"metadata": {"event_index": 2}, "note": {"note": {"subjective": "x"}}}
    assert the_note_settled(encounter, [encounter], {}) == 0


def test_the_gaps_behind_a_visit_are_the_earlier_ones_only() -> None:
    encounters = [a_visit(1, "-500 days"), a_visit(2, "-100 days"), a_visit(3, "-10 days")]
    assert the_gaps_behind(encounters, 100.0) == [400.0]


def test_a_visit_with_nothing_before_it_has_no_gaps() -> None:
    assert the_gaps_behind([a_visit(1, "-500 days")], 500.0) == []


def test_a_note_is_settled_in_place_and_counted() -> None:
    encounters = [a_visit(1, "-500 days"), a_visit(2, "-450 days")]
    encounters[1]["note"]["note"]["subjective"] = "Well since her last review 15 months ago."
    assert the_note_settled(encounters[1], encounters, {}) == 1
    assert encounters[1]["note"]["note"]["subjective"] == "Well since her last review."


def test_a_recap_carries_the_same_claim_and_is_settled_too() -> None:
    """Two recaps said a visit a month old was "last seen 1 month ago"."""
    encounters = [a_visit(1, "-36 days"), a_visit(20, "-30 days")]
    patient = {"expected_event_timeline": [
        {"event_index": 20,
         "encounter_summary": "Seen with rheumatoid arthritis, last seen 1 month ago. No ulcers."}]}
    assert the_note_settled(encounters[1], encounters, patient) == 1
    assert patient["expected_event_timeline"][0]["encounter_summary"] == (
        "Seen with rheumatoid arthritis. No ulcers.")


def test_a_clause_that_is_only_a_verb_goes_with_its_interval() -> None:
    """"last seen" has no subject once the figure goes, so the comma and the clause go too."""
    passage = "On methotrexate, last seen 1 month ago. No mouth ulcers."
    assert the_interval_dropped(passage, 30.0, []) == ("On methotrexate. No mouth ulcers.", 1)


def test_a_clause_with_a_noun_in_it_keeps_its_words() -> None:
    passage = "On presentation (approximately 8 months ago), the patient reported fever."
    assert the_interval_dropped(passage, 241.0, []) == (
        "On presentation, the patient reported fever.", 1)


def test_a_presentation_is_as_much_a_visit_as_a_review_is() -> None:
    """PT000311's fault hid behind a noun the first reading did not ask for."""
    passage = "Identical to the presentation 10 months ago. She applied the cream."
    assert the_interval_dropped(passage, 300.0, []) == (
        "Identical to the presentation. She applied the cream.", 1)


def test_the_recap_of_a_visit_is_found_by_its_index() -> None:
    patient = {"expected_event_timeline": [{"event_index": 4, "encounter_summary": "A summary."}]}
    assert the_recap_of(patient, 4) == patient["expected_event_timeline"][0]


def test_a_visit_the_timeline_does_not_summarise_has_no_recap() -> None:
    assert the_recap_of({"expected_event_timeline": [{"event_index": 4}]}, 9) is None


# ---- a figure no gap in the record accounts for --------------------------------------------------

def test_a_figure_matching_no_gap_the_record_holds_is_dropped() -> None:
    """The clause reads true without it, and no replacement is derivable from the record."""
    assert it_matches_no_gap_the_record_holds(60.0, [30.0, 90.0]) is True


def test_a_figure_matching_a_gap_the_record_holds_is_kept() -> None:
    assert it_matches_no_gap_the_record_holds(90.0, [30.0, 90.0]) is False


def test_a_record_with_nothing_before_the_visit_contradicts_no_claim() -> None:
    """A chart that begins here cannot deny that the patient was seen before it did."""
    assert it_matches_no_gap_the_record_holds(180.0, []) is False


def test_a_claim_reaching_past_the_records_first_visit_is_unverifiable() -> None:
    """Sixteen do this. The chart does not go that far back, which is not the same as being wrong."""
    assert it_matches_no_gap_the_record_holds(900.0, [30.0, 90.0]) is False


def test_the_gap_tolerance_is_proportional_here_too() -> None:
    assert it_matches_no_gap_the_record_holds(330.0, [300.0]) is False
    assert it_matches_no_gap_the_record_holds(200.0, [300.0]) is True


def test_an_unexplained_figure_comes_out_of_the_passage() -> None:
    passage = "He has been well since the last visit 2 months ago."
    settled, dropped = the_interval_dropped(passage, 1140.0, [30.0, 120.0])
    assert (settled, dropped) == ("He has been well since the last visit.", 1)


def test_a_passage_whose_figure_names_a_real_gap_keeps_it() -> None:
    passage = "He has been well since the last visit 4 months ago."
    assert the_interval_dropped(passage, 1140.0, [30.0, 120.0]) == (passage, 0)
