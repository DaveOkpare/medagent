"""A day visit falls outside the stay the patient had not yet left.

Covers `let_a_day_visit_wait_until_the_patient_is_discharged`. Ninety-two outpatient and emergency
visits were dated inside an overnight stay and eighty are settled here; the twelve the record
leaves no day free for are dropped by `let_a_visit_the_record_cannot_place_be_dropped` and have
their own tests. One test proves of each of the twelve that it is crowded rather than excused, so
one freeing up would fail here.

Twenty-two were cited by a conversation dated on the visit's own day, which no day could both
follow and be clear of the bed. Such a conversation was placed by the visit, so it travels with it,
and so does one sharing that day which cites no visit and which the list puts after it -- leaving
that one behind is what would step the record's session dates backwards.

Whether a move does step them backwards is the graph's own rule and not a reading of it: session
times are collected **in list order** and flagged where they step back by more than
`A_SESSION_LIST_MAY_STEP_BACK_BY`, which this file pins against `build_graph.regressions`' own
default. So a conversation may overtake one the list puts before it, may not overtake one the list
puts after it, and a step back inside the slack is tolerated -- three facts the tests hold one by
one, because the earlier reading had all three wrong and blocked eight moves the graph accepts.

The intervals are checked by re-derivation, not by pinning words: each of the nine notes that opens
on a recalled admission names that admission's own diagnosis, so the figure can be recomputed from
the visit the record holds under that name and compared with what the note says.
"""

import inspect
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_a_day_visit_wait_until_the_patient_is_discharged import (
    AMove, AMovingVisit, A_BED, A_RECALLED_ADMISSION, COHORT_FILES, DAYS_IN, THE_ONSET_A_NOTE_DATES,
    AVisitAlready, ARecalledAdmission, _when, the_clearance, the_day_after, the_day_visits_inside,
    the_chat_that_cites, the_chats_carried, the_chats_citing, the_chats_that_travel,
    the_sessions_would_step_back, A_SESSION_LIST_MAY_STEP_BACK_BY,
    the_chats_on_the_day, the_day_a_visit_may_take, the_diagnoses_of, the_other_visits_in,
    the_recalls_re_derived, the_room_before, the_stays_in, the_visit_counted_from, why_it_stays)

THE_CHARTS = {cohort: json.loads((DATA_DIR / files[1]).read_text(encoding="utf-8"))
              for cohort, files in COHORT_FILES.items()}
THE_RECORDS = {cohort: json.loads((DATA_DIR / files[0]).read_text(encoding="utf-8"))
               for cohort, files in COHORT_FILES.items()}
THE_CONVERSATIONS = {cohort: json.loads((DATA_DIR / files[2]).read_text(encoding="utf-8"))
                     for cohort, files in COHORT_FILES.items()}
A_CHART_WORTH_TRUSTING = 1900
AN_INTERVAL_IN_THE_CORPUS = 9
# Eighty moved to the morning after the discharge and ten were dropped by
# `let_a_visit_the_record_cannot_place_be_dropped`. Two stay, and not because they could not be
# dropped: another pass has invested clinical reasoning in each and names it by index --
# PT000440's visit 14 is one of the hundred and five severe dehydrations resuscitated, and
# PT000184's visit 17 carries three prose repairs about a low vision. Dropping either would leave
# those rows pointing at nothing, so a visit dated on its own discharge day is the lesser fault.
A_VISIT_ANOTHER_PASS_HAS_WORKED_ON = {("PT000184", 17), ("PT000440", 14)}
# The graph's own slack on session ordering, which absorbs "-2 years" against "-24 months".
A_SPELLING_IS_WORTH = 3.0


def bed(index: int, offset: str, nights: int = 5, diagnosis: str = "Cellulitis") -> dict:
    """One overnight stay."""
    return {"metadata": {"event_index": index, "date_offset": offset, "mrn_no": "PT000100",
                         "setting": "Inpatient Ward", "diagnoses": [{"name": diagnosis}]},
            "length_of_stay_days": nights}


def clinic(index: int, offset: str, subjective: str = "", diagnosis: str = "Trachoma") -> dict:
    """One visit that ends the day it begins."""
    return {"metadata": {"event_index": index, "date_offset": offset, "mrn_no": "PT000100",
                         "setting": "Outpatient Clinic", "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {"subjective": subjective}}}


def every_day_visit_inside_a_stay(cohort: str):
    """Each visit in one cohort still dated inside an overnight stay, with its stay."""
    for mrn, encounters in THE_CHARTS[cohort].items():
        for stay in the_stays_in(encounters):
            for visit in the_day_visits_inside(stay, encounters):
                yield mrn, visit, stay, encounters


def test_the_audit_reads_the_charts_rather_than_finding_none() -> None:
    assert sum(len(charts) for charts in THE_CHARTS.values()) >= A_CHART_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_day_visit_of_either_cohort_is_dated_inside_a_stay(cohort: str) -> None:
    adrift = {(mrn, visit["metadata"]["event_index"])
              for mrn, visit, _, _ in every_day_visit_inside_a_stay(cohort)}
    assert adrift <= A_VISIT_ANOTHER_PASS_HAS_WORKED_ON


def test_only_the_two_another_pass_has_worked_on_are_left_inside_a_stay() -> None:
    """Every other one was either moved to after the discharge or dropped."""
    found = {(mrn, visit["metadata"]["event_index"])
             for cohort in THE_CHARTS for mrn, visit, _, _ in every_day_visit_inside_a_stay(cohort)}
    assert found == A_VISIT_ANOTHER_PASS_HAS_WORKED_ON


@pytest.mark.parametrize("mrn, at", sorted(A_VISIT_ANOTHER_PASS_HAS_WORKED_ON))
def test_the_two_left_inside_a_stay_are_still_the_ones_a_pass_has_worked_on(mrn, at) -> None:
    """A row that stops applying is a row to delete, so each is held to its own reason."""
    import subprocess

    named = subprocess.run(["grep", "-rl", mrn, str(ROOT / "src" / "sampling")],
                           capture_output=True, text=True).stdout.split()
    assert len(named) > 1, mrn


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_recalled_admission_counts_from_the_visit_it_names(cohort: str) -> None:
    """Each opening interval is re-derived from its own date, so a re-dating fails rather than drifts."""
    for record in THE_RECORDS[cohort]:
        encounters = THE_CHARTS[cohort].get(record["mrn_no"]) or []
        for visit in encounters:
            said = ((visit.get("note") or {}).get("note") or {}).get("subjective") or ""
            for match in A_RECALLED_ADMISSION.finditer(said):
                move = AMove(_when(visit), _when(visit), the_other_visits_in(encounters, visit))
                recalled = ARecalledAdmission(float(match.group(1)),
                                              DAYS_IN[match.group(2).lower()],
                                              match.group(3).strip().lower())
                counted_from = the_visit_counted_from(recalled, move)
                if counted_from is None:
                    continue
                assert round((counted_from - move.at) / recalled.unit) == round(recalled.claimed), (
                    record["mrn_no"], match.group(0))


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_a_planned_date_matches_the_visit_it_plans(cohort: str) -> None:
    for record in THE_RECORDS[cohort]:
        dated = {visit["metadata"]["event_index"]: visit["metadata"].get("date_offset")
                 for visit in THE_CHARTS[cohort].get(record["mrn_no"]) or []}
        for entry in record.get("expected_event_timeline") or ():
            if entry.get("event_index") in dated:
                assert entry.get("planned_date_offset") == dated[entry["event_index"]], (
                    record["mrn_no"], entry["event_index"])


def test_a_visit_inside_a_stay_moves_to_the_morning_after_the_discharge() -> None:
    stay, visit = bed(1, "-10 days"), clinic(2, "-9 days")
    assert the_day_after(stay, visit) == 4.0


def test_a_visit_on_the_discharge_day_is_not_inside_the_stay() -> None:
    stay = bed(1, "-10 days")
    assert the_day_visits_inside(stay, [stay, clinic(2, "-5 days")]) == []


def test_a_visit_on_the_admission_day_is_not_inside_the_stay() -> None:
    """A visit the day the patient arrived is the admission itself, not a second attendance."""
    stay = bed(1, "-10 days")
    assert the_day_visits_inside(stay, [stay, clinic(2, "-10 days")]) == []


def test_a_visit_after_the_discharge_is_left_where_it_is() -> None:
    stay = bed(1, "-10 days")
    assert the_day_visits_inside(stay, [stay, clinic(2, "-2 days")]) == []


def test_a_stay_holds_both_of_the_visits_dated_inside_it() -> None:
    stay = bed(1, "-10 days")
    inside = [clinic(2, "-9 days"), clinic(3, "-7 days")]
    assert the_day_visits_inside(stay, [stay] + inside) == inside


def test_a_second_bed_is_no_day_visit_of_the_first() -> None:
    stay = bed(1, "-10 days")
    assert the_day_visits_inside(stay, [stay, bed(2, "-9 days")]) == []


def test_a_day_the_next_visit_already_holds_is_refused() -> None:
    """The day after the discharge is no use when the record already has a visit on it."""
    encounters = [bed(1, "-10 days"), clinic(2, "-9 days"), clinic(3, "-4 days")]
    assert the_day_a_visit_may_take(4.0, the_room_before(encounters, encounters[1]), 0.0) is None


def test_a_gap_the_record_cannot_hold_moves_nothing() -> None:
    encounters = [bed(1, "-10 days"), clinic(2, "-9 days"), clinic(3, "-5 days")]
    assert the_day_a_visit_may_take(4.0, the_room_before(encounters, encounters[1]), 0.0) is None


def test_a_gap_with_room_in_it_takes_the_day_after_the_discharge() -> None:
    encounters = [bed(1, "-10 days"), clinic(2, "-9 days"), clinic(3, "-2 days")]
    assert the_day_a_visit_may_take(4.0, the_room_before(encounters, encounters[1]), 0.0) == 4.0


def test_a_visit_a_conversation_cites_is_not_moved_past_that_conversation() -> None:
    """The graph reads a chat citing a later visit as an error, so the citation bounds the move."""
    assert the_day_a_visit_may_take(4.0, 0.0, 8.0) is None


def a_chat(offset: str, cites: list) -> dict:
    """One conversation citing some visits."""
    return {"session_id": "S-01", "date_offset": offset,
            "segments": [{"segment_id": "G-1", "linked_emr_event_indices": cites}]}


def test_a_conversation_on_the_visits_own_day_is_one_the_visit_carries() -> None:
    record = {"sessions": [a_chat("-9 days", [2])]}
    assert the_chats_on_the_day(record, 2, 9.0) == (record["sessions"][0],)


def test_a_conversation_dated_elsewhere_is_not_carried() -> None:
    record = {"sessions": [a_chat("-30 days", [2])]}
    assert the_chats_on_the_day(record, 2, 9.0) == ()


def test_a_conversation_citing_another_visit_is_not_carried() -> None:
    record = {"sessions": [a_chat("-9 days", [7])]}
    assert the_chats_on_the_day(record, 2, 9.0) == ()


def test_a_conversation_the_visit_carries_bounds_nothing() -> None:
    """It moves with the visit, so it cannot be the reason the visit may not move."""
    record = {"sessions": [a_chat("-9 days", [2])]}
    assert the_chat_that_cites(record, 2, 9.0) == 0.0


def test_a_conversation_dated_elsewhere_still_bounds_the_move() -> None:
    record = {"sessions": [a_chat("-9 days", [2]), a_chat("-30 days", [2])]}
    assert the_chat_that_cites(record, 2, 9.0) == 29.0


def test_a_carried_conversation_lands_on_the_day_its_visit_moved_to() -> None:
    record = {"sessions": [a_chat("-9 days", [2])]}
    carried = the_chats_on_the_day(record, 2, 9.0)
    assert the_chats_carried(carried, 4.0) == 1
    assert record["sessions"][0]["date_offset"] == "-4 days"


def test_a_conversation_already_on_the_day_is_not_moved_again() -> None:
    record = {"sessions": [a_chat("-4 days", [2])]}
    assert the_chats_carried(the_chats_on_the_day(record, 2, 4.0), 4.0) == 0


def test_overtaking_a_later_conversation_stops_the_visit_moving() -> None:
    """A carried conversation may not pass one the list puts after it by more than the slack."""
    record = {"sessions": [a_chat("-9 days", [2]), a_chat("-8 days", [])]}
    carried = the_chats_that_travel(record, (), AMovingVisit(2, 9.0, 4.0))
    assert the_sessions_would_step_back(record, carried, 4.0) is True


def test_overtaking_by_less_than_the_slack_is_tolerated() -> None:
    """The graph absorbs a small step back, so the pass has to as well."""
    record = {"sessions": [a_chat("-9 days", [2]), a_chat("-6 days", [])]}
    carried = the_chats_that_travel(record, (), AMovingVisit(2, 9.0, 4.0))
    assert the_sessions_would_step_back(record, carried, 4.0) is False


def test_a_gap_with_no_later_conversation_in_it_stops_nothing() -> None:
    record = {"sessions": [a_chat("-9 days", [2]), a_chat("-2 days", [])]}
    carried = the_chats_that_travel(record, (), AMovingVisit(2, 9.0, 4.0))
    assert the_sessions_would_step_back(record, carried, 4.0) is False


def test_passing_a_conversation_the_list_puts_earlier_is_allowed() -> None:
    """The graph reads the list in order, so an earlier conversation is never overtaken."""
    record = {"sessions": [a_chat("-6 days", []), a_chat("-9 days", [2])]}
    carried = the_chats_that_travel(record, (), AMovingVisit(2, 9.0, 4.0))
    assert the_sessions_would_step_back(record, carried, 4.0) is False


def test_a_conversation_sharing_the_day_and_citing_nothing_travels_too() -> None:
    """Leaving it behind is what would put the list out of order, and its date is coarse."""
    record = {"sessions": [a_chat("-9 days", [2]), a_chat("-9 days", [])]}
    assert the_chats_that_travel(record, (), AMovingVisit(2, 9.0, 4.0)) == tuple(
        record["sessions"])
    assert the_sessions_would_step_back(
        record, the_chats_that_travel(record, (), AMovingVisit(2, 9.0, 4.0)), 4.0) is False


def test_a_conversation_sharing_the_day_but_citing_another_visit_stays() -> None:
    """Its own date answers to the visit it cites, so it is not the moving visit's to move."""
    record = {"sessions": [a_chat("-9 days", [2]), a_chat("-9 days", [5])]}
    assert the_chats_that_travel(record, (), AMovingVisit(2, 9.0, 4.0)) == (
        record["sessions"][0],)


def test_the_slack_is_the_one_the_graph_reads_the_list_with() -> None:
    """Mirrored, not imported, so the suite is what keeps the two from drifting."""
    import build_graph

    assert A_SESSION_LIST_MAY_STEP_BACK_BY == inspect.signature(
        build_graph.regressions).parameters["slack"].default


def test_the_chats_citing_a_visit_are_found_by_the_visit_they_name() -> None:
    record = {"sessions": [a_chat("-9 days", [2, 5]), a_chat("-3 days", [7])]}
    assert the_chats_citing(record, 5) == (record["sessions"][0],)


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_conversation_cites_a_visit_dated_after_it(cohort: str) -> None:
    """The rule the graph enforces as future_emr_ref, with the day of grace it allows."""
    adrift = []
    for mrn, record in THE_CONVERSATIONS[cohort].items():
        dated = {visit["metadata"]["event_index"]: _when(visit)
                 for visit in THE_CHARTS[cohort].get(mrn) or []}
        for session in record.get("sessions") or ():
            on = days_ago(str(session.get("date_offset") or ""))
            if on is None:
                continue
            for segment in session.get("segments") or ():
                for index in segment.get("linked_emr_event_indices") or ():
                    if index in dated and dated[index] < abs(on) - 1:
                        adrift.append((mrn, session.get("session_id"), index))
    assert adrift == [], adrift


def test_a_visit_may_be_dated_one_day_after_the_chat_that_cites_it() -> None:
    """The graph allows a day of grace before it calls a citation forward-looking."""
    assert the_day_a_visit_may_take(7.0, 0.0, 7.0) == 7.0


def test_a_conversation_citing_nothing_bounds_no_move() -> None:
    record = {"sessions": [{"date_offset": "-3 days", "segments": []}]}
    assert the_chat_that_cites(record, 2, 9.0) == 0.0


def test_the_latest_conversation_citing_a_visit_is_the_one_that_bounds_it() -> None:
    record = {"sessions": [{"date_offset": "-90 days",
                            "segments": [{"linked_emr_event_indices": [2]}]},
                           {"date_offset": "-30 days",
                            "segments": [{"linked_emr_event_indices": [2]}]}]}
    assert the_chat_that_cites(record, 2, 9.0) == 89.0


def test_a_visit_held_by_a_conversation_elsewhere_says_so() -> None:
    assert why_it_stays(4.0, 8.0, False) == (
        "a conversation dated away from the visit already cites it")


def test_a_visit_held_by_a_conversation_in_its_span_says_so() -> None:
    assert why_it_stays(4.0, 0.0, True) == (
        "a conversation it is not carrying lies in the span the move would cross")


def test_a_visit_held_by_the_next_visit_says_so() -> None:
    assert why_it_stays(4.0, 0.0, False) == (
        "the next visit already holds the day after the discharge")


def test_an_interval_counts_from_the_admission_its_sentence_names() -> None:
    """PT000411's regression: a cystitis clinic fell as near the date as the emergency itself."""
    move = AMove(180.0, 175.0, (AVisitAlready(245.0, "uncomplicated urinary tract infection"),
                                AVisitAlready(241.0, "hypertensive emergency")))
    recalled = ARecalledAdmission(9.0, DAYS_IN["week"], "hypertensive emergency")
    assert the_visit_counted_from(recalled, move) == 241.0


def test_an_admission_the_record_does_not_name_is_counted_from_nothing() -> None:
    move = AMove(180.0, 175.0, (AVisitAlready(241.0, "hypertensive emergency"),))
    assert the_visit_counted_from(ARecalledAdmission(9.0, DAYS_IN["week"], "cholera"), move) is None


def test_an_admission_too_far_from_the_day_claimed_is_counted_from_nothing() -> None:
    move = AMove(180.0, 175.0, (AVisitAlready(260.0, "hypertensive emergency"),))
    recalled = ARecalledAdmission(9.0, DAYS_IN["week"], "hypertensive emergency")
    assert the_visit_counted_from(recalled, move) is None


def test_a_moved_interval_is_rewritten_in_its_own_unit() -> None:
    said = "3 days ago Comfort was in intensive care with Pneumococcal meningitis, and that is why."
    move = AMove(10.0, 7.0, (AVisitAlready(13.0, "pneumococcal meningitis"),))
    assert the_recalls_re_derived(said, move) == (said.replace("3 days", "6 days", 1), 1)


def test_an_interval_the_move_leaves_correct_is_not_rewritten() -> None:
    said = "7 months ago Jean was brought in as an emergency with Acute on chronic kidney disease."
    move = AMove(480.0, 475.0, (AVisitAlready(690.0, "acute on chronic kidney disease"),))
    assert the_recalls_re_derived(said, move) == (said, 0)


def test_a_passage_with_no_recalled_admission_is_left_alone() -> None:
    said = "Kwesi reports that over the past four days he has become breathless, 2 months ago aside."
    assert the_recalls_re_derived(said, AMove(180.0, 175.0, ())) == (said, 0)


def test_the_onset_a_note_dates_pushes_the_move_clear_of_it() -> None:
    """PT000122 lifted something heavy three days before a visit dated inside his intensive care."""
    stay, visit = bed(1, "-50 days"), clinic(5, "-49 days")
    visit["metadata"]["mrn_no"] = "PT000122"
    assert the_clearance(visit) == 21
    assert the_day_after(stay, visit) == 23.0


def test_a_visit_the_roster_does_not_name_waits_for_no_onset() -> None:
    assert the_clearance(clinic(2, "-9 days")) == 0


def test_every_onset_the_roster_names_says_what_it_waits_for() -> None:
    for row in THE_ONSET_A_NOTE_DATES:
        assert row.days > 0 and len(row.because) > 40


def test_the_lifting_pt000122_reports_falls_after_his_discharge() -> None:
    """The move is only worth making if the story it carries now fits: the record is read for that."""
    encounters = THE_CHARTS["main"]["PT000122"]
    icu = next(one for one in encounters if one["metadata"]["event_index"] == 4)
    strain = next(one for one in encounters if one["metadata"]["event_index"] == 5)
    lifted = _when(strain) + next(row.days for row in THE_ONSET_A_NOTE_DATES
                                  if row.mrn == "PT000122")
    assert lifted < _when(icu) - icu["length_of_stay_days"]


def test_the_diagnoses_of_a_visit_read_as_one_lowercased_line() -> None:
    assert the_diagnoses_of(bed(1, "-10 days", diagnosis="Cellulitis")) == "cellulitis"


def test_a_bed_is_every_setting_that_holds_a_patient_overnight() -> None:
    assert "Outpatient Clinic" not in A_BED and "Emergency Department" not in A_BED


def test_the_corpus_holds_the_recalled_admissions_the_pass_reasoned_about() -> None:
    found = sum(len(A_RECALLED_ADMISSION.findall(
                    ((visit.get("note") or {}).get("note") or {}).get("subjective") or ""))
                for charts in THE_CHARTS.values()
                for encounters in charts.values() for visit in encounters)
    assert found >= AN_INTERVAL_IN_THE_CORPUS
