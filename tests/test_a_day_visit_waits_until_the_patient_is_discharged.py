"""A day visit falls outside the stay the patient had not yet left.

Covers `let_a_day_visit_wait_until_the_patient_is_discharged`. Ninety-two outpatient and emergency
visits were dated inside an overnight stay; eighty-one moved to the morning after the discharge and
thirty-three are left where they are. Twenty-two of those are cited by a conversation that is
itself dated inside the stay, so moving the visit past the discharge would move it past the chat
that reads it, and re-dating conversations belongs to the chat passes. The other eleven have no gap
between the discharge and the next visit. One test proves that of each of the thirty-three rather
than taking it on trust.

The intervals are checked by re-derivation, not by pinning words: each of the nine notes that opens
on a recalled admission names that admission's own diagnosis, so the figure can be recomputed from
the visit the record holds under that name and compared with what the note says.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_day_visit_wait_until_the_patient_is_discharged import (
    AMove, A_BED, A_RECALLED_ADMISSION, COHORT_FILES, DAYS_IN, THE_ONSET_A_NOTE_DATES,
    AVisitAlready, ARecalledAdmission, _when, the_clearance, the_day_after, the_day_visits_inside,
    the_chat_that_cites, the_day_a_visit_may_take, the_diagnoses_of, the_other_visits_in,
    the_recalls_re_derived, the_room_before, the_stays_in, the_visit_counted_from, why_it_stays)

THE_CHARTS = {cohort: json.loads((DATA_DIR / files[1]).read_text(encoding="utf-8"))
              for cohort, files in COHORT_FILES.items()}
THE_RECORDS = {cohort: json.loads((DATA_DIR / files[0]).read_text(encoding="utf-8"))
               for cohort, files in COHORT_FILES.items()}
THE_CONVERSATIONS = {cohort: json.loads((DATA_DIR / files[2]).read_text(encoding="utf-8"))
                     for cohort, files in COHORT_FILES.items()}
A_VISIT_THE_RECORD_CANNOT_MOVE = {
    ("EV000060", 19), ("EV000095", 4), ("EV000128", 13), ("EV000173", 16), ("EV000223", 17),
    ("PT000009", 22), ("PT000040", 7), ("PT000065", 5), ("PT000096", 11), ("PT000163", 22),
    ("PT000184", 17), ("PT000185", 12), ("PT000209", 19), ("PT000226", 12), ("PT000251", 17),
    ("PT000268", 14), ("PT000292", 3), ("PT000315", 4), ("PT000318", 11), ("PT000345", 9),
    ("PT000361", 8), ("PT000361", 10), ("PT000380", 11), ("PT000407", 22), ("PT000411", 14),
    ("PT000412", 11), ("PT000416", 12), ("PT000418", 7), ("PT000440", 14), ("PT000440", 15),
    ("PT000481", 2), ("PT000481", 3), ("PT000489", 8)}
A_CHART_WORTH_TRUSTING = 1900
AN_INTERVAL_IN_THE_CORPUS = 9
A_RECORD_THAT_CANNOT_MOVE = 33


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
def test_no_day_visit_is_dated_inside_a_stay_beyond_the_ones_that_cannot_move(cohort: str) -> None:
    adrift = {(mrn, visit["metadata"]["event_index"])
              for mrn, visit, _, _ in every_day_visit_inside_a_stay(cohort)}
    assert adrift <= A_VISIT_THE_RECORD_CANNOT_MOVE


def test_every_visit_the_record_cannot_move_is_still_in_the_corpus() -> None:
    """A row that stops applying is a row to delete, so the roster is held to its own size."""
    found = {(mrn, visit["metadata"]["event_index"])
             for cohort in THE_CHARTS for mrn, visit, _, _ in every_day_visit_inside_a_stay(cohort)}
    assert found == A_VISIT_THE_RECORD_CANNOT_MOVE
    assert len(found) == A_RECORD_THAT_CANNOT_MOVE


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_visit_left_inside_a_stay_has_nowhere_to_go(cohort: str) -> None:
    """The eleven are proved crowded rather than excused, so one freeing up would fail here."""
    for mrn, visit, stay, encounters in every_day_visit_inside_a_stay(cohort):
        index = visit["metadata"]["event_index"]
        cited_from = the_chat_that_cites(THE_CONVERSATIONS[cohort].get(mrn) or {}, index)
        assert the_day_a_visit_may_take(the_day_after(stay, visit),
                                        the_room_before(encounters, visit),
                                        cited_from) is None, (mrn, index)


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


def test_a_visit_may_be_dated_one_day_after_the_chat_that_cites_it() -> None:
    """The graph allows a day of grace before it calls a citation forward-looking."""
    assert the_day_a_visit_may_take(7.0, 0.0, 7.0) == 7.0


def test_a_conversation_citing_nothing_bounds_no_move() -> None:
    assert the_chat_that_cites({"sessions": [{"date_offset": "-3 days", "segments": []}]}, 2) == 0.0


def test_the_latest_conversation_citing_a_visit_is_the_one_that_bounds_it() -> None:
    record = {"sessions": [{"date_offset": "-90 days",
                            "segments": [{"linked_emr_event_indices": [2]}]},
                           {"date_offset": "-30 days",
                            "segments": [{"linked_emr_event_indices": [2]}]}]}
    assert the_chat_that_cites(record, 2) == 89.0


def test_a_visit_held_by_its_conversation_says_so() -> None:
    assert why_it_stays(4.0, 8.0) == "a conversation dated inside the stay already cites it"


def test_a_visit_held_by_the_next_visit_says_so() -> None:
    assert why_it_stays(4.0, 0.0) == "the next visit already holds the day after the discharge"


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
