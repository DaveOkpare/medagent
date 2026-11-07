"""
Drops the twelve day visits dated inside a stay that the record leaves nowhere to put.

`let_a_day_visit_wait_until_the_patient_is_discharged` moves a day visit dated inside an inpatient
stay to the morning after the discharge, and has now placed eighty of them. Twelve cannot go
anywhere, and each was argued with before being dropped:

**Seven sit on the last day of their own stay, with the next visit already holding the morning
after.** PT000040's trachoma review is dated the fifth day of a five-day admission and the next
visit is the day after it, so the only free day is the one the visit already occupies. Shortening
the stay is what would free them, and the record refuses it: all nine stays run a full five days
in their narrative, their observation chart, their fluid balance and their labs alike, so four
independent parts of each record would have to be rewritten to buy the day.

Dating them *before* the admission is the other way out, and it is worse. There is room there -- 23
to 359 days of it -- but every one of these visits is indexed immediately after the stay that
contains it, so a visit dated earlier than its own lower-numbered stay reads backwards; and a visit
dated on a discharge day moved six days back across the admission asserts a clinic attendance on a
day the record never recorded one. Dropping a visit the record cannot place loses content.
Inventing a day for it makes some up.

**PT000412's presbycusis review** is held by a conversation rather than by a visit. The blocker
presents a schistosomiasis as new one day after the admission recording it, which only
`check_new_but_recorded`'s day of grace hides, so carrying that conversation five days further off
would expose a fault rather than settle one.

**PT000481's two** are a newborn's. Its record is a neonatal sepsis with septic shock four days
ago, with a diaper dermatitis and a feeding difficulty dated two days and one day into that
admission -- problems addressed on the ward, emitted as outpatient attendances. The admission is
still running, so there is no morning after to move them to.

Ten conversations cite one of the twelve. Six are re-pointed to a visit for their own topic that
the session could already have read, and the targets are the record's own: PT000251's distress
conversation has five such visits to choose from and takes the most recent one older than itself.

Four cite the only visit their record holds for what they discuss -- a scabies, a newborn's feeding
difficulty, a cannabis dependence, an asthma -- so the conversation existed because the visit did,
and goes with it. The asthma is the one worth stating: PT000315 does hold a second asthma visit,
but it is the intensive-care admission dated the day *after* the conversation, and a conversation
cannot read a visit that has not happened. A target has to be at least as old as the session that
reads it, not merely within a day of it. All four sit in sessions that hold other segments, so no
session is emptied.

**Two more of that shape are left standing, and the reason is a rule worth keeping.** PT000440's
visit 14 is one of the hundred and five severe dehydrations `let_a_severe_dehydration_be_resuscitated`
gave a proper fluid regimen to, and PT000184's visit 17 carries three prose repairs from
`let_a_condition_be_as_old_as_the_record_makes_it`. Both are visits another pass has invested
clinical reasoning in, and its roster rows name them by index. Dropping a visit to settle its date
would throw that work away and leave those rows pointing at nothing, which is a worse record than a
visit dated on its own discharge day. So before dropping a visit, grep `src/sampling` and `tests`
for what names it -- the suite is what caught these two.

Usage:
    python src/sampling/let_a_visit_the_record_cannot_place_be_dropped.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.past_session_summaries_store import (load_past_session_summaries,
                                               save_past_session_summaries)
from sampling.let_a_session_walk_a_visit_through_once import (the_positions_renumbered,
                                                              the_recap_rebuilt,
                                                              the_sibling_clause_rebuilt,
                                                              the_themes_the_session_discusses)
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}


class AVisitWithNowhereToGo(NamedTuple):
    """One day visit inside a stay that the record leaves no day free for."""

    mrn: str
    at: int
    because: str


A_VISIT_WITH_NOWHERE_TO_GO: Dict[str, Tuple[AVisitWithNowhereToGo, ...]] = {
    "train": (
        AVisitWithNowhereToGo("PT000009", 22, "the next visit holds the morning after the discharge"),
        AVisitWithNowhereToGo("PT000040", 7, "the next visit holds the morning after the discharge"),
        AVisitWithNowhereToGo("PT000185", 12, "the next visit holds the morning after the discharge"),
        AVisitWithNowhereToGo("PT000251", 17, "the next visit holds the morning after the discharge"),
        AVisitWithNowhereToGo("PT000315", 4, "the next visit holds the morning after the discharge"),
        AVisitWithNowhereToGo("PT000412", 11,
                              "its conversation cannot travel without exposing a new case the "
                              "chart already records"),
        AVisitWithNowhereToGo("PT000481", 2, "the admission it falls inside is still running"),
        AVisitWithNowhereToGo("PT000481", 3, "the admission it falls inside is still running"),
    ),
    "eval": (
        AVisitWithNowhereToGo("EV000095", 4, "the next visit holds the morning after the discharge"),
        AVisitWithNowhereToGo("EV000128", 13, "the next visit holds the morning after the discharge"),
    ),
}


class ACitationRepointed(NamedTuple):
    """One conversation citing a dropped visit, and the visit of its own topic it reads instead."""

    mrn: str
    session: str
    segment: str
    was: int
    instead: int


# Each target is a visit for the segment's own topic that the session could already have read, so
# the most recent one at least as old as the conversation. PT000412's three presbycusis
# conversations all fall back on the one other hearing visit its chart holds.
A_CITATION_REPOINTED: Dict[str, Tuple[ACitationRepointed, ...]] = {
    "train": (
        ACitationRepointed("PT000040", "S-004", "SEG-01", 7, 1),
        ACitationRepointed("PT000251", "S-014", "SEG-01", 17, 13),
        ACitationRepointed("PT000412", "S-009", "SEG-02", 11, 8),
        ACitationRepointed("PT000412", "S-014", "SEG-01", 11, 8),
        ACitationRepointed("PT000412", "S-017", "SEG-02", 11, 8),
    ),
    "eval": (
        ACitationRepointed("EV000128", "S-006", "SEG-03", 13, 9),
    ),
}


class ASegmentThatGoesWithIt(NamedTuple):
    """One conversation whose only visit for what it discusses is the one being dropped."""

    mrn: str
    session: str
    segment: str
    because: str


A_SEGMENT_THAT_GOES_WITH_IT: Dict[str, Tuple[ASegmentThatGoesWithIt, ...]] = {
    "train": (
        ASegmentThatGoesWithIt("PT000185", "S-012", "SEG-01",
                              "the scabies of visit 12 is the only one her chart records"),
        ASegmentThatGoesWithIt("PT000481", "S-002", "SEG-01",
                              "the feeding difficulty of visit 3 is the only one his chart records"),
        # Her chart holds one other asthma visit and it is the intensive-care admission a day
        # *after* this conversation, which a conversation cannot read.
        ASegmentThatGoesWithIt("PT000315", "S-013", "SEG-03",
                              "its only other asthma visit is the day after the conversation"),
    ),
    "eval": (
        ASegmentThatGoesWithIt("EV000095", "S-003", "SEG-01",
                              "the cannabis dependence of visit 4 is the only one her chart "
                              "records"),
    ),
}


def the_visit_dropped(encounters: List[Dict[str, Any]], at: int) -> bool:
    """Take one visit out of a chart, in place.

    Args:
        encounters: The patient's visits, shortened in place.
        at: The event index of the visit to drop.

    Returns:
        Whether a visit was taken out, which is `False` once it already has been.
    """
    standing = [one for one in encounters if one["metadata"].get("event_index") != at]
    if len(standing) == len(encounters):
        return False
    encounters[:] = standing
    return True


def the_plan_entry_dropped(patient: Dict[str, Any], at: int) -> bool:
    """Take one visit's planned entry, summary and highlights out of a record, in place.

    Args:
        patient: The patient record, changed in place.
        at: The event index of the visit to drop.

    Returns:
        Whether an entry was taken out.
    """
    planned = patient.get("expected_event_timeline") or []
    standing = [one for one in planned if one.get("event_index") != at]
    if len(standing) == len(planned):
        return False
    patient["expected_event_timeline"] = standing
    return True


def the_count_of_visits_re_derived(patient: Dict[str, Any]) -> bool:
    """Bring a record's stated number of visits to the number its timeline now holds, in place.

    `expected_num_encounters` equals the length of the chart in all 1,456 records, so it is a
    derived figure rather than an intention, and dropping a visit moves it.

    Args:
        patient: The patient record, changed in place.

    Returns:
        Whether the figure moved.
    """
    counted = len(patient.get("expected_event_timeline") or ())
    if patient.get("expected_num_encounters") == counted:
        return False
    patient["expected_num_encounters"] = counted
    return True


def the_citation_dropped(record: Dict[str, Any], at: int) -> int:
    """Take a dropped visit out of every conversation that cites it, in place.

    Args:
        record: The patient's conversations, changed in place.
        at: The event index of the visit that has gone.

    Returns:
        How many segments stopped citing it.
    """
    stopped = 0
    for session in record.get("sessions") or ():
        for segment in session.get("segments") or ():
            cited = segment.get("linked_emr_event_indices") or []
            if at in cited:
                segment["linked_emr_event_indices"] = [one for one in cited if one != at]
                stopped += 1
    return stopped


def the_segment_at(record: Dict[str, Any], session: str,
                   segment: str) -> Optional[Dict[str, Any]]:
    """One segment of a record, found by the session and segment it names.

    Args:
        record: The patient's conversations.
        session: The session identifier.
        segment: The segment identifier.

    Returns:
        The segment, or `None` where it has already gone.
    """
    sitting = next((one for one in record.get("sessions") or ()
                    if one.get("session_id") == session), None)
    if sitting is None:
        return None
    return next((one for one in sitting.get("segments") or ()
                 if one.get("segment_id") == segment), None)


def the_citation_repointed(record: Dict[str, Any], row: ACitationRepointed) -> bool:
    """Point one conversation at a visit for its own topic, in place.

    The dropped index is taken out by `the_citation_dropped` first, so this adds the replacement
    rather than swapping it, and adds nothing where the segment already reads the new visit.

    Args:
        record: The patient's conversations, changed in place.
        row: The segment and the visit it reads instead.

    Returns:
        Whether the citation moved.
    """
    segment = the_segment_at(record, row.session, row.segment)
    if segment is None:
        return False
    cited = segment.get("linked_emr_event_indices") or []
    if row.instead in cited:
        return False
    segment["linked_emr_event_indices"] = sorted(cited + [row.instead])
    return True


def the_sitting_of(record: Dict[str, Any], session: str) -> Optional[Dict[str, Any]]:
    """One session of a record, found by its identifier."""
    return next((one for one in record.get("sessions") or ()
                 if one.get("session_id") == session), None)


def the_budget_absorbed(segments: Sequence[Dict[str, Any]], spent: Dict[str, int]) -> None:
    """Give a dropped conversation's turns to the longest one left, in place.

    A session's `total_turns` has a floor to keep, and the turns the dropped conversation was
    given are time the session still ran for, so the longest survivor takes them.

    Args:
        segments: The segments that remain, changed in place.
        spent: The dropped segment's `planned_turns` and `estimated_turns`.
    """
    if not segments:
        return
    longest = max(segments, key=lambda one: one.get("estimated_turns") or 0)
    for field, turns in spent.items():
        longest[field] = (longest.get(field) or 0) + turns


def the_segment_dropped(record: Dict[str, Any], recaps: Dict[str, Any],
                        row: ASegmentThatGoesWithIt) -> Dict[str, int]:
    """Take one conversation out of its session and settle everything that reads it, in place.

    Args:
        record: The patient's conversations, changed in place.
        recaps: Every patient's past-session summaries, changed in place.
        row: The segment to drop.

    Returns:
        What moved, by name.
    """
    sitting = the_sitting_of(record, row.session)
    if sitting is None:
        return {}
    held = sitting.get("segments") or []
    going = next((one for one in held if one.get("segment_id") == row.segment), None)
    if going is None:
        return {}
    spent = {field: going.get(field) or 0 for field in ("planned_turns", "estimated_turns")}
    sitting["segments"] = [one for one in held if one is not going]
    the_budget_absorbed(sitting["segments"], spent)
    moved = {"a conversation that went with its visit": 1,
             "an opening slot renumbered": the_positions_renumbered(sitting["segments"])}
    themes = the_themes_the_session_discusses(sitting["segments"])
    if sitting.get("themes") != themes:
        sitting["themes"] = themes
        moved["a theme list the segments give"] = 1
    budget = sum(one.get("estimated_turns") or 0 for one in sitting["segments"])
    if sitting.get("total_turns") != budget:
        sitting["total_turns"] = budget
        moved["a turn budget recomputed"] = 1
    moved["a brief naming the siblings that remain"] = the_sibling_clause_rebuilt(sitting)
    first = sitting is (record.get("sessions") or [None])[0]
    tools = rebuild_session_tool_list(sitting, first)
    if sitting.get("tool_list") != tools:
        sitting["tool_list"] = tools
        moved["a tool list the segments that remain justify"] = 1
    moved["a recap reading the session back"] = the_recap_rebuilt(recaps, row.mrn, sitting)
    return {name: by for name, by in moved.items() if by}


def _settle(cohort: str, recaps: Dict[str, Any], dry_run: bool) -> Dict[str, int]:
    """Drop one cohort's unplaceable visits and settle what cited them."""
    patients_file, emr_file, seeds_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    by_mrn = {one["mrn_no"]: one for one in patients}
    counted: Dict[str, int] = {}

    def count(name: str, by: int = 1) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    for row in A_SEGMENT_THAT_GOES_WITH_IT[cohort]:
        for name, by in the_segment_dropped(seeds.get(row.mrn) or {}, recaps, row).items():
            count(name, by)
    for row in A_VISIT_WITH_NOWHERE_TO_GO[cohort]:
        if the_visit_dropped(emr.get(row.mrn) or [], row.at):
            count("a visit the record cannot place")
        if the_plan_entry_dropped(by_mrn.get(row.mrn) or {}, row.at):
            count("a planned entry that went with it")
        if the_count_of_visits_re_derived(by_mrn.get(row.mrn) or {}):
            count("a stated number of visits re-derived")
        count("a conversation that stopped citing it",
              the_citation_dropped(seeds.get(row.mrn) or {}, row.at))
    for row in A_CITATION_REPOINTED[cohort]:
        if the_citation_repointed(seeds.get(row.mrn) or {}, row):
            count("a conversation reading a visit about its own topic")
    if counted and not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / seeds_file, seeds)
    return counted


def main() -> None:
    """Drop every day visit inside a stay that its own record leaves no day free for."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    recaps = load_past_session_summaries()
    settled = {cohort: _settle(cohort, recaps, arguments.dry_run) for cohort in COHORT_FILES}
    if any(settled.values()) and not arguments.dry_run:
        save_past_session_summaries(recaps)
    for cohort, counted in settled.items():
        print(cohort, json.dumps(counted, indent=2))


if __name__ == "__main__":
    main()
