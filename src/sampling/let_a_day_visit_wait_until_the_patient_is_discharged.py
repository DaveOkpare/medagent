"""Keep a day visit out of a bed the patient has not left yet.

Ninety-two outpatient and emergency visits are dated inside an overnight stay, and the signature is
mechanical: the stay begins, the day visit is written for the following morning, and the stay runs
five nights. The day visit's diagnosis is almost always unrelated to the admission -- trachoma, a
refractive error, contraceptive counselling -- and nobody leaves a ward mid-stay to attend those.

The stay is the fixed side. Its length is written out again in its observation chart, which holds a
row for each of its five days, so trimming the field would contradict the chart. The day visit moves
instead, to the morning after the discharge, and it keeps its place in the record because every one
of these visits is already indexed immediately after the stay it fell inside.

Nine of the notes open on the template "N units ago <name> was brought in as an emergency with
<diagnosis>", and every one of those intervals is correct arithmetic. Three count back to the stay
the visit sits inside, so the note calls the admission past while the date still has the patient in
the bed; the other six point at an earlier emergency. Each interval is re-derived from the moved date
against the visit it counts from, which rewrites five of the nine and leaves four as they stand. No
other interval in these notes is touched: a last HbA1c, a previous seizure and a similar episode
years back are anchored on no visit, so nothing mechanical can re-derive them.

Twenty-two of these visits are cited by a conversation dated on the visit's own day, and no day
satisfies both leaving the bed and following that chat. The conversation was placed there by the
visit rather than independently -- all twenty-two are dated to the day, and in every one of them the
gap the visit moves into holds no other conversation -- so the pair moves together and the record's
conversations keep their order.

A conversation's day is read by two other passes, and both have to run after this one:
`let_a_recap_name_the_topics_its_session_discussed` dates each recap as its session is dated, and
`let_each_booking_belong_to_its_own_conversation` rebuilds any booking keyed to the day the
conversation used to be held on, because a booking's reference, slot ids and window are all derived
from that day. Three of the carried conversations carry a booking.

In thirteen of the twenty-two a second conversation shares the visit's day without citing it, and
whether that blocks the move is the graph's question rather than a reading of it. `build_graph`
collects a record's session times **in list order** and warns as `session_dates_unordered` where
the sequence steps backwards by more than three days, so a conversation travelling with its visit
may overtake one the list puts before it and may not overtake one the list puts after it. Asking
only whether some session shared the span -- which is what this pass asked at first -- blocked
eight moves the graph would have accepted.

Of the five that genuinely stepped backwards, the session in the way shares the visit's own day,
cites no visit at all, and sits at a coarse offset the few days do not change, so it travels too:
leaving it behind is the only thing putting the list out of order, and having no citation it has
none to invalidate. Two kinds still stay. One citing another visit stays, because its own date
answers to that visit. So does one presenting a case as new where some visit more than a day before
it records that condition, because `semantic_checks.check_new_but_recorded` grades such a segment
against the chart whether it cites a visit or not. PT000412's blocker presents a schistosomiasis its
own admission records and stays, where PT000361's presents a urinary infection and PT000418's a
gout, neither of which any visit records, so the check cannot fire and both travel.

Eighty of the ninety-two are settled this way. The twelve the record leaves no day free for are
reported here and dropped by `let_a_visit_the_record_cannot_place_be_dropped`, which argues each of
them before taking it out.

Usage:
    python src/sampling/let_a_day_visit_wait_until_the_patient_is_discharged.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.past_session_summaries_store import (load_past_session_summaries,
                                               save_past_session_summaries)
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# The settings that hold a patient overnight. A visit in any other setting ends the day it begins.
A_BED = ("Inpatient Ward", "ICU / Intensive Care", "Surgical Inpatient Ward / Operating Room")
AS_A_DATE_IS_WRITTEN = "-{days:.0f} days"
# A stay with no recorded length still held the patient for a night.
A_STAY_IS_AT_LEAST = 1
A_DAY_AFTER_DISCHARGE = 1
DAYS_IN = {"day": 1.0, "week": 7.0, "month": 30.0, "year": 365.0}
# The opening the generator writes for a visit that stands on an earlier admission. It names the
# admission's own diagnosis, which is what makes it the only interval in these notes safe to
# re-derive: the visit counted from is the one the sentence names, not the one nearest the date.
A_RECALLED_ADMISSION = re.compile(
    r"(\d+(?:\.\d+)?)\s*(day|week|month|year)s?\s+ago\s+\S+\s+(?:was|were)\s+"
    r"(?:brought\s+in\s+as\s+an\s+emergency|in\s+intensive\s+care|in\s+theatre|in\s+hospital)"
    r"\s+with\s+([^,.;\u2013\u2014]+)", re.I)
# How far ahead of a conversation the visit it cites may be dated. The graph reads a citation as
# looking forward only once the visit is more than a day after the chat, so a day is the grace.
A_CHAT_MAY_LEAD_BY = 1
# `build_graph.regressions`' own slack, which absorbs equivalent spellings of one date. Mirrored
# rather than imported so that a pass does not reach into the viewer, and pinned against the
# viewer's own constant by the suite.
A_SESSION_LIST_MAY_STEP_BACK_BY = 3.0


class AMovingVisit(NamedTuple):
    """The visit being moved: which one it is, where it stands and where it is going."""

    index: Any
    was: float
    to: float
# A conversation of this type is graded against the visits around it by
# `semantic_checks.check_new_but_recorded`, so its date answers to the chart even where it cites
# no visit, and it does not travel with one.
PRESENTS_A_CASE_AS_NEW = frozenset({"New Case Presentation -> Triage -> Recommendation/Booking"})
# `check_new_but_recorded` reads a new-case segment against every visit strictly more than this
# many days before it, so a visit exactly a day earlier is already excused and only a move that
# opens the gap wider exposes it.
A_NEW_CASE_IS_EXCUSED_WITHIN = 1.0
# How near the named visit must be to what an interval points at to be the one meant. Half of the
# interval's own unit, because a claim in months cannot resolve to the day.
WITHIN_HALF_A_UNIT = 0.5
# Words that name no illness, so a shared "acute" is not a shared diagnosis. Severity and episode
# words go too: a note recalling "cholera with severe dehydration" and a visit coded "cholera with
# some dehydration" are the same admission, and the wording they disagree on is another pass's.
A_WORD_THAT_NAMES_NO_ILLNESS = frozenset({
    "with", "and", "the", "for", "of", "a", "an", "in", "on", "to", "that", "acute", "chronic",
    "severe", "suspected", "first", "second", "episode", "recurrent", "recurrence", "unspecified",
    "probable", "likely", "confirmed", "moderate", "mild", "some", "due", "secondary"})
# How much of a recalled diagnosis's own vocabulary a visit has to share to be that admission. A
# note abbreviates where the record spells out -- "Acute COPD exacerbation" against "Acute
# Exacerbation of Chronic Obstructive Pulmonary Disease" -- so a substring test is no use here.
ENOUGH_OF_A_DIAGNOSIS = 0.5


class AVisitAlready(NamedTuple):
    """One of a record's other visits: the day it fell on and the diagnoses it names."""

    day: float
    diagnoses: str


class AMove(NamedTuple):
    """Where a day visit is dated, where it is going, and the other visits its record holds."""

    at: float
    to: float
    visits: Tuple[AVisitAlready, ...]


class ARecalledAdmission(NamedTuple):
    """What a note's opening claims about the admission the visit stands on."""

    claimed: float
    unit: float
    diagnosis: str


class AnOnsetTheNoteDates(NamedTuple):
    """A day visit whose own note dates an onset that has to clear the discharge as well."""

    mrn: str
    index: int
    days: int
    because: str


THE_ONSET_A_NOTE_DATES = (
    AnOnsetTheNoteDates(
        "PT000122", 5, 21,
        "the note has the back pain beginning three days after he lifted something heavy, and a man "
        "in intensive care for Guillain-Barre syndrome lifted nothing, so the lifting has to fall "
        "after the discharge as well -- and not the morning after it, because the illness he was "
        "discharged from leaves weakness for weeks, so the three days are counted from three weeks "
        "on rather than from the first day home"),
)


def _when(encounter: Dict[str, Any]) -> float:
    """How many days ago a visit happened, as a positive number."""
    return abs(days_ago(str(encounter["metadata"].get("date_offset") or "")) or 0.0)


def _nights(encounter: Dict[str, Any]) -> float:
    """How many nights a stay held the patient."""
    return encounter.get("length_of_stay_days") or A_STAY_IS_AT_LEAST


def the_stays_in(encounters: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every overnight stay in one record, oldest first.

    Args:
        encounters: The patient's visits.

    Returns:
        The stays, in the order the patient had them.
    """
    return sorted((one for one in encounters if one["metadata"].get("setting") in A_BED),
                  key=lambda one: -_when(one))


def the_day_visits_inside(stay: Dict[str, Any],
                          encounters: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every visit with no bed of its own that is dated inside one stay.

    Args:
        stay: The admission.
        encounters: The patient's visits.

    Returns:
        Those visits, the earliest first.
    """
    arrived = _when(stay)
    discharged = arrived - _nights(stay)
    return sorted((one for one in encounters
                   if one is not stay and one["metadata"].get("setting") not in A_BED
                   and discharged < _when(one) < arrived),
                  key=lambda one: -_when(one))


def the_clearance(visit: Dict[str, Any]) -> int:
    """The extra days a visit's own note needs between the discharge and the visit.

    Args:
        visit: The day visit, identified by the record and index its metadata carries.

    Returns:
        The days of clearance the roster names for it, or nought.
    """
    metadata = visit["metadata"]
    return next((row.days for row in THE_ONSET_A_NOTE_DATES
                 if row.mrn == metadata.get("mrn_no")
                 and row.index == metadata.get("event_index")), 0)


def the_illness_words_in(named: str) -> FrozenSet[str]:
    """The words of a diagnosis that actually name an illness.

    Args:
        named: A diagnosis, as a note or a visit writes it.

    Returns:
        Its lowercased words, without the ones every diagnosis shares.
    """
    return frozenset(word for word in re.findall(r"[a-z]+", named.lower())
                     if word not in A_WORD_THAT_NAMES_NO_ILLNESS and len(word) > 3)


def it_is_the_same_admission(named: str, diagnoses: str) -> bool:
    """Whether a recalled diagnosis and a visit's own diagnoses name the same admission.

    Args:
        named: The diagnosis the note recalls.
        diagnoses: Every diagnosis the visit carries.

    Returns:
        Whether enough of the recalled diagnosis's own vocabulary appears among them.
    """
    wanted = the_illness_words_in(named)
    if not wanted:
        return False
    return len(wanted & the_illness_words_in(diagnoses)) / len(wanted) >= ENOUGH_OF_A_DIAGNOSIS


def the_diagnoses_of(encounter: Dict[str, Any]) -> str:
    """Every diagnosis one visit names, lowercased, for a recalled admission to be matched against.

    Args:
        encounter: The visit.

    Returns:
        The names, joined.
    """
    named = encounter["metadata"].get("diagnoses") or ()
    return " | ".join(str(one.get("name") or "") for one in named).lower()


def the_other_visits_in(encounters: Sequence[Dict[str, Any]],
                        moving: Dict[str, Any]) -> Tuple[AVisitAlready, ...]:
    """Each of a record's visits apart from the one being moved.

    Args:
        encounters: The patient's visits.
        moving: The visit being moved, which is left out.

    Returns:
        Those visits, with the day each fell on.
    """
    return tuple(AVisitAlready(_when(one), the_diagnoses_of(one))
                 for one in encounters if one is not moving)


def the_chats_citing(record: Dict[str, Any], index: Any) -> Tuple[Dict[str, Any], ...]:
    """Every conversation of a record that cites one visit.

    Args:
        record: The patient's conversations.
        index: The event index of the visit.

    Returns:
        Those conversations.
    """
    return tuple(session for session in record.get("sessions") or ()
                 if any(index in (segment.get("linked_emr_event_indices") or ())
                        for segment in session.get("segments") or ()))


def the_chats_on_the_day(record: Dict[str, Any], index: Any,
                         day: float) -> Tuple[Dict[str, Any], ...]:
    """Every conversation dated on a visit's own day that cites that visit.

    Such a conversation was placed by the visit rather than independently, so it travels with it.

    Args:
        record: The patient's conversations.
        index: The event index of the visit being moved.
        day: How many days ago the visit is dated now.

    Returns:
        Those conversations.
    """
    return tuple(session for session in the_chats_citing(record, index)
                 if abs(days_ago(str(session.get("date_offset") or "")) or 0.0) == day)


def the_chat_that_cites(record: Dict[str, Any], index: Any, day: float) -> float:
    """The earliest day a visit may take for every conversation staying put to still follow it.

    A conversation on the visit's own day is left out of the bound, because it moves with the visit.

    Args:
        record: The patient's conversations.
        index: The event index of the visit being moved.
        day: How many days ago the visit is dated now.

    Returns:
        How many days ago that is, or nought where no conversation stays behind to cite it.
    """
    staying = [abs(days_ago(str(session.get("date_offset") or "")) or 0.0)
               for session in the_chats_citing(record, index)
               if abs(days_ago(str(session.get("date_offset") or "")) or 0.0) != day]
    return max(staying) - A_CHAT_MAY_LEAD_BY if staying else 0.0


def the_sessions_would_step_back(record: Dict[str, Any], travelling: Sequence[Dict[str, Any]],
                                 day: float) -> bool:
    """Whether moving the travelling conversations to `day` leaves the session list out of order.

    This is the graph's own rule rather than a reading of it. `build_graph` collects a record's
    session times **in list order** and warns where the sequence steps backwards by more than its
    slack, so what matters is a session's position in the list and not merely its date: a
    conversation travelling with its visit may overtake one the list puts before it, and may not
    overtake one the list puts after it. An earlier reading asked only whether any session that
    stays shared the span, which blocked eight moves the graph would have accepted.

    Args:
        record: The patient's conversations.
        travelling: The ones moving with the visit.
        day: How many days ago they are going.

    Returns:
        Whether the list would step backwards.
    """
    moving = {id(session) for session in travelling}
    times = []
    for session in record.get("sessions") or ():
        stands = days_ago(str(session.get("date_offset") or ""))
        if stands is None:
            continue
        times.append(-day if id(session) in moving else -abs(stands))
    return any(before - after > A_SESSION_LIST_MAY_STEP_BACK_BY
               for before, after in zip(times, times[1:]))


def a_visit_already_records(encounters: Sequence[Dict[str, Any]], segment: Dict[str, Any],
                            day: float) -> bool:
    """Whether a segment presenting a case as new would be graded against a visit at `day`.

    `semantic_checks.check_new_but_recorded` warns where a new-case segment names a condition some
    visit more than a day before it already records. A conversation of that kind is therefore read
    against the chart whether or not it cites a visit, so its date is load-bearing and it does not
    travel -- but only where such a visit exists. PT000412's blocker presents a schistosomiasis its
    own admission records and stays; PT000361's presents a urinary infection and PT000418's a gout,
    neither of which any visit records, so the check cannot fire and both travel.

    Args:
        encounters: The patient's visits.
        segment: One segment of the conversation being considered.
        day: How many days ago the conversation would be dated.

    Returns:
        Whether the segment is one graded against a visit that far back.
    """
    if segment.get("discussion_type") not in PRESENTS_A_CASE_AS_NEW:
        return False
    topic = str(segment.get("specific_condition_name") or "").lower()
    if not topic:
        return False
    for encounter in encounters:
        metadata = encounter["metadata"]
        stood = abs(days_ago(str(metadata.get("date_offset") or "")) or 0.0)
        if stood <= day + A_NEW_CASE_IS_EXCUSED_WITHIN:
            continue
        for diagnosis in metadata.get("diagnoses") or ():
            named = str(diagnosis.get("name") or "").lower()
            if named and (topic in named or named in topic):
                return True
    return False


def the_chats_that_travel(record: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                          moving: "AMovingVisit") -> Tuple[Dict[str, Any], ...]:
    """Every conversation that has to move with a visit, in the order the record lists them.

    A conversation on the visit's own day that cites it was placed by the visit and travels with
    it. So does one sharing that day which cites no visit at all and which the list puts after
    those -- leaving it behind is what makes the list step backwards, its date is coarse enough
    that the few days do not change what it says, and having no citation it has none to invalidate.

    Two kinds stay. One that cites another visit stays, because its own date answers to that
    visit. So does one presenting a case as new, because `semantic_checks.check_new_but_recorded`
    grades such a segment against every visit more than a day before it, whether the segment cites
    that visit or not -- so its date is load-bearing with no citation at all. PT000412 taught this:
    its blocking conversation presents a schistosomiasis as new one day after the admission
    recording it, which only the check's day of grace was hiding, and carrying the conversation
    five days further off exposed it.

    Args:
        record: The patient's conversations.
        encounters: The patient's visits, read for what a new case would be graded against.
        moving: The visit being moved.

    Returns:
        Those conversations.
    """
    sessions = list(record.get("sessions") or ())
    placed_by_it = set(map(id, the_chats_on_the_day(record, moving.index, moving.was)))
    if not placed_by_it:
        return ()
    last = max(position for position, session in enumerate(sessions) if id(session) in placed_by_it)
    travelling = []
    for position, session in enumerate(sessions):
        on_the_day = abs(days_ago(str(session.get("date_offset") or "")) or 0.0) == moving.was
        cites_nothing = not any(segment.get("linked_emr_event_indices")
                                for segment in session.get("segments") or ())
        graded = any(a_visit_already_records(encounters, segment, moving.to)
                     for segment in session.get("segments") or ())
        if id(session) in placed_by_it or (position > last and on_the_day and cites_nothing
                                           and not graded):
            travelling.append(session)
    return tuple(travelling)


def the_chats_carried(carried: Sequence[Dict[str, Any]], day: float) -> int:
    """Date each conversation a visit carries as the visit is now dated, in place.

    Args:
        carried: The conversations dated on the visit's own day that cite it.
        day: How many days ago the visit now is.

    Returns:
        How many conversations moved.
    """
    written = AS_A_DATE_IS_WRITTEN.format(days=day)
    moved = 0
    for session in carried:
        if session.get("date_offset") != written:
            session["date_offset"] = written
            moved += 1
    return moved


def the_room_before(encounters: Sequence[Dict[str, Any]], moving: Dict[str, Any]) -> float:
    """The fewest days ago a visit may be dated without overtaking the visit after it.

    Args:
        encounters: The patient's visits.
        moving: The visit being moved.

    Returns:
        The day, exclusive, that the move has to stay behind.
    """
    arrival = _when(moving)
    after = [one.day for one in the_other_visits_in(encounters, moving) if one.day < arrival]
    return max(after) if after else 0.0


def the_day_a_visit_may_take(wanted: float, floor: float, cited_from: float) -> Optional[float]:
    """The day a visit moves to, where its record leaves room for it.

    A day another visit already holds needs no separate check. It is more recent than the visit
    being moved, so it is one of the days the floor is the greatest of, and the bound catches it.

    Args:
        wanted: How many days ago the visit should be, as a positive number.
        floor: The day the move has to stay behind, exclusive.
        cited_from: The earliest day that keeps every conversation citing the visit after it.

    Returns:
        The day to write, or `None` where the gap holds nothing.
    """
    return wanted if wanted > floor and wanted >= cited_from else None


def the_day_after(stay: Dict[str, Any], visit: Dict[str, Any]) -> float:
    """The day a visit wants, for the patient to have left the bed before attending it.

    Args:
        stay: The admission the visit fell inside.
        visit: The day visit being moved, read for any onset its own note dates.

    Returns:
        How many days ago the visit should be, as a positive number.
    """
    discharged = _when(stay) - _nights(stay)
    return discharged - A_DAY_AFTER_DISCHARGE - the_clearance(visit)


def the_visit_counted_from(recalled: ARecalledAdmission, move: AMove) -> Optional[float]:
    """The visit an interval counts from, which is the one whose diagnosis the sentence names.

    Two of a record's visits can fall equally near the day an interval points at, and the nearer of
    them is not always the one meant: PT000411's "9 weeks ago ... brought in as an emergency with
    Hypertensive emergency" sits two days from a cystitis clinic and two from the hypertensive
    emergency itself. The diagnosis decides it, and the date is left as the guard.

    Args:
        recalled: What the sentence claims, and the diagnosis it names.
        move: Where the visit is, where it is going, and the other visits its record holds.

    Returns:
        That visit's day, or `None` where the record names no such admission near enough.
    """
    pointed_at = move.at + recalled.claimed * recalled.unit
    named = [one.day for one in move.visits
             if it_is_the_same_admission(recalled.diagnosis, one.diagnoses)]
    near = min(named, key=lambda day: abs(day - pointed_at), default=None)
    if near is None or abs(near - pointed_at) > recalled.unit * WITHIN_HALF_A_UNIT:
        return None
    return near


def the_recalls_re_derived(text: str, move: AMove) -> Tuple[str, int]:
    """Rewrite every recalled admission in a passage so it counts from the visit's new date.

    Args:
        text: The passage as it stands.
        move: Where the visit is, where it is going, and its record's other visit days.

    Returns:
        The passage with each interval re-derived, and how many figures changed.
    """
    changed = 0
    for match in reversed(tuple(A_RECALLED_ADMISSION.finditer(text))):
        recalled = ARecalledAdmission(float(match.group(1)), DAYS_IN[match.group(2).lower()],
                                      match.group(3).strip().lower())
        counted_from = the_visit_counted_from(recalled, move)
        if counted_from is None:
            continue
        figure = round((counted_from - move.to) / recalled.unit)
        if figure == round(recalled.claimed):
            continue
        text = f"{text[:match.start(1)]}{figure:g}{text[match.end(1):]}"
        changed += 1
    return text, changed


def the_note_re_derived(visit: Dict[str, Any], move: AMove) -> int:
    """Re-derive every recalled admission in one visit's note, in place.

    Args:
        visit: The visit being moved.
        move: Where it is, where it is going, and its record's other visit days.

    Returns:
        How many intervals were rewritten.
    """
    note = (visit.get("note") or {}).get("note") or {}
    changed = 0
    for field, value in note.items():
        if not isinstance(value, str):
            continue
        settled, took = the_recalls_re_derived(value, move)
        if took:
            note[field] = settled
            changed += took
    return changed


def _dated(visit: Dict[str, Any], day: float, planned: Dict[Any, Dict[str, Any]]) -> None:
    """Write a visit's new day to the chart and to the planned timeline that mirrors it."""
    written = AS_A_DATE_IS_WRITTEN.format(days=day)
    visit["metadata"]["date_offset"] = written
    entry = planned.get(visit["metadata"].get("event_index"))
    if entry is not None:
        entry["planned_date_offset"] = written


def why_it_stays(wanted: float, cited_from: float, in_the_gap: bool) -> str:
    """Why a day visit inside a stay has to be left where it is.

    Args:
        wanted: The day the visit would have moved to.
        cited_from: The earliest day the conversations staying behind leave it.
        in_the_gap: Whether a conversation it is not carrying falls in the gap.

    Returns:
        The reason, for the report.
    """
    if in_the_gap:
        return "a conversation it is not carrying lies in the span the move would cross"
    if wanted < cited_from:
        return "a conversation dated away from the visit already cites it"
    return "the next visit already holds the day after the discharge"


def the_day_visits_settled(encounters: List[Dict[str, Any]], patient: Dict[str, Any],
                           record: Dict[str, Any]) -> Tuple[int, int, int, List[str]]:
    """Move every day visit out of the stay it falls inside, in place.

    Args:
        encounters: The patient's visits, corrected in place.
        patient: Their biodata, whose planned timeline follows each move.
        record: Their conversations, read for which of them already cite the visit.

    Returns:
        How many visits moved, how many intervals were re-derived, how many conversations were
        carried with them, and the visits left alone.
    """
    planned = {entry.get("event_index"): entry
               for entry in patient.get("expected_event_timeline") or ()}
    moved = re_derived = carried_chats = 0
    crowded: List[str] = []
    for stay in the_stays_in(encounters):
        for visit in the_day_visits_inside(stay, encounters):
            index = visit["metadata"].get("event_index")
            was = _when(visit)
            wanted = the_day_after(stay, visit)
            cited_from = the_chat_that_cites(record, index, was)
            day = the_day_a_visit_may_take(wanted, the_room_before(encounters, visit), cited_from)
            carried = () if day is None else the_chats_that_travel(
                record, encounters, AMovingVisit(index, was, day))
            crowded_gap = day is not None and the_sessions_would_step_back(record, carried, day)
            if day is None or crowded_gap:
                crowded.append(f"E{index} ({why_it_stays(wanted, cited_from, crowded_gap)})")
                continue
            re_derived += the_note_re_derived(
                visit, AMove(was, day, the_other_visits_in(encounters, visit)))
            _dated(visit, day, planned)
            carried_chats += the_chats_carried(carried, day)
            moved += 1
    return moved, re_derived, carried_chats, crowded


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Move one cohort's day visits out of the stays they fall inside."""
    patients_file, emr_file, seeds_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    moved = re_derived = carried = 0
    crowded: Dict[str, List[str]] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        took, settled, chats, tight = the_day_visits_settled(emr.get(mrn) or [], patient,
                                                             seeds.get(mrn) or {})
        moved += took
        re_derived += settled
        carried += chats
        if tight:
            crowded[mrn] = tight
    if moved and not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / seeds_file, seeds)
    counted: Dict[str, Any] = {}
    if moved:
        counted["a day visit moved to the morning after the discharge"] = moved
    if re_derived:
        counted["an interval re-derived from the moved date"] = re_derived
    if carried:
        counted["a conversation carried to the day its visit moved to"] = carried
    if crowded:
        counted["a visit with no room between the discharge and the next visit"] = crowded
    return counted


def the_recaps_dated_as_their_sessions(dry_run: bool) -> int:
    """Bring each session's recap to the date the session itself now carries.

    `recall_past_conversations` serves a record's recaps, and 8,764 of the corpus's 8,781 of them
    spell their date exactly as the session does, so that is the invariant rather than a coarse
    restatement of it. Carrying a conversation to the day its visit moved to leaves its own recap
    behind, and both cohorts' recaps live in the one file.

    Args:
        dry_run: Whether to leave the file alone.

    Returns:
        How many recaps were re-dated.
    """
    summaries = load_past_session_summaries()
    dated = 0
    for seeds_file in (file for _, _, file in COHORT_FILES.values()):
        seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
        for mrn, record in seeds.items():
            stands = {str(session.get("session_id")): session.get("date_offset")
                      for session in record.get("sessions") or ()}
            for recap in summaries.get(mrn) or ():
                wanted = stands.get(str(recap.get("session_id")))
                if wanted is not None and recap.get("date_offset") != wanted:
                    recap["date_offset"] = wanted
                    dated += 1
    if dated and not dry_run:
        save_past_session_summaries(summaries)
    return dated


def main() -> None:
    """Move every day visit dated inside a stay to after the patient was discharged."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        print(cohort, json.dumps(_cohort(cohort, arguments.dry_run), indent=2))
    dated = the_recaps_dated_as_their_sessions(arguments.dry_run)
    if dated:
        print("recaps", json.dumps({"a recap dated as its own session": dated}, indent=2))


if __name__ == "__main__":
    main()
