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
from that day. Two of the nine carried conversations carry a booking.

Only nine of the twenty-two move. In the other thirteen a second conversation shares the visit's day
without citing it -- PT000418's is a gout triage beside a malaria admission -- and carrying the
visit's own past it would step the record's session dates backwards through the session list, which
the graph warns about as `session_dates_unordered`. Re-dating an unrelated conversation, or
reordering a session list whose positions are load-bearing, is a worse record than a shared day.

Where the gap between the discharge and the next visit cannot hold the move, nothing is forced and
the visit is reported instead.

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


class AGap(NamedTuple):
    """The days a visit moves across: where it is dated now, and where it is going."""

    was: float
    now: float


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


def a_conversation_the_move_would_pass(record: Dict[str, Any],
                                      carried: Sequence[Dict[str, Any]], gap: AGap) -> bool:
    """Whether a conversation the visit is not carrying lies in the span the carried ones cross.

    The graph warns when a record's `date_offset`s step backwards through the session list, so a
    carried conversation may not overtake one that stays. The visit's own day counts as part of
    that span: a conversation sharing the day without citing the visit stays where it is, and five
    records broke this way when only the days strictly between were checked.

    Args:
        record: The patient's conversations.
        carried: The ones moving with the visit, which cannot block it.
        gap: Where the visit is dated now and where it is going.

    Returns:
        Whether one does.
    """
    staying = [session for session in record.get("sessions") or () if session not in carried]
    return any(gap.now <= abs(days_ago(str(session.get("date_offset") or "")) or 0.0) <= gap.was
               for session in staying)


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
            carried = the_chats_on_the_day(record, index, was)
            day = the_day_a_visit_may_take(wanted, the_room_before(encounters, visit), cited_from)
            crowded_gap = day is not None and a_conversation_the_move_would_pass(
                record, carried, AGap(was, day))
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


def main() -> None:
    """Move every day visit dated inside a stay to after the patient was discharged."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        print(cohort, json.dumps(_cohort(cohort, arguments.dry_run), indent=2))


if __name__ == "__main__":
    main()
