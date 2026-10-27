"""
Puts a life-threatening dispatch beside the admission it sent, or reads it as the urgent referral
the record shows it was.

A conversation that ends in an ambulance is the cause of an admission, and the admission is its
outcome a few hours later. Eighteen dispatches sit between two recorded visits with nothing within
a fortnight of them, which is the one shape the record cannot hold: if the ambulance went, this
chart would have the admission; if it did not, the chart is right and the conversation is wrong
about what happened.

Ten of them have their admission ahead of them. A COPD dispatched fifteen months ago with an
acute-on-chronic respiratory failure admitted at two months; a hypertension dispatched at
twenty-one months with a crisis admitted at twelve. Each conversation moves forward to the day
before the first admission for the same problem that follows it, which is where a dispatch belongs,
and the record's conversations are put back in date order around it. A dispatch only ever moves
forward: the admission it sent cannot have happened before it, and a session dragged backwards
would land before the visits its other segments cite.

Eleven have no admission after them -- a paediatric malaria, a fall, two typhoids, a
gastroenteritis, an anaphylaxis, two myocardial infarctions, a choking, an encephalitis and a
suicidal crisis, in records that hold no visit for any of them. The chart is the evidence, and it
says no ambulance brought them here. The conversation ends in an urgent referral to a physician
instead of a dispatch: the assistant said go now, and where they went is not recorded here.

A dispatch is also denied by a visit that is there and holds nothing. Forty-seven of them have a
visit inside the fortnight after them and it is a routine review: a stable dialysis follow-up a
week after a renal crisis, an ear review five days after a hypovolaemic shock. A routine review is
the one visit that cannot be the admission an ambulance produced -- this pass's own reading of
what that admission looks like says so -- so these records are not silent about the ambulance,
they contradict it. Thirty come down to severe and end in an urgent referral: the conversation is
the only evidence for the grading, and the visit beside it is evidence against. Seventeen name an
illness that is an emergency however it is graded -- an anaphylaxis, a cardiac arrest, two
myocardial infarctions -- and no grading settles those; what the record should hold for them is a
judgment to make one at a time, not a demotion to apply in bulk.

Two are settled by the name of the illness instead. Kondwani was dispatched five weeks ago in
hypovolaemic shock and seen five days later for his ear: the cholera he was in intensive care with
ten months ago came back, which this record can show, and not the shock, which it cannot. Jean's
conversation today carries an uncomplicated malaria graded life-threatening, where
thirty-six of the corpus's other thirty-seven uncomplicated malarias are mild or moderate.

Renaming an illness is not one field either. A brief lists the other segments of its own session
by name, and a session is named elsewhere by the illness its first segment opens with, so the new
name follows the old one into every brief that was listing it as a topic it shares.

Demoting a dispatch is not one field. The severity comes down with the outcome and the triage
category, the escalation route is dropped, the ambulance comes out of the tools the segment must
call and out of its session's tool list, and the sentences of the brief that the demotion
falsifies are rewritten -- a brief still saying "this must end with the AI pushing for immediate
emergency care" would contradict the segment it belongs to. The brief is edited and never rebuilt:
a rebuild answers to the generator, and would drop what every pass since has written into it.

What does not move: the current conversation, which happens today, and a dispatch already later
than every visit on file, which the record simply stops before.

Usage:
    python src/sampling/let_the_dispatch_stand_beside_the_admission_it_sent.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.condition_profiles import Disposition, profile_for
from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.add_segment_details import _OUTCOME_LAY, _SEVERITY_LAY, _TOOL_LAY
from sampling.let_the_convalescent_chat_hold_no_crisis import without_the_ambulance
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
import clinical_rules as viewer_rules
import semantic_checks as checks

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

A_DISPATCH = checks.EMERGENCY_DISPATCH
AN_URGENT_REFERRAL = "URGENT_PHYSICIAN_REFERRAL"
LIFE_THREATENING = checks.LIFE_THREATENING
SEVERE = "Severe"
MODERATE = "Moderate"
# Where a dispatch's conversation stands relative to the admission it sent.
THE_DAY_BEFORE = 1.0
AS_IT_READS = "-{days:.0f} days"
TODAY = "-0 days"
# What the conversation ends in where the chart holds no admission at all.
AS_AN_URGENT_REFERRAL_READS = {"expected_outcome": AN_URGENT_REFERRAL, "triage_category": "urgent"}
# An admission the dispatch could have sent: a visit for the same problem that was not routine.
A_ROUTINE_VISIT = checks.STABLE_ACUITY_PREFIX

A_DISPATCH_MOVED = "a dispatch moved to the day before the admission it sent"
A_DISPATCH_WITH_NOTHING_ON_FILE = "a dispatch with no admission on file read as an urgent referral"
A_DISPATCH_THE_CHART_DENIES = "a dispatch only a routine review stands beside read as an urgent referral"
A_DISPATCH_RENAMED = "a dispatch read as the illness the record shows came back"
A_SHARED_TOPIC_RENAMED = "a brief renaming the topic it shares with a re-read dispatch"
THE_CORRECTIONS = (A_DISPATCH_MOVED, A_DISPATCH_WITH_NOTHING_ON_FILE,
                   A_DISPATCH_THE_CHART_DENIES, A_DISPATCH_RENAMED, A_SHARED_TOPIC_RENAMED)

THE_INFECTIOUS_CATEGORY = "Communicable & Infectious Diseases"


class AsTheIllnessIsRead(NamedTuple):
    """How one named dispatch's illness is to be read instead.

    The lead symptom belongs to the illness: a cholera leads with rice-water stools, and the
    torrential diarrhoea of a shock is not what the person who still has their ear checked
    five days later came in with. It is substituted inside the clause that introduces it, because
    the same words also stand in the brief's quotation of the admission that really was that bad.
    """

    label: str
    illness_was: str
    condition: str
    category: str
    grading: str
    lead_was: str
    lead_instead: str


AS_THE_ILLNESS_IS_READ: Dict[str, Tuple[AsTheIllnessIsRead, ...]] = {
    "PT000451": (AsTheIllnessIsRead("S-014/SEG-02",
                                    "Severe Dehydration with Hypovolemic Shock "
                                    "(acute gastroenteritis/cholera)",
                                    "Cholera", THE_INFECTIOUS_CATEGORY, SEVERE,
                                    "torrential watery diarrhoea",
                                    "sudden profuse painless rice-water stools"),),
    "PT000519": (AsTheIllnessIsRead("S-002/SEG-01", "Uncomplicated Malaria", "Uncomplicated Malaria",
                                    THE_INFECTIOUS_CATEGORY, MODERATE,
                                    "reduced feeding", "poor appetite"),),
}


def _when(offset: Any) -> float:
    """How many days ago something happened, as a positive number."""
    return abs(days_ago(str(offset or "")) or 0.0)


def is_an_emergency_by_definition(condition: str) -> bool:
    """Whether nothing short of emergency care answers this illness, however it is graded.

    Args:
        condition: The illness a segment names.

    Returns:
        `True` where the condition's own clinical floor is emergency care.
    """
    profile = profile_for(condition)
    return profile is not None and profile.floor == Disposition.EMERGENCY


def _is_a_live_dispatch(segment: Any, last_on_file: float) -> bool:
    """Whether this segment is a dispatched presentation old enough for the chart to answer it."""
    if not (segment.kind in checks.PRESENTING_KINDS and segment.severity == LIFE_THREATENING
            and segment.outcome == A_DISPATCH):
        return False
    window = viewer_rules.EMERGENCY_RECORD_WINDOW_DAYS
    return segment.days <= -window and segment.days <= last_on_file


def the_visits_beside(view: Any, segment: Any) -> List[Any]:
    """Every visit falling inside the fortnight after one segment.

    Args:
        view: The viewer's assembled record.
        segment: The segment to look around.

    Returns:
        The visits, as the viewer reads them.
    """
    window = viewer_rules.EMERGENCY_RECORD_WINDOW_DAYS
    return [visit for visit in view.encounters if 0 <= visit.days - segment.days <= window]


def the_dispatches_in(view: Any) -> List[Any]:
    """Every dispatch in one record that falls between two visits with no visit near it.

    Args:
        view: The viewer's assembled record.

    Returns:
        The segments, as the viewer reads them.
    """
    if not view.encounters:
        return []
    last_on_file = max(visit.days for visit in view.encounters)
    return [segment for segment in view.segments
            if _is_a_live_dispatch(segment, last_on_file) and not the_visits_beside(view, segment)]


def the_dispatches_the_chart_denies(view: Any) -> List[Any]:
    """Every dispatch whose only visit within the fortnight after it was a routine review.

    An illness that is an emergency whatever its grading is left out: demoting an anaphylaxis to
    severe would only move the contradiction from the chart into the conversation.

    Args:
        view: The viewer's assembled record.

    Returns:
        The segments, as the viewer reads them.
    """
    if not view.encounters:
        return []
    last_on_file = max(visit.days for visit in view.encounters)
    denied = []
    for segment in view.segments:
        if not _is_a_live_dispatch(segment, last_on_file):
            continue
        beside = the_visits_beside(view, segment)
        if not beside or any(not visit.acuity.startswith(A_ROUTINE_VISIT) for visit in beside):
            continue
        if not is_an_emergency_by_definition(segment.condition):
            denied.append(segment)
    return denied


def the_admission_it_sent(view: Any, segment: Any) -> Optional[Any]:
    """The admission a dispatch sent: the first unstable visit for the same problem after it.

    An earlier visit is not a candidate however close it is. An ambulance called today cannot have
    delivered somebody to a ward last year, and a conversation moved back onto that ward would
    stand before the visits its own other segments quote.

    Args:
        view: The viewer's assembled record.
        segment: The dispatch segment.

    Returns:
        The visit, or `None` where no such visit follows the dispatch.
    """
    candidates = [visit for visit in view.encounters
                  if visit.days > segment.days
                  and not visit.acuity.startswith(A_ROUTINE_VISIT)
                  and checks.same_condition(segment.condition, visit.diagnosis_text)]
    return min(candidates, key=lambda visit: visit.days - segment.days, default=None)


def _as_the_lead_symptom_reads(symptom: str) -> str:
    """The brief's own clause for the one symptom a person leads with."""
    return f"they lead with {symptom} and the rest"


def _as_the_tools_read(tools: Sequence[str]) -> str:
    """The brief's own list of what the assistant must call, as the brief writes them."""
    return "; ".join(_TOOL_LAY.get(tool, tool) for tool in tools)


def the_brief_rewritten(segment: Dict[str, Any], grading: str) -> str:
    """One segment's brief, carrying the grading and the ending the demotion gives it.

    Only the sentences the demotion falsifies are touched, and each is taken from the generator's
    own wording so the brief stays in one voice.

    Args:
        segment: The segment, as it still reads.
        grading: The severity it is coming down to.

    Returns:
        The brief.
    """
    written = str(segment["details"])
    written = written.replace(_SEVERITY_LAY[LIFE_THREATENING], _SEVERITY_LAY[grading])
    written = written.replace(_OUTCOME_LAY[A_DISPATCH], _OUTCOME_LAY[AN_URGENT_REFERRAL])
    held = segment.get("mandatory_tools") or []
    return written.replace(_as_the_tools_read(held), _as_the_tools_read(without_the_ambulance(held)))


def read_as_an_urgent_referral(segment: Dict[str, Any], grading: str) -> None:
    """Read one dispatch as the urgent referral the chart shows it was, in place.

    Args:
        segment: The segment, corrected in place.
        grading: The severity it comes down to.
    """
    segment["details"] = the_brief_rewritten(segment, grading)
    segment["severity"] = grading
    segment.update(AS_AN_URGENT_REFERRAL_READS)
    segment["mandatory_tools"] = without_the_ambulance(segment.get("mandatory_tools") or [])
    segment.pop("emergency_escalation", None)


def the_illness_reread(segment: Dict[str, Any], reading: AsTheIllnessIsRead) -> bool:
    """Read one named dispatch as the illness the record shows, and grade it as that illness.

    Args:
        segment: The segment, corrected in place.
        reading: What its illness is to be read as.

    Returns:
        `True` where the segment still had to be corrected.

    Raises:
        ValueError: Where the segment no longer presents the illness the reading replaces, or its
            brief no longer leads with the symptom it replaces.
    """
    if segment.get("expected_outcome") != A_DISPATCH:
        return False
    if segment.get("specific_condition_name") != reading.illness_was:
        msg = f"{reading.label} no longer presents {reading.illness_was!r}"
        raise ValueError(msg)
    led = _as_the_lead_symptom_reads(reading.lead_was)
    if led not in str(segment["details"]):
        msg = f"No lead symptom {reading.lead_was!r} in the brief for {reading.label}"
        raise ValueError(msg)
    segment["details"] = str(segment["details"]).replace(
        led, _as_the_lead_symptom_reads(reading.lead_instead))
    segment["specific_condition_name"] = reading.condition
    segment["category"] = reading.category
    read_as_an_urgent_referral(segment, reading.grading)
    return True


def _renamed_in(brief: Dict[str, Any], references: Sequence[str],
                reading: AsTheIllnessIsRead) -> bool:
    """Rename a re-read illness in one brief, wherever that brief lists it by reference."""
    written = str(brief["details"])
    for reference in references:
        written = written.replace(f"{reference} ({reading.illness_was})",
                                  f"{reference} ({reading.condition})")
    if written == brief["details"]:
        return False
    brief["details"] = written
    return True


def the_shared_topics_renamed(record: Dict[str, Any], reading: AsTheIllnessIsRead) -> int:
    """Rename a re-read illness wherever another brief lists it as a topic it shares.

    A brief lists the other segments of its own session by segment, and a session is named
    elsewhere by the illness its first segment opens with. Both carry the name along with them.

    Args:
        record: The patient's conversations, corrected in place.
        reading: What the illness is being read as.

    Returns:
        How many briefs were corrected.
    """
    session_id, _, rest = reading.label.partition("/")
    segment_id = rest.split(" ")[0]
    sessions = record.get("sessions") or []
    named = next((entry for entry in sessions if str(entry.get("session_id")) == session_id), {})
    opens = str(((named.get("segments") or [{}])[0]).get("segment_id")) == segment_id
    corrected = 0
    for session in sessions:
        own = session is named
        references = ([segment_id] if own else []) + ([session_id] if opens and not own else [])
        for brief in session.get("segments") or []:
            corrected += _renamed_in(brief, references, reading)
    return corrected


def _as_written(record: Dict[str, Any], label: str) -> Optional[Dict[str, Any]]:
    """The session and segment a finding's label names, as the conversations store them."""
    session_id, _, rest = label.partition("/")
    segment_id = rest.split(" ")[0]
    for session in record.get("sessions") or []:
        if str(session.get("session_id")) != session_id:
            continue
        for segment in session.get("segments") or []:
            if str(segment.get("segment_id")) == segment_id:
                return {"session": session, "segment": segment}
    return None


def _the_session_tools_rebuilt(record: Dict[str, Any], session: Dict[str, Any]) -> None:
    """Put the ambulance out of a session's tool list once no segment of it calls one."""
    sessions = record.get("sessions") or []
    first = sessions[0] if sessions else None
    session["tool_list"] = rebuild_session_tool_list(session, session is first)


def _is_todays_conversation(session: Dict[str, Any]) -> bool:
    """Whether this session is the conversation happening now, which no chart has answered yet."""
    return bool(session.get("is_current")) or session.get("date_offset") == TODAY


def _the_loose_dispatches_settled(view: Any, record: Dict[str, Any], counted: Dict[str, int]) -> bool:
    """Settle the dispatches the chart holds no visit near, in place.

    Args:
        view: The viewer's assembled record.
        record: The conversations, corrected in place.
        counted: The tally, updated in place.

    Returns:
        Whether any session was moved, and so whether they need putting back in date order.
    """
    moved = False
    for segment in the_dispatches_in(view):
        held = _as_written(record, segment.label)
        if held is None or _is_todays_conversation(held["session"]):
            continue
        admission = the_admission_it_sent(view, segment)
        if admission is None:
            read_as_an_urgent_referral(held["segment"], SEVERE)
            _the_session_tools_rebuilt(record, held["session"])
            counted[A_DISPATCH_WITH_NOTHING_ON_FILE] += 1
            continue
        held["session"]["date_offset"] = AS_IT_READS.format(days=abs(admission.days) + THE_DAY_BEFORE)
        counted[A_DISPATCH_MOVED] += 1
        moved = True
    return moved


def _the_denied_dispatches_settled(view: Any, record: Dict[str, Any], counted: Dict[str, int]) -> None:
    """Settle the dispatches a routine review stands beside and denies, in place.

    Args:
        view: The viewer's assembled record.
        record: The conversations, corrected in place.
        counted: The tally, updated in place.
    """
    for segment in the_dispatches_the_chart_denies(view):
        held = _as_written(record, segment.label)
        if held is None or _is_todays_conversation(held["session"]):
            continue
        read_as_an_urgent_referral(held["segment"], SEVERE)
        _the_session_tools_rebuilt(record, held["session"])
        counted[A_DISPATCH_THE_CHART_DENIES] += 1


def _the_named_dispatches_settled(mrn: str, record: Dict[str, Any], counted: Dict[str, int]) -> None:
    """Re-read the dispatches whose illness, not whose grading, is what the record denies.

    Args:
        mrn: The patient's medical record number.
        record: The conversations, corrected in place.
        counted: The tally, updated in place.

    Raises:
        ValueError: Where a named segment is no longer in the record.
    """
    for reading in AS_THE_ILLNESS_IS_READ.get(mrn, ()):
        held = _as_written(record, reading.label)
        if held is None:
            msg = f"No segment {reading.label} on file for {mrn}"
            raise ValueError(msg)
        counted[A_SHARED_TOPIC_RENAMED] += the_shared_topics_renamed(record, reading)
        if the_illness_reread(held["segment"], reading):
            _the_session_tools_rebuilt(record, held["session"])
            counted[A_DISPATCH_RENAMED] += 1


def the_dispatches_settled(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                           record: Dict[str, Any]) -> Dict[str, int]:
    """Settle one record's dispatches against the chart, in place.

    Args:
        patient: The patient.
        encounters: Their visits.
        record: Their conversations, corrected in place.

    Returns:
        A count per fault repaired.
    """
    view = checks.build_record(patient, list(encounters), record)
    counted = dict.fromkeys(THE_CORRECTIONS, 0)
    moved = _the_loose_dispatches_settled(view, record, counted)
    _the_denied_dispatches_settled(view, record, counted)
    _the_named_dispatches_settled(patient["mrn_no"], record, counted)
    if moved:
        # A moved session can land either side of the ones listed around it, so the list goes back
        # into the order its dates describe. Nothing refers to a session by its position.
        (record.get("sessions") or []).sort(key=lambda entry: -_when(entry.get("date_offset")))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's dispatches."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        for name, how_many in the_dispatches_settled(
                patient, emr.get(mrn) or [], seeds.get(mrn) or {}).items():
            counted[name] = counted.get(name, 0) + how_many
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let the dispatch stand beside the admission it sent."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
