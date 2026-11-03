"""
Grounds the fifty-eight conversations whose cited visit is about a different illness.

A conversation that walks through a past visit, retrieves a detail from one, presents an illness
already on file or builds a care plan on one is reading that visit while it answers. Fifty-eight of
them cite a visit that has nothing to do with the topic they name: a dyslipidaemia care plan handed
the diabetes review, a hepatitis B walkthrough handed a ketoacidosis, a typhoid fever handed a
severe dengue, a severe burn handed a hypoglycaemic coma. The assistant is asked about one illness
and given the record of another.

Within the metabolic cluster this is often how care actually runs -- a lipid conversation grounded
on the diabetes review is the same consultation -- which is why it is repaired rather than deleted,
and repaired two ways depending on what the record holds.

Thirty-six of them have a visit for their own topic that they could have read, and are repointed to
the most recent one. A dyslipidaemia conversation with three lipid visits behind it cites the last
of them instead of the diabetes visit beside it, which is both the fault closed and the better
citation.

Twenty-two named a topic the chart had never recorded at all, and were given the name of the visit
they read: a care plan built on a pyelonephritis admission is a care plan for the pyelonephritis,
whatever it was labelled. That repair is not applied any more. Eight conversations match it today
and renaming them fails checks this corpus has grown since: a urinary infection renamed after the
kidney stones it reads becomes a stone in a patient too young for one, a medication side-effect
report renamed a polypharmacy review asks for drugs the patient does not take, and the renamed
topic has to follow into every sibling brief that lists it. Four of the eight are a chronic
non-healing wound reading its own chronic leg ulcer, which is the same thing under two names. They
are reported and left.

Nine others are not nameless either: the topic is one the patient's own background lists, and the
conversation is a care plan. A chronic kidney disease the record carries and never reviewed, a
cirrhosis, an epilepsy, an asthma. Renaming those would make a lifestyle programme out of the
visit beside them -- a choking, a drowning, a near-drowning, a cholera shock -- which is the fault
`let_the_plan_follow_the_emergency_it_cites` exists to take out. A care plan needs no visit, and a
thousand and seventy-nine of this corpus's cite none, so these keep their subject and lose the
citation: the opening sentence goes back from "working out together how to manage X now that the
last emergency visit is behind them" to the plain form the unlinked plans use, and the tools for
pulling up a visit come off what the conversation must call.

Each repair is decided against a freshly read record, because two conversations in one record can
otherwise both be sent to the visit that was one short of being its topic.

What is left alone: a segment that cites its own topic's visit and a comorbidity visit beside it.
Two visits are what a multimorbid consultation reads, and the second is context rather than error.

Usage:
    python src/sampling/let_the_segment_cite_a_visit_about_its_own_topic.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.corpus_files import write
from sampling.add_segment_details import as_the_tools_read
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
import clinical_rules as viewer_rules
import semantic_checks as checks

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# A visit this many conversations already read is the record's topic, so no more are sent to it.
IT_IS_ALREADY_THE_TOPIC_AT = viewer_rules.ENCOUNTER_OVERLINK_SEGMENTS - 1
# The kinds of conversation that read a visit while they answer, and so have to cite one about
# what they are discussing. A question or an administrative segment reads nothing.
IT_READS_A_VISIT = checks.LOOKBACK_KINDS | {checks.SegmentKind.CARE_PLAN}
# How a care plan opens when it is the convalescence from a visit, and when it is not. A thousand
# and seventy-nine of this corpus's care plans cite no visit and open the second way.
A_CONVALESCENT_OPENING = re.compile(r"and the AI are working out together how to manage"
                                    r" (?P<topic>.+?) now that the last [^.]{0,40}? is behind them")
AS_A_PLAIN_CARE_PLAN_OPENS = (r"and the AI are collaboratively building an ongoing care/lifestyle"
                              r" plan for \g<topic>")
# What a conversation reading no visit does not have to call.
THE_VISIT_TOOLS = ("fetch_emr_visit", "list_patient_visits", "fetch_encounter_records")

A_CONVERSATION_REPOINTED = "a conversation repointed to a visit about its own topic"
A_PLAN_GIVEN_BACK_ITS_LACK_OF_A_VISIT = ("a care plan for a background condition given back its"
                                         " lack of a visit")
A_CONVERSATION_LEFT_FOR_JUDGMENT = "a conversation left for judgment, reading a visit of its own"
A_CONVERSATION_NOT_SEEN_BEFORE = "a conversation reading the wrong visit that this pass has not seen"

# The seven renaming cannot settle, pinned so that an eighth is reported rather than left quietly.
# Four are a chronic non-healing wound reading its own chronic leg ulcer, two a medication
# side-effect report reading its own polypharmacy review, and one reads a visit for something else
# that the patient has no visit of their own for. PT001205's diabetes walkthrough was the eighth
# and came off when `let_a_walkthrough_have_the_visit_it_walks_through` wrote down the diabetes
# review her admission's own discharge plan already prescribed a regimen at.
WHAT_IS_LEFT_FOR_JUDGMENT = frozenset({
    ("PT000741", "S-001/SEG-02"), ("PT000750", "S-001/SEG-01"), ("PT000756", "S-001/SEG-01"),
    ("PT000776", "S-001/SEG-01"), ("PT000824", "S-001/SEG-01"), ("PT000824", "S-001/SEG-02"),
    ("PT001000", "S-001/SEG-01"),
})


def the_patient_carries(patient: Dict[str, Any], topic: str) -> bool:
    """Whether a conversation's topic is one the patient's own background already lists.

    Args:
        patient: The patient.
        topic: The conversation's topic.

    Returns:
        `True` where the background holds it.
    """
    return any(checks.same_condition(topic, held)
               for held in patient.get("medical_conditions") or [])


def the_citation_dropped(written: Dict[str, Any], session: Dict[str, Any],
                         sessions: Sequence[Dict[str, Any]]) -> None:
    """Take the visit out of a care plan that reads one about something else, in place.

    The plan keeps its subject, which the patient carries, and stops being written as the
    convalescence from a visit it has nothing to do with.

    Args:
        written: The segment, corrected in place.
        session: The session it belongs to, whose tool list follows what its segments need.
        sessions: The record's sessions, to tell whether this is the patient's first.
    """
    written["linked_emr_event_indices"] = []
    held = list(written.get("mandatory_tools") or [])
    kept = [tool for tool in held if tool not in THE_VISIT_TOOLS]
    brief = A_CONVALESCENT_OPENING.sub(AS_A_PLAIN_CARE_PLAN_OPENS,
                                       str(written.get("details") or ""))
    written["details"] = brief.replace(as_the_tools_read(held), as_the_tools_read(kept))
    written["mandatory_tools"] = kept
    first = sessions[0] if sessions else None
    session["tool_list"] = rebuild_session_tool_list(session, session is first)


def _the_session_of(record: Dict[str, Any], label: str) -> Optional[Dict[str, Any]]:
    """The session a finding's label names."""
    session_id = label.partition("/")[0]
    for session in record.get("sessions") or []:
        if str(session.get("session_id")) == session_id:
            return session
    return None


def _as_written(record: Dict[str, Any], label: str) -> Optional[Dict[str, Any]]:
    """The segment a viewer label names, in the conversations as they are stored."""
    session_id, _, rest = label.partition("/")
    segment_id = rest.split(" ")[0]
    for session in record.get("sessions") or []:
        if str(session.get("session_id")) != session_id:
            continue
        for segment in session.get("segments") or []:
            if str(segment.get("segment_id")) == segment_id:
                return segment
    return None


def the_segments_reading_the_wrong_visit(view: Any) -> List[Any]:
    """Every conversation in one record whose citations are all about other illnesses.

    Args:
        view: The viewer's assembled record.

    Returns:
        The segments, as the viewer reads them.
    """
    loose = []
    for segment in view.segments:
        if segment.kind not in IT_READS_A_VISIT or not segment.linked or not segment.condition:
            continue
        cited = [entry for entry in map(view.encounter, segment.linked) if entry]
        if any(checks.same_condition(segment.condition, entry.diagnosis_text)
               for entry in cited):
            continue
        loose.append(segment)
    return loose


def how_many_cite(view: Any, index: int) -> int:
    """How many of a record's conversations already read one visit.

    Args:
        view: The viewer's assembled record.
        index: The visit's event index.

    Returns:
        The number of segments citing it.
    """
    return sum(1 for one in view.segments if index in set(one.linked))


def the_visit_about_its_topic(view: Any, segment: Any) -> Optional[Any]:
    """The most recent visit a conversation could have read about its own topic.

    A visit the record already revolves around is not offered. Handing it one more conversation
    trades a mislinked citation for a topic fixation, and the pass that spreads fixations takes it
    straight back off again.

    Args:
        view: The viewer's assembled record.
        segment: The conversation.

    Returns:
        The visit, or `None` where the record holds none for that topic.
    """
    candidates = [visit for visit in view.encounters
                  if visit.days <= segment.days
                  and checks.same_condition(segment.condition, visit.diagnosis_text)
                  and how_many_cite(view, visit.index) < IT_IS_ALREADY_THE_TOPIC_AT]
    return max(candidates, key=lambda visit: visit.days, default=None)


def what_the_cited_visit_is_about(view: Any, segment: Any) -> str:
    """What the visit a conversation actually cites is for, as the record names it.

    Args:
        view: The viewer's assembled record.
        segment: The conversation.

    Returns:
        The visit's own problem, or its first diagnosis where it is headed with nothing.
    """
    for index in segment.linked:
        cited = view.encounter(index)
        if cited is None:
            continue
        if cited.condition:
            return cited.condition
        if cited.diagnoses:
            return str(cited.diagnoses[0])
    return ""


def the_grounding_settled(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                          record: Dict[str, Any]) -> Dict[str, int]:
    """Ground one record's conversations in visits about what they discuss, in place.

    Each conversation is decided against a record read as it now stands, so that two of them are
    not both sent to the visit that was one citation short of being the record's topic.

    Args:
        patient: The patient.
        encounters: Their visits.
        record: Their conversations, corrected in place.

    Returns:
        A count per repair, and a count of what was left for judgment.
    """
    counted = {A_CONVERSATION_REPOINTED: 0, A_PLAN_GIVEN_BACK_ITS_LACK_OF_A_VISIT: 0,
               A_CONVERSATION_LEFT_FOR_JUDGMENT: 0, A_CONVERSATION_NOT_SEEN_BEFORE: 0}
    decided: set = set()
    while True:
        view = checks.build_record(patient, list(encounters), record)
        loose = [segment for segment in the_segments_reading_the_wrong_visit(view)
                 if segment.label not in decided]
        if not loose:
            return counted
        segment = loose[0]
        decided.add(segment.label)
        written = _as_written(record, segment.label)
        if written is None:
            continue
        counted[_the_grounding_of(segment, written, (patient, view, record))] += 1


def _the_grounding_of(segment: Any, written: Dict[str, Any],
                      among: Any) -> str:
    """Ground one conversation, and say which repair it took.

    Args:
        segment: The conversation, as the viewer reads it.
        written: The segment, corrected in place.
        among: The patient, the viewer's record and the conversations it belongs to.

    Returns:
        The repair's name.
    """
    patient, view, record = among
    about = the_visit_about_its_topic(view, segment)
    if about is not None:
        written["linked_emr_event_indices"] = sorted(
            set(written.get("linked_emr_event_indices") or []) | {about.index})
        return A_CONVERSATION_REPOINTED
    session = _the_session_of(record, segment.label)
    if segment.kind == checks.SegmentKind.CARE_PLAN and session is not None \
            and the_patient_carries(patient, segment.condition):
        the_citation_dropped(written, session, record.get("sessions") or [])
        return A_PLAN_GIVEN_BACK_ITS_LACK_OF_A_VISIT
    named = (patient["mrn_no"], segment.label.partition(" ")[0])
    if named in WHAT_IS_LEFT_FOR_JUDGMENT:
        return A_CONVERSATION_LEFT_FOR_JUDGMENT
    return A_CONVERSATION_NOT_SEEN_BEFORE


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Ground one cohort's conversations."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        for name, how_many in the_grounding_settled(
                patient, emr.get(mrn) or [], seeds.get(mrn) or {}).items():
            counted[name] = counted.get(name, 0) + how_many
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    changed = sum(how_many for name, how_many in counted.items()
                  if name not in (A_CONVERSATION_LEFT_FOR_JUDGMENT,
                                  A_CONVERSATION_NOT_SEEN_BEFORE))
    if changed and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let the segment cite a visit about its own topic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
