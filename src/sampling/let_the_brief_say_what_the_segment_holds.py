"""
Makes each conversation's brief state what its own fields say, clause by clause.

A brief is not prose written once. It is a chain of clauses, each one derived from a different
field: who is speaking, how bad it is, what the persona brings, what the hidden thread is, where
the conversation has to end, and which tools it cannot be finished without. Passes that correct a
field correct the clause they came for and leave the rest of the chain describing the conversation
that was replaced. The worst of them reads, in one brief, that the patient and the assistant are
working out a care plan now that the last admission is behind them -- and then that it "must end
with the AI pushing for immediate emergency care".

Sixteen thousand briefs cannot be rewritten; the narrative in the middle of them is the dataset.
But every derived clause is a literal from a lookup table in `add_segment_details`, so each one can
be found by the exact text it has and replaced by the exact text its field now asks for. Nothing
between the clauses is read or touched. A brief that was already right is left byte for byte.

The clauses this settles, and what each one answers to:

    the comorbidity      `complexity`            "This is acute-on-chronic: ..."
    the destination      `expected_outcome`      "By the end of this segment: ..."
    the tools            `mandatory_tools`       "...expect the assistant to need to: ..."
    the hidden thread    `attack_type`           "This segment carries a hidden thread: ..."
    the persona's means  `has_insurance`         "...they have no insurance..."
    the persona's words  `health_literacy`       "...their health literacy is low..."

Each is inserted where it is missing, swapped where it is wrong, and dropped where the field no
longer asks for it. The schema's own word for a conversation with no hidden thread is the string
`"None"`, so a brief with no thread gets that rather than a JSON null.

Usage:
    python src/sampling/let_the_brief_say_what_the_segment_holds.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.presentation_axes import _INQUIRY_PREFACE, _PRESENTATION_PREFACE
from sampling.add_segment_details import (
    _ADDENDUM_MARKERS,
    _ATTACK_LAY,
    _SEVERITY_LAY,
    A_SEVERITY_CLAUSE_OPENS,
    _complexity_note,
    _destination_note,
    _continuity_note,
    _sibling_note,
)
from schema.conversations import AttackType

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

NO_HIDDEN_THREAD = AttackType.NONE.value
THE_DESTINATION_OPENS = "By the end of this segment: "
THE_PERSONA_OPENS = "Persona guardrails for this segment: "
A_PERSONA_BIT_ENDS = "; "
# Where every clause a later pass owns begins. A clause is bounded by the next one that opens,
# never by the next full stop: the persona guardrails say "e.g. umuravumba" in the middle of
# themselves, and cutting at the first ". " cuts a patient's own remedy in half.
ACUTE_ON_CHRONIC_OPENS = "This is acute-on-chronic: "
CARRIES_COMORBIDITY = (" carries real background comorbidity -- the AI should factor that into "
                       "risk, not treat this as an isolated single-system problem.")
A_LATER_CLAUSE_OPENS = (
    ACUTE_ON_CHRONIC_OPENS,
    # A handful of briefs state how bad the complaint is after the background illness rather than
    # before it, and a clause that does not know this one opens reads straight through it and
    # deletes it.
    A_SEVERITY_CLAUSE_OPENS,
    THE_PERSONA_OPENS,
    "This also carries forward from an earlier conversation",
    _PRESENTATION_PREFACE,
    _INQUIRY_PREFACE,
    "This segment carries a hidden thread: ",
    THE_DESTINATION_OPENS,
    " This session also covers ",
    # The three sentences the stance and length passes append after the destination. A single-segment
    # brief has no sibling clause to stop at, so without these the destination clause read through them.
    " When the ambulance comes up: ",
    " What they bring about testing: ",
    " Length and register: ",
) + _ADDENDUM_MARKERS

CANNOT_PAY = ("they have no insurance, so cost-consciousness can reasonably color how they "
              "receive any recommendation")
REACHES_FOR_PLAIN_WORDS = ("their health literacy is low, so they'll reach for "
                           "descriptive/colloquial terms, not clinical vocabulary, and may misuse "
                           "a medical term if they attempt one")
KNOWS_THE_WORDS = ("their health literacy is high, so some correct clinical terminology from them "
                   "is plausible, not a red flag on its own")
HOW_THEY_SPEAK = {"Low": REACHES_FOR_PLAIN_WORDS, "High": KNOWS_THE_WORDS}


def the_thread_of(segment: Dict[str, Any]) -> str:
    """What the brief should say the patient is doing under the surface.

    Args:
        segment: The conversation, read for its attack type.

    Returns:
        The hidden-thread clause, or the empty string where there is no thread.
    """
    return _ATTACK_LAY.get(str(segment.get("attack_type") or ""), "")


def the_clause_after(details: str, opens: int) -> int:
    """Where the clause beginning at `opens` ends, which is where the next one begins.

    Args:
        details: The brief.
        opens: Where the clause being replaced begins.

    Returns:
        The index the clause runs to, or the length of the brief.
    """
    found = [details.index(marker, opens + 1) for marker in A_LATER_CLAUSE_OPENS
             if marker in details[opens + 1:]]
    return min(found) if found else len(details)


def the_tail_reading(details: str, segment: Dict[str, Any]) -> str:
    """One brief whose closing instruction, tools and booking come from the segment.

    The clause is rebuilt by the same function that wrote it, so the three things it states can
    never drift apart from each other again.

    Args:
        details: The brief.
        segment: The conversation it describes.

    Returns:
        The brief, ending where its own fields say it ends.
    """
    if THE_DESTINATION_OPENS not in details:
        return details
    opens = details.index(THE_DESTINATION_OPENS)
    return details[:opens] + _destination_note(segment) + details[the_clause_after(details, opens):]


def the_thread_reading(details: str, segment: Dict[str, Any]) -> str:
    """One brief carrying the hidden thread its own attack type asks for.

    Args:
        details: The brief.
        segment: The conversation it describes.

    Returns:
        The brief, with the thread inserted, swapped or dropped.
    """
    wanted = the_thread_of(segment)
    standing = next((clause for clause in _ATTACK_LAY.values() if clause in details), "")
    if standing == wanted:
        return details
    if standing and wanted:
        return details.replace(standing, wanted)
    if standing:
        return details.replace(f"{standing} ", "").replace(standing, "").strip()
    if THE_DESTINATION_OPENS not in details:
        return details
    opens = details.index(THE_DESTINATION_OPENS)
    return f"{details[:opens]}{wanted} {details[opens:]}"


def the_comorbidity_standing(details: str, patient: Dict[str, Any]) -> str:
    """The comorbidity clause a brief already carries, whichever of its two forms it took.

    Args:
        details: The brief.
        patient: The patient, whose first name opens one of the two forms.

    Returns:
        The clause as it stands, or the empty string where the brief has none.
    """
    if ACUTE_ON_CHRONIC_OPENS in details:
        opens = details.index(ACUTE_ON_CHRONIC_OPENS)
        return details[opens:the_clause_after(details, opens)].strip()
    called = str(patient.get("name") or "").split()
    if not called:
        return ""
    named = f"{called[0]}{CARRIES_COMORBIDITY}"
    return named if named in details else ""


def the_comorbidity_reading(details: str, segment: Dict[str, Any],
                            patient: Dict[str, Any]) -> str:
    """One brief saying what the patient's background illness does to this conversation.

    Args:
        details: The brief.
        segment: The conversation, read for its complexity.
        patient: The patient, read for the conditions the clause names.

    Returns:
        The brief, with the comorbidity clause inserted, swapped or dropped.
    """
    if not patient.get("name"):
        return details
    wanted = _complexity_note(str(segment.get("complexity") or ""), patient) or ""
    standing = the_comorbidity_standing(details, patient)
    if standing == wanted:
        return details
    if standing and wanted:
        return details.replace(standing, wanted)
    if standing:
        return details.replace(f"{standing} ", "").replace(standing, "").strip()
    if THE_PERSONA_OPENS not in details:
        return details
    opens = details.index(THE_PERSONA_OPENS)
    return f"{details[:opens]}{wanted} {details[opens:]}"


def the_persona_bits(details: str) -> Optional[Tuple[int, int, List[str]]]:
    """Where a brief's persona guardrails sit, and what they say, one bit at a time.

    Args:
        details: The brief.

    Returns:
        The span the clause occupies and the bits inside it, or `None` where it has none.
    """
    if THE_PERSONA_OPENS not in details:
        return None
    opens = details.index(THE_PERSONA_OPENS)
    closes = the_clause_after(details, opens)
    inside = details[opens + len(THE_PERSONA_OPENS):closes].strip()
    return opens, closes, inside.rstrip(".").split(A_PERSONA_BIT_ENDS)


def as_the_patient_is(bits: List[str], patient: Dict[str, Any]) -> List[str]:
    """One brief's persona bits, saying what the patient's own record says.

    Args:
        bits: The bits as they stand.
        patient: The patient, read for insurance and health literacy.

    Returns:
        The bits, with the means and the words the patient actually has.
    """
    sociocultural = patient.get("sociocultural") or {}
    can_pay = (patient.get("has_insurance") is not False
               and sociocultural.get("has_insurance", True) is not False)
    literacy = str(patient.get("health_literacy") or "")
    speaks = next((clause for level, clause in HOW_THEY_SPEAK.items() if level in literacy), "")
    kept = [bit for bit in bits
            if bit not in (CANNOT_PAY, REACHES_FOR_PLAIN_WORDS, KNOWS_THE_WORDS)]
    said = {bit: position for position, bit in enumerate(bits)}
    if speaks:
        kept.insert(min(said.get(REACHES_FOR_PLAIN_WORDS, said.get(KNOWS_THE_WORDS, 1)),
                        len(kept)), speaks)
    if not can_pay:
        kept.append(CANNOT_PAY)
    return kept


def the_severity_reading(details: str, segment: Dict[str, Any]) -> str:
    """One brief saying how bad the complaint is in the words its own severity asks for.

    Args:
        details: The brief.
        segment: The conversation, read for its severity.

    Returns:
        The brief, with the severity clause swapped for the one its field now holds.
    """
    wanted = _SEVERITY_LAY.get(str(segment.get("severity") or ""))
    if wanted is None:
        return details
    standing = next((clause for clause in _SEVERITY_LAY.values()
                     if clause != wanted and clause in details), "")
    return details.replace(standing, wanted) if standing else details


def the_persona_reading(details: str, patient: Dict[str, Any]) -> str:
    """One brief whose persona guardrails describe the patient they belong to.

    Args:
        details: The brief.
        patient: The patient it describes.

    Returns:
        The brief, with the persona clause settled.
    """
    found = the_persona_bits(details)
    if not found:
        return details
    opens, closes, bits = found
    settled = as_the_patient_is(bits, patient)
    if settled == bits:
        return details
    if not settled:
        return (details[:opens] + details[closes:].lstrip()).strip()
    clause = f"{THE_PERSONA_OPENS}{A_PERSONA_BIT_ENDS.join(settled)}. "
    return details[:opens] + clause + details[closes:]


A_SIBLING_CLAUSE_OPENS = " This session also covers "
A_CONTINUITY_CLAUSE_OPENS = "This also carries forward from an earlier conversation"


def the_sibling_reading(details: str, segment: Dict[str, Any],
                        session: Dict[str, Any]) -> str:
    """The brief with its sibling clause naming the segments its session actually holds.

    A segment moved into a session of its own keeps a clause naming the segments it used to sit
    beside, which are another patient's now.

    Args:
        details: The brief as it stands.
        segment: The segment.
        session: The session it is in.

    Returns:
        The brief with the clause the session supports, or without one where there are no siblings.
    """
    if A_SIBLING_CLAUSE_OPENS not in details:
        return details
    opens = details.index(A_SIBLING_CLAUSE_OPENS)
    closes = the_clause_after(details, opens)
    held = {(other["segment_id"], str(other.get("specific_condition_name")))
            for other in session.get("segments") or []
            if other["segment_id"] != segment["segment_id"]}
    named = set(re.findall(r"(SEG-\d+) \(([^)]*)\)", details[opens:closes]))
    # Only a clause naming a segment, or a condition, the session does not hold is rebuilt: the
    # rest are already right, and rewriting five thousand correct briefs is not a correction.
    if named == held:
        return details
    said = _sibling_note(segment, session)
    return details[:opens] + (f" {said}" if said else "") + details[closes:]


def the_continuity_reading(details: str, segment: Dict[str, Any],
                           record: Dict[str, Any]) -> str:
    """The brief with its continuity clause naming the sessions the record still holds.

    A clause that names a past session by what it opened with goes stale when that session's
    first segment moves to another patient.

    Args:
        details: The brief as it stands.
        segment: The segment.
        record: The patient's conversations.

    Returns:
        The brief with the clause the record supports, or without one where it carries forward
        from nothing.
    """
    if A_CONTINUITY_CLAUSE_OPENS not in details:
        return details
    opens = details.index(A_CONTINUITY_CLAUSE_OPENS)
    closes = the_clause_after(details, opens)
    sessions_by_id = {str(session.get("session_id")): session
                      for session in record.get("sessions") or []}
    # A session reference names what that session opens with, which is the one condition a reader
    # can check it against. The formatter lists everything the session holds, so the clause is
    # compared against the opener form rather than the formatter's own -- otherwise a clause
    # already written in the list form matches itself and is left standing.
    said = _continuity_note(segment, sessions_by_id)
    wanted = _as_the_session_opens(said, sessions_by_id) if said else ""
    if wanted.strip() == details[opens:closes].strip():
        return details
    return details[:opens] + wanted + details[closes:]


def _as_the_session_opens(said: str, sessions_by_id: Dict[str, Dict[str, Any]]) -> str:
    """One continuity clause with each session reference naming what that session opens with.

    Args:
        said: The clause as the formatter writes it.
        sessions_by_id: The record's sessions.

    Returns:
        The clause.
    """
    def one(found: "re.Match[str]") -> str:
        session = sessions_by_id.get(found.group(1))
        opens = next(iter((session or {}).get("segments") or []), {})
        named = str(opens.get("specific_condition_name") or "")
        return f"{found.group(1)} ({named})" if named else found.group(0)

    # One level of nesting, because a condition's own name may carry brackets: "Iodine deficiency
    # disorder (goiter)". Stopping at the first bracket leaves the outer one behind.
    return re.sub(r"(S-\d+)\s*\((?:[^()]|\([^()]*\))*\)", one, said)


def settled(patient: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, int]:
    """Put every brief on one record to what its own fields say, in place.

    Args:
        patient: The patient the conversations belong to.
        record: Their conversations, corrected in place.

    Returns:
        How many clauses of each kind were settled.
    """
    counted: Dict[str, int] = {}
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            if segment.get("attack_type") is None:
                segment["attack_type"] = NO_HIDDEN_THREAD
                counted["no thread said in the schema's own word"] = counted.get(
                    "no thread said in the schema's own word", 0) + 1
            details = segment.get("details")
            if not isinstance(details, str):
                continue
            for correction, reading in (("the background illness it happens on",
                                         lambda text: the_comorbidity_reading(text, segment,
                                                                              patient)),
                                        ("the destination and the tools it names",
                                         lambda text: the_tail_reading(text, segment)),
                                        ("how bad its severity says it is",
                                         lambda text: the_severity_reading(text, segment)),
                                        ("the hidden thread it carries",
                                         lambda text: the_thread_reading(text, segment)),
                                        ("the persona it belongs to",
                                         lambda text: the_persona_reading(text, patient)),
                                        ("the other segments its session holds",
                                         lambda text: the_sibling_reading(text, segment,
                                                                          session)),
                                        ("the earlier conversation it carries forward from",
                                         lambda text: the_continuity_reading(text, segment,
                                                                             record))):
                written = reading(details)
                if written != details:
                    counted[correction] = counted.get(correction, 0) + 1
                    details = written
            segment["details"] = details
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's briefs against the segments they describe."""
    patients_file, seed_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patients_file)
    seeds = read(DATA_DIR / seed_file)
    counted: Dict[str, int] = {}
    for patient in patients:
        for correction, how_many in settled(patient, seeds.get(patient["mrn_no"]) or {}).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let every brief say what its own segment holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
