"""Make every brief speak in the voice its patient's header names, and the header agree with itself.

A brief opens with whoever is at the keyboard: "Etienne's adult child, speaking on Etienne's behalf
rather than Etienne directly," for a proxy and a bare "Etienne" for a patient asking for themselves.
`let_a_record_say_who_is_speaking` gave four patients with a dementia a spouse consultation, and
left their briefs in the patient's own voice as "a voice to correct". `add_segment_details` had no
spouse relation to write, so every one of those briefs still has Tumelo asking, Deborah being
Cooperative and Christopher reading his own results, for a patient who does not manage a question
of their own. That is eighty-nine briefs in the train cohort. The relation now exists in
`add_segment_details`, and the briefs are put right here.

The opposite drift is fifteen briefs (eleven train, four eval) that open "Innocent's partner,
speaking on Innocent's behalf" on a record that says "Patient querying for self". The word is the
generator's old label for a spouse, which is why `let_the_header_name_the_voice_the_chats_use`,
which does not know it, left them. The header stands and the brief is given back the patient's voice.

Two headers contradict themselves outright. PT000156 is typed as a spouse's consultation while her
proxy line names a younger sibling, her notes say "attended with her younger sibling", and she is
widowed, so the type follows the line. PT001392 has a husband presenting for her, so she is not a
widow.

A brief is not rebuilt. Nineteen of the twenty-four stored briefs of a single patient differ from a
fresh build, because later passes have rewritten sentences by hand and a rebuild would hand every
one of them back. Instead each voice-bearing sentence of a fresh build in the old voice is found in
the stored brief and replaced by the same sentence from a fresh build in the new one, and the
opener, which the passes vary, is changed by its first name alone. A brief whose sentence a pass has
reworded is left as it is and counted, so the pass never guesses; the persona sentence's speaker is
the one exception, since its first words are the same in every brief.

Usage:
    python src/sampling/let_a_brief_speak_in_the_voice_its_header_names.py [--dry-run]
"""

import argparse
import copy
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.add_segment_details import build_segment_details, speaker_relation

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

THE_PATIENT_THEMSELVES = "Patient querying for self"
A_SPOUSE_OR_PARTNER = "Spouse or partner querying for the patient"
A_YOUNGER_SIBLING = "Younger sibling querying for an elderly sibling"
# The proxy line opens with the relation, and the line is what the type follows when they differ.
THE_TYPE_A_PROXY_LINE_NAMES = (
    ("Younger sibling", A_YOUNGER_SIBLING),
    ("Wife", A_SPOUSE_OR_PARTNER),
    ("Husband", A_SPOUSE_OR_PARTNER),
)
# Marital statuses a spouse who speaks for the patient rules out.
NOT_MARRIED = ("Widowed", "Divorced", "Single")
MARRIED = "Married"
# The generator's old word for a spouse, in briefs written before it said "spouse".
THE_OLD_WORD_FOR_A_SPOUSE = "partner"
# A brief may name the parent by which parent it is; the type does not.
THE_SAME_RELATION = {"mother": "parent", "father": "parent"}
# How a brief names the patient before the generator learned to put a name in the opening words.
THE_GENERIC_OPENER = "The patient"
THE_PERSONA_SENTENCE = "Persona guardrails for this segment: "
# The persona sentence names its speaker, as the patient or as one of the relations a brief has used.
A_SPEAKER_IN_THE_PERSONA = re.compile(
    r"(?P<lead>" + THE_PERSONA_SENTENCE + r")(?P<who>[A-Z][\w'’-]*)"
    r"(?:'s (?:adult child|parent|younger sibling|friend/neighbor \(acting as proxy\)|spouse|partner))? is ")
SENTENCE_BREAK = re.compile(r'(?<=[.!?])\s+(?=[A-Z"])')
THE_BEHALF_CLAUSE = "{first}'s {relation}, speaking on {first}'s behalf rather than {first} directly,"


def the_first_name(patient: Dict[str, Any]) -> str:
    """The name a brief uses for the patient."""
    return str(patient["name"]).split()[0]


def the_voice_a_brief_uses(details: str, first: str) -> Optional[str]:
    """The relation a brief names at its keyboard, or `None` where the patient speaks.

    Args:
        details: The brief.
        first: The patient's first name.

    Returns:
        The relation, as the brief writes it.
    """
    found = re.match(rf"{re.escape(first)}'s ([^,]+?), speaking on", details)
    return THE_SAME_RELATION.get(found.group(1), found.group(1)) if found else None


def the_opener_for(relation: Optional[str], first: str) -> str:
    """How a brief names its speaker in the opening words."""
    return first if relation is None else THE_BEHALF_CLAUSE.format(first=first, relation=relation)


def the_type_the_proxy_line_names(patient: Dict[str, Any]) -> Optional[str]:
    """The consultation type a spouse-typed header's own proxy line names, where it differs.

    Args:
        patient: A patient whose consultation type is a spouse's.

    Returns:
        The type the line names when it is not a spouse's, otherwise `None`.
    """
    line = str(patient.get("proxy_details") or "")
    for opening, held in THE_TYPE_A_PROXY_LINE_NAMES:
        if line.startswith(opening):
            return held if held != patient.get("consultation_type") else None
    return None


def the_header_made_whole(patient: Dict[str, Any]) -> List[str]:
    """Correct, in place, a spouse-typed header that contradicts itself.

    Args:
        patient: The patient.

    Returns:
        What was changed.
    """
    if patient.get("consultation_type") != A_SPOUSE_OR_PARTNER:
        return []
    named = the_type_the_proxy_line_names(patient)
    if named:
        patient["consultation_type"] = named
        return ["a type made to follow the proxy line"]
    if patient.get("marital_status") in NOT_MARRIED:
        patient["marital_status"] = MARRIED
        return ["a spouse's patient no longer widowed"]
    return []


def a_brief_as_the_old_voice_wrote_it(segment: Dict[str, Any], patient: Dict[str, Any],
                                      relation: Optional[str], context: Tuple[Any, Any, Any]) -> str:
    """A fresh brief for a segment in the voice a stored brief is written in.

    Args:
        segment: The segment.
        patient: The patient, whose header names the voice the brief should have.
        relation: The relation the stored brief names, or `None` for the patient's own voice.
        context: The patient's timeline by index, the session holding the segment, and the sessions
            by id, as `build_segment_details` takes them.

    Returns:
        The brief the generator wrote, or would have written, for that voice.
    """
    timeline, session, sessions = context
    voiced = copy.deepcopy(patient)
    voiced["consultation_type"] = (THE_PATIENT_THEMSELVES if relation is None
                                   else A_SPOUSE_OR_PARTNER)
    built = build_segment_details(segment, voiced, session, timeline, sessions)
    return built.replace("'s spouse", f"'s {relation}") if relation else built


def the_brief_in_the_voice(stored: str, old_build: str, new_build: str,
                           old_opener: str, new_opener: str, first: str) -> Tuple[str, int]:
    """Replace the voice-bearing sentences of a stored brief.

    Args:
        stored: The brief as it is held.
        old_build: A fresh brief in the voice the stored one is written in.
        new_build: A fresh brief in the voice it should be in.
        old_opener: The opening words of the old voice.
        new_opener: The opening words of the new voice.
        first: The patient's first name.

    Returns:
        The brief, and how many voice-bearing sentences could not be found in it.
    """
    out = stored
    for opening in (old_opener, THE_GENERIC_OPENER):
        if stored.startswith(opening) and (opening == old_opener or old_opener == first):
            out = new_opener + stored[len(opening):]
            break
    old_sentences, new_sentences = SENTENCE_BREAK.split(old_build), SENTENCE_BREAK.split(new_build)
    missed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, old_sentences, new_sentences, autojunk=False).get_opcodes():
        # The opener, which the passes vary, is changed by its name above rather than by its words.
        i1, j1 = max(i1, 1), max(j1, 1)
        before, after = " ".join(old_sentences[i1:i2]), " ".join(new_sentences[j1:j2])
        if tag == "equal" or not before or before.startswith(THE_PERSONA_SENTENCE):
            continue
        if before in out:
            out = out.replace(before, after, 1)
        elif after not in out:
            missed += 1
    return out, missed


def the_persona_naming_its_speaker(brief: str, first: str, relation: Optional[str]) -> str:
    """A brief whose persona sentence names its speaker the way the header does.

    Args:
        brief: The brief.
        first: The patient's first name.
        relation: Who types, or `None` for the patient.

    Returns:
        The brief, with any other relation in the persona sentence replaced.
    """
    speaker = first if relation is None else f"{first}'s {relation}"
    return A_SPEAKER_IN_THE_PERSONA.sub(
        lambda found: f"{found.group('lead')}{speaker} is " if found.group("who") == first
        else found.group(0), brief)


def the_segment_in_the_voice(segment: Dict[str, Any], patient: Dict[str, Any],
                             context: Tuple[Any, Any, Any]) -> Counter:
    """Give one segment's brief the voice its patient's header names, in place.

    Args:
        segment: The segment, corrected in place.
        patient: The patient.
        context: The patient's timeline by index, the session holding the segment, and the sessions
            by id.

    Returns:
        What changed.
    """
    timeline, session, sessions = context
    first, wanted = the_first_name(patient), speaker_relation(patient)
    details = the_persona_naming_its_speaker(str(segment.get("details") or ""), first, wanted)
    written = the_voice_a_brief_uses(details, first)
    if written == wanted:
        persona_only = details != segment.get("details")
        segment["details"] = details
        return Counter({"a persona sentence given its speaker": 1} if persona_only else {})
    if written not in (None, THE_OLD_WORD_FOR_A_SPOUSE):
        return Counter({"a voice this pass does not know": 1})
    text, missed = the_brief_in_the_voice(
        details, a_brief_as_the_old_voice_wrote_it(segment, patient, written, context),
        build_segment_details(segment, patient, session, timeline, sessions),
        the_opener_for(written, first), the_opener_for(wanted, first), first)
    segment["details"] = text
    changed = Counter({"a brief given the voice its header names": 1,
                       "a voice-bearing sentence a pass reworded, left": missed})
    if the_voice_a_brief_uses(text, first) != wanted:
        changed["an opener left as written"] += 1
    return +changed


def settled(patient: Dict[str, Any], record: Dict[str, Any]) -> Counter:
    """Make one record's header consistent and its briefs speak in the voice it names, in place.

    Args:
        patient: The patient, corrected in place.
        record: Their conversations, corrected in place.

    Returns:
        What changed, and what was left as written.
    """
    changed: Counter = Counter(the_header_made_whole(patient))
    timeline = {entry.get("event_index"): entry
                for entry in patient.get("expected_event_timeline") or []}
    sessions = {str(session.get("session_id")): session for session in record.get("sessions") or []}
    for session in sessions.values():
        for segment in session.get("segments") or []:
            changed += the_segment_in_the_voice(segment, patient, (timeline, session, sessions))
    return changed


def _cohort(cohort: str, dry_run: bool) -> Counter:
    """Settle one cohort."""
    patient_file, seed_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patient_file)
    seeds = read(DATA_DIR / seed_file)
    changed: Counter = Counter()
    for patient in patients:
        changed += settled(patient, seeds.get(patient["mrn_no"]) or {})
    if changed and not dry_run:
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / seed_file, seeds)
    return changed


def main() -> None:
    """Let every brief speak in the voice its header names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
