"""
Makes a conversation's brief describe the record it belongs to.

Every segment brief that opens a presentation against a background says so in one sentence:
"Chidinma's existing Hypertension, Type 2 Diabetes Mellitus, Dyslipidemia, Obesity, End-stage
HIV/AIDS palliative care, Esophageal cancer genuinely raises the stakes here." The list in that
sentence is a copy, taken when the brief was written, and nothing has kept the copy and the problem
list together since.

Three hundred and forty-one briefs across forty-six patients name a disease the record no longer
holds. Thirty-nine of those patients are in the training cohort, and the reason is this project's
own work: the pass that thinned a life down to three illnesses stripped the departed illness from
every note that recited it and left the conversation briefs reciting it, and the pass that moved an
advanced-HIV consultation to a patient built for it left the briefs of the woman it came from still
telling her persona she was on palliative care for it. A brief is what the persona is built from, so
a brief naming a disease the record does not record is a patient being asked to speak as somebody
they are not.

Several hundred more recite fewer conditions than the list now holds, which is not a contradiction
but is not the summary it claims to be either.

So the sentence is rewritten from the list rather than patched: whatever the problem list says
today is what the brief recites, in the list's own order, and a patient with nothing chronic gets
the words the corpus already uses for that.

A brief names its neighbours too, and those names have drifted the same way. "This session also
covers SEG-01 (Pleural effusion), SEG-02 (Chronic Lower Back Pain)" is a copy of what those
segments were about when the brief was written: three hundred and seventy-three briefs name a
sibling segment something other than what it is now -- one says SEG-01 is a laceration where it is
a toothache -- and six hundred and twenty-six name a sibling that has since left the session
altogether. A hundred and twenty-six name an earlier conversation by a topic it no longer opens on.
That clause is rebuilt from the session's own segments rather than patched, and where a segment has
no neighbours left the clause goes.

Usage:
    python src/sampling/let_the_brief_recite_the_list_it_summarises.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}
# The sentence that recites the list, and the part of it that is the list.
THE_RECITED_LIST = re.compile(r"(existing )([^.]{4,500}?)( genuinely raises the stakes)")
# What the corpus says where there is nothing chronic to recite.
NOTHING_CHRONIC = "their background chronic condition(s)"
# The clause that names the other segments of the same session, and how the corpus words it.
THE_SIBLINGS_NAMED = re.compile(
    r"\s*This session also covers .*?rather than blending them together prematurely\.")
AS_THE_SIBLINGS_ARE_NAMED = (
    " This session also covers {siblings} -- stay within this segment's own topic and let the "
    "transition to the other(s) happen naturally rather than blending them together prematurely.")
# A reference to an earlier conversation, named by the topic it opened on. Condition names carry
# brackets of their own, so the closing one is found by counting rather than by matching.
A_REFERENCE_OPENS = re.compile(r"\b(SEG-\d+|S-\d+)\s*\(")


def the_list_as_recited(conditions: Any) -> str:
    """The problem list as the brief's sentence should read it.

    Args:
        conditions: The patient's problem list.

    Returns:
        The conditions joined as the sentence joins them, or the words for having none.
    """
    named = [str(one).strip() for one in conditions or [] if str(one).strip()]
    return ", ".join(named) if named else NOTHING_CHRONIC


def recited_from_the_list(details: str, recited: str) -> str:
    """One brief with its recitation replaced by what the list says today.

    Args:
        details: The brief.
        recited: The problem list as the sentence should read it.

    Returns:
        The brief.
    """
    return THE_RECITED_LIST.sub(
        lambda found: f"{found.group(1)}{recited}{found.group(3)}", details)


def the_name_inside(text: str, opens_at: int) -> Optional[str]:
    """The bracketed name starting at `opens_at`, counting brackets rather than matching them.

    Args:
        text: The brief.
        opens_at: The position just past the opening bracket.

    Returns:
        The name, or `None` where the brackets never close.
    """
    depth, position = 1, opens_at
    while position < len(text) and depth:
        if text[position] == "(":
            depth += 1
        elif text[position] == ")":
            depth -= 1
        position += 1
    return text[opens_at:position - 1] if depth == 0 else None


def how_each_session_opens(seed: Dict[str, Any]) -> Dict[str, str]:
    """What each of one patient's conversations opens on.

    Args:
        seed: The patient's conversations.

    Returns:
        The topic of each session's first segment, by session.
    """
    opens = {}
    for session in seed.get("sessions") or []:
        first = next(iter(session.get("segments") or []), {})
        opens[str(session.get("session_id"))] = str(first.get("specific_condition_name") or "")
    return opens


def the_siblings_named(session: Dict[str, Any], segment: Dict[str, Any]) -> str:
    """The clause naming the other segments of this session, as they read now.

    Args:
        session: The session.
        segment: The segment whose brief it is.

    Returns:
        The clause, or an empty string where this segment has no neighbours.
    """
    others = [f"{one.get('segment_id')} ({one.get('specific_condition_name')})"
              for one in session.get("segments") or [] if one is not segment]
    return AS_THE_SIBLINGS_ARE_NAMED.format(siblings=", ".join(others)) if others else ""


def the_earlier_conversations_named(details: str, opens: Dict[str, str]) -> str:
    """One brief with every reference to an earlier conversation named as it now opens.

    Args:
        details: The brief.
        opens: What each session opens on.

    Returns:
        The brief.
    """
    rebuilt, read_to = [], 0
    for found in A_REFERENCE_OPENS.finditer(details):
        named = the_name_inside(details, found.end())
        wanted = opens.get(found.group(1))
        if named is None or wanted is None or named == wanted:
            continue
        rebuilt.append(details[read_to:found.end()])
        rebuilt.append(wanted)
        read_to = found.end() + len(named)
    rebuilt.append(details[read_to:])
    return "".join(rebuilt)


def the_briefs_that_recite(patient: Dict[str, Any], seed: Dict[str, Any]) -> int:
    """Rewrites every brief of one patient to recite the list they now have.

    Args:
        patient: The patient, read for the problem list.
        seed: Their conversations, changed in place.

    Returns:
        How many briefs changed.
    """
    recited = the_list_as_recited(patient.get("medical_conditions"))
    opens = how_each_session_opens(seed)
    changed = 0
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            details = segment.get("details")
            if not isinstance(details, str):
                continue
            corrected = details
            if "genuinely raises the stakes" in corrected:
                corrected = recited_from_the_list(corrected, recited)
            if THE_SIBLINGS_NAMED.search(corrected):
                corrected = THE_SIBLINGS_NAMED.sub(
                    lambda _found: the_siblings_named(session, segment), corrected, count=1)
            corrected = the_earlier_conversations_named(corrected, opens)
            if corrected != details:
                segment["details"] = corrected
                changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Makes one cohort's briefs recite the lists they summarise.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    patient_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    path = DATA_DIR / seed_file
    seeds = json.loads(path.read_text(encoding="utf-8"))
    changed: Counter = Counter()
    for patient in patients:
        mrn = str(patient.get("mrn_no") or "")
        briefs = the_briefs_that_recite(patient, seeds.get(mrn) or {})
        if briefs:
            changed["a brief brought onto the record it belongs to"] += briefs
            changed["patients"] += 1
    if changed and not dry_run:
        write(path, seeds)
    return dict(changed)


def main() -> None:
    """Let every brief describe the record it belongs to."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
