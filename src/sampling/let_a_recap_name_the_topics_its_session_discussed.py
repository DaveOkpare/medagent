"""Name in every past-session recap the topics that session actually discussed, on its own day.

Each record carries a recap of each of its past sessions: the date, the outcome, how the patient
behaved, and the topics. Ten thousand four hundred and eighty-one recaps name their session's own
topics. Eight name something else entirely.

They are what earlier repairs left behind. PT000161's recap of her first session reads
"Mastitis / breastfeeding complications" while the session itself discusses pelvic inflammatory
disease, which is where `let_an_illness_have_a_body_the_record_gives`'s repair put it -- she had
no birth for a mastitis to follow, and the pelvic inflammatory disease is what her later ectopic
came of. Three recaps still say "Chronic leg ulcer care in an older adult" of a session about a
chronic non-healing wound, two "Polypharmacy review" of one about reporting a medication's side
effects, and the eval cohort holds two more: a deworming schedule recapped as exclusive
breastfeeding guidance, and a question about whether a symptom warrants a night-time emergency
visit recapped as acute severe asthma in a child.

The segments are the authority and the recap is the derived line: the conversation is built from
the segment, and the recap is what a later session is told about it. So where a recap's topics
share nothing at all with the topics its session's segments name, it takes theirs, in the order
they are discussed and without repeating one discussed twice.

A recap also carries the day its session happened, and nothing owned keeping the two in step. The
dating is the same claim as the topics -- what a later session is told about an earlier one -- so it
is settled here, against the session, for the same reason and in the same pass.

That first reading left a recap alone as soon as it shared one topic with its session, on the
grounds that a recap may reasonably summarise two segments under one heading. Thirty-four recaps
turn out to be in that position for a different reason: a later pass re-pointed one segment of the
session and the recap kept the topic it used to name. PT000049's recap of its eighth session still
says "Hospice / home-based terminal care guidance" where the segment is now his hypertension, and
its twelfth "Bladder cancer, schistosomiasis-associated" where the segment is now his obesity;
thirty-two more read the same way, left behind by `let_a_segment_describe_a_conversation_the_record_
allows`, `let_an_illness_have_a_body_the_record_gives` and the other re-pointing passes.

The summary a recap might make is not what these are. Across the whole corpus no recap that names a
topic its segments do not name is shorter than its session -- thirty-two of the thirty-four are
exactly as long and two are longer -- so none of them is one heading standing for two
conversations. A recap naming a topic no segment of its session names therefore takes the
session's, which is the same rule as before with the sharing exception narrowed to what it was
written for. Two hundred and forty-eight recaps that differ only by dropping a repeat or by order
are left alone.

Usage:
    python src/sampling/let_a_recap_name_the_topics_its_session_discussed.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
THE_RECAPS = "past_session_summaries.json"
COHORT_SEEDS = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}


def the_topics_discussed(session: Dict[str, Any]) -> List[str]:
    """The topics one session's segments discuss, in order and without repeats.

    Args:
        session: One session of a record's seeds.

    Returns:
        Each segment's condition, the first time it appears.
    """
    discussed: List[str] = []
    for segment in session.get("segments") or []:
        named = str(segment.get("specific_condition_name") or "").strip()
        if named and named not in discussed:
            discussed.append(named)
    return discussed


def the_recap_of(recaps: Any, session_id: str) -> Optional[Dict[str, Any]]:
    """One session's recap, found by the session id it names itself with."""
    return next((recap for recap in recaps or [] if recap.get("session_id") == session_id), None)


def recapped(recap: Dict[str, Any], session: Dict[str, Any]) -> Optional[Tuple[List[str], List[str]]]:
    """Name a session's own topics in its recap, in place, where the recap names one they do not.

    Args:
        recap: The recap, rewritten in place.
        session: The session it is about.

    Returns:
        What it said and what it now says, or `None` where every topic it names is discussed.
    """
    discussed = the_topics_discussed(session)
    was = [str(topic) for topic in recap.get("topics") or []]
    if not was or not discussed or set(was) <= set(discussed):
        return None
    recap["topics"] = discussed
    return was, discussed


def redated(recap: Dict[str, Any], session: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Date a recap as its own session is dated, in place.

    A recap carries the day its session happened, and no pass owned keeping the two in step: when
    `let_the_chat_follow_the_visit` moved PT000535's walkthrough off the day before the visit it
    walks through, the recap stayed on the day the session had left.

    Args:
        recap: The recap, rewritten in place.
        session: The session it is about.

    Returns:
        What it said and what it now says, or `None` where it already agrees.
    """
    was = str(recap.get("date_offset") or "")
    asked = str(session.get("date_offset") or "")
    if not asked or was == asked:
        return None
    recap["date_offset"] = asked
    return was, asked


def _cohort(cohort: str, recaps: Dict[str, Any], dry_run: bool) -> Dict[str, int]:
    """Name one cohort's recaps, counting what each had said instead."""
    seeds = json.loads((DATA_DIR / COHORT_SEEDS[cohort]).read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for mrn, record in seeds.items():
        for session in record.get("sessions") or []:
            recap = the_recap_of(recaps.get(mrn), session.get("session_id"))
            if recap is None:
                continue
            renamed = recapped(recap, session)
            if renamed:
                said, discussed = renamed
                undiscussed = sorted(set(said) - set(discussed))
                counter = f"a recap still saying {undiscussed[0]!r}"
                counts[counter] = counts.get(counter, 0) + 1
            if redated(recap, session):
                counts["a recap dated as its session is"] = counts.get(
                    "a recap dated as its session is", 0) + 1
    return counts


def main() -> None:
    """Name in every past-session recap the topics that session actually discussed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    path = DATA_DIR / THE_RECAPS
    recaps = json.loads(path.read_text(encoding="utf-8"))
    counted = {cohort: _cohort(cohort, recaps, arguments.dry_run) for cohort in COHORT_SEEDS}
    if not arguments.dry_run:
        write(path, recaps)
    print(json.dumps(counted, indent=1))


if __name__ == "__main__":
    main()
