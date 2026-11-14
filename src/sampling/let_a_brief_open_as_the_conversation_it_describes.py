"""
Makes each conversation's brief open as the kind of conversation it actually is.

A brief opens with a template chosen by discussion type, and the sentence after it -- "Severity/
acuity to portray: ..." -- is written for a live presentation only, because a conversation about a
past visit takes its grading from the record it cites rather than from how the patient sounds. A
pass that retypes a segment and leaves the prose behind leaves both of those describing the
conversation that was replaced.

A hundred and thirty-five briefs open as another kind of conversation than their own type. A
hundred and twenty-six are walkthroughs of a past visit that open as a presentation: a hundred and
nineteen say the patient "is presenting again with something that echoes a past visit", seven that
they open "with a new, previously-unreported problem". Nine are educational inquiries that open
from the record: five as a walkthrough, two as a presentation, two as a detail retrieval.

In every one of the hundred and thirty-five the rest of the fields corroborate the type and leave
the opener as the odd one out. All hundred and twenty-six end in a clarified record detail or a
routine referral and demand `fetch_emr_visit`; all nine end with information provided and no
action, carry no severity at all, and have `search_clinical_guidelines` as their only tool, which
is not a conversation that can walk anybody through an admission.

So the opener is rebuilt from the generator's own template for the type the segment holds, carrying
the visit quotation the standing opener held, and nothing from the end of the opener to the end of
the brief is read. No fact is introduced: a hundred and twenty-eight quote the visit already and
the quotation travels verbatim; seven open as a new presentation, which quotes nothing, and take
the quotation from the visit they cite; the educational opener quotes no visit, so the nine lose a
quotation rather than gaining one. Their citation stays -- it is the context the question is asked
against, and nothing in the schema grounds an educational inquiry in a visit for it to contradict.

The severity clause then follows the type. A hundred and twenty-eight briefs that should not state
one lose it, and twenty-three live presentations that state none gain it in the words their own
severity and acuity ask for. Both halves of a dropped clause have to be a phrase from the
generator's own tables, so prose that merely uses a severity word is never cut.

Two things are left alone. Eighteen new presentations carry a brief
`let_a_chat_only_patient_take_the_surplus` wrote whole in a spare shape of its own -- a scene and
the persona notes, no derived clauses at all -- and a clause inserted there would be stripped again
the next time that pass ran, so a brief no template of the generator's opened is left to the pass
that owns it. And a hundred and ninety-nine walkthroughs open with the generator's fallback, "X
raises Y in this segment", which says nothing a walkthrough contradicts; none of them states a
severity either.

A third clause answers to the same type: the diversity note, which is written in a presentation
form and an inquiry form. A thousand four hundred and fifty-four briefs carried the form of the
other kind, and `let_the_diversity_note_match_its_conversation` settles those, because that clause
is generated prose rather than a phrase from a lookup table and has to be redrawn rather than
swapped.

Usage:
    python src/sampling/let_a_brief_open_as_the_conversation_it_describes.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.add_segment_details import (
    _ACUITY_LAY,
    _DISCUSSION_OPENER,
    _SEVERITY_LAY,
    _category_lay,
    _speaker_opener,
    A_SEVERITY_CLAUSE_OPENS,
    THE_SEVERITY_CLAUSE,
    encounter_clause,
)
from sampling.integrity_rules import PRESENTING_TYPES
from sampling.let_the_brief_say_what_the_segment_holds import A_LATER_CLAUSE_OPENS

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}
A_PLACEHOLDER = re.compile(r"\{[a-z_]+\}")
# Each opener template with its placeholders taken out, so a brief can be read against it whatever
# it names. The second fragment is the one that follows the speaker, and is what says the kind.
THE_LITERALS_OF = {kind: tuple(A_PLACEHOLDER.split(template))
                   for kind, template in _DISCUSSION_OPENER.items()}
QUOTES_THE_VISIT = "{encounter_clause}"
# How far into a brief the speaker can run before the words that say the kind. The longest form is
# a proxy's: "Akosua's adult child, speaking on Akosua's behalf rather than Akosua directly,".
A_SPEAKER_RUNS_TO = 200
THE_CLAUSE = re.compile(re.escape(A_SEVERITY_CLAUSE_OPENS)
                        + r"(?P<severity>[^.;]*); (?P<acuity>[^.]*)\. ?")
# What was measured, as the docstring sets it out. A re-run finds nothing.
BRIEFS_OPENING_AS_ANOTHER_KIND = 135
WALKTHROUGHS_OPENING_AS_A_PRESENTATION = 126
EDUCATIONAL_INQUIRIES_OPENING_FROM_THE_RECORD = 9
CLAUSES_DROPPED = 128
CLAUSES_GIVEN = 23
# Left alone, with the reason in the docstring. Fifteen fewer than when this was measured: all
# eighteen were the drug-side-effect queries `let_a_chat_only_patient_take_the_surplus` writes, and
# `let_a_side_effect_query_be_asked_rather_than_presented` re-typed fifteen of them as the
# educational inquiries they are, which is not a kind this count reads.
BRIEFS_A_PASS_OF_ITS_OWN_WROTE_WHOLE = 3
# One fewer since: raising three patients' schooling raised their health literacy, and the pass
# that owns that coupling rebuilt the three briefs quoting it. One of the rebuilt walkthroughs now
# opens on its own cited visit rather than on the fallback.
# Five fewer since `let_a_session_walk_a_visit_through_once` dropped the copies of
# twenty-two conversations their own session held twice; five of the twenty-three it
# took were walkthroughs opening on the fallback sentence.
WALKTHROUGHS_OPENING_WITH_THE_FALLBACK = 193


def the_kind_a_brief_opens_as(details: str) -> Optional[str]:
    """Which kind of conversation a brief's opening sentence was written for.

    Args:
        details: The brief.

    Returns:
        The discussion type whose opener the brief carries, or `None` where the opener is one a
        pass of its own wrote rather than one of the generator's.
    """
    for kind, literals in THE_LITERALS_OF.items():
        said = details.find(literals[1])
        if 0 < said <= A_SPEAKER_RUNS_TO:
            return kind
    return None


def the_opener_runs_to(details: str, kind: str) -> Optional[int]:
    """Where a brief's opener ends, which is the end of its template's closing words.

    Args:
        details: The brief.
        kind: The discussion type whose opener it carries.

    Returns:
        The index the opener runs to, or `None` where the template's closing words are not there.
    """
    literals = THE_LITERALS_OF[kind]
    opens = details.find(literals[1])
    closes = details.find(literals[-1], opens + len(literals[1]))
    return closes + len(literals[-1]) if closes >= 0 else None


def the_visit_the_opener_quotes(details: str, kind: str) -> str:
    """How a brief's opener quotes the visit the conversation is about.

    Args:
        details: The brief.
        kind: The discussion type whose opener it carries.

    Returns:
        The quotation as the opener holds it, or the empty string where that kind of opener quotes
        no visit at all.
    """
    if QUOTES_THE_VISIT not in _DISCUSSION_OPENER[kind]:
        return ""
    literals = THE_LITERALS_OF[kind]
    opens = details.find(literals[-2]) + len(literals[-2])
    closes = details.find(literals[-1], opens)
    return details[opens:closes] if closes >= 0 else ""


def the_visit_the_record_quotes(patient: Dict[str, Any], segment: Dict[str, Any]) -> str:
    """How a brief would quote the visit a conversation cites, read from the record itself.

    Args:
        patient: The patient, whose timeline is what the generator quotes.
        segment: The conversation, read for the visit it cites first.

    Returns:
        The quotation, or the generator's own words for a conversation resting on no one visit.
    """
    timeline = {event["event_index"]: event
                for event in patient.get("expected_event_timeline") or []}
    cites = segment.get("linked_emr_event_indices") or []
    visit = timeline.get(cites[0]) if cites else None
    return encounter_clause((visit or {}).get("encounter_summary"))


def the_opener_written(segment: Dict[str, Any], patient: Dict[str, Any], quote: str) -> str:
    """The opener a segment's own discussion type asks for.

    Args:
        segment: The conversation, read for its type, condition and category.
        patient: The patient, read for who is doing the talking.
        quote: How the visit it is about is quoted, for the openers that quote one.

    Returns:
        The opening sentence.
    """
    return _DISCUSSION_OPENER[segment["discussion_type"]].format(
        speaker=_speaker_opener(patient), condition=segment["specific_condition_name"],
        category_lay=_category_lay(segment["category"]), encounter_clause=quote)


def the_generator_opened_it(segment: Dict[str, Any]) -> bool:
    """Whether a brief opens with one of the generator's own templates rather than a pass's.

    A brief a pass wrote whole is that pass's to shape, clauses and all.

    Args:
        segment: The conversation.

    Returns:
        Whether any opener template's words are there to read the brief against.
    """
    return the_kind_a_brief_opens_as(str(segment.get("details") or "")) is not None


def the_opener_settled(segment: Dict[str, Any], patient: Dict[str, Any]) -> bool:
    """Open one brief as the kind of conversation its own type says it is, in place.

    Args:
        segment: The conversation, whose brief is corrected in place.
        patient: The patient it belongs to.

    Returns:
        Whether the opener was rewritten.

    Raises:
        ValueError: If the standing opener does not run to its own template's closing words, so
            the brief in front of the pass is not the one that template wrote.
    """
    details = str(segment.get("details") or "")
    kind = the_kind_a_brief_opens_as(details)
    if kind is None or kind == segment["discussion_type"]:
        return False
    closes = the_opener_runs_to(details, kind)
    if closes is None:
        msg = f"Brief opens as {kind!r} but does not close as one: {details[:80]!r}"
        raise ValueError(msg)
    quote = (the_visit_the_opener_quotes(details, kind)
             or the_visit_the_record_quotes(patient, segment))
    segment["details"] = the_opener_written(segment, patient, quote) + details[closes:]
    return True


def the_brief_without_the_clause(details: str) -> Optional[str]:
    """A brief with the severity clause taken out, where that clause is the derived one.

    Args:
        details: The brief.

    Returns:
        The brief without the clause, or `None` where it states no severity in the generator's own
        words, which is also what keeps a severity word used of a finding from being cut.
    """
    said = THE_CLAUSE.search(details)
    if said is None:
        return None
    if (said.group("severity") not in _SEVERITY_LAY.values()
            or said.group("acuity") not in _ACUITY_LAY.values()):
        return None
    return details[:said.start()] + details[said.end():]


def the_brief_with_the_clause(details: str, segment: Dict[str, Any]) -> Optional[str]:
    """A brief stating how bad the complaint is, in the words its own fields ask for.

    Args:
        details: The brief.
        segment: The conversation, read for its severity and acuity.

    Returns:
        The brief with the clause before the clause that follows it, or `None` where the fields
        name no reading the generator has words for, or the brief holds no later clause to put it
        in front of.
    """
    severity = _SEVERITY_LAY.get(str(segment.get("severity") or ""))
    acuity = _ACUITY_LAY.get(str(segment.get("acuity") or ""))
    opens = [details.index(clause) for clause in A_LATER_CLAUSE_OPENS if clause in details]
    if severity is None or acuity is None or not opens:
        return None
    said = THE_SEVERITY_CLAUSE.format(severity=severity, acuity=acuity)
    at = min(opens)
    return f"{details[:at]}{said} {details[at:]}"


def the_clause_given_to(segment: Dict[str, Any]) -> bool:
    """Give a live presentation's brief the severity clause its own fields ask for, in place.

    Args:
        segment: The conversation, whose brief is corrected in place.

    Returns:
        Whether the clause was written in.
    """
    details = str(segment.get("details") or "")
    if A_SEVERITY_CLAUSE_OPENS in details:
        return False
    written = the_brief_with_the_clause(details, segment)
    if written is None:
        return False
    segment["details"] = written
    return True


def the_clause_dropped_from(segment: Dict[str, Any]) -> bool:
    """Take the severity clause out of a brief whose conversation is not a presentation, in place.

    Args:
        segment: The conversation, whose brief is corrected in place.

    Returns:
        Whether a clause was taken out.
    """
    written = the_brief_without_the_clause(str(segment.get("details") or ""))
    if written is None:
        return False
    segment["details"] = written
    return True


def the_record_settled(patient: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, int]:
    """Open every brief on one record as the conversation it describes, in place.

    Args:
        patient: The patient the conversations belong to.
        record: Their conversations, corrected in place.

    Returns:
        How many openers were rewritten, and how many clauses given and dropped.
    """
    counted = {"openers": 0, "given": 0, "dropped": 0}
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            if not the_generator_opened_it(segment):
                continue
            counted["openers"] += the_opener_settled(segment, patient)
            if segment["discussion_type"] in PRESENTING_TYPES:
                counted["given"] += the_clause_given_to(segment)
            else:
                counted["dropped"] += the_clause_dropped_from(segment)
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Open one cohort's briefs as the conversations they describe."""
    patients_file, seed_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patients_file)
    seeds = read(DATA_DIR / seed_file)
    counted = {"briefs opening as another kind of conversation": 0,
               "severity clauses given to a presentation that stated none": 0,
               "severity clauses dropped from a conversation about a past visit": 0}
    for patient in patients:
        moved = the_record_settled(patient, seeds.get(patient["mrn_no"]) or {})
        counted["briefs opening as another kind of conversation"] += moved["openers"]
        counted["severity clauses given to a presentation that stated none"] += moved["given"]
        counted["severity clauses dropped from a conversation about a past visit"] += (
            moved["dropped"])
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let every brief open as the conversation it describes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
