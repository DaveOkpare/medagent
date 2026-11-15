"""
Makes a conversation's recap quote the visit it cites, and a visit that had happened.

A brief that looks back at a visit quotes that visit's planned summary verbatim: `Back then: "..."`.
The quote is a copy, taken from the first event the segment cites at the moment the brief was
written, and nothing has kept the copy and the citation together since. Three things have come
between them.

Thirteen recaps quote a visit dated after the conversation. Nine are off by one: the brief quotes
event N and cites event N-1, so the chat on day 3 recalls what happened on day 2 -- tomorrow.

Two hundred and sixty-six quote one past visit while citing another. A later pass re-pointed the
citation, correctly, and left the prose describing the visit it used to point at, so a model that
follows the link reads one visit and a model that reads the brief reads a different one.

Five hundred and sixty-nine quote a summary that has since been restated. A figure moved -- a
haemoglobin, a creatinine -- and the timeline was brought up to date while the copy in the brief was
not, so the brief quotes a number the record no longer holds.

All three are the same fault, that the summary is written down twice, and the same fix: the recap
quotes the current summary of the visit it cites, and where the citation names a visit that had not
happened the citation moves first -- to the visit the quote came from where that one had, and
otherwise to the latest visit before the chat for the same illness. A brief whose quote is not a
summary at all -- a ward-stay clause, say -- is a different shape and is left alone.

Usage:
    python src/sampling/let_the_recap_quote_the_visit_it_cites.py [--dry-run]
"""

import argparse
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_a_brief_quote_the_visit_it_cites import (
    A_BRIEF_QUOTING_PAST_ITS_CITATION, as_a_brief_quotes_it)
from sampling.let_the_chat_follow_the_visit import _illness

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# How a brief quotes the visit it looks back at. The quote runs to the closing mark, so a summary
# containing one would be cut short; none does, and a cut-short quote simply fails to match a
# summary and is left alone.
A_RECAP_QUOTES_IT = re.compile(r"(?P<opens>(?:Back then:|What actually happened then:|Context:)\s*[\"“])"
                               r"(?P<quote>[^\"”]{40,})(?P<closes>[\"”])")
# How close a quote has to be to a summary to be a copy of it that has drifted rather than a
# different kind of clause altogether.
A_COPY_OF_A_SUMMARY_ABOVE = 0.9
# How close a quote has to be to one summary, and how far clear of every other, to be a copy of
# that one that has drifted past the first threshold.
A_COPY_NOTHING_ELSE_IS_NEAR = 0.6
AND_NOTHING_ELSE_WITHIN = 0.3


class Visit(NamedTuple):
    """One planned event, as a recap needs it: when it happened, what it says, what illness it was."""

    index: int
    days_ago: Optional[float]
    summary: str
    illness: frozenset


def _visits_of(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[int, Visit]:
    """Each of a patient's planned events, by its number.

    Args:
        patient: The patient, read for the planned timeline the summaries live on.
        encounters: Their visits, read for when each event happened and what it was coded for.

    Returns:
        The events, keyed by event number.
    """
    when, named = {}, {}
    for encounter in encounters:
        metadata = encounter.get("metadata") or {}
        index = metadata.get("event_index")
        if index is None:
            continue
        when[int(index)] = parse_date_offset_days_ago(str(metadata.get("date_offset") or ""))
        named[int(index)] = " ".join(str(item.get("name") or "")
                                     for item in metadata.get("diagnoses") or [])
    return {int(entry["event_index"]): Visit(int(entry["event_index"]),
                                             when.get(int(entry["event_index"])),
                                             str(entry.get("encounter_summary") or ""),
                                             frozenset(_illness(named.get(int(entry["event_index"]), ""))))
            for entry in patient.get("expected_event_timeline") or []
            if entry.get("event_index") is not None}


def the_visit_the_quote_came_from(quote: str, visits: Dict[int, Visit],
                                  cited: Optional[List[int]] = None) -> Optional[int]:
    """The event whose summary a recap is quoting, drift and all.

    Args:
        quote: The quoted passage.
        visits: The patient's planned events.
        cited: The events the segment cites, which corroborate a quote that has drifted past the
            first threshold. Defaults to none, which holds the quote to that threshold alone.

    Returns:
        The event's number, or `None` where the quote is not a copy of any summary.
    """
    cited = list(cited or ())
    for index, visit in visits.items():
        if visit.summary and visit.summary == quote:
            return index
    scored = sorted(((difflib.SequenceMatcher(None, visit.summary, quote).ratio(), index)
                      for index, visit in visits.items() if visit.summary), reverse=True)
    if not scored:
        return None
    best = scored[0]
    if best[0] >= A_COPY_OF_A_SUMMARY_ABOVE:
        return best[1]
    # A quote that has drifted further than that is still a copy of one summary where the segment
    # cites that one visit and no other summary is anywhere near it. A widow's assault was refiled
    # as the elder abuse it was, which moved the summary 0.113 away from the brief quoting it while
    # the next-best summary sat at 0.150, and the brief was left quoting a partner the record no
    # longer names. Without the citation to corroborate it, this looser reading would also rewrite
    # the two hundred briefs whose quote was never a summary in the first place.
    if len(cited) != 1 or cited[0] not in visits:
        return None
    # Scored again without `difflib`'s autojunk, which treats any character appearing in more than
    # a hundredth of a four-hundred-character passage as noise -- that is most of the alphabet, and
    # it scored two summaries differing by four words at 0.20.
    kept = [(difflib.SequenceMatcher(None, visit.summary, quote, autojunk=False).ratio(), index)
            for index, visit in visits.items() if visit.summary]
    its_own = next((ratio for ratio, index in kept if index == cited[0]), 0.0)
    others = max((ratio for ratio, index in kept if index != cited[0]), default=0.0)
    if its_own >= A_COPY_NOTHING_ELSE_IS_NEAR and its_own - others >= AND_NOTHING_ELSE_WITHIN:
        return cited[0]
    return None


def the_visit_a_recap_belongs_to(segment: Dict[str, Any], asked_on: float,
                                 visits: Dict[int, Visit]) -> Optional[int]:
    """The event a recap should quote and cite: one that had happened when the chat took place.

    Only the cited event and the quoted one are considered, because between them they are what the
    record says the recap is about; a third visit would be a guess. Of the two, whichever records
    more of the illness the segment is about wins -- the citation has been re-pointed at an
    unrelated visit often enough that preferring it blindly turns a malaria recap into a recap of a
    facial acne review. Where they record the illness equally well the citation wins, being the
    field later passes maintain, and being usually the more recent of the two.

    Args:
        segment: The conversation, read for its citation, its quote and the illness it is about.
        asked_on: How many days ago the conversation happened.
        visits: The patient's planned events.

    Returns:
        The event's number, or `None` where neither candidate had happened yet.
    """
    quote = A_RECAP_QUOTES_IT.search(str(segment.get("details") or ""))
    if quote is None:
        return None
    cited = [int(index) for index in (segment.get("linked_emr_event_indices") or [])
             if int(index) in visits]
    quoted = the_visit_the_quote_came_from(quote.group("quote"), visits, cited)
    if quoted is None:
        return None
    candidates = [index for index in cited[:1] + [quoted]
                  if _had_happened(visits[index], asked_on)]
    if not candidates:
        return None
    asked = _illness(str(segment.get("specific_condition_name") or ""))
    return max(candidates, key=lambda index: len(asked & visits[index].illness))


def _had_happened(visit: Visit, asked_on: float) -> bool:
    """Whether a visit was already in the record when the conversation took place."""
    return visit.days_ago is not None and visit.days_ago >= asked_on


def settled(segment: Dict[str, Any], asked_on: float, visits: Dict[int, Visit]) -> bool:
    """Put one recap's quote and citation on the same visit, in place.

    Args:
        segment: The conversation.
        asked_on: How many days ago it happened.
        visits: The patient's planned events.

    Returns:
        Whether anything changed.
    """
    wanted = the_visit_a_recap_belongs_to(segment, asked_on, visits)
    if wanted is None or not visits[wanted].summary:
        return False
    details = str(segment.get("details") or "")
    # Rendered as a brief renders it, which is the other half of this repair and has to agree with
    # it. A brief wraps the summary in double quotes, so a summary carrying double quotes of its
    # own is nested as single ones; quoting the summary raw here put them back and the brief pass
    # took them out again, which is two passes rewriting one sentence between them for ever.
    quoted = A_RECAP_QUOTES_IT.sub(
        lambda found: found.group("opens") + as_a_brief_quotes_it(visits[wanted].summary)
        + found.group("closes"),
        details, count=1)
    cited = [int(index) for index in (segment.get("linked_emr_event_indices") or [])]
    kept = [wanted] + [index for index in cited
                       if index != wanted and index in visits and _had_happened(visits[index], asked_on)]
    if quoted == details and cited == kept:
        return False
    segment["details"] = quoted
    segment["linked_emr_event_indices"] = kept
    return True


# What a chat should cite, where what it cited was a visit about another illness. A chat about a
# diabetes review cited a hypertension clinic three times over, and a chest infection cited the
# urinary one; each left its visit recapped by more conversations than a record should carry. The
# visits named here are the most recent before the chat for the illness the chat is actually about,
# so nothing is left ungrounded and no citation is left staler than another.
AS_THE_SEGMENT_SHOULD_CITE: Dict[str, Tuple[Tuple[str, str, Tuple[int, ...]], ...]] = {
    # Visit 13 codes this record's hypertension and its diabetes together and is two hundred and
    # ten days nearer the chat than visit 9, so a diabetes conversation recalls that one.
    "PT000045": (("S-015", "SEG-02", (13,)),
                 ("S-016", "SEG-03", (9,))),
    "PT000405": (("S-005", "SEG-01", (3,)),
                 ("S-007", "SEG-01", (3,)),
                 ("S-007", "SEG-02", (3,))),
    # Four look-backs quoting a visit more than a year older than the chat while a newer visit for
    # the same illness sits uncited. `check_stale_emr_links` asks for the newer one to be cited and
    # reads the cited visit's own condition rather than the segment's topic, which is why these
    # four pass it: the topic is the illness, and the newest visit for it is the one to recall.
    # PT001009 is not here: its sibling segment in the same sitting already walks through the
    # newer visit, so the pair covers both and pointing this one forward would make the two the
    # same conversation.
    "PT000364": (("S-009", "SEG-01", (12,)),),
    "PT001272": (("S-001", "SEG-01", (2,)),),
    "EV000062": (("S-010", "SEG-01", (15,)),),
    # A diabetes chat holding the hypertensive urgency of visit 22, twelve days before it, while
    # the uncontrolled diabetes of visit 20 sits uncited. Its sibling in the sitting before it is
    # a retrieval about the blood pressure and keeps visit 20: a retrieval reads whichever visit
    # holds the detail it is asking after, which is where this record's blood pressures are.
    "PT000330": (("S-015", "SEG-01", (20,)),),
}


def the_citations_that_fit(mrn: str, record: Dict[str, Any]) -> int:
    """Put every citation a record's chats are not about on the visit they are, in place.

    The quote follows in the same run, because the recaps are settled afterwards.

    Args:
        mrn: The patient's record number.
        record: Their conversations, corrected in place.

    Returns:
        How many segments were re-pointed.
    """
    moved = 0
    for session_id, segment_id, belongs_to in AS_THE_SEGMENT_SHOULD_CITE.get(mrn) or ():
        for session in record.get("sessions") or []:
            if session.get("session_id") != session_id:
                continue
            for segment in session.get("segments") or []:
                if segment.get("segment_id") != segment_id:
                    continue
                cited = [int(index) for index in segment.get("linked_emr_event_indices") or []]
                if cited != list(belongs_to):
                    segment["linked_emr_event_indices"] = list(belongs_to)
                    moved += 1
    return moved


def the_brief_has_already_decided(patient: Dict[str, Any], session: Dict[str, Any],
                                 segment: Dict[str, Any]) -> bool:
    """Whether the pass that owns the brief has read this quote and decided the other way.

    `let_a_brief_quote_the_visit_it_cites` quotes EV000102's segment from the visit its own topic
    names rather than the visit it cites: the segment is about an obesity, the obesity admission is
    what it quotes, and the routine antiretroviral review beside it is the citation rather than the
    quote that is odd. Requoting from the cited visit here would put an HIV clinic review inside a
    brief about obesity, and that pass would put it back, so the re-pointing is left to whatever
    owns a citation and the quote is left alone.

    Args:
        patient: The patient, read for their record number.
        session: The session the segment sits in.
        segment: The conversation.

    Returns:
        Whether to leave this quote to the brief's own pass.
    """
    return (str(patient.get("mrn_no") or ""), str(session.get("session_id") or ""),
            str(segment.get("segment_id") or "")) in A_BRIEF_QUOTING_PAST_ITS_CITATION


def recaps_settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
                   record: Dict[str, Any]) -> int:
    """Put every recap in a record on the visit it cites, in place.

    Args:
        patient: The patient, read for the planned summaries.
        encounters: Their visits.
        record: Their conversations.

    Returns:
        How many recaps were settled.
    """
    visits = _visits_of(patient, encounters)
    if not visits:
        return 0
    done = the_citations_that_fit(str(patient.get("mrn_no") or ""), record)
    for session in record.get("sessions") or []:
        asked_on = parse_date_offset_days_ago(str(session.get("date_offset") or ""))
        if asked_on is None:
            continue
        for segment in session.get("segments") or []:
            if the_brief_has_already_decided(patient, session, segment):
                continue
            done += settled(segment, asked_on, visits)
    return done


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's recaps."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patients_file)
    emr = read(DATA_DIR / emr_file)
    seeds = read(DATA_DIR / seed_file)
    recaps = people = 0
    for patient in patients:
        mrn = patient["mrn_no"]
        done = recaps_settled(patient, emr.get(mrn) or [], seeds.get(mrn) or {})
        recaps += done
        people += bool(done)
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return {"recaps settled": recaps, "patients": people}


def main() -> None:
    """Let every recap quote the visit it cites, and a visit that had happened."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
