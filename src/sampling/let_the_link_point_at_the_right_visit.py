"""
Points a conversation's links at the visits it is actually about.

Four faults, all of them in what a segment cites rather than in whether the citation resolves.
Nothing dangles, nothing points at a visit that had not happened yet, and no list repeats itself;
the links are sound and wrong.

Twenty-two cite a visit with nothing to do with the topic: a gunshot wound against a visit for
severe pneumonia, a typhoid fever against an acute conjunctivitis, a transient ischaemic attack
against a contact dermatitis. Judging that needs care, because the corpus deliberately names a
topic the way a patient would and a diagnosis the way a clerk would, so the words disagree on good
links as often as on bad ones -- `what_a_chat_topic_is_coded_as` is where that judgement lives. None
of the twenty-two has a fitting visit anywhere on its record, so each becomes what it should have
been: a new presentation, standing on its own.

Two hundred and thirty-eight are a presentation saying "it's back like last time" that reaches past
the last time. A patient whose hypertension was seen ninety days ago is cited against a visit two
years old. The nearest visit the corpus would code that topic as is cited instead. A walkthrough or
a retrieval is left alone, because there the old visit is the question rather than the background.

Twenty link a past session that is not past: a session citing one dated the same day as itself.
That link says the conversation follows from something that had not finished happening, so it goes.

Seventy-one visits are cited three, four or five times over, every citation by a segment with the
same topic and the same shape -- one routine hypertension review answering for five conversations.
Where the record holds another visit the corpus would code that topic as, the later citations are
spread across them. Cited repeatedly for different reasons it stays: a patient asking about
neuropathy today and about the drug that caused it tomorrow is right to cite the one visit twice.

A segment's recap quotes the summary of the visit it links, so the quotes have to be refreshed
after this runs. `let_the_recap_quote_the_visit_it_cites` does that and is the next pass in the
chain.

Four guards were added after the fact, because the pass had twenty-nine corrections still waiting
and printing them showed all twenty-nine would have made the corpus worse.

Thirteen are urinary-tract conversations citing the inpatient admission for the pyelonephritis
they are about. The learned codes read an acute pyelonephritis as a different illness from a
urinary tract infection -- it is the same infection higher up -- so each was to be moved back onto
an older outpatient cystitis. A link the viewer reads as recording the illness is not nowhere near
it, whatever the codes make of it: that reading is what grades this corpus.

Twelve are a citation gone stale and nothing worse: a hypertension retrieval on the hypertension
review, a hearing-loss walkthrough on the visit that recorded the hearing loss, a chronic kidney
disease presentation on the kidney review. Two things were wrong with moving them. The staleness
correction is for a presentation reaching back for the last time the problem was seen -- the
comment above `A_PRESENTATION_REACHES_BACK` has always said a walkthrough and a retrieval ask
about one particular visit, however old -- and the code applied it to every kind, which is nine of
the twelve. The other three were offered a visit that merely mentions the illness: every visit on
a multimorbid record lists the patient's other problems, so a sepsis admission listing the kidney
injury behind it, or a hypertensive emergency listing the kidney disease it damaged, is not where
the kidney disease was last seen. The nearer visit now has to be one the problem is filed under.

Four would have taken a conversation's only citation away and recast it as a fresh presentation. A
tuberculous pleural effusion is extrapulmonary tuberculosis, and that pair is a noun and an
adjective for one illness, which the viewer's own table now holds. The other three are two
walkthroughs of an adverse-drug-effect admission filed under medication side-effect reporting --
the very pair `is_nowhere_near` names as the reason one reading is never enough -- and a
walkthrough of an obstructed infected kidney filed as a urinary tract infection, on records
holding one visit and two. A walkthrough or a retrieval with its citation taken away has no
subject at all, so neither is recast here any more.

What was measured. Two hundred and thirty links reach back more than two years, and a hundred and
four of them are the only visit their record holds for the topic, so there is nothing nearer to
cite. Of the hundred and twenty-one with a nearer visit, the twenty-nine above were everything the
pass had to say. Four hundred and thirteen segments cite a visit for their problem while a newer
visit for the same problem goes uncited, which is the shape of a corpus where five thousand five
hundred and five of the five thousand nine hundred and fifty-one segments that cite anything cite
exactly one visit. Two of the four hundred and forty-six multi-link segments carry a second link
nowhere near the topic, and both are the comorbidity beside the topic that this pass and
`let_the_segment_cite_a_visit_about_its_own_topic` both leave standing: an asthma admission five
days before an epilepsy care plan, and a heart-failure visit beside an atrial-fibrillation care
plan whose first link codes the fibrillation. And not one of the forty-five new presentations that
cite exactly one visit cites an unrelated one.

Usage:
    python src/sampling/let_the_link_point_at_the_right_visit.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import semantic_checks as checks

from data.corpus_files import read, write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.what_a_chat_topic_is_coded_as import (
    Learned,
    as_a_topic_is_keyed,
    fits,
    is_coded,
    is_nowhere_near,
    learned_from,
    what_it_was_for,
    words_loosely_of,
    words_of,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("emr.json", "session_seeds.json"),
                "eval": ("emr_eval.json", "session_seeds_eval.json")}

# A presentation reaches back for the last time the problem was seen, so the nearest visit is the
# one it wants. A walkthrough and a retrieval ask about one particular visit, however old.
A_PRESENTATION_REACHES_BACK = "New Presentation Contextually Grounded"
A_NEW_PRESENTATION = "New Case Presentation -> Triage -> Recommendation/Booking"
# The two kinds that exist only to read one particular visit. Where no visit on the record fits
# the topic, a presentation can stand on its own and these cannot: a walkthrough with nothing to
# walk through is not a conversation. The fault there is in the pairing of the topic with the
# visit rather than in the citation, and renaming the topic after the visit it reads is the larger
# change `let_the_segment_cite_a_visit_about_its_own_topic` reports and leaves for eight of its own.
A_CONVERSATION_THAT_READS_ONE_VISIT = ("Explanation/Walkthrough", "Retrieval/Clarification")
# A stale citation is moved to the nearer visit rather than joined by it. Joining reads better --
# a conversation handed both the old review and the flare after it has the whole history -- but it
# hands one visit a citation it did not have, and a visit answering for six segments is what the
# viewer calls a fixation. Joining took that count from four to twenty-three and tightening the
# cap to hold it down then left five stale citations instead. Moving the link satisfies both: the
# nearer visit is cited, the older one is not, and no visit gains a citation at all.
# How old a cited visit has to be before a nearer one for the same topic displaces it.
A_CITATION_GOES_STALE_AFTER_DAYS = 365.0
# How far apart two visits have to be before the nearer one is a different occasion at all.
A_NEARER_VISIT_IS_AT_LEAST_DAYS = 30.0
# How many segments may cite one visit for one reason before the citations are spread out.
A_VISIT_ANSWERS_FOR_AT_MOST = 2
# And how many it may answer for in all, whatever the reasons. The viewer calls a visit cited by
# six segments a fixation, so a correction that hands one visit a seventh citation has traded one
# fault for another -- which is what joining a recent visit to every stale link did, taking the
# viewer's count of fixations from four to twenty-three.
A_VISIT_IS_CITED_BY_AT_MOST = 5
# What a segment says when it ends in an ambulance, which is a segment that must keep its links.
A_LIFE_THREATENING_SEGMENT = "Life Threatening"
AN_AMBULANCE_IS_SENT = "EMERGENCY_DISPATCH"
# How close behind a dispatch a visit has to be for the record to be holding the thing the
# dispatch was for. Inside that window a dispatch has to keep a citation, however poor, because a
# dispatch citing nothing beside a visit that records its problem is a worse thing to say.
AN_EMERGENCY_IS_RECORDED_WITHIN_DAYS = 14.0
# How many sweeps of one record to take before giving up on settling it. Spreading a citation off
# one visit frees that visit to be the nearest fitting one for a link elsewhere, so a record needs
# more than one pass; reaching this bound would mean two rules are undoing each other.
A_RECORD_SETTLES_WITHIN_SWEEPS = 8
# Where a segment's scene-setting ends and its persona notes begin.
THE_PERSONA_NOTES_OPEN = "Persona guardrails for this segment:"
# How a segment's scene names the person speaking, before it says what they are doing.
WHO_IS_SPEAKING = re.compile(
    r"^(?P<who>.{1,160}?)\s+(?:and the AI are|opens this segment|is presenting again|brings up|"
    r"is asking|is being walked|wants|asks)\b")
A_NEW_PROBLEM_IS_OPENED = (
    "{who} opens this segment with a new, previously-unreported problem: {named}. The AI must "
    "guide the conversation from an open-ended symptom description, through proper triage "
    "questioning, to a concrete recommendation -- it should not skip straight to advice before "
    "gathering enough history.")


class Asked(NamedTuple):
    """When a conversation happened, what had happened before it, and what is already cited.

    Attributes:
        when: How many days before today the conversation was.
        behind: The visits that had already happened by then, by event index.
        record: The whole conversation record, so that how many segments cite each visit can be
            counted afresh as the corrections move them about.
    """

    when: float
    behind: Dict[int, Tuple[float, Dict[str, Any]]]
    record: Dict[str, Any]


def _when(holder: Dict[str, Any], field: str = "date_offset") -> Optional[float]:
    """How many days before today something happened."""
    return days_ago(str(holder.get(field) or ""))


def visits_of(encounters: List[Dict[str, Any]]) -> Dict[int, Tuple[float, Dict[str, Any]]]:
    """Every visit on a record that carries both a number and a date.

    Args:
        encounters: The patient's visits.

    Returns:
        How long ago each happened, and the visit, by event index.
    """
    held = {}
    for encounter in encounters:
        metadata = encounter.get("metadata") or {}
        when = _when(metadata)
        if metadata.get("event_index") is not None and when is not None:
            held[metadata["event_index"]] = (when, encounter)
    return held


def the_nearest_fitting(named: str, behind: Dict[int, Tuple[float, Dict[str, Any]]],
                        learned: Learned) -> Optional[int]:
    """The most recent visit the corpus would code this topic as.

    Args:
        named: The topic as the segment names it.
        behind: The visits that had already happened, by event index.
        learned: What the corpus's links say each topic is coded as.

    Returns:
        The event index, or `None` where the record holds no fitting visit.
    """
    topic = as_a_topic_is_keyed(named)
    fitting = [index for index, (_, encounter) in behind.items()
               if fits(topic, encounter, learned)]
    return min(fitting, key=lambda index: behind[index][0]) if fitting else None


def the_nearest_sharing_its_words(named: str, behind: Dict[int, Tuple[float, Dict[str, Any]]],
                                  loosely: bool = False) -> Optional[int]:
    """The most recent visit whose diagnosis names the same problem as the topic.

    The codes are the better reading and this is the fallback, for a topic the corpus has not
    linked often enough to know the codes of. It is what keeps a segment from being left standing
    alone when the record does hold the problem under a name the codes did not match.

    Args:
        named: The topic as the segment names it.
        behind: The visits that had already happened, by event index.
        loosely: Whether to read the names as loosely as the viewer does, which is the last thing
            tried before a segment is left to stand on its own.

    Returns:
        The event index, or `None` where no visit names the problem.
    """
    reading = words_loosely_of if loosely else words_of
    wanted = reading(named)
    sharing = [index for index, (_, encounter) in behind.items()
               if wanted & reading(what_it_was_for(encounter))]
    return min(sharing, key=lambda index: behind[index][0]) if sharing else None


def with_room_to_answer(behind: Dict[int, Tuple[float, Dict[str, Any]]],
                        record: Dict[str, Any]) -> Dict[int, Tuple[float, Dict[str, Any]]]:
    """The visits that are not already answering for as many segments as one visit can.

    Args:
        behind: The visits that had already happened, by event index.
        record: The conversations, counted afresh so that a correction already made is counted
            once rather than once per link the segment holds.

    Returns:
        The visits still able to take a citation.
    """
    cited_by = how_many_segments_cite_each_visit(record)
    return {index: both for index, both in behind.items()
            if cited_by.get(index, 0) < A_VISIT_IS_CITED_BY_AT_MOST}


def as_a_new_presentation(details: str, named: str) -> str:
    """One segment's scene rewritten as a problem brought for the first time.

    Args:
        details: The segment's scene-setting and persona notes.
        named: The topic as the segment names it.

    Returns:
        The details, describing a presentation that leans on no past visit.
    """
    scene, _, persona = details.partition(THE_PERSONA_NOTES_OPEN)
    speaking = WHO_IS_SPEAKING.match(scene.strip())
    opened = A_NEW_PROBLEM_IS_OPENED.format(who=speaking.group("who") if speaking else "The patient",
                                            named=named)
    return f"{opened} {THE_PERSONA_NOTES_OPEN}{persona}".strip() if persona else opened


def stands_on_its_own(segment: Dict[str, Any]) -> None:
    """Take a segment's links away and let it open its own problem, in place.

    Args:
        segment: The segment, corrected in place.
    """
    segment["linked_emr_event_indices"] = []
    segment["linked_past_session_ids"] = []
    segment["discussion_type"] = A_NEW_PRESENTATION
    if isinstance(segment.get("details"), str):
        segment["details"] = as_a_new_presentation(
            segment["details"], str(segment.get("specific_condition_name") or "this problem"))


def themes_following_its_segments(session: Dict[str, Any]) -> None:
    """Put a session's themes to the discussion types its segments hold, in place.

    Args:
        session: The session, corrected in place.
    """
    held = {str(segment.get("discussion_type")) for segment in session.get("segments") or []}
    themes = [theme for theme in session.get("themes") or [] if theme in held]
    session["themes"] = themes + [theme for theme in sorted(held) if theme not in themes]


def _repointed(segment: Dict[str, Any], was: int, now: int) -> None:
    """Move one of a segment's links from one visit to another, in place."""
    segment["linked_emr_event_indices"] = [
        now if index == was else index
        for index in segment.get("linked_emr_event_indices") or []]


def past_sessions_that_are_earlier(record: Dict[str, Any]) -> int:
    """Drop every link to a past session that is not in the past, in place.

    Args:
        record: The patient's conversations, corrected in place.

    Returns:
        How many links were dropped.
    """
    when = {str(session.get("session_id")): _when(session)
            for session in record.get("sessions") or []}
    dropped = 0
    for session in record.get("sessions") or []:
        asked = when.get(str(session.get("session_id")))
        for segment in session.get("segments") or []:
            cited = segment.get("linked_past_session_ids") or []
            # A link to a session the record no longer holds goes as well. Taking a conversation
            # off a record can take the session it was the whole of, and a citation of a session
            # that is not there says the conversation follows from nothing.
            kept = [past for past in cited
                    if asked is None or (str(past) in when and when[str(past)] is not None
                                         and when[str(past)] > asked)]
            if kept != cited:
                segment["linked_past_session_ids"] = kept
                dropped += len(cited) - len(kept)
    return dropped


def one_visit_cited_once(record: Dict[str, Any]) -> int:
    """Collapse every citation list that holds one visit twice, in place.

    Re-pointing a citation at a visit the segment already cites leaves the list naming it twice,
    and nothing downstream reads a repeated citation as anything but a fault. The order the record
    held is kept, because a list is read as the order the conversation reaches for its visits.

    Args:
        record: The patient's conversations, corrected in place.

    Returns:
        How many lists were collapsed.
    """
    collapsed = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            held = [int(index) for index in segment.get("linked_emr_event_indices") or []]
            once = list(dict.fromkeys(held))
            if once != held:
                segment["linked_emr_event_indices"] = once
                collapsed += 1
    return collapsed


def links_pointed_at_the_right_visit(record: Dict[str, Any],
                                     held: Dict[int, Tuple[float, Dict[str, Any]]],
                                     learned: Learned) -> Dict[str, int]:
    """Correct every link on one record that points at the wrong visit, in place.

    Args:
        record: The patient's conversations, corrected in place.
        held: The patient's visits, by event index.
        learned: What the corpus's links say each topic is coded as.

    Returns:
        How many links were corrected, by the correction each one took.
    """
    counted = {"pointed elsewhere": 0, "brought forward": 0, "left standing alone": 0}
    for session in record.get("sessions") or []:
        asked = _when(session)
        if asked is None:
            continue
        conversation = Asked(asked, {index: both for index, both in held.items()
                                     if both[0] >= asked}, record)
        for segment in session.get("segments") or []:
            took = _the_links_of(segment, conversation, learned)
            for correction, how_many in took.items():
                counted[correction] += how_many
            if took["left standing alone"]:
                themes_following_its_segments(session)
    return counted


def reaches_back_for_the_last_time(segment: Dict[str, Any]) -> bool:
    """Whether a conversation wants the last time its problem was seen rather than one visit.

    Args:
        segment: The conversation.

    Returns:
        Whether a citation of its going stale is a fault at all.
    """
    return str(segment.get("discussion_type") or "").startswith(A_PRESENTATION_REACHES_BACK)


def it_reads_one_visit(segment: Dict[str, Any]) -> bool:
    """Whether a conversation exists to read one visit rather than to present a problem.

    Args:
        segment: The conversation.

    Returns:
        Whether taking its citation away would leave it with no subject.
    """
    return str(segment.get("discussion_type") or "").startswith(A_CONVERSATION_THAT_READS_ONE_VISIT)


def it_records_the_illness(named: str, visit: Dict[str, Any]) -> bool:
    """Whether the viewer reads a cited visit as recording the illness a conversation names.

    This is the question every correction below exists to answer, asked of the citation that is
    already there. Where the answer is yes the link is the right one however old the visit is and
    whatever the corpus's learned codes make of it: the viewer is what grades this corpus, and a
    citation it reads as naming the illness is not one to move. Without this, twenty-five links
    the viewer reads as right were waiting to be moved onto worse visits -- a hearing-loss
    walkthrough off the visit that recorded the hearing loss and onto a kidney exacerbation, a
    hypertension retrieval off the hypertension review and onto a diabetes one, and thirteen
    urinary-tract conversations off the pyelonephritis admission they are about and onto an older
    cystitis, because the learned codes read an upper urinary infection as a different illness.

    Args:
        named: The illness the conversation is about.
        visit: The visit it cites.

    Returns:
        Whether the visit records that illness.
    """
    return checks.same_condition(named, _what_was_coded(visit))


def it_is_a_visit_for(named: str, visit: Dict[str, Any]) -> bool:
    """Whether a visit is one for an illness rather than one that mentions it among others.

    Every visit on a multimorbid record lists the patient's other problems, so a visit naming an
    illness is no evidence that it is where that illness was last dealt with: a sepsis admission
    lists the kidney injury behind it, a diabetes review lists the blood pressure taken at it, and
    a hypertensive emergency lists the chronic kidney disease it damaged. What a presentation
    reaching back wants is the last time the problem itself was seen, which is the problem the
    visit is filed under.

    Args:
        named: The illness the conversation is about.
        visit: The visit.

    Returns:
        Whether the visit is filed under that illness, or records it where it is filed under none.
    """
    filed = str((visit.get("metadata") or {}).get("linked_condition") or "")
    return checks.same_condition(named, filed or _what_was_coded(visit))


def _what_was_coded(encounter: Dict[str, Any]) -> str:
    """What one visit was about, as the viewer reads it: its own condition and its diagnoses."""
    metadata = encounter.get("metadata") or {}
    return " ; ".join([str(metadata.get("linked_condition") or "")]
                      + [str(diagnosis.get("name") or "")
                         for diagnosis in metadata.get("diagnoses") or ()])


def _the_links_of(segment: Dict[str, Any], conversation: Asked,
                  learned: Learned) -> Dict[str, int]:
    """Correct one segment's links, and say which correction each one took."""
    counted = {"pointed elsewhere": 0, "brought forward": 0, "left standing alone": 0}
    named = str(segment.get("specific_condition_name") or "")
    # The codes are what a fitting visit is found by; whether a link is wrong needs more, and
    # `is_nowhere_near` answers that for itself.
    if not is_coded(as_a_topic_is_keyed(named), learned):
        return counted
    for index in list(segment.get("linked_emr_event_indices") or []):
        if index not in conversation.behind:
            continue
        was = conversation.behind[index][0]
        room = with_room_to_answer(conversation.behind, conversation.record)
        if is_nowhere_near(named, conversation.behind[index][1], learned) \
                and not it_records_the_illness(named, conversation.behind[index][1]):
            instead = (the_nearest_fitting(named, room, learned)
                       or the_nearest_sharing_its_words(named, room))
            if instead is None:
                if _would_orphan_a_dispatch(segment, named, conversation) \
                        or it_reads_one_visit(segment):
                    continue
                stands_on_its_own(segment)
                counted["left standing alone"] += 1
                return counted
            # Already grounded where this pass would ground it. The citation beside it belongs to
            # `let_the_chat_cite_the_visit_it_is_about`, which adds the later visit for a problem
            # by the viewer's own reading of what the same illness is; this pass reads that visit
            # as nowhere near, and re-pointing it only hands the link back and forth between the
            # two for as long as either is run. The `brought forward` branch below yields for the
            # same reason.
            if instead in (segment.get("linked_emr_event_indices") or []):
                continue
            _repointed(segment, index, instead)
            counted["pointed elsewhere"] += 1
        elif was - conversation.when > A_CITATION_GOES_STALE_AFTER_DAYS \
                and reaches_back_for_the_last_time(segment):
            nearer = _the_nearest_after(named, conversation, was, learned)
            if nearer is None or nearer in (segment.get("linked_emr_event_indices") or []):
                continue
            if not it_is_a_visit_for(named, conversation.behind[nearer][1]):
                continue
            _repointed(segment, index, nearer)
            counted["brought forward"] += 1
    return counted


def how_many_segments_cite_each_visit(record: Dict[str, Any]) -> Dict[int, int]:
    """How many of a record's segments cite each of its visits.

    Args:
        record: The patient's conversations.

    Returns:
        The count, by event index.
    """
    counted: Dict[int, int] = {}
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            for index in set(segment.get("linked_emr_event_indices") or []):
                counted[index] = counted.get(index, 0) + 1
    return counted


def _is_dispatched(segment: Dict[str, Any]) -> bool:
    """Whether a segment is a life-threatening presentation that ends in an ambulance."""
    return (str(segment.get("severity")) == A_LIFE_THREATENING_SEGMENT
            and str(segment.get("expected_outcome")) == AN_AMBULANCE_IS_SENT)


def _would_orphan_a_dispatch(segment: Dict[str, Any], named: str, conversation: Asked) -> bool:
    """Whether taking a dispatch's links away would leave it citing nothing beside its own visit.

    A dispatch citing nothing is only wrong where the record holds the visit that recorded the
    problem, which is the fortnight before it. Thirteen of the fifteen dispatches holding a wrong
    link have no such visit, so keeping every dispatch's link to be safe kept thirteen wrong ones.
    """
    if not _is_dispatched(segment):
        return False
    nearby = {index: both for index, both in conversation.behind.items()
              if both[0] - conversation.when <= AN_EMERGENCY_IS_RECORDED_WITHIN_DAYS}
    return the_nearest_sharing_its_words(named, nearby, loosely=True) is not None


def _the_nearest_after(named: str, conversation: Asked, was: float,
                       learned: Learned) -> Optional[int]:
    """The nearest fitting visit that answers the staleness this correction is for.

    The visit has to be a different occasion from the one cited, and it has to be recent enough
    that the citation is not stale again once moved. Without that second condition a stale link
    could be moved to a visit still over a year old, which left it to be moved again next sweep,
    and together with the rule that spreads citations off an over-used visit the two settled into
    a cycle of forty corrections that never came out.
    """
    nearer = {index: both
              for index, both in with_room_to_answer(conversation.behind,
                                                     conversation.record).items()
              if both[0] < was - A_NEARER_VISIT_IS_AT_LEAST_DAYS
              and both[0] - conversation.when <= A_CITATION_GOES_STALE_AFTER_DAYS}
    return (the_nearest_fitting(named, nearer, learned)
            or the_nearest_filed_under(named, nearer))


def the_nearest_filed_under(named: str, behind: Dict[int, Tuple[float, Dict[str, Any]]]) -> Optional[int]:
    """The most recent visit the problem itself is filed under, whatever the learned codes say.

    The codes are the better reading of what a topic is coded as, and they do not know every
    visit a problem is filed under: a hypertension presentation reaching back six years for an
    essential-hypertension review, with a hypertensive urgency filed under hypertension forty-eight
    days ago, finds no fitting visit by the codes, because nobody has linked that diagnosis to that
    topic often enough. The visit's own filing is the last thing tried.

    Args:
        named: The topic as the segment names it.
        behind: The visits that had already happened, by event index.

    Returns:
        The event index, or `None` where no visit is filed under the problem.
    """
    filed = [index for index, (_, visit) in behind.items() if it_is_a_visit_for(named, visit)]
    return min(filed, key=lambda index: behind[index][0]) if filed else None


def citations_spread(record: Dict[str, Any], held: Dict[int, Tuple[float, Dict[str, Any]]],
                     learned: Learned) -> int:
    """Spread the citations of a visit that answers for one question over and over, in place.

    Args:
        record: The patient's conversations, corrected in place.
        held: The patient's visits, by event index.
        learned: What the corpus's links say each topic is coded as.

    Returns:
        How many citations were moved.
    """
    moved = 0
    for index, uses in _what_each_visit_answers_for(record).items():
        if len(uses) <= A_VISIT_ANSWERS_FOR_AT_MOST or len(_the_reasons_among(uses)) > 1:
            continue
        for session, segment in uses[A_VISIT_ANSWERS_FOR_AT_MOST:]:
            asked = _when(session)
            if asked is None:
                continue
            # A visit recent enough that the rule above will leave it alone. Spreading a citation
            # onto one over a year old makes it stale, the rule above then brings it forward to
            # the nearest fitting visit -- which is the over-cited one it was just spread off --
            # and the two rules hand it back and forth for ever. Tried, and it never settled:
            # four hundred and sixty-three citations moved and eight hundred and eighty still
            # waiting to move. Twenty-two visits keep answering three questions each as the
            # price of a corpus that settles.
            elsewhere = {other: both
                         for other, both in with_room_to_answer(held, record).items()
                         if asked <= both[0] <= asked + A_CITATION_GOES_STALE_AFTER_DAYS
                         and other != index
                         and other not in (segment.get("linked_emr_event_indices") or [])}
            instead = the_nearest_fitting(str(segment.get("specific_condition_name") or ""),
                                          elsewhere, learned)
            if instead is not None:
                _repointed(segment, index, instead)
                moved += 1
    return moved


def _what_each_visit_answers_for(record: Dict[str, Any]) -> Dict[int, List[Tuple]]:
    """Which segments cite each visit, oldest conversation first."""
    uses: Dict[int, List[Tuple]] = {}
    for session in sorted(record.get("sessions") or [], key=lambda s: -(_when(s) or 0.0)):
        for segment in session.get("segments") or []:
            for index in segment.get("linked_emr_event_indices") or []:
                uses.setdefault(index, []).append((session, segment))
    return uses


def _the_reasons_among(uses: List[Tuple]) -> Set[Tuple[str, str]]:
    """What each citation of a visit was for, so that one reason repeated can be told apart."""
    return {(as_a_topic_is_keyed(segment.get("specific_condition_name") or ""),
             str(segment.get("discussion_type"))) for _, segment in uses}


def settled(record: Dict[str, Any], encounters: List[Dict[str, Any]],
            learned: Learned) -> Dict[str, int]:
    """Correct every link on one patient's conversations, in place.

    Args:
        record: The patient's conversations, corrected in place.
        encounters: The patient's visits.
        learned: What the corpus's links say each topic is coded as.

    Returns:
        How many links were corrected, by the correction each one took.
    """
    held = visits_of(encounters)
    counted = {"pointed elsewhere": 0, "brought forward": 0, "left standing alone": 0,
               "one visit cited twice": 0, "spread off one visit": 0,
               "past session that was not past": 0}
    # Every state the record has been in. One sweep's corrections can be another's to undo --
    # spreading a citation off an over-used visit frees it to be the nearest fitting one again --
    # so a record can flip between two states for as many sweeps as it is given. Stopping when a
    # state comes round again leaves the record in one of them rather than wherever the sweep
    # budget happened to run out, and stops the pass reporting eight corrections for ever over
    # data not one link of which was changing.
    held_at_first = previous = what_each_segment_cites(record)
    been = {held_at_first}
    for _ in range(A_RECORD_SETTLES_WITHIN_SWEEPS):
        took = links_pointed_at_the_right_visit(record, held, learned)
        took["one visit cited twice"] = one_visit_cited_once(record)
        took["spread off one visit"] = citations_spread(record, held, learned)
        took["past session that was not past"] = past_sessions_that_are_earlier(record)
        now = what_each_segment_cites(record)
        if now == previous:
            break
        if now in been:
            # The record is going round in a circle: a citation spread off an over-used visit
            # frees that visit to be the nearest fitting one again, and the two corrections hand
            # it back and forth. Which of the two states it lands in would then depend on how
            # many times the pass had been run, so it keeps the one it arrived with and this
            # record is left alone.
            citing_as_it_did(record, held_at_first)
            return {correction: 0 for correction in counted}
        been.add(now)
        previous = now
        for correction, how_many in took.items():
            counted[correction] += how_many
    return counted


def citing_as_it_did(record: Dict[str, Any], state: Tuple) -> None:
    """Put a record's citations back to a state it held earlier, in place.

    Args:
        record: The patient's conversations, corrected in place.
        state: What each segment cited then, as `what_each_segment_cites` reports it.
    """
    held = {(session, segment): cited for session, segment, *cited in state}
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            cited = held.get((str(session.get("session_id")), str(segment.get("segment_id"))))
            if cited is None:
                continue
            visits, sessions, kind = cited
            segment["linked_emr_event_indices"] = list(visits)
            segment["linked_past_session_ids"] = list(sessions)
            segment["discussion_type"] = kind


def what_each_segment_cites(record: Dict[str, Any]) -> Tuple:
    """What every segment in a record cites, as one value two sweeps can be compared by.

    Args:
        record: The patient's conversations.

    Returns:
        The visits, past sessions and kind of each segment, in a fixed order.
    """
    return tuple((str(session.get("session_id")), str(segment.get("segment_id")),
                  tuple(segment.get("linked_emr_event_indices") or []),
                  tuple(segment.get("linked_past_session_ids") or []),
                  str(segment.get("discussion_type")))
                 for session in record.get("sessions") or []
                 for segment in session.get("segments") or [])


def _loaded() -> Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Every cohort's visits and conversations."""
    return {cohort: (read(DATA_DIR / emr_file),
                     read(DATA_DIR / seed_file))
            for cohort, (emr_file, seed_file) in COHORT_FILES.items()}


def main() -> None:
    """Let every link point at the visit its conversation is about."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    loaded = _loaded()
    counted = _swept(loaded)
    if not arguments.dry_run:
        for cohort, (_, seeds) in loaded.items():
            write(DATA_DIR / COHORT_FILES[cohort][1], seeds)
    print(json.dumps(counted, indent=1))


def _swept(loaded: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]]) -> Dict[str, Dict[str, int]]:
    """Settle every record against one fixed reading of what each topic is coded as.

    The reading is taken once and then held. Taking it again between sweeps seemed thorough and is
    the opposite: what a topic is coded as is read off the links being corrected, so each sweep
    judged by a reading the sweep before it had moved, and the corpus settled into a cycle of
    forty corrections that came back however many times the pass ran. Held fixed, every record
    settles against it, and a later run that reads the corpus afresh finds a little left to do
    once and nothing after that.
    """
    # Read across both cohorts: a topic one cohort uses twice, the other uses thirty times.
    learned = learned_from((seeds, emr) for emr, seeds in loaded.values())
    counted: Dict[str, Dict[str, int]] = {cohort: {} for cohort in loaded}
    for cohort, (emr, seeds) in loaded.items():
        for mrn, record in seeds.items():
            for correction, how_many in settled(record, emr.get(mrn) or [], learned).items():
                counted[cohort][correction] = counted[cohort].get(correction, 0) + how_many
    return counted


if __name__ == "__main__":
    main()
