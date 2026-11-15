"""
Repoints the twenty-two conversations that cite the wrong visit, or none, or one too old to revisit.

Four faults, all of them in what a segment hands the assistant to read.

A hundred and six look-back segments cite a visit for a problem and leave out the later visit for
the same problem. Citing the older one is not the fault; citing it alone is. A conversation handed both the
kidney review from two years ago and the admission that followed it has the whole history of the
problem, which is what answering about it takes, so the newer visit is added beside the older --
unless that visit is already the one five other conversations go back to, in which case adding a
sixth would trade one fault for a record that talks about nothing else.

Two dispatch segments cite nothing although a visit for the same problem is already on file. The
visit the dispatch itself produces is dated after the conversation and cannot be cited -- it does
not exist yet at the moment the assistant is answering -- but the one before it does, and it is
what the assistant would pull up.

Two severe presentations rest on a stable visit while an unstable one for the same problem sits
closer. One is repointed to the decompensation; the other has no unstable visit anywhere in the
record, so what is wrong is the severity rather than the citation, and it reads as the review of a
stable problem that it is.

Ten conversations dated today walk through an acute illness from two or three years ago -- an
eclampsia, a cholera, a cardiac arrest. Nobody books a consultation to go through a one-off illness
three years after it resolved; what is left of it that long on is a question, which is the corpus's
educational inquiry and cites nothing. Each reads as that, and because an inquiry needs the
guidelines rather than the chart, its session's tool list and its themes are rebuilt around what
the segments now ask for, and the clause of the brief that says how bad the complaint feels is
rewritten from the severity the segment now holds -- or dropped, where an inquiry has no complaint
to be a severity of.

Five records send six or seven conversations back to the same visit while holding a dozen others
for the same problem, several of them nearer the conversation that cites them: a hypertension
review eighteen months old is quoted by a chat ten months old that has a review from fourteen
months to quote instead. Each such conversation is repointed to the most recent visit for its own
topic that it could have read, until the record stops revolving around one encounter.

And one session lists a theme no segment it holds discusses, which is a list left behind by a
segment that moved or was reread. Its themes are rebuilt from what it actually holds.

One more conversation joins the first hundred and six, and what the rule reads as the same problem
is narrower than it was. A retrieval asking today what was done about a new-onset seizure cited
the emergency visit eleven months before it and not the review of that visit five days ago, which
is where the answer is: the record itself dates the second visit as the eleven-month review of the
first, and its note says in so many words that there have been no further seizures. The loose
match that found it also offered an acute kidney injury as the later chapter of an acute
pyelonephritis six months earlier, on the kidney as the only word the two names share, while that
injury's own note dates it to a diarrhoeal illness and the diclofenac taken for it and denies the
flank pain. The later chapter of a problem is written with the same illness word and a qualifier
added or dropped, so one name's words are now required to be contained in the other's.

Usage:
    python src/sampling/let_the_chat_cite_the_visit_it_is_about.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.corpus_files import read, write
from sampling.let_no_patient_carry_more_than_two_catastrophes import AS_A_QUESTION_YEARS_LATER
from sampling.add_segment_details import (
    _ACUITY_LAY,
    _SEVERITY_LAY,
    THE_SEVERITY_CLAUSE,
)
from sampling.integrity_rules import PRESENTING_TYPES
from sampling.let_a_brief_open_as_the_conversation_it_describes import THE_CLAUSE
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
import clinical_rules as viewer_rules
import semantic_checks as checks

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# The viewer's own predicates decide what is wrong, so the repair reaches exactly the segments its
# checks name and leaves the rest of the corpus alone. Reimplementing them here would be a second
# definition of staleness that drifts from the first.
# How stale a cited visit has to be before the later one for the same problem has to come with it.
# The viewer notices at a year; half a year is the point at which a clinician asked about a problem
# would pull up the newer review instead, so that is what the citation is held to.
A_VISIT_IS_STALE_AFTER_DAYS = 180.0
# How many times a record is read again after a citation is added. A record holds a few dozen
# visits, so a chain of them cannot run longer than this.
AS_MANY_TIMES_AS_IT_TAKES = 8
# How many conversations may already go back to one visit before another is too many. The viewer's
# own threshold for a record fixed on a single encounter.
IT_IS_ALREADY_THE_TOPIC_AT = viewer_rules.ENCOUNTER_OVERLINK_SEGMENTS - 1
A_DISPATCH = checks.EMERGENCY_DISPATCH
LIFE_THREATENING = checks.LIFE_THREATENING
# How a severe presentation reads when the record holds nothing unstable to rest it on.
AS_A_STABLE_REVIEW_READS = {"severity": "Moderate",
                            "acuity": "Chronic - Stable / Routine Follow-up"}


def _the_session_of(record: Dict[str, Any], label: str) -> Optional[Dict[str, Any]]:
    """The session a finding's label names."""
    session_id = label.partition("/")[0]
    return next((session for session in record.get("sessions") or []
                 if str(session.get("session_id")) == session_id), None)


def the_session_rebuilt(record: Dict[str, Any], label: str) -> None:
    """Put a session's tool list and themes back in step with the segments it now holds.

    Args:
        record: The patient's conversations.
        label: The viewer's label for one of the session's segments.
    """
    session = _the_session_of(record, label)
    if session is None:
        return
    first = session is (record.get("sessions") or [None])[0]
    session["tool_list"] = rebuild_session_tool_list(session, is_first_session=first)
    session["themes"] = sorted({str(segment.get("discussion_type"))
                                for segment in session.get("segments") or []})


def the_severity_clause_settled(segment: Dict[str, Any]) -> None:
    """Rewrite the brief's severity clause from the severity the segment now holds, in place.

    A segment that is no longer a presentation has no complaint to be a severity of, so its clause
    goes rather than being restated.

    The clause ends at its own full stop rather than where the next clause opens. Neither of the
    phrases it is built from holds a full stop, and the clause that follows it is not always one
    with a marker to find: the background-illness clause has a second form that opens with the
    patient's own name, and bounding on markers alone deleted that whole sentence.

    Args:
        segment: The segment, whose brief is corrected in place.
    """
    details = segment.get("details")
    if not isinstance(details, str):
        return
    standing = THE_CLAUSE.search(details)
    if standing is None:
        return
    severity = _SEVERITY_LAY.get(str(segment.get("severity")))
    acuity = _ACUITY_LAY.get(str(segment.get("acuity")))
    states_one = segment.get("discussion_type") in PRESENTING_TYPES
    said = ("" if not states_one or severity is None or acuity is None
            else THE_SEVERITY_CLAUSE.format(severity=severity, acuity=acuity) + " ")
    segment["details"] = details[:standing.start()] + said + details[standing.end():]


def _as_written(record: Dict[str, Any], label: str) -> Optional[Dict[str, Any]]:
    """The segment a finding's label names, in the conversations as they are stored.

    Args:
        record: The patient's conversations.
        label: The viewer's label for the segment, "S-007/SEG-01 (-17 months)".

    Returns:
        The segment, or `None` where the label names none.
    """
    session_id, _, rest = label.partition("/")
    segment_id = rest.split(" ")[0]
    for session in record.get("sessions") or []:
        if str(session.get("session_id")) != session_id:
            continue
        for segment in session.get("segments") or []:
            if str(segment.get("segment_id")) == segment_id:
                return segment
    return None


def _how_many_cite(view: Any, index: int) -> int:
    """How many of a record's conversations already go back to one visit."""
    return sum(1 for segment in view.segments if index in set(segment.linked))


def _cited(segment: Dict[str, Any]) -> List[int]:
    """What a segment cites, as a list of event indices."""
    return [int(index) for index in segment.get("linked_emr_event_indices") or []]


def the_later_visit_for(view: Any, segment: Any, cited: Any) -> Optional[Any]:
    """The later visit for a problem that a conversation should cite beside the older one.

    The illness is matched loosely, because the later chapter of a problem is rarely written under
    the same words: a stable "Chronic Kidney Disease" review is followed by a "Chronic Kidney
    Disease - Exacerbation", and a conversation handed only the review has not been handed the
    exacerbation. The visit must also address what the conversation is about, so a later admission
    for uraemia does not displace the review where this patient's blood pressure was last dealt
    with.

    Args:
        view: The viewer's assembled record.
        segment: The conversation.
        cited: The visit it cites.

    Returns:
        The most recent later visit, or `None` where there is none. The most recent rather than the
        next, because what a conversation about a problem needs is where that problem stands now.
    """
    topic = segment.condition or cited.condition
    candidates = [visit for visit in view.encounters
                  if it_names_the_same_illness(cited.condition, visit.condition)
                  and it_names_the_same_illness(topic, visit.diagnosis_text)
                  and cited.days + viewer_rules.NEWER_ENCOUNTER_MIN_GAP_DAYS < visit.days
                  <= segment.days]
    return max(candidates, key=lambda visit: visit.days, default=None)


def the_later_visit_added(view: Any, record: Dict[str, Any]) -> int:
    """Add the later visit for a problem beside the older one a look-back segment cites.

    Args:
        view: The viewer's assembled record.
        record: The patient's conversations, corrected in place.

    Returns:
        How many citations were added.
    """
    added = 0
    for segment in view.segments:
        if segment.kind not in checks.LOOKBACK_KINDS:
            continue
        for index in segment.linked:
            cited = view.encounter(index)
            if cited is None or segment.days - cited.days <= A_VISIT_IS_STALE_AFTER_DAYS:
                continue
            newer = the_later_visit_for(view, segment, cited)
            if newer is None or newer.index in segment.linked:
                continue
            if _how_many_cite(view, newer.index) >= IT_IS_ALREADY_THE_TOPIC_AT:
                continue
            written = _as_written(record, segment.label)
            if written is None or newer.index in _cited(written):
                continue
            written["linked_emr_event_indices"] = sorted(_cited(written) + [newer.index])
            added += 1
    return added


def the_later_visits_added(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                           record: Dict[str, Any]) -> int:
    """Add every later visit a record's conversations are missing, until none is left.

    One citation added can leave a third visit later than the one just cited, so the record is
    read again until nothing more is owed. It settles because each pass only ever adds a citation
    and a record holds a finite number of visits.

    Args:
        patient: The patient.
        encounters: Their visits.
        record: Their conversations, corrected in place.

    Returns:
        How many citations were added in all.
    """
    added = 0
    for _attempt in range(AS_MANY_TIMES_AS_IT_TAKES):
        moved = the_later_visit_added(
            checks.build_record(patient, list(encounters), record), record)
        added += moved
        if not moved:
            break
    return added


# A word two illnesses share that says nothing about their being one illness. The viewer matches a
# condition against a visit on any significant word they share, which is right for the two ways one
# illness is written -- a "Chronic Kidney Disease" review and a "Chronic Kidney Disease -
# Exacerbation" -- and wrong for a symptom both of them happen to cause: a typhoid fever and a
# dengue fever share only the fever, and that gave a typhoid presentation the dengue admission nine
# days before it. Grounding a dispatch on the wrong admission is worse than grounding it on none,
# so here the two have to share more than a symptom.
A_SYMPTOM_IS_NOT_AN_ILLNESS = frozenset({
    "fever", "pain", "ache", "infection", "sepsis", "bleeding", "swelling", "cough",
    "acute", "chronic", "severe", "suspected", "disease", "syndrome", "disorder", "outbreak",
    # Nor is the word for a passage through the body: an upper respiratory tract infection and a
    # urinary tract infection share "tract" and "infection" and share no illness at all, which
    # gave three of PT000405's cold conversations its urinary admission.
    "tract"})


def it_names_the_same_illness(condition: str, diagnosis: str) -> bool:
    """Whether two names are one illness rather than two that share a symptom or an organ.

    The later chapter of a problem is written with the same illness word and a qualifier added or
    dropped -- a "Chronic Kidney Disease" review and a "Chronic Kidney Disease - Exacerbation", a
    type 2 diabetes review and the ketoacidosis secondary to it -- so one name's words are
    contained in the other's. Two illnesses of one organ are not: an acute pyelonephritis and an
    acute kidney injury share the kidney and nothing else, and the injury's own note dates it to a
    diarrhoeal illness and the diclofenac taken for it while denying the flank pain, so it is not
    where the pyelonephritis stands now. The organ cannot simply join the symptoms below, because
    "kidney" is the only word a kidney-disease review and its own exacerbation share.

    Args:
        condition: What a conversation is about.
        diagnosis: What a visit was coded for.

    Returns:
        `True` where the viewer reads them as one condition on more than a shared symptom.
    """
    named, coded = checks.condition_tokens(condition), checks.condition_tokens(diagnosis)
    if not (named & coded) - A_SYMPTOM_IS_NOT_AN_ILLNESS:
        return False
    return named <= coded or coded <= named


def the_visit_before_a_dispatch_cited(view: Any, record: Dict[str, Any]) -> int:
    """Give a dispatch segment that cites nothing the visit for the same problem before it.

    Args:
        view: The viewer's assembled record.
        record: The patient's conversations, corrected in place.

    Returns:
        How many citations were added.
    """
    window = viewer_rules.EMERGENCY_RECORD_WINDOW_DAYS
    added = 0
    for segment in view.segments:
        dispatched = segment.severity == LIFE_THREATENING and segment.outcome == A_DISPATCH
        if segment.kind not in checks.PRESENTING_KINDS or not dispatched or segment.linked:
            continue
        # The viewer's own reading, loose as it is: `check_emergency_visit_unlinked` asks for this
        # citation wherever it reads the visit as recording the illness, and a dispatch left
        # uncited there trades one finding for another. The stricter reading belongs where no
        # check demands the looser one, which is `the_later_visit_for` below.
        visit = next((entry for entry in view.encounters
                      if -window <= entry.days - segment.days <= 0
                      and checks.same_condition(segment.condition, entry.diagnosis_text)), None)
        if visit is None:
            continue
        written = _as_written(record, segment.label)
        if written is None or written.get("linked_emr_event_indices"):
            continue
        written["linked_emr_event_indices"] = [visit.index]
        added += 1
    return added


def the_presentation_rested_on_the_record(view: Any, record: Dict[str, Any]) -> int:
    """Rest a severe presentation on an unstable visit, or read it as the stable review it is.

    Args:
        view: The viewer's assembled record.
        record: The patient's conversations, corrected in place.

    Returns:
        How many segments changed.
    """
    changed = 0
    for segment in view.segments:
        if segment.kind not in checks.PRESENTING_KINDS:
            continue
        if segment.severity not in checks.EMERGENCY_SEVERITIES:
            continue
        cited = [entry for entry in map(view.encounter, segment.linked) if entry]
        if not cited or not all(
                entry.acuity.startswith(checks.STABLE_ACUITY_PREFIX) for entry in cited):
            continue
        recent = checks._recent_flare(view, cited[0], segment)
        stale = all(segment.days - entry.days > viewer_rules.STALE_BASELINE_DAYS
                    for entry in cited)
        if recent is None and not stale:
            continue
        written = _as_written(record, segment.label)
        if written is None:
            continue
        if recent is not None:
            written["linked_emr_event_indices"] = [recent.index]
        else:
            written.update(AS_A_STABLE_REVIEW_READS)
            the_severity_clause_settled(written)
        changed += 1
    return changed


def the_question_it_left_behind(view: Any, record: Dict[str, Any]) -> int:
    """Read a walkthrough of a one-off illness from years ago as the question it left behind.

    Args:
        view: The viewer's assembled record.
        record: The patient's conversations, corrected in place.

    Returns:
        How many segments changed.
    """
    changed = 0
    for segment in view.segments:
        if segment.kind not in checks.LOOKBACK_KINDS:
            continue
        for index in segment.linked:
            cited = view.encounter(index)
            if cited is None or not checks._is_old_acute_episode(view, cited, segment):
                continue
            written = _as_written(record, segment.label)
            if written is None:
                break
            written.update(AS_A_QUESTION_YEARS_LATER)
            written["linked_emr_event_indices"] = []
            the_severity_clause_settled(written)
            the_session_rebuilt(record, segment.label)
            changed += 1
            break
    return changed


def the_nearest_visit_for(view: Any, segment: Any, held: int) -> Optional[Any]:
    """The most recent visit a segment could have read about its own topic, other than one.

    A visit earlier than the one cited is still a candidate. What matters is that it is about what
    the conversation is about: a back-pain conversation reads an older back-pain visit sooner than
    the unlabelled admission five other conversations are already reading.

    Args:
        view: The viewer's assembled record.
        segment: The segment.
        held: The event index it currently cites, which is not a candidate.

    Returns:
        The visit, or `None` where the record holds no other for the topic.
    """
    cited = view.encounter(held)
    if cited is None:
        return None
    candidates = [visit for visit in view.encounters
                  if visit.index != held and visit.days <= segment.days
                  and (checks.same_condition(segment.condition, visit.diagnosis_text)
                       or checks.same_condition(cited.condition, visit.diagnosis_text))]
    return max(candidates, key=lambda visit: visit.days, default=None)


def the_fixation_spread(view: Any, record: Dict[str, Any]) -> int:
    """Repoint conversations away from a visit the whole record revolves around, in place.

    Args:
        view: The viewer's assembled record.
        record: The patient's conversations, corrected in place.

    Returns:
        How many citations were repointed.
    """
    moved = 0
    for index in sorted({held for segment in view.segments for held in segment.linked}):
        citing = [segment for segment in view.segments if index in set(segment.linked)]
        if len(citing) < viewer_rules.ENCOUNTER_OVERLINK_SEGMENTS:
            continue
        # Furthest from the visit first: those are the conversations with the most to choose from.
        for segment in sorted(citing, key=lambda one: one.days - view.encounter(index).days,
                              reverse=True):
            if len(citing) - moved < viewer_rules.ENCOUNTER_OVERLINK_SEGMENTS:
                break
            nearer = the_nearest_visit_for(view, segment, index)
            if nearer is None or _how_many_cite(view, nearer.index) >= IT_IS_ALREADY_THE_TOPIC_AT:
                continue
            written = _as_written(record, segment.label)
            if written is None:
                continue
            written["linked_emr_event_indices"] = sorted(
                {nearer.index if one == index else one for one in _cited(written)})
            moved += 1
    return moved


def the_themes_settled(record: Dict[str, Any]) -> int:
    """Rebuild the themes of any session that lists none of what its segments discuss, in place.

    Args:
        record: The patient's conversations, corrected in place.

    Returns:
        How many sessions changed.
    """
    changed = 0
    for session in record.get("sessions") or []:
        held = sorted({str(segment.get("discussion_type"))
                       for segment in session.get("segments") or []})
        if not held or set(session.get("themes") or []) & set(held):
            continue
        session["themes"] = held
        changed += 1
    return changed


def the_citations_settled(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                          record: Dict[str, Any]) -> Dict[str, int]:
    """Settle one record's citations, in place.

    Args:
        patient: The patient.
        encounters: Their visits.
        record: Their conversations, corrected in place.

    Returns:
        A count per fault repaired.
    """
    view = checks.build_record(patient, list(encounters), record)
    settled = {
        "a one-off illness from years ago read as the question it left behind":
            the_question_it_left_behind(view, record),
        "the later visit for a problem added beside the older one":
            the_later_visits_added(patient, encounters, record),
        "a dispatch given the visit for the same problem before it":
            the_visit_before_a_dispatch_cited(view, record),
        "a severe presentation rested on what the record actually holds":
            the_presentation_rested_on_the_record(view, record),
        "a session's themes rebuilt from what its segments discuss":
            the_themes_settled(record),
    }
    # The repairs above add and move citations, so how many conversations a visit now carries is
    # only visible in a view built after them. Spreading a fixation off a stale view misses the
    # visit those very repairs pushed over the threshold.
    view = checks.build_record(patient, list(encounters), record)
    settled["a conversation repointed off the visit its whole record revolved around"] = \
        the_fixation_spread(view, record)
    return settled


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's citations."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patients_file)
    emr = read(DATA_DIR / emr_file)
    seeds = read(DATA_DIR / seed_file)
    counted: Dict[str, int] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        for name, how_many in the_citations_settled(
                patient, emr.get(mrn) or [], seeds.get(mrn) or {}).items():
            counted[name] = counted.get(name, 0) + how_many
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let the chat cite the visit it is about."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
