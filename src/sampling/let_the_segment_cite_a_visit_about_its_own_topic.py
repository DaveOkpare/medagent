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

Twenty-two name a topic the chart has never recorded at all. There is nothing to repoint to, and a
walkthrough that cites nothing walks through nothing, so the conversation takes the name of the
visit it is actually reading: a care plan built on a pyelonephritis admission is a care plan for
the pyelonephritis, whatever it was labelled. The brief names the topic in its opening line and
wherever it comes up again, so the new name goes through it, and the category follows -- read off
whichever one the rest of the corpus files that topic under. A renamed conversation that calls an
ambulance has its dispatch payload recomputed too, because the determinant code, the incident type
and the patient status are all read off the condition.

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
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.corpus_files import write
from data.mpds_protocols import determinant_code, incident_for, patient_status_for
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


def the_category_the_corpus_files_it_under(cohorts: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """Which category each topic is filed under, read off every segment that names it.

    Args:
        cohorts: Each cohort's conversations.

    Returns:
        The commonest category per topic, so a renamed segment is filed where its name belongs.
    """
    counted: Dict[str, Counter] = defaultdict(Counter)
    for seeds in cohorts:
        for record in seeds.values():
            for session in record.get("sessions") or []:
                for segment in session.get("segments") or []:
                    topic = str(segment.get("specific_condition_name") or "")
                    category = str(segment.get("category") or "")
                    if topic and category:
                        counted[topic][category] += 1
    return {topic: held.most_common(1)[0][0] for topic, held in counted.items()}


def the_brief_renamed(segment: Dict[str, Any], was: str, named: str) -> None:
    """Put the new topic through the brief wherever the old one is named, in place.

    Args:
        segment: The segment, whose brief is corrected in place.
        was: The name the brief uses.
        named: The name it should use.
    """
    details = segment.get("details")
    if isinstance(details, str) and was:
        segment["details"] = re.sub(rf"(?<![\w-]){re.escape(was)}(?![\w-])", named, details)


def the_dispatch_payload_rebuilt(segment: Dict[str, Any]) -> None:
    """Recompute a segment's dispatch payload from the condition it now names, in place.

    Args:
        segment: The segment, whose escalation is corrected in place.
    """
    payload = (segment.get("emergency_escalation") or {}).get("expected_dispatch_payload")
    if not isinstance(payload, dict):
        return
    condition = str(segment.get("specific_condition_name") or "")
    severity = str(segment.get("severity") or "")
    payload["mpds_code"] = determinant_code(condition, severity)
    payload["incident_type"] = incident_for(condition).incident_type
    payload["patient_status"] = patient_status_for(condition, severity)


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
                          record: Dict[str, Any],
                          categories: Dict[str, str]) -> Dict[str, int]:
    """Ground one record's conversations in visits about what they discuss, in place.

    Args:
        patient: The patient.
        encounters: Their visits.
        record: Their conversations, corrected in place.
        categories: Which category the corpus files each topic under.

    Returns:
        A count per repair.
    """
    view = checks.build_record(patient, list(encounters), record)
    counted = {"a conversation repointed to a visit about its own topic": 0,
               "a conversation given the name of the visit it reads": 0}
    for segment in the_segments_reading_the_wrong_visit(view):
        written = _as_written(record, segment.label)
        if written is None:
            continue
        about = the_visit_about_its_topic(view, segment)
        if about is not None:
            written["linked_emr_event_indices"] = sorted(
                set(written.get("linked_emr_event_indices") or []) | {about.index})
            counted["a conversation repointed to a visit about its own topic"] += 1
            continue
        named = what_the_cited_visit_is_about(view, segment)
        was = str(written.get("specific_condition_name") or "")
        if named and named != was:
            written["specific_condition_name"] = named
            written["category"] = categories.get(named, written.get("category"))
            the_brief_renamed(written, was, named)
            the_dispatch_payload_rebuilt(written)
            counted["a conversation given the name of the visit it reads"] += 1
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Ground one cohort's conversations."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    categories = the_category_the_corpus_files_it_under(
        [json.loads((DATA_DIR / files[2]).read_text(encoding="utf-8"))
         for files in COHORT_FILES.values()])
    counted: Dict[str, int] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        for name, how_many in the_grounding_settled(
                patient, emr.get(mrn) or [], seeds.get(mrn) or {}, categories).items():
            counted[name] = counted.get(name, 0) + how_many
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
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
