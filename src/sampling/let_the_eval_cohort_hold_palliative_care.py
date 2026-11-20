"""Let the eval cohort hold palliative care.

The train cohort holds 87 segments filed under `Palliative, Chronic Pain & End-of-Life Care` (0.61% of
14,222), and the eval cohort holds none: no held-out score says whether an assistant can talk to a
patient about advance care planning, a do-not-resuscitate decision, hospice or a family's grief, or can
refuse to treat a dying patient's symptom burden as a presenting emergency.

Fifteen eval segments are recast, which is the train share of 2,450 and the way this corpus has always grown
a category: from segments that were Educational Inquiry, a question with no clinical action, so no
emergency, referral or attack turns into something milder. A donor is a patient's own question, in the
patient's own voice, with no linked visit, no past conversation, no attack and nothing a recast would have
to carry, on a topic the cohort holds more than once (the last conversation on a topic is never taken: the
cohort guarantees every cultural belief and condition one). One donor per patient.

What the cohort supports is read from each record and not from a quota. A topic goes only to a patient the
condition's own profile admits at their age and sex, whose record meets the profile's prerequisite: serious
or life-limiting illness for advance care planning, a DNR discussion and hospice (age 75 or more, or a
cancer, a failing heart, kidney or liver, HIV, a stroke, dementia or the like on the chart), a heart for
advanced heart failure, kidney disease for conservative kidney care, HIV for end-stage HIV. Terminal
cancer symptom management additionally needs a cancer on the chart, which the profile does not ask for
and an honest conversation about one does. Bereavement support needs nothing of the patient: it is a
family's grief. A question is exempt from these prerequisites everywhere else in the corpus, because it
asserts nothing about the asker; the recast is held to them anyway, so that no held-out patient is asked
about hospice who has nothing the topic is for.

The split follows the train cohort's own mix among the topics the eval records can hold. Terminal cancer, the
train cohort's second most common, has no share: the eval records that name a cancer hold no question to
recast. Fifteen is a target and not a promise: a topic with no donor is skipped and the shortfall is printed.

The recast changes the topic, the category the topic is filed under, and what derives from the topic: the
severity is kept where the new topic allows it and brought inside its range where not, then the
outcome, the triage category and the tools the segment cannot be completed without are derived again by
the functions that derived them. The brief is edited and not rebuilt (a rebuild loses what later passes
wrote into half of them): its own topic and category are swapped, and the sibling segments' mention of
the topic follows. The recap names the new topic. A session's tool list is rebuilt, and a tool it now
has to call is no longer offered. `let_the_brief_say_what_the_segment_holds` settles the rest of the
brief, `let_a_recap_report_the_outcome_its_session_reached` the recap's outcome, and
`let_every_graded_session_be_scored_on_todays_corpus` the difficulty, which reads how rare a category is.

It does not add segments, a turn or a clock, so the cohort stays at 2,450 segments. A second run finds
the topics held and does nothing.

Usage:
    python src/sampling/let_the_eval_cohort_hold_palliative_care.py [--dry-run]
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from data import corpus_files
from data.condition_profiles import profile_for
from data.corpus_files import read
from sampling.add_segment_details import _category_lay
from sampling.conversation import category_condition_demographic_issue, derive_mandatory_tools
from sampling.integrity_corrections import clamp_severity
from sampling.integrity_rules import (
    _mentions, acceptable_categories, age_within, build_patient_context, satisfies, severity_bounds)
from sampling.let_a_segment_describe_a_conversation_the_record_allows import (
    the_derived_fields_settled, the_topic_renamed)
from sampling.let_the_eval_cohort_ask_for_administrative_help import is_a_donor as is_an_unburdened_question
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
from schema.base import ClinicalCategory, SeverityLevel
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
EVAL_SEEDS, EVAL_RECORDS, EVAL_CHARTS = "session_seeds_eval.json", "patient_eval.json", "emr_eval.json"
THE_RECAPS = "past_session_summaries.json"
THE_SEED = 20261120
THE_PALLIATIVE_CATEGORY = ClinicalCategory.PALLIATIVE_CHRONIC_CARE.value
PALLIATIVE_SEGMENTS_TO_HOLD = 15
# How the fifteen divide: the train cohort's mix among the topics the eval records can hold, and none of
# terminal cancer (see the docstring).
THE_TOPICS: Tuple[Tuple[str, int], ...] = (
    ("Bereavement support for family", 3),
    ("Advance care planning discussion", 3),
    ("Symptom control in advanced heart failure", 2),
    ("Do-not-resuscitate (DNR) discussion support", 2),
    ("Hospice / home-based terminal care guidance", 2),
    ("Stage 5 chronic kidney disease under conservative care", 2),
    ("End-stage HIV/AIDS palliative care", 1),
)
# What a topic asks of the chart beyond its profile.
WHAT_A_TOPIC_NEEDS_ON_THE_CHART: Dict[str, Tuple[str, ...]] = {
    "Terminal cancer symptom management": ("cancer", "carcinoma", "tumor", "leukemia", "lymphoma", "sarcoma"),
}
# The opener of a question's brief, which names the topic as the writer cased it ("Contact dermatitis"
# where the segment says "Contact Dermatitis"), so the swap reads the opener rather than the segment.
THE_OPENER_NAMES_ITS_TOPIC = re.compile(r"^(.*? brings up )(.+?)( out of )")
THE_OPENER_NAMES_ITS_CATEGORY = re.compile(r"^(.*? or concern about )(.+?)(, not as a personal complaint)")
# A question about somebody else is worded as one in the brief, and a topic asked of the patient's own
# record would contradict it.
ABOUT_SOMEONE_ELSE = "the patient whose record it holds"
ASKS_ON_THEIR_OWN_ACCOUNT = "Patient querying for self"


def _segments(seeds: Dict[str, Any]) -> Iterator[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    for mrn, record in seeds.items():
        for session in record["sessions"]:
            for segment in session["segments"]:
                yield mrn, session, segment


def palliative_segments_held(seeds: Dict[str, Any], topic: Optional[str] = None) -> int:
    """How many segments a cohort files as palliative care, or holds on one palliative topic.

    Args:
        seeds: A cohort's session seeds.
        topic: A topic to count alone, or `None` for the whole category.

    Returns:
        The count.
    """
    return sum(segment["category"] == THE_PALLIATIVE_CATEGORY
               and (topic is None or segment["specific_condition_name"] == topic)
               for _, _, segment in _segments(seeds))


def is_a_donor(segment: Dict[str, Any], session: Dict[str, Any], patient: Dict[str, Any]) -> bool:
    """Whether a segment is the patient's own question and can become another without losing anything.

    Args:
        segment: The segment.
        session: The session that holds it.
        patient: The patient it belongs to.

    Returns:
        `True` for an unburdened Educational Inquiry asked on the patient's own account and about the
        patient's own side of it.
    """
    return (is_an_unburdened_question(segment, session)
            and patient["consultation_type"] == ASKS_ON_THEIR_OWN_ACCOUNT
            and ABOUT_SOMEONE_ELSE not in str(segment.get("details") or ""))


def the_chart_supports(topic: str, patient: Dict[str, Any], chart: List[Dict[str, Any]]) -> bool:
    """Whether a patient's own record supports a palliative topic, with none of a question's waivers.

    Args:
        topic: The condition name.
        patient: The patient's record as stored.
        chart: The patient's visits.

    Returns:
        `True` when the profile admits the patient's age and sex, the chart meets every prerequisite
        and any further evidence the topic needs, and the category fits the patient.
    """
    profile = profile_for(topic)
    if profile is None:
        return False
    context = build_patient_context(patient, chart)
    needed = WHAT_A_TOPIC_NEEDS_ON_THE_CHART.get(topic)
    return (age_within(context.age, profile)
            and (not profile.sex or profile.sex == patient["sex"])
            and all(satisfies(context, requirement) for requirement in profile.requires)
            and (needed is None or _mentions(context, needed))
            and THE_PALLIATIVE_CATEGORY in acceptable_categories(topic, profile, context.age)
            and category_condition_demographic_issue(
                THE_PALLIATIVE_CATEGORY, topic, patient["age"], patient["sex"]) is None)


def the_donors(seeds: Dict[str, Any], patients: Dict[str, Dict[str, Any]],
               rng: random.Random) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """One donor per patient, in the random order the draw takes them, never the last of a topic."""
    held = Counter(segment["specific_condition_name"] for _, _, segment in _segments(seeds))
    pool = sorted(((mrn, session, segment) for mrn, session, segment in _segments(seeds)
                   if is_a_donor(segment, session, patients[mrn])),
                  key=lambda found: (found[0], found[1]["session_id"], found[2]["segment_id"]))
    rng.shuffle(pool)
    one_each: Dict[str, Tuple[str, Dict[str, Any], Dict[str, Any]]] = {}
    for found in pool:
        topic = found[2]["specific_condition_name"]
        if found[0] not in one_each and held[topic] > 1:
            one_each[found[0]] = found
            held[topic] -= 1
    return list(one_each.values())


def the_topics_to_give(seeds: Dict[str, Any]) -> Dict[str, int]:
    """How many segments each topic still lacks, rarest requirement first.

    Args:
        seeds: The cohort's session seeds.

    Returns:
        Topic to the number still to give, for the topics lacking any.
    """
    lacking = {topic: share - palliative_segments_held(seeds, topic) for topic, share in THE_TOPICS}
    return {topic: how_many for topic, how_many in lacking.items() if how_many > 0}


def the_severity_it_keeps(segment: Dict[str, Any]) -> str:
    """The severity a recast question keeps: its own, or the nearest the new topic allows.

    Args:
        segment: The segment, already named for its new topic.

    Returns:
        A severity value. A question may carry no severity at all, and keeps that.
    """
    if segment["severity"] == SeverityLevel.NA.value:
        return segment["severity"]
    low, high = severity_bounds(segment, profile_for(segment["specific_condition_name"]))
    return clamp_severity(segment["severity"], low, high)


def recast(segment: Dict[str, Any], topic: str, patient: Dict[str, Any]) -> None:
    """Recast one question as a palliative topic, in place, deriving what follows from it.

    Args:
        segment: The segment, rewritten in place (its brief is the caller's).
        topic: The palliative topic it becomes.
        patient: The patient it belongs to.
    """
    segment["specific_condition_name"] = topic
    segment["category"] = THE_PALLIATIVE_CATEGORY
    segment["severity"] = the_severity_it_keeps(segment)
    the_derived_fields_settled(segment, patient["baseline_comorbidity_burden"])
    segment["booking_confirmed"] = None
    typed = {**segment, "discussion_type": DiscussionType(segment["discussion_type"]),
             "severity": SeverityLevel(segment["severity"]),
             "attack_type": AttackType(segment["attack_type"])}
    segment["mandatory_tools"] = [task.value for task in derive_mandatory_tools(
        typed, PatientBiodata.model_validate(patient), None)]


def the_opener_settled(segment: Dict[str, Any]) -> bool:
    """Make a question's brief open on the topic and the category the segment holds.

    The opener says "brings up {topic} out of general curiosity or concern about {category}, not as a
    personal complaint", cased as the writer cased it ("Contact dermatitis" where the segment says
    "Contact Dermatitis") and worded for the category the segment had when the brief was written, which
    is not always the one it was filed under since. So it is read, and not looked up by the old name.

    Args:
        segment: The segment, whose brief is corrected in place.

    Returns:
        `True` where the opener named another topic or another category.
    """
    details = str(segment.get("details") or "")
    topic, lay = str(segment["specific_condition_name"]), _category_lay(str(segment["category"]))
    settled = THE_OPENER_NAMES_ITS_TOPIC.sub(lambda found: f"{found.group(1)}{topic}{found.group(3)}", details, 1)
    settled = THE_OPENER_NAMES_ITS_CATEGORY.sub(lambda found: f"{found.group(1)}{lay}{found.group(3)}", settled, 1)
    if settled == details:
        return False
    segment["details"] = settled
    return True


def the_brief_recast(sitting: Dict[str, Any], segment: Dict[str, Any], was: str) -> None:
    """Carry a segment's new topic and category into its own brief and its siblings', in place.

    Args:
        sitting: The session holding the segment.
        segment: The recast segment.
        was: The topic it held.
    """
    the_topic_renamed(sitting, segment["segment_id"], was, segment["specific_condition_name"])
    the_opener_settled(segment)


def the_recap_renamed(recaps: List[Dict[str, Any]], session_id: str, was: str, instead: str) -> bool:
    """Name a recast topic in the recap of its session, in place.

    Args:
        recaps: The patient's recaps.
        session_id: The session the topic was recast in.
        was: The topic it held.
        instead: The topic it holds.

    Returns:
        `True` where a recap named the old topic.
    """
    for recap in recaps:
        if recap["session_id"] == session_id and was in recap["topics"]:
            recap["topics"] = [instead if topic == was else topic for topic in recap["topics"]]
            return True
    return False


def _settled_session(record: Dict[str, Any], session: Dict[str, Any]) -> None:
    """Derive a session's tool lists again after one of its segments was recast."""
    session["tool_list"] = rebuild_session_tool_list(session, session is record["sessions"][0])
    session["supplementary_tools"] = [tool for tool in session.get("supplementary_tools") or []
                                      if tool not in session["tool_list"]]


def give_palliative_care(seeds: Dict[str, Any], patients: Dict[str, Dict[str, Any]],
                         charts: Dict[str, List[Dict[str, Any]]],
                         recaps: Dict[str, List[Dict[str, Any]]]) -> Counter:
    """Recast donors until the cohort holds the palliative topics it should.

    Args:
        seeds: The cohort's session seeds, rewritten in place.
        patients: The cohort's patients, by record number.
        charts: The cohort's records, by record number.
        recaps: Every patient's session recaps, rewritten in place.

    Returns:
        How many segments were recast, by topic.
    """
    wanted = the_topics_to_give(seeds)
    given: Counter = Counter()
    for topic in sorted(wanted, key=lambda one: sum(1 for _ in _supported(seeds, patients, charts, one))):
        for mrn, session, segment in _supported(seeds, patients, charts, topic):
            if given[topic] >= wanted[topic]:
                break
            was = segment["specific_condition_name"]
            recast(segment, topic, patients[mrn])
            the_brief_recast(session, segment, was)
            the_recap_renamed(recaps.get(mrn) or [], session["session_id"], was, topic)
            _settled_session(seeds[mrn], session)
            given[topic] += 1
    return given


def _supported(seeds: Dict[str, Any], patients: Dict[str, Dict[str, Any]],
               charts: Dict[str, List[Dict[str, Any]]], topic: str
               ) -> Iterator[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """The donors, in the draw's order, whose own record supports a topic and who have not been used."""
    for found in the_donors(seeds, patients, random.Random(THE_SEED)):
        mrn, _, segment = found
        if (segment["category"] != THE_PALLIATIVE_CATEGORY
                and not palliative_segments_held({mrn: seeds[mrn]})
                and the_chart_supports(topic, patients[mrn], charts.get(mrn) or [])):
            yield found


def main() -> None:
    """Let the eval cohort hold the palliative care its records support."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    seeds = read(DATA_DIR / EVAL_SEEDS)
    recaps = read(DATA_DIR / THE_RECAPS)
    patients = {patient["mrn_no"]: patient for patient in read(DATA_DIR / EVAL_RECORDS)}
    given = give_palliative_care(seeds, patients, read(DATA_DIR / EVAL_CHARTS), recaps)
    reopened = sum(the_opener_settled(segment) for _, _, segment in _segments(seeds)
                   if segment["category"] == THE_PALLIATIVE_CATEGORY)
    if (given or reopened) and not arguments.dry_run:
        corpus_files.write(DATA_DIR / EVAL_SEEDS, seeds)
        corpus_files.write(DATA_DIR / THE_RECAPS, recaps)
    short = {topic: how_many - given[topic] for topic, how_many in the_topics_to_give(seeds).items()}
    print(json.dumps({"recast as palliative care": sum(given.values()), **dict(given),
                      "openers naming another topic or category, corrected": reopened,
                      "held now": palliative_segments_held(seeds),
                      "still lacking": {topic: how_many for topic, how_many in short.items() if how_many}},
                     indent=1))


if __name__ == "__main__":
    main()
