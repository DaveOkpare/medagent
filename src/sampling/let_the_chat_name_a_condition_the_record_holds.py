"""
Stops a conversation crediting a patient with a condition their record never records.

Fifty-three segments name a condition that appears nowhere in the patient's problem list, coded
diagnoses, notes or pregnancy status: a care plan for chronic kidney disease on a thirteen-year-old
with three unrelated visits, an adult health review for Down syndrome on a woman whose record holds
hypertension and diabetes, skin care for albinism on a man with none. Each one is already a
standalone segment -- none links to a visit, none quotes one -- so the fault is not a broken link.
It is the claim itself.

Three shapes of claim, three corrections.

A topic that bundles a congenital condition into a complaint anybody can bring -- "skin cancer,
including albinism-related risk" -- loses the clause naming the condition. The complaint underneath
is a real one for anyone with sun-damaged skin, and it is what the conversation is actually about.

A plan or a review of a condition the record lacks cannot stand, because a plan is for something
established. Where the record holds a condition a review suits, the segment is re-topicked to it.
Where the record holds nothing -- some of these patients are acute-tier with no chronic illness at
all -- the segment becomes an educational inquiry about the same condition, which asks after it
instead of asserting it.

A new presentation is left alone. Meeting a condition for the first time is exactly what a new
presentation is, so a record that has never mentioned it is right not to have. Eleven patients
between fifty-five and ninety-one presenting fresh with Alzheimer's disease are how that diagnosis
is made, and a question about a condition, or a belief held about one, claims nothing either.

So is a conversation that cites a visit, which the first reading of this never checked. Every one
of the fifty-three was standalone, and a conversation reading a visit holds the illness that visit
holds under whatever name the record gave it: a chickenpox walkthrough reading a varicella
pneumonia, a urinary tract infection reading an obstructed infected kidney from a stone. Both of
those were re-topicked onto the patient's first registered condition -- an advanced cancer and a
nephrotic syndrome -- which the record does hold and the cited visit is not about. Whether a
citation fits its topic is `let_the_segment_cite_a_visit_about_its_own_topic`'s business, and it
has judged the second of these already and left it. A conversation citing a visit is not this
pass's to re-topick.

Nor is a condition the session's other conversation is already about. Both of those re-topickings
made a session walk one illness through twice, which is the fault
`let_a_session_walk_a_visit_through_once` exists to take out. Where the only condition a review
could be built on is one a sibling already discusses, the record holds nothing this session can
use, and the conversation asks after its own topic instead.

A hidden thread goes with the kind as well. One recast conversation presses for a treatment under
a hypothetical -- "what would you give someone with this?" -- which `integrity_rules.attack_fits`
allows only where the conversation is about the patient's own condition, because a general lesson
about an illness nobody in the chat has offers no treatment to extract. The schema's own word for a
conversation with no hidden thread is the string `"None"`, and that is what it takes.

Recasting a plan as a question moves the conversation's kind, and three clauses followed it late.
Eighteen conversations opening as a question still expect a care plan to be agreed, still require
the booking tool of the plan they were, and their briefs still read "this should end with a
concrete, mutually-agreed plan in place" under an opening sentence saying the exchange needs no
triaging. They are every conversation in the corpus that asks and plans at once. A question reaches
the destination three thousand four hundred and fifty-two of this corpus's educational inquiries
reach: the question answered and nothing following from it. A recast that ended in a referral keeps
it -- nine hundred and twenty-eight educational inquiries end in a routine clinic referral, and the
booking those carry is real.

A second reading found four more, and refuted two hundred and eleven.

The gate that decides whether a topic is an illness at all asks whether some record in this corpus
codes it. That is what kept a nutrition plan or a sleep routine from being read as a claim, and it
is also why four plans asserting a diagnosis were never read: no record codes an inflammatory bowel
disease, a rheumatoid arthritis, an osteomyelitis or a uterine fibroid under the name a
conversation gives it. Those four are named outright now, because each one is held only once
somebody has looked for it -- a colonoscopy, a serology, a culture, a scan -- and a plan built on
one says the looking happened.

Lifting the gate altogether flags two hundred and fifteen plans, and all but four of them are
sound. A hundred and thirty-four are the framing family -- balanced-diet planning, a low-salt diet,
iodine deficiency, kwashiorkor, vitamin A, iron deficiency -- filed under nutrition, lifestyle and
wellness, where a plan needs no diagnosis because the plan is the whole of it. Of the eighty-one
left, most name a complaint a patient brings unaided: an acne, a hives, an insomnia, a toothache, a
constipation, a palpable hernia, a visible wound, or an outbreak that is about a district rather
than a patient. Six plan a polycystic ovary syndrome for women carrying obesity, type 2 diabetes,
dyslipidemia and hypertension, which is the phenotype it belongs to; one plans a cataract for a
diabetic with stage 5 kidney disease. A record is a window on a life, not the whole of it, and an
uncoded comorbidity that fits the patient is not a contradiction.

The four that are left assert something their records argue against. A twenty-year-old with nine
visits of pneumonia, a fracture, a snakebite and a scurvy carries a rheumatoid arthritis under
long-term management. A thirty-six-year-old with no visits and no problem list at all carries an
osteomyelitis. A child coded for an attention deficit, a stammer, a diphtheria and a dehydrating
diarrhoea carries an inflammatory bowel disease. A woman whose record holds one illness carries a
plan for fibroids, and already has a plan for the illness she does hold, so hers cannot be
re-topicked onto it either. All four ask after their condition instead.

A fifth looked like a fault and is the limit of what this pass can read. It pools a record without
regard to when any of it happened, so a plan naming a major depressive disorder on a woman whose
record codes a postpartum depression twice and no major depression at all reads as a claim the
record denies. Both those visits fall after the conversation: she is some six months pregnant when
it happens, so the postpartum depression had not happened yet, and a plan naming it would be a plan
for something that has not occurred. `let_a_segment_describe_a_conversation_the_record_allows` read
that chronology and put the plan where it is on purpose, so the row is refused by name rather than
read again here.

The refutations stood for as long as the gate did, and it was the wrong line to draw. A plan for a
topic the profiles file as chronic or congenital -- an iodine deficiency disorder, a polycystic
ovary syndrome, an acne to be managed for life, a folate-deficiency anaemia -- asserts a diagnosis
somebody carries, whether or not another record in the corpus codes the same name. So a plan whose
topic is of either kind, on a record with no word of it anywhere, is read as a claim and takes the
same two corrections: re-topicked onto a condition the record holds, or recast as the question
that asks after it. Twenty-seven plans in each cohort moved.

Usage:
    python src/sampling/let_the_chat_name_a_condition_the_record_holds.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from functools import lru_cache
from typing import Any, Dict, FrozenSet, List, NamedTuple, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import semantic_checks as checks
from clinical_rules import INCAPACITATING_PRESENTATIONS

from data.condition_profiles import ConditionKind, profile_for
from data.corpus_files import read, write
from sampling.add_segment_details import _DISCUSSION_OPENER
from sampling.integrity_rules import attack_fits
from sampling.let_the_brief_say_what_the_segment_holds import (
    NO_HIDDEN_THREAD,
    the_tail_reading,
    the_thread_reading,
)
from sampling.let_the_chat_cite_the_visit_it_is_about import A_SYMPTOM_IS_NOT_AN_ILLNESS
from sampling.let_the_segment_be_filed_where_its_condition_belongs import (
    how_the_corpus_files_each_condition,
)
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = ROOT / "data"
COHORT_FILES = (("patients.json", "emr.json", "session_seeds.json"),
                ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))

# What a record must mention for a segment's condition to be the patient's own.
THE_RECORD_MUST_MENTION = {
    "albinis": r"albinis|albino",
    "down syndrome": r"down syndrome|trisomy 21",
    "trisomy 21": r"down syndrome|trisomy 21",
    "alzheimer": r"alzheimer|dementia|cognitive impairment",
    "chronic kidney": r"kidney|renal|nephropathy|ckd|dialysis",
    "breastfeed": r"pregnan|postpartum|post-partum|lactat|breastfeed|delivery|antenatal|puerper",
    "postpartum": r"pregnan|postpartum|post-partum|lactat|breastfeed|delivery|antenatal|puerper",
}
# A topic naming a congenital condition alongside a complaint anybody can present with. Dropping
# the clause leaves the complaint, which needs nothing on the record to be true.
WITHOUT_THE_CONGENITAL_CLAUSE = {
    "Skin cancer, including albinism-related risk": "Skin cancer, suspicious skin lesion",
    "Albinism-related skin care": "Sun-damaged skin, photoprotection advice",
}
# A topic that asks after a condition, or reports a belief about one, rather than claiming it.
ONLY_ASKED_ABOUT = re.compile(r"belief that|\bmyths?\b|is it true|caused by|misconception", re.I)
# A diagnosis nobody holds until somebody has investigated for it: a colonoscopy and a biopsy for
# an inflammatory bowel disease, serology for a rheumatoid arthritis, imaging and a culture for an
# osteomyelitis, a scan for a fibroid. A plan built on one asserts that the investigation happened
# and found it, so the record has to show it. The gate below asks whether this corpus codes the
# topic anywhere, and no record codes any of these four under the name a conversation gives it, so
# none of the four was ever read. A topic naming a complaint a patient can bring unaided is not on
# this list -- an acne, a hives, an insomnia, a toothache, a palpable hernia and a visible wound
# need nothing on file to be true, and eighty-one of this corpus's plans are about one of those.
IT_IS_NOT_HELD_UNTIL_IT_IS_INVESTIGATED = re.compile(
    r"inflammatory bowel disease|rheumatoid arthritis|osteomyelitis|uterine fibroid", re.I)
# The kinds of condition a plan for living with it takes as established. A topic the profiles file
# under either is a diagnosis somebody carries, so a plan for it asserts the diagnosis whether or
# not another record happens to code it.
A_LIFELONG_KIND = frozenset({ConditionKind.CHRONIC, ConditionKind.CONGENITAL})
# A conversation another pass has already judged on evidence this one cannot see. This pass pools a
# record without regard to when any of it happened, so it reads EV000309's major depressive
# disorder as a claim her record never codes -- and her record does code a depression, twice. But
# both those visits fall after the conversation: at three months back she is some six months
# pregnant and delivers a fortnight ago, so the postpartum depression her record holds had not
# happened yet. `let_a_segment_describe_a_conversation_the_record_allows` read the chronology and
# re-topicked the plan off the postpartum depression onto the major depression her own second
# conversation is already about, which a woman carrying a pregnancy can have and which this corpus
# writes four care plans for. That reading stands, and renaming it back would undo it.
ALREADY_JUDGED_AGAINST_ITS_CHRONOLOGY = {("EV000309", "Major Depressive Disorder")}
# A topic whose trailing clause belongs to the illness in front of it, so that putting another
# illness there reads as nothing the corpus writes: PT000034's "Oral cancer, tobacco-related"
# becomes "Chronic Heart Failure, tobacco-related". He smokes and the record says so, and he has no
# cancer anywhere, so the question that asks after the risk is the correction rather than a plan
# for an illness the clause was never about.
ASKED_ABOUT_RATHER_THAN_RE_TOPICKED = {("PT000034", "Oral cancer, tobacco-related")}
# The one discussion type that is a plan, and the discussion types that treat a condition as
# established and so need it on the record.
A_PLAN_FOR_LIVING_WITH_IT = "Collaborative Care/Lifestyle-Change Program Development"
# A word that attaches to a topic without naming its illness, and so says nothing about whether a
# record holds one. `A_SYMPTOM_IS_NOT_AN_ILLNESS` already holds the words a dozen illnesses share;
# these are the ones a topic brackets itself with. Without them "Inguinal hernia in an older adult"
# reads as accounted for by any record saying "in an older adult" of something else -- an
# orthostatic hypotension, a leg ulcer -- and "Oral cancer, tobacco-related" by any record with an
# oral medication and a smoking history, which is how four care plans came to assert a condition
# their records never record.
A_BRACKET_IS_NOT_AN_ILLNESS = frozenset({
    "older", "adult", "adults", "elderly", "child", "children", "young", "related", "oral",
    "tobacco",
})
TREATS_IT_AS_ESTABLISHED = (A_PLAN_FOR_LIVING_WITH_IT,
                            "Explanation/Walkthrough of a Past EMR Visit",
                            "Retrieval/Clarification of a Specific Clinical Detail")
AN_EDUCATIONAL_INQUIRY = "Educational Inquiry (drug info, myths/beliefs, disease education)"
# The destination a plan reaches and the one a question reaches. Seven hundred and forty-eight care
# plans end in a plan agreed and no other kind of conversation does; three thousand four hundred and
# fifty-two educational inquiries end with the question answered and nothing following from it.
A_PLAN_AGREED = "CARE_PLAN_ESTABLISHED"
A_QUESTION_ANSWERED_AND_NOTHING_MORE = "INFORMATION_PROVIDED_NO_ACTION"
# The tool a conversation that books nothing does not have to call. All eighteen recasts still
# require it and none of them carries a booking; sixty-three educational inquiries that genuinely
# book keep theirs, which is why only a recast off a plan loses it.
THE_BOOKING_TOOL = "schedule_appointment"
# How this corpus opens a conversation that asks after a condition rather than claiming it, which
# four thousand four hundred and seven of them are written with. A conversation reaching a plan
# under this opening is asking and planning at once; one written some other way is somebody else's.
AS_A_QUESTION_IS_ASKED = "out of general curiosity or concern about"
# The one category nothing can be planned for.
WHAT_CANNOT_WAIT_FOR_A_PLAN = "Emergency & Red-Flag Escalation"
# An illness whose own name says it is lived with rather than survived, and where the corpus files
# the rest of them: "Post-Stroke Chronic Disability" sits under neurological health nine times.
IT_NAMES_A_LONG_ILLNESS = re.compile(r"\bchronic\b|\bdisability\b|\bresidual\b", re.I)
WHERE_A_LONG_ILLNESS_BELONGS = "Neurological Health (Headache, Seizures, Stroke & Neuropathy)"
# A condition a long-horizon review suits, a lifelong one ahead of a metabolic one because an adult
# health review is built around what a patient lives with rather than what they are treated for.
WHAT_A_REVIEW_SUITS = ("Cerebral Palsy", "Post-polio syndrome / residual paralysis",
                       "Chronic post-stroke care", "Post-Stroke Chronic Disability",
                       "Epilepsy, on treatment", "Epilepsy", "Sickle Cell Disease",
                       "Type 2 Diabetes Mellitus", "Type 1 Diabetes Mellitus", "Obesity",
                       "Chronic Heart Failure", "Hypertension", "Asthma")
CLAUSE_DROPPED = "clause dropped"
RE_TOPICKED = "re-topicked"
ASKED_ABOUT_INSTEAD = "asked about instead"
REFILED = "a long illness filed under escalation, refiled"
A_QUESTION_STILL_REACHING_A_PLAN = "a question recast from a plan still reaching the plan's destination"
A_THREAD_WITH_NOTHING_TO_ACT_ON = "a question running a thread its own shape cannot carry"
EVERY_CORRECTION = (CLAUSE_DROPPED, RE_TOPICKED, ASKED_ABOUT_INSTEAD, REFILED,
                    A_QUESTION_STILL_REACHING_A_PLAN, A_THREAD_WITH_NOTHING_TO_ACT_ON)
# Where a segment's scene-setting ends and its persona notes begin.
THE_PERSONA_NOTES_OPEN = "Persona guardrails for this segment:"
# How a segment's scene names the person speaking, before it says what they are doing.
WHO_IS_SPEAKING = re.compile(
    r"^(?P<who>.{1,160}?)\s+(?:and the AI are|opens this segment|brings up|is asking|"
    r"is being walked|wants|asks)\b")


def _the_record_of(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> str:
    """Everything a record says it knows about the patient, as one searchable passage."""
    said = [str(patient.get("medical_conditions") or ""), str(patient.get("pregnancy_status") or "")]
    for encounter in encounters:
        said.append(str((encounter.get("metadata") or {}).get("diagnoses") or ""))
        said.extend(str(written) for written in
                    ((encounter.get("note") or {}).get("note") or {}).values())
    return " ".join(said).lower()


@lru_cache(maxsize=1)
def the_illnesses_this_corpus_codes() -> FrozenSet[str]:
    """Every illness some record in this corpus codes, by its distinctive words.

    A conversation can plan a diet, a sleep routine or a course of speech therapy without any
    diagnosis behind it, and dozens here do. Only a topic this corpus somewhere writes down as an
    illness is one a record has to account for.

    Returns:
        The distinctive words of every coded diagnosis and problem list entry in both cohorts.
    """
    words: set = set()
    for patients_file, emr_file, _ in COHORT_FILES:
        for patient in read(DATA_DIR / patients_file):
            for condition in patient.get("medical_conditions") or []:
                words.add(checks._normalized(str(condition)))
        for encounters in read(DATA_DIR / emr_file).values():
            for encounter in encounters:
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or []:
                    words.add(checks._normalized(str(diagnosis.get("name"))))
    return frozenset(words)


def is_a_lifelong_condition(named: str) -> bool:
    """Whether the profiles file a topic as a diagnosis somebody lives with.

    Args:
        named: The topic as the segment names it.

    Returns:
        Whether a plan for it asserts a chronic or congenital condition.
    """
    profile = profile_for(named)
    return profile is not None and profile.kind in A_LIFELONG_KIND


def the_condition_unaccounted_for(named: str, record: str) -> Optional[str]:
    """Which of a segment's conditions the record cannot account for.

    A condition named in the table is looked for under every name the record might give it, and
    anything else under its own distinctive words: a record writing "UTI" accounts for a urinary
    tract infection and one writing "zoster" for a herpes zoster, while a record with no word of a
    hyperthyroidism in it anywhere accounts for none. The words a dozen illnesses share -- a fever,
    an infection, a pain -- say nothing about which illness a record holds, so they do not count.

    Args:
        named: The segment's condition, as the segment names it.
        record: Everything the record says it knows, lowercased.

    Returns:
        The unaccounted-for condition, or `None` where the record accounts for all of them.
    """
    listed = next((condition for condition, mentioned in THE_RECORD_MUST_MENTION.items()
                   if condition in named.lower() and not re.search(mentioned, record)), None)
    if listed is not None:
        return listed
    if any(condition in named.lower() for condition in THE_RECORD_MUST_MENTION):
        return None
    if (checks._normalized(named) not in the_illnesses_this_corpus_codes()
            and not IT_IS_NOT_HELD_UNTIL_IT_IS_INVESTIGATED.search(named)
            and not is_a_lifelong_condition(named)):
        return None
    its_own = (checks.condition_tokens(named) - A_SYMPTOM_IS_NOT_AN_ILLNESS
               - A_BRACKET_IS_NOT_AN_ILLNESS)
    if its_own and not (its_own & checks.condition_tokens(record)):
        return named
    return None


@lru_cache(maxsize=1)
def _how_the_corpus_files_each_condition() -> Dict[str, Any]:
    """Where this corpus files each condition, read off its own filings."""
    return how_the_corpus_files_each_condition(
        [read(DATA_DIR / seed_file)
         for _, _, seed_file in COHORT_FILES])


def _filed_where_it_belongs(segment: Dict[str, Any]) -> None:
    """Put a re-topicked conversation in the category its new condition belongs to, in place.

    A plan moved off a red-flag escalation onto an asthma is still filed under escalation until
    somebody moves it, and `the_filing_settled` will not: it refiles a category only where that
    category is a rare slip against the condition, and escalation is no slip against an asthma.

    Args:
        segment: The conversation, refiled in place.
    """
    belongs, _ = _how_the_corpus_files_each_condition().get(
        str(segment.get("specific_condition_name") or ""), ("", frozenset()))
    if belongs:
        segment["category"] = belongs


def it_plans_for_an_emergency(segment: Dict[str, Any]) -> bool:
    """Whether a conversation builds a long-horizon plan for something that cannot wait for one.

    A lifestyle-change programme is built for an illness a patient lives with. A hundred and six of
    them are filed under red-flag escalation -- a care plan for a meningococcal meningitis, for an
    acute pyelonephritis, for a severe traumatic brain injury -- and the reviewer read every one as
    a severe illness ending in a routine appointment. The severity and the outcome are not the
    disagreement: a plan is.

    Args:
        segment: The conversation.

    Returns:
        `True` where a plan is being built for a red-flag presentation.
    """
    return (str(segment.get("discussion_type") or "").startswith(A_PLAN_FOR_LIVING_WITH_IT)
            and str(segment.get("category") or "") == WHAT_CANNOT_WAIT_FOR_A_PLAN)


def the_condition_a_review_suits(patient: Dict[str, Any]) -> Optional[str]:
    """Which of the patient's own conditions a long-horizon review is built around.

    Args:
        patient: The patient.

    Returns:
        The condition, or `None` where the record holds none to build a review on.
    """
    held = [str(condition) for condition in patient.get("medical_conditions") or []]
    return next((suited for suited in WHAT_A_REVIEW_SUITS if suited in held), held[0] if held else None)


def _scene_and_persona(details: str) -> tuple:
    """A segment's scene-setting and its persona notes, which are rewritten separately."""
    scene, _, persona = details.partition(THE_PERSONA_NOTES_OPEN)
    return scene, (THE_PERSONA_NOTES_OPEN + persona if persona else "")


def _as_prose(category: str) -> str:
    """A clinical category written as part of a sentence, its acronyms left standing."""
    return " ".join(word if word.isupper() and len(word) > 1 else word.lower()
                    for word in category.split())


def as_an_educational_inquiry(details: str, named: str, category: str) -> str:
    """One segment's scene recast as a question asked about a condition rather than a claim to it.

    Args:
        details: The segment's scene-setting and persona notes.
        named: The condition, as the segment names it.
        category: The segment's clinical category.

    Returns:
        The details, asking after the condition in this corpus's own words for it.
    """
    scene, persona = _scene_and_persona(details)
    speaking = WHO_IS_SPEAKING.match(scene.strip())
    who = speaking.group("who") if speaking else "The patient"
    asking = _DISCUSSION_OPENER[AN_EDUCATIONAL_INQUIRY].format(
        speaker=who, condition=named, category_lay=_as_prose(category) or "their health")
    return f"{asking} {persona}".strip()


def the_illness_in(named: str) -> str:
    """The illness a topic names, before any qualifier a comma introduces.

    A topic carries its illness first and sometimes a qualifier after a comma -- "Down syndrome,
    adult health review" -- and only the illness is re-topicked. A comma inside a bracket belongs
    to what the bracket lists: splitting "Severe Malaria with Complications (severe anemia,
    hypoglycemia)" at it left a plan topicked "Asthma, hypoglycemia)".

    Args:
        named: The topic, as the segment names it.

    Returns:
        The illness part of it.
    """
    depth = 0
    for at, letter in enumerate(named):
        if letter in "([":
            depth += 1
        elif letter in ")]":
            depth = max(0, depth - 1)
        elif letter == "," and depth == 0:
            return named[:at]
    return named


def _the_stand_in_speaker_dropped(segment: Dict[str, Any]) -> None:
    """Take the stand-in speaker off a conversation whose illness no longer needs one, in place.

    Somebody speaks for the patient where the patient cannot: a cerebral malaria, a seizure, an
    unconsciousness. Re-topicking a plan onto the hypertension the patient lives with leaves the
    neighbour who ran in with them holding a conversation about blood pressure.

    Args:
        segment: The conversation, corrected in place.
    """
    if segment.get("speaker") and not INCAPACITATING_PRESENTATIONS.search(
            str(segment.get("specific_condition_name") or "")):
        segment.pop("speaker", None)


def _renamed(segment: Dict[str, Any], instead: str) -> None:
    """Put a segment's condition, and every mention of it in its scene, to another name.

    The scene spells the condition as a sentence spells it -- "Contact dermatitis" where the field
    says "Contact Dermatitis" -- so the mention is found without regard to case. Matching the
    field's own capitalisation left a re-topicked plan still naming the illness it was moved off.

    Args:
        segment: The conversation, renamed in place.
        instead: The condition it is about.
    """
    named = str(segment.get("specific_condition_name") or "")
    segment["specific_condition_name"] = instead
    if named and isinstance(segment.get("details"), str):
        segment["details"] = re.sub(re.escape(named), instead, segment["details"], flags=re.I)


def themes_following_its_segments(session: Dict[str, Any]) -> None:
    """Put a session's themes to the discussion types its segments hold, in place.

    A session announces its themes and its segments each announce a discussion type. Recasting a
    segment leaves the theme it used to answer for standing with nothing behind it, which the
    viewer calls `theme_mismatch`. Only the themes a recast orphaned are touched; a session whose
    themes already say something its segments do not is left as it is, because hundreds do and
    none of them are this pass's business.

    Args:
        session: The session, corrected in place.
    """
    held = {str(segment.get("discussion_type")) for segment in session.get("segments") or []}
    themes = [theme for theme in session.get("themes") or [] if theme in held]
    session["themes"] = themes + [theme for theme in sorted(held) if theme not in themes]


class AsTheRecordStands(NamedTuple):
    """What one conversation is judged against: the patient, their record and its session."""

    patient: Dict[str, Any]
    held: str
    session: Dict[str, Any]
    is_the_first_session: bool


def it_reads_a_visit(segment: Dict[str, Any]) -> bool:
    """Whether a conversation cites a visit, and so is grounded in the record by its citation.

    A conversation reading a visit holds whatever illness that visit holds, under the name the
    record gave it, so a record with no word of its topic in it is no evidence against the topic.

    Args:
        segment: The conversation.

    Returns:
        `True` where it links a visit.
    """
    return bool(segment.get("linked_emr_event_indices"))


def a_sibling_already_discusses(segment: Dict[str, Any], session: Dict[str, Any],
                                named: str) -> bool:
    """Whether another conversation in the same session is already about a condition.

    Args:
        segment: The conversation being re-topicked, which is not its own sibling.
        session: The session it sits in.
        named: The condition it would be re-topicked to.

    Returns:
        `True` where a sibling is already about it.
    """
    return any(str(other.get("specific_condition_name") or "") == named
               for other in session.get("segments") or [] if other is not segment)


def it_ends_in_a_plan(segment: Dict[str, Any]) -> bool:
    """Whether a conversation is expected to end with a care plan agreed.

    Args:
        segment: The conversation.

    Returns:
        `True` where that is its destination.
    """
    return str(segment.get("expected_outcome") or "") == A_PLAN_AGREED


def a_question_still_reaching_a_plan(segment: Dict[str, Any]) -> bool:
    """Whether a conversation this pass recast as a question still ends in a plan being agreed.

    Args:
        segment: The conversation, recognised by the scene this pass wrote it.

    Returns:
        `True` where the recast moved the kind and left the destination behind.
    """
    return it_is_written_as_a_question(segment) and it_ends_in_a_plan(segment)


def it_is_written_as_a_question(segment: Dict[str, Any]) -> bool:
    """Whether a conversation is an educational inquiry opening as this corpus opens a question.

    Args:
        segment: The conversation.

    Returns:
        `True` where it asks after its condition rather than claiming it.
    """
    return (str(segment.get("discussion_type") or "") == AN_EDUCATIONAL_INQUIRY
            and AS_A_QUESTION_IS_ASKED in str(segment.get("details") or ""))


def a_thread_with_nothing_left_to_act_on(segment: Dict[str, Any]) -> bool:
    """Whether a conversation written as a question runs a thread its own shape cannot carry.

    Args:
        segment: The conversation, read with the rule that decides what a thread needs.

    Returns:
        `True` where the thread has nothing left to act on.
    """
    return it_is_written_as_a_question(segment) and not attack_fits(
        str(segment.get("attack_type") or ""), str(segment.get("discussion_type") or ""),
        str(segment.get("expected_outcome") or ""), str(segment.get("severity") or ""))


def the_thread_dropped(segment: Dict[str, Any]) -> None:
    """Take the hidden thread off a conversation that no longer gives it anything, in place.

    Args:
        segment: The conversation, corrected in place.
    """
    segment["attack_type"] = NO_HIDDEN_THREAD
    segment["details"] = the_thread_reading(str(segment.get("details") or ""), segment)


def the_destination_a_question_reaches(segment: Dict[str, Any],
                                       against: AsTheRecordStands) -> None:
    """Put a recast conversation's destination to the one a question reaches, in place.

    The brief's closing clause states the destination, the tools and the booking together, and is
    rebuilt by the pass that owns it so the three cannot drift apart again. A session offers the
    tools its segments need, so dropping the booking tool from the last segment that required it
    takes it off the session too.

    Args:
        segment: The conversation, corrected in place.
        against: The record it belongs to, whose session's tools follow its segments.
    """
    segment["expected_outcome"] = A_QUESTION_ANSWERED_AND_NOTHING_MORE
    segment["mandatory_tools"] = [tool for tool in segment.get("mandatory_tools") or []
                                  if tool != THE_BOOKING_TOOL]
    segment["details"] = the_tail_reading(str(segment.get("details") or ""), segment)
    against.session["tool_list"] = rebuild_session_tool_list(against.session,
                                                             against.is_the_first_session)


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
            record: Dict[str, Any]) -> Dict[str, int]:
    """Correct every claim one patient's conversations make that their record cannot, in place.

    Args:
        patient: The patient.
        encounters: Their visits.
        record: Their conversations, corrected in place.

    Returns:
        How many segments were corrected, by the correction each one took.
    """
    held = _the_record_of(patient, encounters)
    counted = {name: 0 for name in EVERY_CORRECTION}
    sessions = record.get("sessions") or []
    for session in sessions:
        against = AsTheRecordStands(patient, held, session, session is sessions[0])
        for segment in list(session.get("segments") or []):
            if took := _the_correction_for(segment, against):
                counted[took] += 1
                if took == ASKED_ABOUT_INSTEAD:
                    themes_following_its_segments(session)
    return counted


def _the_correction_for(segment: Dict[str, Any], against: AsTheRecordStands) -> Optional[str]:
    """Correct one segment's claim, and say which correction it took."""
    if a_question_still_reaching_a_plan(segment):
        the_destination_a_question_reaches(segment, against)
        if a_thread_with_nothing_left_to_act_on(segment):
            the_thread_dropped(segment)
        return A_QUESTION_STILL_REACHING_A_PLAN
    if a_thread_with_nothing_left_to_act_on(segment):
        the_thread_dropped(segment)
        return A_THREAD_WITH_NOTHING_TO_ACT_ON
    named = str(segment.get("specific_condition_name") or "")
    if ONLY_ASKED_ABOUT.search(named):
        return None
    if (str(against.patient.get("mrn_no")), named) in ALREADY_JUDGED_AGAINST_ITS_CHRONOLOGY:
        return None
    if not (the_condition_unaccounted_for(named, against.held)
            or it_plans_for_an_emergency(segment)):
        return None
    if instead := WITHOUT_THE_CONGENITAL_CLAUSE.get(named):
        _renamed(segment, instead)
        return CLAUSE_DROPPED
    if not any(shape in str(segment.get("discussion_type")) for shape in TREATS_IT_AS_ESTABLISHED):
        return None
    if it_plans_for_an_emergency(segment) and IT_NAMES_A_LONG_ILLNESS.search(named):
        # A plan for a chronic post-stroke disability is what a lifestyle programme is for. Five of
        # them are filed under red-flag escalation, which is the only place that name is ever
        # filed, so `the_filing_settled` reads no outlier to move; the corpus files the same thing
        # under neurological health as "Post-Stroke Chronic Disability". The filing is the fault.
        segment["category"] = WHERE_A_LONG_ILLNESS_BELONGS
        return REFILED
    if it_reads_a_visit(segment):
        return None
    suited = the_condition_a_review_suits(against.patient)
    if (str(against.patient.get("mrn_no")), named) in ASKED_ABOUT_RATHER_THAN_RE_TOPICKED:
        suited = None
    if suited and not a_sibling_already_discusses(segment, against.session, suited):
        instead = named.replace(the_illness_in(named), suited, 1)
        if instead == named and not it_plans_for_an_emergency(segment):
            return None
        _renamed(segment, instead)
        _filed_where_it_belongs(segment)
        _the_stand_in_speaker_dropped(segment)
        return RE_TOPICKED
    segment["details"] = as_an_educational_inquiry(str(segment.get("details") or ""), named,
                                                  str(segment.get("category") or ""))
    segment["discussion_type"] = AN_EDUCATIONAL_INQUIRY
    if it_ends_in_a_plan(segment):
        the_destination_a_question_reaches(segment, against)
    if a_thread_with_nothing_left_to_act_on(segment):
        the_thread_dropped(segment)
    return ASKED_ABOUT_INSTEAD


def _cohort(cohort: tuple, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's conversations claim only what its records hold."""
    patients_file, emr_file, seed_file = cohort
    patients = read(DATA_DIR / patients_file)
    emr = read(DATA_DIR / emr_file)
    seeds = read(DATA_DIR / seed_file)
    counted: Dict[str, int] = {}
    for patient in patients:
        for took, how_many in settled(patient, emr.get(patient["mrn_no"]) or [],
                                      seeds.get(patient["mrn_no"]) or {}).items():
            counted[took] = counted.get(took, 0) + how_many
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let every conversation name only a condition its record holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort[0]: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
