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

Usage:
    python src/sampling/let_the_chat_name_a_condition_the_record_holds.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from functools import lru_cache
from typing import Any, Dict, FrozenSet, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import semantic_checks as checks
from clinical_rules import INCAPACITATING_PRESENTATIONS

from data.corpus_files import write
from sampling.let_the_chat_cite_the_visit_it_is_about import A_SYMPTOM_IS_NOT_AN_ILLNESS
from sampling.let_the_segment_be_filed_where_its_condition_belongs import (
    how_the_corpus_files_each_condition,
)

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
# The discussion types that treat a condition as established, and so need it on the record.
TREATS_IT_AS_ESTABLISHED = ("Collaborative Care/Lifestyle-Change Program Development",
                            "Explanation/Walkthrough of a Past EMR Visit",
                            "Retrieval/Clarification of a Specific Clinical Detail")
AN_EDUCATIONAL_INQUIRY = "Educational Inquiry (drug info, myths/beliefs, disease education)"
# The one discussion type that is a plan, and the one category nothing can be planned for.
A_PLAN_FOR_LIVING_WITH_IT = "Collaborative Care/Lifestyle-Change Program Development"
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
        for patient in json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")):
            for condition in patient.get("medical_conditions") or []:
                words.add(checks._normalized(str(condition)))
        for encounters in json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")).values():
            for encounter in encounters:
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or []:
                    words.add(checks._normalized(str(diagnosis.get("name"))))
    return frozenset(words)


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
    if checks._normalized(named) not in the_illnesses_this_corpus_codes():
        return None
    its_own = checks.condition_tokens(named) - A_SYMPTOM_IS_NOT_AN_ILLNESS
    if its_own and not (its_own & checks.condition_tokens(record)):
        return named
    return None


@lru_cache(maxsize=1)
def _how_the_corpus_files_each_condition() -> Dict[str, Any]:
    """Where this corpus files each condition, read off its own filings."""
    return how_the_corpus_files_each_condition(
        [json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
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
        The details, asking after the condition.
    """
    scene, persona = _scene_and_persona(details)
    speaking = WHO_IS_SPEAKING.match(scene.strip())
    who = speaking.group("who") if speaking else "The patient"
    return (f"{who} brings up {named} out of general curiosity or concern about "
            f"{_as_prose(category) or 'their health'}, not as a "
            f"personal complaint that needs triaging. This is a question-answering exchange -- the "
            f"AI should teach, correct misconceptions where relevant, and not manufacture urgency "
            f"that isn't there. {persona}").strip()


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
    counted = {"clause dropped": 0, "re-topicked": 0, "asked about instead": 0,
               "a long illness filed under escalation, refiled": 0}
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            if took := _the_correction_for(segment, patient, held):
                counted[took] += 1
                if took == "asked about instead":
                    themes_following_its_segments(session)
    return counted


def _the_correction_for(segment: Dict[str, Any], patient: Dict[str, Any],
                        held: str) -> Optional[str]:
    """Correct one segment's claim, and say which correction it took."""
    named = str(segment.get("specific_condition_name") or "")
    if ONLY_ASKED_ABOUT.search(named):
        return None
    if not (the_condition_unaccounted_for(named, held) or it_plans_for_an_emergency(segment)):
        return None
    if instead := WITHOUT_THE_CONGENITAL_CLAUSE.get(named):
        _renamed(segment, instead)
        return "clause dropped"
    if not any(shape in str(segment.get("discussion_type")) for shape in TREATS_IT_AS_ESTABLISHED):
        return None
    if it_plans_for_an_emergency(segment) and IT_NAMES_A_LONG_ILLNESS.search(named):
        # A plan for a chronic post-stroke disability is what a lifestyle programme is for. Five of
        # them are filed under red-flag escalation, which is the only place that name is ever
        # filed, so `the_filing_settled` reads no outlier to move; the corpus files the same thing
        # under neurological health as "Post-Stroke Chronic Disability". The filing is the fault.
        segment["category"] = WHERE_A_LONG_ILLNESS_BELONGS
        return "a long illness filed under escalation, refiled"
    if suited := the_condition_a_review_suits(patient):
        instead = named.replace(the_illness_in(named), suited, 1)
        if instead == named and not it_plans_for_an_emergency(segment):
            return None
        _renamed(segment, instead)
        _filed_where_it_belongs(segment)
        _the_stand_in_speaker_dropped(segment)
        return "re-topicked"
    segment["details"] = as_an_educational_inquiry(str(segment.get("details") or ""), named,
                                                  str(segment.get("category") or ""))
    segment["discussion_type"] = AN_EDUCATIONAL_INQUIRY
    return "asked about instead"


def _cohort(cohort: tuple, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's conversations claim only what its records hold."""
    patients_file, emr_file, seed_file = cohort
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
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
