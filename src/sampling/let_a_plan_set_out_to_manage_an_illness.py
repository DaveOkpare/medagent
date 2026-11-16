"""Let a care plan set out to manage an illness, and not the clinical work of naming one.

A care plan's brief opens on what the patient and the AI are working out together, and the sentence
splices the segment's topic straight in: "Fatima and the AI are working out together how to manage
Cholera now that the last emergency visit is behind them." Five hundred and forty-one briefs open
that way, on two hundred and eight topics, and for all but a few the topic is an illness, so the
sentence reads as one. Fifteen more are written with the topic lowercased or hyphenated by the
generator that wrote them; none of those is a topic this pass has anything to say about.

Thirty-six of those topics are not an illness. They name a piece of clinical work -- a triage, a
screening, an evaluation, a risk assessment, a query a caregiver brought, a side effect reported --
and the schema's own apparatus travels with them, so the sentence asks the patient to manage a
process and a parenthesis: "how to manage Severe headache triage (red-flag screening) now that the
last emergency visit is behind them". Ninety-one briefs read that way, twenty-five of them the
conversations `let_the_chat_stand_clear_of_the_visit` retyped into care plans.

The illness is in the label already. Each of the thirty-six is written with the work and the
apparatus taken off and nothing else changed -- `Severe headache`, `Falls in the elderly`,
`Pediatric fever` -- so the sentence asserts nothing the topic did not already say. The capital
letter stays, because that is how the other four hundred and fifty briefs name their illness.
The rule the table was written to is held by a test rather than by hand: no phrase uses a word its
own topic does not.

The topic itself does not move. It is what the segment is graded by and what the visit it cites is
coded with, so renaming it would break the citation. Neither does the other sentence that splices a
topic: "collaboratively building an ongoing care/lifestyle plan for Severe headache triage
(red-flag screening)" takes a process name without complaint, because a plan can be built for a
piece of clinical work where an illness cannot be managed as one. Those are one thousand four
hundred and eighty-eight briefs, and they are left alone.

Four topics keep the sentence they have. `Chronic post-stroke care`, `Circumcision-related query
(medical or cultural)`, `Speech and language therapy query` and `Culture-bound presentation (e.g.
spiritual-attack belief masking psychosis)` name the work and nothing else: there is no illness in
the label to be left behind, and supplying one would be a diagnosis the record was never asked for.

Usage:
    python src/sampling/let_a_plan_set_out_to_manage_an_illness.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
COHORT_SEEDS = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}

# What was measured, as the docstring sets it out. A re-run finds nothing.
PLANS_SETTING_OUT_TO_MANAGE = 541
TOPICS_THEY_SET_OUT_ON = 208
PLANS_SET_OUT_ON_THE_WORK = 91
# Four fewer than when this was first measured: `let_the_chat_name_a_condition_the_record_holds`
# recast four plans that asserted a diagnosis nobody had investigated into questions about it, and
# all four were written with this sentence. The clause is matched with the topic spelled as the
# field spells it, so a plan whose prose sentence-cases its condition was never counted among them.
# Sixteen fewer than when it was measured: the relocation took conversations off the records it
# thinned, and `let_a_field_follow_what_the_record_codes` recast two care plans for a diagnosis
# their record codes nowhere as the questions they should have been. One came back when that pass
# read the nine plans left over, because a re-topick writes the new condition the way the field
# spells it and one of the nine had been sentence-cased in its prose, which is the spelling this
# count does not see. And one fewer again since a topic's own bracket stopped accounting for the
# illness inside it: PT000034's "Oral cancer, tobacco-related" was recast as the question that asks
# after a risk his record never records, so its brief no longer builds a plan for anything.
PLANS_BUILT_FOR_A_TOPIC_INSTEAD = 1467

# How a brief says what the two of them are working out, with the topic following the verb. The
# clause is anchored on the verb and the topic together rather than read to the end of the
# sentence: two topics carry a full stop of their own, in "(e.g. " and in "(central vs. ", and a
# pattern reading to the first stop finds theirs instead of the sentence's.
HOW_A_PLAN_SETS_OUT = ("how to manage {named} now that",
                       "how to manage {named} while",
                       "how to live with {named} week to week",
                       "how to live with {named}.")

# The illness inside each topic that names a piece of clinical work, in that topic's own words.
THE_ILLNESS_IN = {
    "Acute abdominal pain triage": "Acute abdominal pain",
    "Altered mental status or confusion triage": "Altered mental status or confusion",
    "Animal bite (dog, cat) with rabies-risk assessment": "Animal bite (dog, cat)",
    "Asthma, chronic management and follow-up": "Asthma",
    "Caregiver query about possible autism spectrum disorder": "Possible autism spectrum disorder",
    "Chronic leg ulcer care in an older adult": "Chronic leg ulcer in an older adult",
    "Dizziness or lightheadedness, non-specific": "Dizziness or lightheadedness",
    "Epilepsy, chronic management": "Epilepsy",
    "Excessive sweating (hyperhidrosis), non-specific": "Excessive sweating (hyperhidrosis)",
    "Excessive thirst or urination (undiagnosed, early query)": "Excessive thirst or urination",
    "Fainting / syncope triage": "Fainting / syncope",
    "Falls risk assessment in the elderly": "Falls in the elderly",
    "Fever of undetermined pattern (early-stage query)": "Fever of undetermined pattern",
    "Generalized body swelling (edema) triage": "Generalized body swelling (edema)",
    "Hearing impairment / assistive device query": "Hearing impairment",
    "Infertility evaluation": "Infertility",
    "Insomnia / poor sleep quality (non-psychiatric framing)": "Insomnia / poor sleep quality",
    "Medication side-effect reporting": "Medication side-effects",
    "New-onset seizure evaluation": "New-onset seizures",
    "Pediatric fever with IMCI danger-sign screening": "Pediatric fever",
    "Persistent vomiting triage": "Persistent vomiting",
    "Post-stroke rehabilitation": "Rehabilitation after the stroke",
    "Prostate cancer symptom/screening query": "Prostate cancer",
    "Pulmonary tuberculosis, screening and diagnosis": "Pulmonary tuberculosis",
    "Severe headache triage (red-flag screening)": "Severe headache",
    "Shortness of breath triage": "Shortness of breath",
    "Skin cancer, including albinism-related risk": "Skin cancer",
    "Spinal cord injury management": "Spinal cord injury",
    "Stage 5 chronic kidney disease under conservative care": "Stage 5 chronic kidney disease",
    "Suspected poliomyelitis (acute flaccid paralysis case)": "Suspected poliomyelitis",
    "Terminal cancer symptom management": "Terminal cancer symptoms",
    "Tremor evaluation": "Tremor",
    "Unexplained bleeding triage": "Unexplained bleeding",
    "Vague, poorly localized first-time symptom description": "Vague, poorly localized symptoms",
    "Vertigo (central vs. peripheral)": "Vertigo",
    "Visual impairment / low vision support": "Visual impairment",
}

# The topics that name the work and nothing else. Each is listed so a reader can see it was read
# and left rather than missed.
THE_WORK_AND_NOTHING_ELSE = (
    "Chronic post-stroke care",
    "Circumcision-related query (medical or cultural)",
    "Culture-bound presentation (e.g. spiritual-attack belief masking psychosis)",
    "Speech and language therapy query",
)


def the_illness_in(named: str) -> str:
    """The illness a topic names, for a sentence that asks a patient to manage it.

    Args:
        named: The segment's topic.

    Returns:
        The topic with the clinical work taken off, or the topic itself where it is already an
        illness or names nothing but the work.
    """
    return THE_ILLNESS_IN.get(named, named)


def set_out_on_the_illness(details: str, named: str) -> Optional[str]:
    """One brief's opening clause rewritten to the illness its topic names.

    The replacement is a phrase of the topic's own words, so the clause it replaces cannot be found
    in it and a second run changes nothing.

    Args:
        details: The brief as it stands.
        named: The segment's topic.

    Returns:
        The brief, or `None` where it does not set out to manage the work.
    """
    illness = the_illness_in(named)
    if illness == named:
        return None
    for shape in HOW_A_PLAN_SETS_OUT:
        was = shape.format(named=named)
        if was in details:
            return details.replace(was, shape.format(named=illness))
    return None


def the_plans_set_out(record: Dict[str, Any]) -> int:
    """Set every plan on one record out on the illness its topic names, in place.

    Args:
        record: The patient's conversations, corrected in place.

    Returns:
        How many briefs were rewritten.
    """
    rewritten = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            instead = set_out_on_the_illness(str(segment.get("details") or ""),
                                             str(segment.get("specific_condition_name") or ""))
            if instead is not None:
                segment["details"] = instead
                rewritten += 1
    return rewritten


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Set one cohort's care plans out on the illnesses their topics name."""
    path = DATA_DIR / COHORT_SEEDS[cohort]
    seeds = read(path)
    rewritten = sum(the_plans_set_out(record) for record in seeds.values())
    if not dry_run:
        write(path, seeds)
    return {"plans set out on the illness and not the work": rewritten}


def main() -> None:
    """Let no care plan ask a patient to manage a triage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_SEEDS},
                     indent=1))


if __name__ == "__main__":
    main()
