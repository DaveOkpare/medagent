"""Let an acute illness not be the chronic background of a patient with no chart.

A patient's `medical_conditions` is "how much background chronic disease the patient carries", and the burden
and the tier are derived from it. The no-EMR block (PT000637 to PT000680 and EV000375) was built with every
topic its patient asks about on their list, so 14 train patients and 1 eval patient carry an acute illness, an
emergency, an injury, an infection that gives lasting immunity or a school burnout as a chronic
condition: athlete's foot, a urinary tract infection, epistaxis, severe malaria, pneumonia, a soft-tissue injury,
academic burnout, passive suicidal ideation, scabies, cutaneous tuberculosis, gastritis (twice), a diabetic
ketoacidosis beside the diabetes, a chickenpox beside a peptic ulcer and an epilepsy, and a herpes zoster. Eight
of them are the sole entry, so they read as "Background Chronic Disease in One Body System, Tier 2: Chronic
Case", and the brief reads "keeping up with Urinary Tract Infection" and "the medicine for Community-acquired
pneumonia" for a person who has no chart of either.

The condition registry (`condition_profiles`) says which kind of thing each name is, and an episode is not a
long-term diagnosis. The pass takes each such entry off the list of a patient who has no visits, and the burden
and the tier follow it by the problem-list owner's own functions. The segment that asks about the illness stays:
a question about pneumonia asks nothing of the asker's chart, and an educational or guideline question is
neutral about who asks it. Periodontal disease (chronic, as the registry has it) stays, and so do the 4 chronic
conditions beside the entries removed. The admin template's "keeping up with X" and PT000660's care plan for
epistaxis (the registry's self-limiting topic, a plan type the corpus files 14 times) are left, since the topic
is the template's and the type is the sampler's.

A tier moves complexity on the patient's segments, which `let_the_complexity_follow_the_burden_and_the_acuity`
derives, the brief's comorbidity clause and its recitation of the list (`let_the_brief_say_what_the_segment_holds`,
`let_the_brief_describe_the_record_it_belongs_to`) and the held-out cohort's difficulty. Run them after this one.

Usage:
    python src/sampling/let_an_acute_illness_not_be_a_chronic_background.py [--dry-run]
"""

import argparse
import json
from typing import Any, Dict, FrozenSet, List

from data.condition_profiles import ConditionKind, profile_for
from sampling.correct_each_record import correct_each_record
from sampling.let_the_problem_list_say_what_they_have import the_burden_of, the_tier_for

# The kinds of name that are an episode and not a diagnosis someone carries for life.
EPISODE_KINDS: FrozenSet[ConditionKind] = frozenset({
    ConditionKind.ACUTE, ConditionKind.EMERGENCY, ConditionKind.INJURY, ConditionKind.IMMUNIZING})
# A concern is not an episode as a kind (a developmental delay is a concern the registry files so, and a
# child carries it for years), so the one the lists carry as a disease is named.
A_CONCERN_LISTED_AS_A_DISEASE = frozenset({"Academic stress and burnout"})


def is_an_episode(condition: str) -> bool:
    """Whether a name on a problem list is an episode rather than a long-term diagnosis.

    Args:
        condition: An entry of `medical_conditions`.

    Returns:
        `True` where the registry files the name as acute, an emergency, an injury or an infection that
        confers lasting immunity, or it is the concern named above; a name the registry does not profile
        is left to stand.
    """
    profile = profile_for(condition)
    return condition in A_CONCERN_LISTED_AS_A_DISEASE or (profile is not None and profile.kind in EPISODE_KINDS)


def background_settled(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Take the episodes off a chartless patient's problem list, and derive the burden and the tier again.

    Args:
        patient: The patient, corrected in place.
        visits: The patient's visits; a patient with any keeps their list, which a chart may support.

    Returns:
        What changed, by reason.
    """
    if visits:
        return {}
    listed = [str(condition) for condition in patient.get("medical_conditions") or []]
    kept = [condition for condition in listed if not is_an_episode(condition)]
    if kept == listed:
        return {}
    patient["medical_conditions"] = kept
    patient["baseline_comorbidity_burden"] = the_burden_of(kept)
    patient["tier"] = the_tier_for(patient["baseline_comorbidity_burden"])
    return {"episodes taken off a chartless patient's problem list": len(listed) - len(kept),
            "patients whose list held only episodes": int(not kept)}


def main() -> None:
    """Let no chartless patient carry an episode as their chronic background."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(correct_each_record(background_settled, arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
