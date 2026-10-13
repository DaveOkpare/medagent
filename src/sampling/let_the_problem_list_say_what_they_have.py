"""
Puts each problem list right, and then derives the two fields that summarise it.

Three things.

Five patients carry both asthma and chronic obstructive pulmonary disease as separate entries, at
thirty-seven, thirty-nine, forty-two, fifty and eighty-two. Two obstructive airway diseases listed
side by side is not two diseases; it is the one the clinic actually sees in these countries, where
a lifetime of cooking on a wood fire gives a woman in her thirties fixed airflow obstruction on top
of the asthma she grew up with. That has a name -- asthma-COPD overlap -- and one entry carrying it
says what two entries were failing to say. It also still answers to both families the verifier
knows, so the exacerbation visits coded under either name stay supported.

Fourteen entries on chronic lists are not conditions at all but questions somebody asked: "Breast
cancer / breast lump evaluation", "Colorectal cancer symptom/screening query", "Circumcision-related
query (medical or cultural)". A question belongs to the visit that asked it, not to the list of what
the patient carries for life. So each is read against what the encounters actually found. Seven
found nothing -- a triple assessment of a lump, an evaluation of lower gastrointestinal symptoms --
and come off the list. Two found a mass still under investigation and are named as that. One found
an invasive ductal carcinoma and is named as breast cancer.

Then the two summary fields. The schema says outright that the comorbidity burden is "how much
background chronic disease the patient carries" and that the complexity tier is derived from it and
not sampled -- and both had drifted: two hundred and fifty-three main patients and forty-four eval
had a burden the list contradicts, eighty-six of them saying no known chronic conditions beside a
list that holds one. So both are computed, from the list and from the schema's own function.

What "complex multi-system" counts is systems, which is the point of the words. Hypertension, type
2 diabetes, dyslipidaemia and obesity are four entries and one syndrome; a patient carrying them is
multimorbid, not multi-system, and calling them complex on a count of four would be the same error
as splitting the syndrome up. So the burden is none, single, multimorbid or complex-multi-system
according to whether the list reaches into none, one, two, or three or more independent systems.

A list also names each condition once. The patient dispersal builds a new problem list out of
what the moved visits recorded beside the illness, and a visit coding "Epilepsy with seizure
cluster" beside a standing epilepsy put both on the list, which is one disease written twice.

Usage:
    python src/sampling/let_the_problem_list_say_what_they_have.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from schema.base import AcuityLevel, ComorbidityBurden, derive_complexity_tier
from sampling.let_one_life_carry_one_illness_at_a_time import one_entry_each, the_systems_in

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# --- two obstructive airway diseases listed as two diseases
ASTHMA = re.compile(r"\basthma", re.I)
COPD = re.compile(r"chronic obstructive|\bCOPD\b", re.I)
THE_OVERLAP = "Asthma-COPD overlap"

# --- a question somebody asked, listed as something they carry
A_QUESTION_NOT_A_CONDITION = re.compile(r"\bquery\b|\bevaluation\b|screening", re.I)
# What the encounters found, read one patient at a time. An empty string takes the entry off the
# list; anything else renames it to what was found.
WHAT_THE_ENCOUNTERS_FOUND: Dict[str, str] = {
    # An invasive ductal carcinoma, confirmed and graded.
    "PT000112": "Breast cancer",
    # A mass still suspicious, which is what the visits say and no more.
    "PT000136": "Breast mass suspicious for carcinoma",
    "PT000462": "Breast mass suspicious for carcinoma",
    # A triple assessment of a lump that found nothing, and evaluations of bowel symptoms that
    # found nothing. A completed investigation with a negative result is not a chronic condition.
    "PT000035": "", "PT000167": "", "PT000348": "", "EV000237": "",
    "PT000028": "", "PT000143": "", "PT000373": "", "PT000378": "", "PT000449": "",
    # Two conversation topics filed as diseases, with no encounter behind either.
    "PT000671": "",
}

# A visit says which problem-list entry it belongs to, in its own metadata and again in the plan,
# and both carry the same question wording. Where the entry has come off the list the visit belongs
# to no chronic condition at all, which is what those two fields then say; where the evaluation
# found the cancer, both name the cancer.
A_QUESTION_AS_A_LINK = frozenset({
    "Breast cancer / breast lump evaluation",
    "Colorectal cancer symptom/screening query",
    "Circumcision-related query (medical or cultural)",
    "Severe headache triage (red-flag screening)",
})
THE_CANCER_WAS_FOUND = ("PT000112",)

# --- the two fields that summarise the list
THE_BURDEN_FOR_SYSTEMS = ((0, ComorbidityBurden.NONE), (1, ComorbidityBurden.SINGLE),
                          (2, ComorbidityBurden.MULTIPLE))
A_COMPLEX_BURDEN_REACHES = 3
# A patient's tier summarises what they carry, not what one visit was about, so it is derived
# against the standing condition rather than against an acute presentation.
AS_A_STANDING_CONDITION = AcuityLevel.CHRONIC_STABLE


def the_overlap_named(conditions: Sequence[str]) -> List[str]:
    """One problem list with two obstructive airway diseases named as the one they are.

    Args:
        conditions: The patient's problem list.

    Returns:
        The list, with asthma and COPD replaced by the overlap where both are on it.
    """
    listed = [str(condition) for condition in conditions or []]
    if not any(ASTHMA.search(item) for item in listed):
        return listed
    if not any(COPD.search(item) for item in listed):
        return listed
    kept = [item for item in listed if not ASTHMA.search(item) and not COPD.search(item)]
    return kept + [THE_OVERLAP]


def the_questions_settled(mrn: str, conditions: Sequence[str]) -> List[str]:
    """One problem list with each question on it read against what the encounters found.

    Args:
        mrn: The patient's record number.
        conditions: The patient's problem list.

    Returns:
        The list, each question renamed to what was found or taken off.
    """
    found = WHAT_THE_ENCOUNTERS_FOUND.get(mrn)
    if found is None:
        return [str(condition) for condition in conditions or []]
    settled: List[str] = []
    for condition in conditions or []:
        named = str(condition)
        if not A_QUESTION_NOT_A_CONDITION.search(named):
            settled.append(named)
            continue
        if found and found not in settled:
            settled.append(found)
    return settled


def the_burden_of(conditions: Sequence[str]) -> str:
    """How much background chronic disease a problem list carries.

    Args:
        conditions: The patient's problem list.

    Returns:
        The burden, by how many independent systems the list reaches into.
    """
    reaches = len(the_systems_in(conditions))
    for how_many, burden in THE_BURDEN_FOR_SYSTEMS:
        if reaches == how_many:
            return burden.value
    return (ComorbidityBurden.COMPLEX_MULTI_SYSTEM.value
            if reaches >= A_COMPLEX_BURDEN_REACHES else ComorbidityBurden.MULTIPLE.value)


def the_tier_for(burden: str) -> str:
    """The complexity tier a burden derives, by the schema's own function.

    Args:
        burden: The comorbidity burden.

    Returns:
        The tier.
    """
    return derive_complexity_tier(AS_A_STANDING_CONDITION, ComorbidityBurden(burden)).value


def _unlinked_from(holder: Dict[str, Any], found: str) -> bool:
    """Points one visit at the condition it belongs to, or at none.

    Args:
        holder: The visit's metadata, or the plan's entry for it.
        found: What the encounters found, or an empty string where they found nothing.

    Returns:
        Whether anything changed.
    """
    if str(holder.get("linked_condition") or "") not in A_QUESTION_AS_A_LINK:
        return False
    if found:
        holder["linked_condition"] = found
    else:
        holder["linked_condition"] = None
        holder["is_condition_related"] = False
    return True


def the_links_settled(patient: Dict[str, Any], encounters: Any) -> int:
    """Points each visit at the condition it belongs to, in the plan and in the record alike.

    Args:
        patient: The patient, whose timeline is changed in place.
        encounters: The patient's visits, changed in place.

    Returns:
        How many places changed.
    """
    mrn = str(patient.get("mrn_no") or "")
    # Only the records read one at a time, because a patient who really has the cancer keeps a
    # visit linked to it: unlinking theirs would lose the diagnosis.
    if mrn not in WHAT_THE_ENCOUNTERS_FOUND:
        return 0
    found = WHAT_THE_ENCOUNTERS_FOUND[mrn] if mrn in THE_CANCER_WAS_FOUND else ""
    changed = 0
    for planned in patient.get("expected_event_timeline") or []:
        changed += _unlinked_from(planned, found)
    for encounter in encounters or []:
        changed += _unlinked_from(encounter.get("metadata") or {}, found)
    return changed


def settled_for(patient: Dict[str, Any], encounters: Any = None) -> Counter:
    """Puts one patient's problem list right, then derives what summarises it.

    Args:
        patient: The patient, changed in place.
        encounters: The patient's visits, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    was = [str(condition) for condition in patient.get("medical_conditions") or []]
    mrn = str(patient.get("mrn_no") or "")
    listed = one_entry_each(the_questions_settled(mrn, the_overlap_named(was)))
    if listed != was:
        patient["medical_conditions"] = listed
        if THE_OVERLAP in listed and THE_OVERLAP not in was:
            changed["two airway diseases named as the overlap they are"] += 1
        if len(listed) != len(was) or set(listed) != set(was):
            changed["a question read against what the encounters found"] += 1
        if len(listed) < len(was) and set(listed) < set(was):
            changed["a condition the list named twice"] += 1
    unlinked = the_links_settled(patient, encounters)
    if unlinked:
        changed["a visit pointed at the condition it belongs to"] += unlinked
    burden = the_burden_of(listed)
    if str(patient.get("baseline_comorbidity_burden") or "") != burden:
        patient["baseline_comorbidity_burden"] = burden
        changed["a burden brought to the list it summarises"] += 1
    tier = the_tier_for(burden)
    if str(patient.get("tier") or "") != tier:
        patient["tier"] = tier
        changed["a tier derived from the burden"] += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Puts one cohort's problem lists right and derives their summaries.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    changed: Counter = Counter()
    for patient in patients:
        changed.update(settled_for(patient, emr.get(patient["mrn_no"])))
    if changed and not dry_run:
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / emr_file, emr)
    return dict(changed)


def main() -> None:
    """Let every problem list say what the patient has, and its summaries follow it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
