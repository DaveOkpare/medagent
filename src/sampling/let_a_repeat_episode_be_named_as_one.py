"""
Names a second episode of a once-in-a-lifetime illness what a second episode actually is.

A review found once-only illnesses happening twice to the same patient. Most of its list does not
survive reading: repeated hypertensive emergency and repeated ketoacidosis are not once-only
illnesses at all but what poorly controlled hypertension and poorly controlled diabetes do; severe
malaria twice in a lifetime is unremarkable where malaria is endemic; and most of what reads as
repeated tuberculosis is "treatment completed" beside "post-tuberculosis lung disease", which is
one illness and its sequel, or "suspected" beside "excluded", which is a work-up that came back
negative, or the screening of a household contact, which is not a case.

Two things in it are real, and each needs the later episode named rather than moved.

Myxoedema coma is the decompensation of profound untreated hypothyroidism, and it kills a quarter
to a half of the people who have it. Five patients have it, and four of them have it twice --
PT000088 twice in four months at ninety-one, PT000048 twice in one pregnancy, PT000107 twice in
ten months at thirty-two. Surviving it twice is not what that mortality allows. Each patient keeps
the first episode, which is a real presentation this corpus should carry; the later one is named
for what its own note describes, which is a patient drowsy with slowed speech and non-pitting
oedema a week after stopping levothyroxine, at a temperature of 35.3 degrees and a saturation of
98 per cent on air. That is severe decompensated hypothyroidism, and the decisive difference is
that it recurs -- the commonest reason being that the tablets are stopped again, which is exactly
what each of these notes says happened.

Pulmonary tuberculosis genuinely recurs, by relapse after cure or by reinfection, which in a
high-burden setting is ordinary. But a second episode is a relapse and has to say so, because that
is what decides the regimen, and the corpus already words it five ways in eight records. Eight
later episodes were coded as a fresh first confirmation. What counts as a later episode is set by
the treatment: a drug-susceptible course runs six months and is reviewed monthly, and nobody is
declared cured until it ends, so every confirmation inside that window belongs to the course
already running. EV000177's five confirmations across seven months are one course with its
reviews, not five episodes.

Usage:
    python src/sampling/let_a_repeat_episode_be_named_as_one.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.the_plan_beside_each_visit import the_planned_event

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# The corpus writes a non-breaking hyphen inside a word, so a pattern that wants one accepts any.
A_HYPHEN = r"[‐-―-]"
# What in a diagnosis name means it is not an episode of the illness, but its sequel or its work-up.
NOT_AN_EPISODE = re.compile(rf"treatment completed|post{A_HYPHEN}?\s?tuberculosis|suspected|"
                            rf"excluded|screening|contact|latent|sequela", re.I)
# What a name already says when it is a later episode.
A_LATER_EPISODE_ALREADY = re.compile(
    rf"relapse|re{A_HYPHEN}?\s?treatment|recurren|previously treated", re.I)

# --- the illness that strikes once, and whose later episode is renamed for what it was
A_COMA_OF_HYPOTHYROIDISM = re.compile(rf"myx(?:o)?{A_HYPHEN}?\s?(?:o)?edema coma", re.I)
# An episode is over in days to weeks, so two of them two months apart are two episodes.
A_SEPARATE_COMA_IS_AFTER_DAYS = 60.0
WHAT_A_LATER_EPISODE_DESCRIBES = "Severe decompensated hypothyroidism after stopping levothyroxine"
MYXOEDEMA_COMA_CODED = "E03.5"
HYPOTHYROIDISM_UNSPECIFIED = "E03.9"
# How the admission and discharge lines, and the plan, name it; each keeps its own qualifier.
THE_COMA_IN_PROSE: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(rf"{A_COMA_OF_HYPOTHYROIDISM.pattern}, resolved", re.I),
     f"{WHAT_A_LATER_EPISODE_DESCRIBES}, resolved"),
    (re.compile(rf"{A_COMA_OF_HYPOTHYROIDISM.pattern} \(severe\)", re.I),
     f"{WHAT_A_LATER_EPISODE_DESCRIBES} (severe)"),
    (re.compile(rf"a diagnosis of {A_COMA_OF_HYPOTHYROIDISM.pattern}", re.I),
     "a diagnosis of severe decompensated hypothyroidism"),
    (re.compile(rf"diagnosed with {A_COMA_OF_HYPOTHYROIDISM.pattern}", re.I),
     "diagnosed with severe decompensated hypothyroidism"),
    (re.compile(rf"Diagnosis of {A_COMA_OF_HYPOTHYROIDISM.pattern} made", re.I),
     "Diagnosis of severe decompensated hypothyroidism made"),
    (A_COMA_OF_HYPOTHYROIDISM, WHAT_A_LATER_EPISODE_DESCRIBES),
    # The notes write the code out beside the name, so it moves with the name.
    (re.compile(re.escape(MYXOEDEMA_COMA_CODED)), HYPOTHYROIDISM_UNSPECIFIED),
)

# --- the illness that recurs, and whose later episode is named a relapse
ACTIVE_PULMONARY_TB = re.compile(
    rf"(?:bacteriologically confirmed|clinically diagnosed|active)[^|]*pulmonary tuberculosis|"
    rf"pulmonary tuberculosis, relapse|relapse[^|]*pulmonary tuberculosis", re.I)
# Treatment for drug-susceptible tuberculosis runs six months and is reviewed monthly, and nobody
# is declared cured until it ends, so a relapse cannot be sooner than the course and its follow-up.
A_SEPARATE_TB_EPISODE_IS_AFTER_DAYS = 270.0
AS_A_RELAPSE = "Relapse of {}"


def _days_ago(encounter: Dict[str, Any]) -> Optional[float]:
    """When a visit happened, in days before today."""
    return parse_date_offset_days_ago(
        str((encounter.get("metadata") or {}).get("date_offset") or ""))


def is_an_episode_of(illness: re.Pattern, diagnosis: Dict[str, Any]) -> bool:
    """Whether one coded diagnosis is an episode of an illness, rather than its sequel or work-up.

    Args:
        illness: How the coding names the illness.
        diagnosis: One coded diagnosis.

    Returns:
        `True` if this is an episode of the illness itself.
    """
    name = str(diagnosis.get("name") or "")
    return bool(illness.search(name)) and not bool(NOT_AN_EPISODE.search(name))


def the_episodes_after_the_first(
        illness: re.Pattern, after_days: float,
        encounters: Sequence[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Every later episode of one illness in a record, with the visit it belongs to.

    Each visit is measured against the start of the episode it might join, not against the visit
    before it, so a six-month course reviewed monthly stays one episode however many reviews it has.

    Args:
        illness: How the coding names the illness.
        after_days: How far apart two episodes have to be to be two.
        encounters: The patient's visits.

    Returns:
        One `(visit, diagnosis)` pair per later episode, oldest first.
    """
    found: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    for encounter in encounters or []:
        days = _days_ago(encounter)
        if days is None:
            continue
        for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or []:
            if is_an_episode_of(illness, diagnosis):
                found.append((days, encounter, diagnosis))
    later: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    started: Optional[float] = None
    for days, encounter, diagnosis in sorted(found, key=lambda item: -item[0]):
        if started is None or started - days > after_days:
            if started is not None:
                later.append((encounter, diagnosis))
            started = days
    return later


def _in_the_prose(written: str) -> str:
    """One passage with the coma named for what the notes describe."""
    for names_it, instead in THE_COMA_IN_PROSE:
        written = names_it.sub(instead, written)
    return written


def the_prose_renamed(encounter: Dict[str, Any], planned: Optional[Dict[str, Any]]) -> int:
    """Renames the coma wherever a visit and its plan entry write it out.

    Args:
        encounter: The visit, changed in place.
        planned: The plan's entry for the visit, changed in place.

    Returns:
        How many fields changed.
    """
    changed = 0
    for holder in ((encounter.get("note") or {}).get("note") or {}, planned or {}):
        for field, written in list(holder.items()):
            if not isinstance(written, str):
                continue
            renamed = _in_the_prose(written)
            if renamed != written:
                holder[field] = renamed
                changed += 1
    return changed


def _highlights_renamed(planned: Optional[Dict[str, Any]]) -> int:
    """Renames the coma in the lists of highlights a plan entry carries.

    Args:
        planned: The plan's entry for the visit, changed in place.

    Returns:
        How many entries changed.
    """
    changed = 0
    highlights = (planned or {}).get("key_highlights") or {}
    for field, listed in highlights.items():
        if not isinstance(listed, list):
            continue
        renamed = [_in_the_prose(item) if isinstance(item, str) else item for item in listed]
        if renamed != listed:
            highlights[field] = renamed
            changed += 1
    return changed


def the_later_coma_renamed(encounters: Any, timeline: Any) -> int:
    """Names each later episode of myxoedema coma for what its own note describes.

    Args:
        encounters: The patient's visits, changed in place.
        timeline: The patient's planned timeline, changed in place.

    Returns:
        How many diagnoses were renamed.
    """
    renamed = 0
    for encounter, diagnosis in the_episodes_after_the_first(
            A_COMA_OF_HYPOTHYROIDISM, A_SEPARATE_COMA_IS_AFTER_DAYS, encounters):
        diagnosis["name"] = WHAT_A_LATER_EPISODE_DESCRIBES
        diagnosis["icd10_code"] = HYPOTHYROIDISM_UNSPECIFIED
        planned = the_planned_event(
            timeline, int((encounter.get("metadata") or {}).get("event_index") or 0))
        the_prose_renamed(encounter, planned)
        _highlights_renamed(planned)
        renamed += 1
    return renamed


def said_to_be_a_relapse(encounters: Any) -> int:
    """Names a later episode of tuberculosis the relapse it is.

    Args:
        encounters: The patient's visits, changed in place.

    Returns:
        How many diagnoses were renamed.
    """
    renamed = 0
    for _, diagnosis in the_episodes_after_the_first(
            ACTIVE_PULMONARY_TB, A_SEPARATE_TB_EPISODE_IS_AFTER_DAYS, encounters):
        name = str(diagnosis.get("name") or "")
        if A_LATER_EPISODE_ALREADY.search(name):
            continue
        diagnosis["name"] = AS_A_RELAPSE.format(name[0].lower() + name[1:])
        renamed += 1
    return renamed


def renamed_for(encounters: Any, timeline: Any = None) -> Counter:
    """Names each of one patient's later episodes what it is.

    Args:
        encounters: The patient's visits, changed in place.
        timeline: The patient's planned timeline, changed in place.

    Returns:
        What was renamed.
    """
    changed: Counter = Counter()
    comas = the_later_coma_renamed(encounters, timeline)
    if comas:
        changed["a second myxoedema coma named for what the note describes"] += comas
    relapses = said_to_be_a_relapse(encounters)
    if relapses:
        changed["a later episode of tuberculosis named as a relapse"] += relapses
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Names each of one cohort's later episodes what it is.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What was renamed.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    changed: Counter = Counter()
    for patient in patients:
        changed.update(renamed_for(emr.get(patient["mrn_no"]),
                                   patient.get("expected_event_timeline")))
    if changed and not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patient_file, patients)
    return dict(changed)


def main() -> None:
    """Name every later episode the illness its own record describes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
