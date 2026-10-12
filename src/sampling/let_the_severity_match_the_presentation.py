"""
Stops a visit calling a presentation life-threatening when its own note says it is not.

A review of this corpus read its catastrophe load as inflated: one visit in eight labelled life
threatening, four in five patients carrying at least one, a hundred and twenty carrying three or
more. Reading the notes shows the load is mostly real -- of eleven hundred and eighty-nine such
visits, seven hundred and fifty are arrivals at an emergency department and three hundred and
seventy-four are admissions to intensive care, and their notes describe resuscitation. Those labels
are honest and this pass leaves them alone.

Fifty-two are not, and each gives itself away in the diagnosis it is coded as.

Fifteen are coded "uncomplicated falciparum malaria". Uncomplicated is not a loose word: it is the
term the WHO uses for malaria without any of the danger signs that define the severe form, and
every one of these notes says so in the same sentence that calls the episode life-threatening --
"presenting as a life-threatening febrile illness but without WHO danger signs". Their blood
pressures are around 117/76, their pulses in the eighties, their saturations 97 per cent, and their
anaemia is called mild in the assessment. The corpus codes uncomplicated malaria as mild eighty-
seven times and moderate twenty-six; these fifteen become moderate, since they do run a fever of
39 degrees, and the bolted-on phrase comes out of the prose with the label.

Fifteen are coded "hypertensive urgency". Urgency is the word that distinguishes severely raised
blood pressure without organ damage from the emergency that has it, and one of these assessments
says it outright: "no clinical or laboratory evidence of acute renal injury or neuro deficit,
making a true hypertensive emergency less likely". The corpus codes hypertensive urgency as severe
twenty-six times, which is right, and these fifteen join them.

Separately, twelve notes open by saying the patient has come for a booked review -- "returns for
review of investigations", "presents for follow-up of the dog bite" -- while the visit is recorded
at an emergency department. Reading them splits them in two.

Nine are reviews and the setting is what is wrong. A boy collecting a normal CT report, a woman
whose thigh has been in a Thomas splint for ten months, a wound granulating a month after a dog
bite, an ankle back to full weight-bearing: a patient who attends an appointment does not attend
through the emergency door, so those move to the clinic. A patient who walks in to a booked
appointment is also not in extremis, so a review still labelled life threatening becomes severe.

Three are arrivals and the opening sentence is what is wrong. PT000053's note denies melaena in its
first sentence while its own rectal examination finds it, and calls the patient generally well
while finding him pale and tachycardic. PT000178's is the same picture in another record.
PT000159's second sentence describes a quadriparesis that has spread over five days to all four
limbs with a weak cough and a falling vital capacity, which is Guillain-Barre syndrome heading for
a ventilator and not a results appointment. Those three keep the emergency department and have
their opening rewritten as the arrival the rest of the note describes.

Checked and left alone. Twenty-six visits labelled severe and coded as hypertensive urgency are
correct: the blood pressure is severely raised and there is no organ damage, which is what the two
words together mean. And the catastrophe load itself stands: correcting these labels moves it from
13.4 per cent to 13.1, because the notes behind the rest of it describe real resuscitation.

Usage:
    python src/sampling/let_the_severity_match_the_presentation.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.the_plan_beside_each_visit import kept_in_step, the_planned_event

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# The corpus writes a non-breaking hyphen inside a word, so a pattern that wants one accepts any.
A_HYPHEN = r"[‐-―-]"
LIFE_THREATENING = "Life Threatening"
# What a diagnosis's own name says about how severe it is, and the severity that goes with it. The
# corpus's own coding of each of these conditions elsewhere decides which severity.
A_NAME_THAT_RULES_OUT_AN_EMERGENCY: Tuple[Tuple[re.Pattern, str], ...] = (
    # "Uncomplicated" is the WHO's term for malaria without any danger sign.
    (re.compile(r"uncomplicated.{0,30}malaria|malaria.{0,20}uncomplicated", re.I), "Moderate"),
    # "Urgency" is the term for severely raised blood pressure without organ damage.
    (re.compile(r"hypertensive urgency", re.I), "Severe"),
)
# What a note says in its opening when the patient has come for a booked review.
A_SCHEDULED_REVIEW = re.compile(
    rf"(?:presents?|attends?|comes?|returns?|seen|reviewed|here)\s+(?:today\s+)?"
    rf"(?:to the clinic\s+)?for\s+(?:a\s+|his\s+|her\s+|their\s+|routine\s+|scheduled\s+)*"
    rf"(?:follow{A_HYPHEN}?\s?up|review|re{A_HYPHEN}?assessment)", re.I)
# How much of the opening is read, which is where a note says what kind of visit this is.
THE_OPENING_OF_A_NOTE = 420
THE_EMERGENCY_DOOR = re.compile(r"emergency", re.I)
A_REVIEW_HAPPENS_AT = "Outpatient Clinic"
# The worst a patient can be who has walked in to a booked appointment.
A_REVIEW_IS_AT_MOST = "Severe"
# The qualifier comes out of the prose with the label. Longest first, so the general rule does not
# leave a fragment of a phrase the specific rule would have taken whole.
NO_LONGER_LIFE_THREATENING: Tuple[Tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pattern.replace("-", A_HYPHEN + "?"), re.I), replacement) for pattern, replacement in (
        (rf"presenting as a life-threatening acute episode", "presenting as an acute episode"),
        (rf"a life-threatening febrile episode", "an acute febrile episode"),
        (rf"a life-threatening febrile illness", "an acute febrile illness"),
        (rf"a life-threatening acute episode", "an acute episode"),
        (rf"a life-threatening episode", "an acute episode"),
        (rf"a life-threatening context", "an acute context"),
        (rf"with life-threatening fever", "with a high fever"),
        (rf"life-threatening presentation", "acute presentation"),
    ))
# One visit read on its own, where the note settles what no rule could: PT000421's eighth visit is
# a man collecting normal results who has had no further seizures since the cluster that brought
# him in.
WHAT_THESE_VISITS_SHOULD_SAY: Dict[Tuple[str, int], str] = {("PT000421", 8): "Stable"}
# Three visits whose opening sentence calls them a review while everything else in them is an
# arrival. PT000053's note denies melaena in its first sentence and its own rectal examination
# finds it; PT000178's is the same patient's picture in another record; PT000159's second sentence
# describes a quadriparesis spreading over five days with a weak cough and a falling vital
# capacity, which is Guillain-Barre heading for a ventilator, not a results appointment. The
# opening is what is wrong, so the opening is what changes -- and once it reads as the arrival it
# was, the rule that moves reviews out of the emergency department no longer touches it.
THE_EMERGENCY_DEPARTMENT = "Emergency Department"
AN_ARRIVAL_NOT_A_REVIEW: Dict[Tuple[str, int], Tuple[Tuple[str, str], ...]] = {
    ("PT000053", 17): ((
        "Patient returns for review of investigations. He reports intermittent epigastric burning "
        "pain, denies any hematemesis, new melena, fever, or dysphagia. He feels generally well "
        "and has been able to eat small meals.",
        "Jean was brought to the emergency department with two weeks of burning epigastric pain "
        "that wakes him at night and eases with food, and with black tarry stools passed over the "
        "past two days. He has had no haematemesis, no fever and no difficulty swallowing, but has "
        "managed only small meals and says he feels weak on standing."),),
    ("PT000178", 23): (
        ("Betty returns for review of investigations. She reports a two\u2011week history",
         "Betty was brought to the emergency department having passed black tarry stools over the "
         "past two days. She reports a two\u2011week history"),
        ("recent passage of black tarry stools, but no vomiting or dysphagia",
         "no vomiting and no dysphagia"),
        ("her prescribed omeprazole infusion", "her prescribed omeprazole tablets"),
    ),
    ("PT000159", 13): ((
        "Ms Houngbedji returns for a review after the cerebrospinal fluid and serum investigations "
        "were completed.",
        "Ms Houngbedji was brought to the emergency department unable to stand or walk unaided."),),
}
# A weight typed twice over, in two of the notes this pass already has open.
A_WEIGHT_TYPED_TWICE = tuple(
    (re.compile(rf"weight {re.escape(whole)}\.0 kg", re.I), f"weight {whole} kg")
    for whole in ("77.5", "69.5"))


def _named(encounter: Dict[str, Any]) -> Sequence[str]:
    """Everything a visit is coded for."""
    return [str(item.get("name") or "")
            for item in (encounter.get("metadata") or {}).get("diagnoses") or []]


def _opening(encounter: Dict[str, Any]) -> str:
    """How a visit's note opens, which is where it says what kind of visit it is."""
    note = (encounter.get("note") or {}).get("note") or {}
    return str(note.get("subjective") or "")[:THE_OPENING_OF_A_NOTE]


def is_a_scheduled_review(encounter: Dict[str, Any]) -> bool:
    """Whether a note's own opening says the patient came for a booked review.

    Args:
        encounter: One visit.

    Returns:
        `True` if the note opens by saying this is a review.
    """
    return bool(A_SCHEDULED_REVIEW.search(_opening(encounter)))


def the_severity_its_coding_allows(named: Sequence[str]) -> Optional[str]:
    """The severity a visit's own diagnoses leave room for, where they rule out an emergency.

    Every diagnosis coded must rule it out, because one severe condition beside a mild one makes
    the visit severe.

    Args:
        named: Everything the visit is coded for.

    Returns:
        The severity, or `None` if the coding settles nothing.
    """
    if not named or not all(named):
        return None
    for rules_it_out, severity in A_NAME_THAT_RULES_OUT_AN_EMERGENCY:
        if all(rules_it_out.search(name) for name in named):
            return severity
    return None


def the_severity_of(mrn: str, encounter: Dict[str, Any]) -> Optional[str]:
    """The severity a visit should carry, where its own record contradicts the one it has.

    Args:
        mrn: The patient's record number.
        encounter: One visit.

    Returns:
        The severity it should carry, or `None` to leave it.
    """
    metadata = encounter.get("metadata") or {}
    read_by_hand = WHAT_THESE_VISITS_SHOULD_SAY.get((mrn, int(metadata.get("event_index") or 0)))
    if read_by_hand:
        return read_by_hand
    if str(metadata.get("severity") or "") != LIFE_THREATENING:
        return None
    allowed = the_severity_its_coding_allows(_named(encounter))
    if allowed:
        return allowed
    return A_REVIEW_IS_AT_MOST if is_a_scheduled_review(encounter) else None


def _prose_follows(encounter: Dict[str, Any]) -> int:
    """Takes the life-threatening qualifier out of a note whose label has gone.

    Args:
        encounter: One visit.

    Returns:
        How many of the note's fields changed.
    """
    note = (encounter.get("note") or {}).get("note") or {}
    changed = 0
    for field, written in list(note.items()):
        if not isinstance(written, str):
            continue
        corrected = written
        for qualifier, instead in NO_LONGER_LIFE_THREATENING + A_WEIGHT_TYPED_TWICE:
            corrected = qualifier.sub(instead, corrected)
        if corrected != written:
            note[field] = corrected
            changed += 1
    return changed


def read_as_an_arrival(mrn: str, encounter: Dict[str, Any]) -> int:
    """Rewrites an opening that calls an arrival a review, and puts the visit back at the door.

    Args:
        mrn: The patient's record number.
        encounter: One visit, changed in place.

    Returns:
        How many fields changed.
    """
    metadata = encounter.get("metadata") or {}
    instead = AN_ARRIVAL_NOT_A_REVIEW.get((mrn, int(metadata.get("event_index") or 0)))
    if instead is None:
        return 0
    changed = 0
    if metadata.get("setting") != THE_EMERGENCY_DEPARTMENT:
        metadata["setting"] = THE_EMERGENCY_DEPARTMENT
        changed += 1
    note = (encounter.get("note") or {}).get("note") or {}
    written = str(note.get("subjective") or "")
    corrected = written
    for review, arrival in instead:
        corrected = corrected.replace(review, arrival)
    if corrected != written:
        note["subjective"] = corrected
        changed += 1
    return changed


def settled_for(mrn: str, encounters: Any, timeline: Any = None) -> Counter:
    """Lets each of one patient's visits carry the severity and setting its note describes.

    Args:
        mrn: The patient's record number.
        encounters: The patient's visits, changed in place.
        timeline: The patient's planned timeline, kept in step with the record.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    for encounter in encounters or []:
        metadata = encounter.get("metadata") or {}
        put_back = read_as_an_arrival(mrn, encounter)
        if put_back:
            changed["an arrival that had been written as a review"] += put_back
        was = str(metadata.get("severity") or "")
        severity = the_severity_of(mrn, encounter)
        touched = False
        if severity and severity != was:
            metadata["severity"] = severity
            changed[f"{was} -> {severity}"] += 1
            changed["note followed the label"] += _prose_follows(encounter)
            touched = True
        if put_back:
            touched = True
        elif is_a_scheduled_review(encounter) and THE_EMERGENCY_DOOR.search(
                str(metadata.get("setting") or "")):
            metadata["setting"] = A_REVIEW_HAPPENS_AT
            changed["a booked review moved out of the emergency department"] += 1
            touched = True
        in_step = kept_in_step(
            the_planned_event(timeline, int(metadata.get("event_index") or 0)),
            metadata) if touched else 0
        if in_step:
            changed["the plan kept in step"] += in_step
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Lets one cohort's severities match what its notes describe.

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
        changed.update(settled_for(patient["mrn_no"], emr.get(patient["mrn_no"]),
                                   patient.get("expected_event_timeline")))
    if changed and not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patient_file, patients)
    return dict(changed)


def main() -> None:
    """Let every visit's severity match the presentation its note describes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
