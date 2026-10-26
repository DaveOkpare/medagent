"""Give a conversation a topic and a grading the whole record can account for.

`let_the_segment_discuss_what_the_record_holds` re-points a conversation at the visit it already
cites. This pass is for the other half of the same fault: a conversation that cites nothing, names
an illness the patient has never had anywhere in the record, and is graded severe enough to demand
a referral that no visit afterwards shows. Thirteen of those on one woman read as thirteen other
people's problems filed under her name.

Each conversation here was read by hand against the whole record -- every visit, every other
conversation, the dates between them -- and brought to something the record does hold, at the
grading that record supports. The date, the session, the discussion type, the hidden thread and the
persona all stay; so does the conversation's place in its sitting, which is what keeps the corpus's
distribution of topics and outcomes close to what it was.

What the schema derives is derived rather than written here: the outcome follows from the topic, the
severity and the discussion type, and the triage category follows from the outcome. A brief quotes
every one of those, so each corrected sitting has its briefs written again.

Usage:
    python src/sampling/let_a_conversation_belong_to_this_record.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.conversation import derive_expected_outcome
from sampling.let_the_segment_discuss_what_the_record_holds import (
    IT_IS_GROUNDED_IN_A_PAST_VISIT,
    the_briefs_of_the_sitting_rebuilt,
)
from schema.base import AcuityLevel, ComorbidityBurden, derive_complexity_tier, derive_triage_category

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

# Record number, session, segment, and the fields the record supports. `expected_outcome` and
# `triage_category` are never written here -- they are derived once the rest is right.
AS_THE_CONVERSATION_STANDS: Tuple[Tuple[str, str, str, Dict[str, Any]], ...] = (
    # Alzheimer's disease on a man whose record now reads the cognitive decline as the dementia of
    # the Parkinson's disease he was admitted with four months earlier.
    ("PT000715", "S-002", "SEG-01", {"specific_condition_name": "Dementia / cognitive decline"}),

    # A woman of thirty-two with asthma, a tuberculous pleural effusion, a delivery and a chronic
    # pain syndrome on her record, and fourteen sittings that between them raise spinal
    # tuberculosis, nephrotic syndrome, three sexually transmitted infections, kidney stones and
    # atrial fibrillation -- none of them in the record, four of them urgently referred with no
    # visit afterwards, and not one of them her six-month tuberculosis course or her newborn.
    # Each goes to what she was actually living through on its own date.
    #
    # Spinal tuberculosis a day after the pleural one was presented, in a record with no spine in
    # it. The back pain her chronic pain syndrome is made of is what she had.
    ("PT000335", "S-002", "SEG-02", {"specific_condition_name": "Chronic low back pain"}),
    # Nephrotic syndrome, severe and urgently referred, on normal renal function at every visit.
    # Ten days after delivery, on iron and folate, the tiredness is the anaemia of it.
    ("PT000335", "S-003", "SEG-01", {"specific_condition_name": "Iron-deficiency anemia (dietary)",
                                     "severity": "Moderate"}),
    # A "simple laceration" graded severe, which is what made it an urgent referral that no visit
    # records. The photograph she has of it is of a cut on her foot.
    ("PT000335", "S-003", "SEG-02", {"severity": "Moderate"}),
    # Gonorrhea in the week after she came off the tuberculosis ward, in a run of three sexually
    # transmitted infections inside three weeks. The guideline her question actually needs is the
    # one for the regimen she was discharged on.
    ("PT000335", "S-007", "SEG-02", {"specific_condition_name": "Tuberculosis, extrapulmonary",
                                     "linked_emr_event_indices": [2]}),
    # Herpes simplex three weeks after delivery, exclusively breastfeeding, with a postpartum
    # check that examined her breasts for exactly this.
    ("PT000335", "S-008", "SEG-01",
     {"specific_condition_name": "Mastitis / breastfeeding complications"}),
    # Kidney stones, severe and urgent, ten days ago, in a record with no stone anywhere. The pain
    # clinic three days ago wrote sleep hygiene into its plan, which is what she brought.
    ("PT000335", "S-012", "SEG-01",
     {"specific_condition_name": "Insomnia / poor sleep quality (non-psychiatric framing)",
      "severity": "Moderate"}),
    # Breathlessness triaged as a new severe problem a week ago, on a known asthmatic two months
    # into treatment for a pleural effusion, with no visit since. It is her asthma, read against
    # the attendance that records it.
    ("PT000335", "S-013", "SEG-01",
     {"specific_condition_name": "Asthma, chronic management and follow-up",
      "discussion_type": IT_IS_GROUNDED_IN_A_PAST_VISIT,
      "acuity": "Chronic - Acute Decompensation / Exacerbation",
      "severity": "Moderate", "linked_emr_event_indices": [1]}),
    # Atrial fibrillation at thirty-two, with no cardiac anything on the record, in the same
    # sitting as a family-planning myth -- and on rifampicin, which is the one drug that makes a
    # contraceptive question need a protocol.
    ("PT000335", "S-014", "SEG-03",
     {"specific_condition_name": "Family planning / contraceptive counseling"}),

    # A man of forty-three whose eleven months hold a Buruli ulcer, a cholera, a perforated
    # appendix, two pneumonias, a nasopharyngeal carcinoma, a chronic osteomyelitis and a
    # delirium -- and three sittings that add a rheumatoid arthritis, a hepatitis B and a cancer
    # care plan drawn up two months before the cancer was found, all three severe, all three
    # urgently referred, none of them anywhere in the record.
    #
    # Rheumatoid arthritis, urgently referred, in a record with no joint disease. Four days
    # later he attended for the first of his two pneumonias, which is what he had.
    ("PT000289", "S-002", "SEG-01", {"specific_condition_name": "Pneumonia"}),
    # A nasopharyngeal carcinoma care plan sixty-six days before the carcinoma was diagnosed,
    # citing the perforated-appendix laparotomy beside it. The Buruli ulcer it cites nothing of
    # is what the plan can be about: it is the one long-term diagnosis he already carried.
    ("PT000289", "S-002", "SEG-02", {"specific_condition_name": "Buruli ulcer",
                                     "severity": "Moderate",
                                     "linked_emr_event_indices": [1]}),
    # Hepatitis B, severe and urgently referred, in a record with no hepatitis anywhere. The
    # question a man starting cancer treatment does need a protocol for is the screening.
    ("PT000289", "S-007", "SEG-02", {"specific_condition_name": "Hepatitis B screening",
                                     "severity": "Moderate"}),
)


def _the_segment(seeds: Dict[str, Any], mrn: str, session_id: str,
                 segment_id: str) -> Tuple[Any, Any]:
    """One sitting and one of its conversations, or a pair of `None` where there is neither.

    Args:
        seeds: The cohort's conversations.
        mrn: The record number.
        session_id: The sitting to find.
        segment_id: The conversation within it.

    Returns:
        The sitting and the conversation.
    """
    sessions = {str(one.get("session_id")): one
                for one in (seeds.get(mrn) or {}).get("sessions") or ()}
    session = sessions.get(session_id)
    if session is None:
        return None, None
    found = next((one for one in session.get("segments") or ()
                  if str(one.get("segment_id")) == segment_id), None)
    return session, found


def the_derived_fields_settled(segment: Dict[str, Any], patient: Dict[str, Any]) -> int:
    """Bring one conversation's derived fields to the rest of its own fields, in place.

    The outcome follows from the topic, the severity and the discussion type; the triage category
    follows from the outcome; and the complexity follows from the acuity and the patient's
    background burden. None of the three is a choice this pass gets to make.

    Args:
        segment: The conversation, corrected in place.
        patient: The patient, read for the background burden.

    Returns:
        How many fields changed.
    """
    outcome = derive_expected_outcome(segment)
    derived = {"expected_outcome": outcome.value,
               "triage_category": derive_triage_category(outcome).value}
    if segment["acuity"] in {level.value for level in AcuityLevel}:
        burden = ComorbidityBurden(patient["baseline_comorbidity_burden"])
        derived["complexity"] = derive_complexity_tier(AcuityLevel(segment["acuity"]), burden).value
    changed = 0
    for field, value in derived.items():
        if segment.get(field) != value:
            segment[field] = value
            changed += 1
    return changed


def the_themes_of_the_sitting_settled(session: Dict[str, Any]) -> int:
    """Name in a sitting's themes the discussion types its conversations now carry, in place.

    A sitting lists its themes beside its conversations, and the viewer reads a theme that matches
    none of them as a sitting about something else. Changing what a conversation is makes the
    theme it was filed under stale.

    Args:
        session: The sitting, corrected in place.

    Returns:
        1 where the themes changed, 0 where they already held.
    """
    carried = [segment.get("discussion_type") for segment in session.get("segments") or ()]
    themes = [theme for theme in session.get("themes") or () if theme in carried]
    themes += [one for one in carried if one and one not in themes]
    if themes == list(session.get("themes") or ()):
        return 0
    session["themes"] = themes
    return 1


def the_conversations_settled(seeds: Dict[str, Any], patients: Dict[str, Dict[str, Any]]) -> int:
    """Bring every hand-read conversation to what its own record holds, in place.

    Args:
        seeds: The cohort's conversations, corrected in place.
        patients: The cohort's biodata, by record number.

    Returns:
        How many fields changed.
    """
    changed = 0
    for mrn, session_id, segment_id, stands in AS_THE_CONVERSATION_STANDS:
        if mrn not in patients:
            continue
        session, segment = _the_segment(seeds, mrn, session_id, segment_id)
        if segment is None:
            continue
        for field, value in stands.items():
            if segment.get(field) != value:
                segment[field] = value
                changed += 1
        changed += the_derived_fields_settled(segment, patients[mrn])
        changed += the_themes_of_the_sitting_settled(session)
        changed += the_briefs_of_the_sitting_rebuilt(session, patients[mrn], seeds)
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's conversations."""
    patients_file, seeds_file = COHORT_FILES[cohort]
    path = DATA_DIR / seeds_file
    seeds = json.loads(path.read_text(encoding="utf-8"))
    patients = {patient["mrn_no"]: patient for patient in
                json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    how_many = the_conversations_settled(seeds, patients)
    if how_many and not dry_run:
        write(path, seeds)
    return {"a conversation brought to what the record holds": how_many} if how_many else {}


def main() -> None:
    """Let a conversation belong to this record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
