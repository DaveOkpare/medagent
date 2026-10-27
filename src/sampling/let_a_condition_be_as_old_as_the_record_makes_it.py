"""
Takes two histories back to the age their own records allow.

**A dyslipidaemia diagnosed two years after it was being treated.** Grace's lipid panel is read as
new sixty months ago: "A routine lipid panel returned elevated, adding dyslipidemia to her
conditions. She was started on a statin", and the note has her "taking the newly added
atorvastatin". Her own record had already assessed it twice. The visit of seven years ago reads
"lipid profile remains dyslipidaemic", "elevated total cholesterol, LDL, low HDL and raised
triglycerides", and plans to "monitor dyslipidaemia"; the visit of sixty-six months ago lists
"Dyslipidaemia -- stable" and "Continue statin therapy". The visit that announces it says so
itself, two sentences later: the LDL is high "despite statin therapy". So the panel is a review
that found her still above target, not the day the disease began, and the statin is continued
rather than started.

**A low vision of many years in an eye that corrected to 6/6 ten months before.** Beatrice is
seen twice for low vision, at six months and at five, with a best-corrected acuity of 6/60 in both
eyes, a nystagmus, and a history given as "longstanding", "poor for many years" and unchanged --
one of the notes comparing it with "the assessment performed two years ago", which is not a visit
her record holds. The eye assessment it does hold is sixteen months ago: an acuity of 6/18
correcting to 6/6 on pinhole, normal pupils, red reflex and fundi, and a presbyopic refractive
error. A pinhole does not lift a lifelong 6/60 to 6/6, and a nystagmus is not acquired between two
clinic visits without a cause the record never records.

So the duration claims go and the nystagmus with them, and the comparison names the refraction
that was actually done. What is left is what two visits examined and planned for: an acuity of
6/60 that correction no longer reaches, no treatable cataract, a stable fundus, and a
rehabilitation referral. Why she lost it is not recorded, which is ordinary; that she lost it
after an eye that corrected to 6/6 is what the record can support.

Usage:
    python src/sampling/let_a_condition_be_as_old_as_the_record_makes_it.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# A visit's own prose: the visit, the field, the passage and what the record lets it say.
AS_THE_NOTE_READS: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "PT000093": ((5, "subjective", "taking the newly added atorvastatin daily",
                  "taking her atorvastatin daily"),
                 (5, "plan", "obtain baseline liver function tests",
                  "obtain liver function tests")),
    "PT000184": ((15, "subjective", "her longstanding poor vision continues to limit",
                  "her poor vision continues to limit"),
                 (15, "objective", "6/60 in both eyes with a nystagmus, no evidence",
                  "6/60 in both eyes, no evidence"),
                 (15, "assessment",
                  "Compared with the assessment performed two years ago, there has been no "
                  "deterioration in acuity or ocular pathology.",
                  "Compared with the refraction ten months ago, when her acuity corrected to 6/6 "
                  "on pinhole testing, this is a loss that correction no longer reaches."),
                 (17, "subjective", "her eyesight has been poor for many years",
                  "her eyesight has been poor since last year"),
                 (17, "objective", "6/60 in each eye, the presence of nystagmus, no evidence",
                  "6/60 in each eye, no evidence")),
}

# The timeline, which says the same things again: the visit, the passage and its reading.
AS_THE_SUMMARY_READS: Dict[str, Tuple[Tuple[int, str, str], ...]] = {
    "PT000093": ((5, "adding dyslipidemia to her conditions. She was started on a statin, and the "
                  "family discussed the added cost together",
                  "with her dyslipidaemia still above target. Her statin was continued, and the "
                  "family discussed its cost together"),
                 (5, "took on the added responsibility of tracking a third medication",
                  "continues to take responsibility for tracking her three medications")),
    "PT000184": ((15, "with long-standing poor vision limiting reading, school or work and "
                  "mobility, reviewed last 2 years ago",
                  "with poor vision limiting reading, school or work and mobility, reviewed last "
                  "10 months ago"),
                 (15, "6/60 both eyes, nystagmus, no treatable cataract",
                  "6/60 both eyes, no treatable cataract"),
                 (17, "with long-standing poor vision limiting reading",
                  "with poor vision limiting reading"),
                 (17, "6/60 both eyes, nystagmus, no treatable cataract",
                  "6/60 both eyes, no treatable cataract")),
}


def _the_visit(encounters: Any, event_index: int) -> Optional[Dict[str, Any]]:
    """One patient's visit by its event index, or `None` where they do not hold it."""
    for visit in encounters or []:
        if visit["metadata"]["event_index"] == event_index:
            return visit
    return None


def the_note_corrected(record: Tuple[str, Any], tally: Counter) -> int:
    """Take one patient's notes back to the history their record allows, in place.

    Args:
        record: The patient's medical record number and their visits.
        tally: What was corrected, updated in place.

    Returns:
        How many passages were corrected.
    """
    mrn, encounters = record
    corrected = 0
    for event_index, field, was, instead in AS_THE_NOTE_READS.get(mrn, ()):
        written = ((_the_visit(encounters, event_index) or {}).get("note") or {}).get("note") or {}
        if was not in str(written.get(field) or ""):
            continue
        written[field] = str(written[field]).replace(was, instead)
        tally["a passage claiming a history the record refutes"] += 1
        corrected += 1
    return corrected


def the_timeline_corrected(patient: Dict[str, Any], tally: Counter) -> int:
    """Bring one patient's summaries and highlights to what their notes now say, in place.

    Args:
        patient: The patient, corrected in place.
        tally: What was corrected, updated in place.

    Returns:
        How many entries were corrected.
    """
    corrected = 0
    for event_index, was, instead in AS_THE_SUMMARY_READS.get(patient["mrn_no"], ()):
        for entry in patient.get("expected_event_timeline") or []:
            if entry.get("event_index") != event_index:
                continue
            if was in str(entry.get("encounter_summary") or ""):
                entry["encounter_summary"] = str(entry["encounter_summary"]).replace(was, instead)
                tally["a summary claiming a history the record refutes"] += 1
                corrected += 1
            corrected += _the_highlights_corrected(entry, (was, instead), tally)
    return corrected


def _the_highlights_corrected(entry: Dict[str, Any], correction: Tuple[str, str],
                              tally: Counter) -> int:
    """Make one planned event's highlights say what its summary now says, in place."""
    was, instead = correction
    corrected = 0
    for heading, stated in (entry.get("key_highlights") or {}).items():
        for position, said in enumerate(stated or []):
            if isinstance(said, str) and was in said:
                entry["key_highlights"][heading][position] = said.replace(was, instead)
                tally["a highlight claiming a history the record refutes"] += 1
                corrected += 1
    return corrected


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort's histories.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    roster = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    charted = sum(the_note_corrected(record, tally) for record in emr.items())
    planned = sum(the_timeline_corrected(patient, tally) for patient in roster)
    if not dry_run:
        if charted:
            write(DATA_DIR / emr_file, emr)
        if planned:
            write(DATA_DIR / patient_file, roster)
    return tally


def main() -> None:
    """Let every condition be as old as the record makes it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
