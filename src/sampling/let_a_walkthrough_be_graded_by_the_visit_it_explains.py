"""
Grades one walkthrough by the visit it explains instead of by the admission linked beside it.

A segment that cites two visits takes its severity and its acuity from one of them. Four hundred
and eighty segments cite more than one, and seventy-six are graded above the worst their own
topic's visit ever was, which is almost always right: a chronic kidney disease walkthrough linked
to the acute-on-chronic injury that put the patient in hospital is about that injury, and a care
plan built "now that the last admission is behind them" is graded by the admission it follows.
Nine of the ten whose second visit is a different illness altogether are those care plans, and they
keep their grading.

The tenth is not a care plan. Salum's segment is a walkthrough of his twelve-month obesity
follow-up, and it quotes that visit's summary in full: he "had returned to his weight management
trajectory after the busy season eased", the adjusted plan "was working well for him", his "overall
health markers were reassuring". The visit is recorded stable and chronic. The segment is graded
life-threatening and acute, which is the typhoid fever that took him to the emergency department
four months later -- a visit the brief never mentions and the obesity has nothing to do with.

So the grading comes back to the visit the brief explains, the complexity tier follows the acuity
the way `schema.base.derive_complexity_tier` says it must, and the typhoid link goes: a walkthrough
cites the visit it walks through.

`let_the_brief_say_what_the_segment_holds` then settles the brief's own acute-on-chronic clause,
which answers to the tier.

Usage:
    python src/sampling/let_a_walkthrough_be_graded_by_the_visit_it_explains.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from schema.base import AcuityLevel, ComorbidityBurden, SeverityLevel, derive_complexity_tier

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("session_seeds.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "patient_eval.json")}


class AsTheVisitIsExplained(NamedTuple):
    """One segment, the visit its brief explains, and the visit it was graded from."""

    session_id: str
    segment_id: str
    explains: int
    graded_from: int
    severity: SeverityLevel
    acuity: AcuityLevel


AS_THE_VISIT_IS_EXPLAINED: Dict[str, Tuple[AsTheVisitIsExplained, ...]] = {
    "PT000205": (AsTheVisitIsExplained("S-006", "SEG-01", 7, 8, SeverityLevel.STABLE,
                                       AcuityLevel.CHRONIC_STABLE),),
}


def is_already_graded_by(segment: Dict[str, Any], reading: AsTheVisitIsExplained) -> bool:
    """Whether a segment already reads the visit it explains and nothing else.

    Args:
        segment: One session segment.
        reading: The visit it explains and the one it was graded from.

    Returns:
        `True` if this correction has already been applied.
    """
    return (segment["linked_emr_event_indices"] == [reading.explains]
            and segment["severity"] == reading.severity.value
            and segment["acuity"] == reading.acuity.value)


def the_segment_regraded(segment: Dict[str, Any], reading: AsTheVisitIsExplained,
                         burden: ComorbidityBurden) -> None:
    """Grade one segment by the visit its brief explains.

    Args:
        segment: The segment, corrected in place.
        reading: The visit it explains and the one it was graded from.
        burden: The patient's background comorbidity, which the complexity tier reads.

    Raises:
        ValueError: If the segment neither cites the visit it was graded from nor already carries
            this grading, so the segment in front of the pass is not the one it describes.
    """
    if reading.graded_from not in segment["linked_emr_event_indices"]:
        msg = (f"{reading.segment_id} neither cites visit {reading.graded_from} "
               f"nor is graded by visit {reading.explains}")
        raise ValueError(msg)
    segment["severity"] = reading.severity.value
    segment["acuity"] = reading.acuity.value
    segment["complexity"] = derive_complexity_tier(reading.acuity, burden).value
    segment["linked_emr_event_indices"] = [reading.explains]


def the_record_corrected(record: Dict[str, Any], patient: Dict[str, Any], tally: Counter) -> int:
    """Correct one patient's gradings.

    Args:
        record: One patient's session-seed record, corrected in place.
        patient: The biodata record that owns it.
        tally: What was corrected, updated in place.

    Returns:
        How many segments were regraded.
    """
    burden = ComorbidityBurden(patient["baseline_comorbidity_burden"])
    corrected = 0
    for reading in AS_THE_VISIT_IS_EXPLAINED.get(patient["mrn_no"], ()):
        for session in record.get("sessions") or []:
            if session["session_id"] != reading.session_id:
                continue
            for segment in session.get("segments") or []:
                if segment["segment_id"] != reading.segment_id:
                    continue
                if is_already_graded_by(segment, reading):
                    continue
                the_segment_regraded(segment, reading, burden)
                tally[f"a walkthrough graded by visit {reading.explains} rather than "
                      f"visit {reading.graded_from}"] += 1
                corrected += 1
    return corrected


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort's gradings.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    seed_file, patient_file = COHORT_FILES[cohort]
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    roster = {patient["mrn_no"]: patient
              for patient in json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))}
    tally: Counter = Counter()
    corrected = sum(the_record_corrected(record, roster[mrn], tally)
                    for mrn, record in seeds.items() if mrn in AS_THE_VISIT_IS_EXPLAINED)
    if corrected and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return tally


def main() -> None:
    """Let a walkthrough be graded by the visit it explains."""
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
