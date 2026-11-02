"""Let a deficit sit opposite the lesion its own record shows.

The motor pathway crosses, so a hemisphere lesion weakens the other side of the body. A right-sided
deficit beside a left-sided infarct is therefore the expected pair and not a fault; only an
uncrossed pair is one, and only the record's own imaging and coding can say which side the lesion
is on.

PT000456 is a post-stroke record whose authority is unambiguous. Visit 1 codes "Sequelae of
cerebrovascular disease, left hemiparesis" under I69.3, its own CT head reads "chronic
encephalomalacic changes in right MCA distribution", and eight of its eleven visits examine a
left-sided weakness. Four visits mirror some of it:

    visit 4     a "left hemispheric ischaemic stroke" with "persistent right-sided weakness" and
                "right hemiparesis" on examination.
    visit 6     "right-sided haemiparesis" on examination, and an assessment reading "a left-sided
                ischaemic stroke manifesting as right haemiparesis" -- crossed correctly in itself,
                and the wrong side for this patient.
    visit 7     a correct left-sided examination under "a left-sided cerebrovascular accident",
                so the lesion alone is mirrored.
    visit 10    "strength 4/5 in the right upper and lower extremities, 5/5 on the left", which
                inverts the examination of every other visit.

Visits 4 and 7 also date the stroke at "two years" and "three years" when visit 1, three years
before either, already put it three years back; both are re-read from visit 1.

PT001102 is an acute left MCA infarct whose examination reads "Right facial droop involving upper
and lower face, inability to raise right eyebrow". The side is right and so correct, but the
forehead is innervated from both hemispheres, so a cortical stroke spares it: an upper-face
weakness is a lower motor neuron sign and belongs to a facial nerve palsy, not to this infarct.

Usage:
    python src/sampling/let_a_deficit_sit_opposite_the_lesion_its_record_shows.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "emr.json", "eval": "emr_eval.json"}

VISITS_EXAMINING_THE_SIDE_THE_LESION_GIVES = 8
VISITS_MIRRORING_IT = 4


class AsTheSideReads(NamedTuple):
    """One passage naming a side, or a face, that its own record contradicts."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_SIDE_READS: Tuple[AsTheSideReads, ...] = (
    AsTheSideReads(
        "main", "PT000456", 4, "subjective",
        "two years after his left hemispheric ischaemic stroke",
        "nearly five years after his right hemispheric ischaemic stroke"),
    AsTheSideReads(
        "main", "PT000456", 4, "subjective",
        "He reports persistent right‑sided weakness and stiffness",
        "He reports persistent left‑sided weakness and stiffness"),
    AsTheSideReads(
        "main", "PT000456", 4, "objective",
        "reveals right hemiparesis with muscle power graded 4/5",
        "reveals left hemiparesis with muscle power graded 4/5"),
    AsTheSideReads(
        "main", "PT000456", 6, "objective",
        "shows right‑sided haemiparesis graded 4/5",
        "shows left‑sided haemiparesis graded 4/5"),
    AsTheSideReads(
        "main", "PT000456", 6, "assessment",
        "from a left‑sided ischaemic stroke manifesting as right haemiparesis",
        "from a right‑sided ischaemic stroke manifesting as left haemiparesis"),
    AsTheSideReads(
        "main", "PT000456", 7, "assessment",
        "following a left‑sided cerebrovascular accident three years ago",
        "following a right‑sided cerebrovascular accident five years ago"),
    AsTheSideReads(
        "main", "PT000456", 10, "objective",
        "strength 4/5 in the right upper and lower extremities, 5/5 on the left",
        "strength 4/5 in the left upper and lower extremities, 5/5 on the right"),
    AsTheSideReads(
        "main", "PT001102", 1, "objective",
        "Right facial droop involving upper and lower face, inability to raise right eyebrow.",
        "Right facial droop sparing the forehead, with eyebrow elevation preserved."),
)


def the_side_settled(encounters: Sequence[Dict[str, Any]], row: AsTheSideReads) -> int:
    """Let one passage name the side the record's own lesion gives.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the field and the passage as it reads.

    Returns:
        1 if the passage moved, 0 if it was already settled.

    Raises:
        ValueError: If the visit, the field or the passage is not there to correct.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        note = (encounter.get("note") or {}).get("note") or {}
        written = note.get(row.field)
        if not isinstance(written, str):
            msg = f"{row.mrn} visit {row.at} has no {row.field} to correct"
            raise ValueError(msg)
        if row.was not in written:
            if row.instead in written:
                return 0
            msg = f"{row.mrn} visit {row.at} {row.field} does not say {row.was!r}"
            raise ValueError(msg)
        note[row.field] = written.replace(row.was, row.instead)
        return 1
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let every deficit in one cohort sit opposite its lesion.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(emr_path.read_text())
    moved = 0
    for row in AS_THE_SIDE_READS:
        if row.cohort == cohort and row.mrn in emr:
            moved += the_side_settled(emr[row.mrn], row)
    counted = {"a passage naming a side its record contradicts": moved} if moved else {}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a deficit sit opposite the lesion its own record shows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
