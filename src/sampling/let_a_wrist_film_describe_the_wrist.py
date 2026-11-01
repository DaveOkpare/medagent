"""Let a wrist film describe the wrist, and let the fractured femur have a film of its own.

Fifteen encounters across fourteen records are built from one template: a fall from a height that
breaks the femoral shaft and, on the outstretched hand that broke the fall, the distal radius. Each
files two studies, a left wrist radiograph and a head CT, and each wrist study reads

    anatomical_site     Left wrist
    indication          Evaluate for fracture after fall onto outstretched hand
    clinical_impression Distal radius fracture
    description         Comminuted midshaft femoral fracture

A wrist film cannot show a femoral shaft. The description is the femur's, and the study that should
have carried it is absent: not one of the fifteen holds a film of the fractured bone, although it is
the diagnosis every one of them is coded for and the injury their plans splint, block and refer for
nailing. So the finding is not deleted, it is moved to a study of the femur that is written into the
record beside the wrist, and the wrist is described as what its own impression already says it is.

The imaging highlight is the one place the two studies were already told apart -- all fifteen read
"Left wrist XRAY: Distal radius fracture", which is correct -- so the femur is added there as well,
ahead of the wrist, because the thigh is what the visit turns on.

One of the fifteen quotes the mistake in prose. PT000209's visit 21 is the lone outpatient copy of
this template, a review of the splinted fracture rather than the fall itself, and its objective
recites "digital radiography of the left wrist (AP and lateral) described a comminuted mid-shaft
femoral fracture". That sentence is rewritten to name both films. The other fourteen say nothing
about which film showed what, so nothing else in their prose moves.

What this pass leaves alone. PT001140's visit 1 is the only other limb study whose description names
a bone its site does not: a femur film reporting "multiple acute and healed fractures of femur and
tibia consistent with chronic neglect". A long-leg radiograph of a small child shows both bones, and
reporting both is the finding -- it is the point of the study. Eight pelvic films describing a
cervical mass are the cervix, not the cervical spine; a film of a residual limb describing a femoral
osteotomy is describing the stump it is a film of; and a knee film reporting femoral osteophytes is
reporting the joint. None of those is a mismatch, and the detector that counted twenty-three of them
was reading a word list rather than an anatomy.

Usage:
    python src/sampling/let_a_wrist_film_describe_the_wrist.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_epilepsy_record_be_epilepsy_throughout import the_one_span

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

THE_WRIST_FILMED = "Left wrist"
THE_FEMUR_FILMED = "Left femur"
# The finding the wrist study carries and the femur study should.
THE_FEMORAL_FINDING = "Comminuted midshaft femoral fracture"
THE_WRIST_FINDING = ("Comminuted fracture of the distal radial metaphysis with dorsal angulation; "
                     "carpal alignment preserved")
THE_FEMORAL_IMPRESSION = "Comminuted mid‑shaft femoral fracture"
THE_FEMORAL_DESCRIPTION = ("Comminuted fracture of the mid‑shaft of the left femur with "
                           "lateral angulation; no implant in situ")
WHY_THE_FEMUR_WAS_FILMED = "Assess the thigh after a fall from a height"
THE_WRIST_HIGHLIGHTED = "Left wrist XRAY: Distal radius fracture"
THE_FEMUR_HIGHLIGHTED = f"Left femur XRAY: {THE_FEMORAL_IMPRESSION}"

# How many studies carry the femur's finding under the wrist's site, and the records they sit in.
STUDIES_DESCRIBING_THE_OTHER_BONE = 15
RECORDS_THEY_SIT_IN = 14


class AsTheObjectiveReads(NamedTuple):
    """The one passage that recites which film showed the femoral fracture."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_OBJECTIVE_READS: Tuple[AsTheObjectiveReads, ...] = (
    AsTheObjectiveReads(
        "main", "PT000209", 21, "objective",
        "digital radiography of the left wrist (AP and lateral) described a comminuted "
        "mid‑shaft femoral fracture",
        "digital radiography of the left femur (AP and lateral) described a comminuted "
        "mid‑shaft femoral fracture, and of the left wrist a comminuted fracture of the "
        "distal radius"),
)


def it_carries_the_other_bone(study: Dict[str, Any]) -> bool:
    """Whether this study is a wrist film describing the femoral shaft.

    Args:
        study: One entry of an encounter's `imaging_results`.

    Returns:
        `True` for the fifteen the template built, `False` for every other study.
    """
    return (str(study.get("anatomical_site") or "") == THE_WRIST_FILMED
            and str(study.get("description") or "") == THE_FEMORAL_FINDING)


def the_femur_filmed(wrist: Dict[str, Any]) -> Dict[str, Any]:
    """The study of the fractured bone, written in the shape the wrist's own study uses.

    Args:
        wrist: The wrist study whose modality and view the femur film shares.

    Returns:
        A new study of the left femur.
    """
    return {"modality": wrist.get("modality"),
            "anatomical_site": THE_FEMUR_FILMED,
            "view": wrist.get("view"),
            "clinical_impression": THE_FEMORAL_IMPRESSION,
            "indication": WHY_THE_FEMUR_WAS_FILMED,
            "description": THE_FEMORAL_DESCRIPTION}


def the_studies_settled(encounter: Dict[str, Any]) -> int:
    """Give the wrist film its own finding and the femur a film of its own.

    Args:
        encounter: One visit, edited in place.

    Returns:
        How many wrist studies were corrected.
    """
    studies: List[Dict[str, Any]] = encounter.get("imaging_results") or []
    settled = 0
    for where, study in enumerate(list(studies)):
        if not it_carries_the_other_bone(study):
            continue
        study["description"] = THE_WRIST_FINDING
        if not any(str(one.get("anatomical_site") or "") == THE_FEMUR_FILMED for one in studies):
            studies.insert(where, the_femur_filmed(study))
        settled += 1
    return settled


def the_highlights_settled(planned: Optional[Dict[str, Any]]) -> int:
    """Name the femur film among the studies the visit's plan highlights.

    Args:
        planned: The visit's entry in `expected_event_timeline`, or `None`.

    Returns:
        1 if the highlight was added, 0 if it was already there or there is nothing to add to.
    """
    if not planned:
        return 0
    highlights = (planned.get("key_highlights") or {}).get("imaging_highlights")
    if not isinstance(highlights, list) or THE_FEMUR_HIGHLIGHTED in highlights:
        return 0
    if THE_WRIST_HIGHLIGHTED not in highlights:
        return 0
    highlights.insert(highlights.index(THE_WRIST_HIGHLIGHTED), THE_FEMUR_HIGHLIGHTED)
    return 1


def the_passage_settled(encounters: List[Dict[str, Any]], row: AsTheObjectiveReads) -> int:
    """Rewrite the one passage that says which film showed the femoral fracture.

    Args:
        encounters: The record's whole chart.
        row: The passage as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    encounter = next((one for one in encounters
                      if (one.get("metadata") or {}).get("event_index") == row.at), None)
    if not encounter:
        return 0
    body = (encounter.get("note") or {}).get("note") or {}
    written = body.get(row.field)
    if not isinstance(written, str) or row.instead in written:
        return 0
    start, end = the_one_span(written, row.was, f"{row.mrn} visit {row.at}")
    body[row.field] = written[:start] + row.instead + written[end:]
    return 1


def _the_planned_visit(patient: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """The plan entry a visit was expanded from.

    Args:
        patient: The patient.
        at: The visit's event index.

    Returns:
        The planned entry, or `None` when the plan does not name that visit.
    """
    return next((one for one in patient.get("expected_event_timeline") or ()
                 if one.get("event_index") == at), None)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients_path, emr_path = DATA_DIR / patients_file, DATA_DIR / emr_file
    patients = json.loads(patients_path.read_text())
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}
    for patient in patients:
        mrn = str(patient["mrn_no"])
        encounters = emr.get(mrn) or []
        for encounter in encounters:
            moved = the_studies_settled(encounter)
            if not moved:
                continue
            counted["a wrist film describing the femoral shaft"] = counted.get(
                "a wrist film describing the femoral shaft", 0) + moved
            counted["a film of the fractured bone"] = counted.get(
                "a film of the fractured bone", 0) + moved
            counted["a highlight naming the femur film"] = counted.get(
                "a highlight naming the femur film", 0) + the_highlights_settled(
                    _the_planned_visit(patient, (encounter.get("metadata") or {})["event_index"]))
    for row in AS_THE_OBJECTIVE_READS:
        if row.cohort != cohort or row.mrn not in emr:
            continue
        counted["a passage naming the wrong film"] = counted.get(
            "a passage naming the wrong film", 0) + the_passage_settled(emr[row.mrn], row)
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a wrist film describe the wrist."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
