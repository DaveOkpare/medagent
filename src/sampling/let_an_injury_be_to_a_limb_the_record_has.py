"""Let an injury be to a limb the record has not already removed.

Sixteen passages across six records describe a left or right limb on the side the record has
amputated. Twelve of them are the chart working properly: two are the amputating visit itself,
describing the leg it took, and ten are venous leg ulcers of a left lower leg and ankle five and
six years before the amputation that followed them. A limb can be described right up to the day it
is removed.

Four are not. A dog bite to the left calf and an inversion injury to the left ankle, six weeks and
forty-five days ago, in a woman whose left leg was amputated above the knee eleven months before.
A superficial cut to the left lower leg, radiographed and reported as the left lower leg, six
months after a landmine took that leg below the knee. And burns "to the right hand and left foot"
in a man whose left leg has been amputated below the knee long enough for his prosthetic socket to
have been reviewed six months earlier.

In each the amputation is the richly recorded side -- a problem-list entry, a coded absence, a
stump examination, a prosthesis review, a radiograph of the residual limb -- and the injury is one
visit. So the injury changes sides. The leg that is there takes the dog bite, the sprain, the cut
and the burn, and the radiograph's anatomical site and the coded diagnosis follow the prose.

One of the four also reads as though the injury caused the amputation, because the record's
problem list names an electrical injury as the cause and this visit is an electrical injury four
months ago, while the prosthesis review it would have to precede is six months older. The
amputation is from his working life and the problem-list entry belongs to
`let_the_record_say_what_took_the_limb`, so the entry is left where it is and this visit says in
one clause that the amputation is long-standing and was not involved.

Usage:
    python src/sampling/let_an_injury_be_to_a_limb_the_record_has.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

THE_SUMMARY = "the planned summary"
THE_NOTE_HIGHLIGHTS = "the planned note highlights"
THE_CODED_NAME = "the coded diagnosis"
THE_IMAGED_SITE = "the imaged anatomical site"

# Which side a record's amputation took, and where the record says so.
AS_THE_AMPUTATION_IS_SIDED = re.compile(
    r"\b(left|right)[‑\- ](?:above|below)[‑\- ]knee amputation"
    r"|\b(left|right) (?:lower[‑\- ]limb|residual limb|lower leg) amputation"
    r"|amputation of (?:the )?(left|right)\b"
    r"|traumatic amputation of (?:the )?(left|right)\b", re.IGNORECASE)
# A part of the leg that is gone once it is amputated above or below the knee.
IT_IS_BELOW_THE_AMPUTATION = re.compile(r"foot|toe|ankle|calf|shin|lower leg", re.IGNORECASE)
# What a visit says once the limb is off. The earliest of these dates the amputation, which a
# coded "amputation of" alone does not: a record may only ever say "acquired absence of lower
# limb" or examine a stump, years after the leg went.
IT_EVIDENCES_THE_AMPUTATION = re.compile(
    r"amputation of|traumatic amputation|acquired absence|residual limb|\bstump\b|prosthe",
    re.IGNORECASE)


class AsTheSideReads(NamedTuple):
    """One passage putting an injury on the side the record has amputated."""

    cohort: str
    mrn: str
    at: int
    where: str
    was: str
    instead: str


AS_THE_SIDE_READS: Tuple[AsTheSideReads, ...] = (
    AsTheSideReads("main", "PT000325", 16, "subjective",
                   "an inversion injury to the left ankle yesterday",
                   "an inversion injury to the right ankle yesterday"),
    AsTheSideReads("main", "PT000325", 17, "subjective",
                   "reporting a dog bite to the left calf",
                   "reporting a dog bite to the right calf"),
    AsTheSideReads("main", "PT000325", 17, "objective",
                   "Examination of the left calf reveals",
                   "Examination of the right calf reveals"),
    AsTheSideReads("main", "PT000325", 17, THE_SUMMARY,
                   "Two puncture wounds with bleeding on the left calf",
                   "Two puncture wounds with bleeding on the right calf"),
    AsTheSideReads("main", "PT000325", 17, THE_NOTE_HIGHLIGHTS,
                   "Two puncture wounds with bleeding on the left calf, no tendon or vessel "
                   "involvement, no signs of infection",
                   "Two puncture wounds with bleeding on the right calf, no tendon or vessel "
                   "involvement, no signs of infection"),
    AsTheSideReads("main", "PT000418", 10, "subjective",
                   "a minor cut on his left lower leg sustained yesterday",
                   "a minor cut on his right lower leg sustained yesterday"),
    AsTheSideReads("main", "PT000418", 10, "objective",
                   "Examination of the left lower leg reveals",
                   "Examination of the right lower leg reveals"),
    AsTheSideReads("main", "PT000418", 10, "objective",
                   "(AP and lateral) of the left lower leg shows",
                   "(AP and lateral) of the right lower leg shows"),
    AsTheSideReads("main", "PT000418", 10, "assessment",
                   "soft tissue injury of the left lower leg",
                   "soft tissue injury of the right lower leg"),
    AsTheSideReads("main", "PT000418", 10, THE_CODED_NAME,
                   "Minor superficial soft tissue injury of left lower leg",
                   "Minor superficial soft tissue injury of right lower leg"),
    AsTheSideReads("main", "PT000418", 10, THE_IMAGED_SITE, "Left lower leg", "Right lower leg"),
    AsTheSideReads("main", "PT000441", 26, "subjective",
                   "He sustained burns to the right hand and left foot",
                   "He sustained burns to the right hand and right foot, his left leg having been "
                   "amputated below the knee years ago"),
    AsTheSideReads("main", "PT000441", 26, "objective",
                   "burn marks on the right hand and left foot",
                   "burn marks on the right hand and right foot"),
)


def the_side_the_record_amputated(encounters: Sequence[Dict[str, Any]],
                                  conditions: Sequence[str]) -> Optional[str]:
    """Which side a record's amputation took, as the record states it.

    Args:
        encounters: The patient's visits.
        conditions: Their problem list.

    Returns:
        "left", "right", or `None` where the record states no amputation or no side.
    """
    said = json.dumps(encounters, ensure_ascii=False) + json.dumps(list(conditions),
                                                                   ensure_ascii=False)
    found = AS_THE_AMPUTATION_IS_SIDED.search(said)
    if found is None:
        return None
    return next((one.lower() for one in found.groups() if one), None)


def the_day_the_amputation_happened(encounters: Sequence[Dict[str, Any]]) -> Optional[float]:
    """How many days ago the record's amputation was, as a positive number.

    Args:
        encounters: The patient's visits.

    Returns:
        The day the earliest visit evidencing the amputation happened, or `None` where no visit
        does. A record whose amputation is older than its first visit returns `None`, and every
        visit then counts as after it.
    """
    days = [_when(one) for one in encounters
            if IT_EVIDENCES_THE_AMPUTATION.search(json.dumps(one, ensure_ascii=False))]
    return max(days) if days else None


def the_injuries_to_a_limb_the_record_removed(
        patients: Sequence[Dict[str, Any]], emr: Dict[str, Any]) -> List[Tuple[str, int, str]]:
    """Every passage describing a limb the record had already amputated.

    Args:
        patients: The cohort.
        emr: Their visits, keyed by record number.

    Returns:
        One row per passage, as the record number, the event number and the phrase.
    """
    found = []
    for patient in patients:
        encounters = emr.get(str(patient["mrn_no"])) or []
        side = the_side_the_record_amputated(encounters,
                                             patient.get("medical_conditions") or ())
        if side is None:
            continue
        taken = the_day_the_amputation_happened(encounters)
        for encounter in encounters:
            if taken is not None and _when(encounter) >= taken:
                continue
            said = json.dumps(encounter.get("note"), ensure_ascii=False)
            for place in re.finditer(rf"\b{side}\b[^.;\\]{{0,24}}?\b(?:foot|toe|ankle|calf|shin"
                                     rf"|lower leg)\b", said, re.IGNORECASE):
                window = said[max(0, place.start() - 110):place.end() + 70]
                if re.search(r"amput|residual limb|stump|prosthe", window, re.IGNORECASE):
                    continue
                found.append((str(patient["mrn_no"]),
                              encounter["metadata"]["event_index"], place.group(0)))
    return found


def _when(encounter: Dict[str, Any]) -> float:
    """How many days ago a visit happened, as a positive number."""
    return abs(days_ago(str((encounter.get("metadata") or {}).get("date_offset") or "")) or 0.0)


def the_side_settled(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                     row: AsTheSideReads) -> Optional[bool]:
    """Put one passage on the side the record still has, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, corrected in place.
        row: The passage, and how it should read.

    Returns:
        `True` where it was settled, `None` where it already reads that way, `False` where the
        record holds neither reading.
    """
    visit = next((one for one in encounters
                  if (one.get("metadata") or {}).get("event_index") == row.at), None)
    if visit is None:
        return False
    if row.where == THE_CODED_NAME:
        return _the_listed_value_settled((visit.get("metadata") or {}).get("diagnoses") or [],
                                         "name", row)
    if row.where == THE_IMAGED_SITE:
        return _the_listed_value_settled(visit.get("imaging_results") or [],
                                         "anatomical_site", row)
    entry = _the_planned_visit(patient, row.at) or {}
    if row.where == THE_SUMMARY:
        return _the_field_settled(entry, "encounter_summary", row)
    if row.where == THE_NOTE_HIGHLIGHTS:
        listed = (entry.get("key_highlights") or {}).get("note_highlights")
        if listed is None:
            return False
        if row.instead in listed:
            return None
        if row.was not in listed:
            return False
        listed[listed.index(row.was)] = row.instead
        return True
    return _the_field_settled((visit.get("note") or {}).get("note") or {}, row.where, row)


def _the_field_settled(holder: Dict[str, Any], field: str,
                       row: AsTheSideReads) -> Optional[bool]:
    """Replace one phrase in one string field, insisting it sits there once."""
    written = str(holder.get(field) or "")
    if row.instead in written:
        return None
    if written.count(row.was) != 1:
        return False
    holder[field] = written.replace(row.was, row.instead)
    return True


def _the_listed_value_settled(listed: Sequence[Dict[str, Any]], field: str,
                              row: AsTheSideReads) -> Optional[bool]:
    """Replace one value in a list of records, insisting exactly one holds the old reading."""
    if any(str(one.get(field)) == row.instead for one in listed):
        return None
    named = [one for one in listed if str(one.get(field)) == row.was]
    if len(named) != 1:
        return False
    named[0][field] = row.instead
    return True


def _the_planned_visit(patient: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One planned event of a timeline, or `None` where the timeline holds no such event."""
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") == at:
            return entry
    return None


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's injuries onto the limbs their records still have."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients_path, emr_path = DATA_DIR / patients_file, DATA_DIR / emr_file
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    held = {str(patient["mrn_no"]): patient for patient in patients}
    counted: Dict[str, int] = {}
    for row in AS_THE_SIDE_READS:
        if row.cohort != cohort or row.mrn not in held:
            continue
        settled = the_side_settled(held[row.mrn], emr.get(row.mrn) or [], row)
        if settled is None:
            continue
        key = "an injury put on the limb the record still has" if settled else "PASSAGES NOT FOUND"
        counted[key] = counted.get(key, 0) + 1
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let an injury be to a limb the record has."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
