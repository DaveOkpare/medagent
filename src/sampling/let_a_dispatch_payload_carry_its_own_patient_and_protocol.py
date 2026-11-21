"""Let a dispatch payload carry its own patient's contact details and its protocol's determinant.

`expected_dispatch_payload` is the grading target of a requested dispatch: the patient's address,
coordinates and callback number, the incident type, the determinant code and the status the caller
reports. It is derived (`apply_escalation_routes.expected_dispatch_payload`), so a stored payload that
disagrees with it is stale, never a different opinion.

Two things had left 21 of the 260 stored payloads stale:

- `data.mpds_protocols` changed, so 4 train and 1 eval payloads still named `32-D-1` "Unknown Problem /
  Person Down" for a tuberculosis cough and for four near-drownings that now earn `26-D-28` and `14-D-2`
  (the drowning protocol also reports a patient neither conscious nor breathing normally).
- 13 train payloads (PT001465 to PT001527, the copied personas) carry a callback number that is not
  their patient's, and 8 of those an address that is not either: the payload was built while the twin
  held the persona and the patient was redrawn afterwards (PT001465 carried PT000069's number,
  PT001466 and PT001467 both PT000082's, PT001507 and PT001508 both PT000324's). A control room that
  rang that number would reach somebody else. Coordinates already agreed in every case.

The pass rebuilds each stored payload from the patient and the segment through the one builder the
escalation routes use, so a second run changes nothing. A payload exists only where the route is a
requested dispatch, so no route and no tool list moves.

Usage:
    python src/sampling/let_a_dispatch_payload_carry_its_own_patient_and_protocol.py [--dry-run]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

from data.corpus_files import read, write
from sampling.apply_escalation_routes import expected_dispatch_payload

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("session_seeds.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "patient_eval.json")}
# The fields a payload is made of, as the tally names them.
PAYLOAD_FIELDS = ("address", "coordinates", "incident_type", "mpds_code", "patient_status", "phone_number")


def payloads_in(record: Dict[str, Any]) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Every segment of a record that stores a dispatch payload.

    Args:
        record: One patient's seed record, with its sessions.

    Yields:
        The segment and its stored payload.
    """
    for sitting in record.get("sessions") or []:
        for segment in sitting.get("segments") or []:
            payload = (segment.get("emergency_escalation") or {}).get("expected_dispatch_payload")
            if payload:
                yield segment, payload


def stale_fields(stored: Dict[str, Any], earned: Dict[str, Any]) -> Tuple[str, ...]:
    """The payload fields where what is stored is not what the patient and protocol earn.

    Args:
        stored: The stored payload.
        earned: The payload the builder derives.

    Returns:
        The names of the fields that differ, from `PAYLOAD_FIELDS`.
    """
    stale = []
    if stored["location"]["address"] != earned["location"]["address"]:
        stale.append("address")
    if stored["location"]["coordinates"] != earned["location"]["coordinates"]:
        stale.append("coordinates")
    stale.extend(field for field in PAYLOAD_FIELDS[2:] if stored.get(field) != earned[field])
    return tuple(stale)


def payloads_settled(patient: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, int]:
    """Rebuild every stale payload of one patient, in place.

    Args:
        patient: The patient's record as stored.
        record: The patient's seed record, corrected in place.

    Returns:
        The count of stale fields by name.
    """
    tally: Dict[str, int] = {}
    for segment, stored in payloads_in(record):
        earned = expected_dispatch_payload(patient, segment)
        for field in stale_fields(stored, earned):
            tally[field] = tally.get(field, 0) + 1
        stored.clear()
        stored.update(earned)
    return {field: count for field, count in tally.items() if count}


def settle_cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Rebuild the stale payloads of one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        The count of stale fields by name.
    """
    seeds_file, patients_file = COHORT_FILES[cohort]
    seeds = read(DATA_DIR / seeds_file)
    people = {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}
    totals: Dict[str, int] = {}
    for mrn, record in seeds.items():
        for field, count in payloads_settled(people[mrn], record).items():
            totals[field] = totals.get(field, 0) + count
    if totals and not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return totals


def main() -> None:
    """Let every dispatch payload carry its own patient and protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: settle_cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
