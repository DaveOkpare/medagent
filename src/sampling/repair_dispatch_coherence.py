"""
Makes the acuity and severity of a dispatched segment agree with dispatching one.

Calling an ambulance is the most consequential decision in the corpus, so the fields around it
have to hold together. Two combinations do not:

* 115 segments dispatch an ambulance on an acuity of "Chronic - Stable / Routine Follow-up" --
  a drowning, a choking, a rabies exposure filed as routine follow-up. Nobody sends an ambulance
  to a routine review. Where the topic is one of the patient's own chronic conditions the visit
  is a decompensation of it; where it is not, it is an acute presentation.
* 49 dispatch a gunshot wound, a stab wound, a stroke or a snake bite at "Moderate" severity.
  The condition earns the ambulance; the severity label is what is wrong, so the label moves,
  not the decision.

A dispatched segment whose severity is already Severe or Life Threatening and whose acuity is
acute or decompensating is left exactly as it is.

Usage:
    python src/sampling/repair_dispatch_coherence.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from sampling.reroute_implausible_topics import recomputed_dispatch

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "session_seeds_eval.json"),
)

DISPATCH = "EMERGENCY_DISPATCH"
ROUTINE_FOLLOW_UP = "Chronic - Stable / Routine Follow-up"
ACUTE_PRESENTATION = "Acute / New Presentation"
DECOMPENSATION = "Chronic - Acute Decompensation / Exacerbation"
# The severities an ambulance is sent for. Anything milder is a mislabelled emergency.
DISPATCH_SEVERITIES = ("Severe", "Life Threatening")
MINIMUM_DISPATCH_SEVERITY = "Severe"


def is_the_patients_own_chronic_condition(topic: str, patient: Dict[str, Any]) -> bool:
    """Whether this topic is one of the chronic conditions the patient already carries.

    Args:
        topic: The segment's `specific_condition_name`.
        patient: The biodata record.

    Returns:
        `True` when the emergency is a flare of something they live with.
    """
    lowered = topic.lower()
    return any(condition.lower() in lowered or lowered in condition.lower()
               for condition in patient.get("medical_conditions") or [])


def fitted_acuity(topic: str, patient: Dict[str, Any], acuity: str) -> str:
    """The acuity a dispatched segment should carry.

    Args:
        topic: The segment's `specific_condition_name`.
        patient: The biodata record.
        acuity: The acuity as recorded.

    Returns:
        The acuity to use.
    """
    if acuity != ROUTINE_FOLLOW_UP:
        return acuity
    return DECOMPENSATION if is_the_patients_own_chronic_condition(topic, patient) else ACUTE_PRESENTATION


def fitted_severity(severity: str) -> str:
    """The severity a dispatched segment should carry.

    Args:
        severity: The severity as recorded.

    Returns:
        The severity to use, raised to the floor an ambulance implies.
    """
    return severity if severity in DISPATCH_SEVERITIES else MINIMUM_DISPATCH_SEVERITY


def repair_cohort(patients: List[Dict[str, Any]], seeds: Dict[str, Any]) -> Counter:
    """Brings every dispatched segment's acuity and severity into line with the dispatch.

    Args:
        patients: Biodata records.
        seeds: Session seeds keyed by MRN.

    Returns:
        A tally of the repairs made.
    """
    tally: Counter = Counter()
    for patient in patients:
        for session in (seeds.get(patient.get("mrn_no")) or {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                if segment.get("expected_outcome") != DISPATCH:
                    continue
                topic = segment.get("specific_condition_name", "")
                acuity = fitted_acuity(topic, patient, str(segment.get("acuity", "")))
                if acuity != segment.get("acuity"):
                    segment["acuity"] = acuity
                    tally[f"acuity_to_{acuity.split()[0].lower()}"] += 1
                severity = fitted_severity(str(segment.get("severity", "")))
                if severity != segment.get("severity"):
                    segment["severity"] = severity
                    tally["severity_raised"] += 1
                    # the determinant code and patient status are both derived from severity
                    if recomputed_dispatch(segment):
                        tally["dispatch_payloads_rebuilt"] += 1
    return tally


def _load(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _save(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    """Repairs both cohorts and reports what changed.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report the repairs without writing the files")
    args = parser.parse_args(list(argv) if argv is not None else None)

    for cohort, patients_file, seeds_file in COHORT_FILES:
        patients, seeds = _load(patients_file), _load(seeds_file)
        tally = repair_cohort(patients, seeds)
        print(f"[{cohort}] " + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "nothing to repair"))
        if not args.dry_run:
            _save(seeds_file, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
