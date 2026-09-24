"""
Gives each patient carrying the same autoimmune triple a chart of their own.

Six patients carry exactly "Hypothyroidism, Type 1 Diabetes Mellitus, Systemic Lupus
Erythematosus". The combination is real -- autoimmune disease clusters, and that cluster is
described -- but six identical copies of it read as one record stamped six times, and three of
the six are ages at which the labels are wrong anyway: type 1 diabetes first recorded at 59 and
86 is latent autoimmune diabetes in adults, and lupus first diagnosed at 86 is late-onset lupus.

Every substitution below keeps the existing chart true. A patient on metformin and no insulin
becomes type 2 rather than type 1, which is what their prescription already said; a patient on
insulin in their sixties becomes LADA, which is what adult-onset type 1 is called; hypothyroidism
becomes the specific thyroid disease behind it. No encounter changes its medicine, because none
of these relabellings changes what was done.

Usage:
    python src/sampling/diversify_autoimmune_cluster.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str, str], ...] = (
    ("train", "patients.json", "emr.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
)

HASHIMOTO = "Hashimoto's thyroiditis with hypothyroidism"
POST_GRAVES = "Hypothyroidism following radioiodine for Graves' disease"
LADA = "Latent Autoimmune Diabetes in Adults (LADA)"
LATE_ONSET_LUPUS = "Late-onset systemic lupus erythematosus"

# Per patient, the relabelling that leaves their existing chart true while separating them from
# everyone else carrying the same cluster. The comment on each line is why that patient takes it.
RELABELLING: Dict[str, Dict[str, str]] = {
    # metformin and no insulin anywhere in the chart: this was never type 1
    "PT000134": {"Hypothyroidism": HASHIMOTO,
                 "Type 1 Diabetes Mellitus": "Type 2 Diabetes Mellitus",
                 "Systemic Lupus Erythematosus": "Rheumatoid Arthritis"},
    # insulin only as a single acute dose; adult onset makes this LADA
    "PT000143": {"Hypothyroidism": POST_GRAVES,
                 "Type 1 Diabetes Mellitus": LADA,
                 "Systemic Lupus Erythematosus": "Sjögren's syndrome"},
    # 81, on levothyroxine and hydrocortisone, no insulin: type 2 and polymyalgia fit what is prescribed
    "PT000148": {"Type 1 Diabetes Mellitus": "Type 2 Diabetes Mellitus",
                 "Systemic Lupus Erythematosus": "Polymyalgia rheumatica"},
    # on insulin from 59: adult-onset type 1 is LADA, and lupus first seen after 50 is late-onset
    "PT000169": {"Hypothyroidism": HASHIMOTO,
                 "Type 1 Diabetes Mellitus": LADA,
                 "Systemic Lupus Erythematosus": LATE_ONSET_LUPUS},
    # on insulin, levothyroxine, hydroxychloroquine and prednisone at 86
    "PT000350": {"Hypothyroidism": POST_GRAVES,
                 "Type 1 Diabetes Mellitus": LADA,
                 "Systemic Lupus Erythematosus": LATE_ONSET_LUPUS},
    # 35-year-old woman: the one patient for whom the textbook triple is the textbook triple
    "PT000389": {"Hypothyroidism": HASHIMOTO},
}

_NOTE_FIELDS = ("subjective", "objective", "assessment", "plan", "admission_diagnosis", "discharge_diagnosis",
                "hospital_course_narrative", "discharge_condition", "post_discharge_plan", "indication",
                "procedure_findings", "reason_for_visit", "interval_history", "impression", "disposition",
                "observations")


_ALREADY_RELABELLED = "\x00{}\x00"


def relabelled(text: str, renames: Dict[str, str]) -> str:
    """Prose in which each condition is called by its more precise name.

    A new name can open with the old one -- "Hypothyroidism following radioiodine for Graves'
    disease" -- so text already relabelled is masked before the substitution and restored after,
    and running this twice gives the same text as running it once.

    Args:
        text: One prose field.
        renames: Old name to new name.

    Returns:
        The rewritten text.
    """
    for index, new in enumerate(renames.values()):
        text = text.replace(new, _ALREADY_RELABELLED.format(index))
    for old, new in renames.items():
        text = re.sub(rf"\b{re.escape(old)}\b", new, text)
    for index, new in enumerate(renames.values()):
        text = text.replace(_ALREADY_RELABELLED.format(index), new)
    return text


def _relabel_fields(record: Dict[str, Any], fields: Iterable[str], renames: Dict[str, str],
                    tally: Counter, label: str) -> None:
    """Applies the relabelling to the named prose fields of one record."""
    for field in fields:
        text = record.get(field)
        if not isinstance(text, str):
            continue
        rewritten = relabelled(text, renames)
        if rewritten != text:
            record[field] = rewritten
            tally[f"{label}_{field}"] += 1


def repair_patient(patient: Dict[str, Any], encounters: List[Dict[str, Any]], seed: Dict[str, Any],
                   renames: Dict[str, str], tally: Counter) -> None:
    """Relabels one patient's conditions everywhere they are named.

    Args:
        patient: The biodata record.
        encounters: That patient's EMR encounters.
        seed: That patient's session seed.
        renames: Old name to new name.
        tally: Counter of changes made, updated in place.
    """
    patient["medical_conditions"] = [renames.get(condition, condition)
                                     for condition in patient.get("medical_conditions") or []]
    tally["condition_lists"] += 1
    for encounter in encounters:
        metadata = encounter.get("metadata") or {}
        _relabel_fields(metadata, ("linked_condition",), renames, tally, "emr")
        for diagnosis in metadata.get("diagnoses") or []:
            _relabel_fields(diagnosis, ("name",), renames, tally, "diagnosis")
        _relabel_fields((encounter.get("note") or {}).get("note") or {}, _NOTE_FIELDS, renames, tally, "note")
    for event in patient.get("expected_event_timeline") or []:
        _relabel_fields(event, ("linked_condition", "encounter_summary"), renames, tally, "timeline")
        for bullets in (event.get("key_highlights") or {}).values():
            if isinstance(bullets, list):
                for index, bullet in enumerate(bullets):
                    if isinstance(bullet, str):
                        bullets[index] = relabelled(bullet, renames)
    for session in (seed or {}).get("sessions") or []:
        for segment in session.get("segments") or []:
            _relabel_fields(segment, ("specific_condition_name", "details"), renames, tally, "segment")


def repair_cohort(patients: List[Dict[str, Any]], emr: Dict[str, Any], seeds: Dict[str, Any]) -> Counter:
    """Relabels every patient in the cluster that this cohort holds.

    Args:
        patients: Biodata records.
        emr: Encounters keyed by MRN.
        seeds: Session seeds keyed by MRN.

    Returns:
        A tally of the changes made.
    """
    tally: Counter = Counter()
    for patient in patients:
        renames = RELABELLING.get(patient.get("mrn_no"))
        if renames:
            repair_patient(patient, emr.get(patient["mrn_no"]) or [], seeds.get(patient["mrn_no"]) or {},
                           renames, tally)
    return tally


def _load(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _save(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    """Relabels both cohorts and reports what changed.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report the relabelling without writing the files")
    args = parser.parse_args(list(argv) if argv is not None else None)

    for cohort, patients_file, emr_file, seeds_file in COHORT_FILES:
        patients, emr, seeds = _load(patients_file), _load(emr_file), _load(seeds_file)
        tally = repair_cohort(patients, emr, seeds)
        print(f"[{cohort}] " + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "nothing to relabel"))
        if not args.dry_run:
            _save(patients_file, patients)
            _save(emr_file, emr)
            _save(seeds_file, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
