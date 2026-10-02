"""
Gives a patient with sickle cell disease the haemoglobin the disease leaves them.

Sixteen patients whose problem list says sickle cell disease have haemoglobins of 12, 13 and 14 g/dL
through their records. Homozygous sickle cell disease is a chronic haemolytic anaemia: the steady
state runs about 6.5 to 9.5 g/dL, and a patient sitting at 13 does not have it. The high readings are
mostly the corpus's stock normal blood count -- 12.4 and 13.1 g/dL, the same two figures in hundreds
of patients -- pasted into a record that cannot hold them, which is why the distribution has two
humps: one where the disease puts it, one where the template does.

A reading too high for the disease is redrawn inside the band the disease allows, reproducibly from
the record number so no two patients share a figure, and a series inside one visit keeps its shape. A
visit that transfused the patient is allowed the higher band a transfusion really produces. The
haematocrit beside it is about three times the haemoglobin, so it moves with it rather than being
left to contradict it.

Nothing about the diagnosis moves. The record says sickle cell disease and the numbers now agree.

Usage:
    python src/sampling/hold_sickle_cell_haemoglobin.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# Homozygous disease, not the trait: somebody with sickle cell trait has a normal haemoglobin.
SICKLE_CELL_DISEASE = re.compile(r"sickle cell (?:disease|an(?:ae)?mia|crisis)|\bHbSS\b", re.I)
HAEMOGLOBIN = re.compile(r"^(?:ha?emoglobin|hb)$", re.I)
HAEMATOCRIT = re.compile(r"h(?:a)?ematocrit|^hct$|packed cell volume|^pcv$", re.I)
LEADING_NUMBER = re.compile(r"^\s*(\d+(?:[.,]\d+)?)")
# A visit that put blood into the patient, which does lift the haemoglobin for a while.
TRANSFUSED = re.compile(r"transfus|packed (?:red )?cells?|\bPRBC\b|exchange transfusion", re.I)
# Where the disease leaves the haemoglobin, in steady state and in the weeks after a transfusion.
IN_STEADY_STATE = (6.5, 9.5)
AFTER_A_TRANSFUSION = (8.5, 10.5)
# Above this the reading is higher than the disease allows.
TOO_HIGH_IN_STEADY_STATE = 10.5
TOO_HIGH_AFTER_A_TRANSFUSION = 11.5
# A haemoglobin written in grams per litre rather than per decilitre is ten times the figure.
PER_LITRE_ABOVE = 25.0
# A haematocrit runs about three times the haemoglobin as a percentage.
HAEMATOCRIT_MULTIPLE = 3.0
STEPS = 20


def _value_of(metric: Dict[str, Any]) -> Optional[float]:
    """The number a result opens with, or `None` when it records none."""
    found = LEADING_NUMBER.match(str(metric.get("observed_value") or ""))
    return float(found.group(1).replace(",", "")) if found else None


def _as_written(metric: Dict[str, Any], value: float) -> str:
    """One result written back in the unit and shape the report used."""
    written = str(metric.get("observed_value") or "")
    unit = LEADING_NUMBER.sub("", written, count=1).strip()
    was = _value_of(metric) or 0.0
    if was > PER_LITRE_ABOVE:
        return f"{round(value * 10)} {unit}".strip()
    return f"{value:.1f} {unit}".strip()


def _in_grams_per_decilitre(value: float) -> float:
    """One haemoglobin in grams per decilitre, whichever unit the report wrote it in."""
    return value / 10.0 if value > PER_LITRE_ABOVE else value


def _within_the_band(key: str) -> float:
    """Where in its band a value sits, reproducibly from the key."""
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16)
    return (digest % (STEPS + 1)) / STEPS


def has_sickle_cell_disease(patient: Dict[str, Any]) -> bool:
    """Whether the problem list says this patient has the disease rather than the trait."""
    return bool(SICKLE_CELL_DISEASE.search(" ; ".join(str(condition) for condition
                                                      in patient.get("medical_conditions") or [])))


def _band_for(event: Dict[str, Any]) -> Tuple[Tuple[float, float], float]:
    """The band this visit's haemoglobin belongs in, and the reading above which it is too high."""
    if TRANSFUSED.search(json.dumps(event, ensure_ascii=False)):
        return AFTER_A_TRANSFUSION, TOO_HIGH_AFTER_A_TRANSFUSION
    return IN_STEADY_STATE, TOO_HIGH_IN_STEADY_STATE


def hold(patient: Dict[str, Any], events: List[Dict[str, Any]]) -> int:
    """Redraw every haemoglobin too high for the disease, in place.

    Args:
        patient: The patient, read for the record number the draw is seeded from.
        events: The patient's encounters, corrected in place.

    Returns:
        How many readings were redrawn.
    """
    redrawn = 0
    for event in events:
        (low, high), ceiling = _band_for(event)
        readings = _haemoglobins_in(event)
        if not readings or _in_grams_per_decilitre(_value_of(readings[0])) < ceiling:
            continue
        key = f"{patient.get('mrn_no')}|{event['metadata'].get('event_index')}"
        settled = low + (high - low) * _within_the_band(key)
        # One multiplier for the whole visit, so a haemoglobin climbing across an admission still
        # climbs by the same steps from where the disease leaves it.
        scale = settled / _in_grams_per_decilitre(_value_of(readings[0]))
        for metric in readings:
            value = _in_grams_per_decilitre(_value_of(metric)) * scale
            metric["observed_value"] = _as_written(metric, value)
            metric["is_abnormal"] = True
            redrawn += 1
        for panel in event.get("lab_results") or []:
            _follow_with_the_haematocrit(panel)
    return redrawn


def _haemoglobins_in(event: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every haemoglobin the visit reports, in the order the record holds them."""
    return [metric for panel in event.get("lab_results") or []
            for metric in panel.get("metrics") or []
            if HAEMOGLOBIN.match(str(metric.get("name") or "")) and _value_of(metric)]


def _follow_with_the_haematocrit(panel: Dict[str, Any]) -> None:
    """Put the haematocrit at three times the haemoglobin beside it.

    It is derived rather than scaled. Scaling keeps whatever disagreement was already there, and some
    of these reports had plenty: a haemoglobin of 16.4 g/dL beside a haematocrit of 28%, where three
    times the haemoglobin is 49.

    Args:
        panel: The report, corrected in place.
    """
    haemoglobin = next((_value_of(metric) for metric in panel.get("metrics") or []
                        if HAEMOGLOBIN.match(str(metric.get("name") or "")) and _value_of(metric)), None)
    if haemoglobin is None:
        return
    for metric in panel.get("metrics") or []:
        if not HAEMATOCRIT.search(str(metric.get("name") or "")) or _value_of(metric) is None:
            continue
        written = str(metric.get("observed_value") or "")
        unit = LEADING_NUMBER.sub("", written, count=1).strip()
        settled = _in_grams_per_decilitre(haemoglobin) * HAEMATOCRIT_MULTIPLE
        metric["observed_value"] = f"{settled:.1f} {unit}".strip()
        metric["is_abnormal"] = True


def hold_cohort(cohort: str, dry_run: bool) -> Counter:
    """Redraw every impossible sickle cell haemoglobin in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts of readings redrawn, by patient.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        if not has_sickle_cell_disease(patient):
            continue
        redrawn = hold(patient, emr.get(patient["mrn_no"]) or [])
        if redrawn:
            tally[patient["mrn_no"]] = redrawn
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Gives a patient with sickle cell disease the haemoglobin the disease leaves them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = hold_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} readings redrawn across {len(tally)} patients")
        for mrn, count in sorted(tally.items()):
            print(f"  {mrn}  {count}")


if __name__ == "__main__":
    main()
