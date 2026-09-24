"""
Gives acute severe encounters a physiology that matches what they describe.

766 encounters recorded as Severe or Life Threatening carry a completely unremarkable set of
vital signs, because most of the corpus was built from condition names rather than from a
clinical template, and a name alone leaves `sampling/encounter_vitals` no pattern to push
against. For compensated chronic disease that is correct. For an acute one -- an infarct, a
major burn, a decompensated heart failure -- it is a chart no clinician would believe.

This pass re-derives the vital signs of exactly those encounters through the existing
`vital_signs` machinery, so the numbers still agree with whatever the examination documents,
and rewrites the figures quoted in the note's own prose to match.

Chronic-stable encounters, subacute ones, and any condition `sampling/condition_vitals_patterns`
does not recognise are left untouched.

Usage:
    python src/sampling/repair_acute_vitals.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.encounter_clinical_library import has_template, template_for
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.condition_vitals_patterns import pattern_for
from sampling.encounter_vitals import VitalsRequest, vital_signs

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "emr.json"),
    ("eval", "patient_eval.json", "emr_eval.json"),
)
DAYS_PER_YEAR = 365.25

# Only these two carry an acute physiology. A routine follow-up recorded as severe is severe
# disease, not a severe moment, and its numbers may legitimately be unremarkable.
ACUTE_ACUITIES = frozenset({"Acute / New Presentation", "Chronic - Acute Decompensation / Exacerbation"})
RESCORED_SEVERITIES = frozenset({"Severe", "Life Threatening"})

_UNREMARKABLE = {"SBP": (90, 139), "PR": (60, 100), "Temp_celsius": (36.0, 37.5),
                 "RR": (12, 20), "oxygen_saturation_pct": (95, 100)}

# Each vital sign as the note's prose writes it: the label, then the figure to replace.
_PROSE_FIGURES: Tuple[Tuple[str, re.Pattern], ...] = (
    ("BP", re.compile(r"(?<![\d/])(\d{2,3}/\d{2,3})(?=\s*mmHg)")),
    ("PR", re.compile(r"(?:(?<=\bPR )|(?<=\bHR )|(?<=\bpulse ))(\d{2,3})(?=\s*(?:bpm|beats|/min))", re.I)),
    ("Temp_celsius", re.compile(r"(?<=\bTemp )(\d{2}(?:\.\d)?)(?=\s*°?\s*C)", re.I)),
    ("RR", re.compile(r"(?<=\bRR )(\d{1,2})(?=\s*(?:/min|breaths))", re.I)),
    ("oxygen_saturation_pct", re.compile(r"(?:(?<=\bSpO2 )|(?<=\bSpO₂ )|(?<=\bO2 saturation ))(\d{2,3})(?=\s*%)", re.I)),
)


def is_unremarkable(vitals: Dict[str, Any]) -> bool:
    """Whether every recorded vital sign sits inside the unremarkable range.

    Args:
        vitals: The encounter's recorded vital signs.

    Returns:
        `True` when nothing in the set is abnormal.
    """
    systolic = _systolic(vitals)
    if systolic is None:
        return False
    readings = {"SBP": systolic, "PR": vitals.get("PR"), "Temp_celsius": vitals.get("Temp_celsius"),
                "RR": vitals.get("RR"), "oxygen_saturation_pct": vitals.get("oxygen_saturation_pct")}
    return all(value is not None and low <= value <= high
               for (low, high), value in ((_UNREMARKABLE[key], value) for key, value in readings.items()))


def _systolic(vitals: Dict[str, Any]) -> Optional[int]:
    """The systolic reading, or `None` when the blood pressure is missing or malformed."""
    try:
        return int(str(vitals.get("BP", "")).split("/")[0])
    except (TypeError, ValueError):
        return None


def _condition_of(metadata: Dict[str, Any]) -> str:
    """The name the encounter's physiology should follow."""
    diagnoses = [d.get("name", "") for d in metadata.get("diagnoses") or []]
    return next((name for name in diagnoses if name), metadata.get("linked_condition") or "")


def needs_rederiving(metadata: Dict[str, Any], vitals: Dict[str, Any]) -> bool:
    """Whether this encounter is an acute severe one recorded with an unremarkable physiology.

    Args:
        metadata: The encounter metadata.
        vitals: The recorded vital signs.

    Returns:
        `True` when the numbers should be derived again.
    """
    return (metadata.get("severity") in RESCORED_SEVERITIES
            and metadata.get("acuity") in ACUTE_ACUITIES
            and is_unremarkable(vitals)
            and pattern_for(_condition_of(metadata)) is not None)


# What the clinician observed, and nothing else. The assessment is excluded on purpose: it
# reasons about differentials ("meningitis considered"), and reading findings out of it would
# put a fever in the numbers that nobody examined for.
_EXAMINATION_FIELDS = ("objective", "observations", "hospital_course_narrative")


def _examination(encounter: Dict[str, Any]) -> str:
    """The prose `encounter_vitals` reads findings out of."""
    body = (encounter.get("note") or {}).get("note") or {}
    return " ".join(str(body.get(field, "")) for field in _EXAMINATION_FIELDS)


def derived_vitals(encounter: Dict[str, Any], age: float) -> Dict[str, float]:
    """The vital signs this encounter's condition, severity and examination imply.

    Args:
        encounter: The EMR encounter.
        age: The patient's age at the visit.

    Returns:
        Values keyed PR, RR, SBP, DBP, Temp_celsius, oxygen_saturation_pct.
    """
    metadata = encounter.get("metadata") or {}
    condition = _condition_of(metadata)
    pattern = template_for(condition).vitals if has_template(condition) else pattern_for(condition)
    key = f"{metadata.get('mrn_no')}-{metadata.get('event_index')}"
    request = VitalsRequest(pattern=pattern, severity=str(metadata.get("severity", "")),
                            exam=_examination(encounter), key=key)
    return vital_signs(request, age)


def _as_recorded(derived: Dict[str, float]) -> Dict[str, Any]:
    """The derived values in the shape an encounter stores them."""
    return {"BP": f"{int(derived['SBP'])}/{int(derived['DBP'])}", "PR": int(derived["PR"]),
            "Temp_celsius": derived["Temp_celsius"], "RR": int(derived["RR"]),
            "oxygen_saturation_pct": int(derived["oxygen_saturation_pct"])}


def rewritten_figures(text: str, recorded: Dict[str, Any]) -> str:
    """Note prose in which every quoted vital sign matches the record.

    Args:
        text: One note field.
        recorded: The vital signs as the encounter now stores them.

    Returns:
        The rewritten prose.
    """
    for key, pattern in _PROSE_FIGURES:
        value = recorded.get(key)
        if value is not None:
            text = pattern.sub(str(value), text)
    return text


# Re-deriving reproduces the same small per-encounter wobble the builder applies, so a change
# of a beat or a millimetre is noise rather than a repair worth making to the corpus.
_MATERIAL_CHANGE = {"PR": 5, "RR": 2, "Temp_celsius": 0.3, "oxygen_saturation_pct": 2, "SBP": 8}


def _materially_different(recorded: Dict[str, Any], derived: Dict[str, Any]) -> bool:
    """Whether the derived physiology differs from the recorded one by more than builder noise."""
    systolic_before, systolic_after = _systolic(recorded), _systolic(derived)
    if systolic_before is not None and systolic_after is not None:
        if abs(systolic_after - systolic_before) >= _MATERIAL_CHANGE["SBP"]:
            return True
    return any(abs(float(derived[key]) - float(recorded.get(key) or 0)) >= threshold
               for key, threshold in _MATERIAL_CHANGE.items() if key != "SBP")


def repair_cohort(patients: List[Dict[str, Any]], emr: Dict[str, Any]) -> Counter:
    """Re-derives the vital signs of every acute severe encounter that has none.

    Args:
        patients: Biodata records.
        emr: Encounters keyed by MRN.

    Returns:
        A tally of the encounters rewritten.
    """
    tally: Counter = Counter()
    for patient in patients:
        for encounter in emr.get(patient.get("mrn_no")) or []:
            metadata = encounter.get("metadata") or {}
            vitals = encounter.get("vitals") or {}
            if not needs_rederiving(metadata, vitals):
                continue
            days_ago = parse_date_offset_days_ago(metadata.get("date_offset")) or 0.0
            recorded = _as_recorded(derived_vitals(encounter, float(patient.get("age", 0)) - days_ago / DAYS_PER_YEAR))
            if not _materially_different(vitals, recorded):
                continue
            vitals.update(recorded)
            tally["vitals_rederived"] += 1
            body = (encounter.get("note") or {}).get("note") or {}
            for field, written in list(body.items()):
                if isinstance(written, str) and rewritten_figures(written, recorded) != written:
                    body[field] = rewritten_figures(written, recorded)
                    tally[f"prose_{field}"] += 1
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

    for cohort, patients_file, emr_file in COHORT_FILES:
        patients, emr = _load(patients_file), _load(emr_file)
        tally = repair_cohort(patients, emr)
        print(f"[{cohort}] " + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "nothing to repair"))
        if not args.dry_run:
            _save(emr_file, emr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
