"""
Fixes 10 patients (1 train, 9 eval) found via a corpus audit carrying "Sickle
Cell Disease" as an ACTIVE background condition (ongoing vaso-occlusive
crises) at ages 59-94 -- implausible survival for homozygous sickle cell
disease in a low-resource PHC setting (see
sampling.conversation._LIFE_LIMITING_KEYWORD_MAX_AGE, added alongside this
script, which now blocks this going forward).

For a patient who already carries Chronic Kidney Disease alongside Sickle
Cell Disease (a real, common comorbidity -- see base.py's "Sickle Cell
Multisystem Cluster"), the fix simply drops the Sickle Cell Disease entry;
CKD alone remains a fully plausible chronic condition for an elderly patient.
For a patient whose ONLY background condition was Sickle Cell Disease, it's
replaced with Chronic Kidney Disease (the same natural substitute, applied
proactively rather than waiting for a comorbidity to already exist).

Every EMR event and session segment linked to "sickle cell" for these 10
patients is then relabeled to Chronic Kidney Disease via a phrase-level
substitution pass (medications, diagnoses, note text) -- structurally
complete and clinically coherent, though not a from-scratch narrative
rewrite; see fix_diagnosis_prose_drift.py for the more thorough version of
this pattern used on the larger MS/RHD relabeling.

Usage:
    python src/sampling/fix_sickle_cell_age_plausibility.py [--dry-run]
"""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import ComorbidityBurden, AcuityLevel, derive_complexity_tier

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

COHORTS = {
    "train": {
        "patients": DATA_DIR / "patients.json",
        "emr": DATA_DIR / "emr.json",
        "sessions": DATA_DIR / "session_seeds.json",
        "already_has_ckd": {"PT000051"},
        "single_condition": set(),
    },
    "eval": {
        "patients": DATA_DIR / "patient_eval.json",
        "emr": DATA_DIR / "emr_eval.json",
        "sessions": DATA_DIR / "session_seeds_eval.json",
        "already_has_ckd": {"EV000127", "EV000166"},
        "single_condition": {"EV000008", "EV000011", "EV000054", "EV000171"},
    },
}
AFFECTED_MRNS = {
    "train": {"PT000051"},
    "eval": {"EV000008", "EV000011", "EV000054", "EV000127", "EV000146",
             "EV000159", "EV000166", "EV000171", "EV000212"},
}
REPLACEMENT_CONDITION = "Chronic Kidney Disease"

SUBSTITUTIONS: List[Tuple[str, str]] = [
    (r"sickle cell disease,?\s*vaso[‐‑‒–-]?occlusive crisis", "Chronic Kidney Disease flare"),
    (r"sickle cell disease,?\s*steady[‐‑‒–-]?state(?: management)?", "Chronic Kidney Disease, stable"),
    (r"severe sickle cell crisis \(vaso[‐‑‒–-]?occlusive, with complications\)", "Acute Kidney Injury on Chronic Kidney Disease"),
    (r"vaso[‐‑‒–-]?occlusive (pain )?crisis", "acute kidney injury flare"),
    (r"sickle cell (disease|crisis|pain crisis|bone pain crisis)", "chronic kidney disease flare"),
    (r"sickle cell", "chronic kidney disease"),
    (r"hydroxyurea", "an ACE inhibitor"),
    (r"folic acid(?! deficiency)", "erythropoietin-stimulating agent"),
]
_COMPILED_SUBSTITUTIONS = [(re.compile(pattern, re.IGNORECASE), replacement) for pattern, replacement in SUBSTITUTIONS]


def _apply(text: str) -> str:
    for pattern, replacement in _COMPILED_SUBSTITUTIONS:
        text = pattern.sub(replacement, text)
    return text


def _walk_strings(obj: Any) -> Any:
    if isinstance(obj, str):
        return _apply(obj)
    if isinstance(obj, list):
        return [_walk_strings(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _walk_strings(v) for k, v in obj.items()}
    return obj


def fix_patients(path: Path, cohort_cfg: Dict[str, Any], mrns: set) -> Tuple[int, Dict[str, str]]:
    """Returns (n_fixed, {mrn: current_burden_value}) for every affected patient --
    the caller unconditionally re-derives those patients' segment-level `complexity`
    from it, since that's a per-segment function of (acuity, the patient's OWN
    baseline burden), not just of the sickle-cell edit, and must stay correct
    whether or not THIS run is the one that last changed the burden."""
    patients = json.loads(path.read_text(encoding="utf-8"))
    fixed = 0
    current_burden: Dict[str, str] = {}
    for p in patients:
        if p["mrn_no"] not in mrns:
            continue
        before = list(p["medical_conditions"])
        p["medical_conditions"] = [c for c in p["medical_conditions"] if "sickle cell" not in c.lower()]
        if p["mrn_no"] in cohort_cfg["single_condition"] and REPLACEMENT_CONDITION not in p["medical_conditions"]:
            p["medical_conditions"].append(REPLACEMENT_CONDITION)

        if len(p["medical_conditions"]) == 1 and p["baseline_comorbidity_burden"] != ComorbidityBurden.SINGLE.value:
            p["baseline_comorbidity_burden"] = ComorbidityBurden.SINGLE.value
            p["tier"] = derive_complexity_tier(AcuityLevel.CHRONIC_STABLE, ComorbidityBurden.SINGLE).value
        current_burden[p["mrn_no"]] = p["baseline_comorbidity_burden"]

        for item in p.get("expected_event_timeline") or []:
            if item.get("linked_condition") and "sickle cell" in item["linked_condition"].lower():
                item["linked_condition"] = REPLACEMENT_CONDITION
            item["encounter_summary"] = _apply(item.get("encounter_summary", ""))
            item["key_highlights"] = _walk_strings(item.get("key_highlights", {}))

        if p["medical_conditions"] != before:
            fixed += 1
    path.write_text(json.dumps(patients, indent=2, ensure_ascii=False), encoding="utf-8")
    return fixed, current_burden


def fix_emr(path: Path, mrns: set) -> int:
    emr = json.loads(path.read_text(encoding="utf-8"))
    fixed = 0
    for mrn in mrns:
        events = emr.get(mrn, [])
        for i, event in enumerate(events):
            meta = event["metadata"]
            is_linked = "sickle cell" in (meta.get("linked_condition") or "").lower()
            is_linked = is_linked or any("sickle cell" in d["name"].lower() for d in meta.get("diagnoses", []))
            if not is_linked:
                continue
            events[i] = _walk_strings(event)
            if events[i]["metadata"].get("linked_condition"):
                events[i]["metadata"]["linked_condition"] = _apply(events[i]["metadata"]["linked_condition"])
            fixed += 1
    path.write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    return fixed


def fix_sessions(path: Path, mrns: set, current_burden: Dict[str, str]) -> Tuple[int, int]:
    """current_burden is every affected patient's CURRENT (already-corrected)
    baseline_comorbidity_burden, keyed by mrn -- segment-level `complexity` is
    unconditionally re-derived from it, independent of whether this particular
    run is the one that changed it (idempotent across reruns)."""
    sessions = json.loads(path.read_text(encoding="utf-8"))
    fixed = 0
    complexity_fixed = 0
    for mrn in mrns:
        record = sessions.get(mrn)
        if not record:
            continue
        burden = current_burden.get(mrn)
        for session in record["sessions"]:
            for seg in session["segments"]:
                if "sickle cell" in seg["specific_condition_name"].lower():
                    # The exact catalog string, not a flowery _apply() substitution --
                    # audit_session_seeds_v2.py's condition_catalog check requires
                    # specific_condition_name to actually match a real catalog entry.
                    seg["specific_condition_name"] = REPLACEMENT_CONDITION
                    seg["details"] = _apply(seg.get("details", ""))
                    fixed += 1
                if burden:
                    correct_complexity = derive_complexity_tier(AcuityLevel(seg["acuity"]), ComorbidityBurden(burden)).value
                    if correct_complexity != seg["complexity"]:
                        seg["complexity"] = correct_complexity
                        complexity_fixed += 1
    path.write_text(json.dumps(sessions, indent=2, ensure_ascii=False), encoding="utf-8")
    return fixed, complexity_fixed


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    for cohort, mrns in AFFECTED_MRNS.items():
        cfg = COHORTS[cohort]
        if dry_run:
            print(f"[{cohort}] would touch {len(mrns)} patient(s): {sorted(mrns)}")
            continue
        n_patients, current_burden = fix_patients(cfg["patients"], cfg, mrns)
        n_emr = fix_emr(cfg["emr"], mrns)
        n_segs, n_complexity = fix_sessions(cfg["sessions"], mrns, current_burden)
        print(f"[{cohort}] patients fixed: {n_patients}, EMR events relabeled: {n_emr}, "
              f"segments relabeled: {n_segs}, segment complexity re-derived: {n_complexity}")


if __name__ == "__main__":
    main()
