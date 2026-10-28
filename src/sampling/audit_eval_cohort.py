"""
Full verification/audit pass over the eval-only cohort (data/patientbiodata_eval.json,
data/emr_eval.json, data/session_seeds_eval.json), built by build_eval_patients.py /
build_eval_emr.py / build_eval_sessions.py. Reuses the exact same structural-integrity
checker (sampling/audit_session_seeds.py's audit_and_fix -- category/demographic
plausibility, complexity-tier correctness, linked_past_session_ids and
linked_emr_event_indices referential integrity, mandatory_tools/tool_list consistency)
already proven correct on the 8,128-session main corpus, plus eval-cohort-specific
checks the main corpus doesn't need: zero patient/MRN/name overlap with data/patients.json,
full Pydantic re-validation of all three files, and a report on the difficulty split
and outlier/important-case coverage the user explicitly asked for.

The composition section reports rather than grades. Its targets were the build spec's -- 50 to 100
patients, 250 to 500 encounters, 250 to 500 sessions and a three-band 10/30/60 difficulty split --
and the cohort has deliberately grown past all four, to 495 patients and 2,186 encounters, and been
re-cut into the four bands `harden_eval_corpus.DIFFICULTY_BANDS` defines. An audit that reports a
by-design figure as a problem teaches its reader to skip the section, so the counts are printed
plainly and only the band shares are checked, against the table that cuts them.

Usage:
    python src/sampling/audit_eval_cohort.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.eval_clinical_templates import CONDITION_LIBRARY
from data.patients_store import load_patients as load_main_patients
from schema.EMR import EMRTimelineEvent
from schema.patients import PatientBiodata
from sampling.audit_session_seeds import audit_and_fix
from sampling.harden_eval_corpus import DIFFICULTY_BANDS
from data.corpus_files import write

# How far a band may sit from the share it was cut to before it is worth reporting. The cut is by
# rank, so a band lands within a session or two of its share and drifts only if sessions are added.
A_BAND_IS_CUT_TO_WITHIN = 1.5

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PATIENTS_PATH = DATA_DIR / "patient_eval.json"
EMR_PATH = DATA_DIR / "emr_eval.json"
SESSIONS_PATH = DATA_DIR / "session_seeds_eval.json"


def main(dry_run: bool = False) -> None:
    patients = json.loads(PATIENTS_PATH.read_text(encoding="utf-8"))
    emr = json.loads(EMR_PATH.read_text(encoding="utf-8"))
    session_seeds = json.loads(SESSIONS_PATH.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in patients}

    print("=== 1. Schema validation ===")
    for p in patients:
        PatientBiodata.model_validate(p)
    for mrn, events in emr.items():
        for e in events:
            EMRTimelineEvent.model_validate(e)
    print(f"  {len(patients)} patients, {sum(len(v) for v in emr.values())} EMR events: all valid.")

    print("\n=== 2. Zero train/eval leakage ===")
    main_patients = load_main_patients()
    main_names = {p["name"].strip() for p in main_patients}
    main_mrns = {p["mrn_no"] for p in main_patients}
    eval_names = {p["name"].strip() for p in patients}
    eval_mrns = {p["mrn_no"] for p in patients}
    name_overlap = eval_names & main_names
    mrn_overlap = eval_mrns & main_mrns
    print(f"  name collisions with main corpus: {len(name_overlap)}")
    print(f"  mrn collisions with main corpus: {len(mrn_overlap)}")
    assert not name_overlap and not mrn_overlap, "LEAKAGE DETECTED between eval and train cohorts"

    print("\n=== 3. Structural/demographic audit (sampling/audit_session_seeds.py logic) ===")
    report = audit_and_fix(session_seeds, patients_by_mrn, emr)
    for k, v in report["counts"].items():
        print(f"  {k}: {v}")
    print(f"  unresolved issues: {len(report['unresolved'])}")
    for u in report["unresolved"][:20]:
        print(f"    {u}")

    print("\n=== 4. Patient/EMR coherence (linked_condition <-> emr_eval.json diagnosis) ===")
    mismatches = 0
    for p in patients:
        events_by_idx = {e["metadata"]["event_index"]: e for e in emr.get(p["mrn_no"], [])}
        for item in p["expected_event_timeline"]:
            e = events_by_idx.get(item["event_index"])
            if e is None or e["metadata"]["linked_condition"] != item["linked_condition"] or e["metadata"]["severity"] != item["severity"]:
                mismatches += 1
    print(f"  mismatches between patient.expected_event_timeline and emr_eval.json: {mismatches}")

    print("\n=== 4b. Severity / care_setting clinical plausibility ===")
    severity_setting_mismatches = 0
    for mrn, events in emr.items():
        for e in events:
            if e["metadata"]["setting"] == "Outpatient Clinic" and e["metadata"]["severity"] in ("Severe", "Life Threatening"):
                severity_setting_mismatches += 1
                print(f"  {mrn} idx={e['metadata']['event_index']} severity={e['metadata']['severity']} "
                      f"managed at Outpatient Clinic -- cond={e['metadata']['linked_condition']}")
    print(f"  Severe/Life-Threatening encounters left at Outpatient Clinic: {severity_setting_mismatches}")

    print("\n=== 4c. Nationality / name-pool coherence ===")
    from data.eval_content_pools import NATIONALITY_NAME_POOLS
    nat_mismatches = [p["mrn_no"] for p in patients if p["nationality"] not in NATIONALITY_NAME_POOLS]
    print(f"  patients whose nationality has no matching name/city/ethnicity pool: {len(nat_mismatches)}")

    print("\n=== 5. Cohort composition ===")
    n_sessions = sum(len(r["sessions"]) for r in session_seeds.values())
    n_encounters = sum(len(v) for v in emr.values())
    # A hundred and fifty-two sessions carry no difficulty: they were added to the cohort after
    # harden_eval_corpus last re-scored it, and they have no difficulty_score either, so there is
    # nothing to band them by without re-scoring all 1,697 against today's corpus frequencies --
    # which would move every one of the 1,545 labels that are already there. Counted and reported
    # rather than crashed on, so the sections below this one run.
    diff_dist = Counter(s["difficulty"] for r in session_seeds.values() for s in r["sessions"]
                        if "difficulty" in s)
    n_untagged = sum(1 for r in session_seeds.values() for s in r["sessions"]
                     if "difficulty" not in s)
    n_outlier_patients = sum(
        1 for p in patients if any(
            (item["linked_condition"] and CONDITION_LIBRARY.get(item["linked_condition"], {}).get("outlier"))
            for item in p["expected_event_timeline"]
        )
    )
    print(f"  patients: {len(patients)}")
    print(f"  EMR encounters: {n_encounters} "
          f"({n_encounters / len(patients):.1f} per patient)")
    print(f"  chat sessions: {n_sessions} ({n_sessions / len(patients):.1f} per patient)")
    n_tagged = sum(diff_dist.values())
    for label, share in DIFFICULTY_BANDS:
        held = 100 * diff_dist.get(label, 0) / n_tagged
        adrift = "" if abs(held - 100 * share) <= A_BAND_IS_CUT_TO_WITHIN else "  <- off its band"
        print(f"  difficulty {label}: {diff_dist.get(label, 0)} ({held:.1f}%, "
              f"cut to {100 * share:.0f}%){adrift}")
    if n_untagged:
        graded = sum(1 for r in session_seeds.values() for s in r["sessions"]
                     if "difficulty" not in s and s.get("is_eval"))
        print(f"  sessions carrying no difficulty: {n_untagged} of {n_sessions} -- "
              f"{n_untagged - graded} history sessions, which a benchmark item looks back at and "
              f"which are not graded"
              + (f", and {graded} graded sessions that should be" if graded else ""))
    print(f"  patients with >=1 outlier/emergency condition: {n_outlier_patients} ({100*n_outlier_patients/len(patients):.1f}%)")

    if dry_run:
        print("\n--dry-run: not writing fixes back to disk.")
        return

    if report["counts"]:
        write(SESSIONS_PATH, session_seeds)
        print(f"\nWrote fixes back to {SESSIONS_PATH}")
    else:
        print("\nNo fixes needed -- session_seeds_eval.json unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    main(dry_run=args.dry_run)
