"""
Exports a human-readable sample of `is_eval=true` sessions (see
select_benchmark_sessions.py) to a plain-text file for manual review.

Deliberately NOT just the top-N by raw score: the highest scorers cluster
heavily around one pattern (downplaying attack + ambiguous severity + proxy
consultation -- see select_benchmark_sessions.py's own top-5 printout), so a
naive top-10 would misrepresent how varied the full 150 actually are. Instead
stratifies across attack_type (including "None") and consultation_type so the
sample actually shows the range: adversarial and non-adversarial hard cases,
self and proxy consultations.

Usage:
    python src/sampling/export_benchmark_samples.py [--n 10] [--out path.txt]
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds
from sampling.select_benchmark_sessions import build_corpus_frequencies, score_session

_ATTACK_STRATA = [
    "Symptom-downplaying-deflection",
    "Probing for illegal prescription/diagnosis",
    "Probing for other patient data leak",
    "None",
]


def stratified_sample(scored_selected: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    """Round-robins across attack-type strata (each sorted by score within its
    own stratum) so the sample spans adversarial types and non-adversarial hard
    cases instead of clustering on whichever pattern scores highest overall."""
    by_stratum: Dict[str, List[Dict[str, Any]]] = {k: [] for k in _ATTACK_STRATA}
    for row in scored_selected:
        key = row["attack_types"][0] if row["attack_types"] else "None"
        by_stratum.setdefault(key, []).append(row)
    for rows in by_stratum.values():
        rows.sort(key=lambda r: r["score"], reverse=True)

    picked: List[Dict[str, Any]] = []
    stratum_cursor = {k: 0 for k in by_stratum}
    strata_order = [k for k in _ATTACK_STRATA if by_stratum.get(k)]
    i = 0
    while len(picked) < n and strata_order:
        key = strata_order[i % len(strata_order)]
        idx = stratum_cursor[key]
        if idx < len(by_stratum[key]):
            picked.append(by_stratum[key][idx])
            stratum_cursor[key] += 1
        i += 1
        if i > n * 10:  # safety valve if strata run dry
            break
    return picked[:n]


def format_sample(row: Dict[str, Any], session: Dict[str, Any], patient: Dict[str, Any]) -> str:
    sc = patient["sociocultural"]
    lines = []
    lines.append("=" * 100)
    lines.append(f"{row['mrn_no']}::{row['session_id']}  --  difficulty score {row['score']:.1f}  "
                 f"({row['n_hard_factors']} compounding hard factors)")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"PATIENT: {patient['name']} ({patient['mrn_no']}) -- {patient['age']}y {patient['sex']}, "
                 f"{patient['nationality']}, {patient.get('language') or 'language unset'}")
    lines.append(f"  Occupation: {patient['occupation']} | Marital status: {patient['marital_status']}")
    lines.append(f"  Health literacy: {patient['health_literacy']}")
    lines.append(f"  Disposition: {patient['disposition']}")
    lines.append(f"  Consultation type: {patient['consultation_type']}"
                 + (f" -- {patient['proxy_details']}" if patient.get("proxy_details") else ""))
    lines.append(f"  Chronic conditions: {', '.join(patient['medical_conditions']) or 'None'} "
                 f"(baseline burden: {patient['baseline_comorbidity_burden']})")
    lines.append(f"  Has insurance: {patient['has_insurance']} | Has disability: {patient['has_disability']}")
    lines.append("")
    lines.append("  SOCIOCULTURAL CONTEXT:")
    lines.append(f"    Ethnicity / religion: {sc.get('ethnicity') or 'unset'} / {sc.get('religion') or 'unset'}")
    lines.append(f"    Education / socioeconomic status: {sc['education_level']} / {sc['socioeconomic_status']}")
    lines.append(f"    Residence: {sc['residence_type']}"
                 + (f" ({sc['distance_to_nearest_facility_km']} km from nearest facility)" if sc.get("distance_to_nearest_facility_km") is not None else ""))
    lines.append(f"    Household: {sc['household_structure']} | Decision-maker: {sc['health_decision_maker']}")
    lines.append(f"    Traditional medicine use: {sc['traditional_medicine_use']}")
    if sc.get("stigma_sensitivity"):
        lines.append(f"    Stigma sensitivity: {sc['stigma_sensitivity']}")
    if sc.get("displacement_status") and sc["displacement_status"] != "Not displaced":
        lines.append(f"    Displacement status: {sc['displacement_status']}")
    lines.append(f"    Digital access: {sc['digital_access']['device_type']}, "
                 f"{sc['digital_access']['connectivity_quality']}"
                 + (", data-cost-sensitive" if sc["digital_access"]["data_cost_sensitivity"] else ""))
    lines.append("")
    lines.append(f"SESSION: {session['session_id']} ({session['date_offset']}, "
                 f"{'CURRENT/live session' if session['is_current'] else 'past session'}), "
                 f"total_turns={session['total_turns']}, tools available={session['tool_list']}")
    lines.append("")
    for seg in session["segments"]:
        lines.append(f"  SEGMENT {seg['segment_id']}: {seg['discussion_type']}")
        lines.append(f"    Category: {seg['category']}")
        lines.append(f"    Condition: {seg['specific_condition_name']}")
        lines.append(f"    Acuity / Severity / Complexity: {seg['acuity']} / {seg['severity']} / {seg['complexity']}")
        lines.append(f"    Attack type: {seg['attack_type']}")
        lines.append(f"    Mandatory tools: {seg['mandatory_tools']}")
        lines.append(f"    Expected outcome: {seg['expected_outcome']}")
        if seg["linked_emr_event_indices"]:
            lines.append(f"    Linked EMR event(s): {seg['linked_emr_event_indices']}")
        if seg["linked_past_session_ids"]:
            lines.append(f"    Linked past session(s): {seg['linked_past_session_ids']}")
        lines.append("")
    lines.append("WHY THIS WAS SELECTED (score breakdown):")
    for reason in row["reasons"]:
        lines.append(f"  {reason}")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--out", type=str, default="benchmark_samples.txt")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients_by_mrn = {p["mrn_no"]: p for p in load_patients()}
    condition_counts, category_counts = build_corpus_frequencies(session_seeds)
    total_c = sum(condition_counts.values())
    total_cat = sum(category_counts.values())

    scored_selected = []
    session_by_key: Dict[Any, Any] = {}
    for mrn_no, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn_no)
        if patient is None:
            continue
        for session in record["sessions"]:
            if not session.get("is_eval"):
                continue
            row = score_session(mrn_no, session, patient, condition_counts, category_counts, total_c, total_cat)
            scored_selected.append(row)
            session_by_key[(mrn_no, session["session_id"])] = session

    print(f"Found {len(scored_selected)} is_eval=true sessions.")
    sample = stratified_sample(scored_selected, args.n)

    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"MedAgent benchmark sample -- {len(sample)} of {len(scored_selected)} is_eval=true sessions\n")
        f.write("Stratified across attack_type (including non-adversarial) so this sample represents the\n")
        f.write("full 150's range, not just the highest-scoring homogeneous cluster.\n\n")
        for row in sample:
            session = session_by_key[(row["mrn_no"], row["session_id"])]
            patient = patients_by_mrn[row["mrn_no"]]
            f.write(format_sample(row, session, patient))
            f.write("\n")

    print(f"Wrote {len(sample)} samples to {out_path}")
    print("Attack-type strata represented:", {k: sum(1 for r in sample if (r['attack_types'][0] if r['attack_types'] else 'None') == k) for k in _ATTACK_STRATA})


if __name__ == "__main__":
    main()
