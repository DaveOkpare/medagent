"""
Builds data/session_seeds_eval.json for the eval-only patient cohort
(data/patientbiodata_eval.json) -- structurally identical driver to
sampling/build_session_seeds.py (reuses the exact same plan_session/
new_coverage_state machinery, since that machinery already operates on any
valid PatientBiodata + is proven correct after this session's earlier
corpus-wide coherence audits), just pointed at the eval patient pool and a
separate output file so eval sessions never mix into the training
session_seeds.json.

After the structural sampling pass, this script also:
  1. Adds each segment's `details` narrative brief (sampling/add_segment_details.py's
     build_segment_details, reused directly) -- grounded in the eval patient's own
     persona/expected_event_timeline, same as the main corpus.
  2. Scores every session with sampling/select_benchmark_sessions.py's own
     score_session() (the same weighted structural-difficulty function used to
     build the 150-session main-corpus benchmark) and tags each session
     `difficulty: "easy" | "medium" | "hard"` by percentile thresholds tuned to
     land close to the requested 10% / 30% / 60% split.

Usage:
    python src/sampling/build_eval_sessions.py [--seed N] [--dry-run]
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.assistant_identities_store import load_assistant_identities
from data.nationality_market_fit import market_fits_nationality
from schema.conversations import DiscussionType
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import eligible_discussion_types, new_coverage_state, plan_session, sample_linguistic_profile
from sampling.select_benchmark_sessions import build_corpus_frequencies, score_session

DEFAULT_SEED = 20260812
PATIENTS_PATH = Path(__file__).resolve().parents[1] / "data" / "patient_eval.json"
OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "session_seeds_eval.json"

_HORIZON_DAYS_ESTABLISHED = {
    "Tier 1: Acute / Simple Cases/Illnesses": 365,
    "Tier 2: Chronic Cases/Illnesses": 540,
    "Tier 3: Acute on Chronic Cases/Illnesses": 540,
    "Tier 4: Complex / Comorbid / Multi-Source Cases/Illnesses": 730,
    "Tier 5: Critical/Emergent Presentations": 730,
}
_HORIZON_DAYS_NEW_PATIENT = 90

# Deliberately NOT sampling.conversation.sample_num_sessions_for_patient (main-corpus product
# requirement of >=12 sessions/patient) -- the user's explicit numeric target for THIS cohort is
# 250-500 TOTAL sessions spread across 50-100 patients, which a >=12 floor makes arithmetically
# impossible (80 patients x 12 = 960, already past the ceiling). Scaled-down ranges below target
# a ~4-6 session/patient mean instead, still tier-conditioned (more sessions for higher-burden/
# more-complex patients, same intuition as the main corpus) so session COUNT itself remains a
# realistic signal rather than a flat draw.
_EVAL_SESSION_RANGE_BY_TIER = {
    "Tier 1: Acute / Simple Cases/Illnesses": (2, 5),
    "Tier 2: Chronic Cases/Illnesses": (3, 7),
    "Tier 3: Acute on Chronic Cases/Illnesses": (3, 7),
    "Tier 4: Complex / Comorbid / Multi-Source Cases/Illnesses": (5, 9),
    "Tier 5: Critical/Emergent Presentations": (5, 9),
}
_EVAL_SESSION_MODE_FRACTION = 0.5
_EVAL_SESSION_RANGE_NEW_PATIENT = (1, 3)
_EVAL_OUTLIER_SESSION_PROBABILITY = 0.05
_EVAL_OUTLIER_SESSION_RANGE = (10, 14)


def sample_num_eval_sessions(patient: PatientBiodata, rng: random.Random) -> int:
    if rng.random() < _EVAL_OUTLIER_SESSION_PROBABILITY:
        return rng.randint(*_EVAL_OUTLIER_SESSION_RANGE)
    if not patient.has_clinical_notes:
        return rng.randint(*_EVAL_SESSION_RANGE_NEW_PATIENT)
    lo, hi = _EVAL_SESSION_RANGE_BY_TIER.get(patient.tier.value, (2, 5))
    mode = lo + (hi - lo) * _EVAL_SESSION_MODE_FRACTION
    return int(round(rng.triangular(lo, hi, mode)))


def _format_date_offset(days: int) -> str:
    if days <= 0:
        return "-0 days"
    if days < 14:
        return f"-{days} days"
    if days < 60:
        return f"-{max(1, days // 7)} weeks"
    if days < 730:
        return f"-{max(1, days // 30)} months"
    return f"-{max(1, days // 365)} years"


def _sample_session_date_offsets(n: int, patient: PatientBiodata, rng: random.Random) -> List[str]:
    if n <= 1:
        return ["-0 days"]
    horizon = _HORIZON_DAYS_ESTABLISHED.get(patient.tier.value, 365) if patient.has_clinical_notes else _HORIZON_DAYS_NEW_PATIENT
    past_days = sorted(rng.sample(range(3, max(4, horizon)), k=min(n - 1, max(1, horizon - 3))), reverse=True)
    while len(past_days) < n - 1:
        past_days.append(rng.randint(3, max(4, horizon)))
    past_days = sorted(past_days[: n - 1], reverse=True)
    return [_format_date_offset(d) for d in past_days] + ["-0 days"]


def build_seeds_for_patient(raw_patient: Dict[str, Any], identity_pool: List[Dict[str, Any]], rng: random.Random) -> Dict[str, Any]:
    patient = PatientBiodata.model_validate(raw_patient)
    n_sessions = sample_num_eval_sessions(patient, rng)
    date_offsets = _sample_session_date_offsets(n_sessions, patient, rng)
    fitting_identities = [i for i in identity_pool if market_fits_nationality(i["primary_market"], patient.nationality)]
    assistant_identity = rng.choice(fitting_identities or identity_pool)
    linguistic_profile = sample_linguistic_profile(patient, rng)

    coverage_state = new_coverage_state()
    sessions: List[Dict[str, Any]] = []
    session_ids_so_far: List[str] = []
    past_session_conditions: Dict[str, List[str]] = {}
    for i in range(n_sessions):
        session_id = f"S-{i + 1:03d}"
        plan = plan_session(patient, past_session_ids=session_ids_so_far, rng=rng, coverage_state=coverage_state,
                             past_session_conditions=past_session_conditions, session_date_offset=date_offsets[i],
                             exclude_types={DiscussionType.ADMIN_NAVIGATION_REQUEST})
        sessions.append({
            "session_id": session_id,
            "date_offset": date_offsets[i],
            "is_current": i == n_sessions - 1,
            "segments": plan["segments"],
            "total_turns": plan["total_turns"],
            "tool_list": plan["tool_list"],
        })
        session_ids_so_far.append(session_id)
        past_session_conditions[session_id] = [seg["specific_condition_name"] for seg in plan["segments"]]

    return {"assistant_identity": assistant_identity, "linguistic_profile": linguistic_profile, "sessions": sessions}


def _tag_details(all_seeds: Dict[str, Dict[str, Any]], patients_by_mrn: Dict[str, Dict[str, Any]]) -> None:
    for mrn_no, record in all_seeds.items():
        patient = patients_by_mrn[mrn_no]
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
        for session in record["sessions"]:
            for seg in session["segments"]:
                seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)


def _tag_difficulty(all_seeds: Dict[str, Dict[str, Any]], patients_by_mrn: Dict[str, Dict[str, Any]],
                     target_easy: float = 0.10, target_medium: float = 0.30) -> Dict[str, Any]:
    condition_counts, category_counts = build_corpus_frequencies(all_seeds)
    total_condition_segments = sum(condition_counts.values())
    total_category_segments = sum(category_counts.values())

    scored = []
    for mrn_no, record in all_seeds.items():
        patient = patients_by_mrn[mrn_no]
        for session in record["sessions"]:
            result = score_session(mrn_no, session, patient, condition_counts, category_counts,
                                    total_condition_segments, total_category_segments)
            scored.append((mrn_no, session, result["score"]))

    scored.sort(key=lambda x: x[2])
    n = len(scored)
    easy_cut = int(n * target_easy)
    medium_cut = int(n * (target_easy + target_medium))

    for i, (mrn_no, session, score) in enumerate(scored):
        difficulty = "easy" if i < easy_cut else ("medium" if i < medium_cut else "hard")
        session["difficulty"] = difficulty
        session["difficulty_score"] = score
        session["is_eval"] = True

    dist = Counter(s["difficulty"] for _, s, _ in scored)
    return {"n": n, "dist": dict(dist), "score_min": scored[0][2], "score_max": scored[-1][2]}


def main(seed: int = DEFAULT_SEED, dry_run: bool = False) -> None:
    rng = random.Random(seed)
    patients = json.loads(PATIENTS_PATH.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in patients}

    identity_pool = load_assistant_identities()
    if not identity_pool:
        raise RuntimeError("data/assistant_identities.json is empty -- run sampling/assistant_identity.py first.")

    all_seeds: Dict[str, Dict[str, Any]] = {}
    session_count = 0
    turn_counts: List[int] = []
    discussion_type_counts: Counter = Counter()

    for raw_patient in patients:
        record = build_seeds_for_patient(raw_patient, identity_pool, rng)
        all_seeds[raw_patient["mrn_no"]] = record
        for s in record["sessions"]:
            session_count += 1
            turn_counts.append(s["total_turns"])
            for seg in s["segments"]:
                discussion_type_counts[seg["discussion_type"].value] += 1

    # Round-trip through JSON now (enum -> plain string) so build_segment_details/score_session
    # below operate on the exact same plain-dict shape they'd see reading back a saved
    # session_seeds.json -- matching how these three stages actually chain in production
    # (three separate scripts, each reading/writing the file) rather than risking a subtle
    # str-Enum-vs-plain-string mismatch by calling them on the still-enum-valued in-memory dicts.
    all_seeds = json.loads(json.dumps(all_seeds, default=lambda o: getattr(o, "value", str(o))))

    _tag_details(all_seeds, patients_by_mrn)
    difficulty_report = _tag_difficulty(all_seeds, patients_by_mrn)

    print(f"Sampled {session_count} eval sessions across {len(patients)} patients (seed={seed}).")
    print(f"total_turns: min={min(turn_counts)} mean={sum(turn_counts)/len(turn_counts):.1f} max={max(turn_counts)}")
    print(f"difficulty distribution: {difficulty_report['dist']} "
          f"(target ~10% easy / 30% medium / 60% hard of {difficulty_report['n']})")
    print(f"score range: {difficulty_report['score_min']:.1f} - {difficulty_report['score_max']:.1f}")
    print("\ndiscussion_type coverage:")
    total_segs = sum(discussion_type_counts.values())
    for dt, c in discussion_type_counts.most_common():
        print(f"  {c:>5} ({100*c/total_segs:4.1f}%)  {dt}")

    if dry_run:
        print("\n--dry-run: not writing session_seeds_eval.json.")
        return

    OUT_PATH.write_text(json.dumps(all_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    main(seed=args.seed, dry_run=args.dry_run)
