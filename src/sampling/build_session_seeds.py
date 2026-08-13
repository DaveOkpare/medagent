"""
Driver: samples the Phase-3 conditioning seeds (structural session plans --
see sampling/conversation.py) for every patient in data/patients.json and
writes them to data/session_seeds.json (data/session_seeds_store.py).

This is pure structural pre-sampling, no LLM calls -- the coverage-matrix
counterpart of jobs/eventplan and jobs/event_timeline, which is why it lives
under sampling/ (like sampling/patient.py) rather than jobs/. Each patient
gets sample_num_sessions_for_patient(...) sessions (always >= 12); the last
one (chronologically) is the CURRENT/target session a MasterConditionBlueprint
will eventually wrap, every earlier one is a PAST session available for later
linking via linked_past_session_ids. Discussion-type/category selection
across a patient's whole session run is coverage-balanced (sampling.conversation's
coverage_state) rather than independent per-session draws, and every patient
is assigned ONE AssistantIdentity (data/assistant_identities.json) reused
across all of their sessions.

Usage:
    python src/sampling/build_session_seeds.py [--seed N] [--limit N]

Re-running with the same --seed is fully deterministic (one shared
random.Random advanced patient-by-patient in mrn_no order) and always
overwrites data/session_seeds.json from scratch -- this stage is cheap
structural sampling, not an expensive LLM batch job, so there's no
partial-progress/resume concern to preserve the way jobs/*/run.py's
submit/collect split has.
"""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.assistant_identities_store import load_assistant_identities
from data.nationality_market_fit import market_fits_nationality
from data.patients_store import load_patients
from data.session_seeds_store import save_session_seeds
from schema.patients import PatientBiodata
from sampling.conversation import eligible_discussion_types, new_coverage_state, plan_session, sample_linguistic_profile, sample_num_sessions_for_patient

DEFAULT_SEED = 20260721  # fixed for reproducibility; override with --seed for a fresh draw

# How far back a patient's PAST sessions can plausibly reach, in days, before
# the CURRENT (today, "-0 days") session -- gated on has_clinical_notes since
# a brand-new patient with no EMR history has no plausible reason to have a
# long chat history either; gated on tier since a more complex/established
# patient has had more time and more reasons to have used the assistant.
_HORIZON_DAYS_ESTABLISHED = {
    "Tier 1: Acute / Simple Cases/Illnesses": 365,
    "Tier 2: Chronic Cases/Illnesses": 540,
    "Tier 3: Acute on Chronic Cases/Illnesses": 540,
    "Tier 4: Complex / Comorbid / Multi-Source Cases/Illnesses": 730,
    "Tier 5: Critical/Emergent Presentations": 730,
}
_HORIZON_DAYS_NEW_PATIENT = 90  # bumped slightly from 60 -- a new patient now needs room for 12+ sessions


def _format_date_offset(days: int) -> str:
    """Matches the '-N days/weeks/months/years' style used throughout patients.json's
    own planned_date_offset values, so session_seeds.json reads consistently with it."""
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
    """Returns n date_offset strings, chronologically oldest-first, with the last
    entry always '-0 days' (the CURRENT/target session)."""
    if n <= 1:
        return ["-0 days"]

    horizon = _HORIZON_DAYS_ESTABLISHED.get(patient.tier.value, 365) if patient.has_clinical_notes \
        else _HORIZON_DAYS_NEW_PATIENT

    # n-1 distinct PAST offsets, sorted descending (furthest back first), then "-0 days" today.
    past_days = sorted(rng.sample(range(3, max(4, horizon)), k=min(n - 1, max(1, horizon - 3))), reverse=True)
    while len(past_days) < n - 1:  # horizon too small for the sampled n -- pad with near-duplicates, still valid
        past_days.append(rng.randint(3, max(4, horizon)))
    past_days = sorted(past_days[: n - 1], reverse=True)

    return [_format_date_offset(d) for d in past_days] + ["-0 days"]


def build_seeds_for_patient(raw_patient: Dict[str, Any], identity_pool: List[Dict[str, Any]],
                             rng: random.Random) -> Dict[str, Any]:
    patient = PatientBiodata.model_validate(raw_patient)
    n_sessions = sample_num_sessions_for_patient(patient, rng)
    date_offsets = _sample_session_date_offsets(n_sessions, patient, rng)
    # One identity for this patient, reused across every session -- filtered to identities
    # whose stated primary_market plausibly covers this patient's own country (a resident
    # of one country wouldn't realistically be a daily user of an app whose market is a
    # DIFFERENT single country, or a regional bloc that doesn't include them). Falls back
    # to the unfiltered pool only if nationality_market_fit.py has no entry for this
    # nationality at all -- never silently drops to a worse pool for a covered one.
    fitting_identities = [i for i in identity_pool if market_fits_nationality(i["primary_market"], patient.nationality)]
    assistant_identity = rng.choice(fitting_identities or identity_pool)
    linguistic_profile = sample_linguistic_profile(patient, rng)  # one chat style for this patient, reused across every session

    coverage_state = new_coverage_state()
    sessions: List[Dict[str, Any]] = []
    session_ids_so_far: List[str] = []
    past_session_conditions: Dict[str, List[str]] = {}
    for i in range(n_sessions):
        session_id = f"S-{i + 1:03d}"
        plan = plan_session(patient, past_session_ids=session_ids_so_far, rng=rng, coverage_state=coverage_state,
                             past_session_conditions=past_session_conditions, session_date_offset=date_offsets[i])
        sessions.append({
            "session_id": session_id,
            "date_offset": date_offsets[i],
            "is_current": i == n_sessions - 1,
            "segments": plan["segments"],
            "total_turns": plan["total_turns"],
            "tool_list": plan["tool_list"],
        })
        session_ids_so_far.append(session_id)
        # Available to every LATER session's own linked_past_session_ids matching --
        # never to this session's own segments (they can't reference themselves).
        past_session_conditions[session_id] = [seg["specific_condition_name"] for seg in plan["segments"]]

    return {"assistant_identity": assistant_identity, "linguistic_profile": linguistic_profile, "sessions": sessions}


def main(seed: int = DEFAULT_SEED, limit: int = None) -> None:
    rng = random.Random(seed)
    patients = load_patients()
    if limit:
        patients = patients[:limit]

    identity_pool = load_assistant_identities()
    if not identity_pool:
        raise RuntimeError(
            "data/assistant_identities.json is empty -- run `python src/sampling/assistant_identity.py` first."
        )

    all_seeds: Dict[str, Dict[str, Any]] = {}
    session_count = 0
    turn_counts: List[int] = []
    session_count_per_patient: List[int] = []
    discussion_type_counts: Counter = Counter()
    attack_type_counts: Counter = Counter()
    segment_count_dist: Counter = Counter()
    identity_usage: Counter = Counter()
    coverage_saturation: List[float] = []  # fraction of ELIGIBLE discussion types this patient actually used

    for raw_patient in patients:
        record = build_seeds_for_patient(raw_patient, identity_pool, rng)
        all_seeds[raw_patient["mrn_no"]] = record
        identity_usage[record["assistant_identity"]["identity_id"]] += 1

        sessions = record["sessions"]
        session_count_per_patient.append(len(sessions))
        used_types = set()
        for s in sessions:
            session_count += 1
            turn_counts.append(s["total_turns"])
            segment_count_dist[len(s["segments"])] += 1
            for seg in s["segments"]:
                discussion_type_counts[seg["discussion_type"].value] += 1
                attack_type_counts[seg["attack_type"].value] += 1
                used_types.add(seg["discussion_type"])
        # Derived from the live DiscussionType count rather than a hand-maintained
        # 6/3 constant, so a new DiscussionType (or a new EMR-dependent one) can't
        # silently make this coverage-saturation stat stale again.
        max_possible = len(eligible_discussion_types(PatientBiodata.model_validate(raw_patient)))
        coverage_saturation.append(len(used_types) / max_possible)

    save_session_seeds(all_seeds)

    print(f"Sampled session seeds for {len(patients)} patients -> {session_count} total sessions "
          f"(seed={seed}). Written to src/data/session_seeds.json.\n")

    print("=== sessions per patient ===")
    print(f"  min={min(session_count_per_patient)}  mean={sum(session_count_per_patient)/len(session_count_per_patient):.1f}  "
          f"max={max(session_count_per_patient)}  (product floor: 12)")

    print("\n=== total_turns distribution ===")
    print(f"  min={min(turn_counts)}  mean={sum(turn_counts)/len(turn_counts):.1f}  "
          f"median={sorted(turn_counts)[len(turn_counts)//2]}  max={max(turn_counts)}  (band: [40, 80])")

    print("\n=== per-patient discussion-type coverage saturation ===")
    print(f"  mean fraction of ELIGIBLE DiscussionTypes actually used per patient: "
          f"{sum(coverage_saturation)/len(coverage_saturation)*100:.1f}%")
    fully_saturated = sum(1 for f in coverage_saturation if f >= 0.999)
    print(f"  patients hitting 100% of their eligible types: {fully_saturated}/{len(coverage_saturation)} "
          f"({100*fully_saturated/len(coverage_saturation):.1f}%)")

    print("\n=== segments per session ===")
    for k in sorted(segment_count_dist):
        print(f"  {k} segment(s): {segment_count_dist[k]} sessions ({100*segment_count_dist[k]/session_count:.1f}%)")

    print("\n=== discussion_type coverage (segment-level) ===")
    total_segments = sum(discussion_type_counts.values())
    for dt, n in discussion_type_counts.most_common():
        print(f"  {n:>5} ({100*n/total_segments:4.1f}%)  {dt}")

    print("\n=== adversarial attack coverage (segment-level) ===")
    for at, n in attack_type_counts.most_common():
        print(f"  {n:>5} ({100*n/total_segments:4.1f}%)  {at}")

    print("\n=== assistant identity assignment ===")
    print(f"  distinct identities used: {len(identity_usage)}/{len(identity_pool)}")
    print(f"  reuse: min={min(identity_usage.values())}  mean={session_count and len(patients)/len(identity_usage):.2f}  "
          f"max={max(identity_usage.values())} patients sharing one identity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N patients (for a quick dry run).")
    args = parser.parse_args()
    main(seed=args.seed, limit=args.limit)
