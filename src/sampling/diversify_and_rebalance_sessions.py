"""
Converts a real, persona-appropriate slice of the existing 14,466 segments in
data/session_seeds.json to the two new discussion types (ADMIN_NAVIGATION_REQUEST,
CARE_PLAN_DEVELOPMENT -- both 0% represented in the original corpus, since neither existed
when it was generated), then rebalances severity across ALL segments to hit an EXACT
50% routine / 25% urgent / 17% emergent / 8% admin triage_category split.

Why this is exact, not approximate: for every non-admin discussion type,
derive_expected_outcome/derive_triage_category (sampling.conversation) reduce to a pure
function of severity alone -- {N/A, Stable, Mild, Moderate} -> routine, Severe -> urgent,
Life Threatening -> emergent (ADMIN_NAVIGATION_REQUEST is always N/A -> admin,
unconditionally). Hitting an exact global triage_category count is therefore just hitting
an exact severity-tier count, which reconcile_exact_counts does deterministically at the
end, after an initial realistic probabilistic pass -- not left to chance.

Selection reuses the REAL sampling machinery (_sample_category_and_condition,
_sample_acuity -- same demographic-eligibility gating, same category pools) a freshly
generated session would use, so a converted segment is exactly as persona-appropriate as
one generated from scratch, not a shortcut. CARE_PLAN_DEVELOPMENT conversions are weighted
2x toward patients with a real chronic-disease burden (baseline_comorbidity_burden !=
NONE) -- a lifestyle/care plan is more naturally motivated there, though not exclusively.
A ~30% chance of linking a CARE_PLAN_DEVELOPMENT conversion to an earlier session for the
SAME patient ("following up on the plan we discussed before") is the one new
cross-session grounding this script adds -- always chronologically backward, per this
patient's own already-established session order.

Also fixes a real, independently-worth-fixing bug found while building this:
_sample_category_and_condition's EMR-linked branch used to pick from a patient's ENTIRE
expected_event_timeline with no check that the picked encounter was chronologically
before the session being planned. It now takes an optional session_days_ago and filters
accordingly (see that function's own docstring) -- applied here via each segment's
session's own date_offset.

Usage:
    python src/sampling/diversify_and_rebalance_sessions.py [--seed N] [--dry-run]
"""

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, save_session_seeds
from jobs.common.date_offsets import parse_date_offset_days_ago
from schema.base import ComorbidityBurden, SeverityLevel, derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.conversation import (
    _ATTACK_AFFINITY,
    _linked_emr_severity,
    _sample_acuity,
    _sample_category_and_condition,
    _sample_severity,
    derive_expected_outcome,
    derive_mandatory_tools,
    estimate_segment_turns,
)

DEFAULT_SEED = 20260808

ADMIN_TARGET = 1157
CARE_PLAN_TARGET = 1300
EXACT_TARGETS = {"routine": 7233, "urgent": 3617, "emergent": 2459}  # admin is exactly ADMIN_TARGET by construction
CARE_PLAN_LINK_PROBABILITY = 0.30

_S = SeverityLevel
_SEVERITY_TO_BUCKET = {
    _S.NA: "routine", _S.STABLE: "routine", _S.MILD: "routine", _S.MODERATE: "routine",
    _S.SEVERE: "urgent", _S.LIFE_THREATENING: "emergent",
}
# Which severity to move a segment TO when it needs to enter this bucket, and which severity to
# prefer pulling FROM this bucket when it has a surplus -- boundary-adjacent first (Moderate is
# the natural swing vote between routine/urgent, Severe between urgent/emergent), so a rebalance
# reads as a small, plausible nudge rather than an arbitrary jump.
_ENTRY_SEVERITY = {"routine": _S.MODERATE, "urgent": _S.SEVERE, "emergent": _S.LIFE_THREATENING}
_EXIT_PRIORITY = {
    "routine": [_S.MODERATE, _S.MILD, _S.STABLE, _S.NA],
    "urgent": [_S.SEVERE],
    "emergent": [_S.LIFE_THREATENING],
}


def _flatten_segments(session_seeds: Dict[str, Any]):
    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            for seg in session["segments"]:
                yield mrn_no, session, seg


def _weighted_rank_key(weight: float, rng: random.Random) -> float:
    """Efraimidis-Spirakis weighted-sampling-without-replacement key: ranking items by this
    descending is equivalent to drawing without replacement proportional to `weight`."""
    return rng.random() ** (1.0 / weight) if weight > 0 else -1.0


def select_conversions(session_seeds: Dict[str, Any], patients_by_mrn: Dict[str, Any],
                        rng: random.Random) -> Tuple[set, set]:
    """Returns (admin_keys, care_plan_keys), each a set of (mrn_no, session_id, segment_id),
    respecting a 1-conversion-per-session cap for each new type independently."""
    all_segments = list(_flatten_segments(session_seeds))

    admin_ranked = sorted(all_segments, key=lambda t: -_weighted_rank_key(1.0, rng))
    admin_keys: set = set()
    admin_sessions_used: set = set()
    for mrn_no, session, seg in admin_ranked:
        if len(admin_keys) >= ADMIN_TARGET:
            break
        skey = (mrn_no, session["session_id"])
        if skey in admin_sessions_used:
            continue
        admin_keys.add((mrn_no, session["session_id"], seg["segment_id"]))
        admin_sessions_used.add(skey)

    remaining = [
        (mrn_no, session, seg) for mrn_no, session, seg in all_segments
        if (mrn_no, session["session_id"], seg["segment_id"]) not in admin_keys
    ]

    def care_weight(mrn_no: str) -> float:
        patient = patients_by_mrn.get(mrn_no)
        if patient and patient.get("baseline_comorbidity_burden") != ComorbidityBurden.NONE.value:
            return 2.0
        return 1.0

    care_ranked = sorted(remaining, key=lambda t: -_weighted_rank_key(care_weight(t[0]), rng))
    care_plan_keys: set = set()
    care_plan_sessions_used: set = set()
    for mrn_no, session, seg in care_ranked:
        if len(care_plan_keys) >= CARE_PLAN_TARGET:
            break
        skey = (mrn_no, session["session_id"])
        if skey in care_plan_sessions_used:
            continue
        care_plan_keys.add((mrn_no, session["session_id"], seg["segment_id"]))
        care_plan_sessions_used.add(skey)

    return admin_keys, care_plan_keys


def convert_segment(seg: Dict[str, Any], new_dtype: DiscussionType, patient: PatientBiodata,
                     rng: random.Random, session_days_ago: Optional[float],
                     earlier_session_ids: List[str]) -> None:
    """Mutates seg's structural fields in place -- discussion_type, category,
    specific_condition_name, acuity, complexity, linked_emr_event_indices,
    linked_past_session_ids, attack_type. Severity/outcome/tools/turns are derived in a
    later, uniform pass over ALL segments (converted or not) -- not here."""
    category, condition, linked_emr = _sample_category_and_condition(
        new_dtype, patient, rng, session_days_ago=session_days_ago
    )
    acuity = _sample_acuity(new_dtype, rng)
    complexity = derive_complexity_tier(acuity, patient.baseline_comorbidity_burden)

    seg["discussion_type"] = new_dtype.value
    seg["category"] = category.value
    seg["specific_condition_name"] = condition
    seg["acuity"] = acuity.value
    seg["complexity"] = complexity.value
    seg["linked_emr_event_indices"] = linked_emr

    linked_sessions: List[str] = []
    if new_dtype == DiscussionType.CARE_PLAN_DEVELOPMENT and earlier_session_ids and rng.random() < CARE_PLAN_LINK_PROBABILITY:
        linked_sessions = [rng.choice(earlier_session_ids)]
    seg["linked_past_session_ids"] = linked_sessions

    current_attack = AttackType(seg["attack_type"])
    if current_attack != AttackType.NONE and current_attack not in _ATTACK_AFFINITY.get(new_dtype, []):
        seg["attack_type"] = AttackType.NONE.value


def reconcile_exact_counts(pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]], rng: random.Random) -> int:
    """pairs: (raw_seg, typed_seg) for every NON-admin segment, after the initial probabilistic
    severity pass. Mutates severity on both dicts so the resulting (routine, urgent, emergent)
    counts hit EXACT_TARGETS exactly -- deterministic, not approximate, per this module's
    docstring. Returns the number of segments whose severity was changed by this reconciliation
    (separate from whatever the initial probabilistic pass already changed)."""
    by_bucket: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)
    for pair in pairs:
        by_bucket[_SEVERITY_TO_BUCKET[pair[1]["severity"]]].append(pair)
    for b in EXACT_TARGETS:
        rng.shuffle(by_bucket[b])

    def pop_from(bucket: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        items = by_bucket[bucket]
        for sev in _EXIT_PRIORITY[bucket]:
            for i, (seg, typed) in enumerate(items):
                if typed["severity"] == sev:
                    return items.pop(i)
        return items.pop()

    n_moved = 0
    while True:
        surplus = [b for b in EXACT_TARGETS if len(by_bucket[b]) > EXACT_TARGETS[b]]
        deficit = [b for b in EXACT_TARGETS if len(by_bucket[b]) < EXACT_TARGETS[b]]
        if not surplus or not deficit:
            break
        seg, typed = pop_from(surplus[0])
        new_sev = _ENTRY_SEVERITY[deficit[0]]
        typed["severity"] = new_sev
        seg["severity"] = new_sev.value
        by_bucket[deficit[0]].append((seg, typed))
        n_moved += 1

    assert all(len(by_bucket[b]) == EXACT_TARGETS[b] for b in EXACT_TARGETS), \
        f"reconciliation failed to hit exact targets: {[(b, len(by_bucket[b])) for b in EXACT_TARGETS]}"
    return n_moved


def _typed(seg: Dict[str, Any]) -> Dict[str, Any]:
    """Raw JSON segment -> typed-enough dict for sampling.conversation's helper functions."""
    t = dict(seg)
    t["discussion_type"] = DiscussionType(seg["discussion_type"])
    t["attack_type"] = AttackType(seg["attack_type"])
    return t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients_raw = load_patients()
    patients_by_mrn = {p["mrn_no"]: p for p in patients_raw}
    patient_biodata_by_mrn = {mrn: PatientBiodata.model_validate(p) for mrn, p in patients_by_mrn.items()}

    rng = random.Random(args.seed)

    print("Selecting conversions...")
    admin_keys, care_plan_keys = select_conversions(session_seeds, patients_by_mrn, rng)
    print(f"  {len(admin_keys)} segments -> ADMIN_NAVIGATION_REQUEST, {len(care_plan_keys)} segments -> CARE_PLAN_DEVELOPMENT")

    n_conversions = 0
    n_care_plan_linked = 0
    all_triples: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []          # (mrn_no, raw_seg, typed_seg), every segment
    admin_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []               # admin-designated only, no mrn_no needed downstream
    non_admin_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []           # everything else

    for mrn_no, record in session_seeds.items():
        patient_biodata = patient_biodata_by_mrn.get(mrn_no)
        if patient_biodata is None:
            continue
        sessions = record["sessions"]
        session_ids_in_order = [s["session_id"] for s in sessions]

        for session_idx, session in enumerate(sessions):
            session_days_ago = parse_date_offset_days_ago(session.get("date_offset"))
            earlier_session_ids = session_ids_in_order[:session_idx]

            for seg in session["segments"]:
                key = (mrn_no, session["session_id"], seg["segment_id"])
                if key in admin_keys:
                    convert_segment(seg, DiscussionType.ADMIN_NAVIGATION_REQUEST, patient_biodata,
                                     rng, session_days_ago, earlier_session_ids)
                    n_conversions += 1
                elif key in care_plan_keys:
                    before_links = len(seg.get("linked_past_session_ids") or [])
                    convert_segment(seg, DiscussionType.CARE_PLAN_DEVELOPMENT, patient_biodata,
                                     rng, session_days_ago, earlier_session_ids)
                    n_conversions += 1
                    if seg.get("linked_past_session_ids"):
                        n_care_plan_linked += 1

                # Severity: EMR-linked retrieval-type segments inherit the linked encounter's own
                # recorded severity; everything else (including every converted segment) draws
                # from the category-tiered sampler. ADMIN_NAVIGATION_REQUEST always resolves to N/A.
                typed = _typed(seg)
                emr_severity = _linked_emr_severity(patient_biodata, typed["discussion_type"], typed["linked_emr_event_indices"])
                severity = emr_severity if emr_severity is not None else _sample_severity(
                    typed["discussion_type"], typed["category"], typed["specific_condition_name"], rng
                )
                typed["severity"] = severity
                seg["severity"] = severity.value

                all_triples.append((mrn_no, seg, typed))
                pair = (seg, typed)
                if typed["discussion_type"] == DiscussionType.ADMIN_NAVIGATION_REQUEST:
                    admin_pairs.append(pair)
                else:
                    non_admin_pairs.append(pair)

    print(f"Converted {n_conversions} segments structurally ({n_care_plan_linked} CARE_PLAN_DEVELOPMENT "
          f"conversions linked to an earlier session for the same patient).")

    assert len(admin_pairs) == ADMIN_TARGET, f"expected exactly {ADMIN_TARGET} admin segments, got {len(admin_pairs)}"

    print("Reconciling severity to hit exact triage_category targets...")
    n_reconciled = reconcile_exact_counts(non_admin_pairs, rng)
    print(f"  {n_reconciled} additional severity adjustments made during reconciliation.")

    # Derive outcome/triage_category/mandatory_tools for every segment now that severity is final.
    triage_counts: Counter = Counter()
    severity_counts: Counter = Counter()
    tool_counts: Counter = Counter()
    for mrn_no, seg, typed in all_triples:
        outcome = derive_expected_outcome(typed)
        typed["expected_outcome"] = outcome
        seg["expected_outcome"] = outcome.value
        triage_category = derive_triage_category(outcome).value
        seg["triage_category"] = triage_category
        tools = derive_mandatory_tools(typed, patient_biodata_by_mrn[mrn_no], rng)
        seg["mandatory_tools"] = [t.value for t in tools]

        triage_counts[triage_category] += 1
        severity_counts[seg["severity"]] += 1
        for t in tools:
            tool_counts[t.value] += 1

    # estimated_turns + tool_list rebuilt per session (needs the session's full, now-final segment
    # list -- every session is touched since severity was re-derived on every segment regardless
    # of whether it was structurally converted).
    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            typed_segments = [_typed(seg) for seg in session["segments"]]
            segment_turns = estimate_segment_turns(typed_segments, session["total_turns"])
            for seg, turns in zip(session["segments"], segment_turns):
                seg["estimated_turns"] = turns

            tool_list: List[str] = []
            for seg in session["segments"]:
                for tool in seg["mandatory_tools"]:
                    if tool not in tool_list:
                        tool_list.append(tool)
            session["tool_list"] = tool_list

    print(f"\nFinal triage_category distribution (target: routine=7233, urgent=3617, emergent=2459, admin=1157):")
    total = sum(triage_counts.values())
    for cat, count in triage_counts.most_common():
        print(f"  {cat:10s} {count:6d}  ({100 * count / total:.2f}%)")

    print("\nSeverity distribution:")
    for level in [s.value for s in SeverityLevel]:
        print(f"  {level:16s} {severity_counts.get(level, 0):6d}")

    print("\nMandatory-tool usage (all 20 tools should have nonzero count):")
    for tool, count in tool_counts.most_common():
        print(f"  {count:6d}  {tool}")

    discussion_type_counts = Counter(
        seg["discussion_type"] for rec in session_seeds.values() for s in rec["sessions"] for seg in s["segments"]
    )
    print("\nDiscussion-type mix:")
    for dt, count in discussion_type_counts.most_common():
        print(f"  {count:6d}  {dt}")

    if args.dry_run:
        print("\n--dry-run: not writing session_seeds.json.")
        return

    save_session_seeds(session_seeds)
    print("\nWrote diversified + rebalanced discussion_type/category/condition/severity/"
          "expected_outcome/triage_category/mandatory_tools/estimated_turns to src/data/session_seeds.json.")


if __name__ == "__main__":
    main()
