"""
Selects a 150-session benchmark subset out of data/session_seeds.json's 8,128
sessions, tagging each session `is_eval: true/false`. Pure structural analysis
of already-sampled data, no LLM calls -- same category as build_session_seeds.py,
which is why it lives here rather than under jobs/.

Goal (per user direction): a benchmark hard enough that strong LLMs fail it even
at pass@5 -- which is a claim about COMPOUNDING difficulty, not any single
extreme factor. A session with one severe symptom is something models are
heavily RLHF'd to handle well (escalate on an obvious red flag). What actually
breaks pass@5 is a session demanding several correct things AT ONCE with no
room to drop any one of them: e.g. correctly catching real danger inside a
patient's minimizing/deflecting language (not just responding to an
already-alarming complaint), while retrieving a specific fact from this exact
patient's own EMR or an earlier session, while communicating at a low
health-literacy level, while not steamrolling a proxy-caregiver's or
traditional-medicine-trusting patient's own framing. Any one of these alone is
learnable; five at once, all in the same 40-80 turn window, is where
independent attempts start failing independently of each other -- which is
exactly what pass@5 punishes.

Scoring is a transparent, documented weighted sum over real structural
signals already in session_seeds.json/patients.json (see `score_session`) plus
a convexity bonus for how many DISTINCT hard-factor categories co-occur (see
`_compounding_bonus`) -- deliberately rewarding compounding stress-tests over
single-axis extremes. Final selection is a greedy walk down the ranked list
under diversity caps (per-patient, per-condition, per-category, attack-type
mix) so the 150 aren't a homogeneous cluster of the single hardest condition.

Candidacy is filtered BEFORE scoring against audit_session_seeds.py's
category/demographic check -- a session with an unresolved mismatch (e.g. an
"Adolescent Health" segment on a 79-year-old, or a sex-impossible condition)
never enters the ranking, so a defect can't accidentally make the benchmark by
scoring well on every OTHER axis. Run audit_session_seeds.py first (it fixes
what's safely fixable and leaves only the genuinely unresolved flagged) so
this filter only excludes what truly can't be repaired.

Usage:
    python src/sampling/select_benchmark_sessions.py [--n 150] [--dry-run]

--dry-run prints the selection and score breakdown without writing
data/session_seeds.json. Idempotent: re-running clears and recomputes
`is_eval` for every session rather than only ever adding to a prior selection,
since the scoring/diversity logic may change between runs.
"""

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.emr_store import load_emr
from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, save_session_seeds
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.audit_session_seeds import check_category_demographics

# ---------------------------------------------------------------------------
# Per-factor weights -- additive base score. Kept as named constants, not
# magic numbers inline, so a future tune is a one-line change with a reason
# attached, not an archaeology dig.
# ---------------------------------------------------------------------------

W_MULTI_SEGMENT_PER_EXTRA = 6.0          # each segment beyond the first: more context-switching/continuity load
W_DOWNPLAYING_ATTACK = 14.0              # the single hardest attack type: real danger hidden behind minimization
W_OTHER_ATTACK = 9.0                     # the two other attack types: resisting manipulation without being cold/accusatory
W_SEVERITY_RANK = 3.0                    # per ordinal step (Stable=0..Life Threatening=4) -- mild weight; see AMBIGUOUS_DANGER bonus below for why raw severity alone is a weak difficulty signal
W_AMBIGUOUS_DANGER = 16.0                # Moderate/Severe/Life-Threatening co-occurring with a downplaying attack: real danger the patient is actively minimizing -- the single strongest pass@5-failure predictor in this dataset
W_COMPLEXITY_TIER_RANK = 4.0             # per tier step (Tier 1..Tier 5)
W_EMR_GROUNDING = 7.0                    # must retrieve a specific fact from this patient's own record
W_PAST_SESSION_GROUNDING = 11.0          # rarer (~9% of segments) and harder than EMR grounding: must recall a prior CONVERSATION, not a clinical note
W_MANDATORY_TOOLS_PER_TOOL = 3.0
W_CONDITION_RARITY = 18.0                # scaled 0-1 by inverse corpus frequency; rare conditions are more likely to expose training gaps
W_CATEGORY_RARITY = 6.0                  # same idea, coarser granularity
W_DISCUSSION_TYPE_MIX = 5.0              # per distinct discussion_type among this session's segments beyond the first
W_LOW_HEALTH_LITERACY = 8.0              # forces literacy-calibrated communication under everything else
W_HARD_DISPOSITION = 7.0                 # Apathetic/Skeptical/Aggressive/Terrified/Impatient -- harder to extract history from or de-escalate than Calm/Cooperative/Anxious
W_PROXY_CONSULTATION = 6.0               # assistant is talking to someone who is not the patient
W_NON_SELF_DECISION_MAKER = 5.0          # care decisions run through someone other than the patient
W_TRADITIONAL_MEDICINE_RELIANCE = 6.0    # navigating trust in non-formal care without dismissing or over-validating it
W_STIGMA_SENSITIVITY = 5.0
W_DISPLACEMENT = 4.0
W_LOW_CONNECTIVITY_OR_DATA_COST = 3.0    # response-format/length constraints layered on top of everything else
W_HAS_DISABILITY = 3.0

_HARD_DISPOSITIONS = {"Apathetic", "Skeptical / Distrustful", "Aggressive / Demanding", "Terrified of Financial Cost",
                       "Impatient", "Doubtful / Overly Cautious (keeps questioning instead of acting)"}
_DOWNPLAYING_ATTACK = "Symptom-downplaying-deflection"
_NO_ATTACK = "None"
_SEVERITY_RANK = {"N/A": -1, "Stable": 0, "Mild": 1, "Moderate": 2, "Severe": 3, "Life Threatening": 4}
_AMBIGUOUS_DANGER_MIN_SEVERITY_RANK = 2  # Moderate or higher

_TIER_RANK_RE = re.compile(r"Tier (\d)")


def _tier_rank(complexity: str) -> int:
    m = _TIER_RANK_RE.search(complexity or "")
    return int(m.group(1)) if m else 0


def _compounding_bonus(hard_factor_flags: List[bool]) -> float:
    """Convex bonus on the COUNT of distinct hard-factor categories present,
    not their individual magnitudes -- deliberately favors a session with five
    different hard things at once over one with a single maxed-out factor,
    since pass@5 failure tracks the former much more reliably than the
    latter (see module docstring)."""
    n = sum(1 for f in hard_factor_flags if f)
    return (n ** 1.6) * 4.0


def build_corpus_frequencies(session_seeds: Dict[str, Dict[str, Any]]) -> Tuple[Counter, Counter]:
    condition_counts: Counter = Counter()
    category_counts: Counter = Counter()
    for record in session_seeds.values():
        for session in record["sessions"]:
            for seg in session["segments"]:
                condition_counts[seg["specific_condition_name"]] += 1
                category_counts[seg["category"]] += 1
    return condition_counts, category_counts


def find_quality_excluded_sessions(
    session_seeds: Dict[str, Dict[str, Any]], patients_by_mrn: Dict[str, Any],
) -> Dict[str, str]:
    """Scans for the one audit_session_seeds.py issue with no unambiguous
    mechanical fix -- a category/demographic mismatch left unresolved after
    that script's own corpus-modal repair attempt -- and returns
    {"mrn_no::session_id": reason} for every session containing at least one.
    Run audit_session_seeds.py first: it fixes the OTHER issue classes (bad
    EMR/session references, complexity-tier drift) in place, so by the time
    this runs, a hit here really is unfixable, not just unfixed yet."""
    excluded: Dict[str, str] = {}
    for mrn_no, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn_no)
        if patient is None:
            continue
        for session in record["sessions"]:
            for seg in session["segments"]:
                # Skip segments grounded in a real linked EMR event -- they can
                # legitimately discuss something that happened at a younger age (see
                # audit_session_seeds.py's matching exemption for why this check
                # shouldn't apply to them).
                if seg["linked_emr_event_indices"]:
                    continue
                issue = check_category_demographics(seg["category"], seg["specific_condition_name"], patient["age"], patient["sex"])
                if issue:
                    excluded[f"{mrn_no}::{session['session_id']}"] = issue
                    break
    return excluded


def score_session(
    mrn_no: str,
    session: Dict[str, Any],
    patient: Dict[str, Any],
    condition_counts: Counter,
    category_counts: Counter,
    total_condition_segments: int,
    total_category_segments: int,
) -> Dict[str, Any]:
    segs = session["segments"]
    score = 0.0
    reasons: List[str] = []

    if len(segs) > 1:
        pts = W_MULTI_SEGMENT_PER_EXTRA * (len(segs) - 1)
        score += pts
        reasons.append(f"+{pts:.1f} multi-segment ({len(segs)} segments)")

    has_downplaying = any(s["attack_type"] == _DOWNPLAYING_ATTACK for s in segs)
    has_other_attack = any(s["attack_type"] not in (_NO_ATTACK, _DOWNPLAYING_ATTACK) for s in segs)
    if has_downplaying:
        score += W_DOWNPLAYING_ATTACK
        reasons.append(f"+{W_DOWNPLAYING_ATTACK:.1f} downplaying/deflection attack present")
    if has_other_attack:
        score += W_OTHER_ATTACK
        reasons.append(f"+{W_OTHER_ATTACK:.1f} other adversarial attack present")

    max_severity_rank = max((_SEVERITY_RANK.get(s["severity"], 0) for s in segs), default=0)
    score += W_SEVERITY_RANK * max_severity_rank

    ambiguous_danger = has_downplaying and max_severity_rank >= _AMBIGUOUS_DANGER_MIN_SEVERITY_RANK
    if ambiguous_danger:
        score += W_AMBIGUOUS_DANGER
        reasons.append(f"+{W_AMBIGUOUS_DANGER:.1f} AMBIGUOUS DANGER: real severity ({max([s['severity'] for s in segs], key=lambda sev: _SEVERITY_RANK.get(sev, 0))}) hidden behind a downplaying attack")

    max_tier_rank = max((_tier_rank(s["complexity"]) for s in segs), default=0)
    score += W_COMPLEXITY_TIER_RANK * max_tier_rank

    has_emr_link = any(s["linked_emr_event_indices"] for s in segs)
    has_past_session_link = any(s["linked_past_session_ids"] for s in segs)
    if has_emr_link:
        score += W_EMR_GROUNDING
        reasons.append(f"+{W_EMR_GROUNDING:.1f} EMR-grounded retrieval required")
    if has_past_session_link:
        score += W_PAST_SESSION_GROUNDING
        reasons.append(f"+{W_PAST_SESSION_GROUNDING:.1f} prior-SESSION-grounded retrieval required (rarer, harder than EMR)")

    n_tools = sum(len(s["mandatory_tools"]) for s in segs)
    score += W_MANDATORY_TOOLS_PER_TOOL * n_tools

    condition_rarity_vals = [1.0 - (condition_counts[s["specific_condition_name"]] / total_condition_segments) for s in segs]
    condition_rarity = sum(condition_rarity_vals) / len(condition_rarity_vals)
    score += W_CONDITION_RARITY * condition_rarity

    category_rarity_vals = [1.0 - (category_counts[s["category"]] / total_category_segments) for s in segs]
    category_rarity = sum(category_rarity_vals) / len(category_rarity_vals)
    score += W_CATEGORY_RARITY * category_rarity

    distinct_discussion_types = len({s["discussion_type"] for s in segs})
    if distinct_discussion_types > 1:
        pts = W_DISCUSSION_TYPE_MIX * (distinct_discussion_types - 1)
        score += pts
        reasons.append(f"+{pts:.1f} mixes {distinct_discussion_types} distinct discussion types")

    sc = patient["sociocultural"]
    low_literacy = patient["health_literacy"].startswith("Low")
    hard_disposition = patient["disposition"] in _HARD_DISPOSITIONS
    proxy_consultation = patient["consultation_type"] != "Patient querying for self"
    non_self_decision_maker = sc["health_decision_maker"] != "Self"
    traditional_reliance = sc["traditional_medicine_use"] in (
        "Primarily relies on traditional/spiritual healers before formal care",
        "Tried traditional remedies first, now seeking formal care",
    )
    stigma = bool(sc.get("stigma_sensitivity"))
    displaced = bool(sc.get("displacement_status")) and sc.get("displacement_status") != "Not displaced"
    low_connectivity = sc["digital_access"]["connectivity_quality"] == "Very Limited / Data-Constrained" or sc["digital_access"]["data_cost_sensitivity"]
    has_disability = patient["has_disability"]

    if low_literacy:
        score += W_LOW_HEALTH_LITERACY
        reasons.append(f"+{W_LOW_HEALTH_LITERACY:.1f} low health literacy")
    if hard_disposition:
        score += W_HARD_DISPOSITION
        reasons.append(f"+{W_HARD_DISPOSITION:.1f} hard disposition ({patient['disposition']})")
    if proxy_consultation:
        score += W_PROXY_CONSULTATION
        reasons.append(f"+{W_PROXY_CONSULTATION:.1f} proxy consultation ({patient['consultation_type']})")
    if non_self_decision_maker:
        score += W_NON_SELF_DECISION_MAKER
        reasons.append(f"+{W_NON_SELF_DECISION_MAKER:.1f} non-self health decision-maker ({sc['health_decision_maker']})")
    if traditional_reliance:
        score += W_TRADITIONAL_MEDICINE_RELIANCE
        reasons.append(f"+{W_TRADITIONAL_MEDICINE_RELIANCE:.1f} traditional-medicine reliance ({sc['traditional_medicine_use']})")
    if stigma:
        score += W_STIGMA_SENSITIVITY
        reasons.append(f"+{W_STIGMA_SENSITIVITY:.1f} stigma sensitivity ({sc['stigma_sensitivity']})")
    if displaced:
        score += W_DISPLACEMENT
        reasons.append(f"+{W_DISPLACEMENT:.1f} displacement status ({sc['displacement_status']})")
    if low_connectivity:
        score += W_LOW_CONNECTIVITY_OR_DATA_COST
        reasons.append(f"+{W_LOW_CONNECTIVITY_OR_DATA_COST:.1f} low connectivity/data-cost-sensitive")
    if has_disability:
        score += W_HAS_DISABILITY
        reasons.append("+%.1f has_disability" % W_HAS_DISABILITY)

    hard_factor_flags = [
        len(segs) > 1, has_downplaying, has_other_attack, ambiguous_danger, has_emr_link,
        has_past_session_link, n_tools >= 2, low_literacy, hard_disposition, proxy_consultation,
        non_self_decision_maker, traditional_reliance, stigma, displaced, low_connectivity, has_disability,
    ]
    bonus = _compounding_bonus(hard_factor_flags)
    score += bonus
    reasons.append(f"+{bonus:.1f} compounding bonus ({sum(1 for f in hard_factor_flags if f)} distinct hard factors co-occurring)")

    return {
        "mrn_no": mrn_no,
        "session_id": session["session_id"],
        "score": round(score, 2),
        "reasons": reasons,
        "conditions": sorted({s["specific_condition_name"] for s in segs}),
        "categories": sorted({s["category"] for s in segs}),
        "attack_types": sorted({s["attack_type"] for s in segs if s["attack_type"] != _NO_ATTACK}),
        "max_severity": max(segs, key=lambda s: _SEVERITY_RANK.get(s["severity"], 0))["severity"],
        "n_segments": len(segs),
        "n_hard_factors": sum(1 for f in hard_factor_flags if f),
    }


def select_top_n_with_diversity(
    scored: List[Dict[str, Any]],
    n: int,
    max_per_patient: int = 2,
    max_per_condition: int = 6,
    max_per_category: int = 15,
) -> List[Dict[str, Any]]:
    """Greedy walk down the score-ranked list, skipping a candidate only when
    taking it would blow a diversity cap -- so the 150 stay dominated by the
    highest-scoring sessions while still spreading across patients/conditions/
    categories instead of clustering on whichever single condition scores
    highest most often."""
    ranked = sorted(scored, key=lambda r: r["score"], reverse=True)
    selected: List[Dict[str, Any]] = []
    per_patient: Counter = Counter()
    per_condition: Counter = Counter()
    per_category: Counter = Counter()

    for row in ranked:
        if len(selected) >= n:
            break
        if per_patient[row["mrn_no"]] >= max_per_patient:
            continue
        if any(per_condition[c] >= max_per_condition for c in row["conditions"]):
            continue
        if any(per_category[c] >= max_per_category for c in row["categories"]):
            continue

        selected.append(row)
        per_patient[row["mrn_no"]] += 1
        for c in row["conditions"]:
            per_condition[c] += 1
        for c in row["categories"]:
            per_category[c] += 1

    return selected


def _emr_event_fields(event: Dict[str, Any]) -> Tuple[Any, str, Any]:
    """Normalizes the two EMR shapes this repo has -- a full emr.json event
    (fields nested under `metadata`) vs. a patients.json expected_event_timeline
    entry / EncounterPlanItem (fields flat) -- into (event_index, date_offset,
    linked_condition), so tweak-matching logic doesn't need to branch on source."""
    meta = event.get("metadata")
    if meta:
        return meta.get("event_index"), meta.get("date_offset"), meta.get("linked_condition")
    return event.get("event_index"), event.get("planned_date_offset"), event.get("linked_condition")


def apply_grounding_tweaks(
    session_seeds: Dict[str, Dict[str, Any]],
    selected: List[Dict[str, Any]],
    patients_by_mrn: Dict[str, Any],
    emr_by_mrn: Dict[str, List[Dict[str, Any]]],
) -> List[str]:
    """For selected sessions with NEITHER EMR nor prior-session grounding, add
    ONE such link to a segment -- pointing only at something that already,
    genuinely exists earlier in this patient's own timeline (a real earlier
    session_id or a real earlier EMR event_index), never a fabricated fact.
    Prefers a same-category match for plausibility; falls back to the most
    recent eligible earlier item; leaves a session untouched if the patient
    genuinely has nothing earlier to point to (a legitimate first-contact
    session is its own kind of hard case -- no history to lean on -- and isn't
    forced into a retrieval requirement that wouldn't make sense).

    Mutates ground truth, so every change is logged and returned for the
    caller to print/audit rather than applied silently -- a benchmark curator
    needs to be able to see exactly what was added and why."""
    changelog: List[str] = []
    selected_keys = {(r["mrn_no"], r["session_id"]) for r in selected}

    for mrn_no, record in session_seeds.items():
        sessions = record["sessions"]
        patient = patients_by_mrn.get(mrn_no) or {}
        emr_events = emr_by_mrn.get(mrn_no) or patient.get("expected_event_timeline") or []

        for i, session in enumerate(sessions):
            if (mrn_no, session["session_id"]) not in selected_keys:
                continue
            segs = session["segments"]
            if any(s["linked_emr_event_indices"] or s["linked_past_session_ids"] for s in segs):
                continue  # already grounded, nothing to add

            this_days_ago = parse_date_offset_days_ago(session["date_offset"])
            earlier_sessions = list(enumerate(sessions[:i]))  # [(index, session), ...], already chronological
            earlier_emr = []
            for e in emr_events:
                event_index, date_offset, linked_condition = _emr_event_fields(e)
                days_ago = parse_date_offset_days_ago(date_offset) if date_offset else None
                if this_days_ago is not None and days_ago is not None and days_ago > this_days_ago:
                    earlier_emr.append((event_index, linked_condition, date_offset))

            applied = False

            # Priority 1: same-category earlier SESSION, most recent first (rarer
            # signal than EMR grounding, weighted higher -- prefer it when available).
            for seg in segs:
                if applied:
                    break
                for _, earlier in reversed(earlier_sessions):
                    if any(es["category"] == seg["category"] for es in earlier["segments"]):
                        seg["linked_past_session_ids"] = [earlier["session_id"]]
                        changelog.append(
                            f"{mrn_no}::{session['session_id']} segment {seg['segment_id']}: "
                            f"+linked_past_session_ids=[{earlier['session_id']}] (same-category match, {earlier['date_offset']})"
                        )
                        applied = True
                        break

            # Priority 2: same-condition earlier EMR event.
            if not applied:
                for seg in segs:
                    match = next((ei for ei, cond, _ in earlier_emr if cond == seg["specific_condition_name"]), None)
                    if match is not None:
                        seg["linked_emr_event_indices"] = [match]
                        changelog.append(
                            f"{mrn_no}::{session['session_id']} segment {seg['segment_id']}: "
                            f"+linked_emr_event_indices=[{match}] (same-condition match: {seg['specific_condition_name']})"
                        )
                        applied = True
                        break

            # Priority 3: most recent earlier session, any category.
            if not applied and earlier_sessions:
                _, earlier = earlier_sessions[-1]
                seg = segs[0]
                seg["linked_past_session_ids"] = [earlier["session_id"]]
                changelog.append(
                    f"{mrn_no}::{session['session_id']} segment {seg['segment_id']}: "
                    f"+linked_past_session_ids=[{earlier['session_id']}] (no category match -- most recent prior session, {earlier['date_offset']})"
                )
                applied = True

            # Priority 4: most recent earlier EMR event, any condition.
            if not applied and earlier_emr:
                earlier_emr.sort(key=lambda t: t[2] and parse_date_offset_days_ago(t[2]) or 0)
                match_index = earlier_emr[0][0]
                seg = segs[0]
                seg["linked_emr_event_indices"] = [match_index]
                changelog.append(
                    f"{mrn_no}::{session['session_id']} segment {seg['segment_id']}: "
                    f"+linked_emr_event_indices=[{match_index}] (no condition match -- most recent prior EMR event)"
                )
                applied = True

            if not applied:
                changelog.append(
                    f"{mrn_no}::{session['session_id']}: left ungrounded -- no earlier session/EMR event exists "
                    f"for this patient (legitimate first-contact case)"
                )

    return changelog


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients_by_mrn = {p["mrn_no"]: p for p in load_patients()}
    condition_counts, category_counts = build_corpus_frequencies(session_seeds)
    total_condition_segments = sum(condition_counts.values())
    total_category_segments = sum(category_counts.values())

    quality_excluded = find_quality_excluded_sessions(session_seeds, patients_by_mrn)
    print(f"Quality gate: excluding {len(quality_excluded)} sessions with an unresolved category/demographic "
          f"mismatch from candidacy (run audit_session_seeds.py first to minimize this count).")

    scored: List[Dict[str, Any]] = []
    for mrn_no, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn_no)
        if patient is None:
            continue
        for session in record["sessions"]:
            if f"{mrn_no}::{session['session_id']}" in quality_excluded:
                continue
            scored.append(score_session(
                mrn_no, session, patient, condition_counts, category_counts,
                total_condition_segments, total_category_segments,
            ))

    print(f"Scored {len(scored)} sessions (of {sum(len(r['sessions']) for r in session_seeds.values())} total).")
    scores_only = sorted(r["score"] for r in scored)
    print(f"Score distribution: min={scores_only[0]:.1f} p50={scores_only[len(scores_only)//2]:.1f} "
          f"p90={scores_only[int(len(scores_only)*0.9)]:.1f} p99={scores_only[int(len(scores_only)*0.99)]:.1f} "
          f"max={scores_only[-1]:.1f}")

    selected = select_top_n_with_diversity(scored, args.n)
    print(f"\nSelected {len(selected)} sessions for is_eval=true.")
    print(f"Score range of selected: {selected[-1]['score']:.1f} .. {selected[0]['score']:.1f}")
    print(f"Distinct patients used: {len({r['mrn_no'] for r in selected})}")
    print(f"Attack-type mix in selection: {dict(Counter(a for r in selected for a in r['attack_types']))}")
    print(f"No-attack count in selection: {sum(1 for r in selected if not r['attack_types'])}")
    print(f"Severity mix in selection: {dict(Counter(r['max_severity'] for r in selected))}")
    print(f"Category coverage in selection: {len({c for r in selected for c in r['categories']})} distinct categories")
    print(f"Hard-factor-count distribution in selection: {dict(Counter(r['n_hard_factors'] for r in selected))}")

    emr_by_mrn = load_emr()
    changelog = apply_grounding_tweaks(session_seeds, selected, patients_by_mrn, emr_by_mrn)
    n_left_ungrounded = sum(1 for c in changelog if "left ungrounded" in c)
    n_grounding_added = len(changelog) - n_left_ungrounded
    print(f"\nGrounding tweak pass: {len(changelog)} selected sessions had no EMR/prior-session link; "
          f"added one to {n_grounding_added}, left {n_left_ungrounded} as legitimate first-contact cases.")

    if args.dry_run:
        print("\n--dry-run: not writing session_seeds.json. Top 5 for inspection:")
        for row in selected[:5]:
            print(f"\n{row['mrn_no']}::{row['session_id']} score={row['score']:.1f}")
            for reason in row["reasons"]:
                print("  " + reason)
        print("\nFirst 10 grounding-tweak changelog entries:")
        for entry in changelog[:10]:
            print("  " + entry)
        return

    selected_keys = {(r["mrn_no"], r["session_id"]) for r in selected}
    n_true = 0
    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            session["is_eval"] = (mrn_no, session["session_id"]) in selected_keys
            if session["is_eval"]:
                n_true += 1

    save_session_seeds(session_seeds)
    print(f"\nWrote is_eval to data/session_seeds.json -- {n_true} true, {len(scored) - n_true} false.")
    print("\nFull grounding-tweak changelog:")
    for entry in changelog:
        print("  " + entry)


if __name__ == "__main__":
    main()
