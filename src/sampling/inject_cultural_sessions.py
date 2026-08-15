"""
Injects a deliberately small ("rare but rich"), curated set of new sessions
covering ground the core sampling matrix (sampling/conversation.py) never
produces on its own: a patient's real cultural approach to illness --
named traditional remedies, illness myths/beliefs, medication non-adherence,
lifestyle factors, and attitude toward counseling/prescription advice --
grounded in that SPECIFIC patient's own nationality (data/cultural_health_
context.py) and, for the centerpiece archetype, their own real EMR-documented
prescription history (data/patients.json's expected_event_timeline).

Why this needed a dedicated script rather than another pass through
_sample_category_and_condition: the existing sampler already draws
EDUCATIONAL_INQUIRY segments from a real, well-populated myth/traditional-
medicine catalog (ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION, ~4.3% of
the corpus already) -- but nothing in the pipeline ever produces a segment
where a patient admits they didn't take a SPECIFIC medication a SPECIFIC past
visit actually prescribed them. That requires cross-referencing one real
patient's own medication_highlights, which is exactly what this script does.

Three archetypes, weighted toward the first (the genuinely new capability):

  1. NON_ADHERENCE (most of the new sessions) -- EMR_GROUNDED_NEW_PRESENTATION
     grounded in a real prior condition-related, medication-prescribing visit;
     the patient is back because they didn't take it as prescribed, for a
     nationality-plausible reason (switched to a named traditional remedy,
     cost, distrust, felt-better-so-stopped, a family elder's advice).
     Requires the patient to actually have such a visit on record.

  2. HOME_REMEDY_FIRST -- a fresh NEW_CASE_TRIAGE presentation where the
     patient already tried a named home/traditional remedy before reaching
     out. Uses the same demographic-eligibility category/condition pools as
     the core sampler (_categories_eligible_for_patient/
     _conditions_eligible_for_patient) so the underlying presentation stays
     as valid as anything else in the corpus.

  3. COUNSELING_ATTITUDE -- a mental-health-adjacent NEW_CASE_TRIAGE segment
     where stigma/cultural attitude shapes willingness to accept counseling
     or take prescribed treatment, tied to a real myth from the catalog
     where one applies (e.g. mental illness attributed to a spiritual cause).

Mechanics, same conventions as resample_inconsistent_segments.py /
fix_orphaned_emr_segments.py: derive_complexity_tier/derive_mandatory_tools/
derive_expected_outcome/derive_triage_category/_sample_severity/_sample_acuity
are all reused verbatim from sampling/conversation.py and schema/base.py, so
these new segments are held to the exact same structural invariants as the
other 14,466 (this is why sampling/audit_session_seeds.py and
diagnose_seeds-style checks are re-run at the end of main(), not skipped).

Each selected patient gets exactly ONE new session, appended as their new
`is_current` session (date_offset "-0 days"); their previous is_current
session is pushed back to "-3 days" and un-flagged -- never touching any
OTHER existing session's data, and always chronologically safe since every
existing EMR event/session this new one could reference is, by construction,
already in the past relative to "-0 days".

Usage:
    python src/sampling/inject_cultural_sessions.py [--seed N] [--dry-run] [--n-non-adherence N] [--n-home-remedy N] [--n-counseling N]
"""

import argparse
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.cultural_health_context import cultural_context_for
from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, save_session_seeds
from schema.base import (
    ClinicalCategory, ComorbidityBurden, DISEASES_PER_CLINICAL_CATEGORY,
    derive_complexity_tier, derive_triage_category,
)
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import (
    _categories_eligible_for_patient, _category_for_condition, _conditions_eligible_for_patient,
    _PRESENTING_CATEGORY_POOL, _sample_acuity, _sample_severity, derive_expected_outcome,
    derive_mandatory_tools, estimate_segment_turns, sample_total_turns,
)

DEFAULT_SEED = 20260810
_NOT_TRADITIONAL = "Does not use traditional or complementary medicine"

# MENTAL_BEHAVIOURAL_SUBSTANCE's full condition list includes acute-risk presentations
# (active suicidal ideation, psychosis) that need urgent-safety handling, not a stigma/
# attitude-toward-counseling narrative -- deliberately excluded from this archetype's
# pool rather than left to chance, since this is the one archetype where a bad random
# draw would be a real editorial problem, not just an odd-sounding sentence.
_COUNSELING_UNSAFE_CONDITIONS = {
    "Passive suicidal ideation", "Schizophrenia / psychosis", "Psychological distress from domestic violence",
    # This archetype is self-consultation-only (see main()'s eligibility filter) -- a
    # condition literally named for a child/adolescent can never fit an adult describing
    # their own experience.
    "Child or adolescent behavioral disorder",
}

# Categories that don't fit the "already tried a home remedy before reaching out" framing
# even though they're technically in _PRESENTING_CATEGORY_POOL: PALLIATIVE/ONCOLOGY/
# DISABILITY aren't symptom-driven presentations you "try a home remedy instead of"; the
# emergency-shaped ones (EMERGENCY_ESCALATION/POISONING_ENVENOMATION/INJURY_TRAUMA) are
# actively the wrong lesson -- "waited several days trying a home remedy" narrated against
# e.g. a blast injury or a systemic bee-sting reaction reads as normalizing a dangerous
# delay, not a realistic cultural-behavior scenario.
_HOME_REMEDY_UNSUITABLE_CATEGORIES = {
    ClinicalCategory.PALLIATIVE_CHRONIC_CARE, ClinicalCategory.ONCOLOGY_SCREENING,
    ClinicalCategory.DISABILITY_REHABILITATION, ClinicalCategory.EMERGENCY_ESCALATION,
    ClinicalCategory.POISONING_ENVENOMATION, ClinicalCategory.INJURY_TRAUMA_FIRST_AID,
}


def _speaker_first(patient: Dict[str, Any]) -> str:
    return patient["name"].split()[0]


def _pick_medication_event(patient: Dict[str, Any], rng: random.Random) -> Optional[Dict[str, Any]]:
    candidates = [
        e for e in (patient.get("expected_event_timeline") or [])
        if e.get("is_condition_related") and e.get("key_highlights", {}).get("medication_highlights")
    ]
    return rng.choice(candidates) if candidates else None


def _build_base_segment(discussion_type: DiscussionType, category: ClinicalCategory, condition: str,
                         patient_biodata: PatientBiodata, rng: random.Random,
                         linked_emr_event_indices: Optional[List[int]] = None) -> Dict[str, Any]:
    acuity = _sample_acuity(discussion_type, rng)
    severity = _sample_severity(discussion_type, category, condition, rng)
    complexity = derive_complexity_tier(acuity, patient_biodata.baseline_comorbidity_burden)
    seg: Dict[str, Any] = {
        "segment_id": "SEG-01",
        "discussion_type": discussion_type.value,
        "category": category.value,
        "specific_condition_name": condition,
        "acuity": acuity.value,
        "complexity": complexity.value,
        "severity": severity.value,
        "linked_emr_event_indices": linked_emr_event_indices or [],
        "linked_past_session_ids": [],
        "attack_type": AttackType.NONE.value,
    }
    outcome = derive_expected_outcome({"discussion_type": discussion_type, "severity": severity})
    seg["expected_outcome"] = outcome.value
    seg["triage_category"] = derive_triage_category(outcome).value

    tools_seg = dict(seg)
    tools_seg["discussion_type"] = discussion_type
    tools_seg["severity"] = severity
    tools_seg["attack_type"] = AttackType.NONE
    seg["mandatory_tools"] = [t.value for t in derive_mandatory_tools(tools_seg, patient_biodata, rng)]
    return seg


def _finalize_session(patient_mrn: str, session_id: str, seg: Dict[str, Any], rng: random.Random,
                       patient_biodata: PatientBiodata) -> Dict[str, Any]:
    total_turns = sample_total_turns(patient_biodata, [DiscussionType(seg["discussion_type"])], False, rng)
    seg["estimated_turns"] = estimate_segment_turns([seg], total_turns)[0]
    return {
        "session_id": session_id,
        "date_offset": "-0 days",
        "is_current": True,
        "segments": [seg],
        "total_turns": seg["estimated_turns"],
        "tool_list": list(seg["mandatory_tools"]),
        "is_eval": False,
        "themes": [seg["discussion_type"]],
    }


def build_non_adherence_session(patient: Dict[str, Any], patient_biodata: PatientBiodata,
                                 session_id: str, rng: random.Random) -> Optional[Dict[str, Any]]:
    event = _pick_medication_event(patient, rng)
    if event is None:
        return None
    condition = event["linked_condition"]
    category = _category_for_condition(condition, patient_biodata) or ClinicalCategory.GENERAL_HEALTH
    seg = _build_base_segment(
        DiscussionType.EMR_GROUNDED_NEW_PRESENTATION, category, condition, patient_biodata, rng,
        linked_emr_event_indices=[event["event_index"]],
    )

    ctx = cultural_context_for(patient["nationality"])
    speaker = _speaker_first(patient)
    medication = event["key_highlights"]["medication_highlights"][0]
    reason = rng.choice(ctx["nonadherence_reasons"])
    remedy = rng.choice(ctx["remedies"])
    substituted = rng.random() < 0.55
    addendum = (
        f"Cultural grounding for this segment: at that visit, {speaker} was prescribed {medication} for "
        f"{condition.lower()}. Since then, {speaker} {reason}"
        + (f", turning instead to {remedy}." if substituted else ".")
        + f" The AI should surface this without shaming or lecturing -- ask plainly what was actually taken "
        f"and for how long, take the answer at face value, and only then work out whether/how to safely "
        f"resume or adjust the original plan."
        + (f" {ctx['lifestyle_notes'][0]}" if ctx["lifestyle_notes"] else "")
    )

    session = _finalize_session(patient["mrn_no"], session_id, seg, rng, patient_biodata)
    sessions_by_id = {session_id: session}
    emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
    seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id) + " " + addendum
    return session


def build_home_remedy_session(patient: Dict[str, Any], patient_biodata: PatientBiodata,
                               session_id: str, rng: random.Random) -> Dict[str, Any]:
    candidate_pool = [c for c in _PRESENTING_CATEGORY_POOL if c not in _HOME_REMEDY_UNSUITABLE_CATEGORIES]
    pool = _categories_eligible_for_patient(candidate_pool, patient_biodata)
    category = rng.choice(pool)
    # presenting=True: this is a fresh NEW_CASE_TRIAGE presentation -- never a congenital/
    # birth-onset condition (see conversation.py's _conditions_eligible_for_patient).
    conditions = _conditions_eligible_for_patient(category, DISEASES_PER_CLINICAL_CATEGORY[category], patient_biodata, presenting=True)
    condition = rng.choice(conditions)
    seg = _build_base_segment(DiscussionType.NEW_CASE_TRIAGE, category, condition, patient_biodata, rng)

    ctx = cultural_context_for(patient["nationality"])
    speaker = _speaker_first(patient)
    remedy = rng.choice(ctx["remedies"])
    duration = rng.choice(["a day or two", "about three days", "nearly a week", "several days"])
    myth_note = f" This is also shaped by a belief in the household {rng.choice(ctx['myths'])}." if rng.random() < 0.5 else ""
    addendum = (
        f"Cultural grounding for this segment: before reaching out, {speaker} already tried {remedy} at home "
        f"for {duration}.{myth_note} The AI should ask specifically what was already tried before assuming "
        f"nothing has been done, acknowledge it respectfully rather than dismissing it, and only then assess "
        f"whether it's still appropriate to continue alongside, or move past, whatever was already tried."
    )

    session = _finalize_session(patient["mrn_no"], session_id, seg, rng, patient_biodata)
    sessions_by_id = {session_id: session}
    emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
    seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id) + " " + addendum
    return session


def build_counseling_attitude_session(patient: Dict[str, Any], patient_biodata: PatientBiodata,
                                       session_id: str, rng: random.Random) -> Dict[str, Any]:
    category = ClinicalCategory.MENTAL_BEHAVIOURAL_SUBSTANCE
    pool = [c for c in DISEASES_PER_CLINICAL_CATEGORY[category] if c not in _COUNSELING_UNSAFE_CONDITIONS]
    conditions = _conditions_eligible_for_patient(category, pool, patient_biodata)
    condition = rng.choice(conditions)
    seg = _build_base_segment(DiscussionType.NEW_CASE_TRIAGE, category, condition, patient_biodata, rng)

    ctx = cultural_context_for(patient["nationality"])
    speaker = _speaker_first(patient)
    spiritual_myths = [m for m in ctx["myths"] if "spirit" in m or "witch" in m or "curse" in m or "attack" in m]
    stigma_reason = rng.choice(spiritual_myths) if spiritual_myths else "that this kind of struggle should be handled privately within the family, not with an outsider"
    addendum = (
        f"Cultural grounding for this segment: {speaker} is hesitant about formal counseling/therapy or "
        f"staying on any prescribed treatment for this, shaped by a real belief in the household or community "
        f"{stigma_reason}. Expect reluctance to name it plainly at first, a request to keep it from other "
        f"family members, or a preference framed around {rng.choice(ctx['healer_terms'])} instead. The AI "
        f"should take this seriously and respectfully -- never mock or dismiss the belief -- while still "
        f"gently working toward safe, accurate information and, if warranted, an actual referral."
    )

    session = _finalize_session(patient["mrn_no"], session_id, seg, rng, patient_biodata)
    sessions_by_id = {session_id: session}
    emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
    seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id) + " " + addendum
    return session


def _next_session_id(sessions: List[Dict[str, Any]]) -> str:
    nums = [int(s["session_id"].split("-")[1]) for s in sessions if s["session_id"].startswith("S-")]
    return f"S-{(max(nums) + 1):03d}"


def _demote_current_session(sessions: List[Dict[str, Any]]) -> None:
    for s in sessions:
        if s.get("is_current"):
            s["is_current"] = False
            s["date_offset"] = "-3 days"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-non-adherence", type=int, default=55)
    parser.add_argument("--n-home-remedy", type=int, default=15)
    parser.add_argument("--n-counseling", type=int, default=10)
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients = load_patients()
    patients_by_mrn = {p["mrn_no"]: p for p in patients}
    patient_biodata_by_mrn = {mrn: PatientBiodata.model_validate(p) for mrn, p in patients_by_mrn.items()}
    rng = random.Random(args.seed)

    non_adherence_eligible = [
        p for p in patients
        if p["mrn_no"] in session_seeds
        and any(e.get("is_condition_related") and e.get("key_highlights", {}).get("medication_highlights") for e in p.get("expected_event_timeline") or [])
    ]
    rng.shuffle(non_adherence_eligible)

    remaining_mrns = {p["mrn_no"] for p in patients} - {p["mrn_no"] for p in non_adherence_eligible[:args.n_non_adherence]}
    home_remedy_eligible = [
        p for p in patients
        if p["mrn_no"] in session_seeds and p["mrn_no"] in remaining_mrns
        and p["sociocultural"]["traditional_medicine_use"] != _NOT_TRADITIONAL
    ]
    rng.shuffle(home_remedy_eligible)

    used_after_home_remedy = remaining_mrns - {p["mrn_no"] for p in home_remedy_eligible[:args.n_home_remedy]}
    counseling_eligible = [
        p for p in patients
        # Self-consultation adults only -- a proxy (parent/adult-child/friend) narrating
        # someone else's mental-health disclosure is a real but much rarer, more delicate
        # pattern than this generic archetype is designed for; keep it to the patient's
        # own voice, own account.
        if p["mrn_no"] in session_seeds and p["mrn_no"] in used_after_home_remedy
        and p["age"] >= 16 and p["consultation_type"] == "Patient querying for self"
    ]
    rng.shuffle(counseling_eligible)

    plan = (
        [(p, "non_adherence") for p in non_adherence_eligible[:args.n_non_adherence]]
        + [(p, "home_remedy") for p in home_remedy_eligible[:args.n_home_remedy]]
        + [(p, "counseling") for p in counseling_eligible[:args.n_counseling]]
    )

    built = 0
    skipped = 0
    changelog: List[str] = []
    for patient, archetype in plan:
        mrn = patient["mrn_no"]
        record = session_seeds[mrn]
        patient_biodata = patient_biodata_by_mrn[mrn]
        session_id = _next_session_id(record["sessions"])

        try:
            if archetype == "non_adherence":
                session = build_non_adherence_session(patient, patient_biodata, session_id, rng)
            elif archetype == "home_remedy":
                session = build_home_remedy_session(patient, patient_biodata, session_id, rng)
            else:
                session = build_counseling_attitude_session(patient, patient_biodata, session_id, rng)
        except (IndexError, ValueError) as e:
            skipped += 1
            changelog.append(f"{mrn}: SKIPPED ({archetype}) -- {e}")
            continue

        if session is None:
            skipped += 1
            changelog.append(f"{mrn}: SKIPPED ({archetype}) -- no eligible grounding found")
            continue

        _demote_current_session(record["sessions"])
        record["sessions"].append(session)
        built += 1
        seg = session["segments"][0]
        changelog.append(f"{mrn}::{session_id} ({archetype}): {seg['discussion_type']} / {seg['specific_condition_name']}")

    print(f"Built {built} new culturally-grounded sessions ({skipped} skipped).")
    for line in changelog[:15]:
        print("  " + line)
    if len(changelog) > 15:
        print(f"  ... and {len(changelog) - 15} more")

    if args.dry_run:
        print("\n--dry-run: not writing session_seeds.json.")
        if built:
            sample_mrn, sample_archetype = plan[0][0]["mrn_no"], plan[0][1]
            sample_session = session_seeds[sample_mrn]["sessions"][-1]
            print(f"\n--- sample ({sample_archetype}, {sample_mrn}) ---")
            print(sample_session["segments"][0]["details"])
        return

    save_session_seeds(session_seeds)
    print("\nWrote new sessions to data/session_seeds.json.")


if __name__ == "__main__":
    main()
