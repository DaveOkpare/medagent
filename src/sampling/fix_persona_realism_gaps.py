"""
Corpus-wide persona-consistency sweep, generalizing five user-found examples
(a 12-year-old given syphilis/CKD/nicotine-dependence/Type-2-diabetes segments
and an ART educational inquiry with no HIV on file; a 28-year-old woman with
zero EMR encounters given pleural effusion and postpartum hemorrhage
presentations; a 43-year-old woman given a pediatric overdose, a congenital
limb deformity as a brand-new presentation, an epilepsy care plan with no
epilepsy on file, and a growth-monitoring educational topic; a man given a
breast self-examination segment) into reusable, corpus-wide checks rather
than one-off patches for the specific patients found. The five originals
were already resolved by rebalance_train_corpus_v2.py's statistical
rebalancing (an incidental side effect of real, demographically-gated
resampling touching thousands of segments) or no longer exist (the eval
cohort was regenerated since); this script exists to catch the same CLASSES
of problem anywhere else they still occur, not just at those five patients.

Checks (each converts the flagged segment's category/condition via the real
sampler, then re-derives severity/outcome/triage_category/tools -- a genuine
resample, never a bare label edit):

1. adult_onset_disease_on_minor -- specific_condition_name matches a curated
   adult-onset-disease keyword (not on the existing category-level age gate,
   which only blocks CHRONIC_NCD_MANAGEMENT wholesale for <16) for a patient
   under 18, when that condition isn't in the patient's own medical_conditions.
2. pediatric_labeled_condition_on_adult -- a condition name explicitly
   naming pediatric/neonatal/infant scope, assigned to a patient 13+.
3. child_development_topic_on_adult_self -- growth-monitoring/developmental-
   milestone content for an adult patient speaking for themselves (not a
   parent/proxy).
4. zero_emr_serial_hospitalization -- a patient with expected_num_encounters
   == 0 (a persona deliberately modeled as never having used formal care)
   racking up more than one EMERGENCY_DISPATCH-outcome presenting segment --
   caps to one, downgrading the rest.
5. pregnancy_presupposing_condition_serial_cap -- more than one condition
   that presupposes an active/recent pregnancy (postpartum hemorrhage,
   antepartum hemorrhage, eclampsia, gestational diabetes, puerperal sepsis,
   obstetric fistula) for a patient with no antenatal-care/delivery event
   anywhere in their own EMR timeline -- caps to one.
6. culturally_atypical_sex_topic -- breast self-examination / mammography
   screening assigned to a male patient (biologically possible, but not the
   realistic default for the population being simulated here).

Usage:
    python src/sampling/fix_persona_realism_gaps.py --cohort train [--dry-run]
    python src/sampling/fix_persona_realism_gaps.py --cohort eval [--dry-run]
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import ClinicalCategory, SeverityLevel, derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, DiscussionType, ConsultationType
from schema.patients import PatientBiodata
from sampling.conversation import (
    _categories_eligible_for_patient,
    _sample_acuity,
    category_condition_demographic_issue,
    derive_expected_outcome,
    derive_mandatory_tools,
    estimate_segment_turns,
)
from sampling.rebalance_train_corpus_v2 import _sample_condition_in_category

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

ADULT_ONSET_KEYWORDS = (
    "chronic kidney disease", "nicotine dependence", "type 2 diabetes",
    "hypertension", "dyslipidemia", "coronary artery disease", "ischemic heart disease",
    "atrial fibrillation", "chronic obstructive pulmonary", "osteoarthritis",
    "benign prostatic", "erectile dysfunction", "menopause", "dementia",
    "parkinson", "gout", "cirrhosis",
    "antiretroviral therapy", "art adherence",
    "insulin administration", "oral hypoglycemic", "warfarin", "anticoagulant",
    "steroid use and tapering", "prostate cancer", "andropause", "hormone replacement",
)
# STI presentations have a real adolescent-health angle (per real sexual-health
# curricula -- consistent with this corpus's own ADOLESCENT_HEALTH pool including
# "Sexual health education and consent") -- only implausible for a pre-adolescent
# with no abuse-context grounding, so these get the stricter age-13 cutoff below
# rather than ADULT_ONSET_KEYWORDS' age-18 one.
PRE_ADOLESCENT_ONLY_KEYWORDS = ("syphilis", "gonorrhea", "chlamydia", "trichomoniasis")
PEDIATRIC_LABELED_KEYWORDS = (
    "pediatric", "paediatric", "neonatal", "infant", "newborn", "diaper", "toddler",
)
CHILD_DEVELOPMENT_KEYWORDS = (
    "growth monitoring", "developmental milestone", "well-child", "well child",
)
PREGNANCY_PRESUPPOSING_KEYWORDS = (
    "postpartum hemorrhage", "antepartum hemorrhage", "eclampsia", "gestational diabetes",
    "puerperal sepsis", "obstetric fistula", "placenta previa", "placental abruption",
)
PREGNANCY_GROUNDING_KEYWORDS = (
    "antenatal", "pregnan", "postpartum", "labour", "labor", "delivery", "obstetric",
)
CULTURALLY_ATYPICAL_MALE_KEYWORDS = ("breast self-exam", "breast self exam", "mammograph")

_MODERATE_POOL = [ClinicalCategory.COMMUNICABLE_INFECTIOUS, ClinicalCategory.GENERAL_HEALTH,
                  ClinicalCategory.RESPIRATORY_HEALTH, ClinicalCategory.GASTROINTESTINAL_HEALTH]


def _flatten_segments(session_seeds: Dict[str, Any]):
    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            for seg in session["segments"]:
                yield mrn_no, session, seg


def _typed(seg):
    t = dict(seg)
    t["discussion_type"] = DiscussionType(seg["discussion_type"])
    t["attack_type"] = AttackType(seg["attack_type"])
    return t


def _rederive(seg, patient, rng) -> None:
    typed = _typed(seg)
    outcome = derive_expected_outcome(typed)
    seg["expected_outcome"] = outcome.value
    seg["triage_category"] = derive_triage_category(outcome).value
    tools = derive_mandatory_tools(typed, patient, rng)
    seg["mandatory_tools"] = [t.value for t in tools]


def _downgrade_to_moderate(seg, patient, rng) -> None:
    category = rng.choice(_categories_eligible_for_patient(_MODERATE_POOL, patient))
    seg["category"] = category.value
    seg["specific_condition_name"] = _sample_condition_in_category(category, patient, rng)
    seg["severity"] = SeverityLevel.MODERATE.value
    acuity = _sample_acuity(DiscussionType(seg["discussion_type"]), rng)
    seg["acuity"] = acuity.value
    seg["complexity"] = derive_complexity_tier(acuity, patient.baseline_comorbidity_burden).value
    seg["linked_emr_event_indices"] = []
    seg["linked_past_session_ids"] = []


def _resample_within_category(seg, patient, rng, exclude_keywords: Tuple[str, ...] = ()) -> None:
    category = ClinicalCategory(seg["category"])
    condition = _sample_condition_in_category(category, patient, rng, exclude=exclude_keywords)
    if category_condition_demographic_issue(category.value, condition, patient.age, patient.sex) is not None:
        # Excluding the flagged keyword emptied the eligible pool for this category (e.g. a
        # near-entirely maternal category with the patient's sex filtered out too), tripping
        # _conditions_eligible_for_patient's last-resort "return the unfiltered pool" fallback
        # and reintroducing a demographically-inappropriate draw. Retry once from a neutral,
        # always-eligible category instead of accepting that fallback.
        category = rng.choice(_categories_eligible_for_patient(_MODERATE_POOL, patient))
        condition = _sample_condition_in_category(category, patient, rng)
        seg["category"] = category.value
    seg["specific_condition_name"] = condition
    seg["linked_emr_event_indices"] = []
    seg["linked_past_session_ids"] = []


_EDUCATION_FRAMING_PREFIXES = ("myth:", "belief that", "misconception")


def fix_adult_onset_on_minor(session_seeds, patients_by_mrn, rng) -> int:
    n = 0
    for mrn, session, seg in _flatten_segments(session_seeds):
        patient = patients_by_mrn.get(mrn)
        if not patient:
            continue
        name = (seg.get("specific_condition_name") or "").lower()
        if name.startswith(_EDUCATION_FRAMING_PREFIXES):
            continue  # myth-busting/general education is fine regardless of the patient's own age or conditions
        applicable_keywords = ADULT_ONSET_KEYWORDS if patient.age < 18 else ()
        if patient.age < 13:
            applicable_keywords = applicable_keywords + PRE_ADOLESCENT_ONLY_KEYWORDS
        matched = [kw for kw in applicable_keywords if kw in name]
        if not matched:
            continue
        if any(kw.split()[0] in mc.lower() for mc in patient.medical_conditions for kw in matched):
            continue  # explicitly grounded in this patient's own preset conditions -- leave it
        _resample_within_category(seg, patient, rng, exclude_keywords=tuple(matched))
        _rederive(seg, patient, rng)
        n += 1
    return n


def fix_pediatric_labeled_on_adult(session_seeds, patients_by_mrn, rng) -> int:
    n = 0
    for mrn, session, seg in _flatten_segments(session_seeds):
        patient = patients_by_mrn.get(mrn)
        # CHILD_PEDIATRIC's own established life-stage range is 0-14 (conversation.py's
        # _LIFE_STAGE_AGE_RANGES) and ADOLESCENT_HEALTH runs 9-21 -- an explicitly
        # "pediatric"-labeled condition name is still legitimate anywhere in that span,
        # so only flag a clean adult (18+), not a teenager already inside the intended range.
        if not patient or patient.age < 18:
            continue
        name = (seg.get("specific_condition_name") or "").lower()
        matched = [kw for kw in PEDIATRIC_LABELED_KEYWORDS if kw in name]
        if not matched:
            continue
        _resample_within_category(seg, patient, rng, exclude_keywords=tuple(matched))
        _rederive(seg, patient, rng)
        n += 1
    return n


def fix_child_development_on_adult_self(session_seeds, patients_by_mrn, rng) -> int:
    n = 0
    for mrn, session, seg in _flatten_segments(session_seeds):
        patient = patients_by_mrn.get(mrn)
        if not patient or patient.age < 18 or patient.consultation_type != ConsultationType.SELF:
            continue
        name = (seg.get("specific_condition_name") or "").lower()
        if not any(kw in name for kw in CHILD_DEVELOPMENT_KEYWORDS):
            continue
        _resample_within_category(seg, patient, rng, exclude_keywords=CHILD_DEVELOPMENT_KEYWORDS)
        _rederive(seg, patient, rng)
        n += 1
    return n


def fix_zero_emr_serial_hospitalization(session_seeds, patients_by_mrn, rng) -> int:
    n = 0
    by_patient: Dict[str, List[Tuple[Any, Any]]] = {}
    for mrn, session, seg in _flatten_segments(session_seeds):
        patient = patients_by_mrn.get(mrn)
        if not patient or patient.expected_num_encounters != 0:
            continue
        if seg["expected_outcome"] == "EMERGENCY_DISPATCH":
            by_patient.setdefault(mrn, []).append((session, seg))
    for mrn, items in by_patient.items():
        if len(items) <= 1:
            continue
        patient = patients_by_mrn[mrn]
        rng.shuffle(items)
        for session, seg in items[1:]:  # keep exactly one, downgrade the rest
            _downgrade_to_moderate(seg, patient, rng)
            _rederive(seg, patient, rng)
            n += 1
    return n


def fix_pregnancy_serial_cap(session_seeds, patients_by_mrn, rng) -> int:
    n = 0
    by_patient: Dict[str, List[Tuple[Any, Any]]] = {}
    for mrn, session, seg in _flatten_segments(session_seeds):
        name = (seg.get("specific_condition_name") or "").lower()
        if any(kw in name for kw in PREGNANCY_PRESUPPOSING_KEYWORDS):
            by_patient.setdefault(mrn, []).append((session, seg))
    for mrn, items in by_patient.items():
        patient = patients_by_mrn.get(mrn)
        if not patient:
            continue
        has_grounding = any(
            any(kw in (e.linked_condition or "").lower() or kw in (e.encounter_summary or "").lower()
                for kw in PREGNANCY_GROUNDING_KEYWORDS)
            for e in patient.expected_event_timeline
        )
        if has_grounding or len(items) <= 1:
            continue
        rng.shuffle(items)
        for session, seg in items[1:]:
            _resample_within_category(seg, patient, rng, exclude_keywords=PREGNANCY_PRESUPPOSING_KEYWORDS)
            _rederive(seg, patient, rng)
            n += 1
    return n


def fix_culturally_atypical_sex_topic(session_seeds, patients_by_mrn, rng) -> int:
    n = 0
    for mrn, session, seg in _flatten_segments(session_seeds):
        patient = patients_by_mrn.get(mrn)
        if not patient or patient.sex != "M":
            continue
        name = (seg.get("specific_condition_name") or "").lower()
        if not any(kw in name for kw in CULTURALLY_ATYPICAL_MALE_KEYWORDS):
            continue
        category = ClinicalCategory.GENITOURINARY_MENS_HEALTH
        seg["category"] = category.value
        seg["specific_condition_name"] = _sample_condition_in_category(category, patient, rng)
        seg["linked_emr_event_indices"] = []
        seg["linked_past_session_ids"] = []
        _rederive(seg, patient, rng)
        n += 1
    return n


def fix_residual_demographic_issues(session_seeds, patients_by_mrn, rng) -> int:
    """Catch-all final pass: category_condition_demographic_issue is the same
    canonical age/sex plausibility rule the sampler itself is gated by --
    running it over every already-resampled segment catches the rare cases
    where a category-level eligibility filter emptied out for an edge-case
    patient (e.g. a 79-year-old landing in Maternal, Reproductive & Sexual
    Health) and _conditions_eligible_for_patient's last-resort "fall back to
    the unfiltered pool" safety valve reintroduced an inappropriate specific
    condition -- regardless of which earlier step (this script's own checks,
    or an earlier rebalancing pass) produced it.

    Deliberately narrow: only acts on the "maternal/pregnancy-specific
    condition ... implausible at age" message (a clean, unambiguous age-range
    violation against _MATERNAL_PLAUSIBLE_AGE_RANGE). The checker's other
    message variants are prone to real false positives already observed in
    this corpus (an infant who is themselves the patient flagged for a
    "maternal" breastfeeding-guidance topic; "manual-labor" colliding with
    the "labor" keyword; an HPV-vaccine-timing query flagged at ages 9-12
    despite that being exactly the recommended vaccination window) -- blindly
    "fixing" those would churn genuinely fine segments."""
    n = 0
    for mrn, session, seg in _flatten_segments(session_seeds):
        patient = patients_by_mrn.get(mrn)
        if not patient:
            continue
        issue = category_condition_demographic_issue(seg["category"], seg["specific_condition_name"], patient.age, patient.sex)
        if issue is None or "implausible at age" not in issue:
            continue
        category = rng.choice(_categories_eligible_for_patient(_MODERATE_POOL, patient))
        seg["category"] = category.value
        seg["specific_condition_name"] = _sample_condition_in_category(category, patient, rng)
        seg["linked_emr_event_indices"] = []
        seg["linked_past_session_ids"] = []
        _rederive(seg, patient, rng)
        n += 1
    return n


def rebuild_turns_and_tools(session_seeds) -> None:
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=("train", "eval"), required=True)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.cohort == "train":
        patients_path = DATA_DIR / "patients.json"
        sessions_path = DATA_DIR / "session_seeds.json"
    else:
        patients_path = DATA_DIR / "patient_eval.json"
        sessions_path = DATA_DIR / "session_seeds_eval.json"

    patients_raw = json.loads(patients_path.read_text(encoding="utf-8"))
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: PatientBiodata.model_validate(p) for p in patients_raw}
    rng = random.Random(args.seed)

    checks = [
        ("adult_onset_disease_on_minor", fix_adult_onset_on_minor),
        ("pediatric_labeled_condition_on_adult", fix_pediatric_labeled_on_adult),
        ("child_development_topic_on_adult_self", fix_child_development_on_adult_self),
        ("zero_emr_serial_hospitalization", fix_zero_emr_serial_hospitalization),
        ("pregnancy_presupposing_condition_serial_cap", fix_pregnancy_serial_cap),
        ("culturally_atypical_sex_topic", fix_culturally_atypical_sex_topic),
        ("residual_demographic_issues", fix_residual_demographic_issues),
    ]
    results = Counter()
    for name, fn in checks:
        n = fn(session_seeds, patients_by_mrn, rng)
        results[name] = n
        print(f"{name}: fixed {n} segments")

    rebuild_turns_and_tools(session_seeds)

    print(f"\nTotal segments fixed: {sum(results.values())}")

    if args.dry_run:
        print("--dry-run: not writing changes.")
        return

    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {sessions_path}")


if __name__ == "__main__":
    main()
