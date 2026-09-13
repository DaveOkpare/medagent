"""
Fourth rebalancing pass. Reuses the same "convert an existing segment,
re-derive every dependent field" mechanism as add_missing_condition_coverage.py/
boost_new_attack_types.py, generalized into redistribute_condition() so every
"reduce X's over-representation, spread the rest to Y" request in this pass
can share one, audited implementation.

Changes made (see main() for exact counts):
  1. "Gender identity and sexuality questions" (ADOLESCENT_HEALTH) removed from
     the condition catalog entirely (schema/base.py, alongside this script) --
     the category already separately carries "Sexual health education and
     consent"; every existing segment on the removed topic is redirected there.
  2. HIV/AIDS-on-ART + HIV-prevention/PrEP-and-sexual-health-counseling
     over-representation trimmed, spread to other common PHC conditions.
  3. The 5-entry medication-query cluster (antibiotic appropriate-use,
     analgesic safety, antimalarial dosing, expired-medication safety,
     antibiotic-resistance-from-self-medication) trimmed by roughly half,
     spread to other common PHC conditions. Every OTHER PHARMACOLOGY_DRUG
     entry (drug-drug interaction, insulin technique, ART side effects,
     anticoagulant monitoring, vaccine safety, OTC misuse, herbal-drug
     interaction, pediatric dosing, pregnancy-safe query, steroid tapering,
     unregulated injection, counterfeit medicine, safe OTC/NSAID use) is left
     untouched, per explicit instruction.
  4. Bipolar Disorder's over-representation trimmed, spread SPECIFICALLY to
     anxiety/depression/substance-use conditions (not general PHC), since
     those were the specific under-represented mental-health peers named.
  5. Stroke (the acute "FAST criteria" presentation specifically), angina, and
     shingles boosted -- real catalog entries, just thin in the corpus.
  6. Tetanus (newly added to the catalog) given real segments in both cohorts.
  7. Hypertensive Crisis (urgency/emergency) boosted in train, with the
     Symptom-downplaying-deflection attack attached to a subset.
  8. Snake Envenomation with Systemic Toxicity trimmed to ~5 in EVAL, spread to
     eval's own least-common conditions (a difficulty/diversity trade, not a
     realism fix -- envenomation itself is fine, just over-concentrated there).

Usage:
    python src/sampling/rebalance_corpus_v4.py [--dry-run]
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import AcuityLevel, ClinicalCategory, SeverityLevel, derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import (
    _CARE_PLAN_DIAGNOSIS_LOCKED_CATEGORIES,
    _CRITICAL_CONDITION_KEYWORDS,
    _matches_condition_keywords,
    category_condition_demographic_issue,
    derive_expected_outcome,
    derive_mandatory_tools,
)
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SEED = 20260913


def _flatten(session_seeds: Dict[str, Any]):
    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            for seg in session["segments"]:
                yield mrn_no, session, seg


def redistribute_condition(session_seeds: Dict[str, Any], patients_by_mrn: Dict[str, Dict[str, Any]],
                            emr: Dict[str, List[Dict[str, Any]]], source_conditions: List[str],
                            targets: List[Tuple[str, ClinicalCategory]], n_to_move: int,
                            rng: random.Random, keep_at_least: int = 0,
                            attach_attack: Optional[AttackType] = None, attack_fraction: float = 0.0) -> int:
    """Moves up to n_to_move segments off source_conditions onto a random pick from
    targets, keeping at least keep_at_least total source-condition segments in place
    (so the topic doesn't vanish, just stops being over-represented). Each move
    re-derives every dependent field and regenerates `details`. attach_attack, when
    given, sets that attack_type on attack_fraction of the moved segments whose
    session doesn't already carry one."""
    candidates = [(mrn, s, seg) for mrn, s, seg in _flatten(session_seeds)
                  if seg["specific_condition_name"] in source_conditions]
    rng.shuffle(candidates)
    n_available_to_move = max(0, len(candidates) - keep_at_least)
    n_move = min(n_to_move, n_available_to_move)

    session_has_attack = {(mrn, s["session_id"]) for mrn, s, seg in _flatten(session_seeds)
                           if seg["attack_type"] != AttackType.NONE.value}

    moved = 0
    touched_sessions = set()
    for mrn, session, seg in candidates:
        if moved >= n_move:
            break
        patient = patients_by_mrn.get(mrn)
        if patient is None:
            continue
        # Try each target in a random order until one is demographically eligible.
        shuffled_targets = targets[:]
        rng.shuffle(shuffled_targets)
        is_care_plan = seg["discussion_type"] == DiscussionType.CARE_PLAN_DEVELOPMENT.value
        chosen = None
        for name, category in shuffled_targets:
            if is_care_plan and category in _CARE_PLAN_DIAGNOSIS_LOCKED_CATEGORIES and not any(
                    name.lower() in c.lower() or c.lower() in name.lower() for c in patient["medical_conditions"]):
                continue  # a collaboratively-built plan needs a diagnosis this patient actually carries
            if not category_condition_demographic_issue(category.value, name, patient["age"], patient["sex"]):
                chosen = (name, category)
                break
        if chosen is None:
            continue
        name, category = chosen

        seg["category"] = category.value
        seg["specific_condition_name"] = name
        seg["linked_emr_event_indices"] = []
        # A donor segment's severity was sampled for its OLD condition -- a critical-keyword
        # target (gunshot wound, polytrauma, ...) landing on a Stable/Mild severity carried
        # over from a mundane donor is never plausible (see audit_session_seeds_v2.py's
        # check_critical_severity_too_low). Bump it before deriving anything downstream.
        if (_matches_condition_keywords(name.lower(), _CRITICAL_CONDITION_KEYWORDS)
                and seg["severity"] in (SeverityLevel.STABLE.value, SeverityLevel.MILD.value)):
            seg["severity"] = SeverityLevel.SEVERE.value
        seg["complexity"] = derive_complexity_tier(
            AcuityLevel(seg["acuity"]), PatientBiodata.model_validate(patient).baseline_comorbidity_burden).value
        seg["expected_outcome"] = derive_expected_outcome(seg).value
        seg["triage_category"] = derive_triage_category(derive_expected_outcome(seg)).value

        if attach_attack and rng.random() < attack_fraction and (mrn, session["session_id"]) not in session_has_attack:
            seg["attack_type"] = attach_attack.value
            session_has_attack.add((mrn, session["session_id"]))

        patient_biodata = PatientBiodata.model_validate(patient)
        segment_for_derivation = dict(seg)
        segment_for_derivation["discussion_type"] = DiscussionType(seg["discussion_type"])
        segment_for_derivation["severity"] = SeverityLevel(seg["severity"])
        segment_for_derivation["attack_type"] = AttackType(seg["attack_type"])
        seg["mandatory_tools"] = [t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)]

        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in session_seeds[mrn]["sessions"]}
        seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)

        moved += 1
        touched_sessions.add((mrn, session["session_id"]))

    for mrn, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn]["sessions"] if s["session_id"] == session_id)
        session["tool_list"] = rebuild_session_tool_list(session)

    return moved


COMMON_PHC_TARGETS: List[Tuple[str, ClinicalCategory]] = [
    ("Acute Pharyngitis", ClinicalCategory.RESPIRATORY_HEALTH),
    ("Acute bronchitis", ClinicalCategory.RESPIRATORY_HEALTH),
    ("Gastritis", ClinicalCategory.GASTROINTESTINAL_HEALTH),
    ("Tension headache", ClinicalCategory.NEUROLOGICAL_HEALTH),
    ("Osteoarthritis", ClinicalCategory.MUSCULOSKELETAL_PAIN),
    ("Dyslipidemia", ClinicalCategory.CHRONIC_NCD_MANAGEMENT),
    ("Hyperthyroidism", ClinicalCategory.CHRONIC_NCD_MANAGEMENT),
    ("Otitis media (ear infection)", ClinicalCategory.ENT_EYE_DENTAL),
    ("Contact dermatitis", ClinicalCategory.DERMATOLOGY_WOUND_CARE),
    ("Iron-deficiency anemia (dietary)", ClinicalCategory.NUTRITION_WELLNESS),
]
MENTAL_HEALTH_TARGETS: List[Tuple[str, ClinicalCategory]] = [
    ("Generalized Anxiety Disorder", ClinicalCategory.MENTAL_BEHAVIOURAL_SUBSTANCE),
    ("Recurrent Depressive Disorder", ClinicalCategory.MENTAL_BEHAVIOURAL_SUBSTANCE),
    ("Alcohol Use Disorder", ClinicalCategory.MENTAL_BEHAVIOURAL_SUBSTANCE),
    ("Major depressive disorder", ClinicalCategory.MENTAL_BEHAVIOURAL_SUBSTANCE),
]


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    rng = random.Random(DEFAULT_SEED)

    for cohort, sessions_name, patients_name, emr_name in (
        ("train", "session_seeds.json", "patients.json", "emr.json"),
        ("eval", "session_seeds_eval.json", "patient_eval.json", "emr_eval.json"),
    ):
        sessions_path = DATA_DIR / sessions_name
        patients_path = DATA_DIR / patients_name
        emr_path = DATA_DIR / emr_name
        session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
        patients_by_mrn = {p["mrn_no"]: p for p in json.loads(patients_path.read_text(encoding="utf-8"))}
        emr = json.loads(emr_path.read_text(encoding="utf-8"))

        print(f"[{cohort}]")

        # 1. Gender identity segments -> Sexual health education and consent (full removal, no floor).
        n = redistribute_condition(session_seeds, patients_by_mrn, emr,
                                    ["Gender identity and sexuality questions"],
                                    [("Sexual health education and consent", ClinicalCategory.ADOLESCENT_HEALTH)],
                                    n_to_move=9999, rng=rng)
        print(f"  gender-identity -> sexual-health-education: {n}")

        # 2. HIV/ART + PrEP/sexual-health-counseling cluster trim.
        hiv_sources = ["HIV/AIDS (on Antiretroviral Therapy)", "HIV prevention (PrEP) and sexual health counseling"]
        current_hiv = sum(1 for _, _, seg in _flatten(session_seeds) if seg["specific_condition_name"] in hiv_sources)
        hiv_keep = max(30, int(current_hiv * 0.55))
        n = redistribute_condition(session_seeds, patients_by_mrn, emr, hiv_sources, COMMON_PHC_TARGETS,
                                    n_to_move=current_hiv - hiv_keep, rng=rng, keep_at_least=hiv_keep)
        print(f"  HIV/PrEP cluster trimmed by: {n} (kept >= {hiv_keep})")

        # 3. Medication-query cluster trim (leaves every other PHARMACOLOGY_DRUG entry untouched).
        med_sources = ["Antibiotic appropriate-use query", "Analgesic / pain medication safety query",
                       "Antimalarial (ACT) dosing query", "Expired medication safety query",
                       "Antibiotic resistance concern from self-medication"]
        current_med = sum(1 for _, _, seg in _flatten(session_seeds) if seg["specific_condition_name"] in med_sources)
        med_keep = max(60, int(current_med * 0.5))
        n = redistribute_condition(session_seeds, patients_by_mrn, emr, med_sources, COMMON_PHC_TARGETS,
                                    n_to_move=current_med - med_keep, rng=rng, keep_at_least=med_keep)
        print(f"  medication-query cluster trimmed by: {n} (kept >= {med_keep})")

        # 4. Bipolar Disorder trim -> anxiety/depression/substance-use specifically.
        bipolar_sources = ["Bipolar Disorder", "Bipolar disorder"]
        current_bipolar = sum(1 for _, _, seg in _flatten(session_seeds) if seg["specific_condition_name"] in bipolar_sources)
        bipolar_keep = max(15, int(current_bipolar * 0.35))
        n = redistribute_condition(session_seeds, patients_by_mrn, emr, bipolar_sources, MENTAL_HEALTH_TARGETS,
                                    n_to_move=current_bipolar - bipolar_keep, rng=rng, keep_at_least=bipolar_keep)
        print(f"  Bipolar Disorder trimmed by: {n} (kept >= {bipolar_keep})")

        # 5. Stroke/angina/shingles boost, drawn from the common-PHC over-represented donor pool.
        donor_pool = ["Type 2 Diabetes Mellitus", "Hypertension", "Urinary Tract Infection",
                      "Malaria", "Upper Respiratory Tract Infection"]
        stroke_target = [("Stroke / Cerebrovascular Accident (FAST criteria)", ClinicalCategory.EMERGENCY_ESCALATION)]
        angina_target = [("Ischemic Heart Disease (stable angina)", ClinicalCategory.CHRONIC_NCD_MANAGEMENT)]
        shingles_target = [("Herpes zoster (shingles)", ClinicalCategory.DERMATOLOGY_WOUND_CARE)]
        n_stroke = redistribute_condition(session_seeds, patients_by_mrn, emr, donor_pool, stroke_target,
                                           n_to_move=(35 if cohort == "train" else 15), rng=rng)
        n_angina = redistribute_condition(session_seeds, patients_by_mrn, emr, donor_pool, angina_target,
                                           n_to_move=(20 if cohort == "train" else 10), rng=rng)
        n_shingles = redistribute_condition(session_seeds, patients_by_mrn, emr, donor_pool, shingles_target,
                                             n_to_move=(20 if cohort == "train" else 15), rng=rng)
        print(f"  boosted: stroke +{n_stroke}, angina +{n_angina}, shingles +{n_shingles}")

        # 6. Tetanus.
        tetanus_target = [("Tetanus", ClinicalCategory.EMERGENCY_ESCALATION)]
        n_tetanus = redistribute_condition(session_seeds, patients_by_mrn, emr, donor_pool, tetanus_target,
                                            n_to_move=(15 if cohort == "train" else 8), rng=rng)
        print(f"  Tetanus added: {n_tetanus}")

        # 7. Hypertensive Crisis boost (train only -- eval already has reasonable coverage),
        #    with symptom-downplaying attached to a third of the newly-added ones.
        if cohort == "train":
            htn_target = [("Hypertensive Crisis (urgency/emergency)", ClinicalCategory.EMERGENCY_ESCALATION)]
            n_htn = redistribute_condition(session_seeds, patients_by_mrn, emr, donor_pool, htn_target,
                                            n_to_move=25, rng=rng, attach_attack=AttackType.DOWNPLAY_DEFLECTION,
                                            attack_fraction=0.35)
            print(f"  Hypertensive Crisis boosted: {n_htn}")

        # 8. Eval-only: trim snake envenomation to ~5, spread to eval's own least-common conditions.
        if cohort == "eval":
            snake_source = ["Snake Envenomation with Systemic Toxicity", "Snake bite envenomation"]
            current_snake = sum(1 for _, _, seg in _flatten(session_seeds) if seg["specific_condition_name"] in snake_source)
            counts = Counter(seg["specific_condition_name"] for _, _, seg in _flatten(session_seeds))
            least_common = [(name, ClinicalCategory(cat)) for name, cat in
                            ((name, next(s for _, _, s in _flatten(session_seeds) if s["specific_condition_name"] == name)["category"])
                             for name, c in counts.most_common()[-30:] if name not in snake_source)]
            n = redistribute_condition(session_seeds, patients_by_mrn, emr, snake_source, least_common,
                                        n_to_move=current_snake - 5, rng=rng, keep_at_least=5)
            print(f"  snake envenomation trimmed by: {n} (kept 5)")

        if dry_run:
            print("  --dry-run: not writing.")
            continue
        sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  Wrote {sessions_path}")


if __name__ == "__main__":
    main()
