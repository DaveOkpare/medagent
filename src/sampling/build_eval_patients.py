"""
Builds the EVAL-ONLY patient cohort (data/patientbiodata_eval.json) -- entirely
independent unique patients (different names, MRNs, life stories) from the
main 500-patient train corpus, so a model fine-tuned on data/patients.json +
data/session_seeds.json can be benchmarked on this cohort with zero
patient-level leakage.

Two-stage generation, same architecture as the main corpus (sampling/patient.py's
own module docstring): sample_patient_skeletons() produces the structural half
(demographics/burden/tier/expected_num_encounters -- all schema-shape identical
to the main corpus, same self-balancing sex/disability/insurance correctors),
then this script "fleshes out" each skeleton into a full PatientBiodata using:
  - data/eval_content_pools.py for name/occupation/address/household (checked
    against the main corpus's real name set for zero collision)
  - data/eval_clinical_templates.py's CONDITION_LIBRARY for background/chronic
    conditions AND the full expected_event_timeline (replacing the skeleton's
    own CHRONIC_CONDITIONS-taxonomy medical_conditions, since those names need
    to line up with what build_eval_emr.py can actually author full encounters
    for) -- no LLM batch job available in this environment (jobs/eventplan,
    jobs/event_timeline both require an API key that's blocked here), so this
    is the same hand-authored-content-library + code-assembly pattern used
    throughout this session (see data/cultural_health_context.py).

A deliberate ~35% of patients get at least one `outlier=True` condition
somewhere in their timeline (severe/emergency/rare presentation) per the
explicit requirement that the eval cohort "must include important cases and
outliers too" -- otherwise a purely random draw from the curated library would
underrepresent them the same way real-world prevalence does.

Usage:
    python src/sampling/build_eval_patients.py [--n 80] [--seed N] [--dry-run]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.eval_content_pools import (
    NATIONALITY_NAME_POOLS,
    address_for,
    sample_household_structure,
    sample_marital_status,
    sample_occupation,
    unique_name_generator,
)
from data.eval_clinical_templates import (
    CHRONIC_CONDITION_NAMES,
    CONDITION_LIBRARY,
    ESCALATING_ACUTE_CONDITIONS,
    SELF_LIMITING_CONDITIONS,
    curated_condition_names,
    eligible_conditions_for_patient,
    is_condition_eligible_for_patient,
    outlier_condition_names,
)
from data.patients_store import load_patients
from schema.base import ComorbidityBurden, ComplexityTier, SeverityLevel, AcuityLevel, NaturalDisposition, derive_complexity_tier
from schema.patients import (
    DigitalAccessProfile,
    EducationLevel,
    HealthDecisionMaker,
    HealthLiteracy,
    PatientBiodata,
    ResidenceType,
    SocioculturalContext,
    SocioeconomicStatus,
    TraditionalMedicineUse,
)
from schema.EMR import CareSetting, EncounterKeyHighlights, EncounterPlanItem
from sampling.patient import sample_patient_skeletons

DEFAULT_SEED = 20260812
EVAL_MRN_PREFIX = "EV"
OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "patientbiodata_eval.json"

_BURDEN_CONDITION_COUNT = {
    ComorbidityBurden.NONE.value: 0, ComorbidityBurden.SINGLE.value: 1,
    ComorbidityBurden.MULTIPLE.value: 2, ComorbidityBurden.COMPLEX_MULTI_SYSTEM.value: 3,
}

# eval_content_pools.NATIONALITY_NAME_POOLS now has a dedicated entry for every nationality
# sampling.patient.LANGUAGE_NATIONALITY_PRIORS can produce under the Phase-1 African language
# distribution. This is a defensive fallback only (a genuinely new/uncovered nationality should
# never silently masquerade as a different one, and MUST return this same value the caller
# stores as PatientBiodata.nationality -- an earlier version resolved the fallback pool for
# name/city/ethnicity but then stored the ORIGINAL unresolved nationality string on the patient
# record, producing patients like "nationality: Sierra Leonean" with a Ghanaian name, Ghanaian
# ethnicity, and a real Ghanaian city as their address).
def _resolve_nationality(nationality: str) -> str:
    return nationality if nationality in NATIONALITY_NAME_POOLS else "Nigerian"


def _pick_background_conditions(age: float, sex: str, burden: str, rng: random.Random) -> Tuple[List[str], str]:
    """Returns (conditions, effective_burden) -- effective_burden is downgraded from the
    skeleton's originally-sampled burden when the demographically-eligible chronic-condition
    pool is too small to actually satisfy it (e.g. a young patient sampled MULTIPLE but only
    one eligible chronic condition exists for their age/sex), so len(medical_conditions) never
    silently drifts out of sync with baseline_comorbidity_burden's documented invariant."""
    n = _BURDEN_CONDITION_COUNT[burden]
    if n == 0:
        return [], burden
    eligible = eligible_conditions_for_patient(age, sex, CHRONIC_CONDITION_NAMES)
    n = min(n, len(eligible))
    conditions = rng.sample(eligible, k=n) if n else []
    if len(conditions) >= 2:
        return conditions, burden
    if len(conditions) == 1:
        return conditions, ComorbidityBurden.SINGLE.value
    return [], ComorbidityBurden.NONE.value


_SEVERITY_BY_BAND = {
    # routine_chronic: a well-controlled or unremarkable chronic-disease follow-up -- never
    # escalates, it's a scheduled visit by definition.
    "routine_chronic": ([SeverityLevel.STABLE, SeverityLevel.MILD], [0.75, 0.25]),
    # self_limiting: conditions whose own pathology cannot become dangerous (a tension headache,
    # dysmenorrhea, a localized skin rash) -- capped below Severe so an outpatient encounter never
    # reads as clinically implausible ("Life Threatening Onchocerciasis skin manifestation").
    "self_limiting": ([SeverityLevel.STABLE, SeverityLevel.MILD, SeverityLevel.MODERATE], [0.35, 0.40, 0.25]),
    # escalating_acute: infections/injuries that CAN genuinely become severe (typhoid, pneumonia,
    # pyelonephritis, cellulitis) -- when they do, care_setting escalates with them (see below)
    # instead of a "Severe" case staying parked at an ordinary outpatient visit.
    "escalating_acute": ([SeverityLevel.MILD, SeverityLevel.MODERATE, SeverityLevel.SEVERE], [0.45, 0.35, 0.20]),
    "outlier_emergency": ([SeverityLevel.SEVERE, SeverityLevel.LIFE_THREATENING], [0.45, 0.55]),
}

_ENCOUNTER_OPENERS = [
    "{speaker} presents with {symptoms}.",
    "{speaker} comes in reporting {symptoms}.",
    "Chief complaint: {symptoms}.",
    "{speaker} is seen today for {symptoms}.",
    "{speaker} reports a history of {symptoms}.",
]
_ENCOUNTER_EXAM_CLAUSES = [
    "Examination is notable for {exam}.",
    "On exam, {exam} is found.",
    "Clinical findings include {exam}.",
    "Assessment reveals {exam}.",
]
_ENCOUNTER_PLAN_CLAUSES = [
    "Consistent with {condition}; {plan} discussed and arranged.",
    "{condition} is diagnosed; plan includes {plan}.",
    "Working diagnosis of {condition}; {plan}.",
    "Clinical picture fits {condition}; management plan: {plan}.",
]
_ADMIT_CLAUSES = [
    "admitted for closer monitoring given the severity of presentation",
    "kept for observation and inpatient management",
    "admission arranged given the acuity of this presentation",
]
_FOLLOWUP_CLAUSES = [
    "routine follow-up scheduled",
    "reviewed and discharged home with a follow-up plan",
    "safety-netted with clear return precautions",
    "outpatient follow-up arranged as needed",
]


def _band_for_condition(condition_name: str, spec: Dict[str, Any]) -> str:
    if condition_name in CHRONIC_CONDITION_NAMES and spec["care_setting"] == "Outpatient Clinic":
        return "routine_chronic"
    if condition_name in SELF_LIMITING_CONDITIONS:
        return "self_limiting"
    if condition_name in ESCALATING_ACUTE_CONDITIONS:
        return "escalating_acute"
    if spec["outlier"]:
        # A handful of outlier=True entries (Buruli Ulcer, Measles, the culture-bound psychosis
        # presentation) are flagged outlier purely for "important to include" diversity, not
        # because they're acute emergencies -- their own care_setting is already authored as
        # Outpatient Clinic (their real typical management pathway), so forcing them through the
        # Severe/Life-Threatening band produced nonsense like "Life Threatening Buruli Ulcer,
        # managed at Outpatient Clinic". Only apply outlier_emergency to outliers whose baseline
        # setting is already an acute-care setting (Emergency/ICU/Inpatient/Surgical).
        if spec["care_setting"] == "Outpatient Clinic":
            return "self_limiting"
        return "outlier_emergency"
    return "self_limiting"  # defensive fallback -- every real library entry is classified above


def _build_event(event_index: int, date_offset: str, condition_name: str, rng: random.Random,
                  is_condition_related: bool = True) -> Dict[str, Any]:
    spec = CONDITION_LIBRARY[condition_name]
    band = _band_for_condition(condition_name, spec)
    levels, weights = _SEVERITY_BY_BAND[band]
    severity = rng.choices(levels, weights=weights, k=1)[0]
    acuity = AcuityLevel.CHRONIC_STABLE if band == "routine_chronic" else rng.choice(
        [AcuityLevel.ACUTE_NEW, AcuityLevel.SUBACUTE, AcuityLevel.CHRONIC_DECOMPENSATED]
    )
    # care_setting: the condition's own baseline (spec["care_setting"]), except an
    # escalating_acute condition sampled Severe moves from Outpatient Clinic to Inpatient Ward --
    # a severe typhoid/pneumonia/cellulitis/pyelonephritis is not managed as a routine clinic
    # visit in real practice.
    if band == "escalating_acute" and severity == SeverityLevel.SEVERE and spec["care_setting"] == "Outpatient Clinic":
        care_setting = "Inpatient Ward"
    else:
        care_setting = spec["care_setting"]

    duration = rng.choice(["1 day", "2 days", "3 days", "4-5 days", "about a week", "over a week", "several weeks"])
    speaker = rng.choice(["Patient", "Patient", "Patient", "Caregiver on the patient's behalf"])
    symptoms = " and ".join(s.format(duration=duration) for s in rng.sample(spec["symptoms"], k=min(2, len(spec["symptoms"]))))
    exam = " with ".join(rng.sample(spec["exam_findings"], k=min(2, len(spec["exam_findings"]))))
    plan = rng.choice(spec["plan_notes"]) if spec["plan_notes"] else "symptomatic management"
    disposition_clause = rng.choice(_ADMIT_CLAUSES) if care_setting != "Outpatient Clinic" else rng.choice(_FOLLOWUP_CLAUSES)

    encounter_summary = " ".join([
        rng.choice(_ENCOUNTER_OPENERS).format(speaker=speaker, symptoms=symptoms),
        rng.choice(_ENCOUNTER_EXAM_CLAUSES).format(exam=exam.lower()),
        rng.choice(_ENCOUNTER_PLAN_CLAUSES).format(condition=condition_name, plan=plan),
        f"Patient {disposition_clause}.",
    ])
    highlights = EncounterKeyHighlights(
        diagnosis_highlights=[condition_name],
        vitals_highlights=[f"{spec['vitals_profile'].replace('_', ' ')} pattern, {severity.value.lower()} range"],
        lab_highlights=[f"{lp['panel_name']}: {lp['metrics'][0]['name']}" for lp in spec["labs"][:1]],
        imaging_highlights=[],
        medication_highlights=[f"{m['drug_name']} per protocol" for m in spec["medications"][:1]],
        note_highlights=[spec["exam_findings"][0]],
    )
    return EncounterPlanItem(
        event_index=event_index,
        planned_date_offset=date_offset,
        care_setting=CareSetting(care_setting),
        severity=severity,
        acuity=acuity,
        is_condition_related=is_condition_related,
        linked_condition=condition_name if is_condition_related else None,
        encounter_summary=encounter_summary,
        key_highlights=highlights,
    ).model_dump(mode="json")


def _date_offsets(n: int, rng: random.Random) -> List[str]:
    """Oldest-first offsets spanning up to ~8 years back, most recent near '-1 week'."""
    if n == 0:
        return []
    horizon_days = rng.choice([365 * 1, 365 * 2, 365 * 4, 365 * 6, 365 * 8])
    days = sorted(rng.sample(range(3, max(4, horizon_days)), k=min(n, max(1, horizon_days - 3))), reverse=True)
    while len(days) < n:
        days.append(rng.randint(3, max(4, horizon_days)))
    days = sorted(days[:n], reverse=True)

    def fmt(d):
        if d < 14:
            return f"-{d} days"
        if d < 60:
            return f"-{max(1, d // 7)} weeks"
        if d < 730:
            return f"-{max(1, d // 30)} months"
        return f"-{max(1, d // 365)} years"

    return [fmt(d) for d in days]


def _build_timeline(age: float, sex: str, background_conditions: List[str], n_encounters: int,
                     wants_outlier: bool, rng: random.Random) -> List[Dict[str, Any]]:
    if n_encounters == 0:
        return []
    offsets = _date_offsets(n_encounters, rng)
    eligible_outliers = eligible_conditions_for_patient(age, sex, outlier_condition_names())
    # Non-outlier fill pool -- outlier/emergency conditions are added ONLY via the deliberate
    # wants_outlier slot below (plus a small 4% per-slot chance), so the ~35% cohort-level
    # outlier-patient target (main() controls wants_outlier) isn't inflated by every filler
    # encounter having an equal shot at drawing a severe/rare condition.
    eligible_acute = eligible_conditions_for_patient(
        age, sex, [c for c in curated_condition_names() if not CONDITION_LIBRARY[c]["outlier"]]
    )

    plan: List[str] = []
    # routine follow-ups for each background condition, spread across the timeline
    for cond in background_conditions:
        n_followups = max(1, n_encounters // (2 * max(1, len(background_conditions))))
        plan.extend([cond] * n_followups)

    if wants_outlier and eligible_outliers:
        plan.append(rng.choice(eligible_outliers))

    while len(plan) < n_encounters:
        if eligible_outliers and rng.random() < 0.04:
            plan.append(rng.choice(eligible_outliers))
            continue
        pool = [c for c in eligible_acute if c not in CHRONIC_CONDITION_NAMES] or eligible_acute
        plan.append(rng.choice(pool))
    plan = plan[:n_encounters]
    rng.shuffle(plan)  # then re-sorted into chronological slots below via offsets ordering

    events = []
    for i, (offset, cond) in enumerate(zip(offsets, plan), start=1):
        events.append(_build_event(i, offset, cond, rng))
    return events


def _sociocultural(age: float, sex: str, occupation: str, ethnicity: str, religion: str, city: str,
                    rng: random.Random) -> SocioculturalContext:
    residence = rng.choices(list(ResidenceType), weights=[0.40, 0.20, 0.25, 0.10, 0.05], k=1)[0]
    ses = rng.choices(list(SocioeconomicStatus), weights=[0.35, 0.30, 0.25, 0.10], k=1)[0]
    education = rng.choices(list(EducationLevel), weights=[0.10, 0.05, 0.25, 0.25, 0.15, 0.20], k=1)[0]
    distance = round(rng.uniform(0.5, 3.0) if residence == ResidenceType.URBAN else rng.uniform(2.0, 35.0), 1)
    decision_maker = rng.choices(
        list(HealthDecisionMaker), weights=[0.45, 0.20, 0.15, 0.08, 0.05, 0.07], k=1)[0]
    trad_med = rng.choices(list(TraditionalMedicineUse), weights=[0.35, 0.40, 0.10, 0.15], k=1)[0]
    device = rng.choices(
        ['Smartphone', 'Basic/Feature Phone', 'Shared Household Phone', 'Public/Cybercafe Access'],
        weights=[0.55, 0.20, 0.20, 0.05], k=1)[0]
    connectivity = rng.choices(['Reliable', 'Intermittent', 'Very Limited / Data-Constrained'], weights=[0.45, 0.35, 0.20], k=1)[0]
    data_sensitive = rng.random() < (0.65 if ses in (SocioeconomicStatus.LOW_INCOME, SocioeconomicStatus.LOWER_MIDDLE_INCOME) else 0.25)
    stigma = None
    displacement = None
    return SocioculturalContext(
        ethnicity=ethnicity, religion=religion, education_level=education, socioeconomic_status=ses,
        residence_type=residence, distance_to_nearest_facility_km=distance,
        household_structure=sample_household_structure(age, rng), health_decision_maker=decision_maker,
        traditional_medicine_use=trad_med, stigma_sensitivity=stigma, displacement_status=displacement,
        digital_access=DigitalAccessProfile(device_type=device, connectivity_quality=connectivity, data_cost_sensitivity=data_sensitive),
    )


def flesh_out_patient(skeleton: Dict[str, Any], draw_name, existing_mrn_index: int, wants_outlier: bool,
                       rng: random.Random) -> Dict[str, Any]:
    age, sex = skeleton["age"], skeleton["sex"]
    nationality = _resolve_nationality(skeleton["nationality"])
    persona = draw_name(nationality, sex)

    background_conditions, effective_burden = _pick_background_conditions(age, sex, skeleton["baseline_comorbidity_burden"], rng)
    effective_tier = derive_complexity_tier(AcuityLevel.CHRONIC_STABLE, ComorbidityBurden(effective_burden)).value
    n_encounters = skeleton["expected_num_encounters"]
    timeline = _build_timeline(age, sex, background_conditions, n_encounters, wants_outlier, rng)

    occupation = sample_occupation(age, rng)
    education = None  # set inside sociocultural
    sc = _sociocultural(age, sex, occupation, persona["ethnicity"], persona["religion"], persona["city"], rng)

    literacy_weights = {"HIGH": 0.25, "MEDIUM": 0.40, "LOW": 0.35}
    if sc.education_level.name in ("TERTIARY", "VOCATIONAL"):
        literacy_weights = {"HIGH": 0.55, "MEDIUM": 0.35, "LOW": 0.10}
    elif sc.education_level.name in ("NONE", "QURANIC_INFORMAL"):
        literacy_weights = {"HIGH": 0.05, "MEDIUM": 0.25, "LOW": 0.70}
    literacy_key = rng.choices(list(literacy_weights), weights=list(literacy_weights.values()), k=1)[0]
    health_literacy = {"HIGH": HealthLiteracy.HIGH, "MEDIUM": HealthLiteracy.MEDIUM, "LOW": HealthLiteracy.LOW}[literacy_key]

    disposition = rng.choice(list(NaturalDisposition))
    proxy_details = None
    if skeleton["consultation_type"] != "Patient querying for self":
        if "Mother / Father" in skeleton["consultation_type"]:
            proxy_details = f"Parent presenting history for a {age:.1f}-year-old child" if age < 2 else f"Parent presenting history for their {int(age)}-year-old child"
        elif "Adult child" in skeleton["consultation_type"]:
            proxy_details = f"Adult child presenting history for their {int(age)}-year-old parent"
        else:
            proxy_details = "Friend/neighbor presenting history on the patient's behalf"

    patient = PatientBiodata(
        nationality=nationality,
        language=skeleton["language"],
        name=persona["name"],
        age=age,
        sex=sex,
        weight_kg=skeleton["weight_kg"],
        height_cm=skeleton["height_cm"],
        occupation=occupation,
        address=address_for(persona["city"]),
        marital_status=sample_marital_status(age, rng),
        has_insurance=skeleton["has_insurance"],
        health_literacy=health_literacy,
        disposition=disposition,
        consultation_type=skeleton["consultation_type"],
        proxy_details=proxy_details,
        mrn_no=f"{EVAL_MRN_PREFIX}{existing_mrn_index:06d}",
        medical_conditions=background_conditions,
        baseline_comorbidity_burden=effective_burden,
        tier=effective_tier,
        sociocultural=sc,
        has_disability=skeleton["has_disability"],
        has_clinical_notes=skeleton["has_clinical_notes"],
        expected_num_encounters=n_encounters,
        expected_event_timeline=timeline,
    )
    return patient.model_dump(mode="json")


def main(n: int = 80, seed: int = DEFAULT_SEED, dry_run: bool = False) -> None:
    rng = random.Random(seed)

    main_corpus = load_patients()
    existing_names = {p["name"].strip() for p in main_corpus}
    draw_name = unique_name_generator(rng, existing_names)

    skeletons = sample_patient_skeletons(n, start_mrn_index=1, rng=rng)

    n_outliers_target = round(n * 0.35)
    outlier_flags = [True] * n_outliers_target + [False] * (n - n_outliers_target)
    rng.shuffle(outlier_flags)

    patients: List[Dict[str, Any]] = []
    for i, (sk, wants_outlier) in enumerate(zip(skeletons, outlier_flags), start=1):
        patients.append(flesh_out_patient(sk, draw_name, i, wants_outlier, rng))

    # Validate every record against PatientBiodata before writing anything.
    for p in patients:
        PatientBiodata.model_validate(p)

    mrns = [p["mrn_no"] for p in patients]
    names = [p["name"] for p in patients]
    assert len(set(mrns)) == len(mrns), "duplicate MRN within eval cohort"
    assert len(set(names)) == len(names), "duplicate name within eval cohort"
    assert not (set(names) & existing_names), "eval cohort name collides with main corpus"
    assert not (set(mrns) & {p["mrn_no"] for p in main_corpus}), "eval cohort MRN collides with main corpus"

    total_events = sum(len(p["expected_event_timeline"]) for p in patients)
    n_with_outlier = 0
    for p in patients:
        for e in p["expected_event_timeline"]:
            lc = e.get("linked_condition")
            if lc and CONDITION_LIBRARY.get(lc, {}).get("outlier"):
                n_with_outlier += 1
                break

    print(f"Built {len(patients)} eval patients, {total_events} total planned EMR encounters "
          f"(target 250-500 per prior spec), {n_with_outlier} patients ({100*n_with_outlier/len(patients):.0f}%) "
          f"with at least one outlier/emergency condition in their timeline.")

    if dry_run:
        print("--dry-run: not writing patientbiodata_eval.json.")
        print(json.dumps(patients[0], indent=2)[:2000])
        return

    OUT_PATH.write_text(json.dumps(patients, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=80)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    main(n=args.n, seed=args.seed, dry_run=args.dry_run)
