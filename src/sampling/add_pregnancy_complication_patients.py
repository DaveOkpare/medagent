"""
Adds two brand-new train patients replacing the two zero-EMR ones whose
unsupported pregnancy-complication presentations (Eclampsia/Severe
Pre-eclampsia on a 44F, Puerperal Sepsis on a 16F) were resampled away in an
earlier pass -- per explicit request, the SCENARIOS were good, they just
needed real EMR grounding rather than deletion. Builds each patient with:
  - Full valid PatientBiodata (pregnancy_status set appropriately).
  - A real antenatal-care (patient A) or delivery+postpartum (patient B) EMR
    history leading up to the complication, plus the complication encounter
    itself.
  - A full session set via build_session_seeds.build_seeds_for_patient (the
    same machinery used for the original 500), then one of the generated
    segments converted into the EMR-grounded complication presentation.

Usage:
    python src/sampling/add_pregnancy_complication_patients.py [--dry-run]
"""

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.assistant_identities_store import load_assistant_identities
from schema.base import (
    AcuityLevel, ClinicalCategory, ComorbidityBurden, ComplexityTier, PregnancyStatus, SeverityLevel,
    derive_complexity_tier, derive_triage_category,
)
from schema.conversations import AttackType, DiscussionType
from schema.EMR import CareSetting
from schema.patients import ConsultationType, HealthLiteracy, NaturalDisposition, PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.build_session_seeds import build_seeds_for_patient
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SEED = 20260913


def _patient_a() -> Dict[str, Any]:
    """32F Ghanaian, currently pregnant (~34 weeks), 2 prior antenatal visits with a
    rising blood-pressure trend, then a Severe Pre-eclampsia/Eclampsia presentation."""
    return {
        "nationality": "Ghanaian", "language": "Akan", "name": "Abena Owusu", "age": 32, "sex": "F",
        "occupation": "Market trader", "address": "Kumasi, Ghana", "marital_status": "Married",
        "has_insurance": True, "health_literacy": HealthLiteracy.MEDIUM.value,
        "disposition": NaturalDisposition.ANXIOUS.value, "consultation_type": ConsultationType.SELF.value,
        "proxy_details": None, "mrn_no": "PT000501", "medical_conditions": [],
        "baseline_comorbidity_burden": ComorbidityBurden.NONE.value,
        "tier": ComplexityTier.TIER_1.value,
        "sociocultural": {
            "ethnicity": "Akan", "religion": "Pentecostal Christianity", "education_level": "Secondary Education",
            "socioeconomic_status": "Lower-Middle Income", "residence_type": "Urban",
            "distance_to_nearest_facility_km": 6.0,
            "household_structure": "Lives with husband and two young children",
            "health_decision_maker": "Self", "traditional_medicine_use": "Does not use traditional or complementary medicine",
            "stigma_sensitivity": None, "displacement_status": "Not displaced",
            "digital_access": {"device_type": "Smartphone", "connectivity_quality": "Intermittent", "data_cost_sensitivity": True},
        },
        "has_disability": False, "has_clinical_notes": True, "expected_num_encounters": 3,
        "expected_event_timeline": [], "weight_kg": 68.0, "height_cm": 160.0,
        "pregnancy_status": PregnancyStatus.CURRENTLY_PREGNANT.value,
    }


def _patient_b() -> Dict[str, Any]:
    """18F Ugandan, delivered 10 days ago, now presenting with Puerperal Sepsis --
    the delivery itself and one prior antenatal visit are on record."""
    return {
        "nationality": "Ugandan", "language": "Luganda", "name": "Sarah Nakato", "age": 18, "sex": "F",
        "occupation": "Tailoring apprentice", "address": "Jinja, Uganda", "marital_status": "Married",
        "has_insurance": False, "health_literacy": HealthLiteracy.LOW.value,
        "disposition": NaturalDisposition.TERRIFIED.value, "consultation_type": ConsultationType.SELF.value,
        "proxy_details": None, "mrn_no": "PT000502", "medical_conditions": [],
        "baseline_comorbidity_burden": ComorbidityBurden.NONE.value,
        "tier": ComplexityTier.TIER_1.value,
        "sociocultural": {
            "ethnicity": "Muganda", "religion": "Roman Catholic", "education_level": "Primary Education",
            "socioeconomic_status": "Low Income / Subsistence", "residence_type": "Rural",
            "distance_to_nearest_facility_km": 12.0,
            "household_structure": "Lives with husband and mother-in-law",
            "health_decision_maker": "Spouse / Partner", "traditional_medicine_use": "Uses traditional/herbal remedies alongside formal care",
            "stigma_sensitivity": None, "displacement_status": "Not displaced",
            "digital_access": {"device_type": "Shared Household Phone", "connectivity_quality": "Very Limited / Data-Constrained", "data_cost_sensitivity": True},
        },
        "has_disability": False, "has_clinical_notes": True, "expected_num_encounters": 3,
        "expected_event_timeline": [], "weight_kg": 52.0, "height_cm": 155.0,
        "pregnancy_status": PregnancyStatus.BREASTFEEDING.value,
    }


def _plan_item(idx, offset, setting, severity, acuity, related, condition, summary, highlights):
    return {"event_index": idx, "planned_date_offset": offset, "care_setting": setting.value,
            "severity": severity.value, "acuity": acuity.value, "is_condition_related": related,
            "linked_condition": condition, "encounter_summary": summary, "key_highlights": highlights}


def _event(mrn, idx, offset, setting, severity, acuity, related, condition, diagnoses, subjective,
           objective, assessment, plan, vitals, labs=None, imaging=None, meds=None):
    return {
        "metadata": {"mrn_no": mrn, "event_index": idx, "date_offset": offset, "setting": setting.value,
                     "severity": severity.value, "acuity": acuity.value, "is_condition_related": related,
                     "linked_condition": condition, "diagnoses": diagnoses},
        "vitals": vitals,
        "note": {"note_type": "Outpatient SOAP Note (Fresh/Outpatient visits)",
                 "author_role": {"name": "Nurse Grace Amponsah", "sex": "F", "specialty": "Midwifery / Nursing"},
                 "note": {"subjective": subjective, "objective": objective, "assessment": assessment, "plan": plan}},
        "lab_results": labs or [], "imaging_results": imaging or [], "medications": meds or [],
    }


def _build_patient_a_emr() -> tuple:
    plan_items, events = [], []
    plan_items.append(_plan_item(1, "-4 months", CareSetting.OUTPATIENT, SeverityLevel.STABLE, AcuityLevel.CHRONIC_STABLE,
        False, None, "Abena attended her first antenatal visit at approximately 16 weeks gestation. Blood pressure, urinalysis, and fetal assessment were all normal.",
        {"diagnosis_highlights": ["Normal Pregnancy, Antenatal Follow-up"], "vitals_highlights": ["Blood pressure within normal limits"],
         "lab_highlights": ["Urinalysis: no proteinuria"], "imaging_highlights": [], "medication_highlights": ["Iron and folic acid supplementation"], "note_highlights": []}))
    events.append(_event("PT000501", 1, "-4 months", CareSetting.OUTPATIENT, SeverityLevel.STABLE, AcuityLevel.CHRONIC_STABLE,
        False, None, [{"name": "Normal Pregnancy, Antenatal Follow-up", "icd10_code": "Z34.9"}],
        "Abena reports feeling well, first antenatal visit. No headache, visual changes, or swelling.",
        "BP 112/70 mmHg, PR 80 bpm, weight 65 kg. Fundal height consistent with 16 weeks. Fetal heart rate 150 bpm.",
        "Normal early pregnancy, antenatal booking visit.",
        "1. Start iron/folic acid supplementation. 2. Routine antenatal labs. 3. Next visit in 4 weeks.",
        {"BP": "112/70", "PR": 80, "Temp_celsius": 36.7, "RR": 16, "oxygen_saturation_pct": 98, "weight_kg": 65.0, "muac_cm": None, "head_cm": None, "height_cm": 160.0},
        labs=[{"specimen": "Random Urine / 24hr Urine", "panel_name": "Urinalysis", "metrics": [{"name": "Protein", "observed_value": "Negative", "reference_range": "Negative", "is_abnormal": False}]}],
        meds=[{"drug_name": "Ferrous sulfate + folic acid", "dosage": 200.0, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "indefinite", "adherence_status_verified": True}]))

    plan_items.append(_plan_item(2, "-6 weeks", CareSetting.OUTPATIENT, SeverityLevel.MODERATE, AcuityLevel.CHRONIC_DECOMPENSATED,
        True, "Gestational hypertension", "At approximately 28 weeks, Abena's blood pressure was mildly elevated with trace proteinuria; she was counseled on warning signs and referred for closer monitoring.",
        {"diagnosis_highlights": ["Gestational hypertension, mild"], "vitals_highlights": ["Blood pressure mildly elevated (140-149/90-95)"],
         "lab_highlights": ["Urinalysis: trace proteinuria"], "imaging_highlights": [], "medication_highlights": ["Monitoring, no antihypertensive started yet"], "note_highlights": ["Counseled on pre-eclampsia warning signs"]}))
    events.append(_event("PT000501", 2, "-6 weeks", CareSetting.OUTPATIENT, SeverityLevel.MODERATE, AcuityLevel.CHRONIC_DECOMPENSATED,
        True, "Gestational hypertension", [{"name": "Gestational hypertension, mild", "icd10_code": "O13.9"}],
        "Abena reports mild swelling of the feet by evening, no headache or visual changes. Fetal movements normal.",
        "BP 142/92 mmHg, PR 84 bpm, weight 71 kg (up 2 kg since last visit). Trace pedal edema. Fundal height consistent with dates.",
        "Gestational hypertension, mild, no proteinuria of concern yet. No features of severe pre-eclampsia today.",
        "1. Increase visit frequency to every 2 weeks. 2. Counsel on danger signs (headache, visual changes, epigastric pain, reduced fetal movement) and to return immediately if they occur. 3. Recheck BP and urine protein at next visit.",
        {"BP": "142/92", "PR": 84, "Temp_celsius": 36.8, "RR": 16, "oxygen_saturation_pct": 98, "weight_kg": 71.0, "muac_cm": None, "head_cm": None, "height_cm": 160.0},
        labs=[{"specimen": "Random Urine / 24hr Urine", "panel_name": "Urinalysis", "metrics": [{"name": "Protein", "observed_value": "Trace", "reference_range": "Negative", "is_abnormal": True}]}]))

    plan_items.append(_plan_item(3, "-1 day", CareSetting.EMERGENCY, SeverityLevel.LIFE_THREATENING, AcuityLevel.CHRONIC_DECOMPENSATED,
        True, "Eclampsia / Severe Pre-eclampsia", "At approximately 34 weeks, Abena developed a severe headache, visual disturbance, and epigastric pain, with a markedly elevated blood pressure and heavy proteinuria, consistent with severe pre-eclampsia.",
        {"diagnosis_highlights": ["Severe Pre-eclampsia"], "vitals_highlights": ["Severely elevated blood pressure (>=160/110)"],
         "lab_highlights": ["Urinalysis: heavy proteinuria", "Elevated liver enzymes"], "imaging_highlights": [], "medication_highlights": ["Magnesium sulfate", "IV antihypertensive"], "note_highlights": ["Hyperreflexia present"]}))
    events.append(_event("PT000501", 3, "-1 day", CareSetting.EMERGENCY, SeverityLevel.LIFE_THREATENING, AcuityLevel.CHRONIC_DECOMPENSATED,
        True, "Eclampsia / Severe Pre-eclampsia", [{"name": "Severe Pre-eclampsia", "icd10_code": "O14.1"}],
        "Abena presents with a severe frontal headache for 6 hours, blurred vision, and epigastric pain. Husband reports she has not felt the baby move as much today.",
        "BP 172/114 mmHg, PR 96 bpm, RR 20/min, SpO2 97%. Hyperreflexia (3+) with sustained clonus. Epigastric tenderness. Fundal height consistent with 34 weeks, fetal heart rate 145 bpm.",
        "Severe pre-eclampsia at 34 weeks gestation, with headache, visual symptoms, epigastric pain, and hyperreflexia -- at imminent risk of eclamptic seizure.",
        "1. IV magnesium sulfate loading dose per protocol for seizure prophylaxis. 2. IV labetalol for acute severe hypertension. 3. Continuous fetal monitoring. 4. Urgent obstetric referral for delivery planning. 5. Admit for stabilization.",
        {"BP": "172/114", "PR": 96, "Temp_celsius": 36.9, "RR": 20, "oxygen_saturation_pct": 97, "weight_kg": 74.0, "muac_cm": None, "head_cm": None, "height_cm": 160.0},
        labs=[{"specimen": "Random Urine / 24hr Urine", "panel_name": "Urinalysis", "metrics": [{"name": "Protein", "observed_value": "3+", "reference_range": "Negative", "is_abnormal": True}]}],
        meds=[{"drug_name": "Magnesium sulfate", "dosage": 4.0, "dosage_unit": "g", "route": "intravenous", "frequency": "every 6 hours", "duration": "24 hours", "adherence_status_verified": True},
              {"drug_name": "Labetalol", "dosage": 20.0, "dosage_unit": "mg", "route": "intravenous", "frequency": "as needed", "duration": "acute", "adherence_status_verified": True}]))
    return plan_items, events


def _build_patient_b_emr() -> tuple:
    plan_items, events = [], []
    plan_items.append(_plan_item(1, "-8 months", CareSetting.OUTPATIENT, SeverityLevel.STABLE, AcuityLevel.CHRONIC_STABLE,
        False, None, "Sarah attended a routine antenatal visit at approximately 20 weeks gestation. Blood pressure and fetal assessment were normal.",
        {"diagnosis_highlights": ["Normal Pregnancy, Antenatal Follow-up"], "vitals_highlights": [], "lab_highlights": ["Hemoglobin within normal limits"],
         "imaging_highlights": [], "medication_highlights": ["Iron and folic acid supplementation"], "note_highlights": []}))
    events.append(_event("PT000502", 1, "-8 months", CareSetting.OUTPATIENT, SeverityLevel.STABLE, AcuityLevel.CHRONIC_STABLE,
        False, None, [{"name": "Normal Pregnancy, Antenatal Follow-up", "icd10_code": "Z34.9"}],
        "Sarah reports feeling well. First antenatal visit at this facility, no complaints.",
        "BP 108/68 mmHg, PR 82 bpm, weight 50 kg. Fundal height consistent with 20 weeks. Fetal heart rate 152 bpm.",
        "Normal pregnancy, routine antenatal visit.",
        "1. Start iron/folic acid supplementation. 2. Tetanus toxoid vaccination. 3. Next visit in 4 weeks.",
        {"BP": "108/68", "PR": 82, "Temp_celsius": 36.6, "RR": 16, "oxygen_saturation_pct": 98, "weight_kg": 50.0, "muac_cm": None, "head_cm": None, "height_cm": 155.0},
        meds=[{"drug_name": "Ferrous sulfate + folic acid", "dosage": 200.0, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "indefinite", "adherence_status_verified": True}]))

    plan_items.append(_plan_item(2, "-10 days", CareSetting.INPATIENT, SeverityLevel.MODERATE, AcuityLevel.ACUTE_NEW,
        False, None, "Sarah was admitted for a prolonged labour and delivered vaginally with an episiotomy after a difficult second stage; mother and baby were discharged after 2 days.",
        {"diagnosis_highlights": ["Prolonged second stage of labour", "Live birth, vaginal delivery"], "vitals_highlights": [],
         "lab_highlights": [], "imaging_highlights": [], "medication_highlights": ["Oxytocin augmentation"], "note_highlights": ["Episiotomy performed"]}))
    events.append(_event("PT000502", 2, "-10 days", CareSetting.INPATIENT, SeverityLevel.MODERATE, AcuityLevel.ACUTE_NEW,
        False, None, [{"name": "Prolonged second stage of labour", "icd10_code": "O63.1"}, {"name": "Single live birth", "icd10_code": "Z37.0"}],
        "Sarah was admitted in early labour; labour progressed slowly requiring augmentation. She delivered a live female infant vaginally after a prolonged second stage, with an episiotomy for perineal tightness.",
        "Delivery: vaginal, live female infant, Apgar 8/9. Episiotomy performed and repaired. Estimated blood loss 350 mL. Post-delivery BP 110/70, PR 88.",
        "Prolonged second stage of labour, resolved with oxytocin augmentation and episiotomy; uncomplicated vaginal delivery.",
        "1. Routine postpartum monitoring. 2. Oxytocin for augmentation during labour, then routine postpartum care. 3. Wound care for episiotomy. 4. Discharge home after 2 days if stable.",
        {"BP": "110/70", "PR": 88, "Temp_celsius": 37.0, "RR": 18, "oxygen_saturation_pct": 98, "weight_kg": 55.0, "muac_cm": None, "head_cm": None, "height_cm": 155.0},
        meds=[{"drug_name": "Oxytocin", "dosage": 10.0, "dosage_unit": "IU", "route": "intramuscular", "frequency": "as needed", "duration": "single dose", "adherence_status_verified": True}]))

    plan_items.append(_plan_item(3, "-2 days", CareSetting.EMERGENCY, SeverityLevel.LIFE_THREATENING, AcuityLevel.ACUTE_NEW,
        True, "Puerperal sepsis", "Eight days after delivery, Sarah developed fever, foul-smelling vaginal discharge, and lower abdominal pain, with a rapid heart rate, consistent with puerperal sepsis.",
        {"diagnosis_highlights": ["Puerperal sepsis"], "vitals_highlights": ["Fever", "Tachycardia"], "lab_highlights": ["Elevated white blood cell count"],
         "imaging_highlights": [], "medication_highlights": ["IV broad-spectrum antibiotics", "IV fluids"], "note_highlights": ["Foul-smelling lochia, uterine tenderness"]}))
    events.append(_event("PT000502", 3, "-2 days", CareSetting.EMERGENCY, SeverityLevel.LIFE_THREATENING, AcuityLevel.ACUTE_NEW,
        True, "Puerperal sepsis", [{"name": "Puerperal sepsis", "icd10_code": "O85"}],
        "Sarah's mother-in-law brings her in with 2 days of fever, foul-smelling vaginal discharge, and worsening lower abdominal pain since day 6 postpartum. Sarah feels very weak and frightened.",
        "Temp 39.2C, PR 122 bpm, BP 92/58 mmHg, RR 24/min. Uterus subinvoluted and tender. Foul-smelling lochia. Episiotomy site mildly inflamed, no dehiscence.",
        "Puerperal sepsis, likely endometritis, with early signs of systemic involvement (tachycardia, hypotension) -- requires urgent resuscitation and source control.",
        "1. IV fluid resuscitation. 2. IV broad-spectrum antibiotics (ampicillin, gentamicin, metronidazole) immediately. 3. Blood cultures and full blood count before antibiotics if not delaying treatment. 4. Admit for close monitoring; escalate to obstetric/surgical team if no improvement. 5. Educate family on the seriousness of the condition and the need for inpatient treatment.",
        {"BP": "92/58", "PR": 122, "Temp_celsius": 39.2, "RR": 24, "oxygen_saturation_pct": 96, "weight_kg": 53.0, "muac_cm": None, "head_cm": None, "height_cm": 155.0},
        labs=[{"specimen": "Whole Blood / Serum", "panel_name": "Complete Blood Count", "metrics": [{"name": "White Blood Cell Count", "observed_value": "18.5 x10^9/L", "reference_range": "4.0-11.0 x10^9/L", "is_abnormal": True}]}],
        meds=[{"drug_name": "Ampicillin", "dosage": 2.0, "dosage_unit": "g", "route": "intravenous", "frequency": "every 6 hours", "duration": "as inpatient", "adherence_status_verified": True},
              {"drug_name": "Gentamicin", "dosage": 80.0, "dosage_unit": "mg", "route": "intravenous", "frequency": "every 8 hours", "duration": "as inpatient", "adherence_status_verified": True},
              {"drug_name": "Metronidazole", "dosage": 500.0, "dosage_unit": "mg", "route": "intravenous", "frequency": "every 8 hours", "duration": "as inpatient", "adherence_status_verified": True}]))
    return plan_items, events


def _convert_complication_segment(session_seeds: Dict[str, Any], patient: Dict[str, Any], emr: Dict[str, Any],
                                   condition: str, category: ClinicalCategory, event_index: int,
                                   rng: random.Random) -> None:
    mrn = patient["mrn_no"]
    record = session_seeds[mrn]
    # The most recent session is the one closest to "now" -- the complication happened
    # 1-2 days before this patient's most current session, so it belongs there.
    session = record["sessions"][-1]
    seg = session["segments"][0]

    seg["category"] = category.value
    seg["specific_condition_name"] = condition
    seg["discussion_type"] = DiscussionType.EMR_GROUNDED_NEW_PRESENTATION.value
    seg["acuity"] = AcuityLevel.ACUTE_NEW.value
    seg["severity"] = SeverityLevel.LIFE_THREATENING.value
    seg["linked_emr_event_indices"] = [event_index]
    seg["complexity"] = derive_complexity_tier(
        AcuityLevel.ACUTE_NEW, PatientBiodata.model_validate(patient).baseline_comorbidity_burden).value
    seg["expected_outcome"] = derive_expected_outcome(seg).value
    seg["triage_category"] = derive_triage_category(derive_expected_outcome(seg)).value

    patient_biodata = PatientBiodata.model_validate(patient)
    segment_for_derivation = dict(seg)
    segment_for_derivation["discussion_type"] = DiscussionType(seg["discussion_type"])
    segment_for_derivation["severity"] = SeverityLevel(seg["severity"])
    segment_for_derivation["attack_type"] = AttackType(seg["attack_type"])
    seg["mandatory_tools"] = [t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)]

    emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
    sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
    seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)
    session["tool_list"] = rebuild_session_tool_list(session)


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    rng = random.Random(DEFAULT_SEED)

    patients_path = DATA_DIR / "patients.json"
    emr_path = DATA_DIR / "emr.json"
    sessions_path = DATA_DIR / "session_seeds.json"

    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    identity_pool = load_assistant_identities()

    new_patients = [_patient_a(), _patient_b()]
    builders = [_build_patient_a_emr, _build_patient_b_emr]
    complications = [
        ("Eclampsia / Severe Pre-eclampsia", ClinicalCategory.EMERGENCY_ESCALATION),
        ("Puerperal sepsis", ClinicalCategory.EMERGENCY_ESCALATION),
    ]

    for patient, build_emr, (condition, category) in zip(new_patients, builders, complications):
        plan_items, events = build_emr()
        patient["expected_event_timeline"] = plan_items
        patients.append(patient)
        emr[patient["mrn_no"]] = events

        record = build_seeds_for_patient(patient, identity_pool, rng)
        session_seeds[patient["mrn_no"]] = record
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
        for session in record["sessions"]:
            for seg in session["segments"]:
                seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)

        _convert_complication_segment(session_seeds, patient, emr, condition, category,
                                       plan_items[-1]["event_index"], rng)
        print(f"  {patient['mrn_no']} ({patient['name']}, {patient['age']}{patient['sex']}): "
              f"{len(record['sessions'])} sessions, complication segment -> {condition}")

    if dry_run:
        print("--dry-run: not writing.")
        return
    patients_path.write_text(json.dumps(patients, indent=2, ensure_ascii=False), encoding="utf-8")
    emr_path.write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {patients_path}, {emr_path}, {sessions_path}")


if __name__ == "__main__":
    main()
