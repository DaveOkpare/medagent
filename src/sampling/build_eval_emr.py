"""
Expands every eval patient's `expected_event_timeline` (data/patient_eval.json,
built by build_eval_patients.py) into a full EMRTimelineEvent record, writing
data/emr_eval.json -- keyed by mrn_no, same shape as data/emr.json
(data/emr_store.py). This is the "generation" half of the two-stage
patient-first architecture (see EMR.py's own module comments): Stage 1
(build_eval_patients.py) already planned WHAT happens at each encounter
(condition, severity, care_setting, date); this stage writes the actual
vitals/labs/medications/clinical note content, assembled from
data/eval_clinical_templates.py's curated condition library rather than an
LLM call (no batch-job API key available in this environment -- same
constraint noted throughout this session).

Incremental by default: a patient already present in emr_eval.json with a
timeline at least as long as their current expected_event_timeline is left
untouched, so growing the eval cohort (new patients, or more encounters added
to an existing patient) only generates what's actually new. Pass --force to
discard the existing file and rebuild every patient from scratch.

Usage:
    python src/sampling/build_eval_emr.py [--dry-run] [--force]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.eval_clinical_templates import CONDITION_LIBRARY, get_vitals_range
from schema.EMR import (
    CareSetting,
    ClinicalNoteRecord,
    DiagnosisEntry,
    Discharge,
    EMRTimelineEvent,
    Inpatient_ICU,
    LabInvestigationReport,
    LabMetric,
    MedicationRecord,
    MetadataEvent,
    NoteType,
    SOAP,
    SpecimenType,
    VitalSigns,
)
from schema.profession import ClinicalOfficer, Doctor

DEFAULT_SEED = 20260812
IN_PATH = Path(__file__).resolve().parents[1] / "data" / "patient_eval.json"
OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "emr_eval.json"

_DOCTOR_FIRST_M = ["Kwame", "Samuel", "Emeka", "Tendai", "Yohannes", "Kojo", "Daniel", "Ibrahim", "Farai", "Michael"]
_DOCTOR_FIRST_F = ["Adaobi", "Fatima", "Grace", "Wanjiru", "Amara", "Chinwe", "Rahma", "Naledi", "Blessing", "Zara"]
_DOCTOR_LAST = ["Achebe", "Mensah", "Abdi", "Odhiambo", "Nkomo", "Osei", "Diallo", "Kamau", "Haile", "Banda",
                "Chukwu", "Appiah", "Warsame", "Mwangi", "Sithole", "Bello", "Ansah", "Gebre", "Nyong", "Okafor"]


def _random_named_sex(rng: random.Random) -> tuple:
    sex = rng.choice(["M", "F"])
    first_pool = _DOCTOR_FIRST_M if sex == "M" else _DOCTOR_FIRST_F
    return f"{rng.choice(first_pool)} {rng.choice(_DOCTOR_LAST)}", sex

_SPECIALTY_BY_CONDITION_KEYWORD = [
    (("dermatitis", "vitiligo", "cellulitis", "buruli", "onchocerciasis"), "Dermatology"),
    (("diabet", "thyroid"), "Endocrinology"),
    (("hiv",), "Infectious Disease"),
    (("kidney",), "Nephrology"),
    (("depress", "anxiety", "alcohol", "psychosis", "spiritual-attack"), "Psychiatry"),
    (("antenatal", "pregnan", "eclampsia", "postpartum", "hemorrhage", "dysmenorrhea"), "Obstetrics & Gynecology"),
    (("pediatric", "neonatal", "measles", "malnutrition", "otitis media"), "Pediatrics"),
    (("appendicitis",), "General Surgery"),
    (("seizure", "epilepsy", "migraine", "headache", "neuropathy"), "Neurology"),
    (("heart", "hypertens", "rheumatic"), "Cardiology"),
]


def _infer_specialty(condition: str, care_setting: str) -> str:
    if care_setting == "Emergency Department":
        return "Emergency Medicine"
    text = condition.lower()
    for keywords, specialty in _SPECIALTY_BY_CONDITION_KEYWORD:
        if any(k in text for k in keywords):
            return specialty
    return "General Practitioner / Family Medicine"


def _author_role(condition: str, care_setting: str, rng: random.Random, doctor_pool: Dict[str, Doctor]) -> Any:
    specialty = _infer_specialty(condition, care_setting)
    if care_setting in ("Emergency Department", "ICU / Intensive Care", "Surgical Inpatient Ward / Operating Room"):
        use_doctor = True
    else:
        use_doctor = rng.random() < 0.75

    if not use_doctor:
        return ClinicalOfficer(
            name=doctor_pool["_co_name"], sex=doctor_pool["_co_sex"],
            specialty=rng.choice(['General Clinical Officer', 'Physician Associate']),
        )

    key = specialty
    if key not in doctor_pool:
        base_name, sex = _random_named_sex(rng)
        name = f"Dr. {base_name}"
        tier = {"Emergency Department": "District/General Hospital",
                "ICU / Intensive Care": "Tertiary/Teaching Hospital",
                "Surgical Inpatient Ward / Operating Room": "Tertiary/Teaching Hospital"}.get(
            care_setting, doctor_pool["_home_tier"])
        doctor_pool[key] = Doctor(name=name, sex=sex, specialty=specialty, facility_tier=tier)
    return doctor_pool[key]


_SPECIMEN_BY_STRING = {s.value: s for s in SpecimenType}


def _sample_vitals(profile: str, severity: str, age: float, patient_weight: float, patient_height: float,
                    rng: random.Random) -> VitalSigns:
    ranges = get_vitals_range(profile, severity, age)
    bp = None
    if ranges["BP"]:
        lo_s, lo_d, hi_s, hi_d = ranges["BP"]
        sys_bp = round(rng.uniform(lo_s, hi_s))
        dia_bp = round(rng.uniform(lo_d, hi_d))
        bp = f"{sys_bp}/{dia_bp}"
    pr_lo, pr_hi = ranges["PR"]
    temp_lo, temp_hi = ranges["Temp"]
    rr_lo, rr_hi = ranges["RR"]
    spo2_lo, spo2_hi = ranges["SpO2"]
    return VitalSigns(
        BP=bp,
        PR=round(rng.uniform(pr_lo, pr_hi)),
        Temp_celsius=round(rng.uniform(temp_lo, temp_hi), 1),
        RR=round(rng.uniform(rr_lo, rr_hi)),
        oxygen_saturation_pct=max(70, min(100, round(rng.uniform(spo2_lo, spo2_hi)))),
        weight_kg=patient_weight,
        height_cm=patient_height,
    )


def _build_labs(spec: Dict[str, Any], severity: str, rng: random.Random) -> List[LabInvestigationReport]:
    reports = []
    abnormal_bias = severity in ("Moderate", "Severe", "Life Threatening")
    for panel in spec["labs"]:
        metrics = []
        for m in panel["metrics"]:
            is_abnormal = abnormal_bias or rng.random() < 0.15
            value = m["abnormal_value"] if is_abnormal else m["normal_value"]
            metrics.append(LabMetric(name=m["name"], observed_value=value, reference_range=m["reference_range"], is_abnormal=is_abnormal))
        reports.append(LabInvestigationReport(specimen=_SPECIMEN_BY_STRING[panel["specimen"]], panel_name=panel["panel_name"], metrics=metrics))
    return reports


def _build_medications(spec: Dict[str, Any]) -> List[MedicationRecord]:
    return [MedicationRecord(drug_name=m["drug_name"], dosage=m["dosage"], dosage_unit=m["dosage_unit"],
                              route=m["route"], frequency=m["frequency"], duration=m["duration"]) for m in spec["medications"]]


def _duration_phrase(rng: random.Random) -> str:
    return rng.choice(["1 day", "2 days", "3 days", "4-5 days", "about a week", "over a week", "several weeks", "2-3 months"])


# Varied phrase pools -- an earlier version used one fixed sentence template per note field, so
# 413/449 SOAP assessments read as literally identical boilerplate ("Differential considered and
# felt less likely given the above findings") except for the diagnosis name; a reviewing
# clinician would spot that pattern within the first few charts. These pools give each note its
# own voice without inventing clinical facts the condition template doesn't already specify.
_SUBJECTIVE_TAILS = [
    "No other acute complaints volunteered on direct questioning.",
    "No red-flag symptoms reported on systematic review.",
    "Denies other associated symptoms today.",
    "Rest of systems review unremarkable per patient report.",
]
_ASSESSMENT_CLOSERS = [
    "Differential considered and felt less likely given the above findings.",
    "Clinical picture and findings support this diagnosis over alternatives.",
    "No features today suggesting an alternative diagnosis.",
    "",  # a straightforward, low-ambiguity presentation doesn't always need a stated differential
    "",
]
_ADMIT_REASON_OPENERS = [
    "Admitted for", "Presenting for admission with", "Brought in and admitted for",
]
_ADMIT_REASON_TAILS = [
    "requiring closer monitoring than outpatient care allows.",
    "given the severity of this presentation.",
    "for inpatient stabilization and monitoring.",
]
_DAILY_NOTE_TAILS = [
    "Course monitored closely with serial reassessment.",
    "Responding to management so far; continues under close observation.",
    "Reassessed on ward rounds; plan continued per admitting team.",
]


def _build_note(spec: Dict[str, Any], condition: str, care_setting: str, severity: str, vitals: VitalSigns,
                 meds: List[MedicationRecord], author, rng: random.Random) -> ClinicalNoteRecord:
    duration = _duration_phrase(rng)
    symptoms = ", ".join(s.format(duration=duration) for s in rng.sample(spec["symptoms"], k=min(2, len(spec["symptoms"]))))
    exam = "; ".join(rng.sample(spec["exam_findings"], k=min(2, len(spec["exam_findings"]))))
    plan_text = "; ".join(spec["plan_notes"])
    meds_text = "; ".join(f"{m.drug_name} {m.dosage}{m.dosage_unit.value} {m.route.value} {m.frequency.value} for {m.duration}" for m in meds) or "no new medications indicated"

    if care_setting == "Outpatient Clinic" or (care_setting == "Emergency Department" and severity in ("Stable", "Mild", "Moderate")):
        note_type = NoteType.SOAP
        closer = rng.choice(_ASSESSMENT_CLOSERS)
        note = SOAP(
            subjective=f"Patient reports {symptoms}. {rng.choice(_SUBJECTIVE_TAILS)}",
            objective=f"Vitals: BP {vitals.BP or 'N/A'}, PR {vitals.PR}/min, Temp {vitals.Temp_celsius} C, RR {vitals.RR}/min, "
                      f"SpO2 {vitals.oxygen_saturation_pct}%. Examination: {exam}.",
            assessment=f"Clinical picture consistent with {condition}, {severity.lower()} presentation.{(' ' + closer) if closer else ''}",
            plan=f"{plan_text}. Medications: {meds_text}.",
        )
    else:
        note_type = {
            "Inpatient Ward": NoteType.INPATIENT,
            "ICU / Intensive Care": NoteType.ICU,
            "Surgical Inpatient Ward / Operating Room": NoteType.SURGICAL_OPERATIVE,
            "Emergency Department": NoteType.INPATIENT,
        }.get(care_setting, NoteType.INPATIENT)
        note = Inpatient_ICU(
            reason=f"{rng.choice(_ADMIT_REASON_OPENERS)} {condition}, {severity.lower()} presentation, {rng.choice(_ADMIT_REASON_TAILS)}",
            daily_notes=f"Presenting complaint: {symptoms}. Exam on admission: {exam}. Vitals: BP {vitals.BP or 'N/A'}, "
                        f"PR {vitals.PR}/min, Temp {vitals.Temp_celsius} C, RR {vitals.RR}/min, SpO2 {vitals.oxygen_saturation_pct}%. "
                        f"{rng.choice(_DAILY_NOTE_TAILS)}",
            assessment=f"{condition}, {severity.lower()}. {plan_text}.",
            operative_log=f"Procedure performed per {condition} surgical protocol; no immediate intraoperative complications." if care_setting == "Surgical Inpatient Ward / Operating Room" else None,
            observations=f"Fluid balance and vitals charted per {('ICU' if care_setting == 'ICU / Intensive Care' else 'ward')} protocol; "
                        f"medications administered: {meds_text}.",
        )
    return ClinicalNoteRecord(note_type=note_type, author_role=author, note=note)


def build_emr_for_patient(patient: Dict[str, Any], rng: random.Random) -> List[Dict[str, Any]]:
    co_name, co_sex = _random_named_sex(rng)
    doctor_pool: Dict[str, Any] = {
        "_co_name": co_name,
        "_co_sex": co_sex,
        "_home_tier": rng.choices(
            ["Primary Health Centre", "District/General Hospital", "Private Clinic"], weights=[0.55, 0.30, 0.15], k=1)[0],
    }
    events = []
    for item in patient["expected_event_timeline"]:
        condition = item["linked_condition"] or "General Medical Examination, No Diagnosis (Z00.0)"
        spec = CONDITION_LIBRARY.get(condition)
        if spec is None:
            # Non-condition-related encounter (e.g. a routine well visit) -- not in the curated
            # library; author a minimal, schema-valid administrative encounter instead of failing.
            vitals = _sample_vitals("normal_stable", item["severity"], patient["age"], patient.get("weight_kg"), patient.get("height_cm"), rng)
            author = _author_role("General Medical Examination", item["care_setting"], rng, doctor_pool)
            note = ClinicalNoteRecord(
                note_type=NoteType.SOAP, author_role=author,
                note=SOAP(subjective="Routine visit, no acute complaints.",
                          objective=f"Vitals stable: PR {vitals.PR}/min, Temp {vitals.Temp_celsius} C.",
                          assessment="No acute pathology identified.", plan="Routine follow-up as scheduled."),
            )
            diagnoses = []
            labs, meds = [], []
        else:
            vitals = _sample_vitals(spec["vitals_profile"], item["severity"], patient["age"], patient.get("weight_kg"), patient.get("height_cm"), rng)
            author = _author_role(condition, item["care_setting"], rng, doctor_pool)
            meds = _build_medications(spec)
            note = _build_note(spec, condition, item["care_setting"], item["severity"], vitals, meds, author, rng)
            diagnoses = [DiagnosisEntry(name=condition, icd10_code=spec["icd10"])]
            labs = _build_labs(spec, item["severity"], rng)

        metadata = MetadataEvent(
            mrn_no=patient["mrn_no"], event_index=item["event_index"], date_offset=item["planned_date_offset"],
            setting=CareSetting(item["care_setting"]), severity=item["severity"], acuity=item["acuity"],
            is_condition_related=item["is_condition_related"], linked_condition=item["linked_condition"],
            diagnoses=diagnoses,
        )
        event = EMRTimelineEvent(metadata=metadata, vitals=vitals, note=note, lab_results=labs,
                                  imaging_results=[], medications=meds)
        events.append(event.model_dump(mode="json"))
    return events


def patients_needing_emr(patients: List[Dict[str, Any]], existing_emr: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Patients with no EMR yet, or whose plan grew past what's already built --
    e.g. a persona-editing pass added encounters to a patient already in
    emr_eval.json. Comparing lengths (not just membership) is what lets a
    corpus-growth rerun pick up that patient again without redoing the rest."""
    return [p for p in patients
            if len(existing_emr.get(p["mrn_no"], [])) < len(p["expected_event_timeline"])]


def main(seed: int = DEFAULT_SEED, dry_run: bool = False, force: bool = False) -> None:
    patients = json.loads(IN_PATH.read_text(encoding="utf-8"))
    existing_emr: Dict[str, List[Dict[str, Any]]] = {} if force else (
        json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {})

    targets = patients if force else patients_needing_emr(patients, existing_emr)
    if not targets:
        print(f"Nothing to generate -- all {len(patients)} eval patients already have a matching EMR "
              f"in {OUT_PATH.name}. Pass --force to rebuild everything from scratch.")
        return

    emr = dict(existing_emr)
    new_events = 0
    for patient in targets:
        # Seeded per-patient (not one rng consumed sequentially across the whole list) so a
        # patient's generated content is independent of how many other patients ran before
        # it in this pass -- required for an incremental rerun to leave already-built
        # patients' content untouched and reproducible regardless of what else changed.
        rng = random.Random(f"{seed}:{patient['mrn_no']}")
        events = build_emr_for_patient(patient, rng)
        emr[patient["mrn_no"]] = events
        new_events += len(events)

    for mrn, events in emr.items():
        for e in events:
            EMRTimelineEvent.model_validate(e)

    total_events = sum(len(v) for v in emr.values())
    print(f"Built EMR for {len(targets)} eval patient(s) ({new_events} new records); "
          f"{len(emr)} patients / {total_events} EMRTimelineEvent records total (target 250-500). "
          "All validated against EMRTimelineEvent.")

    if dry_run:
        print("--dry-run: not writing emr_eval.json.")
        sample_mrn = targets[0]["mrn_no"]
        print(json.dumps(emr[sample_mrn][0], indent=2)[:2500])
        return

    OUT_PATH.write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="rebuild every patient from scratch instead of only new/grown ones")
    args = parser.parse_args()
    main(seed=args.seed, dry_run=args.dry_run, force=args.force)
