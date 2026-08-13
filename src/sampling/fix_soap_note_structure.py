"""
Fixes data/emr.json's SOAP-note structural problems found by
audit_emr_content.py's note_shape check (168 "Outpatient SOAP Note" encounters
whose note.note is missing one or more of subjective/objective/assessment/plan,
or is shaped as an Inpatient_ICU body entirely) -- real content-quality issues a
validating clinician would immediately notice, not false positives.

Three distinct sub-bugs, each requiring a different mechanical/manual fix:

1. Plan bled into assessment (147 records) -- the model wrote the whole note as
   one continuous "...clinical reasoning... Plan: <management plan>" block and
   only `assessment` got populated; `plan` is empty. Auto-fixed by splitting
   `assessment` at the first "plan:"/"plan focuses on"/"plan includes" marker.
   Verified on all 147 before writing: every split leaves a >=10-char
   assessment and >=5-char plan (no degenerate splits).

2. Subjective bled into objective, alongside a redundant/placeholder plan
   mention (13 records) -- same root cause, but the model's continuous block
   put "...exam findings... Subjective: <history>... Plan: <either the real
   plan, or a placeholder 'see assessment'>" all inside `objective`, while
   `assessment` separately carries its own (sometimes redundant, sometimes the
   only) "Plan:"-marked content. Handled by _fix_cross_field_bleed, verified
   record-by-record (see git history / PR description for the full audit
   trail) before being hardcoded as _CROSS_FIELD_OVERRIDES below -- not a
   generic algorithm run blind, because the redundant-vs-real-plan judgment
   call differs per record (whichever plan mention is more detailed wins; a
   bare "(see assessment)"/"See above" placeholder is discarded).

3. Wrong shape entirely (8 records: 7 + PT000146#17 handled inline) -- note_type
   says "Outpatient SOAP Note" but note.note validated as the Inpatient_ICU
   Union member (reason/daily_notes/assessment/operative_log/observations),
   sometimes fully empty (PT000192#4). Confirmed via each record's surrounding
   timeline that none of these are actually the ED-trigger half of a genuine
   escalation pair that would justify staying in this shape under a different
   note_type (see EMR_ENCOUNTER_NOTE_PROMPT Requirement 1 in prompts.py) --
   4 of the 7 (PT000054/PT000194/PT000278/PT000457) ARE the trigger visit of a
   real ED -> Inpatient Ward pair (same linked_condition, next event_index),
   which per that same Requirement 1 means they correctly stay
   "Outpatient SOAP Note" -- their CONTENT still needed reshaping into proper
   SOAP fields, not their note_type. The other 3 (PT000118/PT000192/PT000220)
   aren't part of any admission pair at all. Every one of the 8 is hand-authored
   into _WRONG_SHAPE_OVERRIDES below, using the record's own existing content
   (redistributed, not invented) except PT000192#4, which was fully empty and
   is authored from its EncounterPlanItem.key_highlights/encounter_summary --
   which also required adding medications/lab_results the empty note had
   dropped entirely (key_highlights explicitly calls for starting
   guideline-directed HF therapy and BNP/renal labs; encounter_summary states
   "He was started on additional medication").

Usage:
    python src/sampling/fix_soap_note_structure.py [--dry-run]
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.emr_store import load_emr, save_emr
from schema.EMR import EMRTimelineEvent

_PLAN_RE = re.compile(r'\bplan\b\s*(?::|focuses on|includes)\s*', re.IGNORECASE)


def split_plan_from_assessment(assessment: str) -> Optional[Tuple[str, str]]:
    m = _PLAN_RE.search(assessment)
    if not m:
        return None
    new_assessment, plan = assessment[:m.start()].rstrip(), assessment[m.end():].strip()
    if len(new_assessment) < 10 or len(plan) < 5:
        return None
    return new_assessment, plan


# --------------------------------------------------------------------------
# Bug 2: subjective bled into objective, alongside a redundant/placeholder
# "Plan:" mention -- see module docstring. Hand-verified per record (printed
# and read in full before this dict was written); values are the corrected
# note.note bodies verbatim.
# --------------------------------------------------------------------------
_CROSS_FIELD_OVERRIDES: Dict[Tuple[str, int], Dict[str, str]] = {
    ("PT000013", 6): {
        "subjective": "Sipho reports that his routine blood work showed a slight drop in kidney function. He is concerned that his HIV medicines might be harming his kidneys and asks if they should be changed. He denies new urinary symptoms, hematuria, flank pain, or changes in urine output. He reports good adherence to his ART and lisinopril, and no recent sick contacts or NSAID use.",
        "objective": "Vitals: BP 138/86 mmHg, HR 78 bpm, RR 16 breaths/min, Temp 36.8 °C, SpO2 98% on room air, Weight 68 kg, Height 175 cm. General: alert, oriented, no acute distress. Cardiovascular: regular rhythm, no murmurs. Respiratory: clear bilaterally. Abdomen: soft, non‑tender, no organomegaly. Extremities: 1+ pitting edema to mid‑calf bilaterally. No rashes or skin lesions. Labs (see above) show reduced eGFR and proteinuria.",
        "assessment": "Sipho has chronic kidney disease, now stage 3 (eGFR ~45). Serum creatinine is mildly elevated and there is 1+ proteinuria, consistent with his known CKD. Blood pressure is mildly elevated (138/86 mmHg) but there are no signs of rapidly progressive disease. HIV remains well controlled on his current antiretroviral regimen; no evidence of drug‑induced nephrotoxicity at this time. Mild bilateral pedal edema (1+) noted, likely related to fluid retention from CKD.",
        "plan": "• Continue lisinopril 10 mg PO daily for renoprotection and BP control.\n      • Continue current ART (tenofovir, lamivudine, efavirenz) – no change indicated at present.\n      • Counsel on low‑sodium diet (<2 g Na/day), adequate but not excessive fluid intake (~1.5‑2 L/day), and avoidance of nephrotoxic agents (NSAIDs, herbal supplements).\n      • Reinforce adherence, address his concern that ART may be causing kidney disease, explain tenofovir’s renal monitoring protocol and that current labs do not mandate a switch.\n      • Schedule repeat renal panel and urinalysis in 3 months; earlier if symptoms develop.\n      • Blood pressure home monitoring, target <130/80 mmHg.\n      • Refer to nephrology for baseline assessment and future CKD management plan.\n      • Follow‑up HIV clinic appointment in 3 months for routine viral load/CD4 check.\n      • Provide educational pamphlet in Zulu on CKD and fluid/salt restriction.\n      • Document next outpatient visit in 3 months.",
    },
    ("PT000048", 9): {
        "subjective": "The patient reports feeling well, with normal energy levels and no cold intolerance. No recent weight change, hair loss, or constipation. She adheres to levothyroxine daily and has not missed doses. No new medications or supplements started. Works full‑time as a nurse without functional limitations.",
        "objective": "Vitals: BP 118/76 mmHg, HR 72 bpm, RR 14 breaths/min, Temp 36.8 °C, SpO2 99% on room air, weight 68.0 kg, height 165 cm. General: well‑appearing, no acute distress. HEENT: normocephalic, atraumatic; thyroid non‑palpable, no nodules. Cardiovascular: regular rate and rhythm, no murmurs. Pulmonary: clear to auscultation bilaterally. Abdomen: soft, non‑tender, no organomegaly. No peripheral edema.",
        "assessment": "The patient’s hypothyroidism remains well controlled on her current levothyroxine regimen. Thyroid function tests (TSH 2.1 mIU/L, Free T4 1.2 ng/dL) are within target ranges. No new signs or symptoms of under‑ or over‑replacement are reported.",
        "plan": "- Continue levothyroxine 75 mcg orally once daily.\n- Repeat thyroid function testing in 6 months.\n- Reinforce adherence, take medication on empty stomach with water, and avoid concomitant calcium or iron supplements within 4 h.\n- Encourage routine follow‑up and to report any fatigue, weight changes, heat/cold intolerance, palpitations, or menstrual irregularities.\n- Lifestyle counseling: balanced diet, regular exercise, and adequate sleep.",
    },
    ("PT000111", 8): {
        "subjective": "Samuel reports that his vision has not deteriorated further and feels relieved. He denies eye pain, redness, photophobia, or new floaters. He confirms using eye drops as instructed; wife assists with administration and monitors adherence.",
        "objective": "Vitals: BP 132/78 mmHg, PR 78 bpm, RR 16 breaths/min, Temp 36.8 °C, O2 sat 98% RA, weight 78 kg, height 170 cm. External eye exam: lids, lashes, conjunctiva clear; no injection. Visual acuity unchanged from prior visit (right 20/60, left 20/80). Intraocular pressure measured by Goldmann applanation tonometry: right 14 mmHg, left 13 mmHg (target ≤21 mmHg). Fundus: optic discs with cup‑to‑disc ratio stable, no new hemorrhages. Visual field testing: no progression compared with last baseline.",
        "assessment": "Bilateral primary open-angle glaucoma remains stable with intraocular pressures well controlled on current topical regimen. No new visual field defects or optic nerve changes noted. Patient reports no ocular discomfort, redness, or new visual symptoms since the last visit.",
        "plan": "Continue latanoprost once nightly and timolol twice daily. Reinforce proper drop technique and adherence. Schedule repeat intraocular pressure measurement and visual field testing in 6 months. Provide low‑vision support resources and encourage wife to assist with medication administration. Discuss cost‑effective sourcing of eye drops given lack of insurance. Return sooner if any eye pain, redness, sudden vision change, or difficulty with drop administration.",
    },
    ("PT000132", 11): {
        "subjective": "Grandson reports that Oumar feels well, has returned to his usual routine after recovering from a recent respiratory infection (cough resolved). No new chest symptoms, no weight loss, no heat intolerance, no tremor, no increased bowel movements. He feels that his energy is stable and he is able to walk around the house with his stick. No new falls.",
        "objective": "Vitals: BP 130/78 mmHg, PR 78 bpm, RR 16 breaths/min, Temp 36.7°C, SpO2 96% on room air. Weight 58 kg, Height 165 cm, MUAC 24 cm. General: alert, oriented, no acute distress. HEENT: thyroid not palpable, no lid lag. Cardiovascular: regular rate and rhythm, no murmurs. Respiratory: clear bilaterally, no wheezes. Abdomen: soft, non‑tender. Musculoskeletal: mild kyphosis, no tenderness over spine, walking stick used for ambulation. Skin: intact, no lesions.",
        "assessment": "Hyperthyroidism remains well controlled on current methimazole dose; TSH is suppressed to therapeutic target and free T4 is within normal range. No clinical signs of overt thyrotoxicosis (no palpitations, tremor, heat intolerance). Osteoporosis remains stable with no new fractures, and calcium/vitamin D supplementation is continued. Cardiovascular status is stable; heart rate is within normal limits for age.",
        "plan": "Continue methimazole 10 mg PO daily and propranolol 20 mg PO PRN for any occasional palpitations or tremor. Repeat thyroid function tests in 6 months. Maintain calcium carbonate 500 mg PO twice daily and vitamin D3 800 IU PO daily. Reinforce fall‑prevention measures and continued use of walking stick. No new imaging indicated at this visit.",
    },
    ("PT000163", 1): {
        "subjective": "Ryan reports a 2‑year history of persistent low back pain that started during his long‑haul driving career. Pain is described as a constant dull ache, 4–5/10 on a visual analog scale, worsened by prolonged sitting and irregular sleep, and partially relieved by rest, over‑the‑counter analgesics, and occasional stretching. He denies radiating pain, numbness, weakness, bowel or bladder changes, fever, weight loss, or recent trauma. He appears visibly anxious about impact on his ability to continue working as a driver.",
        "objective": "Vitals: BP 145/90 mmHg, PR 78 bpm, RR 16 breaths/min, Temp 36.8 °C, SpO2 98% on room air. Weight 110 kg, Height 180 cm, MUAC 35 cm. Physical exam: alert, well‑appearing male. Inspection of lumbar spine reveals normal alignment, no deformity, no swelling. Palpation reveals tenderness over the paraspinal muscles bilaterally. Range of motion limited by pain, especially forward flexion; extension mildly limited. Neurological exam: strength 5/5 in lower extremities, normal sensation to light touch, deep tendon reflexes 2+ symmetric, negative straight‑leg raise. No signs of spinal cord compression, no rectal tone abnormality. Abdomen soft, non‑tender.",
        "assessment": "Chronic mechanical low back pain, likely secondary to prolonged sitting and irregular sleep while long‑haul driving. No red‑flag features are present: no neurological deficit, no bowel or bladder dysfunction, no fever or weight loss, and straight‑leg raise negative. The pain is described as a dull, achy pressure localized to the lumbar region, worsening after long drives and improving with rest and mild activity. Assessment aligns with ICD‑10 M54.5.",
        "plan": "- Analgesia: paracetamol 1 g orally every 6 hours PRN; ibuprofen 400 mg orally three times daily with food.\n- Muscle relaxant: cyclobenzaprine 5 mg orally at bedtime PRN for muscle spasm.\n- Non‑pharmacologic: education on lumbar ergonomics, regular stretching, core strengthening exercises, and sleep hygiene; refer to physiotherapy for tailored exercise program.\n- Counsel patient on signs that would warrant imaging (e.g., new neurological deficits, bowel/bladder dysfunction, worsening pain unresponsive to meds) and advise to return promptly if they occur.\n- Follow‑up in 4‑6 weeks to reassess pain control and functional status.\n\nImaging: No lumbar spine radiography or MRI ordered at this visit as red‑flag features are absent.",
    },
    ("PT000200", 15): {
        "subjective": "Weldu states he feels “fine,” no headaches, no dizziness, no chest pain, no shortness of breath. He reports occasional tingling in feet (stable). He is anxious about the regional security situation but says his health is “steady.” Wife present, confirms medication adherence.",
        "objective": "Vital signs: BP 148/88 mmHg, PR 78 bpm, RR 16 breaths/min, Temp 36.8°C, SpO2 98% on room air, weight 95 kg, height 170 cm, BMI ≈33 kg/m². General: well‑appearing, alert, oriented, uses a walking cane. HEENT: no papilledema, no visual changes. Cardiovascular: regular rate and rhythm, no murmurs. Pulmonary: clear to auscultation bilaterally. Abdomen: soft, non‑tender, no hepatosplenomegaly. Extremities: no edema, peripheral pulses 2+; foot exam as above. No acute distress.",
        "assessment": "Weldu Tesfamichael presents for a routine chronic disease follow‑up. Blood pressure remains mildly elevated (148/88 mmHg) – near‑goal for his hypertensive‑diabetic status but still above the target (<130/80). Glycemic control (HbA1c 7.5 %) and lipid profile (LDL 110 mg/dL) are stable, though not yet at optimal levels. No new symptoms of headache, visual changes, chest pain, dyspnea, peripheral edema, or hypoglycemia. Peripheral neuropathy from diabetes remains unchanged; foot exam shows intact sensation to monofilament with mild distal tingling. His obesity (weight 95 kg, height 170 cm, BMI ≈33 kg/m²) persists. Overall functional status is stable with his cane, and he reports continued anxiety about regional instability, but feels reassured by his stable health parameters.",
        "plan": "• Continue amlodipine 5 mg PO daily; if BP remains >140/85 at the next visit, consider increasing to 10 mg or adding a low‑dose ACE‑inhibitor (e.g., lisinopril 10 mg daily). • Continue metformin 500 mg PO BID; encourage adherence and review diet. • Continue atorvastatin 20 mg PO nightly; repeat lipid panel in 6 months. • Lifestyle counseling: low‑salt diet, regular moderate walking with cane, weight‑management support; consider referral to community nutritionist for affordable diet options (patient uninsured). • Home BP monitoring: record three readings each morning and evening; bring log to next visit. • Return in 3 months for routine labs and BP check; earlier if symptomatic (headache, visual changes, chest pain, syncope, or worsening neuropathy).\n\nPatient expressed understanding and agreed to the plan; wife present and will assist with medication administration and BP log.",
    },
    ("PT000278", 6): {
        "subjective": "The patient reports feeling well overall. She notes that taking more frequent breaks and opening windows in her workshop have helped her breathing. She denies increased cough, sputum, chest pain, palpitations, leg swelling, or recent infections. Husband present and supportive. Assessment of symptom control and inhaler technique performed.",
        "objective": "Vitals: BP 118/72 mmHg, PR 84/min (irregularly irregular), RR 18/min, Temp 36.8°C, SpO2 94% on room air, weight 68 kg, height 162 cm. General: alert, oriented, in no acute distress. HEENT: normocephalic, mucous membranes moist. Lungs: mild expiratory wheeze bilaterally, no crackles, good air entry. Cardiovascular: irregular rhythm consistent with known AF, rate controlled, no murmurs, no peripheral edema. Abdomen: soft, non‑tender, no hepatomegaly. Extremities: no clubbing, cyanosis, or edema. Inhaler technique demonstrated correctly.",
        "assessment": "The patient has stable COPD with good symptom control; inhaler technique is satisfactory. Chronic heart failure remains compensated (BNP mildly elevated but stable) and atrial fibrillation is rate‑controlled. No new edema, chest pain, or worsening dyspnea reported.",
        "plan": "- Continue current inhaled budesonide/formoterol 160/4.5 mcg, 2 puffs BID.\n- Continue heart‑failure regimen: lisinopril 10 mg daily, furosemide 20 mg daily.\n- Continue anticoagulation with apixaban 5 mg BID.\n- Reinforce proper inhaler technique at each visit.\n- Advise patient and husband to maintain frequent breaks and improve workshop ventilation.\n- Review weight and symptom diary weekly; return sooner if increased dyspnea, leg swelling, or palpitations.\n- Repeat CBC, CMP, and BNP in 3 months; follow‑up in 6 months.\n- Education provided to husband on medication adherence and warning signs.",
    },
    ("PT000281", 8): {
        "subjective": "The patient states she feels well, has no eye pain, redness, halos, or blurred vision. She completed a short course of antibiotics for a urinary tract infection 2 weeks ago with full resolution. She confirms using latanoprost once nightly without missed doses. No systemic symptoms reported.",
        "objective": "Vitals: BP 118/76 mmHg, PR 78 bpm, Temp 36.8 °C, RR 14 breaths/min, SpO2 98% on room air. Weight 62 kg, Height 165 cm. Visual acuity 20/20 OU, pupils equal and reactive. Slit‑lamp exam: conjunctiva clear, cornea clear, anterior chamber deep. IOP: Right 16 mmHg, Left 15 mmHg (Goldmann). Optic discs: pink with cup‑to‑disc ratio 0.4 OU, no new nerve fiber layer loss. Fundus: normal macula, vessels. No signs of infection or inflammation.",
        "assessment": "Bilateral primary open-angle glaucoma remains stable on current latanoprost therapy. Intraocular pressures are well within target (<21 mmHg) and the patient reports perfect adherence to the drop regimen. No new visual symptoms or ocular discomfort noted.",
        "plan": "Continue latanoprost 0.005% ophthalmic solution, one drop each eye at bedtime indefinitely. Reinforce proper administration technique and adherence. Schedule routine follow‑up in 6 months with repeat IOP measurement and visual field testing. Advise patient to report any new eye pain, sudden vision change, or medication side effects such as ocular redness or hyperemia. No additional labs or imaging required at this visit.",
    },
    ("PT000314", 14): {
        "subjective": "Patient reports that his knee stiffness and occasional ache have not changed since the last visit. He uses his walking stick without difficulty and feels his blood pressure is “fine” – no headaches or dizziness. No new urinary symptoms, no fever, no chest pain. He understands medication regimen and says he takes pills daily; his wife helps with reminders.",
        "objective": "Vitals: BP 132/78 mmHg, PR 78 bpm, RR 16/min, Temp 36.8 °C, O2 sat 98% RA. Weight 102 kg, Height 168 cm (BMI 36.1 kg/m²). General: well‑appearing, cooperative, uses walking stick. Musculoskeletal: bilateral knee crepitus, mild joint line tenderness, range of motion limited by pain but no swelling. Gait stable with assistive device. Cardiovascular: regular rhythm, no murmurs. Respiratory: clear bilaterally. Abdomen: soft, non‑tender. Back: no paraspinal muscle spasm, no radiculopathy signs. No lower extremity edema.",
        "assessment": "The patient is a 63‑year‑old man with known osteoarthritis of the knees, essential hypertension, chronic low back pain and obesity. All four conditions remain stable. Knee pain is mild, intermittent and well‑controlled with occasional paracetamol and topical diclofenac. Blood pressure is within target range on current amlodipine. Back pain is unchanged, no red‑flag symptoms. Weight remains elevated with BMI in the obese range.",
        "plan": "Continue current medications (amlodipine 5 mg daily, paracetamol 500 mg PRN, diclofenac gel 1 g twice daily). Reinforce weight‑loss counseling, low‑salt diet, and regular low‑impact exercise (walking with stick). No new imaging required at this visit; repeat knee X‑ray only if pain worsens or functional decline occurs. Labs (BMP and lipid panel) are within normal limits; repeat annually. Follow‑up in 6 months or sooner if symptoms change.",
    },
    ("PT000342", 4): {
        "subjective": "The patient reports feeling generally well, with occasional increased thirst and polyuria. He checks his glucose at home twice daily; recent fasting values have ranged 130‑170 mg/dL. He worries about future complications such as eye disease, kidney problems, and heart disease, and asks about what steps he can take now. Review of home glucose monitoring log and dietary adherence performed; patient demonstrates good understanding of diet but struggles with consistent exercise.",
        "objective": "Vitals: BP 138/85 mmHg, HR 78 bpm, RR 16 breaths/min, Temp 36.8 °C, SpO2 98% on room air. Weight 95 kg, Height 175 cm, BMI 31 kg/m² (obese). General: alert, oriented, no acute distress. HEENT: normocephalic, pupils equal/reactive, fundoscopic exam deferred (to be scheduled). Cardiovascular: regular rate and rhythm, no murmurs. Respiratory: clear bilaterally. Abdomen: soft, non‑tender, no hepatosplenomegaly. Extremities: no edema, peripheral pulses present, feet without ulcers. No signs of infection.",
        "assessment": "The patient has Type 2 Diabetes Mellitus with suboptimal glycaemic control (HbA1c 8.2%). Essential hypertension remains well controlled on current lisinopril therapy. No acute complications are evident on exam. The patient expresses considerable anxiety regarding long‑term micro‑ and macrovascular complications.",
        "plan": "Continue Metformin 500 mg BID; consider uptitration to 850 mg BID if fasting glucose remains >130 mg/dL on repeat labs. Continue Lisinopril 20 mg daily. Reinforce low‑salt, low‑carbohydrate diet, weight‑bearing exercise 150 min/week, and regular home glucose monitoring (target fasting 80‑130 mg/dL, post‑prandial <180 mg/dL). Order repeat fasting glucose and HbA1c in 3 months. Provide diabetes education handout and schedule referral to diabetes self‑management program. Counsel patient on signs of hypoglycaemia and retinopathy; arrange ophthalmology screening within the next year. Return visit in 3 months or sooner if symptoms worsen.",
    },
    ("PT000367", 12): {
        "subjective": "Mother reports a 3‑day history of mild cough, nasal congestion, and low‑grade fever (max 37.9°C). No dyspnea, chest pain, ear pain, or vomiting. She notes Tolosa is slightly less active but still eating and drinking. She is aware that fever can trigger seizures and has been careful with his anti‑seizure medication.",
        "objective": "Vitals: Temp 37.8°C, BP 118/76 mmHg, PR 88 bpm, RR 16/min, SpO2 98% on room air. Weight 68 kg, Height 170 cm. General: alert, oriented, appears his usual self; no acute distress. HEENT: mild erythema of nasal mucosa, clear nasal discharge, oropharynx mildly erythematous without exudate. Lungs: clear to auscultation bilaterally, no wheezes or crackles. Cardiovascular: regular rate and rhythm, no murmurs. Neuro: baseline tone and strength consistent with cerebral palsy; seizure focus unchanged.",
        "assessment": "Tolosa’s cough, nasal congestion and low‑grade fever are most consistent with a viral upper respiratory tract infection. No signs of bacterial pneumonia or sinusitis are present. Because fever can lower his seizure threshold, we reinforced seizure‑precaution advice. His chronic epilepsy remains well controlled on valproic acid.",
        "plan": "Symptomatic care with paracetamol for fever or discomfort, saline nasal spray, increased fluid intake, and rest. Continue valproic acid as prescribed. Educate caregivers on red‑flag symptoms (temperature >39°C, difficulty breathing, worsening cough, new wheeze, seizure increase) and advise return if not improved in 5‑7 days or any red‑flag appears.",
    },
    ("PT000371", 3): {
        "subjective": "Esther accompanied by her parents for routine annual surveillance. She reports feeling well, no new complaints of fatigue, weight change, visual changes, chest pain, palpitations, or dyspnea. She enjoys her work at the bakery and denies recent illness.",
        "objective": "Vitals: BP 118/72 mmHg, PR 78 bpm, RR 14 breaths/min, Temp 36.8 °C, SpO2 98% on room air, Weight 55 kg, Height 150 cm, BMI 24.4 kg/m². General: alert, cooperative, well‑nourished, no distress. HEENT: normocephalic, atraumatic, sclera non‑icteric, oropharynx clear. Neck: supple, no thyromegaly. Cardiovascular: regular rate and rhythm, no murmurs, normal S1/S2. Respiratory: clear breath sounds bilaterally. Abdomen: soft, non‑tender, no organomegaly. Extremities: no edema, full range of motion. Neurologic: grossly intact, normal gait. Developmental/functional review: appropriate for age and baseline; independent in activities of daily living with minimal assistance; maintains part‑time bakery employment.",
        "assessment": "Esther Muthoni is a 40‑year‑old woman with Down syndrome who presents for her routine annual health surveillance. Physical examination and all screening investigations—including thyroid function, cardiac echocardiography, and routine blood work—are within normal limits. No new health concerns are identified; she remains stable and functional in her supported employment role.\n\nKey points: Down syndrome (stable), normal thyroid panel, normal echocardiogram, normal CBC, growth parameters appropriate for adult with Down syndrome. Reviewed developmental milestones and functional status.",
        "plan": "Continue current health maintenance schedule. Repeat thyroid function testing and CBC in 12 months, schedule ophthalmology review in 12 months, and repeat echocardiogram in 2 years or sooner if any cardiac symptoms develop. Encourage regular physical activity, balanced diet, and attendance at supported employment. Follow‑up in the outpatient clinic in one year or sooner if any new symptoms arise.",
    },
    ("PT000475", 14): {
        "subjective": "The patient reports that his shortness of breath has improved with the cooler weather. He notes less swelling in his legs and can walk around the house without stopping. He denies chest pain, orthopnea, paroxysmal nocturnal dyspnea, palpitations, or recent weight gain. He confirms taking all prescribed medicines daily.",
        "objective": "Vital signs: BP 135/80 mmHg, HR 78 bpm, RR 16 breaths/min, Temp 36.8 °C, SpO2 96% RA, Weight 75 kg (down 1 kg since last visit). General: alert, oriented, appears more at ease. HEENT: normal. Cardiovascular: regular rate/rhythm, S1 S2 audible, no S3, no murmurs. No jugular venous distension. Pulmonary: clear to auscultation bilaterally, occasional fine crackles at bases. Abdomen: soft, non‑tender, no hepatomegaly. Extremities: 1+ pitting edema bilaterally at ankles, no cyanosis. No ascites.",
        "assessment": "The patient has chronic heart failure, now class II (NYHA) with mild dyspnea on exertion and residual 1+ ankle edema but overall compensated. Laboratory data show mildly elevated NT‑proBNP consistent with chronic compensated HF. Renal function remains reduced (CKD stage 3b) but stable on current diuretic and ACE‑inhibitor regimen. No evidence of acute decompensation.",
        "plan": "Continue guideline‑directed medical therapy: furosemide 40 mg PO daily, lisinopril 10 mg PO daily, carvedilol 6.25 mg PO BID, spironolactone 25 mg PO daily. Reinforce low‑sodium diet (<2 g/day) and fluid restriction (~2 L/day). Advise daily weight monitoring; a gain >2 kg in 3 days should prompt call. Schedule repeat labs (BMP, NT‑proBNP) in 3 months. Follow‑up in clinic in 3 months for reassessment of functional class and fluid status. Provide education on warning signs (increased dyspnea, orthopnea, rapid weight gain, chest pain). No medication changes at this visit as symptoms have improved with cooler weather.",
    },
}

# --------------------------------------------------------------------------
# One-off: PT000146#17's objective was empty; the exam-findings paragraph was
# the third paragraph of `assessment` instead (see module docstring bug 1
# variant). Its middle paragraph duplicates what `subjective` already covers,
# so it's dropped rather than kept as a third, redundant assessment paragraph.
# --------------------------------------------------------------------------
_OBJECTIVE_ONLY_OVERRIDES: Dict[Tuple[str, int], Dict[str, str]] = {
    ("PT000146", 17): {
        "objective": "Vital signs: BP 138/84 mmHg, pulse 78/min regular, respirations 16/min, temperature 36.7 °C, SpO2 97% on room air. Weight 95 kg, height 165 cm (BMI 34.9). Full seated and standing range of motion of both knees with mild crepitus but no effusion. Gait steady with a walking stick. Heart sounds normal, lungs clear. Abdomen soft, non‑tender. Musculoskeletal exam of the lumbar spine shows no new tenderness.",
        "assessment": "1. Osteoarthritis of knee, stable with no current flare. 2. Essential hypertension, controlled on current therapy. 3. Chronic low back pain, stable. 4. Obesity, unchanged.",
    },
}

# --------------------------------------------------------------------------
# Bug 3: note_type "Outpatient SOAP Note" but note.note validated as the
# Inpatient_ICU shape -- see module docstring for which of these 7 are the
# genuine ED-trigger half of an escalation pair (content reshaped, note_type
# correctly unchanged) vs. standalone outpatient encounters (also just
# reshaped -- none needed a note_type change once their actual admission
# status was checked against the surrounding timeline).
# --------------------------------------------------------------------------
_WRONG_SHAPE_OVERRIDES: Dict[Tuple[str, int], Dict[str, str]] = {
    ("PT000054", 12): {
        "subjective": "Presented with a 24‑hour history of high‑grade fever and persistent vomiting on a background of known CKD and HIV on ART. Reports no urine output for several hours prior to arrival. Denies chest pain, dysuria, or recent NSAID use.",
        "objective": "Initial fluid balance: 1 L NS bolus administered, urine output <0.2 mL/kg/hr. Vital signs tracked hourly (see vitals section). Repeat electrolytes ordered q6h. Labs show acute kidney injury superimposed on known CKD, hyperkalemia, and metabolic acidosis. No evidence of urinary tract obstruction on imaging.",
        "assessment": "Acute kidney injury superimposed on chronic kidney disease, most likely precipitated by volume depletion from a 24‑hour history of high‑grade fever and persistent vomiting. Hyperkalemia and metabolic acidosis present, requiring urgent correction. No evidence of urinary tract obstruction on imaging.",
        "plan": "Continue antiretroviral therapy; hold ACE‑inhibitor pending potassium level. Admit for aggressive fluid resuscitation, electrolyte management and possible renal replacement therapy if refractory.",
    },
    ("PT000118", 4): {
        "subjective": "Mr. Mensah reports a modest increase in exertional dyspnea over the past week and new mild bilateral lower‑extremity edema. Denies orthopnea, paroxysmal nocturnal dyspnea, chest pain, or fever. Confirms adherence to his COPD and atrial fibrillation medications.",
        "objective": "BP 138/85 mmHg, HR 88 bpm, RR 20/min, O2 sat 94% on RA. Mildly elevated BNP (250 pg/mL). Bibasilar findings on auscultation consistent with mild volume overload; mild bilateral pedal edema. Rhythm irregularly irregular, rate‑controlled, no new murmurs.",
        "assessment": "Objective findings and a mildly elevated BNP are consistent with a compensated chronic heart‑failure exacerbation (NYHA Class III). COPD remains stable, and atrial fibrillation is rate‑controlled. Volume overload appears to be the primary driver; renal function is acceptable for continued diuretic therapy.",
        "plan": "Start low‑dose furosemide 20 mg PO once daily for volume overload; continue existing COPD inhaler regimen and rate‑control/anticoagulation for atrial fibrillation unchanged. Daily weight monitoring, low‑sodium diet. Recheck renal function and electrolytes in 1 week given new diuretic. Return sooner if worsening dyspnea, orthopnea, or leg swelling. Follow‑up in clinic in 2 weeks.",
    },
    ("PT000192", 4): {
        "subjective": "Ifeanyi reports worsening breathlessness on exertion and swelling in both legs over the past couple of weeks, on a background of known COPD and atrial fibrillation. Denies chest pain, orthopnea, or paroxysmal nocturnal dyspnea. Appeared visibly distressed discussing the growing number of health problems at his age; reassurance and simple, low‑literacy explanations given throughout.",
        "objective": "Vitals: BP 138/84 mmHg, PR 92 bpm, Temp 36.8 °C, RR 20/min, SpO2 94% on room air, weight 80 kg, height 175 cm. General: mild respiratory distress at rest, no acute distress. Cardiovascular: irregularly irregular rhythm (known AF), no new murmurs, mild bilateral ankle edema, no jugular venous distension. Respiratory: mild bibasilar crackles, no wheeze beyond his known COPD baseline. Abdomen soft, non‑tender, no hepatomegaly.",
        "assessment": "New diagnosis of chronic heart failure, likely related to longstanding COPD (cor pulmonale physiology) and rate‑related strain from his atrial fibrillation. Presentation is mild (NYHA Class II), with exertional dyspnea and mild peripheral edema but no signs of acute decompensation.",
        "plan": "Start furosemide 20 mg PO once daily and lisinopril 5 mg PO once daily for guideline‑directed heart failure therapy, alongside his existing COPD and atrial fibrillation regimens. Order BNP and a renal/electrolyte panel to establish a baseline and guide titration. Counsel on daily weight monitoring, low‑salt diet, and returning promptly if breathlessness worsens or swelling increases. Educate in simple terms given his low health literacy, with his understanding confirmed via teach‑back. Uninsured -- prescribed low‑cost generic options. Follow‑up in clinic in 2 weeks to reassess symptoms and recheck electrolytes.",
    },
    ("PT000194", 9): {
        "subjective": "Presented with vomiting of frank blood (hematemesis) and symptoms of hypovolemia on a background of known cirrhosis. Reports several episodes of hematemesis prior to arrival, associated with lightheadedness. Denies NSAID use; no prior known peptic ulcer disease.",
        "objective": "BP 92/58 mmHg, HR 118 bpm, RR 22/min, SpO2 96% on room air. Hemoglobin 7.2 g/dL consistent with acute blood loss anemia. Elevated LFTs, low albumin, prolonged PT/INR consistent with underlying cirrhotic coagulopathy. Hemodynamically unstable at presentation.",
        "assessment": "Acute upper gastrointestinal hemorrhage secondary to duodenal ulcer (peptic ulcer disease) with active arterial bleeding, complicated by acute blood loss anemia and hemodynamic instability. Underlying chronic liver disease with cirrhosis contributes to coagulopathy. Ongoing risk for re‑bleeding; needs intensive monitoring and definitive endoscopic therapy.",
        "plan": "Emergent resuscitation with IV normal saline, pantoprazole infusion, and transfusion of packed red blood cells; ondansetron as needed for nausea. Admit for endoscopic hemostasis, close hemodynamic monitoring, and correction of coagulopathy given cirrhosis.",
    },
    ("PT000220", 5): {
        "subjective": "The patient is a 29‑year‑old male with known persistent atrial fibrillation, presenting for routine follow‑up. Denies symptoms of tachycardia, chest pain, dyspnea, or syncope since the last visit. Confirms adherence to his current medication regimen.",
        "objective": "BP 122/78 mmHg, PR 78 bpm (irregularly irregular), RR 14/min, Temp 36.8 °C, SpO2 98% on room air, weight 78 kg, height 180 cm. Rhythm irregularly irregular but ventricular rate within target range (70‑80 bpm). No signs of heart failure on exam. Labs show stable renal function and a normal complete blood count.",
        "assessment": "Persistent atrial fibrillation, well‑controlled and stable on his current rate‑control and anticoagulation regimen. No symptoms of tachycardia, heart failure, or thromboembolic complications.",
        "plan": "Continue metoprolol tartrate 50 mg PO twice daily for rate control and apixaban 5 mg PO twice daily for anticoagulation. Reinforce adherence and routine monitoring. Repeat renal function and complete blood count in 6 months. Return sooner if palpitations, chest pain, dyspnea, or syncope develop.",
    },
    ("PT000278", 10): {
        "subjective": "Presented with severe dyspnea, orthopnea, and lower extremity edema of acute onset, on a background of known COPD, chronic heart failure, and atrial fibrillation. Reports recent intercurrent illness and probable missed medication doses.",
        "objective": "BP 112/70 mmHg, PR 124 bpm (irregularly irregular, rapid ventricular response), RR 28/min, Temp 37.3 °C, SpO2 86% on room air. Bibasilar crackles, jugular venous distention, 2+ pitting edema to mid‑calf. BNP markedly elevated, renal function worsening, potassium low.",
        "assessment": "Acute decompensated heart failure precipitated by a COPD flare and rapid atrial fibrillation, with volume overload and cardiorenal interaction. Main precipitating factor appears to be poor medication adherence secondary to recent intercurrent illness and a possible arrhythmic trigger. Differential includes primary cardiac decompensation, isolated COPD exacerbation, and pulmonary embolism (less likely given normal D‑dimer and absence of pleuritic pain).",
        "plan": "Emergent stabilization with IV furosemide, nebulized albuterol, potassium repletion, rate control and continued anticoagulation with apixaban, supplemental oxygen, and inhaled tiotropium. Admit for continued diuresis, telemetry monitoring, and reassessment of heart‑failure and COPD regimens with adherence counseling prior to discharge.",
    },
    ("PT000457", 10): {
        "subjective": "Presented with several days of polyuria, polydipsia, and progressive confusion on a background of known type 2 diabetes, following missed insulin and oral agents during a high‑stress work period. No fever, cough, dysuria, or other localizing symptoms of infection reported by family.",
        "objective": "BP 106/64 mmHg, PR 122 bpm, RR 28/min (Kussmaul respirations), Temp 37.8 °C, SpO2 96% on room air. Laboratory data confirm severe hyperglycemia (>600 mg/dL), metabolic acidosis (bicarbonate 12 mmol/L, anion gap 20), and positive serum/urine ketones. Mildly dehydrated, tachycardic, tachypneic, with altered mental status (confusion). No evidence of infection on exam.",
        "assessment": "Diabetic ketoacidosis (DKA) as an acute decompensation of known type 2 diabetes mellitus, precipitated by several days of missed insulin and oral agents during a high‑stress period. No evidence of an infectious trigger on exam.",
        "plan": "Admit for emergent DKA management: IV normal saline resuscitation, regular insulin infusion, potassium repletion, and acetaminophen as needed for fever. Hourly monitoring of glucose, electrolytes, and mental status until acidosis resolves. Diabetes education and adherence counseling planned prior to discharge.",
    },
}

# New medications/labs for PT000192#4, which had none at all despite its plan
# (see module docstring) explicitly calling for starting heart-failure therapy
# and baseline labs.
_PT000192_4_NEW_MEDICATIONS = [
    {"drug_name": "furosemide", "dosage": 20.0, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "indefinite", "adherence_status_verified": True},
    {"drug_name": "lisinopril", "dosage": 5.0, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "indefinite", "adherence_status_verified": True},
]
_PT000192_4_NEW_LAB_RESULTS = [
    {"specimen": "Whole Blood / Serum", "panel_name": "B-type Natriuretic Peptide (BNP)", "metrics": [
        {"name": "BNP", "observed_value": "310 pg/mL", "reference_range": "<100 pg/mL", "is_abnormal": True},
    ]},
    {"specimen": "Whole Blood / Serum", "panel_name": "Basic Metabolic Panel", "metrics": [
        {"name": "Sodium", "observed_value": "138 mmol/L", "reference_range": "135-145 mmol/L", "is_abnormal": False},
        {"name": "Potassium", "observed_value": "4.3 mmol/L", "reference_range": "3.5-5.0 mmol/L", "is_abnormal": False},
        {"name": "Creatinine", "observed_value": "1.1 mg/dL", "reference_range": "0.6-1.3 mg/dL", "is_abnormal": False},
    ]},
]


def apply_fixes(emr_by_mrn: Dict[str, Any]) -> Dict[str, int]:
    counts = {"simple_plan_split": 0, "cross_field": 0, "objective_only": 0, "wrong_shape": 0}
    for mrn, events in emr_by_mrn.items():
        for event in events:
            idx = event["metadata"]["event_index"]
            note = event["note"]
            key = (mrn, idx)

            if key in _WRONG_SHAPE_OVERRIDES:
                note["note"] = dict(_WRONG_SHAPE_OVERRIDES[key])
                counts["wrong_shape"] += 1
                if key == ("PT000192", 4):
                    event["medications"] = [dict(m) for m in _PT000192_4_NEW_MEDICATIONS]
                    event["lab_results"] = [dict(r) for r in _PT000192_4_NEW_LAB_RESULTS]
                continue

            if note["note_type"] != "Outpatient SOAP Note (Fresh/Outpatient visits)":
                continue
            body = note["note"]
            if set(body.keys()) != {"subjective", "objective", "assessment", "plan"}:
                continue

            if key in _CROSS_FIELD_OVERRIDES:
                note["note"] = dict(_CROSS_FIELD_OVERRIDES[key])
                counts["cross_field"] += 1
                continue
            if key in _OBJECTIVE_ONLY_OVERRIDES:
                body.update(_OBJECTIVE_ONLY_OVERRIDES[key])
                counts["objective_only"] += 1
                continue

            if not body.get("plan") and body.get("subjective") and body.get("objective"):
                r = split_plan_from_assessment(body.get("assessment", ""))
                if r:
                    body["assessment"], body["plan"] = r
                    counts["simple_plan_split"] += 1

    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    emr_by_mrn = load_emr()
    counts = apply_fixes(emr_by_mrn)
    print("Fix counts:", counts)
    print("Total records touched:", sum(counts.values()))

    # Validate every touched record still conforms to the schema before writing.
    errors = 0
    for mrn, events in emr_by_mrn.items():
        for event in events:
            try:
                EMRTimelineEvent.model_validate(event)
            except Exception as ex:
                errors += 1
                print(f"VALIDATION ERROR {mrn}#{event['metadata']['event_index']}: {ex}")
    print(f"Validation errors: {errors}")
    if errors:
        print("Refusing to write data/emr.json due to validation errors above.")
        return

    if args.dry_run:
        print("--dry-run: not writing data/emr.json.")
        return

    save_emr(emr_by_mrn)
    print("Wrote fixes to data/emr.json.")


if __name__ == "__main__":
    main()
