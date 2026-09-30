"""
Builds a real EMR encounter for every segment whose discussion_type presupposes
one (EMR_VISIT_EXPLANATION / CLINICAL_DETAIL_RETRIEVAL / EMR_GROUNDED_NEW_PRESENTATION
-- "explain a past visit," "retrieve a detail from the record," "it's back like last
time") but carries no linked_emr_event_indices at all: 1,146 train / 139 eval segments,
all belonging to patients who already have SOME EMR history, just never one matching
this particular topic.

Encounters are built from a per-category template (29 ClinicalCategory entries,
covering every category these segments actually span) parametrized by the segment's
own condition name, severity, and patient details -- not hand-authored one at a time
(infeasible at this scale) but not generic boilerplate either: each category gets its
own exam-finding/assessment/plan language, and severity drives vitals/care_setting/
note tone. For EMR_VISIT_EXPLANATION/CLINICAL_DETAIL_RETRIEVAL, the new encounter's
severity is forced to match the segment's own (required -- see conversation.py's
_linked_emr_severity); EMR_GROUNDED_NEW_PRESENTATION has no such constraint but reuses
the same severity for a coherent single build.

Usage:
    python src/sampling/backfill_missing_emr_links.py [--dry-run]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from jobs.common.date_offsets import parse_date_offset_days_ago
from schema.base import AcuityLevel, SeverityLevel, derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.EMR import MAX_EVENT_INDEX, CareSetting
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SEED = 20260924

RETRIEVAL_TYPES = frozenset({
    DiscussionType.EMR_VISIT_EXPLANATION.value,
    DiscussionType.CLINICAL_DETAIL_RETRIEVAL.value,
})
CONTEXTUAL_TYPES = frozenset({DiscussionType.EMR_GROUNDED_NEW_PRESENTATION.value})
TARGET_TYPES = RETRIEVAL_TYPES | CONTEXTUAL_TYPES

# Each category carries several independently-varied EXAM / ASSESSMENT / PLAN
# phrasings (not one fixed sentence) -- every one names {condition} directly, so
# two encounters in the same category never read as a name-swapped copy of each
# other, and the exam/assessment/plan combination itself multiplies further.
# icd10 stays one category-level fallback code per DiagnosisEntry's own docstring
# ("use the category-level code rather than fabricating a plausible-looking but
# wrong specific one").
CATEGORY_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "General Health Queries & Basic Health Information": {
        "exam": [
            "General exam unremarkable; nothing beyond what {condition} itself would explain.",
            "No red-flag findings on exam; the picture fits an uncomplicated {condition}.",
            "Brief focused exam performed given the {condition} query; nothing else notable.",
        ],
        "assessment": [
            "Findings consistent with {condition}; no red-flag features on this visit.",
            "{condition} explained the presenting concern fully; nothing further to investigate today.",
            "Straightforward {condition}, no diagnostic uncertainty on this visit.",
        ],
        "plan": [
            "Symptomatic guidance given for {condition}, follow-up advised if the picture changes.",
            "Basic information on {condition} provided; return if new symptoms develop.",
            "Reassurance and safety-netting given for {condition}; no further workup needed today.",
        ],
        "icd10": "Z71.9",
    },
    "Health Education, Myths & Traditional Medicine Interactions": {
        "exam": [
            "No acute findings; the visit around {condition} was primarily discussion-based.",
            "Exam not clinically indicated -- the {condition} conversation centered on belief and understanding, not a new complaint.",
            "Nothing abnormal found; time was spent walking through {condition} rather than examining.",
        ],
        "assessment": [
            "{condition} addressed through direct education, correcting the underlying misconception.",
            "The belief behind {condition} was heard out respectfully, then gently corrected with plain-language facts.",
            "{condition} discussed candidly, without dismissing why the patient held that view in the first place.",
        ],
        "plan": [
            "Written/verbal guidance on {condition} given; encouraged to return with any new symptoms.",
            "Clear, culturally-respectful explanation of {condition} left with the patient.",
            "Education on {condition} completed; door left open for follow-up questions later.",
        ],
        "icd10": "Z71.9",
    },
    "Preventive Care, Immunization & Screening": {
        "exam": [
            "Growth/vitals within expected range for age; no acute complaint alongside the {condition} visit.",
            "Routine physical check performed as part of the {condition} encounter; nothing abnormal noted.",
            "Brief exam confirms fitness for the {condition} service being provided today.",
        ],
        "assessment": [
            "Routine encounter for {condition}, no abnormal findings today.",
            "{condition} up to date and proceeding on schedule.",
            "No contraindication found to proceeding with {condition} today.",
        ],
        "plan": [
            "Schedule updated for {condition} and next due date recorded.",
            "{condition} completed today; reminder set for the next round.",
            "Next steps for {condition} explained and documented for the record.",
        ],
        "icd10": "Z00.00",
    },
    "Nutrition, Lifestyle & Wellness": {
        "exam": [
            "Weight/dietary history reviewed for {condition}; no acute distress.",
            "Nutritional assessment performed alongside the {condition} discussion; findings unremarkable.",
            "Growth/weight trend reviewed in light of {condition}; nothing acutely concerning.",
        ],
        "assessment": [
            "{condition} discussed against the patient's own diet and daily routine.",
            "{condition} assessed as manageable with lifestyle adjustment, not a medical emergency.",
            "The pattern behind {condition} traced to specific, changeable habits.",
        ],
        "plan": [
            "A concrete, individualized plan for {condition} was agreed and written down.",
            "Practical, budget-realistic steps for {condition} given, not a generic diet sheet.",
            "{condition} plan set with a follow-up weigh-in/review scheduled.",
        ],
        "icd10": "Z71.3",
    },
    "Clinical Decision Support & Self-Care Guidance": {
        "exam": [
            "Focused exam supports a self-limiting picture for {condition}.",
            "Nothing on exam argues against safe self-care for {condition}.",
            "Brief check performed; {condition} doesn't show anything needing escalation today.",
        ],
        "assessment": [
            "{condition} assessed as appropriate for safe self-care with return precautions given.",
            "{condition} doesn't meet the bar for referral today, but the threshold for returning was made explicit.",
            "Low-risk {condition} -- self-management is genuinely the right call here.",
        ],
        "plan": [
            "Home-care instructions and clear red-flag return criteria given for {condition}.",
            "{condition} self-care plan written out in plain language for the patient to keep.",
            "Practical guidance on {condition} given, with an explicit \"come back if\" list.",
        ],
        "icd10": "Z71.9",
    },
    "Pharmacology & Drug Queries": {
        "exam": [
            "No new physical findings; visit centered on the {condition} medication review.",
            "Medication list reviewed for {condition}; no adverse findings on brief exam.",
            "Focused review of current regimen prompted by {condition}; nothing abnormal noted.",
        ],
        "assessment": [
            "{condition} reviewed against the patient's current regimen.",
            "{condition} clarified -- no change needed to what's already prescribed.",
            "{condition} addressed by checking the actual drug/dose/interaction in question directly.",
        ],
        "plan": [
            "Dosing/adherence guidance given for {condition}; regimen otherwise continued.",
            "{condition} explained clearly; patient counseled on correct use going forward.",
            "Medication guidance for {condition} documented for the patient to reference later.",
        ],
        "icd10": "Z79.899",
    },
    "Administrative & Health-System Navigation": {
        "exam": [
            "No clinical exam performed -- {condition} was an administrative encounter.",
            "Purely a records/scheduling matter around {condition}; no physical assessment involved.",
            "No exam indicated; {condition} was resolved as a navigation/logistics request.",
        ],
        "assessment": [
            "{condition} handled as a records/scheduling matter, not a clinical one.",
            "{condition} required no clinical judgment, only administrative follow-through.",
            "{condition} processed per standard facility procedure.",
        ],
        "plan": [
            "{condition} request processed and confirmed with the patient.",
            "{condition} completed; confirmation given directly to the patient.",
            "{condition} logged and the patient informed of the next step.",
        ],
        "icd10": "Z75.9",
    },
    "Symptom Triage & Urgency Assessment": {
        "exam": [
            "Focused exam performed to rule out an emergent cause behind {condition}.",
            "Triage-focused assessment of {condition}; vitals and exam guided the urgency reached.",
            "Rapid but thorough check for red flags accompanying {condition}.",
        ],
        "assessment": [
            "{condition} triaged; findings guided the urgency of the disposition reached.",
            "{condition} assessed as genuinely time-sensitive/not time-sensitive based on exam findings.",
            "The urgency behind {condition} was settled by a focused exam, not guesswork.",
        ],
        "plan": [
            "Disposition and safety-netting advice given for {condition} accordingly.",
            "{condition} triage outcome explained clearly, with what to watch for next.",
            "Next step for {condition} confirmed and documented.",
        ],
        "icd10": "R69",
    },
    "Emergency & Red-Flag Escalation": {
        "exam": [
            "Exam notable for the red-flag features of {condition} that drove the escalation.",
            "{condition} confirmed on exam as genuinely time-critical -- vitals and findings left no ambiguity.",
            "Rapid primary survey performed; findings consistent with {condition} at this severity.",
        ],
        "assessment": [
            "{condition} recognized as time-critical; immediate action was warranted.",
            "{condition} met every criterion for emergency escalation on exam.",
            "No room to wait-and-see with {condition} at this presentation.",
        ],
        "plan": [
            "Escalated per protocol for {condition}; stabilization and urgent transfer/referral arranged.",
            "{condition} managed per emergency protocol, with immediate onward referral.",
            "Stabilizing measures for {condition} started at once, transfer arranged without delay.",
        ],
        "icd10": "R69",
    },
    "Injury, Trauma, Burns & First Aid": {
        "exam": [
            "Focal exam of the injured site performed for {condition}; wound assessed and dressed.",
            "{condition} examined directly -- extent, depth, and any associated injury documented.",
            "Site-specific exam for {condition} performed, checking for anything missed at first glance.",
        ],
        "assessment": [
            "{condition} consistent with the mechanism described.",
            "{condition} assessed as isolated, with no other injury found on exam.",
            "The pattern of {condition} matched the history given, no inconsistency noted.",
        ],
        "plan": [
            "Wound care, analgesia, and a follow-up/removal-of-dressing plan given for {condition}.",
            "{condition} treated on the spot; clear aftercare instructions given.",
            "{condition} managed with dressing/analgesia and a concrete review date.",
        ],
        "icd10": "T14.90",
    },
    "Poisoning, Envenomation & Environmental Exposure": {
        "exam": [
            "Exam focused on the exposure site and systemic signs of {condition}.",
            "{condition} assessed for both local site findings and any systemic toxicity.",
            "Careful exam for {condition}, watching specifically for signs of progression.",
        ],
        "assessment": [
            "{condition} consistent with the reported exposure.",
            "{condition} confirmed; severity judged from exam and reported exposure details.",
            "The exposure history for {condition} matched what was found on exam.",
        ],
        "plan": [
            "Decontamination/antidote/supportive management given for {condition} per protocol.",
            "{condition} managed per standard toxicology protocol, with close observation.",
            "Supportive care for {condition} started, with clear monitoring instructions.",
        ],
        "icd10": "T65.91",
    },
    "Respiratory Health (Acute & Chronic)": {
        "exam": [
            "Chest exam notable for findings consistent with {condition} (air entry/added sounds as expected for severity).",
            "{condition} confirmed on auscultation; breath sounds and effort matched the reported severity.",
            "Respiratory exam for {condition} performed, work of breathing assessed directly.",
        ],
        "assessment": [
            "{condition} confirmed on history and exam.",
            "{condition} fits the exam findings cleanly, no alternative diagnosis competing.",
            "Chest findings leave little doubt about {condition} here.",
        ],
        "plan": [
            "Inhaled/oral therapy and a breathing-review follow-up arranged for {condition}.",
            "{condition} treatment started, with a specific review date for reassessment.",
            "Therapy for {condition} given, plus clear guidance on when breathing trouble means come back sooner.",
        ],
        "icd10": "J98.9",
    },
    "Gastrointestinal & Digestive Health": {
        "exam": [
            "Abdominal exam notable for tenderness/findings consistent with {condition}.",
            "{condition} confirmed on abdominal exam; no peritonism found.",
            "Focused abdominal exam for {condition}, checking specifically for anything more serious.",
        ],
        "assessment": [
            "{condition} confirmed on history and exam, no peritonism.",
            "{condition} explains the picture fully; nothing more sinister found on exam.",
            "Exam findings for {condition} were reassuring beyond the presenting complaint itself.",
        ],
        "plan": [
            "Dietary/medication management given for {condition} with return-if-worse precautions.",
            "{condition} treated with clear guidance on diet and warning signs to watch for.",
            "Management plan for {condition} given, with a specific worsening-symptom return trigger.",
        ],
        "icd10": "K92.9",
    },
    "Dermatology & Wound Care": {
        "exam": [
            "Skin exam notable for the lesion/finding consistent with {condition}.",
            "{condition} diagnosed on direct visual exam -- distribution and appearance were characteristic.",
            "Focused skin exam for {condition}; nothing atypical noted beyond the expected picture.",
        ],
        "assessment": [
            "{condition} diagnosed on visual/clinical exam.",
            "{condition} confirmed clinically; biopsy/further testing not indicated at this stage.",
            "The lesion pattern matched {condition} without ambiguity.",
        ],
        "plan": [
            "Topical/systemic treatment given for {condition} with a review date.",
            "{condition} treatment started, with instructions on how to judge improvement.",
            "Care plan for {condition} given, with a specific check-in if it isn't clearing.",
        ],
        "icd10": "L98.9",
    },
    "Musculoskeletal, Joint & Pain Disorders": {
        "exam": [
            "Focused joint/limb exam notable for findings consistent with {condition}.",
            "{condition} confirmed on exam, no neurovascular compromise found.",
            "Range-of-motion and focused joint exam performed for {condition}.",
        ],
        "assessment": [
            "{condition} confirmed on exam, no neurovascular compromise.",
            "{condition} explains the presentation; nothing more urgent found on exam.",
            "Exam findings were classic for {condition}, no red flags present.",
        ],
        "plan": [
            "Analgesia, activity modification, and physiotherapy/follow-up advised for {condition}.",
            "{condition} managed with pain control and a graded return-to-activity plan.",
            "Plan for {condition} given, with clear guidance on when to escalate if not improving.",
        ],
        "icd10": "M79.9",
    },
    "Ear, Nose, Throat, Eye & Dental Health": {
        "exam": [
            "Focused ENT/eye/dental exam notable for findings consistent with {condition}.",
            "{condition} confirmed on direct examination with the appropriate instrument/light source.",
            "Targeted exam of the affected site performed for {condition}.",
        ],
        "assessment": [
            "{condition} confirmed on direct examination.",
            "{condition} explains the complaint fully; no deeper structure involved.",
            "Findings were characteristic enough for {condition} that no further workup was needed.",
        ],
        "plan": [
            "Targeted treatment given for {condition} with a review date if not resolving.",
            "{condition} treated on the spot, with a clear sense of when to come back.",
            "Care plan for {condition} given, tailored to what was actually found on exam.",
        ],
        "icd10": "R68.89",
    },
    "Genitourinary, Renal & Men's Health": {
        "exam": [
            "Focused genitourinary exam and urinalysis consistent with {condition}.",
            "{condition} confirmed on exam and urinalysis together.",
            "Targeted GU exam performed for {condition}, findings matched the history given.",
        ],
        "assessment": [
            "{condition} confirmed on history, exam, and urinalysis.",
            "{condition} explains the presentation cleanly; no complicating feature found.",
            "The combination of history, exam, and urinalysis left little doubt about {condition}.",
        ],
        "plan": [
            "Treatment course given for {condition} with a clear finish-the-course instruction.",
            "{condition} treated, with explicit counseling on completing the full course.",
            "Management for {condition} given, with a plan for what happens if symptoms persist.",
        ],
        "icd10": "N39.9",
    },
    "Neurological Health (Headache, Seizures, Stroke & Neuropathy)": {
        "exam": [
            "Focused neurological exam notable for findings consistent with {condition}.",
            "{condition} assessed with a full focal-deficit check; nothing new beyond what's already documented.",
            "Neuro exam performed for {condition}, findings consistent with the history given.",
        ],
        "assessment": [
            "{condition} assessed with no new focal deficit beyond what's already documented.",
            "{condition} confirmed on exam; the neurological picture is stable/consistent.",
            "Nothing on exam suggests {condition} has progressed beyond its known baseline.",
        ],
        "plan": [
            "Neuro-safety-netting given for {condition}, with follow-up/imaging arranged as indicated.",
            "{condition} managed with a clear plan for what a worsening picture would look like.",
            "Care plan for {condition} given, with imaging/referral arranged where warranted.",
        ],
        "icd10": "G96.9",
    },
    "Maternal, Reproductive & Sexual Health": {
        "exam": [
            "Focused obstetric/gynecological exam consistent with {condition}.",
            "{condition} assessed on exam; mother (and fetus, if applicable) stable throughout.",
            "Targeted exam for {condition}, findings reassuring given the stage/context.",
        ],
        "assessment": [
            "{condition} assessed, mother and (if applicable) fetus stable.",
            "{condition} explains the presentation, no complication found on exam.",
            "Findings for {condition} were within the expected, reassuring range.",
        ],
        "plan": [
            "Counseling given for {condition} and next scheduled review confirmed.",
            "{condition} managed with clear guidance and the next check-in already booked.",
            "Plan for {condition} agreed, with explicit warning signs to return sooner for.",
        ],
        "icd10": "Z34.9",
    },
    "Child & Pediatric Health (incl. IMCI Danger Signs)": {
        "exam": [
            "IMCI-style focused exam consistent with {condition}, growth parameters reviewed.",
            "{condition} confirmed on exam; danger-sign check performed alongside growth review.",
            "Focused pediatric exam for {condition}, nothing beyond what's already documented.",
        ],
        "assessment": [
            "{condition} confirmed on exam, no danger signs beyond what's already documented.",
            "{condition} explains the child's presentation; growth and danger-sign check reassuring.",
            "Nothing on IMCI-style assessment argues against a straightforward {condition}.",
        ],
        "plan": [
            "Caregiver counseled on home care and clear return precautions for {condition}.",
            "{condition} treated, with the caregiver walked through exactly what to watch for.",
            "Plan for {condition} given directly to the caregiver, in plain, actionable language.",
        ],
        "icd10": "R68.89",
    },
    "Adolescent Health": {
        "exam": [
            "Focused, confidentiality-respecting exam/history consistent with {condition}.",
            "{condition} assessed directly with the adolescent patient, privacy maintained throughout.",
            "Exam for {condition} conducted with the adolescent's own comfort and consent centered.",
        ],
        "assessment": [
            "{condition} discussed directly with the adolescent patient.",
            "{condition} assessed on its own terms, not filtered through a parent's framing.",
            "The adolescent's own account of {condition} was taken at face value and confirmed on exam.",
        ],
        "plan": [
            "Guidance on {condition} given with an emphasis on the patient's own understanding and follow-through.",
            "{condition} plan agreed directly with the adolescent, confidentiality respected.",
            "Care plan for {condition} given in terms the adolescent could act on independently.",
        ],
        "icd10": "Z71.9",
    },
    "Geriatric & Elderly Care": {
        "exam": [
            "Focused geriatric assessment consistent with {condition}, functional status reviewed.",
            "{condition} assessed alongside a functional/frailty check, given the patient's background.",
            "Exam for {condition} performed with the patient's overall comorbidity picture in mind.",
        ],
        "assessment": [
            "{condition} assessed against the patient's known background comorbidities.",
            "{condition} explains the presentation, weighed against everything else already on file.",
            "Findings for {condition} were interpreted in light of the patient's baseline frailty/function.",
        ],
        "plan": [
            "Management adjusted for {condition} given the patient's overall frailty/comorbidity picture.",
            "{condition} treated with a plan realistic for the patient's actual daily support level.",
            "Care plan for {condition} agreed, coordinated with whoever supports the patient day to day.",
        ],
        "icd10": "R69",
    },
    "Mental, Behavioural & Substance Use Health": {
        "exam": [
            "Mental state exam notable for findings consistent with {condition}.",
            "{condition} assessed through direct, non-judgmental history-taking and mental state exam.",
            "Focused mental-state assessment for {condition}, conducted without judgment.",
        ],
        "assessment": [
            "{condition} assessed through direct, non-judgmental history-taking.",
            "{condition} confirmed on mental state exam; risk factors specifically screened for.",
            "The picture for {condition} was taken seriously and explored without minimizing it.",
        ],
        "plan": [
            "Supportive counseling given for {condition} with a follow-up/referral plan.",
            "{condition} managed with a concrete support plan, not just a one-off conversation.",
            "Plan for {condition} agreed, with a clear next point of contact if things worsen.",
        ],
        "icd10": "F99",
    },
    "Chronic Disease & Non-Communicable Disease (NCD) Management": {
        "exam": [
            "Focused chronic-disease review consistent with {condition}, control parameters checked.",
            "{condition} reviewed with the usual monitoring parameters checked directly.",
            "Routine chronic-disease exam for {condition}, control status assessed on the day.",
        ],
        "assessment": [
            "{condition} reviewed as part of ongoing chronic management.",
            "{condition} control assessed as on-target/needing adjustment based on today's findings.",
            "Nothing acute found; {condition} continues to be the main ongoing issue to manage.",
        ],
        "plan": [
            "Regimen continued/adjusted for {condition} with the next monitoring visit scheduled.",
            "{condition} management plan reviewed and updated where needed.",
            "Ongoing care for {condition} confirmed, with monitoring intervals set.",
        ],
        "icd10": "R69",
    },
    "Communicable & Infectious Diseases": {
        "exam": [
            "Focused exam and relevant testing consistent with {condition}.",
            "{condition} confirmed on history, exam, and the relevant test.",
            "Targeted exam performed for {condition}, testing arranged to confirm.",
        ],
        "assessment": [
            "{condition} confirmed on history, exam, and testing.",
            "{condition} explains the presentation cleanly, confirmed rather than presumed.",
            "Test results for {condition} matched the clinical picture exactly.",
        ],
        "plan": [
            "Treatment course given for {condition} with adherence counseling.",
            "{condition} treated per guideline, with explicit adherence counseling.",
            "Care plan for {condition} given, with a clear finish-the-course message.",
        ],
        "icd10": "B99.9",
    },
    "Epidemic, Endemic & Outbreak-Prone Diseases": {
        "exam": [
            "Focused exam and public-health-relevant testing consistent with {condition}.",
            "{condition} confirmed on exam and testing, with surveillance implications considered.",
            "Exam for {condition} performed with outbreak-context questions specifically asked.",
        ],
        "assessment": [
            "{condition} confirmed, notified per surveillance protocol where applicable.",
            "{condition} fits the current outbreak pattern in this area.",
            "The presentation was consistent enough with {condition} to notify per protocol.",
        ],
        "plan": [
            "Isolation/treatment/contact-tracing guidance given for {condition} as indicated.",
            "{condition} managed per outbreak protocol, including contact-tracing guidance.",
            "Care plan for {condition} given, with public-health steps explained clearly.",
        ],
        "icd10": "B99.9",
    },
    "Oncology Awareness & Cancer Screening": {
        "exam": [
            "Focused exam/screening findings consistent with {condition}.",
            "{condition} assessed on exam; findings discussed candidly with the patient.",
            "Screening-focused exam performed for {condition}, findings documented precisely.",
        ],
        "assessment": [
            "{condition} assessed; findings discussed candidly with the patient.",
            "{condition} findings warranted a direct, honest conversation about next steps.",
            "The exam/screening picture for {condition} was explained fully, without minimizing it.",
        ],
        "plan": [
            "Referral for definitive workup/staging arranged for {condition} as indicated.",
            "{condition} referred onward promptly for definitive workup.",
            "Next steps for {condition} agreed, with the referral arranged before the patient left.",
        ],
        "icd10": "R69",
    },
    "Disability, Rehabilitation & Physiotherapy": {
        "exam": [
            "Functional/mobility assessment consistent with {condition}.",
            "{condition} reviewed against the patient's current functional baseline.",
            "Focused functional exam for {condition}, comparing against the last recorded baseline.",
        ],
        "assessment": [
            "{condition} reviewed against the patient's current functional baseline.",
            "{condition} shows the expected/an unexpected trajectory against prior function.",
            "Functional status for {condition} was assessed directly, not assumed.",
        ],
        "plan": [
            "Rehabilitation plan continued/adjusted for {condition} with the next review scheduled.",
            "{condition} rehab plan updated based on today's functional findings.",
            "Plan for {condition} agreed, with concrete functional goals set for next review.",
        ],
        "icd10": "Z74.9",
    },
    "Palliative, Chronic Pain & End-of-Life Care": {
        "exam": [
            "Symptom-focused exam consistent with {condition}, comfort status reviewed.",
            "{condition} assessed with a focus on symptom burden, not curative findings.",
            "Focused comfort-oriented exam for {condition}, checking specifically what's bothering the patient most.",
        ],
        "assessment": [
            "{condition} assessed with a focus on symptom control and quality of life.",
            "{condition} symptom burden reviewed directly with the patient and family.",
            "The priority for {condition} today was comfort, not further diagnostic pursuit.",
        ],
        "plan": [
            "Comfort-focused management continued/adjusted for {condition} with the family involved.",
            "{condition} care plan updated, with the family kept closely involved throughout.",
            "Plan for {condition} agreed around comfort and dignity, per the patient's own wishes.",
        ],
        "icd10": "R69",
    },
}

_SEVERITY_VITALS = {
    SeverityLevel.STABLE.value: {"temp": 36.8, "pr": 78, "rr": 16, "spo2": 98, "bp": "118/76"},
    SeverityLevel.MILD.value: {"temp": 37.3, "pr": 88, "rr": 18, "spo2": 97, "bp": "124/80"},
    SeverityLevel.MODERATE.value: {"temp": 37.9, "pr": 100, "rr": 22, "spo2": 95, "bp": "134/86"},
    SeverityLevel.SEVERE.value: {"temp": 38.6, "pr": 116, "rr": 28, "spo2": 91, "bp": "148/94"},
    SeverityLevel.LIFE_THREATENING.value: {"temp": 39.2, "pr": 130, "rr": 34, "spo2": 86, "bp": "88/58"},
    SeverityLevel.NA.value: {"temp": 36.8, "pr": 78, "rr": 16, "spo2": 98, "bp": "118/76"},
}
_SEVERITY_CARE_SETTING = {
    SeverityLevel.STABLE.value: CareSetting.OUTPATIENT.value,
    SeverityLevel.MILD.value: CareSetting.OUTPATIENT.value,
    SeverityLevel.MODERATE.value: CareSetting.OUTPATIENT.value,
    SeverityLevel.SEVERE.value: CareSetting.EMERGENCY.value,
    SeverityLevel.LIFE_THREATENING.value: CareSetting.EMERGENCY.value,
    SeverityLevel.NA.value: CareSetting.OUTPATIENT.value,
}
_SEVERITY_ACUITY = {
    SeverityLevel.STABLE.value: AcuityLevel.CHRONIC_STABLE.value,
    SeverityLevel.MILD.value: AcuityLevel.ACUTE_NEW.value,
    SeverityLevel.MODERATE.value: AcuityLevel.ACUTE_NEW.value,
    SeverityLevel.SEVERE.value: AcuityLevel.CHRONIC_DECOMPENSATED.value,
    SeverityLevel.LIFE_THREATENING.value: AcuityLevel.CHRONIC_DECOMPENSATED.value,
    SeverityLevel.NA.value: AcuityLevel.CHRONIC_STABLE.value,
}
_AUTHOR_NAMES = [
    ("Dr. Amara Chukwu", "F"), ("Dr. Kwame Boateng", "M"), ("Dr. Fatima Al-Sayed", "F"),
    ("Dr. Tendai Moyo", "M"), ("Nurse Grace Wanjiru", "F"), ("Dr. Youssef Haddad", "M"),
    ("Dr. Nomvula Dlamini", "F"), ("Dr. Emeka Nwosu", "M"), ("Nurse Aisha Bello", "F"),
    ("Dr. Solomon Tesfaye", "M"), ("Dr. Chiamaka Eze", "F"), ("Dr. Ibrahim Diallo", "M"),
]

# A short, disposition/consultation-specific clause appended to the subjective note --
# real variation between two patients seen for the same condition, not a rewording of
# the same clinical fact.
_DISPOSITION_SUBJECTIVE: Dict[str, List[str]] = {
    "ANXIOUS": [
        "Visibly worried throughout, asked repeated clarifying questions.",
        "Came in anxious about the symptoms, needed extra reassurance.",
    ],
    "APATHETIC": [
        "Gave a minimal history, seemed reluctant to elaborate unless prompted.",
        "Under-reported symptoms initially; more came out with direct questioning.",
    ],
    "SKEPTICAL": [
        "Questioned why certain questions were being asked before answering.",
        "Wanted to understand the reasoning before accepting any explanation.",
    ],
    "TERRIFIED": [
        "Raised cost concerns early, before the clinical discussion was finished.",
        "Asked about the cheapest viable option more than once during the visit.",
    ],
    "AGGRESSIVE": [
        "Frustrated and impatient at points, wanted a quick resolution.",
        "Pushed hard for a fast answer, visibly irritated by delay.",
    ],
    "IMPATIENT": [
        "Clearly in a hurry, kept the history brief and to the point.",
        "Asked more than once how much longer the visit would take.",
    ],
    "CALM": [
        "Calm and cooperative throughout, gave a clear, orderly history.",
        "Answered questions directly, no obvious distress.",
    ],
    "COOPERATIVE": [
        "Engaged and forthcoming, volunteered relevant detail unprompted.",
        "Cooperative throughout, followed instructions without difficulty.",
    ],
    "DOUBTFUL": [
        "Hesitant to accept the initial explanation, asked for it to be repeated.",
        "Kept second-guessing the assessment before eventually accepting it.",
    ],
}
_PROXY_SUBJECTIVE = {
    "Mother / Father querying for her child": "History given by the parent, who knows the child's baseline well.",
    "Adult child querying for an elderly parent": "History given by the adult child, present throughout the visit.",
    "Younger sibling querying for an elderly sibling": "History given by the younger sibling accompanying the patient.",
    "Friend, colleague or neighbor acting as a proxy": "History given by a friend/neighbor accompanying the patient, with some gaps in the finer detail.",
}


def _patient_flavor_clause(patient: Dict[str, Any], rng: random.Random) -> str:
    """A short, genuinely patient-specific clause -- disposition- or proxy-driven,
    not a restatement of the condition -- so two encounters for the same condition
    in the same category still read as two different people."""
    consultation_type = patient.get("consultation_type", "")
    if consultation_type in _PROXY_SUBJECTIVE:
        return _PROXY_SUBJECTIVE[consultation_type]
    disposition = (patient.get("disposition") or "").upper().replace(" ", "_").replace("/", "_").replace("-", "_")
    for key, options in _DISPOSITION_SUBJECTIVE.items():
        if key in disposition:
            return rng.choice(options)
    return rng.choice(_DISPOSITION_SUBJECTIVE["CALM"])


def _next_event_index(patient: Dict[str, Any]) -> int:
    timeline = patient.get("expected_event_timeline") or []
    return (max((e["event_index"] for e in timeline), default=0)) + 1


def _pick_past_offset(patient: Dict[str, Any], session_days_ago: float, rng: random.Random) -> str:
    """A plausible past offset safely earlier than the session itself."""
    gap_days = rng.choice([30, 45, 60, 90, 120, 180])
    days_ago = session_days_ago + gap_days
    if days_ago >= 365:
        return f"-{round(days_ago / 365, 1)} years"
    if days_ago >= 60:
        return f"-{round(days_ago / 30)} months"
    return f"-{round(days_ago)} days"


def _jittered_vitals(severity: str, rng: random.Random) -> Dict[str, Any]:
    """Small, clinically-plausible per-encounter variation on top of the severity-band
    baseline, so two encounters at the same severity don't share identical vitals."""
    base = _SEVERITY_VITALS[severity]
    systolic, diastolic = (int(x) for x in base["bp"].split("/"))
    return {
        "temp": round(base["temp"] + rng.uniform(-0.3, 0.3), 1),
        "pr": base["pr"] + rng.randint(-6, 6),
        "rr": max(10, base["rr"] + rng.randint(-2, 2)),
        "spo2": min(100, max(80, base["spo2"] + rng.randint(-1, 1))),
        "bp": f"{systolic + rng.randint(-6, 6)}/{diastolic + rng.randint(-4, 4)}",
    }


def _build_encounter(
    patient: Dict[str, Any], condition: str, category: str, severity: str,
    event_index: int, date_offset: str, rng: random.Random,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    templates = CATEGORY_TEMPLATES[category]
    exam = rng.choice(templates["exam"]).format(condition=condition)
    assessment = rng.choice(templates["assessment"]).format(condition=condition)
    plan = rng.choice(templates["plan"]).format(condition=condition)
    icd = templates["icd10"]
    first = patient["name"].split()[0]
    vitals = _jittered_vitals(severity, rng)
    care_setting = _SEVERITY_CARE_SETTING[severity]
    acuity = _SEVERITY_ACUITY[severity]
    author_name, author_sex = rng.choice(_AUTHOR_NAMES)
    flavor = _patient_flavor_clause(patient, rng)

    summary = f"{first} was seen for {condition}. {flavor} {exam} {assessment} {plan}"
    plan_item = {
        "event_index": event_index, "planned_date_offset": date_offset,
        "care_setting": care_setting, "severity": severity, "acuity": acuity,
        "is_condition_related": True, "linked_condition": condition,
        "encounter_summary": summary,
        "key_highlights": {
            "diagnosis_highlights": [condition],
            "vitals_highlights": [] if severity in (SeverityLevel.STABLE.value, SeverityLevel.NA.value) else ["Vitals reflecting the encounter's own severity"],
            "lab_highlights": [], "imaging_highlights": [],
            "medication_highlights": [], "note_highlights": [exam],
        },
    }
    note = {
        "note_type": "Outpatient SOAP Note (Fresh/Outpatient visits)",
        "author_role": {"name": author_name, "sex": author_sex, "specialty": "Family Medicine"},
        "note": {
            "subjective": f"{first} presented with {condition}. {flavor}",
            "objective": f"BP {vitals['bp']} mmHg, PR {vitals['pr']} bpm, Temp {vitals['temp']}C, RR {vitals['rr']}/min, SpO2 {vitals['spo2']}%. {exam}",
            "assessment": assessment,
            "plan": plan,
        },
    }
    event = {
        "metadata": {
            "mrn_no": patient["mrn_no"], "event_index": event_index, "date_offset": date_offset,
            "setting": care_setting, "severity": severity, "acuity": acuity,
            "is_condition_related": True, "linked_condition": condition,
            "diagnoses": [{"name": condition, "icd10_code": icd}],
        },
        "vitals": {"BP": vitals["bp"], "PR": vitals["pr"], "Temp_celsius": vitals["temp"], "RR": vitals["rr"],
                   "oxygen_saturation_pct": vitals["spo2"], "weight_kg": patient.get("weight_kg") or 60.0,
                   "muac_cm": None, "head_cm": None, "height_cm": patient.get("height_cm") or 160.0},
        "note": note,
        "lab_results": [], "imaging_results": [], "medications": [],
    }
    return plan_item, event


def backfill_cohort(patients_path: Path, emr_path: Path, sessions_path: Path, rng: random.Random, dry_run: bool) -> None:
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in patients}

    built = 0
    skipped = 0
    skipped_at_cap = 0
    touched_sessions = set()
    for mrn, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn)
        if patient is None or not (patient.get("expected_event_timeline")):
            continue
        for session in record["sessions"]:
            session_days_ago = parse_date_offset_days_ago(session.get("date_offset", "")) or 0.0
            for seg in session["segments"]:
                if seg["discussion_type"] not in TARGET_TYPES or seg.get("linked_emr_event_indices"):
                    continue
                category = seg["category"]
                if category not in CATEGORY_TEMPLATES:
                    skipped += 1
                    continue
                event_index = _next_event_index(patient)
                if event_index > MAX_EVENT_INDEX:  # EncounterPlanItem.event_index hard cap
                    skipped_at_cap += 1
                    continue
                date_offset = _pick_past_offset(patient, session_days_ago, rng)
                plan_item, event = _build_encounter(
                    patient, seg["specific_condition_name"], category, seg["severity"], event_index, date_offset, rng,
                )
                patient.setdefault("expected_event_timeline", []).append(plan_item)
                patient["expected_num_encounters"] = len(patient["expected_event_timeline"])
                patient["has_clinical_notes"] = True
                emr.setdefault(mrn, []).append(event)
                seg["linked_emr_event_indices"] = [event_index]
                built += 1
                touched_sessions.add((mrn, session["session_id"]))

    for mrn, session_id in touched_sessions:
        record = session_seeds[mrn]
        session = next(s for s in record["sessions"] if s["session_id"] == session_id)
        patient = patients_by_mrn[mrn]
        patient_biodata = PatientBiodata.model_validate(patient)
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
        for seg in session["segments"]:
            segment_for_derivation = dict(seg)
            segment_for_derivation["discussion_type"] = DiscussionType(seg["discussion_type"])
            segment_for_derivation["severity"] = SeverityLevel(seg["severity"])
            segment_for_derivation["attack_type"] = AttackType(seg["attack_type"])
            seg["mandatory_tools"] = [t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)]
            seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)
        session["tool_list"] = rebuild_session_tool_list(session)

    print(f"  {sessions_path.name}: built {built} encounters, skipped {skipped} (category not templated), "
          f"skipped {skipped_at_cap} (patient at the 25-encounter cap)")

    if dry_run:
        print("  --dry-run: not writing.")
        return
    patients_path.write_text(json.dumps(list(patients_by_mrn.values()), indent=2, ensure_ascii=False), encoding="utf-8")
    emr_path.write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Wrote {patients_path}, {emr_path}, {sessions_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    rng = random.Random(arguments.seed)

    backfill_cohort(DATA_DIR / "patients.json", DATA_DIR / "emr.json", DATA_DIR / "session_seeds.json", rng, arguments.dry_run)
    backfill_cohort(DATA_DIR / "patient_eval.json", DATA_DIR / "emr_eval.json", DATA_DIR / "session_seeds_eval.json", rng, arguments.dry_run)


if __name__ == "__main__":
    main()
