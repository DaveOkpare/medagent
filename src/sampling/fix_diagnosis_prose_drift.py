"""
Fixes the "emr.json narrative prose" residual limitation flagged in the
statistical report: ~10 patients had their preset Rheumatic Heart Disease /
Multiple Sclerosis background condition relabeled to Cardiomyopathy / Epilepsy
in patients.json and emr.json's structured fields, but the clinical note prose,
diagnoses list entries, and imaging findings for those patients' encounters
still describe the ORIGINAL disease (valve murmurs/echo findings consistent
with rheumatic valve disease; interferon/glatiramer, demyelinating MRI lesions,
and optic-neuritis relapses consistent with multiple sclerosis) -- clinically
incoherent with the corrected diagnosis label a model would be trained to read
as ground truth.

Two fix strategies, chosen per event by how central the wrong disease is to
that visit:
  - RHD_SUBSTITUTIONS: phrase-level regex fixes. Sufficient for the RHD/
    Cardiomyopathy patients, whose heart-failure management was already
    correct -- only the valve-specific wording needs replacing.
  - Epilepsy patients: their MS relapses ARE the chief complaint of several
    visits (progressive leg weakness, optic neuritis), so those specific
    visits get a full authored replacement (see _new_diagnosis_note /
    _exacerbation_note); routine follow-ups and incidental visits (a UTI, a
    variceal bleed) get the same lighter phrase-level substitution approach.

Usage:
    python src/sampling/fix_diagnosis_prose_drift.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PATIENTS_PATH = DATA_DIR / "patients.json"
EMR_PATH = DATA_DIR / "emr.json"

# ---------------------------------------------------------------------------
# Phrase-level substitutions, applied case-insensitively across note text,
# diagnoses names, and imaging descriptions/impressions for the affected
# patients. Ordered most-specific first so a longer match wins before a
# shorter, more generic pattern could partially consume it.
# ---------------------------------------------------------------------------
RHD_SUBSTITUTIONS: List[Tuple[str, str]] = [
    (r"grade III/VI holosystolic murmur best heard at the apex radiating to the axilla, consistent with mitral regurgitation",
     "displaced, diffuse apical impulse with a soft grade II/VI systolic murmur from functional mitral regurgitation and a third heart sound (S3) gallop"),
    (r"grade III/VI holosystolic murmur at the apex radiating to the left axilla, previously documented",
     "displaced apical impulse with a soft grade II/VI systolic murmur from functional mitral regurgitation, previously documented"),
    (r"grade 2/6 mid[‐‑‒–-]?diastolic rumbling murmur at the apex with an opening snap, no new murmurs, no gallops",
     "a third heart sound (S3) gallop with a soft grade II/VI systolic murmur at the apex from functional mitral regurgitation, no diastolic murmur"),
    (r"grade 3/6 holosystolic murmur at the apex radiating to the axilla consistent with (known )?chronic mitral regurgitation",
     "an S3 gallop with a grade 2/6 systolic murmur at the apex from functional mitral regurgitation"),
    (r"grade III/VI systolic murmur best heard at the apex radiating to the axilla consistent with known mitral regurgitation",
     "displaced apical impulse with a known soft systolic murmur from functional mitral regurgitation, plus an S3 gallop"),
    (r"mild mitral systolic murmur consistent with known rheumatic disease",
     "mild systolic murmur consistent with known functional mitral regurgitation from ventricular dilation"),
    (r"soft systolic murmur consistent with known rheumatic mitral involvement",
     "soft systolic murmur consistent with known functional mitral regurgitation"),
    (r"mild systolic murmur consistent with known rheumatic valve disease",
     "mild systolic murmur consistent with known functional mitral regurgitation"),
    (r"Echo \(see imaging\) shows thickened mitral leaflets with mild[‐‑‒–-]moderate regurgitation, left atrial enlargement, LVEF 55%",
     "Echo shows a dilated left ventricle with global hypokinesis, LVEF 32%, mild functional mitral regurgitation from annular dilation, left atrial enlargement"),
    (r"Chronic rheumatic mitral valve disease with mild to moderate mitral regurgitation, leaflet thickening, left atrial enlargement, left ventricular ejection fraction 55%\. No significant aortic involvement\.",
     "Dilated cardiomyopathy with global hypokinesis, mild functional mitral regurgitation from annular dilation, left atrial enlargement, left ventricular ejection fraction 30%. No valve leaflet abnormality."),
    (r"[Cc]urrent valve lesion is consistent with known rheumatic pathology; murmur remains holosystolic at the apex radiating to the axilla, indicating mitral regurgitation\.",
     "Current findings are consistent with known dilated cardiomyopathy with secondary functional mitral regurgitation from ventricular dilation."),
    (r"progressive rheumatic mitral valve disease", "progressive dilated cardiomyopathy"),
    (r"chronic systolic dysfunction from rheumatic valvular disease", "chronic systolic dysfunction from dilated cardiomyopathy"),
    (r"chronic systolic dysfunction, rheumatic valvular disease,", "chronic systolic dysfunction from dilated cardiomyopathy,"),
    (r"Rheumatic valve disease is unchanged on recent echocardiogram", "Dilated cardiomyopathy is unchanged on recent echocardiogram"),
    (r"echocardiogram in 12 months per rheumatic valve disease protocol", "echocardiogram in 12 months per cardiomyopathy surveillance protocol"),
    (r"reassess valve severity", "reassess ventricular function"),
    (r"reassess valve status and atrial size", "reassess ventricular function and atrial size"),
    (r"He has a longstanding history of rheumatic fever in childhood, but no prior cardiac evaluations\.",
     "He has no history of rheumatic fever; the cause of his cardiomyopathy has never been fully established."),
    (r"valve damage, likely dating back to a bout of rheumatic fever in his childhood",
     "a weakened, dilated heart muscle of unclear original cause, first identified at that visit"),
    (r"flare of palpitations related to her heart valve disease", "flare of palpitations related to her cardiomyopathy"),
    (r"1\.\s*Continue secondary antibiotic prophylaxis with benzathine penicillin G 1\.2 million IU IM every 4 weeks\.\s*\n\s*2\.",
     "1."),
    (r"\d+\.\s*Continue benzathine penicillin G[^\n]*?for secondary prophylaxis\.\n?", ""),
    (r"Continue secondary prophylaxis for rheumatic fever and heart[‐‑‒–-]failure/rate[‐‑‒–-]control therapy as previously established",
     "Continue heart-failure and rate-control therapy as previously established"),
    (r"(?:\d+\.\s*)?[^.\n]*benzathine penicillin[^.\n]*\.\s?", ""),
    (r"the known mid[‐‑‒–-]?diastolic rumbling murmur with opening snap consistent with mitral stenosis",
     "an S3 gallop with a soft systolic murmur at the apex from functional mitral regurgitation"),
    (r"mid[‐‑‒–-]?diastolic rumbling murmur", "S3 gallop with a soft systolic murmur"),
    (r"consistent with mitral stenosis", "from functional mitral regurgitation"),
    (r"opening snap", "S3 gallop"),
    (r"mitral stenosis", "functional mitral regurgitation from ventricular dilation"),
    (r"Cardiac murmur consistent with known valvular lesion",
     "Cardiac exam consistent with known dilated cardiomyopathy (displaced apex beat, soft functional murmur, S3 gallop)"),
    (r"Continue secondary antibiotic prophylaxis \(e\.g\. benzathine penicillin\) and heart-failure/rate-control therapy as previously established",
     "Continue heart-failure-directed therapy (ACE inhibitor/ARB, beta-blocker, diuretic) and rate-control therapy as previously established"),
    # Catch-alls for any remaining rheumatic/valve wording this list didn't name explicitly.
    (r"[Rr]heumatic (mitral |aortic )?(valve |valvular )?(disease|pathology|fever|involvement|valv\b)", "underlying cardiomyopathy"),
    (r"[Rr]heumatic", "underlying cardiomyopathy-related"),
]

RHD_DIAGNOSIS_NAME_FIXES: List[Tuple[str, str, str]] = [
    # (name substring match, replacement name, replacement icd10)
    ("Rheumatic mitral valve disease (Cardiomyopathy)", "Dilated Cardiomyopathy", "I42.0"),
    ("Rheumatic Mitral Valve Disease, unspecified", "Dilated Cardiomyopathy, unspecified", "I42.9"),
    ("Rheumatic mitral valve disease", "Dilated Cardiomyopathy", "I42.0"),
    ("Rheumatic Mitral Valve Disease", "Dilated Cardiomyopathy", "I42.0"),
    ("Rheumatic aortic valve disease, unspecified", "Dilated Cardiomyopathy, unspecified", "I42.9"),
    ("Cardiomyopathy with mitral valve involvement", "Dilated Cardiomyopathy with functional mitral regurgitation", "I42.0"),
    ("Cardiomyopathy with unspecified valvular involvement", "Cardiomyopathy, unspecified", "I42.9"),
    ("Cardiomyopathy, mitral valve", "Dilated Cardiomyopathy", "I42.0"),
    ("Cardiomyopathy, unspecified valve status", "Cardiomyopathy, unspecified", "I42.9"),
    ("Chronic Heart Failure (due to rheumatic valvular disease)", "Chronic Heart Failure due to Dilated Cardiomyopathy", "I50.9"),
    ("Chronic Heart Failure, systolic, due to rheumatic valvular disease", "Chronic Heart Failure, systolic, due to dilated cardiomyopathy", "I50.9"),
]

RHD_PATIENTS = ("PT000124", "PT000136", "PT000288")
RHD_MED_DROP = ("benzathine penicillin",)

EPILEPSY_STABLE_SUBSTITUTIONS: List[Tuple[str, str]] = [
    # Full dosing clauses first (drug + dose + route + frequency in one match) so no
    # stale MS dose/route (e.g. "30 mcg subcutaneously once weekly") survives a plain
    # drug-name swap -- a name-only substitution below would otherwise leave the AED
    # carrying its predecessor's dosing, which reads as a nonsensical prescription.
    (r"(?:interferon beta[‐‑‒–-]?1a(?:\s*\(Rebif\))?|dimethyl fumarate|glatiramer(?: acetate)?)\s+[\d.]+\s*\S{1,4}\s*"
     r"(?:subcutaneously|intramuscularly|orally|SC|IM|PO)?\s*(?:once |twice |three times )?(?:daily|weekly)",
     "{aed_name} {aed_dose:g}{aed_unit} {aed_route} {aed_freq}"),
    (r"interferon beta[‐‑‒–-]?1a \(Rebif\)", "{aed_name}"),
    (r"interferon(?: beta)?(?:[‐‑‒–-]?1a)?", "{aed_name}"),
    (r"dimethyl fumarate", "{aed_name}"),
    (r"glatiramer(?: acetate)?", "{aed_name}"),
    (r"(?:\d+\.\s*)?[^.\n]*\bbaclofen\b[^.\n]*\.\s?", ""),
    (r"(?:\d+\.\s*)?[^.\n]*\bamantadine\b[^.\n]*\.\s?", ""),
    (r"disease[‐‑‒–-]modifying therapy", "anti-epileptic drug therapy"),
    (r"\bDMT\b", "AED regimen"),
    (r"[Mm]ultiple [Ss]clerosis \(MS\)", "Epilepsy"),
    (r"\bMS\b", "Epilepsy"),
    (r"relapsing[‐‑‒–-]remitting,?\s*", ""),
    (r"MRI (of )?brain(?: and| /)?(?: cervical)? spine (with|without)? ?(gadolinium)?[^.]*\.", "EEG showed no new interictal epileptiform activity."),
    (r"repeat MRI (of )?brain(?:/| and )(?:cervical )?spine", "repeat EEG"),
    (r"schedule (routine )?MRI (of )?brain(?:/| and )(?:cervical )?spine[^.]*\.", "schedule a repeat EEG at the referral hospital if breakthrough seizures recur."),
    (r"[Nn]o MRI (ordered|performed|required|indicated)[^.]*\.", "No further imaging indicated."),
    (r"new (or worsening )?(sensory changes?|visual (changes|loss|symptoms)|bladder (urgency|dysfunction))", "signs of a breakthrough seizure"),
    (r"(?:her|his) leg strength has improved since the last flare and (?:she|he) is able to ambulate more confidently with",
     "she has been using"),
    (r",?\s*(?:and )?gait has improved with the adjusted walking (?:frame|stick)", ""),
    (r"[Ss]chedule (?:brain and spinal|brain and cervical spine|brain/spine) MRI[^.]*\.",
     "Schedule a repeat EEG at the referral hospital if breakthrough seizures recur."),
    (r"No MRI brain/spine at this visit[^.]*\.", "No further imaging indicated at this visit; repeat EEG only if new seizures occur."),
    (r"no (new )?optic neuritis( signs)?", "no new visual symptoms"),
    (r"[Oo]ptic neuritis", "a visual symptom"),
    # Final safety net: any standalone "MRI" mention this list's sentence-level rules
    # didn't already rewrite, so no wrong-modality reference survives verbatim.
    (r"\bMRI\b", "EEG"),
]

MS_DRUG_KEYWORDS = ("interferon", "glatiramer", "dimethyl fumarate", "baclofen", "amantadine")

EPILEPSY_PATIENTS: Dict[str, Dict[str, Any]] = {
    "PT000006": {"first": "Fatima", "companion": "her husband", "aed": ("Levetiracetam", 500, "mg", "oral", "twice daily"),
                 "seizure": "focal seizures that sometimes spread to become bilateral tonic-clonic convulsions"},
    "PT000073": {"first": "Comfort", "companion": "her granddaughter", "aed": ("Levetiracetam", 500, "mg", "oral", "twice daily"),
                 "seizure": "focal seizures, sometimes followed by a brief period of one-sided weakness (Todd's paresis) that resolves within a day or two"},
    "PT000159": {"first": "Chantal", "companion": "her parents", "aed": ("Carbamazepine", 200, "mg", "oral", "twice daily"),
                 "seizure": "generalized tonic-clonic seizures"},
    "PT000175": {"first": "Alphonse", "companion": "his wife", "aed": ("Sodium valproate", 500, "mg", "oral", "twice daily"),
                 "seizure": "focal seizures with impaired awareness that sometimes progress to bilateral tonic-clonic seizures"},
    "PT000379": {"first": "Fabrice", "companion": None, "aed": ("Carbamazepine", 200, "mg", "oral", "twice daily"),
                 "seizure": "generalized tonic-clonic seizures"},
    "PT000465": {"first": "Grace", "companion": "a close friend", "aed": ("Phenobarbital", 60, "mg", "oral", "once daily"),
                 "seizure": "generalized tonic-clonic seizures"},
    "PT000495": {"first": "Ijeoma", "companion": None, "aed": ("Carbamazepine", 200, "mg", "oral", "twice daily"),
                 "seizure": "focal seizures with automatisms (lip-smacking, fumbling with her hands) that occasionally progress to a generalized convulsion"},
}

# idx -> event type, per patient. "new"/"exac" get a full authored rewrite;
# anything else gets the lighter phrase-level EPILEPSY_STABLE_SUBSTITUTIONS pass.
EPILEPSY_EVENT_TYPES: Dict[str, Dict[int, str]] = {
    "PT000006": {6: "new1", 7: "new2", 8: "stable", 10: "incidental", 11: "stable", 12: "exac", 13: "incidental", 14: "incidental", 15: "stable"},
    "PT000073": {1: "exac", 2: "stable", 3: "stable", 4: "exac", 5: "stable", 6: "stable", 8: "stable", 9: "stable"},
    "PT000159": {1: "new", 2: "stable", 3: "exac"},
    "PT000175": {1: "new", 2: "stable", 3: "stable", 4: "exac", 5: "stable", 6: "stable", 7: "exac", 8: "stable", 9: "incidental", 10: "stable", 11: "stable"},
    "PT000379": {1: "new", 2: "stable", 3: "stable", 4: "exac", 5: "stable", 6: "incidental", 7: "stable", 8: "stable"},
    "PT000465": {1: "new", 2: "stable", 3: "stable", 4: "exac", 5: "stable", 7: "exac"},
    "PT000495": {1: "new", 2: "stable", 3: "stable", 4: "exac", 5: "stable", 7: "stable", 8: "stable"},
}


def _apply_substitutions(text: str, substitutions: List[Tuple[str, str]], **fmt: Any) -> str:
    for pattern, replacement in substitutions:
        text = re.sub(pattern, replacement.format(**fmt) if fmt else replacement, text, flags=re.IGNORECASE)
    return text


def _walk_strings(obj: Any, fn) -> Any:
    """Applies fn to every string leaf in a JSON-like structure."""
    if isinstance(obj, str):
        return fn(obj)
    if isinstance(obj, list):
        return [_walk_strings(v, fn) for v in obj]
    if isinstance(obj, dict):
        return {k: _walk_strings(v, fn) for k, v in obj.items()}
    return obj


def fix_rhd_event(event: Dict[str, Any]) -> Dict[str, Any]:
    # Diagnosis names are fixed by exact substring match FIRST -- the generic
    # catch-all phrase substitutions below would otherwise mangle "Rheumatic
    # mitral valve disease (Cardiomyopathy)" into "underlying cardiomyopathy
    # (Cardiomyopathy)" before the exact-match lookup ever sees it.
    for diag in event["metadata"]["diagnoses"]:
        for match, name, icd in RHD_DIAGNOSIS_NAME_FIXES:
            if match in diag["name"]:
                diag["name"] = diag["name"].replace(match, name) if match != diag["name"] else name
                diag["icd10_code"] = icd
                break
    event = _walk_strings(event, lambda s: _apply_substitutions(s, RHD_SUBSTITUTIONS))
    event["medications"] = [m for m in event["medications"]
                             if not any(drop in m["drug_name"].lower() for drop in RHD_MED_DROP)]
    return event


def fix_rhd_plan_item(item: Dict[str, Any]) -> Dict[str, Any]:
    return _walk_strings(item, lambda s: _apply_substitutions(s, RHD_SUBSTITUTIONS))


def _aed_medication(profile: Dict[str, Any], duration: str = "indefinite") -> Dict[str, Any]:
    name, dose, unit, route, freq = profile["aed"]
    return {"drug_name": name, "dosage": float(dose), "dosage_unit": unit, "route": route,
            "frequency": freq, "duration": duration, "adherence_status_verified": True}


def _new_diagnosis_note(profile: Dict[str, Any], mrn: str) -> Dict[str, Any]:
    first, seizure = profile["first"], profile["seizure"]
    companion = profile.get("companion")
    witness = f"{companion} witnessed the episode and" if companion else f"{first}"
    name, dose, unit, _, freq = profile["aed"]
    return {
        "note": {
            "subjective": (
                f"{witness} brought {first} in after a witnessed seizure: {seizure.split(',')[0]}, lasting "
                f"under two minutes, with brief post-ictal confusion afterward. {first} has no memory of the "
                f"event itself. No prior seizures reported. No fever, head injury, or new medication changes."
            ),
            "objective": (
                "Vitals stable. Alert and fully oriented by the time of examination, mild fatigue. "
                "Neurological exam: no focal deficits, cranial nerves intact, strength 5/5 throughout, "
                "normal gait. No tongue laceration. No signs of infection or metabolic derangement on exam."
            ),
            "assessment": (
                f"New-onset seizure, most consistent with {seizure}. Basic labs (glucose, electrolytes) "
                "are unremarkable, making a metabolic cause unlikely. EEG and structural brain imaging "
                "arranged to exclude a secondary cause and characterize seizure type."
            ),
            "plan": (
                f"1. Start {name.lower()} {dose:g}{unit} {freq}.\n"
                "2. Refer for EEG and brain imaging at the referral hospital to exclude a structural or "
                "metabolic cause and characterize seizure type.\n"
                "3. Counsel on seizure first aid and safety precautions (avoiding open flames and deep "
                "water unsupervised, informing household members what to do during a seizure).\n"
                f"4. Educate {companion or first} on recognizing a seizure, when to seek emergency care "
                "(a seizure lasting over 5 minutes, repeated seizures without recovery in between, or "
                "injury during the event), and the importance of daily medication adherence.\n"
                "5. Follow-up in 4 weeks to assess seizure control and medication tolerance."
            ),
        },
        "medications": [_aed_medication(profile)],
        "imaging_results": [],
    }


def _exacerbation_note(profile: Dict[str, Any], trigger: str) -> Dict[str, Any]:
    first, seizure = profile["first"], profile["seizure"]
    companion = profile.get("companion")
    name, dose, unit, _, freq = profile["aed"]
    return {
        "note": {
            "subjective": (
                f"{(companion + ' reports') if companion else (first + ' reports')} a breakthrough seizure "
                f"in the past few days, consistent with {first}'s usual pattern of {seizure}. "
                f"{trigger.capitalize()} is the likely trigger. No injury during the event beyond mild "
                "fatigue and a brief period of confusion afterward, which has since resolved."
            ),
            "objective": (
                "Vitals stable. Neurological exam at this visit is at baseline: alert, no focal weakness, "
                "normal gait, no tongue laceration or other injury noted."
            ),
            "assessment": (
                f"Breakthrough seizure in the context of known epilepsy, likely precipitated by {trigger}. "
                "No evidence of infection or metabolic derangement to explain the event. Current AED dose "
                "reviewed for adequacy."
            ),
            "plan": (
                f"1. Continue {name.lower()} {dose:g}{unit} {freq}; reinforce strict adherence.\n"
                f"2. Address the likely trigger ({trigger}) directly with the patient/family.\n"
                "3. Reinforce seizure safety precautions and when to seek emergency care.\n"
                "4. Follow-up in 4 weeks, or sooner if seizures recur before then."
            ),
        },
        "medications": [_aed_medication(profile)],
        "imaging_results": [],
    }


TRIGGERS_BY_PATIENT: Dict[str, List[str]] = {
    "PT000006": ["a missed dose while juggling her other medications", "a recent stretch of poor sleep"],
    "PT000073": ["a febrile illness", "a missed dose"],
    "PT000159": ["a missed dose during a stressful stretch of coursework", "sleep deprivation"],
    "PT000175": ["a missed dose", "drinking alcohol at a family event"],
    "PT000379": ["a missed dose", "sleep deprivation from night shifts"],
    "PT000465": ["a missed dose", "a febrile illness"],
    "PT000495": ["a missed dose", "recent stress"],
}


def fix_epilepsy_event(event: Dict[str, Any], mrn: str, event_type: str, trigger_idx: List[int]) -> Dict[str, Any]:
    profile = EPILEPSY_PATIENTS[mrn]
    if event_type in ("new", "new1", "new2"):
        replacement = _new_diagnosis_note(profile, mrn)
    elif event_type == "exac":
        triggers = TRIGGERS_BY_PATIENT[mrn]
        trigger = triggers[trigger_idx[0] % len(triggers)]
        trigger_idx[0] += 1
        replacement = _exacerbation_note(profile, trigger)
    else:
        name, dose, unit, route, freq = profile["aed"]
        event = _walk_strings(event, lambda s: _apply_substitutions(
            s, EPILEPSY_STABLE_SUBSTITUTIONS, aed_name=name, aed_dose=dose, aed_unit=unit, aed_route=route, aed_freq=freq))
        event["medications"] = [m for m in event["medications"]
                                 if "no medication changes" not in m["drug_name"].lower()
                                 and not any(drug in m["drug_name"].lower() for drug in MS_DRUG_KEYWORDS)]
        if not any(name.lower() in m["drug_name"].lower() for m in event["medications"]):
            event["medications"].append(_aed_medication(profile))
        event["imaging_results"] = []
        event["metadata"]["diagnoses"] = _drop_ms_only_diagnoses(event["metadata"]["diagnoses"])
        return event

    event["note"]["note"]["subjective"] = replacement["note"]["subjective"]
    event["note"]["note"]["objective"] = replacement["note"]["objective"]
    event["note"]["note"]["assessment"] = replacement["note"]["assessment"]
    event["note"]["note"]["plan"] = replacement["note"]["plan"]
    event["medications"] = replacement["medications"]
    event["imaging_results"] = replacement["imaging_results"]
    event["metadata"]["diagnoses"] = _drop_ms_only_diagnoses(event["metadata"]["diagnoses"])
    return event


_MS_ONLY_DIAGNOSIS_NAMES = frozenset({"optic neuritis"})
_MS_DIAGNOSIS_NAME_SUBSTITUTIONS = [
    (r",?\s*relapsing[‐‑‒–-]remitting", ""),
    (r"\s*\(optic neuritis\)", ""),
    (r"[Ee]pilepsy relapse", "Epilepsy, acute exacerbation"),
]


def _drop_ms_only_diagnoses(diagnoses: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Removes a standalone diagnosis entry that only makes sense as an MS finding
    (e.g. 'Optic neuritis' as its own diagnosis, not just prose) -- the primary
    'Epilepsy' entry has already been fixed elsewhere and always stays. Also strips
    MS-specific qualifiers (relapsing-remitting, an '(optic neuritis)' aside) that
    leaked into the remaining Epilepsy diagnosis names themselves."""
    kept = [d for d in diagnoses if d["name"].strip().lower() not in _MS_ONLY_DIAGNOSIS_NAMES]
    for d in kept:
        d["name"] = _apply_substitutions(d["name"], _MS_DIAGNOSIS_NAME_SUBSTITUTIONS)
    return kept


PATIENTS_JSON_SUBSTITUTIONS = RHD_SUBSTITUTIONS + [
    (r"[Ee]xperiencing a temporary flare of hand weakness from her Epilepsy today, making typing difficult",
     "had a seizure a few hours ago and is still feeling drowsy and unsteady"),
]


def fix_patients_json(patients: List[Dict[str, Any]]) -> int:
    fixed = 0
    for p in patients:
        if p["mrn_no"] not in RHD_PATIENTS and p["mrn_no"] != "PT000465":
            continue
        before = json.dumps(p)
        p["proxy_details"] = p.get("proxy_details") and _apply_substitutions(p["proxy_details"], PATIENTS_JSON_SUBSTITUTIONS)
        for item in p.get("expected_event_timeline") or []:
            item["encounter_summary"] = _apply_substitutions(item["encounter_summary"], RHD_SUBSTITUTIONS)
            item["key_highlights"] = fix_rhd_plan_item(item["key_highlights"])
        if json.dumps(p) != before:
            fixed += 1
    return fixed


def fix_emr(emr: Dict[str, List[Dict[str, Any]]]) -> int:
    fixed = 0
    for mrn in RHD_PATIENTS:
        events = emr.get(mrn, [])
        for i, event in enumerate(events):
            before = json.dumps(event)
            events[i] = fix_rhd_event(event)
            if json.dumps(events[i]) != before:
                fixed += 1
    for mrn, idx_types in EPILEPSY_EVENT_TYPES.items():
        events = emr.get(mrn, [])
        trigger_idx = [0]
        for i, event in enumerate(events):
            idx = event["metadata"]["event_index"]
            if idx not in idx_types:
                continue
            before = json.dumps(event)
            events[i] = fix_epilepsy_event(event, mrn, idx_types[idx], trigger_idx)
            if json.dumps(events[i]) != before:
                fixed += 1
    return fixed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    patients = json.loads(PATIENTS_PATH.read_text(encoding="utf-8"))
    emr = json.loads(EMR_PATH.read_text(encoding="utf-8"))

    n_patients_fixed = fix_patients_json(patients)
    n_events_fixed = fix_emr(emr)
    print(f"patients.json: {n_patients_fixed} patient record(s) touched")
    print(f"emr.json: {n_events_fixed} event(s) touched")

    if args.dry_run:
        print("--dry-run: not writing files.")
        return

    PATIENTS_PATH.write_text(json.dumps(patients, indent=2, ensure_ascii=False), encoding="utf-8")
    EMR_PATH.write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {PATIENTS_PATH} and {EMR_PATH}")


if __name__ == "__main__":
    main()
