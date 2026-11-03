"""Give PT001205's diabetes walkthrough the diabetes visit it walks through.

Nomvula Ngcobo is 72, carries Type 2 Diabetes Mellitus and Hypertension on her problem list, and
her record holds one visit: a five-night admission for acute pyelonephritis eight months before
her only conversation. That conversation is a walkthrough of her diabetes, and it cites the
admission, because the admission is the only thing there is to cite.

Every other crossed citation in this corpus was repaired by moving the citation to the visit the
record already held, and here there is none: the record carries the diagnosis and no encounter for
it. It does more than carry it. The admission's own discharge plan ends "Continue routine
antihypertensive and diabetic medications as previously prescribed", which asserts a diabetic
regimen prescribed at a visit that is not on the chart, and names neither drug. The gap is the
record's, not the conversation's, so the visit the chart already asserts is written down.

It is a chronic-care review eight months before the admission, at the outpatient clinic her record
puts 16 km away: the diabetes was found at a community screening outreach about two years earlier
and she has taken metformin since, which is how a rural patient of her age and means is diagnosed
without a facility encounter to show for it. Control is sub-optimal, her pressure is above target
on amlodipine alone, and her filtration is mildly down with a raised albumin-creatinine ratio --
which is what leaves her discharge creatinine eight months later settling at 100 µmol/L rather
than returning to normal. The visit is Stable at a routine follow-up, which is what 241 of the
corpus's 249 outpatient diabetes follow-ups are, so the segment takes that severity from it under
`let_a_walkthrough_be_graded_by_the_visit_it_explains`, and the brief quotes the new visit's
summary in place of the admission's.

The admission keeps its citation-free place in the record, renumbered to the second event, and its
one slip is corrected while the file is open: a narrative that steps the antibiotic down to oral
cefixime in three places closes by calling it "oral nitrofurantoin", a drug that does not reach
renal tissue and is the one antibiotic pyelonephritis must not be stepped down to.

Usage:
    python src/sampling/let_a_walkthrough_have_the_visit_it_walks_through.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
THE_RECORD = "PT001205"
THE_WALKTHROUGH = ("S-001", "SEG-02")
THE_ADMISSION_STEPPED_DOWN_TO = ("safe step‑down to oral nitrofurantoin before discharge",
                                 "safe step‑down to oral cefixime before discharge")

# The summary names its own diagnosis, which 7,428 of the corpus's 9,582 timeline entries do, and
# the brief quotes it verbatim, so both are kept in step with this one string.
THE_VISIT_SUMMARY = (
    "Nomvula attended the chronic-care clinic for routine review of her Type 2 Diabetes Mellitus, "
    "found at a community screening outreach about two years earlier and treated with metformin "
    "since. Control was sub-optimal (HbA1c 8.9 %, random glucose 11.4 mmol/L) and her blood "
    "pressure was above target at 142/84 mmHg on amlodipine alone. Filtration was mildly reduced "
    "with a raised urine albumin-creatinine ratio, so a repeat sample and a retinal screening "
    "referral were arranged and her metformin and amlodipine were continued unchanged."
)

THE_PLANNED_VISIT: Dict[str, Any] = {
    "event_index": 1,
    "planned_date_offset": "-14 months",
    "care_setting": "Outpatient Clinic",
    "severity": "Stable",
    "acuity": "Chronic - Stable / Routine Follow-up",
    "is_condition_related": True,
    "linked_condition": "Type 2 Diabetes Mellitus",
    "encounter_summary": THE_VISIT_SUMMARY,
    "key_highlights": {
        "diagnosis_highlights": ["Type 2 Diabetes Mellitus"],
        "vitals_highlights": ["Blood pressure above target"],
        "lab_highlights": ["Hemoglobin A1c: elevated above target",
                           "Electrolytes and Renal Function: mildly reduced filtration",
                           "Urine Albumin-Creatinine Ratio: raised"],
        "imaging_highlights": [],
        "medication_highlights": ["metformin 500 mg twice daily", "amlodipine 5 mg once daily"],
        "note_highlights": ["Diagnosed at a community screening outreach and on metformin since"],
    },
}

THE_VISIT: Dict[str, Any] = {
    "metadata": {
        "mrn_no": THE_RECORD,
        "event_index": 1,
        "date_offset": "-14 months",
        "setting": "Outpatient Clinic",
        "severity": "Stable",
        "acuity": "Chronic - Stable / Routine Follow-up",
        "is_condition_related": True,
        "linked_condition": "Type 2 Diabetes Mellitus",
        "diagnoses": [{"name": "Type 2 Diabetes Mellitus", "icd10_code": "E11.9"},
                      {"name": "Essential hypertension", "icd10_code": "I10"}],
    },
    "vitals": {"BP": "142/84", "PR": 76, "Temp_celsius": 36.6, "RR": 16,
               "oxygen_saturation_pct": 98, "weight_kg": 56.2, "muac_cm": None, "head_cm": None,
               "height_cm": 171.1},
    "note": {
        "note_type": "Outpatient SOAP Note (Fresh/Outpatient visits)",
        "author_role": {"name": "Dr. Karabo Nkosi", "sex": "F",
                        "specialty": "General Practitioner / Family Medicine",
                        "facility_tier": "Primary Health Centre"},
        "note": {
            "subjective": "Nomvula attends for chronic-care review with the adult child who "
                          "manages her medicines. The diabetes was found at a community screening "
                          "outreach in her ward about two years ago and she was started on "
                          "metformin the same day; she has taken it since, missing doses in the "
                          "weeks when the tablets run out before she can reach the clinic. There "
                          "is no glucose meter at home -- the strips cost more than the family "
                          "can carry -- so there are no home readings to review. She also takes a "
                          "preparation from a local inyanga alongside the tablets. No thirst at "
                          "night, no weight change she has noticed, no dizziness, no "
                          "hypoglycaemic episodes and no falls. Close work at the sewing machine "
                          "has become harder over the past year and she threads a needle only in "
                          "daylight now. The clinic is 16 km away and the transport fare decides "
                          "when she comes.",
            "objective": "Vitals on arrival: BP 142/84 mmHg, PR 76 bpm, Temp "
                         "36.6 °C, RR 16 breaths/min, SpO₂ 98 %. Weight "
                         "56.2 kg, height 171.1 cm, BMI ≈19.2 kg/m². "
                         "Chest clear, heart sounds normal with no murmur, no peripheral oedema. "
                         "Feet: skin intact with no ulceration or callus, dorsalis pedis and "
                         "posterior tibial pulses present bilaterally, sensation intact to the "
                         "10 g monofilament at all sites. No retinal examination possible on "
                         "site. Laboratory review shows HbA1c 8.9 % (high), random glucose "
                         "11.4 mmol/L (high), creatinine 84 µmol/L with an "
                         "estimated filtration of 64 mL/min/1.73m², potassium "
                         "4.1 mmol/L and a urine albumin-creatinine ratio of "
                         "8 mg/mmol (raised).",
            "assessment": "Type 2 Diabetes Mellitus with sub-optimal glycaemic control and "
                          "no acute complication: the feet are intact and there is no symptom of "
                          "decompensation. Hypertension is above target on amlodipine alone. "
                          "Filtration is mildly reduced and the albumin-creatinine ratio is "
                          "raised, which together suggest early diabetic kidney disease and want "
                          "a repeat sample before the label is applied. Her build is lean and she "
                          "lives 16 km from the clinic with no means of treating a "
                          "hypoglycaemic episode at home, so a sulfonylurea is not the right way "
                          "to tighten control here. The reading difficulty at close range is what "
                          "a retinal screen is for.",
            "plan": "1. Continue metformin 500 mg orally twice daily, kept at this dose for "
                    "the reduced filtration rather than titrated up.\n2. Continue amlodipine "
                    "5 mg orally once daily; target below 140/90 mmHg.\n3. Repeat the "
                    "urine albumin-creatinine ratio with creatinine and potassium in 3 months; "
                    "start enalapril 5 mg once daily at that visit if the ratio is confirmed "
                    "raised and the creatinine is stable, with a further creatinine and potassium "
                    "two weeks after starting it.\n4. Refer to the district hospital eye clinic "
                    "for retinal screening.\n5. Repeat HbA1c in 3 months.\n6. Dietary "
                    "counselling given in Zulu with the adult child present, focused on portion "
                    "size and on the maize-meal portion rather than on foods the household cannot "
                    "replace.\n7. Issue three months of metformin and amlodipine together so a "
                    "single journey covers both refills.\n8. Ask that the inyanga's preparation be "
                    "brought to the next visit so it can be checked against the tablets, without "
                    "asking her to stop it.\n9. Return in 3 months, or sooner for thirst at "
                    "night, confusion, a foot wound that does not close, or burning on passing "
                    "urine.",
        },
    },
    "lab_results": [
        {"specimen": "Whole Blood / Serum", "panel_name": "Hemoglobin A1c",
         "metrics": [{"name": "HbA1c", "observed_value": "8.9 %", "reference_range": "<6.5 %",
                      "is_abnormal": True},
                     {"name": "Random glucose", "observed_value": "11.4 mmol/L",
                      "reference_range": "3.9-7.8 mmol/L", "is_abnormal": True}],
         "indication": "Routine monitoring of diabetes control."},
        {"specimen": "Whole Blood / Serum", "panel_name": "Electrolytes and Renal Function",
         "metrics": [{"name": "Creatinine", "observed_value": "84 µmol/L",
                      "reference_range": "44-80 µmol/L", "is_abnormal": True},
                     {"name": "Sodium", "observed_value": "139 mmol/L",
                      "reference_range": "135-145 mmol/L", "is_abnormal": False},
                     {"name": "Potassium", "observed_value": "4.1 mmol/L",
                      "reference_range": "3.5-5.0 mmol/L", "is_abnormal": False},
                     {"name": "Chloride", "observed_value": "103 mmol/L",
                      "reference_range": "98-106 mmol/L", "is_abnormal": False},
                     {"name": "Bicarbonate", "observed_value": "25 mmol/L",
                      "reference_range": "22-29 mmol/L", "is_abnormal": False},
                     {"name": "Urea", "observed_value": "6.4 mmol/L",
                      "reference_range": "2.5-7.1 mmol/L", "is_abnormal": False},
                     {"name": "Estimated Glomerular Filtration Rate",
                      "observed_value": "64 mL/min/1.73m2",
                      "reference_range": ">90 mL/min/1.73m2", "is_abnormal": True}],
         "indication": "Baseline renal function before any change to her diabetic or "
                       "antihypertensive regimen."},
        {"specimen": "Random Urine / 24hr Urine", "panel_name": "Urine Albumin-Creatinine Ratio",
         "metrics": [{"name": "ACR", "observed_value": "8 mg/mmol",
                      "reference_range": "<3 mg/mmol", "is_abnormal": True}],
         "indication": "Annual screening for diabetic kidney disease."},
    ],
    "imaging_results": [],
    "medications": [
        {"drug_name": "metformin", "dosage": 500.0, "dosage_unit": "mg", "route": "oral",
         "frequency": "twice daily", "duration": "indefinite", "adherence_status_verified": True},
        {"drug_name": "amlodipine", "dosage": 5.0, "dosage_unit": "mg", "route": "oral",
         "frequency": "once daily", "duration": "indefinite", "adherence_status_verified": True},
    ],
    "is_refined": True,
}


def the_visit_is_on_the_chart(encounters: List[Dict[str, Any]]) -> bool:
    """Whether the diabetes review is already the first thing on this record."""
    return bool(encounters) and encounters[0]["metadata"]["linked_condition"] == (
        THE_VISIT["metadata"]["linked_condition"])


def the_visit_written_down(encounters: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The record with the diabetes review first and the admission renumbered after it.

    Args:
        encounters: The record's visits, oldest first.

    Returns:
        A new list. `event_index` is a stable identifier the conversations cite, so the admission
        takes the next one rather than keeping an index now in front of it.
    """
    renumbered = []
    for position, encounter in enumerate(encounters, start=2):
        moved = json.loads(json.dumps(encounter))
        moved["metadata"]["event_index"] = position
        renumbered.append(moved)
    return [json.loads(json.dumps(THE_VISIT))] + renumbered


def the_timeline_written_down(planned: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The header's planned timeline with the diabetes review first, renumbered to match."""
    renumbered = []
    for position, entry in enumerate(planned, start=2):
        moved = dict(entry)
        moved["event_index"] = position
        renumbered.append(moved)
    return [json.loads(json.dumps(THE_PLANNED_VISIT))] + renumbered


def the_quote_replaced(details: str, instead: str) -> str:
    """Quote the visit the walkthrough now cites, in the brief's own sentence.

    Args:
        details: The segment's brief.
        instead: The summary of the visit it cites.

    Returns:
        The brief with the quoted summary replaced, unchanged where it quotes something else.
    """
    opens = 'What actually happened then: "'
    start = details.find(opens)
    if start < 0:
        return details
    body = start + len(opens)
    closes = details.find('"', body)
    if closes < 0:
        return details
    return details[:body] + instead + details[closes:]


def the_segment_at(seeds: Dict[str, Any], mrn: str,
                   where: Tuple[str, str]) -> Optional[Dict[str, Any]]:
    """One record's segment, by the session and segment ids that name it."""
    session_id, segment_id = where
    for session in (seeds.get(mrn) or {}).get("sessions") or []:
        if session.get("session_id") != session_id:
            continue
        return next((segment for segment in session.get("segments") or []
                     if segment.get("segment_id") == segment_id), None)
    return None


def _settle(dry_run: bool) -> Dict[str, int]:
    """Write the visit down, renumber what follows it, and regrade the walkthrough."""
    patients = json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8"))
    counted = {"a visit the chart asserted and did not hold": 0,
               "a walkthrough regraded by the visit it explains": 0,
               "a summary and the brief quoting it brought back into step": 0,
               "a step-down to the one antibiotic pyelonephritis forbids": 0}
    encounters = emr.get(THE_RECORD) or []
    if not the_visit_is_on_the_chart(encounters):
        emr[THE_RECORD] = the_visit_written_down(encounters)
        patient = next(row for row in patients if row["mrn_no"] == THE_RECORD)
        patient["expected_event_timeline"] = the_timeline_written_down(
            patient.get("expected_event_timeline") or [])
        patient["expected_num_encounters"] = len(emr[THE_RECORD])
        counted["a visit the chart asserted and did not hold"] = 1
        segment = the_segment_at(seeds, THE_RECORD, THE_WALKTHROUGH)
        if segment is not None:
            segment["severity"] = THE_VISIT["metadata"]["severity"]
            segment["details"] = the_quote_replaced(str(segment.get("details") or ""),
                                                    THE_VISIT_SUMMARY)
            counted["a walkthrough regraded by the visit it explains"] = 1
    planned = next((entry for entry in
                    next(row for row in patients if row["mrn_no"] == THE_RECORD)
                    ["expected_event_timeline"] if entry["event_index"] == 1), None)
    if planned is not None and planned["encounter_summary"] != THE_VISIT_SUMMARY:
        planned["encounter_summary"] = THE_VISIT_SUMMARY
        segment = the_segment_at(seeds, THE_RECORD, THE_WALKTHROUGH)
        if segment is not None:
            segment["details"] = the_quote_replaced(str(segment.get("details") or ""),
                                                    THE_VISIT_SUMMARY)
        counted["a summary and the brief quoting it brought back into step"] = 1
    stepped_down, to_cefixime = THE_ADMISSION_STEPPED_DOWN_TO
    for encounter in emr.get(THE_RECORD) or []:
        narrative = (encounter.get("note") or {}).get("note") or {}
        if stepped_down in str(narrative.get("hospital_course_narrative") or ""):
            narrative["hospital_course_narrative"] = narrative[
                "hospital_course_narrative"].replace(stepped_down, to_cefixime)
            counted["a step-down to the one antibiotic pyelonephritis forbids"] = 1
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        for named, held in (("patients.json", patients), ("emr.json", emr),
                            ("session_seeds.json", seeds)):
            write(DATA_DIR / named, held)
    return counted


def main() -> None:
    """Give PT001205's diabetes walkthrough the diabetes visit it walks through."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_settle(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
