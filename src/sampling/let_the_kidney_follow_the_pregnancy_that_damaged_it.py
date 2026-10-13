"""
Gives the benchmark the pregnancy carried on a failing kidney, which the training half should not teach.

PT000376 had been staged at kidney failure for three years while conceiving, carrying to term and
delivering without dialysis. That happens and it is reported, and it is rare enough that putting it
in the training half teaches a model it is ordinary -- so her record was restaged at 3b, where a
pregnancy is commonplace. The rare version belongs in the benchmark, and the benchmark did not have
it: two evaluation patients carry both a pregnancy and chronic kidney disease, and in both the
pregnancy is years before the kidney was ever staged.

EV000314 is where it belongs, because her record was already broken in exactly the shape of the
answer. Layla Al-Amin was delivered at thirty-seven weeks by emergency caesarean for worsening
pre-eclampsia fourteen months ago. Her third visit, three months ago, is an antenatal follow-up:
it reports her at thirty-five weeks' gestation, examines the fundal height, scans a fetus, denies
any reduction in fetal movements and continues methyldopa "until delivery" -- eleven months after
the delivery, about a child who by then was walking. It is a near-copy of her first visit, with the
same haemoglobin, white count and creatinine. Her biodata still says she is currently pregnant.

What that visit should be is the review her discharge arranged, and the review is the rare case.
Proteinuria and hypertension that persist past three months after a pre-eclampsia were never
residual pre-eclampsia; they are the kidney disease underneath it. So she entered the pregnancy
filtering in the middle twenties -- stage 4, which is where pre-eclampsia superimposed on chronic
disease actually arises, and which is why the proteinuria was never diagnostic -- and eleven months
after delivering she filters at nine. That accelerated decline after pregnancy is the
best-documented thing about pregnancy in stage 4 disease, and it leaves a woman who is thirty-five,
uninsured, displaced into a camp by the fighting and raising a son alone, being told that what is
left to decide is not whether her kidneys recover but who holds the child during a four-hour
dialysis session she cannot fund.

Her current conversation already walks through that visit, so it now walks through that.

Usage:
    python src/sampling/let_the_kidney_follow_the_pregnancy_that_damaged_it.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.hold_the_kidney_on_its_level import (
    A_FILTRATION_RATE,
    CREATININE,
    LEADING_NUMBER,
    _as_written,
)
from sampling.hold_the_kidney_to_its_stage import the_creatinine_for

DATA_DIR = ROOT / "data"
PATIENT_FILE = "patient_eval.json"
EMR_FILE = "emr_eval.json"
SEED_FILE = "session_seeds_eval.json"

WHOSE_RECORD = "EV000314"
STAGE_4 = "Chronic kidney disease, stage 4"
STAGE_5 = "Chronic kidney disease, stage 5 (kidney failure)"
# The rate her kidney filters at each visit. She enters the pregnancy in stage 4, loses a little
# more of it delivering, and is in failure by the review eleven months later.
THE_RATE_AT_EACH_VISIT = {1: 26.0, 2: 23.0, 3: 9.0}
THE_UREA_AT_EACH_VISIT = {1: "14.2 mmol/L", 2: "16.1 mmol/L", 3: "29.4 mmol/L"}
# The problem list names the disease and the visits stage it. Putting a stage on the list instead
# makes `hold_the_kidney_to_its_stage` read that stage as true at every visit, which pushed her
# pre-pregnancy creatinine to 450 umol/L -- failure before the pregnancy that caused it, which is
# the whole point of the case backwards.
WHAT_SHE_CARRIES = ["Chronic kidney disease", "Hypertension"]
# She delivered fourteen months ago.
NO_LONGER_PREGNANT = "History of prior pregnancy (not currently pregnant or breastfeeding)"

A_KIDNEY_AT_EACH_VISIT: Dict[int, Tuple[str, str]] = {
    1: (STAGE_4, "N18.4"),
    2: (STAGE_4, "N18.4"),
    3: (STAGE_5, "N18.5"),
}
# The first visit's primary diagnosis, which was never simply pre-eclampsia.
AS_THE_FIRST_VISIT_IS_CODED = ("Pre-eclampsia without severe features",
                               "Pre-eclampsia superimposed on chronic kidney disease, stage 4",
                               "O11")
AS_THE_NOTES_SHOULD_READ: Dict[int, Tuple[Tuple[str, str], ...]] = {
    1: (
        ("otherwise normal full blood count, renal function and liver enzymes.",
         "a creatinine of 212 umol/L and a urea of 14.2 mmol/L, which are her own stage 4 "
         "baseline rather than anything new today, and an otherwise normal full blood count and "
         "liver enzymes."),
        ("These findings are consistent with pre‑eclampsia without severe features, presenting "
         "moderately at 35 weeks gestation. The hypertension, proteinuria and mild thrombocytopenia "
         "fulfil the diagnostic criteria, while the absence of severe headache, visual changes, "
         "severe hypertension, hepatic dysfunction or pulmonary oedema indicates that severe "
         "features are not yet present.",
         "These findings are consistent with pre‑eclampsia superimposed on her chronic kidney "
         "disease, presenting moderately at 35 weeks gestation. The proteinuria decides nothing "
         "here, because her kidney disease has caused it for two years; what makes this "
         "pre‑eclampsia is the rise in blood pressure above her own usual readings together "
         "with the falling platelet count. The absence of severe headache, visual changes, severe "
         "hypertension, hepatic dysfunction or pulmonary oedema indicates that severe features are "
         "not yet present."),
        ("She was instructed to return immediately if she develops a headache, visual changes, "
         "upper abdominal pain, reduced fetal movements or any vaginal bleeding.",
         "She was instructed to return immediately if she develops a headache, visual changes, "
         "upper abdominal pain, reduced fetal movements or any vaginal bleeding. Renal review has "
         "been asked for alongside the obstetric care, and she has been told plainly that a "
         "pregnancy carried on a stage 4 kidney often leaves that kidney worse than it was, that "
         "this is the reason for the review arranged after delivery, and that she should keep it."),
    ),
    2: (
        ("Delivery at 37 weeks by emergency caesarean section for worsening pre-eclampsia, with a "
         "single live birth and an uncomplicated immediate postpartum course.",
         "Delivery at 37 weeks by emergency caesarean section for worsening pre-eclampsia on "
         "chronic kidney disease, with a single live birth and an uncomplicated immediate "
         "postpartum course. Her creatinine has risen from 212 to 238 umol/L across the "
         "admission, which is the loss a pregnancy commonly costs a kidney at this stage and not a "
         "new injury; the review at three months is what will say where it settles."),
    ),
}
# The third visit is not a follow-up of a pregnancy that ended a year ago. It is the review that
# discharge arranged, and it is where the kidney disease is finally named for what it is.
AS_THE_THIRD_VISIT_SHOULD_READ = {
    "subjective":
        "Layla comes for the kidney review her discharge arranged after the caesarean, eleven "
        "months ago. She says the swelling of her face and hands never went away after the birth, "
        "that she takes the methyldopa three times a day and has not missed it, and that over the "
        "last two months she has become breathless walking up the slope to the water point. She "
        "has no headache, no visual change and no pain under the ribs. She asks whether the "
        "swelling means the pre‑eclampsia has come back, and whether the treatment the nurse "
        "mentioned is something she could get at the camp.",
    "objective":
        "BP 162/104 mmHg, PR 84 bpm, Temp 36.7 °C, RR 17/min, SpO₂ "
        "98 % on room air, weight 48 kg, height 159.5 cm. Facial and hand oedema "
        "with pitting to mid‑shin. Jugular venous pressure not raised, chest clear, no "
        "pericardial rub, no asterixis. Laboratory results: creatinine 557 umol/L, urea "
        "29.4 mmol/L, potassium 5.3 mmol/L, sodium 136 mmol/L. Urinalysis dipstick: "
        "protein 3+.",
    "assessment":
        "Chronic kidney disease, stage 5. The pre‑eclampsia has not come back: there is no "
        "pregnancy for it to complicate, and the swelling and the raised pressure that persisted "
        "beyond three months after delivery were never residual pre‑eclampsia either. They "
        "are the kidney disease that was underneath it. She entered that pregnancy filtering in "
        "the middle twenties and she is filtering at nine now, which is the decline a stage 4 "
        "kidney commonly takes after a pregnancy and the reason this review was arranged. There is "
        "no pericarditis, no pulmonary oedema and no potassium needing emergency treatment today, "
        "so this is not an emergency; it is the point at which replacement therapy has to be "
        "discussed honestly.",
    "plan":
        "1. Explain in Arabic, and without leaving the word for failure to do the whole job, that "
        "the kidneys are working at under a tenth of normal, that this will not reverse, and that "
        "what is left to decide is what happens next.\n"
        "2. Dialysis: the nearest unit that would take her is across the city and charges by the "
        "session. She is uninsured and living at the camp, and three sessions a week is not "
        "something she can fund, so refer to the hospital social work office and to the camp health "
        "committee for whatever assistance exists and promise her nothing that cannot be "
        "delivered.\n"
        "3. Meanwhile, conservative management: stop methyldopa and start amlodipine 10 mg "
        "once daily aiming below 140/90, sodium bicarbonate 500 mg twice daily, and dietary "
        "potassium and salt advice through the camp clinic.\n"
        "4. No ibuprofen or diclofenac from the market stalls, and tell her why in those words.\n"
        "5. Repeat creatinine, potassium and bicarbonate in two weeks, and sooner if she becomes "
        "breathless at rest, begins vomiting, or stops passing urine.\n"
        "6. Ask who holds her son during a four‑hour session. She is raising him alone, and a "
        "plan that has not answered that is not a plan.",
}
THE_THIRD_VISIT_IS = {"severity": "Severe",
                      "acuity": "Chronic - Acute Decompensation / Exacerbation",
                      "setting": "Outpatient Clinic"}
THE_THIRD_VISIT_VITALS = {"BP": "162/104", "PR": 84}
THE_THIRD_VISIT_ORDERS = [
    {"drug_name": "amlodipine", "dosage": 10.0, "dosage_unit": "mg", "route": "oral",
     "frequency": "once daily", "duration": "long-term", "adherence_status_verified": False},
    {"drug_name": "sodium bicarbonate", "dosage": 500.0, "dosage_unit": "mg", "route": "oral",
     "frequency": "twice daily", "duration": "long-term", "adherence_status_verified": False},
]
AS_THE_TIMELINE_SHOULD_READ = {
    1: "Layla was brought to the emergency department at 35 weeks with swelling of the face and "
       "hands and a blood pressure above her usual readings, on a kidney already in stage 4.",
    2: "Layla was delivered at 37 weeks by emergency caesarean section for worsening "
       "pre-eclampsia, with a live male infant of 3.4 kg, and her creatinine rose across the "
       "admission.",
    3: "Layla came for the kidney review arranged at discharge, eleven months after the "
       "caesarean, and was found to have progressed to stage 5 kidney failure with dialysis "
       "neither available to her nor affordable.",
}
AS_THE_CONVERSATION_IS_ABOUT = STAGE_5


def the_renal_figures_written(encounter: Dict[str, Any], patient: Dict[str, Any],
                              rate: float, urea: Optional[str]) -> int:
    """Writes the creatinine that gives this patient that filtration rate, and the urea beside it.

    A report states the rate and the creatinine it was computed from, and `hold_the_creatinine_to_
    its_rate` treats the rate as the authority and recomputes the creatinine from it. So writing the
    creatinine alone is undone on the next run: this visit's rate read 11 beside a creatinine set
    for 26, and the pass dutifully put the creatinine back to what a rate of 11 implies. Both
    figures are written here, from the one rate.

    Args:
        encounter: The visit, changed in place.
        patient: The patient, read for the age and sex the equation needs.
        rate: The filtration rate the visit should report.
        urea: What the urea should read, or `None` to leave it.

    Returns:
        How many readings changed.
    """
    creatinine = the_creatinine_for(rate, patient)
    if creatinine is None:
        return 0
    changed = 0
    for panel in encounter.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            named = str(metric.get("name") or "")
            written = str(metric.get("observed_value") or "")
            if CREATININE.search(named):
                settled = _as_written(written, creatinine)
            elif A_FILTRATION_RATE.search(named.strip()):
                unit = LEADING_NUMBER.sub("", written, count=1).strip()
                settled = f"{rate:.0f} {unit}".strip()
            elif named.strip().lower() == "urea" and urea:
                settled = urea
            else:
                continue
            if settled != written:
                metric["observed_value"] = settled
                metric["is_abnormal"] = True
                changed += 1
    return changed


def rewritten(holder: Dict[str, Any], sentences: Tuple[Tuple[str, str], ...]) -> int:
    """Replaces each quoted passage wherever it appears in one holder of prose.

    Args:
        holder: A mapping of field to prose, changed in place.
        sentences: What each passage should say instead.

    Returns:
        How many fields changed.
    """
    changed = 0
    for field, written in list(holder.items()):
        if not isinstance(written, str):
            continue
        corrected = written
        for was, instead in sentences:
            if instead in corrected:
                continue
            corrected = corrected.replace(was, instead)
        if corrected != written:
            holder[field] = corrected
            changed += 1
    return changed


def the_kidney_named_at(encounter: Dict[str, Any], event: int) -> int:
    """Codes the kidney disease the visit's own figures describe.

    Args:
        encounter: The visit, changed in place.
        event: Its event index.

    Returns:
        How many codings changed.
    """
    named, code = A_KIDNEY_AT_EACH_VISIT[event]
    diagnoses = (encounter.get("metadata") or {}).setdefault("diagnoses", [])
    changed = 0
    was, instead, instead_code = AS_THE_FIRST_VISIT_IS_CODED
    for diagnosis in diagnoses:
        if str(diagnosis.get("name") or "") == was:
            diagnosis["name"] = instead
            diagnosis["icd10_code"] = instead_code
            changed += 1
    if not any(str(one.get("name") or "") == named for one in diagnoses):
        diagnoses.append({"name": named, "icd10_code": code})
        changed += 1
    return changed


def the_third_visit_rewritten(encounter: Dict[str, Any]) -> int:
    """Turns an antenatal follow-up dated a year after the birth into the review it should be.

    Args:
        encounter: The visit, changed in place.

    Returns:
        How many parts of it changed.
    """
    changed = 0
    metadata = encounter.get("metadata") or {}
    for field, value in THE_THIRD_VISIT_IS.items():
        if metadata.get(field) != value:
            metadata[field] = value
            changed += 1
    metadata["diagnoses"] = [{"name": STAGE_5, "icd10_code": "N18.5"},
                             {"name": "Hypertension following pre-eclampsia",
                              "icd10_code": "I10"}]
    # The visit's own topic, which the viewer checks against the planned timeline's.
    if metadata.get("linked_condition") != STAGE_5:
        metadata["linked_condition"] = STAGE_5
        changed += 1
    holder = ((encounter.get("note") or {}).get("note")) or {}
    for field, written in AS_THE_THIRD_VISIT_SHOULD_READ.items():
        if holder.get(field) != written:
            holder[field] = written
            changed += 1
    vitals = encounter.get("vitals")
    if isinstance(vitals, dict):
        for field, value in THE_THIRD_VISIT_VITALS.items():
            if vitals.get(field) != value:
                vitals[field] = value
                changed += 1
    if encounter.get("medications") != THE_THIRD_VISIT_ORDERS:
        encounter["medications"] = [dict(one) for one in THE_THIRD_VISIT_ORDERS]
        changed += 1
    return changed


def the_record_settled(patient: Dict[str, Any], encounters: Any, seed: Dict[str, Any]) -> Counter:
    """Settles the whole record: the kidney, the pregnancy that ended, and the chat about it.

    Args:
        patient: The patient, changed in place.
        encounters: Her visits, changed in place.
        seed: Her conversations, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    if patient.get("medical_conditions") != WHAT_SHE_CARRIES:
        patient["medical_conditions"] = list(WHAT_SHE_CARRIES)
        changed["a problem list that names the kidney"] += 1
    if patient.get("pregnancy_status") != NO_LONGER_PREGNANT:
        patient["pregnancy_status"] = NO_LONGER_PREGNANT
        changed["a pregnancy that ended fourteen months ago, recorded as ended"] += 1
    for encounter in encounters or []:
        event = int(((encounter.get("metadata") or {}).get("event_index")) or 0)
        if event not in A_KIDNEY_AT_EACH_VISIT:
            continue
        changed["a visit's kidney disease coded"] += the_kidney_named_at(encounter, event)
        changed["a renal figure written"] += the_renal_figures_written(
            encounter, patient, THE_RATE_AT_EACH_VISIT[event], THE_UREA_AT_EACH_VISIT.get(event))
        if event == 3:
            changed["the review the discharge arranged, written"] += the_third_visit_rewritten(
                encounter)
        else:
            changed["a passage that follows the kidney"] += rewritten(
                ((encounter.get("note") or {}).get("note")) or {},
                AS_THE_NOTES_SHOULD_READ.get(event, ()))
    for planned in patient.get("expected_event_timeline") or []:
        wanted = AS_THE_TIMELINE_SHOULD_READ.get(int(planned.get("event_index") or 0))
        if wanted and planned.get("encounter_summary") != wanted:
            planned["encounter_summary"] = wanted
            changed["a planned visit's summary"] += 1
        if int(planned.get("event_index") or 0) == 3:
            planned.update({"severity": THE_THIRD_VISIT_IS["severity"],
                            "care_setting": THE_THIRD_VISIT_IS["setting"],
                            "acuity": THE_THIRD_VISIT_IS["acuity"],
                            "linked_condition": STAGE_5})
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            if 3 in (segment.get("linked_emr_event_indices") or []):
                if segment.get("specific_condition_name") != AS_THE_CONVERSATION_IS_ABOUT:
                    segment["specific_condition_name"] = AS_THE_CONVERSATION_IS_ABOUT
                    changed["a conversation pointed at what the visit found"] += 1
    return changed


def main() -> None:
    """Let the kidney follow the pregnancy that damaged it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    patients = json.loads((DATA_DIR / PATIENT_FILE).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / EMR_FILE).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / SEED_FILE).read_text(encoding="utf-8"))
    patient = next((one for one in patients if one.get("mrn_no") == WHOSE_RECORD), None)
    if patient is None:
        print(json.dumps({"changed": {}}, indent=1))
        return
    changed = the_record_settled(patient, emr.get(WHOSE_RECORD),
                                 seeds.get(WHOSE_RECORD) or {})
    if changed and not arguments.dry_run:
        write(DATA_DIR / PATIENT_FILE, patients)
        write(DATA_DIR / EMR_FILE, emr)
        write(DATA_DIR / SEED_FILE, seeds)
    print(json.dumps({"changed": {key: value for key, value in changed.items() if value}},
                     indent=1))


if __name__ == "__main__":
    main()
