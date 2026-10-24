"""
Lets each note name only the illnesses its own record holds.

Four notes reason about a disease the patient does not have, or omit the one the visit measured.

A man with Alzheimer's disease and Parkinson's disease, whose blood pressure that morning was
116/76 and whose only drug is donepezil, has a plan that reviews his antihypertensive regimen,
repeats his creatinine to assess the renal impact of medications, and watches his ankles to gauge
heart-failure control. He has no hypertension, no kidney disease and no heart failure. The ankle
oedema is real -- the examination records it -- so the line that watches it stays and loses only the
diagnosis it assumed; the other two lines are replaced by the monitoring donepezil and a dementia
actually need.

A twenty-four-year-old dialysed for stage 5 kidney failure, whose problem list is kidney disease
and epilepsy, has an assessment attributing his anaemia and proteinuria to longstanding
hypertensive-diabetic renal disease. He has neither, and at twenty-four neither would have done it;
a glomerular disease would, which is what a proteinuria of 3+ and an albumin-to-creatinine ratio of
43 say.

A woman reviewed for a depressive episode has an assessment calling her co-morbid chronic kidney
disease and type 2 diabetes biochemically stable, on a panel reporting a creatinine of 53 and a
filtration rate of 107, with no glucose measured at all. Her kidney disease begins four months
later, at a filtration rate of 34; on the day of this visit her renal function was normal, so the
assessment says that instead, and the plan stops claiming to monitor a glycaemic control it ordered
no test for.

A seventy-seven-year-old treated for pneumonia has an assessment listing five background conditions
and leaving out the stage 5 kidney failure measured at that same visit -- a creatinine of 656 and a
filtration rate of 7 -- which is both the most serious thing he carries and the reason his
amoxicillin cannot be dosed at a gram three times a day. The clause names it, and the dose comes
down to 500 mg, in the order, in the sentence that prescribes it and in the medication highlight
the timeline quotes.

Then twenty-five more passages of the same kind, found by reading every note that says a patient is
already on a standing treatment and asking what the record holds for it.

Thirteen continue, maintain or reinforce adherence to an antihypertensive regimen for a patient with
no hypertension on the list, no pressure-lowering drug anywhere in the record, and in four cases not
one raised reading. One of them is at a visit for persistent low blood pressure, where the note
blames the postural fall on a regimen the patient is not on while the only drug he is on raises the
pressure. Another is a twenty-six-year-old admitted with encephalitis and an empty problem list, told
to continue lisinopril and metformin. A third carries four whole sections -- hypertension, type 2
diabetes with metformin, dyslipidaemia with a statin, obesity -- beside a problem list naming one
cancer; the obesity is the one the record supports, at ninety-two kilograms and 164 cm, so it keeps
its section and the other three go. A fourth assesses stable chronic kidney disease, stable
ulcerative colitis and stable hypertension in a man whose record measures no creatinine at all.

Two more blame a kidney failure on a disease the patient does not have, as the twenty-four-year-old
above does. Where the hypertension is real and only the diabetes invented, only the diabetes goes.

Eight are other illnesses the same way: antiretrovirals for a record with no HIV in it, an
antiepileptic for a record with no seizure, a COPD inhaler for a record with no obstruction, a statin
for a record with no lipid panel. One of them is an assessment whose numbered items 2, 3 and 5 lost
their condition names altogether and whose item 4 is the invented one; its three real conditions are
named in their places and the invented one goes.

Left alone: every line that is conditional rather than asserted -- "consider antihypertensive therapy
if readings remain above the 95th percentile", "review antihypertensive regimen (none currently)",
"argue against diabetic nephropathy". A plan that says what it would do is not a record of what the
patient takes. Eight such lines read as this fault until the conditional was read with them.

Also left alone: a seventy-four-year-old whose note calls his ketoacidosis new-onset type 1 diabetes
beside a problem list carrying type 2, which is reported rather than guessed at, because the visit is
filed under type 1 and his other visits under type 2.

Usage:
    python src/sampling/let_the_note_name_only_the_illnesses_the_record_holds.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}

# A passage naming an illness the record does not hold, or leaving out one it measured, as
# (cohort, record number, visit, the note's field, what it says, what it should say).
A_NOTE_THAT_NAMES_AN_ILLNESS_THE_RECORD_LACKS: Tuple[Tuple[str, str, int, str, str, str], ...] = (
    ("main", "PT000708", 1, "plan",
     " - Review antihypertensive regimen at next visit; ensure blood pressure remains controlled and renal function is monitored.",
     " - Review the full medication list at next visit for anticholinergic and sedating drugs, which worsen confusion in dementia."),
    ("main", "PT000708", 1, "plan",
     " - Repeat serum creatinine/eGFR and electrolytes in 6 weeks to assess renal impact of medications.",
     " - Re\u2011check the pulse 6 weeks after any increase in donepezil, which can slow the heart."),
    ("main", "PT000708", 1, "plan",
     " - Re\u2011check weight and peripheral oedema at each visit to gauge heart\u2011failure control.",
     " - Re\u2011check weight and the ankle oedema at each visit, and look for a dependent or a drug cause before attributing either to the heart."),
    ("main", "PT000226", 6, "assessment",
     "Anaemia and proteinuria reflect longstanding hypertensive\u2011diabetic renal disease.",
     "Anaemia and proteinuria reflect longstanding glomerular disease, the likeliest cause of kidney failure at this age."),
    ("main", "PT000494", 11, "assessment",
     "Co\u2011morbid chronic kidney disease and type 2 diabetes mellitus remain biochemically stable; thyroid function normal.",
     "Renal function, electrolytes and thyroid function are all normal today."),
    ("main", "PT000494", 11, "plan",
     "to monitor renal status, glycaemic control and exclude medical contributors to mood change",
     "to monitor renal status and exclude medical contributors to mood change"),
    ("eval", "EV000018", 15, "assessment",
     "superimposed on chronic lower back pain, hypertension, type\u20112 diabetes, dyslipidaemia and obesity",
     "superimposed on stage 5 chronic kidney disease, chronic lower back pain, hypertension, type\u20112 diabetes, dyslipidaemia and obesity"),
    ("eval", "EV000018", 15, "plan",
     " for five days and paracetamol",
     " for five days, the dose reduced for his kidney failure, and paracetamol"),
    ("main", "PT000234", 10, "assessment",
     "The presence of dry mucous membranes suggests mild dehydration, and his current antihypertensive regimen may be exacerbating the postural fall.",
     "The presence of dry mucous membranes suggests mild dehydration, which is the likeliest cause of the postural fall."),
    ("main", "PT000349", 6, "plan",
     "Continue current antihypertensive and diabetic medications unchanged.",
     "No change to his regular medications."),
    ("main", "PT000586", 1, "plan",
     "Continue current antihypertensive and secondary prevention regimen;",
     "Continue current secondary prevention regimen;"),
    ("main", "PT000693", 2, "plan",
     "2. Hypertension \u2013 continue current antihypertensive regimen (dose unchanged), monitor blood pressure at home and bring readings to next visit.",
     "2. Blood pressure \u2013 monitor at home and bring the readings to the next visit."),
    ("main", "PT000703", 1, "plan",
     "4. Hypertension follow\u2011up \u2013 continue current antihypertensive therapy; re\u2011check BP at next visit.",
     "4. Blood pressure \u2013 re\u2011check at the next visit."),
    ("main", "PT000716", 1, "hospital_course_narrative",
     "2. Hypertension \u2013 BP remained controlled throughout (range 117\u2011126/72\u201184\u202fmmHg). No medication change was required; continue current antihypertensive regimen.\n\n3. Type\u202f2 Diabetes Mellitus \u2013 capillary glucose logged 6\u20118\u202fmmol/L on ward; continue metformin 500\u202fmg twice daily on discharge and advise regular monitoring.\n\n4. Dyslipidaemia \u2013 lipid profile not repeated during this admission; continue statin therapy as previously prescribed.\n\n5. Obesity \u2013 weight reduced from 95\u202fkg (pre\u2011admission) to 92\u202fkg on admission; dietician review arranged before radiotherapy.",
     "2. Obesity \u2013 weight 92\u202fkg on admission, down from 95\u202fkg before it; dietician review arranged before radiotherapy."),
    ("main", "PT000723", 1, "assessment",
     "\n2. Chronic kidney disease \u2013 stable, no acute change noted.\n3. Inflammatory bowel disease (ulcerative colitis) \u2013 stable, no flare symptoms.\n4. Hypertension \u2013 stable, blood pressure within target range.",
     ""),
    ("main", "PT000723", 1, "plan",
     "2. Chronic kidney disease:\n a. Continue current renal supportive care (dietary advice, fluid management).\n b. Arrange serum creatinine and eGFR testing at next routine blood draw.\n c. Review medication dosing for renal function at the 3\u2011month review.\n3. Inflammatory bowel disease:\n a. Continue current maintenance therapy as previously prescribed.\n b. Monitor for abdominal pain, diarrhoea or blood in stool; advise to seek care if these occur.\n4. Hypertension:\n a. Continue current antihypertensive regimen (dose unchanged).\n b. Re\u2011check blood pressure at each visit; aim for <140/90 mmHg.\n5. Follow\u2011up:",
     "2. Follow\u2011up:"),
    ("main", "PT000729", 3, "plan",
     "4. Chronic conditions: continue current antihypertensive regimen, monitor blood pressure at home, maintain low\u2011impact exercise for back pain, and counsel on weight reduction through diet and activity.",
     "4. Chronic conditions: his blood pressure has been raised at the last two visits, so arrange a formal series of readings before any treatment is started, maintain low\u2011impact exercise for back pain, and counsel on weight reduction through diet and activity."),
    ("main", "PT000730", 1, "plan",
     "7. Review hypertension, diabetes and lipid profile at next scheduled chronic disease review; reinforce adherence to antihypertensive, antidiabetic and statin therapy.",
     "7. Check the blood pressure, fasting glucose and lipid profile at the next scheduled review, none of which has been measured recently."),
    ("main", "PT000848", 1, "plan",
     "\u2022 Continue home antihypertensive regimen (lisinopril 20\u202fmg PO daily) and metformin 500\u202fmg PO BID; monitor blood glucose q6h.",
     "\u2022 Monitor blood glucose q6h while he is unable to eat normally."),
    ("eval", "EV000378", 1, "plan",
     "4. Hypertension: maintain current antihypertensive medication, check BP at each visit.",
     "4. Blood pressure: check at each visit."),
    ("eval", "EV000379", 1, "plan",
     "2. Hypertension:\n a. Continue current antihypertensive regimen; monitor home BP and report any readings >140/90 mmHg.\n b. Review medication adherence at next visit.",
     "2. Blood pressure:\n a. The reading today is 140/90 mmHg; arrange a formal series of home readings and report any above 140/90 mmHg.\n b. Review the series at the next visit, before any treatment is started."),
    ("eval", "EV000379", 2, "plan",
     "6. Reinforce adherence to antihypertensive medication and antiretroviral therapy; schedule routine follow\u2011up for those conditions as per standard care.",
     "6. Review the raised blood pressure recorded at the last visit at a routine follow\u2011up appointment."),
    ("main", "PT000082", 12, "assessment",
     "Severe azotaemia, hyperkalaemia and anaemia are secondary to longstanding hypertensive and diabetic kidney disease.",
     "Severe azotaemia, hyperkalaemia and anaemia are the expected consequences of his longstanding chronic kidney disease."),
    ("main", "PT000272", 8, "assessment",
     "Anaemia and proteinuria persist, consistent with hypertensive\u2011diabetic nephropathy.",
     "Anaemia and proteinuria persist, consistent with hypertensive nephropathy."),
    ("main", "PT000977", 1, "plan",
     "\u2022 Discuss proper inhaler technique and adherence to ART and ulcer prophylaxis.",
     "\u2022 Discuss proper inhaler technique and adherence to his ulcer prophylaxis."),
    ("eval", "EV000380", 1, "assessment",
     "Continue antiretroviral therapy, diabetes regimen and arrange obstetric review.",
     "Arrange obstetric review before the next asthma clinic appointment."),
    ("main", "PT000118", 19, "plan",
     "8. Epilepsy: verify adherence to antiepileptic medication, counsel on seizure safety and advise to seek urgent care for any breakthrough seizures.\n",
     ""),
    ("eval", "EV000103", 4, "hospital_course_narrative",
     "4. Epilepsy \u2013 Continue established antiepileptic regimen; ensure therapeutic drug levels; advise seizure diary.\n5. Chronic liver disease",
     "4. Chronic liver disease"),
    ("eval", "EV000103", 6, "plan",
     "b. Continue current antiepileptic regimen; advise seizure diary review.\n c. No change to current medication list at this visit.",
     "b. No change to current medication list at this visit."),
    ("main", "PT000495", 13, "plan",
     "4. COPD \u2013 continue inhaled bronchodilator regimen, review inhaler technique, encourage smoking cessation if applicable, schedule annual flu vaccine.",
     "4. Preventive care \u2013 encourage smoking cessation if applicable and schedule the annual influenza vaccine."),
    ("eval", "EV000379", 3, "subjective",
     "He confirms adherence to his antiretroviral regimen and to the ibuprofen prescribed at the previous visit.",
     "He confirms adherence to the ibuprofen prescribed at the previous visit."),
    ("eval", "EV000160", 23, "subjective",
     "He reports feeling generally well otherwise and continues his usual inhaler for COPD as prescribed.",
     "He reports feeling generally well otherwise."),
    ("eval", "EV000160", 23, "plan",
     "3. Continue regular COPD inhaler regimen; monitor for any increase in dyspnoea or change in sputum colour.",
     "3. Monitor for any increase in breathlessness or change in sputum colour."),
    ("eval", "EV000425", 1, "assessment",
     "2. Plan: continue current therapy, outpatient review in 3\u202fmonths. 3. Plan: reinforce diet and monitoring. 4. Dyslipidaemia \u2013 unchanged, continue statin. 5. 6. Plan: continue surveillance, arrange outpatient hepatology follow\u2011up.",
     "2. Hypertension \u2013 stable on current therapy. Plan: continue current therapy, outpatient review in 3\u202fmonths. 3. Type\u202f2 diabetes mellitus \u2013 no new concern this admission. Plan: reinforce diet and monitoring. 4. Chronic liver disease \u2013 compensated. Plan: continue surveillance, arrange outpatient hepatology follow\u2011up."),
)

# A dose a failed kidney cannot clear, as (cohort, record number, visit, drug, the dose ordered,
# the dose it should be). One row settles the order, the sentence that prescribes it and the
# highlight the timeline quotes, so the three cannot drift apart.
A_DOSE_THE_KIDNEY_CANNOT_TAKE: Tuple[Tuple[str, str, int, str, float, float], ...] = (
    ("eval", "EV000018", 15, "amoxicillin", 1000.0, 500.0),
    ("main", "PT000276", 21, "amoxicillin", 1000.0, 500.0),
    ("eval", "EV000063", 7, "amoxicillin", 1000.0, 500.0),
    ("eval", "EV000160", 25, "amoxicillin", 1000.0, 500.0),
)

# A treatment a note says the patient is already taking, as (how a note names the treatment, the
# condition it treats, the drugs that are it). A note asserting one of these claims the patient
# carries the condition, so the record has to hold either the condition or the drug. This is the
# reading that found the rows above, and it is what the test beside them holds the corpus to.
A_STANDING_TREATMENT: Tuple[Tuple[str, str, str], ...] = (
    ("antihypertensive", "hypertens",
     "amlodipine|lisinopril|enalapril|ramipril|losartan|telmisartan|valsartan|hydrochlorothiazide"
     "|bendroflumethiazide|nifedipine|atenolol|bisoprolol|carvedilol|methyldopa|hydralazine"
     "|indapamide|labetalol|captopril|propranolol|doxazosin|prazosin"),
    ("antidiabetic|anti-diabetic|hypoglycaemic|diabet(?:es|ic) medication", "diabet",
     "metformin|glibenclamide|glimepiride|gliclazide|glipizide|insulin|sitagliptin|empagliflozin"
     "|dapagliflozin|pioglitazone"),
    ("antiretroviral|\bART\b", "hiv",
     "tenofovir|lamivudine|dolutegravir|efavirenz|zidovudine|abacavir|nevirapine|atazanavir"
     "|lopinavir|emtricitabine"),
    ("anti-?epileptic|anti-?seizure|anticonvulsant", "epilep|seizure",
     "carbamazepine|phenytoin|valproate|levetiracetam|phenobarb|lamotrigine|topiramate"),
    ("inhaler|inhaled (?:corticosteroid|bronchodilator|therapy)", "asthma|copd|obstructive",
     "salbutamol|albuterol|beclomethasone|budesonide|formoterol|ipratropium|tiotropium|salmeterol"
     "|fluticasone"),
    ("statin|lipid-?lowering", "dyslipid|cholesterol",
     "atorvastatin|simvastatin|rosuvastatin|pravastatin|fenofibrate|gemfibrozil|ezetimibe"),
)
# A line that says what would be done claims nothing about what the patient takes, and a line that
# says there is none says the opposite.
IT_IS_NOT_YET_TAKEN = re.compile(
    r"\b(?:if|unless|should|consider|whether|when|would|may|might|before|initiat\w*|start\w*"
    r"|commenc\w*)\b|\(if any\)|none currently|\bno (?:current|known)\b", re.I)
HOW_FAR_BACK_A_CONDITION_REACHES = 95
# A ward log writes a day at a time, so its "continued" continues what an earlier day started and
# is not a claim about what the patient was taking before the admission.
A_LOG_OF_EACH_DAY = frozenset({"daily_notes"})

# A gram of amoxicillin three times a day, and the filtration rate below which no kidney clears it.
A_GRAM_IN_MILLIGRAMS = 1000.0
A_KIDNEY_CANNOT_CLEAR_A_GRAM_UNDER = 30.0

# A note writes a dose close behind the drug it belongs to, and writes the space between figure and
# unit narrow, ordinary or not at all.
A_DOSE_FOLLOWS_ITS_DRUG_WITHIN = 40
A_SPACE_OF_ANY_WIDTH = "[\\s\\u202f\\u00a0]*"


def it_is_already_taken(treatment: str) -> "re.Pattern[str]":
    """How a note says a patient is already on one standing treatment.

    Args:
        treatment: How a note names the treatment, as the table writes it.

    Returns:
        The pattern that finds the assertion.
    """
    return re.compile(
        rf"(?:continu\w+|maintain|reinforce adherence to|adhere\w* to|confirms adherence to"
        rf"|unchanged)[^.;\n]{{0,60}}\b(?:{treatment})\b"
        rf"|\b(?:{treatment})\b[^.;\n]{{0,40}}\b(?:unchanged|as before|as prescribed)\b", re.I)


def the_visit(encounters: Sequence[Dict[str, Any]], index: int) -> Optional[Dict[str, Any]]:
    """One visit out of a record, by the number it carries.

    Args:
        encounters: The patient's visits.
        index: The visit number.

    Returns:
        The visit, or `None` where the record has no such visit.
    """
    return next((entry for entry in encounters or []
                 if (entry.get("metadata") or {}).get("event_index") == index), None)


def as_a_note_writes_a_dose(dose: float) -> str:
    """A dose written the way a note writes it, without a trailing zero it would not print."""
    return f"{dose:g}"


def the_dose_restated(prose: str, drug: str, ordered: float, instead: float) -> str:
    """One passage with a drug's dose brought down, wherever it writes it.

    Only a figure standing close behind the drug's own name is touched, so a second drug written at
    the same dose in the same sentence keeps its own.

    Args:
        prose: The passage.
        drug: The drug whose dose changed.
        ordered: The dose the note writes.
        instead: The dose it should write.

    Returns:
        The passage, restated.
    """
    written = re.compile(
        f"({re.escape(drug)}.{{0,{A_DOSE_FOLLOWS_ITS_DRUG_WITHIN}}}?)"
        f"{re.escape(as_a_note_writes_a_dose(ordered))}({A_SPACE_OF_ANY_WIDTH}mg)", re.I)
    return written.sub(f"\\g<1>{as_a_note_writes_a_dose(instead)}\\g<2>", prose)


def the_order_restated(visit: Dict[str, Any], drug: str, ordered: float, instead: float) -> int:
    """Bring one drug's ordered dose down in a visit's own order, in place.

    Args:
        visit: The visit, changed in place.
        drug: The drug whose dose changed.
        ordered: The dose the order carries.
        instead: The dose it should carry.

    Returns:
        How many orders changed.
    """
    changed = 0
    for order in visit.get("medications") or []:
        if str(order.get("drug_name") or "").lower() != drug.lower():
            continue
        if order.get("dosage") != ordered:
            continue
        order["dosage"] = instead
        changed += 1
    return changed


def the_prose_restated(holder: Any, drug: str, ordered: float, instead: float) -> int:
    """Bring one drug's dose down in every passage of a record that writes it, in place.

    The reports are left alone: a laboratory panel holds measurements, not orders.

    Args:
        holder: Any part of a record, changed in place.
        drug: The drug whose dose changed.
        ordered: The dose the passages write.
        instead: The dose they should write.

    Returns:
        How many passages changed.
    """
    if isinstance(holder, dict):
        entries: Any = [(key, value) for key, value in holder.items() if key != "lab_results"]
    elif isinstance(holder, list):
        entries = list(enumerate(holder))
    else:
        return 0
    changed = 0
    for key, value in entries:
        if isinstance(value, str):
            settled = the_dose_restated(value, drug, ordered, instead)
            if settled != value:
                holder[key] = settled
                changed += 1
        else:
            changed += the_prose_restated(value, drug, ordered, instead)
    return changed


def the_planned_entry(patient: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    """The planned timeline's entry for one visit, by the number it carries.

    Args:
        patient: The patient.
        index: The visit number.

    Returns:
        The entry, or `None` where the plan has none for that visit.
    """
    return next((entry for entry in patient.get("expected_event_timeline") or []
                 if entry.get("event_index") == index), None)


def the_illnesses_named(encounters: Dict[str, Any], cohort: str) -> Dict[str, int]:
    """Let one cohort's notes name only the illnesses their records hold, in place.

    Args:
        encounters: The cohort's visits, keyed by record number, changed in place.
        cohort: Which cohort.

    Returns:
        What changed.
    """
    corrected = unanchored = 0
    for named, mrn, index, field, written, instead in A_NOTE_THAT_NAMES_AN_ILLNESS_THE_RECORD_LACKS:
        if named != cohort:
            continue
        visit = the_visit(encounters.get(mrn) or [], index)
        note = ((visit or {}).get("note") or {}).get("note") or {}
        prose = str(note.get(field) or "")
        if written not in prose:
            # A row already applied reads as a missing anchor, so only a passage holding neither
            # wording is reported: that one has changed under the table and wants a reading.
            unanchored += instead not in prose
            continue
        note[field] = prose.replace(written, instead)
        corrected += 1
    settled = {}
    if corrected:
        settled["a note naming only the illnesses the record holds"] = corrected
    if unanchored:
        settled["a passage whose wording has since changed, left for a reading by hand"] = unanchored
    return settled


def the_doses_brought_down(encounters: Dict[str, Any], patients: Sequence[Dict[str, Any]],
                           cohort: str) -> Dict[str, int]:
    """Bring every dose a failed kidney cannot clear down, through the whole record, in place.

    Args:
        encounters: The cohort's visits, keyed by record number, changed in place.
        patients: The cohort's biodata, whose timelines are changed in place.
        cohort: Which cohort.

    Returns:
        What changed.
    """
    index_of = {str(patient.get("mrn_no")): patient for patient in patients}
    orders = passages = 0
    for named, mrn, index, drug, ordered, instead in A_DOSE_THE_KIDNEY_CANNOT_TAKE:
        if named != cohort:
            continue
        visit = the_visit(encounters.get(mrn) or [], index)
        if visit is None:
            continue
        orders += the_order_restated(visit, drug, ordered, instead)
        passages += the_prose_restated(visit.get("note"), drug, ordered, instead)
        planned = the_planned_entry(index_of.get(mrn) or {}, index)
        if planned is not None:
            passages += the_prose_restated(planned, drug, ordered, instead)
    settled = {}
    if orders:
        settled["a dose a failed kidney cannot clear, brought down"] = orders
    if passages:
        settled["a passage restated to the dose now ordered"] = passages
    return settled


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's notes."""
    emr_file, patient_file = COHORT_FILES[cohort]
    encounters = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    settled = dict(the_illnesses_named(encounters, cohort))
    settled.update(the_doses_brought_down(encounters, patients, cohort))
    if settled and not dry_run:
        write(DATA_DIR / emr_file, encounters)
        write(DATA_DIR / patient_file, patients)
    return settled


def main() -> None:
    """Let every note name only the illnesses its own record holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
