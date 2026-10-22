"""
Settles nine records a reviewer read one by one, each a single statement its own record denies.

PT000018's pain-clinic note is dated nine months ago and its assessment narrates the six and three
months after it -- a telephone follow-up, a physiotherapy review, the start of cognitive therapy --
which had not happened when the note was written. The assessment keeps what was known on the day.

PT000099 was seen twice on the same day. The hypertension visit records 158/92 and adds a thiazide
to an uncontrolled pressure; the lipid visit two indices later records 119/76 and calls the
hypertension well controlled on the existing regimen. Both are the same afternoon, so the lipid
visit reads the pressure the other one took and the regimen it left her on.

PT000325's third stroke is coded "acute ischaemic stroke" a month after the second was coded
recurrent, while its own assessment already calls it "recurrent presentation similar to event 12
months prior". The code follows the note.

PT000731's hepatitis review is stable and says his type 2 diabetes is well controlled on metformin.
He has no diabetes on his problem list and no glucose anywhere in his record; what he does have,
seven months earlier, is a hepatocellular carcinoma the review never mentions. The diabetes goes
and the carcinoma takes its place.

PT000551 is thirteen, in secondary school by her own education field, and works as a primary school
pupil. PT000705 is married and lives with his girlfriend, and carries a Yoruba given name on a
Hausa surname in a Hausa household. PT000656 is thirteen and shares a flat with a colleague.

PT000656 and PT000661 carry an acute triage label as their whole chronic problem list -- a
suspected paediatric meningitis and an unexplained bleeding triage, neither of which is a condition
anybody lives with. Both lists empty, and the burden and the tier follow.

Usage:
    python src/sampling/let_each_named_record_say_one_thing.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled
from sampling.let_no_patient_carry_more_than_two_catastrophes import the_burden_of, the_tier_for

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# What each note should read: the patient, the visit, the field, the passage and its correction.
AS_THE_NOTE_SHOULD_READ: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "PT000099": ((5, "objective", "BP 119/76 mmHg, HR 77 bpm",
                  "BP 158/92 mmHg, HR 78 bpm"),
                 (5, "assessment", "2. Essential hypertension – well controlled on existing "
                  "regimen.",
                  "2. Essential hypertension – uncontrolled at 158/92 mmHg earlier today, with "
                  "hydrochlorothiazide 25 mg added to her amlodipine at that visit.")),
    "PT000731": ((8, "assessment", "His compensated cirrhosis is unchanged. Type 2 diabetes "
                  "mellitus is well controlled on metformin. Overall his clinical status is "
                  "stable.",
                  "His compensated cirrhosis is unchanged. The hepatocellular carcinoma found "
                  "seven months ago is under the care of the oncology service, with no new "
                  "abdominal pain, weight loss or jaundice since. Overall his clinical status is "
                  "stable."),
                 (8, "plan", "We will continue tenofovir 300 mg orally once daily and metformin "
                  "500 mg orally twice daily as before. Liver function tests and HBV DNA viral "
                  "load will be repeated in three months, and fasting glucose with HbA1c in six "
                  "months.",
                  "We will continue tenofovir 300 mg orally once daily as before. Liver function "
                  "tests, HBV DNA viral load and alpha-fetoprotein will be repeated in three "
                  "months, with a surveillance ultrasound of the liver at the same visit.")),
}

# A phrase that describes a body other than the one the record holds: the age word a note reaches for
# when the template, not the patient, chose it.
AS_THE_BODY_IS_DESCRIBED: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "PT000951": ((1, "objective", "General: elderly female, appears uncomfortable",
                  "General: woman in her mid\u201130s, appears uncomfortable"),),
    "PT000962": ((2, "assessment",
                  "In this young adult, a focused secondary\u2011prevention work\u2011up "
                  "(sickle\u2011cell screen, echocardiography, HIV test, thrombophilia screen) is "
                  "indicated to identify a treatable aetiology.",
                  "At her age and with treated HIV, hypertension and a previous stroke, the "
                  "secondary\u2011prevention work\u2011up is directed at the causes that fit: "
                  "echocardiography and a carotid study for a cardioembolic or large\u2011artery "
                  "source, a fasting lipid profile, and a review of her blood pressure control and "
                  "antiretroviral adherence."),),
    "PT001109": ((1, "assessment", "in a frail elderly woman with multiple comorbidities",
                  "in a 34\u2011year\u2011old woman with multiple comorbidities"),
                 (1, "plan", "Review in the Geriatric Medicine clinic",
                  "Review in the Medical Outpatient clinic")),
    "PT001111": ((1, "assessment", "generalized seizure in a young adult with severe presentation",
                  "generalized seizure in a woman in her forties with severe presentation"),),
    "PT001436": ((2, "objective", "Physical exam: well\u2011nourished adolescent",
                  "Physical exam: well\u2011nourished elderly woman"),),
}

# A note claiming a history its own record does not support: a comorbidity list written for another
# patient, an illness called established at a visit earlier than the one that diagnoses it, a
# severity word the figure beside it contradicts. Each was read against the record's own timeline.
AS_THE_RECORD_ALLOWS: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    # Epilepsy cannot both be stable on carbamazepine and be confirmed by this visit.
    "PT000088": ((1, "assessment",
                  "Eseza has epilepsy that remains clinically stable on carbamazepine, with two or "
                  "more unprovoked generalized tonic\u2011clonic seizures confirming the diagnosis.",
                  "Eseza has epilepsy, diagnosed some years ago on two or more unprovoked "
                  "generalized tonic\u2011clonic seizures, and it remains clinically stable on "
                  "carbamazepine."),),
    # Hashimoto's is diagnosed at E3 and the lupus at E5, both after this visit, so neither can be
    # stable on a treatment nobody has started.
    "PT000169": ((2, "assessment",
                  " Co\u2011morbid Hashimoto\u2019s thyroiditis (stable on levothyroxine) and "
                  "systemic lupus erythematosus (stable on hydroxychloroquine) are unchanged.", ""),),
    # The Alzheimer's disease is diagnosed at E2, six months after this visit, which is the visit
    # whose own history is "increasingly forgetful over the past several years".
    "PT000446": ((1, "subjective", "She is aware of her Alzheimer\u2019s disease and diabetes but "
                  "feels her condition is stable.",
                  "She is aware of her diabetes and feels her condition is stable; her daughter "
                  "adds that she has been growing more forgetful."),
                 (1, "objective", "unable to recall three\u2011word list (consistent with known "
                  "dementia)",
                  "unable to recall three\u2011word list, which her daughter says has been "
                  "worsening"),
                 (1, "assessment", "Cardiovascular risk is amplified by co\u2011morbid "
                  "Alzheimer\u2019s disease, type\u202f2 diabetes mellitus (controlled), and "
                  "advanced heart failure (symptom\u2011controlled).",
                  "Cardiovascular risk is amplified by co\u2011morbid type\u202f2 diabetes "
                  "mellitus (controlled) and advanced heart failure (symptom\u2011controlled).")),
    # An eGFR of 25 is stage 4, which the record codes as severe in the same breath.
    "PT000467": ((2, "assessment", "eGFR of 25\u202fmL/min/1.73m2 are consistent with moderate "
                  "impairment", "eGFR of 25\u202fmL/min/1.73m2 are consistent with severe "
                  "impairment"),),
    # A routine follow-up on a drug started at the previous visit is not a new diagnosis.
    "PT000342": ((1, "subjective", "is moderately anxious about the new diagnosis",
                  "is moderately anxious about what the reading means"),),
    # Comorbidity lists belonging to other records: a hydrocele review, a prostate cancer, a breast
    # cancer, a Parkinson's disease, an Alzheimer's disease and a status epilepticus, each given the
    # problem list of somebody else.
    "PT000148": ((5, "assessment", "type\u20112 diabetes mellitus, Alzheimer\u2019s disease do not "
                  "currently impact", "type\u20112 diabetes mellitus do not currently impact"),),
    "PT000694": ((1, "assessment", " His comorbidities of Hashimoto\u2019s thyroiditis with "
                  "hypothyroidism, latent autoimmune diabetes in adults and late\u2011onset "
                  "systemic lupus erythematosus remain stable.",
                  " He carries no other chronic illness, which leaves androgen deprivation and "
                  "bone\u2011directed therapy as the whole of his treatment burden."),),
    "PT000704": ((2, "assessment", "Co\u2011morbidities: Hashimoto's thyroiditis with "
                  "hypothyroidism \u2013 all currently well controlled.",
                  "Co\u2011morbidities: none recorded."),),
    "PT000736": ((1, "assessment", "currently stable, superimposed on known atrial fibrillation.",
                  "currently stable, and she carries no other chronic illness."),),
    "PT000708": ((1, "assessment", "2. Co\u2011morbidities:  \u2013 all stable.",
                  "2. Co\u2011morbidity: Parkinson\u2019s disease \u2013 stable, with no change "
                  "in his motor fluctuations or his gait."),),
    "PT000689": ((1, "assessment", "in a 34\u2011year\u2011old man with longstanding COPD, chronic "
                  "heart failure, persistent atrial fibrillation, alcohol use disorder and liver "
                  "cirrhosis.", "in a 34\u2011year\u2011old man with longstanding epilepsy."),
                 (1, "daily_notes", "optimisation of his chronic cardiac and respiratory "
                  "conditions, and discharge planning pending social assessment.",
                  "and discharge planning once the social assessment is complete.")),
    # Mixed dementia, not an HIV infection the record never tests positive for.
    "PT000696": ((2, "assessment", "moderate Alzheimer\u2019s disease dementia superimposed on "
                  "chronic HIV infection.",
                  "moderate dementia of mixed Alzheimer\u2019s and vascular type."),),
}

# A field rebuilt from a marker rather than by replacing a passage: everything from the marker
# onward is kept and the opening is written in front of it. Used where the passage to replace runs
# over several lines and mixes ordinary spaces with the narrow ones the notes join figures with,
# which no single literal matches.
AS_THE_FIELD_IS_REBUILT: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "PT000018": ((17, "assessment", "chronic pain syndrome remains stable but is still driven by",
                  "Chronic pain syndrome, diagnosed at the last clinic visit nine months ago on a "
                  "background of stable compensated cirrhosis, chronic peptic ulcer disease and "
                  "alcohol use disorder. She has completed eight weekly physiotherapy sessions "
                  "since, with a modest gain in movement tolerance, and reports taking "
                  "amitriptyline 10 mg daily with mild dry mouth and no sedation. Today the "),),
}

# A diagnosis a visit should code, where its own note already says so.
AS_THE_DIAGNOSIS_READS: Dict[str, Tuple[Tuple[int, str, str], ...]] = {
    "PT000325": ((8, "Acute ischaemic stroke",
                  "Recurrent acute ischaemic stroke, left middle cerebral artery territory"),),
    "PT000731": ((8, "Chronic Hepatitis B",
                  "Chronic hepatitis B with compensated cirrhosis, on hepatocellular carcinoma "
                  "surveillance"),),
}

# A drug a visit should not have ordered.
AS_THE_ORDERS_READ: Dict[str, Tuple[Tuple[int, str], ...]] = {
    "PT000731": ((8, "metformin"),),
}

# A biodata field and what the rest of the record makes of it.
AS_THE_HEADER_READS: Dict[str, Dict[str, Any]] = {
    # Thirteen, and in secondary school by her own education field.
    "PT000551": {"occupation": "Secondary school student"},
    # Married on the header, living with his girlfriend in the household; and a Yoruba given name
    # on a Hausa surname in a Hausa, Muslim household.
    "PT000705": {"marital_status": "Cohabiting, not formally married", "name": "Bashir Mohammed"},
}
AS_THE_HOUSEHOLD_READS = {
    # Thirteen years old, and nobody that age has a colleague to share a flat with.
    "PT000656": "Lives with parents and two siblings",
}
# A problem list holding an acute triage label as though it were a condition lived with.
AS_THE_LIST_READS = {"PT000656": (), "PT000661": ()}


def the_notes_settled(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Correct one record's notes, diagnoses and orders, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many pieces changed.
    """
    changed = 0
    for event, field, was, instead in AS_THE_NOTE_SHOULD_READ.get(mrn) or ():
        for encounter in _at(encounters, event):
            body = (encounter.get("note") or {}).get("note") or {}
            written = body.get(field)
            if not isinstance(written, str):
                continue
            # The notes join a figure to its unit with a narrow no-break space and write a minus
            # as a non-breaking hyphen, so the passage is looked for in each of those spellings.
            settled = the_passage_settled(written, was, instead)
            if settled != written:
                body[field] = settled
                changed += 1
    for table in (AS_THE_BODY_IS_DESCRIBED, AS_THE_RECORD_ALLOWS):
        changed += _the_readings_applied(encounters, table.get(mrn) or ())
    for event, field, marker, opening in AS_THE_FIELD_IS_REBUILT.get(mrn) or ():
        for encounter in _at(encounters, event):
            body = (encounter.get("note") or {}).get("note") or {}
            written = body.get(field)
            if not isinstance(written, str) or marker not in written:
                continue
            settled = opening + written[written.index(marker):]
            if settled != written:
                body[field] = settled
                changed += 1
    for event, was, instead in AS_THE_DIAGNOSIS_READS.get(mrn) or ():
        for encounter in _at(encounters, event):
            for diagnosis in encounter["metadata"].get("diagnoses") or []:
                if diagnosis.get("name") == was:
                    diagnosis["name"] = instead
                    changed += 1
    for event, drug in AS_THE_ORDERS_READ.get(mrn) or ():
        for encounter in _at(encounters, event):
            held = encounter.get("medications") or []
            kept = [order for order in held if order.get("drug_name") != drug]
            if len(kept) != len(held):
                encounter["medications"] = kept
                changed += 1
    return changed


def _the_readings_applied(encounters: Sequence[Dict[str, Any]],
                          readings: Sequence[Tuple[int, str, str, str]]) -> int:
    """Replace one passage per reading, in place.

    Args:
        encounters: The patient's visits, corrected in place.
        readings: Event, field, the passage as written, and what it should read.

    Returns:
        How many fields changed.
    """
    changed = 0
    for event, field, was, instead in readings:
        for encounter in _at(encounters, event):
            body = (encounter.get("note") or {}).get("note") or {}
            written = body.get(field)
            if not isinstance(written, str):
                continue
            settled = the_passage_settled(written, was, instead)
            if settled != written:
                body[field] = settled
                changed += 1
    return changed


def _at(encounters: Sequence[Dict[str, Any]], event: int) -> Sequence[Dict[str, Any]]:
    """The visits in a record at one event index."""
    return [encounter for encounter in encounters
            if encounter["metadata"]["event_index"] == event]


def the_header_settled(patient: Dict[str, Any]) -> int:
    """Correct one patient's biodata, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many fields changed.
    """
    mrn = patient["mrn_no"]
    changed = 0
    for field, instead in (AS_THE_HEADER_READS.get(mrn) or {}).items():
        if patient.get(field) != instead:
            patient[field] = instead
            changed += 1
    household = AS_THE_HOUSEHOLD_READS.get(mrn)
    culture = patient.get("sociocultural") or {}
    if household and culture.get("household_structure") != household:
        culture["household_structure"] = household
        changed += 1
    if mrn in AS_THE_LIST_READS:
        carried = list(AS_THE_LIST_READS[mrn])
        if carried != list(patient.get("medical_conditions") or []):
            patient["medical_conditions"] = carried
            patient["baseline_comorbidity_burden"] = the_burden_of(carried)
            patient["tier"] = the_tier_for(patient["baseline_comorbidity_burden"])
            changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's named records."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    notes = sum(the_notes_settled(patient["mrn_no"], emr.get(patient["mrn_no"]) or [])
                for patient in patients)
    headers = sum(the_header_settled(patient) for patient in patients)
    counted = {"a note, a code or an order corrected": notes,
               "a biodata field brought to the record around it": headers}
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        if headers:
            write(DATA_DIR / patients_file, patients)
        if notes:
            write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let each named record say one thing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
