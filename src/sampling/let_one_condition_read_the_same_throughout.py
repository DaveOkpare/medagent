"""Correct the places where one condition is recorded two incompatible ways in one record.

A chronic stage named beside a filtration rate from a different band. A recurrent stroke whose note
describes the vessel its own imaging rules out. Each of these is a single condition asserted twice
in the same chart, and each is settled here against whichever side the rest of that record states.

The kidney:

    Of 116 sentences in this corpus that name a chronic kidney stage beside a filtration rate, 9
    disagree, and 2 more disagree across an encounter rather than within one sentence. In eight of
    the nine patients the stage is the steady side -- asserted in the structured diagnosis of many
    visits, beside a rate the record repeats unchanged -- and one late rate is the outlier, so the
    rate moves to the figure that patient's own visits record.

    PT000008    stage 4 in ten diagnoses, with a rate of 16 and a creatinine of 450 micromoles at
                every other visit. One visit reads 45, with the creatinine in milligrams.
    PT000061    stage 5 throughout, rate 7 and creatinine 681 micromoles. Two visits read 45 and
                42, and the second gives the creatinine as 168 -- the same three digits.
    PT000209    stage 5 in seven diagnoses, rate 8 to 10. Two visits read 30 and 45.
    PT000296    stage 4 throughout, rate 18 to 26. One visit reads 35.
    PT000372    stage 5, and a creatinine of 454 micromoles that agrees with it. The rate reads 42.
    PT000461    stage 5 throughout, rate 12. One visit reads 45.
    PT000182    stage 5, rate 7. One visit reads 40.
    EV000127    stage 5, rate 8 to 13. One visit reads 70.

    EV000171 is the one that runs the other way. Three early visits call it stage 1, which is a
    normal filtration rate, while the parenthesis beside one of them reads 45 and the visits after
    it read 25, 17 and 8. The rates are a coherent decline, so the label moves instead.

    An acute injury is staged one to three on its own scale, so "Acute Kidney Injury, stage 3"
    beside a chronic rate is not a disagreement and is left alone.

The regimen:

    PT000248    bipolar disorder on lithium and a nightly antipsychotic for the first five visits,
                then on quetiapine 300 mg each morning with lamotrigine from twenty-three months
                ago -- a switch the record keeps at six visits, with its own titration narrative.
                Two visits never follow it: a cystitis visit that continues lithium as background,
                and a psychiatric review thirty-one days ago that reviews a lithium level the visit
                has no lab for, the day before a visit ordering the regimen in force. One earlier
                visit also drops the lithium to twice daily between two that give it three times,
                each of the three saying only "continue".

The amputation:

    PT000220    a below-knee amputation nothing in the record operates. Two prosthetic reviews
                sixty-five days apart both read "six months after his below-knee amputation", and
                a third, eight weeks ago, calls it eight weeks since the amputation while its own
                assessment calls him an established amputee. The earliest review anchors it, which
                puts the amputation twelve months back; the other two statements, and the timeline
                entry that restates one of them, follow from there.

The liver:

    The severe case of the hepatitis B template is filed as "Chronic hepatitis B with advanced
    fibrosis", which is the stage before cirrhosis. Seventeen patients carry that admission and 13
    also carry a cirrhosis diagnosis; in 9 of them the cirrhosis was recorded first, and a liver
    does not go back from it. Three of those visits name the cirrhosis in the same admission's own
    diagnoses. Eleven visits across the 9 are restaged, in the diagnosis, the admission and
    discharge diagnoses, the ward narrative, and the two timeline fields that restate them.

    PT000012 and PT000082 file theirs before the cirrhosis appears, which is the natural history of
    the disease, and two of the restaged patients hold such a visit as well, so the roster names
    visits rather than patients.

The stroke:

    PT000962    two strokes six months apart. The second visit's diagnosis, imaging description and
                imaging impression all read the left posterior cerebral artery, the impression
                adding "recurrent stroke in a different vessel", and the description placing it in
                the occipital lobe and thalamus. Its note is the first visit's: the same two-hour
                onset of right-sided weakness and slurred speech, the same GCS of 9, dense right
                hemiplegia, global aphasia and gaze deviation, the same NIHSS of 22 -- a dominant
                middle cerebral syndrome, and the territory its own film excludes. The note now
                describes the field loss a posterior infarct gives, over the deficits the first
                stroke left, and the timeline entry follows it. That entry also gave her weight as
                69.1 kg where both visits weigh her at 62.8.

Usage:
    python src/sampling/let_one_condition_read_the_same_throughout.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# The regimen this record is on from its switch onward, as the visits either side of the two
# stragglers order it. Two visits still order the lithium era's regimen, one of them a day before a
# visit ordering this one.
THE_REGIMEN_IN_FORCE: Tuple[Dict[str, Any], ...] = (
    {"drug_name": "quetiapine", "dosage": 300.0, "dosage_unit": "mg", "route": "oral",
     "frequency": "once daily", "duration": "titrated from 50 mg over 4 days, long-term",
     "adherence_status_verified": True},
    {"drug_name": "lamotrigine", "dosage": 25.0, "dosage_unit": "mg", "route": "oral",
     "frequency": "once daily", "duration": "titrated slowly to 200 mg over 6 weeks",
     "adherence_status_verified": True},
)
THE_DRUGS_THE_REGIMEN_REPLACES = ("Lithium carbonate", "quetiapine", "lamotrigine")
AS_THE_REGIMEN_IS_ORDERED: Dict[str, Tuple[int, ...]] = {"PT000248": (10, 15)}
# One order kept on a schedule the maintenance either side of it does not use.
AS_THE_SCHEDULE_READS: Dict[str, Tuple[Tuple[int, str, str], ...]] = {
    "PT000248": ((3, "Lithium carbonate", "three times daily"),),
}

# The visits that file a pre-cirrhotic stage for a liver the record has already called cirrhotic.
# The template writes a severe hepatitis B admission as "advanced fibrosis", which is the stage
# before cirrhosis; a liver does not go back to it, and three of these visits name the cirrhosis in
# the same admission's own diagnoses. A visit filed before the cirrhosis was first recorded is the
# natural history of the disease and is left alone.
AS_THE_LIVER_IS_STAGED: Dict[str, Tuple[int, ...]] = {
    "PT000053": (15,), "PT000092": (7,), "PT000119": (8,), "PT000161": (9, 11), "PT000178": (26,),
    "PT000241": (10,), "PT000266": (9, 10), "PT000292": (9,), "PT000295": (12,),
}
A_PRE_CIRRHOTIC_STAGE = "with advanced fibrosis"
AS_THE_CIRRHOSIS_READS = "with cirrhosis"
# The fields of a ward note that name the admission's own diagnosis.
THE_FIELDS_THAT_NAME_THE_ADMISSION = ("admission_diagnosis", "discharge_diagnosis",
                                      "hospital_course_narrative")

# The filtration bands the chronic stages are defined by, in millilitres per minute.
THE_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("5", 0, 15), ("4", 15, 30), ("3b", 30, 45), ("3a", 45, 60), ("2", 60, 90), ("1", 90, 1000))
# The words that make a stage a chronic kidney stage rather than one of a cancer, a pressure or an
# acute injury, which is staged one to three on a scale of its own.
A_CHRONIC_KIDNEY = re.compile(r"\b(?:CKD|chronic kidney disease|renal failure|kidney failure)\b",
                              re.I)
A_STAGE = re.compile(r"\bstage\s*([1-5])\s*([ab])?\b", re.I)
A_RATE = re.compile(r"(?:eGFR|GFR)\s*(?:of|is|was|\u2248|~|=|:)?\s*(\d{1,3}(?:\.\d)?)\b", re.I)
A_SENTENCE = re.compile(r"[^.\n;]+")


def the_band_of(rate: float) -> str:
    """The chronic stage a filtration rate falls in.

    Args:
        rate: The rate in millilitres per minute per 1.73 square metres.

    Returns:
        The stage's name, `3a` and `3b` spelled out.
    """
    for name, lowest, past in THE_BANDS:
        if lowest <= rate < past:
            return name
    return "?"


def the_disagreements_in(text: str) -> List[Tuple[str, str]]:
    """Every sentence of one field that names a chronic stage beside a rate from another band.

    A stage named without a rate beside it is not checked here, because the rate it should be read
    against may sit in another field or another visit.

    Args:
        text: One note field.

    Returns:
        The stage held and the band its own rate falls in, for each sentence that disagrees.
    """
    found: List[Tuple[str, str]] = []
    for sentence in A_SENTENCE.finditer(text):
        said = sentence.group(0)
        if not A_CHRONIC_KIDNEY.search(said):
            continue
        stage, rate = A_STAGE.search(said), A_RATE.search(said)
        if not stage or not rate:
            continue
        held = f"{stage.group(1)}{(stage.group(2) or '').lower()}"
        band = the_band_of(float(rate.group(1)))
        if held != band and not (held.startswith("3") and band.startswith("3")):
            found.append((held, band))
    return found


# A passage stating one condition against what the rest of the record states. The patient, the
# visit, the field, the passage and what it should read.
AS_THE_NOTE_READS: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "EV000127": ((23, "assessment", "stage 5 stable (eGFR ~70)", "stage 5 stable (eGFR ~8)"),),
    "EV000171": ((2, "assessment", "CKD stage 1", "CKD stage 3a"),
                 (5, "assessment", "Chronic kidney disease, stage 1 (eGFR",
                  "Chronic kidney disease, stage 3a (eGFR"),
                 (7, "subjective", "chronic kidney disease (stage 1)",
                  "chronic kidney disease (stage 3a)")),
    "PT000008": ((17, "objective",
                  "creatinine of 1.6 mg/dL, an estimated glomerular filtration rate of 45 mL/min",
                  "creatinine of 450 µmol/L, an estimated glomerular filtration rate of "
                  "16 mL/min"),
                 (17, "assessment", "an eGFR of 45 mL/min/1.73 m² and a creatinine of "
                  "1.6 mg/dL",
                  "an eGFR of 16 mL/min/1.73 m² and a creatinine of 450 µmol/L")),
    "PT000061": ((22, "objective",
                  "creatinine of 1.8 mg/dL and an eGFR of 45 mL/min",
                  "creatinine of 681 µmol/L and an eGFR of 7 mL/min"),
                 (28, "objective", "creatinine 168 µmol/L", "creatinine 681 µmol/L"),
                 (28, "objective", "eGFR 42 mL/min", "eGFR 7 mL/min"),
                 (22, "assessment", "stage 5 is stable with an eGFR of 45 mL/min",
                  "stage 5 is stable with an eGFR of 7 mL/min")),
    "PT000182": ((27, "assessment", "baseline eGFR ~40 mL/min",
                  "baseline eGFR ~7 mL/min"),),
    "PT000209": ((23, "objective", "eGFR 30 mL/min", "eGFR 8 mL/min"),
                 (23, "assessment", "(eGFR 30)", "(eGFR 8)"),
                 (23, "assessment", "(eGFR ≈ 30)", "(eGFR ≈ 8)"),
                 (26, "objective", "eGFR 45 mL/min", "eGFR 8 mL/min")),
    "PT000296": ((23, "assessment", "(eGFR ~35 mL/min", "(eGFR ~19 mL/min"),),
    "PT000372": ((18, "objective", "eGFR 42 mL/min", "eGFR 12 mL/min"),
                 (18, "assessment", "(eGFR 42)", "(eGFR 12)")),
    "PT000461": ((23, "assessment", "an eGFR of 45 mL/min", "an eGFR of 12 mL/min"),),
    "PT000220": ((21, "subjective",
                  "six months after his below‑knee amputation",
                  "eight months after his below‑knee amputation"),
                 (24, "subjective", "since his last prosthetic review four months ago",
                  "since his last prosthetic review two months ago"),
                 (24, "subjective",
                  "Relevant history: Eight weeks ago he underwent a below‑knee amputation",
                  "Relevant history: Ten months ago he underwent a below‑knee amputation")),
    "PT000248": ((3, "subjective",
                  "lithium carbonate 300 mg twice daily and quetiapine",
                  "lithium carbonate 300 mg three times daily and quetiapine"),
                 (3, "assessment",
                  "well controlled on lithium carbonate 300 mg twice daily",
                  "well controlled on lithium carbonate 300 mg three times daily"),
                 (3, "plan", "Continue lithium carbonate 300 mg orally twice daily",
                  "Continue lithium carbonate 300 mg orally three times daily"),
                 (10, "subjective", "bipolar disorder, well‑controlled on lithium.",
                  "bipolar disorder, well‑controlled on quetiapine and lamotrigine."),
                 (10, "plan",
                  "Lithium carbonate 300 mg twice daily will be continued, with a serum lithium "
                  "level scheduled in four weeks as part of routine bipolar follow‑up.",
                  "Her quetiapine 300 mg and lamotrigine 25 mg each morning will be continued, "
                  "with routine bipolar follow‑up unchanged."),
                 (15, "subjective",
                  "No side effects from lithium or quetiapine; denies insomnia, tremor, polyuria, "
                  "or gastrointestinal upset.",
                  "No side effects from quetiapine or lamotrigine; denies insomnia, tremor, "
                  "sedation, rash or gastrointestinal upset."),
                 (15, "assessment",
                  "well controlled on lithium carbonate 300 mg TID and quetiapine 100 mg "
                  "nocte. Therapeutic lithium level (0.78 mEq/L) and normal renal, hepatic and "
                  "thyroid function support continuation of current regimen.",
                  "well controlled on quetiapine 300 mg once daily and lamotrigine 25 mg once "
                  "daily. Normal renal, hepatic and thyroid function and no rash support "
                  "continuation of current regimen."),
                 (15, "plan",
                  "1. Continue lithium carbonate 300 mg PO three times daily and quetiapine "
                  "100 mg PO nightly.\n2. Repeat lithium level, serum creatinine, eGFR and TSH",
                  "1. Continue quetiapine 300 mg PO once daily and lamotrigine 25 mg PO once "
                  "daily.\n2. Repeat serum creatinine, eGFR and TSH")),
    "PT000962": ((2, "subjective",
                  "seizure precautions are in place.\n\nEsperance reports a sudden onset of "
                  "right\u2011sided weakness, facial droop and slurred speech beginning about "
                  "two hours before arrival. She denies any head trauma and is not on "
                  "anticoagulant therapy.",
                  "seizure precautions are in place. She has residual right\u2011sided "
                  "weakness and word\u2011finding difficulty from her stroke six months ago."
                  "\n\nEsperance was brought in after a sudden loss of vision to her right "
                  "side with inability to read, beginning about two hours before arrival, "
                  "followed by drowsiness. Her family deny any head trauma and she is not on "
                  "anticoagulant therapy."),
                 (2, "objective",
                  "Neurological exam: GCS 9, dense right hemiplegia, global aphasia, "
                  "left‑gaze deviation. NIHSS score 22.",
                  "Neurological exam: GCS 12, right homonymous hemianopia with inability to read "
                  "but preserved writing, reduced pinprick and light touch over the right limbs, "
                  "and the right hemiparesis and word‑finding difficulty established since "
                  "her previous infarct. NIHSS score 17."),
                 (2, "assessment",
                  "confirms an extensive left MCA infarct with mass effect.",
                  "confirms an extensive left posterior cerebral artery territory infarct "
                  "involving the occipital lobe and thalamus, with mass effect; this is a "
                  "recurrent stroke in a vessel other than the one infarcted six months ago."),
                 (2, "plan", " 4. 5. Follow‑up:", " 4. Follow‑up:")),
}

# A timeline entry restating the note of a visit it does not belong to. The visit is named by its
# own event index, because the entries are not stored in index order.
AS_THE_SUMMARY_READS: Dict[str, Tuple[Tuple[int, str, str], ...]] = {
    "PT000220": ((21, "6 months after a below-knee amputation",
                  "8 months after a below-knee amputation"),),
    "PT000962": ((2,
                  "Esperance was brought to the emergency department with sudden right-sided "
                  "weakness, facial droop and slurred speech that began about 2 hours before "
                  "arrival. GCS 9, dense right hemiplegia with global aphasia and gaze deviation "
                  "to the left, NIHSS 22. Diagnosed with Large-territory ischaemic stroke with "
                  "cerebral oedema; airway protection, head elevation 30 degrees, nasogastric "
                  "feeding, aspirin, DVT prevention, and neurosurgical review for malignant "
                  "oedema. This was the second such episode recorded, with blood pressure 137/88 "
                  "mmHg, weight 69.1 kg and temperature 37.2 °C.",
                  "Esperance was brought to the emergency department with sudden loss of vision to "
                  "her right side and inability to read that began about 2 hours before arrival, "
                  "followed by drowsiness. GCS 12, right homonymous hemianopia with right-sided "
                  "sensory loss, over the weakness and word-finding difficulty left by her stroke "
                  "six months earlier, NIHSS 17. Diagnosed with Recurrent large-territory "
                  "ischaemic stroke, left posterior cerebral artery territory; airway protection, "
                  "head elevation 30 degrees, nasogastric feeding, aspirin, DVT prevention, and "
                  "neurosurgical review for malignant oedema. This was the second such episode "
                  "recorded, with blood pressure 137/88 mmHg, weight 62.8 kg and temperature "
                  "37.2 °C."),),
}

# A highlight list naming the wrong visit's findings. The visit, the list, what it holds and what
# it should hold.
AS_THE_HIGHLIGHTS_READ: Dict[str, Tuple[Tuple[int, str, Tuple[str, ...], Tuple[str, ...]], ...]] = {
    "PT000962": ((2, "diagnosis_highlights",
                  ("Large-territory ischaemic stroke with cerebral oedema",),
                  ("Recurrent large-territory ischaemic stroke, left posterior cerebral artery "
                   "territory", "Epilepsy")),
                 (2, "imaging_highlights",
                  ("Head CT: Acute left middle cerebral artery territory infarct",),
                  ("Head CT: Acute left posterior cerebral artery territory infarct",))),
}


def _restaged(written: Any) -> Any:
    """One string with the pre-cirrhotic stage read as the cirrhosis it cannot go back from.

    Args:
        written: A field, which may not be a string.

    Returns:
        The field.
    """
    if not isinstance(written, str):
        return written
    return written.replace(A_PRE_CIRRHOTIC_STAGE, AS_THE_CIRRHOSIS_READS)


def _the_admission_restaged(encounter: Dict[str, Any], tally: Counter) -> int:
    """One admission's diagnosis and narrative reading the cirrhosis the record holds.

    Args:
        encounter: The encounter, corrected in place.
        tally: What was corrected.

    Returns:
        How many fields changed.
    """
    changed = 0
    for diagnosis in encounter["metadata"].get("diagnoses") or ():
        if _restaged(diagnosis.get("name")) != diagnosis.get("name"):
            diagnosis["name"] = _restaged(diagnosis["name"])
            changed += 1
    body = (encounter.get("note") or {}).get("note") or {}
    for field in THE_FIELDS_THAT_NAME_THE_ADMISSION:
        if _restaged(body.get(field)) != body.get(field):
            body[field] = _restaged(body[field])
            changed += 1
    if changed:
        tally["an admission staging a cirrhotic liver as pre-cirrhotic"] += changed
    return changed


def _the_orders_replaced(orders: List[Dict[str, Any]], tally: Counter) -> int:
    """One visit's psychiatric orders replaced by the regimen in force at its date.

    Args:
        orders: The visit's medication list, corrected in place.
        tally: What was corrected.

    Returns:
        1 where the list changed, 0 where it already holds the regimen.
    """
    held = [order for order in orders if order.get("drug_name") in THE_DRUGS_THE_REGIMEN_REPLACES]
    wanted = [dict(order) for order in THE_REGIMEN_IN_FORCE]
    if held == wanted:
        return 0
    for order in held:
        orders.remove(order)
    orders.extend(wanted)
    tally["a visit ordering a regimen the record has left behind"] += 1
    return 1


def the_regimen_corrected(record: Tuple[str, List[Dict[str, Any]]], tally: Counter) -> int:
    """One patient's orders brought onto the regimen their record keeps.

    Args:
        record: The patient's number and their encounters, corrected in place.
        tally: What was corrected.

    Returns:
        How many orders changed.
    """
    mrn, encounters = record
    changed = 0
    for encounter in encounters:
        event, orders = encounter["metadata"]["event_index"], encounter.get("medications")
        if not isinstance(orders, list):
            continue
        if event in AS_THE_REGIMEN_IS_ORDERED.get(mrn, ()):
            changed += _the_orders_replaced(orders, tally)
        for at_event, drug, schedule in AS_THE_SCHEDULE_READS.get(mrn, ()):
            if at_event != event:
                continue
            for order in orders:
                if order.get("drug_name") == drug and order.get("frequency") != schedule:
                    order["frequency"] = schedule
                    tally["an order on a schedule the record does not keep"] += 1
                    changed += 1
    return changed


def the_liver_staging_corrected(record: Tuple[str, List[Dict[str, Any]]], tally: Counter) -> int:
    """One patient's liver admissions read against the cirrhosis their record already holds.

    Args:
        record: The patient's number and their encounters, corrected in place.
        tally: What was corrected.

    Returns:
        How many fields changed.
    """
    mrn, encounters = record
    filed = AS_THE_LIVER_IS_STAGED.get(mrn, ())
    return sum(_the_admission_restaged(encounter, tally) for encounter in encounters
               if encounter["metadata"]["event_index"] in filed)


def the_liver_timeline_corrected(patient: Dict[str, Any], tally: Counter) -> int:
    """One patient's timeline entries reading the cirrhosis their admission now names.

    Args:
        patient: The patient record, corrected in place.
        tally: What was corrected.

    Returns:
        How many entries changed.
    """
    filed = AS_THE_LIVER_IS_STAGED.get(patient.get("mrn_no"), ())
    changed = 0
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") not in filed:
            continue
        if _restaged(entry.get("encounter_summary")) != entry.get("encounter_summary"):
            entry["encounter_summary"] = _restaged(entry["encounter_summary"])
            changed += 1
        named = (entry.get("key_highlights") or {}).get("diagnosis_highlights")
        if isinstance(named, list) and [_restaged(one) for one in named] != named:
            entry["key_highlights"]["diagnosis_highlights"] = [_restaged(one) for one in named]
            changed += 1
    if changed:
        tally["a timeline entry staging a cirrhotic liver as pre-cirrhotic"] += changed
    return changed


def the_passages_corrected(record: Tuple[str, List[Dict[str, Any]]], tally: Counter) -> int:
    """One patient's notes brought onto what the rest of the record states.

    Args:
        record: The patient's number and their encounters, corrected in place.
        tally: What was corrected.

    Returns:
        How many passages changed.
    """
    mrn, encounters = record
    changed = 0
    for encounter in encounters:
        event = encounter["metadata"]["event_index"]
        body = (encounter.get("note") or {}).get("note") or {}
        for at_event, field, was, instead in AS_THE_NOTE_READS.get(mrn, ()):
            if at_event != event or not isinstance(body.get(field), str):
                continue
            settled = the_passage_settled(body[field], was, instead)
            if settled != body[field]:
                body[field] = settled
                tally["a passage stating what the record denies"] += 1
                changed += 1
    return changed


def the_timeline_corrected(patient: Dict[str, Any], tally: Counter) -> int:
    """One patient's timeline brought onto the visit each entry belongs to.

    Args:
        patient: The patient record, corrected in place.
        tally: What was corrected.

    Returns:
        How many entries changed.
    """
    mrn = patient.get("mrn_no")
    if mrn not in AS_THE_SUMMARY_READS and mrn not in AS_THE_HIGHLIGHTS_READ:
        return 0
    entries = {entry.get("event_index"): entry
               for entry in patient.get("expected_event_timeline") or ()}
    changed = 0
    for at_event, was, instead in AS_THE_SUMMARY_READS.get(mrn, ()):
        entry = entries.get(at_event)
        held = (entry or {}).get("encounter_summary")
        if isinstance(held, str) and was in held:
            entry["encounter_summary"] = held.replace(was, instead)
            tally["a timeline entry restating another visit"] += 1
            changed += 1
    for at_event, key, was, instead in AS_THE_HIGHLIGHTS_READ.get(mrn, ()):
        entry = entries.get(at_event)
        held = ((entry or {}).get("key_highlights") or {}).get(key)
        if held == list(was):
            entry["key_highlights"][key] = list(instead)
            tally["a highlight naming another visit's findings"] += 1
            changed += 1
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    roster = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    timelines = sum(the_timeline_corrected(patient, tally)
                    + the_liver_timeline_corrected(patient, tally) for patient in roster)
    passages = sum(the_passages_corrected(record, tally)
                   + the_liver_staging_corrected(record, tally)
                   + the_regimen_corrected(record, tally) for record in emr.items())
    if not dry_run:
        if timelines:
            write(DATA_DIR / patient_file, roster)
        if passages:
            write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
