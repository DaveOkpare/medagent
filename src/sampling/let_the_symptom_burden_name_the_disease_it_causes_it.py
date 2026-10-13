"""
Attributes three palliative symptom burdens to the diseases that cause them rather than to a treated virus.

Five visits across four records coded advanced HIV disease receiving palliative care. One of them,
PT000738's, was moved to a patient built for it and given the immunology advanced disease has. The
other three were left, and all three say the same impossible thing: the patient is wasting, has
chronic diarrhoea, oral candidiasis and pain "despite multiple ART regimens", and their CD4 count
is 486 with an undetectable viral load. A CD4 of 486 with nothing detectable is antiretroviral
treatment working. It is not what wastes somebody, and it is not what WHO stage 4 means.

What is making each of them ill is already written on their own problem list.

Divine Bizimana is forty-nine with cirrhosis, chronic kidney disease and hypertension. Her own
account is the anorexia and early satiety of a liver beginning to decompensate -- she describes
feeling full quickly and food losing its appeal -- which is what the portal hypertension of
cirrhosis does, alongside the wasting and the diarrhoea it brings.

Faith Akpan is twenty-two and carries hepatitis B, hepatitis C and the cirrhosis they have given
her. Three viruses are working on her liver and none of them is the one her assessment blamed.

Emmanuel Mugisha is twenty-four and in stage 5 kidney failure without dialysis. The wasting, the
chronic diarrhoea, the itch, the fatigue and the oral candidiasis are uraemia, which is exactly
what a stage 5 kidney nobody is filtering for produces, and symptom-focused care for a
twenty-four-year-old in that position is the right care and the hardest thing in his record.

So each visit keeps its palliative framing, its morphine, its loperamide and its fluconazole,
because the symptom burden is real and so is the care. What changes is which disease the record
says is causing it, and the removal of a claim that treatment had failed when the numbers beside it
say it had not.

Usage:
    python src/sampling/let_the_symptom_burden_name_the_disease_it_causes_it.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
PATIENT_FILE = "patients.json"
EMR_FILE = "emr.json"
SEED_FILE = "session_seeds.json"
WAS_CODED = "Advanced HIV disease receiving palliative care"
# The conversations call the same thing by a different name, which is why checking only the visit's
# wording found none of them.
AS_THE_CONVERSATIONS_CALL_IT = ("End-stage HIV/AIDS palliative care", WAS_CODED)


class WhatIsCausingIt(NamedTuple):
    """The disease a symptom burden belongs to, and how the record should say so.

    Attributes:
        diagnosis: What the visit should code.
        code: The code that diagnosis takes.
        listed: What the problem list should call it, or `None` to leave the list alone.
        was_listed: The entry on the problem list to replace.
        sentences: What each passage of the note should say instead.
        adds_to_the_list: Standing diseases the renamed diagnosis commits the record to.
    """

    diagnosis: str
    code: str
    was_listed: str
    listed: str
    sentences: Tuple[Tuple[str, str], ...]
    adds_to_the_list: Tuple[str, ...] = ()


WHAT_IS_CAUSING_IT: Dict[int, Any] = {}
# The planned summary of each of these visits is the sentence every brief that looks back at it
# quotes, so it has to stop saying the same thing the note stopped saying. PT000718's begins with
# another patient's name, which is how a template that was copied between records shows.
AS_THE_SUMMARY_SHOULD_READ: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "PT000054": (("despite multiple ART regimens",
                  "though her antiretroviral treatment is suppressing the virus"),),
    "PT000298": (("despite multiple ART regimens",
                  "though her antiretroviral treatment is suppressing the virus"),),
    "PT000718": (("Theoneste was seen", "Emmanuel was seen"),
                 ("despite multiple ART regimens",
                  "though his antiretroviral treatment is suppressing the virus")),
}
THE_DISEASE_BEHIND_IT: Dict[Tuple[str, int], WhatIsCausingIt] = {
    ("PT000054", 19): WhatIsCausingIt(
        "Decompensating liver cirrhosis with chronic kidney disease, symptom-focused care",
        "K74.6", "", "",
        (("Divine is living with advanced HIV disease receiving palliative care and is experiencing "
          "a moderate symptom burden characterised by ongoing wasting, chronic diarrhoea and pain. "
          "Her CD4 count remains relatively preserved and her viral load is suppressed. She also "
          "has chronic kidney disease that appears stable without new renal symptoms, liver "
          "cirrhosis without signs of decompensation, and hypertension that is currently "
          "controlled. The poor appetite and inadequate nutrition are likely multifactorial, "
          "related to oral candidiasis, chronic diarrhoea, possible medication side effects and "
          "metabolic changes of advanced disease.",
          "Her HIV is not what is making Divine ill. Her CD4 count is preserved and her viral load "
          "undetectable, which is the antiretroviral treatment working, and a virus that "
          "suppressed does not waste anybody. The moderate symptom burden belongs to her liver: "
          "the early satiety and the loss of appetite she describes, with the muscle wasting and "
          "the chronic diarrhoea, are a cirrhosis that has begun to decompensate rather than one "
          "without signs of it. Her chronic kidney disease adds to the nausea and the poor intake "
          "and her hypertension is controlled. The inadequate nutrition is multifactorial -- "
          "portal hypertension and early satiety, oral candidiasis, chronic diarrhoea and possible "
          "medication side effects -- and it is the liver that sets the course."),)),
    ("PT000054", 14): WhatIsCausingIt(
        "Decompensating liver cirrhosis with chronic kidney disease, symptom-focused care",
        "K74.6", "", "",
        (("Advanced HIV disease (B20) receiving palliative care, moderate symptom burden on a "
          "background of chronic kidney disease (stage 4), hypertension. ART remains virologically "
          "suppressed but immune recovery suboptimal. Goals of care discussed with patient.",
          "Symptom-focused care for a decompensating liver cirrhosis with stage 4 chronic kidney "
          "disease and hypertension, carrying a moderate symptom burden. Her antiretroviral "
          "treatment is suppressing the virus, so what she is being cared for is the liver and the "
          "kidney rather than the HIV. Goals of care discussed with patient."),)),
    ("PT000298", 6): WhatIsCausingIt(
        "Decompensating liver cirrhosis from chronic hepatitis B and C, symptom-focused care",
        "K74.6", "End-stage HIV/AIDS palliative care",
        "HIV infection (on antiretroviral therapy, suppressed)",
        (("Advanced HIV disease (WHO stage 4) receiving palliative care, moderate symptom burden on "
          "a background of chronic hepatitis C. Current HIV treatment remains virologically "
          "suppressed (CD4 486 cells/µL, VL <50 copies/mL). High symptom burden from pain, "
          "diarrhoea and oral candidiasis; goals of care focus on comfort, functional preservation "
          "and avoidance of hospital admission.",
          "Decompensating cirrhosis on a background of chronic hepatitis B and chronic hepatitis C, "
          "with a moderate symptom burden. Her HIV is suppressed (CD4 486 cells/µL, VL <50 "
          "copies/mL) and is not what is wasting her at twenty-two: three viruses have been working "
          "on her liver and two of them are still doing it. High symptom burden from pain, "
          "diarrhoea and oral candidiasis; goals of care focus on comfort, functional preservation "
          "and avoidance of hospital admission."),
         ("extreme fatigue despite multiple ART regimens",
          "extreme fatigue, though her antiretroviral treatment is working"))),
    ("PT000718", 3): WhatIsCausingIt(
        "Uraemic symptom burden in chronic kidney disease, stage 5, symptom-focused care",
        "N18.5", "", "",
        (("Advanced HIV disease receiving palliative care (B20) with moderate symptom burden, "
          "chronic kidney disease stage 5, and hypertension, all on stable background therapy. "
          "Immune status remains reasonable (CD4 486 cells/μL, VL <50 copies/mL) but the high "
          "symptom load warrants continued comfort‑focused management. Goals of care remain "
          "symptom relief, maintenance of functional ability and avoidance of hospital admission.",
          "Uraemic symptom burden in stage 5 chronic kidney disease, with hypertension and a "
          "suppressed HIV infection on stable antiretroviral therapy. His immune status is not the "
          "problem and his CD4 of 486 with an undetectable viral load says so: the wasting, the "
          "chronic diarrhoea, the itch and the fatigue are what a kidney filtering at this level "
          "produces in somebody nobody is dialysing, and at twenty-four that is the whole of what "
          "this clinic can offer him. Goals of care remain symptom relief, maintenance of "
          "functional ability and avoidance of hospital admission."),
         ("extreme fatigue despite being on several ART regimens",
          "extreme fatigue, though his antiretroviral treatment is working")),
        # Naming the kidney as the cause commits the record to carrying it: his list held the
        # virus and nothing else, which left the stage 5 disease diagnosed and unlisted.
        ("Chronic kidney disease, stage 5 (kidney failure)", "Hypertension")),
}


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


def named_for_what_causes_it(patient: Dict[str, Any], encounters: Any) -> Counter:
    """Names the disease behind one patient's symptom burden, in the coding and in the note.

    Args:
        patient: The patient, changed in place.
        encounters: Their visits, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    mrn = str(patient.get("mrn_no") or "")
    for encounter in encounters or []:
        metadata = encounter.get("metadata") or {}
        behind = THE_DISEASE_BEHIND_IT.get((mrn, int(metadata.get("event_index") or 0)))
        if behind is None:
            continue
        for diagnosis in metadata.get("diagnoses") or []:
            if str(diagnosis.get("name") or "") != WAS_CODED:
                continue
            diagnosis["name"] = behind.diagnosis
            diagnosis["icd10_code"] = behind.code
            changed["a burden coded to the disease behind it"] += 1
        if metadata.get("linked_condition") in AS_THE_CONVERSATIONS_CALL_IT:
            metadata["linked_condition"] = behind.diagnosis
            changed["a visit's topic named for the disease behind it"] += 1
        changed["a passage that stopped blaming a treated virus"] += rewritten(
            ((encounter.get("note") or {}).get("note")) or {}, behind.sentences)
        for planned in patient.get("expected_event_timeline") or []:
            if int(planned.get("event_index") or 0) != int(metadata.get("event_index") or 0):
                continue
            if planned.get("linked_condition") in AS_THE_CONVERSATIONS_CALL_IT:
                planned["linked_condition"] = behind.diagnosis
                changed["a planned visit's topic named for the disease behind it"] += 1
            # The planned visit's own summary names the diagnosis in a sentence, and the recap
            # quoted into every brief that looks back at this visit is a copy of that sentence.
            # The planned visit also lists its diagnoses as highlights, which a recap reads.
            highlights = ((planned.get("key_highlights") or {}).get("diagnosis_highlights") or [])
            for position, named in enumerate(highlights):
                if str(named) in AS_THE_CONVERSATIONS_CALL_IT:
                    highlights[position] = behind.diagnosis
                    changed["a planned visit's highlight named for the disease behind it"] += 1
            summary = planned.get("encounter_summary")
            if isinstance(summary, str):
                settled = summary.replace(f"Diagnosed with {WAS_CODED}",
                                          f"Diagnosed with {behind.diagnosis}")
                for was, instead in AS_THE_SUMMARY_SHOULD_READ.get(mrn, ()):
                    if instead not in settled:
                        settled = settled.replace(was, instead)
                if settled != summary:
                    planned["encounter_summary"] = settled
                    changed["a planned visit's summary named for the disease behind it"] += 1
        if behind.was_listed:
            listed = patient.get("medical_conditions") or []
            if behind.was_listed in listed:
                patient["medical_conditions"] = [behind.listed if one == behind.was_listed else one
                                                 for one in listed]
                changed["a problem list that stopped calling it end-stage"] += 1
        for standing in behind.adds_to_the_list:
            listed = patient.setdefault("medical_conditions", [])
            if standing not in listed:
                listed.append(standing)
                changed["a standing disease brought onto the problem list"] += 1
    return changed


def the_recaps_that_quote_it(mrn: str, seed: Dict[str, Any]) -> int:
    """Brings the recap quoted into each brief onto the summary it is a copy of.

    A brief that looks back at a visit quotes that visit's planned summary word for word. The
    summaries here were corrected and the copies were not -- and `let_the_recap_quote_the_visit_it
    _cites` does not see the drift, because the citation it checks still points where it always
    did. So the same corrections are made to the copies.

    Args:
        mrn: The patient's record number.
        seed: Their conversations, changed in place.

    Returns:
        How many briefs changed.
    """
    pairs = (tuple((f"Diagnosed with {WAS_CODED}", f"Diagnosed with {behind.diagnosis}")
                   for (whose, _event), behind in THE_DISEASE_BEHIND_IT.items() if whose == mrn)
             + AS_THE_SUMMARY_SHOULD_READ.get(mrn, ()))
    if not pairs:
        return 0
    changed = 0
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            details = segment.get("details")
            if not isinstance(details, str):
                continue
            corrected = details
            for was, instead in pairs:
                if instead not in corrected:
                    corrected = corrected.replace(was, instead)
            if corrected != details:
                segment["details"] = corrected
                changed += 1
    return changed


def the_conversations_about_it(mrn: str, encounters: Any, seed: Dict[str, Any]) -> Counter:
    """Points the conversations about these visits at what the visits now find.

    A segment naming a condition its own cited visit no longer codes leaves a model reading one
    thing in the chat and another in the record.

    Args:
        mrn: The patient's record number.
        encounters: Their visits.
        seed: Their conversations, changed in place.

    Returns:
        What changed.
    """
    renamed = {int(event): behind.diagnosis
               for (whose, event), behind in THE_DISEASE_BEHIND_IT.items() if whose == mrn}
    if not renamed:
        return Counter()
    changed: Counter = Counter()
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            if str(segment.get("specific_condition_name") or "") not in AS_THE_CONVERSATIONS_CALL_IT:
                continue
            cited = [one for one in (segment.get("linked_emr_event_indices") or [])
                     if int(one) in renamed]
            if not cited:
                continue
            segment["specific_condition_name"] = renamed[int(cited[0])]
            changed["a conversation pointed at what its visit now finds"] += 1
    return changed


def main() -> None:
    """Let each symptom burden name the disease that is causing it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    patients = json.loads((DATA_DIR / PATIENT_FILE).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / EMR_FILE).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / SEED_FILE).read_text(encoding="utf-8"))
    changed: Counter = Counter()
    for patient in patients:
        mrn = str(patient.get("mrn_no") or "")
        changed.update(named_for_what_causes_it(patient, emr.get(mrn)))
        changed.update(the_conversations_about_it(mrn, emr.get(mrn), seeds.get(mrn) or {}))
        changed["a recap brought onto the summary it copies"] += the_recaps_that_quote_it(
            mrn, seeds.get(mrn) or {})
    if changed and not arguments.dry_run:
        write(DATA_DIR / PATIENT_FILE, patients)
        write(DATA_DIR / EMR_FILE, emr)
        write(DATA_DIR / SEED_FILE, seeds)
    print(json.dumps({key: value for key, value in changed.items() if value}, indent=1))


if __name__ == "__main__":
    main()
