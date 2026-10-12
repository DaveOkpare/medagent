"""
Writes the one assessment and plan the corpus left blank.

A review counted nine hundred and forty-nine visits with an empty assessment, eleven per cent of
the main cohort and six of the eval, and read them as notes abandoned half-written on the sickest
admissions. Nine hundred and forty-eight of them are not that. They are discharge summaries, which
are a different document: an admission diagnosis, a discharge diagnosis, a hospital course
narrative, the condition on discharge and the plan after it. A discharge summary has no assessment
field because the hospital course narrative is the assessment, written as a chronology instead of a
snapshot. All nine hundred and forty-eight are complete in their own shape; the count was of a
field that belongs to a different kind of note.

One is real. EV000148's eighteenth visit is an emergency SOAP note with a subjective and an
objective and then nothing -- no assessment, no plan -- on a woman bleeding from a peptic ulcer.

Everything needed to write it is already in the record, and the record says more than the coding
does. Her haemoglobin is 10 g/dL with a normal mean cell volume, her coagulation screen and liver
function are normal, and her Helicobacter pylori stool antigen is positive while she is taking an
unlabelled non-steroidal preparation she calls her ulcer tablets -- two causes of the same ulcer at
once. And her creatinine is 678 micromoles per litre, where it has sat since the severe malaria
two months before and where it stays for the rest of her record: established renal failure that no
visit ever names. So the assessment names it, and the plan does what a renal failure obliges --
fluids reassessed rather than scheduled, no non-steroidal analgesia ever again, doses adjusted for
clearance, and the referral nobody has yet made.

Usage:
    python src/sampling/let_the_note_say_what_the_visit_found.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
EMR_FILE = "emr_eval.json"
# A figure and its unit are separated by a narrow no-break space throughout the corpus.
THIN = " "
THE_VISIT = ("EV000148", 18)
# A discharge summary carries its assessment as a narrative, so it has no assessment field and the
# absence of one says nothing about whether it was finished.
A_DISCHARGE_SUMMARY_INSTEAD_HOLDS = ("admission_diagnosis", "discharge_diagnosis",
                                     "hospital_course_narrative", "discharge_condition",
                                     "post_discharge_plan")
THE_ASSESSMENT = (
    f"Peptic ulcer disease with an upper gastrointestinal bleed, on a background of established "
    f"renal failure that has not recovered since the severe falciparum malaria two months ago. "
    f"Three days of constant epigastric pain radiating to the back, one day of melaena and "
    f"repeated vomiting, with pallor, sweating, a pulse of 115{THIN}bpm and a blood pressure of "
    f"95/60{THIN}mmHg: compensated hypovolaemia from a bleeding ulcer, not yet shock. Haemoglobin "
    f"10.0{THIN}g/dL with a normal mean cell volume fits an acute bleed rather than long-standing "
    f"iron deficiency, and the normal coagulation screen and liver function exclude both a "
    f"coagulopathy and a variceal source. Two causes of the ulcer are present together: the "
    f"Helicobacter pylori stool antigen is positive, and the unlabelled “ulcer tablets” "
    f"she has been taking are a non-steroidal preparation. Creatinine 7.8{THIN}mg/dL with an "
    f"estimated glomerular filtration rate of 6{THIN}mL/min/1.73{THIN}m² is unchanged from "
    f"her last admission, which makes this established renal failure and not a second insult; it "
    f"rules out non-steroidal analgesia permanently and governs how she is given fluid and how "
    f"every drug is dosed. Her type 2 diabetes and her epilepsy are both on treatment and neither "
    f"is decompensated. The immediate obstacle is her reluctance about endoscopy, which is the "
    f"examination that decides whether the ulcer is still bleeding.")
THE_PLAN = (
    f"1. Admit for observation. Two wide-bore cannulae, hourly pulse and blood pressure, and a "
    f"strict fluid balance chart; nil by mouth until after endoscopy. "
    f"2. Pantoprazole 80{THIN}mg IV as a single dose, then 8{THIN}mg/hour by infusion until "
    f"endoscopy. "
    f"3. Normal saline 500{THIN}mL now, then reassess before giving more rather than running to a "
    f"schedule, because at this clearance she will not offload a fluid load. "
    f"4. She is O positive with a negative antibody screen; cross-match two units and transfuse "
    f"only if the haemoglobin falls below 7{THIN}g/dL or she becomes haemodynamically unstable. "
    f"5. Upper gastrointestinal endoscopy within 24{THIN}hours. Explain it in Luganda and in her "
    f"own words: a small camera to look at the sore in her stomach and see whether it is still "
    f"losing blood, with the throat numbed first, and done the same morning. "
    f"6. Stop the “ulcer tablets” and the herbal root decoction today, and record on the "
    f"chart that no non-steroidal anti-inflammatory is to be given again — for the ulcer and "
    f"for the kidneys. Paracetamol 500{THIN}mg orally as needed is her analgesic from now on. "
    f"7. Ondansetron 4{THIN}mg IV as needed for vomiting. "
    f"8. Treat the Helicobacter pylori once she is eating and the bleeding has settled, at doses "
    f"adjusted for her clearance, and continue omeprazole 20{THIN}mg twice daily afterwards. "
    f"9. Refer to the renal clinic before discharge. The filtration rate of 6{THIN}mL/min/1.73"
    f"{THIN}m² has stood unaddressed since the malaria admission and needs staging, a decision "
    f"about access, and an honest conversation about dialysis. "
    f"10. Capillary glucose four times daily while she is not eating, and review the epilepsy "
    f"medication's dose against her renal function before discharge.")
WHAT_THE_VISIT_FOUND: Dict[str, str] = {"assessment": THE_ASSESSMENT, "plan": THE_PLAN}


def is_a_discharge_summary(note: Dict[str, Any]) -> bool:
    """Whether a note is a discharge summary, which carries no assessment field.

    Args:
        note: The note's fields.

    Returns:
        `True` if the note is a discharge summary.
    """
    return all(field in note for field in A_DISCHARGE_SUMMARY_INSTEAD_HOLDS)


def says_nothing_it_found(note: Dict[str, Any]) -> bool:
    """Whether a note that should hold an assessment holds none.

    Args:
        note: The note's fields.

    Returns:
        `True` if the note has an assessment field and nothing in it.
    """
    if is_a_discharge_summary(note):
        return False
    return "assessment" in note and not str(note.get("assessment") or "").strip()


def filled_in(note: Dict[str, Any]) -> int:
    """Writes the assessment and plan into the one note the corpus left blank.

    Args:
        note: The note's fields, changed in place.

    Returns:
        How many fields were written.
    """
    written = 0
    for field, text in WHAT_THE_VISIT_FOUND.items():
        if not str(note.get(field) or "").strip():
            note[field] = text
            written += 1
    return written


def _report(dry_run: bool) -> Dict[str, Any]:
    """Writes the blank assessment, and counts what the review had actually counted.

    Args:
        dry_run: Report without writing.

    Returns:
        What changed and what was already complete.
    """
    emr = json.loads((DATA_DIR / EMR_FILE).read_text(encoding="utf-8"))
    mrn, event = THE_VISIT
    written = 0
    for encounter in emr.get(mrn) or []:
        if int((encounter.get("metadata") or {}).get("event_index") or 0) != event:
            continue
        written += filled_in((encounter.get("note") or {}).get("note") or {})
    if written and not dry_run:
        write(DATA_DIR / EMR_FILE, emr)
    return {"fields_written": written, "visit": f"{mrn} event {event}"}


def counted_across(cohort_files: Tuple[str, ...]) -> Dict[str, int]:
    """Counts what a missing assessment field actually means across the corpus.

    Args:
        cohort_files: The EMR files to read.

    Returns:
        How many visits are discharge summaries and how many notes really say nothing.
    """
    tally = {"discharge summaries, complete in their own shape": 0,
             "notes that should hold an assessment and hold none": 0}
    for emr_file in cohort_files:
        for encounters in json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")).values():
            for encounter in encounters:
                note = (encounter.get("note") or {}).get("note") or {}
                if is_a_discharge_summary(note):
                    tally["discharge summaries, complete in their own shape"] += 1
                elif says_nothing_it_found(note):
                    tally["notes that should hold an assessment and hold none"] += 1
    return tally


def main() -> None:
    """Let the one unwritten note say what its visit found."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({"written": _report(arguments.dry_run),
                      "counted": counted_across(("emr.json", EMR_FILE))}, indent=1))


if __name__ == "__main__":
    main()
