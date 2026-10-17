"""
Gives one record's diabetes and kidney disease a first day, and its two crises separate ones.

PT000494 carries type 2 diabetes and chronic kidney disease, and neither is ever diagnosed. The
diabetes appears fully formed in the emergency note of two years ago, which calls her ketoacidosis
"precipitated by missed insulin ... on a background of type 2 diabetes", and the clinic visit a
month later says it will "continue insulin glargine at 10 units" -- so she was on insulin before
the first visit that names the disease. The kidney disease is claimed on the same note and on the
two after it while her creatinine is 53 micromoles per litre and her filtration 107, which is a
normal kidney; the first abnormal figure in the record is the 156 and the filtration of 34 at the
renal clinic ten months ago, where the stage is announced as though it had always been known.

Both get the beginning the record's own figures point to. The ketoacidosis of two years ago is her
presentation, not a relapse: ketosis-prone type 2 diabetes presenting in crisis is common in West
Africa, insulin starts there, and the clinic a month later is the first review rather than a
continuation. The kidney disease begins where the creatinine does, at the renal clinic, with the
albumin-creatinine ratio of 8 found a year earlier left standing as the early nephropathy it is.

The second crisis, fifteen months ago, is the one that was precipitated by missed insulin, and it
is written as a copy of the first: the same blood pressure of 101/64, the same pulse of 85, the
same glucose of 38.2, the same pH of 7.11, the same lactate. A second ketoacidosis caught after
one day instead of two reads differently, so it does: tachycardic and dehydrated but less acidotic,
because she came in sooner the second time.

Usage:
    python src/sampling/let_each_illness_begin_where_the_record_finds_it.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_an_illness_had_once_be_had_once import said_everywhere
from sampling.let_the_record_name_the_patient_it_belongs_to import every_string_about_the_patient

DATA_DIR = ROOT / "data"
EMR_FILE = "emr.json"
PATIENTS_FILE = "patients.json"
SEED_FILE = "session_seeds.json"
WHOSE_RECORD = "PT000494"

# A narrow no-break space and a non-breaking hyphen run through these notes.
_GAP = r"[\s  ]*"
_HYPHEN = r"[‐-―-]"
# A gap that has to be there, as against one that may be, for a phrase whose words a
# non-breaking space has already joined: "type 2" is written with one, and a plain space
# never matches it.
_SPACE = r"[\s\u202f\u00a0]+"

THE_CRISIS_THAT_DIAGNOSED_HER = 5
THE_CRISIS_THAT_FOLLOWED = 9

# What the visits that claim an illness she has not been given yet should say instead.
AS_THE_ILLNESS_BEGINS: Dict[int, Tuple[Tuple[str, str], ...]] = {
    5: ((rf"{_SPACE}and admits that she missed her insulin doses during the illness\.",
         ". She has not been seen for any of this before, and takes no medicines for diabetes "
         "because none has ever been prescribed."),
        (rf"most likely precipitated by missed insulin and possibly an infection, on a background "
         rf"of type 2 diabetes, chronic kidney disease, bipolar disorder\.",
         "and this is the presentation of her diabetes rather than a relapse of a known one: a "
         "ketosis-prone type 2 pattern, possibly brought on by an intercurrent infection, in a "
         "woman whose only established diagnosis until today is bipolar disorder."),
        (rf"stressing the importance of never stopping insulin",
         "explaining that she now has diabetes and will go home on insulin, and stressing the "
         "importance of never stopping it"),),
    7: ((rf"We will continue insulin glargine at 10{_GAP}units subcutaneously once daily",
         "We will keep her on the insulin glargine 10 units subcutaneously once daily that was "
         "started when she was discharged a month ago"),
        (rf"although renal function tests remain within normal limits for her chronic kidney "
         rf"disease stage\.",
         "although her renal function tests are still normal, so this is the earliest change "
         "rather than established kidney disease."),),
    9: ((rf"Background of type{_SPACE}2 diabetes mellitus, chronic kidney disease "
         rf"stage{_SPACE}1 and bipolar disorder\.",
         "Background of type 2 diabetes mellitus, diagnosed at her ketoacidosis nine months ago, "
         "and bipolar disorder."),),
    13: ((rf"on background of chronic kidney disease, type{_SPACE}2 diabetes mellitus\.",
          "on a background of type 2 diabetes mellitus."),),
    14: ((rf"with known bipolar disorder, chronic kidney disease \(stage 3b\) and type 2 diabetes "
          rf"mellitus, presents for her routine kidney clinic review\.",
          "with known bipolar disorder and type 2 diabetes mellitus, referred after the fatigue "
          "she was seen for two months ago turned up a creatinine of 156 micromoles per litre "
          "where every earlier panel had been normal."),
         (rf"stage 3b \(eGFR 34{_GAP}mL/min/1\.73m²\), stable but with evidence of progression:",
          "stage 3b (eGFR 34 mL/min/1.73m2), newly diagnosed today and already with:"),),
}

# The second crisis, written as a copy of the first, read as one caught a day sooner.
AS_THE_SECOND_CRISIS_READS: Tuple[Tuple[str, str], ...] = (
    (rf"Patient reports two days of excessive thirst, polyuria, vomiting, abdominal pain and rapid "
     rf"deep breathing\.",
     "Patient reports one day of excessive thirst, polyuria, vomiting and rapid deep breathing, "
     "and came in as soon as the vomiting started because she recognised it from last time."),
    (rf"Vitals: BP 101/64{_GAP}mmHg, PR 85{_GAP}bpm, Temp 36\.7{_GAP}°C, RR 25/min",
     "Vitals: BP 108/70 mmHg, PR 104 bpm, Temp 36.7 °C, RR 22/min"),
    (rf"Labs: beta{_HYPHEN}hydroxybutyrate 7\.8{_GAP}mmol/L ↑; glucose 38\.2{_GAP}mmol/L ↑; "
     rf"arterial pH 7\.11 ↑; bicarbonate 6{_GAP}mmol/L ↑; lactate 6\.1{_GAP}mmol/L ↑;",
     "Labs: beta-hydroxybutyrate 5.4 mmol/L ↑; glucose 29.6 mmol/L ↑; arterial pH 7.22 "
     "↓; bicarbonate 11 mmol/L ↓; lactate 2.8 mmol/L;"),
    (rf"WCC 18\.6{_GAP}×10⁹/L ↑", "WCC 11.2 ×10⁹/L"),
    (rf"Severe DKA precipitated by missed insulin doses\.",
     "Moderate diabetic ketoacidosis precipitated by missed insulin doses, caught earlier than "
     "the episode nine months ago."),
    (rf"Marked metabolic acidosis with high ketones and hyperglycaemia\.",
     "Metabolic acidosis with raised ketones and hyperglycaemia, both less marked than last time."),
    (rf"Diagnosis: severe diabetic ketoacidosis \(E10\.1\)\.",
     "Diagnosis: moderate diabetic ketoacidosis (E11.1)."),
)
# Its figures, which the panels carry as well as the prose.
AS_THE_SECOND_CRISIS_MEASURES = {"Beta-hydroxybutyrate": "5.4 mmol/L", "Glucose": "29.6 mmol/L",
                                 "pH": "7.22", "Lactate": "2.8 mmol/L",
                                 "Partial Pressure of Carbon Dioxide": "27 mmHg",
                                 "pCO2": "26 mmHg", "Base Excess": "-13 mmol/L",
                                 "Bicarbonate": "11 mmol/L",
                                 "White Blood Cell Count": "11.2 x10^9/L"}
AS_THE_SECOND_CRISIS_LOOKED = {"BP": "108/70", "PR": 104, "RR": 22}
# A ketoacidosis is not a mild illness, however much better the second one is than the first.
HOW_SEVERE_THE_SECOND_CRISIS_IS = "Moderate"
# A second episode is not a new presentation.
WHAT_A_SECOND_EPISODE_IS = "Chronic - Acute Decompensation / Exacerbation"

# The planned summaries of the two crises, which carry a paediatric fluid order written for a
# child and given to a woman of fifty-four, and the figures the second one no longer shares.
AS_THE_SUMMARIES_READ: Tuple[Tuple[str, str], ...] = (
    ("; paediatric fluids given slowly to reduce cerebral oedema risk.", "."),
    ("dKA protocol", "DKA protocol"),
    ("with blood pressure 101/64 mmHg, weight 62 kg",
     "with blood pressure 108/70 mmHg, weight 62 kg"),
)
AS_THE_SECOND_SUMMARY_READS: Tuple[Tuple[str, str], ...] = (
    ("fast deep breathing for 2 days", "fast deep breathing for 1 day"),
)
AS_THE_FIRST_SUMMARY_READS: Tuple[Tuple[str, str], ...] = (
    ("Diagnosed with Diabetic ketoacidosis;",
     "Diagnosed with new-onset diabetes presenting as diabetic ketoacidosis;"),
)


def the_prose_settled(held: Any, readings: Tuple[Tuple[str, str], ...]) -> int:
    """Apply one set of readings to every piece of prose in a visit, in place.

    Args:
        held: Any part of the record, corrected in place.
        readings: Pattern and replacement pairs.

    Returns:
        How many pieces of prose changed.
    """
    changed = 0
    for container, key, written in list(every_string_about_the_patient(held)):
        corrected = written
        for pattern, instead in readings:
            corrected = re.sub(pattern, instead, corrected)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_measurements_settled(encounter: Dict[str, Any]) -> int:
    """Put the second crisis's panels and vitals onto its own figures, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many figures changed.
    """
    changed = 0
    for panel in encounter.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            instead = AS_THE_SECOND_CRISIS_MEASURES.get(str(metric.get("name")))
            if instead and metric.get("observed_value") != instead:
                metric["observed_value"] = instead
                changed += 1
    vitals = encounter.get("vitals") or {}
    for name, instead in AS_THE_SECOND_CRISIS_LOOKED.items():
        if vitals.get(name) != instead:
            vitals[name] = instead
            changed += 1
    for field, instead in (("severity", HOW_SEVERE_THE_SECOND_CRISIS_IS),
                           ("acuity", WHAT_A_SECOND_EPISODE_IS)):
        if encounter["metadata"].get(field) != instead:
            encounter["metadata"][field] = instead
            changed += 1
    return changed


def the_summaries_settled(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Put the planned summaries of the two crises onto what the visits now say, in place.

    Args:
        patient: Her patient entry, whose timeline is corrected in place.
        record: Her conversations, which quote the summaries.

    Returns:
        How many summaries changed.
    """
    changed = 0
    for entry in patient.get("expected_event_timeline") or []:
        index = entry.get("event_index")
        readings = AS_THE_SUMMARIES_READ
        if index == THE_CRISIS_THAT_FOLLOWED:
            readings += AS_THE_SECOND_SUMMARY_READS
            for field, instead in (("severity", HOW_SEVERE_THE_SECOND_CRISIS_IS),
                                   ("acuity", WHAT_A_SECOND_EPISODE_IS)):
                if entry.get(field) != instead:
                    entry[field] = instead
                    changed += 1
        elif index == THE_CRISIS_THAT_DIAGNOSED_HER:
            readings += AS_THE_FIRST_SUMMARY_READS
        was = str(entry.get("encounter_summary") or "")
        corrected = was
        for said, instead in readings:
            corrected = corrected.replace(said, instead)
        if corrected != was:
            entry["encounter_summary"] = corrected
            said_everywhere(record, ((was, corrected),))
            changed += 1
    return changed


def the_record_settled(encounters: List[Dict[str, Any]], patient: Dict[str, Any],
                       record: Dict[str, Any]) -> Dict[str, int]:
    """Give each illness in one record a first day, and each crisis its own figures, in place.

    Args:
        encounters: Her visits, corrected in place.
        patient: Her patient entry, whose timeline is corrected in place.
        record: Her conversations, which quote the timeline.

    Returns:
        A tally of what changed, by what it was.
    """
    counted: Dict[str, int] = {}

    def tally(what: str, how_many: int) -> None:
        if how_many:
            counted[what] = counted.get(what, 0) + how_many

    for encounter in encounters:
        index = encounter["metadata"]["event_index"]
        tally("a line claiming an illness the record had not reached yet",
              the_prose_settled(encounter, AS_THE_ILLNESS_BEGINS.get(index, ())))
        if index == THE_CRISIS_THAT_FOLLOWED:
            tally("a line the second crisis shared with the first",
                  the_prose_settled(encounter, AS_THE_SECOND_CRISIS_READS))
            tally("a figure the second crisis shared with the first",
                  the_measurements_settled(encounter))
    tally("a planned summary of a crisis that said something else",
          the_summaries_settled(patient, record))
    return counted


def _cohort(dry_run: bool) -> Dict[str, int]:
    """Let each illness in the one record that never diagnoses them begin where it is found."""
    emr = json.loads((DATA_DIR / EMR_FILE).read_text(encoding="utf-8"))
    patients = json.loads((DATA_DIR / PATIENTS_FILE).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / SEED_FILE).read_text(encoding="utf-8"))
    patient = next(entry for entry in patients if entry["mrn_no"] == WHOSE_RECORD)
    counted = the_record_settled(emr.get(WHOSE_RECORD) or [], patient,
                                 seeds.get(WHOSE_RECORD) or {})
    if counted and not dry_run:
        for path, held in ((EMR_FILE, emr), (PATIENTS_FILE, patients), (SEED_FILE, seeds)):
            write(DATA_DIR / path, held)
    return counted


def main() -> None:
    """Let each illness begin on the day the record finds it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({"train": _cohort(arguments.dry_run)}, indent=1))


if __name__ == "__main__":
    main()
