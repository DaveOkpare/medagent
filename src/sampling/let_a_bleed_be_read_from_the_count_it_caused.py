"""
Brings eight bleeding ulcers' notes, and the transfusions six of them need, to their own counts.

Eight emergency visits for a bleeding peptic ulcer record a haemoglobin of 3.0 to 9.0 g/dL. Their
notes read "pale, tachycardic, melena, haemoglobin 12.4 g/dL", their assessments reason from that
figure -- "haemoglobin remains above the usual transfusion threshold", "low-normal, indicating
early blood loss but no overt anaemia yet" -- and their plans say "transfuse if haemoglobin falls
below 7 g/dL", a conditional that cannot sit above the value it gates.

The note looks like the side to move until the corpus is asked. `semantic_checks.
_bleed_presenting_normally` holds a coded bleed outside the skull to arriving with a haemoglobin
under `clinical_rules.NORMAL_HAEMOGLOBIN_FROM`, the metadata grades five of these visits
life-threatening, the assessments call them life-threatening haemorrhages, and the exam finds the
patient pale and tachycardic at every one. The count is right; the note is the template residue.

So each note states the count it was given, and three things follow it:

**The reasoning.** Five assessments argue from the figure they misquote. A haemoglobin of 3.2 is
not "above the usual transfusion threshold"; 4.3 is not "within reference range" with "no
clinically significant anaemia"; 3.0 is not "low-normal ... no overt anaemia yet".

**The transfusion.** Six of the eight sit below the threshold their own plan names, so the
conditional becomes an order and the chart gets the two units of packed red cells it implies --
the shape twenty-seven other visits in this corpus already use. The two that sit above their
threshold, at 7.6 and 9.0 g/dL, keep the conditional and change nothing but the figure.

**The planned visit.** Seven planned summaries record "Full Blood Count: within normal limits"
against a count of 3.0 to 9.0, three quote the note's figure in their second-episode sentence, and
six name a transfusion threshold where a transfusion was given. Two of those thresholds -- "if Hb
below 4 g/dL", "if Hb below 5 g/dL" -- match neither the note's 6 nor its 7, and go with the rest.

Usage:
    python src/sampling/let_a_bleed_be_read_from_the_count_it_caused.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("emr.json", "patients.json"),
                "eval": ("emr_eval.json", "patient_eval.json")}

# The narrow space this corpus puts between a figure and its unit, which most anchors carry.
F = chr(0x202F)
# Two units intravenously, as the twenty-seven transfusions already in the corpus are written.
AS_A_TRANSFUSION_IS_ORDERED: Dict[str, Any] = {
    "drug_name": "Packed red blood cells",
    "dosage": 2.0,
    "dosage_unit": "units",
    "route": "intravenous",
    "frequency": "once only",
    "duration": "single transfusion",
    "adherence_status_verified": True,
}
AS_A_TRANSFUSION_IS_HIGHLIGHTED = "Packed red blood cell transfusion"


class AsTheNoteReads(NamedTuple):
    """One passage of one note, as it reads and as the count beside it says it should."""

    event_index: int
    field: str
    was: str
    instead: str


class AsTheTimelineReads(NamedTuple):
    """One planned summary or highlight, as it reads and as the corrected visit says it should."""

    event_index: int
    field: str
    was: str
    instead: str


AS_THE_NOTE_READS: Dict[str, Tuple[AsTheNoteReads, ...]] = {
    "PT000053": (
        AsTheNoteReads(7, "objective", "Hemoglobin 12.4 g/dL", "Hemoglobin 3.2 g/dL"),
        AsTheNoteReads(7, "plan",
                       f"4. Transfusion threshold: prepare for packed red cell transfusion if "
                       f"haemoglobin falls below 7{F}g/dL.",
                       f"4. Transfusion: transfuse 2{F}units of packed red cells now, then keep "
                       f"haemoglobin above 7{F}g/dL."),
        AsTheNoteReads(12, "objective", "haemoglobin 12.4 g/dL (reference 11.5‑16.5 g/dL)",
                       "haemoglobin 3.2 g/dL (reference 11.5‑16.5 g/dL)"),
        AsTheNoteReads(12, "assessment",
                       "Haemoglobin remains above the usual transfusion threshold, yet the "
                       "clinical picture is life‑threatening and warrants urgent stabilisation "
                       "and endoscopic evaluation.",
                       "Haemoglobin is far below the usual transfusion threshold and the "
                       "clinical picture is life‑threatening, warranting transfusion, "
                       "urgent stabilisation "
                       "and endoscopic evaluation."),
        # The anchor carries the sentence before the line, so the edit consumes it: a row whose
        # replacement still contains its own `was` prepends again on every run.
        AsTheNoteReads(12, "plan",
                       "urgent upper gastrointestinal endoscopy.\n- Continue omeprazole",
                       f"urgent upper gastrointestinal endoscopy.\n- Transfuse 2{F}units of "
                       f"packed red cells now, then keep haemoglobin above 7{F}g/dL.\n"
                       f"- Continue omeprazole"),
        AsTheNoteReads(17, "assessment",
                       "Full blood count shows haemoglobin 11.9 g/dL (within reference range), "
                       "white cell count 10.4 x10^9/L, platelets 303 x10^9/L; "
                       "no clinically significant anaemia.",
                       "Full blood count shows haemoglobin 4.3 g/dL (critically low), white cell "
                       "count 10.4 x10^9/L, platelets 303 x10^9/L; severe anaemia from blood "
                       "loss."),
        AsTheNoteReads(17, "plan",
                       "repeat haemoglobin daily; transfuse if haemoglobin falls below 7 g/dL.",
                       "repeat haemoglobin daily; transfuse 2 units of packed red cells now and "
                       "keep haemoglobin above 7 g/dL."),
        AsTheNoteReads(19, "objective", f"haemoglobin 11.8{F}g/dL (reference 11.5‑16.5)",
                       f"haemoglobin 6.0{F}g/dL (reference 11.5‑16.5)"),
        AsTheNoteReads(19, "assessment",
                       "Haemoglobin remains above the transfusion threshold, yet active bleeding "
                       "warrants urgent management and monitoring.",
                       "Haemoglobin has fallen to the transfusion threshold, and active bleeding "
                       "warrants urgent management and monitoring."),
        AsTheNoteReads(19, "plan",
                       f"Keep packed red cells available; transfuse if haemoglobin falls below "
                       f"6{F}g/dL.",
                       f"Transfuse 2{F}units of packed red cells now, then keep haemoglobin above "
                       f"7{F}g/dL."),
        AsTheNoteReads(22, "objective",
                       "Haemoglobin 12.5 g/dL (reference 11.5‑16.5, within low‑normal)",
                       "Haemoglobin 3.0 g/dL (reference 11.5‑16.5, critically low)"),
        AsTheNoteReads(22, "assessment",
                       "haemoglobin is low‑normal, indicating early blood loss but no overt "
                       "anaemia yet.",
                       "haemoglobin is critically low, indicating major blood loss."),
        AsTheNoteReads(22, "plan",
                       f"Monitor haemoglobin q12{F}h; transfuse packed red cells if haemoglobin "
                       f"falls <7{F}g/dL.",
                       f"Monitor haemoglobin q12{F}h; transfuse 2{F}units of packed red cells now "
                       f"and keep haemoglobin above 7{F}g/dL."),
    ),
    "PT000065": (
        AsTheNoteReads(12, "objective", "haemoglobin 12.4 g/dL (11.5‑16.5)",
                       "haemoglobin 7.6 g/dL (11.5‑16.5)"),
        AsTheNoteReads(12, "assessment",
                       "but haemoglobin remains within acceptable range",
                       "and haemoglobin has fallen to 7.6 g/dL, just above the transfusion "
                       "threshold"),
    ),
    "PT000178": (
        AsTheNoteReads(23, "objective", "Haemoglobin 13.1 g/dL (reference 11.5‑16.5)",
                       "Haemoglobin 9.0 g/dL (reference 11.5‑16.5)"),
    ),
    "PT000533": (
        AsTheNoteReads(1, "objective", f"haemoglobin 12.4{F}g/dL", f"haemoglobin 5.7{F}g/dL"),
        AsTheNoteReads(1, "assessment",
                       f"His current haemoglobin of 12.4{F}g/dL indicates mild anaemia but is not "
                       f"yet critically low.",
                       f"His current haemoglobin of 5.7{F}g/dL indicates severe anaemia from "
                       f"blood loss."),
        AsTheNoteReads(1, "plan",
                       f"type and cross‑match will be arranged and blood transfused if "
                       f"haemoglobin falls below 7{F}g/dL",
                       f"type and cross‑match will be arranged and 2{F}units of packed red cells "
                       f"transfused now to keep haemoglobin above 7{F}g/dL"),
    ),
}

# The visits whose own plan put them below its transfusion threshold.
WHERE_THE_TRANSFUSION_WAS_GIVEN: Dict[str, Tuple[int, ...]] = {
    "PT000053": (7, 12, 17, 19, 22),
    "PT000533": (1,),
}

AS_THE_TIMELINE_READS: Dict[str, Tuple[AsTheTimelineReads, ...]] = {
    "PT000053": (
        AsTheTimelineReads(7, "encounter_summary", "transfusion if Hb below 7 g/dL",
                           "transfusion of packed red cells for a haemoglobin of 3.2 g/dL"),
        AsTheTimelineReads(7, "lab_highlights", "Full Blood Count: within normal limits",
                           "Full Blood Count: Hemoglobin 3.2 g/dL"),
        AsTheTimelineReads(12, "encounter_summary", "transfusion if Hb below 7 g/dL",
                           "transfusion of packed red cells for a haemoglobin of 3.2 g/dL"),
        AsTheTimelineReads(12, "lab_highlights", "Full Blood Count: within normal limits",
                           "Full Blood Count: Hemoglobin 3.2 g/dL"),
        AsTheTimelineReads(17, "encounter_summary", "transfusion if Hb below 7 g/dL",
                           "transfusion of packed red cells for a haemoglobin of 4.3 g/dL"),
        AsTheTimelineReads(17, "encounter_summary", "haemoglobin 11.9 g/dL",
                           "haemoglobin 4.3 g/dL"),
        AsTheTimelineReads(17, "lab_highlights", "Full Blood Count: within normal limits",
                           "Full Blood Count: Hemoglobin 4.3 g/dL"),
        AsTheTimelineReads(19, "encounter_summary", "transfusion if Hb below 4 g/dL",
                           "transfusion of packed red cells for a haemoglobin of 6.0 g/dL"),
        AsTheTimelineReads(19, "lab_highlights", "Full Blood Count: within normal limits",
                           "Full Blood Count: Hemoglobin 6 g/dL"),
        AsTheTimelineReads(22, "encounter_summary", "transfusion if Hb below 5 g/dL",
                           "transfusion of packed red cells for a haemoglobin of 3.0 g/dL"),
    ),
    "PT000065": (
        AsTheTimelineReads(12, "encounter_summary", "haemoglobin 12.4 g/dL",
                           "haemoglobin 7.6 g/dL"),
        AsTheTimelineReads(12, "lab_highlights", "Full Blood Count: within normal limits",
                           "Full Blood Count: Hemoglobin 7.6 g/dL"),
    ),
    "PT000178": (
        AsTheTimelineReads(23, "encounter_summary", "haemoglobin 13.1 g/dL",
                           "haemoglobin 9.0 g/dL"),
        AsTheTimelineReads(23, "lab_highlights", "Full Blood Count: within normal limits",
                           "Full Blood Count: Hemoglobin 9 g/dL"),
    ),
    "PT000533": (
        AsTheTimelineReads(1, "encounter_summary", "transfusion if Hb below 7 g/dL",
                           "transfusion of packed red cells for a haemoglobin of 5.7 g/dL"),
        AsTheTimelineReads(1, "lab_highlights", "Full Blood Count: within normal limits",
                           "Full Blood Count: Hemoglobin 5.7 g/dL"),
    ),
}


def the_note_corrected(visits: List[Dict[str, Any]], reading: AsTheNoteReads) -> int:
    """Correct one passage of one note.

    Args:
        visits: One patient's encounters, corrected in place.
        reading: The passage as it reads and as the count beside it says it should.

    Returns:
        `1` if the passage was corrected, `0` if it already reads that way.

    Raises:
        ValueError: If the note holds neither the passage nor its correction.
    """
    for visit in visits:
        if visit["metadata"]["event_index"] != reading.event_index:
            continue
        body = visit["note"]["note"]
        written = str(body.get(reading.field) or "")
        if reading.was in written:
            body[reading.field] = written.replace(reading.was, reading.instead)
            return 1
        if reading.instead in written:
            return 0
        msg = f"event {reading.event_index} {reading.field} does not read {reading.was!r}"
        raise ValueError(msg)
    msg = f"no event {reading.event_index} in the chart"
    raise ValueError(msg)


def the_transfusion_ordered(visits: List[Dict[str, Any]], event_index: int) -> int:
    """Put the transfusion the plan now gives into the visit's orders.

    Args:
        visits: One patient's encounters, corrected in place.
        event_index: The visit that transfused.

    Returns:
        `1` if the order was added, `0` if the visit already holds one.
    """
    for visit in visits:
        if visit["metadata"]["event_index"] != event_index:
            continue
        ordered = visit.setdefault("medications", [])
        if any(str(order.get("drug_name")) == AS_A_TRANSFUSION_IS_ORDERED["drug_name"]
               for order in ordered):
            return 0
        ordered.append(dict(AS_A_TRANSFUSION_IS_ORDERED))
        return 1
    msg = f"no event {event_index} in the chart"
    raise ValueError(msg)


def the_planned_visit_corrected(entry: Dict[str, Any], reading: AsTheTimelineReads) -> int:
    """Correct one planned summary or one of its highlights.

    Args:
        entry: One timeline entry, corrected in place.
        reading: The passage as it reads and as it should.

    Returns:
        How many passages were corrected.
    """
    if reading.field.endswith("_highlights"):
        stated = (entry.get("key_highlights") or {}).get(reading.field) or []
        corrected = 0
        for position, written in enumerate(stated):
            if written == reading.was:
                stated[position] = reading.instead
                corrected += 1
        return corrected
    written = str(entry.get(reading.field) or "")
    if reading.was not in written:
        return 0
    entry[reading.field] = written.replace(reading.was, reading.instead)
    return 1


def the_transfusion_highlighted(entry: Dict[str, Any]) -> int:
    """Name the transfusion among a planned visit's medication highlights.

    Args:
        entry: One timeline entry, corrected in place.

    Returns:
        `1` if the highlight was added, `0` if it is already there.
    """
    stated = (entry.setdefault("key_highlights", {})).setdefault("medication_highlights", [])
    if AS_A_TRANSFUSION_IS_HIGHLIGHTED in stated:
        return 0
    stated.append(AS_A_TRANSFUSION_IS_HIGHLIGHTED)
    return 1


def the_record_corrected(patient: Dict[str, Any], visits: List[Dict[str, Any]],
                         tally: Counter) -> int:
    """Correct one patient's notes, orders and planned visits.

    Args:
        patient: The biodata record, corrected in place.
        visits: Their encounters, corrected in place.
        tally: What was corrected, updated in place.

    Returns:
        How many passages, orders and planned visits were corrected.
    """
    mrn = patient["mrn_no"]
    corrected = 0
    for reading in AS_THE_NOTE_READS.get(mrn, ()):
        moved = the_note_corrected(visits, reading)
        if moved:
            tally["a note read from the count the bleed caused"] += moved
        corrected += moved
    for event_index in WHERE_THE_TRANSFUSION_WAS_GIVEN.get(mrn, ()):
        moved = the_transfusion_ordered(visits, event_index)
        if moved:
            tally["a transfusion the plan gives, now in the orders"] += moved
        corrected += moved
    for reading in AS_THE_TIMELINE_READS.get(mrn, ()):
        for entry in patient.get("expected_event_timeline") or []:
            if entry.get("event_index") != reading.event_index:
                continue
            moved = the_planned_visit_corrected(entry, reading)
            if moved:
                tally["a planned visit reading from the corrected note"] += moved
            corrected += moved
    for event_index in WHERE_THE_TRANSFUSION_WAS_GIVEN.get(mrn, ()):
        for entry in patient.get("expected_event_timeline") or []:
            if entry.get("event_index") != event_index:
                continue
            moved = the_transfusion_highlighted(entry)
            if moved:
                tally["a planned visit naming the transfusion"] += moved
            corrected += moved
    return corrected


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort's bleeding ulcers.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    chart_file, patient_file = COHORT_FILES[cohort]
    chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    roster = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    corrected = sum(the_record_corrected(patient, chart[patient["mrn_no"]], tally)
                    for patient in roster
                    if patient["mrn_no"] in AS_THE_NOTE_READS and patient["mrn_no"] in chart)
    if corrected and not dry_run:
        write(DATA_DIR / chart_file, chart)
        write(DATA_DIR / patient_file, roster)
    return tally


def main() -> None:
    """Let every bleed be read from the count it caused."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
