"""
Brings fifteen notes' haemoglobins, and the anaemia they argue from, to the count beside them.

Twenty-three notes still state a haemoglobin four grams a decilitre or more from the one the panel
drawn at the same visit holds, and in each of these fifteen the patient's own series settles it: the
panel figure is the one their other visits agree with, often word for word in a note of their own,
and the stray figure appears once.

The figure is not the whole fault. A note that misquotes its count usually argues from the
misquotation, so the words move with it:

    an anaemia nothing supports     "persistent anaemia (Hb 8.9 g/dL)" beside a count of 14.8
    an anaemia named and denied     "no evidence of anaemia" beside a sickle cell count of 6.0
    a normal count that is not      "full blood count is within normal limits" beside 8.0 g/dL
    an exam reading the figure      "febrile and mildly pale" at a haemoglobin of 13.0

Two of them are settled by the note's own arithmetic rather than by the series. A stump-infection
note reads "Hemoglobin 12.5 g/dL, hematocrit 37.5%, RBC 1.4 x10^12/L" -- and a red cell count of 1.4
with a cell volume of 83 fL is a haematocrit of 11.6, which is the panel's 11.8 and not the note's
37.5. An HIV admission reads "Hb 8.9 g/dL, Hct 28.5%" where its own red cell count and cell volume
give 40.1, the figure the panel holds; the microcytosis at a normal haemoglobin is thalassaemia
trait rather than the anaemia of chronic disease its assessment names.

Nothing here touches a panel: the counts are right. Eight visits remain, where the note is wrong in
the other direction -- a bleeding peptic ulcer reading 12.4 g/dL beside a count of 3.2 and a plan to
transfuse "if haemoglobin falls below 7" -- and correcting those means ordering the transfusion the
chart does not hold, which is a pass of its own.

Usage:
    python src/sampling/let_a_note_quote_the_blood_count_it_was_given.py [--dry-run]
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


class AsTheNoteReads(NamedTuple):
    """One passage of one note, as it reads and as the count beside it says it should."""

    event_index: int
    field: str
    was: str
    instead: str


AS_THE_NOTE_READS: Dict[str, Tuple[AsTheNoteReads, ...]] = {
    "PT000010": (
        AsTheNoteReads(2, "objective",
                       f"Full blood count is within normal limits (haemoglobin 16.2 g/dL, "
                       f"white cell count 7.7{F}×10^9/L, platelets 273{F}×10^9/L)",
                       f"Full blood count shows a haemoglobin of 11.4 g/dL, marginally below the "
                       f"reference range, with white cell count 7.7{F}×10^9/L and "
                       f"platelets 273{F}×10^9/L"),
        AsTheNoteReads(4, "objective", f"Haemoglobin 15.2{F}g/dL (11.5‑16.5)",
                       f"Haemoglobin 9.0{F}g/dL (11.5‑16.5)"),
        AsTheNoteReads(4, "assessment",
                       "tumour size stable, laboratory parameters normal, no systemic symptoms",
                       "tumour size stable, with a mild anaemia (haemoglobin 9.0 g/dL) and no "
                       "systemic symptoms"),
    ),
    "PT000061": (
        AsTheNoteReads(25, "assessment",
                       "6. Anaemia – mild (Hb 9.0 g/dL) likely multifactorial, "
                       "contributes to fatigue.",
                       "6. Fatigue – likely multifactorial; the haemoglobin of 14.0 g/dL "
                       "does not account for it."),
        AsTheNoteReads(25, "plan", "2. Anaemia:", "2. Haemoglobin surveillance:"),
    ),
    "PT000066": (
        AsTheNoteReads(9, "assessment",
                       "clinically improving but with persistent anaemia (Hb 8.9 g/dL)",
                       "clinically improving, with a haemoglobin of 14.8 g/dL"),
    ),
    "PT000112": (
        AsTheNoteReads(11, "assessment",
                       f"Anaemia (Hb 4.4{F}g/dL) and proteinuria (ACR 46{F}mg/mmol) reflect "
                       f"advanced renal damage",
                       f"Proteinuria (ACR 46{F}mg/mmol) reflects advanced renal damage, with a "
                       f"haemoglobin of 14.9{F}g/dL"),
    ),
    "PT000167": (
        AsTheNoteReads(30, "objective", "Hb 8.9 g/dL, Hct 28.5%", "Hb 13.3 g/dL, Hct 40.1%"),
        AsTheNoteReads(30, "assessment",
                       "Anemia of chronic disease/iron‑deficiency likely contributing to "
                       "fatigue.",
                       "Microcytosis without anemia (MCV 57 fL at a haemoglobin of 13.3 g/dL), "
                       "in keeping with thalassaemia trait."),
    ),
    "PT000249": (
        AsTheNoteReads(6, "objective", f"haemoglobin 8.3{F}g/dL (low)",
                       f"haemoglobin 13.0{F}g/dL (within normal limits)"),
        AsTheNoteReads(6, "objective", "He appears febrile and mildly pale but is fully alert",
                       "He appears febrile but is fully alert"),
        AsTheNoteReads(6, "assessment", "confirmed by rapid test, associated with mild anaemia.",
                       "confirmed by rapid test, with a normal blood count."),
        AsTheNoteReads(10, "objective", f"haemoglobin 8.9{F}g/dL (low)",
                       f"haemoglobin 15.6{F}g/dL (within normal limits)"),
        AsTheNoteReads(10, "objective", "General appearance: febrile, mildly pale, fully alert",
                       "General appearance: febrile, fully alert"),
        AsTheNoteReads(10, "assessment",
                       "with mild anaemia but no additional danger signs.",
                       "with no anaemia and no additional danger signs."),
    ),
    "PT000268": (
        AsTheNoteReads(7, "objective", "No peripheral oedema, no pallor",
                       "No peripheral oedema; conjunctival pallor at her sickle cell baseline"),
        AsTheNoteReads(7, "objective",
                       "show haemoglobin 12.6 g/dL, WCC 6.4 x10^9/L, platelets 199 x10^9/L, "
                       "random glucose 5.4 mmol/L, sodium 139 mmol/L, potassium 4.0 mmol/L – "
                       "all within reference ranges",
                       "show haemoglobin 6.0 g/dL, at her sickle cell baseline, with "
                       "WCC 6.4 x10^9/L, platelets 199 x10^9/L, random glucose 5.4 mmol/L, "
                       "sodium 139 mmol/L and potassium 4.0 mmol/L within reference ranges"),
        AsTheNoteReads(7, "assessment",
                       "Stable haematological and biochemical profile; no evidence of anaemia, "
                       "infection or electrolyte disturbance contributing to symptoms",
                       "Haemoglobin at her sickle cell baseline and a stable biochemical profile; "
                       "no evidence of infection or electrolyte disturbance contributing to "
                       "symptoms"),
    ),
    "PT000328": (
        AsTheNoteReads(3, "assessment", "Baseline anaemia (Hb 9.9 g/dL) and normal liver function.",
                       "Baseline haemoglobin 15.0 g/dL and normal liver function."),
    ),
    "PT000418": (
        AsTheNoteReads(5, "objective", "Hemoglobin 12.5 g/dL, hematocrit 37.5%",
                       "Hemoglobin 4.0 g/dL, hematocrit 11.8%"),
        AsTheNoteReads(8, "objective", "haemoglobin 11.2 g/dL (low)",
                       "haemoglobin 6.9 g/dL (low)"),
        AsTheNoteReads(8, "assessment",
                       "with fever, no danger signs and mild anaemia fulfills criteria",
                       "with fever, no danger signs and a haemoglobin at his sickle cell baseline "
                       "fulfills criteria"),
    ),
    "PT000420": (
        AsTheNoteReads(5, "assessment", f"Anaemia (Hb 14.5{F}g/dL)", f"Anaemia (Hb 9.5{F}g/dL)"),
    ),
    "PT000463": (
        AsTheNoteReads(18, "objective", f"Haemoglobin 16.2{F}g/dL (ref{F}11.5‑16.5)",
                       f"Haemoglobin 9.0{F}g/dL (ref{F}11.5‑16.5)"),
        AsTheNoteReads(18, "assessment",
                       "No evidence of thyroid dysfunction, renal impairment or haematological "
                       "abnormality contributing to mood state.",
                       "No evidence of thyroid dysfunction or renal impairment contributing to "
                       "mood state; the anaemia (haemoglobin 9.0 g/dL) is to be investigated in "
                       "its own right."),
    ),
    "PT000487": (
        AsTheNoteReads(12, "objective",
                       f"Full blood count is within normal limits (Hb 14.3{F}g/dL, "
                       f"WCC 6.9{F}×10⁹/L, platelets 390{F}×10⁹/L).",
                       f"Full blood count shows a haemoglobin of 8.0{F}g/dL, unchanged from the "
                       f"episode treated a month ago, with WCC 6.9{F}×10⁹/L and "
                       f"platelets 390{F}×10⁹/L."),
    ),
}


class AsTheTimelineReads(NamedTuple):
    """One planned summary or highlight, as it reads and as the corrected note says it should."""

    event_index: int
    field: str
    was: str
    instead: str


AS_THE_TIMELINE_READS: Dict[str, Tuple[AsTheTimelineReads, ...]] = {
    "PT000249": (AsTheTimelineReads(6, "encounter_summary", "Febrile and mildly pale, fully alert",
                                    "Febrile, fully alert"),
                 AsTheTimelineReads(6, "note_highlights",
                                    "Febrile and mildly pale, fully alert, no jaundice, "
                                    "no neck stiffness, spleen tip palpable",
                                    "Febrile, fully alert, no jaundice, no neck stiffness, "
                                    "spleen tip palpable"),
                 AsTheTimelineReads(10, "encounter_summary", "Febrile and mildly pale, fully alert",
                                    "Febrile, fully alert"),
                 AsTheTimelineReads(10, "note_highlights",
                                    "Febrile and mildly pale, fully alert, no jaundice, "
                                    "no neck stiffness, spleen tip palpable",
                                    "Febrile, fully alert, no jaundice, no neck stiffness, "
                                    "spleen tip palpable")),
    "PT000268": (AsTheTimelineReads(7, "encounter_summary",
                                    "neurological examination normal, not pale",
                                    "neurological examination normal, pallor at her sickle cell "
                                    "baseline"),
                 AsTheTimelineReads(7, "note_highlights",
                                    "Symptomatic postural drop in blood pressure on standing, "
                                    "heart sounds normal, neurological examination normal, "
                                    "not pale",
                                    "Symptomatic postural drop in blood pressure on standing, "
                                    "heart sounds normal, neurological examination normal, "
                                    "pallor at her sickle cell baseline"),
                 AsTheTimelineReads(7, "lab_highlights",
                                    "Full Blood Count: within normal limits",
                                    "Full Blood Count: Hemoglobin 6 g/dL")),
}


def the_summary_corrected(entry: Dict[str, Any], reading: AsTheTimelineReads) -> int:
    """Correct one planned summary that reads from the figure its note has lost.

    Args:
        entry: One timeline entry, corrected in place.
        reading: The passage as it reads and as it should.

    Returns:
        `1` if the summary was corrected, `0` if it already reads that way.
    """
    written = str(entry.get(reading.field) or "")
    if reading.was not in written:
        return 0
    entry[reading.field] = written.replace(reading.was, reading.instead)
    return 1


def the_highlight_corrected(entry: Dict[str, Any], reading: AsTheTimelineReads) -> int:
    """Correct one highlight of a planned visit.

    Args:
        entry: One timeline entry, corrected in place.
        reading: The highlight as it reads and as it should.

    Returns:
        How many highlights were corrected.
    """
    stated = (entry.get("key_highlights") or {}).get(reading.field) or []
    corrected = 0
    for position, written in enumerate(stated):
        if written == reading.was:
            stated[position] = reading.instead
            corrected += 1
    return corrected


def the_timeline_corrected(patient: Dict[str, Any], tally: Counter) -> int:
    """Correct one patient's planned timeline where it reads from a corrected note.

    Args:
        patient: One biodata record, corrected in place.
        tally: What was corrected, updated in place.

    Returns:
        How many passages were corrected.
    """
    corrected = 0
    for reading in AS_THE_TIMELINE_READS.get(patient["mrn_no"], ()):
        for entry in patient.get("expected_event_timeline") or []:
            if entry.get("event_index") != reading.event_index:
                continue
            moved = (the_highlight_corrected(entry, reading)
                     if reading.field.endswith("_highlights")
                     else the_summary_corrected(entry, reading))
            if moved:
                tally["a planned visit reading from the corrected note"] += moved
            corrected += moved
    return corrected


def the_note_corrected(visits: List[Dict[str, Any]], reading: AsTheNoteReads) -> int:
    """Correct one passage of one note.

    Args:
        visits: One patient's encounters, corrected in place.
        reading: The passage as it reads and as the count beside it says it should.

    Returns:
        `1` if the passage was corrected, `0` if it already reads that way.

    Raises:
        ValueError: If the note holds neither the passage nor its correction, so the note in front
            of the pass is not the one this row describes.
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


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort's notes.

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
    charted = 0
    for mrn, readings in AS_THE_NOTE_READS.items():
        if mrn not in chart:
            continue
        for reading in readings:
            moved = the_note_corrected(chart[mrn], reading)
            charted += moved
            if moved:
                tally["a note passage quoting the blood count it was given"] += 1
    planned = sum(the_timeline_corrected(patient, tally) for patient in roster)
    if not dry_run:
        if charted:
            write(DATA_DIR / chart_file, chart)
        if planned:
            write(DATA_DIR / patient_file, roster)
    return tally


def main() -> None:
    """Let every note quote the blood count it was given."""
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
