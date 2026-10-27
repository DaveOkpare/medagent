"""
Brings thirty-three notes' renal figures to the panel drawn at the same visit.

Seven hundred notes quote a creatinine, and seven hundred of them agree with the panel their own
visit holds. Thirty-three do not, and they fail in one direction: the note states a normal renal
panel for a patient in kidney failure. "Renal panel is within normal limits: creatinine
96 umol/L" sits beside a panel of 572. "Chronic kidney disease - stable renal function (creatinine
84 umol/L)" sits beside 663. A dialysis patient's diabetic ketoacidosis note reads 96 umol/L
against the 1277 the laboratory sent back.

Every one of the thirty-three belongs to a patient with chronic kidney disease registered -- two of
them on dialysis, two staged 5 -- whose panels run between 442 and 1305 umol/L across every visit
they have. The panel side carries the patient's registered illness, the panel series around it, the
timeline's own quotation of it where there is one, and, in eleven of the notes, an eGFR of 3 to 8
printed in the same sentence as the normal creatinine it cannot come from. The note's figure is the
one that moves.

The sodium and the potassium beside it are already the panel's in most of these notes, which is
what makes the fault legible: two renal markers were written from a normal template while the
electrolytes were copied from the laboratory. So the creatinine moves, the urea or BUN with it
where it disagrees too, the eGFR where the note states one the panel contradicts, and the words
that called the panel normal -- "(normal)", "within normal limits", "all within reference",
"within baseline range" -- follow the figures rather than outliving them. One timeline sentence
quotes a corrected figure and is corrected with it.

What is left alone: seventy-eight mentions of a creatinine threshold rather than a value ("a rise in
serum creatinine >0.3 mg/dL would prompt..."), which are not claims about the visit at all, and
thirty-one disagreements where both figures are inside the reference range, which contradict each
other without contradicting the patient.

Usage:
    python src/sampling/let_a_note_state_the_renal_figures_its_panel_holds.py [--dry-run]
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
COHORT_FILES = {"main": ("emr.json", "patients.json"),
                "eval": ("emr_eval.json", "patient_eval.json")}

# The narrow space this corpus puts between a figure and its unit, which most anchors carry.
BESIDE = chr(0x202F)
F = BESIDE


class AsTheNoteReads(NamedTuple):
    """One passage of one note, as it reads and as the panel beside it says it should."""

    event_index: int
    field: str
    was: str
    instead: str


class AsTheTimelineReads(NamedTuple):
    """One planned summary, as it reads and as the corrected note says it should."""

    event_index: int
    was: str
    instead: str


AS_THE_NOTE_READS: Dict[str, Tuple[AsTheNoteReads, ...]] = {
    "PT000012": (
        AsTheNoteReads(17, "objective",
                       f"creatinine 96{F}µmol/L, urea 6.1{F}mmol/L, potassium 4.4{F}mmol/L and "
                       f"sodium 136{F}mmol/L are within normal limits",
                       f"creatinine 572{F}µmol/L and urea 14.3{F}mmol/L are both high, while "
                       f"potassium 4.4{F}mmol/L and sodium 136{F}mmol/L are within normal limits"),
        AsTheNoteReads(19, "objective",
                       "Renal panel is within normal limits: creatinine 96 µmol/L, "
                       "urea 6.1 mmol/L, potassium 4.4 mmol/L, sodium 136 mmol/L",
                       "Renal panel shows advanced impairment: creatinine 572 µmol/L, "
                       "urea 14.3 mmol/L, with potassium 4.4 mmol/L within normal limits and "
                       "sodium 131 mmol/L low"),
    ),
    "PT000034": (
        AsTheNoteReads(21, "objective", f"serum creatinine 1.5{F}mg/dL",
                       f"serum creatinine 7.6{F}mg/dL"),
        AsTheNoteReads(27, "objective", f"Serum Creatinine 1.7{F}mg/dL",
                       f"Serum Creatinine 15.5{F}mg/dL"),
        AsTheNoteReads(31, "objective",
                       "Creatinine 173 umol/L (high), Urea 9.4 mmol/L (high), "
                       "Potassium 5.3 mmol/L (high), eGFR 37 mL/min/1.73m2 (low)",
                       "Creatinine 1305 umol/L (high), Urea 40.0 mmol/L (high), "
                       "Potassium 5.3 mmol/L (high), eGFR 3 mL/min/1.73m2 (low)"),
    ),
    "PT000051": (
        AsTheNoteReads(20, "objective",
                       f"serum creatinine 1.9{F}mg/dL and eGFR 30{F}mL/min/1.73{F}m²",
                       f"serum creatinine 6.3{F}mg/dL and eGFR 7{F}mL/min/1.73{F}m²"),
        AsTheNoteReads(26, "objective",
                       f"serum creatinine 1.8{F}mg/dL, eGFR 38{F}mL/min/1.73{F}m²",
                       f"serum creatinine 6.3{F}mg/dL, eGFR 7{F}mL/min/1.73{F}m²"),
        AsTheNoteReads(27, "assessment",
                       f"Renal function remains stable (creatinine 85{F}µmol/L)",
                       f"Renal function remains stable at its impaired baseline "
                       f"(creatinine 560{F}µmol/L)"),
    ),
    "PT000061": (
        AsTheNoteReads(24, "objective",
                       f"creatinine 91{F}µmol/L, urea 5.1{F}mmol/L, potassium 4.4{F}mmol/L and "
                       f"sodium 137{F}mmol/L, all within normal limits",
                       f"creatinine 681{F}µmol/L and urea 23.7{F}mmol/L, both high, with "
                       f"potassium 4.4{F}mmol/L and sodium 137{F}mmol/L within normal limits"),
    ),
    "PT000116": (
        AsTheNoteReads(11, "assessment",
                       f"stable baseline renal function (creatinine 82{F}µmol/L, "
                       f"urea 2.9{F}mmol/L)",
                       f"stable at its impaired baseline (creatinine 442{F}µmol/L, "
                       f"urea 11.7{F}mmol/L)"),
    ),
    "PT000134": (
        AsTheNoteReads(12, "objective", "Creatinine 82 µmol/L, Urea 4.6 mmol/L",
                       "Creatinine 700 µmol/L, Urea 26.5 mmol/L"),
    ),
    "PT000174": (
        AsTheNoteReads(8, "objective", f"Creatinine 96{F}µmol/L, Urea 4.7{F}mmol/L",
                       f"Creatinine 621{F}µmol/L, Urea 20.7{F}mmol/L"),
    ),
    "PT000182": (
        AsTheNoteReads(12, "objective", f"BUN 32{F}mg/dL, creatinine 1.8{F}mg/dL",
                       f"BUN 74{F}mg/dL, creatinine 6.6{F}mg/dL"),
        AsTheNoteReads(13, "assessment", f"creatinine 1.8{F}mg/dL, BUN 30{F}mg/dL",
                       f"creatinine 6.6{F}mg/dL, BUN 30{F}mg/dL"),
        AsTheNoteReads(17, "assessment", f"baseline creatinine 96{F}µmol/L",
                       f"baseline creatinine 583{F}µmol/L"),
        AsTheNoteReads(29, "assessment", f"stable (creatinine 0.8{F}mg/dL)",
                       f"stable (creatinine 6.6{F}mg/dL)"),
    ),
    "PT000209": (
        AsTheNoteReads(22, "objective", "serum creatinine 82 µmol/L, urea 2.5 mmol/L",
                       "serum creatinine 604 µmol/L, urea 15.1 mmol/L"),
        AsTheNoteReads(23, "objective", f"Creatinine 1.8{F}mg/dL (ref 0.6‑1.2{F}mg/dL)",
                       f"Creatinine 6.8{F}mg/dL (ref 0.6‑1.2{F}mg/dL)"),
        AsTheNoteReads(23, "objective", f"BUN 24{F}mg/dL (ref 7‑20) – within normal limits",
                       f"BUN 24{F}mg/dL (ref 7‑20) – abnormal"),
        AsTheNoteReads(26, "objective", "serum creatinine 1.4 mg/dL",
                       "serum creatinine 6.8 mg/dL"),
        AsTheNoteReads(27, "objective", f"stable renal function (creatinine 1.8{F}mg/dL",
                       f"stable renal function (creatinine 6.8{F}mg/dL"),
    ),
    "PT000265": (
        AsTheNoteReads(10, "objective",
                       f"creatinine 82{F}µmol/L (normal), urea 2.5{F}mmol/L (normal)",
                       f"creatinine 483{F}µmol/L (high), urea 12.1{F}mmol/L (high)"),
        AsTheNoteReads(16, "objective",
                       f"Renal function was stable with creatinine 96{F}µmol/L and "
                       f"urea 2.5{F}mmol/L",
                       f"Renal function was stable at its impaired baseline, with "
                       f"creatinine 483{F}µmol/L and urea 12.1{F}mmol/L"),
    ),
    "PT000272": (
        AsTheNoteReads(6, "assessment", "current creatinine 77 µmol/L within baseline range",
                       "current creatinine 630 µmol/L within baseline range"),
        AsTheNoteReads(7, "objective",
                       "Renal function (creatinine 77 µmol/L, urea 6.8 mmol/L) and electrolytes "
                       "are normal",
                       "Renal function is impaired at its known baseline (creatinine 630 µmol/L, "
                       "urea 26.0 mmol/L) and electrolytes are normal"),
    ),
    "PT000276": (
        AsTheNoteReads(10, "objective", f"creatinine 84{F}µmol/L, urea 4.2{F}mmol/L",
                       f"creatinine 663{F}µmol/L, urea 20.8{F}mmol/L"),
        AsTheNoteReads(10, "assessment", f"stable renal function (creatinine 84{F}µmol/L)",
                       f"stable at its impaired baseline (creatinine 663{F}µmol/L)"),
        AsTheNoteReads(19, "objective",
                       f"creatinine 78{F}µmol/L (normal), urea 4.6{F}mmol/L (normal)",
                       f"creatinine 663{F}µmol/L (high), urea 21.8{F}mmol/L (high)"),
    ),
    "PT000420": (
        AsTheNoteReads(10, "objective", "Creatinine 96 µmol/L, Urea 4.0 mmol/L",
                       "Creatinine 1277 µmol/L, Urea 34.2 mmol/L"),
    ),
    "PT000461": (
        AsTheNoteReads(17, "assessment", "creatinine 1.8 mg/dL, BUN 30 mg/dL",
                       "creatinine 6.9 mg/dL, BUN 77 mg/dL"),
    ),
    "PT000808": (
        AsTheNoteReads(1, "objective",
                       f"Creatinine 97{F}µmol/L, Urea 4.4{F}mmol/L, Na⁺ 143{F}mmol/L, "
                       f"K⁺ 4.4{F}mmol/L (all within reference)",
                       f"Creatinine 549{F}µmol/L, Urea 22.9{F}mmol/L (both high), "
                       f"Na⁺ 143{F}mmol/L, K⁺ 4.4{F}mmol/L (within reference)"),
    ),
    "EV000060": (
        AsTheNoteReads(6, "objective",
                       f"Serum Creatinine 0.9{F}mg/dL (reference 0.6‑1.2{F}mg/dL) – within "
                       f"normal limits",
                       f"Serum Creatinine 7.2{F}mg/dL (reference 0.6‑1.2{F}mg/dL) – markedly "
                       f"raised"),
    ),
    "EV000130": (
        AsTheNoteReads(18, "objective",
                       "Creatinine 82 µmol/L (normal), Urea 4.6 mmol/L (normal)",
                       "Creatinine 496 µmol/L (high), Urea 20.4 mmol/L (high)"),
        AsTheNoteReads(19, "objective",
                       f"Creatinine 78{F}µmol/L (normal), Urea 6.8{F}mmol/L (normal)",
                       f"Creatinine 510{F}µmol/L (high), Urea 21.0{F}mmol/L (high)"),
    ),
}

AS_THE_TIMELINE_READS: Dict[str, Tuple[AsTheTimelineReads, ...]] = {
    "EV000130": (AsTheTimelineReads(19, "creatinine 78 µmol/L", "creatinine 510 µmol/L"),),
}


def the_note_corrected(visits: Any, reading: AsTheNoteReads) -> int:
    """Correct one passage of one note.

    Args:
        visits: One patient's encounters, corrected in place.
        reading: The passage as it reads and as it should.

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
        if reading.was not in written:
            if reading.instead in written:
                return 0
            msg = f"event {reading.event_index} {reading.field} does not read {reading.was!r}"
            raise ValueError(msg)
        body[reading.field] = written.replace(reading.was, reading.instead)
        return 1
    msg = f"no event {reading.event_index} in the chart"
    raise ValueError(msg)


def the_timeline_corrected(patient: Dict[str, Any], reading: AsTheTimelineReads) -> int:
    """Correct one planned summary that quotes a corrected figure.

    Args:
        patient: One biodata record, corrected in place.
        reading: The quotation as it reads and as it should.

    Returns:
        `1` if the summary was corrected, `0` if it already reads that way.
    """
    corrected = 0
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") != reading.event_index:
            continue
        written = str(entry.get("encounter_summary") or "")
        if reading.was in written:
            entry["encounter_summary"] = written.replace(reading.was, reading.instead)
            corrected += 1
    return corrected


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort's renal figures.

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
                tally["a note passage stating the renal figures its panel holds"] += 1
    planned = 0
    for patient in roster:
        for reading in AS_THE_TIMELINE_READS.get(patient["mrn_no"], ()):
            moved = the_timeline_corrected(patient, reading)
            planned += moved
            if moved:
                tally["a planned summary quoting the corrected figure"] += moved
    if not dry_run:
        if charted:
            write(DATA_DIR / chart_file, chart)
        if planned:
            write(DATA_DIR / patient_file, roster)
    return tally


def main() -> None:
    """Let every note state the renal figures its own panel holds."""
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
