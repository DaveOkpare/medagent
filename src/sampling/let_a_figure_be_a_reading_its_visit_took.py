"""
Closes the prose-against-panel audit on a relative test rather than an absolute one.

The earlier passes over this corpus asked an absolute question -- is the note under 2.0 mg/dL where
the panel is over 3.0? -- and that bound let three creatinines through at exactly 2.0 and 2.1,
against panels of 4.0, 6.8 and 7.6. Asking instead whether a stated figure is within forty per cent
of any reading its own visit took leaves eleven creatinines, one haemoglobin and one haematocrit:

    "creatinine 2.1 mg/dL (reduced eGFR 30)", twice in one note     the panel: 7.6, eGFR 7
    "current creatinine 180 umol/L"                                 the panel: 604
    "creatinine 96 umol/L ... (all within limits)"                  the panel: 212
    "Serum creatinine 5.3 mg/dL (within reference range)"           the panel: 2.0
    "Creatinine 5.3 mg/dL, eGFR 10 (both normal)"                   the panel: 2.1, eGFR 31
    "creatinine 82 umol/L (normal) ... sodium 138 (normal)"         the panel: 174
    "Creatinine 82 umol/L (53-106)"                                 the panel: 194
    "Creatinine 96 umol/L (53-106) - within normal limits"          the panel: 53
    "creatinine 82 umol/L (53-106) ... sodium 138 (135-145)"         the panel: 210
    "Serum Creatinine 2.8 mg/dL and eGFR 95 (within reference)"     the panel: 5.5, eGFR 11
    "Severe anaemia (Hb 5.6 g/dL)"                                  the panel: 9.4
    "Hb 3.5 g/dL (anaemia), Hct 22 %"                               the panel: a haematocrit 10.7

Four of the eleven say the quiet part out loud: a creatinine of 5.3 mg/dL "within reference range",
an eGFR of 10 "normal", an eGFR of 95 "within reference" beside a creatinine the same sentence
calls raised. Those verdicts move with their figures, and so does the severity word on an anaemia
that is moderate rather than severe at 9.4 g/dL.

The haematocrit is settled by arithmetic rather than by the panel: a haemoglobin of 3.5 g/dL is a
haematocrit of about 10.5, which is what the panel holds, and not the 22 the note prints beside it.

**What the relative test also finds, and what it is right to leave.** A subjective reading "chronic
kidney disease (baseline creatinine about 2.0 mg/dL)" is history, not today's 4.0, and the guard
excludes it on the "baseline" rather than on the figure. A plan reading "Day 0, 12:00 - Review
haemoglobin: 6.8 g/dL - repeat transfusion if falling" is a later measurement the arrival panel was
never going to hold. Fifteen creatinines and seventy-two haemoglobins sit between eleven and forty
per cent of a draw, which is where prose rounding and a second draw across one admission live.

Usage:
    python src/sampling/let_a_figure_be_a_reading_its_visit_took.py [--dry-run]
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
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

# The narrow space this corpus puts between a figure and its unit, which most anchors carry.
F = chr(0x202F)


class AsTheNoteReads(NamedTuple):
    """One passage of one note, as it reads and as the readings of its visit say it should."""

    event_index: int
    field: str
    was: str
    instead: str


AS_THE_NOTE_READS: Dict[str, Tuple[AsTheNoteReads, ...]] = {
    "PT000034": (AsTheNoteReads(16, "objective",
                                f"creatinine 2.1{F}mg/dL (↓eGFR 30{F}mL/min/1.73{F}m²)",
                                f"creatinine 7.6{F}mg/dL (↓eGFR 7{F}mL/min/1.73{F}m²)"),
                 AsTheNoteReads(16, "assessment",
                                f"worsening renal function (creatinine 2.1{F}mg/dL, eGFR 30)",
                                f"worsening renal function (creatinine 7.6{F}mg/dL, eGFR 7)")),
    "PT000149": (AsTheNoteReads(10, "assessment", f"Severe anaemia (Hb 5.6{F}g/dL)",
                                f"Moderate anaemia (Hb 9.4{F}g/dL)"),),
    "PT000194": (AsTheNoteReads(14, "objective", f"Hct 22{F}% (low)", f"Hct 10.7{F}% (low)"),),
    "PT000209": (AsTheNoteReads(25, "assessment", f"current creatinine 180{F}µmol/L",
                                f"current creatinine 604{F}µmol/L"),),
    "PT000255": (AsTheNoteReads(22, "objective",
                                f"creatinine 96{F}µmol/L, urea 3.1{F}mmol/L, sodium 136{F}mmol/L, "
                                f"potassium 4.4{F}mmol/L (all within limits)",
                                f"creatinine 212{F}µmol/L (raised), with urea 3.1{F}mmol/L, "
                                f"sodium 139{F}mmol/L and potassium 4.3{F}mmol/L within limits"),),
    "PT000376": (AsTheNoteReads(19, "objective",
                                "Serum creatinine 5.3 mg/dL (within reference range).",
                                "Serum creatinine 2.0 mg/dL (raised)."),
                 AsTheNoteReads(25, "objective",
                                f"Creatinine 5.3{F}mg/dL, eGFR 10{F}mL/min/1.73{F}m² "
                                f"(both normal).",
                                f"Creatinine 2.1{F}mg/dL, eGFR 31{F}mL/min/1.73{F}m² "
                                f"(both abnormal).")),
    "PT000417": (AsTheNoteReads(11, "objective",
                                f"creatinine 82{F}µmol/L (normal), urea 4.6{F}mmol/L (normal), "
                                f"potassium 4.1{F}mmol/L (normal), sodium 138{F}mmol/L (normal)",
                                f"creatinine 174{F}µmol/L (raised), urea 2.5{F}mmol/L (normal), "
                                f"potassium 4.1{F}mmol/L (normal), sodium 141{F}mmol/L "
                                f"(normal)"),),
    "PT000494": (AsTheNoteReads(23, "objective", f"Creatinine 82{F}µmol/L (53‑106)",
                                f"Creatinine 194{F}µmol/L (53‑106)"),),
    "PT000545": (
        AsTheNoteReads(1, "objective",
                       f"- Creatinine 96{F}µmol/L (53‑106) – within normal limits.",
                       f"- Creatinine 53{F}µmol/L (53‑106) – within normal limits."),),
    "EV000130": (
        AsTheNoteReads(14, "objective",
                       f"creatinine 82{F}µmol/L (53‑106), urea 4.6{F}mmol/L (2.5‑7.8), "
                       f"potassium 4.1{F}mmol/L (3.5‑5.1) and sodium 138{F}mmol/L (135‑145)",
                       f"creatinine 210{F}µmol/L (53‑106), urea 6.9{F}mmol/L (2.5‑7.8), "
                       f"potassium 4.1{F}mmol/L (3.5‑5.1) and sodium 141{F}mmol/L (135‑145)"),
        AsTheNoteReads(17, "objective",
                       f"Serum Creatinine 2.8{F}mg/dL (↑) and eGFR 95{F}mL/min/1.73{F}m² "
                       f"(within reference)",
                       f"Serum Creatinine 5.5{F}mg/dL (↑) and eGFR 11{F}mL/min/1.73{F}m² "
                       f"(reduced)")),
}


def the_note_corrected(visits: List[Dict[str, Any]], reading: AsTheNoteReads) -> int:
    """Correct one passage of one note.

    Args:
        visits: One patient's encounters, corrected in place.
        reading: The passage as it reads and as the readings of its visit say it should.

    Returns:
        How many times the passage was corrected, or `0` if it already reads that way.

    Raises:
        ValueError: If the note holds neither the passage nor its correction, so the note in front
            of the pass is not the one this row describes.
    """
    for visit in visits:
        if visit["metadata"]["event_index"] != reading.event_index:
            continue
        body = visit["note"]["note"]
        written = str(body.get(reading.field) or "")
        found = written.count(reading.was)
        if found:
            body[reading.field] = written.replace(reading.was, reading.instead)
            return found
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
    chart_file = COHORT_FILES[cohort]
    chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    corrected = 0
    for mrn, readings in AS_THE_NOTE_READS.items():
        if mrn not in chart:
            continue
        for reading in readings:
            moved = the_note_corrected(chart[mrn], reading)
            corrected += moved
            if moved:
                tally["a figure brought to a reading its visit took"] += moved
    if corrected and not dry_run:
        write(DATA_DIR / chart_file, chart)
    return tally


def main() -> None:
    """Let every figure be a reading its visit took."""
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
