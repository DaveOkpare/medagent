"""
Brings sixteen notes' renal lines to the panel drawn at the same visit.

A note's renal line is one clause with four figures in it -- creatinine, urea, potassium, sodium --
and the corpus has a default for it: "creatinine 82 umol/L, urea 4.6 mmol/L, potassium 4.1 mmol/L,
sodium 138 mmol/L", called normal. Where the panel disagrees, the whole clause has to move, not the
one figure an audit happened to catch.

**Four creatinines a threshold guard had hidden.** An audit that looks for a comparator in the
sixty characters before a figure, to tell "creatinine 82 umol/L" from "a rise in creatinine
>0.3 mg/dL", reads the comparator of whatever analyte was printed first: "PSA total 2.9 ng/mL
(reference <4.0 ng/mL, normal); Creatinine 82 umol/L" suppresses the creatinine on the strength of
the PSA's own "<". Bounding the guard to the analyte's own clause -- and reading the characters
between the name and the figure, where "glucose <15 mmol/L" hides one -- turns four of these up:

    "Serum Creatinine 1.8 mg/dL (ref 0.6-1.2) - elevated; eGFR 38"    the panel: 7.6 and 7
    "serum creatinine 0.9 mg/dL and ... filtration rate 95"           the panel: 5.5 and 12
    "Renal function remains preserved (creatinine 0.9 mg/dL)"         the panel: 7.2
    "Creatinine 82 umol/L (53-106, normal); Urea 5.5 (normal)"        the panel: 658 and 23.9

Two of them sit in records whose other visits were corrected already: the third is the assessment of
a note whose own objective now reads "Serum Creatinine 7.2 mg/dL - markedly raised", one sentence
away.

**Eleven sodiums written normal against a panel that is not.** Ten notes read 136 to 138 mmol/L
where the panel holds 124 to 133, and one reads 138 where the panel holds 146; eight of them say so
in as many words -- "(135-145, normal)", "(all normal)", "all within reference ranges". The
creatinine and the urea beside the sodium are the same default in six of those, and move with it.

A twelfth sodium belongs to a clause `let_a_note_state_the_renal_figures_its_panel_holds` already
rewrote, so its row lives there rather than here: two passes editing one sentence leave whichever
runs second describing a sentence that no longer exists.

**What was measured and left.** A cholera assessment reading "electrolyte disturbances (Na
<130 mmol/L, K <3.0 mmol/L)" is not a misquotation: the panel holds 124 and 2.6, and both
characterisations are true. Nine more sodiums sit 4 mmol/L from a panel of 134, one short of its
lower bound, where the note's "normal" is near enough to true that moving it buys nothing.

Usage:
    python src/sampling/let_the_renal_line_read_the_panel_it_sits_under.py [--dry-run]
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
    """One passage of one note, as it reads and as the panel beneath it says it should."""

    event_index: int
    field: str
    was: str
    instead: str


AS_THE_NOTE_READS: Dict[str, Tuple[AsTheNoteReads, ...]] = {
    "PT000034": (AsTheNoteReads(18, "objective",
                                f"Serum Creatinine 1.8{F}mg/dL (ref 0.6‑1.2{F}mg/dL) – elevated; "
                                f"eGFR 38{F}mL/min/1.73{F}m² (ref >60) – reduced",
                                f"Serum Creatinine 7.6{F}mg/dL (ref 0.6‑1.2{F}mg/dL) – markedly "
                                f"elevated; eGFR 7{F}mL/min/1.73{F}m² (ref >60) – severely "
                                f"reduced"),),
    "PT000041": (AsTheNoteReads(17, "objective", "- Sodium 136 mmol/L (normal)",
                                "- Sodium 131 mmol/L (low)"),
                 AsTheNoteReads(19, "objective", f"- Sodium 136{F}mmol/L (norm)",
                                f"- Sodium 131{F}mmol/L (low)")),
    "PT000098": (AsTheNoteReads(19, "objective",
                                "creatinine 82 µmol/L (53‑106), urea 4.6 mmol/L (2.5‑7.8), "
                                "potassium 4.1 mmol/L (3.5‑5.1), sodium 138 mmol/L (135‑145).",
                                "creatinine 53 µmol/L (53‑106), urea 3.1 mmol/L (2.5‑7.8), "
                                "potassium 4.2 mmol/L (3.5‑5.1), sodium 133 mmol/L "
                                "(135‑145, low)."),),
    "PT000113": (AsTheNoteReads(1, "assessment",
                                "mild hyponatraemia (Na 134 mmol/L), hypokalaemia "
                                "(K 3.3 mmol/L)",
                                "mild hyponatraemia (Na 131 mmol/L), hypokalaemia "
                                "(K 3.1 mmol/L)"),),
    "PT000134": (AsTheNoteReads(12, "objective", "K+ 4.1 mmol/L, Na+ 138 mmol/L",
                                "K+ 3.8 mmol/L, Na+ 131 mmol/L"),),
    "PT000162": (AsTheNoteReads(20, "objective",
                                f"creatinine 82{F}µmol/L, urea 4.6{F}mmol/L, "
                                f"potassium 4.1{F}mmol/L, sodium 138{F}mmol/L (all normal)",
                                f"creatinine 53{F}µmol/L, urea 4.8{F}mmol/L and "
                                f"potassium 4.0{F}mmol/L (all normal), sodium 131{F}mmol/L "
                                f"(low)"),),
    "PT000169": (AsTheNoteReads(23, "objective",
                                "Creatinine 82 µmol/L (53‑106), Urea 4.6 mmol/L (2.5‑7.8), "
                                "K⁺ 4.1 mmol/L (3.5‑5.1), Na⁺ 138 mmol/L (135‑145)",
                                "Creatinine 53 µmol/L (53‑106), Urea 2.5 mmol/L (2.5‑7.8), "
                                "K⁺ 4.1 mmol/L (3.5‑5.1), Na⁺ 130 mmol/L (135‑145, low)"),),
    "PT000258": (AsTheNoteReads(10, "objective",
                                f"creatinine 82{F}µmol/L, urea 4.6{F}mmol/L, "
                                f"potassium 4.1{F}mmol/L, sodium 138{F}mmol/L",
                                f"creatinine 106{F}µmol/L, urea 2.5{F}mmol/L, "
                                f"potassium 4.2{F}mmol/L, sodium 133{F}mmol/L"),),
    "PT000265": (AsTheNoteReads(14, "objective",
                                f"serum creatinine 0.9{F}mg/dL and estimated glomerular "
                                f"filtration rate 95{F}mL/min/1.73{F}m²",
                                f"serum creatinine 5.5{F}mg/dL and estimated glomerular "
                                f"filtration rate 12{F}mL/min/1.73{F}m²"),),
    "PT000355": (AsTheNoteReads(18, "objective",
                                f"creatinine 82{F}µmol/L (53‑106, normal), urea 4.6{F}mmol/L "
                                f"(2.5‑7.8, normal), potassium 4.1{F}mmol/L (3.5‑5.1, normal), "
                                f"sodium 138{F}mmol/L (135‑145, normal)",
                                f"creatinine 53{F}µmol/L (53‑106, normal), urea 4.3{F}mmol/L "
                                f"(2.5‑7.8, normal), potassium 4.0{F}mmol/L (3.5‑5.1, normal), "
                                f"sodium 146{F}mmol/L (135‑145, high)"),),
    "PT001400": (AsTheNoteReads(1, "objective",
                                f"Creatinine 96{F}µmol/L, Urea 6.1{F}mmol/L, K⁺ 4.4{F}mmol/L, "
                                f"Na⁺ 136{F}mmol/L",
                                f"Creatinine 53{F}µmol/L, Urea 5.2{F}mmol/L, K⁺ 4.6{F}mmol/L, "
                                f"Na⁺ 128{F}mmol/L"),),
    "EV000009": (AsTheNoteReads(23, "objective",
                                f"Creatinine 90{F}µmol/L, Urea 6.6{F}mmol/L, "
                                f"Potassium 4.1{F}mmol/L, Sodium 138{F}mmol/L (all within "
                                f"reference ranges)",
                                f"Creatinine 90{F}µmol/L, Urea 6.6{F}mmol/L and "
                                f"Potassium 4.0{F}mmol/L (all within reference ranges), "
                                f"Sodium 146{F}mmol/L (high)"),),
    "EV000060": (AsTheNoteReads(6, "assessment",
                                f"No evidence of acute end‑organ damage; however, grade{F}I "
                                f"retinal arteriolar changes suggest early target‑organ impact. "
                                f"Renal function remains preserved (creatinine 0.9{F}mg/dL).",
                                f"Grade{F}I retinal arteriolar changes and a creatinine of "
                                f"7.2{F}mg/dL show established target‑organ damage; renal "
                                f"function is severely impaired."),),
    "EV000099": (AsTheNoteReads(25, "objective",
                                f"Creatinine 82{F}µmol/L (53‑106, normal); Urea 5.5{F}mmol/L "
                                f"(2.5‑7.8, normal); Potassium 4.1{F}mmol/L (3.5‑5.1, normal); "
                                f"Sodium 138{F}mmol/L (135‑145, normal)",
                                f"Creatinine 658{F}µmol/L (53‑106, high); Urea 23.9{F}mmol/L "
                                f"(2.5‑7.8, high); Potassium 4.0{F}mmol/L (3.5‑5.1, normal); "
                                f"Sodium 129{F}mmol/L (135‑145, low)"),),
}


def the_note_corrected(visits: List[Dict[str, Any]], reading: AsTheNoteReads) -> int:
    """Correct one passage of one note.

    Args:
        visits: One patient's encounters, corrected in place.
        reading: The passage as it reads and as the panel beneath it says it should.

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
    """Correct one cohort's renal lines.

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
                tally["a renal line reading the panel it sits under"] += moved
    if corrected and not dry_run:
        write(DATA_DIR / chart_file, chart)
    return tally


def main() -> None:
    """Let every renal line read the panel it sits under."""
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
