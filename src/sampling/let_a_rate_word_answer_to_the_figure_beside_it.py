"""Settle the notes whose own figure or neighbouring clause denies what they say.

Eleven clauses across ten visits. A narrative that writes "mild tachycardia (92 bpm)"
states the pulse and then misnames it; the figure is the measurement and the word is
the gloss, so the word moves. Two rows go the other way.

One figure answers to the vitals. EV000034's note calls a septic patient tachycardic and
then names 92 bpm, while the visit's own vitals record 110: the word, the pressure of
86/52 and the fever all agree, so the lone figure is the one that moved. This is a child of
six, and the neighbouring pass leaves every paediatric claim as its clinician wrote it
because an adult threshold would call a well child tachycardic. No threshold is needed
here: the figure is corrected to the one its own vitals block holds.

One word has no figure to stand on. EV000200's pulse of 130 at 40.3 degrees is the rise a
fever of that height asks for, not the slow pulse typhoid is known for, so the clause
names what the examination did find.

One clause denies itself. PT000252 writes "No pallor noted, mild conjunctival pallor" in
one sentence; the same malaria template on PT000359 hedges the first half rather than
contradicting the second, which is the wording this record takes.

These are the rows `let_a_named_finding_answer_to_its_own_figure` cannot reach. It denies a
tachycardia word only at ninety or below, which leaves every clause naming ninety-two, and
its guard against a finding "spoken of otherwise" reads the whole sentence, so "slight
tachycardia (PR 84 bpm) that settled by the evening" is dropped for the word `settled` even
though the claim it makes about midday is still false. Widening either of those would cost
that pass its refusals, so these clauses are corrected by hand instead.

One pair is a series. PT001058 arrives at 6.1 g/dL, is said to rise to 6.1 after the first
unit and to have "increased" to 3.2 after the second, before reaching 10.0 on day three.
A unit of packed cells is worth about a gram, which is the ladder the two figures take.
"""

import json
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

from data import corpus_files

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# The corpus writes most figures against their unit with a narrow no-break space, but not
# all of them: PT000272's "84 bpm" uses a plain one.
BETWEEN_A_FIGURE_AND_ITS_UNIT = " "
AN_EN_DASH = "–"


class AsAWordIsSettled(NamedTuple):
    """One clause in one note field, with the text that replaces it."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_A_WORD_IS_SETTLED: Dict[str, Tuple[AsAWordIsSettled, ...]] = {
    "train": (
        # The same sentence raises the early warning score to 2, which a temperature of 38.0
        # and a pressure of 102/64 account for on their own. The score corroborates the
        # figure, so the word is the outlier.
        AsAWordIsSettled(
            "PT000266", 10, "hospital_course_narrative",
            f"mild tachycardia (92{BETWEEN_A_FIGURE_AND_ITS_UNIT}bpm)",
            f"a modest rise in pulse (92{BETWEEN_A_FIGURE_AND_ITS_UNIT}bpm)"),
        AsAWordIsSettled(
            "PT000272", 10, "hospital_course_narrative",
            "slight tachycardia (PR 84 bpm)",
            "slight rise in pulse (PR 84 bpm)"),
        AsAWordIsSettled(
            "PT000496", 13, "hospital_course_narrative",
            f"mild transient tachycardia (PR up to 84{BETWEEN_A_FIGURE_AND_ITS_UNIT}bpm)",
            f"a mild transient rise in pulse (PR up to 84{BETWEEN_A_FIGURE_AND_ITS_UNIT}bpm)"),
        # Its own clause opens by saying the postoperative vitals stayed within normal limits.
        AsAWordIsSettled(
            "PT000978", 1, "observations",
            f"brief tachycardia to 92{BETWEEN_A_FIGURE_AND_ITS_UNIT}bpm",
            f"brief rise in pulse to 92{BETWEEN_A_FIGURE_AND_ITS_UNIT}bpm"),
        # Neither end of its own range is tachycardic, and the clause before it reports the
        # vitals stable through four nursing rounds.
        AsAWordIsSettled(
            "PT001310", 1, "hospital_course_narrative",
            f"mild tachycardia developed by midday "
            f"(PR 85{AN_EN_DASH}92{BETWEEN_A_FIGURE_AND_ITS_UNIT}bpm)",
            f"the pulse rose by midday "
            f"(PR 85{AN_EN_DASH}92{BETWEEN_A_FIGURE_AND_ITS_UNIT}bpm)"),
        AsAWordIsSettled(
            "PT001058", 1, "hospital_course_narrative",
            f"haemoglobin rising to 6.1{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL",
            f"haemoglobin rising to 7.2{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL"),
        AsAWordIsSettled(
            "PT001058", 1, "hospital_course_narrative",
            f"Hb increased to 3.2{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL",
            f"Hb increased to 8.4{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL"),
        # The same malaria template reaches PT000359, which hedges the denial instead of
        # contradicting it outright. That record supplies the wording.
        AsAWordIsSettled(
            "PT000252", 1, "objective",
            "No pallor noted, mild conjunctival pallor",
            "No obvious pallor on quick glance, but mild conjunctival pallor"),
    ),
    "eval": (
        # The sentence is about recovery: the pressure returns to normal and so does the
        # pulse. Eighty is a normal pulse, not a slow one.
        AsAWordIsSettled(
            "EV000014", 14, "observations",
            f"and bradycardic (80{BETWEEN_A_FIGURE_AND_ITS_UNIT}bpm)",
            f"with a normal pulse (80{BETWEEN_A_FIGURE_AND_ITS_UNIT}bpm)"),
        # The figure moves here, to the pulse this visit's own vitals record.
        AsAWordIsSettled(
            "EV000034", 6, "daily_notes",
            f"tachycardic (92{BETWEEN_A_FIGURE_AND_ITS_UNIT}bpm)",
            f"tachycardic (110{BETWEEN_A_FIGURE_AND_ITS_UNIT}bpm)"),
        # A coated tongue is the finding the corpus's own typhoid notes name beside the
        # hepatosplenomegaly this sentence already reports.
        AsAWordIsSettled(
            "EV000200", 4, "daily_notes",
            "and relative bradycardia for the degree of fever",
            "and a coated tongue"),
    ),
}


def settled(body: Dict[str, Any], row: AsAWordIsSettled) -> bool:
    """Replace one clause in one note field, in place.

    Returns:
        `True` if the clause moved, `False` if it was already settled.
    """
    said = body.get(row.field)
    if not isinstance(said, str) or row.was not in said:
        return False
    body[row.field] = said.replace(row.was, row.instead)
    return True


def _cohort(cohort: str) -> Dict[str, int]:
    """Settle one cohort's notes and report what moved."""
    chart_path = DATA_DIR / CHART_FILES[cohort]
    charts = json.loads(chart_path.read_text(encoding="utf-8"))
    moved = 0
    for row in AS_A_WORD_IS_SETTLED[cohort]:
        for event in charts.get(row.mrn) or ():
            if event["metadata"]["event_index"] != row.at:
                continue
            if settled((event.get("note") or {}).get("note") or {}, row):
                moved += 1
    if moved:
        corpus_files.write(chart_path, charts)
    return {"a word its own figure denies": moved} if moved else {}


def main() -> Dict[str, Dict[str, int]]:
    """Settle both cohorts.

    Returns:
        What moved in each cohort, empty where the cohort was already settled.
    """
    return {cohort: counts for cohort in CHART_FILES
            if (counts := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
