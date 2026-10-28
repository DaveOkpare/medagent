"""Let a nursing note answer to the row it was written on.

An observation chart's row carries its own figures: five vitals, a pain score, a consciousness
reading. The `nursing_note` beside them is the one place a word can contradict a number without
leaving the row, so every word in it is checkable against the column it describes -- and fourteen
rows fail.

Reading the wakefulness words against the consciousness column gives three hundred and ninety-nine
pairings. Nine sit two steps apart on the scale, and the column is the corroborated side every time,
because it runs the same reading through the whole stay while the word appears once. Five rows read
"Alert" at every observation and open with a patient who is obtunded or unconscious: an anaphylaxis,
a second anaphylaxis, a snake envenomation, a perforated appendix and a hyperosmolar state. Two
state a Glasgow score's components and then a sentence that contradicts them -- `GCS 9 (E2V3M4)`
beside "following simple commands", which is M6, and `GCS 10 (E4V2M4)` beside "Alert to simple
commands" -- in records whose score climbs 6, 8, 9, 10 across the days, so the breakdown is what
the chart means. One calls a patient confused at a Glasgow of 6, where the same chart's later rows
read "improving consciousness" as the score climbs to 11. One calls a patient unresponsive in a row
whose column says drowsy and whose next row says responsive to voice. Two more are the
`obtunded`-at-`GCS 13` pair in a shared polytrauma template, where the corpus's own word at a
Glasgow of twelve to fourteen is drowsy.

Two of those five are self-correcting artifacts rather than contradictions: "Patient arrived
obtunded? Actually alert." and "Patient obtunded? but alert.". A third sits in a note field --
PT000124's objective reads "No jugular venous distension noted at 45°? Actually JVP elevated at
8 cm H₂O." in a decompensated heart failure with basilar crackles, an S3 gallop, hepatomegaly, 2+
pitting oedema, a BNP of 2500 and pulmonary oedema on the radiograph. Each is settled to the half
of the sentence the rest of the record holds.

The vitals words read the same way and are almost all sound. Eight hundred and thirteen pairings of
a named state against the figure it describes leave two, once a sentence bounds the comparison, a
trend or degree qualifier is read as the qualification it is ("afebrile trend" at 38.0, "still
tachycardic" at 100, "mildly tachycardic" at 92), and a figure has to sit more than eight per cent
past the threshold. One calls a patient tachycardic at a pulse of 80 in a series running 80 down to
62; the other calls a patient tachypnoeic at a respiratory rate of 18 in a series peaking at 22.
The figure is in the vitals block as well as the row, so the word is what moves.

PT000802 is left as the corpus wrote it. Its "confused" sits beside a Blantyre 3 of eight, and
eight is the coma threshold rather than unresponsiveness -- E2 V2 M4 opens its eyes to pain, makes
sounds and withdraws -- so reading that score as unresponsive is what made the word look two steps
out when it is one.

The pain words need no repair at all: a hundred and three rows saying the patient has no pain,
forty-six saying the pain is severe and twenty-two stating a score in words all agree with the
`pain_score` column.

Usage:
    python src/sampling/let_a_nursing_note_answer_to_its_own_row.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
WHERE_THE_NOTE_IS = "nursing_note"
A_NARROW_SPACE = " "


class AsTheNoteAnswers(NamedTuple):
    """One observation whose nursing note contradicts a column of its own row."""

    mrn: str
    at: int
    day: int
    clock: str
    was: str
    instead: str
    because: str


AS_THE_NOTE_ANSWERS: Dict[str, Tuple[AsTheNoteAnswers, ...]] = {
    "train": (
        AsTheNoteAnswers("PT000016", 13, 4, "02:00",
                         "Awake to voice, following simple commands.",
                         "Eyes opening to pain, words inappropriate.",
                         "a sentence claiming the motor score the column denies"),
        AsTheNoteAnswers("PT000046", 13, 1, "02:00",
                         "Adrenaline given, patient obtunded but responsive.",
                         "Adrenaline given, patient alert and responsive.",
                         "a patient obtunded in a row that reads alert"),
        AsTheNoteAnswers("PT000049", 16, 1, "06:00",
                         f"Patient arrived obtunded? Actually alert. Initiated 1{A_NARROW_SPACE}L "
                         "0.9% NaCl bolus and insulin infusion.",
                         f"Patient arrived alert. Initiated 1{A_NARROW_SPACE}L 0.9% NaCl bolus "
                         "and insulin infusion.",
                         "a note correcting itself out loud"),
        AsTheNoteAnswers("PT000115", 18, 1, "06:00",
                         "Patient febrile, tachycardic, high pain, IV cloxacillin started.",
                         "Patient febrile, high pain, IV cloxacillin started.",
                         "a patient tachycardic at a pulse of eighty"),
        AsTheNoteAnswers("PT000263", 10, 1, "06:00",
                         f"Patient obtunded, pale, active bleeding, receiving crystalloid "
                         f"1{A_NARROW_SPACE}L.",
                         f"Patient drowsy, pale, active bleeding, receiving crystalloid "
                         f"1{A_NARROW_SPACE}L.",
                         "a patient obtunded at a Glasgow of thirteen"),
        AsTheNoteAnswers("PT000381", 9, 1, "02:00",
                         f"Patient obtunded, facial swelling noted, oxygen via nasal cannula "
                         f"2{A_NARROW_SPACE}L/min.",
                         f"Patient alert, facial swelling noted, oxygen via nasal cannula "
                         f"2{A_NARROW_SPACE}L/min.",
                         "a patient obtunded in a row that reads alert"),
        AsTheNoteAnswers("PT000571", 1, 6, "14:00",
                         "Alert to simple commands.",
                         "Eyes open spontaneously, withdraws to pain.",
                         "a sentence claiming the motor score the column denies"),
        AsTheNoteAnswers("PT000952", 1, 1, "02:00",
                         "Febrile, confused, seizure observed; artesunate started, dextrose bolus "
                         f"given for glucose 2.1{A_NARROW_SPACE}mmol/L.",
                         "Febrile, unresponsive, seizure observed; artesunate started, dextrose "
                         f"bolus given for glucose 2.1{A_NARROW_SPACE}mmol/L.",
                         "a patient merely confused at a Glasgow of six"),
        AsTheNoteAnswers("PT001076", 1, 1, "06:00",
                         "Patient obtunded, pale, active bleeding noted; tranexamic acid given.",
                         "Patient drowsy, pale, active bleeding noted; tranexamic acid given.",
                         "a patient obtunded at a Glasgow of thirteen"),
    ),
    "eval": (
        AsTheNoteAnswers("EV000127", 16, 1, "08:00",
                         f"Patient obtunded? but alert. Started IV artesunate 169"
                         f"{A_NARROW_SPACE}mg, 500{A_NARROW_SPACE}ml NS bolus.",
                         f"Patient alert. Started IV artesunate 169{A_NARROW_SPACE}mg, "
                         f"500{A_NARROW_SPACE}ml NS bolus.",
                         "a note correcting itself out loud"),
        AsTheNoteAnswers("EV000193", 8, 1, "08:00",
                         "Patient unconscious, bleeding gums, femoral pulse weak. Antivenom "
                         "prepared.",
                         "Patient alert, bleeding gums, femoral pulse weak. Antivenom prepared.",
                         "a patient unconscious in a row that reads alert"),
        AsTheNoteAnswers("EV000218", 5, 1, "00:00",
                         "Patient obtunded, cold peripheries, started fluid bolus.",
                         "Patient alert, cold peripheries, started fluid bolus.",
                         "a patient obtunded in a row that reads alert"),
        AsTheNoteAnswers("EV000326", 2, 1, "02:00",
                         "Patient unresponsive, cold extremities.",
                         "Patient drowsy, cold extremities.",
                         "a patient unresponsive in a row that reads drowsy"),
        AsTheNoteAnswers("EV000438", 1, 1, "06:00",
                         "Patient febrile, tachypnoeic, SpO2 low on room air.",
                         "Patient febrile, SpO2 low on room air.",
                         "a patient tachypnoeic at a rate of eighteen"),
    ),
}


class AsTheFindingIsSettled(NamedTuple):
    """One note field that states a finding and then corrects itself out of it."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str
    because: str


AS_THE_FINDING_IS_SETTLED: Dict[str, Tuple[AsTheFindingIsSettled, ...]] = {
    "train": (
        AsTheFindingIsSettled(
            "PT000124", 16, "objective",
            "No jugular venous distension noted at 45°? Actually JVP elevated at "
            "8 cm H₂O.",
            "Jugular venous distension at 45°, with the JVP elevated at 8 cm H₂O.",
            "a finding stated and then corrected out loud"),
    ),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_round_at(event: Dict[str, Any], day: int, clock: str) -> Optional[Dict[str, Any]]:
    """One round of a visit's observation chart, found by the day and time it was taken at."""
    return next((row for row in event.get("observation_chart") or []
                 if row.get("day") == day and row.get("clock_time") == clock), None)


def answered(event: Dict[str, Any], row: AsTheNoteAnswers) -> bool:
    """Write one nursing note to what its own row says, in place.

    Args:
        event: The visit whose chart is rewritten in place.
        row: The round and the two readings of it.

    Returns:
        Whether the note was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the chart holds no such round, or the round carries neither reading.
    """
    found = the_round_at(event, row.day, row.clock)
    if found is None:
        msg = f"{row.mrn} visit {row.at} has no round at day {row.day} {row.clock}"
        raise ValueError(msg)
    written = found.get(WHERE_THE_NOTE_IS)
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} visit {row.at} day {row.day} {row.clock} reads {written!r}"
        raise ValueError(msg)
    found[WHERE_THE_NOTE_IS] = row.instead
    return True


def settled(event: Dict[str, Any], row: AsTheFindingIsSettled) -> bool:
    """Write one note field's self-correction down to the finding it settles on, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The field and the two readings of the sentence.

    Returns:
        Whether the field was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the field holds neither reading.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.instead in written:
        return False
    if row.was not in written:
        msg = f"{row.mrn} visit {row.at} {row.field} does not say {row.was!r}"
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Answer one cohort's nursing notes to the rows they were written on.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for row in AS_THE_NOTE_ANSWERS[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if answered(event, row):
            counts[row.because] = counts.get(row.because, 0) + 1
    for finding in AS_THE_FINDING_IS_SETTLED[cohort]:
        event = the_visit_at(chart.get(finding.mrn) or [], finding.at)
        if event is None:
            msg = f"No visit {finding.at} of {finding.mrn}"
            raise ValueError(msg)
        if settled(event, finding):
            counts[finding.because] = counts.get(finding.because, 0) + 1
    if counts and not dry_run:
        write(path, chart)
    return counts


def main() -> None:
    """Let every nursing note answer to the figures of the row it was written on."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
