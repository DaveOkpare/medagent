"""Make every figure in a note one the chart's own observations hold.

Four faults, all of them arithmetic rather than judgement.

Twenty-four blood pressures in prose cannot be read: seven have two numbers run together --
"13870/68", "11064/80", "12016/68" -- and seventeen have the diastolic above the systolic, which
no cuff reports. Three pulses are run together the same way: "PR 9216 bpm", "PR 8586 bpm". Every
one of these visits carries an hourly observation chart, and the chart is clean, so each figure is
replaced by the reading the chart holds: the entry whose day and clock time the sentence names,
failing that the entry for the day whose diastolic the sentence quotes, failing that any entry with
that diastolic, and failing that the arrival reading in `vitals`.

Three readings the prose reports as impossible are not: a blood pressure of 49/29 in a septic
newborn and 49/38 in a child arriving in shock are what the chart records as well, and both are
what profound hypotension looks like. One is not a blood pressure at all -- an intra-ocular
pressure of "16/15 mmHg" is the two eyes, and is excluded by name.

A hundred and seventy-four readings carry their unit inside the value: "150/85 mmHg" where the
other two and a half thousand read "150/85". Forty-four of them are in `vitals` and a hundred and
thirty in observation charts, and anything reading the field as a number breaks on them.

One observation chart holds a reading no cuff reports: EV000193 arrives after a snake bite at
"61/64", with the diastolic above the systolic, and the two numbers are swapped. Its early pulse
pressures are narrow throughout -- 70/68, 80/72 -- and that is reported rather than rewritten,
because inventing a trajectory is not a repair.

Fifteen body-mass figures carry the wrong class. A BMI of 29.8 is called obese nine times when
thirty is where obesity begins, 23.6 is called obese, 24.3 overweight, 19.5 underweight, and 17.0
"within normal range for her frame". Four more were checked and left: a BMI of 16.2, 17.4 and 17.8
in a six-, ten- and seven-year-old are read against a percentile and the notes say so, "within
normal range for age", and one was a misreading of my own rule rather than of the record.

Seventy-six further pulses in prose differ from the chart row for the day and time the sentence
names, most of them by a handful of beats, which is what a rate quoted a few minutes either side
of a round looks like. Two are not: a four-year-old is called "tachycardic (62 bpm)" where the
chart holds a hundred and ten, and a rate is said to have fallen to fifty-five where the chart has
it falling to a hundred. Those two are corrected and the rest reported.

Two observation rows hold no blood pressure at all, in PT000819 and EV000214. A row with no
reading is a gap and not a contradiction, so nothing is written into it.

Usage:
    python src/sampling/let_every_figure_be_one_the_chart_holds.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

A_READING_IN_PROSE = re.compile(r"\b(\d{2,6})\s*/\s*(\d{2,3})(\s*mmHg)", re.I)
A_PULSE_IN_PROSE = re.compile(r"\b(?:PR|pulse|HR|heart rate)(\s+(?:of|was|fell to|rose to)?\s*)"
                              r"(\d{4,6})(\s*bpm)", re.I)
A_READING_IN_A_FIELD = re.compile(r"^\s*(\d{2,3})\s*/\s*(\d{2,3})\s*(?:mmHg)?\s*$", re.I)
A_DAY_BEFORE_IT = re.compile(r"\bDay\s*(\d{1,2})\b", re.I)
A_TIME_BEFORE_IT = re.compile(r"\b([0-2]?\d:[0-5]\d)\b")
# The two eyes' pressures, written with a slash and measured in the same unit as a cuff.
IT_IS_AN_EYE_PRESSURE = re.compile(r"intra[\s\u2011-]?ocular|\bIOP\b", re.I)
HOW_FAR_BACK_A_SENTENCE_REACHES = 170
# What a cuff can report. A systolic below the diastolic is not a reading, and neither is a
# four-digit systolic; 49/29 in a newborn in shock is both, and is left.
THE_SYSTOLIC_RANGE = (40, 260)
THE_DIASTOLIC_RANGE = (15, 160)
# The one chart reading whose halves are the wrong way round.
AS_THE_CHART_SHOULD_READ: Tuple[Tuple[str, int, str, str], ...] = (
    ("EV000193", 8, "61/64", "64/61"),
)

# A pulse the chart contradicts and the sentence contradicts too: a child called tachycardic at
# sixty-two beats, and a rate said to have fallen when the chart has it falling from a hundred and
# ten to a hundred. As (record, visit, note field, written, instead).
#
# Seven more lie outside the whole range their own visit charted, which an hourly chart's gaps
# cannot explain: a pulse of 42 in a man with a weak thready pulse and cholera, whose chart has him
# at 110 on arrival; 52 at an 18:00 round the chart puts at 115; 72 at an admission the chart opens
# at 125, in a sentence that then says the figure "fell steadily"; and, in a four-month-old,
# 50, 29 to 25, and 36 where the chart reads 150, 130 to 120, and 110. Each takes the reading its
# own sentence names -- by day and clock time where the sentence gives them, and the arrival row
# otherwise.
AS_THE_PULSE_READS: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("PT000300", 2, "hospital_course_narrative", "tachycardic (62 bpm)", "tachycardic (110 bpm)"),
    ("PT000300", 2, "hospital_course_narrative", "HR 55 bpm", "HR 100 bpm"),
    ("PT000341", 14, "hospital_course_narrative", "PR 52\u202fbpm",
     "PR 115\u202fbpm"),
    ("PT000359", 7, "hospital_course_narrative", "PR 42\u202fbpm",
     "PR 110\u202fbpm"),
    ("PT000300", 2, "hospital_course_narrative", "HR 51 bpm",
     "HR 95 bpm"),
    ("PT000604", 1, "observations", "PR 72\u202fbpm",
     "PR 125\u202fbpm"),
    ("EV000096", 1, "hospital_course_narrative", "PR fell to 50 bpm",
     "PR fell to 150 bpm"),
    ("EV000096", 1, "hospital_course_narrative", "PR 29 \u2192 25 bpm",
     "PR 130 \u2192 120 bpm"),
    ("EV000096", 1, "hospital_course_narrative", "PR 36 bpm",
     "PR 110 bpm"),
)

# A body-mass figure called by the wrong class, as (record, visit, note field, written, instead).
# Only adults are here: a child's figure is read against a percentile, and the three notes that
# say "within normal range for age" are right to.
AS_THE_BODY_MASS_READS: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("PT000013", 1, "objective",
     "BMI 19.5\u202fkg/m\xb2 (underweight)",
     "BMI 19.5\u202fkg/m\xb2 (low-normal)"),
    ("PT000169", 1, "objective",
     "kg/m\xb2 and appears mildly underweight consistent with recent weight loss.",
     "kg/m\xb2, within the normal range but thinner than his usual build after recent weight loss."),
    ("PT000205", 7, "objective",
     "BMI 29.8\u202fkg/m\xb2 (obese)",
     "BMI 29.8\u202fkg/m\xb2 (overweight)"),
    ("PT000227", 4, "objective",
     "BMI 28.5\u202fkg/m\xb2 (obese)",
     "BMI 28.5\u202fkg/m\xb2 (overweight)"),
    ("PT000227", 24, "objective",
     "BMI 27.9\u202fkg/m\xb2 \u2013 obese",
     "BMI 27.9\u202fkg/m\xb2 \u2013 overweight"),
    ("PT000321", 8, "objective",
     "BMI 29.3 kg/m2 (obese)",
     "BMI 29.3 kg/m2 (overweight)"),
    ("PT000321", 8, "objective",
     "General: obese female",
     "General: overweight female"),
    ("PT000321", 9, "objective",
     "BMI \u2248 29.3\u202fkg/m\xb2, obese class\u202fI",
     "BMI \u2248 29.3\u202fkg/m\xb2, overweight"),
    ("PT000446", 4, "objective",
     "BMI 24.3 kg/m\xb2 (overweight)",
     "BMI 24.3 kg/m\xb2 (normal)"),
    ("PT000456", 5, "objective",
     "BMI 29.8\u202fkg/m\xb2 (obese)",
     "BMI 29.8\u202fkg/m\xb2 (overweight)"),
    ("PT000712", 6, "objective",
     "BMI 28.8 kg/m2 (obese)",
     "BMI 28.8 kg/m2 (overweight)"),
    ("PT001077", 1, "objective",
     "BMI 23.6\u202fkg/m\xb2 (obese)",
     "BMI 23.6\u202fkg/m\xb2 (normal)"),
    ("EV000026", 9, "objective",
     "BMI 20.0\u202fkg/m\xb2, in the lower end of the overweight range for this popula",
     "BMI 20.0\u202fkg/m\xb2, in the middle of the normal range for this popula"),
    ("EV000029", 14, "objective",
     "BMI 17.0\u202fkg/m\xb2 (within normal range for her frame)",
     "BMI 17.0\u202fkg/m\xb2 (underweight)"),
    ("EV000215", 8, "objective",
     "BMI 32.6\u202fkg/m\xb2 (overweight/obese)",
     "BMI 32.6\u202fkg/m\xb2 (obese class I)"),
)


def the_note_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The note's own fields, which sit one level inside `note`."""
    return (encounter.get("note") or {}).get("note") or {}


def it_is_a_reading_a_cuff_reports(systolic: int, diastolic: int) -> bool:
    """Whether a pair of numbers is a blood pressure at all.

    Args:
        systolic: The first number.
        diastolic: The second.

    Returns:
        `True` where both sit in range and the systolic is the higher.
    """
    return (THE_SYSTOLIC_RANGE[0] <= systolic <= THE_SYSTOLIC_RANGE[1]
            and THE_DIASTOLIC_RANGE[0] <= diastolic <= THE_DIASTOLIC_RANGE[1]
            and systolic > diastolic)


def the_chart_of(encounter: Dict[str, Any]) -> List[Tuple[Any, str, str, Any]]:
    """One visit's hourly observations, as (day, clock time, blood pressure, pulse).

    Args:
        encounter: One EMR event.

    Returns:
        The rows in the order the chart holds them.
    """
    rows = []
    for row in encounter.get("observation_chart") or ():
        vitals = row.get("vitals") or {}
        rows.append((row.get("day"), str(row.get("clock_time") or ""),
                     str(vitals.get("BP") or ""), vitals.get("PR")))
    return rows


def the_reading_the_chart_holds(encounter: Dict[str, Any], run_up: str,
                               diastolic: Optional[int]) -> Optional[str]:
    """The blood pressure this sentence is about, taken from the visit's own chart.

    Args:
        encounter: The visit.
        run_up: The prose before the figure, read for a day and a clock time.
        diastolic: The diastolic the sentence quotes, which the corruption leaves intact.

    Returns:
        A reading from the chart or from `vitals`, or `None` where neither holds one.
    """
    chart = the_chart_of(encounter)
    days = A_DAY_BEFORE_IT.findall(run_up)
    times = A_TIME_BEFORE_IT.findall(run_up)
    day, time = (days[-1] if days else None), (times[-1] if times else None)
    tail = f"/{diastolic}" if diastolic is not None else None
    for wanted in (
            lambda row: day and time and str(row[0]) == day and row[1] == time,
            lambda row: day and tail and str(row[0]) == day and row[2].endswith(tail),
            lambda row: tail and row[2].endswith(tail),
            lambda row: day and str(row[0]) == day):
        found = next((row[2] for row in chart if row[2] and wanted(row)), None)
        if found:
            return found
    return str((encounter.get("vitals") or {}).get("BP") or "") or None


def the_pulse_the_chart_holds(encounter: Dict[str, Any], run_up: str) -> Optional[int]:
    """The pulse this sentence is about, taken from the visit's own chart.

    Args:
        encounter: The visit.
        run_up: The prose before the figure, read for a day and a clock time.

    Returns:
        A pulse from the chart or from `vitals`, or `None`.
    """
    chart = the_chart_of(encounter)
    days = A_DAY_BEFORE_IT.findall(run_up)
    times = A_TIME_BEFORE_IT.findall(run_up)
    day, time = (days[-1] if days else None), (times[-1] if times else None)
    for wanted in (
            lambda row: day and time and str(row[0]) == day and row[1] == time,
            lambda row: day and str(row[0]) == day,
            lambda row: True):
        found = next((row[3] for row in chart if row[3] is not None and wanted(row)), None)
        if found is not None:
            return int(found)
    recorded = (encounter.get("vitals") or {}).get("PR")
    return int(recorded) if recorded is not None else None


def the_prose_corrected(encounter: Dict[str, Any], tally: Counter) -> int:
    """Replace each figure in one visit's prose that its own chart contradicts.

    Args:
        encounter: The visit, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many figures changed.
    """
    note = the_note_of(encounter)
    changed = 0
    for field, written in list(note.items()):
        if not isinstance(written, str):
            continue
        rebuilt, moved = _the_field_corrected(encounter, written, tally)
        if moved:
            note[field] = rebuilt
            changed += moved
    return changed


def _the_field_corrected(encounter: Dict[str, Any], written: str,
                         tally: Counter) -> Tuple[str, int]:
    """One note field with every impossible figure replaced by the chart's own.

    Args:
        encounter: The visit the field belongs to.
        written: The field as the note holds it.
        tally: Counter of what was corrected, updated in place.

    Returns:
        (the field, how many figures changed).
    """
    moved = 0

    def the_reading(found: "re.Match[str]") -> str:
        nonlocal moved
        systolic, diastolic = int(found.group(1)), int(found.group(2))
        if it_is_a_reading_a_cuff_reports(systolic, diastolic):
            return found.group(0)
        run_up = written[max(0, found.start() - HOW_FAR_BACK_A_SENTENCE_REACHES):found.start()]
        if IT_IS_AN_EYE_PRESSURE.search(run_up):
            return found.group(0)
        instead = the_reading_the_chart_holds(encounter, run_up, diastolic)
        if not instead:
            return found.group(0)
        moved += 1
        tally["a blood pressure no cuff reports"] += 1
        return f"{instead}{found.group(3)}"

    def the_pulse(found: "re.Match[str]") -> str:
        nonlocal moved
        run_up = written[max(0, found.start() - HOW_FAR_BACK_A_SENTENCE_REACHES):found.start()]
        instead = the_pulse_the_chart_holds(encounter, run_up)
        if instead is None:
            return found.group(0)
        moved += 1
        tally["a pulse with two numbers run together"] += 1
        return f"{found.group(0)[:found.start(2) - found.start()]}{instead}{found.group(3)}"

    rebuilt = A_READING_IN_PROSE.sub(the_reading, written)
    rebuilt = A_PULSE_IN_PROSE.sub(the_pulse, rebuilt)
    return rebuilt, moved


def the_fields_tidied(encounter: Dict[str, Any], tally: Counter) -> int:
    """Take the unit out of every blood pressure that carries it inside the value.

    Args:
        encounter: The visit, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many fields changed.
    """
    changed = 0
    for vitals in [encounter.get("vitals") or {}] + [row.get("vitals") or {}
                                                     for row in encounter.get("observation_chart")
                                                     or ()]:
        held = vitals.get("BP")
        if not isinstance(held, str) or "mmHg" not in held:
            continue
        found = A_READING_IN_A_FIELD.match(held)
        if not found:
            continue
        vitals["BP"] = f"{found.group(1)}/{found.group(2)}"
        tally["a blood pressure carrying its unit inside the value"] += 1
        changed += 1
    return changed


def the_charts_corrected(emr: Dict[str, Any], tally: Counter) -> int:
    """Put the one chart reading whose halves are reversed the right way round.

    Args:
        emr: One cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many readings changed.
    """
    changed = 0
    for mrn, event_index, written, instead in AS_THE_CHART_SHOULD_READ:
        for encounter in emr.get(mrn) or ():
            if encounter["metadata"].get("event_index") != event_index:
                continue
            for vitals in [encounter.get("vitals") or {}] + [
                    row.get("vitals") or {} for row in encounter.get("observation_chart") or ()]:
                if vitals.get("BP") != written:
                    continue
                vitals["BP"] = instead
                tally["a chart reading with its halves reversed"] += 1
                changed += 1
    return changed


def the_prose_realigned(emr: Dict[str, Any], table: Tuple[Tuple[str, int, str, str, str], ...],
                        why: str, tally: Counter) -> int:
    """Apply one table of anchored replacements to note prose.

    Args:
        emr: One cohort's EMR, corrected in place.
        table: Rows of (record, visit, note field, written, instead).
        why: What the rows have in common, for the report.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for mrn, event_index, field, written, instead in table:
        for encounter in emr.get(mrn) or ():
            if encounter["metadata"].get("event_index") != event_index:
                continue
            note = the_note_of(encounter)
            held = note.get(field)
            if not isinstance(held, str) or written not in held:
                continue
            note[field] = held.replace(written, instead)
            tally[why] += 1
            changed += 1
    return changed


def the_body_mass_relabelled(emr: Dict[str, Any], tally: Counter) -> int:
    """Give each body-mass figure the class it belongs to.

    Args:
        emr: One cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many passages changed.
    """
    return the_prose_realigned(emr, AS_THE_BODY_MASS_READS,
                               "a body-mass figure called by the wrong class", tally)


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    # The chart is put right first, because the prose is corrected from it.
    changed = the_charts_corrected(emr, tally)
    for encounters in emr.values():
        for encounter in encounters:
            changed += the_prose_corrected(encounter, tally)
            changed += the_fields_tidied(encounter, tally)
    changed += the_body_mass_relabelled(emr, tally)
    changed += the_prose_realigned(emr, AS_THE_PULSE_READS,
                                   "a pulse the chart and the sentence both contradict", tally)
    if changed and not dry_run:
        write(emr_path, emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrections")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
