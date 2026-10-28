"""Hold every warning score that rises as its patient wakes, or reaches nought before they do.

An observation chart's `early_warning_score` is **not** a NEWS2 score, and the first thing this
pass had to establish is that it is not, because the obvious repair would have been to compute one
for all twenty thousand rows.

Read against NEWS2's own table -- respiration, saturation, systolic pressure, pulse, temperature --
eleven thousand six hundred and fifty-eight of the twenty thousand four hundred and ninety-three
adult rows agree exactly, which looks like a derived field until the agreement is split by what
those five vitals score. Where they score nought the chart says nought 72% of the time; where they
score one it agrees 26% of the time, at two 28%, at three 27%, at four 23%, at five 16%, at six
7%, at eight 4%, and at nine and above never. A derived field does not lose its derivation as the
figure grows. Reading it the other way settles it: among rows where exactly one vital is outside
its own band, a single mildly raised pulse is scored nought, two, three, four and five in
different rows, and a single low saturation nought, two, three, four and five.

What the field is instead is plain from any one chart. PT000780's gastroenteritis runs 5, 4, 2, 1,
0 while its vitals score 9, 9, 8, 7, 5; PT001300's pyelonephritis 4, 4, 3, 2, 1, 0 against 8, 8,
7, 7, 5, 5. The score is a severity index of its own, roughly half the NEWS figure, falling
monotonically as the patient recovers and reaching nought when they have. So it is not re-derived
here: computing NEWS2 over the corpus would overwrite ten thousand numbers, flatten every arc, and
claim a precision the chart never had.

What is left to check is whether each arc holds together, and thirteen rows in nine visits do
not.

Eight rise as the patient wakes while no vital worsens, each of them the first observation of a new
day and each one point above both of its neighbours: PT000082's 2, **3**, 2 as the Glasgow score
reaches fifteen, PT001027's the same, PT000689's 2, **3**, 2 as it goes from three to six,
EV000068's 4, **5**, 4 from six to seven, PT000140's 1, **2**, 1, PT000270's 1, **2**, 1, and
PT001079's 3, **4**, 2. A severity index cannot rise where every observation improves, so each
takes the value its own neighbours hold.

Four reach nought in a row that says the patient is not conscious -- an unresponsive patient is the
most concerning observation a chart carries, whatever scale the score is on. PT001079's late first
day and early second read nought at an unconscious Glasgow of seven and eight; EV000046's fourth
row reads nought while still post-ictally unresponsive. Each takes one, which is what the row
before it holds, and each arc then reaches nought exactly where its patient does: PT001079 at a
Glasgow of twelve and responsive to voice, EV000046 on the second day responding to voice.

PT000554 holds both faults at once, because its cardiac arrest runs two descents: 4, 5, 4, 3, 3,
2, 2, 2, 1, 1, 1, 0 through a Glasgow of six, and then 3, 2, 1, 1, 0, 0 once the patient wakes to
twelve. The first descent is what its vitals do -- they score 5, 7, 3, 3, 2, 1, 1, 0, 0, 0, 0, 0 --
so it is kept, and the two are joined instead at the three rows where they meet: the nought at the
end of the first, and the two rounds of the third day that stand above it. Nothing quotes any of
the eighteen figures, in the note or in the three other files that name this patient.

Usage:
    python src/sampling/let_a_warning_score_fall_as_its_patient_wakes.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
WHERE_THE_SCORE_IS = "early_warning_score"
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")
# What a row says about whether the patient is conscious. A Glasgow score of eight or less is a
# patient who cannot protect their own airway, whatever word is written beside it.
THEY_ARE_NOT_CONSCIOUS = re.compile(
    r"\bunconscious\b|\bunresponsive\b|\bcomatose\b|\bunrousable\b", re.I)
A_GLASGOW_SCORE = re.compile(r"\bGCS\s*(\d{1,2})\b", re.I)
A_GLASGOW_SCORE_THAT_CANNOT_PROTECT_AN_AIRWAY = 8

# NEWS2 as the Royal College of Physicians prints it, as (upper limit, points), the last open.
# Not what this corpus scores -- see the docstring -- but what the docstring's reading is made
# against, and what the test that keeps anyone from re-deriving the field is made against.
THE_RESPIRATION_RUNGS = ((8, 3), (11, 1), (20, 0), (24, 2), (None, 3))
THE_SATURATION_RUNGS = ((91, 3), (93, 2), (95, 1), (None, 0))
THE_SYSTOLIC_RUNGS = ((90, 3), (100, 2), (110, 1), (219, 0), (None, 3))
THE_PULSE_RUNGS = ((40, 3), (50, 1), (90, 0), (110, 1), (130, 2), (None, 3))
THE_TEMPERATURE_RUNGS = ((35.0, 3), (36.0, 1), (38.0, 0), (39.0, 1), (None, 2))


def the_figure_in(written: Any) -> Optional[float]:
    """The number in a recorded reading, or `None` where it holds none."""
    found = A_FIGURE.search(str(written or ""))
    return float(found.group(0)) if found else None


def the_rung_of(figure: float, rungs: Sequence[Tuple[Optional[float], int]]) -> int:
    """The points a figure scores on one of NEWS2's ladders."""
    for limit, points in rungs:
        if limit is None or figure <= limit:
            return points
    return rungs[-1][1]


def the_vitals_score(vitals: Dict[str, Any]) -> Optional[int]:
    """What one round's five vitals score on NEWS2, or `None` where one cannot be read.

    Oxygen and consciousness only ever add to this, so it is the floor any NEWS score would have
    to clear -- which is what makes it a fair test of whether the corpus computes one.

    Args:
        vitals: One round's recorded observations.

    Returns:
        The points the five vitals score.
    """
    pressure = str(vitals.get("BP") or "")
    read = (the_figure_in(vitals.get("RR")), the_figure_in(vitals.get("oxygen_saturation_pct")),
            the_figure_in(pressure.split("/")[0]) if "/" in pressure else None,
            the_figure_in(vitals.get("PR")), the_figure_in(vitals.get("Temp_celsius")))
    if any(figure is None for figure in read):
        return None
    respiration, saturation, systolic, pulse, temperature = read
    return (the_rung_of(respiration, THE_RESPIRATION_RUNGS)
            + the_rung_of(saturation, THE_SATURATION_RUNGS)
            + the_rung_of(systolic, THE_SYSTOLIC_RUNGS)
            + the_rung_of(pulse, THE_PULSE_RUNGS)
            + the_rung_of(temperature, THE_TEMPERATURE_RUNGS))


def they_are_conscious(said: Any) -> bool:
    """Whether a row's consciousness column says the patient is conscious."""
    written = str(said or "")
    glasgow = A_GLASGOW_SCORE.search(written)
    if glasgow and int(glasgow.group(1)) <= A_GLASGOW_SCORE_THAT_CANNOT_PROTECT_AN_AIRWAY:
        return False
    return not THEY_ARE_NOT_CONSCIOUS.search(written)


class AsTheScoreIsHeld(NamedTuple):
    """One observation whose score its own chart denies, found by the round it was taken at."""

    mrn: str
    at: int
    day: int
    clock: str
    was: int
    instead: int
    because: str


AS_THE_SCORE_IS_HELD: Dict[str, Tuple[AsTheScoreIsHeld, ...]] = {
    "train": (
        AsTheScoreIsHeld("PT000082", 22, 2, "06:00", 3, 2,
                         "a score rising as the Glasgow score reaches fifteen"),
        AsTheScoreIsHeld("PT000140", 11, 1, "12:00", 2, 1,
                         "a score rising as a delirium starts to settle"),
        AsTheScoreIsHeld("PT000270", 15, 1, "06:00", 2, 1,
                         "a score rising as a cerebral malaria begins to lift"),
        AsTheScoreIsHeld("PT000554", 1, 2, "22:00", 0, 1,
                         "a score of nought in a comatose post-arrest patient"),
        AsTheScoreIsHeld("PT000554", 1, 3, "02:00", 3, 1,
                         "a score rising as the Glasgow score goes from six to twelve"),
        AsTheScoreIsHeld("PT000554", 1, 3, "14:00", 2, 1,
                         "a score standing above the round before it once two descents are joined"),
        AsTheScoreIsHeld("PT000689", 1, 2, "02:00", 3, 2,
                         "a score rising as the Glasgow score goes from three to six"),
        AsTheScoreIsHeld("PT001027", 1, 2, "06:00", 3, 2,
                         "a score rising as the Glasgow score reaches fifteen"),
        AsTheScoreIsHeld("PT001079", 1, 1, "06:00", 4, 3,
                         "a score rising as a status epilepticus starts to break"),
        AsTheScoreIsHeld("PT001079", 1, 1, "22:00", 0, 1,
                         "a score of nought at an unconscious Glasgow of seven"),
        AsTheScoreIsHeld("PT001079", 1, 2, "02:00", 0, 1,
                         "a score of nought at an unconscious Glasgow of eight"),
    ),
    "eval": (
        AsTheScoreIsHeld("EV000046", 12, 1, "10:00", 0, 1,
                         "a score of nought in a patient still post-ictally unresponsive"),
        AsTheScoreIsHeld("EV000068", 5, 2, "02:00", 5, 4,
                         "a score rising as the Glasgow score goes from six to seven"),
    ),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_round_at(event: Dict[str, Any], day: int, clock: str) -> Optional[Dict[str, Any]]:
    """One round of a visit's observation chart, found by the day and time it was taken at.

    Args:
        event: One visit.
        day: The day of the stay.
        clock: The time of the round, as the chart writes it.

    Returns:
        The row, or `None` where the chart holds no round then.
    """
    return next((row for row in event.get("observation_chart") or []
                 if row.get("day") == day and row.get("clock_time") == clock), None)


def held(event: Dict[str, Any], row: AsTheScoreIsHeld) -> bool:
    """Hold one round's score to the value its own chart gives it, in place.

    Args:
        event: The visit whose chart is rewritten in place.
        row: The round and the two scores.

    Returns:
        Whether the score was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the chart holds no such round, or the round carries neither score.
    """
    found = the_round_at(event, row.day, row.clock)
    if found is None:
        msg = f"{row.mrn} visit {row.at} has no round at day {row.day} {row.clock}"
        raise ValueError(msg)
    written = found.get(WHERE_THE_SCORE_IS)
    if written == row.instead:
        return False
    if written != row.was:
        msg = (f"{row.mrn} visit {row.at} day {row.day} {row.clock} scores {written}, "
               f"not {row.was}")
        raise ValueError(msg)
    found[WHERE_THE_SCORE_IS] = row.instead
    return True


def _cohort(path: Path, cohort: str, dry_run: bool) -> Dict[str, int]:
    """Hold one cohort's scores, counting what each chart denied.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for row in AS_THE_SCORE_IS_HELD[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if held(event, row):
            counts[row.because] = counts.get(row.because, 0) + 1
    if not dry_run:
        write(path, chart)
    return counts


def main() -> None:
    """Hold every warning score that rises as its patient wakes, or falls to nought first."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, cohort, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
