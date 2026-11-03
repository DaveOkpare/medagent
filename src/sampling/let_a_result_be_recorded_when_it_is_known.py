"""Let a result be recorded once, and only once it is known.

Four things a chart can do with a result it does not have: pad a monitoring series out past the
point it settled, file the same draw under a second panel name, file a *different* answer under
that second name, and report a culture on the day it was taken.

**A series that does not stop.** Four diabetic emergencies record a capillary glucose falling
convincingly -- 756, 678, 600 ... 85, 84, 83, 82 -- and then repeat the last figure twelve to
nineteen times, with no reading carrying a time. Nothing says those repeats were taken; the series
has already made its point by the third, so each is trimmed to three readings at the settled
figure, which reads as reached and held. Fifty-six readings go.

Three series are left. PT000457's ketones hold at one figure for six hours and then move again, and
PT001319's glucose does the same, which is physiology. EV000427's glucose repeats 81 nineteen times
too, and every one of its thirty-one readings carries an hour -- 06:00 through to "16:00 (Day 2)" --
so that series is a record of monitoring that ran, on a patient who became euglycaemic and was
checked anyway, and the repeats are the checks.

**A draw filed twice.** PT000272's renal panel is recorded five times under "Electrolytes and Renal
Function" and five more under "Renal Function", same days and the same creatinine of 630 µmol/L.
The second name holds a subset of the first and nothing it does not.

**A draw filed twice with two answers.** PT000473 and PT000104 do the same thing and disagree with
themselves. PT000473's visit 17 reports a creatinine of 5.0 mg/dL with a filtration rate of 15
under one name and 7.7 with a rate of 9 under the other; both are arithmetically sound, so the rest
of the record decides, and visits 10, 14 and 16 all read 5.0 and 15. PT000104's visit 5 reports 4.9
with 15 and 7.0 with 10; its visits 2 and 3 read 4.9 and 15, and the 7.0 is the figure its *next*
visit reaches. In both the second name goes.

Each narrative then has to follow. PT000473's says the creatinine "fell to 2.4", then 2.2, then 2.1
across an admission for trigeminal neuralgia -- a stage-five kidney halving over four days, which
nothing in the record supports. It agrees with that panel on sodium day for day (133, 135, 136,
137, 138), so the sodium is what its improvement is made of and the creatinine holds. PT000104's
says 3.2, which is neither figure.

**A culture read before it grew.** A blood culture needs a day or two to grow and another to
report. Four records name the organism and its sensitivities on the day the blood was drawn and
then report the same two lines again the next day. PT000422 shows the form this corpus already has
for it: day one reads "Result: Pending", and the organism arrives with the later draw.

Usage:
    python src/sampling/let_a_result_be_recorded_when_it_is_known.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "emr.json", "eval": "emr_eval.json"}

# How many readings at the settled figure a monitoring series keeps: enough to read as held.
READINGS_KEPT_ONCE_IT_SETTLES = 3
# What a culture says on the day the blood was drawn, in the form this corpus already uses.
AS_A_CULTURE_READS_BEFORE_IT_GROWS: Tuple[Dict[str, Any], ...] = (
    {"name": "Result", "observed_value": "Pending", "reference_range": "Not stated",
     "is_abnormal": False},
)
RUNS_LEFT_BECAUSE_THE_SERIES_MOVES_AGAIN = 2
# A reading that carries an hour is a check that was taken, however flat the figure.
SERIES_LEFT_BECAUSE_EVERY_READING_IS_TIMED = 1


class WhoseSeriesDoesNotStop(NamedTuple):
    """One monitoring series padded past the figure it settled at."""

    cohort: str
    mrn: str
    at: int
    panel: str
    settled_at: str


WHOSE_SERIES_DOES_NOT_STOP: Tuple[WhoseSeriesDoesNotStop, ...] = (
    WhoseSeriesDoesNotStop("main", "PT000200", 12, "Capillary Blood Glucose", "81 mg/dL"),
    WhoseSeriesDoesNotStop("main", "PT000250", 12, "Capillary Blood Glucose", "81 mg/dL"),
    WhoseSeriesDoesNotStop("main", "PT000457", 13, "Glucose monitoring", "81 mg/dL"),
    WhoseSeriesDoesNotStop("main", "PT000031", 11, "Capillary Blood Glucose", "81 mg/dL"),
)


class WhoseDrawIsFiledTwice(NamedTuple):
    """One visit holding a second panel that repeats, or contradicts, the draw it already has."""

    cohort: str
    mrn: str
    at: int
    panel: str
    against: str


WHOSE_DRAW_IS_FILED_TWICE: Tuple[WhoseDrawIsFiledTwice, ...] = (
    WhoseDrawIsFiledTwice("main", "PT000272", 10, "Renal Function",
                          "Electrolytes and Renal Function"),
    WhoseDrawIsFiledTwice("main", "PT000473", 17, "Renal Function",
                          "Electrolytes and Renal Function"),
    WhoseDrawIsFiledTwice("main", "PT000104", 5, "Renal Function",
                          "Electrolytes and Renal Function"),
)


class WhoseCultureIsReadTooSoon(NamedTuple):
    """One culture naming its organism on the day the blood was drawn."""

    cohort: str
    mrn: str
    at: int
    panel: str
    day: int


WHOSE_CULTURE_IS_READ_TOO_SOON: Tuple[WhoseCultureIsReadTooSoon, ...] = (
    WhoseCultureIsReadTooSoon("main", "PT001148", 1, "Blood Culture", 1),
    WhoseCultureIsReadTooSoon("main", "PT001213", 1, "Blood Culture", 1),
    WhoseCultureIsReadTooSoon("main", "PT001262", 1, "Blood Culture", 1),
    WhoseCultureIsReadTooSoon("main", "PT001395", 1, "Blood Culture", 1),
)


class AsTheNarrativeQuotesIt(NamedTuple):
    """One narrative figure the surviving panel, and the record's other visits, refuse."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_NARRATIVE_QUOTES_IT: Tuple[AsTheNarrativeQuotesIt, ...] = (
    AsTheNarrativeQuotesIt(
        "main", "PT000473", 17, "hospital_course_narrative",
        "Sodium rose to 135 mmol/L and creatinine fell to 2.4 mg/dL",
        "Sodium rose to 135 mmol/L while creatinine held at 5.0 mg/dL"),
    AsTheNarrativeQuotesIt(
        "main", "PT000473", 17, "hospital_course_narrative",
        "potassium 4.2 mmol/L, and creatinine 2.2 mg/dL",
        "potassium 4.2 mmol/L, and creatinine unchanged at 5.0 mg/dL"),
    AsTheNarrativeQuotesIt(
        "main", "PT000473", 17, "hospital_course_narrative",
        "(Na⁺ 137 mmol/L, creatinine 2.1 mg/dL)",
        "(Na⁺ 137 mmol/L, creatinine steady at 5.0 mg/dL)"),
    AsTheNarrativeQuotesIt(
        "main", "PT000104", 5, "hospital_course_narrative",
        "creatinine remained at 3.2 mg/dL",
        "creatinine remained at 4.9 mg/dL"),
)


def the_series_settled(encounters: Sequence[Dict[str, Any]], row: WhoseSeriesDoesNotStop) -> int:
    """Let one monitoring series stop a few readings after it settles.

    The readings of a series live either in one panel object or in a panel object each, so the
    trim walks the visit's panels in order and drops the readings past the ones kept.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the panel and the figure the series settled at.

    Returns:
        How many readings were dropped.

    Raises:
        ValueError: If the visit or the panel is not there to trim.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        panels = [one for one in encounter.get("lab_results") or []
                  if one.get("panel_name") == row.panel]
        if not panels:
            msg = f"{row.mrn} visit {row.at} has no {row.panel} to trim"
            raise ValueError(msg)
        kept = 0
        dropped = 0
        for panel in panels:
            surviving: List[Dict[str, Any]] = []
            for metric in panel.get("metrics") or []:
                if str(metric.get("observed_value")) != row.settled_at:
                    surviving.append(metric)
                    continue
                kept += 1
                if kept <= READINGS_KEPT_ONCE_IT_SETTLES:
                    surviving.append(metric)
                else:
                    dropped += 1
            panel["metrics"] = surviving
        encounter["lab_results"] = [one for one in encounter["lab_results"]
                                    if one.get("panel_name") != row.panel or one.get("metrics")]
        return dropped
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def the_second_filing_dropped(encounters: Sequence[Dict[str, Any]],
                              row: WhoseDrawIsFiledTwice) -> int:
    """Let a visit keep the one panel its record agrees with.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the panel to drop and the panel it was filed against.

    Returns:
        How many panel objects were dropped.

    Raises:
        ValueError: If the visit does not hold the panel it was filed against.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        panels = encounter.get("lab_results") or []
        if not any(one.get("panel_name") == row.against for one in panels):
            msg = f"{row.mrn} visit {row.at} has no {row.against} to keep"
            raise ValueError(msg)
        dropped = sum(1 for one in panels if one.get("panel_name") == row.panel)
        encounter["lab_results"] = [one for one in panels if one.get("panel_name") != row.panel]
        return dropped
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def the_culture_settled(encounters: Sequence[Dict[str, Any]],
                        row: WhoseCultureIsReadTooSoon) -> int:
    """Let a culture read as pending on the day the blood was drawn.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the panel and the day the blood was drawn.

    Returns:
        1 if the panel moved, 0 if it already reads as pending.

    Raises:
        ValueError: If the visit or the panel is not there to correct.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        for panel in encounter.get("lab_results") or []:
            if panel.get("panel_name") != row.panel or panel.get("day") != row.day:
                continue
            reads = [str(one.get("observed_value")) for one in panel.get("metrics") or []]
            if reads == [one["observed_value"] for one in AS_A_CULTURE_READS_BEFORE_IT_GROWS]:
                return 0
            panel["metrics"] = [dict(one) for one in AS_A_CULTURE_READS_BEFORE_IT_GROWS]
            return 1
        msg = f"{row.mrn} visit {row.at} has no {row.panel} on day {row.day}"
        raise ValueError(msg)
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def the_narrative_settled(encounters: Sequence[Dict[str, Any]],
                          row: AsTheNarrativeQuotesIt) -> int:
    """Let a narrative quote the figure its surviving panel holds.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the field and the figure as it reads.

    Returns:
        1 if the figure moved, 0 if it was already settled.

    Raises:
        ValueError: If the visit, the field or the figure is not there to correct.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        note = (encounter.get("note") or {}).get("note") or {}
        written = note.get(row.field)
        if not isinstance(written, str):
            msg = f"{row.mrn} visit {row.at} has no {row.field} to correct"
            raise ValueError(msg)
        if row.was not in written:
            if row.instead in written:
                return 0
            msg = f"{row.mrn} visit {row.at} {row.field} does not say {row.was!r}"
            raise ValueError(msg)
        note[row.field] = written.replace(row.was, row.instead)
        return 1
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let every result in one cohort be recorded once, and only once it is known.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in WHOSE_SERIES_DOES_NOT_STOP:
        if row.cohort == cohort and row.mrn in emr:
            tally("readings past the figure a series settled at",
                  the_series_settled(emr[row.mrn], row))
    for row in WHOSE_DRAW_IS_FILED_TWICE:
        if row.cohort == cohort and row.mrn in emr:
            tally("a draw filed under a second panel name",
                  the_second_filing_dropped(emr[row.mrn], row))
    for row in WHOSE_CULTURE_IS_READ_TOO_SOON:
        if row.cohort == cohort and row.mrn in emr:
            tally("a culture read on the day it was drawn",
                  the_culture_settled(emr[row.mrn], row))
    for row in AS_THE_NARRATIVE_QUOTES_IT:
        if row.cohort == cohort and row.mrn in emr:
            tally("a narrative figure its surviving panel refuses",
                  the_narrative_settled(emr[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a result be recorded once, and only once it is known."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
