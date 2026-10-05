"""
Brings a figure a note quotes back to the observation the record actually holds.

Two hundred and thirty-eight figures written into a note contradict the observations stored beside
them, and some of them matter: a three-year-old brought in vomiting has a pulse of 110 in the record
and "PR 35 bpm" in the note, which in a child that age is a pulse you would start resuscitating.

The direction of the error is not in doubt. These notes quote the whole set on one line -- pressure,
pulse, temperature, breathing rate, saturation, weight, height -- and every other figure on the line
is the record's own, to the decimal. One number drifted while the note was being written. So where a
note's figure disagrees with the record and the rest of that note's observations agree with it, the
note is restated to the figure the record holds. Where nothing in the note agrees, the note is left
alone and counted: that is no longer one number drifting, and it needs a reader.

Usage:
    python src/sampling/hold_the_note_to_its_observations.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# An outpatient note states one set of observations and they are the visit's, so the whole note is
# read. A ward note is a stay rather than a visit: it charts a pulse falling over days, and only the
# reading it names as the one taken on arrival answers to what the record stores. Which it is turns
# on the note's shape, not on a section's name -- a ward note has an `assessment` too, and that one
# says "vitals have stabilised" about the day the patient left.
SECTIONS_THAT_CHART_A_STAY = ("daily_notes", "hospital_course_narrative", "observations",
                              "operative_log")
NAMES_THE_ARRIVAL_READING = re.compile(
    r"admission vitals|vitals on admission|vitals on presentation|arrival vitals|presenting vitals"
    r"|on arrival|at admission|on presentation", re.I)
# "ranged from a peak of 150/100 to a nadir of 113/63 by day 4" summarises a stay. The figures in it
# are its ends, not the reading taken on arrival, and the record's own sits between them.
SUMMARISES_A_RANGE = re.compile(
    r"\brange[ds]?\b|\bnadir\b|\bpeak\b|rose from|fell from|improved from|varied|\bbetween\b"
    r"|\bto a\b|\d+\s*-\s*\d+\s*(?:/min|bpm|%)", re.I)
SENTENCE_END = re.compile(r"(?<=[.;])\s+")
# The corpus writes "SpO2 96 %" with a thin space and "37.2 C" with a non-breaking one. Folding is
# one character for one, so a match found in the folded copy sits at the same place in the original.
TYPOGRAPHY = str.maketrans({character: "-" for character in "\u2010\u2011\u2012\u2013\u2014\u2212"}
                           | {character: " " for character in "\u00a0\u2007\u2009\u202f"})

# How a note writes each observation. The label carries the match, so a bare number elsewhere in the
# sentence is never mistaken for one.
HOW_A_NOTE_WRITES_IT = {
    "BP": re.compile(r"(?:blood pressure|BP)\s*(?:was |is |of |fell to |rose to )?(\d{2,3}\s*/\s*\d{2,3})", re.I),
    "PR": re.compile(r"(?:pulse|heart rate|PR)(?: rate)?\s*(?:was |is |of |fell to |rose to )?(\d{2,3})\s*(?=bpm|beats)", re.I),
    "Temp_celsius": re.compile(r"(?:temperature|Temp)\s*(?:was |is |of )?(\d{2}(?:\.\d)?)", re.I),
    "RR": re.compile(r"(?:respiratory rate|RR)\s*(?:was |is |of )?(\d{1,2})", re.I),
    "oxygen_saturation_pct": re.compile(r"(?:SpO.|oxygen saturation|sats?)\s*(?:was |is |of |at )?(\d{2,3})\s*(?=%)", re.I),
}
# Somebody else's observation, written in the same sentence as the patient's.
NOT_THE_PATIENT = re.compile(r"(?:fetal|foetal|baby'?s|infant'?s)\s*$", re.I)
NOT_THE_PATIENT_REACHES = 14
# A temperature is written to one decimal, so two readings this close are the same reading.
THE_SAME_TEMPERATURE = 0.05


def charts_a_stay(note: Dict[str, Any]) -> bool:
    """Whether this note records days in hospital rather than one visit's observations."""
    return any(section in note for section in SECTIONS_THAT_CHART_A_STAY)


def states_the_visits_own_observations(written: str, over_a_stay: bool) -> str:
    """The part of one note section that answers to the observations the record stores.

    Args:
        written: What the section says.
        over_a_stay: Whether this note charts days in hospital.

    Returns:
        The whole section for a note that states one set of observations, or just the sentences a
        ward note names as the reading taken on arrival. Empty when it states none.
    """
    folded = written.translate(TYPOGRAPHY)
    if not over_a_stay:
        return folded
    return " ".join(sentence for sentence in SENTENCE_END.split(folded)
                    if NAMES_THE_ARRIVAL_READING.search(sentence)
                    and not SUMMARISES_A_RANGE.search(sentence))


def _written_in(prose: str, field: str) -> List[str]:
    """Every figure a passage quotes for one observation, the patient's own only."""
    found = []
    for match in HOW_A_NOTE_WRITES_IT[field].finditer(prose):
        before = prose[max(0, match.start() - NOT_THE_PATIENT_REACHES):match.start()]
        if not NOT_THE_PATIENT.search(before):
            found.append(match.group(1))
    return found


def _as_held(stored: Any, field: str) -> str:
    """One stored observation, written as a note writes it."""
    if field == "BP":
        return re.sub(r"[^\d/]", "", str(stored))
    number = float(stored)
    return f"{number:.1f}" if field == "Temp_celsius" else f"{number:g}"


def agrees(field: str, stored: Any, written: List[str]) -> Optional[bool]:
    """Whether any figure the note quotes is the one the record holds.

    Args:
        field: The observation.
        stored: What the record holds.
        written: Every figure the note quotes for it.

    Returns:
        Whether one of them matches, or `None` when the record holds nothing comparable.
    """
    if not written:
        return None
    if field == "BP":
        return _as_held(stored, field) in [re.sub(r"[^\d/]", "", item) for item in written]
    try:
        held = float(stored)
    except (TypeError, ValueError):
        return None
    allowed = THE_SAME_TEMPERATURE if field == "Temp_celsius" else 0.0
    return any(abs(float(item) - held) <= allowed for item in written)


def _prose_of(encounter: Dict[str, Any]) -> str:
    """Everything a visit's note says about the observations the record stores for it."""
    note = (encounter.get("note") or {}).get("note") or {}
    over_a_stay = charts_a_stay(note)
    return " ".join(states_the_visits_own_observations(str(value), over_a_stay)
                    for value in note.values() if isinstance(value, str))


def _verdicts(encounter: Dict[str, Any]) -> Dict[str, Optional[bool]]:
    """For each observation the note quotes, whether it quotes the record's own figure."""
    vitals, prose = encounter.get("vitals") or {}, _prose_of(encounter)
    return {field: agrees(field, vitals[field], _written_in(prose, field))
            for field in HOW_A_NOTE_WRITES_IT if vitals.get(field) is not None}


def contradicted(encounter: Dict[str, Any]) -> List[str]:
    """The observations whose stored figure the note never quotes."""
    return [field for field, verdict in _verdicts(encounter).items() if verdict is False]


def corroborated(encounter: Dict[str, Any]) -> bool:
    """Whether anything else the note quotes agrees with the record, so one figure simply drifted."""
    return any(verdict for verdict in _verdicts(encounter).values())


def _restated(prose: str, over_a_stay: bool, field: str, stored: Any) -> str:
    """One section with the first figure it quotes for an observation put back to the record's.

    The figure is looked for only where this section states the visit's own observations, but it is
    put back into the section as written, so a thin space or a typographic hyphen elsewhere in it
    survives untouched.
    """
    readable = states_the_visits_own_observations(prose, over_a_stay)
    if not readable:
        return prose
    folded = prose.translate(TYPOGRAPHY)
    for match in HOW_A_NOTE_WRITES_IT[field].finditer(folded):
        before = folded[max(0, match.start() - NOT_THE_PATIENT_REACHES):match.start()]
        if NOT_THE_PATIENT.search(before) or match.group(1) not in readable:
            continue
        start, end = match.span(1)
        return prose[:start] + _as_held(stored, field) + prose[end:]
    return prose


def held_to_its_observations(encounter: Dict[str, Any]) -> int:
    """Put every figure this note quotes wrongly back to the observation beside it.

    Only a note the rest of whose observations agree with the record is corrected here. Where none of
    them agree the whole line drifted, which is no longer one figure slipping, and deciding it needs
    a reader -- `settle_the_contradicted_observations.py` carries those judgements.

    Args:
        encounter: The visit, rewritten in place.

    Returns:
        How many figures were restated.
    """
    if not corroborated(encounter):
        return 0
    return restate_every_contradicted_figure(encounter)


def restate_every_contradicted_figure(encounter: Dict[str, Any]) -> int:
    """Put every figure this note quotes wrongly back to the observation beside it, unconditionally.

    Args:
        encounter: The visit, rewritten in place.

    Returns:
        How many figures were restated.
    """
    wrong = contradicted(encounter)
    if not wrong:
        return 0
    note = encounter["note"]["note"]
    over_a_stay, restated = charts_a_stay(note), 0
    for field in wrong:
        for section, value in note.items():
            if not isinstance(value, str):
                continue
            if not _written_in(states_the_visits_own_observations(value, over_a_stay), field):
                continue
            note[section] = _restated(value, over_a_stay, field, encounter["vitals"][field])
            restated += 1
            break
    return restated


def _cohorts(dry_run: bool) -> Iterator[Tuple[str, int, int]]:
    """Walk both cohorts, restating what drifted."""
    for cohort, filename in COHORT_FILES.items():
        path = DATA_DIR / filename
        emr = json.loads(path.read_text(encoding="utf-8"))
        restated, left = 0, 0
        for encounters in emr.values():
            for encounter in encounters:
                if contradicted(encounter) and not corroborated(encounter):
                    left += len(contradicted(encounter))
                restated += held_to_its_observations(encounter)
        if not dry_run:
            write(path, emr)
        yield cohort, restated, left


def main() -> None:
    """Restate every note figure the record contradicts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report = {cohort: {"restated": restated, "left for a reader": left}
              for cohort, restated, left in _cohorts(arguments.dry_run)}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
