"""Let a repeated figure be a separate reading.

A chronic patient's HbA1c, a retinol, a vitamin D or a troponin is measured again at each visit, and
the corpus holds 158 patient-panels whose numeric result is written identically at three or more draws:
an HbA1c of 7.2% at three visits two years apart, a retinol of 0.5 umol/L at four, an ASO titre of 420
IU/mL at four. Nobody's measurement lands on one figure that often. `standardize_emr` has a sweep for
this and it is held back, because applying that file wholesale rewrites four hundred settled corrections
to change twenty-nine panels; this pass does the one thing.

The first draw stays. Each later draw is the first one moved by a deterministic few per cent, the
step set by the patient and the metric so a second run finds the same figure. A move is kept only where it
changes nothing a clinician reads off the result:

- the result is still in or out of the range written beside it, the way the first draw was, and the
  abnormal flag, which is never touched, is still true;
- the number keeps its unit, its places and its thousands separators; a figure that is too coarse to
  move by a few per cent (0.5 at one place) moves one place, and not at all where that crosses its range;
- a series charted by the day of a stay is left alone, since a plateau (a glucose that has settled at 81
  for three readings) is what a stable patient's chart reads like;
- a panel whose figures are worked out from one another (eGFR from the creatinine, an INR from the
  prothrombin time, a blood gas, iron studies) is left alone, since moving one figure and not the other
  would make the sum wrong.

The figure the draw carried is quoted in its own visit's note and in its timeline entry, and the quote
follows the result: each is rewritten where the figure stands beside its unit, and the draw is left alone
when a quote cannot be told from another number, when two draws share one visit and the visit quotes the
figure, or when a chat brief, past-session summary or session seed quotes it, since those are not
attributable to one draw. A qualitative result is never moved: a negative malaria test reads negative at
every draw.

Usage:
    python src/sampling/let_a_repeated_figure_be_a_separate_reading.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.lab_values import outside_range

DATA_DIR = ROOT / "data"
COHORTS = {"train": ("emr.json", "patients.json", "session_seeds.json", "segment_details.json",
                     "past_session_summaries.json"),
           "eval": ("emr_eval.json", "patient_eval.json", "session_seeds_eval.json", "segment_details_eval.json",
                    "past_session_summaries_eval.json")}
DRAWS_THAT_MAKE_A_COPY = 3
THE_MOVE = 0.06
STEPS_EACH_WAY = 21
A_RESULT = re.compile(r"^(\s*)(\d[\d,]*(?:\.\d+)?)(\s*(?:[^\d,.].*)?)$")
# `1:320` is a titre and `120/80` a pressure: two numbers that are one result, so neither is moved alone.
A_RATIO_TAIL = re.compile(r"[:/]\s*\d")
PANELS_WORKED_OUT_FROM_EACH_OTHER = re.compile(r"renal|electrolyte|coagulation|gas|iron stud", re.I)


class AMove(NamedTuple):
    """One metric of one later draw, and the figure it is given.

    Attributes:
        name: The metric.
        was: The result as written.
        becomes: The result it is moved to.
    """

    name: str
    was: str
    becomes: str


def _step_of(key: str) -> float:
    """A reproducible step in [-1, 1], different for every key."""
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16)
    return (digest % (2 * STEPS_EACH_WAY + 1) - STEPS_EACH_WAY) / (STEPS_EACH_WAY - 1)


def _written_as(figure: float, places: int, with_commas: bool) -> str:
    """A figure at the places and separators the original used."""
    return f"{figure:,.{places}f}" if with_commas else f"{figure:.{places}f}"


def moved_result(written: str, key: str, reference_range: str) -> Optional[str]:
    """One result moved by a few per cent, or `None` where no move is safe.

    Args:
        written: The result as recorded, such as `7.2 %` or `8,420 pg/mL`.
        key: What makes the move this draw's own.
        reference_range: The range recorded beside it.

    Returns:
        The new result, on the same side of its range as the first, or `None` for a result that is not
        a plain number or has no neighbour that keeps its side.
    """
    match = A_RESULT.match(str(written))
    if not match or A_RATIO_TAIL.match(match.group(3).lstrip()):
        return None
    lead, number, tail = match.groups()
    places = len(number.split(".")[1]) if "." in number else 0
    original, with_commas = float(number.replace(",", "")), "," in number
    step = _step_of(key) or 1.0
    smallest = 10.0 ** -places
    for candidate in (round(original * (1 + THE_MOVE * step), places), original + smallest * (1 if step > 0 else -1),
                      original - smallest * (1 if step > 0 else -1)):
        if candidate > 0 and abs(candidate - original) >= smallest / 2 and not _crosses(
                written, f"{lead}{_written_as(candidate, places, with_commas)}{tail}", reference_range):
            return f"{lead}{_written_as(candidate, places, with_commas)}{tail}"
    return None


def _crosses(before: str, after: str, reference_range: str) -> bool:
    """Whether a move takes a result across its range's edge, where the two can be compared."""
    return outside_range(before, reference_range) != outside_range(after, reference_range)


def _the_strings_of(node: Any) -> List[str]:
    """Every string under a node."""
    if isinstance(node, str):
        return [node]
    children = node.values() if isinstance(node, dict) else node if isinstance(node, list) else ()
    return [text for child in children for text in _the_strings_of(child)]


def _the_figure_of(written: str) -> Tuple[str, str]:
    """The number of a result and the unit that follows it."""
    match = A_RESULT.match(written)
    return (match.group(2), match.group(3).strip()) if match else ("", "")


def _quote_pattern(figure: str, unit: str) -> re.Pattern:
    """A figure standing beside its own unit, where it cannot be part of a longer number."""
    beside = rf"(?=\s?{re.escape(unit.split()[0])})" if unit else ""
    return re.compile(rf"(?<![\d.,]){re.escape(figure)}(?![\d]|[.,]\d){beside}")


def _bare_figure(figure: str) -> re.Pattern:
    """A figure wherever it stands, which is how an unattributable quote is found."""
    return re.compile(rf"(?<![\d.,]){re.escape(figure)}(?![\d]|[.,]\d)")


def _rewritten(node: Any, was: Tuple[str, str], becomes: str) -> Any:
    """A node with one figure restated everywhere it stands beside its unit."""
    pattern = _quote_pattern(*was)
    if isinstance(node, str):
        return pattern.sub(becomes, node)
    if isinstance(node, dict):
        return {key: _rewritten(child, was, becomes) for key, child in node.items()}
    if isinstance(node, list):
        return [_rewritten(child, was, becomes) for child in node]
    return node


def _can_follow(prose: List[str], was: Tuple[str, str]) -> bool:
    """Whether every place the figure stands in some prose is one that can be restated."""
    bare, beside = _bare_figure(was[0]), _quote_pattern(*was)
    return all(len(bare.findall(text)) == len(beside.findall(text)) for text in prose)


class Draw(NamedTuple):
    """One later draw of a repeated panel.

    Attributes:
        event: The visit that holds it.
        panel: The recorded panel.
        position: Its place among the draws, from 1 (the first draw is 0 and stays).
    """

    event: Dict[str, Any]
    panel: Dict[str, Any]
    position: int


def holds_a_number(panel: Dict[str, Any]) -> bool:
    """Whether a panel has a result written as a plain number, which a qualitative panel has not."""
    return any(_is_plain(metric)
               for metric in panel.get("metrics") or [])


def _is_plain(metric: Dict[str, Any]) -> bool:
    """Whether a metric's result is one number with a unit and no ratio."""
    match = A_RESULT.match(str(metric.get("observed_value")))
    return bool(match) and not A_RATIO_TAIL.match(match.group(3).lstrip())


def repeated_draws(events: List[Dict[str, Any]]) -> List[List[Draw]]:
    """The groups of three or more draws of one panel whose figures are identical.

    Args:
        events: One patient's visits.

    Returns:
        Each group in visit order, the first draw at position 0, which is never moved.
    """
    grouped: Dict[Tuple, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)
    for event in sorted(events, key=lambda visit: visit["metadata"]["event_index"]):
        for panel in event.get("lab_results") or []:
            names = tuple(metric.get("name") for metric in panel.get("metrics") or [])
            grouped[(panel.get("panel_name"), names)].append((event, panel))
    groups = []
    for copies in grouped.values():
        written = {json.dumps([(m.get("name"), m.get("observed_value"), m.get("is_abnormal"))
                               for m in panel["metrics"]]) for _, panel in copies}
        if len(copies) >= DRAWS_THAT_MAKE_A_COPY and len(written) == 1:
            groups.append([Draw(event, panel, place) for place, (event, panel) in enumerate(copies)])
    return groups


def _the_moves_of(draw: Draw, mrn: str) -> List[AMove]:
    """What each numeric metric of a draw moves to; the metric is left out where no safe move exists."""
    moves = []
    for metric in draw.panel["metrics"]:
        figure = str(metric.get("observed_value"))
        moved = moved_result(figure, f"{mrn}|{draw.panel.get('panel_name')}|{draw.position}|{metric.get('name')}",
                             str(metric.get("reference_range")))
        if moved:
            moves.append(AMove(metric["name"], figure, moved))
    return moves


class Prose(NamedTuple):
    """Everywhere a patient's figures are quoted that this pass may restate, and where it may not.

    Attributes:
        elsewhere: Text that quotes a figure but belongs to no single draw: briefs, summaries, seeds.
        timeline: The patient's expected event timeline, restated with the notes.
    """

    elsewhere: List[str]
    timeline: List[Dict[str, Any]]


def _the_draw_can_move(draw: Draw, moves: List[AMove], group: List[Draw], prose: Prose) -> bool:
    """Whether every quote of a draw's figures can follow it."""
    figures = [_the_figure_of(move.was) for move in moves]
    own_prose = _the_strings_of(draw.event["note"]) + _the_strings_of(
        [item for item in prose.timeline if item.get("event_index") == draw.event["metadata"]["event_index"]])
    quoted = [any(_bare_figure(figure).search(text) for text in own_prose) for figure, _ in figures]
    shares_a_visit = sum(other.event is draw.event for other in group) > 1
    elsewhere = any(_bare_figure(figure).search(text) for figure, _ in figures for text in prose.elsewhere)
    ambiguous = any(not _can_follow(own_prose, figure) for figure in figures)
    return bool(moves) and not elsewhere and not ambiguous and not (shares_a_visit and any(quoted))


def _applied(draw: Draw, moves: List[AMove], prose: Prose) -> None:
    """Write a draw's moved figures into its panel, and restate them in its visit's note and timeline."""
    index = draw.event["metadata"]["event_index"]
    for move in moves:
        for metric in draw.panel["metrics"]:
            if metric["name"] == move.name:
                metric["observed_value"] = move.becomes
        was = _the_figure_of(move.was)
        draw.event["note"] = _rewritten(draw.event["note"], was, _the_figure_of(move.becomes)[0])
        for position, item in enumerate(prose.timeline):
            if item.get("event_index") == index:
                prose.timeline[position] = _rewritten(item, was, _the_figure_of(move.becomes)[0])


def vary_patient(mrn: str, events: List[Dict[str, Any]], prose: Prose) -> Counter:
    """Move the repeated figures of one patient, in place.

    Args:
        mrn: The patient's record number.
        events: The patient's visits, corrected in place.
        prose: The prose the figures are quoted in, whose timeline is corrected in place.

    Returns:
        How many draws were moved, and how many were left, by reason.
    """
    counts: Counter = Counter()
    for group in repeated_draws(events):
        if not holds_a_number(group[0].panel):
            continue
        if any(draw.panel.get("day") for draw in group):
            counts["left: a series charted by the day of the stay"] += len(group) - 1
            continue
        if PANELS_WORKED_OUT_FROM_EACH_OTHER.search(str(group[0].panel.get("panel_name"))):
            counts["left: its figures are worked out from one another"] += len(group) - 1
            continue
        for draw in group[1:]:
            moves = _the_moves_of(draw, mrn)
            if not moves:
                counts["left: no move keeps it on its side of its range"] += 1
            elif _the_draw_can_move(draw, moves, group, prose):
                _applied(draw, moves, prose)
                counts["moved"] += 1
            else:
                counts["left: its figure is quoted where it cannot be restated"] += 1
    return counts


def _elsewhere_of(mrn: str, stores: List[Dict[str, Any]]) -> List[str]:
    """The briefs, summaries and seeds that hold a patient's figures."""
    return [text for store in stores for text in _the_strings_of(store.get(mrn) or {})]


def _the_cohort(cohort: str, dry_run: bool) -> Counter:
    """Vary the repeated figures of one cohort."""
    emr_file, patient_file, *stores_files = COHORTS[cohort]
    emr, patients = read(DATA_DIR / emr_file), read(DATA_DIR / patient_file)
    stores = [read(DATA_DIR / name) for name in stores_files if (DATA_DIR / name).exists()]
    counts: Counter = Counter()
    for patient in patients:
        mrn = patient["mrn_no"]
        counts += vary_patient(mrn, emr.get(mrn) or [],
                               Prose(_elsewhere_of(mrn, stores), patient["expected_event_timeline"]))
    if counts["moved"] and not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patient_file, patients)
    return counts


def main() -> None:
    """Let each repeated figure be a separate reading."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: dict(_the_cohort(cohort, arguments.dry_run)) for cohort in COHORTS}, indent=1))


if __name__ == "__main__":
    main()
