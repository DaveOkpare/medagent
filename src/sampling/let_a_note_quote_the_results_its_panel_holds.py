"""Let a note quote the results its own panel holds, and call them what the panel's flag calls them.

A SOAP note restates the visit's panel, and many restate it wrong. Dozens of visits quote the corpus's house
"normal" set -- a haemoglobin of 13.1 or 12.4, a white count of 7.4, platelets of 265 or 240, a creatinine of 82,
a urea of 4.6 -- beside a panel that holds something else: PT000060's ninth visit reads "Hb 16.0 g/dL" over a
panel of 13.1, PT000057's thirtieth "creatinine 82 µmol/L" over a panel of 53. The worst of them call a count
normal that the panel flags: PT000419's bleeding ulcer reads "Hb 12.4 g/dL (normal)" over 9.2 g/dL, PT001015 and
PT000842 the same over 9.6 and 10. And twelve notes call a grossly abnormal renal figure normal beside its own
panel: EV000417's "Creatinine 632 µmol/L (normal); Urea 4.4 mmol/L (normal)" over a urea of 16.3 and a
filtration rate of 7, and four children's creatinines flagged high against a child's band and called normal in
prose.

The panel is the measurement, the sentence the restatement, and the panel carries a flag, a band and a
place in the timeline that the sentence does not, so the sentence moves. In the four SOAP fields
(subjective, objective, assessment and plan) and in the planned timeline's summary and highlights, a quoted
haemoglobin, white count, platelet count, creatinine or urea that no draw of the visit holds is written as the
panel holds it, in the unit the note wrote it in (a creatinine of 1.8 mg/dL over a panel of 6.3 mg/dL; 450
µmol/L over 5.1 mg/dL is the same figure and is left). The word beside it follows the flag: "(normal)" or
"(within normal range)" after a result the panel flags reads "(low)" or "(high)", and "(low)" after one it does
not flag reads "(normal)". Run live it moved 172 passages of the notes and 101 of the timelines, in about 190
visits, over three runs as the reader learned a per-litre unit and a micromole spelt `umol`.

A figure moves only where the record says which draw it restates, which is where the visit's draws of
that analyte agree to within a twentieth, and never where it is a baseline ("from 13.1"), a trend ("to
10", or a series quoted at two figures in one note), a band ("15-50/hpf"), a count in cerebrospinal fluid or a
figure in a unit the panel does not use. The course reports (`hospital_course_narrative` and `daily_notes`) are
left to `let_a_narrative_quote_the_panel_it_summarises`, which refused the same cases for the stated reasons, and
EV000148's ninth visit to `let_a_quoted_figure_be_the_one_the_record_holds`, which settled it the other way because
its panel is the figure that cannot be (a haemoglobin that rises from 11.4 to 15.3 and falls to 9.0 in a stay
that transfused nobody).

Five sentences argue from a misquotation in a way a word swap cannot mend, and are written by hand:
PT000215's seventh visit called a full blood count unremarkable at a haemoglobin of 13.8 over a panel of
10.7, PT001015's first called one normal at 12.4 over 9.6, and three assessments named an anaemia (PT000189's
13th, PT000260's 25th, PT000277's 5th) over a normal panel. A sentence the pass would move where the panel is
flagged and the sentence says "normal" elsewhere in the same breath is counted and left for a row of its own,
never moved to a figure its own words deny.

Usage:
    python src/sampling/let_a_note_quote_the_results_its_panel_holds.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.lab_values import BAND, reading
from sampling.correct_each_record import (
    HandRow, correct_each_record, rewritten_by_hand, rewritten_throughout, tallied, the_timeline_entry)

THE_SOAP_FIELDS = ("subjective", "objective", "assessment", "plan")
# Draws of one analyte agree when they are within a twentieth of each other, or this many units.
THE_SLACK_OF_A_TWENTIETH = 0.05
THE_SLACK_OF_A_SMALL_FIGURE = 0.11
THE_SLACK_OF_A_LARGE_FIGURE = 1.5
THE_LARGEST_SMALL_FIGURE = 30.0
THE_COUNT_NO_PER_LITRE_FIGURE_REACHES = 1000.0
THE_FIGURE_WORDS = r"(?:of|was|is|at|:|=|to|\(|\u2013|-)"
A_UNIT_WORD = (r"[\u202f\u00a0 ]?(?:[x\u00d7]\s?10\s?(?:\^\s?9|\u2079)\s?/\s?L"
               r"|[^\s,;)\d.]*(?:/[A-Za-z\u00b5\u03bc0-9^\u2079]+)?)")
A_NORMAL_BRACKET = re.compile(
    r"^(\s*\()(?:normal|norm|WNL|within (?:the )?(?:normal|reference)(?: (?:limits|range))?)(\))", re.I)
A_ABNORMAL_BRACKET = re.compile(r"^(\s*\()(?:low|high|raised|elevated)(\))", re.I)
A_BASELINE_OR_TREND = re.compile(r"(?:from|baseline|previous|prior|last)\W*$", re.I)
A_BAND_OR_COUNT_AFTER = re.compile(r"^\s*(?:[\u2010-\u2014\-]\d|/hpf|\s*(?:\u2192|->|to\b)|[\u202f ]?cells)")
# A visit whose haemoglobin `let_a_quoted_figure_be_the_one_the_record_holds` settled by the note, because its panel
# is the figure that cannot be (a rise from 11.4 to 15.3 and back to 9.0 in a stay that transfused nobody).
THE_VISITS_ANOTHER_PASS_SETTLED = frozenset({("EV000148", 9)})
THE_REACH_OF_A_CLAUSE_BEFORE = 80
THE_REACH_OF_A_NAMED_FINDING = 30
AN_ABNORMALITY_NAMED = re.compile(r"an[a]?emi|leuk[o]?cyt|thrombocyt|cytopeni|\blow\b|elevated|raised|\bhigh\b", re.I)
A_TEST_NAME = r"(?:full blood count|FBC|CBC|blood count|haemoglobin|renal (?:function|panel)|haematology)"
A_NORMAL_WORD = r"(?:within normal limits|within reference|normal|unremarkable)"
A_PHRASE_THAT_CALLS_A_FIGURE_NORMAL = (
    re.compile(rf"{A_NORMAL_WORD}[^.;:()]{{0,40}}\([^)]*$", re.I),
    re.compile(rf"(?:normal|unremarkable)\s+{A_TEST_NAME}[^.;:]{{0,30}}$", re.I),
    re.compile(rf"{A_TEST_NAME}\s+(?:was |is )?{A_NORMAL_WORD}[^.;:]{{0,30}}$", re.I))


class Analyte(NamedTuple):
    """One analyte: how a note names it, how a panel names it, the units it is written in."""

    key: str
    in_a_note: "re.Pattern[str]"
    in_a_panel: "re.Pattern[str]"
    units: Tuple[str, ...]
    per_litre: bool = False


ANALYTES = (
    Analyte("haemoglobin", re.compile(r"\b(?:Hb|Hgb|H(?:a)?emoglobin)\b", re.I),
            re.compile(r"^(?:hb|hgb|h[a]?emoglobin|complete blood count - h[a]?emoglobin)$", re.I), ("g/dl",)),
    Analyte("white count", re.compile(r"\b(?:WBC|WCC|white[ \u2011-](?:blood )?cell(?: count)?s?)\b", re.I),
            re.compile(r"^(?:wbc|wcc|white blood cell count|white cell count)$", re.I),
            ("x10^9/l", "x10\u2079/l"), True),
    Analyte("platelets", re.compile(r"\b(?:platelets?(?: count)?|Plt)\b", re.I),
            re.compile(r"^(?:platelets?|plt|platelet count)$", re.I), ("x10^9/l", "x10\u2079/l"), True),
    Analyte("creatinine", re.compile(r"\b(?:serum creatinine|creatinine)\b", re.I),
            re.compile(r"^(?:serum )?creatinine$", re.I), ("\u00b5mol/l", "mg/dl")),
    Analyte("urea", re.compile(r"\b(?:urea|BUN)\b", re.I),
            re.compile(r"^(?:serum )?(?:urea|bun|blood urea(?: nitrogen)?(?: \(bun\))?)$", re.I),
            ("mmol/l", "mg/dl")))
MICROMOLES_PER_MILLIGRAM_PER_DECILITRE = 88.4


class Reading(NamedTuple):
    """One draw of an analyte in a panel."""

    value: float
    unit: str
    text: str
    flagged: bool
    band: str


def _unit_of(written: str) -> str:
    """A unit as the corpus writes it, in lower case with no spacing and one micro sign."""
    settled = re.sub(r"[\u202f\u00a0 ]", "", written).lower().replace("\u03bc", "\u00b5")
    return settled.replace("\u00d7", "x").replace("umol", "\u00b5mol")


def _unit_after_the_figure(written: str) -> str:
    return _unit_of(re.sub(r"^[\d.,\s\u202f]+", "", written))


def the_readings_of(visit: Dict[str, Any], analyte: Analyte) -> List[Reading]:
    """Every draw of one analyte in a visit's panels.

    Args:
        visit: One visit.
        analyte: The analyte.

    Returns:
        The draws, in the order the panels hold them, with the figure and the unit each was written in.
    """
    found = []
    for panel in visit.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            figure = reading(metric.get("observed_value"))
            if analyte.in_a_panel.match(str(metric.get("name")).strip()) and figure is not None:
                found.append(Reading(figure, _unit_after_the_figure(str(metric["observed_value"])),
                                     str(metric["observed_value"]), bool(metric.get("is_abnormal")),
                                     str(metric.get("reference_range"))))
    return found


def _in_unit(value: float, was: str, now: str) -> Optional[float]:
    """A figure written in another unit of the same measure, or `None` where the units differ."""
    if was == now:
        return value
    if was == "mg/dl" and now == "\u00b5mol/l":
        return value * MICROMOLES_PER_MILLIGRAM_PER_DECILITRE
    if now == "mg/dl" and was == "\u00b5mol/l":
        return value / MICROMOLES_PER_MILLIGRAM_PER_DECILITRE
    return None


def _agree(figure: float, other: float) -> bool:
    slack = max(THE_SLACK_OF_A_TWENTIETH * abs(other),
                THE_SLACK_OF_A_SMALL_FIGURE if other < THE_LARGEST_SMALL_FIGURE else THE_SLACK_OF_A_LARGE_FIGURE)
    return abs(figure - other) <= slack


def the_one_draw(readings: List[Reading]) -> Optional[Reading]:
    """The draw a note restates, where the visit's draws are all one figure.

    Args:
        readings: Every draw of one analyte in the visit.

    Returns:
        The first, or `None` where there is none or the draws differ.
    """
    if not readings:
        return None
    first = readings[0]
    for other in readings[1:]:
        converted = _in_unit(other.value, other.unit, first.unit)
        if converted is None or not _agree(converted, first.value):
            return None
    return first


def the_direction_of(draw: Reading) -> str:
    """Which side of its own band a draw sits on.

    Args:
        draw: One draw of an analyte.

    Returns:
        `normal` where the panel does not flag it, otherwise `low` or `high`.
    """
    if not draw.flagged:
        return "normal"
    band = BAND.match(draw.band)
    return "low" if band and draw.value < float(band.group(1)) else "high"


class Mention(NamedTuple):
    """One figure a passage quotes for an analyte: where it sits, and where its unit ends."""

    figure: float
    unit: str
    start: int
    end: int
    unit_end: int


def the_mentions_of(passage: str, analyte: Analyte) -> List[Mention]:
    """Every figure a passage quotes for one analyte as a result of the visit.

    Args:
        passage: One passage of a note.
        analyte: The analyte.

    Returns:
        The mentions, leaving out a baseline, a trend, a band, a count of cells in a fluid and a figure
        in a unit the analyte is not written in.
    """
    found = []
    for named in analyte.in_a_note.finditer(passage):
        figure = re.match(rf"(?P<sep>(?:\s*{THE_FIGURE_WORDS}\s*){{0,2}}[\u202f\u00a0 ]?)(?P<fig>\d+(?:\.\d+)?)"
                          rf"(?P<unit>{A_UNIT_WORD})?", passage[named.end():named.end() + 40])
        if not figure:
            continue
        start, stop = named.end() + figure.start("fig"), named.end() + figure.end("fig")
        unit, value = _unit_of(figure.group("unit") or ""), float(figure.group("fig"))
        if A_BASELINE_OR_TREND.search(passage[max(0, named.start() - 14):named.start()]) \
                or A_BAND_OR_COUNT_AFTER.match(passage[stop:stop + 12]) \
                or (analyte.per_litre and value >= THE_COUNT_NO_PER_LITRE_FIGURE_REACHES) \
                or not any(unit.startswith(allowed) for allowed in analyte.units):
            continue
        found.append(Mention(value, unit, start, stop, named.end() + figure.end("unit") if figure.group("unit") else stop))
    return found


def _written_like_the_note(draw: Reading, unit: str) -> Optional[str]:
    """A draw's figure written in the unit a note used, or `None` where the units cannot be compared."""
    value = _in_unit(draw.value, draw.unit, unit)
    if value is None:
        return None
    if unit == "\u00b5mol/l":
        return f"{value:.0f}"
    figure = re.match(r"^[\d.]+", draw.text.replace(",", ""))
    return figure.group(0) if figure and draw.unit == unit else f"{value:.1f}"


def _the_figure_is_called_normal(passage: str, start: int) -> bool:
    """Whether the words leading up to a figure call it, or the count it belongs to, normal.

    A "normal" elsewhere in the same breath belongs to another result ("potassium 3.3 (low), chloride
    100 (normal), urea 40"), so the figure has to sit inside a bracket a normal word opened, follow a
    normal word that names its test, or follow the test and then the word.

    Args:
        passage: The passage.
        start: Where the figure begins.

    Returns:
        `True` where the words say this figure is normal.
    """
    clause = passage[max(0, start - THE_REACH_OF_A_CLAUSE_BEFORE):start]
    clause = clause[max(clause.rfind(". "), clause.rfind("\n"), clause.rfind("; ")) + 1:]
    return any(pattern.search(clause) for pattern in A_PHRASE_THAT_CALLS_A_FIGURE_NORMAL)


def _the_figure_is_called_abnormal(passage: str, start: int) -> bool:
    """Whether the words just before a figure name the result a disease, as in "anaemia (Hb 9.4".

    Args:
        passage: The passage.
        start: Where the figure begins.

    Returns:
        `True` where an abnormality is named in the few words before the figure.
    """
    phrase = re.split(r"[,;)]\s*", passage[max(0, start - THE_REACH_OF_A_NAMED_FINDING):start])[-1]
    return bool(AN_ABNORMALITY_NAMED.search(phrase))


def _the_word_beside(passage: str, mention: Mention, direction: str) -> Optional[Tuple[int, int, str]]:
    """The bracketed word after a result, and what the panel's flag calls it instead.

    Args:
        passage: The passage.
        mention: The result.
        direction: What the panel calls the result: `normal`, `low` or `high`.

    Returns:
        Where the bracket's inner word starts and ends and what it becomes, or `None` where the
        bracket is absent or already says it.
    """
    wrong = A_NORMAL_BRACKET if direction != "normal" else A_ABNORMAL_BRACKET
    bracket = wrong.match(passage[mention.unit_end:mention.unit_end + 30])
    if bracket is None:
        return None
    start = mention.unit_end + bracket.end(1)
    return start, mention.unit_end + bracket.start(2), direction


def _the_mention_restated(passage: str, mention: Mention, draw: Reading, left: List[int]) -> str:
    """One mention written as the panel holds it, with the word beside it following the flag."""
    now = _written_like_the_note(draw, mention.unit)
    if now is None:
        return passage
    direction = the_direction_of(draw)
    word = _the_word_beside(passage, mention, direction)
    moves = not _agree(mention.figure, float(now))
    argued = _the_figure_is_called_normal(passage, mention.start) if direction != "normal" \
        else _the_figure_is_called_abnormal(passage, mention.start)
    if word is None and moves and argued:
        left.append(1)
        return passage
    if word:
        passage = passage[:word[0]] + word[2] + passage[word[1]:]
    return passage[:mention.start] + now + passage[mention.end:] if moves else passage


def the_passage_quoting_the_panel(passage: str, draws: Dict[str, Reading], left: List[int]) -> str:
    """One passage with every misquoted result written as the panel holds it.

    Args:
        passage: One passage of a SOAP note.
        draws: The one draw of each analyte the visit's panels hold, by analyte.
        left: Counted into, one for each mention left because its clause argues the figure.

    Returns:
        The passage, restated.
    """
    for analyte in ANALYTES:
        draw = draws.get(analyte.key)
        for mention in reversed(the_mentions_of(passage, analyte) if draw else []):
            passage = _the_mention_restated(passage, mention, draw, left)
    return passage


# Sentences that argue from a misquotation in a way a word swap cannot mend, by record and visit: what
# the sentence said, and what it says of the figure the panel holds. Spaces match every space the
# corpus writes, and a hyphen the non-breaking one.
HAND_ROWS: Tuple[HandRow, ...] = (
    ("PT000215", 7, "Full blood count was unremarkable with haemoglobin 13.8",
     "Full blood count showed a mildly low haemoglobin of 13.8"),
    ("PT001015", 1, "full blood count normal (Hb 12.4 g/dL,",
     "full blood count showed a low haemoglobin (Hb 12.4 g/dL,"),
    ("PT000189", 13, "Mild anaemia (Hb 9.4 g/dL) likely malaria-related.",
     "Haemoglobin 12.6 g/dL, no anaemia."),
    ("PT000260", 25, "Mild anaemia (Hb 11.5 g/dL).", "Haemoglobin 14.4 g/dL, no anaemia."),
    ("PT000277", 5, "Anaemia (Hb 8.9 g/dL) consistent with iron-deficiency.",
     "Haemoglobin 11.8 g/dL, no anaemia."))


def the_hand_rows_applied(visit: Dict[str, Any]) -> int:
    """Rewrite the sentences no word swap can mend, in place.

    Args:
        visit: One visit, corrected in place.

    Returns:
        How many sentences changed.
    """
    return rewritten_by_hand({}, visit, HAND_ROWS)


def _the_analytes_quoted_once(note: Dict[str, Any]) -> List[str]:
    """The analytes whose figure the SOAP fields quote as one figure, wherever they quote it.

    A haemoglobin quoted as 12.0 and then as 11.6 is a series charted through a stay, which one draw of
    a panel does not restate.

    Args:
        note: The note's fields.

    Returns:
        The keys of the analytes quoted as no more than one distinct figure.
    """
    quoted = {analyte.key: {mention.figure for field in THE_SOAP_FIELDS if isinstance(note.get(field), str)
                            for mention in the_mentions_of(note[field], analyte)}
              for analyte in ANALYTES}
    return [key for key, figures in quoted.items() if len(figures) <= 1]


def the_visit_settled(visit: Dict[str, Any], entry: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    """Restate each SOAP field of one visit, and its planned-timeline entry, against its panel, in place.

    Args:
        visit: One visit, corrected in place.
        entry: The visit's planned-timeline entry, whose summary and highlights quote the same figures.

    Returns:
        How many passages changed, how many sentences were written by hand and how many mentions left.
    """
    note = (visit.get("note") or {}).get("note")
    metadata = visit.get("metadata") or {}
    if not isinstance(note, dict) or (metadata.get("mrn_no"), metadata.get("event_index")) in THE_VISITS_ANOTHER_PASS_SETTLED:
        return {}
    by_hand = the_hand_rows_applied(visit)
    steady = _the_analytes_quoted_once(note)
    draws = {analyte.key: draw for analyte in ANALYTES if analyte.key in steady
             for draw in [the_one_draw(the_readings_of(visit, analyte))] if draw}
    left: List[int] = []
    changed = 0
    for field in THE_SOAP_FIELDS:
        if isinstance(note.get(field), str):
            settled = the_passage_quoting_the_panel(note[field], draws, left)
            changed += settled != note[field]
            note[field] = settled
    if entry:
        changed += rewritten_throughout(entry, lambda passage: the_passage_quoting_the_panel(passage, draws, []))
    return {"passages restated against their panel": changed, "sentences written by hand": by_hand,
            "mentions left for a hand row": len(left)}


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Restate the SOAP notes of one record against their panels.

    Args:
        patient: The patient, whose timeline quotes the same figures.
        visits: The patient's visits, corrected in place.

    Returns:
        How many passages changed, and how many mentions were left.
    """
    return tallied(*(the_visit_settled(visit, the_timeline_entry(patient, visit)) for visit in visits))


def main() -> None:
    """Let a note quote the results its panel holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
