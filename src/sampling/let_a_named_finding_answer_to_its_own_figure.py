"""Let every named finding in a note answer to the figure stated beside it.

Thirteen clauses name an abnormality and then print the measurement that denies it. A child's
`mild neutrophilic leukocytosis (WBC 7 ×10⁹/L)` against a panel band of 5-12. A `mild
hyponatraemia (Na 136 mmol/L)` against a band of 135-145. Six patients `tachycardic` at 82 to 93
beats a minute. One problem list headed `Hyperglycaemia` over a random glucose of 3.1 mmol/L,
which is the opposite finding, and over a panel that measured 6 mmol/L.

The figure is almost always the chart's. Every pulse named here is the figure the observation
chart records at the round the clause describes -- PT001337's 90 bpm is the day 2 06:00 entry, and
PT000269's 85 bpm the day 2 06:00 entry -- so it is the word that goes, not the measurement. Three
exceptions: PT000893's arrival pulse is 73 at the vitals block and at the 00:00 round, and 85
appears nowhere in the record; PT000406's admission glucose is 6 mmol/L in two panels of the same
visit, and 7.8 mmol/L at its last daily draw.

A growth rate is read the same way. Two notes state a weight gain in grams per kilogram per day,
and PT000454's 9 is suboptimal for a 33-week preterm while PT000388's 18 sits inside the 15-to-20
band such a baby is aimed at -- and 1.8 kg at birth to 4.6 kg at seven weeks is that rate written
out. So PT000454's "suboptimal growth" stands and PT000388's "slow" and "suboptimal" go, in the
two blocks that say them. Every other grams-per-kilogram-per-day figure in the corpus is a protein
intake and not a gain at all.

Four readings are refused rather than repaired, because the word is sound:

- A problem list's `Essential hypertension -- well controlled (BP 118/76 mmHg)` names a standing
  diagnosis, not today's reading. Twenty-nine lines read that way by design.
- `Modest hyperglycaemia (fasting glucose 110 mg/dL)` is correct: a fasting sample is judged
  against 100, not against the 140 a random one is.
- `Hypertension -- Vitals: BP 131/94 mmHg` is hypertensive at the diastolic, which a systolic-only
  test cannot see.
- `Borderline hypotensive (BP 100/60 mmHg)` and four more like it sit in the low-normal band,
  where the hedged word is ordinary clinical language.

Usage:
    python src/sampling/let_a_named_finding_answer_to_its_own_figure.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_a_trend_run_the_way_its_figures_do import (
    AS_THE_NOTES_SPELL_IT, A_FIGURE, BESIDE, the_visit_at)
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

_SPACED = r"[\s" + BESIDE + r" ]*"
# The table below is written in ASCII; these are the two further spellings the notes print, on top
# of the units `let_a_trend_run_the_way_its_figures_do` already knows.
AS_A_NOTE_SPELLS_IT = AS_THE_NOTES_SPELL_IT + (("--", "–"),)
A_UNIT_BESIDE_A_FIGURE = r"mg/dL|g/dL|mmol/L|umol/L|mg/L|bpm|%|x10\^9/L|uL"
A_FIGURE_BEFORE_ITS_UNIT = re.compile(
    r"(\d) (?=(?:/?(?:" + A_UNIT_BESIDE_A_FIGURE + r")|\d{3}\b))")


class AsTheWordIsJudged(NamedTuple):
    """One named finding, the measurement it is about, and the figures that would bear it out."""

    word: str
    measures: str
    unit: str
    above: Optional[float]
    below: Optional[float]
    margin: float


# A word is read as denied only when its figure misses the bound by the margin, so that a finding
# sitting on its own threshold is never called a contradiction.
THE_WORDS_A_FIGURE_CAN_DENY: Tuple[AsTheWordIsJudged, ...] = (
    AsTheWordIsJudged(r"hypo-?natr(?:ae|e)mia", r"Na\+?|sodium", "mmol/L", None, 135, 1),
    AsTheWordIsJudged(r"hyper-?natr(?:ae|e)mia", r"Na\+?|sodium", "mmol/L", 145, None, 1),
    AsTheWordIsJudged(r"hypo-?kal(?:ae|e)mia", r"K\+?|potassium", "mmol/L", None, 3.5, 0.1),
    AsTheWordIsJudged(r"hyper-?kal(?:ae|e)mia", r"K\+?|potassium", "mmol/L", 5.1, None, 0.1),
    AsTheWordIsJudged(r"leu[kc]ocytosis", r"WBC|WCC|white[\s‑-]*(?:blood[\s‑-]*)?"
                      r"cell[\s‑-]*count|white cells", "x10^9/L", 11.0, None, 0.5),
    AsTheWordIsJudged(r"leu[kc]op(?:ae|e)nia", r"WBC|WCC|white[\s‑-]*(?:blood[\s‑-]*)?"
                      r"cell[\s‑-]*count", "x10^9/L", None, 4.0, 0.2),
    AsTheWordIsJudged(r"thrombocytop(?:ae|e)nia", r"platelets?|PLT", "x10^9/L", None, 150, 10),
    AsTheWordIsJudged(r"thrombocytosis", r"platelets?|PLT", "x10^9/L", 400, None, 20),
    AsTheWordIsJudged(r"hypoglyc(?:ae|e)mia", r"glucose|RBG|CBG", "mmol/L", None, 3.9, 0.2),
    AsTheWordIsJudged(r"hypoglyc(?:ae|e)mia", r"glucose|RBG|CBG", "mg/dL", None, 70, 4),
    AsTheWordIsJudged(r"hyperglyc(?:ae|e)mia", r"glucose|RBG|CBG", "mmol/L", 7.8, None, 0.4),
    AsTheWordIsJudged(r"neutrop(?:ae|e)nia", r"neutrophils?", "x10^9/L", None, 1.5, 0.1),
    AsTheWordIsJudged(r"tachycardi[ac]", r"PR|HR|pulse|heart[\s‑-]*rate", "bpm", 100, None, 5),
    AsTheWordIsJudged(r"bradycardi[ac]", r"PR|HR|pulse|heart[\s‑-]*rate", "bpm", None, 60, 3),
)

# A blood pressure is two figures over a solidus, and either of them can bear the word out, so it
# is read on its own rather than through the table above.
A_PRESSURE_CLAIMED = re.compile(
    r"(hypo-?tensi(?:on|ve)|hyper-?tensi(?:on|ve))([^.;\d]{0,70}?)"
    r"\b(?:BP|blood[\s‑-]*pressure)\b" + _SPACED + r"(?:of|at|=|:)?" + _SPACED
    + r"(\d{2,3})/(\d{2,3})", re.I)
# Hypertension needs a systolic of 140 or a diastolic of 90; a pressure under both of these by a
# clear margin denies the word. Hypotension needs a systolic under 90 or a diastolic under 60.
A_PRESSURE_IS_DENIED_UNDER = {"hyper": (135, 85)}
A_PRESSURE_IS_DENIED_OVER = {"hypo": (110, 65)}

# A word the sentence says is gone, planned for, or denied is not claiming the finding.
A_FINDING_SPOKEN_OF_OTHERWISE = re.compile(
    r"\b(?:no evidence|no sign|ruled out|excluded|resolv\w*|resolution|settl\w*|correct\w*|"
    r"normalis\w*|normaliz\w*|no longer|improv\w*|without|absen\w*|denie\w*|free of|cleared|"
    r"recover\w*|avoid\w*|prevent\w*|risk of|watch\w*|monitor\w*|if |should|would|guard\w*)\b",
    re.I)
# The plainest denial of all is the word "no" immediately in front of the finding -- "No
# hyperglycaemia to account for it" -- and the list above does not reach it, because a sentence-wide
# search for a bare "no" would also swallow "no recent weight loss" beside a finding that is being
# claimed. So this one is read against the words directly before the finding, not the sentence.
A_FINDING_DENIED_OUTRIGHT = re.compile(r"\b(?:no|not|nil|never)\s+(?:\w+\s+){0,2}$", re.I)
# A sentence that carries a finding from one state to another states the second figure, not the
# first, so the word at its start is not being denied by the figure at its end.
A_PROGRESSION = re.compile(r"\b(?:progress\w*|from\b[^.]{0,80}\bto\b)", re.I)
# A pressure named as a standing diagnosis says nothing about today's reading, and a drug class
# named after it says nothing at all.
A_STANDING_DIAGNOSIS = re.compile(
    r"\b(?:essential|primary|chronic|known|history of|controll?ed|stable|target|unchanged|"
    r"regimen|therapy|antihypertensives?|decompensat\w*|risk factor|acceptable)\b", re.I)
# A fasting glucose is judged against 100, not against the 140 a random sample is.
A_SAMPLE_JUDGED_ANOTHER_WAY = re.compile(r"\bfasting\b", re.I)


class AsTheFindingAnswers(NamedTuple):
    """One clause whose named finding its own figure denies, and the reading the chart supports."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str
    because: str


AS_THE_FINDING_ANSWERS_TO_ITS_FIGURE: Dict[str, Tuple[AsTheFindingAnswers, ...]] = {
    "train": (
        AsTheFindingAnswers(
            "PT000491", 5, "hospital_course_narrative",
            "Electrolytes showed mild hyponatraemia (Na 136 mmol/L).",
            "Electrolytes showed a sodium at the lower limit of normal (Na 136 mmol/L).",
            "136 sits inside the panel's own 135-145 band and the series rises to 138"),
        AsTheFindingAnswers(
            "PT000320", 4, "hospital_course_narrative",
            "a mild neutrophilic leukocytosis",
            "a neutrophil predominance",
            "the infant's own band is 5-15, so a count of 10 is mid-range, and the 70 % sits at"
            " the top of 45-70"),
        AsTheFindingAnswers(
            "PT000332", 7, "hospital_course_narrative",
            "neutrophilic leukocytosis",
            "a neutrophil predominance",
            "the child's own band is 5-12, so a count of 7 is mid-range"),
        AsTheFindingAnswers(
            "PT001411", 1, "hospital_course_narrative",
            "Full blood count showed mild leukocytosis",
            "Full blood count was normal",
            "8.9 sits inside the panel's own 4.0-11.0 band and no later draw leaves it"),
        AsTheFindingAnswers(
            "PT000406", 16, "hospital_course_narrative",
            "Hyperglycaemia - Random glucose 3.1 mmol/L on admission; corrected to 7.0 mmol/L",
            "Glycaemic control -- Random glucose 6 mmol/L on admission and 7.8 mmol/L",
            "3.1 mmol/L is the opposite finding, and two panels of this visit measure 6 mmol/L on"
            " admission and 7.8 mmol/L at the last daily draw"),
        AsTheFindingAnswers(
            "PT000269", 10, "hospital_course_narrative",
            "tachycardia (PR 85 bpm) in the early morning",
            "a modest rise in pulse (PR 85 bpm) in the early morning",
            "85 bpm is the day 2 06:00 round, and no round of the stay reaches 100"),
        AsTheFindingAnswers(
            "PT000310", 15, "hospital_course_narrative",
            "and mild tachycardia (PR 82 bpm)",
            "and a pulse of 82 bpm",
            "82 bpm is the day 2 12:00 round, and the stay peaks at 85"),
        AsTheFindingAnswers(
            "PT000431", 10, "hospital_course_narrative",
            ", tachycardic (PR 90 bpm) and hypoxic",
            " and hypoxic",
            "90 bpm is the arrival round and the stay's peak; the pulse stays in the vitals block"
            " and the observation chart, where the hypoxia and the fever are borne out"),
        AsTheFindingAnswers(
            "PT000893", 2, "daily_notes",
            "tachycardia (HR 85 bpm)",
            "a pulse of 73 bpm",
            "the vitals block and the 00:00 arrival round both record 73 bpm, and 85 appears"
            " nowhere in the record"),
        AsTheFindingAnswers(
            "PT001337", 1, "hospital_course_narrative",
            "a transient tachycardia (PR 90 bpm at 06:00)",
            "a transient rise in pulse (PR 90 bpm at 06:00)",
            "90 bpm is the day 2 06:00 round and the stay's peak"),
        AsTheFindingAnswers(
            "PT001374", 2, "hospital_course_narrative",
            "tachycardic (PR 93 bpm) and mildly hypertensive (BP 120/73 mmHg) with",
            "with a pulse of 93 bpm, a blood pressure of 120/73 mmHg and",
            "both figures are the arrival round's, and neither a pulse of 93 nor a pressure of"
            " 120/73 bears its word out"),
        AsTheFindingAnswers(
            "PT000388", 4, "subjective",
            "is now 7 weeks old and has had slow weight gain",
            "is now 7 weeks old and has been gaining weight steadily",
            "18 g/kg/day is inside the 15-20 a preterm's growth is aimed at, and 1.8 kg at birth"
            " to 4.6 kg at seven weeks is the catch-up that rate describes"),
        AsTheFindingAnswers(
            "PT000388", 4, "assessment",
            "2. Suboptimal weight gain despite regular breastfeeding.",
            "2. Appropriate catch-up weight gain on regular breastfeeding.",
            "the same rate, named in the block that prints it; PT000454's 9 g/kg/day is the"
            " comparison, and that record's suboptimal growth stands"),
        AsTheFindingAnswers(
            "PT000218", 15, "hospital_course_narrative",
            "and hypertensive (BP 128/78)",
            "and normotensive (BP 128/78)",
            "128/78 is the arrival round's pressure; the tachycardia beside it at 110 bpm is the"
            " chart's and stands"),
    ),
    "eval": (),
}


def as_a_note_writes_it(written: str) -> str:
    """One ASCII-written clause respelled the way the notes print it.

    Args:
        written: The clause as a table row spells it.

    Returns:
        The clause with the notes' unit spellings, dashes and narrow no-break spaces.
    """
    respelled = A_FIGURE_BEFORE_ITS_UNIT.sub(r"\1" + BESIDE, written)
    for in_ascii, as_printed in AS_A_NOTE_SPELLS_IT:
        respelled = respelled.replace(in_ascii, as_printed)
    return respelled


def the_prose_of(event: Dict[str, Any]) -> Iterator[Tuple[str, str]]:
    """Every written field of one visit's note, with the name it is held under.

    Args:
        event: One visit.

    Yields:
        The field's name and what it says.
    """
    for field, written in ((event.get("note") or {}).get("note") or {}).items():
        if isinstance(written, str) and written:
            yield field, written


def the_sentence_around(written: str, a_word_starts_at: int) -> str:
    """The sentence a word is written in.

    Args:
        written: The field holding it.
        a_word_starts_at: Where the word begins.

    Returns:
        The sentence, cut at the stops, semicolons and line breaks either side of the word.
    """
    opens = max(written.rfind(stop, 0, a_word_starts_at) for stop in (".", ";", "\n")) + 1
    closes = [found for found in (written.find(".", a_word_starts_at),
                                 written.find("\n", a_word_starts_at)) if found != -1]
    return written[opens:min(closes) if closes else len(written)]


def the_figure_denies(figure: float, row: AsTheWordIsJudged) -> bool:
    """Whether one figure misses, by the margin, the bound its word needs.

    Args:
        figure: The measurement written beside the word.
        row: The word and the figures that would bear it out.

    Returns:
        `True` where the figure denies the word.
    """
    if row.below is not None:
        return figure >= row.below + row.margin
    return figure <= row.above - row.margin


def _the_word_is_claimed_in(sentence: str) -> bool:
    """Whether a sentence claims its finding rather than denying, hedging or recalling it."""
    return not (A_FINDING_SPOKEN_OF_OTHERWISE.search(sentence)
                or A_PROGRESSION.search(sentence)
                or A_SAMPLE_JUDGED_ANOTHER_WAY.search(sentence))


def _as_the_word_reads(row: AsTheWordIsJudged) -> re.Pattern:
    """One word and the first figure of its own measurement after it, with nothing between."""
    return re.compile(
        r"(" + row.word + r")[^.;\d]{0,70}?\b(?:" + row.measures + r")\b" + _SPACED
        + r"(?:of|at|=|:)?" + _SPACED + r"(" + A_FIGURE + r")" + _SPACED + r"([^\s,;)]*)",
        re.I)


def _the_unit_read(written: str) -> str:
    """One unit as the table spells it, whichever way the note printed it."""
    for in_ascii, as_printed in AS_A_NOTE_SPELLS_IT:
        if written == as_printed:
            return in_ascii
    return written


def the_findings_a_figure_denies(written: str) -> Iterator[Tuple[str, float, str]]:
    """Every named finding in one field that the figure beside it denies.

    Args:
        written: One written field of a note.

    Yields:
        The word as it is written, the figure beside it, and the sentence holding both.
    """
    for row in THE_WORDS_A_FIGURE_CAN_DENY:
        for found in _as_the_word_reads(row).finditer(written):
            if _the_unit_read(found.group(3)) != row.unit:
                continue
            figure = float(found.group(2).replace(",", "").replace(BESIDE, ""))
            sentence = the_sentence_around(written, found.start())
            if A_FINDING_DENIED_OUTRIGHT.search(written[:found.start()][-40:]):
                continue
            if the_figure_denies(figure, row) and _the_word_is_claimed_in(sentence):
                yield found.group(1), figure, sentence.strip()


def the_pressures_a_reading_denies(written: str) -> Iterator[Tuple[str, str, str]]:
    """Every pressure word in one field that the reading beside it denies.

    Args:
        written: One written field of a note.

    Yields:
        The word as it is written, the reading, and the sentence holding both.
    """
    for found in A_PRESSURE_CLAIMED.finditer(written):
        claim = "hypo" if found.group(1).lower().startswith("hypo") else "hyper"
        systolic, diastolic = float(found.group(3)), float(found.group(4))
        under = A_PRESSURE_IS_DENIED_UNDER.get(claim)
        over = A_PRESSURE_IS_DENIED_OVER.get(claim)
        denied = ((under is not None and systolic < under[0] and diastolic < under[1])
                  or (over is not None and systolic >= over[0] and diastolic >= over[1]))
        sentence = the_sentence_around(written, found.start())
        if denied and _the_word_is_claimed_in(sentence) and not A_STANDING_DIAGNOSIS.search(
                sentence):
            yield found.group(1), f"{found.group(3)}/{found.group(4)}", sentence.strip()


def the_finding_answered(event: Dict[str, Any], row: AsTheFindingAnswers) -> bool:
    """Make one clause's named finding answer to the figure stated beside it.

    Args:
        event: The visit holding it, corrected in place.
        row: The clause to redraw and the reading the chart supports.

    Returns:
        `True` where the field changed, `False` where the clause already reads that way.
    """
    body = ((event.get("note") or {}).get("note") or {})
    if row.field not in body:
        msg = f"{row.mrn} visit {row.at} has no {row.field}"
        raise ValueError(msg)
    was = body[row.field]
    body[row.field] = the_passage_settled(
        was, as_a_note_writes_it(row.was), as_a_note_writes_it(row.instead))
    return body[row.field] != was


def _cohort(path: Path, cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Settle one cohort's named findings, counting what changed."""
    emr = json.loads(path.read_text(encoding="utf-8"))
    answered: List[str] = []
    for row in AS_THE_FINDING_ANSWERS_TO_ITS_FIGURE[cohort]:
        event = the_visit_at(emr.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"{row.mrn} has no visit {row.at}"
            raise ValueError(msg)
        if the_finding_answered(event, row):
            answered.append(f"{row.mrn} e{row.at}")
    if not dry_run:
        write(path, emr)
    return {"a named finding answered to its own figure": len(answered), "answered": answered}


def main() -> None:
    """Let every named finding in a note answer to the figure stated beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, cohort, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
