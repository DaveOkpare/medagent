"""Let every trend in a hospital course run the way its own two figures do.

Twenty-three clauses in the discharge narratives state a direction and then state two figures that
go the other way. `Serum creatinine fell from 23 µmol/L to 37 µmol/L`. `Platelets declined
modestly from 150 ×10⁹/L (Day 1) to 192 ×10⁹/L (Day 5)`. `CRP fell from 6 mg/L (day 1) to
80 mg/L`. The sentence refutes itself, so a reader cannot tell which half to believe and no
amount of context resolves it.

Each one is settled by the visit's own serial panels, which carry their place in the stay in their
indication -- baseline, daily monitoring, pre-discharge -- and so say what the analyte actually
did. Three readings come out of that comparison:

- The figures are the chart's and only the word is wrong. PT000004's platelets really are 150 on
  admission and 192 at discharge, so they rose.
- The direction is right and a figure was never drawn. PT000426's CRP fell, but from 293 mg/L to
  67 mg/L, not from 40 mg/L to 60 mg/L; the 40 and the 60 are in no panel of that admission.
- Neither: the analyte did not move at all. PT001375's creatinine is 0.24 mg/dL at every one of
  five draws, so it neither fell nor rose, and the clause says so.

Nothing is invented. Every figure written here is read from a panel of the same visit, and where
a visit measured no such thing -- EV000187's urine output -- the unsupported second figure goes
rather than a new one arriving to replace it. One repair follows through: PT000393's creatinine is
stated twice, and correcting the Day 2 clause leaves the Day 3 line to be corrected with it.

A word can also be denied by a scale rather than by a direction. "His early warning score improved
from 2 to 3" states both of its figures and still cannot be read against them without knowing
which way the scale runs: a rising early warning score is a worsening patient, as a rising pain
score, CURB-65 or qSOFA is, while a rising Glasgow coma score or saturation is a recovering one.
Forty-two clauses in the two cohorts name a scale and both of its figures, and one of them moves
against the word beside it -- PT000210's, whose own observation chart records 2, 2, 2 and then 3
through the first twenty-four hours, beside a sentence that notes the modest rise in blood
pressure in the same breath.

Two refusals earn their place. A clause has to be read inside its own commas, or "SpO2 improved to
95 % and RR fell to 18" reads as ninety-five falling to eighteen, which is twenty-two clauses of
these forty-two. And a saturation measured on different oxygen is not two readings of one scale:
"SpO2 improved from 97 % on supplemental O2 to 96 % on room air" is a patient who no longer needs
the oxygen, and says so.

Usage:
    python src/sampling/let_a_trend_run_the_way_its_figures_do.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

THE_COURSE_OF_THE_STAY = "hospital_course_narrative"
# The narrow no-break space the notes write between a figure and its unit, and between a figure's
# thousands. It is content, not layout, so a replacement has to carry it where the note does.
BESIDE = " "
# The table below is written in ASCII so that a row can be read beside the clause it repairs.
# These are the spellings the notes print instead.
AS_THE_NOTES_SPELL_IT = (("umol/L", "µmol/L"), ("x10^9/L", "×10⁹/L"),
                         ("uL", "µL"))
A_UNIT_THE_NOTES_WRITE = r"mg/dL|g/dL|mmol/L|umol/L|mg/L|kg|mL|U/L|x10\^9/L|uL|h\b"
A_FIGURE_BEFORE_ITS_UNIT = re.compile(
    r"(\d) (?=(?:/?(?:" + A_UNIT_THE_NOTES_WRITE + r")|\d{3}\b))")


class AsTheTrendIsRedrawn(NamedTuple):
    """One clause whose direction its own figures deny, and the reading its panels support."""

    mrn: str
    at: int
    was: str
    instead: str
    because: str


AS_THE_TREND_IS_REDRAWN: Dict[str, Tuple[AsTheTrendIsRedrawn, ...]] = {
    "train": (
        AsTheTrendIsRedrawn(
            "PT000004", 19,
            "Platelets declined modestly from",
            "Platelets rose modestly from",
            "the baseline and monitoring draws are 150 and 192, so the count rose"),
        AsTheTrendIsRedrawn(
            "PT000080", 4,
            "Serum creatinine fell from 23 umol/L to 37 umol/L indicating improving renal"
            " perfusion.",
            "Serum creatinine rose from 23 umol/L to 37 umol/L, remaining well within the normal"
            " range for age.",
            "the day 2 draw is 37 against a baseline of 23, and both are far under 90"),
        AsTheTrendIsRedrawn(
            "PT000092", 7,
            "his INR fell from 1.2 to 1.3",
            "his INR rose slightly from 1.2 to 1.6",
            "the day 2 coagulation screen reads 1.6, which the Day 2 entry states"),
        AsTheTrendIsRedrawn(
            "PT000098", 22,
            "creatinine fell from 0.6 mg/dL to 1.1 mg/dL",
            "creatinine rose from 0.6 mg/dL to 1.1 mg/dL, remaining within the reference range",
            "both figures are drawn in this visit and 1.1 is the later of the two"),
        AsTheTrendIsRedrawn(
            "PT000210", 18,
            "early warning score improved from 2 to 3 despite a modest rise in blood pressure",
            "early warning score rose from 2 to 3 with a modest rise in blood pressure",
            "a score where a higher figure is a worse patient, called an improvement as it rose"),
        AsTheTrendIsRedrawn(
            "PT000266", 9,
            "Daily weight fell from 76.7 kg to 77.6 kg",
            "Daily weight rose slightly from 76.7 kg to 77.6 kg",
            "76.7 kg is the admission weight, so 77.6 kg is a gain"),
        AsTheTrendIsRedrawn(
            "PT000269", 11,
            "a gradual decline in creatinine from 0.6 mg/dL to 0.84 mg/dL",
            "creatinine steady between 0.60 mg/dL and 0.64 mg/dL",
            "the five daily draws run 0.6, 0.64, 0.62, 0.60, 0.62 and never reach 0.84"),
        AsTheTrendIsRedrawn(
            "PT000411", 13,
            "White cell count dropped from 11.5 x10^9/L to 12.0 x10^9/L",
            "White cell count rose from 11.5 x10^9/L to 14.4 x10^9/L",
            "the first trend draw is 14.4 against a baseline of 11.5; 12.0 is in no panel"),
        AsTheTrendIsRedrawn(
            "PT000411", 13,
            "CRP fell from 267 mg/L to 80 mg/L at 48 h",
            "CRP fell from 267 mg/L to 74 mg/L at 48 h",
            "the 48-hour CRP trend draw reads 74"),
        AsTheTrendIsRedrawn(
            "PT000290", 6,
            "with creatinine falling from 0.88 mg/dL to 1.0 mg/dL",
            "with creatinine steady at 0.9 mg/dL",
            "two monitoring draws read 0.9 and the Day 3 entry states 0.88"),
        AsTheTrendIsRedrawn(
            "PT000393", 1,
            "with creatinine falling from 0.6 mg/dL to 0.95 mg/dL, reflecting improving renal"
            " perfusion",
            "with creatinine steady at 0.60 mg/dL, reflecting preserved renal perfusion",
            "all five draws read 0.60, so no fall was measured"),
        AsTheTrendIsRedrawn(
            "PT000393", 1,
            "Creat 0.90 mg/dL",
            "Creat 0.60 mg/dL",
            "the Day 3 line states the same creatinine the Day 2 clause does"),
        AsTheTrendIsRedrawn(
            # Her admission sits at visit 2 since the follow-up dated before it was put after it.
            "PT000426", 2,
            "CRP fell from 40 mg/L on day 1 to 60 mg/L",
            "CRP fell from 293 mg/L on day 1 to 67 mg/L",
            "the baseline and 48-hour CRP draws are 293 and 67"),
        AsTheTrendIsRedrawn(
            "PT000792", 1,
            "haemoglobin rising from 10.4 g/dL on admission to 8.8 g/dL at discharge",
            "haemoglobin rising from 9.7 g/dL on admission to 10.1 g/dL at discharge",
            "the admission and pre-discharge counts are 9.7 and 10.1"),
        AsTheTrendIsRedrawn(
            "PT000800", 1,
            "a gradual fall in creatinine from 53.2 umol/L on admission to 63 umol/L on discharge",
            "a gradual fall in creatinine from 71 umol/L on admission to 63 umol/L on discharge",
            "the baseline draw is 71 and the pre-discharge check 63"),
        AsTheTrendIsRedrawn(
            "PT000853", 1,
            "CRP fell from 6 mg/L (day 1) to 80 mg/L",
            "CRP rose from 6 mg/L (day 1) to 16 mg/L",
            "the monitoring draw after the baseline 6 reads 16"),
        AsTheTrendIsRedrawn(
            "PT001094", 1,
            "CRP dropped from 113 mg/L to 140 mg/L",
            "CRP dropped from 113 mg/L to 64 mg/L",
            "the response-to-therapy draw reads 64"),
        AsTheTrendIsRedrawn(
            "PT001130", 2,
            "creatinine fell from 0.60 mg/dL to 0.78 mg/dL by Day 4",
            "creatinine remained at 0.60 mg/dL through Day 4",
            "all five draws read 0.60"),
        AsTheTrendIsRedrawn(
            "PT001253", 2,
            "from 4.3 mmol/L on day 2 to 5.9 mmol/L on discharge",
            "from 4.3 mmol/L on day 2 to 4.1 mmol/L on discharge",
            "the last monitoring draw reads 4.1, and 5.9 would be outside the range the"
            " clause claims the electrolytes stayed in"),
        AsTheTrendIsRedrawn(
            "PT001298", 1,
            "creatinine fell from 0.24 mg/dL on admission to 0.95 mg/dL",
            "creatinine rose from 0.24 mg/dL on admission to 1.06 mg/dL by day 4",
            "the draws run 0.24, 0.24, 1.09, 1.06, 1.03"),
        AsTheTrendIsRedrawn(
            "PT001375", 1,
            "creatinine fell from 0.24 mg/dL to 0.55 mg/dL",
            "creatinine remained at 0.24 mg/dL",
            "all five draws read 0.24"),
    ),
    "eval": (
        AsTheTrendIsRedrawn(
            "EV000065", 20,
            "Early repeat FBC showed haemoglobin rise from 10.7 to 9.4 g/dL after the first unit"
            " and to 9.4 g/dL after the second.",
            "Early repeat FBC showed haemoglobin 8 g/dL after the first unit and 10 g/dL after"
            " the second.",
            "the post-transfusion draws read 8 and 10, and the clause stated 9.4 for both"),
        AsTheTrendIsRedrawn(
            "EV000187", 1,
            "Urine output increased from 44 mL to 42 mL over 24 h.",
            "Urine output increased to 44 mL over the first 24 h.",
            "no panel or chart entry of this visit measures a urine output of 42 mL"),
        AsTheTrendIsRedrawn(
            "EV000387", 1,
            "CRP fell from 10 mg/L (day 1) to 12 mg/L (day 3)",
            "CRP fell from 10 mg/L (day 1) to 8 mg/L (day 3)",
            "the trend draw after the admission 10 reads 8"),
        AsTheTrendIsRedrawn(
            "EV000407", 1,
            "electrolytes showed improving renal function (creatinine fell from 0.8 mg/dL to"
            " 0.9 mg/dL)",
            "electrolytes showed stable renal function (creatinine 0.8 mg/dL)",
            "the five draws read 0.8, 0.79, 0.8, 0.8, 0.8"),
        AsTheTrendIsRedrawn(
            "EV000485", 1,
            "haemoglobin rose from 10.8 g/dL to 10.7 g/dL, WCC fell from 15 000 to 10 000 uL",
            "haemoglobin fell from 9.9 g/dL to 8.1 g/dL, WCC fell from 13 444 /uL to 8 963 /uL",
            "the two counts read 9.9 then 8.1 and 13 444 then 8 963, which is the"
            " haemoconcentration resolving that the clause concludes"),
    ),
}


def as_the_notes_write_it(written: str) -> str:
    """One ASCII-written clause respelled the way the notes print it.

    Args:
        written: The clause as a table row spells it.

    Returns:
        The clause with the notes' unit spellings and their narrow no-break spaces.
    """
    respelled = A_FIGURE_BEFORE_ITS_UNIT.sub(r"\1" + BESIDE, written)
    for in_ascii, as_printed in AS_THE_NOTES_SPELL_IT:
        respelled = respelled.replace(in_ascii, as_printed)
    return respelled


# A figure may carry the narrow no-break space as its thousands separator: `13 444 /µL`.
A_FIGURE = r"\d{1,3}(?:" + BESIDE + r"\d{3})+|\d[\d,]*(?:\.\d+)?"
_SPACED = r"[\s" + BESIDE + r"\u00a0]*"
A_FALL = re.compile(
    r"\b(?:fell|fall|falling|fallen|dropped|drop|dropping|declined|decline|declining|"
    r"decreased|decrease|decreasing|reduced|reduction|lowered)\b", re.I)
A_RISE = re.compile(
    r"\b(?:rose|rise|rising|risen|increased|increase|increasing|climbed|grew)\b", re.I)
# `from 267 mg/L to 74 mg/L`: one measurement stated twice, each figure followed by the unit it is
# read in, so the two are the same analyte and go on the same scale.
FROM_ONE_FIGURE_TO_ANOTHER = re.compile(
    r"\bfrom\b" + _SPACED + r"(" + A_FIGURE + r")" + _SPACED + r"[^\s,;]*"
    r"[^.;]{0,60}?\bto\b" + _SPACED + r"(" + A_FIGURE + r")", re.I)
# A direction word belongs to the clause it is written in. One sentence may state a rise and a
# fall -- PT000411's white cells rose while its CRP fell -- so a sentence is read clause by clause.
A_CLAUSE_ENDS_AT = re.compile(r"[,;]|\swhile\s|\sand\s")
A_SENTENCE_ENDS_AT = re.compile(r"(?<=[.!?])\s+|\n")


def the_sentences_of(course: str) -> Tuple[str, ...]:
    """Every sentence of one hospital course.

    Args:
        course: The narrative as the note holds it.

    Returns:
        Its sentences, blank ones dropped.
    """
    return tuple(found.strip() for found in A_SENTENCE_ENDS_AT.split(course) if found.strip())


def the_clause_stating(sentence: str, a_trend_starts_at: int) -> str:
    """The clause a trend's two figures are stated in.

    Args:
        sentence: The sentence they are written in.
        a_trend_starts_at: Where the `from ... to ...` reading begins.

    Returns:
        The sentence from the last clause break before the trend to the trend itself.
    """
    head = sentence[:a_trend_starts_at]
    breaks = [found.end() for found in A_CLAUSE_ENDS_AT.finditer(head)]
    return head[breaks[-1]:] if breaks else head


def the_direction_its_figures_deny(sentence: str) -> Optional[Tuple[str, str]]:
    """The direction a sentence claims where its own two figures go the other way.

    A clause that states both a rise and a fall says nothing about either figure, and one whose
    figures are equal states no direction at all, so neither is read as a contradiction.

    Args:
        sentence: One sentence of a hospital course.

    Returns:
        The direction claimed and the clause claiming it, or `None` where the two agree.
    """
    for found in FROM_ONE_FIGURE_TO_ANOTHER.finditer(sentence):
        first, second = the_figure_read(found.group(1)), the_figure_read(found.group(2))
        clause = the_clause_stating(sentence, found.start()) + found.group(0)
        fell, rose = A_FALL.search(clause), A_RISE.search(clause)
        if first == second or bool(fell) == bool(rose):
            continue
        if fell and second > first:
            return "a fall", clause
        if rose and second < first:
            return "a rise", clause
    return None


# A scale a direction word cannot be read on without knowing which way it runs. A rising early
# warning score is a worsening patient and a rising saturation is a recovering one, so "improved"
# beside two figures says something about each only once the scale is known. The sign is which way
# a better patient moves the figure.
class AsTheScaleRuns(NamedTuple):
    """One scale a reader has to know the direction of, and which way better is."""

    named: str
    reads_as: str
    better_is: int


THE_SCALES_A_WORD_IS_READ_ON: Tuple[AsTheScaleRuns, ...] = (
    AsTheScaleRuns(r"(?:early[\s\u2011-]*warning[\s\u2011-]*score|\bEWS\b)",
                   "an early warning score", -1),
    AsTheScaleRuns(r"pain(?:\s*scores?)?", "a pain score", -1),
    AsTheScaleRuns(r"CURB[\s\u2011-]*65", "a CURB-65 score", -1),
    AsTheScaleRuns(r"qSOFA", "a qSOFA score", -1),
    AsTheScaleRuns(r"(?:GCS|Glasgow[\s\u2011-]*coma[\s\u2011-]*(?:score|scale))",
                   "a Glasgow coma score", +1),
    AsTheScaleRuns(r"(?:SpO\u2082|SpO2|oxygen[\s\u2011-]*saturation|saturations?)",
                   "an oxygen saturation", +1),
)
A_BETTER_PATIENT = re.compile(r"\b(?:improv\w*|better|recover\w*|settl\w*)\b", re.I)
A_WORSE_PATIENT = re.compile(r"\b(?:worsen\w*|deteriorat\w*)\b", re.I)
# The oxygen a saturation was measured on. A saturation of 96 on room air is a better patient than
# one of 97 on supplemental oxygen, so a clause that names a change in what the patient is
# breathing is not read against its two figures at all.
WHAT_THE_PATIENT_IS_BREATHING = re.compile(
    r"\b(?:room air|supplemental|nasal cannula|nasal prongs|face mask|ventilator|FiO\u2082|FiO2|"
    r"\d+\s*L(?:/min)?\b|O\u2082|oxygen therapy|weaned)\b", re.I)
# Within one clause, so that "improved to 95 % and RR fell to 18" is not read as 95 falling to 18.
WITHIN_ONE_CLAUSE = r"[^.;,]"


def _as_the_scale_reads(scale: AsTheScaleRuns) -> re.Pattern:
    """A claim about one scale, from one figure to another, inside a single clause."""
    return re.compile(
        r"((?:" + scale.named + r")" + WITHIN_ONE_CLAUSE + r"{0,40}?\bfrom\s*(\d{1,3})"
        r"(?:\s*/\s*\d+)?\s*%?\s*" + WITHIN_ONE_CLAUSE + r"{0,40}?\bto\s*"
        r"(?:\u2264\s*)?(\d{1,3}))", re.I)


def the_scale_its_word_denies(sentence: str) -> Optional[Tuple[str, str]]:
    """The scale a sentence moves against the word beside it, where it does.

    Args:
        sentence: One sentence of a note.

    Returns:
        What the clause claims and the clause itself, or `None` where its figures agree with it.
    """
    for scale in THE_SCALES_A_WORD_IS_READ_ON:
        for found in _as_the_scale_reads(scale).finditer(sentence):
            clause = found.group(1)
            first, second = int(found.group(2)), int(found.group(3))
            better, worse = A_BETTER_PATIENT.search(clause), A_WORSE_PATIENT.search(clause)
            if first == second or bool(better) == bool(worse):
                continue
            if " and " in clause.lower() or WHAT_THE_PATIENT_IS_BREATHING.search(clause):
                continue
            moved = 1 if second > first else -1
            if better and moved * scale.better_is < 0:
                return f"{scale.reads_as} called an improvement", clause
            if worse and moved * scale.better_is > 0:
                return f"{scale.reads_as} called a deterioration", clause
    return None


def the_figure_read(written: str) -> float:
    """One figure as it is written in a note, thousands separators and all.

    Args:
        written: The figure's digits as the note spells them.

    Returns:
        What it is worth.
    """
    return float(written.replace(",", "").replace(BESIDE, ""))


def the_visit_at(encounters: List[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One patient's visit by the index it is numbered with.

    Args:
        encounters: That patient's visits.
        at: The event index to find.

    Returns:
        The visit, or `None` where the record has no visit numbered that way.
    """
    return next((event for event in encounters
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_course_of(event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The note body holding a visit's hospital course, where the visit has one.

    Args:
        event: One visit.

    Returns:
        The body of its note, or `None` where the note states no hospital course.
    """
    body = ((event.get("note") or {}).get("note") or {})
    return body if THE_COURSE_OF_THE_STAY in body else None


def the_trend_redrawn(body: Dict[str, Any], row: AsTheTrendIsRedrawn) -> bool:
    """Redraw one clause so that its direction and its figures agree.

    Args:
        body: The note body holding the hospital course, corrected in place.
        row: The clause to redraw and the reading its panels support.

    Returns:
        `True` where the course changed, `False` where the clause is already redrawn.
    """
    was = body[THE_COURSE_OF_THE_STAY]
    body[THE_COURSE_OF_THE_STAY] = the_passage_settled(
        was, as_the_notes_write_it(row.was), as_the_notes_write_it(row.instead))
    return body[THE_COURSE_OF_THE_STAY] != was


def _cohort(path: Path, cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Redraw one cohort's self-refuting trends, counting what changed."""
    emr = json.loads(path.read_text(encoding="utf-8"))
    redrawn: List[str] = []
    for row in AS_THE_TREND_IS_REDRAWN[cohort]:
        event = the_visit_at(emr.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"{row.mrn} has no visit {row.at}"
            raise ValueError(msg)
        body = the_course_of(event)
        if body is None:
            msg = f"{row.mrn} visit {row.at} states no hospital course"
            raise ValueError(msg)
        if the_trend_redrawn(body, row):
            redrawn.append(f"{row.mrn} e{row.at}")
    if not dry_run:
        write(path, emr)
    return {"a trend redrawn the way its figures run": len(redrawn), "redrawn": redrawn}


def main() -> None:
    """Let every trend in a hospital course run the way its own two figures do."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, cohort, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
