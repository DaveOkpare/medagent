"""
Makes the urea on a report one the creatinine printed beside it allows.

Urea and creatinine are both cleared by the kidney, so they rise together. The ratio between them
moves -- a dehydrated patient or a bleeding gut raises the urea further than the creatinine, which
is a finding in itself and is left alone -- but it does not move the other way far. A urea sitting
in its own normal range beside a creatinine of 656 micromoles per litre is not an unusual ratio; it
is a measurement nobody has ever taken.

Eight hundred and fifty-eight panels report one, across a hundred and sixty-three patients. In one
eval record the same patient is reported four times with a creatinine of 656 and a urea of 3.2, 4.2,
3.3 and 3.4, every one of them normal, at visits whose own filtration rate is 7. The notes built on
those panels then say what the figures let them say, and thirty-nine passages across thirty-six
visits are read by hand: thirty call the renal function or the urea normal, or trending toward
normal, at a creatinine between 345 and 719; four state a figure the panel beside them contradicts,
one of them a whole renal panel copied from somebody whose kidney works; four score a pneumonia or
a Stevens-Johnson by a urea threshold the reported figure does not cross; and two call a figure that
did not move -- a creatinine "630 to 630", a white cell count that "fell" from 12.0 to 12.0 -- a
response to treatment.

So the urea is rewritten from the creatinine, in the band the two keep in a failed kidney, and each
reading keeps its place in that band: a figure reported at the bottom of its own normal range comes
back at the bottom of the implied one, which keeps a stay's four daily panels four different
figures rather than one repeated. Only a urea too low for its creatinine is touched, and only where
the creatinine says the kidney has failed; the ratio in the other direction is real. The flag beside
each result is then re-read against its own reference range.

Usage:
    python src/sampling/let_the_urea_follow_the_creatinine_beside_it.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import outside_range, reading
from sampling.hold_the_kidney_on_its_level import CREATININE, LEADING_NUMBER, _value_of
from sampling.let_the_note_name_only_the_illnesses_the_record_holds import the_visit

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}

A_UREA = re.compile(r"\burea\b", re.I)
# How a passage names the urea just before quoting it, so that only the urea's own figure is
# rewritten. Replacing a bare figure wherever it appears put a urea of 27.0 on a triglyceride and a
# potassium that happened to read 4.2 the same day.
A_PASSAGE_NAMES_THE_UREA = r"(?:urea|blood urea nitrogen|\bBUN\b)(?:\s*\(BUN\))?"
# What a note may put between the name and the figure: a colon, "of", an arrow, a bracket.
BEFORE_THE_FIGURE = r"[^\d\n]{0,12}?"
# A creatinine the passage states beside the urea, with its own unit. Four passages state one the
# panel does not hold -- "creatinine 91 micromoles per litre, urea 5.1" at a visit whose only panel
# reports 437 -- and restating the urea there would leave the sentence contradicting itself twice
# over instead of once. The figure is read on either side, because a note writes the creatinine
# before the urea as often as after it.
A_CREATININE_STATED = re.compile(r"creatinine[^\d\n]{0,14}?(\d+(?:\.\d+)?)\s*(mg/dL|[\u00b5\u03bcu]mol/L)?",
                                 re.I)
A_STATED_FIGURE_IS_NEAR_WITHIN = 90
# A urea breath test is an assay for a stomach bacterium and reports no blood figure at all.
A_BREATH_TEST = re.compile(r"breath|pylori", re.I)
# Reported as the nitrogen in the urea rather than as the urea, which is a fifth of the figure in
# milligrams per decilitre. Written in millimoles the label is loose and the figure is the urea:
# every one in the corpus sits in the urea's own range, not a fifth of it.
A_NITROGEN = re.compile(r"nitrogen|\bBUN\b", re.I)
MICROMOLES_PER_MG_PER_DL = 88.4
# Millimoles of urea per litre, per milligram per decilitre of urea and of urea nitrogen.
A_UREA_IN_MILLIGRAMS = 0.1665
A_NITROGEN_IN_MILLIGRAMS = 0.357

# Above this creatinine, in micromoles per litre, the kidney is failing rather than having a bad
# day, and a urea in its own normal range beside it is impossible. Roughly stage 4 and below.
A_KIDNEY_HAS_FAILED_ABOVE = 250.0
# Millimoles of urea per litre, per micromole per litre of creatinine. The low end is the ratio a
# patient eating little protein reaches and the high end the one a catabolic or dry patient reaches:
# at a creatinine of 656 that is a urea between 16 and 30, which is what stage 5 reports.
A_UREA_PER_CREATININE = (0.025, 0.045)
# The ratio alone puts a dialysis-dependent creatinine of 1305 at a urea of 59, which is past what
# anybody is dialysed with. The band stops where the ward stops seeing figures.
A_UREA_RARELY_EXCEEDS = 40.0
# How far below the band's floor a figure has to sit before it is rewritten. A urea written back at
# the floor reads, on the next run, as a figure above its own reference range -- so it would be
# placed at the top of the band instead of the bottom and rewritten again, every run. Half a
# millimole is wider than any rounding the write-back does and narrower than anything clinical.
A_FIGURE_ROUNDS_WITHIN = 0.5
# A reference range written as a band, which is how every urea in the corpus writes one that parses.
A_BAND = re.compile(r"^\s*([\d.]+)\s*[-‐-―]\s*([\d.]+)")
# Where in its own range a reading sits when the range does not parse: a figure with nothing to
# place it takes the bottom of the implied band, which is the smallest correction that is possible.
AT_THE_BOTTOM_OF_ITS_RANGE = 0.0


def it_is_a_blood_urea(name: str) -> bool:
    """Whether a result is a serum urea rather than a breath test that mentions one.

    Args:
        name: The result's name as the panel writes it.

    Returns:
        `True` for a serum urea.
    """
    return bool(A_UREA.search(name)) and not A_BREATH_TEST.search(name)


def _in_milligrams(written: str) -> bool:
    """Whether a result is written in milligrams per decilitre."""
    return "mg/dl" in written.lower()


def the_urea_in_millimoles(name: str, written: str) -> Optional[float]:
    """One reported urea in millimoles of urea per litre, whatever the report wrote it in.

    Args:
        name: The result's name, which says whether the figure is the urea or its nitrogen.
        written: The result as the panel wrote it.

    Returns:
        The urea, or `None` where the result holds no figure.
    """
    figure = reading(written)
    if figure is None:
        return None
    if not _in_milligrams(written):
        return figure
    return figure * (A_NITROGEN_IN_MILLIGRAMS if A_NITROGEN.search(name) else A_UREA_IN_MILLIGRAMS)


def as_the_report_writes_it(name: str, written: str, millimoles: float) -> str:
    """One urea written back in the unit and shape the report used.

    Args:
        name: The result's name, which says whether the report wrote the urea or its nitrogen.
        written: The result as the panel wrote it.
        millimoles: The urea, in millimoles per litre.

    Returns:
        The result, rewritten.
    """
    unit = LEADING_NUMBER.sub("", written, count=1).strip()
    if not _in_milligrams(written):
        return f"{millimoles:.1f} {unit}".strip()
    factor = A_NITROGEN_IN_MILLIGRAMS if A_NITROGEN.search(name) else A_UREA_IN_MILLIGRAMS
    return f"{round(millimoles / factor):g} {unit}".strip()


def where_it_sits_in_its_own_range(written: str, reference_range: str) -> float:
    """Where in its own reference range a reported figure sits, from 0 at the bottom to 1 at the top.

    The position is read in whatever unit the report used, because a position is a ratio and the
    unit cancels: a BUN of 9 in a range of 7 to 20 sits where a urea of 3.2 in 2.5 to 7.8 sits.

    Args:
        written: The result as the panel wrote it.
        reference_range: The range the panel printed beside it.

    Returns:
        The position, clamped to the range's own ends.
    """
    band = A_BAND.match(str(reference_range or ""))
    figure = reading(written)
    if band is None or figure is None:
        return AT_THE_BOTTOM_OF_ITS_RANGE
    low, high = float(band.group(1)), float(band.group(2))
    if high <= low:
        return AT_THE_BOTTOM_OF_ITS_RANGE
    return min(1.0, max(0.0, (figure - low) / (high - low)))


def the_urea_the_creatinine_allows(micromoles: float, position: float) -> float:
    """The urea a failed kidney reports beside this creatinine, in millimoles per litre.

    Args:
        micromoles: The creatinine, in micromoles per litre.
        position: Where in its own range the reported urea sat.

    Returns:
        The urea, to one decimal place.
    """
    low, high = (min(micromoles * ratio, A_UREA_RARELY_EXCEEDS)
                 for ratio in A_UREA_PER_CREATININE)
    return round(low + position * (high - low), 1)


def the_creatinine_in_micromoles(metric: Dict[str, Any]) -> Optional[float]:
    """One reported creatinine in micromoles per litre."""
    figure = _value_of(metric)
    if figure is None:
        return None
    written = str(metric.get("observed_value") or "")
    return figure * MICROMOLES_PER_MG_PER_DL if _in_milligrams(written) else figure


def the_pairs_in(encounter: Dict[str, Any]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Each panel reporting both a creatinine and a urea, as (the creatinine, the urea).

    Args:
        encounter: One visit.

    Returns:
        One pair per panel that reports both.
    """
    found = []
    for panel in encounter.get("lab_results") or []:
        metrics = panel.get("metrics") or []
        creatinine = next((item for item in metrics
                           if re.fullmatch(r"creatinine", str(item.get("name") or ""), re.I)
                           and the_creatinine_in_micromoles(item) is not None), None)
        urea = next((item for item in metrics if it_is_a_blood_urea(str(item.get("name") or ""))
                     and reading(item.get("observed_value")) is not None), None)
        if creatinine is not None and urea is not None:
            found.append((creatinine, urea))
    return found


def every_kidney_reading_has_failed(encounter: Dict[str, Any]) -> bool:
    """Whether every creatinine this visit reports says the kidney has failed.

    A visit that reports both a failed panel and a normal one has prose naming one or the other,
    and a figure quoted in that prose cannot be told which panel it came from. Four such passages
    read "creatinine 91 micromoles per litre, urea 5.1" and took the other panel's urea.

    Args:
        encounter: One visit.

    Returns:
        `True` where every creatinine reported is above the failure threshold.
    """
    reported = [the_creatinine_in_micromoles(metric)
                for panel in encounter.get("lab_results") or []
                for metric in panel.get("metrics") or []
                if re.fullmatch(r"creatinine", str(metric.get("name") or ""), re.I)]
    measured = [figure for figure in reported if figure is not None]
    return bool(measured) and all(figure >= A_KIDNEY_HAS_FAILED_ABOVE for figure in measured)


def it_is_too_low_for(urea: Dict[str, Any], micromoles: float) -> bool:
    """Whether a urea is lower than a kidney reporting this creatinine could leave it.

    Args:
        urea: The reported urea.
        micromoles: The creatinine beside it, in micromoles per litre.

    Returns:
        `True` where the kidney has failed and the urea is below the band it allows.
    """
    if micromoles < A_KIDNEY_HAS_FAILED_ABOVE:
        return False
    millimoles = the_urea_in_millimoles(str(urea.get("name") or ""),
                                       str(urea.get("observed_value") or ""))
    if millimoles is None:
        return False
    # The band the write-back draws from stops at the figure the ward stops seeing, so the floor
    # asked for here stops there too. Past a creatinine of about 1600 the ratio alone would demand
    # a urea nobody reports, and this read it as too low while the write-back held it at the cap.
    floor = min(micromoles * A_UREA_PER_CREATININE[0], A_UREA_RARELY_EXCEEDS)
    return millimoles < floor - A_FIGURE_ROUNDS_WITHIN


def _it_states_a_working_kidney(prose: str, opens: int, closes: int) -> bool:
    """Whether the clause around a quoted urea states a creatinine the kidney still clears.

    Args:
        prose: The passage.
        opens: Where the quotation starts.
        closes: Where it ends.

    Returns:
        `True` where a creatinine stated nearby is below the failure threshold.
    """
    window = prose[max(0, opens - A_STATED_FIGURE_IS_NEAR_WITHIN):closes + A_STATED_FIGURE_IS_NEAR_WITHIN]
    for found in A_CREATININE_STATED.finditer(window):
        figure = float(found.group(1))
        micromoles = figure * MICROMOLES_PER_MG_PER_DL if (found.group(2) or "").lower() == "mg/dl" else figure
        if micromoles < A_KIDNEY_HAS_FAILED_ABOVE:
            return True
    return False


def the_urea_restated(prose: str, was: str, now: str) -> str:
    """One passage with the urea's own figure rewritten, and every other figure left alone.

    Args:
        prose: The passage.
        was: The figure the panel used to report, as it was written.
        now: The figure it reports now.

    Returns:
        The passage, restated.
    """
    quoted = re.compile(rf"({A_PASSAGE_NAMES_THE_UREA}{BEFORE_THE_FIGURE})"
                        rf"{re.escape(was)}(?![\d.])", re.I)
    settled_here = prose
    for found in reversed(list(quoted.finditer(prose))):
        if _it_states_a_working_kidney(prose, found.start(), found.end()):
            continue
        settled_here = settled_here[:found.start(1)] + found.group(1) + now + settled_here[found.end():]
    return settled_here


def the_passages_restated(holder: Any, was: str, now: str) -> int:
    """Rewrite the urea's figure in every passage of a record that quotes it, in place.

    The reports are left alone: they are what the figure was read from.

    Args:
        holder: Any part of a record, changed in place.
        was: The figure the panel used to report.
        now: The figure it reports now.

    Returns:
        How many passages changed.
    """
    if isinstance(holder, dict):
        entries: Any = [(key, value) for key, value in holder.items() if key != "lab_results"]
    elif isinstance(holder, list):
        entries = list(enumerate(holder))
    else:
        return 0
    changed = 0
    for key, value in entries:
        if isinstance(value, str):
            settled_here = the_urea_restated(value, was, now)
            if settled_here != value:
                holder[key] = settled_here
                changed += 1
        else:
            changed += the_passages_restated(value, was, now)
    return changed


def the_planned_entry(patient: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    """The planned timeline's entry for one visit, by the number it carries."""
    return next((entry for entry in patient.get("expected_event_timeline") or []
                 if entry.get("event_index") == index), None)


def _the_figure_in(written: str) -> str:
    """The figure a result opens with, as the report wrote it."""
    found = LEADING_NUMBER.match(written)
    return found.group(1) if found else ""


def the_flag_re_read(metric: Dict[str, Any]) -> bool:
    """Set a result's abnormal flag from its own reference range, in place.

    Args:
        metric: The result, changed in place.

    Returns:
        Whether the flag changed.
    """
    abnormal = outside_range(metric.get("observed_value"), metric.get("reference_range"))
    if abnormal is None or bool(metric.get("is_abnormal")) == abnormal:
        return False
    metric["is_abnormal"] = abnormal
    return True


def settled(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Make every urea one the creatinine beside it allows, in place.

    Args:
        patient: The patient, whose planned timeline is restated.
        encounters: Their whole record, rewritten in place.

    Returns:
        What changed.
    """
    rewritten = flagged = passages = ambiguous = 0
    for encounter in encounters or []:
        restated: Dict[str, str] = {}
        for creatinine, urea in the_pairs_in(encounter):
            micromoles = the_creatinine_in_micromoles(creatinine)
            if micromoles is None or not it_is_too_low_for(urea, micromoles):
                continue
            name, was = str(urea.get("name") or ""), str(urea.get("observed_value") or "")
            position = where_it_sits_in_its_own_range(was, str(urea.get("reference_range") or ""))
            now = as_the_report_writes_it(name, was,
                                          the_urea_the_creatinine_allows(micromoles, position))
            if now == was:
                continue
            urea["observed_value"] = now
            rewritten += 1
            flagged += the_flag_re_read(urea)
            was_figure, now_figure = _the_figure_in(was), _the_figure_in(now)
            if restated.setdefault(was_figure, now_figure) != now_figure:
                # Two panels at one visit reported the same figure and want different ones, so a
                # passage quoting it cannot be told which panel it means.
                restated[was_figure] = ""
        index = (encounter.get("metadata") or {}).get("event_index")
        planned = the_planned_entry(patient, index) if index is not None else None
        settles_the_prose = every_kidney_reading_has_failed(encounter)
        for was_figure, now_figure in restated.items():
            if not now_figure or not settles_the_prose:
                ambiguous += 1
                continue
            passages += the_passages_restated(encounter, was_figure, now_figure)
            if planned is not None:
                passages += the_passages_restated(planned, was_figure, now_figure)
    changed = {}
    if rewritten:
        changed["a urea brought to the creatinine beside it"] = rewritten
    if flagged:
        changed["a flag re-read against its own range"] = flagged
    if passages:
        changed["a passage restated to the urea now reported"] = passages
    if ambiguous:
        changed["a figure two panels could have written, left for a reading by hand"] = ambiguous
    return changed


# A passage built on a urea or a creatinine the panel beside it denies, as (cohort, record number,
# visit, the note's field, what it says, what it should say). Thirty call a renal function or a
# urea normal, or trending toward normal, at a creatinine between 345 and 719; five state a figure
# the panel beside them contradicts, one of them a whole renal panel copied from somebody whose
# kidney works and one a "small fall in creatinine to 92 micromoles" on the second day of a stay
# whose five daily panels all read 435; three score a pneumonia or a Stevens-Johnson by a urea
# threshold the reported figure does not cross; and two describe a figure that did not move -- a
# creatinine "630 to 630", a white cell count that "fell" from 12.0 to 12.0 -- as a response to
# treatment.
#
# A fourth scoring row was retired. PT000276's assessment read "(CURB-65 score 2: age >=65 and
# RR > 20)" and was to become a score of 3 counting the respiratory rate, but CURB-65's
# respiratory criterion is a rate of thirty or more and his is 24, so two -- age and a urea of
# 21.3 -- is the score. The passage has since been restated as "score 2: age >=65 and urea
# 21.3 mmol/L", which is right, and the row would have broken it.
A_PASSAGE_THE_PANEL_DENIES: Tuple[Tuple[str, str, int, str, str, str], ...] = (
    ("main", "PT000276", 21, "assessment",
     "2. Chronic kidney disease, stable, baseline creatinine 80\u202f\xb5mol/L.",
     "2. Chronic kidney disease, stage 5, at his usual creatinine of 663\u202f\xb5mol/L."),
    ("main", "PT000082", 17, "hospital_course_narrative",
     "Repeat renal panel showed a small fall in creatinine to 92\u202f\xb5mol/L and stable "
     "electrolytes.",
     "Repeat renal panel showed her creatinine stable at 435\u202f\xb5mol/L and stable "
     "electrolytes."),
    ("main", "PT000174", 8, "assessment",
     "CURB\u201165 score = 3 (confusion, urea 20.7\u202fmmol/L, respiratory rate 29)",
     "CURB\u201165 score = 3 (confusion, urea 20.7\u202fmmol/L, age \u226565)"),
    ("main", "PT000808", 1, "assessment",
     "CURB\u201165 score: 1 (confusion). Given the presence of hypoxia and altered mental status, inpatient management is indicated despite a low CURB\u201165. renal function currently stable.",
     "CURB\u201165 score: 3 (confusion, urea 22.9\u202fmmol/L, age \u226565). The score, the hypoxia and the altered mental status all indicate inpatient management. His renal function is at its usual stage 5 level."),
    ("eval", "EV000018", 15, "assessment",
     "The CURB\u201165 score is low, indicating outpatient management is appropriate.",
     "The CURB\u201165 score is 2, on his age and a urea of 18.1\u202fmmol/L, so he is treated as an outpatient with review at 48 hours."),
    ("eval", "EV000063", 7, "assessment",
     "CURB\u201165 score = 1 (age \u226565 years only), indicating low risk and suitability for outpatient management provided close follow\u2011up.",
     "CURB\u201165 score = 2 (age \u226565 years and a urea of 14.3\u202fmmol/L), so outpatient management is acceptable only with close follow\u2011up."),
    ("eval", "EV000160", 25, "assessment",
     "The CURB\u201165 score is low, supporting outpatient management",
     "The CURB\u201165 score is 2, on his age and a urea of 18.4\u202fmmol/L, and outpatient management with review at 48 hours is acceptable"),
    ("eval", "EV000178", 13, "assessment",
     "serum urea normal, glucose normal, serum bicarbonate not measured, serum sodium 136\u202fmmol/L, serum creatinine 570\u202f\xb5mol/L) yields a score of 2, indicating an estimated mortality of ~12\u202f%.",
     "serum urea 17.5\u202fmmol/L, glucose normal, serum bicarbonate not measured, serum sodium 136\u202fmmol/L, serum creatinine 570\u202f\xb5mol/L) yields a score of 3, indicating an estimated mortality of ~35\u202f%."),
    # Chantal is a forty-one-year-old woman; the passage was restated with her own pronoun by the
    # time this row ran, which is why the row names it too.
    ("main", "PT000082", 17, "hospital_course_narrative",
     "normal renal function and electrolytes",
     "her usual stage 5 renal function with normal electrolytes"),
    ("main", "PT000197", 16, "hospital_course_narrative",
     "normal renal function, a modest hyponatraemia",
     "her usual stage 5 renal function, a modest hyponatraemia"),
    ("main", "PT000197", 21, "assessment",
     "normal renal function/electrolytes",
     "her usual stage 5 renal function with normal electrolytes"),
    ("main", "PT000475", 15, "objective",
     "an eGFR appropriate for his age but reduced, with normal urea, potassium and sodium",
     "an eGFR of 12\u202fmL/min/1.73m\xb2, with a urea of 11.1\u202fmmol/L and normal potassium and sodium"),
    ("eval", "EV000055", 9, "hospital_course_narrative",
     "renal function was normal.",
     "renal function was at his usual stage 5 level."),
    ("eval", "EV000055", 11, "hospital_course_narrative",
     "with otherwise normal renal function and glucose",
     "with a normal glucose and his usual stage 5 renal function"),
    ("eval", "EV000099", 23, "assessment",
     "renal function is normal with creatinine 82 \xb5mol/L, urea 5.5 mmol/L",
     "renal function is at his usual stage 5 level with creatinine 658 \xb5mol/L, urea 23.9 mmol/L"),
    ("eval", "EV000127", 23, "objective",
     "and normal renal function.",
     "and his usual stage 5 renal function."),
    ("main", "PT000150", 19, "objective",
     "BUN 12\u202fmmol/L, Creatinine 120\u202f\xb5mol/L (stable for his dialysis baseline)",
     "BUN 40.0\u202fmmol/L, Creatinine 938\u202f\xb5mol/L (his dialysis baseline)"),
    ("main", "PT000182", 16, "objective",
     "creatinine 150 \xb5mol/L, eGFR 35 mL/min/1.73m\u00b2",
     "creatinine 583 \xb5mol/L, eGFR 7 mL/min/1.73m\u00b2"),
    ("main", "PT000925", 1, "discharge_condition",
     "no active bleeding, renal function normalised.",
     "no active bleeding, urine output recovering with the creatinine still markedly raised."),
    # A renal function called normal, or trending toward normal, at a creatinine the kidney
    # is not clearing, and two descriptions of a figure that did not move.
    ("main", "PT000005", 17, "objective",
     "electrolytes and renal function within normal limits.",
     "electrolytes within normal limits and renal function unchanged from the usual raised baseline."),
    ("main", "PT000117", 30, "hospital_course_narrative",
     "electrolytes and renal function remained within normal limits.",
     "electrolytes remained within normal limits and renal function unchanged from the usual raised baseline."),
    ("main", "PT000197", 19, "hospital_course_narrative",
     "Electrolytes, renal function and full blood count were within normal limits.",
     "Electrolytes and full blood count were within normal limits and renal function unchanged from the usual raised baseline."),
    ("main", "PT000209", 19, "objective",
     "Creatinine 99 umol/L (53-106, normal), Urea 4.0 mmol/L (2.5-7.8, normal), Potassium 4.0 mmol/L (3.5-5.1, normal), Sodium 129 mmol/L (135-145, low but reported as normal in note).",
     "Creatinine 604 umol/L (53-106, high), Urea 15.1 mmol/L (2.5-7.8, high), Potassium 4.1 mmol/L (3.5-5.1, normal), Sodium 129 mmol/L (135-145, low)."),
    ("main", "PT000228", 14, "objective",
     "renal function and electrolytes are within normal limits.",
     "electrolytes are within normal limits and renal function unchanged from the usual raised baseline."),
    ("main", "PT000251", 14, "objective",
     "Electrolytes and renal function are within normal limits.",
     "Electrolytes are within normal limits and renal function unchanged from the usual raised baseline."),
    ("main", "PT000282", 8, "objective",
     "Serum electrolytes and renal function within normal limits.",
     "Serum electrolytes within normal limits and renal function unchanged from the usual raised baseline."),
    ("main", "PT000104", 5, "hospital_course_narrative",
     "electrolytes and renal function trending toward normal.",
     "electrolytes normal and renal function improving but still markedly reduced."),
    ("main", "PT000691", 1, "assessment",
     "Renal function remains within normal limits despite CKD background.",
     "Renal function remains at its usual markedly reduced level."),
    ("main", "PT000925", 1, "hospital_course_narrative",
     # The anchor stops short of the figure: `hold_the_creatinine_to_its_rate` recomputes it,
     # and a hand row spanning a figure another pass derives goes unanchored the moment that
     # pass runs.
     "Renal function had normalised (creatinine",
     "Her urine output had recovered while the creatinine stayed high (creatinine"),
    ("main", "PT000995", 1, "assessment",
     "Renal function trends upward, lactate normalising",
     "Renal function is recovering though the creatinine remains raised, lactate normalising"),
    ("main", "PT001021", 1, "hospital_course_narrative",
     "demonstrated gradual normalisation of creatinine (630 \u2192 630\u202f\xb5mol/L)",
     "showed a creatinine unchanged at 630\u202f\xb5mol/L"),
    ("main", "PT001258", 1, "hospital_course_narrative",
     "fell from a WBC of 12.0\u202f\xd710\u2079/L to 12.0\u202f\xd710\u2079/L, indicating response to therapy. Electrolytes and renal function remained within normal limits and showed a trend toward lower creatinine as hydration improved.",
     "held a WBC of 12.0\u202f\xd710\u2079/L throughout. Electrolytes remained within normal limits and the creatinine stayed at its usual raised level."),
    ("eval", "EV000018", 18, "objective",
     "Electrolytes and renal function within normal limits.",
     "Electrolytes within normal limits and renal function unchanged from the usual raised baseline."),
    ("eval", "EV000018", 22, "hospital_course_narrative",
     "Electrolytes and renal function were also normal on day\u202f1",
     "Electrolytes were normal on day\u202f1 and renal function unchanged from the usual raised baseline"),
    ("eval", "EV000035", 2, "assessment",
     "Renal function within normal limits.",
     "Renal function at its usual markedly reduced level."),
    ("eval", "EV000056", 2, "assessment",
     "renal function currently normal.",
     "renal function at its usual markedly reduced level."),
    ("eval", "EV000060", 22, "plan",
     "Renal function panel (normal; repeat in 6\u202fmonths).",
     "Renal function panel (unchanged at its usual reduced level; repeat in 3\u202fmonths)."),
    ("eval", "EV000063", 7, "objective",
     "Electrolytes and renal function within normal limits (creatinine 433\u202f\xb5mol/L, urea 14.3\u202fmmol/L",
     "Electrolytes within normal limits and renal function markedly reduced (creatinine 433\u202f\xb5mol/L, urea 14.3\u202fmmol/L"),
    ("eval", "EV000099", 13, "assessment",
     "renal function and electrolytes remain normal.",
     "electrolytes remain normal and renal function unchanged from the usual raised baseline."),
)


def the_passages_corrected(encounters: Dict[str, Any], cohort: str) -> Dict[str, int]:
    """Correct by hand the passages built on a figure the panel beside them denies, in place.

    Args:
        encounters: The cohort's visits, keyed by record number, changed in place.
        cohort: Which cohort.

    Returns:
        What changed.
    """
    corrected = unanchored = 0
    for named, mrn, index, field, written, instead in A_PASSAGE_THE_PANEL_DENIES:
        if named != cohort:
            continue
        visit = the_visit(encounters.get(mrn) or [], index)
        note = ((visit or {}).get("note") or {}).get("note") or {}
        prose = str(note.get(field) or "")
        if written not in prose:
            unanchored += instead not in prose
            continue
        note[field] = prose.replace(written, instead)
        corrected += 1
    changed = {}
    if corrected:
        changed["a passage brought to the panel beside it"] = corrected
    if unanchored:
        changed["a passage whose wording has since changed, left for a reading by hand"] = unanchored
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's ureas and the passages built on them."""
    emr_file, patient_file = COHORT_FILES[cohort]
    encounters = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    changed: Dict[str, int] = {}
    for patient in patients:
        for name, found in settled(patient, encounters.get(patient["mrn_no"]) or []).items():
            changed[name] = changed.get(name, 0) + found
    read_by_hand = the_passages_corrected(encounters, cohort)
    for name, found in read_by_hand.items():
        changed[name] = changed.get(name, 0) + found
    if changed and not dry_run:
        write(DATA_DIR / emr_file, encounters)
        write(DATA_DIR / patient_file, patients)
    return changed


def main() -> None:
    """Make every urea one the creatinine printed beside it allows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
