"""Let a panel's own numbers agree with each other.

`audit_clinical_correlation` asks whether a report's figures hold together, and 330 train and 151
eval findings said they did not. Four kinds, each answered by arithmetic on figures already there:

A non-HDL cholesterol is the total less the HDL, and in 177 train and 111 eval lipid panels it is
not: 6.5 total, 0.5 HDL and a non-HDL of 5.6. The total, the LDL and the triglycerides are mutually
consistent in about half of these and the HDL is the figure that wanders from visit to visit, so
which of the three is wrong cannot be settled from the panel. What can be said is that non-HDL is a
derived figure and the other three are measured, so the derived one is written again from them, and
its abnormal flag with it.

A differential written as absolute counts adds to the white cell count it is reported against, and in
128 train and 19 eval blood counts the five add to between 0.6 and 1.9 times it: neutrophils of 5.34
and lymphocytes of 2.67 beside a white cell count of 7.1. The shares are the clinical reading -- sixty
per cent neutrophils, thirty lymphocytes -- and they are kept; each count becomes its share of the
white cell count. A count the note quotes is restated in the note.

A haematocrit written `45.4 L/L` is a percentage, because no one has a haematocrit of forty-five litres
per litre, and the range beside it ("36-46 L/L") is written the same way. The unit is the slip, and it was the whole of three contradictions in one visit's three
blood counts (the haematocrit, the cell volume and the cell haemoglobin concentration, each read as
4,540).

A blood count that carries one parameter, a haemoglobin, is a haemoglobin. The corpus already calls
that test "Haemoglobin" where it is ordered alone, and "Full Blood Count" for these fifteen train and
seven eval reports claimed thirteen parameters it never printed. The panel is renamed and nothing else
about it moves. A renal panel carrying only a creatinine is "Renal Function", which is what the corpus
calls the same test nine other times.

A report that repeats an earlier one of its visit to the digit is not touched: twenty-seven do, and
most are the tail of a series that stops once it settles (a glucose that falls to 81 and is read three
times at 81), which `let_a_result_be_recorded_when_it_is_known` writes on purpose.

Left alone, because filling them would invent a result: the partial reports with two to five
parameters missing from a full printout (EV000011's three, PT000475, PT000504, a urinalysis, a
coagulation screen, a liver panel), and any differential naming blasts or band forms, which have a
population the five mature lines do not cover.

A non-HDL written that way can fall below the panel's own LDL, which is part of it and so cannot exceed
it: forty-one panels did, because their HDL was the figure that was too high. In those the HDL is
written again from the total, the LDL and the triglycerides (the Friedewald relation), kept between a
plausible floor and the room the total leaves above the LDL, the non-HDL follows, and a note's quoted
HDL is restated.

A lipid profile that gave a patient an HDL below 0.7 mmol/L (27 mg/dL) is the last kind. The sampler
draws the total, the LDL and the triglycerides on their own and lets the HDL be what the Friedewald
relation leaves, so 259 of 889 HDLs sat between 0.3 and 0.6, three in ten, a figure a clinic sees
rarely even among people with a high triglyceride. The panel cannot say which of the four figures is
wrong, and the one that can move without a second restatement is the LDL: it is the measured figure
that is itself derived from the other three, so an HDL raised into the plausible band lowers the LDL
and the non-HDL by the same amount and the relation between all four is untouched. The total and the
triglycerides never move. Each patient's low HDLs land on one value between 0.8 and 1.0, drawn from
their record number, so a patient's own series reads as one person's. A panel whose LDL has no room to
give up the difference is left alone, and a note, a medication line or a timeline highlight that quoted
the old figure of any of the three is restated.

Usage:
    python src/sampling/let_a_panel_agree_with_its_own_arithmetic.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.emr_refinement_seeds import canonical_panel
from data.lab_panels import DIFFERENTIAL, parameter_named
from data.lab_values import NUMBER, outside_range, reading
from sampling.audit_clinical_correlation import ANOTHER_CELL_LINE, failing_relationships

DATA_DIR = ROOT / "data"
EMR_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

A_FULL_BLOOD_COUNT = "Full Blood Count"
A_LIPID_PROFILE = "Fasting Lipid Profile"
A_HAEMOGLOBIN_ALONE = "Haemoglobin"
AN_ELECTROLYTES_AND_RENAL_FUNCTION = "Electrolytes and Renal Function"
A_CREATININE_ALONE = "Renal Function"
CREATININE = "Creatinine"
NON_HDL, TOTAL, HDL = "Non-HDL Cholesterol", "Total Cholesterol", "High-Density Lipoprotein Cholesterol"
LDL, TRIGLYCERIDES = "Low-Density Lipoprotein Cholesterol", "Triglycerides"
# The Friedewald relation: very-low-density cholesterol is a fifth of the triglycerides in mg/dL, which
# is a 2.2th of them in mmol/L.
TRIGLYCERIDES_PER_VLDL_MMOL = 2.2
LDL_SLACK = 0.05
# The lowest HDL a rewrite will write, in mmol/L, and the least room it leaves above the LDL. The
# triglycerides of some panels are too high for their own total (an LDL of 5.6, triglycerides of 6.8 and
# a total of 6.1), so the Friedewald relation alone gives a negative HDL there.
A_PLAUSIBLE_HDL_FLOOR = 0.8
THE_LEAST_HDL_WORTH_WRITING = 0.3
# An HDL below this, in mmol/L, is one nobody's clinic sees often enough for a third of a corpus to hold.
AN_IMPLAUSIBLY_LOW_HDL = 0.7
# A raised HDL is written between the floor and the floor plus this, one tenth of a mmol/L at a time.
HDL_STEPS_ABOVE_THE_FLOOR = 3
ONE_TENTH_OF_A_MMOL = 0.1
# The LDL a raised HDL must leave, in mmol/L; below it the panel is left alone.
THE_LEAST_LDL_LEFT = 0.5
MG_PER_DL_OF_CHOLESTEROL_PER_MMOL = 38.67
WHITE_CELLS = "White Blood Cell Count"
HAEMATOCRIT, HAEMOGLOBIN = "Haematocrit", "Haemoglobin"
# The word a note uses for each line of a differential.
THE_WORD_FOR = {"Neutrophils": "neutrophil", "Lymphocytes": "lymphocyte", "Monocytes": "monocyte",
                "Eosinophils": "eosinophil", "Basophils": "basophil"}
LITRES_PER_LITRE = re.compile(r"\bL\s*/\s*L\b", re.I)
# A haematocrit above this written in litres per litre is a percentage.
A_FRACTION_CEILING = 1.5
FIVE_SHARES_ADD_TO = (97.0, 103.0)
# How far, in characters, a note's figure sits after the word that names it.
HOW_FAR_A_FIGURE_SITS = 30


def _decimals(written: str) -> int:
    """How many decimal places the first number in a written result carries."""
    found = NUMBER.search(written)
    return len(found.group(0).split(".")[1]) if found and "." in found.group(0) else 0


def _with_the_number(written: str, value: float, decimals: int) -> str:
    """A written result with its first number replaced, unit and all else kept."""
    found = NUMBER.search(written)
    shown = f"{value:.{decimals}f}"
    return written[:found.start()] + shown + written[found.end():] if found else written


def _first_by_name(metrics: List[Dict[str, Any]], panel: str) -> Dict[str, Dict[str, Any]]:
    """The first metric of each canonical parameter a report carries."""
    held: Dict[str, Dict[str, Any]] = {}
    for metric in metrics:
        named = parameter_named(metric.get("name"), panel)
        if named is not None:
            held.setdefault(named, metric)
    return held


def _flag_follows(metric: Dict[str, Any]) -> bool:
    """Set a metric's abnormal flag from its number and range; whether it changed."""
    abnormal = outside_range(metric.get("observed_value"), metric.get("reference_range"))
    if abnormal is None or metric.get("is_abnormal") is abnormal:
        return False
    metric["is_abnormal"] = abnormal
    return True


def the_lipid_panel_settled(metrics: List[Dict[str, Any]]) -> Optional[Tuple[str, str, str]]:
    """Write the non-HDL cholesterol again from the total and the HDL, in place.

    Args:
        metrics: The lipid report's measurements.

    Returns:
        The non-HDL as it was and as it is, with its unit, or `None` where it already agrees or
        cannot be recomputed on one scale.
    """
    held = _first_by_name(metrics, A_LIPID_PROFILE)
    if not all(name in held for name in (NON_HDL, TOTAL, HDL)):
        return None
    if not list(failing_relationships(A_LIPID_PROFILE, metrics)):
        return None
    written = [str(held[name].get("observed_value")) for name in (NON_HDL, TOTAL, HDL)]
    units = {re.sub(r"[\d.,\s]+", "", text) for text in written}
    total, good = reading(written[1]), reading(written[2])
    if len(units) != 1 or total is None or good is None:
        return None
    was = held[NON_HDL]["observed_value"]
    held[NON_HDL]["observed_value"] = _with_the_number(str(was), total - good, _decimals(written[1]))
    _flag_follows(held[NON_HDL])
    return str(was), held[NON_HDL]["observed_value"], written[0]


def the_hdl_left_room_for_the_ldl(metrics: List[Dict[str, Any]]) -> Optional[Tuple[str, str, str, str]]:
    """Write the HDL and the non-HDL again where the LDL is more than the non-HDL, in place.

    The LDL is part of the non-HDL, so it cannot exceed it. After the non-HDL was written as the total
    less the HDL, forty-one panels had it below their own LDL, and in those the HDL was the figure that
    was too high. It is written again from the total, the LDL and the triglycerides, which is the one
    relation among them, kept between a plausible HDL and what the total leaves over the LDL, and the
    non-HDL follows.

    Args:
        metrics: The lipid report's measurements, in millimoles per litre.

    Returns:
        The HDL and the non-HDL as they were and as they are, or `None` where the LDL fits.
    """
    held = _first_by_name(metrics, A_LIPID_PROFILE)
    if not all(name in held for name in (NON_HDL, TOTAL, HDL, LDL, TRIGLYCERIDES)):
        return None
    written = {name: str(held[name].get("observed_value")) for name in held}
    if not all("mmol" in written[name].lower() for name in (NON_HDL, TOTAL, HDL, LDL, TRIGLYCERIDES)):
        return None
    total, ldl, fats = (reading(written[name]) for name in (TOTAL, LDL, TRIGLYCERIDES))
    non_hdl = reading(written[NON_HDL])
    if None in (total, ldl, fats, non_hdl) or ldl <= non_hdl + LDL_SLACK:
        return None
    room = round(total - ldl, 1)
    if room < THE_LEAST_HDL_WORTH_WRITING:
        return None
    good = min(max(round(total - ldl - fats / TRIGLYCERIDES_PER_VLDL_MMOL, 1), A_PLAUSIBLE_HDL_FLOOR), room)
    held[HDL]["observed_value"] = _with_the_number(written[HDL], good, 1)
    held[NON_HDL]["observed_value"] = _with_the_number(written[NON_HDL], round(total - good, 1), 1)
    _flag_follows(held[HDL])
    _flag_follows(held[NON_HDL])
    return written[HDL], held[HDL]["observed_value"], written[NON_HDL], held[NON_HDL]["observed_value"]


def _the_unit_scale_of(written: Dict[str, str]) -> Optional[Tuple[float, int]]:
    """How many written units make a millimole of cholesterol, and the places a figure carries.

    Args:
        written: The lipid figures of one report as written, by parameter.

    Returns:
        (1, 1) for a report in mmol/L and (38.67, 0) for one in mg/dL, or `None` where the figures are
        in neither or in a mixture.
    """
    units = {re.sub(r"[\d.,\s]+", "", text).lower() for text in written.values()}
    if units == {"mmol/l"}:
        return 1.0, 1
    if units == {"mg/dl"}:
        return MG_PER_DL_OF_CHOLESTEROL_PER_MMOL, 0
    return None


def the_hdl_a_patient_keeps(mrn: str) -> float:
    """The HDL, in mmol/L, that a patient's implausibly low ones are written as.

    Args:
        mrn: The record number, which decides it, so the same patient gets the same one every time.

    Returns:
        A figure from the floor up in tenths.
    """
    step = int(hashlib.sha1(mrn.encode()).hexdigest(), 16) % HDL_STEPS_ABOVE_THE_FLOOR
    return round(A_PLAUSIBLE_HDL_FLOOR + step * ONE_TENTH_OF_A_MMOL, 1)


def the_hdl_raised_to_a_plausible_one(metrics: List[Dict[str, Any]], kept: float) -> List[Tuple[str, str, str]]:
    """Write an implausibly low HDL again, and let the LDL and the non-HDL give up the difference, in place.

    Args:
        metrics: The lipid report's measurements, corrected in place.
        kept: The HDL, in mmol/L, to write, which is the patient's.

    Returns:
        (word that names the figure, as it was, as it is) for each figure that moved, empty where the
        HDL is not low or the report cannot give the difference up.
    """
    held = _first_by_name(metrics, A_LIPID_PROFILE)
    names = [name for name in (HDL, TOTAL, LDL, NON_HDL) if name in held]
    written = {name: str(held[name].get("observed_value")) for name in names}
    scale = _the_unit_scale_of(written)
    figures = {name: reading(text) for name, text in written.items()}
    if HDL not in held or scale is None or None in figures.values():
        return []
    per_mmol, places = scale
    rise = kept - figures[HDL] / per_mmol
    if figures[HDL] / per_mmol >= AN_IMPLAUSIBLY_LOW_HDL:
        return []
    if LDL in figures:
        rise = min(rise, figures[LDL] / per_mmol - THE_LEAST_LDL_LEFT)
    if rise < ONE_TENTH_OF_A_MMOL:
        return []
    moved = round(figures[HDL] + rise * per_mmol, places)
    given_up = moved - figures[HDL]
    instead = {HDL: moved, LDL: figures.get(LDL, 0) - given_up,
               NON_HDL: figures[TOTAL] - moved if TOTAL in figures else figures.get(NON_HDL, 0) - given_up}
    return _the_lipids_written(held, written, instead, places)


def _the_lipids_written(held: Dict[str, Dict[str, Any]], written: Dict[str, str],
                        instead: Dict[str, float], places: int) -> List[Tuple[str, str, str]]:
    """Write each figure that is on the report and set its flag from its range, in place."""
    quotes = []
    for name, word in ((HDL, "HDL"), (LDL, "LDL"), (NON_HDL, "non[\\u2010-\\u2015 -]*HDL cholesterol")):
        if name not in written:
            continue
        held[name]["observed_value"] = _with_the_number(written[name], instead[name], places)
        _flag_follows(held[name])
        quotes.append((word, written[name], held[name]["observed_value"]))
    return quotes


def a_whole_number_written_whole(metrics: List[Dict[str, Any]]) -> int:
    """Write a milligram-per-decilitre non-HDL with the whole number it is, in place.

    A first version of the lipid correction wrote one decimal place to every non-HDL, and a cholesterol
    in milligrams per decilitre is a whole number everywhere else in the corpus.

    Args:
        metrics: The lipid report's measurements.

    Returns:
        How many were written again.
    """
    metric = _first_by_name(metrics, A_LIPID_PROFILE).get(NON_HDL)
    written = str((metric or {}).get("observed_value"))
    if metric is None or "mg/dl" not in written.lower() or not re.search(r"\d\.0\b", written):
        return 0
    metric["observed_value"] = re.sub(r"(\d)\.0\b", r"\1", written, count=1)
    return 1


def the_differential_settled(metrics: List[Dict[str, Any]]) -> List[Tuple[str, str, str]]:
    """Make a count-form differential's five counts their shares of the white cell count, in place.

    Args:
        metrics: The blood count's measurements.

    Returns:
        (cell word, count as it was, count as it is) for each count that moved.
    """
    held = _first_by_name(metrics, A_FULL_BLOOD_COUNT)
    five = [held.get(name) for name in DIFFERENTIAL]
    if any(metric is None for metric in five) or WHITE_CELLS not in held:
        return []
    written = [str(metric.get("observed_value")) for metric in five]
    if ANOTHER_CELL_LINE.search(" ".join(f"{metric.get('name')} {metric.get('observed_value')}"
                                         for metric in metrics)) or any(
            "%" in text.split("(")[0] for text in written):
        return []
    if not any("differential" in says for says in failing_relationships(A_FULL_BLOOD_COUNT, metrics)):
        return []
    counts, whole = [reading(text) for text in written], reading(held[WHITE_CELLS].get("observed_value"))
    if whole is None or whole <= 0 or any(count is None for count in counts) or not sum(counts):
        return []
    shares = _the_shares_printed(written) or [count / sum(counts) for count in counts]
    moved = []
    for name, metric, was, share in zip(DIFFERENTIAL, five, written, shares):
        places = max(_decimals(was), 1)
        instead = _with_the_number(was, share * whole, places)
        if reading(instead) == 0 and share:
            instead = _with_the_number(was, share * whole, places + 2)
        metric["observed_value"] = instead
        _flag_follows(metric)
        moved.append((THE_WORD_FOR[name], was, instead))
    return moved


def _the_shares_printed(written: List[str]) -> Optional[List[float]]:
    """The five shares a count carries in brackets, as fractions, where they add to a hundred."""
    found = [re.search(r"\(\s*([\d.]+)\s*%", text) for text in written]
    if not all(found):
        return None
    shares = [float(one.group(1)) for one in found]
    low, high = FIVE_SHARES_ADD_TO
    return [share / sum(shares) for share in shares] if low <= sum(shares) <= high else None


def the_haematocrit_unit_settled(metrics: List[Dict[str, Any]]) -> bool:
    """Write a haematocrit given in litres per litre but numbered as a percentage as a percentage.

    Args:
        metrics: The blood count's measurements, corrected in place.

    Returns:
        Whether a unit was corrected.
    """
    metric = _first_by_name(metrics, A_FULL_BLOOD_COUNT).get(HAEMATOCRIT)
    if metric is None:
        return False
    value = reading(metric.get("observed_value"))
    if value is None or value <= A_FRACTION_CEILING or not LITRES_PER_LITRE.search(
            str(metric.get("observed_value"))):
        return False
    metric["observed_value"] = LITRES_PER_LITRE.sub("%", str(metric["observed_value"]))
    shown = str(metric.get("reference_range") or "")
    if LITRES_PER_LITRE.search(shown):
        metric["reference_range"] = LITRES_PER_LITRE.sub("%", shown)
    _flag_follows(metric)
    return True


def a_haemoglobin_alone(panel: Dict[str, Any]) -> bool:
    """Name a blood count that carries only a haemoglobin for what it is, in place.

    Args:
        panel: One report, corrected in place.

    Returns:
        Whether it was renamed.
    """
    metrics = panel.get("metrics") or []
    if canonical_panel(str(panel.get("panel_name"))) != A_FULL_BLOOD_COUNT or len(metrics) != 1:
        return False
    if parameter_named(metrics[0].get("name"), A_FULL_BLOOD_COUNT) != HAEMOGLOBIN:
        return False
    panel["panel_name"] = A_HAEMOGLOBIN_ALONE
    return True


def a_creatinine_alone(panel: Dict[str, Any]) -> bool:
    """Name a renal panel that carries only a creatinine for what it is, in place.

    Args:
        panel: One report, corrected in place.

    Returns:
        Whether it was renamed.
    """
    metrics = panel.get("metrics") or []
    if canonical_panel(str(panel.get("panel_name"))) != AN_ELECTROLYTES_AND_RENAL_FUNCTION or len(metrics) != 1:
        return False
    if parameter_named(metrics[0].get("name"), AN_ELECTROLYTES_AND_RENAL_FUNCTION) != CREATININE:
        return False
    panel["panel_name"] = A_CREATININE_ALONE
    return True


def _restated(text: str, word: str, was: str, now: str) -> Tuple[str, int]:
    """A passage with the figure it quotes after one word changed, where it quotes exactly one."""
    old, new = NUMBER.search(was), NUMBER.search(now)
    if not old or not new:
        return text, 0
    pattern = re.compile(rf"({word}s?\b[^.;\n]{{0,{HOW_FAR_A_FIGURE_SITS}}}?)(?<![\d.]){re.escape(old.group(0))}(?![\d])", re.I)
    if len(pattern.findall(text)) != 1:
        return text, 0
    return pattern.sub(lambda found: found.group(1) + new.group(0), text, count=1), 1


def the_prose_restated(visit: Dict[str, Any], quotes: List[Tuple[str, str, str]]) -> int:
    """Put a figure the visit quoted into its own prose and highlights as the panel now has it, in place.

    Args:
        visit: One encounter, whose prose is corrected in place.
        quotes: (word that names the figure, as it was, as it is).

    Returns:
        How many quotations were restated.
    """
    changed = 0

    def walk(holder: Any) -> None:
        nonlocal changed
        items = holder.items() if isinstance(holder, dict) else enumerate(holder)
        for key, value in list(items):
            if isinstance(value, str):
                for word, was, now in quotes:
                    value, did = _restated(value, word, was, now)
                    changed += did
                holder[key] = value
            elif isinstance(value, (dict, list)):
                walk(value)

    for field in ("note", "medications", "vitals", "_plan_item"):
        if isinstance(visit.get(field), (dict, list)):
            walk(visit[field])
    return changed


def _the_lipids_settled(metrics: List[Dict[str, Any]], kept: float,
                        counted: Counter) -> List[Tuple[str, str, str]]:
    """Make one lipid report agree with its own arithmetic, in place, and say what a note must restate.

    Args:
        metrics: The report's measurements.
        kept: The HDL, in mmol/L, the patient's implausibly low ones are written as.
        counted: What changed so far, added to.

    Returns:
        (word that names the figure, as it was, as it is) for each figure that moved.
    """
    counted["a non-HDL written as the whole number it is"] += a_whole_number_written_whole(metrics)
    quotes: List[Tuple[str, str, str]] = []
    found = the_lipid_panel_settled(metrics)
    if found:
        counted["a non-HDL written again"] += 1
        quotes.append(("non[\\u2010-\\u2015 -]*HDL cholesterol", found[0], found[1]))
    room = the_hdl_left_room_for_the_ldl(metrics)
    if room:
        counted["an HDL written again to leave room for its LDL"] += 1
        quotes.append(("HDL", room[0], room[1]))
        quotes.append(("non[\\u2010-\\u2015 -]*HDL cholesterol", room[2], room[3]))
    return quotes


def _the_low_hdl_raised(metrics: List[Dict[str, Any]], kept: float, counted: Counter) -> List[Tuple[str, str, str]]:
    """Raise one lipid report's implausibly low HDL, in place, and say what a note must restate."""
    raised = the_hdl_raised_to_a_plausible_one(metrics, kept)
    if raised:
        counted["an implausibly low HDL raised, its LDL and non-HDL lowered with it"] += 1
    return raised


def settled(visits: List[Dict[str, Any]]) -> Counter:
    """Make every panel of one patient's visits agree with its own arithmetic, in place.

    Args:
        visits: The patient's encounters.

    Returns:
        What changed.
    """
    counted: Counter = Counter()
    kept = the_hdl_a_patient_keeps(str(((visits or [{}])[0].get("metadata") or {}).get("mrn_no") or ""))
    for visit in visits:
        quotes: List[Tuple[str, str, str]] = []
        for panel in visit.get("lab_results") or []:
            metrics = panel.get("metrics") or []
            name = canonical_panel(str(panel.get("panel_name")))
            if a_haemoglobin_alone(panel):
                counted["a haemoglobin named for what it is"] += 1
            if a_creatinine_alone(panel):
                counted["a creatinine named for what it is"] += 1
            if name == A_LIPID_PROFILE:
                quotes.extend(_the_lipids_settled(metrics, kept, counted))
            if "lipid" in name.lower():
                quotes.extend(_the_low_hdl_raised(metrics, kept, counted))
            if name == A_FULL_BLOOD_COUNT:
                counted["a haematocrit unit corrected"] += the_haematocrit_unit_settled(metrics)
                moved = the_differential_settled(metrics)
                if moved:
                    counted["a differential rescaled to its white cell count"] += 1
                    quotes.extend(moved)
        if quotes:
            counted["a quotation restated in the note"] += the_prose_restated(visit, quotes)
    return +counted


PATIENT_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
# A lipid report under any of the names the corpus gives one: "Fasting Lipid Profile", "Lipid Panel".
AS_A_LIPID_REPORT = re.compile(r"(?:fasting\s+)?lipid", re.I)
THE_HIGHLIGHT_WORDS = (("HDL cholesterol", HDL), ("LDL cholesterol", LDL), ("Non-HDL cholesterol", NON_HDL))


def the_timeline_restated(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> int:
    """Put the HDL and the non-HDL a patient's timeline highlights quote as their panels now have them.

    A patient's expected timeline carries its own copy of each visit's lab highlights, and the corrections
    above wrote the figures again in the visit and not in that copy, so `PT000127`'s highlight still said
    "HDL cholesterol 2.5" over a panel that says 0.8.

    Args:
        patient: The patient, whose timeline is corrected in place.
        visits: Their encounters.

    Returns:
        How many figures were written again.
    """
    by_index = {visit["metadata"]["event_index"]: visit for visit in visits}
    changed = 0
    for entry in patient.get("expected_event_timeline") or []:
        visit = by_index.get(entry.get("event_index"))
        lines = ((entry.get("key_highlights") or {}).get("lab_highlights")) or []
        panels = [one for one in (visit or {}).get("lab_results") or []
                  if AS_A_LIPID_REPORT.search(str(one.get("panel_name")))]
        if not panels:
            continue
        held = _first_by_name(panels[0].get("metrics") or [], A_LIPID_PROFILE)
        for at, line in enumerate(lines):
            if not AS_A_LIPID_REPORT.match(str(line)):
                continue
            for word, name in THE_HIGHLIGHT_WORDS:
                shown = reading((held.get(name) or {}).get("observed_value"))
                found = re.search(rf"(?<![\w-]){re.escape(word)}\s+([\d.]+)", str(line))
                if shown is not None and found and abs(float(found.group(1)) - shown) > 0.05:
                    places = len(found.group(1).split(".")[1]) if "." in found.group(1) else 0
                    line = line[:found.start(1)] + f"{shown:.{places}f}" + line[found.end(1):]
                    changed += 1
            lines[at] = line
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort."""
    path = DATA_DIR / EMR_FILES[cohort]
    records = read(path)
    counted: Counter = Counter()
    for visits in records.values():
        counted += settled(visits)
    if counted and not dry_run:
        write(path, records)
    patients_path = DATA_DIR / PATIENT_FILES[cohort]
    patients = read(patients_path)
    restated = sum(the_timeline_restated(patient, records.get(patient["mrn_no"]) or [])
                   for patient in patients)
    if restated:
        counted["a highlight figure restated in a patient's timeline"] = restated
        if not dry_run:
            write(patients_path, patients)
    return dict(counted)


def main() -> None:
    """Let every panel agree with its own arithmetic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in EMR_FILES}, indent=1))


if __name__ == "__main__":
    main()
