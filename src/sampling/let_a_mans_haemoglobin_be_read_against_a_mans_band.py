"""Judge a man's haemoglobin against a man's band, and let the prose that quotes it follow.

Three hundred and thirteen haemoglobins of 11.5 to 12.9 g/dL in adult men are flagged normal, 229 in
the train cohort and 84 in the eval, because the band printed beside them is `11.5-16.5 g/dL` --
the generic band the corpus writes for about eight thousand other counts -- or a woman's
`12.0-16.0`. Below 13.0 g/dL a man is anaemic by the WHO's definition, and the corpus itself prints
`13.0-17.0 g/dL` for adult men 89 times in the eval cohort alone. 215 visits hold at least one.

The record, not the arithmetic, says which side is wrong, and it says it in three ways.

    The note calls the count normal                  13 visits
        "full blood count within normal limits (haemoglobin 12.8 g/dL)", "haemoglobin 12.0 g/dL
        (normal)", "baseline investigations were unremarkable: Hb 12.2". A man at those figures
        is not normal, and a note that argues from the figure is arguing from the stock normal
        the template pasted in. The figure moves to the bottom of a man's band, the whole series
        by the same step so a stay keeps its shape, the red cells follow it as a blood count's
        arithmetic requires, and every sentence that quoted it is restated.
    The note says anaemia, or says nothing              202 visits
        "mild anaemia of chronic disease" beside 11.9 flagged normal; or a count the note never
        mentions. The figure is the panel's and the band is what moves: every haemoglobin of the
        visit is judged against `13.0-17.0 g/dL`, the flag follows it, a quoted generic band
        beside the figure follows it, a count called "(normal)" in the same breath is called low,
        and a planned highlight that says the full blood count was within normal limits says the
        haemoglobin was mildly low.

Left alone, and measured: the 1,152 women at the generic band. A woman at 11.5 to 11.9 g/dL is a
half-gram under the WHO's 12.0, which published adult intervals differ by more than, and the flag
agrees with the band printed beside it. A man's count below 11.5 is flagged already, and the band
beside it is not what says so.

Usage:
    python src/sampling/let_a_mans_haemoglobin_be_read_against_a_mans_band.py [--dry-run]
"""

import argparse
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.lab_values import BAND, outside_range, reading
from sampling.draw_the_blood_count_from_its_parts import (
    a_reproducible_fraction, the_line_restated, the_lines_of, the_red_cells_redrawn)
from sampling.follow_into_the_pilot_extract import follow_into_the_pilot_extract
from sampling.hold_sickle_cell_haemoglobin import (
    A_PASSAGE_NAMES_THE_HAEMOGLOBIN, NOT_THE_CONCENTRATION_IN_PROSE, PER_LITRE_ABOVE, HAEMOGLOBIN)
from sampling.let_an_adults_result_be_judged_against_an_adults_band import (
    every_metric_of, the_age_at)
from sampling.redraw_the_shared_panel import _restate_the_timeline, _restate_throughout

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

AN_ADULT = 18.0
# The WHO's anaemia threshold for an adult man, and the band the corpus prints for one.
A_MANS_FLOOR = 13.0
A_MANS_BAND = "13.0-17.0 g/dL"
# A band whose floor sits between these is the generic band or a woman's, and is not a man's.
GENERIC_FLOOR_FROM = 11.5
# Where in the bottom of a man's range a moved visit lands, as a share of this width above the floor.
THE_BOTTOM_OF_THE_RANGE = 0.6
# The dash a note writes a quoted band with: a hyphen, a non-breaking hyphen or an en dash.
A_DASH = "[-‑–]"
THE_FULL_BLOOD_COUNT_WAS_NORMAL = ("Full Blood Count: within normal limits",
                                   "Complete Blood Count: within normal limits")

# A sentence that calls a quoted haemoglobin normal, and words that say otherwise.
NORMAL_WORDS = re.compile(
    r"normal|unremarkable|within (?:the )?reference|reassuring|no anaemia|no anemia", re.I)
LOW_WORDS = re.compile(r"an(?:a)?emi|low|fell|drop|decreas|reduc", re.I)
AN_ANAEMIA = re.compile(
    r"(?<!no )(?<!not )(?<!without )(?<!nor )an(?:a)?emi[ac]|low (?:ha?emoglobin|Hb)|pallor|\bpale\b"
    r"|(?:ha?emoglobin|Hb)[^.\n]{0,40}\b(?:low|fell|dropped|fall)", re.I)
A_QUOTED_FIGURE = re.compile(rf"{A_PASSAGE_NAMES_THE_HAEMOGLOBIN}[^\d\n]{{0,14}}?(\d+(?:\.\d+)?)", re.I)

# What the corpus is held to, so that a test can hold the corpus to it.
RESULTS_IN_THE_CLASS = 313
VISITS_IN_THE_CLASS = 215
VISITS_WHOSE_NOTE_CALLS_IT_NORMAL = 13


def the_figure_of(metric: Dict[str, Any]) -> Optional[float]:
    """A haemoglobin in grams per decilitre, or `None` where it is written in grams per litre.

    Args:
        metric: The result.

    Returns:
        The figure, or `None`.
    """
    value = reading(metric.get("observed_value"))
    return value if value is not None and value < PER_LITRE_ABOVE else None


def the_haemoglobins_of(visit: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every haemoglobin a visit reports in grams per decilitre, in place.

    Args:
        visit: The visit.

    Returns:
        The metrics, as the visit holds them.
    """
    return [metric for metric in every_metric_of(visit)
            if HAEMOGLOBIN.match(str(metric.get("name") or "").strip())
            and the_figure_of(metric) is not None]


def the_floor_of(metric: Dict[str, Any]) -> Optional[float]:
    """The lower limit of the band printed beside a result, or `None` where it prints none.

    Args:
        metric: The result.

    Returns:
        The limit.
    """
    band = BAND.match(str(metric.get("reference_range") or ""))
    return reading(band.group(1)) if band else None


def it_is_a_generic_band(metric: Dict[str, Any]) -> bool:
    """Whether the band beside a haemoglobin is the generic one or a woman's, not a man's.

    Args:
        metric: The result.

    Returns:
        `True` where its floor is between 11.5 and 13.0 and it names no age or sex.
    """
    floor = the_floor_of(metric)
    written = str(metric.get("reference_range") or "")
    return floor is not None and GENERIC_FLOOR_FROM <= floor < A_MANS_FLOOR \
        and not re.search(r"age|female|infant|child", written, re.I)


def it_calls_a_mans_low_count_normal(metric: Dict[str, Any]) -> bool:
    """Whether a count under a man's floor is flagged normal against a band that is not his.

    Args:
        metric: The result.

    Returns:
        `True` where it does.
    """
    figure = the_figure_of(metric)
    return (figure is not None and figure < A_MANS_FLOOR and it_is_a_generic_band(metric)
            and not metric.get("is_abnormal"))


def the_visit_is_a_mans_in_the_class(patient: Dict[str, Any], visit: Dict[str, Any]) -> bool:
    """Whether an adult man's visit holds a haemoglobin read against a band that is not his.

    Args:
        patient: The patient, read for their sex and age.
        visit: The visit.

    Returns:
        `True` where it does.
    """
    if patient.get("sex") != "M" or the_age_at(patient, visit) < AN_ADULT:
        return False
    return any(it_calls_a_mans_low_count_normal(metric) for metric in the_haemoglobins_of(visit))


def _sentences(prose: str) -> List[str]:
    """A passage cut at its full stops, semicolons and line ends."""
    return re.split(r"(?<=[.;])\s+|\n+", prose)


def _the_prose_of(visit: Dict[str, Any]) -> str:
    """Every sentence of a visit's note, joined."""
    note = (visit.get("note") or {}).get("note") or {}
    return "\n".join(text for text in note.values() if isinstance(text, str))


def the_note_calls_the_count_normal(visit: Dict[str, Any]) -> bool:
    """Whether a sentence quotes one of the visit's haemoglobins and calls it normal.

    Args:
        visit: The visit.

    Returns:
        `True` where a sentence names a haemoglobin at a figure the panel holds and also says it
        was normal, unremarkable or within reference, with nothing in the sentence saying low.
    """
    held = [the_figure_of(metric) for metric in the_haemoglobins_of(visit)]
    for sentence in _sentences(_the_prose_of(visit)):
        if not NORMAL_WORDS.search(sentence) or LOW_WORDS.search(sentence):
            continue
        for found in A_QUOTED_FIGURE.finditer(sentence):
            if NOT_THE_CONCENTRATION_IN_PROSE.search(sentence[:found.start()]):
                continue
            if any(abs(float(found.group(1)) - figure) <= 0.05 for figure in held):
                return True
    return False


def the_record_asserts_anaemia(patient: Dict[str, Any], visit: Dict[str, Any]) -> bool:
    """Whether the visit's note or its planned entry says anaemia, pallor or a low haemoglobin.

    Args:
        patient: The patient, whose planned entry is read.
        visit: The visit.

    Returns:
        `True` where it does.
    """
    planned = _the_planned_entry_of(patient, visit) or {}
    return bool(AN_ANAEMIA.search(_the_prose_of(visit))
                or AN_ANAEMIA.search(json.dumps(planned, ensure_ascii=False)))


def how_the_visit_is_settled(patient: Dict[str, Any], visit: Dict[str, Any]) -> str:
    """Which side of a visit's haemoglobins the record says is wrong.

    Args:
        patient: The patient.
        visit: The visit.

    Returns:
        `figure` where the note calls the count normal and nothing says anaemia, `band` otherwise.
    """
    if the_record_asserts_anaemia(patient, visit):
        return "band"
    return "figure" if the_note_calls_the_count_normal(visit) else "band"


def _a_mans_band_written_like(written: str) -> str:
    """A man's band, with the dash the band it replaces was written with."""
    dash = next((mark for mark in ("‑", "–") if mark in written), "-")
    return A_MANS_BAND.replace("-", dash)


def _the_band_brought_to_the_man(metric: Dict[str, Any]) -> bool:
    """Write a man's band over a generic one beside one haemoglobin, and settle its flag."""
    if not it_is_a_generic_band(metric):
        return False
    metric["reference_range"] = _a_mans_band_written_like(str(metric["reference_range"]))
    flag = outside_range(metric.get("observed_value"), A_MANS_BAND)
    if flag is not None:
        metric["is_abnormal"] = flag
    return True


def the_quoted_band_followed(text: str, was: str, now: str = A_MANS_BAND) -> str:
    """One passage with a band quoted beside a haemoglobin, written as the band it now has.

    Args:
        text: The passage.
        was: The band as it was printed beside the report, such as `11.5-16.5 g/dL`.
        now: The band the report now prints.

    Returns:
        The passage, with the band after a haemoglobin figure restated and the dash kept.
    """
    low, high = (re.escape(part) for part in re.split(A_DASH, was.replace(" g/dL", ""), maxsplit=1))
    quoted = re.compile(
        rf"({A_PASSAGE_NAMES_THE_HAEMOGLOBIN}[^\n]{{0,60}}?\((?:reference(?: range)?:? |ref\.? )?)"
        rf"{low}\s*({A_DASH})\s*{high}((?:\s*g/dL)?\))", re.I)
    low_now, high_now = now.replace(" g/dL", "").split("-")
    return quoted.sub(lambda found: f"{found.group(1)}{low_now}{found.group(2)}{high_now}{found.group(3)}",
                      text)


A_READING_CALLED_NORMAL = re.compile(
    rf"({A_PASSAGE_NAMES_THE_HAEMOGLOBIN}[^\d\n]{{0,14}}?)(\d+(?:\.\d+)?)"
    r"((?:\s*g/dL)?\s*[(\[,;-]?\s*)normal\b", re.I)


def _the_normal_word_settled(text: str, figures: List[float]) -> str:
    """One passage that stops calling a man's low haemoglobin normal, the figure left as written."""
    def settle(found: re.Match) -> str:
        quoted = float(found.group(2))
        if NOT_THE_CONCENTRATION_IN_PROSE.search(text[:found.start()]) or \
                not any(abs(quoted - figure) <= 0.05 for figure in figures):
            return found.group(0)
        return f"{found.group(1)}{found.group(2)}{found.group(3)}low"
    return A_READING_CALLED_NORMAL.sub(settle, text)


def _the_prose_of_a_moved_band(patient: Dict[str, Any], visit: Dict[str, Any],
                               figures: List[float], bands: List[str]) -> int:
    """Follow a band that moved into the sentences that quote the figure or the band."""
    changed = 0
    planned = _the_planned_entry_of(patient, visit)
    holders = [(visit.get("note") or {}).get("note") or {}, planned or {}]
    for holder in holders:
        for field, written in list(holder.items()):
            if not isinstance(written, str):
                continue
            settled = _the_normal_word_settled(written, figures)
            for band in bands:
                settled = the_quoted_band_followed(settled, band)
            if settled != written:
                holder[field] = settled
                changed += 1
    return changed


def _the_planned_entry_of(patient: Dict[str, Any], visit: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The planned timeline's entry for one visit, or `None`."""
    index = (visit.get("metadata") or {}).get("event_index")
    return next((entry for entry in patient.get("expected_event_timeline") or []
                 if entry.get("event_index") == index), None)


def the_band_brought_to_the_man(patient: Dict[str, Any], visit: Dict[str, Any]) -> Dict[str, int]:
    """Judge every haemoglobin of one man's visit against a man's band, in place.

    Args:
        patient: The patient, whose planned timeline follows the visit.
        visit: The visit.

    Returns:
        How many results moved band, how many flags followed and how many passages were restated.
    """
    bands, figures, flags = [], [], 0
    for metric in the_haemoglobins_of(visit):
        was_flag = metric.get("is_abnormal")
        band_was = str(metric.get("reference_range") or "")
        if _the_band_brought_to_the_man(metric):
            bands.append(band_was)
            figures.append(the_figure_of(metric))
            flags += metric.get("is_abnormal") != was_flag
    restated = _the_prose_of_a_moved_band(patient, visit, figures, bands) if bands else 0
    return {"haemoglobins read against a man's band": len(bands), "flags that followed": flags,
            "passages that followed": restated + _the_highlight_corrected(patient, visit, figures)}


def _the_highlight_corrected(patient: Dict[str, Any], visit: Dict[str, Any],
                             figures: List[float]) -> int:
    """Say a mildly low haemoglobin where the planned entry said the count was within limits."""
    low = [figure for figure in figures if figure < A_MANS_FLOOR]
    planned = _the_planned_entry_of(patient, visit)
    highlights = ((planned or {}).get("key_highlights") or {}).get("lab_highlights") or []
    if not low or not planned:
        return 0
    changed = 0
    for position, text in enumerate(highlights):
        if text in THE_FULL_BLOOD_COUNT_WAS_NORMAL:
            highlights[position] = f"{text.split(':')[0]}: Hemoglobin {min(low):g} g/dL (mild anemia)"
            changed += 1
    return changed


def _the_shift_for(patient: Dict[str, Any], visit: Dict[str, Any], figures: List[float]) -> float:
    """The step that lifts a visit's lowest count to the bottom of a man's range, reproducibly."""
    key = f"{patient.get('mrn_no')}|{(visit.get('metadata') or {}).get('event_index')}"
    target = A_MANS_FLOOR + 0.2 + THE_BOTTOM_OF_THE_RANGE * a_reproducible_fraction(key, "man") * 0.5
    return target - min(figures)


def the_figures_spelled_both_ways(restated: List[Any]) -> List[Any]:
    """Each restated figure, and the same figure as a note writes it with or without a decimal.

    A report holds `12` where its note says `12.0`, and a restatement matched on the string alone
    would leave the note arguing from the figure it no longer has.

    Args:
        restated: The figures a report moved, as the report wrote them.

    Returns:
        Those figures followed by their other spellings.
    """
    others = []
    for item in restated:
        if "." not in item.was:
            others.append(replace(item, was=f"{item.was}.0", now=f"{float(item.now):.1f}"))
        elif item.was.endswith(".0"):
            others.append(replace(item, was=item.was[:-2], now=f"{float(item.now):.0f}"))
    return restated + others


def the_figure_moved_into_a_mans_range(patient: Dict[str, Any], visit: Dict[str, Any]) -> int:
    """Lift a visit's low haemoglobins into a man's range and restate what quotes them, in place.

    The whole series moves by one step, so a stay keeps its shape, and each blood count's red cells
    are redrawn from the figure it now holds.

    Args:
        patient: The patient, read for the record number the step is seeded from.
        visit: The visit.

    Returns:
        How many haemoglobins moved.
    """
    low = [figure for figure in map(the_figure_of, the_haemoglobins_of(visit))
           if figure is not None and figure < A_MANS_FLOOR]
    if not low:
        return 0
    step = _the_shift_for(patient, visit, low)
    restated, moved = [], 0
    for position, panel in enumerate(visit.get("lab_results") or []):
        lines = the_lines_of(panel.get("metrics") or [])
        line = lines.get("haemoglobin")
        if line is None or line.figure >= A_MANS_FLOOR or line.figure >= PER_LITRE_ABOVE:
            continue
        key = f"{patient.get('mrn_no')}:{(visit.get('metadata') or {}).get('event_index')}:{position}"
        item = the_line_restated(line, line.figure + step)
        if item is not None:
            restated.append(item)
            moved += 1
        # The lines cache their figure, so the count is read again before its red cells follow it.
        lines = the_lines_of(panel.get("metrics") or [])
        restated += the_red_cells_redrawn(lines, key)
        for settled in lines.values():
            flag = outside_range(settled.metric.get("observed_value"),
                                 settled.metric.get("reference_range"))
            if flag is not None:
                settled.metric["is_abnormal"] = flag
    restated = the_figures_spelled_both_ways(restated)
    _restate_throughout(visit, restated)
    _restate_the_timeline(patient, visit, restated)
    return moved


def _the_record_settled(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Settle every haemoglobin of one man's record that is read against a band that is not his."""
    totals: Dict[str, int] = {}
    for visit in visits:
        if not the_visit_is_a_mans_in_the_class(patient, visit):
            continue
        how = how_the_visit_is_settled(patient, visit)
        if how == "figure":
            counted = {"haemoglobins moved into a man's range": the_figure_moved_into_a_mans_range(
                patient, visit)}
        else:
            counted = the_band_brought_to_the_man(patient, visit)
        counted[f"visits settled by moving the {how}"] = 1
        for kind, count in counted.items():
            totals[kind] = totals.get(kind, 0) + count
    return totals


def the_extract_settled(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> int:
    """Settle one record of the pilot extract, which holds only the visits a session cites.

    Args:
        patient: The extract's copy of the patient.
        visits: The visits it holds.

    Returns:
        How many things changed.
    """
    return sum(_the_record_settled(patient, visits).values())


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort."""
    patients_file, chart_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patients_file)
    charts = read(DATA_DIR / chart_file)
    totals: Dict[str, int] = {}
    for patient in patients:
        if patient.get("sex") != "M":
            continue
        for kind, count in _the_record_settled(patient, charts.get(patient["mrn_no"]) or []).items():
            totals[kind] = totals.get(kind, 0) + count
    if not dry_run:
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / patients_file, patients)
    return totals


def main() -> None:
    """Judge a man's haemoglobin against a man's band."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report: Dict[str, Any] = {cohort: _cohort(cohort, arguments.dry_run)
                              for cohort in COHORT_FILES}
    report["pilot extract"] = follow_into_the_pilot_extract(the_extract_settled,
                                                            arguments.dry_run)
    print(json.dumps(report, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
