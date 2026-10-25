"""
Gives a patient with sickle cell disease the haemoglobin the disease leaves them.

Sixteen patients whose problem list says sickle cell disease have haemoglobins of 12, 13 and 14 g/dL
through their records. Homozygous sickle cell disease is a chronic haemolytic anaemia: the steady
state runs about 6.5 to 9.5 g/dL, and a patient sitting at 13 does not have it. The high readings are
mostly the corpus's stock normal blood count -- 12.4 and 13.1 g/dL, the same two figures in hundreds
of patients -- pasted into a record that cannot hold them, which is why the distribution has two
humps: one where the disease puts it, one where the template does.

A reading too high for the disease is redrawn inside the band the disease allows, reproducibly from
the record number so no two patients share a figure, and a series inside one visit keeps its shape. A
visit that transfused the patient is allowed the higher band a transfusion really produces. The
haematocrit beside it is about three times the haemoglobin, so it moves with it rather than being
left to contradict it.

Nothing about the diagnosis moves. The record says sickle cell disease and the numbers now agree.

Usage:
    python src/sampling/hold_sickle_cell_haemoglobin.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# Homozygous disease, not the trait: somebody with sickle cell trait has a normal haemoglobin.
SICKLE_CELL_DISEASE = re.compile(r"sickle cell (?:disease|an(?:ae)?mia|crisis)|\bHbSS\b", re.I)
HAEMOGLOBIN = re.compile(r"^(?:ha?emoglobin|hb)$", re.I)
HAEMATOCRIT = re.compile(r"h(?:a)?ematocrit|^hct$|packed cell volume|^pcv$", re.I)
LEADING_NUMBER = re.compile(r"^\s*(\d+(?:[.,]\d+)?)")
# A visit that put blood into the patient, which does lift the haemoglobin for a while.
TRANSFUSED = re.compile(r"transfus|packed (?:red )?cells?|\bPRBC\b|exchange transfusion", re.I)
# Where the disease leaves the haemoglobin, in steady state and in the weeks after a transfusion.
IN_STEADY_STATE = (6.5, 9.5)
AFTER_A_TRANSFUSION = (8.5, 10.5)
# Above this the reading is higher than the disease allows.
TOO_HIGH_IN_STEADY_STATE = 10.5
TOO_HIGH_AFTER_A_TRANSFUSION = 11.5
# A haemoglobin written in grams per litre rather than per decilitre is ten times the figure.
PER_LITRE_ABOVE = 25.0
# A haematocrit runs about three times the haemoglobin as a percentage.
HAEMATOCRIT_MULTIPLE = 3.0
STEPS = 20
# How a passage names each analyte, and what a note may put between the name and the figure: a
# colon, "of", "rose to", a bracket. The name is required, because the figures these reports hold
# are also a dosing interval and a cell count -- a visit reporting a haemoglobin of 12 orders
# "ceftriaxone 2 g every 12" hours and reports "Urine microscopy: 12" white cells in the same note.
A_PASSAGE_NAMES_THE_HAEMOGLOBIN = r"(?:ha?emoglobin|\bHb\b)"
# A mean cell haemoglobin, a glycated one and a urine dipstick all carry the word, and none of them
# is the concentration in the blood. What stands in front of the name says which measurement it is.
NOT_THE_CONCENTRATION_IN_PROSE = re.compile(
    r"(?:mean (?:cell|corpuscular)|corpuscular|glyc(?:ated|osylated)|f[oe]etal|free|plasma|"
    r"urinary|urine)\s*$", re.I)
A_PASSAGE_NAMES_THE_HAEMATOCRIT = r"(?:h(?:a)?ematocrit|\bHct\b|packed cell volume|\bPCV\b)"
BEFORE_THE_FIGURE = r"[^\d\n]{0,14}?"
A_STATED_FIGURE = r"(\d+(?:\.\d+)?)"
# A passage and the report it quotes spell one reading two ways -- a note states a haemoglobin of
# `12.0` where its own report holds `12` -- so a quotation is recognised by what it measures rather
# than by how it is written, and is rewritten to read exactly as the report now does.
A_FIGURE_ROUNDS_WITHIN = 0.05
# A passage that calls its reading normal in the same breath -- "Hb 16.0 g/dL (normal)" -- has to
# stop calling it that once the reading is one the disease leaves. The word has to sit immediately
# after the figure and its unit, so that a reading beside "WBC normal" does not take that word.
A_READING_CALLED_NORMAL = re.compile(r"^\s*(?:g/dL)?\s*[(\[,;-]?\s*(normal)\b", re.I)
A_NORMAL_HAEMOGLOBIN_FROM = 12.0


class Restated(NamedTuple):
    """One analyte's figure, as a report wrote it and as it now reads."""

    names: str
    was: float
    now: str


def _value_of(metric: Dict[str, Any]) -> Optional[float]:
    """The number a result opens with, or `None` when it records none."""
    found = LEADING_NUMBER.match(str(metric.get("observed_value") or ""))
    return float(found.group(1).replace(",", "")) if found else None


def _as_written(metric: Dict[str, Any], value: float) -> str:
    """One result written back in the unit and shape the report used."""
    written = str(metric.get("observed_value") or "")
    unit = LEADING_NUMBER.sub("", written, count=1).strip()
    was = _value_of(metric) or 0.0
    if was > PER_LITRE_ABOVE:
        return f"{round(value * 10)} {unit}".strip()
    return f"{value:.1f} {unit}".strip()


def _in_grams_per_decilitre(value: float) -> float:
    """One haemoglobin in grams per decilitre, whichever unit the report wrote it in."""
    return value / 10.0 if value > PER_LITRE_ABOVE else value


def _within_the_band(key: str) -> float:
    """Where in its band a value sits, reproducibly from the key."""
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16)
    return (digest % (STEPS + 1)) / STEPS


def has_sickle_cell_disease(patient: Dict[str, Any]) -> bool:
    """Whether the problem list says this patient has the disease rather than the trait."""
    return bool(SICKLE_CELL_DISEASE.search(" ; ".join(str(condition) for condition
                                                      in patient.get("medical_conditions") or [])))


def _band_for(event: Dict[str, Any]) -> Tuple[Tuple[float, float], float]:
    """The band this visit's haemoglobin belongs in, and the reading above which it is too high."""
    if TRANSFUSED.search(json.dumps(event, ensure_ascii=False)):
        return AFTER_A_TRANSFUSION, TOO_HIGH_AFTER_A_TRANSFUSION
    return IN_STEADY_STATE, TOO_HIGH_IN_STEADY_STATE


def _the_figure_in(metric: Dict[str, Any]) -> str:
    """The figure a result opens with, as the report wrote it."""
    found = LEADING_NUMBER.match(str(metric.get("observed_value") or ""))
    return found.group(1) if found else ""


def the_figure_restated(prose: str, restated: Restated) -> str:
    """One passage with a named analyte's figure rewritten, and every other figure left alone.

    Args:
        prose: The passage.
        restated: The analyte, the figure its report used to hold and the figure it holds now.

    Returns:
        The passage, restated.
    """
    quoted = re.compile(rf"({restated.names}{BEFORE_THE_FIGURE}){A_STATED_FIGURE}", re.I)
    settled = prose
    for found in reversed(list(quoted.finditer(prose))):
        if abs(float(found.group(2)) - restated.was) > A_FIGURE_ROUNDS_WITHIN:
            continue
        if NOT_THE_CONCENTRATION_IN_PROSE.search(prose[:found.start(1)]):
            continue
        settled = _the_normality_settled(settled, found.end(2), float(restated.now))
        settled = settled[:found.start(2)] + restated.now + settled[found.end(2):]
    return settled


def _the_normality_settled(prose: str, closes: int, value: float) -> str:
    """One passage that stops calling its reading normal where the reading no longer is.

    Args:
        prose: The passage.
        closes: Where the reading's figure ends.
        value: The figure the report holds now.

    Returns:
        The passage, with a reading below the normal range called low instead of normal.
    """
    if value >= A_NORMAL_HAEMOGLOBIN_FROM:
        return prose
    found = A_READING_CALLED_NORMAL.match(prose[closes:])
    if found is None:
        return prose
    opens = closes + found.start(1)
    return prose[:opens] + "low" + prose[opens + len(found.group(1)):]


def the_passages_restated(holder: Any, restatements: Sequence[Restated]) -> int:
    """Rewrite every passage of a record that quotes a figure its reports no longer hold, in place.

    Args:
        holder: Any part of a record that holds prose, changed in place.
        restatements: The figures that moved.

    Returns:
        How many passages changed.
    """
    if isinstance(holder, dict):
        entries: Any = list(holder.items())
    elif isinstance(holder, list):
        entries = list(enumerate(holder))
    else:
        return 0
    changed = 0
    for key, value in entries:
        if not isinstance(value, str):
            changed += the_passages_restated(value, restatements)
            continue
        settled = value
        for restated in restatements:
            settled = the_figure_restated(settled, restated)
        if settled != value:
            holder[key] = settled
            changed += 1
    return changed


def the_substitutions_in(moved: Sequence[Restated]) -> Tuple[List[Restated], List[Restated]]:
    """The figures a passage can be restated from, and the ones too ambiguous to restate.

    Two reports at one visit can hold the same figure and want different ones -- a haematocrit of
    26.3 in two panels of one admission -- and a passage quoting it cannot be told which report it
    means, so that figure is left alone for a reading by hand.

    Args:
        moved: Every figure the visit's reports moved.

    Returns:
        The unambiguous substitutions, and the figures two reports could have written.
    """
    now_by: Dict[Tuple[str, float], str] = {}
    for item in moved:
        if not item.now or abs(item.was - float(item.now)) <= A_FIGURE_ROUNDS_WITHIN:
            continue
        if now_by.setdefault((item.names, item.was), item.now) != item.now:
            now_by[(item.names, item.was)] = ""
    return ([Restated(names, was, now) for (names, was), now in now_by.items() if now],
            [Restated(names, was, "") for (names, was), now in now_by.items() if not now])


def it_is_quoted_in(holder: Any, restated: Restated) -> bool:
    """Whether any passage here states this analyte at the figure its report used to hold.

    Args:
        holder: Any part of a record that holds prose.
        restated: The analyte and the figure a report has moved.

    Returns:
        `True` where a passage quotes it, so that a figure left for a hand is one worth reading.
    """
    quoted = re.compile(rf"{restated.names}{BEFORE_THE_FIGURE}{A_STATED_FIGURE}", re.I)
    return any(abs(float(found.group(1)) - restated.was) <= A_FIGURE_ROUNDS_WITHIN
               for found in quoted.finditer(json.dumps(holder, ensure_ascii=False)))


def _the_passages_settled(passages: Sequence[Any], settled: Sequence[Restated],
                          ambiguous: Sequence[Restated]) -> Counter:
    """Restate every passage that quotes a figure its reports have moved, in place."""
    done: Counter = Counter()
    restated = sum(the_passages_restated(holder, settled) for holder in passages)
    if restated:
        done["passages restated to the reading now reported"] = restated
    by_hand = sum(1 for item in ambiguous
                  if any(it_is_quoted_in(holder, item) for holder in passages))
    if by_hand:
        done["a figure two reports could have written, left for a reading by hand"] = by_hand
    return done


def the_planned_entry(patient: Dict[str, Any], index: Any) -> Optional[Dict[str, Any]]:
    """The planned timeline's entry for one visit, by the number it carries."""
    return next((entry for entry in patient.get("expected_event_timeline") or []
                 if entry.get("event_index") == index), None)


def hold(patient: Dict[str, Any], events: List[Dict[str, Any]]) -> Counter:
    """Redraw every haemoglobin too high for the disease and restate what quotes it, in place.

    Args:
        patient: The patient, read for the record number the draw is seeded from.
        events: The patient's encounters, corrected in place.

    Returns:
        What changed, by kind.
    """
    done: Counter = Counter()
    for event in events:
        done += _the_visit_held(patient, event)
    return done


def _the_visit_held(patient: Dict[str, Any], event: Dict[str, Any]) -> Counter:
    """Redraw one visit's haemoglobins, follow the haematocrit, and restate what quoted them."""
    readings = _haemoglobins_in(event)
    if not readings:
        return Counter()
    moved = _the_series_moved(patient, event, readings)
    if not moved:
        return Counter()
    done = Counter({"readings redrawn": len(moved)})
    for panel in event.get("lab_results") or []:
        moved += _the_haematocrit_followed(panel)
    planned = the_planned_entry(patient, event["metadata"].get("event_index"))
    passages = [holder for holder in (event.get("note"), planned) if holder is not None]
    return done + _the_passages_settled(passages, *the_substitutions_in(moved))


def _in_the_band(band: Tuple[float, float], key: str) -> float:
    """A figure inside the band the disease allows, reproducibly from the key."""
    low, high = band
    return low + (high - low) * _within_the_band(key)


def _the_reading_moved(metric: Dict[str, Any], value: float) -> Restated:
    """One haemoglobin written back at the figure the disease allows, in place."""
    was = _value_of(metric) or 0.0
    metric["observed_value"] = _as_written(metric, value)
    metric["is_abnormal"] = True
    return Restated(A_PASSAGE_NAMES_THE_HAEMOGLOBIN, was, _the_figure_in(metric))


def _the_series_moved(patient: Dict[str, Any], event: Dict[str, Any],
                      readings: List[Dict[str, Any]]) -> List[Restated]:
    """Bring one visit's haemoglobins inside the band the disease allows, in place.

    Args:
        patient: The patient, read for the record number the draw is seeded from.
        event: The visit, read for the band a transfusion there would allow.
        readings: The visit's haemoglobins, in the order the record holds them.

    Returns:
        How each figure that moved now reads.
    """
    band, ceiling = _band_for(event)
    key = f"{patient.get('mrn_no')}|{event['metadata'].get('event_index')}"
    anchor = _in_grams_per_decilitre(_value_of(readings[0]))
    if anchor >= ceiling:
        # One multiplier for the whole visit, so a haemoglobin climbing across an admission still
        # climbs by the same steps from where the disease leaves it.
        scale = _in_the_band(band, key) / anchor
        return [_the_reading_moved(metric, _in_grams_per_decilitre(_value_of(metric)) * scale)
                for metric in readings]
    # The visit opens on a haemoglobin the disease allows and reports a later one it does not: a
    # transfusion taking a patient from 3.8 to 16.0 g/dL is the stock normal count pasted in, not a
    # transfusion. Those readings are drawn one at a time, so the ones the disease allows stand.
    return [_the_reading_moved(metric, _in_the_band(band, f"{key}|{position}"))
            for position, metric in enumerate(readings)
            if _in_grams_per_decilitre(_value_of(metric)) >= ceiling]


def _haemoglobins_in(event: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every haemoglobin the visit reports, in the order the record holds them."""
    return [metric for panel in event.get("lab_results") or []
            for metric in panel.get("metrics") or []
            if HAEMOGLOBIN.match(str(metric.get("name") or "")) and _value_of(metric)]


def _the_haematocrit_followed(panel: Dict[str, Any]) -> List[Restated]:
    """Put the haematocrit at three times the haemoglobin beside it, in place.

    It is derived rather than scaled. Scaling keeps whatever disagreement was already there, and some
    of these reports had plenty: a haemoglobin of 16.4 g/dL beside a haematocrit of 28%, where three
    times the haemoglobin is 49.

    Args:
        panel: The report, corrected in place.

    Returns:
        How each haematocrit figure now reads.
    """
    haemoglobin = next((_value_of(metric) for metric in panel.get("metrics") or []
                        if HAEMOGLOBIN.match(str(metric.get("name") or "")) and _value_of(metric)), None)
    if haemoglobin is None:
        return []
    moved = []
    for metric in panel.get("metrics") or []:
        if not HAEMATOCRIT.search(str(metric.get("name") or "")) or _value_of(metric) is None:
            continue
        was = _value_of(metric) or 0.0
        unit = LEADING_NUMBER.sub("", str(metric.get("observed_value") or ""), count=1).strip()
        settled = _in_grams_per_decilitre(haemoglobin) * HAEMATOCRIT_MULTIPLE
        metric["observed_value"] = f"{settled:.1f} {unit}".strip()
        metric["is_abnormal"] = True
        moved.append(Restated(A_PASSAGE_NAMES_THE_HAEMATOCRIT, was, _the_figure_in(metric)))
    return moved


def hold_cohort(cohort: str, dry_run: bool) -> Counter:
    """Redraw every impossible sickle cell haemoglobin in one cohort.

    The planned timeline quotes the reports, so the patients file is written with the records.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        What changed, by kind.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        if not has_sickle_cell_disease(patient):
            continue
        done = hold(patient, emr.get(patient["mrn_no"]) or [])
        if done:
            tally += done
            tally["patients"] += 1
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return tally


def main() -> None:
    """Gives a patient with sickle cell disease the haemoglobin the disease leaves them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: dict(hold_cohort(cohort, arguments.dry_run))
                      for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
