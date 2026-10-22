"""
Gives every blood count its own red cells, derived rather than drawn from stock.

Fifty-six blood counts appear in both cohorts with the same abnormal figures, and nineteen more are
flagged as copied inside one cohort: eleven patients share a haematocrit of 34.2 with a haemoglobin
of 11.4 and a red cell count of 4.1, and their diagnoses are heart failure, a hypertensive emergency
and a postpartum depression. The figures are not wrong. They are somebody else's.

Redrawing them at random would be worse than leaving them. A blood count is five measurements and
four pieces of arithmetic on them, and the arithmetic is what a clinician reads: a mean cell volume
of 74 says iron deficiency or thalassaemia, one of 110 says B12 or alcohol, and the diagnosis beside
it has to agree. So nothing here is drawn freely. The haemoglobin stays, because other passes hold
it to a believable course. The mean cell volume and the mean cell haemoglobin concentration are
redrawn inside the class the record already puts them in -- a microcytic count stays microcytic, a
hypochromic one stays hypochromic -- and the haematocrit, the red cell count and the mean cell
haemoglobin follow from those by the definitions that tie them together:

    haematocrit  = haemoglobin x 100 / mean cell haemoglobin concentration
    red cells    = haematocrit x 10 / mean cell volume
    mean cell Hb = mean cell volume x mean cell haemoglobin concentration / 100

The differential is left exactly as it stands. Its lines have to sum to a hundred, each carries a
finding of its own, and some records report absolute counts where others report percentages; none of
the shared panels is a differential, so there is nothing there worth the risk of touching it.

Every draw is reproducible from the patient, the visit and the panel, so the same record always
yields the same count.

Usage:
    python src/sampling/draw_the_blood_count_from_its_parts.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.redraw_the_shared_panel import Restated, _restate_the_timeline, _restate_throughout

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

A_BLOOD_COUNT = re.compile(r"full blood count|complete blood count|\bFBC\b|\bCBC\b", re.I)
A_FIGURE = re.compile(r"^-?\d+(?:\.\d+)?")

# What each line of a blood count is called, and the names a note calls it by.
HAEMOGLOBIN = (re.compile(r"^(?:ha?emoglobin|hb)\b(?!a1)", re.I), ("hb", "haemoglobin", "hemoglobin"))
HAEMATOCRIT = (re.compile(r"^(?:h(?:a)?ematocrit|hct|pcv|packed cell volume)\b", re.I),
               ("haematocrit", "hematocrit", "hct", "packed cell volume", "pcv"))
RED_CELLS = (re.compile(r"^red (?:blood )?cell count|^rbc\b", re.I), ("red cell count", "rbc"))
CELL_VOLUME = (re.compile(r"^mean cell volume|^mean corpuscular volume|^mcv\b", re.I),
               ("mean cell volume", "mcv"))
CELL_HAEMOGLOBIN = (re.compile(r"^mean cell h(?:a)?emoglobin$|^mean corpuscular h(?:a)?emoglobin$"
                               r"|^mch$", re.I), ("mean cell haemoglobin", "mch"))
CELL_CONCENTRATION = (re.compile(r"^mean cell h(?:a)?emoglobin concentration|^mchc\b", re.I),
                      ("mean cell haemoglobin concentration", "mchc"))
DISTRIBUTION_WIDTH = (re.compile(r"^red cell distribution width|^rdw\b", re.I),
                      ("red cell distribution width", "rdw"))

# The differential is deliberately left alone. Its five lines have to sum to a hundred, each line
# carries a finding of its own -- a lymphopenia, an eosinophilia -- and some records report it as
# absolute counts rather than percentages. Redrawing it and then scaling the lines back to a hundred
# pushed a basophil count to forty-five per cent, which is a leukaemia. Nothing in the shared panels
# is a differential, so there is nothing here worth that risk.

# Each red cell measurement cut into the findings a clinician reads off it. A figure is redrawn
# inside its own rung, so a mean cell volume of 62 stays the marked microcytosis that suggests
# thalassaemia and one of 78 stays the mild one that suggests iron deficiency -- the rungs are what
# carries the degree, which a single normal range would have thrown away.
THE_RUNGS_OF_CELL_VOLUME = (55.0, 70.0, 80.0, 100.0, 115.0, 130.0)
THE_RUNGS_OF_CONCENTRATION = (28.0, 30.0, 32.0, 36.0, 37.0)
THE_RUNGS_OF_DISTRIBUTION_WIDTH = (10.5, 11.5, 14.5, 17.0, 24.0)
# Where inside its rung a figure is placed, as a share of the rung's width. Kept off the ends so a
# figure never sits on a boundary a clinician reads as the next finding along.
PLACED_WITHIN = (0.08, 0.92)



@dataclass
class Line:
    """One line of a blood count, and the metric holding it."""

    figure: float
    written: str
    unit: str
    metric: Dict[str, Any]
    aliases: Tuple[str, ...]


def _figure_and_unit(metric: Dict[str, Any]) -> Optional[Tuple[float, str, str]]:
    """The number a result was reported as, how it was written, and whatever followed it."""
    written = str(metric.get("observed_value") or "").strip()
    found = A_FIGURE.match(written)
    if found is None:
        return None
    return float(found.group(0)), found.group(0), written[found.end():].strip()


def _line(metrics: Sequence[Dict[str, Any]], named: Tuple[re.Pattern, Tuple[str, ...]]) -> Optional[Line]:
    """The line of a count this name refers to, where the count reports it."""
    pattern, aliases = named
    for metric in metrics:
        if pattern.match(str(metric.get("name") or "")):
            read = _figure_and_unit(metric)
            if read is not None:
                return Line(read[0], read[1], read[2], metric, aliases)
    return None


def a_reproducible_fraction(*keys: str) -> float:
    """A number in [0, 1), the same every time for the same keys."""
    digest = hashlib.sha256("|".join(keys).encode("utf-8")).hexdigest()[:12]
    return int(digest, 16) / float(1 << 48)


def the_rung_of(figure: float, rungs: Sequence[float]) -> Tuple[float, float]:
    """The rung a figure stands on: the pair of cut points it lies between.

    A figure on a cut point belongs to the rung above it, and one past either end belongs to the
    rung at that end.

    Args:
        figure: The figure read off the report.
        rungs: The cut points, ascending.

    Returns:
        The bottom and top of the rung.
    """
    for low, high in zip(rungs, rungs[1:]):
        if low <= figure < high:
            return low, high
    return (rungs[0], rungs[1]) if figure < rungs[0] else (rungs[-2], rungs[-1])


def within_the_same_rung(figure: float, rungs: Sequence[float], share: float) -> float:
    """A figure redrawn inside the rung it stands on, from a share that is the same every time.

    The result depends on the rung and the share alone, never on where in the rung the figure
    already sat. That is what makes the pass idempotent: run it again and every figure is already
    where this says it belongs. Deriving the move from the figure instead made each run move it
    further, so a count drifted out of its rung after enough passes.

    Args:
        figure: The figure read off the report, which chooses the rung.
        rungs: The cut points that divide this measurement into findings.
        share: Where inside the rung to land, in [0, 1).

    Returns:
        The redrawn figure.
    """
    low, high = the_rung_of(figure, rungs)
    kept = PLACED_WITHIN[0] + (PLACED_WITHIN[1] - PLACED_WITHIN[0]) * share
    return low + (high - low) * kept


def _as_written(figure: float, like: str) -> str:
    """One figure written to the precision the report wrote the old one to.

    The precision is read off the text, not the number: a width reported as "13.0" claims a decimal
    place and one reported as "13" does not, and both parse to the same float. Turning "7 %" into
    "6.0 %" claims a precision the laboratory never did, and "13.0 %" into "12 %" throws one away.
    """
    places = len(like.partition(".")[2])
    return f"{figure:.{places}f}"


def the_line_restated(line: Line, figure: float) -> Optional[Restated]:
    """Put a figure into one line of a count, reporting what a note should now say.

    Args:
        line: The line to write into, updated in place.
        figure: The figure it should hold.

    Returns:
        What a note quoting the old figure should now say, or `None` where the written
        value is unchanged.
    """
    was = line.written
    now = _as_written(figure, was)
    if now == was:
        return None
    line.metric["observed_value"] = f"{now} {line.unit}".strip()
    return Restated(line.aliases, line.unit, was, now)


def the_red_cells_redrawn(lines: Dict[str, Line], key: str) -> List[Restated]:
    """Redraw one count's red cell figures from the haemoglobin and its own morphology.

    The haemoglobin stays. A size and a concentration are drawn inside the bands the count already
    reports them in, and the haematocrit, the red cell count and the mean cell haemoglobin follow
    from them by the definitions that tie a blood count together.

    A short count reports no size and no concentration, only a haemoglobin, a haematocrit and a red
    cell count. Those three imply the other two, so the implied figures are what get redrawn and the
    three written ones follow: forty counts were shared between the cohorts because this pass had
    nothing to work from and left them alone.

    Args:
        lines: The count's lines, by name.
        key: What the draws are seeded from.

    Returns:
        What a note quoting these figures should now say.
    """
    haemoglobin = lines.get("haemoglobin")
    if haemoglobin is None or haemoglobin.figure <= 0:
        return []
    morphology = _the_morphology_of(lines, haemoglobin.figure)
    if morphology is None:
        return []
    volume, concentration = morphology
    # Rounded to the precision the report writes before anything is derived from them. Deriving
    # from the unrounded figures and then writing them rounded leaves the written count implying
    # slightly different numbers, so the next run of this pass computes something else again.
    wanted_volume = to_the_precision_of(
        within_the_same_rung(volume, THE_RUNGS_OF_CELL_VOLUME,
                             a_reproducible_fraction(key, "volume")), lines, "volume")
    wanted_concentration = to_the_precision_of(
        within_the_same_rung(concentration, THE_RUNGS_OF_CONCENTRATION,
                             a_reproducible_fraction(key, "concentration")), lines, "concentration")
    haematocrit = to_the_precision_of(
        haemoglobin.figure * 100.0 / wanted_concentration, lines, "haematocrit")
    wanted = {"volume": wanted_volume, "concentration": wanted_concentration,
              "haematocrit": haematocrit,
              "red cells": haematocrit * 10.0 / wanted_volume,
              "cell haemoglobin": wanted_volume * wanted_concentration / 100.0}
    restated = [the_line_restated(lines[name], figure) for name, figure in wanted.items() if name in lines]
    width = lines.get("width")
    if width is not None:
        restated.append(the_line_restated(width, within_the_same_rung(
            width.figure, THE_RUNGS_OF_DISTRIBUTION_WIDTH,
            a_reproducible_fraction(key, "width"))))
    return [item for item in restated if item]


def to_the_precision_of(figure: float, lines: Dict[str, Line], name: str) -> float:
    """One figure rounded to the number of places the report writes that line to.

    Args:
        figure: The figure computed.
        lines: The count's lines, read for how this one is written.
        name: Which line.

    Returns:
        The rounded figure, or the figure itself where the count does not report that line.
    """
    line = lines.get(name)
    if line is None:
        return figure
    return round(figure, len(line.written.partition(".")[2]))


def _the_morphology_of(lines: Dict[str, Line], haemoglobin: float) -> Optional[Tuple[float, float]]:
    """The red cell size and haemoglobin concentration this count reports or implies.

    Args:
        lines: The count's lines, by name.
        haemoglobin: The haemoglobin in g/dL.

    Returns:
        (size in femtolitres, concentration in g/dL), or `None` where the count says too little.
    """
    volume, concentration = lines.get("volume"), lines.get("concentration")
    haematocrit, red_cells = lines.get("haematocrit"), lines.get("red cells")
    size = volume.figure if volume is not None else None
    if size is None and haematocrit is not None and red_cells is not None and red_cells.figure > 0:
        size = haematocrit.figure * 10.0 / red_cells.figure
    strength = concentration.figure if concentration is not None else None
    if strength is None and haematocrit is not None and haematocrit.figure > 0:
        strength = haemoglobin * 100.0 / haematocrit.figure
    if size is None or strength is None or size <= 0 or strength <= 0:
        return None
    return size, strength


def the_lines_of(metrics: Sequence[Dict[str, Any]]) -> Dict[str, Line]:
    """Each red cell line of a count, by the name this pass calls it.

    Args:
        metrics: One panel's metrics.

    Returns:
        The lines the count reports, keyed by `haemoglobin`, `haematocrit`, `red cells`,
        `volume`, `cell haemoglobin`, `concentration` and `width`.
    """
    named = {"haemoglobin": HAEMOGLOBIN, "haematocrit": HAEMATOCRIT, "red cells": RED_CELLS,
             "volume": CELL_VOLUME, "cell haemoglobin": CELL_HAEMOGLOBIN,
             "concentration": CELL_CONCENTRATION, "width": DISTRIBUTION_WIDTH}
    found = {}
    for name, pattern in named.items():
        line = _line(metrics, pattern)
        if line is not None:
            found[name] = line
    return found


def redrawn(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Give every blood count in one record its own red cells and differential, in place.

    Args:
        patient: The patient, read so the written note can be restated with the figures.
        encounters: Their whole record, rewritten in place.

    Returns:
        How many counts were redrawn.
    """
    mrn = str(patient.get("mrn_no") or "")
    counts = 0
    for encounter in encounters:
        visit = str((encounter.get("metadata") or {}).get("event_index") or "")
        for position, panel in enumerate(encounter.get("lab_results") or []):
            if not A_BLOOD_COUNT.search(str(panel.get("panel_name") or "")):
                continue
            metrics = panel.get("metrics") or []
            key = f"{mrn}:{visit}:{position}"
            restated = the_red_cells_redrawn(the_lines_of(metrics), key)
            if not restated:
                continue
            _restate_throughout(encounter, restated)
            _restate_the_timeline(patient, encounter, restated)
            counts += 1
    return counts


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Redraw one cohort's blood counts."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    panels = people = 0
    for patient in patients:
        found = redrawn(patient, emr.get(patient["mrn_no"]) or [])
        panels += found
        people += bool(found)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return {"counts redrawn": panels, "patients": people}


def main() -> None:
    """Give every blood count its own red cells."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
