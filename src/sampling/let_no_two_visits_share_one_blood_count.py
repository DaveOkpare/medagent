"""Let no two visits report the same blood count, and let the eval cohort keep its own.

One hundred and eighty-two blood counts in this corpus are reported, line for line, at more than one
visit. Fifty-six of those are shared between the train cohort and the eval cohort, which is the
serious half: a held-out record whose haemoglobin, haematocrit, red cell count, cell volume and cell
concentration all appear in a training record is not held out in any useful sense.

`draw_the_blood_count_from_its_parts` was written for exactly this and does not fix it. Its draw is
seeded from the patient, the visit and the panel's position, and two counts with the same haemoglobin
in the same morphology class can still land on the same rung, so running it rewrites two thousand and
thirty-four counts and leaves fifty-six cross-cohort duplicates standing -- measured, it moves the
shared total from one hundred and eighty-two to one hundred and ninety, eight of them collisions it
makes itself. The churn is not worth a fault it does not remove, which is why that pass has been left
unrun through several rounds of this cleanup. This pass is the narrow version of it.

Only the duplicates move. For each count shared by more than one visit, the first occurrence stays
and every later one is redrawn, with the salt increased until the count it lands on is one no visit
in either cohort holds. Where a duplicate spans the cohorts the eval visit is the one that stays, so
the held-out side of the corpus is never the side that moves.

The arithmetic is not reinvented. The draw is `draw_the_blood_count_from_its_parts`'s own, so the
haemoglobin never moves, a microcytic count stays microcytic, a hypochromic one stays hypochromic,
and the haematocrit, the red cell count and the mean cell haemoglobin still follow from the volume
and the concentration by the definitions that tie them together. The differential is not touched: no
shared count is a differential. Each draw is trialled on a copy of the panel before it is applied,
because writing a figure into a line is how that machinery reports it, and a trial that collided
would otherwise have already overwritten the count.

Usage:
    python src/sampling/let_no_two_visits_share_one_blood_count.py [--dry-run]
"""

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import outside_range
from sampling.draw_the_blood_count_from_its_parts import (
    A_BLOOD_COUNT,
    the_lines_of,
    the_red_cells_redrawn,
)
from sampling.redraw_the_shared_panel import _restate_the_timeline, _restate_throughout

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}
# The lines that make a count the same count. A panel reporting fewer than four of them is not
# distinctive enough for two visits sharing it to mean anything.
THE_LINES_THAT_IDENTIFY_A_COUNT = ("haemoglobin", "haematocrit", "red cells", "volume",
                                   "concentration", "cell haemoglobin")
ENOUGH_LINES_TO_IDENTIFY_A_COUNT = 4
# The eval cohort is the one held out, so where a count spans the two it is the train visit that
# moves and the eval visit that stays.
THE_COHORT_THAT_KEEPS_ITS_COUNT = "eval"
HOW_MANY_SALTS_TO_TRY = 64

COUNTS_SHARED_BY_MORE_THAN_ONE_VISIT = 182
OF_THOSE_SHARED_ACROSS_THE_COHORTS = 56


class AVisitsCount(NamedTuple):
    """One blood count, and where in the corpus it is reported."""

    cohort: str
    mrn: str
    at: int
    position: int


def the_signature_of(metrics: Sequence[Dict[str, Any]]) -> Optional[Tuple[Tuple[str, str], ...]]:
    """What makes one blood count the same count as another.

    Args:
        metrics: One panel's metrics.

    Returns:
        The identifying lines and the figures they report, or `None` when the panel reports too
        few of them to be worth comparing.
    """
    lines = the_lines_of(metrics)
    found = tuple(sorted((name, str(lines[name].metric.get("observed_value") or ""))
                         for name in THE_LINES_THAT_IDENTIFY_A_COUNT if name in lines))
    return found if len(found) >= ENOUGH_LINES_TO_IDENTIFY_A_COUNT else None


def the_counts_of(cohort: str, patients: Sequence[Dict[str, Any]],
                  emr: Dict[str, Any]) -> List[Tuple[AVisitsCount, Dict[str, Any]]]:
    """Every blood count one cohort reports, with where it sits.

    Args:
        cohort: "main" or "eval".
        patients: That cohort's patients.
        emr: That cohort's charts.

    Returns:
        Each count's place and its panel, in a stable order.
    """
    found: List[Tuple[AVisitsCount, Dict[str, Any]]] = []
    for patient in patients:
        mrn = str(patient["mrn_no"])
        for encounter in emr.get(mrn) or []:
            at = (encounter.get("metadata") or {}).get("event_index")
            for position, panel in enumerate(encounter.get("lab_results") or []):
                if not A_BLOOD_COUNT.search(str(panel.get("panel_name") or "")):
                    continue
                if the_signature_of(panel.get("metrics") or []) is None:
                    continue
                found.append((AVisitsCount(cohort, mrn, int(at or 0), position), panel))
    return found


def the_count_that_moves(shared: Sequence[AVisitsCount]) -> List[AVisitsCount]:
    """Which visits reporting one shared count have to be redrawn.

    The eval cohort keeps its own, so a count spanning the two leaves the held-out visit alone.

    Args:
        shared: Every visit reporting the same count.

    Returns:
        All but the one that stays, in a stable order.
    """
    ordered = sorted(shared, key=lambda one: (one.cohort != THE_COHORT_THAT_KEEPS_ITS_COUNT,
                                              one.mrn, one.at, one.position))
    return ordered[1:]


def the_count_made_its_own(patient: Dict[str, Any], encounter: Dict[str, Any],
                           panel: Dict[str, Any], where: AVisitsCount,
                           taken: set) -> Optional[Tuple[Tuple[str, str], ...]]:
    """Redraw one count until it is one no visit in either cohort reports.

    Args:
        patient: The patient, so a quoted figure in the plan follows.
        encounter: The visit, so a quoted figure in the note follows.
        panel: The count, rewritten in place once a draw lands clear.
        where: Where this count sits, which seeds the draw.
        taken: Every signature already in use, added to when a draw lands.

    Returns:
        The signature it now reports, or `None` when no salt in range landed clear.
    """
    metrics = panel.get("metrics") or []
    for salt in range(1, HOW_MANY_SALTS_TO_TRY + 1):
        key = f"{where.mrn}:{where.at}:{where.position}:u{salt}"
        trial = copy.deepcopy(metrics)
        if not the_red_cells_redrawn(the_lines_of(trial), key):
            return None
        landed = the_signature_of(trial)
        if landed is None or landed in taken:
            continue
        restated = the_red_cells_redrawn(the_lines_of(metrics), key)
        _restate_throughout(encounter, restated)
        _restate_the_timeline(patient, encounter, restated)
        the_flags_settled(metrics)
        taken.add(landed)
        return landed
    return None


def the_flags_settled(metrics: Sequence[Dict[str, Any]]) -> int:
    """Let each line's abnormal flag follow the figure it now reports.

    The machinery that writes a figure into a line does not touch the flag beside it, and a redrawn
    haematocrit or mean cell haemoglobin can cross its own reference range. Every metric in this
    corpus agrees with its own range before this pass runs, so each one it moves is brought back to
    agreeing.

    Args:
        metrics: One panel's metrics, corrected in place.

    Returns:
        How many flags moved.
    """
    settled = 0
    for metric in metrics:
        abnormal = outside_range(metric.get("observed_value"), metric.get("reference_range"))
        if abnormal is None or abnormal == bool(metric.get("is_abnormal")):
            continue
        metric["is_abnormal"] = abnormal
        settled += 1
    return settled


def _the_encounter(emr: Dict[str, Any], where: AVisitsCount) -> Optional[Dict[str, Any]]:
    """The visit one count sits in.

    Args:
        emr: That cohort's charts.
        where: Where the count sits.

    Returns:
        The encounter, or `None` when the chart does not hold it.
    """
    return next((one for one in emr.get(where.mrn) or []
                 if (one.get("metadata") or {}).get("event_index") == where.at), None)


def _both_cohorts(dry_run: bool) -> Dict[str, int]:
    """Settle the whole corpus, because a shared count is shared across the two cohorts.

    Args:
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    held: Dict[str, Dict[str, Any]] = {}
    for cohort, (patients_file, emr_file) in COHORT_FILES.items():
        held[cohort] = {
            "patients": json.loads((DATA_DIR / patients_file).read_text()),
            "emr": json.loads((DATA_DIR / emr_file).read_text()),
        }
        held[cohort]["by_mrn"] = {str(one["mrn_no"]): one
                                  for one in held[cohort]["patients"]}
    places: Dict[Tuple[Tuple[str, str], ...], List[AVisitsCount]] = {}
    panels: Dict[AVisitsCount, Dict[str, Any]] = {}
    for cohort in COHORT_FILES:
        for where, panel in the_counts_of(cohort, held[cohort]["patients"], held[cohort]["emr"]):
            signature = the_signature_of(panel.get("metrics") or [])
            places.setdefault(signature, []).append(where)
            panels[where] = panel
    taken = set(places)
    counted: Dict[str, int] = {}
    for signature, shared in sorted(places.items(), key=lambda kv: len(kv[1])):
        if len(shared) < 2:
            continue
        for where in the_count_that_moves(shared):
            encounter = _the_encounter(held[where.cohort]["emr"], where)
            patient = held[where.cohort]["by_mrn"].get(where.mrn)
            if encounter is None or patient is None:
                continue
            landed = the_count_made_its_own(patient, encounter, panels[where], where, taken)
            key = ("a count another visit also reported" if landed
                   else "COUNTS NO DRAW COULD SEPARATE")
            counted[key] = counted.get(key, 0) + 1
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        for cohort, (patients_file, emr_file) in COHORT_FILES.items():
            write(DATA_DIR / patients_file, held[cohort]["patients"])
            write(DATA_DIR / emr_file, held[cohort]["emr"])
    return counted


def main() -> None:
    """Let no two visits report the same blood count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_both_cohorts(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
