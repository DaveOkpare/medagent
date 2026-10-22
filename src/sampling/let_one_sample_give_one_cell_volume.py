"""Let one blood sample report one mean cell volume.

A mean cell volume is a red-cell index: the blood count measures it, and the haematocrit, the red
cell count and the mean cell haemoglobin are arithmetic on it. The corpus also reports it inside
two panels that read it rather than measure it -- the iron studies, where a microcytosis is what
sends you looking for ferritin, and the liver function tests, where a macrocytosis is what alcohol
leaves behind. Eighty-three of those copies give a figure no blood count of their own encounter
holds: an iron study reading 68 fL beside a count of 57, which is the same sample reported twice
and differently.

The blood count is the measurement, so the copy is brought to it -- to the nearest of its draws,
so a microcytic iron study lands on the microcytic count rather than on an arbitrary day of the
stay. `is_abnormal` is recomputed against the range beside it, and the two note sentences that
quote the old figure are corrected with it. The finding survives in every case, because the blood
count was already microcytic wherever the iron study said so.

One record is the other way round. EV000104's liver panel and its own narrative both describe a
macrocytosis of 108 fL in a man with alcohol use disorder, and none of his three blood counts
rises above 97. There the count is what is wrong, and raising it means raising what follows from
it: the mean cell haemoglobin is the volume times the concentration, and the red cell count is the
haematocrit over the volume, so both are rewritten from the panel's own figures.

Usage:
    python src/sampling/let_one_sample_give_one_cell_volume.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.clinical_text import folded
from data.corpus_files import write
from data.lab_values import outside_range, reading

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

# The panel that measures the index, as against the panels that quote it.
THE_COUNT_THAT_MEASURES_IT = "Full Blood Count"
IT_IS_A_CELL_VOLUME = ("mcv", "mean cell volume", "mean corpuscular volume")
# How a note names the finding the index carries, which is what a corrected value must not
# contradict. A panel reporting a macrocytosis nobody wrote down is a figure; one the narrative
# calls a macrocytosis is a finding.
AS_THE_NOTE_NAMES_THE_FINDING = re.compile(r"(?i)macrocyt|microcyt|anisocyt")
# How a note quotes the index, so a corrected panel does not leave the prose behind.
AS_THE_NOTE_QUOTES_IT = re.compile(
    r"(?i)((?:MCV|mean cell volume)[^0-9\n]{0,12})(\d+(?:\.\d+)?)(\s*fL)")

# The one record whose blood count is the line that disagrees, as
# (patient, event, the count's own volume, what the count should read).
AS_THE_COUNT_SHOULD_READ: Tuple[Tuple[str, int, str, Dict[str, str]], ...] = (
    ("EV000104", 10, "97 fL", {"Mean Cell Volume": "108 fL",
                               "Mean Cell Haemoglobin": "36.2 pg",
                               "Red Blood Cell Count": "3.84 x10^12/L"}),
)


def _the_volumes_of(encounter: Dict[str, Any], measured: bool) -> List[Dict[str, Any]]:
    """Every cell-volume metric of one encounter, from the measuring panel or from the others.

    Args:
        encounter: One EMR event.
        measured: True for the blood count's own, False for the panels that quote it.

    Returns:
        The metrics, in the order the record holds them.
    """
    found = []
    for panel in encounter.get("lab_results") or ():
        name = (panel.get("panel_name") or "").strip()
        if (name == THE_COUNT_THAT_MEASURES_IT) != measured:
            continue
        found.extend(metric for metric in panel.get("metrics") or ()
                     if folded(metric.get("name") or "") in IT_IS_A_CELL_VOLUME)
    return found


def the_nearest_of(volumes: List[Dict[str, Any]], quoted: Optional[float]) -> Optional[str]:
    """The measured volume closest to the one quoted, as the blood count writes it.

    Args:
        volumes: The blood count's own cell-volume metrics.
        quoted: The figure the quoting panel gives.

    Returns:
        The recorded value, or `None` when none can be read.
    """
    readable = [metric for metric in volumes if reading(metric.get("observed_value")) is not None]
    if not readable or quoted is None:
        return None
    nearest = min(readable, key=lambda metric: abs(reading(metric["observed_value"]) - quoted))
    return nearest["observed_value"]


def _the_prose_of(encounter: Dict[str, Any]) -> str:
    """Every note field of one encounter, run together for searching."""
    note = (encounter.get("note") or {}).get("note") or {}
    return " ".join(written for written in note.values() if isinstance(written, str))


def the_finding_survives(metric: Dict[str, Any], instead: str) -> bool:
    """Whether replacing this metric's value leaves it on the same side of its own range.

    A copy of the index is being corrected, not reinterpreted. Bringing a liver panel's 108 fL to
    a blood count of 94 turns a macrocytosis into a normal result, which is right where nothing in
    the record calls it a macrocytosis and wrong where the narrative does; the caller consults this
    together with what the prose says.

    Args:
        metric: The metric as recorded.
        instead: The value it would take.

    Returns:
        Whether the finding is the same either way.
    """
    limits = metric.get("reference_range")
    was = outside_range(metric.get("observed_value"), limits)
    becomes = outside_range(instead, limits)
    return was is None or becomes is None or was == becomes


def the_prose_requoted(encounter: Dict[str, Any], was: float, instead: str, tally: Counter) -> int:
    """Rewrite any note sentence quoting the figure that has just changed.

    Args:
        encounter: One EMR event, corrected in place.
        was: The figure the panel used to hold.
        instead: The value it holds now.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many note fields changed.
    """
    figure = reading(instead)
    if figure is None:
        return 0
    note = (encounter.get("note") or {}).get("note") or {}
    changed = 0
    for field, written in note.items():
        if not isinstance(written, str):
            continue
        settled = AS_THE_NOTE_QUOTES_IT.sub(
            lambda found: (f"{found.group(1)}{instead.split()[0]}{found.group(3)}"
                           if reading(found.group(2)) == was else found.group(0)), written)
        if settled != written:
            note[field] = settled
            tally["a note quoting the cell volume the panel has given up"] += 1
            changed += 1
    return changed


def the_copies_settled(encounter: Dict[str, Any], tally: Counter) -> int:
    """Bring every quoted cell volume of one encounter to the count that measured it.

    Args:
        encounter: One EMR event, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many metrics changed.
    """
    measured = _the_volumes_of(encounter, measured=True)
    quoted = _the_volumes_of(encounter, measured=False)
    if not measured or not quoted:
        return 0
    prose = _the_prose_of(encounter)
    recorded = {reading(metric.get("observed_value")) for metric in measured}
    changed = 0
    for metric in quoted:
        figure = reading(metric.get("observed_value"))
        if figure in recorded:
            continue
        instead = the_nearest_of(measured, figure)
        if instead is None or instead == metric.get("observed_value"):
            continue
        if not the_finding_survives(metric, instead) and AS_THE_NOTE_NAMES_THE_FINDING.search(prose):
            tally["a count the narrative's own finding contradicts, left for a reading"] += 1
            continue
        metric["observed_value"] = instead
        _the_abnormality_recomputed(metric)
        tally["a cell volume no blood count of its own encounter holds"] += 1
        changed += 1
        changed += the_prose_requoted(encounter, figure, instead, tally)
    return changed


def _the_abnormality_recomputed(metric: Dict[str, Any]) -> None:
    """Set `is_abnormal` from the metric's own value and range, where the two can be compared."""
    beyond = outside_range(metric.get("observed_value"), metric.get("reference_range"))
    if beyond is not None:
        metric["is_abnormal"] = beyond


def the_count_corrected(emr: Dict[str, Any], tally: Counter) -> int:
    """Raise the one blood count whose own note and liver panel both outvote it.

    Args:
        emr: One cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many metrics changed.
    """
    changed = 0
    for mrn, event_index, written, instead in AS_THE_COUNT_SHOULD_READ:
        events = emr.get(mrn) or []
        if not 1 <= event_index <= len(events):
            continue
        for panel in events[event_index - 1].get("lab_results") or ():
            if (panel.get("panel_name") or "").strip() != THE_COUNT_THAT_MEASURES_IT:
                continue
            metrics = {metric.get("name"): metric for metric in panel.get("metrics") or ()}
            volume = metrics.get("Mean Cell Volume")
            if not volume or volume.get("observed_value") not in (written, instead["Mean Cell Volume"]):
                continue
            for name, value in instead.items():
                metric = metrics.get(name)
                if metric is None or metric.get("observed_value") == value:
                    continue
                metric["observed_value"] = value
                _the_abnormality_recomputed(metric)
                tally["a blood count its own record says is macrocytic"] += 1
                changed += 1
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    changed = the_count_corrected(emr, tally)
    for events in emr.values():
        for encounter in events:
            changed += the_copies_settled(encounter, tally)
    if changed and not dry_run:
        write(path, emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrections")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
