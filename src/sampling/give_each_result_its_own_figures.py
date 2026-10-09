"""
Stops two patients sharing an abnormal result, without making either result say something else.

Thirty-eight abnormal panels appear in both cohorts with identical figures. Twenty-six hepatitis B
patients carry the same viral load of 2.4 x10^6; twelve urinary tract infections carry the same
dipstick and the same pyuria; three coagulation screens carry the same INR, the same prothrombin
time and the same activated partial thromboplastin time. Any model that learns from one cohort has
seen the other's results.

Redrawing them freely would be worse than leaving them. What each result means is the finding a
clinician reads off it, and that finding has to survive: a positive nitrite is a urinary tract
infection, a Gram-positive diplococcus is a pneumococcus, and an alanine transaminase of 62 is a
mild transaminitis while one of 1,800 is a hepatitis. So the redraw is bounded by what the result
already says:

- A figure with a numeric reference range is redrawn inside the rung it stands on. The rungs come
  from the range itself -- below it, inside it, up to twice it, up to five times, up to ten, beyond
  -- so a mild derangement stays mild and a gross one stays gross.
- A dipstick grade moves among the grades that still record the finding, never to trace or negative.
- A microscopy count moves inside the band above its reference range, keeping the ceiling the
  laboratory reports.
- A viral load keeps its order of magnitude, give or take one.
- Anything qualitative -- positive, reactive, the organism a Gram stain shows -- is never touched.
  It is not a measurement with a range, it is the diagnosis.

Only panels that two patients share are redrawn, and only the results that are flagged abnormal,
because those are what make the panel recognisable.

Usage:
    python src/sampling/give_each_result_its_own_figures.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.draw_the_blood_count_from_its_parts import (
    a_reproducible_fraction,
    within_the_same_rung,
)
from sampling.redraw_the_shared_panel import Restated, _restate_the_timeline, _restate_throughout

DATA_DIR = ROOT / "data"
COHORTS = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# A panel is recognisable by the results it flags abnormal, and only once there are a few of them.
A_PANEL_IS_RECOGNISABLE_BY = 3

# The lines another pass owns. A blood count's red cell figures are derived from one another, and
# moving one here would leave that count contradicting itself.
DRAWN_BY_THE_BLOOD_COUNT = re.compile(
    r"^(?:ha?emoglobin|hb)\b(?!a1)|^(?:h(?:a)?ematocrit|hct|pcv|packed cell volume)\b"
    r"|^red (?:blood )?cell count|^rbc\b|^mean (?:cell|corpuscular)|^mcv\b|^mch\b|^mchc\b"
    r"|^red cell distribution width|^rdw\b", re.I)
# A blood gas is three readings the Henderson-Hasselbalch equation ties together, so redrawing one of
# them on its own breaks the other two. `make_the_result_say_what_happened` owns them.
TIED_TOGETHER_BY_AN_EQUATION = re.compile(
    r"^ph\b|^arterial ph|^pco2|^paco2|^pco\u2082|^paco\u2082|^partial pressure of carbon dioxide"
    r"|^po2|^pao2|^po\u2082|^partial pressure of oxygen|^bicarb|^hco3|^hco\u2083|^base excess"
    r"|^standard bicarb|^oxygen saturation|^lactate", re.I)

A_NUMBER = re.compile(r"^(-?\d[\d,]*(?:\.\d+)?)")
A_RANGE = re.compile(r"^\s*(-?\d[\d,]*(?:\.\d+)?)\s*[-–]\s*(-?\d[\d,]*(?:\.\d+)?)")
A_CEILING = re.compile(r"^\s*<\s*(-?\d[\d,]*(?:\.\d+)?)")
A_GRADE = re.compile(r"^([1-4])\+$")
A_COUNT_PER_FIELD = re.compile(r"^(\d+)\s*[-–]\s*(\d+)(/.*)$")
AN_ORDER_OF_MAGNITUDE = re.compile(r"^(\d+(?:\.\d+)?)\s*(x\s*10\^)(\d+)(.*)$", re.I)

# The steps a clinician reads a figure through once it leaves its reference range. They are close
# together near the range and far apart beyond it, because that is where the meaning is: a potassium
# of 6.8 is an emergency and one of 5.3 is a note to repeat it, while an alanine transaminase of
# 1,800 and one of 2,500 are the same hepatitis. The ladder has no ceiling, because a cerebrospinal
# white cell count of 4,600 against a normal of under 5 is a thousandfold and still a real reading.
THE_STEPS_ABOVE_NORMAL = (1.05, 1.15, 1.3, 1.5, 2.0, 3.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0,
                          500.0, 1000.0, 2500.0, 5000.0, 20000.0)
# And below it, for the same reason: an albumin of 30 against a normal of 35 is a moderate
# hypoalbuminaemia and one of 8 is not survivable; a sodium of 118 is a moderate hyponatraemia and
# one of 108 is a seizure.
THE_STEPS_BELOW_NORMAL = (0.1, 0.25, 0.4, 0.55, 0.7, 0.8, 0.875, 0.95)
# A dipstick records a finding from one plus to four; trace and negative do not record it at all.
# A grade moves by one step at most: two plus of protein is a proteinuria and four is nephrotic.
THE_GRADES_THAT_RECORD_A_FINDING = ("1+", "2+", "3+", "4+")
A_GRADE_MOVES_BY_AT_MOST = 1
# A viral load keeps its order of magnitude give or take one, which is the difference between a
# high load and a very high one rather than between an infection and none.
THE_ORDER_MOVES_BY_AT_MOST = 1
A_MANTISSA_LIES_BETWEEN = (1.0, 9.9)
# A reference range that is not a range at all but an absence. Only against one of these is a figure
# in scientific notation a titre: a white cell count of 14.4 x10^9/L is written the same way and is
# not a titre, and moving its exponent turns a leucocytosis into a fatal leucopenia.
NOTHING_SHOULD_BE_THERE = re.compile(r"not detected|undetectable|negative|no organisms|absent|nil", re.I)


def _figure_of(written: str) -> Optional[float]:
    """The number a result opens with, however it is punctuated."""
    found = A_NUMBER.match(written.strip())
    return float(found.group(1).replace(",", "")) if found else None


def the_reference_of(metric: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    """The normal range a result is reported against, where it has a numeric one."""
    written = str(metric.get("reference_range") or "").strip()
    span = A_RANGE.match(written)
    if span:
        return float(span.group(1).replace(",", "")), float(span.group(2).replace(",", ""))
    ceiling = A_CEILING.match(written)
    if ceiling:
        return 0.0, float(ceiling.group(1).replace(",", ""))
    return None


def the_rungs_of(reference: Tuple[float, float]) -> Tuple[float, ...]:
    """The steps a figure passes through, above and below its reference range.

    Args:
        reference: The lowest and highest normal.

    Returns:
        The cut points, ascending, from nothing to far above normal.
    """
    low, high = reference
    below = tuple(low * step for step in THE_STEPS_BELOW_NORMAL) if low > 0 else ()
    above = tuple(high * step for step in THE_STEPS_ABOVE_NORMAL)
    return (0.0, *below, low, high, *above)


def a_figure_redrawn(written: str, metric: Dict[str, Any], share: float) -> Optional[str]:
    """One numeric result redrawn inside the rung it stands on.

    Args:
        written: The result as the report wrote it.
        metric: The result, read for its reference range.
        share: Where inside the rung to land, in [0, 1).

    Returns:
        The redrawn result, or `None` where it cannot be read as a figure with a range.
    """
    reference = the_reference_of(metric)
    figure = _figure_of(written)
    if reference is None or figure is None:
        return None
    wanted = within_the_same_rung(figure, the_rungs_of(reference), share)
    places = len(A_NUMBER.match(written.strip()).group(1).partition(".")[2])
    unit = written.strip()[A_NUMBER.match(written.strip()).end():]
    return f"{wanted:,.{places}f}{unit}" if "," in written else f"{wanted:.{places}f}{unit}"


def a_grade_redrawn(written: str, share: float) -> Optional[str]:
    """One dipstick grade moved by a single step, never out of the grades that record a finding."""
    found = A_GRADE.match(written.strip())
    if found is None:
        return None
    at = int(found.group(1)) - 1
    step = int(share * (2 * A_GRADE_MOVES_BY_AT_MOST + 1)) - A_GRADE_MOVES_BY_AT_MOST
    wanted = min(len(THE_GRADES_THAT_RECORD_A_FINDING) - 1, max(0, at + step))
    return THE_GRADES_THAT_RECORD_A_FINDING[wanted]


def a_count_per_field_redrawn(written: str, metric: Dict[str, Any], share: float) -> Optional[str]:
    """One microscopy count moved inside the band above its reference range.

    The ceiling the laboratory reports is kept -- "to 50 per high power field" is what the slide was
    read to -- and the floor moves, because the floor is what says how heavy the pyuria is.
    """
    found = A_COUNT_PER_FIELD.match(written.strip())
    reference = the_reference_of(metric)
    if found is None or reference is None:
        return None
    floor, ceiling, per = int(found.group(1)), int(found.group(2)), found.group(3)
    if floor <= reference[1] or floor >= ceiling:
        return None
    wanted = int(reference[1] + 1 + share * (ceiling - reference[1] - 2))
    return f"{wanted}-{ceiling}{per}"


def an_order_of_magnitude_redrawn(written: str, metric: Dict[str, Any],
                                  share: float) -> Optional[str]:
    """One titre redrawn, keeping its order of magnitude give or take one.

    Only a figure reported against an absence is a titre. A blood count is written in the same
    notation and is not one.
    """
    if not NOTHING_SHOULD_BE_THERE.search(str(metric.get("reference_range") or "")):
        return None
    found = AN_ORDER_OF_MAGNITUDE.match(written.strip())
    if found is None:
        return None
    low, high = A_MANTISSA_LIES_BETWEEN
    mantissa = low + (high - low) * share
    order = int(found.group(3)) + (int(share * (2 * THE_ORDER_MOVES_BY_AT_MOST + 1))
                                   - THE_ORDER_MOVES_BY_AT_MOST)
    return f"{mantissa:.1f} {found.group(2).strip()}{max(1, order)}{found.group(4)}"


def redrawn_result(metric: Dict[str, Any], key: str) -> Optional[str]:
    """One abnormal result redrawn without changing what it says.

    Args:
        metric: The result, read for its value and its reference range.
        key: What the draw is seeded from.

    Returns:
        The new value, or `None` where nothing here may be moved.
    """
    written = str(metric.get("observed_value") or "")
    share = a_reproducible_fraction(key, str(metric.get("name") or ""))
    for redraw in (lambda: an_order_of_magnitude_redrawn(written, metric, share),
                   lambda: a_count_per_field_redrawn(written, metric, share),
                   lambda: a_grade_redrawn(written, share),
                   lambda: a_figure_redrawn(written, metric, share)):
        found = redraw()
        if found is not None and found != written:
            return found
    return None


def the_signature_of(panel: Dict[str, Any]) -> Optional[Tuple[Tuple[str, str], ...]]:
    """What makes one panel recognisable: the results it flags abnormal, with their figures."""
    flagged = tuple(sorted((str(metric.get("name") or ""), str(metric.get("observed_value") or ""))
                           for metric in panel.get("metrics") or [] if metric.get("is_abnormal")))
    return flagged if len(flagged) >= A_PANEL_IS_RECOGNISABLE_BY else None


def signatures_shared_across(corpora: Sequence[Dict[str, Any]]) -> Set[Tuple[Tuple[str, str], ...]]:
    """Every abnormal panel more than one patient carries, across both cohorts together.

    Args:
        corpora: Each cohort's visits, by record number.

    Returns:
        The signatures worth redrawing.
    """
    carried: Dict[Tuple[Tuple[str, str], ...], Set[str]] = defaultdict(set)
    for emr in corpora:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for panel in encounter.get("lab_results") or []:
                    signature = the_signature_of(panel)
                    if signature is not None:
                        carried[signature].add(mrn)
    return {signature for signature, who in carried.items() if len(who) > 1}


def redrawn(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
            shared: Set[Tuple[Tuple[str, str], ...]]) -> int:
    """Give this record's shared abnormal panels figures of their own, in place.

    Args:
        patient: The patient, read so the written note can be restated with the figures.
        encounters: Their whole record, rewritten in place.
        shared: The panel signatures more than one patient carries.

    Returns:
        How many panels were redrawn.
    """
    mrn = str(patient.get("mrn_no") or "")
    panels = 0
    for encounter in encounters:
        visit = str((encounter.get("metadata") or {}).get("event_index") or "")
        for position, panel in enumerate(encounter.get("lab_results") or []):
            if the_signature_of(panel) not in shared:
                continue
            restated = _one_panel_redrawn(panel, f"{mrn}:{visit}:{position}")
            if not restated:
                continue
            _restate_throughout(encounter, restated)
            _restate_the_timeline(patient, encounter, restated)
            panels += 1
    return panels


def _one_panel_redrawn(panel: Dict[str, Any], key: str) -> List[Restated]:
    """Redraw the abnormal results of one panel, reporting what a note should now say."""
    restated = []
    for metric in panel.get("metrics") or []:
        name = str(metric.get("name") or "")
        if not metric.get("is_abnormal") or DRAWN_BY_THE_BLOOD_COUNT.match(name) \
                or TIED_TOGETHER_BY_AN_EQUATION.match(name):
            continue
        wanted = redrawn_result(metric, key)
        if wanted is None:
            continue
        was = str(metric.get("observed_value") or "")
        metric["observed_value"] = wanted
        restated.append(Restated((str(metric.get("name") or "").lower(),), "",
                                 _written_figure(was), _written_figure(wanted)))
    return restated


def _written_figure(written: str) -> str:
    """The figure a result opens with, as the report wrote it, for restating a note."""
    found = A_NUMBER.match(written.strip())
    return found.group(1) if found else written.strip()


def _cohort_files() -> Dict[str, Tuple[Path, Path]]:
    """Each cohort's patient and visit files."""
    return {cohort: (DATA_DIR / patients, DATA_DIR / emr)
            for cohort, (patients, emr) in COHORTS.items()}


def main() -> None:
    """Give every shared abnormal panel figures of its own."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    files = _cohort_files()
    loaded = {cohort: (json.loads(patients.read_text(encoding="utf-8")),
                       json.loads(emr.read_text(encoding="utf-8")))
              for cohort, (patients, emr) in files.items()}
    # Sharing is a fact about the corpus, not about one half of it: a panel one training patient and
    # one evaluation patient carry is shared even though neither cohort repeats it.
    shared = signatures_shared_across([emr for _, emr in loaded.values()])
    report = {}
    for cohort, (patients, emr) in loaded.items():
        panels = people = 0
        for patient in patients:
            found = redrawn(patient, emr.get(patient["mrn_no"]) or [], shared)
            panels += found
            people += bool(found)
        report[cohort] = {"panels redrawn": panels, "patients": people}
        if not arguments.dry_run:
            write(files[cohort][1], emr)
            write(files[cohort][0], patients)
    print(json.dumps({"signatures shared": len(shared), **report}, indent=1))


if __name__ == "__main__":
    main()
