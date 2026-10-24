"""
Makes a kidney diagnosis say what the figure beside it says, and takes out the labels that say nothing.

Three faults, all in the names rather than the numbers.

A stage is arithmetic on the filtration rate -- stage 3 is 30 to 59, stage 5 is under 15 -- so a
visit reporting 17 and calling it stage 3, or reporting 81 and calling it stage 3, has named a stage
its own measurement contradicts. Fifty-three visits across twenty patients do. The rate is what was
measured, so the label follows it.

One patient's record carries a diagnosis that is not a diagnosis: "chronic kidney disease flare with
acute kidney injury flare (hip)". A sickle-cell crisis template has been pasted onto a kidney, site
and all. Where a real kidney diagnosis already sits beside it -- and it usually does -- the garbled
one is a duplicate and goes; where it is the only one, it becomes the thing it was trying to say.

And one prescription names a class rather than a drug: "an ACE inhibitor, 500 mg once daily", which
is nobody's dose of anything. It names the drug the class meant, at a dose that drug is given at.

Usage:
    python src/sampling/hold_the_kidney_label_to_its_rate.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.hold_the_kidney_on_its_level import A_FILTRATION_RATE
from sampling.hold_the_failing_kidney_to_its_course import AN_INJURY_ON_TOP

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

# What each stage of chronic kidney disease means, as a filtration rate. These are the thresholds the
# staging is defined by, so a label and a rate cannot disagree except by mistake.
THE_RATE_AT_EACH_STAGE: Tuple[Tuple[str, float, float], ...] = (
    ("1", 90.0, 10_000.0), ("2", 60.0, 89.0), ("3a", 45.0, 59.0), ("3b", 30.0, 44.0),
    ("4", 15.0, 29.0), ("5", 0.0, 14.0),
)
# A stage named without its half, which covers both halves of stage 3.
THE_BROAD_STAGE = {"3": (30.0, 59.0)}
# How a diagnosis names a stage, either way round.
A_STAGE_NAMED = re.compile(r"(?P<before>\b(?:ckd|chronic kidney disease)\b[^.;]{0,30}?\bstage\s*)"
                           r"(?P<stage>3a|3b|[1-5])"
                           r"|(?P<open>\bstage\s*)(?P<late>3a|3b|[1-5])(?P<after>[^.;]{0,30}?"
                           r"\b(?:ckd|chronic kidney disease)\b)", re.I)
# The word a stage is described by, which moves with the stage: a kidney cannot be at stage 2 and
# moderate, because moderate is what stage 3 means.
THE_WORD_FOR_EACH_STAGE = {"1": "normal or high", "2": "mildly decreased", "3a": "mild to moderate",
                           "3b": "moderate to severe", "3": "moderate", "4": "severe",
                           "5": "kidney failure"}
A_STALE_DESCRIPTOR = re.compile(r"\(\s*(?:normal or high|mildly decreased|mild to moderate|"
                                r"moderate to severe|moderately decreased GFR|moderate|severe|"
                                r"kidney failure|mild|stable)\s*\)", re.I)
A_FIGURE = re.compile(r"^-?\d+(?:\.\d+)?")

# A diagnosis built from a crisis template that was never about a kidney: a flare of a flare, with
# the site of somebody else's bone pain still attached.
A_GARBLED_KIDNEY_LABEL = re.compile(
    r"^chronic kidney disease (?:flare|acute kidney injury flare)\b.*$", re.I)
# What such a visit is, where the garbled label is the only one it has.
WHAT_IT_MEANT = "Acute kidney injury on chronic kidney disease"
# A real kidney diagnosis, which makes the garbled one beside it a duplicate.
A_REAL_KIDNEY_DIAGNOSIS = re.compile(r"\b(?:ckd|chronic kidney disease|acute kidney injury|"
                                     r"renal failure|uraemia|nephropathy)\b", re.I)

# A prescription that names a class instead of a drug, and the drug and dose it meant.
A_CLASS_NOT_A_DRUG = {"an ace inhibitor": ("lisinopril", 10.0, "mg")}

# Metformin is cleared by the kidney and accumulates to a lactic acidosis once filtration falls, so
# it is contraindicated below this rate. The record's own answer is the one it already prescribes
# this patient at the visits before: for a diabetic whose kidney has failed, insulin.
METFORMIN_NEEDS_FILTRATION_ABOVE = 30.0
METFORMIN = re.compile(r"^metformin", re.I)
WHAT_A_FAILED_KIDNEY_TAKES_INSTEAD = ("insulin glargine", 10.0, "units")

# Tenofovir disoproxil is cleared by the kidney and injures the proximal tubule, so a failing kidney
# is given the one antiretroviral in its class that is not: abacavir, at the dose it is given at.
# Tenofovir alafenamide is a different drug and is not swapped.
TENOFOVIR_NEEDS_FILTRATION_ABOVE = 30.0
TENOFOVIR_DISOPROXIL = re.compile(r"tenofovir(?!\s*alafenamide)|\bTDF\b|\bTLD\b", re.I)
WHAT_A_FAILING_KIDNEY_TAKES_INSTEAD = ("abacavir/lamivudine/dolutegravir", 1.0, "tablet")


def _figure_of(metric: Dict[str, Any]) -> Optional[float]:
    """The number a result was reported as."""
    found = A_FIGURE.match(str(metric.get("observed_value") or "").strip())
    return float(found.group(0)) if found else None


def the_rates_at(encounter: Dict[str, Any]) -> List[float]:
    """Every filtration rate this visit reported, in the order its panels report them."""
    return [figure for panel in encounter.get("lab_results") or []
            for metric in panel.get("metrics") or []
            if A_FILTRATION_RATE.match(str(metric.get("name") or ""))
            and (figure := _figure_of(metric)) is not None]


def the_rate_at(encounter: Dict[str, Any]) -> Optional[float]:
    """The filtration rate this visit reported, or `None` where it reported none."""
    rates = the_rates_at(encounter)
    return rates[0] if rates else None


def the_stage_for(rate: float) -> str:
    """The stage a filtration rate puts a kidney in."""
    return next(stage for stage, low, high in THE_RATE_AT_EACH_STAGE if low <= rate <= high)


def stage_holds(stage: str, rate: float) -> bool:
    """Whether a named stage is one this rate can be in."""
    named = stage.lower()
    if named in THE_BROAD_STAGE:
        low, high = THE_BROAD_STAGE[named]
        return low <= rate <= high
    return any(low <= rate <= high for name, low, high in THE_RATE_AT_EACH_STAGE if name == named)


def stage_named_by(match: re.Match) -> str:
    """The stage one match of `A_STAGE_NAMED` names, whichever way round it was written."""
    return match.group("stage") or match.group("late") or ""


def with_the_stage(written: str, instead: Callable[[str], Optional[str]]) -> str:
    """One passage with every chronic kidney stage it names put where it belongs.

    Args:
        written: The diagnosis or note section.
        instead: What one named stage should read as, or `None` to leave it as it is.

    Returns:
        The passage, with the stage and the word describing it both settled.
    """
    def put_right(match: re.Match) -> str:
        wanted = instead(stage_named_by(match))
        if wanted is None:
            return match.group(0)
        if match.group("stage"):
            return f"{match.group('before')}{wanted}"
        return f"{match.group('open')}{wanted}{match.group('after')}"

    restated = A_STAGE_NAMED.sub(put_right, written)
    # The word beside a stage describes that stage, so it follows whatever stage the string now
    # names -- whether this call moved it or an earlier one did.
    named = A_STAGE_NAMED.search(restated)
    if named is None:
        return restated
    word = THE_WORD_FOR_EACH_STAGE.get(stage_named_by(named).lower())
    return A_STALE_DESCRIPTOR.sub(f"({word})", restated) if word else restated


def restated_stage(written: str, rate: float) -> str:
    """One diagnosis with the stage it names put where the rate puts it."""
    return with_the_stage(written, lambda named: None if stage_holds(named, rate) else the_stage_for(rate))


def _kidney_diagnoses_settled(encounter: Dict[str, Any]) -> int:
    """Take out the garbled kidney labels, or say what one meant where it stands alone."""
    diagnoses = (encounter.get("metadata") or {}).get("diagnoses") or []
    garbled = [item for item in diagnoses if A_GARBLED_KIDNEY_LABEL.match(str(item.get("name") or ""))]
    if not garbled:
        return 0
    others = [item for item in diagnoses if item not in garbled]
    if any(A_REAL_KIDNEY_DIAGNOSIS.search(str(item.get("name") or "")) for item in others):
        encounter["metadata"]["diagnoses"] = others
        return len(garbled)
    kept, settled = [], 0
    for item in diagnoses:
        if item in garbled and not settled:
            kept.append({**item, "name": WHAT_IT_MEANT})
            settled = 1
        elif item not in garbled:
            kept.append(item)
    encounter["metadata"]["diagnoses"] = kept
    return len(garbled)


def _drugs_named(encounter: Dict[str, Any]) -> int:
    """Give a prescription that names a class the drug and dose it meant."""
    named = 0
    for order in encounter.get("medications") or []:
        meant = A_CLASS_NOT_A_DRUG.get(str(order.get("drug_name") or "").strip().lower())
        if not meant:
            continue
        order["drug_name"], order["dosage"], order["dosage_unit"] = meant
        named += 1
    return named


# Each drug a failing kidney cannot clear, the rate it needs, how it is named, and what is given
# instead.
WHAT_A_FAILING_KIDNEY_CANNOT_CLEAR = (
    (METFORMIN_NEEDS_FILTRATION_ABOVE, METFORMIN, WHAT_A_FAILED_KIDNEY_TAKES_INSTEAD),
    (TENOFOVIR_NEEDS_FILTRATION_ABOVE, TENOFOVIR_DISOPROXIL, WHAT_A_FAILING_KIDNEY_TAKES_INSTEAD),
)


def _drugs_the_kidney_can_take(encounter: Dict[str, Any], rate: Optional[float]) -> int:
    """Swap a prescription this kidney cannot clear for the one that visit should have written.

    Args:
        encounter: The visit, whose orders are rewritten in place.
        rate: The filtration rate it reported, or `None` where it reported none.

    Returns:
        How many prescriptions were swapped.
    """
    if rate is None:
        return 0
    swapped = 0
    for order in encounter.get("medications") or []:
        named = str(order.get("drug_name") or "").strip()
        for needs, pattern, instead in WHAT_A_FAILING_KIDNEY_CANNOT_CLEAR:
            if rate < needs and pattern.search(named):
                order["drug_name"], order["dosage"], order["dosage_unit"] = instead
                swapped += 1
                break
    return swapped


def settled(encounter: Dict[str, Any], baseline: Optional[float] = None) -> Dict[str, int]:
    """Put one visit's kidney labels and prescriptions right, in place.

    Args:
        encounter: The visit, rewritten in place.
        baseline: The chronic filtration this kidney had already settled at, where the visit codes
            an acute injury on top. A stage is a chronic label and the acute reading is a dip, so
            staging on the dip names a stage the kidney is not in once the injury passes.

    Returns:
        How many labels and prescriptions were put right, by kind.
    """
    counts = {"stages restated": 0,
              "garbled labels removed": _kidney_diagnoses_settled(encounter),
              "drugs named": _drugs_named(encounter),
              "drugs withdrawn": _drugs_the_kidney_can_take(encounter, the_rate_at(encounter))}
    rate = _the_chronic_rate_at(encounter, baseline)
    if rate is None:
        return counts
    for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or []:
        written = str(diagnosis.get("name") or "")
        restated = restated_stage(written, rate)
        if restated != written:
            diagnosis["name"] = restated
            counts["stages restated"] += 1
    note = (encounter.get("note") or {}).get("note") or {}
    for section, value in note.items():
        if isinstance(value, str):
            note[section] = restated_stage(value, rate)
    return counts


def _the_chronic_rate_at(encounter: Dict[str, Any], baseline: Optional[float]) -> Optional[float]:
    """The rate this visit's stage should be read off, which is not the acute one during an injury."""
    rates = the_rates_at(encounter)
    named = " ".join(str(item.get("name") or "")
                     for item in (encounter.get("metadata") or {}).get("diagnoses") or [])
    if AN_INJURY_ON_TOP.search(named):
        if baseline is not None:
            return baseline
        # An injury at the first visit in a record has no earlier baseline to read, and the first
        # figure of the stay is the injury itself. PT001264's single admission runs 10, 14, 19, 25
        # then 30 as the kidney recovers, so reading the first called a chronic stage 5 on a
        # filtration of 10 that the patient left at 30 -- a stage its own last figure denies, and
        # `check_diagnosis_contradiction` says so. The rate the patient goes home on is the one the
        # chronic label is about.
        return rates[-1] if rates else None
    return rates[0] if rates else None


def _chronic_baseline(encounters: List[Dict[str, Any]]) -> Dict[int, Optional[float]]:
    """For each visit, by position, the chronic filtration the record had reached before it."""
    dated = sorted(((parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or "")), at)
                    for at, encounter in enumerate(encounters)),
                   key=lambda item: -(item[0] if item[0] is not None else 0.0))
    baselines: Dict[int, Optional[float]] = {}
    settled_at: Optional[float] = None
    for _, at in dated:
        baselines[at] = settled_at
        encounter = encounters[at]
        named = " ".join(str(item.get("name") or "")
                         for item in (encounter.get("metadata") or {}).get("diagnoses") or [])
        rate = the_rate_at(encounter)
        if rate is None or AN_INJURY_ON_TOP.search(named) or not A_REAL_KIDNEY_DIAGNOSIS.search(named):
            continue
        settled_at = rate if settled_at is None else min(settled_at, rate)
    return baselines


def _cohort(path: Path, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's kidney labels."""
    emr = json.loads(path.read_text(encoding="utf-8"))
    totals: Dict[str, int] = {}
    for encounters in emr.values():
        baselines = _chronic_baseline(encounters)
        for at, encounter in enumerate(encounters):
            for what, many in settled(encounter, baselines.get(at)).items():
                totals[what] = totals.get(what, 0) + many
    if not dry_run:
        write(path, emr)
    return totals


def main() -> None:
    """Make every kidney label say what the figure beside it says."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
