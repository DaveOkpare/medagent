"""
Moves a serial laboratory report's results into the field the record reads them from.

The admissions pass wrote its repeat draws in whatever shape the sentence suggested -- a dict under
`results`, a dict under `values`, one analyte per key (`potassium_mmol_L: 4.2`), or a whole panel as
one string -- and named the panel under `test`, `test_name` or `panel`. None of that reaches
`metrics`, so 272 reports sit in the record with a panel name of "None" and no readable result at
all, while the note beside them narrates the numbers.

This restates each of them as the panel it is: a canonical name, one metric per analyte with its
unit, and the reference range where the report carried one. A handful of imaging studies filed among
the laboratory reports move to the imaging list they belong in.

Usage:
    python src/sampling/normalize_serial_labs.py [--cohort train|eval|both] [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.clinical_text import as_name
from data.lab_panels import PANEL_PARAMETERS, parameter_named

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EMR_FILES = {"train": DATA_DIR / "emr.json", "eval": DATA_DIR / "emr_eval.json"}

# What a report carries besides its results. Everything else on an unnormalized report is a result.
REPORT_FIELDS = frozenset({"panel_name", "specimen", "day", "clock_time", "indication", "metrics",
                           "panel", "test", "test_name", "name", "time", "reference", "reference_range",
                           "unit", "units", "results", "values", "result"})
# Where the panel's own name was written, in the order a report is likely to carry it.
PANEL_NAME_FIELDS = ("panel", "test_name", "test", "name")
# The placeholder the unnormalized reports carry in place of a panel name.
MISSING_PANEL_NAME = "None"
RESULT_FIELDS = ("results", "values", "result")
# A report filed among the laboratory results that is really an imaging study.
IMAGING_FIELDS = frozenset({"modality", "anatomical_site", "view", "description", "clinical_impression"})

# How a key spells the unit it measures in. Longest suffix wins, so `g_per_dL` is not read as `dL`.
UNIT_SUFFIXES: Dict[str, str] = {
    "g_dl": "g/dL", "g_per_dl": "g/dL", "g_l": "g/L", "g_per_l": "g/L",
    "mg_dl": "mg/dL", "mg_per_dl": "mg/dL", "mg_l": "mg/L", "mg_per_l": "mg/L",
    "mmol_l": "mmol/L", "mmol_per_l": "mmol/L", "umol_l": "µmol/L", "umol_per_l": "µmol/L",
    "meq_l": "mEq/L", "meq_per_l": "mEq/L", "mosm_kg": "mOsm/kg",
    "x10^9_l": "x10⁹/L", "x10^9_per_l": "x10⁹/L", "10e9_l": "x10⁹/L", "10e9_per_l": "x10⁹/L",
    "x10^12_l": "x10¹²/L", "x10^12_per_l": "x10¹²/L",
    "percent": "%", "pct": "%", "%": "%",
    "mmhg": "mmHg", "iu_l": "IU/L", "u_l": "U/L", "ml_min": "mL/min", "l_l": "L/L",
    "ng_ml": "ng/mL", "pg_ml": "pg/mL", "miu_l": "mIU/L", "mIU_ml": "mIU/mL",
    "sec": "s", "seconds": "s", "fl": "fL", "pg": "pg",
    "ml_min_1_73m2": "mL/min/1.73 m\u00b2", "ml_min_per_1_73m2": "mL/min/1.73 m\u00b2",
}
# A report writes "Electrolytes & Renal Function" for the panel the corpus calls
# "Electrolytes and Renal Function", and the ampersand is dropped before the names are compared.
AMPERSAND = re.compile(r"\s*&\s*")
# A whole panel written as one sentence: "Na 138 mmol/L, K 5.2 mmol/L".
READING_IN_PROSE = re.compile(r"^\s*(?P<name>[^\d]+?)\s*(?P<value>-?\d[\d.,]*\s*[^,;]*)$")
READING_SEPARATOR = re.compile(r"[,;]")
# A reference range written per analyte: "WBC 4.0-11.0; Neutrophils 2.0-7.5".
RANGE_IN_PROSE = re.compile(r"(?P<name>[A-Za-z][A-Za-z ‐-―-]*?)\s*"
                            r"(?P<range>-?\d[\d.]*\s*[‐-―-]\s*\d[\d.]*)")


def normalized(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """One laboratory report in the shape the record reads, or `None` if it is an imaging study.

    Args:
        report: A report as the admissions pass wrote it.

    Returns:
        The report with a panel name and a metric per analyte, or `None` for an imaging study.
    """
    if IMAGING_FIELDS <= set(report):
        return None
    panel = _panel_name(report)
    ranges = _reference_ranges(report)
    metrics = [_metric(name, value, panel, ranges) for name, value in _readings(report)]
    settled = {"panel_name": panel, "specimen": report.get("specimen") or "Whole Blood / Serum",
               "metrics": [metric for metric in metrics if metric]}
    for field, value in (("day", report.get("day")), ("clock_time", report.get("clock_time") or report.get("time")),
                         ("indication", report.get("indication"))):
        if value is not None:
            settled[field] = value
    return settled


def imaging_report(report: Dict[str, Any]) -> Dict[str, Any]:
    """The imaging study a misfiled laboratory report actually is."""
    study = {field: report[field] for field in IMAGING_FIELDS}
    for field in ("day", "indication"):
        if report.get(field) is not None:
            study[field] = report[field]
    return study


def _panel_name(report: Dict[str, Any]) -> str:
    """The panel this report is of, from whichever field the pass wrote it in."""
    written = report.get("panel_name")
    if isinstance(written, str) and written and written != MISSING_PANEL_NAME:
        return written
    for field in PANEL_NAME_FIELDS:
        candidate = report.get(field)
        if isinstance(candidate, str) and candidate:
            return _canonical_panel(candidate)
    return MISSING_PANEL_NAME


def _canonical_panel(written: str) -> str:
    """The corpus's name for a panel, where the report wrote one of its spellings."""
    wanted = as_name(AMPERSAND.sub(" and ", written))
    return next((panel for panel in PANEL_PARAMETERS if as_name(panel) == wanted), written)


def _readings(report: Dict[str, Any]) -> List[Tuple[str, Any]]:
    """Every (analyte, value) pair the report carries, whatever shape it was written in."""
    for field in RESULT_FIELDS:
        written = report.get(field)
        if isinstance(written, dict):
            return list(written.items())
        if isinstance(written, str):
            return _readings_in_prose(written, report)
    return [(key, value) for key, value in report.items() if key not in REPORT_FIELDS]


def _readings_in_prose(written: str, report: Dict[str, Any]) -> List[Tuple[str, Any]]:
    """The analytes of a panel written as one sentence, or the single analyte the report names."""
    found = []
    for part in READING_SEPARATOR.split(written):
        reading = READING_IN_PROSE.match(part)
        if reading:
            found.append((reading.group("name"), reading.group("value")))
    if found:
        return found
    named = next((report[field] for field in PANEL_NAME_FIELDS if isinstance(report.get(field), str)), None)
    unit = report.get("unit") or report.get("units") or ""
    return [(named, f"{written} {unit}".strip())] if named else []


def _metric(written: Any, value: Any, panel: str, ranges: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """One measurement as the record holds it, or `None` when the analyte cannot be read.

    Args:
        written: The analyte as the report keyed or named it.
        value: The value as recorded, with or without its unit.
        panel: The canonical panel name.
        ranges: Reference range by analyte, where the report carried any.

    Returns:
        A metric with its name, value and reference range.
    """
    if written is None:
        return None
    name, unit = _name_and_unit(str(written))
    canonical = parameter_named(name, panel) or name
    observed = f"{value} {unit}".strip() if unit and not _already_carries_a_unit(value) else str(value).strip()
    return {"name": canonical, "observed_value": observed,
            "reference_range": ranges.get(as_name(canonical)) or ranges.get(as_name(name)) or "",
            "is_abnormal": False}


def _already_carries_a_unit(value: Any) -> bool:
    """Whether the recorded value already reads as a number with its unit."""
    return isinstance(value, str) and bool(re.search(r"\d\s*\S*[a-zA-Z%]", value))


def _name_and_unit(key: str) -> Tuple[str, str]:
    """The analyte and the unit a report's key spells out together.

    A key spells the division in its unit either way -- `WBC_x10^9_L` and `WBC_x10^9/L` are one key
    written twice -- so a slash reads as the underscore it stands in for.

    Args:
        key: The key as written, such as `creatinine_umol_L` or `Neutrophils_percent`.

    Returns:
        (analyte name, unit), with an empty unit where the key names none.
    """
    spelled = key.replace("/", "_")
    for length in range(len(spelled), 0, -1):
        tail = spelled[-length:].lstrip("_")
        if tail.lower() in UNIT_SUFFIXES and len(tail) < len(key):
            return key[: len(key) - length].rstrip("_").replace("_", " ").strip(), UNIT_SUFFIXES[tail.lower()]
    return key.replace("_", " ").strip(), ""


def _reference_ranges(report: Dict[str, Any]) -> Dict[str, str]:
    """Reference range by analyte, from whichever shape the report wrote them in."""
    written = report.get("reference") or report.get("reference_range")
    if isinstance(written, dict):
        return {as_name(name): str(value) for name, value in written.items()}
    if isinstance(written, str):
        return {as_name(found.group("name")): found.group("range").strip()
                for found in RANGE_IN_PROSE.finditer(written)}
    return {}


def unit_moved_out_of_the_name(metric: Dict[str, Any], panel: str) -> bool:
    """Move a unit written into an analyte's name onto the value it belongs to.

    A key that spelled its unit with a slash left the unit in the name and the value bare, so the
    report reads "WBC x10^9/L: 13.5" where every other report reads "White Blood Cell Count:
    13.5 x10^9/L".

    Args:
        metric: One measurement, corrected in place.
        panel: The canonical panel name, which says what the analyte is called.

    Returns:
        Whether the measurement changed.
    """
    name, unit = _name_and_unit(str(metric.get("name") or ""))
    if not unit or _already_carries_a_unit(metric.get("observed_value")):
        return False
    metric["name"] = parameter_named(name, panel) or name.strip()
    metric["observed_value"] = f"{metric.get('observed_value')} {unit}".strip()
    return True


def normalize_reports(events: List[Dict[str, Any]], tally: Counter) -> int:
    """Restate every unnormalized laboratory report of one patient.

    Args:
        events: The patient's EMR events, updated in place.
        tally: Counter of what was restated, updated in place.

    Returns:
        How many reports changed.
    """
    changed = 0
    for event in events:
        reports = event.get("lab_results") or []
        settled, imaging = [], []
        for report in reports:
            if "metrics" in report:
                for metric in report.get("metrics") or []:
                    if unit_moved_out_of_the_name(metric, str(report.get("panel_name"))):
                        tally["a unit written into the analyte's name"] += 1
                        changed += 1
                settled.append(report)
                continue
            restated = normalized(report)
            if restated is None:
                imaging.append(imaging_report(report))
                tally["an imaging study filed among the laboratory reports"] += 1
            else:
                settled.append(restated)
                tally["a report whose results never reached the record"] += 1
            changed += 1
        if changed:
            event["lab_results"] = settled
            event["imaging_results"] = (event.get("imaging_results") or []) + imaging
    return changed


def normalize_cohort(name: str, dry_run: bool) -> Counter:
    """Restate every unnormalized laboratory report in one cohort.

    Args:
        name: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was restated.
    """
    path = EMR_FILES[name]
    emr = json.loads(path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for events in emr.values():
        normalize_reports(events, tally)
    if not dry_run:
        path.write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    return tally


def main() -> None:
    """Restates the serial laboratory reports whose results never reached the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("train", "eval", "both"), default="both")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    names = ("train", "eval") if arguments.cohort == "both" else (arguments.cohort,)
    for name in names:
        tally = normalize_cohort(name, arguments.dry_run)
        print(f"{name}: {sum(tally.values())} reports restated")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
