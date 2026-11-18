"""Let a panel report the one parameter its test always carries.

A full blood count carries a platelet count, a dipstick carries ketones and a coagulation screen in
this corpus carries a fibrinogen: the audit finds a platelet count missing from two full blood counts,
nine of 1,174 dipsticks lack ketones before the corpus's own spelling is allowed for, and one of 792
coagulation screens lacks a fibrinogen. `audit_clinical_correlation` reads four train reports as
missing the one parameter the rest hold.

Each of the four was measured against its own record, and the record decides the figure:

- PT000475's emergency visit after a landmine injury has no platelet count. His neighbours' counts
  read 172 at twelve other visits, and the one dip to 110 is the visit whose note names a thrombocytopenia
  of chronic hepatitis C; no note around this visit names one, so it takes his usual 172, within the
  range his neighbours print.
- PT000504's intensive care admission for a severe pancreatitis has none either, and nothing in the
  record names a platelet or a coagulopathy; a count of 238 is a normal one in an inflammatory illness.
- PT000510's dipstick for a pyelonephritis with sepsis has no ketones. The patient has no diabetes
  and vomited; the corpus reads 1,115 of its 1,192 ketone results as `Negative` and so does this.
- PT000689's coagulation screen after a status epilepticus has no fibrinogen. The prothrombin time
  and the INR are mildly raised, which is what a fibrinogen of 3.4 g/L, an acute-phase rise inside
  the corpus's 2-4 range, sits beside.

Fifteen findings in the eval cohort are left. They are one burns admission whose repeat panels report
the potassium and creatinine, or the haemoglobin, haematocrit, white count and platelets, as an
intensive-care monitor does, and one outpatient liver panel that omits the direct bilirubin, GGT and
total protein as an abbreviated panel does. A report that carries what was ordered is not a report
missing what was not, and a figure written for each would be ten invented results to make an audit
count read zero.

Usage:
    python src/sampling/let_a_panel_report_the_one_parameter_its_test_always_carries.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}


class AsThePanelIsReported(NamedTuple):
    """One parameter a panel is missing, the figure it is given and where it sits.

    Attributes:
        mrn: The patient's record number.
        event_index: The visit's `metadata.event_index`.
        panel: The recorded name of the panel.
        name: The parameter's name, as the corpus writes it.
        observed_value: The figure with its unit.
        reference_range: The range the corpus prints for this parameter.
        is_abnormal: Whether the figure lies outside that range.
        after: The parameter it follows, or `None` for the end of the panel.
        because: What the record says that fixes the figure.
    """

    mrn: str
    event_index: int
    panel: str
    name: str
    observed_value: str
    reference_range: str
    is_abnormal: bool
    after: Optional[str]
    because: str


AS_THE_PANEL_IS_REPORTED: Dict[str, Tuple[AsThePanelIsReported, ...]] = {
    "train": (
        AsThePanelIsReported("PT000475", 10, "Full Blood Count", "Platelet Count",
                             "172 x10^9/L", "150-450 x10^9/L", False, None,
                             "his usual count, the neighbours' figure"),
        AsThePanelIsReported("PT000504", 1, "Full Blood Count", "Platelet Count",
                             "238 x10^9/L", "150-400 x10^9/L", False, None,
                             "a normal count, no coagulopathy named"),
        AsThePanelIsReported("PT000510", 1, "Urinalysis (Dipstick)", "Ketones",
                             "Negative", "Negative", False, "Glucose",
                             "no diabetes, the corpus's usual dipstick"),
        AsThePanelIsReported("PT000689", 3, "Coagulation Screen", "Fibrinogen",
                             "3.4 g/L", "2-4 g/L", False, None,
                             "an acute-phase figure beside a mild INR rise"),
    ),
    "eval": (),
}


def _the_panel_at(events: List[Dict[str, Any]], row: AsThePanelIsReported) -> Dict[str, Any]:
    """The panel a row names, in the visit it names.

    Raises:
        ValueError: If the record has no such visit or no such panel.
    """
    for event in events:
        if (event.get("metadata") or {}).get("event_index") != row.event_index:
            continue
        for panel in event.get("lab_results") or []:
            if panel.get("panel_name") == row.panel:
                return panel
    msg = f"No {row.panel!r} at event {row.event_index} of {row.mrn}"
    raise ValueError(msg)


def reported(panel: Dict[str, Any], row: AsThePanelIsReported) -> bool:
    """Write a row's parameter into its panel, in place, unless the panel already carries it.

    Args:
        panel: The recorded panel, extended in place.
        row: The parameter, its figure and where it sits.

    Returns:
        Whether a parameter was written, `False` once the panel carries it.
    """
    metrics = panel["metrics"]
    if any(metric.get("name") == row.name for metric in metrics):
        return False
    metric = {"name": row.name, "observed_value": row.observed_value,
              "reference_range": row.reference_range, "is_abnormal": row.is_abnormal}
    names = [metric_.get("name") for metric_ in metrics]
    position = names.index(row.after) + 1 if row.after in names else len(metrics)
    metrics.insert(position, metric)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Report the missing parameter in one cohort's panels."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    counts: Counter = Counter()
    for row in AS_THE_PANEL_IS_REPORTED[cohort]:
        if reported(_the_panel_at(charts.get(row.mrn) or [], row), row):
            counts[row.because] += 1
    if counts and not dry_run:
        write(path, charts)
    return dict(counts)


def main() -> None:
    """Let each panel report the one parameter its test always carries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
