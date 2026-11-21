"""Let a base excess agree with the pH and the bicarbonate beside it.

A blood gas states a pH, a bicarbonate and a base excess of one sample, and the third is arithmetic on
the other two (Siggaard-Andersen): `BE = 0.93 * (HCO3 - 24.4 + 14.8 * (pH - 7.4))`.
`let_a_blood_gas_be_its_own_arithmetic` holds the first two to the Henderson-Hasselbalch equation, and
1,292 panels state all three, but 36 base excesses sit more than 8 mmol/L from the figure the other
two make: a pH of 6.88 and a bicarbonate of 10.1 beside a base excess of -1 (PT000066's fourth visit,
which the arithmetic makes -20), a pH of 7.05 and a bicarbonate of 13.3 beside -1 (PT000051), a pH of
7.04 and a bicarbonate of 14.6 beside 0 (PT000149). Twelve of them read normal against the band
`-2 to +2` printed beside them, on a sample whose pH and bicarbonate say a severe acidosis. The other
twenty-four are flagged abnormal with figures that are too shallow or too deep to be the pair's, a
diabetic ketoacidosis at pH 6.89 and a bicarbonate of 5 beside -15 where the arithmetic gives -25.

The base excess is the derived figure, so it is recomputed from the two it is derived from, to the
whole millimole the corpus writes it in (a result written with a decimal keeps one, and a result written
with a plus sign keeps it), and flagged against its own band. Nothing is imputed: no pH, bicarbonate or
carbon dioxide moves, and no note quotes a base excess, so no prose follows.

Usage:
    python src/sampling/let_a_base_excess_agree_with_the_ph_and_bicarbonate_beside_it.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.lab_values import outside_range, reading
from sampling.correct_each_record import correct_each_record, tallied

THE_SLOPE_OF_A_BASE_EXCESS = 0.93
THE_NORMAL_BICARBONATE = 24.4
THE_BUFFER_FACTOR = 14.8
THE_NORMAL_PH = 7.4
# How far a base excess may sit from the figure its pH and bicarbonate make.
WHAT_A_BASE_EXCESS_MAY_DIFFER_BY = 8.0
A_PH = re.compile(r"^ph$", re.I)
A_BICARBONATE = re.compile(r"^(?:hco3|bicarbonate|hco₃⁻?)$", re.I)
A_BASE_EXCESS = re.compile(r"^(?:base excess.*|be)$", re.I)


def the_base_excess_of(ph: float, bicarbonate: float) -> float:
    """The base excess, in mmol/L, a pH and a bicarbonate make.

    Args:
        ph: The pH.
        bicarbonate: The bicarbonate in mmol/L.

    Returns:
        The base excess.
    """
    return THE_SLOPE_OF_A_BASE_EXCESS * (
        bicarbonate - THE_NORMAL_BICARBONATE + THE_BUFFER_FACTOR * (ph - THE_NORMAL_PH))


def _metric_named(panel: Dict[str, Any], pattern: "re.Pattern[str]") -> Optional[Dict[str, Any]]:
    """The first metric of a panel whose name matches, or `None`."""
    return next((metric for metric in panel.get("metrics") or []
                 if pattern.match(str(metric.get("name")).strip())), None)


def the_base_excess_written(written: str, base_excess: float) -> str:
    """A base excess written the way the result it replaces was.

    Args:
        written: The result as it stood.
        base_excess: The figure it becomes.

    Returns:
        The new result, with the old one's unit, decimal place and plus sign.
    """
    unit = re.sub(r"^[-+−]?\d[\d.]*\s*", "", written.strip())
    figure = f"{base_excess:.1f}" if re.match(r"^[-+−]?\d+\.\d", written.strip()) else f"{base_excess:.0f}"
    sign = "+" if base_excess > 0 and written.strip().startswith("+") else ""
    return f"{sign}{figure} {unit}".strip()


def the_panel_settled(panel: Dict[str, Any]) -> int:
    """Recompute the base excess of a gas that states a pH, a bicarbonate and one, in place.

    Args:
        panel: One laboratory panel, corrected in place.

    Returns:
        1 if the base excess moved, 0 if it already agrees or the panel is not that gas.
    """
    ph, bicarbonate = _metric_named(panel, A_PH), _metric_named(panel, A_BICARBONATE)
    excess = _metric_named(panel, A_BASE_EXCESS)
    if not (ph and bicarbonate and excess):
        return 0
    figures = [reading(metric.get("observed_value")) for metric in (ph, bicarbonate, excess)]
    if None in figures:
        return 0
    derived = the_base_excess_of(figures[0], figures[1])
    if abs(derived - figures[2]) <= WHAT_A_BASE_EXCESS_MAY_DIFFER_BY:
        return 0
    excess["observed_value"] = the_base_excess_written(str(excess["observed_value"]), derived)
    flag = outside_range(excess["observed_value"], excess.get("reference_range"))
    if flag is not None:
        excess["is_abnormal"] = flag
    return 1


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Recompute every base excess of one record that its pH and bicarbonate deny.

    Args:
        patient: The patient (unused: the figure is derived from the sample).
        visits: The patient's visits, corrected in place.

    Returns:
        How many base excesses moved.
    """
    return tallied({"base excesses recomputed": sum(
        the_panel_settled(panel) for visit in visits for panel in visit.get("lab_results") or [])})


def main() -> None:
    """Let a base excess agree with the pH and the bicarbonate beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
