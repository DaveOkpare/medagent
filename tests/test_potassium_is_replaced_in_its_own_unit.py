"""Potassium is replaced in the unit its own order is written in.

Covers `let_potassium_be_replaced_in_its_own_unit`: six passages writing a replacement dose of
potassium in units, where a unit measures insulin's activity and potassium has none, and every
one of those visits orders 20.0 mmol.
"""

import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_potassium_be_replaced_in_its_own_unit import AS_POTASSIUM_IS_MEASURED

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# The figure has to belong to the potassium being replaced, not to the insulin beside it --
# "insulin infusion 5 units/h and potassium chloride 40 mmol IV" is correct twice over -- and
# not to a drug that merely carries potassium as its salt: penicillin V potassium is dosed in
# units and potassium iodide in micrograms, both correctly.
A_FIGURE_IN_UNITS = r"\d+(?:\.\d+)?[\s\u00a0\u202f]*units?\b"
IN_UNITS_OF_INSULIN = re.compile(
    r"(?i)potassium\s+chloride[^.;\n]{0,24}?" + A_FIGURE_IN_UNITS
    + r"|(?:^|[.;\n]\s*)potassium\s+(?:replacement:?\s+)?" + A_FIGURE_IN_UNITS
    + r"|" + A_FIGURE_IN_UNITS + r"[\s\u00a0\u202f]*(?:IV\s+)?potassium\s+chloride")
# The drug these doses belong to, as against the drugs that carry potassium as a salt.
THE_REPLACEMENT_ITSELF = ("potassium chloride", "potassium")
# The units potassium chloride is measured in, as the corpus's own 76 orders write it.
WHAT_THE_CORPUS_MEASURES_POTASSIUM_IN = {"mmol", "mmol/hour", "g", "mg", "mEq", "mL"}


def the_charts(cohort: str) -> dict:
    """Read one cohort's records, keyed by MRN."""
    return read(DATA_DIR / CHART_FILES[cohort])


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_no_note_measures_potassium_in_units(cohort):
    """A unit measures insulin's activity, and potassium has none."""
    measured = [f"{mrn} e{event['metadata']['event_index']} {field}: {found.group(0)!r}"
                for mrn, series in the_charts(cohort).items()
                for event in series
                for field, said in (((event.get("note") or {}).get("note")) or {}).items()
                if isinstance(said, str)
                for found in [IN_UNITS_OF_INSULIN.search(said)] if found]
    assert not measured, "\n".join(measured)


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_every_potassium_order_is_in_a_unit_potassium_has(cohort):
    """The orders are the authority the prose is read against."""
    wrong = [f"{mrn} e{event['metadata']['event_index']} "
             f"{order['dosage']} {order['dosage_unit']}"
             for mrn, series in the_charts(cohort).items()
             for event in series
             for order in event.get("medications") or ()
             if (order.get("drug_name") or "").lower().strip().removesuffix(" iv")
             in THE_REPLACEMENT_ITSELF
             and order.get("dosage_unit") not in WHAT_THE_CORPUS_MEASURES_POTASSIUM_IN]
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("row", [row for rows in AS_POTASSIUM_IS_MEASURED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.field}")
def test_every_settled_dose_reads_in_the_unit_its_order_uses(row):
    """The insulin unit is gone from that passage and the millimoles are there."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    event = next(one for one in the_charts(cohort)[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    said = event["note"]["note"][row.field]
    assert row.said not in said
    assert row.read_as in said
