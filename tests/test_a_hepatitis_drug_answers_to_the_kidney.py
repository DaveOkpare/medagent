"""A hepatitis B drug answers to the kidney it is cleared through.

Covers `let_a_hepatitis_drug_answer_to_the_kidney`: tenofovir disoproxil at 300 mg daily kept in
two records whose filtration rates had fallen to 12 and to 8, where the corpus writes the
alafenamide. The second was found by the invariant below rather than by reading.
"""

import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_a_hepatitis_drug_answer_to_the_kidney import (
    AS_A_DRUG_IS_CLEARED,
    WHAT_A_FAILING_KIDNEY_TAKES,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# Below this filtration rate the disoproxil salt accumulates and the alafenamide is used.
WHERE_THE_DISOPROXIL_SALT_STOPS = 30.0
A_FILTRATION_RATE = re.compile(r"(?i)glomerular filtration|^GFR|\beGFR\b")
A_FIGURE = re.compile(r"(\d+(?:\.\d+)?)")
# The salt, in prose, as a dose that only the disoproxil is written at.
THE_SALT_A_FAILING_KIDNEY_CANNOT_CLEAR = re.compile(
    r"(?i)tenofovir\s+disoproxil|tenofovir[\s  ]+300[\s  ]*mg")


def the_charts(cohort: str) -> dict:
    """Read one cohort's records, keyed by MRN."""
    return read(DATA_DIR / CHART_FILES[cohort])


def the_rate_at(event: dict):
    """The lowest filtration rate a visit's own panels report, if any report one."""
    rates = [float(found.group(1))
             for lab in event.get("lab_results") or ()
             for metric in lab.get("metrics") or ()
             if A_FILTRATION_RATE.search(metric.get("name") or "")
             for found in [A_FIGURE.search(str(metric.get("observed_value") or ""))] if found]
    return min(rates) if rates else None


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_no_visit_with_a_failed_kidney_names_the_salt_it_cannot_clear(cohort):
    """A record states its own filtration rate beside the drug it is choosing."""
    kept = []
    for mrn, series in the_charts(cohort).items():
        for event in series:
            rate = the_rate_at(event)
            if rate is None or rate >= WHERE_THE_DISOPROXIL_SALT_STOPS:
                continue
            for field, said in (((event.get("note") or {}).get("note")) or {}).items():
                if not isinstance(said, str):
                    continue
                for found in [THE_SALT_A_FAILING_KIDNEY_CANNOT_CLEAR.search(said)]:
                    if found:
                        kept.append(f"{mrn} e{event['metadata']['event_index']} {field} "
                                    f"(rate {rate:g}): {found.group(0)!r}")
            for order in event.get("medications") or ():
                if THE_SALT_A_FAILING_KIDNEY_CANNOT_CLEAR.search(order.get("drug_name") or ""):
                    kept.append(f"{mrn} e{event['metadata']['event_index']} order "
                                f"{order['drug_name']!r} at rate {rate:g}")
    assert not kept, "\n".join(kept)


def test_a_sound_kidney_keeps_the_salt_the_record_wrote():
    """The four visits before the kidney failed are not swept with the rest."""
    charts = the_charts("train")
    early = next(one for one in charts["PT000012"] if one["metadata"]["event_index"] == 1)
    assert THE_SALT_A_FAILING_KIDNEY_CANNOT_CLEAR.search(
        " ".join(said for said in early["note"]["note"].values() if isinstance(said, str)))


@pytest.mark.parametrize("row", [row for rows in AS_A_DRUG_IS_CLEARED.values() for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.field}")
def test_every_settled_passage_names_the_salt_the_kidney_clears(row):
    """The disoproxil dose is gone from that passage and the alafenamide is there."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    event = next(one for one in the_charts(cohort)[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    said = event["note"]["note"][row.field]
    assert row.said not in said
    assert row.read_as in said


@pytest.mark.parametrize("cohort,mrn,at", [("train", "PT000012", 12), ("eval", "EV000099", 4)])
def test_the_visit_that_started_it_carries_the_order(cohort, mrn, at):
    """A note that says it started a drug has the order to show for it."""
    event = next(one for one in the_charts(cohort)[mrn]
                 if one["metadata"]["event_index"] == at)
    ordered = [order for order in event["medications"]
               if order["drug_name"] == WHAT_A_FAILING_KIDNEY_TAKES["drug_name"]]
    assert len(ordered) == 1
    assert ordered[0]["dosage"] == WHAT_A_FAILING_KIDNEY_TAKES["dosage"]
