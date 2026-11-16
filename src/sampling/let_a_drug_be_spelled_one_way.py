"""
Gives each drug one spelling, the one its own orders already prefer.

`audit_emr_detail` reports five drugs written two ways in the train cohort and none in the eval
cohort. The two ways are only a capital: `Lamivudine` on a hundred and thirty-six orders and
`lamivudine` on thirteen, `Efavirenz` on seventy-nine and `efavirenz` on seventeen, `dolutegravir`
on forty-five and `Dolutegravir` on six, `Sofosbuvir/Velpatasvir` on five and the lower-case form
on one, `Vitamin K` on two and `vitamin K` on one.

There is no corpus-wide convention to appeal to -- doxycycline is written lower-case a hundred and
six times, Tenofovir disoproxil fumarate capitalised a hundred and seventeen -- so each drug takes
the spelling its own orders prefer rather than a rule imposed across them. Four move to the
capital and dolutegravir moves to the lower-case, because that is what each one's own majority is.

Three of the five are antiretrovirals, and that is not a coincidence. An earlier restore rebuilt
these orders' figures and wrote the drug name from a literal rather than from the match it
replaced, which left `Lamivudine` lower-cased in the passages it touched.

The mixture propagates rather than settling, which is why one spelling is worth having.
`let_an_antiretroviral_anchor_switch_once` writes a new anchor as `instead.capitalize()` when the
order it replaces begins with a capital and as the bare word when it does not, so it carries
whichever case it finds into the next visit. The same pass then looks for a doubled analogue by
comparing a drug name against the literal `Lamivudine`, which a lower-case duplicate walks past; of
the thirteen lower-case orders, that comparison could not have seen any.

Only the capital changes. A spelling is written only where it reads the same lower-cased, so no
order can have its drug changed by this pass.

Usage:
    python src/sampling/let_a_drug_be_spelled_one_way.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

DRUGS_WRITTEN_TWO_WAYS_IN_TRAIN = 5
AND_IN_EVAL = 0
ORDERS_RESPELLED = 38

# Each drug and the spelling its own orders prefer, with the count that decided it.
AS_THE_DRUG_IS_SPELLED: Dict[str, str] = {
    "lamivudine": "Lamivudine",                              # 136 against 13
    "efavirenz": "Efavirenz",                                # 79 against 17
    "dolutegravir": "dolutegravir",                          # 45 against 6
    "sofosbuvir/velpatasvir": "Sofosbuvir/Velpatasvir",      # 5 against 1
    "vitamin k": "Vitamin K",                                # 2 against 1
}


def the_spelling_preferred(drug: str) -> str:
    """The spelling the corpus's own orders prefer for one drug.

    Args:
        drug: The drug name as an order writes it.

    Returns:
        The preferred spelling, or the name unchanged where this pass has no opinion.
    """
    return AS_THE_DRUG_IS_SPELLED.get(drug.lower(), drug)


def only_the_capital_changed(written: str, instead: str) -> bool:
    """Whether a respelling changed the capital and not the drug.

    Args:
        written: The spelling the order held.
        instead: The spelling it takes.

    Returns:
        Whether the two name the same drug.
    """
    return written.lower() == instead.lower()


def the_spelling_settled(event: Dict[str, Any]) -> int:
    """Write one visit's drug names to the spelling the corpus prefers, in place.

    Args:
        event: The visit, corrected in place.

    Returns:
        How many orders were respelled.

    Raises:
        ValueError: If a respelling would change the drug rather than its capital.
    """
    respelled = 0
    for order in event.get("medications") or []:
        written = str(order.get("drug_name") or "")
        instead = the_spelling_preferred(written)
        if not written or instead == written:
            continue
        if not only_the_capital_changed(written, instead):
            mrn = (event.get("metadata") or {}).get("mrn_no")
            msg = f"{mrn}: respelling {written!r} as {instead!r} would change the drug"
            raise ValueError(msg)
        order["drug_name"] = instead
        respelled += 1
    return respelled


def the_spellings_in(charts: Dict[str, Any]) -> Dict[str, Counter]:
    """Every spelling each drug is written in, across one cohort's orders.

    Args:
        charts: One cohort's charts.

    Returns:
        The spellings counted, keyed by the drug lower-cased.
    """
    counted: Dict[str, Counter] = {}
    for events in charts.values():
        for event in events:
            for order in event.get("medications") or []:
                written = str(order.get("drug_name") or "")
                if written:
                    counted.setdefault(written.lower(), Counter())[written] += 1
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give one cohort's drugs the spelling their own orders prefer."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    respelled = sum(the_spelling_settled(event)
                    for events in charts.values() for event in events)
    if respelled and not dry_run:
        write(path, charts)
    return {"an order respelled to the spelling its drug prefers": respelled} if respelled else {}


def main() -> None:
    """Let every drug be spelled the one way its own orders prefer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
