"""Let an antiretroviral anchor switch once, the way a programme switches it.

Five records alternate their third drug between efavirenz and dolutegravir from visit to visit:
PT000167 eleven times across twenty-two visits, PT000054 eight times across eighteen, PT000260 seven,
PT000296 seven and PT000316 three. Nobody's regimen does that. A treatment programme moves a patient
from efavirenz to dolutegravir once, on a date, and the anchor stays where it was put; a patient who
goes back and forth every few months has either failed treatment repeatedly, which the records say
nothing about, or has a chart that was filled in independently at each visit.

So each record gets one switch, placed where it costs the fewest changes. Four of the five then read
as a programme transition -- years of efavirenz and then dolutegravir to the end -- and PT000296,
whose last six visits are all efavirenz, reads as a patient who was never transitioned, which is an
ordinary thing in a programme that moved its cohort gradually. Twenty-one visits move, and the
twenty-four passages that name the anchor and its dose follow it.

Three of those visits were ordering **both** anchors at once. PT000167's visits 15, 20 and 30 each
carry dolutegravir and efavirenz together, which is not a regimen anyone writes: an integrase
inhibitor and a non-nucleoside are alternatives to each other, not partners. The switch decides which
one each keeps. Visit 15 also orders lamivudine twice, and the duplicate goes with it.

One passage needed a hand rather than a substitution. PT000260's visit 21 counsels the patient about
"neuro-psychiatric symptoms from efavirenz", which is efavirenz's own adverse effect and not a thing
to say about the dolutegravir that visit now gives, so it names what dolutegravir is counselled for
instead.

What this pass does not touch. The nucleoside backbone alternates too -- tenofovir alafenamide in most
of these visits, abacavir in four of PT000167's -- and that is a separate question with a separate
decision behind it, because abacavir is what a failed kidney allows and the backbone follows the
filtration rate rather than the programme's anchor policy.

Usage:
    python src/sampling/let_an_antiretroviral_anchor_switch_once.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_a_dose_be_one_the_kidney_can_clear import A_GAP

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

EFAVIRENZ = "efavirenz"
DOLUTEGRAVIR = "dolutegravir"
A_DOSE_OF_EFAVIRENZ = 600.0
A_DOSE_OF_DOLUTEGRAVIR = 50.0
AS_AN_ANCHOR_IS_DOSED: Dict[str, float] = {EFAVIRENZ: A_DOSE_OF_EFAVIRENZ,
                                           DOLUTEGRAVIR: A_DOSE_OF_DOLUTEGRAVIR}
THE_ANALOGUE_DOUBLED = "Lamivudine"

RECORDS_WHOSE_ANCHOR_FLIPPED = 5
# Two more held a single stray visit each, found once the five were settled.
RECORDS_HOLDING_ONE_STRAY = 2
VISITS_THAT_MOVE = 23
VISITS_ORDERING_BOTH_ANCHORS = 3


class AsTheAnchorReads(NamedTuple):
    """One visit's anchor, and the one the record's single switch gives it."""

    cohort: str
    mrn: str
    at: int
    instead: str


AS_THE_ANCHOR_READS: Tuple[AsTheAnchorReads, ...] = (
    AsTheAnchorReads("main", "PT000013", 7, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000732", 2, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000054", 6, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000054", 8, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000054", 10, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000054", 29, DOLUTEGRAVIR),
    AsTheAnchorReads("main", "PT000167", 5, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000167", 7, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000167", 15, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000167", 20, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000167", 21, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000167", 30, DOLUTEGRAVIR),
    AsTheAnchorReads("main", "PT000167", 32, DOLUTEGRAVIR),
    AsTheAnchorReads("main", "PT000260", 6, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000260", 17, DOLUTEGRAVIR),
    AsTheAnchorReads("main", "PT000260", 21, DOLUTEGRAVIR),
    AsTheAnchorReads("main", "PT000260", 25, DOLUTEGRAVIR),
    AsTheAnchorReads("main", "PT000296", 1, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000296", 3, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000296", 4, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000296", 6, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000296", 11, EFAVIRENZ),
    AsTheAnchorReads("main", "PT000316", 20, DOLUTEGRAVIR),
)


class AsThePassageReads(NamedTuple):
    """One clause that says something only the anchor it named could be said about."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads(
        "main", "PT000260", 21, "plan",
        "neuro‑psychiatric symptoms from efavirenz",
        "weight gain and sleep disturbance from dolutegravir"),
)


def the_anchor_named(gone: str, instead: str) -> str:
    """One anchor's name written the way the name it replaces was written.

    Args:
        gone: The name as the passage wrote it.
        instead: The anchor that replaces it, lowercase.

    Returns:
        The replacement, capitalised if the name it replaces was.
    """
    return instead.capitalize() if gone[:1].isupper() else instead


def the_passage_renamed(written: str, instead: str) -> str:
    """One passage with the other anchor's name, and its dose, brought to this one.

    The dose runs before the bare name, so a dose is not left standing beside the drug that
    replaced it. Both are matched across `A_GAP` rather than a plain space, because this corpus
    writes a narrow no-break space between a figure and its unit, and a pattern built with a plain
    space leaves "efavirenz 50 mg" behind.

    Args:
        written: The passage.
        instead: The anchor the visit now gives.

    Returns:
        The passage, naming and dosing the anchor it now gives.
    """
    gone = DOLUTEGRAVIR if instead == EFAVIRENZ else EFAVIRENZ
    went, comes = AS_AN_ANCHOR_IS_DOSED[gone], AS_AN_ANCHOR_IS_DOSED[instead]
    dosed = re.compile(rf"\b({gone})({A_GAP}+){went:g}({A_GAP}*)mg\b", re.IGNORECASE)
    settled = dosed.sub(
        lambda found: (f"{the_anchor_named(found.group(1), instead)}{found.group(2)}"
                       f"{comes:g}{found.group(3)}mg"), written)
    bare = re.compile(rf"\b{gone}\b", re.IGNORECASE)
    return bare.sub(lambda found: the_anchor_named(found.group(0), instead), settled)


def the_orders_settled(encounter: Dict[str, Any], instead: str) -> int:
    """Give one visit the anchor its record's switch gives it, and only that one.

    Args:
        encounter: The visit, edited in place.
        instead: The anchor it should order.

    Returns:
        How many orders moved or went.
    """
    orders: List[Dict[str, Any]] = encounter.get("medications") or []
    anchors = [one for one in orders
               if str(one.get("drug_name") or "").lower() in AS_AN_ANCHOR_IS_DOSED]
    if not anchors:
        return 0
    settled = 0
    kept = anchors[0]
    before = (kept.get("drug_name"), kept.get("dosage"))
    kept["drug_name"] = instead.capitalize() if str(kept.get("drug_name") or "")[:1].isupper() \
        else instead
    kept["dosage"] = AS_AN_ANCHOR_IS_DOSED[instead]
    settled += (kept.get("drug_name"), kept.get("dosage")) != before
    for extra in anchors[1:]:
        orders.remove(extra)
        settled += 1
    return settled


def the_duplicate_analogue_settled(encounter: Dict[str, Any]) -> int:
    """Take out a second order of the same analogue at the same dose.

    Args:
        encounter: The visit, edited in place.

    Returns:
        How many duplicates went.
    """
    orders: List[Dict[str, Any]] = encounter.get("medications") or []
    seen: Dict[Tuple[str, Any, Any], int] = {}
    settled = 0
    for order in list(orders):
        if str(order.get("drug_name") or "") != THE_ANALOGUE_DOUBLED:
            continue
        key = (str(order.get("drug_name")), order.get("dosage"), order.get("frequency"))
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            orders.remove(order)
            settled += 1
    return settled


def the_prose_settled(encounter: Dict[str, Any], instead: str) -> int:
    """Let every passage of one visit name the anchor it now gives.

    Args:
        encounter: The visit, edited in place.
        instead: The anchor it should name.

    Returns:
        How many passages moved.
    """
    body = (encounter.get("note") or {}).get("note") or {}
    settled = 0
    for field, written in list(body.items()):
        if not isinstance(written, str):
            continue
        moved = the_passage_renamed(written, instead)
        if moved != written:
            body[field] = moved
            settled += 1
    return settled


def _the_visit(encounters: Sequence[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """The encounter at one event index.

    Args:
        encounters: The record's whole chart.
        at: The event index.

    Returns:
        The encounter, or `None` when the record does not hold it.
    """
    return next((one for one in encounters
                 if (one.get("metadata") or {}).get("event_index") == at), None)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

    The hand-written clause runs before the substitutions, because it names the anchor it replaces
    and a substitution would otherwise have already renamed it.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    _, emr_file = COHORT_FILES[cohort]
    emr_path = DATA_DIR / emr_file
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in AS_THE_PASSAGE_READS:
        if row.cohort != cohort or row.mrn not in emr:
            continue
        encounter = _the_visit(emr[row.mrn], row.at)
        body = (encounter.get("note") or {}).get("note") or {} if encounter else {}
        written = body.get(row.field)
        if isinstance(written, str) and row.was in written:
            body[row.field] = written.replace(row.was, row.instead)
            tally("a clause about the anchor it no longer gives", 1)
    for row in AS_THE_ANCHOR_READS:
        if row.cohort != cohort or row.mrn not in emr:
            continue
        encounter = _the_visit(emr[row.mrn], row.at)
        if encounter is None:
            continue
        tally("an anchor the record's switch moves", the_orders_settled(encounter, row.instead))
        tally("a second order of the same analogue", the_duplicate_analogue_settled(encounter))
        tally("a passage naming the other anchor", the_prose_settled(encounter, row.instead))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let an antiretroviral anchor switch once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
