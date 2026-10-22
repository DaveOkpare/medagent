"""Give the osteoporosis notes a drug that exists, and one the kidney allows.

Thirty sentences across five records prescribe "denosumabate", which is not a drug. Everything
around the word is alendronate: 70 mg once weekly, taken upright on an empty stomach with a full
glass of water, kept two hours away from calcium, with oesophagitis as the thing to watch for. One
sentence even calls it "the bisphosphonate". So the name is corrected to alendronate.

The records then disagree with themselves, because each also ends with "a bisphosphonate is not
given at this level of kidney function, so denosumab 60 mg subcutaneously every six months is used
instead". Their own eGFR, as last measured, decides which half is wrong. Three of them end between 28 and 101
mL/min/1.73m2, where a weekly bisphosphonate is still prescribed and that closing sentence does not
belong. Two end at 7, where it does, so there the weekly oral drug is replaced by the six-monthly
injection and the swallowing advice that goes with a tablet comes out.

Nothing is cut out of a numbered list: a plan reading "3. Continue alendronate 70 mg PO once
weekly" has the drug swapped inside the item rather than the item removed, because removing it
leaves the plan counting "2. 4.".

Usage:
    python src/sampling/let_the_bone_drug_be_one_the_kidney_allows.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

# The name that is not a drug, and the one every word around it describes.
AS_THE_DRUG_IS_NAMED: Tuple[Tuple[str, str], ...] = (
    ("denosumabate sodium", "alendronate sodium"),
    ("Denosumabate", "Alendronate"),
    ("denosumabate", "alendronate"),
)

# The filtration rate below which a bisphosphonate is withheld, and where the record records it.
A_BISPHOSPHONATE_IS_WITHHELD_UNDER = 30.0
A_FILTRATION_RATE = re.compile(r"glomerular filtration|eGFR", re.IGNORECASE)
AS_A_RATE_IS_WRITTEN = re.compile(r"(\d+(?:\.\d+)?)")

# The sentence that closes a plan by refusing the bisphosphonate, kept only where the rate agrees.
_GAP = r"[\s\u202f\u00a0]+"
IT_REFUSES_A_BISPHOSPHONATE = re.compile(
    rf"\s*A bisphosphonate is not given at this level of kidney function, so"
    rf"{_GAP}denosumab{_GAP}60{_GAP}mg{_GAP}subcutaneously every six months is used instead,"
    rf"{_GAP}with{_GAP}calcium and vitamin D cover and a check of the corrected calcium before"
    rf"{_GAP}each{_GAP}dose\.", re.IGNORECASE)

# The weekly tablet, as the notes write it, and the injection that replaces it on a failing kidney.
AS_THE_INJECTION_IS_PRESCRIBED: Tuple[Tuple[str, str], ...] = (
    ("alendronate sodium 70 mg PO once weekly, indefinite",
     "denosumab 60 mg subcutaneously every six months"),
    ("alendronate 70 mg PO once weekly, indefinite",
     "denosumab 60 mg subcutaneously every six months"),
    ("alendronate 70 mg PO once weekly", "denosumab 60 mg subcutaneously every six months"),
    ("alendronate 70 mg orally once weekly for 5 years then review",
     "denosumab 60 mg subcutaneously every six months"),
    ("alendronate 70 mg orally once weekly for five years then review",
     "denosumab 60 mg subcutaneously every six months"),
    ("alendronate 70 mg oral once weekly for five years then review",
     "denosumab 60 mg subcutaneously every six months"),
    ("alendronate 70 mg orally once weekly", "denosumab 60 mg subcutaneously every six months"),
    ("alendronate 70 mg taken orally once a week", "denosumab 60 mg by injection every six months"),
    ("alendronate 70 mg once a week", "denosumab 60 mg by injection every six months"),
    ("alendronate 70 mg weekly", "denosumab 60 mg every six months"),
    ("alendronate 70 mg was given orally under supervision",
     "denosumab 60 mg was given subcutaneously"),
    ("weekly alendronate", "six-monthly denosumab"),
    ("alendronate weekly", "denosumab every six months"),
    ("the weekly bisphosphonate", "the injection"),
    ("before commencing bisphosphonate", "before commencing denosumab"),
    ("tolerance to the bisphosphonate", "tolerance to the denosumab"),
    ("the next 6-monthly bisphosphonate cycle", "the next six-monthly denosumab dose"),
    ("instructions for bisphosphonate administration", "instructions for denosumab administration"),
    ("before the 5-year bisphosphonate review", "before the next denosumab dose"),
    ("alendronate therapy", "denosumab therapy"),
    ("alendronate intolerance", "injection-site reactions"),
    ("alendronate administration", "denosumab administration"),
    ("alendronate", "denosumab"),
)
# Advice that only makes sense for a tablet, and what is said instead about an injection. The
# sentence is replaced rather than removed, because several of them are numbered items in a plan and
# taking one out leaves the plan counting "1. 2. 4.".
IT_IS_ADVICE_FOR_A_TABLET = re.compile(
    r"[^.\n]*(?:full glass of water|remain upright|upright on an empty stomach"
    r"|heartburn/oesophagitis|gastrointestinal discomfort suggestive)[^.\n]*\.", re.IGNORECASE)
AS_AN_INJECTION_IS_GIVEN = ("enosumab is given as a subcutaneous injection at the clinic every six "
                            "months, with the corrected calcium checked before each dose and "
                            "calcium and vitamin D continued between them.")
# How a numbered or labelled item opens, which the replacement keeps.
IT_OPENS_AN_ITEM = re.compile(r"^(\s*(?:\d+\.\s*)?(?:[A-Z][A-Za-z\- ]{2,30}:\s*)?)")


def the_filtration_rate_now(encounters: Sequence[Dict[str, Any]]) -> Optional[float]:
    """The eGFR the record measured most recently.

    The decision is about what to prescribe today, so the latest reading settles it. One low value
    years back in an otherwise stable record does not withdraw a drug the patient still tolerates.

    Args:
        encounters: The patient's visits.

    Returns:
        The rate, or `None` where the record never measured one.
    """
    rates = [(_when(encounter), float(found.group(1)))
             for encounter in encounters
             for panel in encounter.get("lab_results") or ()
             for metric in panel.get("metrics") or ()
             if A_FILTRATION_RATE.search(str(metric.get("name") or ""))
             for found in [AS_A_RATE_IS_WRITTEN.search(str(metric.get("observed_value") or ""))]
             if found]
    return min(rates)[1] if rates else None


def _when(encounter: Dict[str, Any]) -> float:
    """How many days ago a visit happened, as a positive number."""
    return abs(days_ago(str(encounter["metadata"].get("date_offset") or "")) or 0.0)


def the_names_corrected(encounter: Dict[str, Any]) -> int:
    """Put the real drug name in one visit's prose and orders, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many fields and orders changed.
    """
    return _the_readings_applied(encounter, AS_THE_DRUG_IS_NAMED, any_case=False)


def the_tablet_replaced_by_the_injection(encounter: Dict[str, Any]) -> int:
    """Put the six-monthly injection where the weekly tablet was, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many fields and orders changed.
    """
    changed = _the_readings_applied(encounter, AS_THE_INJECTION_IS_PRESCRIBED)
    body = (encounter.get("note") or {}).get("note") or {}
    for field, written in list(body.items()):
        if not isinstance(written, str):
            continue
        settled = IT_IS_ADVICE_FOR_A_TABLET.sub(_as_the_injection_reads, written)
        if settled.strip() and settled != written:
            body[field] = settled
            changed += 1
    return changed


def _as_the_injection_reads(match: "re.Match[str]") -> str:
    """One sentence of tablet advice, written again for an injection.

    The drug's name opens the sentence, except after a label like "Administration advice:", where
    the sentence has already begun and a capital would read as a new one.
    """
    opens = IT_OPENS_AN_ITEM.match(match.group(0))
    kept = opens.group(1) if opens else ""
    return kept + ("d" if kept.rstrip().endswith(":") else "D") + AS_AN_INJECTION_IS_GIVEN


def the_refusal_withdrawn(encounter: Dict[str, Any]) -> int:
    """Take the closing refusal out of a plan whose own eGFR does not support it, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many fields changed.
    """
    body = (encounter.get("note") or {}).get("note") or {}
    changed = 0
    for field, written in list(body.items()):
        if not isinstance(written, str):
            continue
        settled = IT_REFUSES_A_BISPHOSPHONATE.sub("", written)
        if settled != written:
            body[field] = settled
            changed += 1
    return changed


def however_it_is_spaced(phrase: str, *, any_case: bool = True) -> "re.Pattern[str]":
    """One phrase as a pattern that matches it however its spaces are written.

    The notes join a figure to its unit with a narrow no-break space as often as a plain one, so a
    table written with ordinary spaces matches half of what it should.

    Args:
        phrase: The phrase, written with ordinary spaces.
        any_case: Whether to ignore case. A rename reads the case, because an entry written with a
            capital would otherwise match the lower-case word and capitalise it mid-sentence.

    Returns:
        The pattern.
    """
    return re.compile(_GAP.join(re.escape(word) for word in phrase.split()),
                      re.IGNORECASE if any_case else 0)


def _the_readings_applied(encounter: Dict[str, Any], readings: Sequence[Tuple[str, str]],
                          *, any_case: bool = True) -> int:
    """Replace each phrase in one visit's prose and orders, in the order given."""
    patterns = [(however_it_is_spaced(was, any_case=any_case), instead)
                for was, instead in readings]
    changed = 0
    body = (encounter.get("note") or {}).get("note") or {}
    for field, written in list(body.items()):
        if not isinstance(written, str):
            continue
        settled = written
        for was, instead in patterns:
            settled = was.sub(instead, settled)
        if settled != written:
            body[field] = settled
            changed += 1
    for order in encounter.get("medications") or ():
        named = order.get("drug_name") or ""
        for was, instead in patterns:
            named = was.sub(instead, named)
        if named != order.get("drug_name"):
            order["drug_name"] = named
            changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's bone drugs."""
    path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(path.read_text(encoding="utf-8"))
    named = swapped = withdrawn = 0
    for encounters in emr.values():
        named += sum(the_names_corrected(encounter) for encounter in encounters)
        rate = the_filtration_rate_now(encounters)
        if rate is not None and rate < A_BISPHOSPHONATE_IS_WITHHELD_UNDER:
            swapped += sum(the_tablet_replaced_by_the_injection(one) for one in encounters)
        else:
            withdrawn += sum(the_refusal_withdrawn(one) for one in encounters)
    counted = {"a drug that does not exist, given the name it describes": named,
               "a weekly tablet replaced by the injection a failing kidney allows": swapped,
               "a refusal withdrawn from a plan whose own eGFR does not support it": withdrawn}
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(path, emr)
    return counted


def main() -> None:
    """Let the bone drug be one the kidney allows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
