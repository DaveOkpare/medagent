"""Let a basal insulin be dosed the way a basal insulin is given.

Insulin glargine is injected under the skin, measured in units, once a day. Every glargine order in
this corpus says exactly that: three hundred and fifty-four orders, all of them in units and all
of them once daily, climbing two units at a time -- eight, ten, twelve -- as a titration against
fasting readings should.

The prose does not. A hundred and sixty passages in thirty-two records call the same drug "insulin
glargine 500 mg PO BID", and around them sits the rest of a metformin plan: a ladder of five
hundred, eight hundred and fifty and a thousand milligrams, doses taken with meals, and
gastrointestinal upset as the thing that limits them. The drug name was changed and the sentence
was not, so the record now prescribes a basal insulin as an oral tablet at a hundredfold dose.

The order is the side that is right. Each of the hundred and sixty passages sits in a record whose
own order reads a dose in units once daily, several of these records explain in prose that metformin
was stopped for the kidney and "the glucose is handed to a basal insulin started at a low dose and
titrated against fasting readings", and the climbing unit doses are what the highlights quote.

So a hundred and six of the passages are rewritten by rule to the dose their own visit ordered, and
the other fifty-four by hand: twenty-five escalation sentences, taken to the next rung of the
corpus's own ladder two units up, and twenty-nine that carry a route, a frequency or a rationale
the drug has no use for -- among them an editorial note an earlier repair left in the chart.

Correctly written mentions are left alone: the pass only reads a glargine dose written in
milligrams, so PT000005's "glargine 18 units once daily" and PT000350's "glargine 12 units SC once
daily" are untouched, as are the bolus-dose increases in PT000169 and PT000265 that are already in
units.

Usage:
    python src/sampling/let_a_basal_insulin_be_dosed_the_way_it_is_given.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "emr.json", "eval": "emr_eval.json"}

THE_DRUG = "glargine"
# The rung the corpus's own orders climb by, in units.
A_RUNG_OF_THE_LADDER = 2

# A glargine dose written in milligrams, with whatever route and frequency the sentence gave it.
AS_THE_DOSE_IS_WRITTEN = re.compile(
    r"insulin glargine\s+\d+(?:\.\d+)?\s*[  ]?mg"
    r"(?:\s+(?:PO|oral tablet|orally|oral|taken orally|taken))?"
    r"(?:\s+(?:BID|TID|twice daily|twice-daily|twice‑daily|three times daily))?"
    r"(?:\s+with meals)?",
    re.IGNORECASE,
)


class AsTheLadderReads(NamedTuple):
    """One sentence whose milligram ladder the dose rule cannot phrase on its own."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_LADDER_READS: Tuple[AsTheLadderReads, ...] = (
    AsTheLadderReads(
        "main", "PT000093", 11, "plan",
        "if tolerated, consider increasing to 850 mg twice daily to improve control",
        "if tolerated, consider increasing to 16 units once daily to improve control"),
    AsTheLadderReads(
        "main", "PT000093", 25, "plan",
        "the option of increasing to 500 mg TID if tolerated",
        "the option of increasing to 22 units once daily if tolerated"),
    AsTheLadderReads(
        "main", "PT000117", 4, "plan",
        "with a view to increasing the dose to 850 mg twice daily",
        "with a view to increasing the dose to 10 units once daily"),
    AsTheLadderReads(
        "main", "PT000117", 9, "plan",
        "increase insulin glargine to 1000 mg twice daily if tolerated",
        "increase insulin glargine to 10 units once daily if tolerated"),
    AsTheLadderReads(
        "main", "PT000197", 1, "plan",
        "insulin glargine 1000 mg twice daily will be continued and titrated as tolerated",
        "insulin glargine 8 units subcutaneously once daily will be continued and titrated as "
        "tolerated"),
    AsTheLadderReads(
        "main", "PT000250", 2, "plan",
        "advise gradual dose increase to 1000 mg BID if gastrointestinal side‑effects permit",
        "advise gradual dose increase to 10 units once daily if fasting readings call for it"),
    AsTheLadderReads(
        "main", "PT000250", 3, "plan",
        "If tolerated, increase to 1000 mg BID at the next visit",
        "If tolerated, increase to 10 units once daily at the next visit"),
    AsTheLadderReads(
        "main", "PT000250", 7, "plan",
        "with a view to increasing the dose to 1000 mg twice daily",
        "with a view to increasing the dose to 10 units once daily"),
    AsTheLadderReads(
        "main", "PT000321", 8, "plan",
        "and increase to 500 mg TID (total 1500 mg/day) if tolerated",
        "and increase to 20 units once daily if tolerated"),
    AsTheLadderReads(
        "main", "PT000364", 4, "plan",
        "insulin glargine 500 mg will be continued twice daily",
        "insulin glargine 8 units subcutaneously once daily will be continued"),
    AsTheLadderReads(
        "main", "PT000364", 6, "plan",
        "insulin glargine 500 mg twice daily will be maintained",
        "insulin glargine 8 units subcutaneously once daily will be maintained"),
    AsTheLadderReads(
        "main", "PT000364", 7, "plan",
        "increase insulin glargine to 500 mg PO BID (from once daily)",
        "increase insulin glargine to 10 units once daily (from eight)"),
    AsTheLadderReads(
        "main", "PT000406", 7, "plan",
        "insulin glargine 500 mg will be continued twice daily",
        "insulin glargine 8 units subcutaneously once daily will be continued"),
    AsTheLadderReads(
        "main", "PT000406", 9, "plan",
        "consider dose escalation to 850 mg BID",
        "consider dose escalation to 10 units once daily"),
    AsTheLadderReads(
        "main", "PT000406", 10, "assessment",
        "insulin glargine 500 mg BID continued",
        "insulin glargine 8 units subcutaneously once daily continued"),
    AsTheLadderReads(
        "main", "PT000437", 1, "plan",
        "with a view to increase the dose to 1000 mg twice daily after two weeks if she "
        "tolerates it without gastrointestinal upset",
        "with a view to increase the dose to 10 units once daily after two weeks if her fasting "
        "readings stay above target"),
    AsTheLadderReads(
        "main", "PT000437", 3, "plan",
        "and consider increasing the dose to 850 mg twice daily",
        "and consider increasing the dose to 14 units once daily"),
    AsTheLadderReads(
        "main", "PT000437", 7, "plan",
        "Discuss modest dose escalation to 1000 mg BID if tolerated",
        "Discuss modest dose escalation to 22 units once daily if tolerated"),
    AsTheLadderReads(
        "main", "PT000437", 9, "plan",
        "increase insulin glargine to 500 mg three times daily (total 1500 mg/day)",
        "increase insulin glargine to 24 units once daily"),
    AsTheLadderReads(
        "main", "PT000437", 15, "plan",
        "and consider increasing the dose to 1000 mg twice daily",
        "and consider increasing the dose to 28 units once daily"),
    AsTheLadderReads(
        "main", "PT000437", 21, "plan",
        "and consider increasing the dose to 2000 mg twice daily",
        "and consider increasing the dose to 30 units once daily"),
    AsTheLadderReads(
        "main", "PT000437", 22, "plan",
        "consider dose escalation to 850 mg BID",
        "consider dose escalation to 32 units once daily"),
    AsTheLadderReads(
        "main", "PT000437", 25, "plan",
        "Increase insulin glargine to 850 mg twice daily; counsel on gastrointestinal "
        "side‑effects",
        "Increase insulin glargine to 36 units once daily; counsel on recognising hypoglycaemia"),
    AsTheLadderReads(
        "main", "PT000441", 4, "plan",
        "insulin glargine 500 mg will be maintained twice daily",
        "insulin glargine 10 units subcutaneously once daily will be maintained"),
    AsTheLadderReads(
        "main", "PT000441", 4, "plan",
        "the dose will be increased to 850 mg twice daily",
        "the dose will be increased to 12 units once daily"),
)


AS_THE_ROUTE_READS: Tuple[AsTheLadderReads, ...] = (
    AsTheLadderReads(
        "main", "PT000005", 7, "plan",
        "insulin glargine 16 units PO daily",
        "insulin glargine 16 units subcutaneously once daily"),
    AsTheLadderReads(
        "main", "PT000005", 22, "plan",
        "once daily; advise adherence with meals",
        "once daily; advise a consistent evening time"),
    AsTheLadderReads(
        "main", "PT000012", 11, "plan",
        "insulin glargine rarely causes gastrointestinal upset",
        "insulin glargine does not upset the stomach"),
    AsTheLadderReads(
        "main", "PT000117", 2, "plan",
        "once daily to minimise gastrointestinal upset; continue indefinitely",
        "once daily, given in the evening; continue indefinitely"),
    AsTheLadderReads(
        "main", "PT000182", 7, "plan",
        "insulin glargine 18 units PO once daily",
        "insulin glargine 18 units subcutaneously once daily"),
    AsTheLadderReads(
        "main", "PT000199", 8, "plan",
        "insulin glargine 22 units subcutaneously twice daily for 30\u202fdays",
        "insulin glargine 22 units subcutaneously once daily for 30\u202fdays"),
    AsTheLadderReads(
        "main", "PT000199", 9, "plan",
        "once daily, reinforcing timing with meals and",
        "once daily, reinforcing a consistent evening time and"),
    AsTheLadderReads(
        "main", "PT000269", 18, "plan",
        "insulin glargine 26 units subcutaneously once daily (dose documented as PO BID in "
        "original plan; corrected to subcutaneous once daily as per standard practice)",
        "insulin glargine 26 units subcutaneously once daily"),
    AsTheLadderReads(
        "main", "PT000321", 3, "plan",
        "counsel on gastrointestinal side\u2011effects and advise gradual titration if needed",
        "counsel on recognising hypoglycaemia and advise gradual titration if needed"),
    AsTheLadderReads(
        "main", "PT000321", 7, "subjective",
        "splitting her insulin glargine tablets when money is tight",
        "spacing out her insulin glargine doses when money is tight"),
    AsTheLadderReads(
        "main", "PT000325", 2, "plan",
        "titrate up to 1\u202fU twice daily based on fasting glucose targets",
        "titrate up by 2 units at a time based on fasting glucose targets"),
    AsTheLadderReads(
        "main", "PT000364", 3, "plan",
        "advise gradual dose escalation if gastrointestinal intolerance occurs",
        "advise gradual dose escalation against the fasting readings"),
    AsTheLadderReads(
        "main", "PT000376", 2, "plan",
        "counsel on gastrointestinal side effects and plan to titrate to 1000\u202fmg BID if "
        "tolerated after 2\u202fweeks",
        "counsel on recognising hypoglycaemia and plan to titrate to 10 units once daily if "
        "tolerated after 2\u202fweeks"),
    AsTheLadderReads(
        "main", "PT000376", 5, "subjective",
        "and insulin glargine twice daily",
        "and insulin glargine each evening"),
    AsTheLadderReads(
        "main", "PT000406", 4, "plan",
        "monitor tolerance and consider titration to 850\u202fmg BID if no gastrointestinal "
        "adverse effects",
        "monitor tolerance and consider titration to 10 units once daily if the fasting "
        "readings stay above target"),
    AsTheLadderReads(
        "main", "PT000428", 28, "plan",
        "insulin glargine 32 units PO daily",
        "insulin glargine 32 units subcutaneously once daily"),
    AsTheLadderReads(
        "main", "PT000437", 3, "plan",
        "advising Grace to take it with meals to minimise gastrointestinal upset, and",
        "advising Grace to take it at the same time each evening, and"),
    AsTheLadderReads(
        "main", "PT000437", 5, "plan",
        "reinforce adherence and discuss timing with meals",
        "reinforce adherence and discuss a consistent evening time"),
    AsTheLadderReads(
        "main", "PT000437", 9, "plan",
        "to 24 units once daily and reinforce timing with meals",
        "to 24 units once daily and reinforce a consistent evening time"),
    AsTheLadderReads(
        "main", "PT000437", 9, "plan",
        "taught patient correct timing of insulin glargine with meals",
        "taught patient correct timing of insulin glargine in the evening"),
    AsTheLadderReads(
        "main", "PT000437", 25, "plan",
        "stress the importance of taking with meals",
        "stress the importance of taking it at the same time each evening"),
    AsTheLadderReads(
        "main", "PT000441", 3, "plan",
        "counsel on gradual titration to 1000\u202fmg BID as tolerated",
        "counsel on gradual titration to 10 units once daily as tolerated"),
    AsTheLadderReads(
        "main", "PT000441", 8, "plan",
        "Reinforce insulin glargine dosing: 500\u202fmg orally twice daily with meals "
        "(breakfast and dinner)",
        "Reinforce insulin glargine dosing: 18 units subcutaneously once daily in the evening"),
    AsTheLadderReads(
        "main", "PT000490", 10, "plan",
        "Continue insulin glargine 16 units PO daily",
        "Continue insulin glargine 16 units subcutaneously once daily"),
    AsTheLadderReads(
        "eval", "EV000063", 3, "plan",
        "insulin glargine will be continued at 1000\u202fmg twice daily",
        "insulin glargine will be continued at 8 units subcutaneously once daily"),
    AsTheLadderReads(
        "eval", "EV000065", 3, "plan",
        "plan to titrate to 1\u202funit twice daily as tolerated",
        "plan to titrate up by 2 units at a time as tolerated"),
    AsTheLadderReads(
        "eval", "EV000099", 1, "plan",
        "once daily will remain twice daily for ongoing glycaemic management",
        "once daily will continue for ongoing glycaemic management"),
    AsTheLadderReads(
        "eval", "EV000178", 2, "plan",
        "titrate to target dose of 1\u202fg BID as tolerated",
        "titrate to a target of 10 units once daily as tolerated"),
    AsTheLadderReads(
        "main", "PT000282", 2, "plan",
        "with a plan to titrate insulin glargine to a total of 2\u202fg per day as tolerated",
        "with a plan to titrate insulin glargine to 10 units once daily as tolerated"),
)

def the_dose_this_visit_orders(encounters: Sequence[Dict[str, Any]], at: int) -> Optional[int]:
    """Read the glargine dose a visit orders, or the most recent one before it.

    Args:
        encounters: The record's whole chart.
        at: The visit whose dose is wanted.

    Returns:
        The dose in units, or `None` if the record orders none up to that visit.
    """
    ordered: Optional[int] = None
    for encounter in encounters:
        for order in encounter.get("medications") or []:
            if THE_DRUG in order["drug_name"].lower():
                ordered = int(order["dosage"])
        if encounter["metadata"]["event_index"] == at:
            return ordered
    return ordered


def the_ladder_settled(encounters: Sequence[Dict[str, Any]], row: AsTheLadderReads) -> int:
    """Let one milligram ladder read as the units its record climbs.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the field and the sentence as it reads.

    Returns:
        1 if the sentence moved, 0 if it was already settled.

    Raises:
        ValueError: If the visit, the field or the sentence is not there to correct.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        note = (encounter.get("note") or {}).get("note") or {}
        written = note.get(row.field)
        if not isinstance(written, str):
            msg = f"{row.mrn} visit {row.at} has no {row.field} to correct"
            raise ValueError(msg)
        if row.was not in written:
            if row.instead in written:
                return 0
            msg = f"{row.mrn} visit {row.at} {row.field} does not say {row.was!r}"
            raise ValueError(msg)
        note[row.field] = written.replace(row.was, row.instead)
        return 1
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def the_doses_settled(encounters: Sequence[Dict[str, Any]]) -> int:
    """Let every milligram glargine dose in one record read as the units it was ordered in.

    Args:
        encounters: The record's whole chart, edited in place.

    Returns:
        How many passages moved.

    Raises:
        ValueError: If a passage names the drug in milligrams and the record orders none.
    """
    moved = 0
    for encounter in encounters:
        note = (encounter.get("note") or {}).get("note") or {}
        at = encounter["metadata"]["event_index"]
        for field, written in note.items():
            if not isinstance(written, str) or THE_DRUG not in written.lower():
                continue
            if not AS_THE_DOSE_IS_WRITTEN.search(written):
                continue
            ordered = the_dose_this_visit_orders(encounters, at)
            if ordered is None:
                msg = f"visit {at} {field} doses glargine in milligrams and no order says in what"
                raise ValueError(msg)
            as_given = f"insulin glargine {ordered} units subcutaneously once daily"
            note[field], how_many = AS_THE_DOSE_IS_WRITTEN.subn(as_given, written)
            moved += how_many
    return moved


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let every basal insulin in one cohort be dosed the way it is given.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in AS_THE_LADDER_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a milligram ladder for a drug given in units",
                  the_ladder_settled(emr[row.mrn], row))
    for row in AS_THE_ROUTE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a route, a frequency or a rationale from another drug",
                  the_ladder_settled(emr[row.mrn], row))
    for encounters in emr.values():
        tally("a basal insulin dosed in milligrams by mouth", the_doses_settled(encounters))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a basal insulin be dosed the way a basal insulin is given."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
