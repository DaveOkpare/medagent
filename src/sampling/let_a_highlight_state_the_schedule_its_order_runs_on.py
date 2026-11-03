"""Let a medication highlight state the schedule its own order runs on.

`emr_encounter_builder` writes a visit's medication highlights from its orders, one line per
order, as `"{drug_name} {dosage:g} {dosage_unit} {frequency}"`. The medication list is the
authoritative copy, so a highlight that quotes an order and names a different schedule is the
residue of an order that moved after the highlight was written.

Of 14,751 medication highlights, 8,554 state a schedule their order runs on, 4,228 name a class or
a plan rather than one dose -- "Analgesic (e.g. paracetamol) for pain", "Iron and folic acid
supplementation" -- which no order list can contradict, and 993 carry a dose and no schedule at
all. Eleven quote no order of their own visit, which is
`let_the_highlight_name_the_drug_the_visit_ordered`'s class rather than this one. A highlight may
name its drug more briefly than the order does -- "tetanus-diphtheria toxoid" against an order for
the "tetanus-diphtheria toxoid vaccine" -- so either name standing at the front of the other is
read as the same drug.

That leaves 965 highlights in 518 records, across 43 drugs, naming a schedule their order denies:

* 745 read "every 24 hours" against an order written "once only". Every one is a dose given once:
  121 tetanus-diphtheria toxoids, 78 albendazoles, 71 praziquantels, 49 azithromycins and 45
  single-dose doxycyclines, the insulin of a hyperkalaemia given with dextrose, the loading doses
  of phenytoin, digoxin, clopidogrel and aspirin, and 14 tenecteplase boluses. A reader following
  the highlight would repeat a stat dose daily, and each order's own duration says otherwise --
  "single dose", "loading dose then 75 mg daily for 12 months", "single weight-based bolus".
* 119 read "every 24 hours" against a continuous infusion. These are rate orders: insulin at
  7 units/hour titrated against glucose and ketones, octreotide at 50 mcg/hour, glyceryl
  trinitrate titrated to pressure. The highlight keeps a dose and a period the order no longer
  holds, so the rate and its unit move with the schedule.
* 42 read "every 8 hours" against "once only", 40 of them tranexamic acid, whose duration reads
  "loading over 10 minutes then 1 g over 8 hours" -- an infusion over eight hours, not a dose
  every eight.
* 41 read "every 24 hours" against "on scheduled days": vitamin A on days 1, 2 and 14, and rabies
  vaccine on days 0, 3, 7 and 14.
* 8 enoxaparins read "every 12 hours" against "once daily". Each is a milligram per kilogram in a
  patient whose record states chronic kidney disease, which is the treatment dose at a filtration
  rate below thirty, and `let_the_kidneys_rate_govern_what_is_written_beside_it` has already
  settled EV000171's as correct. The highlight is the template's unadjusted line.
* 5 potassium chlorides and magnesium sulfates read a period against an infusion, 4 cefixime and
  ceftriaxone highlights read "twice daily" against a once-daily paediatric dose, and one
  paracetamol reads "four times daily" against an as-needed order.

Each of the 965 is written again from its order, which is the builder's own rendering: 796 take
the order's schedule alone, 168 take its dose and unit too, because an infusion charted at a rate
carries neither the old figure nor the old unit, and one takes the fuller drug name as well.

Two frequencies that mean the same schedule are not a contradiction, so `clinical_rules`'
`DOSES_PER_DAY` decides: "every 24 hours" against "once daily" and "four times daily" against
"every 6 hours" are left alone, as is a highlight that elaborates its order rather than
contradicting it -- "paracetamol 500 mg oral every 6 hours as needed for pain" against an order
written every 6 hours. Where a visit holds a loading dose and a maintenance order for one drug,
the highlight quoting either of them states a schedule one of them runs on, and both stay.

The eval pilot extract holds its own copy of each of its forty patients, so the same settling runs
over those timelines against the extract's own visits, where thirty of the 965 are written again.

Usage:
    python src/sampling/let_a_highlight_state_the_schedule_its_order_runs_on.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.corpus_files import write
from sampling.let_the_highlight_name_the_drug_the_visit_ordered import (
    A_HIGHLIGHT_NAMES_ONE_DRUG, the_drug_a_highlight_names, the_order_as_a_highlight)

import clinical_rules as viewer_rules

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# The forty-session extract the eval pilot is drawn from, which every pass carries its own
# corrections into.
PILOT_EXTRACT = "eval_pilot_40_sessions.json"

# What the census above found, so that a test can hold the corpus to it. Six highlights came off
# when `let_a_problem_list_hold_the_lives_one_body_can` thinned PT000220's and PT000428's problem
# lists: the visits that existed only to carry the illnesses they let go went with them. Ten more
# came on when `let_a_dose_be_one_the_kidney_can_clear` separated five combination tablets into
# the three drugs each holds. Two more came on with the metformin and amlodipine of the diabetes
# review `let_a_walkthrough_have_the_visit_it_walks_through` wrote down for PT001205 -- a visit
# added, so the census total grows rather than the withdrawal count.
MEDICATION_HIGHLIGHTS = 14757
OF_THOSE_STATING_A_SCHEDULE_THEIR_ORDER_RUNS_ON = 8554
OF_THOSE_NAMING_A_CLASS_RATHER_THAN_A_DOSE = 4228
OF_THOSE_CARRYING_A_DOSE_AND_NO_SCHEDULE = 993
OF_THOSE_QUOTING_NO_ORDER_OF_THEIR_VISIT = 11
HIGHLIGHTS_STATING_A_SCHEDULE_THEIR_ORDER_DENIES = 965
RECORDS_THEY_SIT_IN = 518
OF_THOSE_THE_SCHEDULE_ALONE = 796
OF_THOSE_THE_DOSE_AND_UNIT_TOO = 168
OF_THOSE_THE_FULLER_DRUG_NAME_TOO = 1
THE_SAME_HIGHLIGHTS_IN_THE_PILOT_EXTRACT = 30

# The schedules the EMR schema writes into an order's `frequency`, longest first so that
# "every 12 hours" is recognised before "every 1 hours" could be read out of it.
THE_SCHEDULES_AN_ORDER_IS_WRITTEN_ON = tuple(sorted(
    set(viewer_rules.DOSES_PER_DAY) | {
        "once only", "as needed", "continuous infusion", "on scheduled days", "once weekly",
        "once monthly", "every hour", "every 2 hours", "every 5 minutes", "every 15 minutes",
        "every 20 minutes"},
    key=len, reverse=True))
# A narrow or non-breaking space between a dose and its unit is the corpus's own typography, and
# reads as an ordinary space when a highlight is matched against an order.
THE_SPACES_A_DOSE_IS_WRITTEN_WITH = "    "
A_RUN_OF_SPACE = re.compile(r"\s+")


def plainly(written: str) -> str:
    """One highlight with its typographic spaces read as ordinary ones.

    Args:
        written: The highlight as the timeline holds it.

    Returns:
        The same text, single-spaced.
    """
    settled = written
    for space in THE_SPACES_A_DOSE_IS_WRITTEN_WITH:
        settled = settled.replace(space, " ")
    return A_RUN_OF_SPACE.sub(" ", settled).strip()


def the_schedule_a_highlight_states(highlight: str) -> str:
    """The schedule a dose-bearing highlight ends on, or the empty string.

    Args:
        highlight: The highlight as the timeline holds it.

    Returns:
        The schedule, or "" where the highlight names no dose or no schedule.
    """
    if not the_drug_a_highlight_names(plainly(highlight)):
        return ""
    ends = plainly(highlight).lower()
    return next((one for one in THE_SCHEDULES_AN_ORDER_IS_WRITTEN_ON
                 if ends.endswith(" " + one)), "")


def one_schedule_is_the_other(said: str, ordered: str) -> bool:
    """Whether two frequencies name the same schedule.

    Args:
        said: The schedule the highlight states.
        ordered: The schedule the order is written on.

    Returns:
        Whether a reader following either would take the drug as often.
    """
    if said == ordered:
        return True
    per_day = viewer_rules.DOSES_PER_DAY
    return said in per_day and ordered in per_day and per_day[said] == per_day[ordered]


def the_dose_an_order_is_written_at(order: Dict[str, Any]) -> str:
    """One order's drug, dose and unit, as a highlight quoting it would open.

    Args:
        order: The prescription.

    Returns:
        The opening, lowercased.
    """
    dose = order.get("dosage")
    doses = f"{float(dose):g}" if isinstance(dose, (int, float)) else str(dose or "")
    parts = (str(order.get("drug_name") or ""), doses, str(order.get("dosage_unit") or ""))
    return plainly(" ".join(part for part in parts if part)).lower()


def the_drug_phrase_a_highlight_names(highlight: str) -> str:
    """Everything a dose-bearing highlight says before its dose, lowercased.

    Args:
        highlight: The highlight as the timeline holds it.

    Returns:
        The drug the highlight names, or "" where it names no dose.
    """
    found = A_HIGHLIGHT_NAMES_ONE_DRUG.match(plainly(highlight))
    return found.group("drug").strip().lower() if found else ""


def it_names_the_same_drug(highlight: str, order: Dict[str, Any]) -> bool:
    """Whether a highlight and an order name one drug.

    A highlight may say less than the order it was written from -- "tetanus-diphtheria toxoid"
    against an order for the "tetanus-diphtheria toxoid vaccine" -- so either name standing at the
    front of the other is the same drug.

    Args:
        highlight: The highlight as the timeline holds it.
        order: The prescription.

    Returns:
        Whether the highlight could have been written from this order.
    """
    ordered = str(order.get("drug_name") or "").lower()
    if not ordered:
        return False
    return (plainly(highlight).lower().startswith(ordered + " ")
            or ordered.startswith(the_drug_phrase_a_highlight_names(highlight) + " "))


def the_orders_a_highlight_could_quote(highlight: str,
                                       orders: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The visit's orders whose drug the highlight names, closest first.

    An order whose dose and unit the highlight also quotes is the one it was written from, which is
    what tells a loading dose from the maintenance order beside it.

    Args:
        highlight: The highlight as the timeline holds it.
        orders: The visit's prescriptions.

    Returns:
        The orders it could have been written from, or an empty list.
    """
    opens = plainly(highlight).lower()
    named = [order for order in orders if it_names_the_same_drug(highlight, order)]
    quoted = [order for order in named if opens.startswith(the_dose_an_order_is_written_at(order) + " ")]
    closest = quoted or named
    if not closest:
        return []
    longest = max(len(str(order["drug_name"])) for order in closest)
    return [order for order in closest if len(str(order["drug_name"])) == longest]


def the_order_a_highlight_denies(highlight: str,
                                 orders: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The order a highlight quotes and states the wrong schedule for.

    Args:
        highlight: The highlight as the timeline holds it.
        orders: The visit's prescriptions.

    Returns:
        The order the highlight should have been written from, or `None` where it states a schedule
        one of them runs on, quotes none of them, or cannot choose between two that disagree.
    """
    said = the_schedule_a_highlight_states(highlight)
    if not said:
        return None
    opens = plainly(highlight).lower()
    could = the_orders_a_highlight_could_quote(highlight, orders)
    if any(one_schedule_is_the_other(said, str(order.get("frequency") or ""))
           or str(order.get("frequency") or "").lower() in opens for order in could):
        return None
    schedules = {str(order.get("frequency") or "") for order in could}
    return could[0] if len(schedules) == 1 else None


def the_highlights_settled(entry: Dict[str, Any], orders: Sequence[Dict[str, Any]]) -> int:
    """Bring one timeline entry's medication highlights to their orders' schedules, in place.

    Args:
        entry: The plan item, whose highlights are corrected in place.
        orders: The visit's prescriptions.

    Returns:
        How many highlights changed.
    """
    highlights = (entry.get("key_highlights") or {}).get("medication_highlights")
    if not highlights:
        return 0
    settled = list(highlights)
    for position, highlight in enumerate(settled):
        denied = the_order_a_highlight_denies(str(highlight), orders)
        if denied is not None:
            settled[position] = the_order_as_a_highlight(denied)
    changed = sum(1 for before, after in zip(highlights, settled) if before != after)
    if changed:
        entry["key_highlights"]["medication_highlights"] = settled
    return changed


def the_timeline_settled(patient: Dict[str, Any], encounters: Any) -> int:
    """Bring one patient's medication highlights to their visits' schedules, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, read for what each one ordered.

    Returns:
        How many highlights changed.
    """
    by_index = {(encounter.get("metadata") or {}).get("event_index"): encounter
                for encounter in encounters or ()}
    changed = 0
    for entry in patient.get("expected_event_timeline") or ():
        encounter = by_index.get(entry.get("event_index"))
        if encounter is not None:
            changed += the_highlights_settled(entry, encounter.get("medications") or [])
    return changed


def _pilot(dry_run: bool) -> Dict[str, int]:
    """Settle the pilot extract's own copy of each patient's highlights."""
    path = DATA_DIR / PILOT_EXTRACT
    if not path.exists():
        return {}
    held = json.loads(path.read_text(encoding="utf-8"))
    changed = sum(the_timeline_settled(session.get("patient") or {}, session.get("emr_timeline"))
                  for session in held)
    if changed and not dry_run:
        write(path, held)
    return {"a highlight brought to its order's schedule": changed} if changed else {}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's medication highlights."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    changed = sum(the_timeline_settled(patient, emr.get(patient["mrn_no"])) for patient in patients)
    if changed and not dry_run:
        write(DATA_DIR / patients_file, patients)
    return {"a highlight brought to its order's schedule": changed} if changed else {}


def main() -> None:
    """Let a highlight state the schedule its order runs on."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    counted = {cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}
    counted["pilot"] = _pilot(arguments.dry_run)
    print(json.dumps(counted, indent=1))


if __name__ == "__main__":
    main()
