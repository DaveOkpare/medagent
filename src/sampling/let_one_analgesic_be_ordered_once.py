"""Leave one analgesic in each list that holds the same one twice.

Twenty-seven visits order **one oral analgesic twice**, and thirteen of them exceed its own daily
ceiling on the standing orders alone: PT000183 e18 and EV000009 e5 reach seven grams of paracetamol a day against a
maximum of four, PT000182 e20 and PT000467 e27 reach six, and PT000146 e27 writes five grams
*indefinitely*. PT000163 e24 reaches 2.8 g of ibuprofen against the 1,200 mg a day its own plan
states. Four grams is the hepatotoxic threshold, so this is the one duplicate in the corpus that
is dangerous rather than untidy.

Each pair is the same substitution read twice. The second rung of a two-drug ladder was renamed to
the first, and the sentence it left behind still describes the drug that was taken out:

    "paracetamol 1000 mg orally every six hours ..., with paracetamol 500 mg as an alternative
     **if non-steroidal anti-inflammatory drugs are contraindicated**"
    "Add Paracetamol 500 mg PO q6h PRN **if paracetamol not tolerated**"
    "paracetamol 1000 mg PO q8h PRN **if no contraindication**"
    "paracetamol 1000 mg PO q8h for 5 days **for pain and inflammation**"
    "**Analgesia/anti-inflammatory**: paracetamol 500 mg PO three times daily with meals"
    "paracetamol 1000 mg orally three times daily for 7 days -- **commence after malaria and
     dengue have been excluded**"
    "paracetamol and paracetamol are low-cost generics readily available locally"

In seven visits the drug is ordered under **both of its names at once** -- an `acetaminophen` the
record already held and a `paracetamol` written beside it -- which is how a duplicate check on the
name alone misses one. The American name is house usage and stands in a hundred and forty-nine
orders elsewhere; what is wrong is only a single list naming one drug twice, so those seven lists
are brought onto one name and the rest are left as they are.

Which of the two stands is read off the visit's own prose, never off the doses: the regimen the
plan actually describes is kept and the one only the order list remembers is dropped. PT000227 e31
reports its back pain "well controlled with occasional paracetamol" and keeps the 500 mg
six-hourly; PT000978 e1 and e2 keep the four-times-daily course the post-operative notes follow;
EV000216 e21 and PT000183 e18 keep the short intensive course and drop the long one.

What is left alone. A loading dose with a maintenance dose beside it, a bolus with its infusion,
and a regular order with a rescue dose under the ceiling are all correct prescribing, and the
corpus holds three hundred and sixty-nine such pairs: Ringer's lactate at 30 then 70 mL/kg, a
pantoprazole bolus and infusion, aspirin 300 mg once then 81 mg daily, basal with bolus insulin,
a nicotine patch with gum. PT000022 e24 and PT000020 e7 pair a regular order with an as-needed one
and stay inside four grams.

Six planned visits quote the dropped order in a medication highlight, and each of them already
quotes the regimen that stands, so the stale line goes rather than being re-pointed. Two of the
six name the surviving dose on the withdrawn schedule, which a check reading the dose alone does
not see; the rest of the plan's analgesic lines claim no dose at all and stay.

This pass reads the prose as `let_a_paracetamol_read_at_its_own_strength` leaves it, so it runs
after that one: PT000314 e28's plan names only its 500 mg once the stranded 400 mg line is gone,
and a row here anchored on the earlier wording would go stale.

Usage:
    python src/sampling/let_one_analgesic_be_ordered_once.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# The drug written under two names, and the name the corpus keeps.
THE_AMERICAN_NAME = "acetaminophen"
THE_NAME_THE_CORPUS_KEEPS = "paracetamol"
# What an adult may take in a day of each, which the duplicates breached.
A_DAILY_CEILING_MG = {"paracetamol": 4000.0, "ibuprofen": 2400.0}

# Every name this pass reports a rewrite under. A cohort is written out only when one of these
# counted, so a repair added outside this tuple would be made and then thrown away.
AS_A_REWRITE_IS_REPORTED = ("a duplicate order dropped from its list",
                            "an order brought onto the drug's one name",
                            "a passage naming the one regimen that stands",
                            "a highlight quoting the order that went")

# The order the visit's prose does not keep: record, visit, drug, dose and how often.
AS_A_DUPLICATE_ORDER_IS_DROPPED: Tuple[Tuple[str, int, str, float, str], ...] = (
    ("PT000082", 15, "paracetamol", 500.0, "three times daily"),
    ("PT000092", 3, "paracetamol", 500.0, "every 6 hours"),
    ("PT000116", 14, "paracetamol", 500.0, "as needed"),
    ("PT000146", 9, "paracetamol", 1000.0, "three times daily"),
    ("PT000146", 13, "paracetamol", 1000.0, "as needed"),
    ("PT000146", 17, "paracetamol", 1000.0, "as needed"),
    ("PT000146", 24, "paracetamol", 1000.0, "three times daily"),
    ("PT000146", 26, "paracetamol", 1000.0, "as needed"),
    ("PT000146", 27, "paracetamol", 1000.0, "three times daily"),
    ("PT000163", 24, "ibuprofen", 400.0, "every 6 hours"),
    ("PT000182", 20, "paracetamol", 500.0, "every 6 hours"),
    ("PT000183", 18, "paracetamol", 1000.0, "three times daily"),
    ("PT000227", 9, "paracetamol", 1000.0, "three times daily"),
    ("PT000227", 30, "paracetamol", 1000.0, "as needed"),
    ("PT000227", 31, "paracetamol", 1000.0, "three times daily"),
    ("PT000228", 16, "paracetamol", 500.0, "as needed"),
    ("PT000314", 28, "paracetamol", 1000.0, "three times daily"),
    ("PT000348", 20, "paracetamol", 500.0, "as needed"),
    ("PT000399", 6, "paracetamol", 1000.0, "three times daily"),
    ("PT000399", 7, "paracetamol", 1000.0, "three times daily"),
    ("PT000467", 3, "paracetamol", 1000.0, "three times daily"),
    ("PT000467", 27, "paracetamol", 500.0, "every 6 hours"),
    ("PT000734", 1, "paracetamol", 500.0, "as needed"),
    ("PT000978", 1, "paracetamol", 500.0, "three times daily"),
    ("PT000978", 2, "paracetamol", 500.0, "three times daily"),
    ("EV000009", 5, "paracetamol", 1000.0, "three times daily"),
    ("EV000216", 21, "paracetamol", 500.0, "three times daily"),
)

# An order written in the American name, with the frequency its own plan gives where the order
# does not already carry it.
AS_THE_ONE_NAME_IS_WRITTEN: Tuple[Tuple[str, int, Optional[str]], ...] = (
    ("PT000146", 9, None),
    ("PT000227", 9, None),
    ("PT000227", 30, None),
    ("PT000314", 28, None),
    ("PT000399", 6, None),
    ("PT000399", 7, "every 6 hours"),
    ("PT000467", 3, None),
)

# The sentence that still describes the drug the order list no longer holds.
AS_THE_PROSE_NAMES_ONE_REGIMEN: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("PT000082", 15, "subjective",
     "adherence to the prescribed paracetamol and paracetamol regimen",
     "adherence to the prescribed paracetamol regimen"),
    ("PT000082", 15, "plan",
     " If fever persists after 48 h, initiate paracetamol 500 mg PO t.i.d for up to "
     "7 days, provided no contraindication emerges (e.g., rising creatinine, "
     "gastrointestinal symptoms).",
     ""),
    ("PT000092", 3, "plan",
     "Analgesia/anti‑inflammatory: paracetamol",
     "Analgesia: paracetamol"),
    ("PT000092", 3, "plan",
     "paracetamol 500 mg PO every 6 hours PRN for breakthrough pain or fever.",
     ""),
    ("PT000092", 3, "plan",
     "paracetamol and paracetamol are low‑cost generics readily available locally",
     "paracetamol is a low‑cost generic readily available locally"),
    ("PT000116", 14, "plan",
     "paracetamol 1000 mg orally every six hours as needed for pain, not to exceed "
     "1200 mg per day, with paracetamol 500 mg as an alternative if non‑steroidal "
     "anti‑inflammatory drugs are contraindicated",
     "paracetamol 1000 mg orally every six hours as needed for pain, not to exceed 4 g "
     "per day"),
    ("PT000146", 13, "plan",
     " and paracetamol 1000 mg orally as needed for inflammatory knee pain "
     "(maximum 1.2 g per day)",
     ""),
    ("PT000146", 17, "plan",
     ", and take paracetamol 1000 mg up to three times daily if breakthrough pain occurs",
     ""),
    ("PT000146", 24, "plan",
     "paracetamol 1000 mg PO TID with food for a maximum of 5 days, and ",
     ""),
    ("PT000146", 26, "plan",
     "paracetamol 1000 mg PO q8h PRN if no contraindication, and ",
     ""),
    ("PT000146", 27, "plan",
     "paracetamol 1000 mg PO TID with food as needed, ",
     ""),
    ("PT000163", 24, "plan",
     "Analgesia: Ibuprofen 400 mg PO q6h PRN for forearm pain, maximum 1200 mg/day",
     "Analgesia: Ibuprofen 400 mg PO TID for the forearm and the knee, maximum "
     "1200 mg/day"),
    ("PT000163", 24, "plan",
     "Paracetamol 500 mg PO q6h PRN for back pain and Ibuprofen 400 mg PO TID for knee "
     "osteoarthritis",
     "Paracetamol 500 mg PO q6h PRN for back pain"),
    ("PT000182", 20, "plan",
     " Add Paracetamol 500 mg PO q6h PRN if paracetamol not tolerated.",
     ""),
    ("PT000182", 20, "plan",
     "Prescribed generic paracetamol and paracetamol are available at low cost",
     "Prescribed generic paracetamol is available at low cost"),
    ("PT000183", 18, "plan",
     "\n   b. paracetamol 1000 mg orally three times daily for 7 days – commence after "
     "malaria and dengue have been excluded.",
     ""),
    ("PT000183", 18, "plan",
     "Malaria rapid diagnostic test – to exclude malaria before NSAID therapy.",
     "Malaria rapid diagnostic test – to exclude malaria as a cause of the fever."),
    ("PT000227", 30, "plan",
     "maintain his current analgesic regimen of paracetamol 500 mg and paracetamol 1000 mg "
     "as required, taking paracetamol with food",
     "maintain his current analgesic regimen of paracetamol 500 mg as required, taking it with "
     "food"),
    ("PT000227", 31, "plan",
     "paracetamol 500 mg PO q6h PRN pain; paracetamol 1000 mg PO TID with food PRN; "
     "amitriptyline",
     "paracetamol 500 mg PO q6h PRN pain; amitriptyline"),
    ("PT000228", 16, "plan",
     "paracetamol 1000 mg PO q8h for 5 days for pain and inflammation",
     "paracetamol 1000 mg PO q8h for 5 days for pain"),
    ("PT000228", 16, "plan",
     "\n   - Paracetamol 500 mg PO PRN if NSAID contraindicated or residual pain persists.",
     ""),
    ("PT000348", 20, "plan",
     " c. Paracetamol 500 mg PO q6 hrs PRN for breakthrough pain.\n"
     " d. Continue chronic medications:",
     " c. Continue chronic medications:"),
    ("PT000399", 7, "plan",
     "Paracetamol 1 g PO q6h PRN (as previously prescribed acetaminophen)",
     "Paracetamol 1 g PO q6h PRN"),
    ("PT000467", 27, "plan",
     " and paracetamol 500 mg PO every 6 h PRN for fever or additional analgesia",
     ""),
    ("PT000734", 1, "plan",
     "paracetamol 500 mg PO q6h PRN and paracetamol 500 mg PO q8h PRN with food, mindful "
     "of liver disease",
     "paracetamol 500 mg PO q8h PRN with food, mindful of liver disease"),
    # Her liver takes five hundred milligrams a dose, so the order that survives is that.
    ("PT000978", 1, "daily_notes",
     "She was given paracetamol 500 mg PO tid and paracetamol 500 mg PO qid",
     "She was given paracetamol 500 mg PO qid"),
    ("PT000978", 2, "daily_notes",
     "1. paracetamol 500 mg oral three times daily for 5 days.\n"
     "2. paracetamol 500 mg oral four times daily for 3 days.\n"
     "Both agents administered as ordered; adherence verified.",
     "1. paracetamol 500 mg oral four times daily for 3 days.\n"
     "It was administered as ordered; adherence verified."),
    ("EV000009", 5, "plan",
     "paracetamol 1000 mg PO three times daily for 5 days and paracetamol 1000 mg PO four "
     "times daily for 3 days",
     "paracetamol 1000 mg PO four times daily for 3 days"),
    ("EV000011", 7, "plan",
     "Continue paracetamol 1000 mg PO as needed at onset of headache, not exceeding "
     "1200 mg per 24 h",
     "Continue paracetamol 1000 mg PO as needed at onset of headache, not exceeding 4 g "
     "per 24 h"),
    ("EV000216", 21, "plan",
     "\n   • paracetamol 500 mg PO TID for 5 days.",
     ""),
)


# The highlight that quotes the dropped order: record, visit, and the line. Each of these six
# visits already carries a highlight for the regimen that stands, so the line goes rather than
# being re-pointed -- re-pointing it would leave the visit quoting one order twice. The last two
# quote the right dose on the wrong schedule, which a check reading the dose alone does not see.
# Every other highlight of a dropped order is the generic "Analgesic (paracetamol/NSAID) ... as
# needed", which claims no dose and so is left standing.
AS_THE_HIGHLIGHT_OF_A_DROPPED_ORDER_GOES: Tuple[Tuple[str, int, str], ...] = (
    ("PT000082", 15, "paracetamol 500 mg three times daily"),
    ("PT000978", 1, "paracetamol 500 mg three times daily"),
    ("PT000978", 2, "paracetamol 500 mg three times daily"),
    ("EV000216", 21, "paracetamol 500 mg three times daily"),
    ("PT000183", 18, "paracetamol 1000 mg three times daily"),
    ("EV000009", 5, "paracetamol 1000 mg three times daily"),
)


def every_passage_of(encounter: Dict[str, Any], field: str) -> List[Tuple[Any, Any]]:
    """Every string a visit holds under one note field, as the container and key that hold it.

    Args:
        encounter: The visit.
        field: Which field of the note.

    Returns:
        One pair per string, so a caller can write a correction back in place.
    """
    found: List[Tuple[Any, Any]] = []

    def walk(held: Any, key: Any, within: Any) -> None:
        if isinstance(held, str):
            found.append((within, key))
        elif isinstance(held, dict):
            for inner, value in held.items():
                walk(value, inner, held)
        elif isinstance(held, list):
            for position, value in enumerate(held):
                walk(value, position, held)

    note = (encounter.get("note") or {}).get("note") or {}
    if field in note:
        walk(note[field], field, note)
    return found


def the_passage_settled(encounter: Dict[str, Any], field: str, written: str, instead: str) -> int:
    """Put one passage onto the single regimen its visit now orders, in place.

    Args:
        encounter: The visit, corrected in place.
        field: Which field of the note holds it.
        written: The passage as the row expects to find it.
        instead: What it should read.

    Returns:
        1 if it was rewritten, 0 if it already read that way.

    Raises:
        ValueError: If the passage reads neither way, so the row has gone stale.
    """
    passages = every_passage_of(encounter, field)
    for container, key in passages:
        if written in container[key]:
            container[key] = container[key].replace(written, instead)
            return 1
        if instead and instead in container[key]:
            return 0
    # A row that cuts a clause leaves nothing to look for, so its settled state is the absence of
    # the clause from every passage of the field, which the loop above has just established.
    if not instead and passages:
        return 0
    index = encounter["metadata"].get("event_index")
    msg = f"{field} of event {index} reads neither {written!r} nor {instead!r}"
    raise ValueError(msg)


def the_duplicate_dropped(encounter: Dict[str, Any], drug: str, dose: float,
                          frequency: str) -> int:
    """Take the one order the visit's prose does not keep out of its list, in place.

    Args:
        encounter: The visit, corrected in place.
        drug: The drug, as the order names it.
        dose: Its dosage.
        frequency: How often it was written for.

    Returns:
        1 if it was dropped, 0 if it was already gone.
    """
    orders = encounter.get("medications") or []
    for position, order in enumerate(orders):
        if (drug in str(order.get("drug_name") or "").lower()
                and order.get("dosage") == dose
                and order.get("frequency") == frequency
                and str(order.get("route") or "").lower() == "oral"):
            orders.pop(position)
            return 1
    return 0


def the_one_name_written(encounter: Dict[str, Any], frequency: Optional[str]) -> int:
    """Bring an order written in the American name onto the one the corpus keeps, in place.

    Args:
        encounter: The visit, corrected in place.
        frequency: How often its own plan says to take it, where the order does not say.

    Returns:
        How many orders were renamed.
    """
    renamed = 0
    for order in encounter.get("medications") or ():
        name = str(order.get("drug_name") or "")
        if THE_AMERICAN_NAME not in name.lower():
            continue
        order["drug_name"] = re.sub(THE_AMERICAN_NAME, THE_NAME_THE_CORPUS_KEEPS, name,
                                    flags=re.I)
        if frequency:
            order["frequency"] = frequency
        renamed += 1
    return renamed


def the_highlight_dropped(patient: Dict[str, Any], at: int, line: str) -> int:
    """Take the highlight quoting the order its visit no longer holds out of the plan, in place.

    Args:
        patient: The profile, corrected in place.
        at: Which planned visit quotes it.
        line: The highlight, as the row expects to find it.

    Returns:
        1 if it was dropped, 0 if it was already gone.
    """
    for planned in patient.get("expected_event_timeline") or ():
        if planned.get("event_index") != at:
            continue
        highlights = (planned.get("key_highlights") or {}).get("medication_highlights") or []
        if line in highlights:
            highlights.remove(line)
            return 1
    return 0


def the_rows_of(rows: Tuple[Tuple[Any, ...], ...], mrn: str,
                encounter: Dict[str, Any]) -> Tuple[Tuple[Any, ...], ...]:
    """Every hand row written for one visit of one record.

    Args:
        rows: The roster.
        mrn: Whose record.
        encounter: The visit.

    Returns:
        Those rows, with the record and the visit index dropped from each.
    """
    index = encounter["metadata"].get("event_index")
    return tuple(row[2:] for row in rows if row[0] == mrn and row[1] == index)


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Leave one analgesic in each of one record's lists that holds the same one twice, in place.

    Args:
        patient: The patient.
        encounters: Their visits, corrected in place.

    Returns:
        How many of each repair was made.
    """
    counted: Dict[str, int] = {}

    def count(name: str, by: int) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    mrn = str(patient.get("mrn_no"))
    for encounter in encounters:
        for row in the_rows_of(AS_A_DUPLICATE_ORDER_IS_DROPPED, mrn, encounter):
            count(AS_A_REWRITE_IS_REPORTED[0], the_duplicate_dropped(encounter, *row))
        for (frequency,) in the_rows_of(AS_THE_ONE_NAME_IS_WRITTEN, mrn, encounter):
            count(AS_A_REWRITE_IS_REPORTED[1], the_one_name_written(encounter, frequency))
        for row in the_rows_of(AS_THE_PROSE_NAMES_ONE_REGIMEN, mrn, encounter):
            count(AS_A_REWRITE_IS_REPORTED[2], the_passage_settled(encounter, *row))
    for record, at, line in AS_THE_HIGHLIGHT_OF_A_DROPPED_ORDER_GOES:
        if record == mrn:
            count(AS_A_REWRITE_IS_REPORTED[3], the_highlight_dropped(patient, at, line))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Leave one analgesic in each of one cohort's doubled lists."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for name, how_many in settled(patient, emr.get(patient["mrn_no"]) or []).items():
            counted[name] = counted.get(name, 0) + how_many
    if dry_run:
        return counted
    if any(counted.get(name) for name in AS_A_REWRITE_IS_REPORTED[:3]):
        write(DATA_DIR / emr_file, emr)
    if counted.get(AS_A_REWRITE_IS_REPORTED[3]):
        write(DATA_DIR / patients_file, patients)
    return counted


def main() -> None:
    """Leave one analgesic in each list that holds the same one twice."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
