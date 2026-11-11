"""Give oxytocin a route it can run by, and give it after the baby rather than before.

Eight visits order `oxytocin 10 units/hour, intramuscular, continuous infusion`. Nothing about
that row is possible: a drug pushed into a muscle arrives as a bolus and cannot be titrated by
the hour, and `units/hour` is a rate, not the ten international units the duration goes on to
describe. The duration says what was meant -- "single dose then 40 IU in 1 L infusion over 4
hours" -- which is the standard two-part uterotonic: ten units into the thigh at once, then forty
units in a litre run into a vein over four hours. These eight are the corpus's **only**
intramuscular continuous infusions: of the other 465, every one of the 447 drugs is intravenous
and the remaining 26 are oxygen, which is a gas charted at a flow rate. The corpus also already
writes the bolus correctly as `oxytocin 10.0 IU, intramuscular, once only` in nine other visits,
so the repair is to split the one impossible row into the two orders the duration already names.

Three of the eight are worse than a route. PT000805, PT000811 and PT001255 are **obstructed
labour**, and each day-one note gives the oxytocin *before* the caesarean:

    "...cefazolin 2 g IV single dose and oxytocin 10 units/hour IM bolus followed by 40 IU in 1 L
     infusion. After failed progress and fetal tachycardia (168 bpm) an emergency lower-segment
     caesarean section was performed..."

A cervix that is not progressing at seven centimetres with an oedematous lip and a moulded head
is an obstruction, and a uterotonic driven against it is how a uterus ruptures. The drug itself
is right -- it is the standard third-stage uterotonic -- so the sentence moves to after the
delivery rather than the drug being taken out, and the note says plainly that it was withheld
until then, which is how the corpus writes a deliberate omission elsewhere.

The other five are correct in their timing and only wrongly written. PT000216's note never
mentions oxytocin at all, so only its order and its highlight carry the fault; PT000623,
PT000850, PT001335 and EV000005 are postpartum haemorrhages from uterine atony, where a
uterotonic is the first thing given and the notes already place it after delivery.

What is left alone. The nine `10.0 IU, intramuscular, once only` orders are the house row this
pass writes, and the thirteen class highlights beside them -- "Oxytocin with the anterior
shoulder", "Oxytocin at delivery of the baby" -- claim no dose and stay as they are. PT000850's
note already reads "10 IU oxytocin IM bolus followed by continuous infusion", which states no
rate and needs nothing.

Usage:
    python src/sampling/let_a_uterotonic_be_given_by_a_route_it_can_take.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# The row that cannot be given: a rate by a route that has none.
A_RATE_BY_A_ROUTE_WITH_NONE = {"dosage_unit": "units/hour", "route": "intramuscular",
                               "frequency": "continuous infusion"}
# The two orders its own duration describes, in the shapes the corpus already writes. The bolus is
# the house row from nine other visits; the infusion follows the house convention that every
# `continuous infusion` is intravenous.
AS_THE_BOLUS_READS = {"drug_name": "oxytocin", "dosage": 10.0, "dosage_unit": "IU",
                      "route": "intramuscular", "frequency": "once only",
                      "duration": "single dose", "adherence_status_verified": True}
# Forty units in a litre over four hours is ten units an hour, which is the rate the impossible
# row already carried: the figure was the infusion's all along and only its route was the bolus's.
# A continuous infusion is charted at a rate here, which `let_the_infusion_be_charted_at_its_rate`
# holds the whole corpus to, so the unit has to answer "over what period?".
AS_THE_INFUSION_READS = {"drug_name": "oxytocin", "dosage": 10.0, "dosage_unit": "units/hour",
                         "route": "intravenous", "frequency": "continuous infusion",
                         "duration": "40 IU in 1 litre over 4 hours",
                         "adherence_status_verified": True}
# The highlight the split leaves behind, and the bolus it should quote.
A_HIGHLIGHT_OF_THE_IMPOSSIBLE_ROW = "oxytocin 10 units/hour continuous infusion"
AS_THE_HIGHLIGHT_READS = "oxytocin 10 IU once only"

# Every name this pass reports a rewrite under. A cohort is written out only when one of these
# counted, so a repair added outside this tuple would be made and then thrown away.
THE_UTEROTONIC = "oxytocin"
AS_A_REWRITE_IS_REPORTED = ("an impossible order split into the two it meant",
                            "a passage reading the bolus as a rate",
                            "a uterotonic moved to after the delivery",
                            "a highlight quoting a rate no order runs at")

# The visits holding the impossible order: record and visit index.
AS_THE_ORDER_IS_SPLIT: Tuple[Tuple[str, int], ...] = (
    ("PT000216", 10),
    ("PT000623", 1),
    ("PT000805", 1),
    ("PT000811", 1),
    ("PT000850", 1),
    ("PT001255", 1),
    ("PT001335", 1),
    ("EV000005", 7),
)

# The passage that reads the ten units as an hourly rate: record, visit, field, and the clause as
# it stands beside the clause it should read.
AS_THE_BOLUS_IS_READ: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("EV000005", 7, "daily_notes",
     "Oxytocin 10 units/hour IM given, followed by infusion",
     "Oxytocin 10 IU IM given, followed by infusion"),
)

# The obstructed labours whose uterotonic is given before the delivery it should follow: record,
# visit, field, the day-one passage as it stands, and the order it should run in.
AS_THE_UTEROTONIC_FOLLOWS_THE_DELIVERY: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("PT000805", 1, "reason",
     "prophylactic cefazolin, oxytocin infusion, and cross‑matched blood ready",
     "prophylactic cefazolin, a uterotonic after delivery, and cross‑matched blood ready"),
    ("PT000805", 1, "daily_notes",
     "Commenced Ringer's lactate 1000 mL IV q8h, cefazolin 2 g IV once, and oxytocin "
     "10 units/hour IM loading then 40 IU in 1 L infusion. Emergency lower‑segment "
     "caesarean performed under spinal anaesthesia; live infant delivered, Apgar 5/8.",
     "Commenced Ringer's lactate 1000 mL IV q8h and cefazolin 2 g IV once; oxytocin was "
     "withheld while the labour was obstructed. Emergency lower‑segment caesarean performed "
     "under spinal anaesthesia; live infant delivered, Apgar 5/8, and oxytocin 10 IU IM "
     "given with delivery followed by 40 IU in 1 L infusion."),
    ("PT000811", 1, "daily_notes",
     "Started Ringer's lactate 1000 mL IV q8h, cefazolin 2 g IV single dose and oxytocin "
     "10 units/hour IM bolus followed by 40 IU in 1 L infusion. After failed progress and "
     "fetal tachycardia (168 bpm) an emergency lower‑segment caesarean section was "
     "performed under spinal anaesthesia.",
     "Started Ringer's lactate 1000 mL IV q8h and cefazolin 2 g IV single dose; oxytocin "
     "was withheld while the labour was obstructed. After failed progress and fetal tachycardia "
     "(168 bpm) an emergency lower‑segment caesarean section was performed under spinal "
     "anaesthesia, and oxytocin 10 IU IM was given with delivery followed by 40 IU in "
     "1 L infusion."),
    ("PT001255", 1, "daily_notes",
     "Ringer's lactate 1 L IV was started (q8h), cefazolin 2 g IV given as a single "
     "prophylactic dose and oxytocin 10 units/hour IM bolus followed by 40 IU in 1 L "
     "saline infusion over 4 h. Emergency caesarean section performed under spinal "
     "anaesthesia.",
     "Ringer's lactate 1 L IV was started (q8h) and cefazolin 2 g IV given as a single "
     "prophylactic dose; oxytocin was withheld while the labour was obstructed. Emergency "
     "caesarean section performed under spinal anaesthesia, with oxytocin 10 IU IM at "
     "delivery followed by 40 IU in 1 L saline infusion over 4 h."),
)


def the_impossible_order_in(encounter: Dict[str, Any]) -> Optional[int]:
    """Where in a visit's list the rate-by-an-intramuscular-route order stands.

    Args:
        encounter: The visit.

    Returns:
        Its position, or `None` if the visit no longer holds one.
    """
    for position, order in enumerate(encounter.get("medications") or ()):
        if all(order.get(key) == value for key, value in A_RATE_BY_A_ROUTE_WITH_NONE.items()):
            return position
    return None


def the_order_split(encounter: Dict[str, Any]) -> int:
    """Replace the impossible order with the bolus and the infusion it meant, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        1 if it was split, 0 if it already reads as two orders.
    """
    position = the_impossible_order_in(encounter)
    if position is None:
        return 0
    orders = encounter["medications"]
    orders[position:position + 1] = [dict(AS_THE_BOLUS_READS), dict(AS_THE_INFUSION_READS)]
    return 1


def the_infusion_charted_at_its_rate(encounter: Dict[str, Any]) -> int:
    """Put a split visit's infusion onto the rate a continuous infusion is charted at, in place.

    The split wrote the forty units as a plain amount at first, which
    `let_the_infusion_be_charted_at_its_rate` forbids: a continuous infusion answers "over what
    period?" in its unit. This brings such a row onto the rate without splitting again.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        1 if the infusion was rewritten, 0 if it already reads as a rate.
    """
    for order in encounter.get("medications") or ():
        if (THE_UTEROTONIC not in str(order.get("drug_name") or "").lower()
                or order.get("frequency") != AS_THE_INFUSION_READS["frequency"]
                or "/" in str(order.get("dosage_unit") or "")):
            continue
        order.update(AS_THE_INFUSION_READS)
        return 1
    return 0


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
    """Put one passage onto the regimen its own visit runs, in place.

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
    for container, key in every_passage_of(encounter, field):
        if written in container[key]:
            container[key] = container[key].replace(written, instead)
            return 1
        if instead in container[key]:
            return 0
    index = encounter["metadata"].get("event_index")
    msg = f"{field} of event {index} reads neither {written!r} nor {instead!r}"
    raise ValueError(msg)


def the_highlight_repointed(patient: Dict[str, Any], at: int) -> int:
    """Point a planned visit's highlight at the bolus the split leaves standing, in place.

    Args:
        patient: The profile, corrected in place.
        at: Which planned visit quotes it.

    Returns:
        1 if it was repointed, 0 if it already quotes the bolus or was never there.
    """
    for planned in patient.get("expected_event_timeline") or ():
        if planned.get("event_index") != at:
            continue
        highlights = (planned.get("key_highlights") or {}).get("medication_highlights") or []
        for position, line in enumerate(highlights):
            if line == A_HIGHLIGHT_OF_THE_IMPOSSIBLE_ROW:
                highlights[position] = AS_THE_HIGHLIGHT_READS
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
    """Give one record's uterotonic a route it can run by and a place after the birth, in place.

    Args:
        patient: The patient, corrected in place.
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
        index = encounter["metadata"].get("event_index")
        if (mrn, index) in AS_THE_ORDER_IS_SPLIT:
            count(AS_A_REWRITE_IS_REPORTED[0],
                  the_order_split(encounter) or the_infusion_charted_at_its_rate(encounter))
            count(AS_A_REWRITE_IS_REPORTED[3], the_highlight_repointed(patient, index))
        for row in the_rows_of(AS_THE_BOLUS_IS_READ, mrn, encounter):
            count(AS_A_REWRITE_IS_REPORTED[1], the_passage_settled(encounter, *row))
        for row in the_rows_of(AS_THE_UTEROTONIC_FOLLOWS_THE_DELIVERY, mrn, encounter):
            count(AS_A_REWRITE_IS_REPORTED[2], the_passage_settled(encounter, *row))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give one cohort's uterotonics a route they can run by."""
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
    """Give oxytocin a route it can run by, and give it after the baby rather than before."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
