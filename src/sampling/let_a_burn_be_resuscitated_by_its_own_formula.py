"""Give a major burn the fluid its own note's formula asks for.

Twenty-three visits code a burn at Severe or Life Threatening with a stated burnt area, and
**every one of them names the Parkland formula in its own note or in the duration field of the
order itself** -- "Parkland formula for 24 hours" on eleven, "per Parkland formula" on eight. The
orders contradict it. Parkland is 4 mL per kilogram per per-cent of body surface over 24 hours,
half in the first eight; PT000205 weighs 96 kg with 30 % burnt, so it asks for 11,520 mL, and the
record orders a litre every eight hours. EV000011 is ordered 500 mL as needed against 5,952.

Twenty-one of the twenty-three fall below **2 mL/kg/%TBSA**, the modified Brooke coefficient that
the American Burn Association treats as the lower of the two acceptable limits, and four fall below
one. Those twenty-one are rewritten to the formula their own record cites. The two already inside
the range are left: PT000585 is at 3.0 and EV000016 at 2.6, and a figure within the accepted band
is a clinical choice rather than an error.

The record settles the target in more than the formula's name. One narrative states the arithmetic
outright -- "Ringer's lactate was commenced at 4 mL kg per %TBSA over 24 h (approximately 9,200
mL)" -- beside an order for three litres, so only the order was ever out of step.

What this leaves. Days two onward of the fluid chart are a taper the formula does not govern, and
the sentences narrating them -- "iv fluids weaned to 1 L/24 h", "fluid balance +820 mL" -- keep
their own figures. Only the first day follows the order, which is the day Parkland is about.

A paediatric burn takes maintenance fluid on top of the formula, which this pass does not compute:
for the two patients under sixteen the Parkland volume is a floor rather than the whole
prescription, and writing it is a strict improvement on what is there.

**Parkland's clock starts at the injury, not at arrival.** Of the twenty-four major burns, five date
the injury and three of those put it outside the twenty-four hours the formula governs, so the
formula has no resuscitation phase to prescribe for and the detector now declines them. Which side
of each is wrong is settled by the arrival physiology, not by the interval:

* **EV000099 e9 and EV000131 e8** date the burn seven days and two days back in one clause each and
  then describe a day-one resuscitation in every other line -- arrival at 94/72 with a pulse of 122
  and at 80/55 with a pulse of 127, "initial hypovolaemia corrected by guided fluid resuscitation",
  "haemodynamically unstable on arrival", a first-day balance of +1,300 mL and +1,700 mL, a burn area
  "re-estimated at 15 % on admission". One clause against a whole stay: the clause moves, and the
  formula keeps the orders it already wrote.
* **EV000071 e21** is the other way round. It never falls hypotensive (104/73, and 100-108/70-74
  through the first twenty-four hours), passes 25 mL in its first hour against a target of 30, takes
  a single 500 mL bolus as needed and turns +600 mL on day one -- a tenth of what Parkland would ask
  of a 57.8 kg body. Its "sustained 2-3 months ago" is corroborated, so the formula's name is what
  is wrong, and it comes out of the order's duration and the two sentences that claim it. The 500 mL
  stays: a modest fluid challenge titrated to urine output is what the chart records.

Usage:
    python src/sampling/let_a_burn_be_resuscitated_by_its_own_formula.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

A_BURN = "burn"
GRAVELY_BURNT = ("Severe", "Life Threatening")
A_CRYSTALLOID = ("ringer", "saline", "hartmann", "plasma-lyte")
# Parkland: 4 mL per kilogram per per-cent of body surface over 24 hours, half in the first eight.
PARKLAND = 4.0
THE_FIRST_EIGHT_HOURS = 0.5
# The modified Brooke coefficient, the lower of the two limits the ABA treats as acceptable. A
# record already at or above it has made a clinical choice, not an error.
A_COEFFICIENT_WORTH_LEAVING = 2.0
# How many doses of each schedule reach the patient in a day, for reading what is ordered now.
A_DAY_HOLDS = {"every 8 hours": 3.0, "every 6 hours": 4.0, "every 4 hours": 6.0,
               "three times daily": 3.0, "four times daily": 4.0, "twice daily": 2.0}
A_SINGLE_RUN = 1.0
A_TBSA_STATED = re.compile(r"(\d{1,2}(?:\.\d)?)\s*%\s*(?:total body surface|TBSA)", re.I)
# Parkland prescribes the first twenty-four hours after the injury, so a record dating the burn
# further back than this has no resuscitation phase for the formula to govern.
THE_FORMULA_GOVERNS_THE_FIRST_HOURS = 24.0
HOURS_PER_UNIT = {"hour": 1.0, "h": 1.0, "hr": 1.0, "day": 24.0, "week": 168.0,
                  "month": 730.5, "year": 8766.0}
A_FIGURE_IN_WORDS = {"one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0, "six": 6.0,
                     "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0}
# How this corpus joins a figure to its unit: with a space, or with one of the narrow and
# non-breaking characters it prefers in prose.
A_GAP = r"[\s\u2011\u2010\u202f\u00a0]*"
A_FIGURE = r"(?:\d+(?:\.\d+)?|" + "|".join(A_FIGURE_IN_WORDS) + r")"
# "two days previously", "~7 days earlier", "2-3 months ago", "06 h post-injury". A range is read
# at its later end, which is the reading that keeps the formula off a burn that may be older.
AN_INTERVAL_SINCE = re.compile("".join((
    r"(?P<nearest>", A_FIGURE, r")",
    r"(?:", A_GAP, r"[\u2011\u2010-]", A_GAP, r"(?P<furthest>", A_FIGURE, r"))?", A_GAP,
    r"(?P<unit>hours|hour|hrs|hr|h|days|day|weeks|week|months|month|years|year)\b", A_GAP,
    r"(?:ago|earlier|previously|prior\b|post\W*injury",
    r"|before\s+(?:arrival|admission|presentation))")), re.I)
# An interval belongs to the burn only where its own clause names the burn. EV000071 dates an
# unrelated dermatitis "14 months ago" in a clause of its own, and that is not this injury.
A_CLAUSE = re.compile(r"[^.;]+")
IT_NAMES_THE_INJURY = re.compile(r"burn|scald|explosion|\bfire\b|\binjur", re.I)
# Parkland governs the first twenty-four hours, so only the chart's first day follows the order.
# Days two onward are a taper the formula says nothing about, and they are left as they are.
THE_FIRST_DAY = 1
# What a fluid balance is: everything in, less everything out. A blank column is nought, which is
# how 1,834 of the corpus's rows compute theirs.
AS_A_BALANCE_IS_MADE = ("oral_intake_ml", "intravenous_intake_ml", "urine_output_ml",
                        "other_losses_ml")
AS_A_VOLUME_IS_WRITTEN = "mL"
THE_FORMULA_NAMED = "Parkland formula"
# What the report calls a rewrite. A cohort is written out when one of these is counted, so a new
# name for a repair has to be added here or the repair is made and thrown away.
AS_A_REWRITE_IS_REPORTED = ("an order written to the formula the record names",
                            "a clause dating the burn against its own arrival",
                            "a passage no longer claiming the formula",
                            "an order no longer claiming the formula")
# Two clauses date a burn days back and are refuted by every other line of their own stay. Keyed by
# the record, then the visit, each row names the field, what it reads and what it should read.
AS_THE_BURN_IS_DATED: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("EV000099", 9, "daily_notes",
     "a scald burn sustained ~7\u202fdays earlier",
     "a scald burn sustained ~6\u202fhours earlier"),
    ("EV000131", 8, "reason",
     "a scald injury sustained two days previously",
     "a scald injury sustained six hours previously"),
)
# EV000071's burn is two to three months old, so the formula its note names never applied to it.
AS_THE_FORMULA_IS_UNCLAIMED: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("EV000071", 21, "daily_notes",
     "Ringer's lactate 500\u202fmL bolus given per Parkland formula",
     "Ringer's lactate 500\u202fmL bolus given, with further fluid titrated to urine output"),
    ("EV000071", 21, "assessment",
     "Fluid resuscitation guided by Parkland formula achieved target urine output",
     "Fluid replacement titrated to urine output achieved target"),
)
AN_ORDER_NO_LONGER_CLAIMING_IT: Tuple[Tuple[str, int, str, str], ...] = (
    ("EV000071", 21, "per Parkland formula", "titrated to urine output"),
)


class APhase(NamedTuple):
    """One half of a Parkland resuscitation: how much fluid, over which window."""

    millilitres: float
    window: str

    @property
    def duration(self) -> str:
        """The window as the order's own duration field states it."""
        return f"{self.window} ({THE_FORMULA_NAMED})"


def the_prose_of(encounter: Dict[str, Any]) -> str:
    """Every written field of a visit's note, as one passage.

    Args:
        encounter: The visit.

    Returns:
        Those fields, joined.
    """
    return " ".join(str(one) for one in
                    ((encounter.get("note") or {}).get("note") or {}).values()
                    if isinstance(one, str))


def the_diagnoses_of(encounter: Dict[str, Any]) -> str:
    """What a visit codes, as one passage.

    Args:
        encounter: The visit.

    Returns:
        The diagnosis names, joined.
    """
    return " | ".join(str(one.get("name")) for one in encounter["metadata"].get("diagnoses") or ())


def the_burnt_area(encounter: Dict[str, Any]) -> Optional[float]:
    """The per-cent of body surface a visit records as burnt.

    Args:
        encounter: The visit, read for its diagnoses and its note.

    Returns:
        That per-cent, or `None` where the visit states none.
    """
    found = A_TBSA_STATED.search(f"{the_diagnoses_of(encounter)} {the_prose_of(encounter)}")
    return float(found.group(1)) if found else None


def as_a_figure(written: str) -> Optional[float]:
    """One interval's figure, whether it is written in digits or in words.

    Args:
        written: The figure as the note writes it.

    Returns:
        It, or `None` where the word is not one this reads.
    """
    return float(written) if written[0].isdigit() else A_FIGURE_IN_WORDS.get(written.lower())


def the_hours_since_the_injury(encounter: Dict[str, Any]) -> Optional[float]:
    """How long before this visit a note dates the burn, at the furthest it allows.

    Args:
        encounter: The visit, read for the clauses of its note that name the injury.

    Returns:
        Those hours, or `None` where no clause naming the injury dates it.
    """
    stated = []
    for clause in A_CLAUSE.finditer(the_prose_of(encounter)):
        if not IT_NAMES_THE_INJURY.search(clause.group(0)):
            continue
        for found in AN_INTERVAL_SINCE.finditer(clause.group(0)):
            figure = as_a_figure(found.group("furthest") or found.group("nearest"))
            an_hour_is = HOURS_PER_UNIT.get(found.group("unit").rstrip("s").lower())
            if figure is not None and an_hour_is is not None:
                stated.append(figure * an_hour_is)
    return max(stated) if stated else None


def the_formula_still_governs(encounter: Dict[str, Any]) -> bool:
    """Whether a visit is a major burn still inside the window the formula prescribes for.

    Args:
        encounter: The visit.

    Returns:
        Whether it is. A burn the record dates further back than the formula's own window has no
        resuscitation phase, so its volume is not the formula's to set.
    """
    if not it_is_a_major_burn(encounter):
        return False
    since = the_hours_since_the_injury(encounter)
    return since is None or since <= THE_FORMULA_GOVERNS_THE_FIRST_HOURS


def it_is_a_major_burn(encounter: Dict[str, Any]) -> bool:
    """Whether a visit is a burn grave enough to need formula-led resuscitation.

    Args:
        encounter: The visit.

    Returns:
        Whether it is.
    """
    return (A_BURN in the_diagnoses_of(encounter).lower()
            and encounter["metadata"].get("severity") in GRAVELY_BURNT)


def the_crystalloid_orders(encounter: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every intravenous crystalloid a visit orders by volume.

    Args:
        encounter: The visit.

    Returns:
        Those orders.
    """
    return [one for one in encounter.get("medications") or ()
            if any(word in str(one.get("drug_name", "")).lower() for word in A_CRYSTALLOID)
            and str(one.get("dosage_unit")) == AS_A_VOLUME_IS_WRITTEN]


def the_volume_ordered(encounter: Dict[str, Any]) -> float:
    """How much crystalloid a visit's orders deliver in a day.

    Args:
        encounter: The visit.

    Returns:
        That volume in millilitres.
    """
    return sum((one.get("dosage") or 0.0)
               * A_DAY_HOLDS.get(str(one.get("frequency")), A_SINGLE_RUN)
               for one in the_crystalloid_orders(encounter))


def the_formula_asks_for(weight_kg: float, burnt: float) -> float:
    """The millilitres Parkland prescribes over the first 24 hours.

    Args:
        weight_kg: The patient's weight.
        burnt: The per-cent of body surface burnt.

    Returns:
        That volume in millilitres.
    """
    return PARKLAND * weight_kg * burnt


def the_phases_of(volume: float) -> Tuple[APhase, APhase]:
    """Parkland's two halves, the first over eight hours and the second over sixteen.

    Args:
        volume: The millilitres the formula prescribes over 24 hours.

    Returns:
        The two phases.
    """
    half = round(volume * THE_FIRST_EIGHT_HOURS)
    return (APhase(half, "over the first 8 hours"),
            APhase(volume - half, "over the next 16 hours"))


def as_an_order_reads(name: str, phase: APhase) -> Dict[str, Any]:
    """One phase written as the corpus writes a medication order.

    Args:
        name: The crystalloid's name, taken from the order being replaced.
        phase: The volume and the window it runs over.

    Returns:
        The order.
    """
    return {"drug_name": name, "dosage": float(round(phase.millilitres)),
            "dosage_unit": AS_A_VOLUME_IS_WRITTEN, "route": "intravenous",
            "frequency": "continuous infusion", "duration": phase.duration,
            "adherence_status_verified": True}


def the_resuscitation_set(encounter: Dict[str, Any], weight_kg: float, burnt: float) -> int:
    """Write the formula's two phases in place of the crystalloid orders, in place.

    Args:
        encounter: The visit, corrected in place.
        weight_kg: The patient's weight.
        burnt: The per-cent of body surface burnt.

    Returns:
        How many orders were written, or nought where the visit is already inside the band.
    """
    standing = the_crystalloid_orders(encounter)
    if not standing:
        return 0
    name = str(standing[0].get("drug_name"))
    wanted = the_formula_asks_for(weight_kg, burnt)
    orders = encounter["medications"]
    for one in standing:
        orders.remove(one)
    written = [as_an_order_reads(name, phase) for phase in the_phases_of(wanted)]
    orders.extend(written)
    return len(written)


def it_is_already_in_the_band(encounter: Dict[str, Any], weight_kg: float, burnt: float) -> bool:
    """Whether what a visit already orders sits inside the accepted coefficient range.

    Args:
        encounter: The visit.
        weight_kg: The patient's weight.
        burnt: The per-cent of body surface burnt.

    Returns:
        Whether it does, in which case the figure is a clinical choice and stays.
    """
    if not weight_kg or not burnt:
        return True
    return the_volume_ordered(encounter) / (weight_kg * burnt) >= A_COEFFICIENT_WORTH_LEAVING


def the_first_days_balance_recomputed(encounter: Dict[str, Any], volume: float) -> int:
    """Give the chart's first day the fluid the order now runs, and recompute its balance, in place.

    The balance is arithmetic on the four columns beside it, so it is recomputed rather than
    adjusted: raising the intravenous column and leaving the losses alone is what the figures say.
    A strongly positive first day is what a major burn's resuscitation looks like, and the corpus's
    own rows say so -- "Resuscitation phase, fluid excess expected."

    Args:
        encounter: The visit, whose chart is corrected in place.
        volume: The millilitres the formula prescribes over the first 24 hours.

    Returns:
        How many rows moved.
    """
    for row in encounter.get("fluid_balance") or ():
        if row.get("day") != THE_FIRST_DAY:
            continue
        if row.get("intravenous_intake_ml") == round(volume):
            return 0
        row["intravenous_intake_ml"] = round(volume)
        held = [row.get(column) or 0 for column in AS_A_BALANCE_IS_MADE]
        row["balance_ml"] = held[0] + held[1] - held[2] - held[3]
        return 1
    return 0


def the_prose_restated(encounter: Dict[str, Any], was: float, phases: Tuple[APhase, APhase]) -> int:
    """Rewrite each sentence quoting the volume that has been replaced, in place.

    Args:
        encounter: The visit, whose note is corrected in place.
        was: The volume the old order carried, as the prose quotes it.
        phases: The two phases now ordered.

    Returns:
        How many passages were rewritten.
    """
    note = (encounter.get("note") or {}).get("note") or {}
    said = re.compile(rf"{was:g}\s*m[Ll]\s*(?:\w+\s+){{0,2}}?"
                      rf"(?:q\s*8\s*h|every\s*8\s*hours)", re.I)
    instead = (f"{phases[0].millilitres:g} mL over the first 8 hours then "
               f"{phases[1].millilitres:g} mL over the next 16 hours")
    moved = 0
    for field, value in tuple(note.items()):
        if not isinstance(value, str):
            continue
        written, took = said.subn(instead, value)
        if took:
            note[field] = written
            moved += took
    return moved


def the_window_of(order: Dict[str, Any]) -> str:
    """The window an order runs over, without the formula's name after it.

    Args:
        order: The medication order.

    Returns:
        That window, or the empty string where the duration names none.
    """
    said = str(order.get("duration") or "")
    return said.split(f" ({THE_FORMULA_NAMED})")[0] if THE_FORMULA_NAMED in said else ""


def the_highlights_rebuilt(patient: Dict[str, Any], encounter: Dict[str, Any]) -> bool:
    """Read a visit's crystalloid orders back into its timeline highlights, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounter: The visit, read but not changed.

    Returns:
        Whether the highlights moved.
    """
    index = encounter["metadata"].get("event_index")
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") != index:
            continue
        said = entry.setdefault("key_highlights", {}).setdefault("medication_highlights", [])
        kept = [one for one in said
                if not any(word in one.lower() for word in A_CRYSTALLOID)]
        # The two phases carry the same volume, so the window is what tells them apart. A highlight
        # elaborating its order denies nothing, which is what lets the window sit after the
        # schedule the order runs on.
        wanted = kept + [f"{one['drug_name']} {int(one['dosage'])} {one['dosage_unit']}"
                         f" {one['frequency']} {the_window_of(one)}".rstrip()
                         for one in the_crystalloid_orders(encounter)]
        if said == wanted:
            return False
        entry["key_highlights"]["medication_highlights"] = wanted
        return True
    return False


def the_passage_settled(encounter: Dict[str, Any], field: str, written: str, instead: str) -> int:
    """Put one clause of a visit's note the way the rest of its own record reads, in place.

    Args:
        encounter: The visit, corrected in place.
        field: The note field the clause sits in.
        written: The clause as it reads now.
        instead: What it should read.

    Returns:
        1 where the clause moved, 0 where it already reads the new way.

    Raises:
        ValueError: If the field holds neither reading, so the row has gone stale.
    """
    note = (encounter.get("note") or {}).get("note") or {}
    said = str(note.get(field) or "")
    if written in said:
        note[field] = said.replace(written, instead)
        return 1
    if instead in said:
        return 0
    msg = f"{field} of event {encounter['metadata'].get('event_index')} reads neither {written!r}"
    raise ValueError(msg)


def the_duration_settled(encounter: Dict[str, Any], written: str, instead: str) -> int:
    """Put the window one of a visit's orders runs over the way the record reads, in place.

    Args:
        encounter: The visit, whose orders are corrected in place.
        written: The duration as it reads now.
        instead: What it should read.

    Returns:
        How many orders moved.
    """
    moved = 0
    for order in encounter.get("medications") or ():
        if str(order.get("duration")) == written:
            order["duration"] = instead
            moved += 1
    return moved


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


def the_hand_rows_applied(mrn: str, encounter: Dict[str, Any]) -> Dict[str, int]:
    """Apply every hand row this pass holds for one visit, in place.

    Args:
        mrn: Whose record.
        encounter: The visit, corrected in place.

    Returns:
        How many of each repair was made.
    """
    dated = sum(the_passage_settled(encounter, *row)
                for row in the_rows_of(AS_THE_BURN_IS_DATED, mrn, encounter))
    unclaimed = sum(the_passage_settled(encounter, *row)
                    for row in the_rows_of(AS_THE_FORMULA_IS_UNCLAIMED, mrn, encounter))
    orders = sum(the_duration_settled(encounter, *row)
                 for row in the_rows_of(AN_ORDER_NO_LONGER_CLAIMING_IT, mrn, encounter))
    return {AS_A_REWRITE_IS_REPORTED[1]: dated, AS_A_REWRITE_IS_REPORTED[2]: unclaimed,
            AS_A_REWRITE_IS_REPORTED[3]: orders}


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Resuscitate one patient's major burns by the formula their record names, in place.

    Args:
        patient: The patient, whose timeline follows the orders.
        encounters: Their visits, corrected in place.

    Returns:
        How many of each repair was made, the hand rows among them.
    """
    counted: Dict[str, int] = {}

    def count(name: str, by: int) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    for encounter in encounters:
        for name, how_many in the_hand_rows_applied(str(patient.get("mrn_no")),
                                                    encounter).items():
            count(name, how_many)
        if not the_formula_still_governs(encounter):
            continue
        burnt = the_burnt_area(encounter)
        weight = (encounter.get("vitals") or {}).get("weight_kg")
        if not burnt or not weight:
            count("a major burn stating no area or weight, left alone", 1)
            continue
        if it_is_already_in_the_band(encounter, weight, burnt):
            count("a burn already inside the accepted band, left alone", 1)
            continue
        standing = the_crystalloid_orders(encounter)
        was = (standing[0].get("dosage") or 0.0) if standing else 0.0
        phases = the_phases_of(the_formula_asks_for(weight, burnt))
        count(AS_A_REWRITE_IS_REPORTED[0], the_resuscitation_set(encounter, weight, burnt))
        count("a passage restating the volume", the_prose_restated(encounter, was, phases))
        count("a first day of the chart following the order",
              the_first_days_balance_recomputed(encounter, the_formula_asks_for(weight, burnt)))
        count("a timeline highlight reading the orders back",
              int(the_highlights_rebuilt(patient, encounter)))
    return counted


# A counter named this way reports a record the pass deliberately left alone, which is a census and
# not a repair. The two are split in the printed report so that "nothing to repair" reads as an
# empty dict rather than as a tally nobody can tell from unfinished work.
IT_WAS_LEFT_ALONE = ", left alone"


def as_the_report_reads(counted: Dict[str, int]) -> Dict[str, Dict[str, int]]:
    """One cohort's tally split into what was repaired and what was left alone.

    Args:
        counted: Every counter the cohort raised, keyed by name.

    Returns:
        The repairs under `repaired` and the census under `left alone`, each name with the
        marker stripped.
    """
    return {"repaired": {name: how_many for name, how_many in counted.items()
                         if not name.endswith(IT_WAS_LEFT_ALONE)},
            "left alone": {name[:-len(IT_WAS_LEFT_ALONE)]: how_many
                           for name, how_many in counted.items()
                           if name.endswith(IT_WAS_LEFT_ALONE)}}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Resuscitate one cohort's major burns."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for name, how_many in settled(patient, emr.get(patient["mrn_no"]) or []).items():
            counted[name] = counted.get(name, 0) + how_many
    if any(counted.get(name) for name in AS_A_REWRITE_IS_REPORTED) and not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return as_the_report_reads(counted)


def main() -> None:
    """Give every major burn the fluid its own formula asks for."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
