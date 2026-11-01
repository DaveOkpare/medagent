"""Let an order be one the visit that writes it can send home.

Nineteen intravenous orders at nine visits across seven records are written to repeat -- every six
hours, every eight hours, for forty-eight hours -- at a visit whose own setting is an outpatient
clinic and whose own plan sends the patient away at the end of it. Nobody is there to give the
second dose. The records say so themselves: PT000396's visit 11 orders morphine intravenously every
six hours for forty-eight hours and then asks for "review in 3 days as an outpatient"; PT000355's
visit 1 orders intravenous morphine every six hours as needed and closes by having "provided written
prescriptions for the above medications", which is not a thing a clinic can do with an ampoule;
PT000242's visit 9 lists "discharge criteria" for a stay that never happens, its next visit being an
outpatient review for chickenpox a month later. Not one of the nine is followed by an admission
anywhere in its record.

So the route is the field that moves, each drug to the form that goes home with the patient:

* Eight opioid courses become oral morphine solution at the same dose and interval. That is how the
  analgesic ladder dispenses a take-home strong opioid, and five of the eight already sit beside
  oral paracetamol or ibuprofen in the same plan.
* Five litres of Ringer's lactate stop repeating. Each becomes the single litre the clinic actually
  runs, with oral rehydration after it -- which is what three of the five plans already describe
  further down, in the early oral re-feeding they ask for.
* Five intravenous antiemetics become oral ondansetron at the same four milligrams.
* One rescue dose of diazepam becomes rectal. An epilepsy clinic sending a seizure-cluster patient
  home with something to use for a fit lasting over five minutes sends a rectal tube, not a vial.

Six inpatient instructions go with them, because a plan cannot both discharge a patient and monitor
their vitals every four hours: the four-hourly and daily observations become what the patient and
the clinic can do between visits, one "nil by mouth for 12 hours" becomes clear fluids, one
"discharge criteria" list becomes the threshold for admitting, and the single plan that says "admit"
with no admission in its record says instead that the visit managed it and names what would change
that.

What this pass leaves alone. Seventeen once-daily ceftriaxone courses and one cefazolin run ten to
fourteen days at an outpatient clinic, and a weekly iron sucrose runs indefinitely: a daily or
weekly injection given at a clinic the patient attends for it is ordinary outpatient parenteral
therapy, not an order nobody can give. Sixty morphine orders sit below a filtration rate of thirty
and none of them is a dose fault either -- 2.5 mg intravenously and 5 mg orally are already the
reduced doses renal impairment calls for, and in these settings morphine is the strong opioid there
is.

The same visit of PT000209 carries two further claims from the acute presentation it was templated
from, and they are settled here because this pass is already in its plan: a thigh with "moderate
swelling" ten months after the fracture, nailing deferred "once swelling subsides" when the barrier
its own note gives is renal function and cost, and a weight that never moves. The note turns on
"about 4 kg" of loss while visits 20, 21 and 22 all read 68.0 kg, so the reading at the visit that
claims the loss is the one that was never taken down.

Usage:
    python src/sampling/let_an_order_be_one_the_visit_can_send_home.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_epilepsy_record_be_epilepsy_throughout import the_one_span

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

A_DRIP = "intravenous"
BY_MOUTH = "oral"
PER_RECTUM = "rectal"
ONCE_ONLY = "once only"
A_SINGLE_LITRE_IN_CLINIC = "single dose in clinic"

ORDERS_NOBODY_IS_THERE_TO_GIVE = 19
VISITS_THEY_SIT_IN = 9
RECORDS_THOSE_VISITS_SIT_IN = 7


class AVisitTheyGoHomeFrom(NamedTuple):
    """One visit whose own plan sends the patient away before the next dose is due."""

    cohort: str
    mrn: str
    at: int


THE_VISITS_THEY_GO_HOME_FROM: Tuple[AVisitTheyGoHomeFrom, ...] = (
    AVisitTheyGoHomeFrom("main", "PT000209", 21),
    AVisitTheyGoHomeFrom("main", "PT000242", 9),
    AVisitTheyGoHomeFrom("main", "PT000242", 12),
    AVisitTheyGoHomeFrom("main", "PT000242", 15),
    AVisitTheyGoHomeFrom("main", "PT000355", 1),
    AVisitTheyGoHomeFrom("main", "PT000396", 11),
    AVisitTheyGoHomeFrom("main", "PT000421", 8),
    AVisitTheyGoHomeFrom("eval", "EV000046", 5),
    AVisitTheyGoHomeFrom("eval", "EV000172", 1),
)


class AsTheOrderIsGiven(NamedTuple):
    """The form of a drug that goes home with the patient."""

    route: str
    frequency: Optional[str]
    duration: Optional[str]


# Keyed by the drug's own name, lowercased. A fluid stops repeating; everything else changes route
# and keeps the dose and the interval it was written at.
AS_AN_ORDER_IS_SENT_HOME: Dict[str, AsTheOrderIsGiven] = {
    "morphine": AsTheOrderIsGiven(BY_MOUTH, None, None),
    "morphine sulfate": AsTheOrderIsGiven(BY_MOUTH, None, None),
    "ondansetron": AsTheOrderIsGiven(BY_MOUTH, None, None),
    "ringer's lactate": AsTheOrderIsGiven(A_DRIP, ONCE_ONLY, A_SINGLE_LITRE_IN_CLINIC),
    "diazepam": AsTheOrderIsGiven(PER_RECTUM, None, None),
}


class AsThePassageReads(NamedTuple):
    """One clause reciting a route, an observation round or a disposition the visit cannot keep."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads(
        "main", "PT000209", 21, "plan",
        "Continue analgesia as prescribed: morphine 2.5 mg IV every 8 hours for "
        "48 hours;",
        "Continue analgesia as prescribed: morphine oral solution 2.5 mg every 8 hours "
        "for 48 hours;"),
    AsThePassageReads(
        "main", "PT000209", 21, "plan",
        "Monitor vitals and limb neurovascular status daily; watch for signs of compartment "
        "syndrome or infection.",
        "Review the limb at each clinic attendance for colour, warmth and sensation, and for any "
        "sign of infection."),
    AsThePassageReads(
        "main", "PT000209", 21, "plan",
        "arrange review for possible intramedullary nailing once swelling subsides and renal "
        "function permits surgery.",
        "arrange review for possible intramedullary nailing once renal function and the cost of "
        "surgery allow."),
    AsThePassageReads(
        "main", "PT000209", 21, "objective",
        "Thomas splint on the left thigh with moderate swelling;",
        "Thomas splint on the left thigh with wasting of the quadriceps and no swelling;"),
    AsThePassageReads(
        "main", "PT000209", 21, "objective",
        "weight 68.0 kg,", "weight 64.0 kg,"),

    AsThePassageReads(
        "main", "PT000242", 9, "plan",
        "1. Continue intravenous fluid resuscitation with Ringer's lactate 1,000 mL IV every 8 "
        "hours until clinical signs of re‑hydration",
        "1. Give one litre of Ringer's lactate intravenously in the clinic, then oral rehydration "
        "at home, aiming for the clinical signs of re‑hydration"),
    AsThePassageReads(
        "main", "PT000242", 9, "plan",
        "morphine 5 mg IV every 6 hours for the next 48 hours",
        "morphine oral solution 5 mg every 6 hours for the next 48 hours"),
    AsThePassageReads(
        "main", "PT000242", 9, "plan",
        "ondansetron 4 mg IV every 8 hours PRN for nausea/vomiting.",
        "ondansetron 4 mg orally every 8 hours PRN for nausea/vomiting."),
    AsThePassageReads(
        "main", "PT000242", 9, "plan",
        "4. Monitor vitals, urine output, and repeat serum electrolytes, renal function, and "
        "lipase after 24 hours to ensure trend towards normalisation.",
        "4. Review in clinic after 24 hours with repeat serum electrolytes, renal function and "
        "lipase to confirm the trend towards normalisation."),
    AsThePassageReads(
        "main", "PT000242", 9, "plan",
        "7. Discharge criteria: adequate pain control on oral analgesia, tolerating oral intake, "
        "stable vitals, and no worsening of labs.",
        "7. Admit if pain is not controlled on oral analgesia, oral intake is not tolerated, the "
        "vitals destabilise, or the labs worsen."),

    AsThePassageReads(
        "main", "PT000242", 12, "plan",
        "1. Ringer's lactate 1000 mL IV every 8 hours until adequate rehydration is "
        "achieved.",
        "1. Ringer's lactate 1000 mL intravenously as a single litre in the clinic, then oral "
        "rehydration at home until adequate rehydration is achieved."),
    AsThePassageReads(
        "main", "PT000242", 12, "plan",
        "2. Morphine 5 mg IV every 6 hours for 48 hours for analgesia.",
        "2. Morphine oral solution 5 mg every 6 hours for 48 hours for analgesia."),
    AsThePassageReads(
        "main", "PT000242", 12, "plan",
        "3. Ondansetron 4 mg IV every 8 hours PRN for nausea.",
        "3. Ondansetron 4 mg orally every 8 hours PRN for nausea."),
    AsThePassageReads(
        "main", "PT000242", 12, "plan",
        "4. Nil by mouth for 12 hours, then gradual oral re‑feeding as tolerated.",
        "4. Clear fluids only for the rest of the day, then gradual oral re‑feeding as "
        "tolerated."),
    AsThePassageReads(
        "main", "PT000242", 12, "plan",
        "7. Monitor vitals q4 hours, urine output, and pain score; escalate care if fever or "
        "organ dysfunction develops.",
        "7. Keep a record of fluid intake, urine output and pain score at home; attend the "
        "emergency department if fever or any sign of organ dysfunction develops."),

    AsThePassageReads(
        "main", "PT000242", 15, "plan",
        "1. Ringer's lactate 1000 mL intravenous every 8 hours, until rehydrated.",
        "1. Ringer's lactate 1000 mL intravenous as a single litre in the clinic, then oral "
        "rehydration at home until rehydrated."),
    AsThePassageReads(
        "main", "PT000242", 15, "plan",
        "2. Morphine 5 mg intravenous every 6 hours for 48 hours.",
        "2. Morphine oral solution 5 mg every 6 hours for 48 hours."),
    AsThePassageReads(
        "main", "PT000242", 15, "plan",
        "3. Ondansetron 4 mg intravenous every 8 hours, as required.",
        "3. Ondansetron 4 mg orally every 8 hours, as required."),

    AsThePassageReads(
        "main", "PT000355", 1, "plan",
        "IV morphine sulphate 2 mg q6h PRN for breakthrough pain",
        "oral morphine sulphate solution 2 mg q6h PRN for breakthrough pain"),

    AsThePassageReads(
        "main", "PT000396", 11, "plan",
        "2. Intravenous fluid therapy: Ringer's lactate 1,000 mL IV every 8 hours until adequate "
        "hydration is achieved,",
        "2. Fluid therapy: Ringer's lactate 1,000 mL intravenously as a single litre in the "
        "clinic, then oral rehydration at home until adequate hydration is achieved,"),
    AsThePassageReads(
        "main", "PT000396", 11, "plan",
        "3. Analgesia: Morphine 5 mg IV every 6 hours for the next 48 hours, titrated to pain "
        "control.",
        "3. Analgesia: Morphine oral solution 5 mg every 6 hours for the next 48 hours, titrated "
        "to pain control."),
    AsThePassageReads(
        "main", "PT000396", 11, "plan",
        "4. Antiemetic: Ondansetron 4 mg IV every 8 hours as required for nausea/vomiting.",
        "4. Antiemetic: Ondansetron 4 mg orally every 8 hours as required for nausea/vomiting."),

    AsThePassageReads(
        "main", "PT000421", 8, "plan",
        "2. Keep diazepam 10 mg intravenous as needed for seizures lasting >5 minutes, "
        "repeat once.",
        "2. Keep rectal diazepam 10 mg at home for seizures lasting >5 minutes, repeat "
        "once."),

    AsThePassageReads(
        "eval", "EV000046", 5, "plan",
        "a. Morphine 5 mg IV every 6 h for 48 h, titrate to pain control.",
        "a. Morphine oral solution 5 mg every 6 h for 48 h, titrate to pain "
        "control."),

    AsThePassageReads(
        "eval", "EV000172", 1, "plan",
        "Fluid management: Ringer's lactate 1,000 mL IV every 8 h, continued until "
        "clinical signs of rehydration",
        "Fluid management: Ringer's lactate 1,000 mL intravenously as a single litre in the "
        "clinic, then oral rehydration at home, continued until the clinical signs of rehydration"),
    AsThePassageReads(
        "eval", "EV000172", 1, "plan",
        "Analgesia: Morphine 5 mg IV every 6 h for 48 h, titrated to pain score <3.",
        "Analgesia: Morphine oral solution 5 mg every 6 h for 48 h, titrated to "
        "pain score <3."),
    AsThePassageReads(
        "eval", "EV000172", 1, "plan",
        "Antiemetic: Ondansetron 4 mg IV every 8 h PRN for nausea/vomiting.",
        "Antiemetic: Ondansetron 4 mg orally every 8 h PRN for nausea/vomiting."),
    AsThePassageReads(
        "eval", "EV000172", 1, "plan",
        "Disposition: Admit for IV fluid therapy, analgesia, monitoring of vitals, urine output "
        "and repeat labs at 24 h.",
        "Disposition: Managed in clinic and reviewed at 24 h; admit if pain is uncontrolled, "
        "vomiting persists, or urine output falls."),
)


class AsTheWeightReads(NamedTuple):
    """A reading the note's own claim says was never taken down."""

    cohort: str
    mrn: str
    at: int
    was: float
    instead: float


AS_THE_WEIGHT_READS: Tuple[AsTheWeightReads, ...] = (
    AsTheWeightReads("main", "PT000209", 21, 68.0, 64.0),
)


def the_orders_settled(encounter: Dict[str, Any]) -> int:
    """Put each drip on the route the patient can leave with.

    Args:
        encounter: One visit, edited in place.

    Returns:
        How many orders moved.
    """
    settled = 0
    for order in encounter.get("medications") or ():
        if str(order.get("route") or "") != A_DRIP:
            continue
        given = AS_AN_ORDER_IS_SENT_HOME.get(str(order.get("drug_name") or "").lower())
        if given is None:
            continue
        before = (order.get("route"), order.get("frequency"), order.get("duration"))
        order["route"] = given.route
        if given.frequency is not None:
            order["frequency"] = given.frequency
        if given.duration is not None:
            order["duration"] = given.duration
        settled += (order.get("route"), order.get("frequency"), order.get("duration")) != before
    return settled


def the_passage_settled(encounters: Sequence[Dict[str, Any]], row: AsThePassageReads) -> int:
    """Rewrite one clause of a plan or an examination.

    Args:
        encounters: The record's whole chart.
        row: The clause as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    body = _the_note_body(encounters, row.at)
    written = body.get(row.field) if body else None
    if not isinstance(written, str) or row.instead in written:
        return 0
    start, end = the_one_span(written, row.was, f"{row.mrn} visit {row.at}")
    body[row.field] = written[:start] + row.instead + written[end:]
    return 1


def the_reading_settled(encounters: Sequence[Dict[str, Any]], row: AsTheWeightReads) -> int:
    """Move the weight the note says fell.

    Args:
        encounters: The record's whole chart.
        row: The reading as it stands and as the note's own claim puts it.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    encounter = _the_visit(encounters, row.at)
    vitals = (encounter or {}).get("vitals") or {}
    if vitals.get("weight_kg") != row.was:
        return 0
    vitals["weight_kg"] = row.instead
    return 1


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


def _the_note_body(encounters: Sequence[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """The written body of the note at one event index.

    Args:
        encounters: The record's whole chart.
        at: The event index.

    Returns:
        The note's fields, or `None` when the visit or its note is absent.
    """
    encounter = _the_visit(encounters, at)
    if not encounter:
        return None
    return (encounter.get("note") or {}).get("note") or {}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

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

    for visit in THE_VISITS_THEY_GO_HOME_FROM:
        if visit.cohort != cohort or visit.mrn not in emr:
            continue
        encounter = _the_visit(emr[visit.mrn], visit.at)
        if encounter:
            tally("an order nobody is there to give", the_orders_settled(encounter))
    for row in AS_THE_PASSAGE_READS:
        if row.cohort != cohort or row.mrn not in emr:
            continue
        tally("a clause reciting what the visit cannot keep",
              the_passage_settled(emr[row.mrn], row))
    for row in AS_THE_WEIGHT_READS:
        if row.cohort != cohort or row.mrn not in emr:
            continue
        tally("a reading the note says fell", the_reading_settled(emr[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let an order be one the visit that writes it can send home."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
