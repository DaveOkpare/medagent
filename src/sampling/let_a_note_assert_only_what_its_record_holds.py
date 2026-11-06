"""
Settles the eight records whose notes assert what the rest of the record does not hold.

Round 28's review flagged eight fresh majors and asked for three of them to be deleted outright.
None needs deleting. Each is one sentence, one order or one field, and in every case the record
around it says what the sentence should have said:

* **EV000488** is a 31-year-old bank teller seen once for meningococcal meningitis, and the review
  read the record as an infant's. Its orders are an adult's -- ceftriaxone 2 g twelve-hourly,
  dexamethasone 10 mg, paracetamol 1 g, and a 20 mL/kg bolus that comes to 1290 mL at his 64.3 kg --
  and `let_an_adults_order_be_written_at_an_adults_dose` already settled them. What is a child's is
  the voice: "Parent reports", "crying continuously, refusing to feed", "The mother mentions", and
  an "irritable" adult. His own persona settles it, because `consultation_type` reads "Patient
  querying for self" and he carries no proxy details, so the note speaks in his voice.

* **PT000203** attends for a prosthetic review 181 days ago and the note says it is "two years
  after his below-knee amputation". The collision that took the leg is 301 days ago, so the
  amputation is four months before the review, not two years. The review proposed dropping the
  amputation and its two rehabilitation visits; the chronic list, the collision and both visits are
  consistent, and only the interval is not.

* **PT000223** attends an interval review dated 21 months ago whose note reads "21 months after his
  emergency department admission" -- the visit's own offset written in as the interval. The
  admission it reviews is the emergency attendance a month before it.

* **PT000053** is Banyarwanda and his note offers him explanations "in Oromo", which is Ethiopian,
  twice. And his cirrhosis, recorded decompensated with a variceal haemorrhage seventeen months
  ago, is retyped nine months ago as an "Acute / New Presentation". An illness already
  decompensated presents again as a decompensation.

* **PT000383** is treated for trigeminal neuralgia with levetiracetam, which does not treat it. The
  corpus answers this itself: of the nine trigeminal neuralgia orders it holds, eight are
  carbamazepine 100 mg twice daily and his is the only levetiracetam. A hundred milligrams rather
  than two hundred is also what a man of 77 with a creatinine of 2.1 mg/dL is started on.

* **PT000091** recalls "previous severe infections (secondary syphilis with ocular involvement and
  leptospirosis with renal failure) that were treated and resolved". He has no syphilis anywhere in
  his record, and the leptospirosis is Weil's disease with renal failure and pulmonary haemorrhage
  one week earlier, which is not something resolved.

* **PT000845 and PT000977** are a long-haul truck driver whose note calls him "a 45-year-old
  marketing coordinator" and a retired farmer whose note has her living "with her husband and one
  child" and working "as a hairdresser", where her household is a shared one. The persona field is
  what the segments and the samplers read, so the sentence moves.

Measured and not touched here: **46 records name a trade in a note that their persona is not**, of
which these two are the pair the review found. That class wants its own pass, because each note has
to take its own occupation's wording -- a tense, a "retired", a nationality adjective -- and a
single substitution does not carry across them.

Usage:
    python src/sampling/let_a_note_assert_only_what_its_record_holds.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.paediatric_reference import filtration_rate

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}


class APassageTheRecordRefutes(NamedTuple):
    """One passage, the reading its own record supports, and why.

    Attributes:
        mrn: Whose record.
        event_index: Which visit.
        was: The passage as written.
        instead: What the record supports.
        because: What in the record settles it.
    """

    mrn: str
    event_index: int
    was: str
    instead: str
    because: str


A_PASSAGE_THE_RECORD_REFUTES: Tuple[APassageTheRecordRefutes, ...] = (
    # An adult's single visit, written in a parent's voice about an infant's complaints.
    APassageTheRecordRefutes(
        "EV000488", 1, "Parent reports that Okello woke up in the night",
        "Okello reports that he woke in the night",
        "his consultation type is 'Patient querying for self' and he carries no proxy details"),
    APassageTheRecordRefutes(
        "EV000488", 1, "He has been crying continuously, refusing to feed, and has a high fever",
        "He has been unable to keep down food or water, and has a high fever",
        "a man of 31 does not refuse a feed"),
    APassageTheRecordRefutes(
        "EV000488", 1, "The mother mentions giving a herbal decoction",
        "He mentions taking a herbal decoction",
        "the history is his own"),
    APassageTheRecordRefutes(
        "EV000488", 1, "He appears ill, irritable and lethargic.",
        "He appears ill, confused and lethargic.",
        "irritability is an infant's word for the confusion his own assessment describes"),
    # An interval counted from the wrong thing.
    APassageTheRecordRefutes(
        "PT000203", 11, "two years after his below‑knee amputation",
        "four months after his below‑knee amputation",
        "the collision that took the leg is 301 days ago and this review 181"),
    APassageTheRecordRefutes(
        "PT000223", 13,
        "an interval review 21 months after his emergency department admission",
        "an interval review one month after his emergency department admission",
        "the admission it reviews is the emergency attendance a month before it, and 21 months is "
        "this visit's own offset"),
    # A language the persona does not speak.
    APassageTheRecordRefutes(
        "PT000053", 10, "prefers simple explanations in Oromo",
        "prefers simple explanations in Kinyarwanda",
        "he is Banyarwanda and Oromo is Ethiopian"),
    APassageTheRecordRefutes(
        "PT000053", 10, "in simple Oromo about", "in simple Kinyarwanda about",
        "the same leak in the plan"),
    # A drug the indication does not take.
    APassageTheRecordRefutes(
        "PT000383", 18, "started on oral levetiracetam 500 mg twice daily",
        "started on oral carbamazepine 100 mg twice daily",
        "eight of the corpus's nine trigeminal neuralgia orders are carbamazepine 100 mg"),
    APassageTheRecordRefutes(
        "PT000383", 18, "discharged on levetiracetam 500 mg twice daily",
        "discharged on carbamazepine 100 mg twice daily",
        "the same order, read back at discharge"),
    APassageTheRecordRefutes(
        "PT000383", 18, "Continue levetiracetam 500 mg BID",
        "Continue carbamazepine 100 mg BID",
        "the discharge plan names it a third time, in a third wording"),
    APassageTheRecordRefutes(
        "PT000383", 18, 'Started IV normal saline 500\u202fml, levetiracetam given.',
        'Started IV normal saline 500\u202fml, carbamazepine given.',
        "the nursing chart names it too"),
    APassageTheRecordRefutes(
        "PT000383", 18, 'Levetiracetam titrated to 500\u202fmg BID, pain improving.',
        'Carbamazepine titrated to 100\u202fmg BID, pain improving.',
        "the nursing chart names it too"),
    # An illness the record never held, recalled as resolved.
    APassageTheRecordRefutes(
        "PT000091", 3,
        "He mentions previous severe infections (secondary syphilis with ocular involvement and "
        "leptospirosis with renal failure) that were treated and resolved.",
        "He mentions the severe leptospirosis with renal failure and pulmonary haemorrhage treated "
        "the week before, from which he is still recovering.",
        "no syphilis appears anywhere in his record, and the leptospirosis is a week old"),
    # A life the persona does not lead.
    APassageTheRecordRefutes(
        "PT000845", 1, "Ryan, a 45-year-old marketing coordinator",
        "Ryan, a 45-year-old long-haul truck driver",
        "his occupation is what the segments and the samplers read"),
    APassageTheRecordRefutes(
        "PT000977", 1,
        "She lives with her husband and one child and works as a hairdresser",
        "She lives with family in a shared household and has retired from farming",
        "her persona is a retired farmer in a shared household"),
    # An interval counted from an event the record dates elsewhere, or nowhere at all.
    APassageTheRecordRefutes(
        "PT000190", 13, '31 months after his admission for hyperosmolar hyperglycaemic state',
        'one month after his admission for hyperosmolar hyperglycaemic state',
        "the admission is event 12, thirty days before this visit, and 31 months is this visit's own offset"),
    APassageTheRecordRefutes(
        "PT001080", 2, 'four months after his admission for severe falciparum malaria',
        'nine months after his admission for severe falciparum malaria',
        'the admission is event 1, two hundred and seventy-five days before this visit'),
    APassageTheRecordRefutes(
        "EV000251", 2, '49 months after his admission with a hyperosmolar hyperglycaemic state',
        'five months after his admission with a hyperosmolar hyperglycaemic state',
        "the admission is event 1, a hundred and fifty days before this visit, and 49 months is this visit's own offset"),
    APassageTheRecordRefutes(
        "PT000223", 16, 'recognises this pattern from a similar admission three months ago when he also had an undifferentiated fever and was managed for sepsis without a clear focus.',
        'recognises the fever but not the pattern: his attendance three months ago was for suspected antiretroviral treatment failure, and this is his first undifferentiated fever.',
        'the only sepsis admission in his record is this one, so the recall was of itself'),
    APassageTheRecordRefutes(
        "PT000023", 11, 'six months after her below‑knee amputation the prosthetic socket has become',
        'since her below‑knee amputation the prosthetic socket has become',
        'her amputation is coded only as the rehabilitation she is attending, so it carries no date'),
    APassageTheRecordRefutes(
        "PT000105", 7, 'a prosthetic review six months after his below‑knee amputation',
        'a prosthetic review after his below‑knee amputation',
        'his amputation is coded only as the rehabilitation he is attending'),
    APassageTheRecordRefutes(
        "PT000321", 17, 'approximately two years after her below‑knee amputation',
        'after her below‑knee amputation',
        'her last visit before this is a ketoacidosis four months earlier, so two years is not available'),
    APassageTheRecordRefutes(
        "PT000387", 20, 'a prosthetic review six months after her below‑knee amputation',
        'a prosthetic review after her below‑knee amputation',
        'the non-healing leg ulcer that took the leg is the visit the day before this one'),
    APassageTheRecordRefutes(
        "EV000114", 18, 'presents six months after her below‑knee amputation',
        'presents after her below‑knee amputation',
        'her amputation is coded only as the rehabilitation she is attending'),
    # Round 29's fresh majors: a drug, a template line, a growth measurement, a
    # medication list, a place of worship, an obstetric history and two recalled
    # admissions no visit of theirs holds.
    APassageTheRecordRefutes(
        "PT000955", 1, 'chewable paracetamol 1000\u202fmg PO once',
        'chewable aspirin 300\u202fmg PO once',
        'a chewable tablet in the first minutes of an infarct is aspirin, and paracetamol treats none of it'),
    APassageTheRecordRefutes(
        "PT000955", 1, 'this visit adds four-hourly glucose and a review of the home regimen before discharge',
        'this visit adds capillary glucose monitoring while the infarct is treated',
        'a review before discharge is a ward line, and this is a life-threatening attendance'),
    APassageTheRecordRefutes(
        "PT000553", 1, 'Weight 4.9\u202fkg, height 60.2',
        'Weight 8.6\u202fkg, height 72.0',
        'his own record measures 12.3 kg and 88 cm at two, which no child reaches from 4.9 kg at ten months'),
    APassageTheRecordRefutes(
        "PT000409", 6, 'no current medications',
        'his donepezil and amlodipine taken as prescribed',
        'both were written long-term at his second visit and neither was stopped'),
    APassageTheRecordRefutes(
        "PT000073", 14, 'unable to walk to the mosque',
        'unable to walk to church',
        'her record gives her religion as Presbyterian Christianity'),
    APassageTheRecordRefutes(
        "PT000072", 12, 'She denies current or prior pregnancy',
        'She has five children and is not pregnant now',
        'her household is recorded as her husband and five children'),
    APassageTheRecordRefutes(
        "PT000385", 9, 'He was discharged from the district hospital four days ago',
        'He was discharged from the district hospital eight months ago',
        'the admission for uncontrolled hyperglycaemia is event 5, two hundred and forty days before this visit'),
    APassageTheRecordRefutes(
        "PT000339", 2, 'Since the cardiac arrest admission nine months ago she has recovered fully and has otherwise been well',
        'She has otherwise been well',
        'no visit of hers records a cardiac arrest, and her chart opens eight months ago'),
)


class AnOrderTheIndicationRefutes(NamedTuple):
    """One order whose drug does not treat the visit's own diagnosis.

    Attributes:
        mrn: Whose record.
        event_index: Which visit.
        was: The drug ordered.
        instead: The drug the indication takes.
        dosage: How much of it.
        highlight: How the timeline should name it.
    """

    mrn: str
    event_index: int
    was: str
    instead: str
    dosage: float
    highlight: str


AN_ORDER_THE_INDICATION_REFUTES = (
    AnOrderTheIndicationRefutes("PT000383", 18, "levetiracetam", "carbamazepine", 100.0,
                                "carbamazepine 100 mg twice daily"),
    # An inferior infarct given a chewable tablet, which in those first minutes is aspirin.
    AnOrderTheIndicationRefutes("PT000955", 1, "paracetamol", "aspirin", 300.0,
                                "aspirin 300 mg once only"),
)


class AMeasurementItsOwnGrowthRefutes(NamedTuple):
    """One anthropometry no growth from it reaches the record's later measurement.

    Attributes:
        mrn: Whose record.
        event_index: Which visit.
        weight_kg: The weight the age allows.
        height_cm: The height it allows.
        because: What the record measures later.
    """

    mrn: str
    event_index: int
    weight_kg: float
    height_cm: float
    because: str


# PT000553 is measured at 4.9 kg and 60.2 cm fourteen months before a record that gives him
# 12.3 kg and 88 cm at two years old. No child grows from the first to the second, and the
# ceftriaxone written beside it -- 600 mg, called weight-adjusted -- is 122 mg/kg of 4.9 kg and
# 70 mg/kg of a ten-month-old's eight and a half, which is the dose severe pneumonia takes.
A_MEASUREMENT_ITS_OWN_GROWTH_REFUTES = (
    AMeasurementItsOwnGrowthRefutes("PT000553", 1, 8.6, 72.0,
                                    "his record measures 12.3 kg and 88 cm at two years old"),
)

class ADateTheNoteRefutes(NamedTuple):
    """One visit dated by an interval from the visit before it rather than from today.

    Attributes:
        mrn: Whose record.
        event_index: Which visit.
        date_offset: The offset the note's own intervals put it at.
        because: What in the note settles it.
    """

    mrn: str
    event_index: int
    date_offset: str
    because: str


# PT001439's second visit is the eleven-month review of her first, and "-11 months" dates it from
# today rather than from the visit it reviews, which lands it within a day of that visit: the chart
# holds two first unprovoked seizures on one day. Its note counts the eleven months three times
# over -- "since the emergency department visit 11 months ago", "No recurrence over 11 months" --
# and the visit reviewed is at -335 days, so the review falls five days ago. Nothing cites it, and
# eleven months then re-derives exactly: 335 less 5 is 330 days.
A_DATE_THE_NOTE_REFUTES = (
    ADateTheNoteRefutes("PT001439", 2, "-5 days",
                        "its note counts eleven months from the visit at -335 days three times"),
)


# An illness already recorded as decompensated does not present again as a new one.
AN_ACUITY_A_SECOND_EPISODE_TAKES = {
    ("PT000053", 15): ("Acute / New Presentation",
                       "Chronic - Acute Decompensation / Exacerbation"),
}


def the_event_index_of(encounter: Dict[str, Any]) -> Any:
    """Which planned event an encounter is, however deeply its metadata is nested."""
    for holder in (encounter, encounter.get("note") or {}):
        index = (holder.get("metadata") or {}).get("event_index")
        if index is not None:
            return index
    return None


def the_passage_settled(encounter: Dict[str, Any], row: APassageTheRecordRefutes) -> int:
    """Put the reading the record supports in the place of the one it refutes, in place.

    Args:
        encounter: The visit, corrected in place.
        row: The passage to move.

    Returns:
        How many fields were rewritten.
    """
    return _rewritten(encounter, row)


def _rewritten(node: Any, row: APassageTheRecordRefutes) -> int:
    """Rewrite the passage wherever it appears under a node, in place.

    A visit states a drug in its note, in its nursing chart and in its discharge plan, and a
    replacement that reaches only the note leaves the chart contradicting it.
    """
    moved = 0
    pairs = node.items() if isinstance(node, dict) else enumerate(node)
    for key, value in list(pairs):
        if isinstance(value, str):
            if row.was in value:
                node[key] = value.replace(row.was, row.instead)
                moved += 1
        elif isinstance(value, (dict, list)):
            moved += _rewritten(value, row)
    return moved


def the_order_settled(encounter: Dict[str, Any], row: AnOrderTheIndicationRefutes) -> bool:
    """Put the drug the indication takes in the place of the one that does not treat it.

    Args:
        encounter: The visit, corrected in place.
        row: The swap to make.

    Returns:
        Whether an order had to be replaced.
    """
    moved = False
    for order in encounter.get("medications") or ():
        if row.was in str(order.get("drug_name", "")).lower():
            order.update({"drug_name": row.instead, "dosage": row.dosage})
            moved = True
    return moved


def the_highlight_settled(patient: Dict[str, Any], row: AnOrderTheIndicationRefutes) -> bool:
    """Name the replacement drug in the timeline's highlights for that visit, in place."""
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") != row.event_index:
            continue
        highlights = entry.setdefault("key_highlights", {}).setdefault("medication_highlights", [])
        for position, said in enumerate(highlights):
            if row.was in said.lower():
                highlights[position] = row.highlight
                return True
    return False


def the_acuity_settled(patient: Dict[str, Any], encounter: Dict[str, Any]) -> int:
    """Read a second decompensation as one, in the visit and in the plan it is assembled from.

    A recorded acuity is checked against the plan's, so moving one without the other trades a
    clinical contradiction for a drift between the two.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounter: The visit, corrected in place.

    Returns:
        How many of the two had to move.
    """
    index = the_event_index_of(encounter)
    reads = AN_ACUITY_A_SECOND_EPISODE_TAKES.get((patient["mrn_no"], index))
    if not reads:
        return 0
    was, instead = reads
    moved = 0
    for holder in [encounter.get("metadata") or {}] + [
            entry for entry in patient.get("expected_event_timeline") or ()
            if entry.get("event_index") == index]:
        if holder.get("acuity") == was:
            holder["acuity"] = instead
            moved += 1
    return moved


def the_measurement_settled(encounter: Dict[str, Any],
                            row: AMeasurementItsOwnGrowthRefutes) -> bool:
    """Put the size the age allows in the place of one no growth reaches, in place.

    Args:
        encounter: The visit, corrected in place.
        row: The measurement to move.

    Returns:
        Whether the vitals had to move.
    """
    vitals = encounter.get("vitals")
    if not isinstance(vitals, dict):
        return False
    if (vitals.get("weight_kg"), vitals.get("height_cm")) == (row.weight_kg, row.height_cm):
        return False
    vitals["weight_kg"] = row.weight_kg
    vitals["height_cm"] = row.height_cm
    _the_rate_recomputed(encounter, row.height_cm)
    return True


def _the_rate_recomputed(encounter: Dict[str, Any], height_cm: float) -> None:
    """Recompute a child's filtration rate from the height it is derived from.

    Schwartz reads a child's rate off the height, so moving the height without the rate trades one
    contradiction for another. The arithmetic is `data.paediatric_reference`'s own, so the two
    agree by construction rather than by my rounding.
    """
    for panel in encounter.get("lab_results") or ():
        creatinine = next((metric for metric in panel.get("metrics") or ()
                           if "reatinine" in str(metric.get("name"))), None)
        if creatinine is None:
            continue
        figure = re.match(r"\s*([\d.]+)", str(creatinine.get("observed_value", "")))
        if not figure:
            continue
        wanted = filtration_rate(float(figure.group(1)), height_cm)
        if wanted is None:
            continue
        for metric in panel.get("metrics") or ():
            if "iltration" in str(metric.get("name")) or "eGFR" in str(metric.get("name")):
                unit = str(metric.get("observed_value", "")).split(" ", 1)
                metric["observed_value"] = (f"{round(wanted)} {unit[1]}" if len(unit) > 1
                                            else str(round(wanted)))


def the_date_settled(patient: Dict[str, Any], encounter: Dict[str, Any],
                     row: ADateTheNoteRefutes) -> int:
    """Date one visit where its own note's intervals put it, in place.

    Args:
        patient: The patient, whose planned timeline carries the same offset.
        encounter: The visit, dated in place.
        row: The offset the note's own claims settle on.

    Returns:
        How many offsets moved, counting the planned timeline's as its own.
    """
    moved = 0
    if encounter["metadata"].get("date_offset") != row.date_offset:
        encounter["metadata"]["date_offset"] = row.date_offset
        moved += 1
    for entry in patient.get("expected_event_timeline") or ():
        if (entry.get("event_index") == row.event_index
                and entry.get("planned_date_offset") != row.date_offset):
            entry["planned_date_offset"] = row.date_offset
            moved += 1
    return moved


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Let one patient's notes assert only what the rest of the record holds, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, corrected in place.

    Returns:
        How many of each repair was made.
    """
    counted: Dict[str, int] = {}

    def count(name: str, by: int) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    mrn = patient["mrn_no"]
    for encounter in encounters:
        index = the_event_index_of(encounter)
        for row in A_PASSAGE_THE_RECORD_REFUTES:
            if (row.mrn, row.event_index) == (mrn, index):
                count("a passage its own record refutes",
                      the_passage_settled(encounter, row))
        for order in AN_ORDER_THE_INDICATION_REFUTES:
            if (order.mrn, order.event_index) == (mrn, index):
                count("an order its indication refutes", the_order_settled(encounter, order))
                count("a timeline highlight naming it", the_highlight_settled(patient, order))
        count("an acuity a second episode takes",
              the_acuity_settled(patient, encounter))
        for dated in A_DATE_THE_NOTE_REFUTES:
            if (dated.mrn, dated.event_index) == (mrn, index):
                count("a date the note's own intervals refute",
                      the_date_settled(patient, encounter, dated))
        for measured in A_MEASUREMENT_ITS_OWN_GROWTH_REFUTES:
            if (measured.mrn, measured.event_index) == (mrn, index):
                count("a measurement its own growth refutes",
                      the_measurement_settled(encounter, measured))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's unsupported assertions."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for name, how_many in settled(patient, emr.get(patient["mrn_no"]) or []).items():
            counted[name] = counted.get(name, 0) + how_many
    if counted and not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let every note assert only what the record around it holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
