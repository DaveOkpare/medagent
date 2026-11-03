"""
Stops an order giving a drug the patient's pregnancy forbids.

A hundred and twenty-seven visits carry an incidental pregnancy as a secondary diagnosis, naming
the gestation in weeks in the diagnosis itself. Read every order written at those visits against
what a pregnancy allows and eleven of them, across seven records, give something it does not.

Reading only those visits misses most of a pregnancy. Counted more loosely -- a pregnancy anywhere
in a visit's diagnoses and a gestation anywhere in its note -- there are a hundred and twenty-nine,
and a gestation stated once dates the whole of the pregnancy it belongs to: a visit at nine weeks puts conception nine weeks earlier and a delivery about thirty-one weeks
later, and every visit in between is written inside a pregnancy whether or not it says so. Taking
each stated gestation as a window and closing it at the record's own delivery or postpartum visit
finds eight more orders, in four more records, at visits that code no pregnancy at all. Two
pre-conception hits are not among them: PT000069's statin at a stroke two weeks after conception
and PT000355's hydroxyurea at the week the pregnancy began are both before it could be known, and
both records drop the drug at their next visit inside it.

    PT000061    lisinopril at thirty-three, thirty-four and thirty-eight weeks of her first
                pregnancy, in a record that runs on methyldopa through the whole of her second --
                which is the swap a pregnancy asks for, and the one her own chart already makes.
    PT000372    lisinopril at twenty-six weeks, two days ago, with chronic kidney disease stage 5.
                An inhibitor is what a pregnant kidney is least able to take.
    PT000479    atorvastatin at twenty-one and twenty-nine weeks, in a record whose three antenatal
                visits at sixteen, twenty-five and thirty-three weeks give no statin.
    PT000239    ibuprofen at sixteen weeks, four days after the same dental abscess was given
                paracetamol at twelve -- and the twelve-week order is already corrected above.
    EV000126    hydroxyurea five days after a viable nine-week pregnancy is confirmed on
                ultrasound, in a record whose later crisis admission inside a pregnancy gives
                morphine alone.
    EV000132    ibuprofen three times a day for a sciatica, in a pregnancy no visit of hers ever
                dates in weeks. Her record names it by trimester instead -- early at six months
                back, "currently in the second trimester, exact gestational age not documented"
                at four -- and this visit is ten weeks after that one, which puts it in the
                third whichever week the second began. A pregnancy stated as a trimester dates a
                window exactly as a gestation does; it is only the detector that cannot read it.

The four inhibitors take methyldopa 250 mg three times daily, which is the only dose this corpus
writes it in across nine orders, three of them PT000061's own.

Six give a non-steroidal anti-inflammatory. Three of the six are past twenty weeks -- an otitis
externa at twenty-nine weeks on ibuprofen three times a day, a prosthetic socket infection at
twenty-seven, a venous insufficiency at twenty-five -- where the fetal kidney and the ductus
arteriosus make it an absolute contraindication. The other three are first trimester, where it is
avoided rather than forbidden, and the analgesic a pregnancy allows at any week is the same one:
paracetamol, a gram, on the schedule the order it replaces was written on. One of the six already
argued the case against itself. Chiamaka's renal colic plan counsels her on "the relative safety of
a single IM diclofenac dose" and then, two sentences later, to avoid "additional NSAIDs after the
initial dose" and use paracetamol -- while ordering five more days of oral diclofenac behind it.
The advice is right and the order is what moves.

Three give hydroxyurea. Fadzai's sickle cell disease is managed with it through her whole record,
including a ward admission at eight weeks' gestation, a clinic review at twelve and another
admission at thirty. Hydroxyurea is teratogenic and is stopped for a pregnancy; her chart knows
this much, in that the three other visits inside the same pregnancy do not give it. It is held at
these three as well, folic acid continuing, and her discharge plan says it restarts after delivery
and after breastfeeding rather than "long-term".

Two give spironolactone, and this record has already shown it knows the rule. Chiamaka's heart
failure is on lisinopril at every visit outside her pregnancies and on methyldopa at every visit
inside them, which is exactly the swap a pregnancy asks for -- and the aldosterone antagonist was
left behind in the switch at thirteen weeks and again at thirty. It is held at both, and nothing
else in the regimen moves.

Not a fault: the ciprofloxacin in a pair of ear drops. A fluoroquinolone by mouth is avoided in
pregnancy, but 0.3 per cent in the ear canal for seven days is not a systemic dose, and the otitis
externa it treats is what the visit is for.

A held or swapped order is not one field. The plan names the drug it gave, the ward narrative
names it again in the sentence that continued it, the discharge plan says how long it runs, the
planned timeline highlights it, and a planned summary recites it.

Usage:
    python src/sampling/let_the_order_respect_the_pregnancy_it_is_written_in.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
PATIENT_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
SEED_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}

# What was measured, as the docstring sets it out. A re-run finds nothing.
VISITS_CODING_A_PREGNANCY = 127
# Visits naming a pregnancy anywhere in their diagnoses and a gestation anywhere in their note,
# which is the looser read the window is built from.
VISITS_STATING_A_GESTATION = 129
# Orders found only by reading a stated gestation as a window over the visits that follow it.
ORDERS_INSIDE_A_PREGNANCY_THAT_CODES_NONE = 8
OF_THOSE_RECORDS_NOT_ALREADY_HERE = 3
ORDERS_A_PREGNANCY_FORBIDS = 20
RECORDS_THEY_SIT_IN = 11
OF_THOSE_A_NON_STEROIDAL = 8
OF_THOSE_PAST_TWENTY_WEEKS = 4
OF_THOSE_A_TERATOGEN = 4
OF_THOSE_AN_ALDOSTERONE_ANTAGONIST = 2
OF_THOSE_AN_INHIBITOR = 4
OF_THOSE_A_STATIN = 2
# What a held or swapped order leaves behind everywhere else.
PASSAGES_FOLLOWING_AN_ORDER = 30
HIGHLIGHTS_FOLLOWING_AN_ORDER = 13
PLANNED_SUMMARIES_FOLLOWING_AN_ORDER = 3
BRIEFS_QUOTING_A_SUMMARY = 2
# Left alone, with the reason in the docstring.
ORDERS_THE_DOSE_FORM_ANSWERS = 1
# The week after which an anti-inflammatory stops being a caution and becomes a contraindication.
A_FETAL_KIDNEY_IS_AT_RISK_FROM = 20

THE_ANALGESIC_A_PREGNANCY_ALLOWS = "paracetamol"
A_GRAM = 1000.0
A_MILLIGRAM = "mg"
BY_MOUTH = "oral"
# The antihypertensive a pregnancy asks for, at the only dose this corpus writes it in: nine
# orders, three of them PT000061's own visits inside her second pregnancy.
# What each settler of a chart is counted as in the report. Named rather than zipped to the report's
# keys by position, because a new settler then misaligns every count after it.
AS_THE_CHART_IS_COUNTED = {
    "analgesics": "anti-inflammatories the pregnancy allows an analgesic instead of",
    "antihypertensives": "inhibitors the pregnancy allows an antihypertensive instead of",
    "held": "orders held for the pregnancy",
    "passages": "passages naming the drug the visit gives",
}
WHERE_HIGHLIGHTS_ARE_COUNTED = "highlighted drugs the visit still orders"
WHERE_SUMMARIES_ARE_COUNTED = "planned summaries naming the drug the visit gives"
WHERE_QUOTATIONS_ARE_COUNTED = "briefs quoting the summary they came from"

THE_ANTIHYPERTENSIVE_A_PREGNANCY_ALLOWS = "methyldopa"
A_DOSE_OF_METHYLDOPA = 250.0
ITS_SCHEDULE = "three times daily"


class AsTheAnalgesicShouldRead(NamedTuple):
    """One anti-inflammatory a pregnancy forbids, and the analgesic it allows instead."""

    mrn: str
    index: int
    weeks: int
    was: str
    frequency: str
    duration: str


class AsTheAntihypertensiveShouldRead(NamedTuple):
    """One angiotensin-converting-enzyme inhibitor a pregnancy forbids, and what it allows."""

    mrn: str
    index: int
    weeks: int
    was: str
    duration: str


class AsTheOrderIsHeld(NamedTuple):
    """One order a pregnancy forbids outright, taken off the visit that wrote it."""

    mrn: str
    index: int
    weeks: int
    drug: str
    reason: str


class AsThePassageShouldRead(NamedTuple):
    """One passage of a note that names the drug its visit no longer gives."""

    mrn: str
    index: int
    field: str
    was: str
    instead: str


class AsTheHighlightShouldRead(NamedTuple):
    """One planned visit's highlighted drug, against what that visit now orders."""

    mrn: str
    index: int
    was: str
    instead: str


class AsTheSummaryShouldRead(NamedTuple):
    """One planned summary naming the drug, and every brief that quotes it."""

    mrn: str
    index: int
    was: str
    instead: str


AS_THE_ANALGESIC_SHOULD_READ: Tuple[AsTheAnalgesicShouldRead, ...] = (
    AsTheAnalgesicShouldRead("PT000048", 19, 29, "ibuprofen", "three times daily", "5 days"),
    AsTheAnalgesicShouldRead("PT000239", 8, 12, "ibuprofen", "three times daily", "5 days"),
    AsTheAnalgesicShouldRead("PT000355", 8, 12, "ibuprofen", "as needed", "as needed"),
    AsTheAnalgesicShouldRead("PT000449", 3, 27, "ibuprofen", "every 6 hours", "5 days"),
    AsTheAnalgesicShouldRead("PT000486", 5, 25, "ibuprofen", "three times daily", "7 days"),
    AsTheAnalgesicShouldRead("PT000239", 9, 16, "ibuprofen", "three times daily", "5 days"),
    AsTheAnalgesicShouldRead("PT000492", 1, 11, "diclofenac", "every 6 hours", "5 days"),
    # The one visit a stated gestation cannot date, because her record never states one. Her
    # pregnancy is named by its trimester instead: early at six months back, "currently in the
    # second trimester, exact gestational age not documented" at four, which puts this visit --
    # ten weeks after that -- in the third. Twenty-eight weeks is the middle of what those two
    # visits allow, and every week they allow is past the twenty the fetal kidney and the ductus
    # arteriosus make the bound.
    AsTheAnalgesicShouldRead("EV000132", 5, 28, "ibuprofen", "three times daily", "5 days"),
)

AS_THE_ANTIHYPERTENSIVE_SHOULD_READ: Tuple[AsTheAntihypertensiveShouldRead, ...] = (
    AsTheAntihypertensiveShouldRead("PT000061", 16, 33, "lisinopril", "indefinite"),
    AsTheAntihypertensiveShouldRead("PT000061", 17, 34, "lisinopril", "indefinite"),
    AsTheAntihypertensiveShouldRead("PT000061", 18, 38, "lisinopril", "indefinite"),
    AsTheAntihypertensiveShouldRead("PT000372", 18, 26, "lisinopril", "indefinite"),
)

AS_THE_ORDER_IS_HELD: Tuple[AsTheOrderIsHeld, ...] = (
    AsTheOrderIsHeld("PT000355", 7, 8, "hydroxyurea",
                     "teratogenic, and the three other visits inside this pregnancy do not give "
                     "it"),
    AsTheOrderIsHeld("PT000355", 8, 12, "hydroxyurea", "the same, at the clinic review"),
    AsTheOrderIsHeld("PT000355", 13, 30, "hydroxyurea", "the same, at the second admission"),
    AsTheOrderIsHeld("PT000061", 19, 13, "spironolactone",
                     "the lisinopril was swapped for methyldopa at this visit and the aldosterone "
                     "antagonist was left behind"),
    AsTheOrderIsHeld("PT000061", 22, 30, "spironolactone", "the same, seventeen weeks later"),
    AsTheOrderIsHeld("PT000479", 8, 21, "atorvastatin",
                     "a statin is held for a pregnancy, and her own antenatal visits at sixteen, "
                     "twenty-five and thirty-three weeks give none"),
    AsTheOrderIsHeld("PT000479", 12, 29, "atorvastatin", "the same, eight weeks later"),
    AsTheOrderIsHeld("EV000126", 9, 11, "hydroxyurea",
                     "teratogenic, and the crisis admission inside her next pregnancy gives "
                     "morphine alone"),
)

AS_THE_PASSAGE_SHOULD_READ: Tuple[AsThePassageShouldRead, ...] = (
    AsThePassageShouldRead(
        "PT000061", 16, "objective",
        "included lisinopril 10 mg once daily and",
        "included methyldopa 250 mg three times daily and"),
    AsThePassageShouldRead(
        "PT000061", 16, "plan",
        "medical therapy with lisinopril and metoprolol succinate was continued, with close "
        "monitoring of renal function and potassium.",
        "medical therapy with methyldopa and metoprolol succinate was continued, with close "
        "monitoring of renal function and potassium. An angiotensin‑converting‑enzyme "
        "inhibitor is not one her pregnancy allows."),
    AsThePassageShouldRead(
        "PT000061", 17, "daily_notes",
        "restart low‑dose lisinopril 5 mg daily with close renal monitoring",
        "restart methyldopa 250 mg three times daily with close renal monitoring, an "
        "angiotensin‑converting‑enzyme inhibitor being one her pregnancy forbids"),
    AsThePassageShouldRead(
        "PT000061", 18, "assessment",
        "well controlled on lisinopril, and", "well controlled on methyldopa, and"),
    AsThePassageShouldRead(
        "PT000061", 18, "plan",
        "lisinopril 10 mg once daily, carvedilol",
        "methyldopa 250 mg three times daily, carvedilol"),
    AsThePassageShouldRead(
        "PT000372", 18, "plan",
        "• Continue lisinopril 10 mg PO once daily – monitor potassium and BP in 2 weeks",
        "• Continue methyldopa 250 mg PO three times daily – an "
        "angiotensin‑converting‑enzyme inhibitor is not one a pregnancy allows; monitor "
        "potassium and BP in 2 weeks"),
    AsThePassageShouldRead(
        "PT000479", 8, "plan",
        "• Atorvastatin 40 mg PO once daily – long‑term lipid lowering",
        "• Atorvastatin is held while she is pregnant and restarts after delivery and "
        "breastfeeding"),
    AsThePassageShouldRead(
        "PT000479", 12, "plan",
        "together with atorvastatin 40 mg orally once daily and amlodipine 5 mg orally once "
        "daily on a long‑term basis",
        "together with amlodipine 5 mg orally once daily on a long‑term basis, the statin "
        "being held while she is pregnant"),
    AsThePassageShouldRead(
        "PT000239", 9, "plan",
        "and ibuprofen 400 mg orally three times daily for five days for analgesia",
        "and paracetamol 1000 mg orally three times daily for five days for analgesia, an "
        "anti-inflammatory not being one her pregnancy allows"),
    AsThePassageShouldRead(
        "EV000126", 9, "plan",
        "Continue hydroxyurea 1000 mg PO once daily (long‑term) and folic acid 5 mg PO "
        "once daily (indefinite)",
        "Hold hydroxyurea while she is pregnant, restarting it after delivery and breastfeeding, "
        "and continue folic acid 5 mg PO once daily (indefinite)"),
    AsThePassageShouldRead(
        "EV000126", 9, "plan",
        "adherence to hydroxyurea and folic acid, and signs",
        "adherence to folic acid, and signs"),
    AsThePassageShouldRead(
        "PT000048", 19, "plan",
        "Ibuprofen 400 mg oral, three times daily for 5 days for analgesia.",
        "Paracetamol 1000 mg oral, three times daily for 5 days for analgesia. An "
        "anti‑inflammatory is not one her pregnancy allows at twenty‑nine weeks."),
    AsThePassageShouldRead(
        "PT000239", 8, "plan",
        "ibuprofen 400 mg PO TID for 5 days.",
        "paracetamol 1000 mg PO TID for 5 days."),
    AsThePassageShouldRead(
        "PT000355", 8, "subjective",
        "and took ibuprofen 400 mg at symptom onset.",
        "and took paracetamol 1000 mg at symptom onset."),
    AsThePassageShouldRead(
        "PT000355", 8, "plan",
        "Analgesia: ibuprofen 400 mg PO q6h PRN for pain, not to exceed 1200 mg per day.",
        "Analgesia: paracetamol 1000 mg PO q6h PRN for pain, not to exceed 4 g per day."),
    AsThePassageShouldRead(
        "PT000355", 8, "plan",
        "repeat renal function if NSAID use exceeds 7 days.",
        "repeat renal function at the next review."),
    AsThePassageShouldRead(
        "PT000449", 3, "plan",
        "Analgesia/anti‑inflammatory: ibuprofen 400 mg orally every 6 hours as needed for "
        "pain/fever for up to 5 days, with food.",
        "Analgesia: paracetamol 1000 mg orally every 6 hours as needed for pain or fever for up "
        "to 5 days. An anti‑inflammatory is not one her pregnancy allows at twenty‑seven "
        "weeks."),
    AsThePassageShouldRead(
        "PT000486", 5, "plan",
        "Add ibuprofen 400 mg PO three times daily PRN for pain/discomfort, maximum duration "
        "7 days.",
        "Add paracetamol 1000 mg PO three times daily PRN for pain or discomfort, maximum "
        "duration 7 days. An anti‑inflammatory is not one her pregnancy allows at "
        "twenty‑five weeks."),
    AsThePassageShouldRead(
        "EV000132", 5, "plan",
        "She will continue ibuprofen 400 mg orally three times daily for five days to control "
        "inflammation and amitriptyline 10 mg orally once daily for the next four to six weeks "
        "to address neuropathic pain.",
        "She will continue paracetamol 1000 mg orally three times daily for five days for the "
        "pain and amitriptyline 10 mg orally once daily for the next four to six weeks to "
        "address neuropathic pain. An anti‑inflammatory is not one her pregnancy allows in the "
        "third trimester."),
    AsThePassageShouldRead(
        "PT000492", 1, "plan",
        "Analgesia: Diclofenac 75 mg IM now (single dose), then oral 50 mg three times "
        "daily for 5 days.",
        "Analgesia: Paracetamol 1000 mg orally six‑hourly for 5 days. An NSAID is "
        "avoided throughout a pregnancy, the single intramuscular dose included."),
    AsThePassageShouldRead(
        "PT000492", 1, "plan",
        "Counsel on the relative safety of a single IM diclofenac dose and the limited data on "
        "tamsulosin in early pregnancy;",
        "Counsel on the limited data on tamsulosin in early pregnancy;"),
    AsThePassageShouldRead(
        "PT000492", 1, "plan",
        "Reinforce avoidance of additional NSAIDs after the initial dose and advise use of "
        "paracetamol for breakthrough pain if needed.",
        "Reinforce avoidance of NSAIDs throughout the pregnancy and advise paracetamol for "
        "breakthrough pain if needed."),
    # What the three held hydroxyurea orders leave behind.
    AsThePassageShouldRead(
        "PT000355", 7, "hospital_course_narrative",
        "intravenous crystalloids were started and hydroxyurea 1000 mg and folic acid "
        "5 mg were continued.",
        "intravenous crystalloids were started, folic acid 5 mg was continued and hydroxyurea "
        "was held for the pregnancy."),
    AsThePassageShouldRead(
        "PT000355", 7, "post_discharge_plan",
        "Continue hydroxyurea with regular blood count monitoring, maintain folic acid "
        "supplementation,",
        "Hold hydroxyurea for the rest of the pregnancy, maintain folic acid supplementation,"),
    AsThePassageShouldRead(
        "PT000355", 8, "plan",
        "Continue chronic disease therapy: hydroxyurea 1000 mg PO daily and folic acid "
        "1 mg PO daily.",
        "Continue chronic disease therapy: folic acid 1 mg PO daily. Hydroxyurea stays held "
        "while she is pregnant."),
    AsThePassageShouldRead(
        "PT000355", 8, "plan",
        "repeat CBC and assessment of hydroxyurea tolerance, or sooner if",
        "repeat CBC, or sooner if"),
    AsThePassageShouldRead(
        "PT000355", 13, "hospital_course_narrative",
        "Continued hydroxyurea 1000 mg PO daily and folic acid 5 mg PO daily.",
        "Continued folic acid 5 mg PO daily, hydroxyurea remaining held for the pregnancy."),
    AsThePassageShouldRead(
        "PT000355", 13, "post_discharge_plan",
        "Hydroxyurea 1000 mg oral once daily, long‑term;",
        "Hydroxyurea to be restarted after delivery and after breastfeeding has ended;"),
    AsThePassageShouldRead(
        "PT000355", 13, "post_discharge_plan",
        "then monthly while on hydroxyurea.", "then monthly."),
    # And the one the held spironolactone leaves behind.
    AsThePassageShouldRead(
        "PT000061", 19, "plan",
        "metoprolol succinate 50 mg PO daily, spironolactone 25 mg PO daily, amlodipine "
        "5 mg PO daily.",
        "metoprolol succinate 50 mg PO daily, amlodipine 5 mg PO daily. The aldosterone "
        "antagonist is held for the pregnancy, as the lisinopril already is."),
)

AS_THE_HIGHLIGHT_SHOULD_READ: Tuple[AsTheHighlightShouldRead, ...] = (
    AsTheHighlightShouldRead("PT000048", 19, "ibuprofen 400 mg three times daily",
                             "paracetamol 1000 mg three times daily"),
    AsTheHighlightShouldRead("PT000239", 8, "ibuprofen 400 mg three times daily",
                             "paracetamol 1000 mg three times daily"),
    AsTheHighlightShouldRead("PT000449", 3, "Ibuprofen (analgesic)", "Paracetamol (analgesic)"),
    AsTheHighlightShouldRead("PT000492", 1, "diclofenac 75 mg every 24 hours",
                             "paracetamol 1000 mg every 6 hours"),
    AsTheHighlightShouldRead("PT000355", 7, "hydroxyurea 1000 mg once daily", ""),
    AsTheHighlightShouldRead(
        "PT000355", 8, "Continue folic acid supplementation and hydroxyurea if on established "
        "regimen", "Continue folic acid supplementation"),
    AsTheHighlightShouldRead("PT000355", 13, "hydroxyurea 1000 mg once daily", ""),
    AsTheHighlightShouldRead("PT000372", 18, "lisinopril 10 mg once daily",
                             "methyldopa 250 mg three times daily"),
    AsTheHighlightShouldRead("PT000479", 8, "atorvastatin 40 mg once daily", ""),
    AsTheHighlightShouldRead("PT000479", 12, "atorvastatin 40 mg once daily", ""),
    AsTheHighlightShouldRead("PT000239", 9, "ibuprofen 400 mg three times daily",
                             "paracetamol 1000 mg three times daily"),
    AsTheHighlightShouldRead("EV000126", 9, "hydroxyurea 1000 mg once daily", ""),
    AsTheHighlightShouldRead("EV000132", 5, "ibuprofen 400 mg three times daily",
                             "paracetamol 1000 mg three times daily"),
)

AS_THE_SUMMARY_SHOULD_READ: Tuple[AsTheSummaryShouldRead, ...] = (
    AsTheSummaryShouldRead("PT000492", 1, "diclofenac for pain", "paracetamol for pain"),
    AsTheSummaryShouldRead("EV000126", 9, "folic acid, malaria test, continue hydroxyurea",
                           "folic acid, malaria test, hydroxyurea held for the pregnancy"),
    AsTheSummaryShouldRead("EV000132", 5, "stay active, NSAIDs and short-term amitriptyline",
                           "stay active, paracetamol and short-term amitriptyline"),
)


def the_visit_at(events: Any, index: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the index it numbers itself with."""
    return next((event for event in events or []
                 if (event.get("metadata") or {}).get("event_index") == index), None)


def the_visit_of(mrn: str, events: Any, index: int) -> Dict[str, Any]:
    """One visit a row names, refusing a chart that no longer holds it.

    Args:
        mrn: The patient.
        events: Their visits.
        index: The visit's own index.

    Returns:
        The visit.

    Raises:
        ValueError: If the chart holds no such visit.
    """
    visit = the_visit_at(events, index)
    if visit is None:
        msg = f"{mrn} holds no visit {index}"
        raise ValueError(msg)
    return visit


def the_analgesic_of(visit: Dict[str, Any], row: AsTheAnalgesicShouldRead) -> bool:
    """Settle one anti-inflammatory to the analgesic a pregnancy allows, in place.

    Args:
        visit: The encounter, corrected in place.
        row: The reading by hand.

    Returns:
        Whether an order changed.
    """
    changed = False
    for order in visit.get("medications") or []:
        if str(order.get("drug_name") or "").lower() != row.was.lower():
            continue
        order["drug_name"] = THE_ANALGESIC_A_PREGNANCY_ALLOWS
        order["dosage"] = A_GRAM
        order["dosage_unit"] = A_MILLIGRAM
        order["route"] = BY_MOUTH
        order["frequency"] = row.frequency
        order["duration"] = row.duration
        changed = True
    return changed


def the_antihypertensive_of(visit: Dict[str, Any],
                            row: AsTheAntihypertensiveShouldRead) -> bool:
    """Settle one inhibitor to the antihypertensive a pregnancy allows, in place.

    Args:
        visit: The encounter, corrected in place.
        row: The reading by hand.

    Returns:
        Whether an order changed.
    """
    changed = False
    for order in visit.get("medications") or []:
        if str(order.get("drug_name") or "").lower() != row.was.lower():
            continue
        order["drug_name"] = THE_ANTIHYPERTENSIVE_A_PREGNANCY_ALLOWS
        order["dosage"] = A_DOSE_OF_METHYLDOPA
        order["dosage_unit"] = A_MILLIGRAM
        order["route"] = BY_MOUTH
        order["frequency"] = ITS_SCHEDULE
        order["duration"] = row.duration
        changed = True
    return changed


def the_order_held(visit: Dict[str, Any], row: AsTheOrderIsHeld) -> bool:
    """Take one order a pregnancy forbids off the visit that wrote it, in place.

    Args:
        visit: The encounter, corrected in place.
        row: The reading by hand.

    Returns:
        Whether an order came off.
    """
    orders = visit.get("medications")
    if not isinstance(orders, list):
        return False
    kept = [one for one in orders
            if str(one.get("drug_name") or "").lower() != row.drug.lower()]
    if len(kept) == len(orders):
        return False
    visit["medications"] = kept
    return True


def the_passage_of(visit: Dict[str, Any], row: AsThePassageShouldRead) -> bool:
    """Settle one passage of a note to the drug its visit now gives, in place.

    Args:
        visit: The encounter, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the field changed.
    """
    note = (visit.get("note") or {}).get("note")
    if not isinstance(note, dict):
        return False
    written = str(note.get(row.field) or "")
    settled = the_passage_settled(written, row.was, row.instead)
    if not written or settled == written:
        return False
    note[row.field] = settled
    return True


def the_planned_visit_of(patient: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    """One entry of a patient's planned timeline, found by the index it numbers itself with."""
    return next((planned for planned in patient.get("expected_event_timeline") or []
                 if planned.get("event_index") == index), None)


def the_highlight_of(planned: Dict[str, Any], row: AsTheHighlightShouldRead) -> bool:
    """Settle one planned visit's highlighted drug to what it now orders, in place.

    Args:
        planned: The planned visit, corrected in place.
        row: The reading by hand, whose empty replacement takes the highlight off.

    Returns:
        Whether the list changed.
    """
    highlights = (planned.get("key_highlights") or {}).get("medication_highlights")
    if not isinstance(highlights, list) or row.was not in highlights:
        return False
    where = highlights.index(row.was)
    if row.instead:
        highlights[where] = row.instead
    else:
        highlights.pop(where)
    return True


def the_summary_of(planned: Dict[str, Any], row: AsTheSummaryShouldRead) -> int:
    """Settle one planned visit's summary, and the note line that recites it, in place.

    Args:
        planned: The planned visit, corrected in place.
        row: The reading by hand.

    Returns:
        How many of the two readings changed.
    """
    changed = 0
    written = str(planned.get("encounter_summary") or "")
    settled = the_passage_settled(written, row.was, row.instead)
    if written and settled != written:
        planned["encounter_summary"] = settled
        changed += 1
    highlights = (planned.get("key_highlights") or {}).get("note_highlights")
    for where, said in enumerate(highlights or []):
        settled = the_passage_settled(str(said), row.was, row.instead)
        if settled != str(said):
            highlights[where] = settled
            changed += 1
    return changed


def the_quotation_of(record: Dict[str, Any], row: AsTheSummaryShouldRead) -> int:
    """Settle the same passage wherever a brief quotes the summary it came from, in place.

    Args:
        record: The patient's conversations, corrected in place.
        row: The reading by hand.

    Returns:
        How many briefs changed.
    """
    changed = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            written = str(segment.get("details") or "")
            settled = the_passage_settled(written, row.was, row.instead)
            if written and settled != written:
                segment["details"] = settled
                changed += 1
    return changed


def the_chart_settled(mrn: str, events: Any) -> Dict[str, int]:
    """Settle every order on one chart that its patient's pregnancy forbids, in place.

    Args:
        mrn: The patient.
        events: Their visits, corrected in place.

    Returns:
        How many analgesics, antihypertensives, held orders and passages were settled.

    Raises:
        ValueError: If a row names a visit the chart no longer holds.
    """
    counted = {"analgesics": 0, "antihypertensives": 0, "held": 0, "passages": 0}
    settlers = ((AS_THE_ANALGESIC_SHOULD_READ, the_analgesic_of, "analgesics"),
                (AS_THE_ANTIHYPERTENSIVE_SHOULD_READ, the_antihypertensive_of,
                 "antihypertensives"),
                (AS_THE_ORDER_IS_HELD, the_order_held, "held"),
                (AS_THE_PASSAGE_SHOULD_READ, the_passage_of, "passages"))
    for roster, settle, counter in settlers:
        for row in roster:
            if row.mrn != mrn:
                continue
            counted[counter] += settle(the_visit_of(mrn, events, row.index), row)
    return counted


def the_timeline_settled(patient: Dict[str, Any]) -> Dict[str, int]:
    """Settle one patient's planned timeline against the orders their visits now hold, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many highlights and summaries moved.

    Raises:
        ValueError: If a row names a planned visit the timeline no longer holds.
    """
    mrn = str(patient.get("mrn_no") or "")
    counted = {"highlights": 0, "summaries": 0}
    for roster, settle, counter in ((AS_THE_HIGHLIGHT_SHOULD_READ, the_highlight_of,
                                     "highlights"),
                                    (AS_THE_SUMMARY_SHOULD_READ, the_summary_of, "summaries")):
        for row in roster:
            if row.mrn != mrn:
                continue
            planned = the_planned_visit_of(patient, row.index)
            if planned is None:
                msg = f"{mrn} plans no visit {row.index}"
                raise ValueError(msg)
            counted[counter] += settle(planned, row)
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's orders against the pregnancies they are written in."""
    chart_file, patient_file = CHART_FILES[cohort], PATIENT_FILES[cohort]
    charts = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    counted = {reason: 0 for reason in
               (*AS_THE_CHART_IS_COUNTED.values(), WHERE_HIGHLIGHTS_ARE_COUNTED,
                WHERE_SUMMARIES_ARE_COUNTED, WHERE_QUOTATIONS_ARE_COUNTED)}
    for mrn, events in charts.items():
        for counter, value in the_chart_settled(mrn, events).items():
            counted[AS_THE_CHART_IS_COUNTED[counter]] += value
    for patient in patients:
        settled = the_timeline_settled(patient)
        counted[WHERE_HIGHLIGHTS_ARE_COUNTED] += settled["highlights"]
        counted[WHERE_SUMMARIES_ARE_COUNTED] += settled["summaries"]
    seeds = json.loads((DATA_DIR / SEED_FILES[cohort]).read_text(encoding="utf-8"))
    for row in AS_THE_SUMMARY_SHOULD_READ:
        if row.mrn in seeds:
            counted[WHERE_QUOTATIONS_ARE_COUNTED] += the_quotation_of(seeds[row.mrn], row)
    if not dry_run:
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / SEED_FILES[cohort], seeds)
    return counted


def main() -> None:
    """Let an order respect the pregnancy it is written in."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
