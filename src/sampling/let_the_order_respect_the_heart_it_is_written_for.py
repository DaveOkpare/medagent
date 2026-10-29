"""
Stops an order giving a drug the patient's own heart forbids.

Four records carry a chronic heart failure on their problem list for life and sixteen orders
across them give a drug that failure does not allow. Fifteen give a non-steroidal
anti-inflammatory -- ibuprofen 400 mg three times daily twelve times over, diclofenac 75 mg
intramuscularly, mefenamic acid 500 mg through a period, ketorolac 30 mg eight-hourly on a ward.
An NSAID holds sodium and water back, raises the afterload the failing ventricle is already
struggling against, and blunts the diuretic written beside it; in a reduced ejection fraction it
is the commonest avoidable cause of a decompensation. All fifteen become paracetamol, which is
the analgesic a failing heart allows, at the gram the corpus gives it everywhere else.

Two of the four records had already said so themselves. Nkechi's chart tells her to avoid NSAIDs
strictly at one visit, attributes her nocturnal dyspepsia to them at another, and tells her to
stop them altogether on discharge from a bleeding ulcer -- and then prescribes ibuprofen twice
for an ear and ketorolac for a headache, the last of them a fortnight after intensive care for
an acute decompensation of the heart failure. Adjoa's own discharge plan says to avoid NSAIDs
after her bleeding peptic ulcer, which the ibuprofen before it had helped along.

The sixteenth order is an oestrogen. Adjoa's polycystic ovary syndrome is treated with a combined
oral contraceptive taken twenty-one days a cycle, started eleven months ago, a year after her
heart failure was documented at an ejection fraction of 32 per cent. Oestrogen is the component
that carries the thrombotic risk, and a reduced ejection fraction is where that risk is least
affordable. Cyclical micronised progesterone regularises the cycle without it, which is the
substitution the record can carry; the androgen suppression the combined pill would also have
given is not replaced, so her acne and hirsutism are returned to weight reduction and review
rather than treated.

Three more courses are given in the prose alone, with no order to find them by. Akosua's renal
colic is to have "oral diclofenac 50 mg three times daily for five days" although the order
beside it already reads paracetamol, which is the kidney and liver pass's swap with its prose
left behind -- and its duration still carries the diclofenac dose, fifty milligrams where the
drug it now names takes five hundred. Akua's frozen shoulder is to have a steroid injection
"after 7 days of NSAIDs" in the same plan that says two sentences later that no anti-inflammatory
is given. Rutendo's ward round gave "a course of oral ibuprofen 400 mg tds for inflammation" on
an admission that orders no drugs at all, so the clause goes and the paracetamol beside it
stands.

And one sentence argues the other way. Vimbai's migraine assessment says her chronic heart
failure does not contraindicate a short course of a non-steroidal anti-inflammatory, which is the
opposite of what it does, and which now contradicts the paracetamol her own visit orders. It says
the heart failure rules the course out.

What is not a fault: a patient taking an anti-inflammatory of her own. Nkechi reports regular
over-the-counter NSAID use for back pain at two visits and her notes read it as the cause of her
ulcer, which is the record working as it should. Christopher's acute kidney injury follows "a diarrhoeal illness
during which he took diclofenac", and its plan discontinues it; Chukwuemeka's medication review
finds an NSAID among eleven regular medicines and stops it. No order for either exists, and the
records are reading their own harm correctly. Nor is a note that says to avoid them a fault:
forty-eight sentences across the heart-failure records tell their patient to stay off them, and
nine record a denial of recent use. Those stay as they are.

A swapped order is not one field. The visit's plan names the drug it gave, and names it again in
the sentence that reviews the response to it; the planned timeline highlights it and sometimes
recites it in the encounter summary; a brief quotes that summary word for word; and one ward's
fluid chart names the class in a daily note. Twenty-four passages, sixteen highlights, four
planned summaries, one brief and one fluid note follow the sixteen orders.

Left for a pass of its own: the same ward round gave a litre of saline as a bolus two weeks
after intensive care for an acute decompensation. The daily balances it produced are modest and
taper, so the fault is in the word "resuscitation" rather than the arithmetic, and the narrative
is reworded to cautious rehydration; a judgment on the volume itself would move the fluid chart's
own figures and belongs with the pass that owns them.

Usage:
    python src/sampling/let_the_order_respect_the_heart_it_is_written_for.py [--dry-run]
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
ORDERS_A_FAILING_HEART_FORBIDS = 16
RECORDS_THEY_SIT_IN = 4
OF_THOSE_A_NON_STEROIDAL = 15
OF_THOSE_AN_OESTROGEN = 1
RECORDS_WHOSE_OWN_NOTES_ALREADY_SAID_SO = 2
COURSES_WRITTEN_ONLY_IN_THE_PROSE = 3
RECORDS_A_PROSE_COURSE_SITS_IN = 3
SENTENCES_DENYING_THE_CONTRAINDICATION = 1
DURATIONS_THAT_KEPT_AN_OLD_DOSE = 1
# Left alone, with the reasons in the docstring.
SENTENCES_ABOUT_A_PATIENT_TAKING_THEM_HERSELF = 6
SENTENCES_TELLING_A_PATIENT_TO_AVOID_THEM = 48
SENTENCES_DENYING_RECENT_USE = 9
# What a swapped order leaves behind everywhere else.
PASSAGES_FOLLOWING_AN_ORDER = 28
HIGHLIGHTS_FOLLOWING_AN_ORDER = 16
PLANNED_SUMMARIES_FOLLOWING_AN_ORDER = 4
BRIEFS_QUOTING_A_SUMMARY = 1
FLUID_NOTES_FOLLOWING_AN_ORDER = 1


class AsTheOrderShouldRead(NamedTuple):
    """One order a failing heart forbids, and the drug that record can carry instead."""

    mrn: str
    index: int
    was: str
    drug: str
    dosage: float
    unit: str
    route: str
    frequency: str
    duration: str


class AsThePassageShouldRead(NamedTuple):
    """One passage of a note that names the drug its visit no longer gives."""

    mrn: str
    index: int
    field: str
    was: str
    instead: str


class AsTheDurationShouldRead(NamedTuple):
    """One order whose duration still carries the dose of the drug it used to name."""

    mrn: str
    index: int
    drug: str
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


class AsTheFluidNoteShouldRead(NamedTuple):
    """One day of a ward's fluid chart, whose note names the class it was given."""

    mrn: str
    index: int
    day: int
    was: str
    instead: str


# Paracetamol as this corpus writes it everywhere else: a gram, by mouth, on the schedule the
# order it replaces was written on.
A_GRAM = 1000.0
A_MILLIGRAM = "mg"
BY_MOUTH = "oral"
BY_VEIN = "intravenous"
THE_ANALGESIC_A_FAILING_HEART_ALLOWS = "paracetamol"
# Cyclical progesterone as the corpus writes it: the only progestogen it names, at its own dose.
THE_PROGESTOGEN_WITHOUT_AN_OESTROGEN = "micronised progesterone"
A_CYCLICAL_DOSE = 200.0

AS_THE_ORDER_SHOULD_READ: Tuple[AsTheOrderShouldRead, ...] = (
    AsTheOrderShouldRead("PT000072", 11, "ibuprofen", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_MOUTH, "three times daily", "5 days"),
    AsTheOrderShouldRead("EV000079", 5, "Diclofenac", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_MOUTH, "every 6 hours", "as needed"),
    AsTheOrderShouldRead("EV000079", 7, "Mefenamic Acid", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_MOUTH, "three times daily", "during menses"),
    AsTheOrderShouldRead("EV000079", 10, "ibuprofen", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_MOUTH, "as needed", "at onset of episodes"),
    AsTheOrderShouldRead("EV000079", 13, "ethinylestradiol/levonorgestrel",
                         THE_PROGESTOGEN_WITHOUT_AN_OESTROGEN, A_CYCLICAL_DOSE, A_MILLIGRAM,
                         BY_MOUTH, "once daily", "12 days per cycle"),
    AsTheOrderShouldRead("EV000079", 15, "ibuprofen", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_MOUTH, "as needed", "at onset of episodes"),
    AsTheOrderShouldRead("EV000114", 7, "ibuprofen", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_MOUTH, "three times daily", "5 days"),
    AsTheOrderShouldRead("EV000114", 8, "ibuprofen", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_MOUTH, "three times daily", "7 days"),
    AsTheOrderShouldRead("EV000114", 11, "ibuprofen", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_MOUTH, "three times daily", "5 days"),
    AsTheOrderShouldRead("EV000114", 13, "ibuprofen", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_MOUTH, "three times daily", "5 days"),
    AsTheOrderShouldRead("EV000114", 16, "ibuprofen", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_MOUTH, "as needed", "at onset of episodes"),
    AsTheOrderShouldRead("EV000114", 17, "ibuprofen", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_MOUTH, "three times daily", "7 days"),
    AsTheOrderShouldRead("EV000114", 21, "ibuprofen", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_MOUTH, "three times daily", "7 days"),
    AsTheOrderShouldRead("EV000126", 5, "ibuprofen", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_MOUTH, "three times daily", "5 days"),
    AsTheOrderShouldRead("EV000126", 20, "ibuprofen", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_MOUTH, "three times daily", "5 days"),
    AsTheOrderShouldRead("EV000126", 23, "ketorolac", THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
                         A_GRAM, A_MILLIGRAM, BY_VEIN, "every 6 hours", "24 hours"),
)

AS_THE_PASSAGE_SHOULD_READ: Tuple[AsThePassageShouldRead, ...] = (
    # The one order of the sixteen that was never given: a step the plan held in reserve for a
    # patient whose heart failure is the contraindication the same sentence wonders about.
    AsThePassageShouldRead(
        "PT000072", 4, "plan",
        "consider ibuprofen 400 mg PO TID if pain persists and no contraindication.",
        "bring her back for review if pain persists rather than adding an "
        "anti‑inflammatory, which her chronic heart failure does not allow."),
    AsThePassageShouldRead(
        "PT000072", 11, "plan",
        "Ibuprofen 400 mg PO TID for 5 days (already prescribed).",
        "Paracetamol 1000 mg PO TID for 5 days (already prescribed)."),
    AsThePassageShouldRead(
        "EV000079", 5, "plan",
        "• Analgesia: Diclofenac 75 mg IM given now; repeat dose 75 mg IM once "
        "daily as needed for pain.",
        "• Analgesia: Paracetamol 1000 mg PO given now; repeat 1000 mg "
        "six‑hourly as needed for pain. An anti‑inflammatory is not one her chronic "
        "heart failure allows, and immobilisation in the splint is the main analgesic measure."),
    AsThePassageShouldRead(
        "EV000079", 7, "plan",
        "advised regular heat therapy to the lower abdomen at onset of menses and to take an "
        "NSAID (Mefenamic Acid 500 mg PO) with food at the first sign of cramp, then every "
        "8 hours during the period.",
        "advised regular heat therapy to the lower abdomen at onset of menses and to take "
        "paracetamol 1000 mg PO at the first sign of cramp, then every 8 hours during "
        "the period. An NSAID, which would ordinarily be first choice for cramp, is not one her "
        "chronic heart failure allows."),
    AsThePassageShouldRead(
        "EV000079", 7, "plan",
        "Prescribed: Mefenamic Acid 500 mg oral three times daily for the duration of "
        "menses, to be taken with meals.",
        "Prescribed: paracetamol 1000 mg oral three times daily for the duration of "
        "menses."),
    AsThePassageShouldRead(
        "EV000079", 10, "subjective",
        "she has only taken ibuprofen as needed.",
        "she has only taken paracetamol as needed."),
    AsThePassageShouldRead(
        "EV000079", 10, "plan",
        "Acute therapy – continue ibuprofen 400 mg orally as needed at onset of an "
        "episode, not exceeding 1200 mg per 24 h.",
        "Acute therapy – continue paracetamol 1000 mg orally as needed at onset of an "
        "episode, not exceeding 4 g per 24 h."),
    AsThePassageShouldRead(
        "EV000079", 13, "plan",
        "She will continue the combined oral contraceptive containing ethinylestradiol and "
        "levonorgestrel taken daily for twenty‑one days each cycle to regularise menses and "
        "provide androgen suppression.",
        "She will take cyclical micronised progesterone 200 mg daily for twelve days of "
        "each cycle to regularise menses. The combined oral contraceptive that would ordinarily "
        "also suppress her androgen excess is not one her chronic heart failure allows, because "
        "of the thrombotic risk the oestrogen carries, so her acne and hirsutism are returned to "
        "weight reduction and review."),
    AsThePassageShouldRead(
        "EV000079", 15, "plan",
        "Ibuprofen 400 mg oral, taken as needed at the onset of a headache episode.",
        "Paracetamol 1000 mg oral, taken as needed at the onset of a headache episode."),
    AsThePassageShouldRead(
        "EV000114", 7, "plan",
        "• Ibuprofen 400 mg PO three times daily for 5 days (as ordered).",
        "• Paracetamol 1000 mg PO three times daily for 5 days (as ordered)."),
    AsThePassageShouldRead(
        "EV000114", 8, "plan",
        "She will continue ibuprofen 400 mg orally three times daily for seven days, taking "
        "it with food to reduce gastric irritation, and was reminded",
        "She will continue paracetamol 1000 mg orally three times daily for seven days, and "
        "was reminded"),
    AsThePassageShouldRead(
        "EV000114", 11, "plan",
        "Vimbai will continue ibuprofen 400 mg orally three times daily for five days",
        "Vimbai will continue paracetamol 1000 mg orally three times daily for five days"),
    AsThePassageShouldRead(
        "EV000114", 13, "plan",
        "She will be prescribed ibuprofen 400 mg orally three times daily for five days",
        "She will be prescribed paracetamol 1000 mg orally three times daily for five days"),
    AsThePassageShouldRead(
        "EV000114", 16, "plan",
        "Acute symptomatic therapy: Ibuprofen 400 mg PO PRN at the onset of an episode, not "
        "to exceed 1200 mg per 24 h",
        "Acute symptomatic therapy: Paracetamol 1000 mg PO PRN at the onset of an episode, "
        "not to exceed 4 g per 24 h"),
    AsThePassageShouldRead(
        "EV000114", 16, "plan",
        "to assess response to ibuprofen, diary findings, and need for prophylaxis.",
        "to assess response to paracetamol, diary findings, and need for prophylaxis."),
    AsThePassageShouldRead(
        "EV000114", 17, "plan",
        "Continue ibuprofen 400 mg oral three times daily for 7 days, as previously "
        "prescribed;",
        "Continue paracetamol 1000 mg oral three times daily for 7 days, as previously "
        "prescribed;"),
    AsThePassageShouldRead(
        "EV000114", 21, "plan",
        "Pharmacological: ibuprofen 400 mg oral three times daily for 7 days "
        "(adherence verified).",
        "Pharmacological: paracetamol 1000 mg oral three times daily for 7 days "
        "(adherence verified)."),
    AsThePassageShouldRead(
        "EV000126", 5, "plan",
        "Ibuprofen 400 mg oral three times daily for 5 days for analgesia.",
        "Paracetamol 1000 mg oral three times daily for 5 days for analgesia."),
    # The escalation step her own ulcer notes had already ruled out, and her heart rules out too.
    AsThePassageShouldRead(
        "EV000126", 7, "plan",
        "If paracetamol is insufficient, ibuprofen 400 mg PO as needed may be used, not "
        "exceeding 10 days total in any month, and only if ulcer disease is quiescent.",
        "If paracetamol is insufficient she is to return for review rather than add an "
        "anti‑inflammatory, which neither her chronic heart failure nor her peptic ulcer "
        "disease allows."),
    AsThePassageShouldRead(
        "EV000126", 20, "plan",
        "Ibuprofen 400 mg oral three times daily for up to 5 days, with food to "
        "protect the gastric mucosa.",
        "Paracetamol 1000 mg oral three times daily for up to 5 days."),
    AsThePassageShouldRead(
        "EV000126", 23, "hospital_course_narrative",
        "metoclopramide 10 mg q8h and ketorolac 30 mg q8h were commenced.",
        "metoclopramide 10 mg q8h and paracetamol 1000 mg IV q6h were commenced."),
    AsThePassageShouldRead(
        "EV000126", 23, "hospital_course_narrative",
        "responded well to aggressive anti‑emetic, NSAID therapy and fluid resuscitation,",
        "responded well to anti‑emetic therapy, paracetamol and cautious rehydration,"),
    AsThePassageShouldRead(
        "EV000126", 23, "post_discharge_plan",
        "Take ibuprofen 400 mg with metoclopramide 10 mg at the first sign of headache;",
        "Take paracetamol 1000 mg with metoclopramide 10 mg at the first sign of "
        "headache;"),
    AsThePassageShouldRead(
        "EV000126", 23, "post_discharge_plan",
        "limit NSAID use to <10 days per month.",
        "limit acute analgesia to <10 days per month."),
    # The three courses the prose gives on its own, and the sentence that argues for them.
    AsThePassageShouldRead(
        "PT000136", 16, "plan",
        "followed by oral diclofenac 50 mg three times daily for five days",
        "followed by oral paracetamol 500 mg three times daily for five days"),
    AsThePassageShouldRead(
        "PT000288", 15, "plan",
        "after 7 days of NSAIDs and physiotherapy",
        "after 7 days of analgesia and physiotherapy"),
    AsThePassageShouldRead(
        "PT000357", 9, "hospital_course_narrative",
        "Analgesia with paracetamol 1 g q6h PRN was started and a course of oral ibuprofen "
        "400 mg tds for inflammation was given.",
        "Analgesia with paracetamol 1 g q6h PRN was started."),
    AsThePassageShouldRead(
        "EV000114", 13, "assessment",
        "Her comorbid chronic heart failure and chronic lower back pain do not contraindicate a "
        "short course of non‑steroidal anti‑inflammatory therapy,",
        "Her comorbid chronic heart failure rules out a short course of non‑steroidal "
        "anti‑inflammatory therapy, so the acute treatment is paracetamol with an "
        "anti‑emetic,"),
)

AS_THE_DURATION_SHOULD_READ: Tuple[AsTheDurationShouldRead, ...] = (
    AsTheDurationShouldRead("PT000136", 16, "paracetamol",
                            "single dose then oral 50 mg three times daily for 5 days",
                            "single dose then oral 500 mg three times daily for 5 days"),
)

AS_THE_HIGHLIGHT_SHOULD_READ: Tuple[AsTheHighlightShouldRead, ...] = (
    AsTheHighlightShouldRead("PT000072", 11, "ibuprofen 400 mg three times daily",
                             "paracetamol 1000 mg three times daily"),
    AsTheHighlightShouldRead("EV000079", 5, "Diclofenac per protocol",
                             "Paracetamol per protocol"),
    AsTheHighlightShouldRead("EV000079", 7, "Mefenamic Acid per protocol",
                             "Paracetamol per protocol"),
    AsTheHighlightShouldRead("EV000079", 10, "Ibuprofen per protocol",
                             "Paracetamol per protocol"),
    AsTheHighlightShouldRead("EV000079", 13, "ethinylestradiol/levonorgestrel 0.03 mg once daily",
                             "micronised progesterone 200 mg once daily"),
    AsTheHighlightShouldRead("EV000079", 15, "Ibuprofen per protocol",
                             "Paracetamol per protocol"),
    AsTheHighlightShouldRead("EV000114", 7, "ibuprofen 400 mg three times daily",
                             "paracetamol 1000 mg three times daily"),
    AsTheHighlightShouldRead("EV000114", 8, "Ibuprofen per protocol",
                             "Paracetamol per protocol"),
    AsTheHighlightShouldRead("EV000114", 11, "ibuprofen 400 mg three times daily",
                             "paracetamol 1000 mg three times daily"),
    AsTheHighlightShouldRead("EV000114", 13, "ibuprofen 400 mg three times daily",
                             "paracetamol 1000 mg three times daily"),
    AsTheHighlightShouldRead("EV000114", 16, "Ibuprofen per protocol",
                             "Paracetamol per protocol"),
    AsTheHighlightShouldRead("EV000114", 17, "Ibuprofen per protocol",
                             "Paracetamol per protocol"),
    AsTheHighlightShouldRead("EV000114", 21, "Ibuprofen per protocol",
                             "Paracetamol per protocol"),
    AsTheHighlightShouldRead("EV000126", 5, "ibuprofen 400 mg three times daily",
                             "paracetamol 1000 mg three times daily"),
    AsTheHighlightShouldRead("EV000126", 20, "ibuprofen 400 mg three times daily",
                             "paracetamol 1000 mg three times daily"),
    AsTheHighlightShouldRead("EV000126", 23, "ketorolac 30 mg every 8 hours",
                             "paracetamol 1000 mg every 6 hours"),
)

AS_THE_SUMMARY_SHOULD_READ: Tuple[AsTheSummaryShouldRead, ...] = (
    # One sentence shared by two records, which is why it is keyed by visit and not by phrase.
    AsTheSummaryShouldRead("PT000072", 11, "stay active, NSAIDs and short-term amitriptyline",
                           "stay active, paracetamol and short-term amitriptyline"),
    AsTheSummaryShouldRead("EV000114", 11, "stay active, NSAIDs and short-term amitriptyline",
                           "stay active, paracetamol and short-term amitriptyline"),
    AsTheSummaryShouldRead("EV000114", 13, "ibuprofen with metoclopramide at onset",
                           "paracetamol with metoclopramide at onset"),
    AsTheSummaryShouldRead("EV000126", 7, "paracetamol or ibuprofen as needed",
                           "paracetamol as needed"),
)

AS_THE_FLUID_NOTE_SHOULD_READ: Tuple[AsTheFluidNoteShouldRead, ...] = (
    AsTheFluidNoteShouldRead("EV000126", 23, 1,
                             "anti‑emetic and NSAID therapy.",
                             "anti‑emetic and analgesic therapy."),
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


def the_order_of(visit: Dict[str, Any], row: AsTheOrderShouldRead) -> bool:
    """Settle one order to the drug its patient's heart allows, in place.

    Args:
        visit: The encounter, corrected in place.
        row: The reading by hand.

    Returns:
        Whether an order changed.
    """
    changed = False
    for order in visit.get("medications") or []:
        if str(order.get("drug_name") or "") != row.was:
            continue
        order["drug_name"] = row.drug
        order["dosage"] = row.dosage
        order["dosage_unit"] = row.unit
        order["route"] = row.route
        order["frequency"] = row.frequency
        order["duration"] = row.duration
        changed = True
    return changed


def the_duration_of(visit: Dict[str, Any], row: AsTheDurationShouldRead) -> bool:
    """Settle one order's duration to the dose of the drug it now names, in place.

    Args:
        visit: The encounter, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the duration changed.
    """
    for order in visit.get("medications") or []:
        if str(order.get("drug_name") or "") != row.drug:
            continue
        if str(order.get("duration") or "") != row.was:
            return False
        order["duration"] = row.instead
        return True
    return False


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


def the_fluid_note_of(visit: Dict[str, Any], row: AsTheFluidNoteShouldRead) -> bool:
    """Settle one day of a ward's fluid chart to the drug it was given, in place.

    Args:
        visit: The encounter, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the day's note changed.
    """
    for day in visit.get("fluid_balance") or []:
        if day.get("day") != row.day:
            continue
        written = str(day.get("notes") or "")
        settled = the_passage_settled(written, row.was, row.instead)
        if written and settled != written:
            day["notes"] = settled
            return True
    return False


def the_planned_visit_of(patient: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    """One entry of a patient's planned timeline, found by the index it numbers itself with."""
    return next((planned for planned in patient.get("expected_event_timeline") or []
                 if planned.get("event_index") == index), None)


def the_highlight_of(planned: Dict[str, Any], row: AsTheHighlightShouldRead) -> bool:
    """Settle one planned visit's highlighted drug to what it now orders, in place.

    Args:
        planned: The planned visit, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the list changed.
    """
    highlights = (planned.get("key_highlights") or {}).get("medication_highlights")
    if not isinstance(highlights, list) or row.was not in highlights:
        return False
    highlights[highlights.index(row.was)] = row.instead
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
    """Settle every order on one chart that its patient's heart forbids, in place.

    Args:
        mrn: The patient.
        events: Their visits, corrected in place.

    Returns:
        How many orders, durations, passages and fluid notes were settled.

    Raises:
        ValueError: If a row names a visit the chart no longer holds.
    """
    counted = {"orders": 0, "durations": 0, "passages": 0, "fluid notes": 0}
    settlers = ((AS_THE_ORDER_SHOULD_READ, the_order_of, "orders"),
                (AS_THE_DURATION_SHOULD_READ, the_duration_of, "durations"),
                (AS_THE_PASSAGE_SHOULD_READ, the_passage_of, "passages"),
                (AS_THE_FLUID_NOTE_SHOULD_READ, the_fluid_note_of, "fluid notes"))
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
    """Settle one cohort's orders against the hearts they are written for."""
    chart_file, patient_file = CHART_FILES[cohort], PATIENT_FILES[cohort]
    charts = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    counted = {"orders the patient's heart allows": 0,
               "durations carrying the dose of the drug they name": 0,
               "passages naming the drug the visit gives": 0,
               "fluid notes naming what was given": 0,
               "highlighted drugs the visit still orders": 0,
               "planned summaries naming the drug the visit gives": 0,
               "briefs quoting the summary they came from": 0}
    keys = list(counted)
    for mrn, events in charts.items():
        for key, value in zip(keys, the_chart_settled(mrn, events).values()):
            counted[key] += value
    for patient in patients:
        settled = the_timeline_settled(patient)
        counted[keys[4]] += settled["highlights"]
        counted[keys[5]] += settled["summaries"]
    seeds = json.loads((DATA_DIR / SEED_FILES[cohort]).read_text(encoding="utf-8"))
    for row in AS_THE_SUMMARY_SHOULD_READ:
        if row.mrn in seeds:
            counted[keys[6]] += the_quotation_of(seeds[row.mrn], row)
    if not dry_run:
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / SEED_FILES[cohort], seeds)
    return counted


def main() -> None:
    """Let an order respect the heart it is written for."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
