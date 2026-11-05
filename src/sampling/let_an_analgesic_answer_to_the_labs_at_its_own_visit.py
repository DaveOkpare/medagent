"""
Gives the nine analgesic orders whose own visit measured the kidneys they would injure a drug those
kidneys allow.

Every status migrainosus admission in the corpus is built from one template: four days of vomiting,
a litre of saline, metoclopramide 10 mg every 8 hours and ketorolac 30 mg intravenously every
8 hours -- and, from the same dehydration, a hyponatraemia, a hypokalaemia, a low glucose and a
creatinine above the band printed beside it. Ketorolac is contraindicated in renal impairment and
in volume depletion, so the template orders the one drug the labs it generates forbid, nine times.
Each note says so in its own words: "impaired renal function (creatinine 230 umol/L)", "elevated
creatinine", "renal function were deranged at presentation", and in one case "the migraine responded
to anti-emetic and NSAID treatment". Two of the nine, PT000133 and PT000159, carry a standing
clopidogrel from an earlier stroke as a third reason. The oldest is 88 and the next 74, ages at
which the drug is capped even in health.

So each order becomes paracetamol 1000 mg intravenously every 6 hours, which is what the corpus
gives for inpatient pain an anti-inflammatory cannot touch, which needs no renal dose, and which
leaves the metoclopramide beside it doing the work it was already doing. The discharge plans, which
all send the patient home on ibuprofen, name the same drug instead, and the two charts with a
clopidogrel on them say why an anti-inflammatory is off the table. Where a sentence gives one
interval to the anti-emetic and the analgesic together, the replacement separates them rather than
moving the anti-emetic onto the wrong one.

What is deliberately left alone. Nine further visits order an NSAID beside a standing thinner and
keep it: eight post-stroke patients given oral ibuprofen for a dislocation, a fracture or an otitis
externa, which is a warning the corpus applies uniformly rather than a contradiction inside any one
record, and PT000274's topical diclofenac gel, which is not the same drug problem. Four more sit
above a creatinine band and are answered by their own records: PT000466's renal colic obtained "a
renal function panel ... to ensure safe NSAID use" and PT001454's says "renal function is
preserved", both being the indication where an NSAID is first choice; PT000135's creatinine of
245 umol/L is a lone figure between an 80, a 92 and an 85, so the fault there is the reading and not
the drug; PT000322's and PT001263's sit a few units over a paediatric band. Metformin is not
touched either: the one chart it was questioned on, PT000731, codes its cirrhosis compensated at
every visit and asserts the diabetes in three notes, and metformin is contraindicated only once a
cirrhosis decompensates.

Usage:
    python src/sampling/let_an_analgesic_answer_to_the_labs_at_its_own_visit.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
BY_VEIN = "intravenous"


class AnAnalgesicTheSameVisitForbids(NamedTuple):
    """One analgesic order, and the drug the same visit's own labs allow in its place.

    Attributes:
        mrn: Whose record.
        event_index: Which visit.
        was: The drug ordered.
        instead: The drug that answers to the labs.
        dosage: How much of it.
        dosage_unit: In what unit.
        frequency: How often.
        highlight: How the timeline should name it.
        because: What the same visit measured, for a reader and for the test to read back.
    """

    mrn: str
    event_index: int
    was: str
    instead: str
    dosage: float
    dosage_unit: str
    frequency: str
    highlight: str
    because: str


def _forbidden(mrn: str, event_index: int, because: str) -> AnAnalgesicTheSameVisitForbids:
    """One row of the roster, since the drug and its replacement are the same in all nine."""
    return AnAnalgesicTheSameVisitForbids(mrn, event_index, "ketorolac", "paracetamol", 1000.0,
                                          "mg", "every 6 hours",
                                          "paracetamol 1000 mg every 6 hours", because)


AN_ANALGESIC_THE_SAME_VISIT_FORBIDS = (
    _forbidden("PT000133", 11, "a creatinine reaching 116 umol/L and a standing clopidogrel"),
    _forbidden("PT000159", 19, "a creatinine of 170 umol/L, four days of vomiting and a standing "
                               "clopidogrel"),
    _forbidden("PT000204", 12, "the elevated creatinine its own narrative reports correcting"),
    _forbidden("PT000347", 2, "a creatinine of 143 umol/L"),
    _forbidden("PT000908", 1, "a creatinine of 230 umol/L at eighty-eight"),
    _forbidden("PT001272", 1, "a creatinine of 177 umol/L at seventy-four"),
    _forbidden("EV000001", 16, "a creatinine of 229 umol/L"),
    _forbidden("EV000468", 1, "a creatinine of 168 umol/L"),
    _forbidden("EV000468", 2, "a creatinine of 127 umol/L, four weeks after the same admission"),
)

# How the nine visits name the drug, in the order the replacements have to be made. The spans carry
# the corpus's narrow no-break space between a figure and its unit and its non-breaking hyphen
# inside a compound, written here as escapes so that they are visible. No replacement contains the
# span it replaces, which is what lets the pass run twice and change nothing the second time.
THE_SENTENCES_THAT_NAME_IT: Tuple[Tuple[str, str], ...] = (
    # First the two sentences that give one interval to the anti-emetic and the analgesic together.
    # Rewriting the interval alone would move the anti-emetic onto the analgesic's schedule.
    ("metoclopramide 10 mg and ketorolac 30 mg were administered every eight hours",
     "metoclopramide 10 mg was administered every eight hours and paracetamol 1 g every "
     "six hours"),
    ("metoclopramide 10 mg and ketorolac 30 mg every eight hours",
     "metoclopramide 10 mg every eight hours and paracetamol 1 g every six hours"),
    # Then each form that carries the drug's own interval, the longest first.
    ("ketorolac 30 mg intravenous every 8 h",
     "paracetamol 1 g intravenous every 6 h"),
    ("ketorolac 30 mg IV q8h", "paracetamol 1 g IV q6h"),
    ("ketorolac 30 mg q8h", "paracetamol 1 g q6h"),
    ("ketorolac 30 mg", "paracetamol 1 g"),
    # The same two forms with an ordinary space, because not every note uses the narrow one.
    ("ketorolac 30 mg q8h", "paracetamol 1 g q6h"),
    ("ketorolac 30 mg", "paracetamol 1 g"),
    ("Ketorolac", "Paracetamol"),
    ("ketorolac", "paracetamol"),
    # Then the oral anti-inflammatory every one of the nine discharge plans sends the patient home
    # on, which is the same contraindication a fortnight later.
    ("ibuprofen 400 mg PO", "paracetamol 1 g PO"),
    ("ibuprofen 400 mg", "paracetamol 1 g"),
    ("ibuprofen 400 mg", "paracetamol 1 g"),
    ("Ibuprofen", "Paracetamol"),
    ("ibuprofen", "paracetamol"),
    # And the class, where a note counts the days rather than naming a drug.
    ("limit NSAID use", "limit analgesic use"),
    ("limit NSAIDs to", "limit analgesics to"),
    ("anti‑emetic and NSAID treatment", "anti‑emetic and analgesic treatment"),
)

# A plan that merely omits an anti-inflammatory teaches a reader nothing, so the two charts that
# hold a standing clopidogrel say what it would meet. The others do not: their reason is the
# creatinine their own narrative already reports, and nine copies of one sentence would trade a
# drug error for a template.
AN_ANTIINFLAMMATORY_IS_OFF_THE_TABLE = (" Anti‑inflammatory painkillers should be avoided "
                                        "while {pronoun} is taking clopidogrel.")
THE_CLOPIDOGREL_IT_WOULD_MEET = {("PT000133", 11): "he", ("PT000159", 19): "she"}
THE_PLAN = "post_discharge_plan"


# Two narratives an earlier swap reached only half way. Both order paracetamol 1000 mg three
# times daily and both describe giving "paracetamol 30 mg q8h", which is the anti-inflammatory's
# dose under the new drug's name, and "paracetamol 400 mg", which is the oral one's. They are the
# only two doses in the corpus that no weight explains: every other figure the prose carries is
# either an adult gram or a child's milligrams per kilogram.
THE_DOSE_A_SWAP_LEFT_BEHIND: Dict[Tuple[str, int], Tuple[Tuple[str, str], ...]] = {
    ("PT000183", 11): (("paracetamol 30\u202fmg q8h", "paracetamol 1\u202fg q8h"),
                       ("paracetamol 400\u202fmg", "paracetamol 1\u202fg")),
    ("PT000993", 1): (("paracetamol 30\u202fmg q8h", "paracetamol 1\u202fg q8h"),
                      ("paracetamol 400\u202fmg", "paracetamol 1\u202fg")),
}


class AReadingItsOwnSeriesRefutes(NamedTuple):
    """One laboratory figure that every other reading of the same analyte contradicts.

    Attributes:
        mrn: Whose record.
        event_index: Which visit.
        metric: Which analyte.
        was: The figure the panel carries.
        instead: The figure its own series supports.
        because: What the rest of the series reads.
    """

    mrn: str
    event_index: int
    metric: str
    was: str
    instead: str
    because: str


# The reading that made PT000135's ibuprofen look like the fault it is not. His wrist is fixed
# under general anaesthesia with 50 mL of blood loss, and the panel taken the next morning reports
# a creatinine of 245 umol/L -- against the 80 measured on the same admission, the 83 and 83 of his
# two earlier visits, the 92 to 98 of the admission six weeks later and the 85 after that. No note
# of his mentions a kidney. One figure against six is the figure that moves.
A_READING_ITS_OWN_SERIES_REFUTES = (
    AReadingItsOwnSeriesRefutes("PT000135", 17, "Creatinine", "245 umol/L", "95 umol/L",
                                "an 80 on the same admission and a 92 to 98 six weeks later"),
)


def the_event_index_of(encounter: Dict[str, Any]) -> Any:
    """Which planned event an encounter is, however deeply its metadata is nested."""
    for holder in (encounter, encounter.get("note") or {}):
        index = (holder.get("metadata") or {}).get("event_index")
        if index is not None:
            return index
    return None


def the_order_for(forbidden: AnAnalgesicTheSameVisitForbids,
                  held: Dict[str, Any]) -> Dict[str, Any]:
    """The replacement order, keeping whatever the order it replaces already settled.

    Args:
        forbidden: The swap to make.
        held: The order as the visit holds it, whose route and duration are kept.

    Returns:
        The medication entry.
    """
    return {**held, "drug_name": forbidden.instead, "dosage": forbidden.dosage,
            "dosage_unit": forbidden.dosage_unit, "route": held.get("route") or BY_VEIN,
            "frequency": forbidden.frequency}


def the_order_replaced(encounter: Dict[str, Any],
                       forbidden: AnAnalgesicTheSameVisitForbids) -> bool:
    """Put the drug the labs allow in the place of the one they forbid, in place.

    Args:
        encounter: The visit, corrected in place.
        forbidden: The swap to make.

    Returns:
        Whether an order had to be replaced.
    """
    orders = encounter.get("medications") or []
    for position, held in enumerate(orders):
        if forbidden.was in str(held.get("drug_name", "")).lower():
            orders[position] = the_order_for(forbidden, held)
            return True
    return False


def _rewritten(written: str) -> str:
    """One string with every sentence that names the drug rewritten, in table order."""
    for was, instead in THE_SENTENCES_THAT_NAME_IT:
        written = written.replace(was, instead)
    return written


def restated(node: Any) -> int:
    """Rewrite every string under a node, in place, counting the sentences that moved.

    A visit names its analgesic in the note, in the nursing chart and in the discharge plan's own
    copy of the medication list, and a replacement that reaches only the note leaves the rest of
    the visit contradicting it.

    Args:
        node: Any part of the visit, whose strings are rewritten in place.

    Returns:
        How many strings were rewritten.
    """
    moved = 0
    pairs = node.items() if isinstance(node, dict) else enumerate(node)
    for key, value in list(pairs):
        if isinstance(value, str):
            node[key] = _rewritten(value)
            moved += node[key] != value
        elif isinstance(value, (dict, list)):
            moved += restated(value)
    return moved


def the_highlight_restated(patient: Dict[str, Any],
                           forbidden: AnAnalgesicTheSameVisitForbids) -> bool:
    """Name the replacement drug in the timeline's highlights for that visit, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        forbidden: The swap to make.

    Returns:
        Whether a highlight had to be rewritten.
    """
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") != forbidden.event_index:
            continue
        highlights = entry.setdefault("key_highlights", {}).setdefault("medication_highlights", [])
        for position, said in enumerate(highlights):
            if said.lower().startswith(forbidden.was):
                highlights[position] = forbidden.highlight
                return True
    return False


def the_interaction_named(encounter: Dict[str, Any],
                          forbidden: AnAnalgesicTheSameVisitForbids) -> bool:
    """Say in the discharge plan what an anti-inflammatory would meet, where one is standing.

    Args:
        encounter: The visit, corrected in place.
        forbidden: The swap being made.

    Returns:
        Whether the plan had to be added to.
    """
    pronoun = THE_CLOPIDOGREL_IT_WOULD_MEET.get((forbidden.mrn, forbidden.event_index))
    note = (encounter.get("note") or {}).get("note")
    if not pronoun or not isinstance(note, dict) or THE_PLAN not in note:
        return False
    said = AN_ANTIINFLAMMATORY_IS_OFF_THE_TABLE.format(pronoun=pronoun)
    if said in note[THE_PLAN]:
        return False
    note[THE_PLAN] = note[THE_PLAN] + said
    return True


def the_dose_restated(encounter: Dict[str, Any], said: Tuple[Tuple[str, str], ...]) -> int:
    """Give a drug name the dose its own order carries, wherever the note states another.

    Args:
        encounter: The visit, corrected in place.
        said: What each figure reads, and what its own order says it should.

    Returns:
        How many strings were rewritten.
    """
    note = (encounter.get("note") or {}).get("note")
    if not isinstance(note, dict):
        return 0
    moved = 0
    for field, written in note.items():
        if not isinstance(written, str):
            continue
        for was, instead in said:
            written = written.replace(was, instead)
        moved += written != note[field]
        note[field] = written
    return moved


def the_reading_restated(encounter: Dict[str, Any],
                         refuted: AReadingItsOwnSeriesRefutes) -> bool:
    """Put the figure a series supports in the place of the one it refutes, in place.

    Args:
        encounter: The visit, corrected in place.
        refuted: The reading to move.

    Returns:
        Whether a reading had to be moved.
    """
    moved = False
    for panel in encounter.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if metric.get("name") != refuted.metric or metric.get("observed_value") != refuted.was:
                continue
            metric["observed_value"] = refuted.instead
            metric["is_abnormal"] = False
            moved = True
    return moved


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Let every analgesic this patient was given answer to the labs beside it, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, corrected in place.

    Returns:
        How many of each repair was made.
    """
    counted: Dict[str, int] = {}

    def count(correction: str, how_many: int) -> None:
        if how_many:
            counted[correction] = counted.get(correction, 0) + how_many

    for forbidden in AN_ANALGESIC_THE_SAME_VISIT_FORBIDS:
        if forbidden.mrn != patient["mrn_no"]:
            continue
        for encounter in encounters:
            if the_event_index_of(encounter) != forbidden.event_index:
                continue
            count("an analgesic the same visit's labs forbid",
                  the_order_replaced(encounter, forbidden))
            count("a sentence naming it", restated(encounter))
            count("a plan saying what it would have met",
                  the_interaction_named(encounter, forbidden))
        count("a timeline highlight naming it", the_highlight_restated(patient, forbidden))
    for encounter in encounters:
        index = the_event_index_of(encounter)
        count("a dose the earlier swap left behind",
              the_dose_restated(encounter,
                                THE_DOSE_A_SWAP_LEFT_BEHIND.get((patient["mrn_no"], index), ())))
        for refuted in A_READING_ITS_OWN_SERIES_REFUTES:
            if (refuted.mrn, refuted.event_index) == (patient["mrn_no"], index):
                count("a reading its own series refutes",
                      the_reading_restated(encounter, refuted))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's analgesics answer to the labs at their own visits."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for correction, how_many in settled(patient, emr.get(patient["mrn_no"]) or []).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let every analgesic the corpus orders answer to the labs at its own visit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
