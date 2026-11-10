"""Bring the prose of a withdrawn oral NSAID onto the order the visit actually holds.

`let_the_prescription_suit_the_body_it_is_for` takes an oral NSAID out of every record staging a
failing kidney and puts paracetamol in its place. The orders were rewritten; the sentences were
only renamed. So forty-three visits now describe **a paracetamol at 400 mg**, which is ibuprofen's
tablet and a strength paracetamol is not made in anywhere, and two describe **75 mg
intramuscularly then 50 mg three times daily for five days**, which is the diclofenac regimen for
renal colic written out in full. The order list beside each of them holds paracetamol at 500 or
1000 mg and nothing else, so the prose is the only thing still naming the drug that was removed.

The record gives itself away in what it kept around the figure:

    "paracetamol 400 mg orally every six hours ..., not exceeding 1,200 mg in 24 hours"
    "paracetamol 400 mg orally three times daily for 10 days to reduce local inflammation"
    "paracetamol 400 mg three times daily for inflammatory flares"
    "paracetamol 400 mg PO q8h PRN if NSAID-tolerated"
    "a single intramuscular dose of paracetamol 75 mg"

1,200 mg a day is ibuprofen's over-the-counter ceiling, not paracetamol's four grams. Paracetamol
is an analgesic and an antipyretic and is not an anti-inflammatory, so it has no inflammatory
flare to treat. It has no intramuscular form: it is a tablet, a syrup and a suppository.

The order is the authority and the sentence is the restatement, so each sentence is brought onto
the order its own visit holds. Where the stranded figure is the visit's only analgesia line, the
line reads that order. Where it is a second item beside a line the order list already matches,
the item comes out, because the drug it named is no longer in the record to describe -- and a
numbered or lettered list is renumbered rather than left with a hole in it. Two sentences that
ordered a lab "to confirm suitability for NSAID therapy" or set a review "after the initial 5-day
NSAID course" lose the course they were counting from.

What is left alone. A child's paracetamol is dosed by weight, so 50, 75, 200 and 400 mg are all
ordinary there: two hundred and sixty-one orders carry a strength no adult formulation holds and
every one of them is 15 mg/kg of a body under sixteen. PT000352 e6 and PT000373 e13 cap a real
ibuprofen at 1.2 g, which is its own ceiling correctly stated. The topical half of the same
substitution belongs to `let_a_topical_anti_inflammatory_keep_its_route`.

Usage:
    python src/sampling/let_a_paracetamol_read_at_its_own_strength.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# The corpus writes a narrow no-break space between a figure and its unit and a non-breaking
# hyphen inside a range, so a pattern over its prose has to allow both.
A_GAP = r"[\s  ]*"
THE_DRUG = r"(?:paracetamol|Paracetamol|acetaminophen|Acetaminophen)"
# A strength no paracetamol formulation is made in, which is where another drug's tablet shows
# through. Read only on an adult, because a child's dose is 15 mg of it per kilogram.
AN_NSAID_TABLET_MG = (400, 75, 50)
A_STRENGTH_NO_TABLET_HOLDS = re.compile(
    THE_DRUG + A_GAP + r"(?:" + "|".join(str(dose) for dose in AN_NSAID_TABLET_MG) + r")"
    + A_GAP + r"mg")
# The youngest body whose paracetamol is dosed as a tablet rather than by weight.
AN_ADULT_FROM = 16

# Every name this pass reports a rewrite under. A cohort is written out only when one of these
# counted, so a repair added outside this tuple would be made and then thrown away.
AS_A_REWRITE_IS_REPORTED = ("a passage read at the strength its own order gives",
                            "a stranded second analgesic cut from its list",
                            "a lab or a review no longer counting from a withdrawn course")

# Where the stranded figure is the visit's only analgesia line, the line reads the order the visit
# holds: record, visit, field, the passage as it stands, and as it should read.
AS_THE_STRENGTH_IS_READ: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("PT000013", 4, "plan",
     "paracetamol 400 mg orally every six hours as needed for pain or fever, not exceeding "
     "1,200 mg in 24 hours",
     "paracetamol 1000 mg orally three times daily as needed for pain or fever, not exceeding "
     "3 g in 24 hours"),
    ("PT000028", 3, "plan",
     "She received a single intramuscular dose of paracetamol 75 mg for acute pain followed by "
     "oral paracetamol 50 mg three times daily for five days",
     "She received oral paracetamol 1000 mg three times daily as needed for acute pain"),
    ("PT000175", 10, "plan",
     "paracetamol 400 mg orally three times daily for 10 days (adherence verified)",
     "paracetamol 1000 mg orally three times daily as needed (adherence verified)"),
    ("PT000175", 17, "plan",
     "I prescribed paracetamol 400 mg orally three times daily for ten days to reduce local "
     "inflammation",
     "I prescribed paracetamol 1000 mg orally three times daily as needed for the pain"),
    ("PT000175", 18, "plan",
     "paracetamol 400 mg oral three times daily for 10 days",
     "paracetamol 1000 mg oral three times daily as needed"),
    ("PT000192", 17, "plan",
     "He will take paracetamol 400 mg orally three times daily for five days for pain relief",
     "He will take paracetamol 1000 mg orally three times daily as needed for pain relief"),
    ("PT000288", 15, "plan",
     "Medication: paracetamol 400 mg oral three times daily for 5 days, taken with food to "
     "protect the gastric mucosa",
     "Medication: paracetamol 1000 mg oral three times daily as needed"),
    ("PT000321", 15, "plan",
     "- paracetamol 75 mg IM now, followed by oral 50 mg three times daily for 5 days for "
     "analgesia",
     "- oral paracetamol 1000 mg three times daily as needed for analgesia"),
    ("PT000399", 2, "plan",
     "We will maintain paracetamol 400 mg orally three times daily as needed for pain and will "
     "substitute paracetamol 500 mg orally every six hours if the NSAID is contraindicated or "
     "for milder episodes",
     "We will maintain paracetamol 500 mg orally every six hours as needed for pain, and for "
     "milder episodes as required"),
    ("PT000467", 1, "plan",
     "oral paracetamol 400 mg q6h PRN",
     "oral paracetamol 1000 mg three times daily PRN"),
    ("EV000018", 5, "plan",
     "Medication: paracetamol 400 mg orally three times daily for 7 days, taken with food; advise "
     "to monitor for gastrointestinal discomfort",
     "Medication: paracetamol 1000 mg orally three times daily as needed"),
    ("EV000018", 9, "plan",
     "Analgesic: paracetamol 400 mg oral three times daily for 7 days, as previously prescribed",
     "Analgesic: paracetamol 1000 mg oral three times daily as needed, as previously prescribed"),
    ("EV000215", 4, "plan",
     "I prescribed paracetamol 400 mg orally three times daily for a five‑day course at the "
     "onset of a headache",
     "I prescribed paracetamol 1000 mg orally three times daily as needed at the onset of a "
     "headache"),
    ("EV000215", 9, "plan",
     "paracetamol 400 mg PO three times daily for 5 days (both adherence verified)",
     "paracetamol 1000 mg PO three times daily as needed (both adherence verified)"),
    ("EV000215", 10, "plan",
     "paracetamol 400 mg PO three times daily for 5 days",
     "paracetamol 1000 mg PO three times daily as needed"),
)

# Where the stranded figure is a second item beside one the order list already matches, the item
# comes out. A numbered or lettered list is renumbered in the same edit.
AS_THE_STRANDED_ITEM_IS_CUT: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("PT000112", 1, "plan",
     "paracetamol 400 mg orally three times daily for five days and paracetamol 1000 mg "
     "orally as needed for two weeks were prescribed",
     "paracetamol 1000 mg orally as needed for two weeks was prescribed"),
    ("PT000134", 6, "plan",
     " • paracetamol 400 mg orally three times daily for 7 days for anti‑inflammatory "
     "effect, pending confirmation that dengue is excluded (already done).",
     ""),
    ("PT000146", 9, "plan",
     ", and paracetamol 400 mg three times daily for inflammatory flares provided renal function "
     "remains stable",
     ""),
    ("PT000146", 10, "plan",
     ", add paracetamol 400 mg PO q8h with food PRN,",
     ","),
    ("PT000227", 1, "plan",
     "\n - paracetamol 400 mg PO q8h with food for inflammation/pain.",
     ""),
    ("PT000227", 6, "plan",
     "Analgesia: paracetamol 400 mg PO TID with food PRN for moderate pain; paracetamol 500 mg "
     "PO q6h PRN, maximum 3 g/day;",
     "Analgesia: paracetamol 500 mg PO q6h PRN, maximum 3 g/day;"),
    ("PT000227", 7, "plan",
     " paracetamol 400 mg will be added three times daily with food for five days, provided "
     "renal function remains adequate.",
     ""),
    ("PT000227", 24, "plan",
     "; paracetamol 400 mg PO q8h PRN if NSAID‑tolerated and needed for breakthrough knee "
     "pain",
     ""),
    ("PT000314", 6, "plan",
     ", paracetamol 400 mg PO q8 h PRN (max 3 days),",
     ","),
    ("PT000314", 11, "plan",
     "Analgesia: paracetamol 400 mg PO q6h PRN or paracetamol 500 mg PO q6h PRN for "
     "breakthrough pain",
     "Analgesia: paracetamol 500 mg PO q6h PRN for breakthrough pain"),
    ("PT000314", 23, "plan",
     "3. Add paracetamol 400 mg PO three times daily with food for 7 days to control the flare; "
     "advise to stop if gastric upset or renal symptoms develop.\n"
     "4. Initiate diclofenac 1% gel applied to the right knee twice daily for 2 weeks.\n"
     "5. Counsel on activity modification, consistent use of walking stick, heat/cold therapy "
     "and weight‑loss strategies (dietary advice, low‑impact exercise).\n"
     "6. Order CBC, ESR and renal function tests to monitor safety of NSAID therapy; review "
     "results at the next visit.\n"
     "7. No repeat knee X‑ray today unless swelling worsens or new trauma occurs.\n"
     "8. Follow‑up in 4 weeks or sooner if pain worsens or new symptoms develop.",
     "3. Initiate diclofenac 1% gel applied to the right knee twice daily for 2 weeks.\n"
     "4. Counsel on activity modification, consistent use of walking stick, heat/cold therapy "
     "and weight‑loss strategies (dietary advice, low‑impact exercise).\n"
     "5. Order CBC, ESR and renal function tests to monitor safety of NSAID therapy; review "
     "results at the next visit.\n"
     "6. No repeat knee X‑ray today unless swelling worsens or new trauma occurs.\n"
     "7. Follow‑up in 4 weeks or sooner if pain worsens or new symptoms develop."),
    ("PT000314", 26, "plan",
     "paracetamol 500 mg PO and paracetamol 400 mg PO (max 1200 mg/day)",
     "paracetamol 500 mg PO (max 3 g/day)"),
    ("PT000314", 28, "plan",
     "; paracetamol 400 mg PO PRN with food for occasional back pain flare",
     ""),
    ("PT000372", 2, "plan",
     " and paracetamol 400 mg orally three times daily for five days",
     ""),
    ("PT000372", 3, "plan",
     "2. paracetamol 400 mg orally three times daily for 5 days.\n"
     "3. Encourage on‑demand feeding 8–12 times daily; use reverse‑pressure softening and "
     "gentle hand expression before each latch to soften the areolae.\n"
     "4. Apply cool compresses (clean cloth with cool water) between feeds; discontinue the "
     "herbal compress.\n"
     "5. Review by lactation counsellor within 48 hours for technique reinforcement.\n"
     "6. Advise the patient to return immediately if fever develops, a red painful area appears, "
     "the infant cannot latch, or urine output declines.",
     "2. Encourage on‑demand feeding 8–12 times daily; use reverse‑pressure softening and "
     "gentle hand expression before each latch to soften the areolae.\n"
     "3. Apply cool compresses (clean cloth with cool water) between feeds; discontinue the "
     "herbal compress.\n"
     "4. Review by lactation counsellor within 48 hours for technique reinforcement.\n"
     "5. Advise the patient to return immediately if fever develops, a red painful area appears, "
     "the infant cannot latch, or urine output declines."),
    ("PT000372", 4, "plan",
     "2. paracetamol 400 mg orally three times daily for 5 days. 3. Encourage feeding on "
     "demand (8–12 feeds/24 h).",
     "2. Encourage feeding on demand (8–12 feeds/24 h)."),
    ("PT000372", 4, "plan",
     "4. Refer to lactation counsellor for review within 48 hours and reinforcement of "
     "positioning techniques. 5. Educate patient on red‑flag symptoms:",
     "3. Refer to lactation counsellor for review within 48 hours and reinforcement of "
     "positioning techniques. 4. Educate patient on red‑flag symptoms:"),
    ("PT000372", 4, "plan",
     "6. Schedule routine antenatal review in 2 weeks",
     "5. Schedule routine antenatal review in 2 weeks"),
    ("PT000399", 1, "plan",
     "\n • paracetamol 400 mg PO TID for 5 days, take with food.",
     ""),
    ("PT000399", 5, "plan",
     ", paracetamol 400 mg PO q8h with food PRN,",
     ","),
    ("PT000399", 7, "plan",
     "   - paracetamol 400 mg PO PRN for pain.\n",
     ""),
    ("PT000399", 10, "plan",
     "; add paracetamol 400 mg PO TID PRN if no contraindications",
     ""),
    ("PT000399", 17, "plan",
     "\n• paracetamol 400 mg PO q8h PRN with food if NSAID needed.",
     ""),
    ("PT000399", 23, "plan",
     ", paracetamol 400 mg every eight hours as needed and amitriptyline",
     " and amitriptyline"),
    ("PT000399", 25, "plan",
     " and paracetamol 400 mg PO q8h PRN if NSAID not contraindicated",
     ""),
    ("PT000417", 8, "plan",
     "   b. paracetamol 400 mg PO PRN for additional pain or inflammation, taken with food.\n"
     "   c. Apply ice to the bruised area 15‑20 minutes, three times daily for the first "
     "48 hours.\n"
     "   d. Encourage gentle mobilisation; avoid heavy lifting or twisting for 5‑7 days.\n"
     "   e. Review in 1 week for reassessment.",
     "   b. Apply ice to the bruised area 15‑20 minutes, three times daily for the first "
     "48 hours.\n"
     "   c. Encourage gentle mobilisation; avoid heavy lifting or twisting for 5‑7 days.\n"
     "   d. Review in 1 week for reassessment."),
    ("PT000450", 1, "plan",
     "   - paracetamol 400 mg orally three times daily for 5 days (as prescribed), with "
     "advice to take with food.\n"
     "   - Consider adding paracetamol for breakthrough pain if needed.",
     "   - paracetamol 1000 mg orally three times daily as needed (as prescribed), with advice "
     "to take with food."),
    ("PT000467", 3, "plan",
     " • paracetamol 400 mg PO q6h PRN (max 1200 mg/24h).\n",
     ""),
    ("EV000008", 2, "plan",
     "paracetamol 400 mg PO three times daily for 5 days and paracetamol 1000 mg PO as "
     "needed for up to 2 weeks",
     "paracetamol 1000 mg PO as needed for up to 2 weeks"),
    ("EV000011", 1, "plan",
     "   a. paracetamol 400 mg PO three times daily for 5 days (review renal function if "
     "symptoms persist). \n"
     "   b. Paracetamol 1000 mg PO as needed for pain, up to 2 weeks. \n"
     "   c. Refer to physiotherapy for graded core‑strengthening and flexibility programme; "
     "advise staying active within pain limits. \n"
     "   d. Ergonomic counselling",
     "   a. Paracetamol 1000 mg PO as needed for pain, up to 2 weeks. \n"
     "   b. Refer to physiotherapy for graded core‑strengthening and flexibility programme; "
     "advise staying active within pain limits. \n"
     "   c. Ergonomic counselling"),
)

# A sentence claiming, justifying or counting from a course that is no longer in the record. The
# cautions are left standing -- "use NSAIDs sparingly", "limit NSAID use to short courses", "review
# safe use of NSAIDs" -- because each is true of a patient whether or not one is prescribed today,
# and so are the two visits that order a lab "to monitor safety of NSAID therapy", which now have
# a topical one to monitor.
AS_A_WITHDRAWN_COURSE_IS_UNCOUNTED: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("PT000134", 6, "assessment",
     "No evidence of dengue; NSAIDs are therefore appropriate.",
     "No evidence of dengue."),
    ("PT000146", 10, "assessment",
     "The flare is likely biomechanical; NSAID and muscle relaxant added for better symptom "
     "control.",
     "The flare is likely biomechanical; the paracetamol dose was increased and an adjuvant "
     "analgesic added for better symptom control."),
    ("PT000146", 10, "plan",
     "haematologic status before regular NSAID use",
     "haematologic status before regular analgesic use"),
    ("PT000321", 15, "assessment",
     "Renal function within normal limits, making NSAID use acceptable.",
     "Renal function within normal limits."),
    ("PT000321", 15, "plan",
     "Electrolytes and renal function panel – baseline before NSAID and to monitor for "
     "obstruction.",
     "Electrolytes and renal function panel – baseline and to monitor for obstruction."),
    ("PT000227", 7, "plan",
     "A repeat full blood count and basic metabolic panel were ordered to confirm suitability "
     "for NSAID therapy.",
     "A repeat full blood count and basic metabolic panel were ordered to monitor his renal "
     "function."),
    ("PT000450", 1, "plan",
     "if pain limits participation in physiotherapy after the initial 5‑day NSAID course",
     "if pain limits participation in physiotherapy after the first week of analgesia"),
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
    """Put one passage of one visit onto the reading its own orders give, in place.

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
    # A row that cuts a clause leaves nothing to look for, so its settled state is read from the
    # field instead: the stranded strength the clause carried is gone from all of it.
    if not instead and passages and not any(
            A_STRENGTH_NO_TABLET_HOLDS.search(container[key]) for container, key in passages):
        return 0
    index = encounter["metadata"].get("event_index")
    msg = f"{field} of event {index} reads neither {written!r} nor {instead!r}"
    raise ValueError(msg)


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
    """Bring one record's analgesia prose onto the orders it holds, in place.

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
        for roster, name in ((AS_THE_STRENGTH_IS_READ, AS_A_REWRITE_IS_REPORTED[0]),
                             (AS_THE_STRANDED_ITEM_IS_CUT, AS_A_REWRITE_IS_REPORTED[1]),
                             (AS_A_WITHDRAWN_COURSE_IS_UNCOUNTED, AS_A_REWRITE_IS_REPORTED[2])):
            for row in the_rows_of(roster, mrn, encounter):
                count(name, the_passage_settled(encounter, *row))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Bring one cohort's analgesia prose onto the orders it holds."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for name, how_many in settled(patient, emr.get(patient["mrn_no"]) or []).items():
            counted[name] = counted.get(name, 0) + how_many
    if any(counted.get(name) for name in AS_A_REWRITE_IS_REPORTED) and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let every paracetamol in the prose read at the strength its own order gives."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
