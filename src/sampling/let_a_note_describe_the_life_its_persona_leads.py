"""
Gives the forty-two notes that name a trade their persona is not the life the persona leads.

A record states its patient's work twice: once as `occupation` and once in whatever its notes call
them. Forty-two notes call them something else, and the contradiction is flat -- a nurse at a
regional hospital introduced as "a 33-year-old male livestock trader", a bank customer service
officer as "a 21-year-old female tailor", a retired bank manager as "an 87-year-old software
engineer". Two of them, PT000845 and PT000977, were the pair round 28's review happened to sample.

The `occupation` field is what stays. It is what the session seeds were drawn against, what the
personas' briefs speak from and what `let_an_occupation_answer_to_the_schooling_it_needs` reads,
while the sentence is one clause of one note. So each note takes its own patient's trade.

The wording is per record rather than per rule, because an occupation does not drop into a sentence
unchanged. Three say the patient no longer works -- PT000747 and PT000917 are cared for by family,
PT001042 is out of school and helps at a family stall -- and there the trade comes out rather than
being replaced, because "a 70-year-old Guinean no-longer-working" is not a sentence. Eight carry a
"retired" the note had dropped, two a "semi-retired", and PT000211's persona names no profession at
all beyond a sheltered workshop. A single substitution carries across none of these.

What this does not touch: the seventy-one records whose schooling sits above the trade they work at,
and the forty-five subsistence farmers who live in towns. Those are the sampler drawing a schooling
independently of a life rather than a contradiction inside one record, and
`three-named-classes-that-are-distributions` prices them.

Usage:
    python src/sampling/let_a_note_describe_the_life_its_persona_leads.py [--dry-run]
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


class ATradeThePersonaIsNot(NamedTuple):
    """One note's trade, the life its persona leads, and what settles it.

    Attributes:
        mrn: Whose record.
        event_index: Which visit.
        was: The trade the note gives, as a span of its own prose.
        instead: The life the persona leads, phrased to sit where the trade did.
        because: What the persona records.
    """

    mrn: str
    event_index: int
    was: str
    instead: str
    because: str


A_TRADE_THE_PERSONA_IS_NOT: Tuple[ATradeThePersonaIsNot, ...] = (
    ATradeThePersonaIsNot("PT000211", 22, 'retired teacher', 'man retired from a sheltered workshop',
                          'his persona retired from a sheltered workshop and names no profession'),
    ATradeThePersonaIsNot("PT000266", 12, 'Works as a clerk', 'Works as a financial analyst',
                          'he is a financial analyst'),
    ATradeThePersonaIsNot("PT000328", 4, 'works as a clerk', 'works as a freelance graphic designer',
                          'he designs graphics freelance'),
    ATradeThePersonaIsNot("PT000360", 1, 'working as a sales clerk', 'working as an IT consultant',
                          'he consults on IT'),
    ATradeThePersonaIsNot("PT000409", 6, 'employed as an accountant', 'employed as a civil servant',
                          'he is a civil servant'),
    ATradeThePersonaIsNot("PT000482", 1, 'Works as a mechanic', 'Works as a civil servant',
                          'he is a civil servant'),
    ATradeThePersonaIsNot("PT000517", 1, 'Guinean farmer', 'Guinean shop owner',
                          'he owns a small shop'),
    ATradeThePersonaIsNot("PT000532", 1, 'male livestock trader', 'male nurse',
                          'he nurses at a regional hospital'),
    ATradeThePersonaIsNot("PT000627", 1, 'nurse who is currently pregnant', 'petty trader who is currently pregnant',
                          'she trades foodstuffs'),
    ATradeThePersonaIsNot("PT000630", 1, 'Ghanaian market trader', 'Ghanaian construction worker',
                          'she lays brick on construction'),
    ATradeThePersonaIsNot("PT000747", 1, 'Guinean farmer', 'Guinean woman',
                          'she no longer works and is cared for by her family'),
    ATradeThePersonaIsNot("PT000789", 1, 'Rwandan farmer', 'Rwandan primary school teacher',
                          'she teaches in a primary school'),
    ATradeThePersonaIsNot("PT000801", 1, 'female trader', 'female coffee farmer',
                          'she farms coffee'),
    ATradeThePersonaIsNot("PT000810", 1, 'old nurse', 'old freelance graphic designer',
                          'she designs graphics freelance'),
    ATradeThePersonaIsNot("PT000842", 1, 'female civil engineer', 'female nurse aide',
                          'she is a nurse aide'),
    ATradeThePersonaIsNot("PT000843", 1, 'civil engineer', 'retired bank manager',
                          'she managed a bank and has retired'),
    ATradeThePersonaIsNot("PT000862", 1, 'female tailor', 'female bank customer service officer',
                          'she serves customers at a bank'),
    ATradeThePersonaIsNot("PT000863", 2, 'female tailor from Aba', 'female fashion designer from Aba',
                          'she designs fashion'),
    ATradeThePersonaIsNot("PT000892", 1, 'software engineer', 'retired bank manager',
                          'she managed a bank and has retired'),
    ATradeThePersonaIsNot("PT000897", 1, 'female taxi driver', 'female subsistence farmer',
                          'she farms for subsistence, semi-retired'),
    ATradeThePersonaIsNot("PT000917", 1, 'Guinean market trader', 'Guinean man',
                          'he no longer works and is cared for by his family'),
    ATradeThePersonaIsNot("PT000937", 1, 'pregnant pharmacist', 'civil servant',
                          'she is a civil servant, and the pregnancy the note claimed beside the '
                          'trade is one her record denies, so it came out with it'),
    ATradeThePersonaIsNot("PT000958", 1, 'civil engineer', 'retired transport company manager',
                          'he managed a transport company and has retired'),
    ATradeThePersonaIsNot("PT000994", 1, 'Ghanaian market trader', 'Ghanaian retired nurse',
                          'he nursed and has retired'),
    ATradeThePersonaIsNot("PT001042", 1, 'Nigerian petty trader', 'Nigerian who helps at a family stall',
                          'she is out of school and helps at the family stall'),
    ATradeThePersonaIsNot("PT001103", 1, 'retired trader', 'content writer',
                          'he writes content'),
    ATradeThePersonaIsNot("PT001121", 1, 'retired nurse', 'tailor',
                          'he tailors'),
    ATradeThePersonaIsNot("PT001125", 1, 'motorbike taxi driver', 'semi-retired subsistence farmer',
                          'he farms for subsistence, semi-retired'),
    ATradeThePersonaIsNot("PT001224", 1, 'primary school teacher', 'retired transport company manager',
                          'he managed a transport company and has retired'),
    ATradeThePersonaIsNot("PT001261", 1, 'male security guard', 'male retired subsistence farmer',
                          'he farmed for subsistence and has retired'),
    ATradeThePersonaIsNot("PT001265", 1, 'market trader', 'hairdresser',
                          'she dresses hair'),
    ATradeThePersonaIsNot("PT001268", 1, 'female taxi driver', 'female retired farmer',
                          'she farmed and has retired'),
    ATradeThePersonaIsNot("PT001272", 1, 'bank clerk', 'semi-retired subsistence farmer',
                          'he farms for subsistence, semi-retired'),
    ATradeThePersonaIsNot("PT001296", 1, 'nurse aide', 'law student',
                          'she studies law at university'),
    ATradeThePersonaIsNot("PT001339", 1, 'pregnant accountant', 'pregnant fisherwoman',
                          'she fishes'),
    ATradeThePersonaIsNot("PT001357", 1, 'male apprentice tailor', 'male retired transport company manager',
                          'he managed a transport company and has retired'),
    ATradeThePersonaIsNot("PT001410", 1, 'pregnant market trader', 'pregnant nurse aide',
                          'she is a nurse aide'),
    ATradeThePersonaIsNot("EV000364", 1, 'primary school teacher', 'bank officer',
                          'she is a bank officer'),
    ATradeThePersonaIsNot("EV000372", 1, 'old fisherman', 'old business consultant',
                          'he consults on business'),
    ATradeThePersonaIsNot("EV000387", 4, 'retired teacher', 'retired civil servant',
                          'he was a civil servant and has retired'),
    ATradeThePersonaIsNot("EV000422", 1, 'female fisherman', 'female security guard',
                          'she guards'),
    ATradeThePersonaIsNot("EV000438", 1, 'Kenyan fisherman', 'Kenyan fishmonger',
                          'he mongers fish rather than catching it'),
)


def the_event_index_of(encounter: Dict[str, Any]) -> Any:
    """Which planned event an encounter is, however deeply its metadata is nested."""
    for holder in (encounter, encounter.get("note") or {}):
        index = (holder.get("metadata") or {}).get("event_index")
        if index is not None:
            return index
    return None


def the_trade_settled(encounter: Dict[str, Any], row: ATradeThePersonaIsNot) -> int:
    """Put the persona's own life where the note gave it another, in place.

    Args:
        encounter: The visit, corrected in place.
        row: The trade to move.

    Returns:
        How many fields were rewritten.
    """
    note = (encounter.get("note") or {}).get("note")
    if not isinstance(note, dict):
        return 0
    moved = 0
    for field, written in note.items():
        if isinstance(written, str) and row.was in written:
            note[field] = written.replace(row.was, row.instead)
            moved += 1
    return moved


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Let one patient's notes describe the life their persona leads, in place.

    Args:
        patient: The patient, read but not changed.
        encounters: Their visits, corrected in place.

    Returns:
        How many sentences moved.
    """
    moved = 0
    for encounter in encounters:
        index = the_event_index_of(encounter)
        for row in A_TRADE_THE_PERSONA_IS_NOT:
            if (row.mrn, row.event_index) == (patient["mrn_no"], index):
                moved += the_trade_settled(encounter, row)
    return {"a trade its persona is not": moved} if moved else {}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's borrowed trades."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for name, how_many in settled(patient, emr.get(patient["mrn_no"]) or []).items():
            counted[name] = counted.get(name, 0) + how_many
    if counted and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let every note describe the life the persona beside it leads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
