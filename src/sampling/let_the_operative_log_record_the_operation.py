"""Let a ward note's operative log say what was done in theatre, or say nothing at all.

An inpatient and an intensive-care note carry an `operative_log`, and the schema makes it
optional: `Optional[str] = Field(None)`, because most admissions involve no operation. Five
hundred and fifty-nine of them say so in four different ways. Five hundred and twenty-three hold
the *word* "None", twenty hold an empty string, four hold the word "null", and twelve hold the
nothing the schema means. A reader and a consumer see a field with content in it, and the content
is the word "None".

Twenty-one of those five hundred and fifty-nine describe an operation in their own prose while
their log denies one. Seventeen are a tracheostomy -- "Tracheostomy performed at 14:00",
"an emergency tracheostomy was performed at 18:00 when laryngeal spasm threatened the airway",
"performed under local anaesthetic" -- two are an emergency caesarean under spinal anaesthesia for
eclampsia, one is the first staged excision of a thirty per cent burn with a split-thickness
graft, and one is an open reduction and internal fixation of a forearm. Each log is written from
what that note already says: the procedure, the day, the hour and the anaesthetic where the note
gives them, and the finding or the outcome where it gives one. Nothing else is added.

One is left alone and reported. EV000217's burns note reads "Wound dressings were performed after
initial debridement", which records a dressing change and refers to a debridement without saying
it happened during this stay.

Everything else becomes the nothing the schema asks for, so that an operative log in this corpus
either records an operation or is absent. A surgical note is never touched: its log is the note.

Usage:
    python src/sampling/let_the_operative_log_record_the_operation.py [--dry-run]
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

# A note whose whole body is the operation. Its log is never emptied.
A_NOTE_THAT_IS_AN_OPERATION = "Surgical / Operative Procedure Note"
# What a log says when it is recording no operation, in every spelling the corpus uses for it.
IT_RECORDS_NO_OPERATION = frozenset({"", "none", "null", "nil", "n/a", "not applicable",
                                     "no operation", "no operative procedure", "not performed"})

# The operation a ward note describes in its own prose and does not record in its log. The
# patient, the visit and the log it should hold.
AS_THE_OPERATION_IS_LOGGED: Dict[str, Tuple[Tuple[int, str], ...]] = {
    "PT000016": ((13, "Day 2 – Tracheostomy performed at 14:00 during continued ventilatory "
                      "support."),),
    "PT000126": ((19, "Day 4 – Tracheostomy performed without complication, securing the "
                      "airway for prolonged ventilation."),),
    "PT000205": ((10, "Day 2 – First staged excision of necrotic tissue performed and a "
                      "split‑thickness skin graft applied to the left arm."),),
    "PT000288": ((22, "Day 3 – Tracheostomy performed at 01:30, the coagulopathy having been "
                      "corrected with vitamin K beforehand. Tolerated well."),),
    "PT000397": ((4, "Day 4 – Tracheostomy performed without complication, the coagulation "
                     "screen having improved to an INR of 1.6."),),
    "PT000563": ((1, "Day 2 \u2013 Tracheostomy, performed once the spasms had settled on "
                     "magnesium and diazepam."),),
    "PT000571": ((1, "Day 5 – Tracheostomy performed in the evening; spontaneous breathing "
                     "trials began the following day."),),
    "PT000597": ((1, "Day 2 – Tracheostomy performed at 08:00 once the coagulation "
                     "abnormality had been corrected; ventilation continued afterwards."),),
    "PT000599": ((1, "Day 5 – Tracheostomy performed, the INR having been corrected with "
                     "vitamin K."),),
    "PT000620": ((1, "Day 2 – Emergency caesarean section performed at 10:00 under spinal "
                     "anaesthesia, the magnesium infusion running intra‑operatively."),),
    "PT000783": ((1, "Day 3 – Tracheostomy performed at 10:00 to secure the airway for "
                     "continued ventilation."),),
    "PT000954": ((1, "Day 1 – Emergency tracheostomy performed at 18:00 when laryngeal spasm "
                     "threatened the airway."),),
    "PT001197": ((1, "Day 2 – Tracheostomy performed at 14:00 under continued "
                     "ICP‑directed care."),),
    # These two said back their own ward line almost word for word, which only became visible
    # once `let_a_note_break_its_lines_where_it_means_to` took the escaped newline that had been
    # glued to the front of that line. Each now records the operation: the indication the note
    # implies by ventilating the patient for days beforehand, and the wean the note reports after.
    "PT001271": ((1, "Day 6 – Tracheostomy sited for continued ventilatory support; the patient "
                     "was afterwards weaned from the ventilator and extubated to a tracheostomy "
                     "mask."),),
    "EV000068": ((5, "Day 3 – Tracheostomy sited under local anaesthetic for continued "
                     "ventilatory support; weaning from the ventilator followed on day 4."),),
    "EV000106": ((18, "Day 3 – Tracheostomy performed at 03:00, after which the intracranial "
                      "pressure fell to 15 mmHg."),),
    "EV000133": ((9, "Day 4 – Tracheostomy performed uneventfully, the INR having been "
                     "corrected to 1.4."),),
    "EV000229": ((12, "Day 3 – Tracheostomy performed at the bedside once the coagulation had "
                      "improved after plasma."),),
    "EV000357": ((1, "Day 2 – Emergency caesarean section performed under spinal anaesthesia; "
                     "the magnesium infusion ran for a further twenty‑four hours."),),
    "EV000430": ((1, "Radius and ulna fixed by open reduction and internal fixation under "
                     "regional anaesthesia; diclofenac and paracetamol given afterwards."),),
}


def it_records_no_operation(log: Any) -> bool:
    """Whether a log is recording that no operation took place.

    Args:
        log: The `operative_log` as the note holds it.

    Returns:
        `True` where the log is absent or says so in words.
    """
    return log is None or str(log).strip().lower() in IT_RECORDS_NO_OPERATION


def the_log_written_down_for(mrn: str, event: int) -> str:
    """The operation this pass holds a log for, where it holds one.

    Args:
        mrn: The patient's number.
        event: The visit's index.

    Returns:
        The log, or `""` where no operation is written down for that visit.
    """
    for at_event, log in AS_THE_OPERATION_IS_LOGGED.get(mrn, ()):
        if at_event == event:
            return log
    return ""


def the_note_settled(record: Tuple[str, List[Dict[str, Any]]], tally: Counter) -> int:
    """One patient's ward notes given the log their own prose supports, in place.

    Args:
        record: The patient's number and their visits, corrected in place.
        tally: What was corrected.

    Returns:
        How many logs changed.
    """
    mrn, encounters = record
    changed = 0
    for encounter in encounters:
        note = encounter.get("note") or {}
        body = note.get("note") or {}
        if note.get("note_type") == A_NOTE_THAT_IS_AN_OPERATION or "operative_log" not in body:
            continue
        written = the_log_written_down_for(mrn, encounter["metadata"]["event_index"])
        if written:
            if body["operative_log"] != written:
                body["operative_log"] = written
                tally["an operation the note describes and did not record"] += 1
                changed += 1
        elif it_records_no_operation(body["operative_log"]) and body["operative_log"] is not None:
            body["operative_log"] = None
            tally["a log saying no operation in a word rather than in nothing"] += 1
            changed += 1
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    path = DATA_DIR / COHORT_FILES[cohort]
    emr = read(path)
    tally: Counter = Counter()
    if sum(the_note_settled(record, tally) for record in emr.items()) and not dry_run:
        write(path, emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} logs corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
