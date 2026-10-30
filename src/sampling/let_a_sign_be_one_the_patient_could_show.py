"""Let a recorded sign be one the patient's own body could show.

The `Severe Pneumonia with Respiratory Distress` template in `encounter_templates/respiratory_tb_hiv`
is written for a child. Its examination line reads "severe respiratory distress with nasal flaring,
grunting and subcostal recession, central cyanosis", its plan offers "nasogastric feeds if unable to
feed", and its safety net warns of "poor feeding". The template was given to adults, and three of
its paediatric phrases came with it.

**An expiratory grunt.** Eight adult examinations record grunting, in patients from nineteen to
seventy-four. A grunt is a partial glottic closure an infant makes to hold end-expiratory pressure
open; it is not a sign an adult chest produces, and no adult examination elsewhere in the corpus
reaches for it except through this template. The word goes from each of the eight, and the rest of
the finding stays -- the nasal flaring, the recession, the cyanosis and the bronchial breathing are
all still there, so nothing new is claimed and nothing true is lost.

**Nasogastric feeds if unable to feed.** Three plans carry the template's clause verbatim. An adult
who cannot swallow is fed by tube too, so the care is right and the wording is a child's: each reads
"nasogastric feeding if unable to swallow safely".

**Inability to feed.** Four adult return precautions warn of it, and the corpus already writes the
adult version of the same warning twice over, in two other adult pertussis records: "is unable to
maintain oral intake" and "is unable to maintain adequate nutrition". The four take the first of
those.

Measured and left alone, because the corpus's own usage denies the fault:

* **Subcostal and intercostal recession, and chest indrawing.** Seventeen of the twenty "recession"
  mentions are in adults against three in children, and an adult in severe distress does draw in
  below the ribs; the word is this corpus's, not a leak. "Indrawing" is the other way round, 48 in
  children against 7 in adults, but each of those seven is a measles pneumonia whose other findings
  -- mouth ulcers preventing drinking, keratitis with corneal clouding -- are the illness and not an
  age.
* **Nasal flaring**, 19 in adults against 5 in children, which is a recognised sign of increased work
  of breathing at any age.
* **Apnoea in adult pertussis.** Four adult return precautions warn of apnoeic spells, and a
  paroxysm that ends in a cyanotic pause is what adult whooping cough does; two of the four already
  say "unable to maintain oral intake" beside it, so the apnoea is the half that was right.
* **"Inability to feed herself"**, which is PT000897 reporting that she cannot get food to her own
  mouth, and is correct for a woman of sixty-two.

Usage:
    python src/sampling/let_a_sign_be_one_the_patient_could_show.py [--dry-run]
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
# The adult wording the corpus already uses for the same warning, in PT000088 and PT000222.
AS_AN_ADULT_IS_WARNED = "inability to maintain oral intake"


class AsTheFindingReads(NamedTuple):
    """One passage of a note, and the two readings of the sign it records."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


# Eight adult examinations recording an infant's expiratory grunt.
AS_THE_CHEST_IS_EXAMINED: Dict[str, Tuple[AsTheFindingReads, ...]] = {
    "train": (
        AsTheFindingReads("PT000276", 14, "daily_notes",
                          "Nasal flaring, grunting and subcostal recession noted.",
                          "Nasal flaring and subcostal recession noted."),
        AsTheFindingReads("PT000261", 21, "daily_notes",
                          "nasal flaring, grunting, subcostal recession, central cyanosis",
                          "nasal flaring, subcostal recession, central cyanosis"),
        AsTheFindingReads("PT000897", 1, "objective",
                          "nasal flaring, grunting, subcostal recession and central cyanosis",
                          "nasal flaring, subcostal recession and central cyanosis"),
        AsTheFindingReads("PT001086", 1, "objective",
                          "nasal flaring, grunting, subcostal recession, central cyanosis",
                          "nasal flaring, subcostal recession, central cyanosis"),
        AsTheFindingReads("PT000465", 16, "daily_notes",
                          "nasal flaring, grunting, subcostal recession, central cyanosis",
                          "nasal flaring, subcostal recession, central cyanosis"),
        AsTheFindingReads("PT000055", 10, "objective",
                          "nasal flaring, grunting, subcostal retractions and central cyanosis",
                          "nasal flaring, subcostal retractions and central cyanosis"),
        AsTheFindingReads("PT001185", 1, "daily_notes",
                          "marked nasal flaring, grunting and sub‑costal recession",
                          "marked nasal flaring and sub‑costal recession"),
    ),
    "eval": (
        AsTheFindingReads("EV000107", 12, "daily_notes",
                          "nasal flaring, grunting, subcostal recession and central cyanosis",
                          "nasal flaring, subcostal recession and central cyanosis"),
    ),
}

# Three adult plans offering the template's paediatric feeding clause.
AS_THE_FEEDING_IS_PLANNED: Dict[str, Tuple[AsTheFindingReads, ...]] = {
    "train": (
        AsTheFindingReads("PT000276", 14, "reason",
                          "nasogastric feeds if unable to feed",
                          "nasogastric feeding if unable to swallow safely"),
        AsTheFindingReads("PT000465", 16, "reason",
                          "nasogastric feeds if unable to feed",
                          "nasogastric feeding if unable to swallow safely"),
        AsTheFindingReads("PT001185", 1, "reason",
                          "nasogastric feeds if unable to feed",
                          "nasogastric feeding if unable to swallow safely"),
    ),
    "eval": (),
}

# Four adult return precautions written in a child's words.
AS_THE_PATIENT_IS_WARNED: Dict[str, Tuple[AsTheFindingReads, ...]] = {
    "train": (
        AsTheFindingReads("PT000096", 13, "plan",
                          "cyanosis, inability to feed, or worsening cough",
                          f"cyanosis, {AS_AN_ADULT_IS_WARNED}, or worsening cough"),
        AsTheFindingReads("PT000243", 9, "plan",
                          "pain on swallowing, inability to feed, or persistence of thrush",
                          f"pain on swallowing, {AS_AN_ADULT_IS_WARNED}, or persistence of thrush"),
        AsTheFindingReads("PT000034", 25, "post_discharge_plan",
                          "cyanosis, inability to feed, persistent vomiting",
                          f"cyanosis, {AS_AN_ADULT_IS_WARNED}, persistent vomiting"),
    ),
    "eval": (
        AsTheFindingReads("EV000150", 2, "post_discharge_plan",
                          "cyanosis during coughing, or inability to feed develop",
                          f"cyanosis during coughing, or {AS_AN_ADULT_IS_WARNED} develop"),
    ),
}


def the_visit_at(encounters: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with.

    Args:
        encounters: The patient's visits.
        at: The event index.

    Returns:
        The visit, or `None` where the chart does not hold it.
    """
    return next((event for event in encounters or ()
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def read_for_an_adult(note: Dict[str, Any], row: AsTheFindingReads) -> bool:
    """Write one passage in the words an adult's examination uses, in place.

    Args:
        note: The body of the visit's note, rewritten in place.
        row: The field and the two readings of it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: Where the passage holds neither reading.
    """
    written = str(note.get(row.field) or "")
    settled = the_passage_settled(written, row.was, row.instead)
    if settled == written:
        if row.instead not in written:
            msg = f"{row.mrn} visit {row.at} {row.field} holds neither reading of {row.was!r}"
            raise ValueError(msg)
        return False
    note[row.field] = settled
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's signs be ones its patients could show.

    Raises:
        ValueError: Where a listed visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))

    def note_of(mrn: str, at: int) -> Dict[str, Any]:
        visit = the_visit_at(chart.get(mrn), at)
        if visit is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        return (visit.get("note") or {}).get("note") or {}

    counted = {
        "an infant's grunt taken out of an adult's examination":
            sum(read_for_an_adult(note_of(row.mrn, row.at), row)
                for row in AS_THE_CHEST_IS_EXAMINED[cohort]),
        "a feeding clause written for an adult who cannot swallow":
            sum(read_for_an_adult(note_of(row.mrn, row.at), row)
                for row in AS_THE_FEEDING_IS_PLANNED[cohort]),
        "a return precaution written in an adult's words":
            sum(read_for_an_adult(note_of(row.mrn, row.at), row)
                for row in AS_THE_PATIENT_IS_WARNED[cohort]),
    }
    if any(counted.values()) and not dry_run:
        write(path, chart)
    return {reason: count for reason, count in counted.items() if count}


def main() -> None:
    """Let a sign be one the patient could show."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
