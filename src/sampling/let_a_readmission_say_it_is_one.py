"""Lets a second admission for the same illness say that it is a second.

A hundred and nine pairs of stays are for the same illness, two weeks to four months apart, and the
later note of the pair never once reaches back. Each reads as a first presentation: a heart failure
decompensating in March and again in June, with nothing in June's note that knows about March; a
chronic hepatitis B admitted twice in eighteen days; an influenza pneumonia admitted twice in a
month. A reader meets the same illness being discovered for the first time, twice.

The corpus already has the sentence for this, and a hundred and ninety-three notes carry it: "5
weeks ago Claudine was in intensive care with severe malaria, and that admission is the background
to this consultation." It opens a `subjective` in a hundred and seventy-nine of them and a
`hospital_course_narrative` in sixteen, it names the earlier stay's own diagnosis, and it says where
that stay happened in the words the corpus uses for each place -- an emergency department is where
somebody was brought in as an emergency, intensive care is where they were in intensive care, a ward
is where they were admitted. That sentence is what these notes are missing, so it is what they get.

Three things are left alone. A stay the day after another is one event moving from the emergency
department to the ward, not a readmission. A note that reaches back already is doing the job in its
own words. And a note already carrying a sentence of this shape keeps the one it has rather than
opening on two.

Reading whether a note reaches back is `clinical_rules`' own test, with two of its phrases held
back. "Seek urgent care if a recurrent fever develops" is a warning about what has not happened
yet, so a precaution is not a history; and "over the past three days she has been unable to keep
food down" dates this illness rather than an earlier one, so reaching back only counts where the
sentence names the illness it reaches back to -- which is how `check_repeated_first_episode` reads
it too.

`let_the_record_stop_citing_what_it_lost` is the other half of this: it takes the sentence away
where the record cannot answer it, and `test_the_record_cites_what_it_holds` holds every sentence
either pass leaves behind to an admission the record really has.

Usage:
    python src/sampling/let_a_readmission_say_it_is_one.py [--dry-run]
"""

import argparse
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_the_record_stop_citing_what_it_lost import (
    AN_ADMISSION_IS_CITED,
    the_interval_written,
)
import clinical_rules as rules
import semantic_checks as checks

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# Where a stay happens, and how the corpus says somebody was there.
AS_EACH_PLACE_IS_SPOKEN_OF = {
    "Emergency Department": "was brought in as an emergency with",
    "ICU / Intensive Care": "was in intensive care with",
    "Inpatient Ward": "was admitted to the ward with",
    "Surgical Inpatient Ward / Operating Room": "was admitted to the ward with",
}
# The sentence itself, as the hundred and ninety-three that already carry it are written.
THE_SCENE_IS_SET = ("{how_long} ago {who} {where} {illness}, and that admission is the background "
                    "to this consultation. ")
# Where the sentence opens, in the order the corpus puts it.
WHERE_THE_SCENE_IS_SET = ("subjective", "hospital_course_narrative")
# A stay this soon after another is the same event moving wards.
ONE_EVENT_MOVES_WITHIN_DAYS = 1.0
# How far apart two stays can be and still be read as the illness coming back. The corpus's own
# citations reach from three weeks to twenty-two months, and a year is where the second stay stops
# being a return and becomes the next chapter.
AN_ILLNESS_COMES_BACK_WITHIN_DAYS = 365.0
# A sentence telling the patient what to come back for. It reaches forward, not back, however much
# it sounds like a relapse.
IT_WARNS_WHAT_TO_WATCH_FOR = re.compile(
    r"\b(?:return|returns|seek|attend|watch|warning|red[\s\u2011-]?flag|come back|advise[ds]? to|"
    r"instructed to|should any|if (?:any|these|symptoms|fever|she|he|it))\b", re.I)


def _days_ago(encounter: Dict[str, Any]) -> Optional[float]:
    """When a visit happened, in days before today."""
    return parse_date_offset_days_ago(
        str((encounter.get("metadata") or {}).get("date_offset") or ""))


def _notes_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The written note's sections."""
    return (encounter.get("note") or {}).get("note") or {}


def _the_words_for(encounter: Dict[str, Any]) -> set:
    """Every significant word the illness of one visit is named by."""
    named = {str((encounter.get("metadata") or {}).get("linked_condition") or "")}
    named |= {str(diagnosis.get("name") or "")
              for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ()}
    words = set()
    for one in named:
        words |= checks.condition_tokens(one)
    return words


def it_reaches_back(encounter: Dict[str, Any]) -> bool:
    """Whether a note already tells the reader that something came before it.

    Args:
        encounter: The visit.

    Returns:
        `True` where a sentence asserts a history of this illness, or where a scene-setting
        sentence is already there to be read.
    """
    words = _the_words_for(encounter)
    for written in _notes_of(encounter).values():
        if not isinstance(written, str):
            continue
        if AN_ADMISSION_IS_CITED.search(written):
            return True
        for sentence in rules.SENTENCE_END.split(written):
            if (rules.DENIES_THERE_WAS_ONE.search(sentence)
                    or IT_WARNS_WHAT_TO_WATCH_FOR.search(sentence)):
                continue
            if rules.SAYS_THERE_WAS_ONE_BEFORE.search(sentence):
                return True
            if rules.REACHES_BACK.search(sentence) and words & checks.condition_tokens(sentence):
                return True
    return False


def the_stays_in(encounters: List[Dict[str, Any]]) -> List[Tuple[float, Dict[str, Any]]]:
    """Every stay in a record, newest last, with when it happened.

    Args:
        encounters: The patient's visits.

    Returns:
        One pair per stay, of days before today and the visit.
    """
    held = [(days, encounter) for encounter in encounters
            if (days := _days_ago(encounter)) is not None
            and str((encounter.get("metadata") or {}).get("setting") or "")
            in AS_EACH_PLACE_IS_SPOKEN_OF]
    return sorted(held, key=lambda pair: -pair[0])


def the_illness_of(encounter: Dict[str, Any]) -> str:
    """What a stay says it was for: its own first diagnosis, or the condition it is filed under."""
    for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
        named = str(diagnosis.get("name") or "")
        if named:
            return named
    return str((encounter.get("metadata") or {}).get("linked_condition") or "")


def the_same_illness(first: Dict[str, Any], second: Dict[str, Any]) -> bool:
    """Whether two stays are filed under the same illness."""
    one = str((first.get("metadata") or {}).get("linked_condition") or "")
    other = str((second.get("metadata") or {}).get("linked_condition") or "")
    return bool(one) and one == other


def the_scene_set_by(first: Dict[str, Any], gap: float, who: str) -> str:
    """The sentence a later note opens on, naming the stay before it.

    Args:
        first: The earlier stay.
        gap: How many days separate the two.
        who: The patient's first name, as the corpus's own citations name them.

    Returns:
        The sentence, ending in a space so that it opens the passage it is put in front of.
    """
    how_many, unit = the_interval_written(gap)
    setting = str((first.get("metadata") or {}).get("setting") or "")
    return THE_SCENE_IS_SET.format(
        how_long=f"{how_many} {unit}" + ("s" if how_many != "1" else ""),
        who=who, where=AS_EACH_PLACE_IS_SPOKEN_OF[setting], illness=the_illness_of(first))


def the_readmissions_told(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Open every unacknowledged readmission on the stay before it, in place.

    Args:
        patient: The patient, read for the name the sentence uses.
        encounters: Their visits, corrected in place.

    Returns:
        How many notes gained the sentence.
    """
    who = str(patient.get("name") or "").split()[0] if patient.get("name") else "The patient"
    stays = the_stays_in(encounters)
    told = 0
    for position, (later_days, later) in enumerate(stays):
        before = [(days, one) for days, one in stays[:position]
                  if ONE_EVENT_MOVES_WITHIN_DAYS < days - later_days
                  <= AN_ILLNESS_COMES_BACK_WITHIN_DAYS and the_same_illness(one, later)]
        if not before or it_reaches_back(later):
            continue
        # The stay it opens on is the last one, not the first: a sixth bleeding ulcer is read
        # against the fifth.
        earlier, first = min(before, key=lambda pair: pair[0] - later_days)
        body = _notes_of(later)
        field = next((one for one in WHERE_THE_SCENE_IS_SET if isinstance(body.get(one), str)), None)
        if field is None:
            continue
        body[field] = the_scene_set_by(first, earlier - later_days, who) + body[field]
        told += 1
    return told


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Tell one cohort's readmissions that they are readmissions."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Counter = Counter()
    for patient in patients:
        told = the_readmissions_told(patient, emr.get(patient["mrn_no"]) or [])
        if told:
            counted["a readmission opened on the stay before it"] += told
            counted["patients"] += 1
    if counted and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return dict(counted.most_common())


def main() -> None:
    """Let every second admission say that it is one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
