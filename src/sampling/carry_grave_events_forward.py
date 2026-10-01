"""
Makes the visit after a catastrophe know that it happened.

A seventy-seven-year-old was in intensive care with burns over a fifth of her body, and seven days
later three clinic visits record her hypertension, her diabetes and her lipids as stable and say she
feels well. An eighty-nine-year-old was resuscitated from ventricular fibrillation, and six weeks
later he walks in with a chest infection and nobody mentions the arrest. A cirrhotic had an
infarction and no visit afterwards refers to it.

Four hundred and ninety-four life-threatening or intensive-care visits are followed by a visit within
three months that never mentions them. A record where the worst thing that ever happened to somebody
leaves no trace on the next consultation is not a record of a life; it is a list of unrelated events.

The next visit gains a sentence saying how long ago the catastrophe was, what it was, and what the
patient was left with, written into the field that carries the interval history. Nothing else moves:
what that visit was for is still what it was for.

Usage:
    python src/sampling/carry_grave_events_forward.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))

import semantic_checks as checks

from data.clinical_text import folded
from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

LIFE_THREATENING = "Life Threatening"
INTENSIVE_CARE = "ICU"
# How long after a catastrophe a visit is still the visit that follows it.
CARRIES_FORWARD_DAYS = 90
DAYS_PER_WEEK = 7
DAYS_PER_MONTH = 30.44
# Where the sentence goes, in the order the fields are tried. An interval history is where a
# consultation says what has happened since the last one, which is exactly what this is.
INTERVAL_FIELDS = ("interval_history", "subjective", "reason_for_visit", "hospital_course_narrative",
                   "admission_diagnosis")
# How the sentence reads. The gap is given in the unit that reads naturally at that distance.
CARRIED_FORWARD = ("{gap} {patient} was {where} with {condition}{outcome}, and that admission is the "
                   "background to this consultation.")
# The sentence this pass writes, whatever interval and illness it named. A note that carries one is
# rewritten rather than given a second: the gap is measured from the visit, so a visit that moves or a
# discharge that is reworded changes the sentence, and recognising only the exact text left the old one
# in place and prepended the new.
CARRIED_FORWARD_ALREADY = re.compile(
    r"\d+\s+(?:days?|weeks?|months?) ago .{0,400}?, and that admission is the background to this "
    r"consultation\.\s*")
DISCHARGED_AS = " and was discharged {condition}"
WHERE = {INTENSIVE_CARE: "in intensive care", "Emergency Department": "brought in as an emergency",
         "Inpatient Ward": "on the ward", "Surgical Inpatient Ward / Operating Room": "in theatre"}
WHERE_OTHERWISE = "seen urgently"
# Shorter than this and a word is a preposition or a fragment rather than the name of an illness.
MIN_DISTINCTIVE_LETTERS = 4
# Words a note can carry without referring to anything in particular, so finding one proves nothing.
TOO_ORDINARY_TO_COUNT = frozenset({
    "chest", "abdominal", "severe", "acute", "chronic", "pain", "triage", "evaluation", "unspecified",
    "suspected", "moderate", "distress", "syndrome", "disease", "disorder", "failure", "illness",
    "infection", "episode", "presentation", "review", "management", "assessment", "cardiac",
    "respiratory", "general", "complication", "complications", "related", "possible",
})


def _counted(count: int, unit: str) -> str:
    """A count and its unit, written so one week is not `1 weeks`."""
    return f"{count} {unit} ago" if count == 1 else f"{count} {unit}s ago"


def gap_in_words(days: float) -> str:
    """How long before something was, in the unit that reads naturally at that distance."""
    weeks = round(days / DAYS_PER_WEEK)
    if days < 10:
        return _counted(max(1, round(days)), "day")
    if weeks < 9:
        return _counted(weeks, "week")
    return _counted(round(days / DAYS_PER_MONTH), "month")


@dataclass(frozen=True)
class Catastrophe:
    """A catastrophe as the visit that follows it has to describe it."""

    grave: "checks.Encounter"
    record: Dict[str, Any]
    days_before: float
    patient_name: str


def sentence_for(catastrophe: Catastrophe) -> str:
    """The sentence a later visit carries about the catastrophe behind it.

    The interval is measured from the visit carrying the sentence, not from today. A note dated three
    weeks ago that says "six weeks ago" about an admission three weeks before it is dating the
    admission from the reader's calendar rather than from its own.

    Args:
        catastrophe: The catastrophe, its own record, how long before this visit it was, and the name
            the note calls the patient.

    Returns:
        The sentence.
    """
    note = (catastrophe.record.get("note") or {}).get("note") or {}
    discharged = str(note.get("discharge_condition") or "").strip().rstrip(".")
    return CARRIED_FORWARD.format(
        gap=gap_in_words(catastrophe.days_before).capitalize(),
        patient=catastrophe.patient_name,
        where=WHERE.get(_setting_of(catastrophe.grave), WHERE_OTHERWISE),
        condition=_what_it_was(catastrophe.grave, catastrophe.record),
        outcome=DISCHARGED_AS.format(condition=_lowered(discharged)) if discharged else "")


def _what_it_was(grave: checks.Encounter, event: Dict[str, Any]) -> str:
    """What the catastrophe is called, preferring the diagnosis the visit actually recorded.

    A visit filed under "Chest pain - cardiac vs non-cardiac evaluation" recorded an infarction, and
    the infarction is what the next consultation needs to know about.

    Args:
        grave: The catastrophe, as the viewer reads it.
        event: Its own record.

    Returns:
        The name to use in the sentence.
    """
    recorded = [str(entry.get("name") or "") for entry in event["metadata"].get("diagnoses") or []]
    return next((name for name in recorded if name.strip()),
                grave.condition or "a life-threatening illness")


def _setting_of(grave: checks.Encounter) -> str:
    """The setting key for a visit, treating any intensive-care name as intensive care."""
    return INTENSIVE_CARE if INTENSIVE_CARE in grave.setting else grave.setting


def _lowered(text: str) -> str:
    """A clause that reads properly mid-sentence, without lower-casing a name or an abbreviation."""
    first, rest = text[:1], text[1:]
    return text if first.isupper() and rest[:1].isupper() else first.lower() + rest


def unacknowledged(record: checks.PatientRecord) -> List[Tuple[checks.Encounter, checks.Encounter]]:
    """Every catastrophe followed by a visit that never mentions it.

    Args:
        record: The patient as the viewer reads them.

    Returns:
        (the catastrophe, the first visit after it) for each one that goes unmentioned.
    """
    visits = sorted(record.encounters, key=lambda visit: visit.days)
    found = []
    for place, visit in enumerate(visits):
        if not _is_grave(visit):
            continue
        later = [after for after in visits[place + 1:]
                 if 0 < after.days - visit.days <= CARRIES_FORWARD_DAYS]
        if later and not any(_mentions(after, visit) for after in later):
            found.append((visit, later[0]))
    return found


def _is_grave(visit: checks.Encounter) -> bool:
    """Whether this visit is the worst kind of thing that happens to somebody."""
    return visit.severity == LIFE_THREATENING or INTENSIVE_CARE in visit.setting


def _mentions(after: checks.Encounter, grave: checks.Encounter) -> bool:
    """Whether a later visit's note refers to the catastrophe behind it.

    Only a distinctive word counts. A visit filed under "Chest pain" shares "chest" with half the
    notes in the corpus, so matching on it would call every later consultation an acknowledgement.

    A sentence an earlier run of this pass wrote does not count either. It names the catastrophe, so
    reading it as the note's own acknowledgement would leave whatever interval that run measured
    standing, and the first runs measured from today rather than from the visit.

    Args:
        after: The later visit.
        grave: The catastrophe.

    Returns:
        Whether the later note names the catastrophe in words of its own.
    """
    named = " ".join([grave.condition] + list(grave.diagnoses))
    words = [word for word in folded(named).split()
             if len(word) > MIN_DISTINCTIVE_LETTERS and word not in TOO_ORDINARY_TO_COUNT]
    written = folded(without_an_earlier_attempt(after.note))
    return any(word in written for word in words)


def sentences_wanted(patient: Dict[str, Any], events: List[Dict[str, Any]]) -> Dict[int, List[str]]:
    """The carried-forward sentences each of one patient's visits should hold.

    A visit can follow two catastrophes -- a cardiac arrest and then a haemorrhage in the same season
    -- and it has to acknowledge both, so this is a list per visit rather than one sentence.

    Args:
        patient: The patient, read for the name the sentences use.
        events: The patient's encounters.

    Returns:
        Event index to the sentences that visit should carry, oldest catastrophe first.
    """
    record = checks.build_record(patient, events, {})
    by_index = {event["metadata"]["event_index"]: event for event in events}
    first_name = str(patient.get("name") or "").split()[0] or "The patient"
    wanted: Dict[int, List[str]] = defaultdict(list)
    for grave, after in unacknowledged(record):
        source = by_index.get(grave.index)
        if source is None or after.index not in by_index:
            continue
        wanted[after.index].append(
            sentence_for(Catastrophe(grave, source, after.days - grave.days, first_name)))
    return wanted


def carry_forward(patient: Dict[str, Any], events: List[Dict[str, Any]], tally: Counter) -> int:
    """Give each of one patient's later visits the catastrophe behind it.

    Args:
        patient: The patient, read for the name the sentence uses.
        events: The patient's encounters, corrected in place.
        tally: Counter of what was carried forward, updated in place.

    Returns:
        How many visits gained the sentences.
    """
    wanted = sentences_wanted(patient, events)
    carried = 0
    for event in events:
        sentences = wanted.get(event["metadata"]["event_index"], [])
        if _already_carries(event, sentences):
            continue
        if not _restated(event, sentences):
            continue
        carried += 1
        if sentences:
            tally["a life-threatening visit the next consultation did not know about"] += len(sentences)
        else:
            tally["a visit that says it in its own words and carried the sentence too"] += 1
    return carried


def _carried_sentences(event: Dict[str, Any]) -> List[str]:
    """Every sentence this pass has written into one visit's note, as they stand."""
    note = (event.get("note") or {}).get("note") or {}
    return [found.group(0).strip() for written in note.values() if isinstance(written, str)
            for found in CARRIED_FORWARD_ALREADY.finditer(written)]


def _already_carries(event: Dict[str, Any], sentences: List[str]) -> bool:
    """Whether a visit already carries exactly the sentences it should, and no others."""
    return sorted(_carried_sentences(event)) == sorted(sentence.strip() for sentence in sentences)


def without_an_earlier_attempt(text: str) -> str:
    """One note field with any sentence an earlier run of this pass left in it removed.

    Args:
        text: The field as written.

    Returns:
        The field without the carried-forward sentence, or unchanged when it carries none.
    """
    return CARRIED_FORWARD_ALREADY.sub("", text).lstrip() if CARRIED_FORWARD_ALREADY.search(text) else text


def _restated(event: Dict[str, Any], sentences: List[str]) -> bool:
    """Put the sentences at the front of the field that carries what has happened since last time.

    Anything an earlier run wrote comes out of every field first, so a note ends up carrying exactly
    the sentences this run measured rather than a pile of them with the intervals of older runs. Where
    this run wants none -- the note names the catastrophe in its own words -- the field keeps those
    words and loses the sentence, which was only ever standing in for them.

    Args:
        event: The visit to restate, corrected in place.
        sentences: What it should carry, empty when it should carry none.

    Returns:
        Whether the note changed.
    """
    note = (event.get("note") or {}).get("note") or {}
    stripped = False
    for field, written in note.items():
        if isinstance(written, str) and written != without_an_earlier_attempt(written):
            note[field] = without_an_earlier_attempt(written)
            stripped = True
    if not sentences:
        return stripped
    for field in INTERVAL_FIELDS:
        written = note.get(field)
        if isinstance(written, str) and written.strip():
            note[field] = f"{' '.join(sentences)} {written.lstrip()}"
            return True
    return stripped


def carry_cohort(cohort: str, dry_run: bool) -> Counter:
    """Carry every catastrophe in one cohort forward to the visit after it.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was carried forward.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        carry_forward(patient, emr.get(patient["mrn_no"]) or [], tally)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Makes the visit after a catastrophe know that it happened."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = carry_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} visits given the catastrophe behind them")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
