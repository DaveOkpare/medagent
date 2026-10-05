"""Check a rewritten note and put it in place of the one that denied the patient's history.

Only the narrative parts of the visit are replaced: the diagnoses, the four note sections and the
medications. The observations, results and imaging are untouched, so the one thing worth checking
hard is whether the rewrite actually did its job -- that it now looks back at the earlier episode,
that it reports no measurement the visit does not hold, and that it leaks no calendar date.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from data.corpus_files import write
from jobs.common.answer_vocabulary import in_schema_vocabulary
from jobs.common.doubleword_batch_client import parsed_object, reply_text
from jobs.repeat_episode_rewrite.build_batch_input import COHORTS, DATA_DIR, LISTING
from sampling.hold_the_note_to_its_observations import contradicted
from sampling.list_the_repeated_first_episodes import acknowledges_the_earlier_episode
from schema.EMR import EMRTimelineEvent

NOTE_SECTIONS = ("subjective", "objective", "assessment", "plan")
# What a visit is once its note has been put right. A relapse, a reinfection and a recurrence are
# acute episodes in their own right and keep the acuity they have. The other two become part of the
# illness the patient already carries.
A_DECOMPENSATION = "Chronic - Acute Decompensation / Exacerbation"
A_ROUTINE_REVIEW = "Chronic - Stable / Routine Follow-up"
THE_ACUITY_AFTER = {"same_course_review": A_ROUTINE_REVIEW, "decompensation": A_DECOMPENSATION}
# A visit during a course that is running is only routine if the patient is doing well in it. A
# thyroid storm still raging on the third day of treatment is a decompensation, whatever else it is,
# and labelling it a routine follow-up is how a life-threatening visit comes to read as a quiet one.
STILL_AN_EMERGENCY = ("Severe", "Life Threatening")
A_CALENDAR_DATE = re.compile(
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s*(?:19|20)\d{2}\b"
    r"|\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(?:19|20)\d{2}\b"
    r"|\bindex encounter\b", re.I)
A_SHORT_SECTION = 40


def _loaded() -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """Both cohorts' EMR, keyed by cohort."""
    return {cohort: json.loads((DATA_DIR / files[1]).read_text(encoding="utf-8"))
            for cohort, files in COHORTS.items()}


def rejection(rewritten: Dict[str, Any], encounter: Dict[str, Any], family: str) -> Optional[str]:
    """Why this rewrite cannot go into the record, or `None` when it can.

    Args:
        rewritten: The reply, as parsed.
        encounter: The visit it would replace, with the rewrite's note already in place.
        family: The illness, for the look-back test.

    Returns:
        A short reason, or `None`.
    """
    note = rewritten.get("note") or {}
    if any(not isinstance(note.get(section), str) or len(note[section].strip()) < A_SHORT_SECTION
           for section in NOTE_SECTIONS):
        return "a note section missing or too short to be one"
    if not [item for item in rewritten.get("diagnoses") or [] if (item or {}).get("name")]:
        return "no diagnosis recorded"
    prose = " ".join(note[section] for section in NOTE_SECTIONS)
    leaked = A_CALENDAR_DATE.search(prose)
    if leaked:
        return f"a calendar date written into the note: {leaked.group(0)!r}"
    if not acknowledges_the_earlier_episode(encounter, family):
        return "still says nothing about the earlier episode"
    # The observations were never asked for again, so a rewrite that states different ones is
    # reporting a visit that did not happen.
    invented = contradicted(encounter)
    if invented:
        return f"states observations the visit does not hold: {', '.join(invented)}"
    try:
        EMRTimelineEvent.model_validate(encounter)
    except ValidationError as refused:
        first = refused.errors()[0]
        where = ".".join(str(part) for part in first["loc"] if not isinstance(part, int))
        return f"not an encounter the record can hold: {where}"
    return None


def _as_stored(rewritten: Dict[str, Any], encounter: Dict[str, Any], repair: str) -> Dict[str, Any]:
    """The visit as it will be held, with the rewrite's narrative in place of the old one."""
    stored = json.loads(json.dumps(encounter))
    stored["metadata"]["diagnoses"] = [{"name": item.get("name"), "icd10_code": item.get("icd10_code")}
                                       for item in rewritten["diagnoses"] if (item or {}).get("name")]
    stored["metadata"]["acuity"] = _the_acuity_after(repair, stored["metadata"])
    stored["note"]["note"] = {section: rewritten["note"][section] for section in NOTE_SECTIONS}
    # A schedule answered as a clinician writes it -- "once" for "once only", "every 6 hours as
    # needed" for an interval plus a condition -- is the same order spelled another way.
    spoken = in_schema_vocabulary({"medications": rewritten.get("medications") or []})
    medications = [item for item in spoken["medications"] if (item or {}).get("drug_name")]
    if medications:
        stored["medications"] = medications
    return stored


def _the_acuity_after(repair: str, metadata: Dict[str, Any]) -> str:
    """What kind of visit this is once its note says what it really is.

    Args:
        repair: What the listing stage said this visit should have been.
        metadata: The visit's own metadata, read for the severity it records.

    Returns:
        The acuity to store.
    """
    standing = str(metadata.get("acuity") or "")
    wanted = THE_ACUITY_AFTER.get(repair, standing)
    if wanted == A_ROUTINE_REVIEW and str(metadata.get("severity") or "") in STILL_AN_EMERGENCY:
        return A_DECOMPENSATION
    return wanted


def _rows() -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    """Every listed visit, keyed by the request id it answers to."""
    listing = json.loads(LISTING.read_text(encoding="utf-8"))
    return {(cohort, row["mrn_no"], row["event_index"]): row
            for cohort, rows in listing.items() for row in rows}


def merge(output_path: Path) -> Tuple[int, Dict[str, int]]:
    """Check every answer and put the ones that hold up into the record.

    Args:
        output_path: The downloaded batch output.

    Returns:
        (how many visits were rewritten, counts of refusals by reason).
    """
    held, rows = _loaded(), _rows()
    written, refused = 0, {}
    for line in output_path.open(encoding="utf-8"):
        answer = json.loads(line)
        cohort, mrn, index = (str(answer.get("custom_id", "")).split(":") + ["", "", ""])[:3]
        row = rows.get((cohort, mrn, int(index))) if index.isdigit() else None
        rewritten = parsed_object(reply_text(answer)) or {}
        if row is None:
            refused["no such listed visit"] = refused.get("no such listed visit", 0) + 1
            continue
        encounters = held[cohort].get(mrn) or []
        place = next((at for at, item in enumerate(encounters)
                      if item["metadata"]["event_index"] == int(index)), None)
        if place is None or not rewritten.get("note"):
            refused["no usable note in reply"] = refused.get("no usable note in reply", 0) + 1
            continue
        stored = _as_stored(rewritten, encounters[place], row["repair"])
        reason = rejection(rewritten, stored, row["family"])
        if reason:
            refused[reason] = refused.get(reason, 0) + 1
            continue
        encounters[place] = stored
        written += 1
    for cohort, files in COHORTS.items():
        write(DATA_DIR / files[1], held[cohort])
    return written, refused
