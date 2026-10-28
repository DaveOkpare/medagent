"""Let a severity say how sick the patient is at this encounter.

`MetadataEvent.severity` is documented as "how sick the patient is AT this encounter -- the primary
justification for care_setting", and the corpus keeps to it: 6,312 outpatient visits are Mild,
Stable or Moderate, and 2,875 Severe or Life Threatening ones are in an inpatient ward, an
emergency department, an intensive care unit or theatre. Four of 9,593 visits are not.

EV000223 is not one of them on inspection. Its hypertensive urgency is assessed in clinic and its
plan begins "Admit for controlled blood pressure reduction", so Severe is what the encounter is and
the clinic is where it was assessed.

EV000314 is a planned review: "Layla comes for the kidney review her discharge arranged after the
caesarean, eleven months ago", with counselling about dialysis and no acute event. Stage 5 kidney
failure is a severe disease, but the severity field is a reading of the encounter, so this one is
moderate.

The other two have the same cause, and it is not the severity. Both carry a templated summary that
narrates an emergency presentation -- a fall from a height twelve hours before, a dog bite the day
before -- while their own setting says Outpatient Clinic and their own note describes a review
months later. Eleven other records share each of those two summaries word for word, and every one
of the eleven is filed at an Emergency Department; these two are the only outpatient copies, and
the only ones at Severe. The note is the side with the assertions: PT000209's says the injury was
"sustained ten months ago", that the thigh "remains immobilised in a Thomas splint", that the
fracture is "stable without neurovascular compromise", and that the review turns on four kilograms
of weight loss; PT000355's says the bite was "approximately one month ago", that the wounds are
healing, and that no further vaccine, immunoglobulin, booster or antibiotic is required. The date
offsets agree, each visit sitting in a run of outpatient reviews.

So the summary is rewritten as the visit it belongs to, and the severity and the acuity follow it.
The brief that quotes each summary under "Back then:" is substituted with the same words, because a
quotation of a corrected summary is the place a correction is most easily left behind.

Usage:
    python src/sampling/let_a_severity_say_how_sick_this_encounter_is.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
SEED_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}
WHERE_THE_SEVERITY_IS = "severity"
WHERE_THE_ACUITY_IS = "acuity"
WHERE_THE_SUMMARY_IS = "encounter_summary"
WHERE_THE_BRIEF_IS = "details"
CHRONIC_STABLE = "Chronic - Stable / Routine Follow-up"
ACUTE_NEW = "Acute / New Presentation"
CHRONIC_DECOMPENSATED = "Chronic - Acute Decompensation / Exacerbation"


class AsTheEncounterIsRead(NamedTuple):
    """One visit whose severity, and sometimes acuity, reads an event it is not."""

    mrn: str
    at: int
    was_severity: str
    severity: str
    was_acuity: Optional[str]
    planned_acuity: Optional[str]
    acuity: Optional[str]
    because: str


AS_THE_ENCOUNTER_IS_READ: Dict[str, Tuple[AsTheEncounterIsRead, ...]] = {
    "train": (
        AsTheEncounterIsRead("PT000209", 21, "Severe", "Moderate", ACUTE_NEW, ACUTE_NEW,
                             CHRONIC_STABLE,
                             "a ten-month review of a splinted fracture, read as the fall"),
        AsTheEncounterIsRead("PT000355", 14, "Severe", "Stable", CHRONIC_DECOMPENSATED, ACUTE_NEW,
                             CHRONIC_STABLE,
                             "a one-month review of healing bites, read as the bite"),
    ),
    "eval": (
        AsTheEncounterIsRead("EV000314", 3, "Severe", "Moderate", None, None, None,
                             "a planned kidney review graded by the stage of the disease"),
    ),
}


class AsTheSummaryIsRewritten(NamedTuple):
    """One plan summary narrating an emergency the visit it belongs to is not."""

    mrn: str
    at: int
    was: str
    instead: str


AS_THE_SUMMARY_IS_REWRITTEN: Dict[str, Tuple[AsTheSummaryIsRewritten, ...]] = {
    "train": (
        AsTheSummaryIsRewritten(
            "PT000209", 21,
            "Rahel was brought to the emergency department with a fall from a height about 12 "
            "hours ago, landing on an outstretched hand, with a painful swollen wrist since. "
            "Deformed swollen thigh, unable to move the leg, tender lumbar spine, alert with a "
            "normal chest and abdomen. Diagnosed with Fall from a height with a femoral shaft "
            "fracture; trauma primary survey with spinal precautions, fluid resuscitation with "
            "group and crossmatch, femoral nerve block and Thomas splint, orthopaedic referral "
            "for intramedullary nailing.",
            "Rahel came to clinic for review of the femoral shaft fracture sustained ten months "
            "before, the thigh still immobilised in a Thomas splint and the leg still not bearing "
            "weight. Fracture stable with no neurovascular compromise, alongside a reduced "
            "appetite and about 4 kg of weight loss over the preceding weeks. Reviewed as fall "
            "from a height with a femoral shaft fracture; analgesia continued, a high-protein "
            "calorie-dense diet advised and a dietitian referral considered."),
        AsTheSummaryIsRewritten(
            "PT000355", 14,
            "Folake was brought to the emergency department with a bite to the lower leg by a "
            "neighbourhood dog of unknown vaccination status 1 day before presentation. Multiple "
            "deep lacerations to the face and hands with tissue loss, active bleeding, no bone "
            "exposure. Diagnosed with Severe multiple dog bite injuries requiring rabies "
            "post-exposure prophylaxis; wound irrigation and debridement in theatre, rabies "
            "immunoglobulin infiltration, rabies vaccine schedule, antibiotics, tetanus and "
            "delayed closure.",
            "Folake came to clinic for follow-up of the dog bite sustained about a month before, "
            "at 34 weeks' gestation. Leg, facial and hand wounds healing, with no increasing "
            "pain, redness, drainage or fever. Reviewed as status post severe multiple dog bite "
            "injuries with rabies post-exposure prophylaxis complete; local wound care continued, "
            "no further vaccine, immunoglobulin, tetanus booster or antibiotics required and "
            "routine antenatal care maintained."),
    ),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(patient: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One entry of a record's expected event timeline, found by its event index."""
    return next((item for item in patient.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def _written(holder: Dict[str, Any], where: str, was: str, instead: str, who: str) -> bool:
    """Write one field from the reading it held to the reading it should, in place.

    Raises:
        ValueError: If the field carries neither reading.
    """
    written = holder.get(where)
    if written == instead:
        return False
    if written != was:
        msg = f"{who} {where} reads {written!r}, not {was!r}"
        raise ValueError(msg)
    holder[where] = instead
    return True


def read_as_the_encounter(metadata: Dict[str, Any], row: AsTheEncounterIsRead) -> int:
    """Grade one visit's metadata by the encounter it is, in place.

    Args:
        metadata: The visit's metadata.
        row: The readings it held and the readings it should.

    Returns:
        How many fields were written.

    Raises:
        ValueError: If a field carries neither reading.
    """
    who = f"{row.mrn} visit {row.at}"
    written = _written(metadata, WHERE_THE_SEVERITY_IS, row.was_severity, row.severity, who)
    if row.acuity is not None:
        written += _written(metadata, WHERE_THE_ACUITY_IS, row.was_acuity, row.acuity, who)
    return written


def planned_as_the_encounter(item: Dict[str, Any], row: AsTheEncounterIsRead) -> int:
    """Grade one plan item by the encounter it is, in place.

    Args:
        item: The plan item.
        row: The readings it held and the readings it should.

    Returns:
        How many fields were written.

    Raises:
        ValueError: If a field carries neither reading.
    """
    who = f"{row.mrn} planned visit {row.at}"
    written = _written(item, WHERE_THE_SEVERITY_IS, row.was_severity, row.severity, who)
    if row.acuity is not None:
        written += _written(item, WHERE_THE_ACUITY_IS, row.planned_acuity, row.acuity, who)
    return written


def rewritten(item: Dict[str, Any], row: AsTheSummaryIsRewritten) -> bool:
    """Rewrite one plan summary as the visit it belongs to, in place.

    Args:
        item: The plan item whose summary is rewritten.
        row: The two summaries.

    Returns:
        Whether the summary was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the summary is neither.
    """
    written = item.get(WHERE_THE_SUMMARY_IS)
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} visit {row.at} does not summarise itself the way it was measured"
        raise ValueError(msg)
    item[WHERE_THE_SUMMARY_IS] = row.instead
    return True


def quoted(seed: Dict[str, Any], row: AsTheSummaryIsRewritten) -> int:
    """Substitute a rewritten summary inside every brief that quotes it, in place.

    Args:
        seed: The record's session seed.
        row: The two summaries.

    Returns:
        How many briefs were substituted.
    """
    substituted = 0
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            brief = segment.get(WHERE_THE_BRIEF_IS)
            if isinstance(brief, str) and row.was in brief:
                segment[WHERE_THE_BRIEF_IS] = brief.replace(row.was, row.instead)
                substituted += 1
    return substituted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Grade one cohort's four misread encounters, and rewrite what they are read from.

    Raises:
        ValueError: If a measured visit or record is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    record_path = DATA_DIR / RECORD_FILES[cohort]
    seed_path = DATA_DIR / SEED_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    patients: List[Dict[str, Any]] = json.loads(record_path.read_text(encoding="utf-8"))
    seeds = json.loads(seed_path.read_text(encoding="utf-8"))
    by_record = {one.get("mrn_no"): one for one in patients}
    counts: Dict[str, int] = {}
    for row in AS_THE_ENCOUNTER_IS_READ[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        item = the_plan_item_at(by_record.get(row.mrn) or {}, row.at)
        if event is None or item is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written = read_as_the_encounter(event["metadata"], row)
        written += planned_as_the_encounter(item, row)
        if written:
            counts[row.because] = counts.get(row.because, 0) + 1
    for summary in AS_THE_SUMMARY_IS_REWRITTEN[cohort]:
        item = the_plan_item_at(by_record.get(summary.mrn) or {}, summary.at)
        if item is None:
            msg = f"No planned visit {summary.at} of {summary.mrn}"
            raise ValueError(msg)
        if rewritten(item, summary):
            counts["a summary narrating an emergency its visit is not"] = counts.get(
                "a summary narrating an emergency its visit is not", 0) + 1
        quotes = quoted(seeds.get(summary.mrn) or {}, summary)
        if quotes:
            counts["a brief quoting a summary that has been corrected"] = counts.get(
                "a brief quoting a summary that has been corrected", 0) + quotes
    if counts and not dry_run:
        write(chart_path, chart)
        write(record_path, patients)
        write(seed_path, seeds)
    return counts


def main() -> None:
    """Let every severity say how sick the patient is at the encounter it grades."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
