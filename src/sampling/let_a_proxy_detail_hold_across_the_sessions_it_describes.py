"""Let a proxy's detail hold across the sessions it describes.

`proxy_details` says who is messaging for the patient and why, once, for every session of the record. Nineteen
train patients carry a reason that is one afternoon: "He injured his dominant hand at work today and is unable
to type", "She is currently on a work trip in an area with unreliable network access", "He is currently too
breathless to type comfortably ... flaring up", "Roommate messaging on her behalf while she recovers from a
recent minor procedure". Each of their records holds 12 to 18 sessions spread over 60 to 630 days (PT000422
alone 12 sessions over 330 days), so the same friend relays the same hand injury, work trip or flare-up through
a year of conversations. One more (PT000624, with two sessions 240 days apart) carries a copy of another's sentence. A patient whose record is one conversation, or a few within a fortnight, can have a reason that is
that day's, and the 12 such records are left, with PT000368's "while she manages her children at home", which is a standing circumstance.

The pass rewrites each into a reason that can hold: the relationship stays (the same friend, roommate,
colleague, neighbour or son), the one-off (today, currently, recent, recovers, injured, away at an event)
goes, and where the persona's life gives a standing cause (work in a remote area, a chronic heart and lung
condition, a young child at home) the sentence says that instead. A reason is rewritten only for a record that
spans more than a month, and only by the exact sentence it holds, so a second run changes nothing. The sentence
is the persona's own and is not quoted anywhere else in the corpus; the diversity note draws on it among its
keys, which `let_the_diversity_note_match_its_conversation` counts.

Usage:
    python src/sampling/let_a_proxy_detail_hold_across_the_sessions_it_describes.py [--dry-run]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from data.corpus_files import read, write
from sampling.integrity_corrections import parse_date_offset_days_ago

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
# A record shorter than this can hold a reason that is one day's.
A_MONTH_IN_DAYS = 30
THE_STANDING_REASONS: Dict[str, str] = {
    "Mother presenting ongoing concerns for her 13-year-old daughter, who was recently diagnosed with early-onset "
    "schizophrenia after a period of concerning behavioral changes -- a rare and difficult diagnosis at this age":
        "Mother presenting ongoing concerns for her 13-year-old daughter, who was diagnosed with early-onset "
        "schizophrenia after a period of concerning behavioral changes -- a rare and difficult diagnosis at this age",
    "A close friend and fellow Type 1 diabetic from his support group is messaging on his behalf while he recovers "
    "from a recent hypoglycemic episode":
        "A close friend and fellow Type 1 diabetic from his support group is messaging on his behalf, at his request",
    "Her flatmate and close friend is messaging on her behalf while she rests, per her request, as she's been "
    "feeling fatigued":
        "Her flatmate and close friend is messaging on her behalf, per her request",
    "Son presenting on behalf of his 75-year-old father, who has osteoporosis and a recent fragility concern":
        "Son presenting on behalf of his 75-year-old father, who has osteoporosis and a fragility concern",
    "Her roommate is messaging on her behalf while she is too unwell to type for long, per her request, as this is her":
        "Her roommate is messaging on her behalf, per her request",
    "She is currently on a work trip in an area with unreliable network access, so a close friend back home is "
    "relaying her symptoms to the platform on her behalf after a phone call":
        "Her work often takes her to areas with unreliable network access, so a close friend back home relays her "
        "symptoms to the platform on her behalf after a phone call",
    "He is currently too breathless to type comfortably due to his heart and lung conditions flaring up, so a close "
    "friend is messaging on his behalf describing what he's experiencing":
        "His heart and lung conditions leave him too breathless to type comfortably, so a close friend messages on "
        "his behalf describing what he's experiencing",
    "Roommate messaging on her behalf while she recovers from a recent minor procedure and is too weak to type for long":
        "Roommate messaging on her behalf, at her request",
    "Hostel roommate messaging on his behalf after he sustained a minor hand injury and finds typing difficult":
        "Hostel roommate messaging on his behalf, at his request",
    "A close colleague is messaging on his behalf while he is at a work event with limited phone access, at his "
    "request":
        "A close colleague is messaging on his behalf because his work often leaves him with limited phone access, "
        "at his request",
    "His roommate is messaging on his behalf while he's away for work and only has intermittent phone access, at his "
    "request":
        "His roommate is messaging on his behalf because his work often takes him away and he only has "
        "intermittent phone access, at his request",
    "A close university friend is messaging on her behalf while she is too unwell to type for long":
        "A close university friend is messaging on her behalf, at her request",
    "A close friend and former co-worker who is aware of her situation is messaging on her behalf, as she is "
    "currently feeling unwell":
        "A close friend and former co-worker who is aware of her situation is messaging on her behalf",
    "A neighbor who is looking after him while his mother is away at the market today noticed a symptom and is "
    "messaging on the family's behalf":
        "A neighbor who often looks after him while his mother is away at the market is messaging on the family's "
        "behalf",
    "He is currently at work in a remote area without personal phone access, so a coworker who has a phone is "
    "relaying his symptoms during their shared break":
        "He works in a remote area without personal phone access, so a coworker who has a phone relays his "
        "symptoms during their shared break",
    "He is currently helping with the family harvest deep in the fields with no phone signal, so a friend closer to "
    "town with better network access is relaying his symptoms on his behalf":
        "He works the family's fields far from any phone signal, so a friend closer to town with better network "
        "access relays his symptoms on his behalf",
    "Flatmate and colleague messaging on her behalf while she rests, feeling too unwell to type extensively herself":
        "Flatmate and colleague messaging on her behalf, at her request",
    "A neighbor she trusts is messaging on her behalf while she cares for her sick toddler and has her hands full":
        "A neighbor she trusts is messaging on her behalf while she cares for her young child and has her hands full",
    "He injured his dominant hand at work today and is unable to type, so a colleague is messaging on his behalf "
    "describing his symptoms":
        "A colleague is messaging on his behalf, describing his symptoms, at his request",
}


def span_in_days(record: Dict[str, Any]) -> Optional[int]:
    """How many days a record's sessions are spread over.

    Args:
        record: One patient's seed record.

    Returns:
        The days between the earliest and the latest session, or `None` for a record with no dated session.
    """
    held = [parse_date_offset_days_ago(str(one.get("date_offset") or "")) for one in record.get("sessions") or []]
    dated = [days for days in held if days is not None]
    return int(max(dated) - min(dated)) if dated else None


def proxy_settled(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Give one patient a proxy reason that can hold across their sessions, in place.

    Args:
        patient: The patient, whose `proxy_details` is corrected in place.
        record: The patient's seed record, read for how long it spans.

    Returns:
        1 where the sentence was rewritten, else 0.
    """
    standing = THE_STANDING_REASONS.get(str(patient.get("proxy_details") or ""))
    span = span_in_days(record)
    if standing is None or span is None or span <= A_MONTH_IN_DAYS:
        return 0
    patient["proxy_details"] = standing
    return 1


def settle(dry_run: bool) -> int:
    """Settle the train cohort's proxy reasons.

    Args:
        dry_run: Report without writing.

    Returns:
        How many sentences were rewritten.
    """
    patients, seeds = read(DATA_DIR / "patients.json"), read(DATA_DIR / "session_seeds.json")
    changed = sum(proxy_settled(patient, seeds.get(patient["mrn_no"]) or {}) for patient in patients)
    if changed and not dry_run:
        write(DATA_DIR / "patients.json", patients)
    return changed


def main() -> None:
    """Let every proxy's reason hold across the sessions it describes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({"train": settle(arguments.dry_run)}))


if __name__ == "__main__":
    main()
