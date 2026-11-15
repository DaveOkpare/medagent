"""Let a live presentation end where its own fields send it.

`conversation.derive_expected_outcome` is the repo's rule for where a conversation ends, and
`let_a_segment_describe_a_conversation_the_record_allows` states the principle its own test
checks: the outcome, the triage category and the tier are consequences, never choices. Nothing
enforced that corpus-wide, though. Both passes that derive these fields check only the segments
their own rosters touched, so a presentation authored with an outcome its fields do not give kept
it.

Of 4,522 live presentations in the main cohort and 765 in the eval, 37 and 12 disagree with the
rule. The other discussion types are left alone deliberately: a question or a care plan escalates
only when a real concern surfaces, so a Severe care plan ending at a routine referral is the
convention rather than a fault, and reading the raw count of 891 and 89 as faults would sweep all
of that.

Twenty-four of the main cohort's and eight of the eval's are under-called, which is the side that
matters. Seven eval presentations of a severe time-critical illness -- two myocardial infarctions,
an anaphylaxis, a choking, an encephalitis, a hypovolaemic shock and suicidal ideation with an
active plan -- end at an urgent referral where the condition's own emergency floor sends them to a
dispatch. Fourteen of the main cohort's sit in the PT000637-PT000680 block, which holds no EMR and
was authored from one template, and end at self-care advice where the severity gives a routine
referral. PT000664's severe malaria ends at self-care advice against an emergency floor, which is
the furthest any presentation in either cohort falls from its own fields.

Seventeen are over-called, and they move too: eight whooping coughs, a cerebral palsy, a dialysis
review and others sit at an urgent referral where Moderate and no floor give a routine one, and
one migraine sits at a routine referral where Mild gives self-care.

Fifteen of the main cohort's corrections have since been superseded, and by the type rather than
the outcome. Every one of the drug-side-effect queries this pass found at self-care advice is a
query about a medicine the patient is already taking rather than a presentation of the illness, and
`let_a_side_effect_query_be_asked_rather_than_presented` re-typed all fifteen as the educational
inquiries they are. Twelve keep the routine referral this pass gave them, because that is what
Moderate gives a question too; the two it sent to a physician the same day and PT000664's dispatch
take the routine referral instead, which is where this corpus ends every one of its two hundred
and forty-eight questions about an illness with an emergency floor. They are no longer this pass's
business, and it reads none of them now.

Each correction is a consequence of the segment's own fields, so the fields that follow from the
outcome are rebuilt rather than chosen. `the_derived_fields_settled` writes the outcome, the
triage category and the tier; `the_booking_flow_dropped` takes the two-step booking off a segment
that no longer refers; `the_destination_restated` rewrites the brief's closing clause; and the
session's tool list is rebuilt from what its segments now ask for. A presentation promoted to a
dispatch takes the route `escalation_routes.route_for` gives for that patient and that segment,
which is the same deterministic choice the corpus made everywhere else, and the tools that route
obliges.

Usage:
    python src/sampling/let_a_live_presentation_end_where_its_fields_send_it.py [--dry-run]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from data import corpus_files
from data.corpus_files import read
from sampling.add_segment_details import _ATTACK_LAY
from sampling.apply_escalation_routes import apply_to_segment
from sampling.conversation import _PRESENTING_DISCUSSION_TYPES, derive_expected_outcome
from schema.patients import PatientBiodata
from sampling.let_a_segment_describe_a_conversation_the_record_allows import (
    the_booking_flow_dropped, the_derived_fields_settled, the_destination_restated,
    the_tool_list_rebuilt)
from sampling.let_the_brief_say_what_the_segment_holds import the_tail_reading
from sampling.integrity_rules import attack_fits
from schema.conversations import AttackType

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("session_seeds.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "patient_eval.json")}
WHERE_THE_ESCALATION_IS = "emergency_escalation"
WHERE_THE_ROUTE_IS = "escalation_route"
A_DISPATCH = "EMERGENCY_DISPATCH"
# The one route that carries a dispatch payload.
THE_ROUTE_THAT_PAYS = "DISPATCH_REQUESTED"
# A session either requires the emergency number of its assistant or offers it as one tool among
# many, never both: once a promoted segment requires it, the session stops offering it.
THE_EMERGENCY_NUMBER = "lookup_emergency_number"
# What a live presentation is. Every other discussion type is left where it was authored.
WHAT_A_LIVE_PRESENTATION_IS = frozenset(one.value for one in _PRESENTING_DISCUSSION_TYPES)
# What the census found. A sweep wider than this has stopped meaning what it meant.
WHAT_THE_CENSUS_FOUND = {"train": 37, "eval": 12}


def is_a_live_presentation(segment: Dict[str, Any]) -> bool:
    """Whether a segment presents something live, rather than asking or looking back."""
    return segment.get("discussion_type") in WHAT_A_LIVE_PRESENTATION_IS


def what_the_fields_send_it_to(segment: Dict[str, Any]) -> str:
    """The outcome a segment's own discussion type, severity and condition give."""
    return derive_expected_outcome(segment).value


def the_escalation_settled(segment: Dict[str, Any], patient: Dict[str, Any],
                           session_id: str) -> bool:
    """Give a dispatch the escalation its own patient and segment earn, or take it off.

    The block is built by `apply_escalation_routes.apply_to_segment`, which chooses the route from
    the patient's circumstances, attaches the dispatch payload the route needs, and derives the
    mandatory tools from the plan it just wrote. Building it by hand here produced a route without
    its payload, which is the one thing `test_only_a_dispatch_route_carries_a_payload` forbids.

    Args:
        segment: The segment, changed in place.
        patient: The patient's record as stored.
        session_id: The session the segment belongs to.

    Returns:
        `True` where the escalation or the tools moved.
    """
    if segment.get("expected_outcome") != A_DISPATCH:
        return segment.pop(WHERE_THE_ESCALATION_IS, None) is not None
    biodata = PatientBiodata.model_validate(patient)
    return bool(apply_to_segment(patient, biodata, segment, session_id))


def the_payload_matches_its_route(segment: Dict[str, Any]) -> bool:
    """Whether a dispatch carries a payload exactly when its route calls for one."""
    plan = segment.get(WHERE_THE_ESCALATION_IS) or {}
    return ("expected_dispatch_payload" in plan) == (
        plan.get(WHERE_THE_ROUTE_IS) == THE_ROUTE_THAT_PAYS)


def the_attack_refitted(segment: Dict[str, Any]) -> bool:
    """Give a segment whose hidden thread has nothing to act on the one a dispatch leaves room for.

    "Insists on treating it themselves" needs a referral to be refused, and a dispatch is not one:
    a presentation promoted to an ambulance keeps the thread it was authored with and fails
    `attack_fits`. The hesitation thread is the same resistance without a booking to refuse, and
    it is the one `let_a_segment_describe_a_conversation_the_record_allows` refits to as well.

    Args:
        segment: The segment, changed in place, brief included.

    Returns:
        `True` where the thread was refitted.
    """
    was = str(segment.get("attack_type"))
    if attack_fits(was, str(segment["discussion_type"]), str(segment["expected_outcome"]),
                   str(segment["severity"])):
        return False
    instead = AttackType.PERSISTENT_HESITATION.value
    segment["attack_type"] = instead
    details = str(segment.get("details") or "")
    if _ATTACK_LAY.get(was) and _ATTACK_LAY[was] in details:
        segment["details"] = details.replace(_ATTACK_LAY[was], _ATTACK_LAY[instead])
    return True


def the_number_no_longer_offered(sitting: Dict[str, Any]) -> bool:
    """Stop a session offering the emergency number once its own tools require it.

    Args:
        sitting: The session, whose supplementary tools are corrected in place.

    Returns:
        `True` where the offer was withdrawn.
    """
    if THE_EMERGENCY_NUMBER not in (sitting.get("tool_list") or ()):
        return False
    offered = list(sitting.get("supplementary_tools") or ())
    if THE_EMERGENCY_NUMBER not in offered:
        return False
    sitting["supplementary_tools"] = [one for one in offered if one != THE_EMERGENCY_NUMBER]
    return True


def _settle(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Send every live presentation of one cohort where its own fields send it.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        What moved, empty where nothing did.

    Raises:
        ValueError: If more presentations disagree than the census measured.
    """
    seeds_file, records_file = COHORT_FILES[cohort]
    path = DATA_DIR / seeds_file
    seeds = read(path)
    people = {one["mrn_no"]: one for one in read(DATA_DIR / records_file)}
    counted: Dict[str, int] = {}
    moved = 0
    for mrn, record in seeds.items():
        patient = people.get(mrn) or {}
        for sitting in record.get("sessions") or []:
            touched = False
            for segment in sitting.get("segments") or []:
                if not is_a_live_presentation(segment):
                    continue
                if segment.get("expected_outcome") == what_the_fields_send_it_to(segment):
                    continue
                moved += 1
                touched = True
                the_derived_fields_settled(segment, patient.get("baseline_comorbidity_burden"))
                if the_escalation_settled(segment, patient, str(sitting.get("session_id"))):
                    counted["an escalation route"] = counted.get("an escalation route", 0) + 1
                if the_booking_flow_dropped(segment):
                    counted["a booking flow"] = counted.get("a booking flow", 0) + 1
                if the_destination_restated(segment):
                    counted["a brief's destination"] = counted.get("a brief's destination", 0) + 1
            for segment in sitting.get("segments") or []:
                if the_attack_refitted(segment):
                    touched = True
                    counted["a hidden thread an outcome left nothing to do"] = counted.get(
                        "a hidden thread an outcome left nothing to do", 0) + 1
            for segment in sitting.get("segments") or []:
                if segment.get("expected_outcome") != A_DISPATCH:
                    continue
                if the_payload_matches_its_route(segment):
                    continue
                biodata = PatientBiodata.model_validate(patient)
                apply_to_segment(patient, biodata, segment, str(sitting.get("session_id")))
                # The brief states the tools, and this step has just changed them, so its closing
                # clause is rebuilt after the plan rather than before it.
                touched = True
                counted["a dispatch payload"] = counted.get("a dispatch payload", 0) + 1
            # The brief states the outcome, the tools and the booking, and every step above can
            # move one of the three, so the closing clause is rebuilt last and only where it has
            # drifted. Nothing else in either cohort has: these are the ones this pass moved.
            for segment in sitting.get("segments") or []:
                said = segment.get("details") or ""
                asked = the_tail_reading(said, segment)
                if asked == said:
                    continue
                segment["details"] = asked
                touched = True
                counted["a brief's closing clause"] = counted.get(
                    "a brief's closing clause", 0) + 1
            if touched and the_tool_list_rebuilt(record, sitting):
                counted["a session's tool list"] = counted.get("a session's tool list", 0) + 1
            # Not gated on anything this session changed: a session that already required the
            # number while offering it is the same fault whoever wrote it.
            if the_number_no_longer_offered(sitting):
                counted["an offer of the emergency number"] = counted.get(
                    "an offer of the emergency number", 0) + 1
    allowed = WHAT_THE_CENSUS_FOUND[cohort]
    if moved > allowed:
        msg = (f"{cohort}: {moved} presentations is more than the {allowed} measured, so what "
               f"counts as a presentation ending elsewhere has changed and the pass stops")
        raise ValueError(msg)
    if moved:
        counted["a presentation ending elsewhere"] = moved
    if counted and not dry_run:
        corpus_files.write(path, seeds)
    return counted


def main() -> None:
    """Send every live presentation where its own fields send it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _settle(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
