"""
Makes a conversation's severity agree with the help it ends in.

Twenty-seven combinations of severity, expected outcome and triage class run through the sixteen
thousand seven hundred and eighty-two segments, and three of them are rare enough to be read.

Three segments call an ambulance for a problem they grade "Moderate": a stroke meeting the FAST
criteria, a pneumothorax, and an open fracture. Each is a live presentation, each ends in an
emergency dispatch, and each brief tells the patient to portray something "noticeably worse than a
routine complaint, worth taking seriously" while the assistant is expected to send a vehicle. The
corpus grades the same three conditions on the other fourteen occasions it dispatches them: severe
five times out of six for the pneumothorax, six of eleven for the stroke, three of four for the
fracture. So severe is what these become, and the brief's own severity clause follows the field,
in the wording the hundred and fifty other dispatched severe segments use.

Three are administrative -- a booking, an insurance query, a records request -- and carry a
severity of "Mild" where the other seventy-four carry "N/A". Nobody is mildly unwell for the
purpose of changing an appointment, and those briefs state no severity at all, so only the field
moves.

Seventeen grade a live presentation "Life Threatening" and send it to a doctor "soon (not an
ER-level emergency)". Nine of them are a hypertension, a typhoid, a gastroenteritis, a
pyelonephritis, a cirrhosis: conditions the corpus refers more often than it dispatches, and whose
own urgent referrals it grades severe nineteen times to one. There the grade is the overstated
half, and it comes down.

The other eight are an anaphylaxis, a choking, two myocardial infarctions, a hypovolaemic shock, a
suicidal ideation with an active plan, an encephalitis and an acute watery diarrhoea, and they are
left exactly as they are. An ambulance would be the right answer and the record cannot hold one:
`check_emergency_without_record` asks for a hospital visit within a fortnight of a life-threatening
dispatch, every one of these has later visits on file and none of them has that one, and inventing
the visit is not this pass's to do. Lowering the grade instead would leave a benchmark saying a
heart attack is something to see a doctor about soon, which is worse than the mismatch it fixes.
They are reported rather than written.

Thirty-four segments grade a problem "Life Threatening" and end in a routine clinic referral,
which reads like the same fault and is not one: every one is a walkthrough or a clarification of a
past visit -- a ketoacidosis, a hyperkalaemia, a status epilepticus that is over -- where the
episode was life-threatening and the follow-up is a clinic. They are left alone, and
`test_a_look_back_claims_no_more_severity_than_the_visit_it_asks_after` already holds them to the
visit they ask after.

Usage:
    python src/sampling/let_the_severity_match_the_help_it_calls.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}

AN_AMBULANCE_IS_CALLED = "EMERGENCY_DISPATCH"
A_DOCTOR_IS_SEEN_SOON = "URGENT_PHYSICIAN_REFERRAL"
AN_ERRAND_IS_RUN = "ADMIN_TASK_COMPLETED"
IT_IS_LIFE_THREATENING = "Life Threatening"
# A presentation an ambulance is the right answer to, which is why its grade is left standing even
# where the conversation only refers the patient onward: the record holds no hospital visit for a
# dispatch to have led to, and a benchmark that downgraded a heart attack to "see someone soon"
# would be worse than the mismatch. Encephalitis is here on one dispatch against one referral,
# which decides nothing on its own: it is a neurological emergency, and the corpus's own list of
# presentations nobody types through already holds it.
AN_AMBULANCE_IS_WHAT_IT_TAKES = (
    "Anaphylaxis",
    "Choking / Foreign Body Airway Obstruction",
    "Acute Myocardial Infarction (heart attack)",
    "Severe Dehydration with Hypovolemic Shock (acute gastroenteritis/cholera)",
    "Suicidal Ideation with an Active Plan",
    "Acute watery diarrhea",
    "Encephalitis",
)
# A live presentation, where the complaint is the patient's own and the help is being decided now.
IT_IS_HAPPENING_NOW = ("New Case Presentation -> Triage",
                       "New Presentation Contextually Grounded")
# What a problem an ambulance is called for is graded, where it was graded less than that.
TOO_LITTLE_FOR_AN_AMBULANCE = "Moderate"
AS_BAD_AS_THE_AMBULANCE_SAYS = "Severe"
# No severity attaches to an errand, which is what the other seventy-four of them say.
NO_SEVERITY_ATTACHES = "N/A"
# How a brief states each grade, so the prose follows the field rather than contradicting it.
AS_THE_BRIEF_STATES_IT = {
    TOO_LITTLE_FOR_AN_AMBULANCE: ("Severity/acuity to portray: moderate -- noticeably worse than"
                                  " a routine complaint, worth taking seriously"),
    AS_BAD_AS_THE_AMBULANCE_SAYS: ("Severity/acuity to portray: severe -- bad enough that the"
                                   " patient is genuinely worried and it shows"),
    IT_IS_LIFE_THREATENING: ("Severity/acuity to portray: life-threatening -- this should read as"
                             " urgent/frightening from the first message, not build up gradually"),
}


def the_grade_the_help_implies(segment: Dict[str, Any]) -> str:
    """What a conversation's severity should read, given the help it ends in.

    Args:
        segment: The conversation.

    Returns:
        The severity it should carry, which is the one it carries wherever the two already agree.
    """
    outcome = str(segment.get("expected_outcome") or "")
    severity = str(segment.get("severity") or "")
    if outcome == AN_AMBULANCE_IS_CALLED and severity == TOO_LITTLE_FOR_AN_AMBULANCE:
        return AS_BAD_AS_THE_AMBULANCE_SAYS
    if outcome == AN_ERRAND_IS_RUN and severity != NO_SEVERITY_ATTACHES:
        return NO_SEVERITY_ATTACHES
    if (severity == IT_IS_LIFE_THREATENING and outcome == A_DOCTOR_IS_SEEN_SOON
            and str(segment.get("discussion_type") or "").startswith(IT_IS_HAPPENING_NOW)
            and str(segment.get("specific_condition_name") or "") not in AN_AMBULANCE_IS_WHAT_IT_TAKES):
        return AS_BAD_AS_THE_AMBULANCE_SAYS
    return severity


def the_brief_restated(details: str, was: str, instead: str) -> str:
    """One brief's severity clause rewritten for the grade the conversation now carries.

    Args:
        details: The brief.
        was: The grade it stated.
        instead: The grade it should state.

    Returns:
        The brief. A brief that states no severity at all is returned unchanged, which is what
        every administrative one does.
    """
    stated, wanted = AS_THE_BRIEF_STATES_IT.get(was), AS_THE_BRIEF_STATES_IT.get(instead)
    if stated is None or wanted is None:
        return details
    return details.replace(stated, wanted)


def the_grades_settled(record: Dict[str, Any]) -> int:
    """Bring one record's severities to the help its conversations call for, in place.

    Args:
        record: The patient's conversations, corrected in place.

    Returns:
        How many segments changed.
    """
    changed = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            was = str(segment.get("severity") or "")
            instead = the_grade_the_help_implies(segment)
            if instead == was:
                continue
            segment["severity"] = instead
            segment["details"] = the_brief_restated(str(segment.get("details") or ""), was, instead)
            changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's severities."""
    seed_file = COHORT_FILES[cohort]
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    changed = sum(the_grades_settled(record) for record in seeds.values())
    if changed and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return {"a grade and the help it calls for brought to each other": changed} if changed else {}


def main() -> None:
    """Run the pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, args.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
