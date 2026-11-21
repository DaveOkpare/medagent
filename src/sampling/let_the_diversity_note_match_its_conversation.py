"""
Writes each brief's diversity note for the kind of conversation the segment actually is.

Every brief carries one sentence whose job is to keep this conversation from reading like every
other one about the same condition, and the generator writes it in one of two forms. A live
presentation gets the presentation form -- what the patient leads with, when it bites, what they
have already tried, what it is costing them, what made them ask today, where they stand on getting
a test for themselves. Everything else gets the inquiry form -- how they open, what prompted them,
who else is in the room. A pass that retypes a segment and leaves the prose behind leaves the brief
being told to keep the patient's version of their complaint their own in a conversation where the
patient has no complaint.

A thousand four hundred and fifty-four briefs carry the form of the other kind. Nine hundred and
sixty-six are about a past visit (five hundred and ten walkthroughs, four hundred and fifty-six
detail retrievals), four hundred and twenty-eight are care plans, fifty-one are inquiries or
errands, and nine are live presentations carrying the inquiry form instead. Each gets the note its
own kind asks for, written by the generator's own `_diversity_note`, and nothing outside that one
sentence is read.

What is deliberately not done is re-deriving the notes that are already in the right form. Two
thousand eight hundred and ninety of those no longer reproduce from their own keys, and that is not
a fault: every fragment is a stable choice over the patient, the session, the segment and the
condition, so a segment whose condition was renamed or that moved to another sitting draws a
different fragment from the same pool -- different prose, not wrong prose. The passes that repair
single fragments of this note (`repair_prompted_today`, `repair_presentation_axes`,
`let_the_day_the_illness_interrupts_be_theirs`, `apply_testing_stance`, `vary_repeated_topics`)
each re-derive their own fragment from these same tables, so rewriting the whole sentence
underneath them would throw away work they did and settle nothing. Only the form is corrected.

The restraint is checkable against the backlog it leaves. `repair_presentation_axes` would have
redrawn a fragment on two thousand one hundred and sixty-seven segments before this change and on
eighteen hundred and fifty after, and not one of the fourteen hundred and fifty-four is among
them: correcting the form settled three hundred and seventeen of that pass's backlog and added
nothing to it. `apply_testing_stance` reports the same three hundred and three briefs either way.

One fragment of the pool names a weekday -- "somebody with transport is travelling that way on
Monday" -- and the day a brief names answers to the segment's own clock stamp rather than to the
draw, so each rewritten note is put onto the stamped day by the helper that owns that agreement.
Seven notes needed it, and a fresh run of this pass over the briefs as they stood leaves the pass
that owns the weekday nothing to do. Those seven are the only notes this pass leaves not
reproducing from their own keys, because the stamped day is the one thing in the sentence that does
not answer to the draw.

Two briefs carry no diversity note at all and keep none. Both were written by hand rather than by
the generator -- one tells the assistant what a patient was told at a church health day, the other
that the patient is asking about pre-eclampsia although she is not pregnant -- and a brief somebody
wrote for a reason is not one to paste a generated sentence into.

Usage:
    python src/sampling/let_the_diversity_note_match_its_conversation.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.presentation_axes import _INQUIRY_PREFACE, _PRESENTATION_PREFACE
from sampling.add_segment_details import _diversity_note
from sampling.integrity_rules import PRESENTING_TYPES
from sampling.let_the_brief_name_the_day_the_clock_says import the_day_settled
from sampling.let_the_brief_say_what_the_segment_holds import the_clause_after

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}
# The two forms the note takes, and the one a live presentation is written in.
THE_PREFACES: Tuple[str, str] = (_PRESENTATION_PREFACE, _INQUIRY_PREFACE)
AS_A_PRESENTATION_READS = _PRESENTATION_PREFACE
# What was measured, as the docstring sets it out. A re-run finds nothing.
NOTES_WRITTEN_FOR_THE_WRONG_KIND = 1454
OF_THOSE_ABOUT_A_PAST_VISIT = 966
OF_THOSE_A_CARE_PLAN = 428
OF_THOSE_AN_INQUIRY_OR_AN_ERRAND = 51
OF_THOSE_A_LIVE_PRESENTATION = 9
# Left alone, with the reasons in the docstring.
# Two fewer than when this pass ran, and then three more: restoring the topic of two Chadian
# conversations put their own keys back and their notes reproduce again, while retopicing four
# conversations -- from primary infertility, from chronic heart failure, and two dispatches onto
# the illness their admission recorded -- moved three keys the other way. A fragment redrawn
# under a moved key is different prose, not wrong prose.
# Ten more since, for a different reason: `let_a_speech_record_name_the_life_the_patient_has`
# rewrote the leading complaint of ten briefs so that it names the setting the patient's record
# gives them -- a pupil's class, a bank officer's work -- while `authored_history` still derives
# the template's own "in class or at work". The stored prose is the corrected one; the draw is
# not wrong, it is the template, and the template cannot be right for a pupil and a truck driver
# at once.
# And one fewer since: rebuilding a brief restores its note to what the generator draws, so the
# three briefs rebuilt for the literacy they quote put one of their notes back in step.
# And sixteen more since, from twenty-seven labels corrected against the lives beside them:
# twenty-one salaried posts read out of the subsistence income bracket, five households whose
# head is the patient read as the patient deciding, and one household read as the one whose
# head speaks for them. `authored_history` draws on the income, the household and the decision
# maker, so a corrected label is a different draw. The stored prose is the prose that was
# written; the draw is not wrong, it is a draw made under a label that has since moved.
# And four more since, out of the thirteen briefs `let_the_recap_quote_the_visit_it_cites`
# rewrote when seventeen meningitis summaries stopped calling a single case an epidemic. A
# brief rewritten around a corrected quotation is a brief whose fragments were drawn under
# the old one.
# And twenty-five more since, from the twenty re-pointed care plans and the briefs rebuilt
# around them: a brief whose topic has moved is a brief whose fragments were drawn under the
# topic it used to have.
# And five fewer since the thirty evaluation patients left the top income bracket for the one
# their work reaches. `authored_history` draws on the income band, so a label that moves is
# a draw that moves -- and in these five it moved back into step with the prose already
# stored, which is the band the fragments were drawn under in the first place.
# And four fewer when `let_the_chat_name_a_condition_the_record_holds` took the hidden thread off
# four conversations it had recast as questions: with the thread clause gone, the note that was
# already stored is the note the draw gives, so those four stopped being exceptions at all.
# Fourteen fewer again, for the opposite reason. `let_a_side_effect_query_be_asked_rather_than_
# presented` re-typed fifteen drug-side-effect queries as the questions they are, which puts their
# notes in the wrong form, so each was rewritten here -- and a note this pass has just written is
# by definition the note the draw gives. Fourteen of the fifteen were exceptions beforehand, each
# leading with a stored symptom fragment its own keys no longer produce, and the fifteenth
# reproduced already.
# And six fewer when seven dementia segments were refiled and `let_the_eval_cohort_ask_for_administrative_
# help` recast thirty eval questions as administrative requests: six of those conversations had a stored
# note the old keys no longer gave and the new ones do.
# And two hundred and sixteen more from the patient-layer repairs of the 2026-11-21 sweep, whose fields are
# keys of the draw: the distance to a facility of 140 evaluation patients, the problem list of 15 chartless
# patients, the proxy reason of 20, and the occupation, household and decision maker of 11. What those notes
# hold is how the person talks, so they are counted and left, as the others are.
NOTES_THEIR_OWN_KEYS_NO_LONGER_REPRODUCE = 3125
BRIEFS_A_HAND_WROTE_WITHOUT_ONE = 2
# Rewritten notes whose weekday had to follow the segment's clock stamp afterwards.
NOTES_PUT_ONTO_THE_STAMPED_DAY = 7
# And five whose segment was re-pointed by `let_the_record_fit_the_person_it_is_about`, which
# presented a severe acute malnutrition the patient's own weight and height refute. The note is
# drawn on the condition's name, so a re-pointed segment redraws -- but what these notes hold is
# how the person talks, not what they have ("they open by apologising for bothering the service
# with something small"), so each reads as well under the new name as the old. They are left.
NOTES_WHOSE_SEGMENT_WAS_REPOINTED = 5

# The draw also reads the patient's stigma label, so filling a field that was empty moves the key
# for every segment of that record. PT000308's `stigma_sensitivity` was written from the two visits
# and the segment that document her exclusion from school, and eleven of her notes redrew. What
# they say is how she talks, which her stigma label does not change, so they are left as they are.
NOTES_WHOSE_STIGMA_LABEL_WAS_WRITTEN = 11
# And one more for the same reason as the five above: PT000465's two segments were renamed off the
# diabetic neuropathy her record does not register, and the name is part of the key.
# And fourteen more: the rehabilitations whose chart records no operation and no head injury each
# took a concern their own chart grounds, and all fourteen notes redrew. What they say is how the
# patient talks, which the name of the conversation does not change, so they stand.
# And three more when the profile table began to state those prerequisites and five further
# rehabilitations were re-pointed. All five notes redraw; two of the five -- PT000060's and
# PT000417's -- were not reproducing before the re-point either, and stay counted where they
# already were, so the census rose by three and not by five.
# And one more for PT000115, whose physiotherapy for a surgical recovery stood eleven months
# before the first operation in her chart and became the low-vision support her albinism asks for.
# And one more for PT000185, whose antepartum haemorrhage -- a topic the profile table only ever
# samples onto a record reading as pregnant, which hers does against two of its own negative
# pregnancy tests -- became the primary dysmenorrhoea her last visit diagnoses. The name is part of
# the key, so her note redrew, and what it says is how a sixteen-year-old talks, which the name of
# the conversation does not change.
# And one more for PT000092, whose S-005/SEG-02 was topic'd hepatitis A against a visit its own
# brief describes as chronic hepatitis B with cirrhosis. The letter is part of the key, so the
# note redrew; what it says is unchanged in kind, because the conversation was always about the
# hepatitis this record has.
# And one more for EV000309, whose S-003/SEG-01 presented menorrhagia nine months back,
# where her own record dates a six-week pregnancy she goes on to deliver, and became the
# miscarriage / threatened abortion the corpus names bleeding at that gestation by. The
# name is part of the key, so her note redrew; the conversation is the same bleeding.
# Fifteen more since `let_the_dispatch_name_the_illness_the_bed_recorded` read the rest of its
# class: a note's fragments are drawn under the segment's own topic, so a re-topicked dispatch
# holds a note its new keys no longer produce, and the note it holds was written for the
# conversation it is.
# And eight more since `let_a_field_follow_what_the_record_codes` read the care plans asserting a
# diagnosis their record codes nowhere: fourteen took a condition the record does code and two
# became the questions they should have been, which moves the topic and the kind a note is drawn
# under. Only eight of those sixteen notes had been reproducing to begin with; the other eight
# were already in the residue above. And three more since the same reading reached the care plans
# whose outcome is a referral rather than a plan agreed: three asserted an inguinal hernia no
# record records and took the diabetes their records do.
# And ten more since `let_the_eval_cohort_hold_palliative_care` recast fifteen eval questions as palliative
# topics: all fifteen notes redraw under the new name, and five of them were already in the residue
# above. What they say is how the patient talks, which the name of the question does not change.
NOTES_WHOSE_SEGMENT_TOPIC_WAS_RENAMED = 58

# And seventy-one whose motive an emergency denies. `prompted_today` draws what brought the
# patient in from the patient alone, so severity never reaches it, and 87 segments ending in an
# ambulance said they had come because there was nothing new or because of a trip they needed to
# be well for. `let_a_dispatch_be_prompted_by_something_urgent` took those clauses out, and the
# clause sits inside the note, so seventy-one of the notes no longer redraw. They are not redrawn
# here: the draw would hand back the motive its key gives, which is the thing that was wrong.
# Eighty-three more, when that pass was widened from two urgency-denying motives to eight. The
# reason is the same: the draw would hand back the motive its key gives, which is the thing that
# was wrong.
NOTES_WHOSE_MOTIVE_AN_EMERGENCY_DENIES = 154
# And 145 whose motive an urgent referral denies. A severe presentation referred urgently was drawn
# "nothing new" or a quiet hour, which the generator cannot rule out because it never sees severity,
# and `let_an_urgent_presentation_not_be_prompted_by_a_quiet_moment` took the clause out. They are not
# drawn again for the reason the emergency ones are not. The notes the narrowing of the pool or a
# conversation's move disturbed are drawn again by
# `let_a_note_be_drawn_for_the_patient_and_session_it_is_filed_under`, so they are not counted.
NOTES_WHOSE_MOTIVE_AN_URGENT_REFERRAL_DENIES = 145
# And 36 whose motive a fresh severe presentation denies: the generator draws "they have run out of the
# tablets they were managing on" for any patient with a condition on file, and
# `let_a_fresh_severe_presentation_not_be_prompted_by_a_lapsed_refill` took the clause out of the
# brand-new emergencies. Drawn again, the key would hand the clause back.
NOTES_WHOSE_MOTIVE_A_FRESH_EMERGENCY_DENIES = 36


def the_note_standing(details: str) -> Optional[Tuple[int, int]]:
    """Where a brief's diversity note sits.

    Args:
        details: The brief.

    Returns:
        The span the note occupies, or `None` where the brief carries none. The clause is bounded
        by the next clause that opens rather than by a full stop, because the note itself says
        things like "e.g. a honey-and-ginger remedy" in the middle of itself.
    """
    opens = [details.index(preface) for preface in THE_PREFACES if preface in details]
    if not opens:
        return None
    at = min(opens)
    return at, the_clause_after(details, at)


def the_form_its_kind_reads_in(segment: Dict[str, Any]) -> str:
    """Which of the two forms the note for this conversation is written in.

    Args:
        segment: The conversation, read for its discussion type.

    Returns:
        The preface that form opens with.
    """
    return (_PRESENTATION_PREFACE if segment["discussion_type"] in PRESENTING_TYPES
            else _INQUIRY_PREFACE)


def the_note_settled(segment: Dict[str, Any], patient: Dict[str, Any],
                     session: Dict[str, Any]) -> bool:
    """Write one brief's diversity note for the kind of conversation it is, in place.

    A note already in the right form is left byte for byte, whether or not its own keys still
    reproduce it. A note that is rewritten is then put onto the weekday the segment's clock stamp
    holds, because one fragment of the pool names a day and the stamp is the authority on it.

    Args:
        segment: The conversation, whose brief is corrected in place.
        patient: The patient it belongs to, whose life the note is drawn from.
        session: The sitting it is held in.

    Returns:
        Whether the note was rewritten.
    """
    details = str(segment.get("details") or "")
    found = the_note_standing(details)
    if found is None:
        return False
    opens, closes = found
    said = details[opens:closes]
    if said.startswith(the_form_its_kind_reads_in(segment)):
        return False
    wanted = _diversity_note(segment, patient, session)
    trailing = said[len(said.rstrip()):]
    segment["details"] = details[:opens] + wanted + trailing + details[closes:]
    the_day_settled(segment, str(patient.get("name") or ""))
    return True


def the_record_settled(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Write every diversity note on one record for the conversation it belongs to, in place.

    Args:
        patient: The patient the conversations belong to.
        record: Their conversations, corrected in place.

    Returns:
        How many notes were rewritten.
    """
    return sum(the_note_settled(segment, patient, session)
               for session in record.get("sessions") or []
               for segment in session.get("segments") or [])


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Write one cohort's diversity notes for the conversations they belong to."""
    patients_file, seed_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patients_file)
    seeds = read(DATA_DIR / seed_file)
    counted = {"diversity notes written for the kind of conversation they belong to": 0}
    for patient in patients:
        counted["diversity notes written for the kind of conversation they belong to"] += (
            the_record_settled(patient, seeds.get(patient["mrn_no"]) or {}))
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let every brief's diversity note match the conversation it describes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
