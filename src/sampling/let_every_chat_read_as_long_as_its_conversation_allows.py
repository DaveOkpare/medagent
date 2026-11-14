"""
Makes each conversation say how long its complaint has been running as its own kind allows.

A segment's acuity is one of four readings: a fresh problem, something building over days to weeks,
a known condition ticking along, or a known condition that has suddenly got worse. Which of them a
conversation may carry is decided by what kind of conversation it is. A live presentation has one
answer, which `integrity_rules.expected_acuity` derives from the condition and the patient's own
record. A conversation about a past visit has three, because the corpus writes three on purpose: the
routine look-back, the reading of the visit it cites, and the convalescence from a crisis.

A hundred and sixty-nine segments carry a reading none of those allow, and they divide cleanly.

Fifty-eight are live presentations, where the schema has always had the one answer and the four
passes that write acuity use it. Twenty-one are a chronic illness presenting as a decompensation
although neither the patient's background list nor their chart holds that illness at all, so there
is nothing established to be decompensating and the reading is the subacute one the schema gives a
first presentation. Nineteen are the reverse: a known chronic illness presented as ticking along
quietly in a conversation whose own type says the patient is presenting it now. Eighteen are an
acute illness, an injury or an emergency read as a routine follow-up. Each takes `expected_acuity`.

A hundred and eleven are conversations about a past visit claiming a crisis the visit they are
about does not show. Seventy-nine cite a routine review, ten cite no visit at all, and twenty-two
cite a visit graded as a crisis but name the other crisis: eighty-nine become the routine
look-back and twenty-two the reading of the visit they cite.

Sixty-eight of those hundred and eleven do have a crisis visit about the same condition somewhere
earlier in the chart, and that is not evidence the citation is the wrong half. The brief quotes the
cited visit's own summary, so what the conversation is about is written into its prose, and which
visit a segment cites is owned by the passes that choose it -- `let_the_chat_cite_the_visit_it_is_
about` and the flare arbitration in `outranking_flare`, under which this corpus settles. The acuity
is the loose field, so the acuity is what moves.

Two things follow a changed reading. The complexity tier is derived from the acuity and the
patient's comorbidity burden, and eighty-six of them move; and a live presentation's brief states
the reading in words, which forty of them do. The tier is stated in prose too, in the clause that
names the patient's background illness, so the pass that owns every derived clause settles each
record this one touches.

Eighteen were left, and they are one shape: `let_a_chat_only_patient_take_the_surplus` writes five
sides of an illness for a patient it mints, and the one it writes as a presentation is a query
about what a drug is doing to them -- "is reporting something they think the medicine for X is
doing to them" -- with a moderate severity, a self-care ending and the steady reading that pass
gives all five. The schema would read most of them as a decompensation and the rest as a fresh
problem, and neither is true: the illness has not suddenly got worse and the laceration is not
new. What is wrong in those eighteen is the discussion type -- a drug-side-effect query is not a
presentation of the illness -- so they are named here for a pass that does that properly rather
than given prose their own chart contradicts.

All eighteen have since gone, and the class is closed.
`let_a_reported_side_effect_name_a_drug_the_condition_has` found that three of them name a
condition with no medicine to report at all -- two screening processes and a congenital venous
malformation -- and rewrote their scenes as the presentations they really are, so those three took
the reading the schema derives. `let_a_side_effect_query_be_asked_rather_than_presented` is the
pass asked for above, and it did the other fifteen the other way: each is now an educational
inquiry, whose own description is "drug info", and the steady reading they already carried is
exactly the one that type allows. Not one acuity had to be written. The guard below still refuses a
drug query authored as a presentation, and nothing in either cohort is one.

The stored difficulty of a graded session is computed from the corpus as a whole, so
`let_every_graded_session_be_scored_on_todays_corpus` has to run after this.

Usage:
    python src/sampling/let_every_chat_read_as_long_as_its_conversation_allows.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.condition_profiles import profile_for
from data.corpus_files import read, write
from sampling.integrity_rules import acuity_misstated, build_patient_context
from sampling.let_the_brief_say_what_the_segment_holds import settled as the_briefs_settled
from sampling.let_the_chat_cite_the_visit_it_is_about import the_severity_clause_settled
from sampling.let_the_schema_grade_every_condition_a_chat_names import (
    the_acuity_its_conversation_allows,
)
from schema.base import AcuityLevel, ComorbidityBurden, derive_complexity_tier

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json", "emr.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json", "emr_eval.json")}
# What was measured, as the docstring sets it out. A re-run finds nothing.
READINGS_THE_RULE_FAULTS = 169
PRESENTING_SEGMENTS_READ_BY_THE_SCHEMA = 58
LOOK_BACKS_READ_BY_THE_VISIT_THEY_ARE_ABOUT = 111
OF_THOSE_CITING_A_ROUTINE_REVIEW = 79
OF_THOSE_CITING_NO_VISIT_AT_ALL = 10
OF_THOSE_CITING_A_CRISIS = 22
TIERS_THAT_FOLLOW = 86
BRIEFS_STATING_THE_READING_IN_WORDS = 40
# Refuted rather than repaired: a crisis visit elsewhere in the chart does not make the citation
# the wrong half, because the brief quotes the visit it cites.
LOOK_BACKS_WITH_A_CRISIS_VISIT_ELSEWHERE_IN_THE_CHART = 68
# The one side the surplus pass writes as a presentation, which the guard below reads a brief for.
A_DRUG_QUERY_OPENS = "is reporting something they think the medicine for "
# Nothing is left. Three of the eighteen became presentations in earnest when
# `let_a_reported_side_effect_name_a_drug_the_condition_has` rewrote the scenes whose condition has
# no medicine to report, and `let_a_side_effect_query_be_asked_rather_than_presented` made questions
# of the other fifteen, which is the reading they already held.
READINGS_LEFT_BECAUSE_THE_TYPE_IS_THE_LOOSE_END = 0
READINGS_SETTLED = 169


def needs_the_reading_its_conversation_allows(segment: Dict[str, Any], context: Any) -> bool:
    """Whether a segment carries a reading its own kind of conversation does not allow.

    Args:
        segment: The conversation.
        context: The patient's rules context.

    Returns:
        Whether the house rule faults the reading. A segment whose condition the schema does not
        hold is not this pass's to answer.
    """
    profile = profile_for(segment["specific_condition_name"])
    return profile is not None and acuity_misstated(segment, profile, context)


def the_type_is_the_loose_end(segment: Dict[str, Any]) -> bool:
    """Whether a conversation's own type, rather than its reading, is the half that is wrong.

    Args:
        segment: The conversation.

    Returns:
        Whether the brief opens as a query about what a drug is doing to the patient, which is not
        a presentation of the illness however the type reads.
    """
    return A_DRUG_QUERY_OPENS in str(segment.get("details") or "")


def the_tier_the_reading_gives(segment: Dict[str, Any], context: Any) -> str:
    """The complexity tier a segment's reading and its patient's background come to.

    Args:
        segment: The conversation, read for its acuity.
        context: The patient's rules context, read for the comorbidity burden.

    Returns:
        A `ComplexityTier` value.
    """
    return derive_complexity_tier(
        AcuityLevel(segment["acuity"]),
        ComorbidityBurden(context.patient["baseline_comorbidity_burden"])).value


def the_reading_settled(segment: Dict[str, Any], context: Any) -> bool:
    """Give one conversation the reading its own kind allows, and the tier derived from it, in place.

    The brief states the reading in words for a live presentation, and the helper that owns that
    clause rewrites it; a conversation about a past visit carries no such clause.

    Args:
        segment: The conversation, corrected in place.
        context: The patient's rules context.

    Returns:
        Whether the reading changed.
    """
    if (not needs_the_reading_its_conversation_allows(segment, context)
            or the_type_is_the_loose_end(segment)):
        return False
    settled = the_acuity_its_conversation_allows(segment, context)
    if not settled or settled == segment["acuity"]:
        return False
    segment["acuity"] = settled
    segment["complexity"] = the_tier_the_reading_gives(segment, context)
    the_severity_clause_settled(segment)
    return True


def the_record_settled(patient: Dict[str, Any], record: Dict[str, Any],
                       encounters: Any) -> Dict[str, int]:
    """Settle every reading on one record, in place.

    Args:
        patient: The patient the conversations belong to.
        record: Their conversations, corrected in place.
        encounters: Their visits.

    Returns:
        How many readings moved, and how many clauses of a brief followed.
    """
    context = build_patient_context(patient, encounters or [])
    segments = [segment for session in record.get("sessions") or []
                for segment in session.get("segments") or []]
    by_hand = sum(1 for segment in segments
                  if the_type_is_the_loose_end(segment)
                  and needs_the_reading_its_conversation_allows(segment, context))
    moved = sum(the_reading_settled(segment, context) for segment in segments)
    # The tier a changed reading moves is stated in the clause that names the patient's background
    # illness, which the pass that owns every derived clause writes.
    clauses = sum(the_briefs_settled(patient, record).values()) if moved else 0
    return {"readings": moved, "clauses": clauses, "by hand": by_hand}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's readings against what each conversation allows."""
    patients_file, seed_file, emr_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patients_file)
    seeds = read(DATA_DIR / seed_file)
    encounters = read(DATA_DIR / emr_file)
    counted = {"conversations reading as long as their own kind allows": 0,
               "clauses of a brief that followed": 0,
               "left because the conversation's own type is the loose end": 0}
    for patient in patients:
        moved = the_record_settled(patient, seeds.get(patient["mrn_no"]) or {},
                                   encounters.get(patient["mrn_no"]))
        counted["conversations reading as long as their own kind allows"] += moved["readings"]
        counted["clauses of a brief that followed"] += moved["clauses"]
        counted["left because the conversation's own type is the loose end"] += moved["by hand"]
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let every conversation read as long as its own kind allows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
