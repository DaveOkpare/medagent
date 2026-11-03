"""
Settles the gradings that were never checked because the schema did not hold the condition.

`integrity_rules.clinical_issues` reads a segment's condition profile first and, where there is
none, reports `UNPROFILED_CONDITION` and stops. Eighty-eight segments across seventy-three patients
carried a name the registry did not hold, so for each of them every later check -- the category,
the acuity, the severity band, the citation, the plan eligibility -- was skipped.

The names are the corpus's own vocabulary rather than typos in a segment, which is why they are
added to the registry rather than renamed away. Thirty-one names are involved and they are used in
three places: 'Chronic post-stroke disability' is a registered background condition for ninety-six
patients and the recorded condition of thirty-seven chart visits, 'Advanced cancer, palliative
phase' of thirty-two and nine, 'Chronic leg ulcer' of nineteen visits, 'Stage 5 chronic kidney
disease under conservative care' of eight. Renaming the five segments that discuss post-stroke
disability would have left them naming something their own patient's record does not. Each name is
graded in `data.condition_profiles` like the registered illness it is: the band is the one the
corpus already writes for that illness under its other names, and the category the one its catalog
entry files it under.

Adding them to the registry closes the eighty-eight and settles twelve stale citations as well,
because a citation to a visit for a lifelong condition is never stale and thirty-seven of those
visits now have a profile saying the condition is chronic; one new one appears, so that class falls
from a hundred and twenty to a hundred and nine. Adding them also lets twenty-five checks run that
never ran, and this pass settles them.

Eighteen segments are filed under a category that is not their illness's. Fourteen are look-backs
at an emergency admission filed under chronic-disease management -- a severe COPD exacerbation, a
thyroid storm, a caesarean section -- which is what a segment gets when nothing checks it: the
corpus files each of these illnesses under its own domain, eighty-eight of eighty-eight
pyelonephritis segments under renal health and twenty-five of twenty-five COPD segments under
respiratory. Each takes the category `canonical_category` derives from the registry.

Six state an acuity their own conversation cannot carry. Two are presentations of a stroke in
patients who carry post-stroke disability, which is a chronic condition presenting again rather
than something subacute; three are look-backs at an admission graded acute, stating instead that a
chronic illness was decompensating; and one is a care plan citing no visit at all. Each takes the
reading its own kind of conversation allows, and the complexity tier that is derived from it
follows.

One is a citation. PT000034's walkthrough is about 'Stage 5 chronic kidney disease under
conservative care' and cites the exacerbation admission a month before the chat, which is the visit
its brief explains: the chart holds that topic's own visits six years earlier and two weeks after
the conversation, neither of which the brief is about. The topic is the loose end rather than the
citation, so it becomes 'Chronic Kidney Disease' -- the patient's own registered background
condition, which the cited admission is about -- and its brief, category and session themes follow.

Eleven clauses of prose follow those fields. A changed reading is stated in the brief in words,
the complexity tier a changed reading moves is stated in the background-illness clause, and a
renamed topic is named by the other briefs of its sitting, so the pass that owns every derived
clause settles each record it touches. Fixing one of them turned up a bug worth its own note: the
helper that owns the severity clause bounded it at the next clause that opens, and the
background-illness clause has a second form that opens with the patient's own name rather than a
marker, so the helper deleted that whole sentence. It now ends the clause at its own full stop,
which neither of the phrases it is built from contains.

One is left. PT000900's conversation explains an intensive-care admission for delirium tremens five
hundred and seventy days earlier, and the house allows a finished episode five hundred and
forty-eight. Twenty-two days over a threshold is not a reason to widen an illness's episode window,
and the admission is the only visit the patient has, so this joins the hundred and nine citations
already recorded as reaching too far back.

Usage:
    python src/sampling/let_the_schema_grade_every_condition_a_chat_names.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.condition_profiles import profile_for
from data.corpus_files import write
from sampling.integrity_rules import (
    PRESENTING_TYPES,
    acceptable_categories,
    acuity_misstated,
    build_patient_context,
    canonical_category,
    expected_acuity,
    segment_scope,
)
from sampling.let_a_brief_open_as_the_conversation_it_describes import (
    the_kind_a_brief_opens_as,
    the_opener_runs_to,
    the_opener_written,
    the_visit_the_opener_quotes,
)
from sampling.let_the_brief_say_what_the_segment_holds import settled as the_briefs_settled
from sampling.let_the_chat_cite_the_visit_it_is_about import (
    the_session_rebuilt,
    the_severity_clause_settled,
)
from schema.base import AcuityLevel, ComorbidityBurden, derive_complexity_tier

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json", "emr.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json", "emr_eval.json")}
A_ROUTINE_LOOK_BACK = AcuityLevel.CHRONIC_STABLE.value
# The names the registry gained, which are the segments this pass answers for. Every other
# segment's category and acuity belong to the passes that own those classes corpus-wide.
THE_NAMES_THE_SCHEMA_GAINED: Tuple[str, ...] = (
    "Skin cancer, suspicious skin lesion",
    "Sun-damaged skin, photoprotection advice",
    "Type 2 Diabetes Mellitus, adult health review",
    "Cerebral Palsy, adult health review",
    "Yellow fever vaccination certificate before travel",
    "Stage 5 chronic kidney disease under conservative care",
    "Stage 4 chronic kidney disease under conservative care",
    "Uraemic symptom burden in chronic kidney disease, stage 5, symptom-focused care",
    "Chronic kidney disease, stage 5 (kidney failure)",
    "Decompensating liver cirrhosis with chronic kidney disease, symptom-focused care",
    "Decompensating liver cirrhosis from chronic hepatitis B and C, symptom-focused care",
    "Advanced cancer, palliative phase",
    "Chronic post-stroke disability",
    "Stroke",
    "Chronic leg ulcer",
    "Schizophrenia Exacerbation",
    "Acute Myocardial Infarction",
    "Acute ischemic stroke",
    "Acute altered mental status (confusion)",
    "Acute pyelonephritis",
    "Acute kidney injury, resolved",
    "Severe community-acquired pneumonia",
    "Severe malaria (Plasmodium falciparum)",
    "Cryptococcal meningitis",
    "Thyroid storm (Graves' disease)",
    "Hyperosmolar Hyperglycemic State",
    "Severe alcohol withdrawal (delirium tremens)",
    "Severe acute COPD exacerbation",
    "Emergency caesarean section",
    "Acute decompensated cirrhosis with suspected spontaneous bacterial peritonitis",
    "Decompensated cirrhosis with spontaneous bacterial peritonitis",
)
# What was measured, as the docstring sets it out. A re-run finds nothing.
SEGMENTS_THE_RULE_COULD_NOT_READ = 88
PATIENTS_WHOSE_SEGMENTS_IT_COULD_NOT_READ = 73
NAMES_THE_SCHEMA_GAINED = 31
CATEGORIES_SETTLED = 18
ACUITIES_SETTLED = 6
CITATIONS_ANSWERED_BY_RENAMING_THE_TOPIC = 1
# The derived prose that followed: a changed reading is stated in the brief, a changed tier in the
# background-illness clause, and a renamed topic in the sitting's other briefs.
CLAUSES_OF_A_BRIEF_THAT_FOLLOWED = 11
STALE_CITATIONS_SETTLED_BY_THE_SCHEMA = 12
STALE_CITATIONS_THE_SCHEMA_REVEALS = 1
# Left, with the reason in the docstring: the class stands at this after the twelve and the one.
# Three fewer since `let_a_session_walk_a_visit_through_once` dropped the copies of
# twenty-two conversations their own session held twice; three of the twenty-three it
# took cited a visit further back than their kind allows.
CITATIONS_REACHING_TOO_FAR_BACK = 106


class AsTheTopicIsTheLooseEnd(NamedTuple):
    """One segment whose citation is right and whose condition name is not."""

    mrn: str
    session_id: str
    segment_id: str
    was: str
    instead: str
    reason: str


AS_THE_TOPIC_IS_THE_LOOSE_END: Tuple[AsTheTopicIsTheLooseEnd, ...] = (
    AsTheTopicIsTheLooseEnd(
        "PT000034", "S-003", "SEG-01",
        "Stage 5 chronic kidney disease under conservative care", "Chronic Kidney Disease",
        "the brief explains the exacerbation admission a month earlier, and the topic's own"
        " visits are six years before the chat and two weeks after it"),
)


def the_category_settled(segment: Dict[str, Any], age_then: float) -> bool:
    """File one segment under the category its condition belongs to, in place.

    Only a filing the rule faults is moved. A condition is honestly filed under more than one
    category -- its own domain, its catalog entry, the patient's life stage -- and re-deriving
    every one of them would rewrite filings that were already right.

    Args:
        segment: The conversation, corrected in place.
        age_then: The patient's age at the conversation, which decides the life-stage filings.

    Returns:
        Whether the filing changed.

    Raises:
        ValueError: If the schema does not hold the segment's condition, so this pass is being
            run before the registry gained it.
    """
    name = segment["specific_condition_name"]
    profile = profile_for(name)
    if profile is None:
        msg = f"The schema does not hold {name!r}"
        raise ValueError(msg)
    allowed = acceptable_categories(name, profile, age_then)
    if not allowed or segment["category"] in allowed:
        return False
    segment["category"] = canonical_category(name, profile, segment["category"])
    return True


def the_acuity_its_conversation_allows(segment: Dict[str, Any], context: Any) -> Optional[str]:
    """How long the complaint in one conversation has been running, as its own kind reads it.

    A live presentation takes the reading the schema derives from the condition and the patient's
    record. A conversation about a past visit takes the reading of the visit it is about, and a
    routine look-back where it is about none.

    Args:
        segment: The conversation.
        context: The patient's rules context.

    Returns:
        The reading, or `None` where the schema has none to give.
    """
    if segment["discussion_type"] in PRESENTING_TYPES:
        return expected_acuity(segment, profile_for(segment["specific_condition_name"]), context)
    cites = segment.get("linked_emr_event_indices") or []
    visit = context.events_by_index.get(cites[0]) if cites else None
    return str((visit["metadata"] or {}).get("acuity") or "") if visit else A_ROUTINE_LOOK_BACK


def the_acuity_settled(segment: Dict[str, Any], context: Any) -> bool:
    """Give one segment the acuity its conversation allows, and the tier derived from it, in place.

    Only a reading the rule faults is moved: a look-back may read as a routine look-back whatever
    its visit was graded, and that is the corpus's own convention rather than a drift.

    Args:
        segment: The conversation, corrected in place.
        context: The patient's rules context.

    Returns:
        Whether the reading changed.
    """
    if not acuity_misstated(segment, profile_for(segment["specific_condition_name"]), context):
        return False
    settled = the_acuity_its_conversation_allows(segment, context)
    if not settled or settled == segment["acuity"]:
        return False
    segment["acuity"] = settled
    segment["complexity"] = derive_complexity_tier(
        AcuityLevel(settled),
        ComorbidityBurden(context.patient["baseline_comorbidity_burden"])).value
    return True


def the_topic_settled(segment: Dict[str, Any], patient: Dict[str, Any],
                      row: AsTheTopicIsTheLooseEnd) -> None:
    """Rename one segment's topic to the condition its citation is about, in place.

    The brief's opening sentence names the condition, so it is rebuilt from the generator's own
    template with the visit quotation the standing opener already held.

    Args:
        segment: The conversation, corrected in place.
        patient: The patient it belongs to.
        row: The reading by hand.

    Raises:
        ValueError: If the segment does not carry the condition the row says it does.
    """
    if segment["specific_condition_name"] != row.was:
        msg = f"{row.mrn} {row.segment_id} no longer names {row.was!r}"
        raise ValueError(msg)
    segment["specific_condition_name"] = row.instead
    details = str(segment.get("details") or "")
    kind = the_kind_a_brief_opens_as(details)
    closes = the_opener_runs_to(details, kind) if kind else None
    if closes is not None:
        quote = the_visit_the_opener_quotes(details, kind)
        segment["details"] = the_opener_written(segment, patient, quote) + details[closes:]


def the_reading_in_the_brief_settled(segment: Dict[str, Any]) -> bool:
    """Make one brief state the severity and the acuity its own fields now hold, in place.

    The helper that owns that clause writes both halves of it. A brief with no such clause, which
    is every conversation that is not a live presentation, is returned untouched.

    Args:
        segment: The conversation, whose brief is corrected in place.

    Returns:
        Whether the clause changed.
    """
    before = str(segment.get("details") or "")
    the_severity_clause_settled(segment)
    return str(segment.get("details") or "") != before


def the_record_settled(patient: Dict[str, Any], record: Dict[str, Any],
                       encounters: Any) -> Dict[str, int]:
    """Settle every grading the schema can now read on one record, in place.

    Args:
        patient: The patient the conversations belong to.
        record: Their conversations, corrected in place.
        encounters: Their visits.

    Returns:
        How many categories, acuities and topics moved.
    """
    context = build_patient_context(patient, encounters or [])
    counted = {"categories": 0, "acuities": 0, "topics": 0, "briefs": 0}
    mine = False
    for session in record.get("sessions") or []:
        scope = segment_scope(context, session)
        for segment in session.get("segments") or []:
            if segment["specific_condition_name"] not in THE_NAMES_THE_SCHEMA_GAINED:
                continue
            mine = True
            row = next((one for one in AS_THE_TOPIC_IS_THE_LOOSE_END
                        if (one.mrn, one.session_id, one.segment_id)
                        == (patient["mrn_no"], session["session_id"], segment["segment_id"])), None)
            if row is not None:
                the_topic_settled(segment, patient, row)
                the_category_settled(segment, scope.age_then)
                the_session_rebuilt(record, f"{session['session_id']}/{segment['segment_id']}")
                counted["topics"] += 1
                continue
            counted["categories"] += the_category_settled(segment, scope.age_then)
            counted["acuities"] += the_acuity_settled(segment, context)
            counted["briefs"] += the_reading_in_the_brief_settled(segment)
    # The complexity tier a changed acuity moves, and the condition a renamed topic moves, are
    # both stated in prose elsewhere in the brief -- the background-illness clause and the clause
    # naming the other segments of the sitting -- so the pass that owns every derived clause puts
    # the record's briefs back to what its fields say.
    if mine:
        counted["briefs"] += sum(the_briefs_settled(patient, record).values())
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's gradings against the schema as it now stands."""
    patients_file, seed_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    encounters = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted = {"segments filed under the category their condition belongs to": 0,
               "segments reading as long as their own conversation allows": 0,
               "segments whose topic followed the visit they cite": 0,
               "clauses of a brief that followed a field": 0}
    for patient in patients:
        mrn = patient["mrn_no"]
        moved = the_record_settled(patient, seeds.get(mrn) or {}, encounters.get(mrn))
        counted["segments filed under the category their condition belongs to"] += moved[
            "categories"]
        counted["segments reading as long as their own conversation allows"] += moved["acuities"]
        counted["segments whose topic followed the visit they cite"] += moved["topics"]
        counted["clauses of a brief that followed a field"] += moved["briefs"]
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let the schema grade every condition a conversation names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
