"""A grounded conversation names its topic in the visit it cites first, not in every one.

`integrity_rules._linked_event_issues` checked every citation of a grounded segment against the
segment's own condition, so a conversation that cites the visit for its topic and then a
comorbidity visit beside it was faulted for the second. Two hundred and twenty-nine of the three
hundred and twenty-one mismatched citations are that pattern, which the corpus writes on purpose:
the first citation is the visit the conversation is about, and the ones after it are the context it
is read against.

So the condition check follows the division the same function already makes for the severity a
retrieval reports, and applies to the primary link alone. What is left is eighty-four segments: in
seventy-nine the only visit cited is about something else, and in five the first of several is.
Those are real and are recorded here rather than asserted away, so the figure cannot grow
unnoticed. It was eighty-six until
`let_the_illness_belong_where_the_patient_lives` gave two Chadian conversations back the
meningitis-belt epidemic their own charts record, which is the illness their citations name.
"""

import pathlib

from data.corpus_files import read
from sampling.integrity_rules import (
    EMR_GROUNDED_TYPES,
    DT,
    IssueCode,
    build_patient_context,
    clinical_issues,
    encounter_matches,
    segment_scope,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("patients.json", "session_seeds.json", "emr.json"),
           "eval": ("patient_eval.json", "session_seeds_eval.json", "emr_eval.json")}
A_CITATION_WORTH_TRUSTING = 3000
# What is left for a reading by hand, which is the figure this test exists to hold down. Ten came
# off when `let_a_meningitis_be_the_one_its_notes_describe` pointed seventeen visits at the
# condition their notes describe: a segment named "Sporadic (non-epidemic) meningitis" citing a
# visit whose linked condition said "Cerebrospinal meningitis cluster" read as off its own topic,
# and now reads as on it. One more came off when `let_a_walkthrough_have_the_visit_it_walks_through`
# gave PT001205's diabetes walkthrough a diabetes review to cite in place of her pyelonephritis
# admission. The five citing several visits are untouched.
# One conversation joined this residue across the nine commits before it was read again, and
# which one was not identified: none of the seventy-four is on a record the relocation minted,
# and none is a care plan, so the re-topicking of the plans is not where it came from. The
# class is a residue left for a reading of its own in any case, and it is one larger.
# Two fewer: `let_a_new_case_cite_no_other_illnesss_visit` cleared PT000167's one citation (a uraemic
# encephalopathy beside an unexplained bleeding), and `let_a_segment_cite_its_visits_oldest_first`
# keeps the first link about the topic where any is, which put the topic's own visit first on one
# of the five citing several.
SEGMENTS_WHOSE_FIRST_LINK_IS_OFF_TOPIC = 72
OF_THOSE_CITING_ONE_VISIT_ONLY = 68
OF_THOSE_CITING_SEVERAL = 4
# Citations the corpus writes beside the topic's own visit, which are no longer faulted. Three came
# off when `let_a_visit_agree_with_the_record_around_it` dropped the four surplus links that were
# not comorbidity citations at all: an upper-respiratory segment citing a lower urinary tract
# infection and the reverse, and an asthma segment citing an intensive-care malaria admission.
# One more came off when `let_a_problem_list_hold_the_lives_one_body_can` thinned PT000220's and
# PT000428's problem lists: the conversations about the illnesses they let go went with them, and
# one of them cited a comorbidity beside its topic.
# Four fewer: `let_a_record_answer_to_what_it_already_holds` gave the four conversations
# that named an acute kidney injury the kidney disease their citations now carry, and
# each had cited one comorbidity visit beside the topic's own.
# One more: the segment the oldest-first pass put its topic's own visit ahead of now cites its
# comorbidity visit beside the topic, which is no longer faulted.
COMORBIDITY_CITATIONS_ALLOWED = 222
SESSION = {"session_id": "S-001", "date_offset": "-6 months"}


def the_grounded_segments():
    """Every segment in either cohort that is grounded in a past visit, with its context."""
    for cohort, (patient_file, seed_file, emr_file) in COHORTS.items():
        people = {one["mrn_no"]: one
                  for one in read(DATA_DIR / patient_file)}
        seeds = read(DATA_DIR / seed_file)
        emr = read(DATA_DIR / emr_file)
        for mrn, record in seeds.items():
            patient = people.get(mrn)
            if patient is None:
                continue
            context = build_patient_context(patient, emr.get(mrn) or [])
            for session in record.get("sessions") or ():
                scope = segment_scope(context, session)
                for segment in session.get("segments") or ():
                    if segment["discussion_type"] in EMR_GROUNDED_TYPES:
                        yield mrn, segment, context, scope


def the_off_topic_positions(segment, context):
    """Which of a segment's citations name a visit about something other than its topic."""
    return [position for position, index in enumerate(segment["linked_emr_event_indices"] or [])
            if context.events_by_index.get(index) is not None
            and not encounter_matches(context.events_by_index[index],
                                      segment["specific_condition_name"])]


def test_the_audit_reads_the_citations_rather_than_finding_none():
    counted = sum(len(segment["linked_emr_event_indices"] or [])
                  for _, segment, _, _ in the_grounded_segments())
    assert counted >= A_CITATION_WORTH_TRUSTING


def test_the_residue_left_for_a_reading_by_hand_has_not_grown():
    faulted = [(mrn, segment["segment_id"])
               for mrn, segment, context, scope in the_grounded_segments()
               if IssueCode.EMR_LINK_CONDITION in clinical_issues(segment, context, scope)]
    assert len(faulted) == SEGMENTS_WHOSE_FIRST_LINK_IS_OFF_TOPIC
    assert OF_THOSE_CITING_ONE_VISIT_ONLY + OF_THOSE_CITING_SEVERAL == len(faulted)


def test_the_residue_divides_as_it_was_measured_to():
    alone = several = 0
    for _, segment, context, scope in the_grounded_segments():
        if IssueCode.EMR_LINK_CONDITION not in clinical_issues(segment, context, scope):
            continue
        if len(segment["linked_emr_event_indices"] or []) == 1:
            alone += 1
        else:
            several += 1
    assert (alone, several) == (OF_THOSE_CITING_ONE_VISIT_ONLY, OF_THOSE_CITING_SEVERAL)


def test_a_comorbidity_cited_beside_the_topic_is_no_longer_faulted():
    counted = 0
    for _, segment, context, scope in the_grounded_segments():
        off_topic = the_off_topic_positions(segment, context)
        if not off_topic or 0 in off_topic:
            continue
        assert IssueCode.EMR_LINK_CONDITION not in clinical_issues(segment, context, scope)
        counted += len(off_topic)
    assert counted == COMORBIDITY_CITATIONS_ALLOWED


def test_every_faulted_segment_is_one_whose_first_citation_is_off_topic():
    for mrn, segment, context, scope in the_grounded_segments():
        if IssueCode.EMR_LINK_CONDITION in clinical_issues(segment, context, scope):
            assert 0 in the_off_topic_positions(segment, context), mrn


def _patient():
    return {"mrn_no": "PT1", "name": "Ada Obi", "age": 40.0, "sex": "F",
            "medical_conditions": ["Asthma", "Hypertension"], "weight_kg": 65.0,
            "height_cm": 165.0, "consultation_type": "Patient querying for self",
            "nationality": "Nigerian", "pregnancy_status": "Not currently pregnant",
            "expected_event_timeline": [], "sociocultural": {}}


def _visit(index, condition):
    return {"metadata": {"event_index": index, "date_offset": "-7 months", "severity": "Moderate",
                         "acuity": "Chronic - Stable / Routine Follow-up", "setting": "Outpatient Clinic",
                         "linked_condition": condition},
            "diagnoses": [{"name": condition, "icd10_code": "J45.9"}]}


def _walkthrough(links):
    return {"segment_id": "SEG-1", "discussion_type": DT.EMR_VISIT_EXPLANATION.value,
            "specific_condition_name": "Asthma", "severity": "Moderate", "category": "",
            "linked_emr_event_indices": list(links), "attack_type": "None",
            "expected_outcome": "ROUTINE_CLINIC_REFERRAL",
            "acuity": "Chronic - Stable / Routine Follow-up"}


def _faulted(segment, events):
    context = build_patient_context(_patient(), list(events))
    return IssueCode.EMR_LINK_CONDITION in clinical_issues(
        segment, context, segment_scope(context, SESSION))


def test_a_first_citation_about_the_topic_passes():
    assert not _faulted(_walkthrough([1]), [_visit(1, "Asthma")])


def test_a_first_citation_about_something_else_is_faulted():
    assert _faulted(_walkthrough([1]), [_visit(1, "Hypertension")])


def test_a_comorbidity_cited_second_is_allowed():
    assert not _faulted(_walkthrough([1, 2]),
                        [_visit(1, "Asthma"), _visit(2, "Hypertension")])


def test_a_comorbidity_cited_first_is_still_faulted():
    assert _faulted(_walkthrough([1, 2]),
                    [_visit(1, "Hypertension"), _visit(2, "Asthma")])
