"""Every condition a conversation names is one the schema holds a profile for.

Covers `let_the_schema_grade_every_condition_a_chat_names` and the thirty-one profiles it answers
for, and carries the audit itself: in neither cohort does a segment name a condition
`profile_for` cannot read, which is what made `clinical_issues` stop before every later check for
eighty-eight segments.

The figures the schema addition moved are recorded here rather than asserted away: the stale-
citation class fell from a hundred and twenty to a hundred and nine, because a citation to a visit
for a lifelong condition is never stale and thirty-seven of those visits now say the condition is
chronic. One citation reaching five hundred and seventy days back is left in that class on purpose.
"""

import json
import pathlib

import pytest

from data.condition_profiles import CONDITION_PROFILES, SEVERITY_ORDER, profile_for, severity_rank
from sampling.integrity_rules import (
    IssueCode,
    acceptable_categories,
    acuity_misstated,
    build_patient_context,
    clinical_issues,
    segment_scope,
)
from sampling.let_the_schema_grade_every_condition_a_chat_names import (
    ACUITIES_SETTLED,
    CLAUSES_OF_A_BRIEF_THAT_FOLLOWED,
    AS_THE_TOPIC_IS_THE_LOOSE_END,
    CATEGORIES_SETTLED,
    CITATIONS_ANSWERED_BY_RENAMING_THE_TOPIC,
    CITATIONS_REACHING_TOO_FAR_BACK,
    NAMES_THE_SCHEMA_GAINED,
    PATIENTS_WHOSE_SEGMENTS_IT_COULD_NOT_READ,
    SEGMENTS_THE_RULE_COULD_NOT_READ,
    STALE_CITATIONS_SETTLED_BY_THE_SCHEMA,
    THE_NAMES_THE_SCHEMA_GAINED,
    the_acuity_its_conversation_allows,
    the_category_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("patients.json", "session_seeds.json", "emr.json"),
           "eval": ("patient_eval.json", "session_seeds_eval.json", "emr_eval.json")}
A_SEGMENT_WORTH_TRUSTING = 10000


def the_segments():
    """Every segment in either cohort, with the patient's rules context and the segment's scope."""
    for patient_file, seed_file, emr_file in COHORTS.values():
        people = {one["mrn_no"]: one
                  for one in json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))}
        seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
        emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
        for mrn, record in seeds.items():
            patient = people.get(mrn)
            if patient is None:
                continue
            context = build_patient_context(patient, emr.get(mrn) or [])
            for session in record.get("sessions") or ():
                scope = segment_scope(context, session)
                for segment in session.get("segments") or ():
                    yield mrn, session, segment, context, scope


def test_the_audit_reads_the_segments_rather_than_finding_none():
    counted = sum(1 for _ in the_segments())
    assert counted >= A_SEGMENT_WORTH_TRUSTING


def test_no_segment_names_a_condition_the_schema_cannot_read():
    unread = [(mrn, segment["segment_id"], segment["specific_condition_name"])
              for mrn, _, segment, _, _ in the_segments()
              if profile_for(segment["specific_condition_name"]) is None]
    assert unread == []


def test_no_segment_is_faulted_for_an_unprofiled_condition():
    faulted = [(mrn, segment["segment_id"])
               for mrn, _, segment, context, scope in the_segments()
               if IssueCode.UNPROFILED_CONDITION in clinical_issues(segment, context, scope)]
    assert faulted == []


def test_every_segment_of_a_name_the_schema_gained_is_filed_where_it_belongs():
    misfiled = [(mrn, segment["segment_id"], segment["category"])
                for mrn, _, segment, _, scope in the_segments()
                if segment["specific_condition_name"] in THE_NAMES_THE_SCHEMA_GAINED
                and (allowed := acceptable_categories(
                    segment["specific_condition_name"],
                    profile_for(segment["specific_condition_name"]), scope.age_then))
                and segment["category"] not in allowed]
    assert misfiled == []


def test_every_segment_of_a_name_the_schema_gained_reads_as_its_conversation_allows():
    misread = [(mrn, segment["segment_id"], segment["acuity"])
               for mrn, _, segment, context, _ in the_segments()
               if segment["specific_condition_name"] in THE_NAMES_THE_SCHEMA_GAINED
               and acuity_misstated(segment,
                                    profile_for(segment["specific_condition_name"]), context)]
    assert misread == []


def test_the_citation_class_stands_where_the_schema_addition_left_it():
    """One citation reaches five hundred and seventy days back and is left in this class."""
    stale = sum(1 for _, _, segment, context, scope in the_segments()
                if IssueCode.EMR_LINK_STALE in clinical_issues(segment, context, scope))
    assert stale == CITATIONS_REACHING_TOO_FAR_BACK


def test_every_name_the_schema_gained_is_one_the_corpus_writes():
    named = {segment["specific_condition_name"] for _, _, segment, _, _ in the_segments()}
    assert set(THE_NAMES_THE_SCHEMA_GAINED) <= named


def test_every_name_the_schema_gained_has_a_profile_of_its_own():
    """A name the corpus uses is graded by the registry rather than by a pattern fallback."""
    for name in THE_NAMES_THE_SCHEMA_GAINED:
        assert name in CONDITION_PROFILES, name


def test_every_profile_the_schema_gained_states_a_band_the_corpus_fits():
    """The band of each new profile covers every severity the corpus writes under that name."""
    written = {name: set() for name in THE_NAMES_THE_SCHEMA_GAINED}
    for _, _, segment, _, _ in the_segments():
        if segment["specific_condition_name"] in written:
            written[segment["specific_condition_name"]].add(segment["severity"])
    for name, severities in written.items():
        profile = CONDITION_PROFILES[name]
        for severity in severities:
            if severity not in SEVERITY_ORDER:
                continue
            assert (severity_rank(profile.min_severity) <= severity_rank(severity)
                    <= severity_rank(profile.max_severity)), (name, severity)


def test_every_profile_the_schema_gained_names_a_category_a_segment_can_carry():
    for name in THE_NAMES_THE_SCHEMA_GAINED:
        assert CONDITION_PROFILES[name].category, name


def test_the_topic_read_by_hand_no_longer_names_what_it_did():
    named = {(mrn, session["session_id"], segment["segment_id"]):
             segment["specific_condition_name"]
             for mrn, session, segment, _, _ in the_segments()}
    for row in AS_THE_TOPIC_IS_THE_LOOSE_END:
        assert named[(row.mrn, row.session_id, row.segment_id)] == row.instead
        assert row.reason


def test_the_census_is_what_it_was_measured_to_be():
    """The figures the docstring states, so a later reader can check them against the corpus."""
    assert NAMES_THE_SCHEMA_GAINED == len(THE_NAMES_THE_SCHEMA_GAINED)
    assert (CATEGORIES_SETTLED + ACUITIES_SETTLED + CITATIONS_ANSWERED_BY_RENAMING_THE_TOPIC) == 25
    assert SEGMENTS_THE_RULE_COULD_NOT_READ == 88
    assert PATIENTS_WHOSE_SEGMENTS_IT_COULD_NOT_READ == 73
    assert STALE_CITATIONS_SETTLED_BY_THE_SCHEMA == 12
    assert CLAUSES_OF_A_BRIEF_THAT_FOLLOWED == 11
    assert len(AS_THE_TOPIC_IS_THE_LOOSE_END) == CITATIONS_ANSWERED_BY_RENAMING_THE_TOPIC


_A_WALKTHROUGH = "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)"
_A_PRESENTATION = "New Case Presentation -> Triage -> Recommendation/Booking"


class _Context:
    """Just enough of a rules context for the look-back reading, which reads only the visits."""

    def __init__(self, events):
        self.events_by_index = events
        self.patient = {"baseline_comorbidity_burden": "None"}


def _segment(discussion_type, cites):
    return {"segment_id": "SEG-01", "discussion_type": discussion_type,
            "specific_condition_name": "Chronic leg ulcer", "severity": "Moderate",
            "acuity": "Chronic - Stable / Routine Follow-up",
            "category": "Dermatology & Wound Care", "linked_emr_event_indices": list(cites)}


def _visit(index, acuity):
    return {"metadata": {"event_index": index, "acuity": acuity, "severity": "Moderate"}}


def test_a_look_back_reads_as_the_visit_it_is_about():
    context = _Context({1: _visit(1, "Acute / New Presentation")})
    assert the_acuity_its_conversation_allows(
        _segment(_A_WALKTHROUGH, [1]), context) == "Acute / New Presentation"


def test_a_look_back_about_no_visit_reads_as_a_routine_one():
    assert the_acuity_its_conversation_allows(
        _segment(_A_WALKTHROUGH, []), _Context({})) == "Chronic - Stable / Routine Follow-up"


def test_a_filing_the_rule_allows_is_left_alone():
    segment = _segment(_A_WALKTHROUGH, [])
    before = segment["category"]
    assert not the_category_settled(segment, 40.0)
    assert segment["category"] == before


def test_a_filing_the_rule_faults_is_moved_to_the_conditions_own():
    segment = _segment(_A_WALKTHROUGH, [])
    segment["category"] = "Pharmacology & Drug Queries"
    assert the_category_settled(segment, 40.0)
    assert segment["category"] == CONDITION_PROFILES["Chronic leg ulcer"].category


def test_a_condition_the_schema_does_not_hold_is_refused():
    segment = _segment(_A_WALKTHROUGH, [])
    segment["specific_condition_name"] = "Something nobody has ever been diagnosed with"
    with pytest.raises(ValueError, match="does not hold"):
        the_category_settled(segment, 40.0)
