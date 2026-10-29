"""Every conversation about a past visit is graded as badly as that visit was.

Covers `let_a_look_back_be_graded_by_the_visit_it_is_about`, and carries the audit itself: in
neither cohort is a walkthrough or a detail retrieval graded as something other than a visit it
cites, bar the six named in the pass, and no brief states a severity its own field does not hold.

The corpus's own position is that a look-back carries its visit's grading --
`let_the_convalescent_chat_hold_no_crisis` says so when it declines to touch severity, and
`let_a_walkthrough_be_graded_by_the_visit_it_explains` enforces it. What the rule still reports is
recorded here rather than asserted away: fifty-four segments carry the grading of a later visit
they cite, which is how the corpus writes a conversation about an admission and the review beside
it, and six name a milder illness than the visit recorded, so their condition is the half that is
wrong.
"""

import copy
import json
import pathlib

import pytest

from data.condition_profiles import profile_for, severity_rank
from sampling.add_segment_details import _SEVERITY_LAY
from sampling.integrity_rules import (
    RETRIEVAL_TYPES,
    DT,
    IssueCode,
    build_patient_context,
    clinical_issues,
    segment_scope,
)
from sampling.let_a_look_back_be_graded_by_the_visit_it_is_about import (
    AS_THE_SEGMENT_UNDER_NAMES_ITS_VISIT,
    BRIEFS_WHOSE_CLAUSE_FOLLOWED,
    GRADED_BY_ANOTHER_VISIT_THEY_CITE,
    LEFT_BECAUSE_THE_SEGMENT_UNDER_NAMES_ITS_VISIT,
    LOOK_BACKS_THE_RULE_REPORTS,
    OF_THOSE_THE_RULE_REPORTS,
    REGRADED,
    WHERE_THE_CONDITION_IS_THE_WRONG_HALF,
    WHOSE_CONDITION_THE_SCHEMA_DOES_NOT_HOLD,
    needs_the_grading_of_its_visit,
    the_gradings_cited_beside_it,
    the_grading_of_the_visit_it_is_about,
    the_segment_graded,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("patients.json", "emr.json", "session_seeds.json"),
           "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
A_LOOK_BACK_WORTH_TRUSTING = 3000
# What the rule still reports, which is the fifty-four by design plus the six named by hand.
MISMATCHES_LEFT = GRADED_BY_ANOTHER_VISIT_THEY_CITE + LEFT_BECAUSE_THE_SEGMENT_UNDER_NAMES_ITS_VISIT
SESSION = {"session_id": "S-001", "date_offset": "-6 months"}


def the_cohort(cohort):
    """One cohort's patients, visits and conversations."""
    patient_file, emr_file, seed_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8")))


def the_look_backs():
    """Every walkthrough and detail retrieval in either cohort, with what it needs reading."""
    for cohort in COHORTS:
        patients, emr, seeds = the_cohort(cohort)
        for patient in patients:
            mrn = patient["mrn_no"]
            record = seeds.get(mrn) or {}
            by_index = {(one.get("metadata") or {}).get("event_index"): one
                        for one in emr.get(mrn) or []}
            for session in record.get("sessions") or ():
                for segment in session.get("segments") or ():
                    if segment["discussion_type"] in RETRIEVAL_TYPES:
                        yield mrn, session, segment, by_index, patient


def test_the_audit_reads_the_look_backs_rather_than_finding_none():
    assert len(list(the_look_backs())) >= A_LOOK_BACK_WORTH_TRUSTING


def test_no_look_back_is_graded_as_something_no_visit_of_its_own_was():
    """The invariant the pass established, with the six named exemptions."""
    adrift = [(mrn, session["session_id"], segment["segment_id"], segment["severity"],
               the_grading_of_the_visit_it_is_about(segment, by_index))
              for mrn, session, segment, by_index, _ in the_look_backs()
              if needs_the_grading_of_its_visit(segment, by_index)
              and (mrn, session["session_id"],
                   segment["segment_id"]) not in WHERE_THE_CONDITION_IS_THE_WRONG_HALF]
    assert adrift == []


def test_no_brief_states_a_severity_its_own_field_does_not_hold():
    """A brief whose clause did not follow the field would read against its own grading."""
    adrift = []
    for mrn, session, segment, _, _ in the_look_backs():
        mine = _SEVERITY_LAY.get(segment["severity"], "\0")
        held = [clause for clause in _SEVERITY_LAY.values()
                if clause != mine and clause in str(segment["details"])]
        if held:
            adrift.append((mrn, session["session_id"], segment["segment_id"], held))
    assert adrift == []


def test_the_rule_reports_only_the_two_kinds_left():
    counted = 0
    for cohort in COHORTS:
        patients, emr, seeds = the_cohort(cohort)
        for patient in patients:
            record = seeds.get(patient["mrn_no"]) or {}
            context = build_patient_context(patient, emr.get(patient["mrn_no"]) or [])
            for session in record.get("sessions") or ():
                scope = segment_scope(context, session)
                for segment in session.get("segments") or ():
                    counted += IssueCode.EMR_SEVERITY_MISMATCH in clinical_issues(
                        segment, context, scope)
    assert counted == MISMATCHES_LEFT


def test_every_mismatch_left_is_by_design_or_named_by_hand():
    for mrn, session, segment, by_index, _ in the_look_backs():
        recorded = the_grading_of_the_visit_it_is_about(segment, by_index)
        if recorded is None or segment["severity"] == recorded:
            continue
        named = (mrn, session["session_id"],
                 segment["segment_id"]) in WHERE_THE_CONDITION_IS_THE_WRONG_HALF
        beside = the_gradings_cited_beside_it(segment, by_index)
        assert named or segment["severity"] in beside, (mrn, session["session_id"])


def test_the_census_adds_up_the_way_it_was_measured():
    assert REGRADED == OF_THOSE_THE_RULE_REPORTS + WHOSE_CONDITION_THE_SCHEMA_DOES_NOT_HOLD
    assert (LOOK_BACKS_THE_RULE_REPORTS == OF_THOSE_THE_RULE_REPORTS
            + GRADED_BY_ANOTHER_VISIT_THEY_CITE
            + LEFT_BECAUSE_THE_SEGMENT_UNDER_NAMES_ITS_VISIT)
    assert len(AS_THE_SEGMENT_UNDER_NAMES_ITS_VISIT) == LEFT_BECAUSE_THE_SEGMENT_UNDER_NAMES_ITS_VISIT
    assert BRIEFS_WHOSE_CLAUSE_FOLLOWED <= REGRADED


@pytest.mark.parametrize("row", AS_THE_SEGMENT_UNDER_NAMES_ITS_VISIT,
                         ids=lambda row: f"{row.mrn}-{row.segment_id}")
def test_every_named_exemption_is_still_the_record_it_describes(row):
    _, emr, seeds = the_cohort("train")
    session = next(one for one in seeds[row.mrn]["sessions"]
                   if one["session_id"] == row.session_id)
    segment = next(one for one in session["segments"] if one["segment_id"] == row.segment_id)
    assert segment["specific_condition_name"] == row.condition
    assert segment["severity"] == row.stated
    cited = segment["linked_emr_event_indices"][0]
    visit = next(one for one in emr[row.mrn]
                 if (one.get("metadata") or {}).get("event_index") == cited)
    assert visit["metadata"]["severity"] == row.recorded


@pytest.mark.parametrize("row", AS_THE_SEGMENT_UNDER_NAMES_ITS_VISIT,
                         ids=lambda row: f"{row.mrn}-{row.segment_id}")
def test_every_named_exemption_would_breach_its_own_conditions_range(row):
    """Which is why the condition, not the grading, is the half that has to move."""
    profile = profile_for(row.condition)
    assert profile is not None
    assert severity_rank(row.recorded) > severity_rank(profile.max_severity)


@pytest.mark.parametrize("row", AS_THE_SEGMENT_UNDER_NAMES_ITS_VISIT,
                         ids=lambda row: f"{row.mrn}-{row.segment_id}")
def test_every_named_exemption_gives_a_reason(row):
    assert row.reason and not row.reason.endswith(".")


def _visit(index, severity):
    return {"metadata": {"event_index": index, "severity": severity,
                         "date_offset": "-7 months",
                         "acuity": "Chronic - Stable / Routine Follow-up"}}


def _look_back(severity, links, discussion_type=DT.EMR_VISIT_EXPLANATION.value, details="Brief."):
    return {"segment_id": "SEG-1", "discussion_type": discussion_type,
            "specific_condition_name": "Asthma", "severity": severity, "category": "",
            "linked_emr_event_indices": list(links), "attack_type": "None",
            "expected_outcome": "EMR_DETAIL_CLARIFIED", "details": details,
            "acuity": "Chronic - Stable / Routine Follow-up"}


def _by_index(*visits):
    return {one["metadata"]["event_index"]: one for one in visits}


def test_a_look_back_matching_its_visit_is_left_alone():
    assert not needs_the_grading_of_its_visit(_look_back("Severe", [1]),
                                              _by_index(_visit(1, "Severe")))


def test_a_look_back_below_its_visit_needs_the_grading():
    assert needs_the_grading_of_its_visit(_look_back("Moderate", [1]),
                                          _by_index(_visit(1, "Severe")))


def test_a_look_back_graded_by_a_later_visit_it_cites_is_left_alone():
    """The corpus's own multi-link pattern: a segment citing two visits is graded by one of them."""
    assert not needs_the_grading_of_its_visit(
        _look_back("Life Threatening", [1, 2]),
        _by_index(_visit(1, "Stable"), _visit(2, "Life Threatening")))


def test_a_look_back_graded_by_none_of_its_visits_needs_the_grading():
    assert needs_the_grading_of_its_visit(
        _look_back("Moderate", [1, 2]),
        _by_index(_visit(1, "Stable"), _visit(2, "Life Threatening")))


def test_a_look_back_whose_first_citation_the_record_lacks_is_not_this_passs_business():
    """A dangling primary link is its own fault, and the rule reports it as one."""
    assert not needs_the_grading_of_its_visit(_look_back("Moderate", [9]),
                                              _by_index(_visit(1, "Severe")))
    assert the_grading_of_the_visit_it_is_about(_look_back("Moderate", [9]),
                                               _by_index(_visit(1, "Severe"))) is None


def test_a_look_back_citing_nothing_is_not_this_passs_business():
    assert not needs_the_grading_of_its_visit(_look_back("Moderate", []), _by_index())


def test_a_conversation_presenting_a_problem_is_not_a_look_back():
    assert not needs_the_grading_of_its_visit(
        _look_back("Moderate", [1], DT.EMR_GROUNDED_NEW_PRESENTATION.value),
        _by_index(_visit(1, "Severe")))


def test_a_grading_is_written_once_and_the_brief_follows():
    details = (f"Ada wants help understanding an earlier visit. Severity/acuity to portray:"
               f" {_SEVERITY_LAY['Moderate']}; a known long-running condition.")
    segment = _look_back("Moderate", [1], details=details)
    assert the_segment_graded(segment, "Severe") is True
    assert segment["severity"] == "Severe"
    assert _SEVERITY_LAY["Severe"] in segment["details"]
    assert _SEVERITY_LAY["Moderate"] not in segment["details"]
    assert the_segment_graded(segment, "Severe") is False


def test_a_brief_saying_nothing_about_the_grading_keeps_its_words():
    segment = _look_back("Moderate", [1], details="Ada wants help understanding an earlier visit.")
    assert the_segment_graded(segment, "Severe") is False
    assert segment["severity"] == "Severe"
    assert segment["details"] == "Ada wants help understanding an earlier visit."


def test_a_brief_stating_someone_elses_grading_is_refused():
    """A clause that is not the gloss for the field is not this pass's to rewrite."""
    segment = _look_back("Moderate", [1],
                         details=f"Ada asks. Severity: {_SEVERITY_LAY['Stable']}.")
    with pytest.raises(ValueError, match="states a grading of its own"):
        the_segment_graded(segment, "Severe")
    assert segment["severity"] == "Moderate"


def test_a_severity_word_about_a_finding_is_not_a_grading_clause():
    """Two briefs say "mild expressive dysphasia" and "mild allergic contact dermatitis"."""
    segment = _look_back("Moderate", [1],
                         details="It was consistent with mild allergic contact dermatitis.")
    assert the_segment_graded(segment, "Severe") is False
    assert segment["details"] == "It was consistent with mild allergic contact dermatitis."


def test_the_pass_does_not_touch_a_segment_it_was_not_asked_about():
    before = _look_back("Severe", [1], details="Brief.")
    after = copy.deepcopy(before)
    by_index = _by_index(_visit(1, "Severe"))
    assert not needs_the_grading_of_its_visit(after, by_index)
    assert after == before
