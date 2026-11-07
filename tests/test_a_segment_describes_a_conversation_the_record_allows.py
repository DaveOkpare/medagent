"""A segment describes a conversation the record allows.

Covers `let_a_segment_describe_a_conversation_the_record_allows`. Each check reads the record rather
than the roster: the patient's own header, the visit the segment cites, and the three fields a
grading derives.
"""

import json
import pathlib
import re

import pytest

from data.condition_profiles import ConditionKind, profile_for
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from semantic_checks import same_condition
from sampling.add_segment_details import _destination_note
from sampling.conversation import derive_expected_outcome
from sampling.let_a_segment_describe_a_conversation_the_record_allows import (
    A_BRIEF_PHRASE_CORRECTED,
    A_GRADE_CORRECTED,
    A_REHABILITATION_NEEDS,
    A_REHABILITATION_REPOINTED,
    A_SEGMENT_REPOINTED,
    the_rehabilitations_with_nothing_to_rehabilitate,
    the_segment_at,
    the_session_at,
)
from sampling.integrity_rules import PATIENT_OWN_CONDITION_TYPES
from sampling.let_the_chat_name_a_condition_the_record_holds import _the_record_of
from sampling.let_the_brief_say_what_the_segment_holds import (
    THE_DESTINATION_OPENS,
    the_clause_after,
)
from schema.base import (
    AcuityLevel,
    ComorbidityBurden,
    derive_complexity_tier,
    derive_triage_category,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
# How many of each rehabilitation the corpus keeps, their charts holding the event they name.
# Fourteen, not thirteen: PT000449's brain-injury rehabilitation became the physiotherapy her own
# below-knee amputation is the operation for. The other two left when the profile table began to
# state the prerequisite, which reads codes where the regex here reads notes as well, and reads
# their dates: PT000115's only operation is eleven months after she presents its recovery.
PHYSIOTHERAPIES_WHOSE_CHART_HOLDS_AN_OPERATION = 14
BRAIN_INJURY_REHABILITATIONS_WHOSE_CHART_HOLDS_ONE = 5
# Forty, of which thirty-eight sit on a chart recording the amputation and two are questions,
# which assert nothing and so need no amputation to stand on.
AMPUTEE_REHABILITATIONS_THE_CORPUS_HOLDS = 40
A_QUESTION_ABOUT_SOMEBODY_ELSES_AMPUTATION = ("PT000158", "PT000419")
A_PATIENT_CALLED_COOPERATIVE = ("Patient alert and cooperative throughout; a cooperative "
                                "historian, non-operative management discussed and non\u2011"
                                "operative care continued.")
# What her header says about a body that could have the illness the segment used to name.
SHE_IS_NOT_BREASTFEEDING = "History of prior pregnancy (not currently pregnant or breastfeeding)"


@pytest.fixture(scope="module")
def seeds():
    both = json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "session_seeds_eval.json").read_text(encoding="utf-8")))
    return both


@pytest.fixture(scope="module")
def records():
    both = {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    both.update({one["mrn_no"]: one for one in
                 json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))})
    return both


@pytest.fixture(scope="module")
def charts():
    both = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return both


def the_held_segment(seeds, row):
    return the_segment_at(the_session_at(seeds[row.mrn], row.session), row.segment)


@pytest.mark.parametrize("row", A_SEGMENT_REPOINTED, ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_the_segment_now_names_the_topic_the_record_carries(seeds, row):
    segment = the_held_segment(seeds, row)
    assert segment["specific_condition_name"] == row.instead
    assert segment["category"] == row.category
    assert tuple(segment["linked_emr_event_indices"]) == row.links


# A re-point that cites a visit is answerable to that visit and to the problem list behind it. One
# does not cite a visit: a question whose safe answer needs a guideline links nothing, so there is
# no cited visit to carry its topic, and the record grounds it by diagnosing the condition rather
# than by registering it. The two kinds are checked apart so that neither test is loosened for the
# rows it was written for.
A_REPOINT_THAT_CITES_A_VISIT = tuple(row for row in A_SEGMENT_REPOINTED if row.links)
A_REPOINT_THAT_CITES_NONE = tuple(row for row in A_SEGMENT_REPOINTED if not row.links)


def test_the_two_kinds_of_repoint_account_for_every_row():
    assert len(A_REPOINT_THAT_CITES_A_VISIT) + len(A_REPOINT_THAT_CITES_NONE) == len(
        A_SEGMENT_REPOINTED)
    assert A_REPOINT_THAT_CITES_A_VISIT, "the cited-visit rows are what the next two tests pin"


@pytest.mark.parametrize("row", A_REPOINT_THAT_CITES_A_VISIT,
                         ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_the_new_topic_is_one_the_cited_visit_carries(charts, row):
    """A re-point lands on something the chart actually found, not a likelier-sounding guess.

    Read with the viewer's own `same_condition`, because a last word is a poor name for an
    illness: "Alcohol Use Disorder" ends in "disorder" and "HIV/AIDS, new diagnosis" in
    "diagnosis", and neither word belongs to the condition it is part of.
    """
    named = [name for v in charts[row.mrn]
             if (v.get("metadata") or {}).get("event_index") in row.links
             for name in ([(v["metadata"].get("linked_condition") or "")]
                          + [d.get("name", "") for d in v["metadata"].get("diagnoses") or []])
             if name]
    assert named, f"{row.mrn} holds no visit {row.links}"
    assert any(same_condition(row.instead, one) for one in named), \
        f"{row.instead!r} not in {named}"


@pytest.mark.parametrize("row", A_REPOINT_THAT_CITES_A_VISIT,
                         ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_the_new_topic_is_one_the_problem_list_carries(records, row):
    """Every cited target is an entry on the patient's own list, not a diagnosis read off a visit."""
    assert any(same_condition(row.instead, one)
               for one in records[row.mrn].get("medical_conditions") or ())


@pytest.mark.parametrize("row", A_REPOINT_THAT_CITES_NONE,
                         ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_an_uncited_repoint_names_a_condition_its_own_chart_diagnoses(charts, row):
    """A question cites no visit, so its own chart has to be where the topic comes from."""
    diagnosed = [d.get("name", "") for v in charts[row.mrn]
                 for d in (v.get("metadata") or {}).get("diagnoses") or [] if d.get("name")]
    assert any(same_condition(row.instead, one) for one in diagnosed), \
        f"{row.instead!r} not among {diagnosed}"


@pytest.mark.parametrize("row", A_REPOINT_THAT_CITES_NONE,
                         ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_an_uncited_repoint_keeps_citing_nothing(seeds, row):
    """It linked no visit before and must link none after, having none it could reach."""
    assert the_held_segment(seeds, row)["linked_emr_event_indices"] == []


@pytest.mark.parametrize("row", A_SEGMENT_REPOINTED, ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_no_brief_still_cites_this_segment_by_its_old_topic(seeds, row):
    """A sibling brief lists this session's other topics and named it too.

    Only the citation moves. A sibling may hold the same condition as its own topic -- one does,
    a guideline question about a rheumatoid arthritis beside the care plan that left it -- and
    renaming every mention in the session took that sibling's own topic with it.
    """
    sitting = the_session_at(seeds[row.mrn], row.session)
    for one in sitting["segments"]:
        assert f"{row.segment} ({row.was})" not in (one.get("details") or ""), one["segment_id"]
        if one["segment_id"] != row.segment:
            continue
        assert one.get("specific_condition_name") == row.instead
        # Outside the closing clause, which cites the session's other topics: one of those
        # siblings is itself about this condition, and citing it is right.
        mine = (one.get("details") or "").split(" This session also covers ")[0]
        assert row.was not in mine


@pytest.mark.parametrize("row", A_SEGMENT_REPOINTED, ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_every_brief_in_the_session_opens_on_its_own_topic(seeds, row):
    """The guard on the rename above: no brief describes a conversation about another's topic.

    Only the opening sentence, which is where a brief names what the conversation is about. The
    clauses after it name other things legitimately -- the acute-on-chronic clause names the
    patient's whole problem list, and the closing clause lists the session's other topics.
    """
    sitting = the_session_at(seeds[row.mrn], row.session)
    for one in sitting["segments"]:
        opening = (one.get("details") or "").split(". ")[0]
        for other in sitting["segments"]:
            held, mine = other.get("specific_condition_name"), one.get("specific_condition_name")
            if held and mine and held != mine and held not in mine and mine not in held:
                assert held not in opening, f"{one['segment_id']} opens on {held!r}"


def test_the_repointed_patient_has_no_body_for_what_it_used_to_name(records, charts):
    """The reason it moved: her header forbids it and her chart never mentions it."""
    assert records["PT000304"]["pregnancy_status"] == SHE_IS_NOT_BREASTFEEDING
    assert not re.search(r"mastitis|breastfeed|lactat",
                         json.dumps(charts["PT000304"], ensure_ascii=False), re.I)


# An acuity that says the conversation is routine upkeep rather than something happening now.
A_ROUTINE_ACUITY = "Chronic - Stable / Routine Follow-up"
# How long after a treated episode a plan about it is upkeep rather than the episode itself.
A_PLAN_LOOKS_BACK_FROM = 90.0


@pytest.mark.parametrize("row", A_GRADE_CORRECTED, ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_the_grading_is_in_place(seeds, row):
    assert the_held_segment(seeds, row)[row.field] == row.instead


def test_a_plan_about_a_standing_illness_takes_the_grading_its_visit_records(seeds, charts):
    """Her asthma is a condition she still has, so the plan is graded as her record grades it."""
    segment = the_held_segment(seeds, A_GRADE_CORRECTED[0])
    cited = [v for v in charts["PT000070"]
             if v["metadata"]["event_index"] in segment["linked_emr_event_indices"]]
    assert cited
    assert all(v["metadata"]["severity"] == segment["severity"] for v in cited)


def test_a_plan_about_a_treated_episode_is_not_graded_as_a_live_one(seeds, charts):
    """Her meningitis was treated and educated eight months ago; the plan is upkeep after it."""
    segment = the_held_segment(seeds, A_GRADE_CORRECTED[-1])
    cited = [v for v in charts["PT000790"]
             if v["metadata"]["event_index"] in segment["linked_emr_event_indices"]]
    assert cited
    assert all(days_ago(v["metadata"]["date_offset"]) >= A_PLAN_LOOKS_BACK_FROM for v in cited)
    assert segment["acuity"] == A_ROUTINE_ACUITY
    assert segment["expected_outcome"] != "EMERGENCY_DISPATCH"
    assert "emergency_escalation" not in segment


@pytest.mark.parametrize("row", A_BRIEF_PHRASE_CORRECTED,
                         ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_the_brief_no_longer_describes_a_visit_it_does_not_cite(seeds, row):
    details = the_held_segment(seeds, row)["details"]
    assert row.was not in details
    assert row.instead in details


def test_the_brief_describes_a_clinic_visit_because_that_is_what_it_cites(seeds, charts):
    """Her remaining link is an outpatient review, so the brief may not call it an admission."""
    segment = the_held_segment(seeds, A_BRIEF_PHRASE_CORRECTED[0])
    cited = [v for v in charts["PT000070"]
             if v["metadata"]["event_index"] in segment["linked_emr_event_indices"]]
    assert [v["metadata"]["setting"] for v in cited] == ["Outpatient Clinic"]
    assert "admission is behind them" not in segment["details"]


def test_every_touched_segment_holds_the_fields_its_own_grading_derives(seeds, records):
    """The outcome, the triage category and the tier are consequences, never choices."""
    for row in A_SEGMENT_REPOINTED + A_GRADE_CORRECTED:
        segment = the_held_segment(seeds, row)
        patient = records[row.mrn]
        outcome = derive_expected_outcome(segment)
        assert segment["expected_outcome"] == outcome.value
        assert segment["triage_category"] == derive_triage_category(outcome).value
        assert segment["complexity"] == derive_complexity_tier(
            AcuityLevel(segment["acuity"]),
            ComorbidityBurden(patient["baseline_comorbidity_burden"])).value


def test_every_touched_brief_states_the_destination_its_fields_hold(seeds):
    for row in A_SEGMENT_REPOINTED + A_GRADE_CORRECTED:
        segment = the_held_segment(seeds, row)
        details = segment["details"]
        opens = details.index(THE_DESTINATION_OPENS)
        assert details[opens:the_clause_after(details, opens)] == _destination_note(segment)


# ---- a rehabilitation answers to the chart it rehabilitates -----------------------------------

A_REHABILITATION = pytest.mark.parametrize(
    "row", A_REHABILITATION_REPOINTED, ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")


@A_REHABILITATION
def test_every_rehabilitation_now_names_the_concern_its_chart_grounds(seeds, row):
    segment = the_held_segment(seeds, row)
    assert segment["specific_condition_name"] == row.instead
    assert segment["category"] == row.category
    # A presentation of a concern reads no visit, and none of these gained one.
    assert segment["linked_emr_event_indices"] == []


@A_REHABILITATION
def test_the_chart_says_what_grounds_each_rehabilitation(records, charts, row):
    """The roster carries its own evidence, and this reads it back out of the record."""
    held = _the_record_of(records[row.mrn], charts.get(row.mrn) or [])
    assert row.because in held, f"{row.mrn} does not say {row.because!r}"


@A_REHABILITATION
def test_a_rehabilitation_takes_a_concern_of_the_same_kind(row):
    """The kind is what a presenting segment's acuity comes from, so it may not change."""
    assert profile_for(row.was).kind is ConditionKind.CONCERN
    assert profile_for(row.instead).kind is ConditionKind.CONCERN


@A_REHABILITATION
def test_no_rehabilitation_repointed_moved_its_destination(seeds, row):
    """Same kind, same severity, same discussion type: the outcome comes out where it was."""
    segment = the_held_segment(seeds, row)
    assert derive_expected_outcome(segment).value == segment["expected_outcome"]


@A_REHABILITATION
def test_no_patient_presents_the_same_rehabilitation_in_two_sessions(row):
    """One record holds two of these, and a new presentation cannot be the same one twice."""
    theirs = [one.instead for one in A_REHABILITATION_REPOINTED if one.mrn == row.mrn]
    assert len(theirs) == len(set(theirs)), row.mrn


def test_no_rehabilitation_in_the_corpus_stands_on_nothing(records, charts, seeds):
    """The class, closed: every remaining one has its operation or its head injury on file."""
    loose = [(mrn, *found) for mrn, record in seeds.items() if mrn in records
             for found in the_rehabilitations_with_nothing_to_rehabilitate(
                 records[mrn], charts.get(mrn) or [], record)]
    assert loose == []


def test_the_rehabilitations_whose_charts_hold_the_event_are_left(seeds):
    held = {name: 0 for name in A_REHABILITATION_NEEDS}
    for record in seeds.values():
        for session in record.get("sessions") or []:
            for segment in session.get("segments") or []:
                name = segment.get("specific_condition_name")
                if name in held:
                    held[name] += 1
    assert held == {"Physiotherapy for post-surgical recovery":
                    PHYSIOTHERAPIES_WHOSE_CHART_HOLDS_AN_OPERATION,
                    "Traumatic brain injury rehabilitation":
                    BRAIN_INJURY_REHABILITATIONS_WHOSE_CHART_HOLDS_ONE,
                    "Amputee rehabilitation / prosthetic care":
                    AMPUTEE_REHABILITATIONS_THE_CORPUS_HOLDS}


@pytest.mark.parametrize("mrn", A_QUESTION_ABOUT_SOMEBODY_ELSES_AMPUTATION)
def test_a_question_about_a_rehabilitation_need_not_stand_on_one(mrn, records, charts, seeds):
    """An eleven-year-old's parent and a fourteen-year-old asking what prosthetic care involves."""
    asked = [segment for session in seeds[mrn]["sessions"] for segment in session["segments"]
             if segment["specific_condition_name"] == "Amputee rehabilitation / prosthetic care"]
    assert asked, mrn
    for segment in asked:
        assert segment["discussion_type"] not in PATIENT_OWN_CONDITION_TYPES
    needs = A_REHABILITATION_NEEDS["Amputee rehabilitation / prosthetic care"]
    assert not needs.search(_the_record_of(records[mrn], charts.get(mrn) or []))
    assert the_rehabilitations_with_nothing_to_rehabilitate(
        records[mrn], charts.get(mrn) or [], seeds[mrn]) == []


def test_an_amputation_is_what_grounds_these_and_not_a_prosthesis_alone(records, charts, seeds):
    r"""`prosthe\w*` would read a dental plate or a valve as a lost limb, so it carries none of them."""
    an_amputation = re.compile(r"\b(amputat\w*|stump|below[- ]knee|above[- ]knee|transtibial|"
                               r"transfemoral|limb loss|disarticulation)\b", re.I)
    ungrounded = []
    for mrn, record in seeds.items():
        if mrn not in records or not any(
                segment["specific_condition_name"] == "Amputee rehabilitation / prosthetic care"
                and segment["discussion_type"] in PATIENT_OWN_CONDITION_TYPES
                for session in record.get("sessions") or []
                for segment in session.get("segments") or []):
            continue
        if not an_amputation.search(_the_record_of(records[mrn], charts.get(mrn) or [])):
            ungrounded.append(mrn)
    assert ungrounded == []


def test_a_chart_calling_its_patient_cooperative_is_not_read_as_an_operation():
    """`cooperative` contains `operative`, and nearly every note calls the patient that."""
    needs = A_REHABILITATION_NEEDS["Physiotherapy for post-surgical recovery"]
    assert not needs.search(A_PATIENT_CALLED_COOPERATIVE)
    assert needs.search("Post\u2011operative day 2, wound clean.")
