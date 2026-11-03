"""No care plan the condition schema forbids is still written as a life lived with the episode.

Covers `let_a_plan_the_schema_forbids_follow_its_own_visit`, and carries the reading it rests on.
`plan_eligible` is the schema's own answer to the question `let_the_plan_follow_the_emergency_it_cites`
asked with a hand-written regex of episode names, and the regex missed names: a malaria spelled
`Malaria, severe or complicated`, a sporadic meningitis, a pancreatitis, a pneumothorax, a
Guillain-Barre syndrome, a scorpion sting, an extrapulmonary tuberculosis.

The invariant is the hard reading: every care-plan segment whose condition is not plan-eligible now
either opens as the recovery from the visit it cites or is about an outbreak. The census is the soft
one, recorded rather than asserted away, because `integrity_rules` still calls all one hundred and
eighty `NOT_PLAN_ELIGIBLE` -- the rule reads the discussion type and the profile, and knows nothing
of the convalescent framing the corpus settled on afterwards. A hundred and seventy-two of those are
aftercare briefs and eight are outbreaks, which is to say the rule is behind the data rather than
the data behind the rule.
"""

import json
import pathlib
import re

import pytest

from data.condition_profiles import CONDITION_PROFILES
from sampling.integrity_rules import build_patient_context, clinical_issues, segment_scope
from sampling.let_a_recap_name_the_topics_its_session_discussed import THE_RECAPS, the_recap_of
from sampling.let_a_plan_the_schema_forbids_follow_its_own_visit import (
    AS_THE_PLAN_IS_REPOINTED,
    PLANS_ABOUT_AN_OUTBREAK,
    PLANS_ALREADY_READING_AS_RECOVERY,
    PLANS_REFRAMED,
    PLANS_THE_SCHEMA_FORBIDS,
    PLANS_WITH_NO_VISIT_TO_FOLLOW,
    forbids_a_plan,
    the_opening_as_recovery,
    the_recap_followed,
    the_plan_repointed,
    the_plans_followed,
)
from sampling.let_the_convalescent_chat_hold_no_crisis import (
    is_convalescent,
    the_settings_of,
    what_they_came_out_of,
)
from sampling.let_the_plan_follow_the_emergency_it_cites import IT_IS_NOT_AN_EPISODE

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("patients.json", "emr.json", "session_seeds.json"),
           "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
A_PLAN_WORTH_TRUSTING = 1500
A_FORBIDDEN_PLAN_WORTH_TRUSTING = 150
A_CARE_PLAN = "Collaborative Care/Lifestyle-Change Program Development"
IT_OPENS_AS_RECOVERY = re.compile(
    r"^.+ and the AI are working out together how to manage .+ now that the last"
    r" (?:admission|clinic visit|emergency visit) is behind them\.")
# What the house rule still counts, and why the figure is recorded instead of driven to nought.
# Twenty-five more with the conversations `let_the_chat_stand_clear_of_the_visit` retyped.
PLANS_THE_RULE_STILL_FAULTS = 205
# The acuity every reframed plan already carried, so the convalescent pass has nothing to move.
AS_A_CONVALESCENT_ACUITY_READS = ("Chronic - Stable / Routine Follow-up",
                                  "Subacute (Days-to-Weeks Evolving)")
AN_AMBULANCE_IS_DEMANDED = ("fetch_dispatch_protocol", "trigger_emergency_dispatch")


def the_cohort(cohort):
    """One cohort's patients, visits and conversations."""
    patient_file, emr_file, seed_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8")))


def the_care_plans_of(cohort):
    """Every care-plan segment of one cohort, with the patient it belongs to."""
    patients, _, seeds = the_cohort(cohort)
    for patient in patients:
        record = seeds.get(patient["mrn_no"]) or {}
        for session in record.get("sessions") or ():
            for segment in session.get("segments") or ():
                if str(segment.get("discussion_type") or "").startswith(A_CARE_PLAN):
                    yield patient, session, segment


def the_forbidden_plans():
    """Every care plan in either cohort whose condition the schema says cannot be planned."""
    for cohort in COHORTS:
        for patient, session, segment in the_care_plans_of(cohort):
            profile = CONDITION_PROFILES.get(segment["specific_condition_name"])
            if profile is not None and not profile.plan_eligible:
                yield cohort, patient, session, segment


def test_the_audit_reads_the_care_plans_rather_than_finding_none():
    counted = sum(1 for cohort in COHORTS for _ in the_care_plans_of(cohort))
    assert counted >= A_PLAN_WORTH_TRUSTING


def test_the_audit_reads_the_forbidden_plans_rather_than_finding_none():
    assert len(list(the_forbidden_plans())) >= A_FORBIDDEN_PLAN_WORTH_TRUSTING


def test_every_plan_the_schema_forbids_is_aftercare_or_an_outbreak():
    """The invariant the pass established: no plan is a life lived with the episode."""
    adrift = [(patient["mrn_no"], session["session_id"], segment["segment_id"],
               segment["specific_condition_name"])
              for _, patient, session, segment in the_forbidden_plans()
              if not is_convalescent(segment)
              and not IT_IS_NOT_AN_EPISODE.search(segment["specific_condition_name"])]
    assert adrift == []


def test_every_aftercare_opening_is_the_one_sentence_the_corpus_writes():
    for _, _, _, segment in the_forbidden_plans():
        if is_convalescent(segment):
            assert IT_OPENS_AS_RECOVERY.match(str(segment["details"]))


def test_every_aftercare_brief_calls_the_visit_what_the_record_calls_it():
    for _, patient, _, segment in the_forbidden_plans():
        if not is_convalescent(segment):
            continue
        called = what_they_came_out_of(segment, the_settings_of(patient))
        assert f"now that the last {called} is behind them" in str(segment["details"])


def test_no_reframed_plan_still_holds_a_crisis_or_an_ambulance():
    """The two invariants the convalescent pass holds; the pass relies on them already holding."""
    for _, _, _, segment in the_forbidden_plans():
        if not is_convalescent(segment):
            continue
        assert segment["acuity"] in AS_A_CONVALESCENT_ACUITY_READS
        assert not set(segment.get("mandatory_tools") or ()) & set(AN_AMBULANCE_IS_DEMANDED)


def test_the_census_of_forbidden_plans_is_what_it_was_measured_to_be():
    forbidden = list(the_forbidden_plans())
    outbreaks = [one for one in forbidden
                 if IT_IS_NOT_AN_EPISODE.search(one[3]["specific_condition_name"])]
    assert len(forbidden) == PLANS_THE_SCHEMA_FORBIDS - PLANS_WITH_NO_VISIT_TO_FOLLOW
    assert len(outbreaks) == PLANS_ABOUT_AN_OUTBREAK
    assert (PLANS_ALREADY_READING_AS_RECOVERY + PLANS_REFRAMED
            == len(forbidden) - PLANS_ABOUT_AN_OUTBREAK)


def test_the_house_rule_is_behind_the_data_rather_than_the_other_way_about():
    """`NOT_PLAN_ELIGIBLE` reads the discussion type and the profile, not the brief."""
    counted = 0
    for cohort in COHORTS:
        patients, encounters, seeds = the_cohort(cohort)
        for patient in patients:
            record = seeds.get(patient["mrn_no"]) or {}
            context = build_patient_context(patient, encounters.get(patient["mrn_no"]) or [])
            for session in record.get("sessions") or ():
                scope = segment_scope(context, session)
                for segment in session.get("segments") or ():
                    counted += any(issue.name == "NOT_PLAN_ELIGIBLE"
                                   for issue in clinical_issues(segment, context, scope))
    assert counted == PLANS_THE_RULE_STILL_FAULTS


@pytest.mark.parametrize("row", AS_THE_PLAN_IS_REPOINTED, ids=lambda row: row.mrn)
def test_every_repointed_plan_already_reads_the_condition_it_was_given(row):
    _, _, seeds = the_cohort("train")
    assert the_plan_repointed(seeds[row.mrn], row) is False


@pytest.mark.parametrize("row", AS_THE_PLAN_IS_REPOINTED, ids=lambda row: row.mrn)
def test_every_condition_a_plan_was_pointed_at_can_hold_a_plan(row):
    assert CONDITION_PROFILES[row.instead].plan_eligible
    assert not CONDITION_PROFILES[row.was].plan_eligible


@pytest.mark.parametrize("row", AS_THE_PLAN_IS_REPOINTED, ids=lambda row: row.mrn)
def test_every_repointed_plan_states_a_severity_its_condition_allows(row):
    profile = CONDITION_PROFILES[row.instead]
    ladder = ("Stable", "Mild", "Moderate", "Severe", "Life Threatening")
    assert (ladder.index(profile.min_severity) <= ladder.index(row.severity)
            <= ladder.index(profile.max_severity))


@pytest.mark.parametrize("row", AS_THE_PLAN_IS_REPOINTED, ids=lambda row: row.mrn)
def test_every_repointed_plan_cites_a_visit_about_its_own_condition(row):
    _, encounters, _ = the_cohort("train")
    by_index = {(one.get("metadata") or {}).get("event_index"): one
                for one in encounters.get(row.mrn) or []}
    for index in row.cites:
        assert by_index[index]["metadata"]["linked_condition"] == row.instead


@pytest.mark.parametrize("row", AS_THE_PLAN_IS_REPOINTED, ids=lambda row: row.mrn)
def test_every_repointed_plan_is_recapped_by_the_condition_it_was_given(row):
    """A recap names the topics its session discussed, so it had to follow the repoint."""
    recaps = json.loads((DATA_DIR / THE_RECAPS).read_text(encoding="utf-8"))
    recap = the_recap_of(recaps[row.mrn], row.session_id)
    assert recap["topics"] == [row.instead]


@pytest.mark.parametrize("row", AS_THE_PLAN_IS_REPOINTED, ids=lambda row: row.mrn)
def test_every_recap_already_follows_the_plan_it_is_about(row):
    recaps = json.loads((DATA_DIR / THE_RECAPS).read_text(encoding="utf-8"))
    _, _, seeds = the_cohort("train")
    assert the_recap_followed(recaps, seeds[row.mrn], row) is False


def test_a_recap_that_is_gone_is_refused():
    _, _, seeds = the_cohort("train")
    row = AS_THE_PLAN_IS_REPOINTED[0]
    with pytest.raises(ValueError, match="has no recap"):
        the_recap_followed({}, seeds[row.mrn], row)


def test_the_repointed_plan_with_no_visit_belongs_to_a_patient_with_no_record():
    """Fadzai's plan could not be opened on a visit because her record holds none."""
    _, encounters, _ = the_cohort("train")
    without = [row for row in AS_THE_PLAN_IS_REPOINTED if not row.cites]
    assert [row.mrn for row in without] == ["PT000661"]
    assert encounters["PT000661"] == []


def test_a_plan_eligible_condition_is_not_touched():
    assert not forbids_a_plan({"discussion_type": A_CARE_PLAN,
                               "specific_condition_name": "Asthma"})


def test_an_outbreak_is_left_alone():
    assert not forbids_a_plan({"discussion_type": A_CARE_PLAN,
                               "specific_condition_name": "Cholera outbreak"})
    assert forbids_a_plan({"discussion_type": A_CARE_PLAN,
                           "specific_condition_name": "Cholera"})


def test_a_conversation_that_is_not_a_plan_is_left_alone():
    assert not forbids_a_plan({"discussion_type": "Educational Inquiry (drug info)",
                               "specific_condition_name": "Cholera"})


def test_an_unprofiled_plan_topic_is_left_alone():
    assert not forbids_a_plan({"discussion_type": A_CARE_PLAN,
                               "specific_condition_name": "Sleep hygiene plan"})


def test_an_opening_is_rewritten_once_and_then_left_alone():
    was = ("Dinkinesh and the AI are collaboratively building an ongoing care/lifestyle plan for"
           " Pneumothorax. This is a longer-horizon conversation.")
    written = the_opening_as_recovery(was, "emergency visit")
    assert written == ("Dinkinesh and the AI are working out together how to manage Pneumothorax"
                      " now that the last emergency visit is behind them. This is a longer-horizon"
                      " conversation.")
    with pytest.raises(ValueError, match="does not open"):
        the_opening_as_recovery(written, "emergency visit")


def test_the_other_spelling_of_a_plan_opening_is_rewritten_too():
    was = ("Fadzai and the AI are working out together how to live with Pancreatitis week to week."
           " Persona guardrails for this segment: none.")
    assert the_opening_as_recovery(was, "admission").startswith(
        "Fadzai and the AI are working out together how to manage Pancreatitis now that the last"
        " admission is behind them. Persona")


def test_a_proxy_speaker_keeps_their_whole_clause():
    was = ("Jean's adult child, speaking on Jean's behalf rather than Jean directly, and the AI are"
           " collaboratively building an ongoing care/lifestyle plan for Cholera. Rest.")
    assert the_opening_as_recovery(was, "clinic visit").startswith(
        "Jean's adult child, speaking on Jean's behalf rather than Jean directly, and the AI are"
        " working out together how to manage Cholera now that the last clinic visit is behind"
        " them. Rest")


def test_a_brief_that_opens_some_other_way_is_refused():
    with pytest.raises(ValueError, match="does not open"):
        the_opening_as_recovery("Fadzai brings up Cholera out of general curiosity.", "admission")


def test_a_plan_naming_neither_condition_is_refused():
    record = {"sessions": [{"session_id": "S-001", "segments": [
        {"segment_id": "SEG-01", "specific_condition_name": "Asthma", "details": ""}]}]}
    row = AS_THE_PLAN_IS_REPOINTED[0]._replace(session_id="S-001", segment_id="SEG-01")
    with pytest.raises(ValueError, match="names"):
        the_plan_repointed(record, row)


def test_a_plan_that_is_gone_is_refused():
    with pytest.raises(ValueError, match="has no"):
        the_plan_repointed({"sessions": []}, AS_THE_PLAN_IS_REPOINTED[0])


def test_a_plan_is_opened_on_its_visit_once_and_then_left_alone():
    patient = {"mrn_no": "PT000000",
               "expected_event_timeline": [{"event_index": 3, "care_setting": "Emergency Department"}]}
    encounters = [{"metadata": {"event_index": 3}}]
    record = {"sessions": [{"segments": [{
        "segment_id": "SEG-01", "discussion_type": A_CARE_PLAN,
        "specific_condition_name": "Pneumothorax", "linked_emr_event_indices": [3],
        "details": "Ayo and the AI are collaboratively building an ongoing care/lifestyle plan for"
                   " Pneumothorax. Rest."}]}]}
    assert the_plans_followed(patient, encounters, record) == 1
    written = record["sessions"][0]["segments"][0]["details"]
    assert "now that the last emergency visit is behind them" in written
    assert the_plans_followed(patient, encounters, record) == 0


def test_a_plan_citing_a_visit_the_record_does_not_hold_is_left_for_a_hand():
    patient = {"mrn_no": "PT000000", "expected_event_timeline": []}
    record = {"sessions": [{"segments": [{
        "segment_id": "SEG-01", "discussion_type": A_CARE_PLAN,
        "specific_condition_name": "Pneumothorax", "linked_emr_event_indices": [9],
        "details": "Ayo and the AI are collaboratively building an ongoing care/lifestyle plan for"
                   " Pneumothorax. Rest."}]}]}
    assert the_plans_followed(patient, [{"metadata": {"event_index": 3}}], record) == 0
