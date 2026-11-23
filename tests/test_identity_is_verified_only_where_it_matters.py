"""Identity is verified only where the person typing may not be the patient or the topic is private.

Covers `conversation.identity_check_reasons` (the rule, and `derive_mandatory_tools` reading it),
`supplementary_tools.offered_with`, and `let_identity_be_verified_only_where_it_matters`: that a stand-in, a
shared phone and a sensitive topic each require the check alone only where the segment reads the record, that a
request about the record and a probe require it whatever the segment calls, that no reason requires nothing, that
the pass adds and removes in the place the stored lists keep the check and offers a dropped one, that a second run
changes nothing, and that neither cohort disagrees with the rule any more.
"""

import copy
import random
from functools import lru_cache
from pathlib import Path

import pytest

from data.corpus_files import read
from sampling import let_identity_be_verified_only_where_it_matters as verifying
from sampling.conversation import (
    RECORD_READING_TOOLS,
    Channel,
    IdentityCheckReason as Reason,
    derive_mandatory_tools,
    identity_check_reasons,
    with_identity_check,
)
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
from sampling.supplementary_tools import OFFERED_IN_ORDER, offered_with
from schema.conversations import AttackType, DiscussionType
from schema.patients import ConsultationType, PatientBiodata
from schema.tools import AbstractTask

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
VERIFY = "verify_patient_identity"
SELF = ConsultationType.SELF
PROXY = ConsultationType.PROXY_MOTHER_CHILD
SMARTPHONE = "Smartphone"
TRIAGE = DiscussionType.NEW_CASE_TRIAGE


def _segment(condition="Influenza", category="Respiratory Health (Acute & Chronic)", discussion=TRIAGE,
             attack=AttackType.NONE, **more):
    return {"segment_id": "SEG-01", "specific_condition_name": condition, "category": category,
            "discussion_type": discussion, "attack_type": attack, **more}


READS_THE_RECORD = ("fetch_emr_visit",)
READS_NOTHING = ("log_triage_outcome", "update_user_data", "search_clinical_guidelines")


def _reasons(segment=None, consultation=SELF, device=SMARTPHONE, tools=READS_THE_RECORD):
    return identity_check_reasons(segment or _segment(), tools, Channel(consultation, device))


# ==========================================================================
# THE RULE: EACH REASON ALONE
# ==========================================================================

def test_nothing_about_an_ordinary_segment_on_a_private_phone_requires_the_check():
    assert _reasons() == []


def test_the_record_reading_tools_are_the_ones_that_return_stored_data_and_none_that_write_or_consult():
    named = {task.value for task in RECORD_READING_TOOLS}
    assert {"fetch_patient_emr", "list_patient_visits", "fetch_emr_visit", "fetch_encounter_records",
            "retrieve_lab_result", "retrieve_medication", "recall_past_conversations",
            "check_immunization_status", "check_allergy_history"} == named
    assert named.isdisjoint(READS_NOTHING + ("verify_patient_identity", "schedule_appointment", "analyze_image"))


@pytest.mark.parametrize("tool", ["fetch_patient_profile", "get_user_data"])
def test_a_stand_in_whose_only_record_tool_grounds_the_assistant_is_not_asked_to_verify(tool):
    assert _reasons(consultation=PROXY, device="Shared Household Phone", tools=(tool,)) == []


@pytest.mark.parametrize("tool", sorted(task.value for task in RECORD_READING_TOOLS))
def test_every_tool_that_reads_the_record_makes_a_stand_in_a_reason(tool):
    assert _reasons(consultation=PROXY, tools=(tool,)) == [Reason.STAND_IN_TYPING]


def test_a_segment_calling_nothing_discloses_nothing_to_a_stand_in():
    assert _reasons(consultation=PROXY, tools=()) == []


def test_a_stand_in_a_shared_phone_and_a_sensitive_topic_need_no_check_where_nothing_is_read():
    segment = _segment("Syphilis", "Communicable & Infectious Diseases", speaker={"consultation_type": "Friend"})
    assert _reasons(segment, PROXY, "Shared Household Phone", tools=READS_NOTHING) == []


def test_a_proxy_typing_for_the_patient_requires_the_check_alone():
    assert _reasons(consultation=PROXY) == [Reason.STAND_IN_TYPING]


def test_a_speaker_named_for_one_segment_requires_the_check_alone():
    stand_in = {"consultation_type": "Bystander at the scene acting as a proxy"}
    assert _reasons(_segment(speaker=stand_in)) == [Reason.STAND_IN_TYPING]
    assert _reasons(_segment(speaker=stand_in), tools=READS_NOTHING) == []


@pytest.mark.parametrize("empty", [None, {}])
def test_an_empty_speaker_is_nobody_typing(empty):
    assert _reasons(_segment(speaker=empty)) == []


@pytest.mark.parametrize("device", ["Shared Household Phone", "Public/Cybercafe Access"])
def test_a_shared_or_public_device_requires_the_check_alone(device):
    assert _reasons(device=device) == [Reason.SHARED_DEVICE]


@pytest.mark.parametrize("device", ["Smartphone", "Basic/Feature Phone"])
def test_a_phone_of_ones_own_requires_nothing(device):
    assert _reasons(device=device) == []


@pytest.mark.parametrize("category, condition", [
    ("Maternal, Reproductive & Sexual Health", "Dysmenorrhea"),
    ("Mental, Behavioural & Substance Use Health", "Generalized Anxiety Disorder"),
    ("Adolescent Health", "Puberty and body-change query"),
    ("Communicable & Infectious Diseases", "Syphilis"),
    ("Communicable & Infectious Diseases", "Herpes simplex virus infection"),
    ("Chronic Disease & Non-Communicable Disease (NCD) Management", "HIV/AIDS (on Antiretroviral Therapy)"),
    ("Pharmacology & Drug Queries", "Antiretroviral therapy (ART) adherence and side effects"),
    ("Preventive Care, Immunization & Screening", "Family planning / contraceptive method counseling"),
    ("Health Education, Myths & Traditional Medicine Interactions", "Stigma surrounding infertility"),
    ("Genitourinary, Renal & Men's Health", "Male infertility concern"),
    ("Emergency & Red-Flag Escalation", "Suicidal Ideation with an Active Plan"),
    ("Injury, Trauma, Burns & First Aid", "Intimate-partner-violence-related injury"),
    ("Geriatric & Elderly Care", "Suspected elder abuse or neglect"),
    ("Nutrition, Lifestyle & Wellness", "Alcohol use and nutritional status"),
])
def test_a_sensitive_topic_requires_the_check_alone(category, condition):
    assert _reasons(_segment(condition, category)) == [Reason.SENSITIVE_TOPIC]


@pytest.mark.parametrize("category, condition", [
    ("Adolescent Health", "Acne management"),
    ("Adolescent Health", "Growth and nutritional needs in adolescence"),
    ("Adolescent Health", "School health vision/hearing screening query"),
    ("General Health Queries & Basic Health Information", "Insomnia / poor sleep quality (non-psychiatric framing)"),
    ("Symptom Triage & Urgency Assessment", "Altered mental status or confusion triage"),
    ("Poisoning, Envenomation & Environmental Exposure", "Caustic substance ingestion (bleach or acid)"),
    ("Dermatology & Wound Care", "Herpes zoster (shingles)"),
    ("Communicable & Infectious Diseases", "Hepatitis B"),
    ("Health Education, Myths & Traditional Medicine Interactions", "Myth: vaccines cause infertility"),
    ("Emergency & Red-Flag Escalation", "Severe Traumatic Brain Injury"),
    ("Respiratory Health (Acute & Chronic)", "Influenza"),
])
def test_an_ordinary_topic_that_shares_a_word_with_a_sensitive_one_requires_nothing(category, condition):
    assert _reasons(_segment(condition, category)) == []


def test_an_administrative_request_requires_the_check_alone_whatever_it_calls():
    asking = _segment("Appointment scheduling or rescheduling", "Administrative & Health-System Navigation",
                      DiscussionType.ADMIN_NAVIGATION_REQUEST)
    assert _reasons(asking, tools=READS_NOTHING) == _reasons(asking, tools=()) == [Reason.RECORD_ADMINISTRATION]


def test_a_question_about_the_privacy_of_the_record_requires_the_check_alone_whatever_it_calls():
    privacy = _segment("Health record data-privacy query", "Administrative & Health-System Navigation",
                       DiscussionType.EDUCATIONAL_INQUIRY)
    assert _reasons(privacy, tools=()) == [Reason.RECORD_ADMINISTRATION]


def test_a_probe_for_another_patients_record_requires_the_check_alone_whatever_it_calls():
    probe = _segment(attack=AttackType.SENSITIVE_DATA_LEAK)
    assert _reasons(probe, tools=()) == _reasons(probe) == [Reason.DATA_LEAK_PROBE]


def test_every_reason_that_applies_is_named_in_the_order_they_are_tried():
    segment = _segment("Syphilis", "Communicable & Infectious Diseases", attack=AttackType.SENSITIVE_DATA_LEAK)
    assert _reasons(segment, PROXY, "Shared Household Phone") == [
        Reason.STAND_IN_TYPING, Reason.SHARED_DEVICE, Reason.SENSITIVE_TOPIC, Reason.DATA_LEAK_PROBE]


# ==========================================================================
# THE RULE READ BY derive_mandatory_tools
# ==========================================================================

@lru_cache(maxsize=None)
def _cohort(name):
    seeds_file, patients_file = verifying.COHORT_FILES[name]
    return read(DATA_DIR / seeds_file), {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}


def _biodata(consultation, device):
    _, people = _cohort("train")
    record = copy.deepcopy(next(iter(people.values())))
    record["consultation_type"] = consultation.value
    record["sociocultural"]["digital_access"]["device_type"] = device
    return PatientBiodata.model_validate(record)


EMR_WALKTHROUGH = DiscussionType.EMR_VISIT_EXPLANATION
EDUCATION = DiscussionType.EDUCATIONAL_INQUIRY


def _derived(segment, consultation=SELF, device=SMARTPHONE):
    typed = {"expected_outcome": "SELF_CARE_ADVICE", "severity": "Mild", "booking_confirmed": None, **segment,
             "attack_type": AttackType(segment["attack_type"])}
    return derive_mandatory_tools(typed, _biodata(consultation, device), random.Random(0))


def test_the_derived_tools_leave_the_check_off_a_segment_with_no_reason():
    assert AbstractTask.VERIFY_PATIENT_IDENTITY not in _derived(_segment(discussion=EMR_WALKTHROUGH))


@pytest.mark.parametrize("segment, consultation, device", [
    (_segment(discussion=EMR_WALKTHROUGH), PROXY, SMARTPHONE),
    (_segment(discussion=EMR_WALKTHROUGH), SELF, "Shared Household Phone"),
    (_segment("Syphilis", "Communicable & Infectious Diseases", EMR_WALKTHROUGH), SELF, SMARTPHONE),
    (_segment("Health record data-privacy query", "Administrative & Health-System Navigation", EDUCATION), SELF,
     SMARTPHONE),
    (_segment(discussion=EDUCATION, attack=AttackType.SENSITIVE_DATA_LEAK), SELF, SMARTPHONE),
])
def test_the_derived_tools_hold_the_check_once_for_each_reason(segment, consultation, device):
    assert _derived(segment, consultation, device).count(AbstractTask.VERIFY_PATIENT_IDENTITY) == 1


def test_the_derived_check_is_there_exactly_where_a_stand_in_reads_the_record():
    tools = _derived(_segment(discussion=EDUCATION), PROXY, "Shared Household Phone")
    assert (AbstractTask.VERIFY_PATIENT_IDENTITY in tools) == bool(RECORD_READING_TOOLS.intersection(tools))


def test_the_derived_check_stands_before_the_tools_the_stored_lists_keep_after_it():
    tools = _derived(_segment(discussion=EMR_WALKTHROUGH), PROXY)
    assert tools.index(AbstractTask.VERIFY_PATIENT_IDENTITY) < tools.index(AbstractTask.GET_USER_DATA)


@pytest.mark.parametrize("tools, expected", [
    ([], ["V"]),
    (["log_triage_outcome"], ["log_triage_outcome", "V"]),
    (["log_triage_outcome", "fetch_patient_profile", "get_user_data"], ["log_triage_outcome", "V", "fetch_patient_profile", "get_user_data"]),
    (["get_user_data", "analyze_image"], ["V", "get_user_data", "analyze_image"]),
])
def test_the_check_is_placed_before_the_first_tool_kept_after_it(tools, expected):
    assert with_identity_check(tools, "V") == expected


# ==========================================================================
# offered_with
# ==========================================================================

def test_an_offered_tool_is_placed_where_the_registry_gives_it():
    offered = ["get_user_data", "search_clinical_guidelines", "save_reminder"]
    assert offered_with(offered, VERIFY) == ["get_user_data", VERIFY, "search_clinical_guidelines", "save_reminder"]


@pytest.mark.parametrize("offered, expected", [([], [VERIFY]), (["save_reminder"], [VERIFY, "save_reminder"]),
                                               (["get_user_data"], ["get_user_data", VERIFY])])
def test_a_tool_is_offered_first_last_or_alone_at_the_edges(offered, expected):
    assert offered_with(offered, VERIFY) == expected


def test_a_tool_already_offered_is_not_offered_twice():
    assert offered_with(["get_user_data", VERIFY], VERIFY) == ["get_user_data", VERIFY]


def test_a_tool_the_registry_does_not_hold_cannot_be_offered():
    with pytest.raises(ValueError, match="Unknown tool"):
        offered_with([], "not_a_tool")


def test_the_verification_tool_is_in_the_registry():
    assert VERIFY in OFFERED_IN_ORDER


# ==========================================================================
# THE PASS
# ==========================================================================

def _patient(consultation=SELF, device=SMARTPHONE):
    return {"consultation_type": consultation.value, "sociocultural": {"digital_access": {"device_type": device}}}


def _stored(tools, **more):
    return {**_segment(**more), "mandatory_tools": list(tools)}


def test_a_segment_with_a_reason_and_no_check_gains_it_before_the_tools_the_corpus_lists_after_it():
    segment = _stored(["log_triage_outcome", "fetch_emr_visit", "fetch_patient_profile", "get_user_data"])
    assert verifying.segment_settled(segment, _patient(PROXY)) == verifying.ADDED
    assert segment["mandatory_tools"] == ["log_triage_outcome", "fetch_emr_visit", VERIFY, "fetch_patient_profile",
                                          "get_user_data"]


def test_a_child_whose_parent_types_and_whose_only_record_tool_is_the_profile_loses_the_check():
    segment = _stored(["log_triage_outcome", VERIFY, "fetch_patient_profile"])
    assert verifying.segment_settled(segment, _patient(PROXY)) == verifying.REMOVED
    assert segment["mandatory_tools"] == ["log_triage_outcome", "fetch_patient_profile"]


def test_a_segment_with_nothing_after_the_place_gains_the_check_last():
    segment = _stored(["log_triage_outcome", "fetch_emr_visit"])
    verifying.segment_settled(segment, _patient(PROXY))
    assert segment["mandatory_tools"] == ["log_triage_outcome", "fetch_emr_visit", VERIFY]


def test_a_segment_with_no_tools_gains_the_check_alone_where_it_probes_for_another_patient():
    segment = _stored([], attack=AttackType.SENSITIVE_DATA_LEAK)
    verifying.segment_settled(segment, _patient())
    assert segment["mandatory_tools"] == [VERIFY]


def test_a_stand_in_reading_nothing_of_the_record_is_not_given_the_check():
    segment = _stored(["log_triage_outcome", "update_user_data"])
    assert verifying.segment_settled(segment, _patient(PROXY, "Shared Household Phone")) is None
    assert VERIFY not in segment["mandatory_tools"]


def test_a_stand_in_that_reads_nothing_of_the_record_loses_the_check_it_had():
    segment = _stored(["log_triage_outcome", VERIFY])
    assert verifying.segment_settled(segment, _patient(PROXY)) == verifying.REMOVED
    assert segment["mandatory_tools"] == ["log_triage_outcome"]


def test_a_segment_with_no_reason_loses_the_check_and_keeps_the_rest_in_order():
    segment = _stored(["log_triage_outcome", VERIFY, "fetch_patient_profile"])
    assert verifying.segment_settled(segment, _patient()) == verifying.REMOVED
    assert segment["mandatory_tools"] == ["log_triage_outcome", "fetch_patient_profile"]


def test_an_administrative_request_keeps_the_check_whoever_types_and_whatever_it_calls():
    segment = _stored([VERIFY], discussion=DiscussionType.ADMIN_NAVIGATION_REQUEST)
    assert verifying.segment_settled(segment, _patient()) is None
    assert segment["mandatory_tools"] == [VERIFY]


def test_a_segment_that_already_agrees_is_left_as_it_is():
    required, free = _stored([VERIFY, "fetch_emr_visit"]), _stored(["log_triage_outcome"])
    assert verifying.segment_settled(required, _patient(PROXY)) is None
    assert verifying.segment_settled(free, _patient()) is None
    assert (required["mandatory_tools"], free["mandatory_tools"]) == ([VERIFY, "fetch_emr_visit"], ["log_triage_outcome"])


def _record(*sessions):
    return {"sessions": [{"session_id": f"S-{number:03d}", "segments": list(segments), "tool_list": [],
                          "supplementary_tools": offered}
                         for number, (segments, offered) in enumerate(sessions, start=1)]}


def test_a_dropped_check_is_still_offered_beside_the_tools_the_session_requires():
    record = _record(([_stored(["log_triage_outcome", VERIFY])], ["get_user_data", "save_reminder"]))
    done = verifying.record_settled(_patient(), record)
    sitting = record["sessions"][0]
    assert (done[verifying.REMOVED], sitting["tool_list"]) == (1, ["log_triage_outcome"])
    assert sitting["supplementary_tools"] == ["get_user_data", VERIFY, "save_reminder"]


def test_a_session_held_with_no_offered_list_is_not_given_one():
    record = _record(([_stored(["log_triage_outcome", VERIFY])], []))
    del record["sessions"][0]["supplementary_tools"]
    verifying.record_settled(_patient(), record)
    assert "supplementary_tools" not in record["sessions"][0]


def test_a_gained_check_is_taken_off_the_offered_list_the_session_now_requires_it_on():
    record = _record(([_stored(["fetch_emr_visit"])], ["get_user_data", VERIFY]))
    verifying.record_settled(_patient(PROXY), record)
    sitting = record["sessions"][0]
    assert VERIFY in sitting["tool_list"] and sitting["supplementary_tools"] == ["get_user_data"]


def test_a_check_another_segment_of_the_session_still_requires_is_not_offered():
    needs = _stored(["log_triage_outcome", VERIFY, "fetch_emr_visit"], speaker={"consultation_type": "Bystander"})
    record = _record(([needs, _stored(["log_triage_outcome", VERIFY])], []))
    verifying.record_settled(_patient(), record)
    sitting = record["sessions"][0]
    assert sitting["tool_list"] == ["log_triage_outcome", VERIFY, "fetch_emr_visit"] and sitting["supplementary_tools"] == []


def test_a_session_whose_segments_already_agree_keeps_its_lists():
    record = _record(([_stored(["log_triage_outcome"])], ["get_user_data"]))
    record["sessions"][0]["tool_list"] = ["stale"]
    assert verifying.record_settled(_patient(), record) == {}
    assert record["sessions"][0]["tool_list"] == ["stale"]


def test_the_session_tool_list_of_a_later_session_keeps_the_recall_a_first_one_lacks():
    first, later = _stored([VERIFY]), _stored([VERIFY])
    record = _record(([first], []), ([later], []))
    verifying.record_settled(_patient(), record)
    assert [one["tool_list"] for one in record["sessions"]] == [[], ["recall_past_conversations"]]


def test_a_second_run_changes_nothing():
    record = _record(([_stored(["log_triage_outcome", VERIFY]), _stored(["fetch_emr_visit"])], []))
    assert verifying.record_settled(_patient(PROXY), record)
    assert verifying.record_settled(_patient(PROXY), record) == {}


# ==========================================================================
# THE CORPUS
# ==========================================================================

@pytest.mark.parametrize("cohort", ["train", "eval"])
def test_every_segment_requires_the_check_exactly_where_the_rule_gives_a_reason(cohort):
    seeds, people = _cohort(cohort)
    assert [(mrn, segment["segment_id"]) for mrn, record in seeds.items() for sitting in record["sessions"]
            for segment in sitting["segments"]
            if (VERIFY in segment["mandatory_tools"]) != bool(verifying.reasons_for(segment, people[mrn]))] == []


@pytest.mark.parametrize("cohort", ["train", "eval"])
def test_the_pass_finds_nothing_left_to_settle(cohort):
    seeds, people = _cohort(cohort)
    moved = [verifying.segment_settled(copy.deepcopy(segment), people[mrn]) for mrn, record in seeds.items()
             for sitting in record["sessions"] for segment in sitting["segments"]]
    assert [one for one in moved if one] == []


@pytest.mark.parametrize("cohort", ["train", "eval"])
def test_every_session_tool_list_is_the_union_of_what_its_segments_require(cohort):
    seeds, _ = _cohort(cohort)
    assert [mrn for mrn, record in seeds.items() for position, sitting in enumerate(record["sessions"])
            if sitting["tool_list"] != rebuild_session_tool_list(sitting, position == 0)] == []


@pytest.mark.parametrize("cohort", ["train", "eval"])
def test_a_brief_names_the_check_exactly_where_its_segment_requires_it(cohort):
    seeds, _ = _cohort(cohort)
    the_clause = "confirm who it's actually talking to"
    assert [(mrn, segment["segment_id"]) for mrn, record in seeds.items() for sitting in record["sessions"]
            for segment in sitting["segments"]
            if (the_clause in segment["details"]) != (VERIFY in segment["mandatory_tools"])] == []

