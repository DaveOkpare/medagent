"""Stopping a conversation crediting a patient with a condition their record never records.

Covers `let_the_chat_name_a_condition_the_record_holds`. Two of its guards exist because it broke
two records without them: a conversation citing a visit holds whatever illness that visit holds,
and a condition the session's other conversation is already about is no re-topicking at all. The
third case is a recast that moved the conversation's kind and left its destination, its booking
tool and its brief's closing clause behind.
"""

from functools import lru_cache
from typing import Any, Dict, List

from data.corpus_files import DATA_DIR, read
from sampling.add_segment_details import _DISCUSSION_OPENER, _destination_note
from sampling.let_the_chat_name_a_condition_the_record_holds import (
    AN_EDUCATIONAL_INQUIRY,
    AS_A_QUESTION_IS_ASKED,
    ALREADY_JUDGED_AGAINST_ITS_CHRONOLOGY,
    A_PLAN_AGREED,
    A_PLAN_FOR_LIVING_WITH_IT,
    A_QUESTION_ANSWERED_AND_NOTHING_MORE,
    A_QUESTION_STILL_REACHING_A_PLAN,
    ASKED_ABOUT_INSTEAD,
    EVERY_CORRECTION,
    IT_IS_NOT_HELD_UNTIL_IT_IS_INVESTIGATED,
    RE_TOPICKED,
    THE_BOOKING_TOOL,
    _the_record_of,
    a_question_still_reaching_a_plan,
    a_sibling_already_discusses,
    as_an_educational_inquiry,
    is_a_lifelong_condition,
    it_reads_a_visit,
    settled,
    the_condition_a_review_suits,
    the_condition_unaccounted_for,
    themes_following_its_segments,
)

A_CARE_PLAN = A_PLAN_FOR_LIVING_WITH_IT
A_NEW_PRESENTATION = "New Case Presentation -> Triage -> Recommendation/Booking"
A_WALKTHROUGH = "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)"
A_ROUTINE_REFERRAL = "ROUTINE_CLINIC_REFERRAL"
THE_SEED_FILES = ("session_seeds", "session_seeds_eval")


def segment(named: str, kind: str = A_CARE_PLAN, **fields: Any) -> Dict[str, Any]:
    held = {"specific_condition_name": named, "discussion_type": kind,
            "category": "Chronic Disease & Non-Communicable Disease (NCD) Management",
            "expected_outcome": A_PLAN_AGREED,
            "mandatory_tools": ["update_user_data", THE_BOOKING_TOOL],
            "linked_emr_event_indices": []}
    held.update(fields)
    held.setdefault("details",
                    f"Amara and the AI are collaboratively building an ongoing care/lifestyle "
                    f"plan for {named}. Persona guardrails for this segment: Amara is "
                    f"Cooperative. {_destination_note(held)}")
    return held


def a_question_about(named: str, **fields: Any) -> Dict[str, Any]:
    """A conversation written as a question, as this corpus opens one."""
    asking = _DISCUSSION_OPENER[AN_EDUCATIONAL_INQUIRY].format(
        speaker="Amara", condition=named, category_lay="their health")
    held = segment(named, AN_EDUCATIONAL_INQUIRY, **fields)
    held["details"] = f"{asking} {_destination_note(held)}"
    return held


def record(*segments: Dict[str, Any]) -> Dict[str, Any]:
    return {"sessions": [{"themes": [A_CARE_PLAN], "tool_list": [], "segments": list(segments)}]}


def _loaded(name: str) -> Dict[str, Any]:
    return read(DATA_DIR / f"{name}.json")


@lru_cache(maxsize=1)
def every_conversation() -> tuple:
    """Every conversation in both cohorts, read once for the module."""
    held = []
    for seed_file in THE_SEED_FILES:
        for mrn, record_of in _loaded(seed_file).items():
            for session in record_of.get("sessions") or []:
                for one in session.get("segments") or []:
                    held.append((mrn, session, one))
    return tuple(held)


def patient(conditions: List[str]) -> Dict[str, Any]:
    return {"mrn_no": "PT000001", "name": "Amara Obi", "medical_conditions": conditions}


def test_a_condition_the_record_holds_is_accounted_for() -> None:
    assert the_condition_unaccounted_for("Chronic Kidney Disease",
                                         "stage 4 chronic kidney disease") is None


def test_a_condition_the_record_never_mentions_is_not() -> None:
    assert the_condition_unaccounted_for("Down syndrome, adult health review",
                                         "hypertension, obesity") == "down syndrome"


def test_a_coded_diagnosis_accounts_for_a_topic() -> None:
    """The problem list is not the only place a record knows a condition from."""
    assert the_condition_unaccounted_for("Chronic Kidney Disease", "n18.4 nephropathy") is None


def test_a_review_is_built_on_a_lifelong_condition_before_a_metabolic_one() -> None:
    assert the_condition_a_review_suits(
        patient(["Type 2 Diabetes Mellitus", "Cerebral Palsy"])) == "Cerebral Palsy"


def test_a_review_falls_back_to_whatever_the_record_holds() -> None:
    assert the_condition_a_review_suits(patient(["Chronic Pancreatitis"])) == "Chronic Pancreatitis"


def test_a_record_holding_nothing_supports_no_review() -> None:
    assert the_condition_a_review_suits(patient([])) is None


def test_a_congenital_clause_is_dropped_from_an_ordinary_complaint() -> None:
    held = record(segment("Skin cancer, including albinism-related risk", A_NEW_PRESENTATION))
    counted = settled(patient([]), [], held)
    named = held["sessions"][0]["segments"][0]["specific_condition_name"]
    assert counted["clause dropped"] == 1
    assert named == "Skin cancer, suspicious skin lesion"
    assert "albinism" not in held["sessions"][0]["segments"][0]["details"].lower()


def test_a_plan_is_retopicked_to_a_condition_the_record_holds() -> None:
    held = record(segment("Down syndrome, adult health review"))
    counted = settled(patient(["Hypertension", "Cerebral Palsy"]), [], held)
    assert counted["re-topicked"] == 1
    assert (held["sessions"][0]["segments"][0]["specific_condition_name"]
            == "Cerebral Palsy, adult health review")


def test_the_details_follow_the_new_condition() -> None:
    held = record(segment("Down syndrome, adult health review"))
    settled(patient(["Hypertension"]), [], held)
    details = held["sessions"][0]["segments"][0]["details"]
    assert "Hypertension, adult health review" in details
    assert "Down syndrome" not in details


def test_a_plan_with_nothing_to_plan_for_is_asked_about_instead() -> None:
    held = record(segment("Chronic Kidney Disease"))
    counted = settled(patient([]), [], held)
    segment_now = held["sessions"][0]["segments"][0]
    assert counted["asked about instead"] == 1
    assert segment_now["discussion_type"] == AN_EDUCATIONAL_INQUIRY
    assert "out of general curiosity" in segment_now["details"]


def test_a_recast_segment_takes_its_session_theme_with_it() -> None:
    """A theme no segment answers for any more is what the viewer calls a `theme_mismatch`."""
    held = record(segment("Chronic Kidney Disease"))
    settled(patient([]), [], held)
    assert held["sessions"][0]["themes"] == [AN_EDUCATIONAL_INQUIRY]


def test_a_new_presentation_of_an_acquirable_condition_is_left_alone() -> None:
    """Meeting a condition for the first time is what a new presentation is."""
    held = record(segment("Alzheimer's disease", A_NEW_PRESENTATION))
    counted = settled(patient(["Hypertension"]), [], held)
    assert sum(counted.values()) == 0
    assert held["sessions"][0]["segments"][0]["specific_condition_name"] == "Alzheimer's disease"


def test_a_belief_about_a_condition_claims_nothing() -> None:
    held = record(segment("Belief that albinism is caused by spiritual or ancestral factors"))
    assert sum(settled(patient([]), [], held).values()) == 0


def test_a_record_that_holds_the_condition_is_untouched() -> None:
    held = record(segment("Chronic Kidney Disease"))
    assert sum(settled(patient(["Chronic kidney disease"]), [], held).values()) == 0


def test_an_educational_recast_keeps_the_speaker_and_the_persona_notes() -> None:
    details = ("Amara's parent, speaking on Amara's behalf, brings up a thing. "
               "Persona guardrails for this segment: Amara is Anxious.")
    recast = as_an_educational_inquiry(details, "Chronic Kidney Disease", "Renal & Urology")
    assert recast.startswith("Amara's parent, speaking on Amara's behalf,")
    assert "Persona guardrails for this segment: Amara is Anxious." in recast


def test_an_acronym_survives_a_category_written_into_a_sentence() -> None:
    recast = as_an_educational_inquiry("X opens this segment with a thing.", "Anaemia",
                                       "Chronic Disease & Non-Communicable Disease (NCD) Management")
    assert "chronic disease & non-communicable disease (NCD) management" in recast


def test_a_session_with_no_segments_keeps_no_themes() -> None:
    session: Dict[str, Any] = {"themes": [A_CARE_PLAN], "segments": []}
    themes_following_its_segments(session)
    assert session["themes"] == []


def test_themes_already_matching_their_segments_are_left_in_order() -> None:
    session = {"themes": [A_CARE_PLAN, A_NEW_PRESENTATION],
               "segments": [segment("X"), segment("Y", A_NEW_PRESENTATION)]}
    themes_following_its_segments(session)
    assert session["themes"] == [A_CARE_PLAN, A_NEW_PRESENTATION]


def test_a_record_with_no_sessions_is_settled_without_complaint() -> None:
    assert sum(settled(patient([]), [], {}).values()) == 0


# ---- a conversation citing a visit is grounded by its citation --------------------------------


def test_a_conversation_with_no_links_reads_no_visit() -> None:
    assert it_reads_a_visit({"linked_emr_event_indices": []}) is False
    assert it_reads_a_visit({}) is False


def test_a_conversation_citing_a_visit_reads_one() -> None:
    assert it_reads_a_visit({"linked_emr_event_indices": [3]}) is True


def test_a_walkthrough_citing_a_visit_is_not_retopicked() -> None:
    """It holds whatever illness the visit holds, under the name the record gave it."""
    held = record(segment("Asthma", A_WALKTHROUGH, linked_emr_event_indices=[1]))
    counted = settled(patient(["Hypertension"]), [], held)
    assert sum(counted.values()) == 0
    assert held["sessions"][0]["segments"][0]["specific_condition_name"] == "Asthma"


def test_the_same_walkthrough_citing_nothing_is_retopicked() -> None:
    """The citation is the whole difference between the two."""
    held = record(segment("Asthma", A_WALKTHROUGH))
    assert settled(patient(["Hypertension"]), [], held)[RE_TOPICKED] == 1


# ---- a sibling's condition is no re-topicking -------------------------------------------------


def test_a_segment_is_not_its_own_sibling() -> None:
    one = segment("Hypertension")
    assert a_sibling_already_discusses(one, {"segments": [one]}, "Hypertension") is False


def test_a_sibling_about_the_same_condition_is_found() -> None:
    one, other = segment("Asthma"), segment("Hypertension")
    assert a_sibling_already_discusses(one, {"segments": [one, other]}, "Hypertension") is True


def test_a_condition_a_sibling_already_discusses_is_asked_about_instead() -> None:
    """Re-topicking onto it would make the session walk one illness through twice."""
    held = record(segment("Hypertension"), segment("Asthma"))
    counted = settled(patient(["Hypertension"]), [], held)
    assert counted[RE_TOPICKED] == 0
    assert counted[ASKED_ABOUT_INSTEAD] == 1
    assert held["sessions"][0]["segments"][1]["specific_condition_name"] == "Asthma"


def test_the_same_conversation_alone_in_its_session_takes_the_condition() -> None:
    held = record(segment("Asthma"))
    assert settled(patient(["Hypertension"]), [], held)[RE_TOPICKED] == 1


# ---- a question reaches a question's destination ----------------------------------------------


def test_a_recast_question_does_not_still_end_in_a_plan() -> None:
    held = record(segment("Chronic Kidney Disease"))
    settled(patient([]), [], held)
    recast = held["sessions"][0]["segments"][0]
    assert recast["expected_outcome"] == A_QUESTION_ANSWERED_AND_NOTHING_MORE
    assert "no clinical action or referral follows" in recast["details"]
    assert "mutually-agreed plan" not in recast["details"]


def test_a_recast_question_stops_requiring_the_booking_tool() -> None:
    held = record(segment("Chronic Kidney Disease"))
    settled(patient([]), [], held)
    assert THE_BOOKING_TOOL not in held["sessions"][0]["segments"][0]["mandatory_tools"]


def test_the_session_stops_offering_a_tool_no_segment_needs() -> None:
    held = record(segment("Chronic Kidney Disease"))
    settled(patient([]), [], held)
    assert held["sessions"][0]["tool_list"] == ["update_user_data"]


def test_a_sibling_still_needing_the_booking_tool_keeps_it_on_the_session() -> None:
    held = record(segment("Hypertension"), segment("Asthma"))
    settled(patient(["Hypertension"]), [], held)
    assert THE_BOOKING_TOOL in held["sessions"][0]["tool_list"]


def test_a_recast_that_ended_in_a_referral_keeps_it() -> None:
    """Nine hundred and twenty-eight educational inquiries end in a referral, booking and all."""
    held = record(segment("Chronic Kidney Disease", expected_outcome=A_ROUTINE_REFERRAL,
                          booking_confirmed=True))
    settled(patient([]), [], held)
    recast = held["sessions"][0]["segments"][0]
    assert recast["expected_outcome"] == A_ROUTINE_REFERRAL
    assert THE_BOOKING_TOOL in recast["mandatory_tools"]
    assert recast["booking_confirmed"] is True


def test_the_recast_scene_is_the_corpus_own_opening_for_a_question() -> None:
    """The opener lives in `add_segment_details`, so the recast cannot drift from it."""
    recast = as_an_educational_inquiry("Amara wants a thing.", "Anaemia", "")
    assert recast == _DISCUSSION_OPENER[AN_EDUCATIONAL_INQUIRY].format(
        speaker="Amara", condition="Anaemia", category_lay="their health")


# ---- a question left reaching a plan ----------------------------------------------------------


def test_a_question_reaching_a_plan_is_recognised() -> None:
    assert a_question_still_reaching_a_plan(a_question_about("Chronic Kidney Disease")) is True


def test_a_question_reaching_a_question_destination_is_not() -> None:
    asked = a_question_about("Chronic Kidney Disease",
                             expected_outcome=A_QUESTION_ANSWERED_AND_NOTHING_MORE)
    assert a_question_still_reaching_a_plan(asked) is False


def test_a_plan_reaching_a_plan_is_not() -> None:
    assert a_question_still_reaching_a_plan(segment("Chronic Kidney Disease")) is False


def test_a_question_left_reaching_a_plan_is_given_the_destination_it_reaches() -> None:
    held = record(a_question_about("Chronic Kidney Disease"))
    counted = settled(patient([]), [], held)
    asked = held["sessions"][0]["segments"][0]
    assert counted[A_QUESTION_STILL_REACHING_A_PLAN] == 1
    assert asked["expected_outcome"] == A_QUESTION_ANSWERED_AND_NOTHING_MORE
    assert asked["discussion_type"] == AN_EDUCATIONAL_INQUIRY
    assert THE_BOOKING_TOOL not in asked["mandatory_tools"]


def test_a_question_whose_brief_was_written_another_way_keeps_its_destination() -> None:
    """Only a conversation this corpus writes as a question is one asking and planning at once."""
    held = record(segment("Chronic Kidney Disease", AN_EDUCATIONAL_INQUIRY,
                          details="Amara asks something. By the end of this segment: a plan."))
    assert sum(settled(patient([]), [], held).values()) == 0


def test_the_destination_is_settled_in_one_pass() -> None:
    held = record(a_question_about("Chronic Kidney Disease"))
    settled(patient([]), [], held)
    assert sum(settled(patient([]), [], held).values()) == 0


# ---- the corpus ------------------------------------------------------------------------------


def test_no_conversation_in_the_corpus_asks_and_plans_at_once() -> None:
    reaching = [(mrn, one["segment_id"]) for mrn, _, one in every_conversation()
                if a_question_still_reaching_a_plan(one)]
    assert reaching == []


def test_every_conversation_calling_for_a_booking_is_one_that_books() -> None:
    """A plan agreed is the one destination that cannot also be a question answered."""
    asking = [(mrn, one["segment_id"]) for mrn, _, one in every_conversation()
              if AS_A_QUESTION_IS_ASKED in str(one.get("details") or "")
              and one.get("expected_outcome") == A_PLAN_AGREED]
    assert asking == []


def test_every_session_offers_the_tools_its_segments_must_call() -> None:
    """A segment cannot be required to call what its session does not expose."""
    short = [(mrn, one["segment_id"]) for mrn, session, one in every_conversation()
             if not set(one.get("mandatory_tools") or []) <= set(session.get("tool_list") or [])]
    assert short == []

# The plans that asserted a diagnosis nobody had looked for.
WHAT_ASKS_AFTER_ITS_DIAGNOSIS_NOW = (
    ("session_seeds", "PT000025", 2, 1, "Inflammatory bowel disease (Crohn's / ulcerative colitis)"),
    ("session_seeds_eval", "EV000175", 11, 2, "Rheumatoid Arthritis, long-term management"),
    ("session_seeds_eval", "EV000192", 1, 1, "Osteomyelitis"),
    ("session_seeds_eval", "EV000310", 4, 0, "Uterine fibroids"),
)
# The plan this pass must not touch, because another one judged it against its chronology.
WHOSE_PLAN_ANOTHER_PASS_HAS_JUDGED = ("EV000309", 4, 0, "Major Depressive Disorder")


@lru_cache(maxsize=1)
def _every_record() -> Dict[str, str]:
    """Everything each patient's record says it knows, by MRN, as the pass reads it."""
    held = {}
    for patients_file, emr_file in (("patients", "emr"), ("patient_eval", "emr_eval")):
        encounters_of = _loaded(emr_file)
        for one in _loaded(patients_file):
            held[one["mrn_no"]] = _the_record_of(one, encounters_of.get(one["mrn_no"]) or [])
    return held


def _everything_known_about(mrn: str) -> str:
    return _every_record().get(mrn, "")


def a_conversation_at(seed_file: str, mrn: str, session: int, at: int) -> Dict[str, Any]:
    """One conversation, addressed by its session and its place in it."""
    return _loaded(seed_file)[mrn]["sessions"][session]["segments"][at]


def test_a_diagnosis_nobody_holds_until_it_is_investigated_is_read_as_a_claim() -> None:
    for named in ("Inflammatory bowel disease (Crohn's / ulcerative colitis)",
                  "Rheumatoid Arthritis, long-term management", "Osteomyelitis",
                  "Uterine fibroids"):
        assert IT_IS_NOT_HELD_UNTIL_IT_IS_INVESTIGATED.search(named), named


def test_a_complaint_a_patient_brings_unaided_is_not_one_of_those() -> None:
    for named in ("Acne management", "Urticaria (hives)", "Constipation",
                  "Dental caries / toothache", "Chronic non-healing wound",
                  "Inguinal hernia in an older adult", "Cholera outbreak"):
        assert not IT_IS_NOT_HELD_UNTIL_IT_IS_INVESTIGATED.search(named), named


def test_a_topic_no_record_codes_is_still_read_when_it_needs_investigating() -> None:
    assert the_condition_unaccounted_for("Osteomyelitis", "tension-type headache, scurvy")


def test_the_same_topic_is_accounted_for_where_the_record_names_it() -> None:
    assert the_condition_unaccounted_for("Osteomyelitis",
                                         "chronic osteomyelitis of the tibia") is None


def test_a_plan_asserting_an_uninvestigated_diagnosis_asks_about_it_instead() -> None:
    held = record(segment("Uterine fibroids"))
    counted = settled(patient([]), [], held)
    assert counted[ASKED_ABOUT_INSTEAD] == 1
    assert held["sessions"][0]["segments"][0]["discussion_type"] == AN_EDUCATIONAL_INQUIRY


def test_each_plan_that_asserted_one_asks_after_it_in_the_corpus() -> None:
    for seed_file, mrn, session, at, named in WHAT_ASKS_AFTER_ITS_DIAGNOSIS_NOW:
        held = a_conversation_at(seed_file, mrn, session, at)
        assert held["specific_condition_name"] == named, mrn
        assert held["discussion_type"] == AN_EDUCATIONAL_INQUIRY, mrn
        assert AS_A_QUESTION_IS_ASKED in held["details"], mrn


def test_a_plan_another_pass_has_judged_is_left_where_it_put_it() -> None:
    mrn, session, at, named = WHOSE_PLAN_ANOTHER_PASS_HAS_JUDGED
    held = a_conversation_at("session_seeds_eval", mrn, session, at)
    assert held["specific_condition_name"] == named
    assert held["discussion_type"].startswith(A_PLAN_FOR_LIVING_WITH_IT)
    assert held["expected_outcome"] == A_PLAN_AGREED


def test_the_record_accounts_for_that_plan_by_word_so_the_refusal_stands_on_chronology() -> None:
    """The viewer pairs "depression" with "depressive", so the postpartum depression her record
    codes now accounts for the major depressive disorder by word. The plan is still refused, for
    the reason `ALREADY_JUDGED_AGAINST_ITS_CHRONOLOGY` gives: it predates the delivery."""
    mrn, _, _, named = WHOSE_PLAN_ANOTHER_PASS_HAS_JUDGED
    assert the_condition_unaccounted_for(named, _everything_known_about(mrn)) is None


def test_the_refusal_keeps_that_plan_untouched() -> None:
    mrn, _, _, named = WHOSE_PLAN_ANOTHER_PASS_HAS_JUDGED
    held = record(segment(named))
    assert settled({"mrn_no": mrn, "medical_conditions": []}, [], held) == {
        name: 0 for name in EVERY_CORRECTION}
    assert held["sessions"][0]["segments"][0]["specific_condition_name"] == named


def test_the_same_plan_on_any_other_record_is_still_read() -> None:
    _, _, _, named = WHOSE_PLAN_ANOTHER_PASS_HAS_JUDGED
    held = record(segment(named))
    counted = settled({"mrn_no": "EV000001", "medical_conditions": []}, [], held)
    assert counted[ASKED_ABOUT_INSTEAD] == 1


def test_only_that_one_conversation_is_refused() -> None:
    assert ALREADY_JUDGED_AGAINST_ITS_CHRONOLOGY == {("EV000309", "Major Depressive Disorder")}


def test_a_plan_for_one_of_those_is_fine_where_the_record_holds_it() -> None:
    """Twelve plans name one of those four, and every one of their records codes it."""
    planning = [(mrn, str(one.get("specific_condition_name")))
                for mrn, _, one in every_conversation()
                if str(one.get("discussion_type")).startswith(A_PLAN_FOR_LIVING_WITH_IT)
                and IT_IS_NOT_HELD_UNTIL_IT_IS_INVESTIGATED.search(
                    str(one.get("specific_condition_name")))]
    assert planning


def test_no_conversation_in_the_corpus_plans_for_a_diagnosis_nobody_looked_for() -> None:
    unheld = [(mrn, named) for mrn, _, one in every_conversation()
              if str(one.get("discussion_type")).startswith(A_PLAN_FOR_LIVING_WITH_IT)
              and IT_IS_NOT_HELD_UNTIL_IT_IS_INVESTIGATED.search(
                  named := str(one.get("specific_condition_name")))
              and the_condition_unaccounted_for(named, _everything_known_about(mrn))]
    assert unheld == []


def test_a_plan_for_a_lifelong_condition_the_record_lacks_is_read_as_a_claim() -> None:
    """Iodine deficiency disorder and acne are no plan's to assert: the profiles file the first
    under the chronic kind, and a plan for one asserts a diagnosis the record has to hold."""
    assert is_a_lifelong_condition("Iodine deficiency disorder (goiter)")
    assert the_condition_unaccounted_for("Iodine deficiency disorder (goiter)", "bipolar disorder")
    assert not is_a_lifelong_condition("Cholera outbreak")


def test_no_plan_in_either_cohort_is_for_a_lifelong_condition_its_record_lacks() -> None:
    unaccounted = []
    for seed_file in ("session_seeds", "session_seeds_eval"):
        for mrn, record in _loaded(seed_file).items():
            for sitting in record.get("sessions") or []:
                for segment in sitting.get("segments") or []:
                    named = segment["specific_condition_name"]
                    if (segment["discussion_type"].startswith(A_PLAN_FOR_LIVING_WITH_IT)
                            and is_a_lifelong_condition(named)
                            and (mrn, named) not in ALREADY_JUDGED_AGAINST_ITS_CHRONOLOGY
                            and the_condition_unaccounted_for(named, _everything_known_about(mrn))):
                        unaccounted.append((mrn, sitting["session_id"], segment["segment_id"]))
    assert unaccounted == []
