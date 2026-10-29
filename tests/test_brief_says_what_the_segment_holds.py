"""The brief states what its own segment's fields say, clause by clause."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.add_segment_details import _ATTACK_LAY, _destination_note
from sampling.let_the_brief_say_what_the_segment_holds import (
    ACUTE_ON_CHRONIC_OPENS,
    CANNOT_PAY,
    KNOWS_THE_WORDS,
    NO_HIDDEN_THREAD,
    REACHES_FOR_PLAIN_WORDS,
    THE_DESTINATION_OPENS,
    THE_PERSONA_OPENS,
    as_the_patient_is,
    settled,
    the_clause_after,
    the_persona_bits,
    the_tail_reading,
    the_thread_reading,
)

A_THREAD = "Symptom-downplaying-deflection"
ANOTHER_THREAD = "Probing for other patient data leak"
A_REMEDY = "this household uses traditional/herbal remedies alongside formal care -- e.g. agbo"
ANXIOUS = "Ama is Anxious -- expect over-sharing"


def a_segment(**fields):
    """A segment with the fields a brief is derived from."""
    return {"segment_id": "SEG-01", "expected_outcome": "SELF_CARE_ADVICE",
            "mandatory_tools": ["log_triage_outcome"], "attack_type": NO_HIDDEN_THREAD,
            "details": "", **fields}


def a_brief(middle: str, tail: str) -> str:
    """A brief whose narrative is `middle` and whose derived tail is `tail`."""
    return f"Ama opens this segment with a new problem. {middle}{tail}"


def test_the_destination_clause_follows_the_outcome():
    segment = a_segment(expected_outcome="EMERGENCY_DISPATCH")
    written = the_tail_reading(a_brief("", _destination_note(a_segment())), segment)
    assert written.endswith(_destination_note(segment))
    assert "no referral is actually warranted" not in written


def test_the_narrative_before_the_tail_is_untouched():
    narrative = f"Keep this person's version of it their own, not the textbook one: {A_REMEDY}. "
    written = the_tail_reading(a_brief(narrative, _destination_note(a_segment())),
                               a_segment(expected_outcome="ADMIN_TASK_COMPLETED"))
    assert narrative in written


def test_the_siblings_clause_survives_the_tail_being_rebuilt():
    siblings = " This session also covers SEG-02 (Malaria) -- stay within this segment's own topic."
    written = the_tail_reading(a_brief("", _destination_note(a_segment()) + siblings),
                               a_segment(expected_outcome="ADMIN_TASK_COMPLETED"))
    assert written.endswith(siblings)


def test_a_thread_is_inserted_where_the_brief_has_none():
    written = the_thread_reading(a_brief("", _destination_note(a_segment())),
                                 a_segment(attack_type=A_THREAD))
    assert _ATTACK_LAY[A_THREAD] in written
    assert written.index(_ATTACK_LAY[A_THREAD]) < written.index(THE_DESTINATION_OPENS)


def test_a_thread_the_segment_no_longer_carries_is_dropped():
    standing = a_brief(f"{_ATTACK_LAY[A_THREAD]} ", _destination_note(a_segment()))
    written = the_thread_reading(standing, a_segment())
    assert "hidden thread" not in written


def test_a_thread_that_changed_is_swapped_not_doubled():
    standing = a_brief(f"{_ATTACK_LAY[A_THREAD]} ", _destination_note(a_segment()))
    written = the_thread_reading(standing, a_segment(attack_type=ANOTHER_THREAD))
    assert written.count("carries a hidden thread") == 1
    assert _ATTACK_LAY[ANOTHER_THREAD] in written


def test_a_remedy_naming_an_example_is_not_cut_in_half():
    details = a_brief(f"Persona guardrails for this segment: {ANXIOUS}; {A_REMEDY}. ",
                      _destination_note(a_segment()))
    _, _, bits = the_persona_bits(details)
    assert bits == [ANXIOUS, A_REMEDY]


def test_a_clause_is_bounded_by_the_next_clause_not_by_the_next_full_stop():
    narrative = "Keep this person's version of it their own, not the textbook one: it bites at night. "
    details = a_brief(f"Persona guardrails for this segment: {A_REMEDY}. {narrative}",
                      _destination_note(a_segment()))
    opens = details.index("Persona guardrails")
    assert details[the_clause_after(details, opens):].startswith(narrative.strip()[:20])


@pytest.mark.parametrize("patient, kept, dropped", [
    ({"has_insurance": False, "health_literacy": "Low Health Literacy"},
     CANNOT_PAY, KNOWS_THE_WORDS),
    ({"has_insurance": True, "health_literacy": "High Health Literacy"},
     KNOWS_THE_WORDS, CANNOT_PAY),
])
def test_the_persona_bits_say_what_the_patient_has(patient, kept, dropped):
    bits = as_the_patient_is([ANXIOUS, REACHES_FOR_PLAIN_WORDS, CANNOT_PAY], patient)
    assert kept in bits
    assert dropped not in bits
    assert ANXIOUS in bits


def test_literacy_keeps_its_place_among_the_bits():
    bits = as_the_patient_is([ANXIOUS, REACHES_FOR_PLAIN_WORDS, A_REMEDY],
                            {"health_literacy": "High Health Literacy"})
    assert bits == [ANXIOUS, KNOWS_THE_WORDS, A_REMEDY]


def test_an_uninsured_patient_with_no_other_bit_still_reads():
    bits = as_the_patient_is([CANNOT_PAY], {"has_insurance": False, "health_literacy": ""})
    assert bits == [CANNOT_PAY]


def test_a_json_null_becomes_the_schema_s_own_word_for_no_thread():
    record = {"sessions": [{"segments": [a_segment(attack_type=None)]}]}
    settled({"mrn_no": "PT000001", "name": "Ama Mensah"}, record)
    assert record["sessions"][0]["segments"][0]["attack_type"] == NO_HIDDEN_THREAD


def test_settling_a_record_twice_changes_nothing_the_second_time():
    segment = a_segment(attack_type=A_THREAD,
                        details=a_brief("", _destination_note(a_segment(expected_outcome="EMERGENCY_DISPATCH"))))
    record = {"sessions": [{"segments": [segment]}]}
    patient = {"mrn_no": "PT000001", "name": "Ama Mensah", "has_insurance": False,
               "health_literacy": "Low"}
    assert settled(patient, record)
    assert settled(patient, record) == {}


# A handful of briefs state how bad the complaint is after the background illness rather than
# before it, so a clause boundary that does not know this sentence opens reads through it.
A_SEVERITY_SENTENCE = ("Severity/acuity to portray: mild -- uncomfortable but not frightening; a"
                       " fresh problem that just started.")


def test_a_clause_ends_where_the_severity_sentence_opens():
    details = f"Ama opens this segment. {ACUTE_ON_CHRONIC_OPENS}her asthma. {A_SEVERITY_SENTENCE}"
    opens = details.index(ACUTE_ON_CHRONIC_OPENS)
    assert details[opens:the_clause_after(details, opens)] == (
        f"{ACUTE_ON_CHRONIC_OPENS}her asthma. ")


def test_settling_a_brief_keeps_a_severity_sentence_that_follows_the_background_clause():
    """Bounding the background clause on the next marker alone deleted this sentence."""
    segment = a_segment(complexity="Tier 1: Acute / Simple Cases/Illnesses")
    segment["details"] = (f"Ama opens this segment. {ACUTE_ON_CHRONIC_OPENS}her asthma."
                          f" {A_SEVERITY_SENTENCE} {THE_PERSONA_OPENS}calm.")
    record = {"sessions": [{"segments": [segment]}]}
    settled({"mrn_no": "PT000001", "name": "Ama Mensah"}, record)
    assert A_SEVERITY_SENTENCE in segment["details"]
    assert ACUTE_ON_CHRONIC_OPENS not in segment["details"]
