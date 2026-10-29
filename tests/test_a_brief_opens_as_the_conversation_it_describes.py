"""A brief opens as the kind of conversation it describes, and states a severity only if it is one.

Covers `let_a_brief_open_as_the_conversation_it_describes`, and carries the audit itself: in
neither cohort does a brief the generator opened open as another kind of conversation than its own
discussion type, nor state how bad the complaint is unless the conversation is a live presentation,
nor leave a presentation without that clause.

Two figures are recorded here rather than asserted away, because the pass leaves them on purpose:
the eighteen briefs `let_a_chat_only_patient_take_the_surplus` wrote whole in its own spare shape,
and the hundred and ninety-nine walkthroughs that open with the generator's fallback sentence. A
third is recorded because it belongs to another pass: the briefs whose diversity note is written
for the wrong kind of conversation.
"""

import json
import pathlib

import pytest

from sampling.add_segment_details import (
    _ACUITY_LAY,
    _DISCUSSION_OPENER,
    _SEVERITY_LAY,
    A_SEVERITY_CLAUSE_OPENS,
    THE_SEVERITY_CLAUSE,
)
from sampling.integrity_rules import DT, PRESENTING_TYPES
from data.presentation_axes import _INQUIRY_PREFACE, _PRESENTATION_PREFACE
from sampling.let_a_brief_open_as_the_conversation_it_describes import (
    BRIEFS_A_PASS_OF_ITS_OWN_WROTE_WHOLE,
    BRIEFS_OPENING_AS_ANOTHER_KIND,
    BRIEFS_WHOSE_DIVERSITY_NOTE_READS_AS_THE_WRONG_KIND,
    CLAUSES_DROPPED,
    CLAUSES_GIVEN,
    EDUCATIONAL_INQUIRIES_OPENING_FROM_THE_RECORD,
    THE_LITERALS_OF,
    WALKTHROUGHS_OPENING_AS_A_PRESENTATION,
    WALKTHROUGHS_OPENING_WITH_THE_FALLBACK,
    the_brief_with_the_clause,
    the_brief_without_the_clause,
    the_clause_dropped_from,
    the_clause_given_to,
    the_generator_opened_it,
    the_kind_a_brief_opens_as,
    the_opener_runs_to,
    the_opener_settled,
    the_opener_written,
    the_visit_the_opener_quotes,
    the_visit_the_record_quotes,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("patients.json", "session_seeds.json"),
           "eval": ("patient_eval.json", "session_seeds_eval.json")}
A_BRIEF_WORTH_TRUSTING = 10000
THE_FALLBACK_OPENS = " raises "
A_WALKTHROUGH = DT.EMR_VISIT_EXPLANATION.value
A_PRESENTATION = DT.NEW_CASE_TRIAGE.value
A_GROUNDED_PRESENTATION = DT.EMR_GROUNDED_NEW_PRESENTATION.value
AN_EDUCATIONAL_INQUIRY = DT.EDUCATIONAL_INQUIRY.value


def the_segments():
    """Every segment in either cohort, with the patient whose conversation it is."""
    for patient_file, seed_file in COHORTS.values():
        people = {one["mrn_no"]: one
                  for one in json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))}
        seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
        for mrn, record in seeds.items():
            patient = people.get(mrn)
            if patient is None:
                continue
            for session in record.get("sessions") or ():
                for segment in session.get("segments") or ():
                    yield mrn, session, segment, patient


def test_the_audit_reads_the_briefs_rather_than_finding_none():
    counted = sum(1 for _, _, segment, _ in the_segments() if the_generator_opened_it(segment))
    assert counted >= A_BRIEF_WORTH_TRUSTING


def test_no_brief_opens_as_another_kind_of_conversation():
    opening = [(mrn, segment["segment_id"], the_kind_a_brief_opens_as(segment["details"]))
               for mrn, _, segment, _ in the_segments()
               if the_generator_opened_it(segment)
               and the_kind_a_brief_opens_as(segment["details"]) != segment["discussion_type"]]
    assert opening == []


def test_no_brief_states_a_severity_unless_the_conversation_is_a_presentation():
    stating = [(mrn, segment["segment_id"])
               for mrn, _, segment, _ in the_segments()
               if A_SEVERITY_CLAUSE_OPENS in segment["details"]
               and segment["discussion_type"] not in PRESENTING_TYPES]
    assert stating == []


def test_every_presentation_the_generator_opened_states_how_bad_it_is():
    silent = [(mrn, segment["segment_id"])
              for mrn, _, segment, _ in the_segments()
              if segment["discussion_type"] in PRESENTING_TYPES
              and the_generator_opened_it(segment)
              and A_SEVERITY_CLAUSE_OPENS not in segment["details"]]
    assert silent == []


def test_every_severity_clause_states_the_segments_own_reading():
    for mrn, _, segment, _ in the_segments():
        if A_SEVERITY_CLAUSE_OPENS not in segment["details"]:
            continue
        said = THE_SEVERITY_CLAUSE.format(severity=_SEVERITY_LAY[segment["severity"]],
                                          acuity=_ACUITY_LAY[segment["acuity"]])
        assert said in segment["details"], (mrn, segment["segment_id"])


def test_the_briefs_a_pass_of_its_own_wrote_whole_are_left_without_a_clause():
    """A spare brief with no derived clauses in it is the shape its own pass wants."""
    counted = sum(1 for _, _, segment, _ in the_segments()
                  if segment["discussion_type"] in PRESENTING_TYPES
                  and not the_generator_opened_it(segment)
                  and A_SEVERITY_CLAUSE_OPENS not in segment["details"])
    assert counted == BRIEFS_A_PASS_OF_ITS_OWN_WROTE_WHOLE


def test_the_walkthroughs_opening_with_the_fallback_are_left_as_they_are():
    """The fallback sentence names no kind of conversation, so it contradicts none."""
    fallback = [segment for _, _, segment, _ in the_segments()
                if segment["discussion_type"] == A_WALKTHROUGH
                and not the_generator_opened_it(segment)
                and 0 < segment["details"].find(THE_FALLBACK_OPENS) <= 200]
    assert len(fallback) == WALKTHROUGHS_OPENING_WITH_THE_FALLBACK
    assert [one["segment_id"] for one in fallback
            if A_SEVERITY_CLAUSE_OPENS in one["details"]] == []


def test_the_diversity_note_written_for_the_wrong_kind_is_recorded_for_the_pass_that_owns_it():
    counted = 0
    for _, _, segment, _ in the_segments():
        presenting = segment["discussion_type"] in PRESENTING_TYPES
        details = segment["details"]
        reads_as_a_presentation = _PRESENTATION_PREFACE in details
        reads_as_an_inquiry = _INQUIRY_PREFACE in details
        if presenting and reads_as_an_inquiry and not reads_as_a_presentation:
            counted += 1
        if not presenting and reads_as_a_presentation and not reads_as_an_inquiry:
            counted += 1
    assert counted == BRIEFS_WHOSE_DIVERSITY_NOTE_READS_AS_THE_WRONG_KIND


def test_the_census_is_what_it_was_measured_to_be():
    """The figures the docstring states, so a later reader can check them against the corpus."""
    assert BRIEFS_OPENING_AS_ANOTHER_KIND == (WALKTHROUGHS_OPENING_AS_A_PRESENTATION
                                              + EDUCATIONAL_INQUIRIES_OPENING_FROM_THE_RECORD)
    assert CLAUSES_DROPPED == WALKTHROUGHS_OPENING_AS_A_PRESENTATION + 2
    assert CLAUSES_GIVEN == 23


def test_every_opener_template_is_read_by_the_literals_taken_from_it():
    for kind, literals in THE_LITERALS_OF.items():
        assert literals[1], kind
        assert literals[-1].endswith("."), kind


def _patient():
    return {"mrn_no": "PT1", "name": "Ada Obi", "age": 40.0, "sex": "F",
            "consultation_type": "Patient querying for self",
            "expected_event_timeline": [{"event_index": 1,
                                         "encounter_summary": "Ada was seen for a cough."}]}


def _segment(discussion_type, **fields):
    segment = {"segment_id": "SEG-01", "discussion_type": discussion_type,
               "specific_condition_name": "Asthma", "category": "Respiratory Health",
               "severity": "Moderate", "acuity": "Acute / New Presentation",
               "linked_emr_event_indices": [1], "details": ""}
    segment.update(fields)
    return segment


def _as_the_kind_opens(kind, quote="\"Ada was seen for a cough.\""):
    return the_opener_written(_segment(kind), _patient(), quote)


@pytest.mark.parametrize("kind", list(_DISCUSSION_OPENER))
def test_a_brief_is_read_as_the_kind_whose_opener_it_carries(kind):
    assert the_kind_a_brief_opens_as(_as_the_kind_opens(kind)) == kind


@pytest.mark.parametrize("kind", list(_DISCUSSION_OPENER))
def test_an_opener_runs_to_the_end_of_itself(kind):
    opens = _as_the_kind_opens(kind)
    assert the_opener_runs_to(f"{opens} And then something else.", kind) == len(opens)


def test_a_brief_no_template_opened_is_left_to_the_pass_that_wrote_it():
    spare = "Ada is reporting something she thinks the medicine for Asthma is doing to her."
    assert the_kind_a_brief_opens_as(spare) is None
    assert not the_generator_opened_it(_segment(A_PRESENTATION, details=spare))


def test_an_opener_that_quotes_a_visit_gives_the_quotation_back():
    quote = "\"Ada was admitted overnight for a wheeze.\""
    assert the_visit_the_opener_quotes(_as_the_kind_opens(A_WALKTHROUGH, quote),
                                       A_WALKTHROUGH) == quote


def test_an_opener_that_quotes_no_visit_gives_nothing_back():
    assert the_visit_the_opener_quotes(_as_the_kind_opens(A_PRESENTATION), A_PRESENTATION) == ""


def test_the_record_is_quoted_where_the_opener_quotes_nothing():
    assert "Ada was seen for a cough." in the_visit_the_record_quotes(_patient(),
                                                                      _segment(A_WALKTHROUGH))


def test_a_conversation_resting_on_no_visit_is_said_to_rest_on_none():
    said = the_visit_the_record_quotes(_patient(),
                                       _segment(A_WALKTHROUGH, linked_emr_event_indices=[]))
    assert "isn't tied to one single logged record" in said


def test_a_walkthrough_opening_as_a_presentation_is_reopened_with_the_same_quotation():
    quote = "\"Ada was admitted overnight for a wheeze.\""
    segment = _segment(A_WALKTHROUGH,
                       details=f"{_as_the_kind_opens(A_GROUNDED_PRESENTATION, quote)} By the end"
                               " of this segment: something.")
    assert the_opener_settled(segment, _patient())
    assert segment["details"].startswith(_as_the_kind_opens(A_WALKTHROUGH, quote))
    assert segment["details"].endswith(" By the end of this segment: something.")
    assert not the_opener_settled(segment, _patient())


def test_a_walkthrough_opening_as_a_fresh_presentation_takes_the_quotation_from_the_record():
    segment = _segment(A_WALKTHROUGH, details=_as_the_kind_opens(A_PRESENTATION))
    assert the_opener_settled(segment, _patient())
    assert "Ada was seen for a cough." in segment["details"]


def test_an_educational_inquiry_opening_from_the_record_loses_the_quotation():
    segment = _segment(AN_EDUCATIONAL_INQUIRY, severity="N/A",
                       details=_as_the_kind_opens(A_WALKTHROUGH))
    assert the_opener_settled(segment, _patient())
    assert "Ada was seen for a cough." not in segment["details"]
    assert segment["details"] == _as_the_kind_opens(AN_EDUCATIONAL_INQUIRY)


def test_a_brief_opening_as_its_own_kind_is_left_byte_for_byte():
    details = f"{_as_the_kind_opens(A_PRESENTATION)} Persona guardrails for this segment: calm."
    segment = _segment(A_PRESENTATION, details=details)
    assert not the_opener_settled(segment, _patient())
    assert segment["details"] == details


def test_an_opener_that_does_not_close_as_its_template_does_is_refused():
    literals = THE_LITERALS_OF[A_WALKTHROUGH]
    segment = _segment(AN_EDUCATIONAL_INQUIRY,
                       details=f"Ada{literals[1]}\"a quote\" and then prose of its own.")
    with pytest.raises(ValueError, match="does not close as one"):
        the_opener_settled(segment, _patient())


def test_a_presentation_is_given_the_clause_before_the_clause_that_follows_it():
    segment = _segment(A_PRESENTATION,
                       details=f"{_as_the_kind_opens(A_PRESENTATION)} Persona guardrails for this"
                               " segment: calm.")
    assert the_clause_given_to(segment)
    said = THE_SEVERITY_CLAUSE.format(severity=_SEVERITY_LAY["Moderate"],
                                      acuity=_ACUITY_LAY["Acute / New Presentation"])
    assert f"{said} Persona guardrails" in segment["details"]
    assert not the_clause_given_to(segment)


def test_a_brief_with_nowhere_to_put_the_clause_is_left_alone():
    assert the_brief_with_the_clause(_as_the_kind_opens(A_PRESENTATION),
                                     _segment(A_PRESENTATION)) is None


def test_a_reading_the_generator_has_no_words_for_is_not_written_in():
    assert the_brief_with_the_clause("By the end of this segment: something.",
                                     _segment(A_PRESENTATION, severity="Catastrophic")) is None


def test_a_walkthrough_loses_the_clause_and_the_sentence_closes_up():
    said = THE_SEVERITY_CLAUSE.format(severity=_SEVERITY_LAY["Severe"],
                                      acuity=_ACUITY_LAY["Acute / New Presentation"])
    segment = _segment(A_WALKTHROUGH, severity="Severe",
                       details=f"{_as_the_kind_opens(A_WALKTHROUGH)} {said} Persona guardrails"
                               " for this segment: calm.")
    assert the_clause_dropped_from(segment)
    assert segment["details"] == (f"{_as_the_kind_opens(A_WALKTHROUGH)} Persona guardrails for"
                                  " this segment: calm.")
    assert not the_clause_dropped_from(segment)


def test_prose_that_merely_uses_a_severity_word_is_not_cut():
    details = (f"{_as_the_kind_opens(A_WALKTHROUGH)} Severity/acuity to portray: a mild expressive"
               " dysphasia; something else.")
    assert the_brief_without_the_clause(details) is None
