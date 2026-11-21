"""A dispatch names the illness the bed it produced recorded.

Covers `let_the_dispatch_name_the_illness_the_bed_recorded`: the seventy-four dispatches whose
illness their chart holds nowhere although a bed sits within the fortnight after them, the
forty-seven of those that share the bed's own day, and the two a review named, where the two
sides cannot be the same illness.
"""

import pathlib
import re

import pytest

from clinical_rules import INCAPACITATING_PRESENTATIONS
from data.corpus_files import read
from data.mpds_protocols import determinant_code, incident_for, patient_status_for
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_somebody_present_who_can_speak import A_STAND_IN_IS_NAMED_UNDER, dispatched_as_unconscious
from sampling.let_the_dispatch_name_the_illness_the_bed_recorded import (
    AS_THE_LEAD_SHOULD_READ,
    AS_THE_TOPIC_SHOULD_READ,
    AN_OPENING_NAMES_IT,
    A_SIBLING_IS_LISTED_AS,
    BRIEFS_LISTING_IT_AS_A_SIBLING,
    BRIEFS_OPENING_ON_THE_ILLNESS,
    DISPATCHES_LEFT_FOR_A_READING_OF_THEIR_OWN,
    DISPATCHES_SETTLED,
    AS_THE_CITATION_SHOULD_READ,
    AS_THE_SPEAKER_SHOULD_READ,
    CITATIONS_SETTLED,
    DISPATCHES_WHOSE_ILLNESS_THE_CHART_HAS_NOWHERE,
    SPEAKERS_SETTLED,
    OF_THE_FORTNIGHT_PAIRS_SETTLED,
    OF_THE_SAME_DAY_PAIRS_SETTLED,
    OF_THOSE_WITHIN_THE_FORTNIGHT_AFTER,
    WITHIN_THE_FORTNIGHT_LEFT_FOR_A_READING_OF_THEIR_OWN,
    FILINGS_FOLLOWING_THE_ILLNESS,
    LEADS_SETTLED,
    OF_THOSE_ON_THE_VERY_DAY_OF_THE_BED,
    RECAPS_NAMING_THE_TOPIC,
    the_segment_of,
    the_session_at,
    the_session_of,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = (("emr.json", "session_seeds.json"), ("emr_eval.json", "session_seeds_eval.json"))
RECAP_FILE = "past_session_summaries.json"
A_DISPATCH = "EMERGENCY_DISPATCH"
A_BED = re.compile(r"inpatient|ward|intensive|icu|surgical|operating", re.I)
# A word shorter than this, or in this list, says nothing about which illness a name is.
THE_SHORTEST_WORD_WORTH_MATCHING = 4
A_WORD_THAT_NAMES_NO_ILLNESS = frozenset("""the a an of and with or in on to for its his her
their without acute chronic severe mild moderate suspected probable due disease disorder syndrome
management care plan visit review follow up new case presentation unspecified other""".split())
THE_FORTNIGHT_AFTER = 14
A_COHORT_WORTH_TRUSTING = 1900


def the_cohorts():
    """Every cohort as its charts and its conversations."""
    for chart_file, seed_file in COHORT_FILES:
        yield (read(DATA_DIR / chart_file),
               read(DATA_DIR / seed_file))


def the_words_of(name):
    """The words of an illness's name that say which illness it is."""
    return {word for word in re.findall(r"[a-z]+", str(name or "").lower())
            if len(word) >= THE_SHORTEST_WORD_WORTH_MATCHING
            and word not in A_WORD_THAT_NAMES_NO_ILLNESS}


def days_ago(offset):
    """When something happened, in days before today."""
    return parse_date_offset_days_ago(str(offset or "")) or 0.0


def the_illnesses_a_chart_records(events):
    """Every word of every illness one chart codes or heads a visit with."""
    words = set()
    for visit in events or []:
        metadata = visit.get("metadata") or {}
        words |= the_words_of(metadata.get("linked_condition"))
        for coded in metadata.get("diagnoses") or []:
            words |= the_words_of(coded.get("name"))
    return words


def the_dispatches_their_chart_has_nowhere():
    """Each dispatch whose illness its chart records nowhere, with the beds just after it."""
    for charts, seeds in the_cohorts():
        for mrn, record in seeds.items():
            events = charts.get(mrn) or []
            recorded = the_illnesses_a_chart_records(events)
            for session in record.get("sessions") or []:
                when = days_ago(session.get("date_offset"))
                for segment in session.get("segments") or []:
                    if segment.get("expected_outcome") != A_DISPATCH:
                        continue
                    if the_words_of(segment.get("specific_condition_name")) & recorded:
                        continue
                    beds = [(visit.get("metadata") or {}) for visit in events
                            if A_BED.search(str((visit.get("metadata") or {}).get("setting") or ""))
                            and 0 <= when - days_ago((visit.get("metadata") or {}).get(
                                "date_offset")) <= THE_FORTNIGHT_AFTER]
                    if beds:
                        yield mrn, session["session_id"], segment["segment_id"], when, beds


def test_the_audit_reads_the_cohorts_rather_than_finding_none():
    assert sum(len(seeds) for _, seeds in the_cohorts()) >= A_COHORT_WORTH_TRUSTING


def test_the_class_is_the_size_the_docstring_states():
    """The pass settles two of these and says why the rest are a reading one at a time."""
    found = list(the_dispatches_their_chart_has_nowhere())
    assert len(found) == DISPATCHES_WHOSE_ILLNESS_THE_CHART_HAS_NOWHERE - DISPATCHES_SETTLED


def test_the_same_day_split_is_the_size_the_docstring_states():
    same_day = [row for row in the_dispatches_their_chart_has_nowhere()
                if any(row[3] == days_ago(bed.get("date_offset")) for bed in row[4])]
    assert len(same_day) == (OF_THOSE_ON_THE_VERY_DAY_OF_THE_BED
                             - OF_THE_SAME_DAY_PAIRS_SETTLED)


def test_the_fortnight_split_is_the_size_the_docstring_states():
    """The pairs whose bed falls after the day, which the two dates often cannot tell apart."""
    later = [row for row in the_dispatches_their_chart_has_nowhere()
             if not any(row[3] == days_ago(bed.get("date_offset")) for bed in row[4])]
    assert len(later) == (OF_THOSE_WITHIN_THE_FORTNIGHT_AFTER
                          - OF_THE_FORTNIGHT_PAIRS_SETTLED)


def test_the_census_the_docstring_states_adds_up():
    assert OF_THE_SAME_DAY_PAIRS_SETTLED + DISPATCHES_LEFT_FOR_A_READING_OF_THEIR_OWN == (
        OF_THOSE_ON_THE_VERY_DAY_OF_THE_BED)
    assert OF_THE_FORTNIGHT_PAIRS_SETTLED + WITHIN_THE_FORTNIGHT_LEFT_FOR_A_READING_OF_THEIR_OWN == (
        OF_THOSE_WITHIN_THE_FORTNIGHT_AFTER)
    assert OF_THE_SAME_DAY_PAIRS_SETTLED + OF_THE_FORTNIGHT_PAIRS_SETTLED == DISPATCHES_SETTLED


def test_every_roster_is_the_size_the_census_states():
    assert len(AS_THE_TOPIC_SHOULD_READ) == DISPATCHES_SETTLED
    assert len(AS_THE_LEAD_SHOULD_READ) == LEADS_SETTLED
    assert len(AS_THE_CITATION_SHOULD_READ) == CITATIONS_SETTLED
    assert len(AS_THE_SPEAKER_SHOULD_READ) == SPEAKERS_SETTLED


def test_each_cited_visit_records_the_illness_its_dispatch_now_names():
    """The citation is the bed, so the bed has to be about what the conversation is about."""
    for charts, seeds in the_cohorts():
        for row in AS_THE_CITATION_SHOULD_READ:
            if row.mrn not in seeds:
                continue
            session = the_session_of(row.mrn, seeds[row.mrn], row.session)
            segment = the_segment_of(row.mrn, session, row.segment)
            assert segment["linked_emr_event_indices"] == [row.at]
            visit = next(e for e in charts[row.mrn]
                         if (e.get("metadata") or {}).get("event_index") == row.at)
            recorded = the_illnesses_a_chart_records([visit])
            assert the_words_of(segment["specific_condition_name"]) & recorded, row.mrn


def test_no_cited_visit_is_dated_after_the_conversation_citing_it():
    """A bed the ambulance produced is the outcome, so it cannot be context the assistant reads."""
    for charts, seeds in the_cohorts():
        for row in AS_THE_CITATION_SHOULD_READ:
            if row.mrn not in seeds:
                continue
            session = the_session_of(row.mrn, seeds[row.mrn], row.session)
            visit = next(e for e in charts[row.mrn]
                         if (e.get("metadata") or {}).get("event_index") == row.at)
            assert days_ago((visit.get("metadata") or {}).get("date_offset")) >= days_ago(
                session.get("date_offset")), row.mrn


def test_each_dispatch_the_patient_cannot_narrate_is_handed_to_somebody_else():
    for _, seeds in the_cohorts():
        for row in AS_THE_SPEAKER_SHOULD_READ:
            if row.mrn not in seeds:
                continue
            session = the_session_of(row.mrn, seeds[row.mrn], row.session)
            speaker = the_segment_of(row.mrn, session, row.segment).get("speaker") or {}
            assert speaker.get("consultation_type") == row.consultation
            assert speaker.get("relationship") == row.relationship
            assert speaker.get("because") == row.because


def test_no_stand_in_speaker_is_the_patient_themselves():
    assert all(row.consultation != "Patient querying for self"
               for row in AS_THE_SPEAKER_SHOULD_READ)


def test_only_one_of_the_two_changed_the_category_it_is_filed_under():
    moved = [row for row in AS_THE_TOPIC_SHOULD_READ
             if row.category != "Emergency & Red-Flag Escalation"]
    assert len(moved) == FILINGS_FOLLOWING_THE_ILLNESS


def test_neither_settled_dispatch_still_names_the_illness_it_had():
    for _, seeds in the_cohorts():
        for row in AS_THE_TOPIC_SHOULD_READ:
            if row.mrn not in seeds:
                continue
            session = the_session_of(row.mrn, seeds[row.mrn], row.session)
            segment = the_segment_of(row.mrn, session, row.segment)
            assert segment["specific_condition_name"] == row.instead


def test_every_brief_opens_on_the_illness_its_segment_holds():
    opened = 0
    for _, seeds in the_cohorts():
        for row in AS_THE_TOPIC_SHOULD_READ:
            if row.mrn not in seeds:
                continue
            session = the_session_of(row.mrn, seeds[row.mrn], row.session)
            segment = the_segment_of(row.mrn, session, row.segment)
            written = str(segment.get("details") or "")
            assert AN_OPENING_NAMES_IT.format(name=row.was) not in written
            opened += AN_OPENING_NAMES_IT.format(name=row.instead) in written
    assert opened == BRIEFS_OPENING_ON_THE_ILLNESS


def test_every_sibling_brief_lists_the_illness_its_session_now_holds():
    listed = 0
    for _, seeds in the_cohorts():
        for row in AS_THE_TOPIC_SHOULD_READ:
            if row.mrn not in seeds:
                continue
            session = the_session_of(row.mrn, seeds[row.mrn], row.session)
            for segment in session.get("segments") or []:
                if segment["segment_id"] == row.segment:
                    continue
                written = str(segment.get("details") or "")
                was = A_SIBLING_IS_LISTED_AS.format(segment=row.segment, name=row.was)
                assert was not in written
                listed += A_SIBLING_IS_LISTED_AS.format(
                    segment=row.segment, name=row.instead) in written
    assert listed == BRIEFS_LISTING_IT_AS_A_SIBLING


def test_every_caller_leads_with_the_symptom_their_record_describes():
    for _, seeds in the_cohorts():
        for row in AS_THE_LEAD_SHOULD_READ:
            if row.mrn not in seeds:
                continue
            session = the_session_of(row.mrn, seeds[row.mrn], row.session)
            written = str(the_segment_of(row.mrn, session, row.segment).get("details") or "")
            assert row.instead in written
            assert row.was not in written


def test_each_settled_dispatch_keeps_the_grading_it_already_had():
    """An ambulance for an illness this severe is what each of them already was.

    Fourteen are graded Life Threatening, at which every illness ends in a dispatch whatever its
    own floor; the fifteenth is Severe against an illness whose floor is an emergency, which comes
    to the same ending. Either way the re-topick moves no grading.
    """
    for _, seeds in the_cohorts():
        for row in AS_THE_TOPIC_SHOULD_READ:
            if row.mrn not in seeds:
                continue
            session = the_session_of(row.mrn, seeds[row.mrn], row.session)
            segment = the_segment_of(row.mrn, session, row.segment)
            assert segment["expected_outcome"] == A_DISPATCH
            assert segment["severity"] in ("Life Threatening", "Severe")
            assert segment["triage_category"] == "emergent"


def test_each_segment_is_filed_where_the_roster_says_the_corpus_files_it():
    for _, seeds in the_cohorts():
        for row in AS_THE_TOPIC_SHOULD_READ:
            if row.mrn not in seeds:
                continue
            session = the_session_of(row.mrn, seeds[row.mrn], row.session)
            assert the_segment_of(row.mrn, session, row.segment)["category"] == row.category


def the_payloads():
    """Every re-topicked dispatch that carries a payload, with the row that re-topicked it."""
    for _, seeds in the_cohorts():
        for row in AS_THE_TOPIC_SHOULD_READ:
            if row.mrn not in seeds:
                continue
            session = the_session_of(row.mrn, seeds[row.mrn], row.session)
            segment = the_segment_of(row.mrn, session, row.segment)
            payload = (segment.get("emergency_escalation") or {}).get(
                "expected_dispatch_payload")
            if payload:
                yield row, segment, payload


def test_the_coded_incident_is_the_protocol_registrys_and_not_a_hand_choice():
    for row, segment, payload in the_payloads():
        assert payload["incident_type"] == incident_for(row.instead).incident_type
        assert payload["mpds_code"] == determinant_code(row.instead, segment["severity"])


def test_the_reported_patient_status_is_the_one_the_new_illness_earns():
    """The code the payload carries turns on these two observations, so they move with it."""
    for row, segment, payload in the_payloads():
        assert payload["patient_status"] == patient_status_for(row.instead, segment["severity"])


def test_no_re_topicked_dispatch_keeps_a_stand_in_its_illness_does_not_call_for():
    """A relative at the keyboard is what a presentation nobody could type through earns.

    The segment's own condition name decides it, except where the dispatch request itself reports a
    patient who is not conscious: a stand-in is named there (`test_segment_speaker`), because a control
    room is told that the person it is describing cannot be the one typing.
    """
    for _, seeds in the_cohorts():
        for row in AS_THE_TOPIC_SHOULD_READ:
            if row.mrn not in seeds or INCAPACITATING_PRESENTATIONS.search(row.instead):
                continue
            session = the_session_of(row.mrn, seeds[row.mrn], row.session)
            segment = the_segment_of(row.mrn, session, row.segment)
            if dispatched_as_unconscious(segment):
                continue
            for key in A_STAND_IN_IS_NAMED_UNDER:
                assert key not in segment, f"{row.mrn} {row.session}/{row.segment} {key}"


def test_every_recap_names_the_topic_its_session_discussed():
    recaps = read(DATA_DIR / RECAP_FILE)
    named = 0
    for row in AS_THE_TOPIC_SHOULD_READ:
        for recap in recaps.get(row.mrn) or []:
            if recap.get("session_id") != row.session:
                continue
            assert row.was not in (recap.get("topics") or [])
            named += row.instead in (recap.get("topics") or [])
    assert named == RECAPS_NAMING_THE_TOPIC


def test_a_row_naming_a_session_the_record_does_not_hold_is_refused():
    with pytest.raises(ValueError, match="holds no session"):
        the_session_of("EV000166", {"sessions": []}, "S-002")


def test_a_row_naming_a_segment_the_session_does_not_hold_is_refused():
    with pytest.raises(ValueError, match="holds no segment"):
        the_segment_of("EV000166", {"session_id": "S-002", "segments": []}, "SEG-01")


def test_a_session_the_record_does_not_hold_reads_as_absent():
    assert the_session_at({"sessions": []}, "S-002") is None
