"""Every brief quotes the visit its own segment cites.

Covers `let_a_brief_quote_the_visit_it_cites`. Five thousand two hundred and sixty-nine briefs quote
a visit summary verbatim and ninety-three quoted one the record no longer held, because correcting a
recap never reached the copy of it inside the brief. The citation is the authority -- a segment's
topic, look-back and walkthrough are all graded off `linked_emr_event_indices` -- so the quote is
what moved.

The recall matters as much as the repair here: two openers found 3,960 quoting briefs and a third,
"Context:", found 1,309 more. The first test holds the census so a fourth opener cannot go unnoticed.

The report is held to the same standard as the data. A census line counted on every run -- the two
summaries carrying quotation marks of their own -- read as two outstanding repairs on a corpus that
had none, so the nesting is now reported only with the requote it belongs to.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from sampling.let_a_brief_quote_the_visit_it_cites import (
    AS_A_NESTING_IS_REPORTED, AS_A_REWRITE_IS_REPORTED, A_BRIEF_QUOTING_PAST_ITS_CITATION,
    A_QUOTE_MARK, COHORT_FILES, DATA_DIR,
    WHERE_A_BRIEF_QUOTES_A_RECAP, as_a_brief_quotes_it, settled, the_brief_requoted,
    the_quotes_in, the_recaps_of, the_visit_a_segment_cites, the_visit_to_quote)

THE_RECORDS = {cohort: read(DATA_DIR / files[0])
               for cohort, files in COHORT_FILES.items()}
THE_CONVERSATIONS = {cohort: read(DATA_DIR / files[1])
                     for cohort, files in COHORT_FILES.items()}
# Four fewer again: `let_a_visit_the_record_cannot_place_be_dropped` took out the ten day visits
# dated inside a stay that no day was free for, and four conversations cited the only visit
# their record held for what they discussed, so each went with its visit.
A_BRIEF_QUOTING_A_RECAP = 5265
A_RECORD_WORTH_TRUSTING = 1900


def every_quoting_segment(cohort):
    """Each segment of one cohort that quotes a recap, with its record and conversation."""
    for record in THE_RECORDS[cohort]:
        recaps = the_recaps_of(record)
        conversations = THE_CONVERSATIONS[cohort].get(record["mrn_no"]) or {}
        for session in conversations.get("sessions") or ():
            for segment in session.get("segments") or ():
                if the_quotes_in(str(segment.get("details") or "")):
                    yield record, recaps, session, segment


def test_the_audit_reads_the_records_rather_than_finding_none() -> None:
    assert sum(len(records) for records in THE_RECORDS.values()) >= A_RECORD_WORTH_TRUSTING


def test_the_corpus_holds_the_briefs_the_openers_were_measured_against() -> None:
    """A fourth way of introducing a quote would drop this count, not pass silently."""
    found = sum(len(the_quotes_in(str(segment.get("details") or "")))
                for cohort in THE_CONVERSATIONS
                for conversations in THE_CONVERSATIONS[cohort].values()
                for session in conversations.get("sessions") or ()
                for segment in session.get("segments") or ())
    assert found == A_BRIEF_QUOTING_A_RECAP


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_every_brief_quotes_the_summary_of_the_visit_it_cites(cohort: str) -> None:
    adrift = []
    for record, recaps, session, segment in every_quoting_segment(cohort):
        instead = the_visit_to_quote(record["mrn_no"], session, segment)
        cited = instead if instead is not None else the_visit_a_segment_cites(segment, recaps)
        if cited is None:
            continue
        wanted = as_a_brief_quotes_it(recaps[cited])
        for _, _, quoted in the_quotes_in(str(segment.get("details") or "")):
            if quoted != wanted:
                adrift.append(f"{record['mrn_no']} {session.get('session_id')}"
                              f"/{segment.get('segment_id')}")
    assert adrift == [], adrift


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_brief_quotes_a_summary_that_no_visit_of_the_record_holds(cohort: str) -> None:
    """The fault as the reviewer meets it: a quote of a recap the record has since corrected."""
    adrift = []
    for record, recaps, session, segment in every_quoting_segment(cohort):
        held = {as_a_brief_quotes_it(one) for one in recaps.values() if one}
        for _, _, quoted in the_quotes_in(str(segment.get("details") or "")):
            if quoted and quoted not in held:
                adrift.append(f"{record['mrn_no']} {session.get('session_id')}")
    assert adrift == [], adrift


def test_a_brief_quoting_nothing_is_passed_over() -> None:
    assert the_quotes_in("Innocent is presenting again with a cough and no history to go on.") == []


def test_each_opener_is_found() -> None:
    for opener, lead in zip(WHERE_A_BRIEF_QUOTES_A_RECAP,
                            ("a past visit. Back then:", "what actually happened then:",
                             "a past record. Context:")):
        assert the_quotes_in(f'{lead} "{"x" * 90}" and then the rest.')


def test_the_quotes_are_returned_latest_first() -> None:
    """Rewriting from the end keeps the spans of the earlier quotes where they were."""
    details = f'Back then: "{"a" * 90}" ... Context: "{"b" * 90}" done.'
    assert [quoted[0] for _, _, quoted in the_quotes_in(details)] == ["b", "a"]


def test_a_summary_with_no_quotation_marks_is_carried_as_written() -> None:
    assert as_a_brief_quotes_it("He was seen in clinic.") == "He was seen in clinic."


def test_a_summary_quoting_the_patient_is_nested_in_single_quotes() -> None:
    assert as_a_brief_quotes_it('his leg feels like "a burning fire"') == (
        "his leg feels like 'a burning fire'")


def test_a_brief_is_requoted_from_the_visit_it_cites() -> None:
    segment = {"details": f'Back then: "{"old text " * 12}" Now something new.'}
    assert the_brief_requoted(segment, "He was seen in clinic.") == 1
    assert segment["details"] == 'Back then: "He was seen in clinic." Now something new.'


def test_a_brief_already_quoting_its_visit_is_left_alone() -> None:
    segment = {"details": 'Back then: "He was seen in clinic." Now something new.'}
    assert the_brief_requoted(segment, "He was seen in clinic.") == 0


def test_a_brief_quoting_a_summary_with_its_own_quotes_settles() -> None:
    """Requoting twice must be a no-op, or the pass rewrites the same brief on every run."""
    recap = 'his leg feels like "a burning fire" tonight'
    segment = {"details": f'Back then: "{"stale " * 20}" Now something new.'}
    assert the_brief_requoted(segment, recap) == 1
    assert the_brief_requoted(segment, recap) == 0


def test_a_segment_citing_no_summarised_visit_has_none_to_quote() -> None:
    assert the_visit_a_segment_cites({"linked_emr_event_indices": [9]}, {3: "A summary."}) is None


def test_a_segment_citing_nothing_has_none_to_quote() -> None:
    assert the_visit_a_segment_cites({}, {3: "A summary."}) is None


def test_a_segment_citing_a_visit_whose_summary_is_blank_has_none_to_quote() -> None:
    assert the_visit_a_segment_cites({"linked_emr_event_indices": [3]}, {3: ""}) is None


def test_the_first_summarised_visit_a_segment_cites_is_the_one_quoted() -> None:
    assert the_visit_a_segment_cites({"linked_emr_event_indices": [9, 3]}, {3: "A summary."}) == 3


def test_the_recaps_of_a_record_are_keyed_by_the_visit_they_describe() -> None:
    record = {"expected_event_timeline": [{"event_index": 4, "encounter_summary": " A summary. "}]}
    assert the_recaps_of(record) == {4: "A summary."}


def test_a_timeline_entry_with_no_visit_index_is_passed_over() -> None:
    assert the_recaps_of({"expected_event_timeline": [{"encounter_summary": "A summary."}]}) == {}


def test_no_brief_now_quotes_past_its_citation() -> None:
    """The workaround is empty because the citation it worked around was re-pointed.

    EV000102's obesity segment quoted the obesity admission and cited the antiretroviral review
    beside it. `let_a_citation_point_at_the_visit_its_brief_quotes` moved the citation onto the
    admission, so the brief and its citation agree and nothing needs quoting past one.
    """
    assert A_BRIEF_QUOTING_PAST_ITS_CITATION == {}
    assert the_visit_to_quote("EV000102", {"session_id": "S-002"},
                              {"segment_id": "SEG-01"}) is None


def test_another_record_trusts_its_own_citation() -> None:
    assert the_visit_to_quote("PT000129", {"session_id": "S-007"},
                              {"segment_id": "SEG-01"}) is None


def test_the_record_that_quoted_past_its_citation_now_agrees_with_it() -> None:
    """What the retired row leaves behind: the brief and the citation reading one visit."""
    record = next(one for one in THE_RECORDS["eval"] if one["mrn_no"] == "EV000102")
    recaps = the_recaps_of(record)
    segment = next(one
                   for session in THE_CONVERSATIONS["eval"]["EV000102"]["sessions"]
                   if session["session_id"] == "S-002"
                   for one in session["segments"] if one["segment_id"] == "SEG-01")
    cited = the_visit_a_segment_cites(segment, recaps)
    assert cited == 1
    assert the_quotes_in(str(segment["details"]))[0][2] == as_a_brief_quotes_it(recaps[cited])


def test_requoting_one_record_reports_what_it_did() -> None:
    record = {"mrn_no": "PT000001",
              "expected_event_timeline": [{"event_index": 1, "encounter_summary": "A summary."}]}
    conversations = {"sessions": [{"session_id": "S-01", "segments": [
        {"segment_id": "G-1", "linked_emr_event_indices": [1],
         "details": f'Back then: "{"stale " * 20}" and now.'}]}]}
    assert settled(record, conversations) == {"a brief requoted from the visit it cites": 1}


def test_a_record_with_no_conversations_reports_nothing() -> None:
    record = {"mrn_no": "PT000001",
              "expected_event_timeline": [{"event_index": 1, "encounter_summary": "A summary."}]}
    assert settled(record, {}) == {}


def test_a_quotation_mark_is_the_character_the_openers_close_on() -> None:
    assert A_QUOTE_MARK == '"'


def test_a_settled_brief_quoting_a_summary_with_its_own_quotes_reports_nothing() -> None:
    """A note on a rewrite, counted without one, reads as a repair the corpus still owes."""
    record = {"mrn_no": "PT000001", "expected_event_timeline": [
        {"event_index": 1, "encounter_summary": 'He said it feels like "a burning fire".'}]}
    conversations = {"sessions": [{"session_id": "S-01", "segments": [
        {"segment_id": "G-1", "linked_emr_event_indices": [1],
         "details": 'Back then: "He said it feels like \'a burning fire\'." and now.'}]}]}
    assert settled(record, conversations) == {}


def test_requoting_a_summary_with_its_own_quotes_reports_the_nesting() -> None:
    record = {"mrn_no": "PT000001", "expected_event_timeline": [
        {"event_index": 1, "encounter_summary": 'He said it feels like "a burning fire".'}]}
    conversations = {"sessions": [{"session_id": "S-01", "segments": [
        {"segment_id": "G-1", "linked_emr_event_indices": [1],
         "details": f'Back then: "{"stale " * 20}" and now.'}]}]}
    assert settled(record, conversations) == {AS_A_REWRITE_IS_REPORTED[0]: 1,
                                              AS_A_NESTING_IS_REPORTED: 1}


def test_a_nesting_is_not_one_of_the_names_that_write_a_cohort_out() -> None:
    assert AS_A_NESTING_IS_REPORTED not in AS_A_REWRITE_IS_REPORTED


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_the_corpus_leaves_this_pass_nothing_to_report(cohort: str) -> None:
    """The whole report, not only the repairs: a settled corpus answers with an empty dict."""
    reported: dict = {}
    for record in THE_RECORDS[cohort]:
        conversations = THE_CONVERSATIONS[cohort].get(record["mrn_no"]) or {}
        for name, how_many in settled(record, conversations).items():
            reported[name] = reported.get(name, 0) + how_many
    assert reported == {}, reported
