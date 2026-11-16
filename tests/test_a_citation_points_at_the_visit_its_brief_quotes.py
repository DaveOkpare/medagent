"""A citation names the visit its own brief quotes.

Covers `let_a_citation_point_at_the_visit_its_brief_quotes`: the one conversation whose two
statements of which visit it reads disagreed, and the audit read back over both cohorts.
"""

import functools
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from sampling.let_a_citation_point_at_the_visit_its_brief_quotes import (
    AS_THE_CITATION_SHOULD_READ,
    BRIEFS_QUOTING_A_VISIT_THEY_DO_NOT_CITE,
    COHORT_FILES,
    the_citation_settled,
    the_visit_a_brief_quotes,
)


@functools.lru_cache(maxsize=2)
def the_cohort(cohort):
    """One cohort's seeds, briefs and the timelines its briefs quote."""
    seed_file, brief_file, patient_file = COHORT_FILES[cohort]
    timelines = {
        one["mrn_no"]: {item.get("event_index"): str(item.get("encounter_summary") or "")
                        for item in one.get("expected_event_timeline") or []}
        for one in read(ROOT / "src" / "data" / patient_file)}
    return (read(ROOT / "src" / "data" / seed_file),
            read(ROOT / "src" / "data" / brief_file), timelines)


def every_grounded_conversation(cohort):
    """Each conversation that cites a visit, with what it cites and what its brief quotes."""
    seeds, briefs, timelines = the_cohort(cohort)
    for mrn, seed in seeds.items():
        timeline = timelines.get(mrn) or {}
        for session in seed.get("sessions") or []:
            for segment in session.get("segments") or []:
                cited = [int(one) for one
                         in re.findall(r"\d+", str(segment.get("linked_emr_event_indices") or ""))]
                if not cited:
                    continue
                brief = briefs.get(f"{mrn}|{session.get('session_id')}|{segment.get('segment_id')}")
                if not isinstance(brief, str):
                    continue
                yield (mrn, session.get("session_id"), segment.get("segment_id"), cited,
                       the_visit_a_brief_quotes(brief, timeline))


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_brief_quotes_a_visit_its_own_segment_does_not_cite(cohort):
    adrift = [(mrn, f"{session}/{segment}", cited, quoted)
              for mrn, session, segment, cited, quoted in every_grounded_conversation(cohort)
              if quoted and not set(quoted) & set(cited)]
    assert adrift == []


@pytest.mark.parametrize("row", AS_THE_CITATION_SHOULD_READ, ids=[r.mrn for r in AS_THE_CITATION_SHOULD_READ])
def test_each_citation_reads_as_the_row_settles_it(row):
    seeds, _briefs, _timelines = the_cohort(row.cohort)
    session = next(one for one in seeds[row.mrn]["sessions"]
                   if one.get("session_id") == row.session)
    segment = next(one for one in session["segments"]
                   if one.get("segment_id") == row.segment)
    cited = [int(one) for one
             in re.findall(r"\d+", str(segment.get("linked_emr_event_indices") or ""))]
    assert tuple(cited) == row.instead
    assert the_citation_settled(segment, row) is False


def test_the_citation_it_took_is_the_visit_about_its_own_topic():
    """EV000102's obesity conversation now reads the obesity admission, not the drug review."""
    row = AS_THE_CITATION_SHOULD_READ[0]
    _seeds, _briefs, timelines = the_cohort(row.cohort)
    summaries = timelines[row.mrn]
    assert "Severe obesity" in summaries[row.instead[0]]
    assert "ART clinic review" in summaries[row.was[0]]


def test_the_brief_was_the_side_that_was_right():
    """The repair moved the citation because the brief already quoted the right visit."""
    row = AS_THE_CITATION_SHOULD_READ[0]
    _seeds, briefs, timelines = the_cohort(row.cohort)
    brief = briefs[f"{row.mrn}|{row.session}|{row.segment}"]
    assert the_visit_a_brief_quotes(brief, timelines[row.mrn]) == list(row.instead)


def test_the_class_is_the_size_it_was_measured_as():
    assert len(AS_THE_CITATION_SHOULD_READ) == BRIEFS_QUOTING_A_VISIT_THEY_DO_NOT_CITE


def test_a_segment_citing_neither_visit_is_refused():
    row = AS_THE_CITATION_SHOULD_READ[0]
    with pytest.raises(ValueError, match="neither the citation"):
        the_citation_settled({"linked_emr_event_indices": [7]}, row)


def test_a_brief_quoting_nothing_names_no_visit():
    assert the_visit_a_brief_quotes("No quoted passage here at all.", {1: "a summary"}) == []
