"""A new case cites only a visit about its own illness, or none.

Covers `let_a_new_case_cite_no_other_illnesss_visit`: the six rows read by hand, that a segment whose links are
neither the old nor the new reading stops the pass, that a second run changes nothing, and that the brief of the
re-linked grounded presentation quotes the visit it now cites.
"""

import copy
from functools import lru_cache
from pathlib import Path

import pytest

from data.corpus_files import read
from sampling.let_a_new_case_cite_no_other_illnesss_visit import (
    AS_THE_LINKS_SHOULD_READ,
    SEED_FILES,
    links_settled,
    segment_of,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


@lru_cache(maxsize=None)
def _seeds(cohort):
    return read(DATA_DIR / SEED_FILES[cohort])


@lru_cache(maxsize=None)
def _charts(cohort):
    return read(DATA_DIR / {"train": "emr.json", "eval": "emr_eval.json"}[cohort])


def _cohort_of(mrn):
    return "train" if mrn.startswith("PT") else "eval"


def test_each_row_is_settled_in_the_stored_corpus():
    for row in AS_THE_LINKS_SHOULD_READ:
        segment = segment_of(_seeds(_cohort_of(row.mrn))[row.mrn], row)
        assert tuple(segment["linked_emr_event_indices"]) == row.instead, row


def test_a_second_run_changes_nothing():
    for cohort in SEED_FILES:
        assert links_settled(copy.deepcopy(_seeds(cohort))) == 0


def test_a_segment_citing_something_neither_row_reading_names_stops_the_pass():
    seeds = copy.deepcopy(_seeds("train"))
    row = next(one for one in AS_THE_LINKS_SHOULD_READ if one.mrn == "PT000167")
    segment_of(seeds["PT000167"], row)["linked_emr_event_indices"] = [1]
    with pytest.raises(ValueError, match="neither"):
        links_settled(seeds)


def test_a_row_naming_a_segment_the_record_lacks_is_refused():
    row = AS_THE_LINKS_SHOULD_READ[0]
    with pytest.raises(ValueError, match="holds no"):
        segment_of({"sessions": []}, row)


def test_every_cited_visit_exists_and_is_dated_before_the_conversation_that_cites_it():
    from sampling.integrity_corrections import parse_date_offset_days_ago as days_ago
    for row in AS_THE_LINKS_SHOULD_READ:
        cohort = _cohort_of(row.mrn)
        record = _seeds(cohort)[row.mrn]
        sitting = next(one for one in record["sessions"] if one["session_id"] == row.session)
        held = {visit["metadata"]["event_index"]: visit for visit in _charts(cohort)[row.mrn]}
        for index in row.instead:
            assert days_ago(held[index]["metadata"]["date_offset"]) >= days_ago(sitting["date_offset"]), row


def test_the_regrounded_presentation_quotes_a_gastroenteritis_and_not_the_brain_injury():
    row = next(one for one in AS_THE_LINKS_SHOULD_READ if one.mrn == "EV000229")
    details = segment_of(_seeds("eval")["EV000229"], row)["details"]
    assert "Acute Gastroenteritis" in details and "traumatic brain injury" not in details.lower()
