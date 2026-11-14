"""A note dates the visit it is written at today, not at that visit's own offset.

Covers `let_the_current_visit_be_dated_today`: six labels that wrote the metadata's own date
offset and then called it the current visit, and four openings that wrote it after
"Date of visit:".
"""

import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_the_current_visit_be_dated_today import AS_THE_VISIT_IS_DATED

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# A label dating the current visit, in any of the spellings the corpus writes an interval in:
# "4 months ago (current visit)", "-42 months (current visit)", "30 months ago (current visit)".
A_DATED_CURRENT_VISIT = re.compile(
    r"(?i)-?\d+(?:\.\d+)?[\s  ‑-]*(?:day|week|month|year)s?"
    r"(?:\s+ago)?\s*\(current visit\)")
# The same leak with the mask off: the generator's field name, with the offset after it.
A_LEAKED_VISIT_DATE = re.compile(r"(?i)\b(?:date of visit|visit date)\s*:?\s*-?\d")
# And the offset left in the sentence itself, signed: "the assessment at -8 months",
# "attended the outpatient clinic on -4 weeks".
A_SIGNED_OFFSET = re.compile(
    r"(?i)\b(?:at|on)\s+-\d+(?:\.\d+)?\s*(?:day|week|month|year)s?\b")


def the_charts(cohort: str) -> dict:
    """Read one cohort's records, keyed by MRN."""
    return read(DATA_DIR / CHART_FILES[cohort])


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_no_note_dates_its_own_visit_in_the_past(cohort):
    """A visit cannot be both the current one and a number of months ago."""
    dated = [f"{mrn} e{event['metadata']['event_index']} {field}: {found.group(0)!r}"
             for mrn, series in the_charts(cohort).items()
             for event in series
             for field, said in (((event.get("note") or {}).get("note")) or {}).items()
             if isinstance(said, str)
             for found in [A_DATED_CURRENT_VISIT.search(said)] if found]
    assert not dated, "\n".join(dated)


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_no_note_opens_a_field_with_the_generators_own_date_field(cohort):
    """"Date of visit: -30 months" is the offset the metadata already carries."""
    leaked = [f"{mrn} e{event['metadata']['event_index']} {field}: {found.group(0)!r}"
              for mrn, series in the_charts(cohort).items()
              for event in series
              for field, said in (((event.get("note") or {}).get("note")) or {}).items()
              if isinstance(said, str)
              for found in [A_LEAKED_VISIT_DATE.search(said)] if found]
    assert not leaked, "\n".join(leaked)


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_no_note_leaves_a_signed_offset_in_its_prose(cohort):
    """An offset is the generator's arithmetic; a note counts from the visit that states it."""
    signed = [f"{mrn} e{event['metadata']['event_index']} {field}: {found.group(0)!r}"
              for mrn, series in the_charts(cohort).items()
              for event in series
              for field, said in (((event.get("note") or {}).get("note")) or {}).items()
              if isinstance(said, str)
              for found in [A_SIGNED_OFFSET.search(said)] if found]
    assert not signed, "\n".join(signed)


@pytest.mark.parametrize("row", [row for rows in AS_THE_VISIT_IS_DATED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_every_dated_label_reads_as_the_corpus_dates_today(row):
    """The label that carried the offset is gone, and what replaces it is there."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    event = next(one for one in the_charts(cohort)[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    said = event["note"]["note"][row.field]
    assert row.said not in said
    assert row.read_as in said


def test_a_problem_list_may_still_mark_which_entry_is_this_visits():
    """PT000308's list marks the entry without dating it, and is not one of these."""
    sprain = next(one for one in the_charts("train")["PT000308"]
                  if one["metadata"]["event_index"] == 11)
    assert "(current visit)" in sprain["note"]["note"]["subjective"]
