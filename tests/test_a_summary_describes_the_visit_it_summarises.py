"""A summary describes the visit it summarises, not the one before it.

Covers `let_a_summary_describe_the_visit_it_summarises`: six summaries that described something
their own visit did not -- one of them the whole summary of the admission it relapsed from -- and
the note highlight the first of them was taken from.
"""

import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_a_summary_describe_the_visit_it_summarises import AS_A_VISIT_IS_SUMMARISED

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}
# A note that moves a figure says what it moved from, and names the visit it moved from at.
A_MOVED_FIGURE = re.compile(
    r"(?i)(?P<now>\d+(?:\.\d+)?)\s*(?:%|mmHg|kg|mg/dL|mmol/L|g/dL)?,?\s*"
    r"(?:which is |now )?(?:down|up|improved|risen|fallen|increased|decreased)\s*"
    r"(?:from|to)\s*(?P<was>\d+(?:\.\d+)?)\s*"
    r"(?:%|mmHg|kg|mg/dL|mmol/L|g/dL)?[^.;\n]{0,40}?(?:previous|last|prior|earlier)")


def the_cohort(cohort: str):
    """Read one cohort's charts and the profiles that summarise them."""
    return (read(DATA_DIR / name)
            for name in COHORTS[cohort])


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_no_summary_keeps_the_figure_its_note_moved_away_from(cohort):
    """Where a note says a figure moved, the summary holds the figure it moved to."""
    charts, records = the_cohort(cohort)
    stale = []
    for one in records:
        for planned in one.get("expected_event_timeline") or ():
            said = planned.get("encounter_summary") or ""
            event = next((each for each in charts.get(one["mrn_no"]) or ()
                          if each["metadata"]["event_index"] == planned.get("event_index")), None)
            if not event or not said:
                continue
            written = " ".join(value for value
                               in ((event.get("note") or {}).get("note") or {}).values()
                               if isinstance(value, str))
            for found in A_MOVED_FIGURE.finditer(written):
                now, was = found.group("now"), found.group("was")
                if was in said and now not in said:
                    stale.append(f"{one['mrn_no']} e{planned['event_index']}: summary keeps "
                                 f"{was} where the note moved to {now}")
    assert not stale, "\n".join(stale)


@pytest.mark.parametrize("row", [row for rows in AS_A_VISIT_IS_SUMMARISED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_the_summary_and_its_highlight_read_off_this_visit(row):
    """The previous visit's summary is gone from both the entry and its note highlight."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    _charts, records = the_cohort(cohort)
    planned = next(one for one in next(each for each in records
                                       if each["mrn_no"] == row.mrn)["expected_event_timeline"]
                   if one["event_index"] == row.at)
    assert row.said not in planned["encounter_summary"]
    assert row.read_as in planned["encounter_summary"]
    if row.highlighted:
        highlights = planned["key_highlights"]["note_highlights"]
        assert row.highlighted not in highlights
        assert row.reads_as in highlights
