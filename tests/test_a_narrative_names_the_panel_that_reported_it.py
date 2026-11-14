"""A narrative names the panel that reported the figure it quotes.

Covers `let_a_narrative_name_the_panel_that_reported_it`: a full blood count counts cells, and
PT000838's day-1 line credited it with the creatinine its Admission Screen reported.
"""

import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_a_narrative_name_the_panel_that_reported_it import AS_A_PANEL_IS_NAMED

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# The verb has to sit between the panel and the result, or a list of panels ordered -- "full
# blood count, renal function and random glucose" -- reads as an attribution. And no comma may
# sit between them, because "electrolytes, renal function and full blood count showed stable
# renal parameters" names the renal panel as part of its own subject.
REPORTS = (r"\s*(?:showed|revealed|demonstrated|confirmed|returned|reported|indicated|"
           r"was notable for)\s*")
# A panel joined to another by "and" shares that subject rather than owning the result:
# PT000974's "electrolytes, renal function and full blood count showed stable renal parameters"
# names the renal panel in its own subject and is correct.
NOT_THE_WHOLE_SUBJECT = r"(?<!and )(?<!, )"
CREDITS_A_BLOOD_COUNT = re.compile(
    r"(?i)" + NOT_THE_WHOLE_SUBJECT
    + r"\b(?:full blood count|FBC|complete blood count|CBC|haemogram)\b" + REPORTS
    + r"[^.;\n,]{0,40}?\b(?:creatinine|urea|potassium|sodium|bicarbonate|eGFR|"
    r"glomerular filtration|bilirubin|ALT|AST|albumin)\b")
CREDITS_A_RENAL_PANEL = re.compile(
    r"(?i)" + NOT_THE_WHOLE_SUBJECT + r"\b(?:renal function|urea and electrolytes|U&E)\b"
    + REPORTS
    + r"[^.;\n,]{0,40}?\b(?:haemoglobin|hemoglobin|platelets?|white cell|WBC|neutrophil)\b")


def the_charts(cohort: str) -> dict:
    """Read one cohort's records, keyed by MRN."""
    return read(DATA_DIR / CHART_FILES[cohort])


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_no_narrative_credits_a_panel_with_a_result_it_does_not_report(cohort):
    """A blood count does not measure a creatinine, nor a renal panel a haemoglobin."""
    credited = [f"{mrn} e{event['metadata']['event_index']} {field}: {found.group(0)!r}"
                for mrn, series in the_charts(cohort).items()
                for event in series
                for field, said in (((event.get("note") or {}).get("note")) or {}).items()
                if isinstance(said, str)
                for pattern in (CREDITS_A_BLOOD_COUNT, CREDITS_A_RENAL_PANEL)
                for found in [pattern.search(said)] if found]
    assert not credited, "\n".join(credited)


def test_a_panel_named_as_part_of_a_list_is_left_alone():
    """PT000974's subject is "electrolytes, renal function and full blood count"."""
    narrative = next(one for one in the_charts("train")["PT000974"]
                     if one["metadata"]["event_index"] == 1)
    said = narrative["note"]["note"]["hospital_course_narrative"]
    assert "renal function and full blood count showed stable renal parameters" in said


@pytest.mark.parametrize("row", [row for rows in AS_A_PANEL_IS_NAMED.values() for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_the_sentence_names_the_panel_the_visit_drew(row):
    """The panel credited is gone and the one that reported the figure is there."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    event = next(one for one in the_charts(cohort)[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    said = event["note"]["note"][row.field]
    assert row.said not in said
    assert row.read_as in said
    drawn = {(lab.get("panel_name") or "").lower() for lab in event.get("lab_results") or ()}
    assert "admission screen" in drawn
