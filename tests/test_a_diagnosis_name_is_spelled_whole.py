"""A diagnosis name is spelled the way its own record spells the condition.

Covers `let_a_diagnosis_name_be_spelled_whole`: one truncated name, in the diagnosis and in the
assessment that restates it, against the registered condition two fields away.
"""

import json
import pathlib

import pytest

from data.corpus_files import read
from sampling.let_a_diagnosis_name_be_spelled_whole import AS_A_NAME_IS_SPELLED

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
A_TRUNCATED_NAME = "Stevens-John "


def the_charts(cohort: str) -> dict:
    """Read one cohort's records, keyed by MRN."""
    return read(DATA_DIR / CHART_FILES[cohort])


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_no_record_truncates_the_name_anywhere(cohort):
    """The truncation is gone from the diagnoses and from the prose alike."""
    assert A_TRUNCATED_NAME not in json.dumps(the_charts(cohort), ensure_ascii=False)


@pytest.mark.parametrize("row", [row for rows in AS_A_NAME_IS_SPELLED.values() for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_the_visit_spells_the_name_its_own_condition_gives(row):
    """The visit's diagnosis reads as the condition its metadata registers."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    event = next(one for one in the_charts(cohort)[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    named = [diagnosis["name"] for diagnosis in event["metadata"]["diagnoses"]]
    assert any(row.read_as in name for name in named)
    registered = event["metadata"]["linked_condition"]
    assert row.read_as.split()[0] in registered
