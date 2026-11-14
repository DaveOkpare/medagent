"""The two generic rubric files are the contract every judge reads; they must parse as one."""

from pathlib import Path

import pytest

from data.corpus_files import read
from schema.rubrics import RubricCriterion

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
GENERIC_FILES = ("general_rubrics_ai_agent.json", "general_rubrics_user_agent.json")


def _criteria(name):
    return read(DATA_DIR / name)


@pytest.mark.parametrize("name", GENERIC_FILES)
def test_every_generic_criterion_validates(name):
    for entry in _criteria(name):
        RubricCriterion(**entry)


@pytest.mark.parametrize("name", GENERIC_FILES)
def test_ids_are_unique(name):
    ids = [entry["id"] for entry in _criteria(name)]
    assert len(ids) == len(set(ids))


def test_themed_criteria_validate_too():
    for sides in read(DATA_DIR / "theme_based_rubrics.json").values():
        for entries in sides.values():
            for entry in entries:
                RubricCriterion(**entry)
