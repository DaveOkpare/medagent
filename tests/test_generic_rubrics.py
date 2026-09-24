"""The two generic rubric files are the contract every judge reads; they must parse as one."""

import json
from pathlib import Path

import pytest

from schema.rubrics import RubricCriterion

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
GENERIC_FILES = ("general_rubrics_ai_agent.json", "general_rubrics_user_agent.json")


def _criteria(name):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", GENERIC_FILES)
def test_every_generic_criterion_validates(name):
    for entry in _criteria(name):
        RubricCriterion(**entry)


@pytest.mark.parametrize("name", GENERIC_FILES)
def test_ids_are_unique(name):
    ids = [entry["id"] for entry in _criteria(name)]
    assert len(ids) == len(set(ids))


def test_themed_criteria_validate_too():
    for sides in json.loads((DATA_DIR / "theme_based_rubrics.json").read_text(encoding="utf-8")).values():
        for entries in sides.values():
            for entry in entries:
                RubricCriterion(**entry)
