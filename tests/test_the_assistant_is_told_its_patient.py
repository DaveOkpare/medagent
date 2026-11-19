"""The assistant's system prompt names the record it serves, and its triage tool names the vocabulary."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical.build_tasks import assistant_prompt  # noqa: E402
from clinical.tools import CLINICAL_TOOLSET  # noqa: E402
from schema.base import TriageCategory, TriageOutcome  # noqa: E402

PATIENT = {"assistant_identity": {"assistant_name": "Aria"},
           "biodata": {"mrn_no": "EV000123", "name": "Ada Obi", "age": 34, "sex": "F",
                       "language": ["Igbo", "English"], "nationality": "Nigerian"}}
SESSION = {"segments": [{"discussion_type": "Educational Inquiry"}]}


def _prompt():
    return assistant_prompt(PATIENT, SESSION, [], {})


def test_the_prompt_gives_the_record_number_every_record_tool_takes_as_patient_id():
    assert "Patient ID: EV000123" in _prompt()


def test_the_prompt_names_the_patient_and_where_they_are_from():
    prompt = _prompt()
    assert "Ada Obi" in prompt and "34 years, F, Igbo, English, Nigerian" in prompt


def test_the_prompt_has_no_placeholder_left_unfilled():
    prompt = _prompt()
    for name in ("patient_id", "patient_name", "age", "sex", "language", "locale"):
        assert "{" + name + "}" not in prompt


def test_the_triage_tool_lists_every_outcome_and_category_it_accepts():
    params = {param["name"]: param["description"]
              for tool in CLINICAL_TOOLSET if tool.name == "log_triage_outcome" for param in tool.params}
    assert all(outcome.value in params["outcome"] for outcome in TriageOutcome)
    assert all(category.value in params["triage_category"] for category in TriageCategory)
