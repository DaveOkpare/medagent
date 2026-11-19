"""The prompt fields a generation pass has not yet written, and the ones the tools already fill."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical.build_tasks import agent_judge_prompt, user_judge_prompt, user_prompt  # noqa: E402
from clinical.tools import CLINICAL_TOOLSET  # noqa: E402

PATIENT = {"biodata": {"nationality": "Nigerian", "disposition": "calm", "health_literacy": "low"},
           "linguistic_profile": {}}
LEFT_EMPTY = ("chat_objective", "emr_patient_memory_summary", "active_segment_lay_context")


def test_the_session_briefing_and_memory_fields_are_not_rendered_into_any_system_prompt():
    prompts = user_prompt(PATIENT) + user_judge_prompt(PATIENT, []) + agent_judge_prompt(PATIENT, [])
    for name in LEFT_EMPTY:
        assert f"[UNRENDERED:{name}]" not in prompts
        assert "{" + name + "}" not in prompts


def test_the_assistant_judge_is_told_every_tool_name_and_its_parameters():
    prompt = agent_judge_prompt(PATIENT, [])
    for tool in CLINICAL_TOOLSET:
        assert json.dumps(tool.name) in prompt
        for param in tool.params:
            assert json.dumps(param["name"]) in prompt


def test_the_assistant_judge_tool_environment_has_no_placeholder_left():
    prompt = agent_judge_prompt(PATIENT, [])
    for name in ("tool_namespace_map_json", "tool_parameter_map_json", "tool_call_format",
                 "tool_failure_injections_json"):
        assert f"[UNRENDERED:{name}]" not in prompt


def test_the_assistant_judge_still_marks_the_per_segment_ground_truth_unrendered():
    assert "[UNRENDERED:ground_truth_anchors_json]" in agent_judge_prompt(PATIENT, [])
