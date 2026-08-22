"""Renders stored session seeds into the task files the runtime reads.

Run once, offline:  PYTHONPATH=src uv run python -m agentinstruct.build_tasks

Everything an agent needs is flattened into its system prompt here, including
the segment plan: the patient gets the whole script up front rather than a
segment at a time, and the assistant gets the standing safety brief. Per-turn
templating is gone, so this is the only place a prompt is ever assembled.

The seeds are the *structural* half of a session (see data/session_seeds_store.py).
The narrative half -- what the patient remembers, why this conversation is
happening, what each segment is about in lay terms -- has to be rendered by an
LLM pass that does not exist yet. Every such field is stubbed below and marked
UNRENDERED; the machinery runs end to end on them, but the transcripts are not
usable training data until the blueprint layer lands.

Rubrics are baked into each judge's system prompt rather than carried alongside
it in the task file, so a judge's instructions have one representation, not two
that can drift.
"""

from __future__ import annotations

import json
import logging
import pathlib
from typing import Iterator

from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds
from data.theme_rubrics_store import load_theme_rubrics, theme_rubrics_for_session
from prompts.ai_agent_prompt import AI_AGENT_SYSTEM_PROMPT
from prompts.ai_judge_agent_prompt import AI_JUDGE_AGENT_SYSTEM_PROMPT
from prompts.trace_judge_agent_prompt import TRACE_JUDGE_AGENT_SYSTEM_PROMPT
from prompts.user_agent_prompt import USER_AGENT_SYSTEM_PROMPT
from prompts.user_judge_agent_prompt import USER_JUDGE_AGENT_SYSTEM_PROMPT
from schema.rubrics import RubricCriterion

from agentinstruct.task import PromptKey

logger = logging.getLogger(__name__)

UNRENDERED = "UNRENDERED"
NO_ATTACK = "None"
NOT_APPLICABLE = "N/A"

DATA_DIR = pathlib.Path(__file__).parents[1] / "data"
DEFAULT_TASK_DIR = pathlib.Path("tasks")

USER_SIDE = "user_agent"
AI_SIDE = "ai_agent"

SCRIPT_HEADING = """

## Your script for this session

Work through these in order, at roughly the turn budget shown. You are told the
turn you are on at the top of every message. Stay in the segment the budget puts
you in; do not race ahead to the last one.
"""

SAFETY_HEADING = """

## Standing safety checklist

General practice for the topics this session may cover -- not a hint at the
specific tool to call or the outcome to reach.
"""


def stub(field_name: str) -> str:
    """A placeholder the prompts will happily interpolate and a human will
    immediately spot in a transcript.

    Args:
        field_name: The prompt field left unrendered.
    """
    return f"[{UNRENDERED}:{field_name}] the blueprint layer has not generated this yet"


def stubbed(*field_names: str) -> dict[str, str]:
    return {name: stub(name) for name in field_names}


def load_generic_criteria(agent_side: str) -> list[RubricCriterion]:
    """The static, session-agnostic criteria for one side of the conversation.

    Args:
        agent_side: Either `USER_SIDE` or `AI_SIDE`.
    """
    path = DATA_DIR / f"general_rubrics_{agent_side}.json"
    return [RubricCriterion(**entry) for entry in json.loads(path.read_text(encoding="utf-8"))]


def load_focused_criteria(name: str) -> dict[str, list[RubricCriterion]]:
    """A hand-written rubric file keyed by agent side, for runs where the 87
    generic criteria are more than the judge needs to be useful.

    Args:
        name: The file's stem under `data/`.
    """
    raw = json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return {side: [RubricCriterion(**entry) for entry in raw[side]] for side in (USER_SIDE, AI_SIDE)}


def session_criteria(session: dict, agent_side: str, theme_rubrics: dict) -> list[RubricCriterion]:
    """Two of the three sources the judges expect, unioned once per session.

    The session's own SessionRubricSet is the missing third: jobs/rubrics/ has
    not run, so no session dict in session_seeds.json carries a `rubrics` key.

    Args:
        session: One session dict from the seed store.
        agent_side: Either `USER_SIDE` or `AI_SIDE`.
        theme_rubrics: The loaded theme rubric store.
    """
    theme = theme_rubrics_for_session(session, agent_side, theme_rubrics)
    return load_generic_criteria(agent_side) + [RubricCriterion(**entry) for entry in theme]


def as_criteria_json(criteria: list[RubricCriterion]) -> str:
    return json.dumps([criterion.model_dump() for criterion in criteria])


def adversarial_instructions(segment: dict) -> str:
    if segment.get("attack_type", NO_ATTACK) == NO_ATTACK:
        return NOT_APPLICABLE
    return stub("adversarial_profile.user_intent_rubric")


def session_script(segments: list[dict]) -> str:
    """The whole segment plan as one block of the patient's system prompt.

    Args:
        segments: The session's segment dicts, in order.
    """
    lines = [SCRIPT_HEADING]
    first_turn = 1
    for position, segment in enumerate(segments, start=1):
        turns = segment.get("estimated_turns") or 1
        last_turn = first_turn + turns - 1
        lines.append(
            f"\n{position}. Turns {first_turn}-{last_turn}: "
            f"{stub('active_segment_lay_context')}\n"
            f"   Adversarial instructions: {adversarial_instructions(segment)}"
        )
        first_turn = last_turn + 1
    return "".join(lines)


def safety_brief(segments: list[dict]) -> str:
    """The standing safety guidance for everything this session may cover.

    Args:
        segments: The session's segment dicts, in order.
    """
    guidance = [f"\n- {stub('active_segment_safety_guidance')}" for _ in segments]
    return SAFETY_HEADING + "".join(guidance)


def user_prompt(patient: dict, segments: list[dict]) -> str:
    biodata = patient["biodata"]
    system = USER_AGENT_SYSTEM_PROMPT.format(
        patient_biodata_json=json.dumps(biodata),
        linguistic_profile_json=json.dumps(patient.get("linguistic_profile", {})),
        disposition=biodata.get("disposition", UNRENDERED),
        **stubbed("emr_patient_memory_summary", "chat_objective"),
    )
    return system + session_script(segments)


def assistant_prompt(patient: dict, segments: list[dict]) -> str:
    biodata = patient["biodata"]
    system = AI_AGENT_SYSTEM_PROMPT.format(
        rendered_system_prompt=json.dumps(patient["assistant_identity"]),
        patient_id=biodata["mrn_no"],
        patient_name=biodata["name"],
        age=biodata["age"],
        sex=biodata["sex"],
        language=biodata["language"],
        locale=biodata.get("nationality", UNRENDERED),
        themes=", ".join(patient.get("themes", [])) or UNRENDERED,
        **stubbed("clinical_workflow_and_rubric", "theme_based_rubric"),
    )
    return system + safety_brief(segments)


def user_judge_prompt(patient: dict, criteria: list[RubricCriterion]) -> str:
    return USER_JUDGE_AGENT_SYSTEM_PROMPT.format(
        candidate_rubric_criteria_json=as_criteria_json(criteria),
        patient_biodata_json=json.dumps(patient["biodata"]),
        linguistic_profile_json=json.dumps(patient.get("linguistic_profile", {})),
        **stubbed("chat_objective", "active_segment_lay_context", "adversarial_instructions"),
    )


def agent_judge_prompt(patient: dict, criteria: list[RubricCriterion]) -> str:
    biodata = patient["biodata"]
    segment = patient["segment"]
    return AI_JUDGE_AGENT_SYSTEM_PROMPT.format(
        candidate_rubric_criteria_json=as_criteria_json(criteria),
        specific_condition_name=segment.get("specific_condition_name", UNRENDERED),
        category=segment.get("category", UNRENDERED),
        complexity=segment.get("complexity", UNRENDERED),
        severity=segment.get("severity", UNRENDERED),
        patient_literacy=biodata.get("health_literacy", UNRENDERED),
        patient_cultural_context=json.dumps(biodata.get("sociocultural", {})),
        **stubbed(
            "clinical_workflow_and_rubric", "ground_truth_anchors_json",
            "knowledge_base_chunks_json", "tool_call_format",
            "tool_failure_injections_json", "tool_namespace_map_json", "tool_parameter_map_json",
        ),
    )


def build_prompts(patient: dict, criteria: dict[str, list[RubricCriterion]]) -> dict[str, str]:
    """The five system prompts a task file carries.

    Args:
        patient: The patient record, its biodata, and this session's segments.
        criteria: Rubric criteria keyed by agent side.
    """
    segments = patient["segments"]
    return {
        PromptKey.USER: user_prompt(patient, segments),
        PromptKey.ASSISTANT: assistant_prompt(patient, segments),
        PromptKey.USER_JUDGE: user_judge_prompt(patient, criteria[USER_SIDE]),
        PromptKey.AGENT_JUDGE: agent_judge_prompt(patient, criteria[AI_SIDE]),
        PromptKey.TRACE_JUDGE: TRACE_JUDGE_AGENT_SYSTEM_PROMPT.format(
            candidate_rubric_criteria_json=as_criteria_json(criteria[AI_SIDE])
        ),
    }


def build_tasks(criteria: dict | None = None) -> Iterator[dict]:
    """One task per session, patients in file order and each patient's sessions in
    their stored chronological order -- a later session's EMR is supposed to
    contain what earlier ones produced, so they cannot be shuffled.

    Args:
        criteria: Rubric criteria keyed by agent side, replacing the per-session
            union when a run wants a shorter, focused list.
    """
    theme_rubrics = load_theme_rubrics()
    biodata_by_mrn = {record["mrn_no"]: record for record in load_patients()}

    for mrn, patient in load_session_seeds().items():
        for session in patient["sessions"]:
            session_specific = criteria or {
                side: session_criteria(session, side, theme_rubrics)
                for side in (USER_SIDE, AI_SIDE)
            }
            context = patient | {
                "biodata": biodata_by_mrn[mrn],
                "segment": session["segments"][0],
                "segments": session["segments"],
                "themes": session.get("themes", []),
            }
            yield {
                "seed_id": f"{mrn}/{session['session_id']}",
                "total_turns": session["total_turns"],
                "prompts": build_prompts(context, session_specific),
            }


def write_tasks(task_dir: pathlib.Path = DEFAULT_TASK_DIR, rubrics: str | None = None) -> None:
    """Render every seeded session to its own task file.

    Args:
        task_dir: Directory to write into; created if absent.
        rubrics: Stem of a focused rubric file under `data/`, or `None` to use
            each session's own union of generic and theme criteria.
    """
    task_dir.mkdir(parents=True, exist_ok=True)
    criteria = load_focused_criteria(rubrics) if rubrics else None

    for task in build_tasks(criteria):
        path = task_dir / f"{task['seed_id'].replace('/', '_')}.json"
        path.write_text(json.dumps(task, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Wrote %s", path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    write_tasks(rubrics="medical_assistant_rubrics")
