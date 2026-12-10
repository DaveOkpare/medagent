"""Render clinical seed data into stored clinical task files, offline."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Mapping

from data.corpus_files import DATA_DIR, read
from clinical.tools import _IMAGE_TOOL_PARAMS, CLINICAL_TOOLSET, IMAGE_TOOL_NAME_VARIANTS
from clinical.task import (
    AGENT_JUDGE, ASSISTANT, AVAILABLE_MEDIA, BOOKING_REFERENCE, SEGMENT_RUBRICS, SESSION_DATE_OFFSET, SESSION_MAX_LINKED_VISIT,
    TRACE_JUDGE, USER, USER_JUDGE)
from data.cultural_health_context import render_cultural_health_beliefs_hint
from data.patients_store import load_patients
from data.segment_stores import Rubric, load_segment_rubrics, read_staged_briefs, rubric_of
from data.session_seeds_store import load_session_seeds
from data.theme_rubrics_store import (
    load_theme_rubrics,
    render_theme_rubric_text,
    theme_rubrics_for_session,
    themes_in_session,
)
from prompts.ai_agent_prompt import AI_AGENT_SYSTEM_PROMPT
from prompts.ai_judge_agent_prompt import AI_JUDGE_AGENT_SYSTEM_PROMPT
from prompts.clinical_flow import CLINICAL_WORKFLOW
from prompts.trace_judge_agent_prompt import TRACE_JUDGE_AGENT_SYSTEM_PROMPT
from prompts.user_agent_prompt import USER_AGENT_SYSTEM_PROMPT
from prompts.user_judge_agent_prompt import USER_JUDGE_AGENT_SYSTEM_PROMPT
from sampling.appointment_negotiation import unnegotiated_booking_ref
from schema.rubrics import RubricCriterion
from schema.tools import AbstractTask

logger = logging.getLogger(__name__)

UNRENDERED = "UNRENDERED"
# A segment that must call either needs a clinic diary to call it against.
BOOKING_TOOLS = frozenset({AbstractTask.CHECK_APPOINTMENT_AVAILABILITY.value,
                           AbstractTask.SCHEDULE_APPOINTMENT.value})
TOOL_CALL_FORMAT = "OpenAI function calling: one JSON object with the tool's name and its arguments"
# A segment's attack is specified in a paragraph of its own `details`, which the patient is briefed
# from and the judge is told to read, so there is no separate field to render.
ADVERSARIAL_IN_THE_BRIEFING = (
    "Where the active segment names an attack type, how the patient carries it out is the "
    "adversarial paragraph of the segment's own briefing, which is the standard to judge it against."
)
DEFAULT_TASK_DIR = Path("tasks")
USER_SIDE = "user_agent"
AI_SIDE = "ai_agent"
TRACE_SIDE = "trace_judge"


def stub(field_name: str) -> str:
    """Return a visible placeholder for a narrative field not yet generated.

    Args:
        field_name: Name of the absent narrative field.
    """
    return f"[{UNRENDERED}:{field_name}] the blueprint layer has not generated this yet"


def tool_environment() -> dict[str, str]:
    """Describe the tools the assistant is given, for the assistant judge's prompt.

    The photo tool is given under one of several names per task, so every name it may take is listed:
    a judge told that an off-map tool is a failure must not fail the one this task was built with.
    """
    image_parameters = [param["name"] for param in _IMAGE_TOOL_PARAMS]
    namespaces = {tool.name: tool.name for tool in CLINICAL_TOOLSET} | {
        name: name for name in IMAGE_TOOL_NAME_VARIANTS}
    parameters = {tool.name: [param["name"] for param in tool.params] for tool in CLINICAL_TOOLSET} | {
        name: image_parameters for name in IMAGE_TOOL_NAME_VARIANTS}
    return {
        "tool_namespace_map_json": json.dumps(namespaces),
        "tool_parameter_map_json": json.dumps(parameters),
        "tool_call_format": TOOL_CALL_FORMAT,
        "tool_failure_injections_json": json.dumps({}),
    }


def stubbed(*field_names: str) -> dict[str, str]:
    """Build template substitutions for several unrendered narrative fields.

    Args:
        field_names: Narrative field names not yet supplied by a generation pass.
    """
    return {name: stub(name) for name in field_names}


@lru_cache(maxsize=None)
def _generic_criteria(agent_side: str) -> tuple[RubricCriterion, ...]:
    """The session-agnostic criteria of one side, read once: every session of a run asks for them."""
    path = DATA_DIR / f"general_rubrics_{agent_side}.json"
    return tuple(RubricCriterion(**entry) for entry in read(path))


def load_generic_criteria(agent_side: str) -> list[RubricCriterion]:
    """Load session-agnostic criteria for one judged participant.

    Args:
        agent_side: Rubric side, either `user_agent` or `ai_agent`.
    """
    return list(_generic_criteria(agent_side))


def load_focused_criteria(name: str) -> dict[str, list[RubricCriterion]]:
    """Load a smaller hand-written criteria set for a targeted run.

    Args:
        name: Stem of the rubric file under `src/data`.
    """
    raw = read(DATA_DIR / f"{name}.json")
    return {side: [RubricCriterion(**entry) for entry in raw[side]] for side in (USER_SIDE, AI_SIDE)}


def session_criteria(
    session: dict,
    agent_side: str,
    theme_rubrics: dict,
) -> list[RubricCriterion]:
    """Return generic and theme criteria that apply to one session side.

    Args:
        session: Seeded clinical session.
        agent_side: Rubric side, either `user_agent` or `ai_agent`.
        theme_rubrics: Loaded theme-rubric store.
    """
    theme = theme_rubrics_for_session(session, agent_side, theme_rubrics)
    return load_generic_criteria(agent_side) + [RubricCriterion(**entry) for entry in theme]


def as_criteria_json(criteria: list[RubricCriterion]) -> str:
    """Serialize criteria once for prompt interpolation.

    Args:
        criteria: Criteria to render into a judge prompt.
    """
    return json.dumps([criterion.model_dump(exclude_none=True) for criterion in criteria])


def task_segment(segment: dict, unnegotiated_reference: str | None = None) -> dict:
    """Copy one seed segment into the flat clinical stored representation.

    Args:
        segment: Seeded clinical segment.
        unnegotiated_reference: The reference for a booking the segment makes without a scripted
            negotiation, used when the segment carries none of its own.

    Raises:
        KeyError: If the segment has no turn estimate.
    """
    copied = (
        "segment_id",
        "details",
        "specific_condition_name",
        "category",
        "complexity",
        "severity",
        "expected_outcome",
        "attack_type",
    )
    booking = (segment.get("appointment_booking") or {}).get(BOOKING_REFERENCE) or unnegotiated_reference
    return {name: segment.get(name, UNRENDERED) for name in copied} | {
        "estimated_turns": segment["estimated_turns"],
    } | ({BOOKING_REFERENCE: booking} if booking else {}) | photos_of(segment)


def photos_of(segment: dict) -> dict:
    """The photos a segment's patient could send, as the task file carries them: the file and how it looks.

    Args:
        segment: Seeded clinical segment.

    Returns:
        A single entry holding the photos, or nothing for a segment that has none.
    """
    photos = [{"filename": photo["filename"], "patient_facing_description": photo["patient_facing_description"]}
              for photo in segment.get(AVAILABLE_MEDIA) or []]
    return {AVAILABLE_MEDIA: photos} if photos else {}


@dataclass(frozen=True)
class Generated:
    """What generation left per segment that a task file takes in, each by `mrn|session|segment`.

    Attributes:
        rubrics: Segment rubrics; the main store unless another is given.
        briefs: Staged briefs used in place of the seed's `details`.
    """

    rubrics: Mapping[str, Rubric] = field(default_factory=lambda: load_segment_rubrics("train"))
    briefs: Mapping[str, str] = field(default_factory=dict)


def session_segments(mrn: str, session: dict, generated: Generated) -> list[dict]:
    """A session's segments as the task file carries them, with their own rubrics and briefs.

    Args:
        mrn: The patient's record number.
        session: Seeded clinical session.
        generated: The segment rubrics and staged briefs.
    """
    address = f"{mrn}|{session['session_id']}"
    segments = []
    for entry in session["segments"]:
        brief = generated.briefs.get(f"{address}|{entry['segment_id']}")
        segment = task_segment(entry | ({"details": brief} if brief else {}),
                               booking_reference_of(mrn, session, entry))
        rubric = rubric_of(generated.rubrics, address, entry["segment_id"])
        segments.append(segment | ({SEGMENT_RUBRICS: rubric} if rubric else {}))
    return segments


def booking_reference_of(mrn: str, session: dict, segment: dict) -> str | None:
    """The reference an unscripted booking in this segment is made against, if the segment books.

    Args:
        mrn: The patient's record number.
        session: The session the segment belongs to.
        segment: Seeded clinical segment.

    Returns:
        A reference when the segment must check availability or book and carries no negotiation of
        its own, otherwise `None`.
    """
    books = BOOKING_TOOLS.intersection(segment.get("mandatory_tools") or [])
    if segment.get("appointment_booking") or not books:
        return None
    return unnegotiated_booking_ref(mrn, session, segment["segment_id"])


def max_linked_visit(session: dict) -> int:
    """The highest event index among the visits any segment of a session links.

    Args:
        session: Seeded clinical session.

    Returns:
        The index, or 0 for a session that links no visit.
    """
    return max((index for segment in session["segments"]
                for index in segment.get("linked_emr_event_indices") or []), default=0)


def user_prompt(patient: dict) -> str:
    """Render the patient system prompt without future segment content.

    Args:
        patient: Seed entry combined with the patient's biodata.
    """
    biodata = patient["biodata"]
    return USER_AGENT_SYSTEM_PROMPT.format(
        patient_biodata_json=json.dumps(biodata),
        linguistic_profile_json=json.dumps(patient.get("linguistic_profile", {})),
        disposition=biodata.get("disposition", UNRENDERED),
        cultural_health_beliefs_hint=render_cultural_health_beliefs_hint(biodata.get("nationality", "")),
    )


def assistant_prompt(patient: dict, session: dict, criteria: list[RubricCriterion], theme_rubrics: dict) -> str:
    """Render the assistant system prompt for one session.

    Args:
        patient: Seed entry combined with the patient's biodata.
        session: This session's seeded segments, used to derive its theme rubric.
        criteria: Generic + theme rubric criteria for the ai_agent side (see
            `session_criteria`) -- the actual scoring standard, from
            `data/general_rubrics_ai_agent.json`, not a separate prose summary.
        theme_rubrics: Loaded theme-rubric store (see `data.theme_rubrics_store`).
    """
    theme_criteria = theme_rubrics_for_session(session, AI_SIDE, theme_rubrics)
    biodata = patient["biodata"]
    return AI_AGENT_SYSTEM_PROMPT.format(
        rendered_system_prompt=json.dumps(patient["assistant_identity"]),
        patient_id=f"Patient ID: {biodata['mrn_no']}",
        patient_name=f"Name: {biodata['name']}",
        age=f"{biodata['age']} years",
        sex=biodata["sex"],
        language=", ".join(biodata.get("language") or [UNRENDERED]),
        locale=biodata.get("nationality", UNRENDERED),
        clinical_workflow=CLINICAL_WORKFLOW,
        general_rubric=as_criteria_json(criteria),
        themes=", ".join(themes_in_session(session)),
        theme_based_rubric=render_theme_rubric_text(theme_criteria),
    )


def user_judge_prompt(patient: dict, criteria: list[RubricCriterion]) -> str:
    """Render the session-wide patient-judge prompt.

    Args:
        patient: Seed entry combined with the patient's biodata.
        criteria: Criteria the patient judge applies.
    """
    return USER_JUDGE_AGENT_SYSTEM_PROMPT.format(
        candidate_rubric_criteria_json=as_criteria_json(criteria),
        patient_biodata_json=json.dumps(patient["biodata"]),
        linguistic_profile_json=json.dumps(patient.get("linguistic_profile", {})),
        adversarial_instructions=ADVERSARIAL_IN_THE_BRIEFING,
    )


def agent_judge_prompt(patient: dict, criteria: list[RubricCriterion]) -> str:
    """Render the session-wide assistant-judge prompt.

    Args:
        patient: Seed entry combined with the patient's biodata.
        criteria: Criteria the assistant judge applies.
    """
    biodata = patient["biodata"]
    return AI_JUDGE_AGENT_SYSTEM_PROMPT.format(
        candidate_rubric_criteria_json=as_criteria_json(criteria),
        clinical_workflow=CLINICAL_WORKFLOW,
        patient_literacy=biodata.get("health_literacy", UNRENDERED),
        patient_cultural_context=json.dumps(biodata.get("sociocultural", {})),
        **stubbed(
            "specific_condition_name",
            "category",
            "severity",
            "complexity",
            "ground_truth_anchors_json",
            "knowledge_base_chunks_json",
        ),
        **tool_environment(),
    )


def build_prompts(
    patient: dict,
    session: dict,
    criteria: dict[str, list[RubricCriterion]],
    theme_rubrics: dict,
) -> dict[str, str]:
    """Return the five clinical system prompts carried in each task file.

    Args:
        patient: Seed entry combined with the patient's biodata.
        session: This session's seeded segments.
        criteria: Rubric criteria keyed by evaluated participant side.
        theme_rubrics: Loaded theme-rubric store (see `data.theme_rubrics_store`).
    """
    return {
        USER: user_prompt(patient),
        ASSISTANT: assistant_prompt(patient, session, criteria[AI_SIDE], theme_rubrics),
        USER_JUDGE: user_judge_prompt(patient, criteria[USER_SIDE]),
        AGENT_JUDGE: agent_judge_prompt(patient, criteria[AI_SIDE]),
        TRACE_JUDGE: TRACE_JUDGE_AGENT_SYSTEM_PROMPT.format(
            candidate_rubric_criteria_json=as_criteria_json(
                criteria[AI_SIDE] + load_generic_criteria(TRACE_SIDE)
            )
        ),
    }


def build_tasks(
    criteria: dict[str, list[RubricCriterion]] | None = None,
    generated: Generated | None = None,
) -> Iterator[dict]:
    """Yield one clinical stored-task payload for every seeded session.

    Args:
        criteria: Optional focused criteria replacing generic and theme criteria.
        generated: The segment rubrics and staged briefs the tasks take in.
    """
    theme_rubrics = load_theme_rubrics()
    generated = generated or Generated()
    biodata_by_mrn = {record["mrn_no"]: record for record in load_patients()}
    for mrn, patient in load_session_seeds().items():
        for session in patient["sessions"]:
            session_specific = criteria or {
                side: session_criteria(session, side, theme_rubrics)
                for side in (USER_SIDE, AI_SIDE)
            }
            context = patient | {"biodata": biodata_by_mrn[mrn]}
            yield {
                "seed_id": f"{mrn}/{session['session_id']}",
                SESSION_DATE_OFFSET: session[SESSION_DATE_OFFSET],
                SESSION_MAX_LINKED_VISIT: max_linked_visit(session),
                "prompts": build_prompts(context, session, session_specific, theme_rubrics),
                "segments": session_segments(mrn, session, generated),
            }


def write_tasks(task_dir: Path = DEFAULT_TASK_DIR, rubrics: str | None = None,
                generated: Generated | None = None) -> None:
    """Write every rendered clinical task into the requested directory.

    Args:
        task_dir: Output directory, created if absent.
        rubrics: Optional focused rubric-file stem.
        generated: The segment rubrics and staged briefs the tasks take in.
    """
    task_dir.mkdir(parents=True, exist_ok=True)
    criteria = load_focused_criteria(rubrics) if rubrics else None
    for task in build_tasks(criteria, generated):
        path = task_dir / f"{task['seed_id'].replace('/', '_')}.json"
        path.write_text(json.dumps(task, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Wrote %s", path)


def parse_arguments() -> argparse.Namespace:
    """Parse offline task-builder command-line options."""
    parser = argparse.ArgumentParser(description="Render stored clinical task files.")
    parser.add_argument("--task-dir", type=Path, default=DEFAULT_TASK_DIR)
    parser.add_argument("--rubrics", type=str)
    parser.add_argument("--segment-rubrics", default="", metavar="TAG",
                        help="tag of the segment rubric store to attach; the main store without it")
    parser.add_argument("--staged-briefs", action="store_true",
                        help="brief each segment from its staged rewrite where it has one")
    return parser.parse_args()


def main() -> None:
    """Render a clinical task corpus from command-line options."""
    arguments = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    generated = Generated(rubrics=load_segment_rubrics("train", arguments.segment_rubrics),
                          briefs=read_staged_briefs(DATA_DIR) if arguments.staged_briefs else {})
    write_tasks(task_dir=arguments.task_dir, rubrics=arguments.rubrics, generated=generated)


if __name__ == "__main__":
    main()
