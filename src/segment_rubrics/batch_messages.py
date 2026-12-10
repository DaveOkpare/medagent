"""Build the requests that write every segment's own rubrics.

One request per segment whose brief has been rewritten, because a rubric written from the old template
brief would be as generic as the brief. The system half of the prompt carries the standing library and is
identical in every request, so it is one cached block; the user half carries only what is particular to the
segment (`segment_rubrics.context`). This module builds dicts and never imports the SDK, so requests can be
written out and priced with no key and no network.
"""

import json
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from briefs.batch_messages import A_BATCH_CACHE, price_requests
from clinical.patient_state import THE_PATIENT_STATE
from data.corpus_files import DATA_DIR, read
from data.segment_details import as_a_details_id
from jobs.common.prompt_utils import split_system_user
from jobs.segment_details.build_batch_input import COHORTS
from jobs.segment_details.context import media_block, occasion_of, presentation_axes
from jobs.segment_details.parse_batch_output import GENERATED_DETAILS, PARAGRAPH_LABELS, paragraphs_in
from prompts.segment_rubric_prompt import SEGMENT_RUBRIC_PROMPT
from segment_rubrics import context
from segment_rubrics.counts import Phase, counts_sentence, pass_sentence

MODEL = "claude-opus-5-5"
AN_EFFORT = "medium"
# The pilot's rubrics ran to 6,400-10,800 output tokens on Opus and 11,100-16,000+ on Haiku, which writes longer
# and was cut off at 16,000 in four of ten; the ceiling leaves Haiku room, and costs nothing unless it is used.
MAX_OUTPUT_TOKENS = 32000
EXPECTED_OUTPUT_TOKENS_A_RUBRIC = 10000
CUSTOM_ID_PREFIX = "segmentrubrics"
CUSTOM_ID_PARTS = 5
# A stage's request carries the stage's name as a sixth part.
CUSTOM_ID_PARTS_WITH_A_STAGE = 6
_CRITERION: Dict[str, Any] = {
    "type": "object",
    "properties": {name: {"type": "string"} for name in ("id", "title", "category", "match_criteria", "when")}
                  | {"weight": {"type": "integer"}},
    "required": ["id", "title", "category", "match_criteria", "weight", "when"],
    "additionalProperties": False}
AS_RUBRICS_ARE_RETURNED: Dict[str, Any] = {
    "type": "json_schema",
    "schema": {"type": "object",
               "properties": {"session_id": {"type": "string"}, "segment_id": {"type": "string"},
                              "ai_agent": {"type": "array", "items": _CRITERION},
                              "user_agent": {"type": "array", "items": _CRITERION}},
               "required": ["session_id", "segment_id", "ai_agent", "user_agent"],
               "additionalProperties": False}}


def custom_id(cohort: str, mrn: str, session_id: str, segment_id: str, stage: str = "") -> str:
    """The id that names exactly which segment, and which stage of it, an answer belongs to."""
    return f"{CUSTOM_ID_PREFIX}::{cohort}::{mrn}::{session_id}::{segment_id}" + (f"::{stage}" if stage else "")


def parse_custom_id(value: str) -> Tuple[str, str, str, str]:
    """The cohort, patient, session and segment a custom id names.

    Raises:
        ValueError: If the id is not one this stage wrote.
    """
    parts = value.split("::")
    if len(parts) not in (CUSTOM_ID_PARTS, CUSTOM_ID_PARTS_WITH_A_STAGE) or parts[0] != CUSTOM_ID_PREFIX:
        msg = f"Not a segment-rubrics custom_id: {value!r}"
        raise ValueError(msg)
    return parts[1], parts[2], parts[3], parts[4]


def stage_of(identifier: str) -> str:
    """The stage a custom id names, or an empty string for a request that covers the whole segment."""
    parts = identifier.split("::")
    return parts[5] if len(parts) == CUSTOM_ID_PARTS_WITH_A_STAGE else ""


FULL_LIBRARY, SAMPLED_LIBRARY = "full", "sample"
# How many standing criteria a sampled library keeps from each category.
SAMPLED_PER_CATEGORY = 2


def the_system_prompt(library: str = FULL_LIBRARY) -> List[Dict[str, Any]]:
    """The rubric prompt's system half with the standing library filled in, as one cached block.

    Args:
        library: `full` gives every standing criterion; `sample` gives the weightiest few of each category,
            which shows the structure at a fraction of the length.
    """
    system, _user = split_system_user(SEGMENT_RUBRIC_PROMPT)
    assistant, patient = (read(DATA_DIR / name) for name in
                          ("general_rubrics_ai_agent.json", "general_rubrics_user_agent.json"))
    if library == SAMPLED_LIBRARY:
        assistant, patient = (context.sampled_library(ones, SAMPLED_PER_CATEGORY) for ones in (assistant, patient))
    text = system.format(
        library_scope="This is every criterion of the library." if library == FULL_LIBRARY
        else "This is a sample of the library, a few from each category; the rest are not shown.",
        assistant_library=context.library_lines(assistant),
        patient_library=context.library_lines(patient),
        patient_state_fields="\n".join(f"- {name}: {means}" for name, means in THE_PATIENT_STATE.items()))
    return [{"type": "text", "text": text, "cache_control": A_BATCH_CACHE}]


def has_a_rewritten_brief(segment: Dict[str, Any]) -> bool:
    """Whether the segment's brief is a rewrite with all six paragraphs, the only kind a rubric is written from."""
    return (segment.get("details_source") == GENERATED_DETAILS
            and set(paragraphs_in(segment.get("details") or "")) == set(PARAGRAPH_LABELS))


def _user_message(user_template: str, segment: Dict[str, Any], who: Dict[str, Any], themes: Dict[str, Any],
                  phase: Optional[Phase] = None) -> str:
    """One segment's user half, from the segment and what surrounds it (`record`, `patient`, `plan_items`, `photos`)."""
    return user_template.format(
        session_id=who["session_id"], segment_id=segment["segment_id"],
        segment_facts=context.segment_facts(segment),
        counts=pass_sentence(phase) if phase else counts_sentence(),
        brief_fields=context.brief_fields(segment["details"]),
        encounter_summary=context.encounter_summary(segment, who["plan_items"]),
        investigations=context.investigations(segment, who["events"]),
        photo=media_block(segment, who["photos"]),
        presentation=presentation_axes(segment, who["patient"], who["occasion"]),
        guidance=context.guidance(segment),
        escalation_and_booking=context.escalation_and_booking(segment),
        carried_forward=context.carried_forward(segment, who["record"]),
        theme_library=context.theme_library(segment["discussion_type"], themes))


@dataclass(frozen=True)
class Written:
    """One segment a rubric is written for, with everything its requests are built from.

    Attributes:
        cohort: `train` or `eval`.
        mrn: The patient.
        segment: The segment, carrying the brief the rubric is written from.
        who: What surrounds it: `record`, `patient`, `plan_items`, `photos`, `events`, `occasion`, `session_id`.
    """

    cohort: str
    mrn: str
    segment: Dict[str, Any]
    who: Dict[str, Any]

    def custom_id(self, stage: str = "") -> str:
        """The id of this segment's request for one stage."""
        return custom_id(self.cohort, self.mrn, self.who["session_id"], self.segment["segment_id"], stage)


def segments_to_write(skipped: Optional[List[int]] = None, staged: Optional[Mapping[str, str]] = None
                      ) -> Iterator[Written]:
    """Every segment with a rewritten brief, across both cohorts.

    Args:
        skipped: A one-item list the count of segments without a rewritten brief is added to.
        staged: Rewritten briefs by segment address, for writing rubrics before the briefs are applied to
            the corpus; only the segments named here are yielded, each carrying its staged brief. `None` reads
            the briefs the corpus holds.
    """
    media = read(DATA_DIR / "media_findings.json")
    for cohort, patients_file, emr_file, seeds_file in COHORTS:
        patients = {patient["mrn_no"]: patient for patient in read(DATA_DIR / patients_file)}
        emr = read(DATA_DIR / emr_file)
        for mrn, record in read(DATA_DIR / seeds_file).items():
            patient = patients.get(mrn)
            if patient is None:
                continue
            plan_items = {item["event_index"]: item for item in patient.get("expected_event_timeline") or []}
            for session in record["sessions"]:
                for segment in session["segments"]:
                    written = _with_its_brief(segment, as_a_details_id(mrn, session["session_id"], segment["segment_id"]),
                                              staged)
                    if written is None:
                        if skipped is not None:
                            skipped[0] += 1
                        continue
                    yield Written(cohort, mrn, written, {
                        "record": record, "patient": patient, "plan_items": plan_items,
                        "photos": media.get(mrn, []), "session_id": session["session_id"],
                        "events": {event["metadata"]["event_index"]: event for event in emr.get(mrn, [])},
                        "occasion": occasion_of(segment, session, plan_items)})


def every_request(skipped: Optional[List[int]] = None, staged: Optional[Mapping[str, str]] = None,
                  model: str = MODEL, library: str = FULL_LIBRARY,
                  phases: Sequence[Optional[Phase]] = (None,)) -> Iterator[Dict[str, Any]]:
    """The rubric requests of every segment with a rewritten brief, across both cohorts.

    Args:
        skipped: As `segments_to_write` takes it.
        staged: As `segments_to_write` takes it.
        model: The model that writes the rubrics.
        library: `full` or `sample`, as `the_system_prompt` takes it.
        phases: The stages to write a request for; the default `(None,)` is one request for the whole segment.

    Yields:
        Each request: a `custom_id` and the `params` of a non-streaming message.
    """
    _system, user_template = split_system_user(SEGMENT_RUBRIC_PROMPT)
    system, themes = the_system_prompt(library), read(DATA_DIR / "theme_based_rubrics.json")
    for one in segments_to_write(skipped, staged):
        for phase in phases:
            message = _user_message(user_template, one.segment, one.who, themes, phase)
            yield {"custom_id": one.custom_id(phase.name if phase else ""),
                   "params": {"model": model, "max_tokens": MAX_OUTPUT_TOKENS, "system": system,
                              "output_config": {"effort": AN_EFFORT, "format": AS_RUBRICS_ARE_RETURNED},
                              "messages": [{"role": "user", "content": message}]}}


def segment_context(one: Written) -> str:
    """What a later request needs to know about a segment: its facts, brief, record, guidance and route."""
    segment, who = one.segment, one.who
    parts = (("THE SEGMENT", context.segment_facts(segment)),
             ("THE BRIEF", context.brief_fields(segment["details"])),
             ("THE RECORDED VISIT BEHIND IT", context.encounter_summary(segment, who["plan_items"])
              + "\n" + context.investigations(segment, who["events"])),
             ("A PHOTO THE PATIENT COULD SHARE", media_block(segment, who["photos"])),
             ("WHAT THE GUIDANCE SAYS", context.guidance(segment)),
             ("ESCALATION AND BOOKING", context.escalation_and_booking(segment)),
             ("EARLIER CONVERSATIONS IT CARRIES FORWARD FROM", context.carried_forward(segment, who["record"])))
    return "\n\n".join(f"{title}\n{body}" for title, body in parts)


def _with_its_brief(segment: Dict[str, Any], address: str, staged: Optional[Mapping[str, str]]) -> Optional[Dict[str, Any]]:
    """The segment carrying the brief a rubric is written from, or `None` when it has none yet."""
    if staged is None:
        return segment if has_a_rewritten_brief(segment) else None
    return {**segment, "details": staged[address]} if address in staged else None


def what_a_run_would_cost(requests: List[Dict[str, Any]], model: str = MODEL) -> Dict[str, float]:
    """What one run of the rubric requests would cost on a model, near enough to decide on."""
    system_characters = sum(len(block["text"]) for block in the_system_prompt())
    return price_requests(requests, system_characters, EXPECTED_OUTPUT_TOKENS_A_RUBRIC, MAX_OUTPUT_TOKENS, model)


def address_of(identifier: str) -> str:
    """The `mrn|session|segment` address a custom id names."""
    _cohort, mrn, session_id, segment_id = parse_custom_id(identifier)
    return as_a_details_id(mrn, session_id, segment_id)


def request_json(request: Dict[str, Any]) -> str:
    """One request as a line of the run's requests file."""
    return json.dumps(request, ensure_ascii=False)
