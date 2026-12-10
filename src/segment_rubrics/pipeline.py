"""Write segment rubrics in rounds of Doubleword batches.

1. `stages` writes what is particular to each segment, one request per stage of its conversation.
2. `adapt` offers every standing criterion to each segment, one request per family, so the general and
   discussion-type libraries are said in the segment's own terms and not merely sampled.
3. `edit` reads each segment's joined list and names what is redundant or too weak to keep. It reads twice, the
   second time what the first left, because one reading of a long list misses repeats.

Each round's batch and replies are kept in the run directory, so a run stopped part way is resumed by running it
again with `--run-dir`. From `src/`:

    python -m segment_rubrics.pipeline --staged --model deepseek-ai/DeepSeek-V4-Flash-0731 --reasoning-effort none
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from openai import OpenAI

from briefs.batches import as_this_repo_names_it
from data.corpus_files import DATA_DIR, read, write
from jobs.common.io_utils import read_jsonl, write_jsonl
from jobs.common.prompt_utils import split_system_user
from prompts.segment_adaptation_prompt import SEGMENT_ADAPTATION_PROMPT
from prompts.segment_prune_prompt import SEGMENT_PRUNE_PROMPT
from segment_rubrics import context, library
from segment_rubrics.batch_messages import (
    MAX_OUTPUT_TOKENS, SAMPLED_LIBRARY, Written, address_of, every_request, parse_custom_id, segment_context,
    segments_to_write, stage_of,
)
from segment_rubrics.combine import SIDES, Rubric, join, without_the_pruned
from segment_rubrics.counts import AI_AGENT, FINAL_COUNTS, PASS_COUNTS, PHASES, USER_AGENT
from segment_rubrics.doubleword import (
    ENDPOINT, RATES, SECONDS_BETWEEN_POLLS, TERMINAL_STATUSES, COMPLETION_WINDOW, chat_request, connect, dollars_of,
    reply_of, the_tag_of,
)
from segment_rubrics.run import RUNS_DIR, STORE_FILES, staged_briefs, store_path
from segment_rubrics.validate import check_reply, usable_criteria

# An adaptation request's stage is this and the name of its chunk, short enough to fit the API's id.
ADAPT_PREFIX = "a-"
EDIT_STAGE = "edit"
# The editing rounds, in order; each reads what the one before it left.
EDIT_ROUNDS = ("3_edit", "4_edit")
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"

_TEXT = {"type": "string"}
_ADAPTED = {
    "type": "object",
    "properties": {name: _TEXT for name in ("source", "id", "title", "category", "match_criteria", "phase", "when")}
                  | {"weight": {"type": "integer"}},
    "required": ["source", "id", "title", "category", "match_criteria", "weight", "phase", "when"],
    "additionalProperties": False}
_DROP = {"type": "object", "properties": {name: _TEXT for name in ("id", "reason", "kept")},
         "required": ["id", "reason", "kept"], "additionalProperties": False}
ADAPTED_SCHEMA = {"type": "object", "properties": {side: {"type": "array", "items": _ADAPTED} for side in SIDES},
                  "required": list(SIDES), "additionalProperties": False}
DROPS_SCHEMA = {"type": "object", "properties": {"drop": {"type": "array", "items": _DROP}},
                "required": ["drop"], "additionalProperties": False}


# Notes on what could not be used or was removed, by segment address.
Notes = Dict[str, List[str]]


@dataclass(frozen=True)
class Plan:
    """What a run was asked to do: where it is kept and who writes and edits its criteria."""

    directory: Path
    model: str
    editor_model: str
    reasoning_effort: str


@dataclass(frozen=True)
class Round:
    """One batch of a run: where it is kept and which model answers it."""

    directory: Path
    model: str
    reasoning_effort: str


def _request(identifier: str, texts: Tuple[str, str], schema: Mapping[str, Any]) -> Dict[str, Any]:
    """One request, from its system and user texts, in the shape `chat_request` turns into a batch line."""
    system, user = texts
    return {"custom_id": identifier,
            "params": {"max_tokens": MAX_OUTPUT_TOKENS, "system": [{"type": "text", "text": system}],
                       "output_config": {"format": {"schema": schema}},
                       "messages": [{"role": "user", "content": user}]}}


def _standing_lines(criteria: Sequence[Mapping[str, Any]]) -> str:
    """Standing criteria with their ids and categories, or a note that this side has none."""
    return "\n".join(f"- {one['id']} [{one.get('category', 'theme')}] ({one['weight']:+d}) {one['match_criteria']}"
                     for one in criteria) or "(none)"


def adaptation_requests(segments: Mapping[str, Written], written: Mapping[str, Rubric]) -> List[Dict[str, Any]]:
    """One request per segment and library chunk, each told what is already written so it is not repeated.

    Args:
        segments: The segments being written, by address.
        written: Each segment's criteria from the conversation stages, joined.
    """
    system, user = split_system_user(SEGMENT_ADAPTATION_PROMPT)
    general = {side: read(DATA_DIR / name) for side, name in
               ((AI_AGENT, "general_rubrics_ai_agent.json"), (USER_AGENT, "general_rubrics_user_agent.json"))}
    themes = read(DATA_DIR / "theme_based_rubrics.json")
    requests = []
    for address, one in segments.items():
        if address not in written:
            continue
        shared = segment_context(one)
        already = "\n".join(f"- {kept['match_criteria']}" for side in SIDES for kept in written[address][side])
        for chunk in library.CHUNK_NAMES:
            standing = library.standing_for(chunk, general, themes[one.segment["discussion_type"]])
            most = {side: library.MOST_ADAPTED_FROM_A_CHUNK[side] if standing[side] else 0 for side in SIDES}
            asked = user.format(segment_context=shared, already_written=already, ai_most=most[AI_AGENT],
                                user_most=most[USER_AGENT], ai_standing=_standing_lines(standing[AI_AGENT]),
                                user_standing=_standing_lines(standing[USER_AGENT]))
            requests.append(_request(one.custom_id(ADAPT_PREFIX + chunk), (system.format(), asked), ADAPTED_SCHEMA))
    return requests


def _rubric_lines(criteria: Sequence[Mapping[str, Any]]) -> str:
    """A rubric side as the editor reads it."""
    return "\n".join(f"{one['id']} [{one['weight']:+d}] [{one['phase']}] {one['match_criteria']}"
                     for one in criteria) or "(none)"


def edit_requests(segments: Mapping[str, Written], joined: Mapping[str, Rubric]) -> List[Dict[str, Any]]:
    """One request per segment that shows the editor the whole joined rubric.

    Args:
        segments: The segments being written, by address.
        joined: Each segment's rubric from the first two rounds.
    """
    system, user = split_system_user(SEGMENT_PRUNE_PROMPT)
    requests = []
    for address, rubric in joined.items():
        asked = user.format(segment_context=segment_context(segments[address]),
                            ai_rubric=_rubric_lines(rubric[AI_AGENT]), user_rubric=_rubric_lines(rubric[USER_AGENT]))
        requests.append(_request(segments[address].custom_id(EDIT_STAGE), (system.format(), asked), DROPS_SCHEMA))
    return requests


def run_round(client: OpenAI, this_round: Round, requests: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Submit one round's batch, or take up the one already submitted, and wait for its replies.

    Args:
        client: The Doubleword client.
        this_round: Where the round's requests, batch id and replies are kept, and which model answers.
        requests: The round's requests, sent only if no batch was submitted from this directory.

    Returns:
        The output and error lines of the finished batch.
    """
    output, state = this_round.directory / "output.jsonl", this_round.directory / "batch_state.json"
    if output.exists():
        return list(read_jsonl(output))
    if not state.exists():
        _submit(client, this_round, requests)
    batch_id = read(state)["batch_id"]
    while (batch := client.batches.retrieve(batch_id)).status not in TERMINAL_STATUSES:
        time.sleep(SECONDS_BETWEEN_POLLS)
    lines = [json.loads(line) for file_id in (batch.output_file_id, batch.error_file_id) if file_id
             for line in client.files.content(file_id).text.splitlines() if line.strip()]
    write_jsonl(output, lines)
    return lines


def _submit(client: OpenAI, this_round: Round, requests: Sequence[Dict[str, Any]]) -> None:
    """Upload a round's requests as a batch and keep its id in the round's directory."""
    this_round.directory.mkdir(parents=True, exist_ok=True)
    path = this_round.directory / "requests.jsonl"
    write_jsonl(path, [chat_request(one, this_round.model, this_round.reasoning_effort) for one in requests])
    with open(path, "rb") as handle:
        uploaded = client.files.create(file=handle, purpose="batch")
    batch = client.batches.create(input_file_id=uploaded.id, endpoint=ENDPOINT, completion_window=COMPLETION_WINDOW)
    write(this_round.directory / "batch_state.json",
          {"model": this_round.model, "batch_id": batch.id, "requests": len(requests)})
    print(f"{this_round.directory.name}: {len(requests)} requests -> {batch.id}")


def merged(*notes: Notes) -> Notes:
    """Several sets of notes as one, each segment's in the order given."""
    together: Notes = {}
    for one in notes:
        for address, lines in one.items():
            together.setdefault(address, []).extend(lines)
    return together


def _answers(lines: Sequence[Mapping[str, Any]]) -> Tuple[List[Tuple[str, str, Dict[str, Any]]], Notes]:
    """Each usable reply as its `custom_id`, its stage and its object; and notes on the unusable ones."""
    answers, notes = [], {}
    for line in lines:
        identifier = as_this_repo_names_it(line["custom_id"])
        reply, why = reply_of(line)
        if reply is None:
            notes.setdefault(address_of(identifier), []).append(f"{stage_of(identifier)}: {why}")
        else:
            answers.append((identifier, stage_of(identifier), reply))
    return answers, notes


def stage_rubrics(lines: Sequence[Mapping[str, Any]],
                  segments: Mapping[str, Written]) -> Tuple[Dict[str, Rubric], Notes]:
    """The first round's replies, checked and joined per segment.

    Args:
        lines: The round's output lines.
        segments: The segments being written, by address.

    Returns:
        The joined rubrics, and notes on every reply or criterion that could not be used.
    """
    answers, notes = _answers(lines)
    by_segment: Dict[str, Dict[str, Any]] = {}
    for identifier, stage, reply in answers:
        address = address_of(identifier)
        checked = check_reply(reply, segments[address].segment, parse_custom_id(identifier)[2], PASS_COUNTS,
                              whole_segment=False)
        notes.setdefault(address, []).extend(f"{stage}: {note}" for note in checked.warnings + checked.rejections)
        if checked.rubrics:
            by_segment.setdefault(address, {})[stage] = checked.rubrics
    for address, stages in by_segment.items():
        notes[address] += [f"no usable reply for the {phase.name} stage" for phase in PHASES
                           if phase.name not in stages]
    return {address: join(stages)[0] for address, stages in by_segment.items()}, notes


def adapted_chunks(lines: Sequence[Mapping[str, Any]]) -> Tuple[Dict[str, List[Rubric]], Notes]:
    """The second round's replies per segment, in the library's chunk order.

    Args:
        lines: The round's output lines.

    Returns:
        Each segment's adapted criteria, and notes on every reply or criterion that could not be used.
    """
    answers, notes = _answers(lines)
    found: Dict[str, Dict[str, Rubric]] = {}
    for identifier, stage, reply in answers:
        address = address_of(identifier)
        warnings = notes.setdefault(address, [])
        found.setdefault(address, {})[stage[len(ADAPT_PREFIX):]] = {
            side: [one.model_dump() for one in usable_criteria(side, reply.get(side), warnings)] for side in SIDES}
    return {address: [chunks[name] for name in library.CHUNK_NAMES if name in chunks]
            for address, chunks in found.items()}, notes


def joined_rounds(written: Mapping[str, Rubric],
                  chunks: Mapping[str, Sequence[Rubric]]) -> Tuple[Dict[str, Rubric], Notes]:
    """Each segment's stage criteria with its adapted ones added, repeats left out.

    Args:
        written: Each segment's rubric from the conversation stages.
        chunks: Each segment's adapted criteria, one rubric per library chunk.

    Returns:
        The joined rubrics, and a note of how many repeats each lost.
    """
    joined, notes = {}, {}
    for address, rubric in written.items():
        stages = {phase.name: {side: [one for one in rubric[side] if one["phase"] == phase.name] for side in SIDES}
                  for phase in PHASES}
        joined[address], repeats = join(stages, chunks.get(address, []))
        notes[address] = [f"dropped {repeats} repeats on joining"]
    return joined, notes


def edited(lines: Sequence[Mapping[str, Any]], segments: Mapping[str, Written],
           joined: Mapping[str, Rubric]) -> Tuple[Dict[str, Rubric], Notes]:
    """Each segment's rubric with the editor's safe choices applied.

    Args:
        lines: The third round's output lines.
        segments: The segments being written, by address.
        joined: Each segment's rubric before the edit; one the editor did not answer stays as it is.

    Returns:
        The edited rubrics, and notes on what was removed.
    """
    answers, notes = _answers(lines)
    final = dict(joined)
    for identifier, _stage, reply in answers:
        address = address_of(identifier)
        tools = segments[address].segment.get("mandatory_tools") or []
        final[address], removed = without_the_pruned(joined[address], reply.get("drop") or [], tools)
        notes.setdefault(address, []).append(f"editor removed {sum(removed.values())}: {removed}")
    return final, notes


def store(final: Mapping[str, Rubric], segments: Mapping[str, Written], tag: str) -> Notes:
    """Check each finished rubric as a whole and write it to its cohort's store.

    Args:
        final: The rubrics by segment address.
        segments: The segments they were written for.
        tag: The store's tag.

    Returns:
        Notes on what each finished rubric missed.
    """
    accepted: Dict[str, Dict[str, Rubric]] = {cohort: {} for cohort in STORE_FILES}
    notes: Notes = {}
    for address, rubric in final.items():
        one = segments[address]
        checked = check_reply(rubric, one.segment, one.who["session_id"], FINAL_COUNTS)
        notes[address] = checked.warnings + checked.rejections
        if checked.rubrics:
            accepted[one.cohort][address] = checked.rubrics
    for cohort, rubrics in accepted.items():
        path = store_path(cohort, tag)
        held = read(path) if path.exists() else {}
        held.update(rubrics)
        write(path, held)
        print(f"{cohort:5}: stored {len(rubrics)} in {path.name}")
    return notes


def run(plan: Plan, staged: Optional[Dict[str, str]]) -> None:
    """Run, or resume, every round for every segment with a rewritten brief.

    Args:
        plan: Where the run is kept and which models write and edit.
        staged: Staged briefs by address, or `None` to read the corpus's.
    """
    segments = {address_of(one.custom_id()): one for one in segments_to_write(staged=staged)}
    if not segments:
        sys.exit("Nothing to write: no segment has a rewritten brief yet.")
    client = connect()

    def answered(name: str, model: str, requests: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return run_round(client, Round(plan.directory / name, model, plan.reasoning_effort), requests)

    first = answered("1_stages", plan.model,
                     list(every_request(staged=staged, library=SAMPLED_LIBRARY, phases=PHASES)))
    written, stage_notes = stage_rubrics(first, segments)
    second = answered("2_adapt", plan.model, adaptation_requests(segments, written))
    chunks, adapt_notes = adapted_chunks(second)
    joined, join_notes = joined_rounds(written, chunks)
    final, edit_notes = joined, {}
    for name in EDIT_ROUNDS:
        final, notes = edited(answered(name, plan.editor_model, edit_requests(segments, final)), segments, final)
        edit_notes = merged(edit_notes, notes)
    store_notes = store(final, segments, the_tag_of(plan.model, SAMPLED_LIBRARY, plan.reasoning_effort) + "_rounds")
    write(plan.directory / "warnings.json", merged(stage_notes, adapt_notes, join_notes, edit_notes, store_notes))
    report_spend(plan.directory, {"1_stages": plan.model, "2_adapt": plan.model,
                                  **dict.fromkeys(EDIT_ROUNDS, plan.editor_model)})


def report_spend(run_dir: Path, models: Mapping[str, str]) -> None:
    """Print and save what each round cost, from its replies' usage."""
    spend = {}
    for name, model in models.items():
        usages = [(line.get("response") or {}).get("body", {}).get("usage")
                  for line in read_jsonl(run_dir / name / "output.jsonl")]
        spend[name] = dollars_of([usage for usage in usages if usage], model)
        print(f"   {name:10} {model:36} replies {spend[name]['replies']:4}  dollars {spend[name]['dollars']}")
    write(run_dir / "spend.json", spend)
    print(f"   total dollars {round(sum(one['dollars'] for one in spend.values()), 4)}")


def main() -> None:
    """Write segment rubrics in rounds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(RATES))
    parser.add_argument("--editor-model", choices=sorted(RATES), help="defaults to --model")
    parser.add_argument("--reasoning-effort", default="", help="`none` switches thinking off; empty is the default")
    parser.add_argument("--staged", action="store_true", help="write from the staged briefs, not the corpus's")
    parser.add_argument("--run-dir", type=Path, help="resume this run")
    arguments = parser.parse_args()
    run_dir = arguments.run_dir or RUNS_DIR / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_rounds"
    print(f"run directory {run_dir}")
    plan = Plan(run_dir, arguments.model, arguments.editor_model or arguments.model, arguments.reasoning_effort)
    run(plan, staged_briefs() if arguments.staged else None)


if __name__ == "__main__":
    main()
