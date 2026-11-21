"""Write segment rubrics on Doubleword's OpenAI-compatible batch API.

The same requests as the Anthropic run -- the standing-library system half and the per-segment user half --
sent as Chat Completions batch lines to `https://api.doubleword.ai/v1`, with the reply constrained to the
rubric schema. The replies go through the same checks and into the same stores, tagged by model and library
so runs can be read side by side. Commands, from `src/`:

    python -m segment_rubrics.doubleword submit --staged --model deepseek-ai/DeepSeek-V4-Flash-0731 [--library sample]
    python -m segment_rubrics.doubleword collect <run_dir> [--wait]
    python -m segment_rubrics.doubleword spend <run_dir>

The key is `DOUBLEWORD_API_KEY`, read from the environment or the repo's `.env`.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from openai import OpenAI

from briefs.batches import as_the_api_names_it, as_this_repo_names_it
from briefs.run import the_segments_read
from data.corpus_files import read, write
from jobs.common.openai_batch_client import TERMINAL_STATUSES
from segment_rubrics import DATA_DIR, SRC_DIR
from segment_rubrics.batch_messages import (
    AS_RUBRICS_ARE_RETURNED, FULL_LIBRARY, SAMPLED_LIBRARY, every_request, stage_of)
from segment_rubrics.combine import merge_stages
from segment_rubrics.counts import COUNTS, PASS_COUNTS, PHASES
from segment_rubrics.run import RUNS_DIR, STORE_FILES, staged_briefs, store_path, what_a_reply_says
from segment_rubrics.validate import check_reply

BASE_URL = "https://api.doubleword.ai/v1"
KEY_ENV = "DOUBLEWORD_API_KEY"
ENDPOINT, COMPLETION_WINDOW = "/v1/chat/completions", "24h"
# No cache marker is sent. Doubleword caches a shared prefix implicitly, and in the pilots that served 26-97% of the
# input; an explicit one-hour marker served none, because a batch's requests run together and each wrote its own
# entry before any could read one, so it only added the write surcharge.
# Rubrics ran to 6,400-16,000 output tokens in the pilots, so the reply is given room to finish.
MAX_OUTPUT_TOKENS = 32000
SECONDS_BETWEEN_POLLS = 30
# 24-hour batch rates per million tokens: (input, output, cached input).
RATES: Dict[str, Tuple[float, float, float]] = {
    "deepseek-ai/DeepSeek-V4-Flash-0731": (0.05, 0.09, 0.01),
    "deepseek-ai/DeepSeek-V4.1-Flash": (0.08, 0.30, 0.01),
    "deepseek-ai/DeepSeek-V4-Pro-0813": (0.66, 1.98, 0.07),
    "google/gemma-4-31B-it": (0.06, 0.18, 0.06)}
A_MILLION = 1_000_000
# A one-hour cache write costs twice the input rate.
CACHE_WRITE_FOR_AN_HOUR = 2.0


def connect() -> OpenAI:
    """A client for Doubleword.

    Raises:
        RuntimeError: If no key is set.
    """
    load_dotenv(SRC_DIR.parent / ".env")
    if not os.environ.get(KEY_ENV):
        msg = f"{KEY_ENV} is not set: put it in the environment or in the repo's .env"
        raise RuntimeError(msg)
    return OpenAI(api_key=os.environ[KEY_ENV], base_url=BASE_URL)


def chat_request(request: Dict[str, Any], model: str, reasoning_effort: str = "") -> Dict[str, Any]:
    """One Anthropic-shaped rubric request as a Chat Completions batch line.

    Args:
        request: A request from `batch_messages.every_request`.
        model: The Doubleword model that writes the rubrics.
        reasoning_effort: `none` to switch thinking off, or a level; empty leaves the model's default.

    Returns:
        The JSONL line: the wire spelling of the `custom_id`, and a body with the system and user text and the
        reply schema.
    """
    params = request["params"]
    body_options = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    return {"custom_id": as_the_api_names_it(request["custom_id"]), "method": "POST", "url": ENDPOINT,
            "body": {**body_options, "model": model, "max_completion_tokens": MAX_OUTPUT_TOKENS,
                     "messages": [{"role": "system", "content": params["system"][0]["text"]},
                                  {"role": "user", "content": params["messages"][0]["content"]}],
                     "response_format": {"type": "json_schema",
                                         "json_schema": {"name": "segment_rubrics", "strict": True,
                                                         "schema": AS_RUBRICS_ARE_RETURNED["schema"]}}}}


def the_tag_of(model: str, library: str, reasoning_effort: str = "", stages: bool = False) -> str:
    """The name a run's rubrics are stored under, such as `deepseek-v4-flash-0731_sample_think-none_stages`."""
    return (f"{model.split('/')[-1].lower()}_{library}" + (f"_think-{reasoning_effort}" if reasoning_effort else "")
            + ("_stages" if stages else ""))


def reply_of(line: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
    """The JSON object one result line holds, and why it holds none.

    Args:
        line: One line of the output file.

    Returns:
        The parsed reply and an empty reason, or `None` and the reason there is none.
    """
    response = line.get("response") or {}
    if response.get("status_code") != 200:
        return None, f"the request failed with status {response.get('status_code')} {line.get('error') or ''}".strip()
    choice = (response.get("body", {}).get("choices") or [{}])[0]
    try:
        reply = json.loads(choice.get("message", {}).get("content") or "")
    except json.JSONDecodeError:
        return None, f"the reply is not JSON (finish_reason {choice.get('finish_reason')})"
    return reply, ""


def dollars_of(usages: Iterable[Dict[str, Any]], model: str) -> Dict[str, Any]:
    """What replies cost at the model's batch rates, from their `usage`.

    Args:
        usages: The `usage` object of each reply.
        model: The model that wrote them.

    Returns:
        Token counts, the cached share of input and the dollars.
    """
    input_rate, output_rate, cached_rate = RATES[model]
    prompt = cached = written = output = replies = 0
    for usage in usages:
        replies += 1
        prompt += usage.get("prompt_tokens") or 0
        cached += (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get("cache_read_input_tokens") or 0
        written += usage.get("cache_creation_input_tokens") or 0
        output += usage.get("completion_tokens") or 0
    plain = max(prompt - cached - written, 0)
    dollars = (plain * input_rate + cached * cached_rate + written * input_rate * CACHE_WRITE_FOR_AN_HOUR
               + output * output_rate) / A_MILLION
    return {"model": model, "replies": replies, "prompt_tokens": prompt, "cached_tokens": cached,
            "cache_write_tokens": written, "output_tokens": output,
            "cached_share_of_input": round(cached / prompt, 3) if prompt else None,
            "dollars": round(dollars, 4), "dollars_a_reply": round(dollars / replies, 5) if replies else None}


def submit(model: str, library: str, limit: Optional[int], staged: Optional[Dict[str, str]],
           reasoning_effort: str = "", stages: bool = False) -> Path:
    """Write the batch file, upload it and start the batch.

    Args:
        model: The Doubleword model.
        library: `full` or `sample`.
        limit: Only the first N requests.
        staged: Staged briefs by address, or `None` to read the corpus's.
        reasoning_effort: Passed to the model; empty leaves its default.
        stages: Write a request for each stage of every segment's conversation, not one for the whole segment.

    Returns:
        The run directory.
    """
    lines = [chat_request(one, model, reasoning_effort) for one in islice(every_request([0], staged, library=library, phases=PHASES if stages else (None,)), limit)]
    if not lines:
        sys.exit("Nothing to write: no segment has a rewritten brief yet.")
    run_dir = RUNS_DIR / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{the_tag_of(model, library, reasoning_effort, stages)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "requests.jsonl"
    path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8")
    client = connect()
    with open(path, "rb") as handle:
        uploaded = client.files.create(file=handle, purpose="batch")
    batch = client.batches.create(input_file_id=uploaded.id, endpoint=ENDPOINT, completion_window=COMPLETION_WINDOW)
    (run_dir / "batch_state.json").write_text(json.dumps(
        {"provider": "doubleword", "model": model, "library": library, "reasoning_effort": reasoning_effort,
          "stages": stages, "batch_id": batch.id}, indent=1), encoding="utf-8")
    print(f"{len(lines)} requests for {model} ({library} library) -> {batch.id}\n   collect {run_dir}")
    return run_dir


def collect(run_dir: Path, wait: bool) -> None:
    """Check every reply of a finished batch and store the usable rubrics, tagged by model and library.

    Args:
        run_dir: The run directory `submit` wrote.
        wait: Poll until the batch ends rather than reporting its status and stopping.
    """
    state = read(run_dir / "batch_state.json")
    client = connect()
    while True:
        batch = client.batches.retrieve(state["batch_id"])
        if batch.status in TERMINAL_STATUSES or not wait:
            break
        print(f"{batch.status}: {batch.request_counts}")
        time.sleep(SECONDS_BETWEEN_POLLS)
    if batch.status not in TERMINAL_STATUSES:
        print(f"still {batch.status}; collect again later")
        return
    lines = _lines_of(client, batch.output_file_id) + _lines_of(client, batch.error_file_id)
    (run_dir / "output.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    segments = the_segments_read()
    accepted: Dict[str, Dict[str, Dict[str, Any]]] = {cohort: {} for cohort in STORE_FILES}
    rejected: List[Tuple[str, str]] = []
    warned: Dict[str, List[str]] = {}
    staged_replies: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for line in lines:
        identifier = as_this_repo_names_it(line["custom_id"])
        reply, why = reply_of(line)
        stage = stage_of(identifier)
        address, rubrics, rejections, warnings = what_a_reply_says(
            identifier, reply, why, segments, PASS_COUNTS if stage else COUNTS, whole_segment=not stage)
        if warnings:
            warned.setdefault(address, []).extend(warnings)
        if rubrics is None:
            rejected.append((identifier, "; ".join(rejections)))
        elif stage:
            staged_replies.setdefault(identifier.rsplit("::", 1)[0], {})[stage] = rubrics
        else:
            accepted[identifier.split("::")[1]][address] = rubrics
    for identifier, stages in staged_replies.items():
        cohort, mrn, session_id, segment_id = identifier.split("::")[1:5]
        address = f"{mrn}|{session_id}|{segment_id}"
        segment = segments[cohort][address]
        merged, dropped = merge_stages(stages, segment["estimated_turns"])
        checked = check_reply(merged, segment, session_id)
        warned.setdefault(address, []).extend(checked.warnings + ([f"dropped {dropped} near-duplicate criteria"] if dropped else [])
                                              + [f"no usable reply for the {phase.name} stage" for phase in PHASES if phase.name not in stages])
        accepted[cohort][address] = checked.rubrics
    tag = the_tag_of(state["model"], state["library"], state.get("reasoning_effort", ""), state.get("stages", False))
    for cohort, rubrics in accepted.items():
        path = store_path(cohort, tag)
        held = read(path) if path.exists() else {}
        held.update(rubrics)
        write(path, held)
        print(f"{cohort:5}: stored {len(rubrics)} in {path.name}")
    (run_dir / "warnings.json").write_text(json.dumps(warned, indent=1), encoding="utf-8")
    (run_dir / "rejected.json").write_text(json.dumps(rejected, indent=1), encoding="utf-8")
    print(f"{len(rejected)} rejected, {len(warned)} replies with warnings")
    for identifier, why in rejected[:5]:
        print(f"   {identifier}: {why}")
    report_spend(run_dir)


def _lines_of(client: OpenAI, file_id: Optional[str]) -> List[Dict[str, Any]]:
    """The JSON lines of one output or error file; none when the batch made no such file."""
    if not file_id:
        return []
    text = client.files.content(file_id).text
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def report_spend(run_dir: Path) -> None:
    """Print and save what a finished run cost, from its saved output lines."""
    state = read(run_dir / "batch_state.json")
    lines = [json.loads(line) for line in (run_dir / "output.jsonl").read_text(encoding="utf-8").splitlines()]
    usages = [(line.get("response") or {}).get("body", {}).get("usage") for line in lines]
    spend = dollars_of([usage for usage in usages if usage], state["model"])
    (run_dir / "spend.json").write_text(json.dumps(spend, indent=1), encoding="utf-8")
    for name, figure in spend.items():
        print(f"   {name:24} {figure}")


def main() -> None:
    """Write segment rubrics on Doubleword."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sending = commands.add_parser("submit")
    sending.add_argument("--model", required=True, choices=sorted(RATES))
    sending.add_argument("--library", default=FULL_LIBRARY, choices=(FULL_LIBRARY, SAMPLED_LIBRARY))
    sending.add_argument("--limit", type=int)
    sending.add_argument("--reasoning-effort", default="", help="`none` switches thinking off; empty is the model's default")
    sending.add_argument("--staged", action="store_true", help="write from the staged briefs, not the corpus's")
    sending.add_argument("--stages", action="store_true", help="one request per stage of each segment's conversation")
    collecting = commands.add_parser("collect")
    collecting.add_argument("run_dir", type=Path)
    collecting.add_argument("--wait", action="store_true")
    commands.add_parser("spend").add_argument("run_dir", type=Path)
    arguments = parser.parse_args()
    if arguments.command == "submit":
        submit(arguments.model, arguments.library, arguments.limit, staged_briefs() if arguments.staged else None,
               arguments.reasoning_effort, arguments.stages)
    elif arguments.command == "collect":
        collect(arguments.run_dir, arguments.wait)
    else:
        report_spend(arguments.run_dir)


if __name__ == "__main__":
    main()
