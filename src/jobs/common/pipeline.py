"""
Generic submit/collect/retry scaffolding shared by every stage (eventplan,
event_timeline, segment_details, and any future stage). A stage only supplies:
  - a `build_requests_fn(config) -> list[dict]` that returns Batch-API request
    objects (via openai_batch_client.build_chat_request)
  - a `parse_and_merge_fn(output_path) -> (n_merged, errors)` that validates
    the downloaded results against the target Pydantic model and writes them
    into the relevant data/*.json store. `errors` is a list of
    (custom_id, reason) -- the id matters, because it is what gets resent.

Submit and collect are deliberately two separate calls (not one blocking
call) -- the Batch API's whole value proposition is "come back later," and a
stage's run.py exposes that as `submit` / `collect [--wait]` subcommands.

A run of tens of thousands of requests will not come back whole. Some fail at
the API (rate limits, a context overflow, a transient 5xx), some come back
malformed, and some come back well-formed but fail the stage's own validation.
`collect` therefore writes `unresolved.json` naming every request that did not
end in a stored result and why, and `retry` resends exactly those -- taking the
original request bodies verbatim out of the first run's input.jsonl, so a
resend cannot drift from what was asked the first time. Retries chain: the
retry run is itself collectable and retryable, and each one records the run it
came from.
"""

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .config import BatchJobConfig
from .io_utils import new_run_dir, read_jsonl, write_jsonl
from .openai_batch_client import (
    download_batch_errors,
    download_batch_output,
    get_client,
    poll_batch,
    submit_batch,
)


def submit_stage(stage_name: str, stage_dir: Path, build_requests_fn: Callable[[BatchJobConfig], List[dict]],
                  config: Optional[BatchJobConfig] = None) -> Optional[Path]:
    config = config or BatchJobConfig()
    requests = build_requests_fn(config)
    if not requests:
        print(f"[{stage_name}] Nothing to submit -- no eligible records found (check data/patients.json / data/emr.json).")
        return None

    run_dir = new_run_dir(stage_dir)
    input_path = run_dir / "input.jsonl"
    write_jsonl(input_path, requests)

    client = get_client(config)
    batch_id = submit_batch(client, input_path, config, metadata={"stage": stage_name})
    state = {
        "batch_id": batch_id,
        "stage": stage_name,
        "model": config.model,
        "base_url": config.base_url,
        "n_requests": len(requests),
    }
    (run_dir / "batch_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(f"[{stage_name}] Submitted batch {batch_id} ({len(requests)} requests). "
          f"State saved to {run_dir / 'batch_state.json'} -- pass this run_dir to `collect` later.")
    return run_dir


def submitted_ids(run_dir: Path) -> List[str]:
    """Every custom_id a run asked for, in the order it asked."""
    return [request["custom_id"] for request in read_jsonl(Path(run_dir) / "input.jsonl")]


def _responded_ids(output_path: Path) -> set:
    if not output_path.exists():
        return set()
    return {line.get("custom_id") for line in read_jsonl(output_path) if line.get("custom_id")}


def _api_failed_ids(error_path: Path) -> Dict[str, str]:
    if not error_path.exists():
        return {}
    failures = {}
    for line in read_jsonl(error_path):
        identifier = line.get("custom_id")
        if identifier:
            failures[identifier] = str(line.get("error") or "failed at the API")
    return failures


def write_unresolved(run_dir: Path, errors: List[Tuple[str, str]], stage_name: str) -> List[Dict[str, str]]:
    """Record every request of this run that did not end in a stored result, and why.

    Three things go wrong and all three are resendable: the API rejected the request, the
    provider returned nothing for it, or it came back and failed this stage's validation.

    Args:
        run_dir: The run directory.
        errors: (custom_id, reason) pairs the stage's parser rejected.
        stage_name: The stage, for the message.

    Returns:
        One {custom_id, reason} per unresolved request.
    """
    run_dir = Path(run_dir)
    asked = submitted_ids(run_dir)
    responded = _responded_ids(run_dir / "output.jsonl")
    api_failed = _api_failed_ids(run_dir / "errors.jsonl")
    rejected = dict(errors)
    unresolved = []
    for identifier in asked:
        if identifier in api_failed:
            unresolved.append({"custom_id": identifier, "reason": f"api: {api_failed[identifier]}"})
        elif identifier not in responded:
            unresolved.append({"custom_id": identifier, "reason": "no response returned for this request"})
        elif identifier in rejected:
            unresolved.append({"custom_id": identifier, "reason": f"validation: {rejected[identifier]}"})
    (run_dir / "unresolved.json").write_text(json.dumps(unresolved, indent=2, ensure_ascii=False), encoding="utf-8")
    if unresolved:
        print(f"[{stage_name}] {len(unresolved)} of {len(asked)} request(s) still unresolved -- "
              f"listed in {run_dir / 'unresolved.json'}. Resend them with `retry {run_dir}`.")
    else:
        print(f"[{stage_name}] All {len(asked)} request(s) resolved. Nothing to retry.")
    return unresolved


def retry_stage(stage_name: str, stage_dir: Path, run_dir: Path,
                 config: Optional[BatchJobConfig] = None) -> Optional[Path]:
    """Resend exactly the requests of an earlier run that did not end in a stored result.

    The request bodies are taken verbatim from the earlier run's input.jsonl rather than
    rebuilt, so a resend asks precisely what was asked before even if the corpus has moved
    underneath it.

    Args:
        stage_name: The stage's name.
        stage_dir: The stage's directory, under which runs live.
        run_dir: The earlier run to retry.
        config: Model and endpoint settings.

    Returns:
        The new run directory, or `None` when there is nothing to resend.
    """
    config = config or BatchJobConfig()
    run_dir = Path(run_dir)
    unresolved_path = run_dir / "unresolved.json"
    if not unresolved_path.exists():
        print(f"[{stage_name}] {unresolved_path} does not exist -- run `collect` on this run first.")
        return None
    wanted = {entry["custom_id"] for entry in json.loads(unresolved_path.read_text(encoding="utf-8"))}
    if not wanted:
        print(f"[{stage_name}] Nothing unresolved in {run_dir}.")
        return None
    requests = [request for request in read_jsonl(run_dir / "input.jsonl") if request["custom_id"] in wanted]
    if not requests:
        print(f"[{stage_name}] None of the unresolved ids are in {run_dir / 'input.jsonl'}.")
        return None

    retry_dir = new_run_dir(stage_dir)
    write_jsonl(retry_dir / "input.jsonl", requests)
    client = get_client(config)
    batch_id = submit_batch(client, retry_dir / "input.jsonl", config,
                            metadata={"stage": stage_name, "retry_of": run_dir.name})
    (retry_dir / "batch_state.json").write_text(json.dumps({
        "batch_id": batch_id, "stage": stage_name, "model": config.model, "base_url": config.base_url,
        "n_requests": len(requests), "retry_of": str(run_dir),
    }, indent=2), encoding="utf-8")
    print(f"[{stage_name}] Resubmitted {len(requests)} unresolved request(s) from {run_dir.name} "
          f"as batch {batch_id}. Collect with `collect {retry_dir}`.")
    return retry_dir


def collect_stage(run_dir: Path, parse_and_merge_fn: Callable[[Path], Tuple[int, list]],
                   config: Optional[BatchJobConfig] = None, wait: bool = False,
                   poll_interval_seconds: int = 30) -> None:
    config = config or BatchJobConfig()
    run_dir = Path(run_dir)
    state = json.loads((run_dir / "batch_state.json").read_text(encoding="utf-8"))
    client = get_client(config)

    batch = poll_batch(client, state["batch_id"], poll_interval_seconds=poll_interval_seconds) if wait \
        else client.batches.retrieve(state["batch_id"])
    print(f"[{state['stage']}] Batch {state['batch_id']} status: {batch.status} "
          f"({getattr(batch, 'request_counts', None)})")

    if batch.status != "completed":
        if not wait:
            print(f"[{state['stage']}] Not finished yet -- run collect again later, or pass wait=True to block and poll.")
        return

    output_path = run_dir / "output.jsonl"
    download_batch_output(client, batch, output_path)
    error_path = run_dir / "errors.jsonl"
    if download_batch_errors(client, batch, error_path):
        print(f"[{state['stage']}] Some requests failed at the API level -- see {error_path}")

    if not output_path.exists():
        print(f"[{state['stage']}] Batch completed but produced no output file.")
        write_unresolved(run_dir, [], state["stage"])
        return

    n_merged, errors = parse_and_merge_fn(output_path)
    print(f"[{state['stage']}] Merged {n_merged} validated result(s). {len(errors)} parse/validation error(s).")
    for identifier, err in errors[:10]:
        print(f"  {identifier}: {err}")
    if len(errors) > 10:
        print(f"  ... and {len(errors) - 10} more")
    write_unresolved(run_dir, errors, state["stage"])
