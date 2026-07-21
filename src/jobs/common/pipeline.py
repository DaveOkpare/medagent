"""
Generic submit/collect scaffolding shared by every stage (eventplan,
event_timeline, and any future stage). A stage only supplies:
  - a `build_requests_fn(config) -> list[dict]` that returns Batch-API request
    objects (via openai_batch_client.build_chat_request)
  - a `parse_and_merge_fn(output_path) -> (n_merged, errors)` that validates
    the downloaded results against the target Pydantic model and writes them
    into the relevant data/*.json store

Submit and collect are deliberately two separate calls (not one blocking
call) -- the Batch API's whole value proposition is "come back later," and a
stage's run.py exposes that as `submit` / `collect [--wait]` subcommands.
"""

import json
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from .config import BatchJobConfig
from .io_utils import new_run_dir, write_jsonl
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
        return

    n_merged, errors = parse_and_merge_fn(output_path)
    print(f"[{state['stage']}] Merged {n_merged} validated result(s). {len(errors)} parse/validation error(s).")
    for identifier, err in errors[:10]:
        print(f"  {identifier}: {err}")
    if len(errors) > 10:
        print(f"  ... and {len(errors) - 10} more")
