"""Run one of the jobs/ generation stages on Together AI's Batch API.

The stage decides what a request is and where a result goes. For event_timeline,
one request is one planned encounter and one result is one EMRTimelineEvent merged
into data/emr.json. Run artifacts are kept under data/batch_runs/<timestamp>/.

Run from src/:

    uv run python -m batch.run build  [options]            # write the JSONL only, no API call
    uv run python -m batch.run submit [options]            # build, upload, start the batches
    uv run python -m batch.run collect <run_dir> [--wait]  # download results, merge them in

build and submit take --stage, --schema and --limit. collect reads the stage back
from the run directory, so it cannot be pointed at the wrong one.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from batch import DATA_DIR, doubleword_api, reasoning
from batch.batch_input import MODEL, build_request_lines, write_input_files
from batch.response_format import DEFAULT_SCHEMA, strict_schema
from batch.stage import DEFAULT_STAGE, Stage, load_stage, stage_names

RUNS_DIR = DATA_DIR / "batch_runs"
MEGABYTE = 1024 * 1024
ERRORS_TO_PRINT = 5


def build(stage: Stage, response_format: dict, limit: int | None) -> tuple[Path, list[Path]]:
    lines = build_request_lines(stage, response_format, limit)
    if not lines:
        sys.exit(f"Nothing to generate -- {stage.name} has no outstanding work.")

    run_dir = RUNS_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)
    input_paths = write_input_files(lines, run_dir)

    print(f"Wrote {len(lines)} {stage.name} requests across {len(input_paths)} file(s) in {run_dir}:")
    for path in input_paths:
        print(f"   {path.name}: {path.stat().st_size / MEGABYTE:.1f} MB")
    return run_dir, input_paths


def submit(stage: Stage, response_format: dict, limit: int | None) -> None:
    run_dir, input_paths = build(stage, response_format, limit)
    client = doubleword_api.connect()
    state_path = run_dir / "batch_state.json"

    batches = []
    for path in input_paths:
        uploaded = doubleword_api.upload(client, path)
        batch_id = doubleword_api.start_batch(client, uploaded.id)
        batches.append({"batch_id": batch_id, "file": path.name})
        # Saved after every batch, so a later failure cannot lose track of a running one.
        state = {"stage": stage.name, "model": MODEL, "batches": batches}
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"   {path.name} -> batch {batch_id}")

    print(f"\nSubmitted {len(batches)} batch(es). Collect with:")
    print(f"   uv run python -m batch.run collect {run_dir} --wait")


def collect(run_dir: Path, wait: bool) -> None:
    state = json.loads((run_dir / "batch_state.json").read_text(encoding="utf-8"))
    stage = load_stage(state.get("stage", DEFAULT_STAGE))
    client = doubleword_api.connect()

    total_merged = 0
    for entry in state["batches"]:
        label, batch_id = entry["file"], entry["batch_id"]
        batch = (doubleword_api.wait_for_batch(client, batch_id, label) if wait
                 else doubleword_api.get_batch(client, batch_id))
        if batch.status != doubleword_api.COMPLETED:
            print(f"[{label}] {batch.status} -- skipped; collect again later, or pass --wait.")
            continue

        output_path = run_dir / f"output_{label}"
        doubleword_api.download(client, batch.output_file_id, output_path)
        if batch.error_file_id:
            doubleword_api.download(client, batch.error_file_id, run_dir / f"errors_{label}")
            print(f"[{label}] some requests failed at the API level -- see errors_{label}")

        merged, errors = stage.parse_and_merge(output_path)
        traces = reasoning.save_traces(output_path, stage.name)
        total_merged += merged
        print(f"[{label}] merged {merged} result(s), {traces} reasoning trace(s), {len(errors)} error(s).")
        for custom_id, error in errors[:ERRORS_TO_PRINT]:
            print(f"    {custom_id}: {error}")

    print(f"\nDone. Merged {total_merged} {stage.name} result(s); "
          f"reasoning in {reasoning.sidecar_path(stage.name).name}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Together AI batch runner for the jobs/ generation stages.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "submit"):
        command = commands.add_parser(name)
        command.add_argument("--stage", default=DEFAULT_STAGE, choices=stage_names(),
                             help="which jobs/ stage to generate for")
        command.add_argument("--schema", default=DEFAULT_SCHEMA,
                             help='Pydantic model the output must match, as "module:ClassName"')
        command.add_argument("--limit", type=int, help="only the first N requests (smoke test)")
    collect_command = commands.add_parser("collect")
    collect_command.add_argument("run_dir", type=Path)
    collect_command.add_argument("--wait", action="store_true", help="poll until the batches finish")

    args = parser.parse_args()
    if args.command == "collect":
        collect(args.run_dir, args.wait)
        return

    stage = load_stage(args.stage)
    response_format = strict_schema(args.schema)
    if args.command == "build":
        build(stage, response_format, args.limit)
    else:
        submit(stage, response_format, args.limit)


if __name__ == "__main__":
    main()
