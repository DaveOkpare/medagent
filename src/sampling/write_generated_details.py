"""
Merges LLM-generated `details` text (written by an Agent subagent processing
one or more extract_details_context.py batch files) back into session_seeds.json
/ session_seeds_eval.json.

Each generated-output file is a JSON array of
{"cohort", "mrn_no", "session_id", "segment_id", "details"} objects -- one per
segment the agent was given, identified defensively by triple rather than list
position, so a partially-reordered or partially-skipped batch still merges
correctly (and anything missing is reported, not silently skipped).

Usage:
    python src/sampling/write_generated_details.py OUTPUT_FILE [OUTPUT_FILE ...] [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_generated(paths: list[Path]) -> Dict[str, Dict[str, str]]:
    """Returns {cohort: {"mrn|session|segment": details_text}}."""
    by_cohort: Dict[str, Dict[str, str]] = {"train": {}, "eval": {}}
    for path in paths:
        entries = json.loads(path.read_text(encoding="utf-8"))
        for entry in entries:
            cohort = entry["cohort"]
            key = f"{entry['mrn_no']}|{entry['session_id']}|{entry['segment_id']}"
            by_cohort[cohort][key] = entry["details"]
    return by_cohort


def apply_cohort(sessions_path: Path, generated: Dict[str, str], dry_run: bool) -> int:
    sessions = json.loads(sessions_path.read_text(encoding="utf-8"))
    applied = 0
    for mrn, record in sessions.items():
        for session in record["sessions"]:
            for seg in session["segments"]:
                key = f"{mrn}|{session['session_id']}|{seg['segment_id']}"
                if key in generated:
                    seg["details"] = generated[key]
                    applied += 1
    if not dry_run and applied:
        sessions_path.write_text(json.dumps(sessions, indent=2, ensure_ascii=False), encoding="utf-8")
    return applied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path, nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()

    by_cohort = load_generated(arguments.outputs)
    print(f"  loaded {len(by_cohort['train'])} train / {len(by_cohort['eval'])} eval generated entries")

    n_train = apply_cohort(DATA_DIR / "session_seeds.json", by_cohort["train"], arguments.dry_run)
    n_eval = apply_cohort(DATA_DIR / "session_seeds_eval.json", by_cohort["eval"], arguments.dry_run)
    print(f"  applied {n_train} train / {n_eval} eval" + (" (--dry-run, not written)" if arguments.dry_run else ""))


if __name__ == "__main__":
    main()
