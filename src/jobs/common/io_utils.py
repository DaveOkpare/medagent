"""JSONL read/write + timestamped run-directory helpers, shared by every stage."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def new_run_dir(stage_dir: Path) -> Path:
    """One timestamped subdirectory per submission under <stage_dir>/runs/, so concurrent/repeated
    submissions never clobber each other's input/output/state files."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(stage_dir) / "runs" / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
