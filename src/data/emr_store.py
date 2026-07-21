"""
JSON I/O + validation for data/emr.json -- keyed by mrn_no, each value a
List[EMRTimelineEvent]. Mirrors patients_store.py's shape/conventions
deliberately (load/validate/merge, same file layout) so the two stores read
the same way. Assumes `src` is already on sys.path.
"""

import json
import pathlib
from typing import Any, Dict, List

from schema.EMR import EMRTimelineEvent

DATA_PATH = pathlib.Path(__file__).parent / "emr.json"


def load_emr() -> Dict[str, List[Dict[str, Any]]]:
    if not DATA_PATH.exists():
        return {}
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def save_emr(data: Dict[str, List[Dict[str, Any]]]) -> None:
    DATA_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def validate_timeline(events: List[Dict[str, Any]]) -> None:
    """Raises pydantic.ValidationError on the first invalid event."""
    for e in events:
        EMRTimelineEvent.model_validate(e)


def merge_events(mrn_no: str, events: List[Dict[str, Any]]) -> None:
    """Validates, then upserts by metadata.event_index (a re-run overwrites a previously
    generated event with the same index rather than duplicating it)."""
    validate_timeline(events)
    data = load_emr()
    existing = data.get(mrn_no, [])
    by_index = {e["metadata"]["event_index"]: e for e in existing}
    for e in events:
        by_index[e["metadata"]["event_index"]] = e
    data[mrn_no] = [by_index[k] for k in sorted(by_index)]
    save_emr(data)
