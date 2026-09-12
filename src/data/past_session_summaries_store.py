"""
JSON I/O for data/past_session_summaries.json -- keyed by mrn_no, each value a
chronological list of {"session_id", "date_offset", "topics", "outcome",
"disposition_observed"} dicts, one per COMPLETED prior chat session this
patient has had with the assistant.

Backs clinical.tools.recall_past_conversations: the tool a live agent uses to
look back at what this patient has actually discussed before (not the
clinical EMR, and not this session's own scratchpad) -- see
sampling/backfill_past_session_summaries.py for how this file is built from
data/session_seeds.json / session_seeds_eval.json. Assumes `src` is already
on sys.path.
"""

import json
import pathlib
from typing import Any, Dict, List

DATA_PATH = pathlib.Path(__file__).parent / "past_session_summaries.json"


def load_past_session_summaries() -> Dict[str, List[Dict[str, Any]]]:
    if not DATA_PATH.exists():
        return {}
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def save_past_session_summaries(data: Dict[str, List[Dict[str, Any]]]) -> None:
    DATA_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
