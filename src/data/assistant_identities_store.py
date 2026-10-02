"""
JSON I/O for data/assistant_identities.json -- a flat list of AssistantIdentity
records (schema/conversations.py), the pool sampling/build_session_seeds.py
assigns one identity per patient from. Mirrors patients_store.py / emr_store.py's
load/save conventions. Assumes `src` is already on sys.path.
"""

import json
import pathlib
from typing import Any, Dict, List
from data.corpus_files import write

DATA_PATH = pathlib.Path(__file__).parent / "assistant_identities.json"


def load_assistant_identities() -> List[Dict[str, Any]]:
    if not DATA_PATH.exists():
        return []
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def save_assistant_identities(data: List[Dict[str, Any]]) -> None:
    write(DATA_PATH, data)
