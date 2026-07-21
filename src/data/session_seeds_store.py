"""
JSON I/O for data/session_seeds.json -- keyed by mrn_no, each value a dict:
{"assistant_identity": {...AssistantIdentity...}, "sessions": [...]}.
Mirrors patients_store.py / emr_store.py's load/save conventions deliberately.
Assumes `src` is already on sys.path.

`assistant_identity` is ONE AssistantIdentity record (data/assistant_identities.json)
assigned once for this patient and reused across every one of their sessions
-- a real user doesn't switch apps between chat sessions. `sessions` is a
chronologically-ordered list of session-seed dicts (one per HistoricalChatSession
this patient should eventually get, always >= 12 -- see
sampling/build_session_seeds.py). Each session-seed dict is the *structural*
half of one session -- session_id, date_offset, is_current, and a
"segments"/"total_turns" plan produced by sampling.conversation.plan_session --
NOT a full MasterConditionBlueprint or HistoricalChatSession (those need
clinical/narrative content only an LLM can supply: specific_condition_name
refinement, ground_truth_anchors, knowledge_base_chunks,
adversarial_profile.user_intent_rubric, and the actual dialogue).
See sampling/build_session_seeds.py for how this file gets built.
"""

import json
import pathlib
from typing import Any, Dict, List

DATA_PATH = pathlib.Path(__file__).parent / "session_seeds.json"


def load_session_seeds() -> Dict[str, List[Dict[str, Any]]]:
    if not DATA_PATH.exists():
        return {}
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def save_session_seeds(data: Dict[str, List[Dict[str, Any]]]) -> None:
    DATA_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
