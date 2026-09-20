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

Each segment also carries `details` -- a substantial (3-6 sentence), template-
generated narrative brief synthesized from that segment's own metadata plus
the owning patient's persona and real EMR/past-session facts. Distinct from
prompts/user_agent_prompt.py's `active_segment_lay_context` (one short
sentence, rendered live at generation time): `details` is the stored,
reusable director's brief a generation orchestrator hands to the live agents
so they don't improvise or drift off the intended scenario -- see
sampling/add_segment_details.py for how it's built and regenerated.
"""

import json
import pathlib
from typing import Any, Dict, List

DATA_PATH = pathlib.Path(__file__).parent / "session_seeds.json"
EVAL_DATA_PATH = pathlib.Path(__file__).parent / "session_seeds_eval.json"


def load_session_seeds() -> Dict[str, List[Dict[str, Any]]]:
    if not DATA_PATH.exists():
        return {}
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def load_session_seeds_eval() -> Dict[str, List[Dict[str, Any]]]:
    """The eval cohort's session seeds, empty when the file has not been built yet."""
    if not EVAL_DATA_PATH.exists():
        return {}
    return json.loads(EVAL_DATA_PATH.read_text(encoding="utf-8"))


def save_session_seeds(data: Dict[str, List[Dict[str, Any]]]) -> None:
    DATA_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
