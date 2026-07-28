"""
Load generated conversations into chat_session / chat_turn / chat_tool_call /
chat_tool_result.

Real sessions are not on disk yet, so this reads whatever is present and no-ops
cleanly when nothing is. Input discovery (first match wins):

  1. $CHAT_SESSIONS_DIR                         -- a directory of *.json files
  2. src/data/chat_sessions/*.json              -- one ChatSession object per file
  3. src/data/chat_sessions.json                -- a dict {session_id: object} or a list

Each session object is normalized from EITHER shape into the same rows:

  codebase HistoricalChatSession   example engine output
  ------------------------------   ---------------------
  dialogue_trajectory              turns
  speaker: 'User' | 'AI'           role: 'user' | 'assistant'
  CoT                              thought
  executed_tool (string)           tool_calls: [{call_id, tool_name, parameters}]
  (no tool result field)           tool_result(s)  -> chat_tool_result

Re-runnable and edit-safe: by default a session whose session_id already exists
is skipped (so a reviewer's edits are never clobbered by a re-migration); pass
replace=True to overwrite content.

Standalone, from src/:  uv run python -m migrations.migrate_chat_sessions
"""

import json
import os
import pathlib
import re
from typing import Any, Dict, List, Optional

from sqlmodel import Session, SQLModel, select

from migrations import models
from migrations.engine import describe_target, get_engine

DEFAULT_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "chat_sessions"
DEFAULT_FILE = pathlib.Path(__file__).resolve().parents[1] / "data" / "chat_sessions.json"

_MRN_RE = re.compile(r"(PT\d{4,})")
_SEED_TOKEN_RE = re.compile(r"(S-\d+)")


# --------------------------------------------------------------------------
# Input discovery
# --------------------------------------------------------------------------

def _discover() -> List[Dict[str, Any]]:
    """Return the list of session objects found, from whichever source exists."""
    env_dir = os.environ.get("CHAT_SESSIONS_DIR")
    directory = pathlib.Path(env_dir) if env_dir else DEFAULT_DIR
    if directory.is_dir():
        objs = []
        for path in sorted(directory.glob("*.json")):
            objs.append(json.loads(path.read_text(encoding="utf-8")))
        return objs
    if DEFAULT_FILE.exists():
        data = json.loads(DEFAULT_FILE.read_text(encoding="utf-8"))
        return list(data.values()) if isinstance(data, dict) else list(data)
    return []


# --------------------------------------------------------------------------
# Normalization (shape-agnostic)
# --------------------------------------------------------------------------

def _role(turn: Dict[str, Any]) -> str:
    if turn.get("role"):
        return str(turn["role"]).lower()
    speaker = str(turn.get("speaker", "")).lower()
    return {"ai": "assistant", "user": "user"}.get(speaker, speaker or "user")


def _tool_calls(turn: Dict[str, Any]) -> List[Dict[str, Any]]:
    calls = []
    for call in turn.get("tool_calls", []) or []:
        calls.append({
            "call_id": call.get("call_id") or call.get("id"),
            "tool_name": call.get("tool_name") or call.get("name"),
            "parameters": call.get("parameters") or call.get("arguments") or {},
            "raw": None,
        })
    # HistoricalChatSession carries a single rendered string instead of structured calls.
    executed = turn.get("executed_tool")
    if executed:
        calls.append({"call_id": None, "tool_name": None, "parameters": {}, "raw": executed})
    return calls


def _tool_results(turn: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = turn.get("tool_results")
    if raw is None and turn.get("tool_result") is not None:
        raw = turn["tool_result"]
    if raw is None:
        return []
    items = raw if isinstance(raw, list) else [raw]
    results = []
    for item in items:
        if isinstance(item, str):
            results.append({"call_id": None, "tool_name": None, "content": item, "is_error": False})
        else:
            results.append({
                "call_id": item.get("call_id") or item.get("id"),
                "tool_name": item.get("tool_name") or item.get("name"),
                "content": item.get("content") if isinstance(item.get("content"), str)
                           else json.dumps(item.get("content"), ensure_ascii=False)
                           if item.get("content") is not None else None,
                "is_error": bool(item.get("is_error", False)),
            })
    return results


def _normalize_turn(turn: Dict[str, Any], index: int) -> Dict[str, Any]:
    return {
        "turn_index": turn.get("turn_index", turn.get("turn_id", index)),
        "role": _role(turn),
        "content": turn.get("content"),
        "thought": turn.get("thought") or turn.get("CoT"),
        "segment_id": turn.get("segment_id"),
        "tool_calls": _tool_calls(turn),
        "tool_results": _tool_results(turn),
    }


def normalize_session(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Collapse either input shape into a flat, insert-ready dict."""
    session_id = obj.get("session_id") or obj.get("id")
    scenario_id = obj.get("scenario_id")
    raw_turns = obj.get("turns") or obj.get("dialogue_trajectory") or []
    mrn = obj.get("mrn_no") or obj.get("patient_mrn_no")
    if not mrn:
        match = _MRN_RE.search(session_id or "") or _MRN_RE.search(scenario_id or "")
        mrn = match.group(1) if match else None
    return {
        "session_id": session_id,
        "scenario_id": scenario_id,
        "mrn_no": mrn,
        "system_prompt": obj.get("system_prompt"),
        "tool_call_format": obj.get("tool_call_format"),
        "turns": [_normalize_turn(t, i) for i, t in enumerate(raw_turns)],
    }


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------

def _seed_id_for(session: Session, patient_id: int, scenario_id: Optional[str]) -> Optional[int]:
    """Best-effort link to the planning seed, matching the 'S-###' token in the
    scenario_id against a SessionSeed for the same patient."""
    if not scenario_id:
        return None
    token = _SEED_TOKEN_RE.search(scenario_id)
    if not token:
        return None
    seed = session.exec(select(models.SessionSeed).where(
        models.SessionSeed.patient_id == patient_id,
        models.SessionSeed.session_id == token.group(1),
    )).first()
    return seed.id if seed else None


def _insert(session: Session, norm: Dict[str, Any], patient_id: int) -> None:
    chat = models.ChatSession(
        patient_id=patient_id,
        session_seed_id=_seed_id_for(session, patient_id, norm["scenario_id"]),
        session_id=norm["session_id"],
        scenario_id=norm["scenario_id"],
        system_prompt=norm["system_prompt"],
        tool_call_format=norm["tool_call_format"],
    )
    for t in norm["turns"]:
        turn = models.ChatTurn(
            turn_index=t["turn_index"], role=t["role"], content=t["content"],
            thought=t["thought"], segment_id=t["segment_id"],
        )
        for i, call in enumerate(t["tool_calls"]):
            turn.tool_calls.append(models.ChatToolCall(position=i, **call))
        for i, result in enumerate(t["tool_results"]):
            turn.tool_results.append(models.ChatToolResult(position=i, **result))
        chat.turns.append(turn)
    session.add(chat)


def load_chat_sessions(session: Session, replace: bool = False) -> Dict[str, int]:
    """Insert every discovered session. Returns counts. Sessions whose patient is
    absent are skipped; existing session_ids are skipped unless replace=True."""
    from sandbox.db import Patient  # local import: keep this module importable without sandbox
    patient_ids = {mrn: pid for mrn, pid in session.exec(select(Patient.mrn_no, Patient.id)).all()}

    counts = {"sessions": 0, "turns": 0, "skipped_existing": 0, "skipped_no_patient": 0}
    for obj in _discover():
        norm = normalize_session(obj)
        patient_id = patient_ids.get(norm["mrn_no"])
        if patient_id is None:
            counts["skipped_no_patient"] += 1
            continue
        existing = session.exec(select(models.ChatSession).where(
            models.ChatSession.session_id == norm["session_id"])).first()
        if existing is not None:
            if not replace:
                counts["skipped_existing"] += 1
                continue
            session.delete(existing)
            session.flush()
        _insert(session, norm, patient_id)
        counts["sessions"] += 1
        counts["turns"] += len(norm["turns"])

    session.commit()
    return counts


def main(engine: Optional[object] = None) -> None:
    """Standalone entry point: ensure tables exist, then load discovered sessions."""
    import sandbox.db  # noqa: F401  -- registers patient/EMR tables on the shared metadata

    engine = engine or get_engine()
    print(f"chat_sessions -> {describe_target()}")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        counts = load_chat_sessions(session)
    print("  " + ", ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
