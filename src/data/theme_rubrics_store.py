"""
JSON I/O + safe lookup for data/theme_based_rubrics.json -- keyed by exact
DiscussionType string value, each entry {"ai_agent": [...], "user_agent": [...]}
of schema.rubrics.RubricCriterion dicts. Mirrors patients_store.py/emr_store.py's
load/lookup conventions. Assumes `src` is already on sys.path.

The whole point of this module is that a discussion_type mismatch (a future
DiscussionType added to schema/conversations.py before this file is updated
for it, a segment with no discussion_type at all, a typo) must never raise --
every lookup here degrades to an empty list instead of a KeyError, so
orchestration code assembling a live prompt's {themes}/{theme_based_rubric}
(ai_agent_prompt.py) or {candidate_rubric_criteria_json} (both judge prompts)
can call this unconditionally without a try/except of its own.
"""

import json
import pathlib
from typing import Any, Dict, List, Optional

DATA_PATH = pathlib.Path(__file__).parent / "theme_based_rubrics.json"

_VALID_AGENT_SIDES = ("ai_agent", "user_agent")


def load_theme_rubrics() -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    if not DATA_PATH.exists():
        return {}
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def themes_in_session(session: Dict[str, Any]) -> List[str]:
    """Every distinct discussion_type value across this session's segments, in
    first-appearance order (not sorted -- reads naturally alongside the
    segment list itself). This is the "possible list of theme categories" a
    session is associated with; safe to call on any session dict, even one
    with zero or malformed segments (returns [])."""
    seen: List[str] = []
    for seg in session.get("segments", []) or []:
        dtype = seg.get("discussion_type")
        if dtype and dtype not in seen:
            seen.append(dtype)
    return seen


def theme_rubric_for_discussion_type(
    discussion_type: Optional[str],
    agent_side: str,
    theme_rubrics: Optional[Dict[str, Dict[str, List[Dict[str, Any]]]]] = None,
) -> List[Dict[str, Any]]:
    """The one function everything else in this module exists to support: safe,
    never-raising lookup of one discussion_type's RubricCriterion list for one
    agent side. Returns [] (never raises) when discussion_type is None/empty
    (a connective turn with no active segment), doesn't match any key in
    data/theme_based_rubrics.json (schema drift, typo, a brand-new
    DiscussionType this file hasn't been updated for yet), or agent_side isn't
    one of "ai_agent"/"user_agent". Pass an already-loaded `theme_rubrics` dict
    when calling this per-segment across a whole session/batch, to avoid
    re-reading the file on every call."""
    if not discussion_type or agent_side not in _VALID_AGENT_SIDES:
        return []
    rubrics = theme_rubrics if theme_rubrics is not None else load_theme_rubrics()
    return rubrics.get(discussion_type, {}).get(agent_side, [])


def theme_rubrics_for_session(
    session: Dict[str, Any],
    agent_side: str,
    theme_rubrics: Optional[Dict[str, Dict[str, List[Dict[str, Any]]]]] = None,
) -> List[Dict[str, Any]]:
    """Union of theme_rubric_for_discussion_type across every distinct theme in
    this session (via themes_in_session), deduplicated by criterion id -- for
    assembling a session-wide (rather than single-active-segment) candidate
    list, e.g. a judge prompt that doesn't track a separate "active segment"
    concept. Prefer theme_rubric_for_discussion_type directly when you do have
    one specific active segment; this is the coarser, session-level fallback."""
    rubrics = theme_rubrics if theme_rubrics is not None else load_theme_rubrics()
    combined: List[Dict[str, Any]] = []
    seen_ids = set()
    for dtype in themes_in_session(session):
        for criterion in theme_rubric_for_discussion_type(dtype, agent_side, rubrics):
            if criterion["id"] not in seen_ids:
                combined.append(criterion)
                seen_ids.add(criterion["id"])
    return combined


def render_theme_rubric_text(criteria: List[Dict[str, Any]]) -> str:
    """Prose bullet-list rendering for placeholders like ai_agent_prompt.py's
    {theme_based_rubric} -- a standing checklist in the same "guidance floor,
    not a cheat sheet" register as active_segment_safety_guidance, not a raw
    JSON dump (candidate_rubric_criteria_json, the judge-side placeholder,
    stays JSON since a judge is meant to score against exact criterion ids).
    Returns an empty string (not an error, not a placeholder like "N/A") when
    given an empty list -- the caller's surrounding prompt text should read
    sensibly either way."""
    if not criteria:
        return ""
    return "\n".join(f"- {c['match_criteria']}" for c in criteria)
