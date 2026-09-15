"""Where an EMR encounter came from: genuine generated notes versus the hollow templates an earlier backfill wrote."""

from typing import Any, Dict

_TEMPLATE_SUBJECTIVE_MARKER = "presented with "


def is_template_encounter(event: Dict[str, Any]) -> bool:
    """Whether an encounter is one of the hollow templates an earlier backfill wrote.

    Args:
        event: One EMR event.

    Returns:
        `True` for a template-built encounter (subjective note is "<name> presented with <condition>.").
    """
    condition = event.get("metadata", {}).get("linked_condition")
    note = event.get("note", {}).get("note", {})
    subjective = note.get("subjective", "") if isinstance(note, dict) else ""
    return bool(condition) and f"{_TEMPLATE_SUBJECTIVE_MARKER}{condition}." in subjective
