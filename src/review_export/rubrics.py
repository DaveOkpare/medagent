"""Segment rubrics as the bundle carries them, and the keys that address them."""

from collections.abc import Iterable

KEY_SEPARATOR = "|"
KEY_PART_COUNT = 3
CRITERION_ID_SEPARATOR = ":"
RUBRIC_SIDES = ("ai_agent", "user_agent")
DEFAULT_ORIGIN = "segment"


def segment_key(patient_id: str, session_id: str, segment_id: str) -> str:
    """The key a segment's rubric and brief rewrite are stored under.

    Args:
        patient_id: The patient's record number.
        session_id: The session within that patient.
        segment_id: The segment within that session.

    Returns:
        The three joined, as `PT000004|S-034|SEG-01`.
    """
    return KEY_SEPARATOR.join((patient_id, session_id, segment_id))


def split_segment_key(key: str) -> tuple[str, str, str]:
    """A segment key split back into its patient, session and segment ids.

    Args:
        key: A key as `segment_key` builds it.

    Returns:
        The three ids.

    Raises:
        ValueError: If the key does not hold exactly three parts.
    """
    parts = key.split(KEY_SEPARATOR)
    if len(parts) != KEY_PART_COUNT:
        msg = f"Not a segment key: {key}"
        raise ValueError(msg)
    return parts[0], parts[1], parts[2]


def patients_in_rubric_keys(keys: Iterable[str]) -> list[str]:
    """The patients that hold at least one rubric, in sorted order.

    Args:
        keys: Rubric keys as `segment_key` builds them.

    Returns:
        Each patient id once.
    """
    return sorted({split_segment_key(key)[0] for key in keys})


def prefixed_id(segment_id: str, criterion_id: str) -> str:
    """A criterion id made unique within its session, without prefixing twice.

    Args:
        segment_id: The segment the criterion belongs to.
        criterion_id: The id as written, with or without the segment prefix.

    Returns:
        The id as `SEG-01:SG-AI-O002`.
    """
    prefix = segment_id + CRITERION_ID_SEPARATOR
    if criterion_id.startswith(prefix):
        return criterion_id
    return prefix + criterion_id


def normalised_criterion(segment_id: str, criterion: dict) -> dict:
    """One criterion with every contract key present, its id prefixed and an origin set.

    Args:
        segment_id: The segment the criterion belongs to.
        criterion: The criterion as the rubric file holds it.

    Returns:
        A new dict; keys the contract does not name are kept.
    """
    return {
        **criterion,
        "id": prefixed_id(segment_id, criterion["id"]),
        "when": criterion.get("when", ""),
        "source": criterion.get("source"),
        "origin": criterion.get("origin") or DEFAULT_ORIGIN,
    }


def normalised_rubric(segment_id: str, rubric: dict | None) -> dict | None:
    """A segment's whole rubric in bundle form.

    Args:
        segment_id: The segment the rubric belongs to.
        rubric: The rubric as the file holds it, or `None` when the segment has none.

    Returns:
        Both sides, each a list of criteria; `None` when there is no rubric.
    """
    if rubric is None:
        return None
    return {
        side: [normalised_criterion(segment_id, criterion) for criterion in rubric.get(side, [])]
        for side in RUBRIC_SIDES
    }
