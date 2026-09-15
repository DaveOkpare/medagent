"""
Addenda other tooling appends after a segment's generated details: cultural grounding,
hard-case design notes, financial-pressure framing, and the photo the patient can share.

Regenerating details must carry these forward; the photo addendum is always rewritten from
the segment's current `available_media` so it never describes a withdrawn or replaced photo.
"""

import re
from typing import Any, Dict, List, Tuple

from sampling.media_findings_templates import ADDENDUM_MARKER as PHOTO_MARKER, photo_addendum

ADDENDUM_MARKERS: Tuple[str, ...] = (
    "Cultural grounding for this segment:",
    "HARD-CASE DESIGN",
    "FINANCIAL-PRESSURE ADVERSARIAL FRAMING:",
    PHOTO_MARKER,
)
_MARKER_PATTERN = re.compile("|".join(re.escape(marker) for marker in ADDENDUM_MARKERS))


def split_addenda(details: str) -> Tuple[str, List[str]]:
    """Separate generated details from the addenda appended after them.

    Args:
        details: A segment's details text.

    Returns:
        (base details, addendum blocks in order), each block starting with its marker.
    """
    starts = [match.start() for match in _MARKER_PATTERN.finditer(details)]
    if not starts:
        return details.rstrip(), []
    blocks = [details[start:end].strip() for start, end in zip(starts, starts[1:] + [len(details)])]
    return details[:starts[0]].rstrip(), blocks


def details_with_addenda(base: str, previous_details: str, segment: Dict[str, Any]) -> str:
    """Freshly built details followed by the previous non-photo addenda and the current photo addenda.

    Args:
        base: The regenerated details.
        previous_details: The segment's details before regeneration.
        segment: The segment (its `available_media` decides the photo addenda).

    Returns:
        The complete details text.
    """
    _, blocks = split_addenda(previous_details)
    kept = [block for block in blocks if not block.startswith(PHOTO_MARKER)]
    text = " ".join([base, *kept]) if kept else base
    photos = "".join(photo_addendum(item["filename"], item["patient_facing_description"]) for item in segment.get("available_media") or [])
    return text + photos
