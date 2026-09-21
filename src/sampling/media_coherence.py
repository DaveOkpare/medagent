"""
Keeps the photos patients can share consistent with the segments that offer them.

A photo is generated for one presenting complaint (data/media_findings.json holds what it
shows). When a later correction changes that segment's condition or turns it into a
question, the photo must follow: a still visually assessable presentation gets a photo of
the new condition under the same filename, and a segment that is no longer a visual
presentation stops offering it. A segment that offers a photo also tells the patient
simulator about it in its details.
"""

import hashlib
import random
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from sampling.media_findings_templates import VISUALLY_ASSESSABLE_CONDITIONS, generate_finding
from schema.base import SeverityLevel
from schema.conversations import DiscussionType

MediaByMrn = Dict[str, List[Dict[str, str]]]

_PRESENTING_TYPES = frozenset({DiscussionType.NEW_CASE_TRIAGE.value, DiscussionType.EMR_GROUNDED_NEW_PRESENTATION.value})
_TEMPLATE_SLOT = re.compile(r"\{[a-z_]+\}")
_NOT_APPLICABLE = "N/A"


@lru_cache(maxsize=None)
def _template_pattern(template: str, anchored: bool = True) -> re.Pattern:
    """A pattern matching text this template could have produced, whatever filled its slots.

    Args:
        template: A template with `{slot}` placeholders.
        anchored: Whether the template must account for the whole string. The image analysis
            wraps its authored finding in shared framing and closing prose, so the finding is
            matched unanchored, in the middle of a longer reading.

    Returns:
        The compiled pattern.
    """
    literal_parts = _TEMPLATE_SLOT.split(template)
    body = ".*?".join(re.escape(part) for part in literal_parts)
    return re.compile(f"^{body}$" if anchored else body, re.S)


def photo_fits_segment(segment: Dict[str, Any], photo: Dict[str, str]) -> bool:
    """Whether a photo was generated for this segment's condition and the segment is a visual presentation.

    Args:
        segment: The session segment offering the photo.
        photo: The photo's media_findings entry (filename, description, image analysis).

    Returns:
        `True` when the photo belongs to the segment as it now stands.
    """
    entry = VISUALLY_ASSESSABLE_CONDITIONS.get(segment["specific_condition_name"].lower())
    if segment["discussion_type"] not in _PRESENTING_TYPES or entry is None:
        return False
    # The analysis is matched on its authored finding alone: the rest of the reading -- the
    # framing, the differential, the limits -- is the same prose for every photo of this
    # condition, so it tells us nothing about whether this photo belongs to this segment.
    return bool(_template_pattern(entry.patient_facing).match(photo["patient_facing_description"])
                and _template_pattern(entry.finding, anchored=False).search(photo["image_analysis"]))


def reconcile_segment_photos(mrn: str, record: Dict[str, Any], media: MediaByMrn) -> List[str]:
    """Regenerate or withdraw every photo that no longer matches its segment, in place.

    Args:
        mrn: The patient's MRN.
        record: The patient's session-seed record (segments updated).
        media: All photos by MRN, as stored in data/media_findings.json (updated).

    Returns:
        Descriptions of the changes made.
    """
    photos = {photo["filename"]: photo for photo in media.get(mrn, [])}
    changes = []
    for session in record["sessions"]:
        for segment in session["segments"]:
            for offered in list(segment.get("available_media") or []):
                photo = photos.get(offered["filename"])
                if photo is not None and photo_fits_segment(segment, photo):
                    continue
                changes.append(_repair_photo(mrn, segment, offered, photos))
    offered = _offered_filenames(record)
    kept = [photo for filename, photo in photos.items() if filename in offered]
    if kept:
        media[mrn] = kept
    else:
        media.pop(mrn, None)
    return changes


def _repair_photo(mrn: str, segment: Dict[str, Any], offered: Dict[str, str], photos: Dict[str, Dict[str, str]]) -> str:
    finding = _finding_for(mrn, segment, offered["filename"])
    if finding is None:
        segment["available_media"] = [item for item in segment["available_media"] if item is not offered]
        return f"withdrew photo {offered['filename']} from a {segment['discussion_type'][:30]} about {segment['specific_condition_name']}"
    description, analysis = finding
    offered["patient_facing_description"] = description
    photos.setdefault(offered["filename"], {"filename": offered["filename"]}).update(
        patient_facing_description=description, image_analysis=analysis)
    return f"regenerated photo {offered['filename']} for {segment['specific_condition_name']}"


def _finding_for(mrn: str, segment: Dict[str, Any], filename: str) -> Optional[Tuple[str, str]]:
    if segment["discussion_type"] not in _PRESENTING_TYPES:
        return None
    severity = SeverityLevel(segment["severity"]) if segment["severity"] != _NOT_APPLICABLE else SeverityLevel.STABLE
    seed = int(hashlib.sha256(f"{mrn}|{filename}".encode("utf-8")).hexdigest()[:8], 16)
    return generate_finding(segment["specific_condition_name"], severity, random.Random(seed))


def _offered_filenames(record: Dict[str, Any]) -> set:
    return {item["filename"] for session in record["sessions"] for segment in session["segments"]
            for item in segment.get("available_media") or []}
