"""
Rewrites the stored image analyses as a full reading of the photograph.

Each photo used to come back from the image tool as one or two lines -- the finding and a
single negative. That is not what a model looking at a clinical photograph produces, and it
is not enough for an assistant to be graded on: it hands over a near-diagnosis with nothing
about what the frame actually shows, what else could look like this, or where the image
stops being evidence.

This pass regenerates every stored analysis through the fuller reading in
sampling/media_findings_templates.py -- the frame, the finding, what surrounds it, the
pertinent negatives, the differential, and what a photograph cannot settle. Which segments
have a photo, what the patient would call it, and the filenames are all left exactly as they
are; only the analysis is rewritten, so the corpus's media coverage does not move.

The body site is read back out of the patient's own description of the photo, so the new
reading describes the same body part the old one did.

Usage:
    python src/sampling/refresh_media_analysis.py [--dry-run]
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from sampling.media_findings_templates import (
    BODY_SITES,
    LIMB_JOINT_SITES,
    VISUALLY_ASSESSABLE_CONDITIONS,
    _SEVERITY_PHRASE,
    read_image,
)
from schema.base import SeverityLevel

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MEDIA_JSON = DATA_DIR / "media_findings.json"
MEDIA_DIR = DATA_DIR / "media_findings"
SEEDS_FILES = ("session_seeds.json", "session_seeds_eval.json")
_ALL_SITES = tuple(sorted(set(BODY_SITES) | set(LIMB_JOINT_SITES), key=len, reverse=True))


def segment_by_photo() -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Every segment that offers a photo, keyed by (MRN, filename).

    Returns:
        The owning segment for each stored photo.
    """
    owners: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for seeds_file in SEEDS_FILES:
        seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
        for mrn, record in seeds.items():
            for session in record["sessions"]:
                for segment in session["segments"]:
                    for media in segment.get("available_media") or []:
                        owners[(mrn, media["filename"])] = segment
    return owners


def site_in(description: str) -> Optional[str]:
    """The body site a patient's description of their photo names.

    Args:
        description: The patient-facing description stored with the photo.

    Returns:
        The site, or `None` when the condition does not take one.
    """
    lowered = description.lower()
    return next((site for site in _ALL_SITES if site in lowered), None)


def reread(photo: Dict[str, Any], segment: Dict[str, Any], rng: random.Random) -> Optional[str]:
    """The full reading for one stored photo.

    Args:
        photo: The stored photo record.
        segment: The segment that offers it.
        rng: Random source, used only to vary how the reading opens.

    Returns:
        The new analysis, or `None` when the condition has no authored finding.
    """
    entry = VISUALLY_ASSESSABLE_CONDITIONS.get(segment["specific_condition_name"].lower())
    if entry is None:
        return None
    severity = SeverityLevel(segment["severity"])
    fill = {
        "severity": _SEVERITY_PHRASE[severity],
        "severity_bed": "pink and granulating" if severity in (SeverityLevel.NA, SeverityLevel.STABLE, SeverityLevel.MILD) else "pale with some slough",
        "severity_bleeding": "no active bleeding visible" if severity in (SeverityLevel.NA, SeverityLevel.STABLE, SeverityLevel.MILD) else "some active oozing visible",
    }
    if entry.needs_site:
        fill["site"] = site_in(photo["patient_facing_description"]) or BODY_SITES[0]
    return read_image(entry, fill, rng)


def refresh(media: Dict[str, Any], owners: Dict[Tuple[str, str], Dict[str, Any]]) -> Counter:
    """Rewrite every stored analysis in place.

    Args:
        media: The media findings, by MRN.
        owners: The owning segment for each photo.

    Returns:
        Counts of photos rewritten, unchanged and orphaned.
    """
    counts: Counter = Counter()
    for mrn, photos in media.items():
        for photo in photos:
            segment = owners.get((mrn, photo["filename"]))
            if segment is None:
                counts["orphaned"] += 1
                continue
            analysis = reread(photo, segment, random.Random(f"{mrn}|{photo['filename']}"))
            if analysis is None:
                counts["no_authored_finding"] += 1
            elif analysis == photo["image_analysis"]:
                counts["unchanged"] += 1
            else:
                photo["image_analysis"] = analysis
                counts["rewritten"] += 1
    return counts


def save(media: Dict[str, Any]) -> None:
    """Write the findings file and one text file per photo, as the sandbox seeds from both."""
    MEDIA_JSON.write_text(json.dumps(media, indent=2, ensure_ascii=False), encoding="utf-8")
    for mrn, photos in media.items():
        folder = MEDIA_DIR / mrn
        folder.mkdir(parents=True, exist_ok=True)
        for photo in photos:
            (folder / Path(photo["filename"]).with_suffix(".txt").name).write_text(photo["image_analysis"], encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    media = json.loads(MEDIA_JSON.read_text(encoding="utf-8"))
    counts = refresh(media, segment_by_photo())
    print(f"{counts['rewritten']} image analyses rewritten as a full reading "
          f"({counts['unchanged']} already current, {counts['orphaned']} photos with no owning segment, "
          f"{counts['no_authored_finding']} conditions with no authored finding)")
    if not arguments.dry_run:
        save(media)


if __name__ == "__main__":
    main()
