"""
Backfills the "patient can offer a photo" feature onto existing presenting-
complaint segments (New Case Presentation / New Presentation Grounded in a
Past EMR Visit) whose condition is in media_findings_templates's curated,
visually-assessable set (mostly Dermatology & Wound Care, plus a handful of
ENT/eye and injury/trauma entries).

Among eligible segments, only a MEDIA_SHARE fraction actually get a photo
offered -- the rest are left with `available_media: []` (still a visually-
assessable complaint, just none offered this time). This is deliberate: the
more important, harder behavior is the assistant proactively asking about a
photo AND managing sensibly when none is ever offered, not the easier case of
successfully using a tool it's handed. MEDIA_SHARE is 20% for train, 10% for
eval, so ~80%/90% of eligible segments exercise the harder "manage without
one" path.

For the media-offered subset: writes one flat text file per photo (the
"image_analysis" clinical finding -- what clinical.tools.analyze_image
actually returns) under data/media_findings/<mrn_no>/<filename>.txt, records
{filename, patient_facing_description, image_analysis} in
data/media_findings.json (the sandbox's own PatientMedia seed source), and
appends an "AVAILABLE PHOTO FOR THIS SEGMENT" addendum to the segment's own
`details` -- which only ever reaches the PATIENT-simulator's prompt
(agentinstruct/runner.py's scripted_prompt), never the assistant directly, so
whether the assistant learns about it at all still depends on it asking or
the patient's own disposition volunteering it.

Usage:
    python src/sampling/backfill_media_findings.py --cohort train [--dry-run]
    python src/sampling/backfill_media_findings.py --cohort eval [--dry-run]
"""

import argparse
import json
import random
import string
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import SeverityLevel
from schema.tools import AbstractTask
from sampling.media_findings_templates import generate_finding, is_visually_assessable

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MEDIA_FINDINGS_JSON = DATA_DIR / "media_findings.json"
MEDIA_FINDINGS_DIR = DATA_DIR / "media_findings"

PRESENTING_DISCUSSION_TYPES = frozenset({
    "New Case Presentation -> Triage -> Recommendation/Booking",
    "New Presentation Contextually Grounded in a Past EMR Visit/Admission (e.g. 'it's back like last time')",
})
MEDIA_SHARE_BY_COHORT = {"train": 0.20, "eval": 0.10}
ADDENDUM_MARKER = "AVAILABLE PHOTO FOR THIS SEGMENT:"


def _flatten_segments(session_seeds: Dict[str, Any]):
    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            for seg in session["segments"]:
                yield mrn_no, session, seg


def _random_filename(rng: random.Random) -> str:
    """A short, arbitrary-looking filename (e.g. 'dohtoe24.jpg') -- deliberately
    not descriptive of the condition, matching how a real phone-camera photo
    would actually be named."""
    letters = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(4, 7)))
    digits = "".join(rng.choices(string.digits, k=rng.randint(0, 3)))
    return f"{letters}{digits}.jpg"


def eligible_segments(session_seeds: Dict[str, Any]):
    for mrn_no, session, seg in _flatten_segments(session_seeds):
        if seg["discussion_type"] in PRESENTING_DISCUSSION_TYPES and is_visually_assessable(seg["specific_condition_name"]):
            yield mrn_no, session, seg


def backfill(session_seeds: Dict[str, Any], media_share: float, rng: random.Random) -> Tuple[int, int, Dict[str, List[dict]]]:
    """Mutates session_seeds in place. Returns (n_with_media, n_without_media,
    media_by_mrn) -- the last for writing media_findings.json and the flat
    finding files."""
    candidates = list(eligible_segments(session_seeds))
    rng.shuffle(candidates)
    n_with_media = round(len(candidates) * media_share)

    media_by_mrn: Dict[str, List[dict]] = {}
    used_filenames_by_mrn: Dict[str, set] = {}

    for i, (mrn_no, session, seg) in enumerate(candidates):
        if i >= n_with_media:
            seg["available_media"] = []
            continue

        severity = SeverityLevel(seg["severity"]) if seg["severity"] != "N/A" else SeverityLevel.STABLE
        finding = generate_finding(seg["specific_condition_name"], severity, rng)
        if finding is None:
            seg["available_media"] = []
            continue
        patient_facing_description, image_analysis = finding

        used = used_filenames_by_mrn.setdefault(mrn_no, set())
        filename = _random_filename(rng)
        while filename in used:
            filename = _random_filename(rng)
        used.add(filename)

        seg["available_media"] = [{"filename": filename, "patient_facing_description": patient_facing_description}]
        if AbstractTask.ANALYZE_IMAGE.value not in seg["mandatory_tools"]:
            seg["mandatory_tools"].append(AbstractTask.ANALYZE_IMAGE.value)

        addendum = (
            f"\n\n{ADDENDUM_MARKER} you have a photo on your phone you could share -- filename "
            f"'{filename}', which you'd describe as \"{patient_facing_description}\" if asked what it "
            "shows. Only bring it up or offer it if the assistant asks whether you can share a photo, "
            "or if your disposition would make you volunteer it unprompted -- don't force it into the "
            "conversation artificially, and don't mention the filename unless actually sharing it."
        )
        seg["details"] = seg.get("details", "") + addendum

        media_by_mrn.setdefault(mrn_no, []).append({
            "filename": filename,
            "patient_facing_description": patient_facing_description,
            "image_analysis": image_analysis,
        })

    return n_with_media, len(candidates) - n_with_media, media_by_mrn


def write_flat_files(media_by_mrn: Dict[str, List[dict]]) -> int:
    n_written = 0
    for mrn_no, photos in media_by_mrn.items():
        patient_dir = MEDIA_FINDINGS_DIR / mrn_no
        patient_dir.mkdir(parents=True, exist_ok=True)
        for photo in photos:
            path = patient_dir / Path(photo["filename"]).with_suffix(".txt")
            path.write_text(photo["image_analysis"], encoding="utf-8")
            n_written += 1
    return n_written


def merge_media_findings_json(new_media_by_mrn: Dict[str, List[dict]]) -> None:
    existing = json.loads(MEDIA_FINDINGS_JSON.read_text(encoding="utf-8")) if MEDIA_FINDINGS_JSON.exists() else {}
    for mrn_no, photos in new_media_by_mrn.items():
        existing.setdefault(mrn_no, []).extend(photos)
    MEDIA_FINDINGS_JSON.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=("train", "eval"), required=True)
    parser.add_argument("--seed", type=int, default=20260918)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sessions_path = DATA_DIR / ("session_seeds.json" if args.cohort == "train" else "session_seeds_eval.json")
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    rng = random.Random(args.seed)

    n_with, n_without, media_by_mrn = backfill(session_seeds, MEDIA_SHARE_BY_COHORT[args.cohort], rng)
    total_photos = sum(len(v) for v in media_by_mrn.values())
    print(f"Eligible segments: {n_with + n_without} ({n_with} with a photo offered, {n_without} without)")
    print(f"Distinct photos generated: {total_photos} across {len(media_by_mrn)} patients")

    if args.dry_run:
        print("--dry-run: not writing files.")
        return

    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    n_files = write_flat_files(media_by_mrn)
    merge_media_findings_json(media_by_mrn)
    print(f"Wrote {sessions_path}, {n_files} flat finding files under {MEDIA_FINDINGS_DIR}, and updated {MEDIA_FINDINGS_JSON}")


if __name__ == "__main__":
    main()
