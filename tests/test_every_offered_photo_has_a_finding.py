"""Every photo a segment offers the patient to share has the finding `analyze_image` answers it with.

A pass that renamed the offered filenames for their segments once left the findings under the old
names, so a patient who legitimately shared a photo was answered `NO_IMAGE_FINDING`. This is the audit
that would have caught it: in neither cohort does a segment offer a photo the findings do not hold, and
no finding is held for a photo nobody offers.
"""

import sys
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from data.media_findings_store import load_media_findings

SEED_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}
AN_OFFER_WORTH_TRUSTING = {"train": 100, "eval": 10}
THE_FINDINGS = load_media_findings()


def _offered(cohort):
    """Every (record number, filename, description) a segment of one cohort offers."""
    for mrn, seed in read(DATA_DIR / SEED_FILES[cohort]).items():
        for session in seed.get("sessions") or []:
            for segment in session.get("segments") or []:
                for photo in segment.get("available_media") or []:
                    yield mrn, photo["filename"], photo["patient_facing_description"]


def _found(mrn, filename):
    """The finding the sandbox would answer, which looks a photo up by its name without the extension."""
    stem = PurePosixPath(filename).stem
    return next((photo for photo in THE_FINDINGS.get(mrn, []) if PurePosixPath(photo["filename"]).stem == stem), None)


@pytest.mark.parametrize("cohort", sorted(SEED_FILES))
def test_the_audit_reads_the_offers_rather_than_finding_none(cohort):
    assert len(list(_offered(cohort))) >= AN_OFFER_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(SEED_FILES))
def test_every_offered_photo_has_a_finding(cohort):
    unanswerable = [(mrn, filename) for mrn, filename, _ in _offered(cohort) if _found(mrn, filename) is None]
    assert unanswerable == []


@pytest.mark.parametrize("cohort", sorted(SEED_FILES))
def test_the_finding_describes_the_photo_the_patient_was_given_to_share(cohort):
    astray = [(mrn, filename) for mrn, filename, description in _offered(cohort)
              if (found := _found(mrn, filename)) and found["patient_facing_description"] != description]
    assert astray == []


def test_every_finding_is_held_for_a_photo_its_own_patient_offers():
    offered = {(mrn, filename) for cohort in SEED_FILES for mrn, filename, _ in _offered(cohort)}
    held = {(mrn, photo["filename"]) for mrn, photos in THE_FINDINGS.items() for photo in photos}
    assert held - offered == set()


def test_no_patient_holds_two_findings_under_one_filename():
    twice = [(mrn, name) for mrn, photos in THE_FINDINGS.items()
             for name in {PurePosixPath(p["filename"]).stem for p in photos}
             if [PurePosixPath(p["filename"]).stem for p in photos].count(name) > 1]
    assert twice == []


def test_every_finding_has_the_text_the_tool_returns():
    blank = [(mrn, photo["filename"]) for mrn, photos in THE_FINDINGS.items() for photo in photos
             if not photo["image_analysis"].strip()]
    assert blank == []
