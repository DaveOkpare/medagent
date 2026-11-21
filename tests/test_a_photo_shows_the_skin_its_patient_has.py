"""A photo of sun-exposed skin shows the skin its patient has.

Covers `let_a_photo_show_the_skin_its_patient_has`: the pale-skin finding is rewritten for the skin tone it is
given and keeps the template's view, extent and negatives, a finding that names no pallor is unchanged, the
albinism patient's finding stands, and neither the JSON nor its flat mirror still describes the four patients'
skin as pale or freckled.
"""

from pathlib import Path

import pytest

from data.corpus_files import read
from sampling.let_a_photo_show_the_skin_its_patient_has import (
    THE_SKIN_A_PHOTO_SHOWS,
    finding_for_skin,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
THE_TEMPLATE = (
    "The image is a close view. Photo shows uniformly pale skin throughout the frame with a moderately inflamed "
    "area of redness on the shin where the skin is sun-exposed. The reddened skin is pink and rough to look at, "
    "with a dry, weathered surface and scattered freckling. The affected area covers most of the exposed surface "
    "in frame. It blends gradually into skin that is pale but smoother, with no sharp boundary. No open sore.")


def test_the_pale_finding_is_written_for_the_skin_given():
    settled = finding_for_skin(THE_TEMPLATE, "dark brown")
    assert "uniformly dark brown skin" in settled and "skin that is dark brown but smoother" in settled
    assert "moderately inflamed darkened area on the shin" in settled
    for word in ("pale", "reddened", "pink", "freckling", "redness"):
        assert word not in settled


def test_the_views_the_extent_and_the_negatives_are_the_templates_own():
    settled = finding_for_skin(THE_TEMPLATE, "brown")
    for kept in ("The image is a close view.", "covers most of the exposed surface in frame", "No open sore."):
        assert kept in settled


def test_a_finding_that_names_no_pallor_is_unchanged():
    assert finding_for_skin("Photo shows a raised lump on the arm.", "brown") == "Photo shows a raised lump on the arm."


def test_a_second_rewrite_changes_nothing():
    once = finding_for_skin(THE_TEMPLATE, "brown")
    assert finding_for_skin(once, "brown") == once


@pytest.mark.parametrize("mrn, filename", sorted(THE_SKIN_A_PHOTO_SHOWS))
def test_the_json_and_the_flat_mirror_agree_and_no_longer_say_pale(mrn, filename):
    photo = next(one for one in read(DATA_DIR / "media_findings.json")[mrn] if one["filename"] == filename)
    mirror = (DATA_DIR / "media_findings" / mrn / Path(filename).with_suffix(".txt")).read_text(encoding="utf-8")
    assert mirror == photo["image_analysis"]
    assert "pale" not in photo["image_analysis"] and "freckl" not in photo["image_analysis"]


def test_the_albinism_patients_finding_keeps_its_pale_skin():
    photo = next(one for one in read(DATA_DIR / "media_findings.json")["PT000459"]
                 if "uniformly pale skin" in one["image_analysis"])
    assert "freckling" in photo["image_analysis"]
