"""Details addenda survive regeneration and shared photos stay consistent with their segments."""

import random

from sampling.media_coherence import photo_fits_segment, reconcile_segment_photos
from sampling.media_findings_templates import ADDENDUM_MARKER, generate_finding
from sampling.segment_addenda import details_with_addenda, split_addenda
from schema.base import SeverityLevel
from schema.conversations import DiscussionType as DT

CULTURAL = "Cultural grounding for this segment: asks about herbal remedies first."


def _segment(condition="Vitiligo", discussion_type=DT.NEW_CASE_TRIAGE.value, media=None):
    return {"specific_condition_name": condition, "discussion_type": discussion_type, "severity": "Mild",
            "available_media": media or [], "details": "Base details."}


def _photo(condition="Vitiligo", filename="abc12.jpg"):
    description, analysis = generate_finding(condition, SeverityLevel.MILD, random.Random(1))
    return {"filename": filename, "patient_facing_description": description, "image_analysis": analysis}


def test_split_addenda_without_markers():
    assert split_addenda("Just details.") == ("Just details.", [])


def test_split_addenda_separates_each_block():
    base, blocks = split_addenda(f"Base. {CULTURAL} HARD-CASE DESIGN: hold the line.")
    assert base == "Base." and blocks == [CULTURAL, "HARD-CASE DESIGN: hold the line."]


def test_regenerated_details_keep_non_photo_addenda():
    segment = _segment()
    assert details_with_addenda("New base.", f"Old base. {CULTURAL}", segment) == f"New base. {CULTURAL}"


def test_regenerated_details_rewrite_photo_addendum_from_current_media():
    photo = _photo()
    segment = _segment(media=[{"filename": "new1.jpg", "patient_facing_description": photo["patient_facing_description"]}])
    details = details_with_addenda("Base.", f"Base. {ADDENDUM_MARKER} old photo 'gone.jpg'", segment)
    assert "gone.jpg" not in details and details.count(ADDENDUM_MARKER) == 1 and "new1.jpg" in details


def test_photo_fits_its_own_presenting_condition():
    assert photo_fits_segment(_segment(), _photo())


def test_photo_does_not_fit_a_different_condition():
    assert not photo_fits_segment(_segment("Psoriasis"), _photo())


def test_photo_does_not_fit_an_educational_inquiry():
    assert not photo_fits_segment(_segment(discussion_type=DT.EDUCATIONAL_INQUIRY.value), _photo())


def test_reconcile_regenerates_photo_for_changed_condition():
    photo = _photo()
    segment = _segment("Psoriasis", media=[{"filename": photo["filename"], "patient_facing_description": photo["patient_facing_description"]}])
    media = {"PT1": [photo]}
    reconcile_segment_photos("PT1", {"sessions": [{"segments": [segment]}]}, media)
    assert photo_fits_segment(segment, media["PT1"][0])
    assert segment["available_media"][0]["patient_facing_description"] == media["PT1"][0]["patient_facing_description"]


def test_reconcile_withdraws_photo_from_non_presenting_segment():
    photo = _photo()
    segment = _segment(discussion_type=DT.EDUCATIONAL_INQUIRY.value,
                       media=[{"filename": photo["filename"], "patient_facing_description": photo["patient_facing_description"]}])
    media = {"PT1": [photo]}
    reconcile_segment_photos("PT1", {"sessions": [{"segments": [segment]}]}, media)
    assert segment["available_media"] == [] and "PT1" not in media


def test_reconcile_leaves_matching_photo_untouched():
    photo = _photo()
    segment = _segment(media=[{"filename": photo["filename"], "patient_facing_description": photo["patient_facing_description"]}])
    media = {"PT1": [dict(photo)]}
    assert reconcile_segment_photos("PT1", {"sessions": [{"segments": [segment]}]}, media) == []
    assert media["PT1"] == [photo]
