"""Every attached image carries a type and a name that says which segment it belongs to.

Covers `let_every_attached_image_be_named_for_its_segment`, and carries the audit itself: in
neither cohort does an attachment omit a field the rest of them carry, carry a filename that is not
built from its own record, session and segment, or share a filename with another attachment.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_every_attached_image_be_named_for_its_segment import (
    AS_THE_MEDIA_IS_NAMED, SEED_FILES, THE_KEYS_AN_ATTACHMENT_CARRIES, WHAT_A_JPG_IS,
    WHERE_THE_MEDIA_IS, named, the_segment_at)

THE_SEEDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
             for cohort, filename in SEED_FILES.items()}
PILOT_EXTRACT = "eval_pilot_40_sessions.json"
AN_ATTACHMENT_WORTH_TRUSTING = {"train": 100, "eval": 10}
A_HOUSE_NAME = re.compile(r"(PT|EV)\d{6}_S_\d{3}_SEG_\d{2}\.jpg")


def the_attachments_of(cohort):
    """Every attachment of one cohort, with the segment it hangs on."""
    for mrn, seed in THE_SEEDS[cohort].items():
        for session in seed.get("sessions") or []:
            for segment in session.get("segments") or []:
                for item in segment.get(WHERE_THE_MEDIA_IS) or []:
                    yield mrn, session.get("session_id"), segment.get("segment_id"), item


def the_name_for(mrn, session, segment):
    """The filename a segment's own identifiers give its attachment."""
    return f"{mrn}_{str(session).replace('-', '_')}_{str(segment).replace('-', '_')}.jpg"


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_the_audit_reads_the_attachments_rather_than_finding_none(cohort):
    assert len(list(the_attachments_of(cohort))) >= AN_ATTACHMENT_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_every_attachment_carries_the_fields_the_rest_carry(cohort):
    short = [(mrn, item.get("filename"), sorted(item))
             for mrn, _, _, item in the_attachments_of(cohort)
             if set(item) != set(THE_KEYS_AN_ATTACHMENT_CARRIES)]
    assert short == []


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_every_attachment_is_named_for_the_segment_it_hangs_on(cohort):
    astray = [(mrn, session, segment, item.get("filename"))
              for mrn, session, segment, item in the_attachments_of(cohort)
              if item.get("filename") != the_name_for(mrn, session, segment)]
    assert astray == []


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_every_attachment_is_typed_as_what_its_extension_says(cohort):
    mistyped = [(mrn, item.get("filename"), item.get("media_type"))
                for mrn, _, _, item in the_attachments_of(cohort)
                if item.get("media_type") != WHAT_A_JPG_IS]
    assert mistyped == []


def test_no_two_attachments_share_a_filename():
    names = [item.get("filename") for cohort in THE_SEEDS
             for _, _, _, item in the_attachments_of(cohort)]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_every_name_is_the_shape_the_pilot_extract_uses(cohort):
    assert all(A_HOUSE_NAME.fullmatch(item.get("filename") or "")
               for _, _, _, item in the_attachments_of(cohort))


def test_the_pilot_extract_names_its_attachments_the_same_way():
    """The pilot is where the house shape is read off, so it has to keep using it."""
    held = json.loads((DATA_DIR / PILOT_EXTRACT).read_text(encoding="utf-8"))
    found = []

    def walk(carried):
        if isinstance(carried, dict):
            if "filename" in carried:
                found.append(carried)
            for value in carried.values():
                walk(value)
        elif isinstance(carried, list):
            for value in carried:
                walk(value)

    walk(held)
    assert found
    assert all(set(item) == set(THE_KEYS_AN_ATTACHMENT_CARRIES) for item in found)
    assert all(A_HOUSE_NAME.fullmatch(item["filename"]) for item in found)


@pytest.mark.parametrize("cohort", sorted(AS_THE_MEDIA_IS_NAMED))
def test_every_measured_attachment_already_names_its_segment(cohort):
    seeds = THE_SEEDS[cohort]
    assert all(named(the_segment_at(seeds[row.mrn], row.session, row.segment), row) is False
               for row in AS_THE_MEDIA_IS_NAMED[cohort])


def test_every_measured_row_is_named_for_the_segment_it_pins():
    astray = [row for cohort in AS_THE_MEDIA_IS_NAMED for row in AS_THE_MEDIA_IS_NAMED[cohort]
              if row.instead != the_name_for(row.mrn, row.session, row.segment)]
    assert astray == []


def test_an_attachment_is_named_once_and_then_left_alone():
    row = AS_THE_MEDIA_IS_NAMED["train"][0]
    segment = {WHERE_THE_MEDIA_IS: [{"filename": row.was,
                                     "patient_facing_description": "a photo of the rash"}]}
    assert named(segment, row) is True
    item = segment[WHERE_THE_MEDIA_IS][0]
    assert item == {"filename": row.instead, "media_type": WHAT_A_JPG_IS,
                    "patient_facing_description": "a photo of the rash"}
    assert list(item) == list(THE_KEYS_AN_ATTACHMENT_CARRIES)
    assert named(segment, row) is False


def test_a_segment_attaching_something_else_is_refused():
    row = AS_THE_MEDIA_IS_NAMED["train"][0]
    segment = {WHERE_THE_MEDIA_IS: [{"filename": "other.jpg",
                                     "patient_facing_description": "a photo"}]}
    with pytest.raises(ValueError, match="not"):
        named(segment, row)


def test_a_segment_attaching_nothing_is_refused():
    row = AS_THE_MEDIA_IS_NAMED["train"][0]
    with pytest.raises(ValueError, match="attaches"):
        named({}, row)


def test_a_segment_is_found_by_the_session_and_segment_it_is_numbered_with():
    seed = {"sessions": [{"session_id": "S-001", "segments": [{"segment_id": "SEG-01"}]},
                         {"session_id": "S-002", "segments": [{"segment_id": "SEG-01"}]}]}
    assert the_segment_at(seed, "S-002", "SEG-01") is seed["sessions"][1]["segments"][0]
    assert the_segment_at(seed, "S-003", "SEG-01") is None
    assert the_segment_at({}, "S-001", "SEG-01") is None
