"""The stored EMR is what every other stage reads, so it has to be the shape it is declared to be.

Nothing validated `data/emr.json` against `EMRTimelineEvent` until 287 encounters had drifted out of
it -- a model handing a narrative back under `report`, a modality named the way a request card names
it, a flag written as the word `abnormal`. This is the check that would have caught it.
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from schema.EMR import EMRTimelineEvent

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = ("emr.json", "emr_eval.json")


def stored(filename: str):
    """Every encounter in one cohort, with the patient it belongs to."""
    held = json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
    return [(mrn, event) for mrn, events in held.items() for event in events]


@pytest.mark.parametrize("filename", COHORT_FILES)
def test_every_stored_encounter_is_an_emr_timeline_event(filename):
    complaints = []
    for mrn, event in stored(filename):
        try:
            EMRTimelineEvent.model_validate(event)
        except ValidationError as failure:
            first = failure.errors()[0]
            where = ".".join(str(part) for part in first["loc"] if not isinstance(part, int))
            complaints.append(f"{mrn} E{event['metadata'].get('event_index')}: {where} {first['msg']}")
    assert not complaints, f"{len(complaints)} encounters do not validate, e.g. {complaints[:3]}"


@pytest.mark.parametrize("filename", COHORT_FILES)
def test_no_cohort_is_empty(filename):
    """A validation pass over nothing passes; this says there was something to validate."""
    assert stored(filename)
