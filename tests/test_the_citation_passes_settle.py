"""The passes that move citations agree with each other rather than taking turns.

Two of them used to oscillate. `let_the_segment_cite_a_visit_about_its_own_topic` handed a
conversation the visit the whole record already revolved around, and `let_the_chat_cite_the_visit_it
_is_about` took it straight back off; `let_the_presentation_and_its_plan_stand_where_they_belong`
stripped the admission a severe presentation rested on, and the other put it back. Either way the
corpus never settled and whichever pass ran last decided what the data said.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "viz"))

import clinical_rules as viewer_rules
from sampling.let_the_presentation_and_its_plan_stand_where_they_belong import (
    A_CHAT_FROM_THE_WARD_IS_AFTER_ARRIVAL, the_admission_it_produced)
from sampling.let_the_segment_cite_a_visit_about_its_own_topic import IT_IS_ALREADY_THE_TOPIC_AT

DATA_DIR = ROOT / "src" / "data"
COHORTS = (("patients.json", "emr.json", "session_seeds.json"),
           ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))


def _load(name: str):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cohorts():
    return [tuple(_load(name) for name in files) for files in COHORTS]


def test_the_topic_pass_stops_below_the_fixation_threshold():
    """The guard is one conversation below the count the viewer calls a fixation."""
    assert IT_IS_ALREADY_THE_TOPIC_AT == viewer_rules.ENCOUNTER_OVERLINK_SEGMENTS - 1


def test_no_visit_is_the_topic_of_the_whole_record(cohorts):
    """No visit is read by as many conversations as the viewer calls a fixation."""
    for patients, emr, seeds in cohorts:
        for patient in patients:
            mrn = patient["mrn_no"]
            reading = {}
            for session in (seeds.get(mrn) or {}).get("sessions") or ():
                for segment in session.get("segments") or ():
                    for index in set(segment.get("linked_emr_event_indices") or ()):
                        reading[index] = reading.get(index, 0) + 1
            over = {index: how_many for index, how_many in reading.items()
                    if how_many >= viewer_rules.ENCOUNTER_OVERLINK_SEGMENTS}
            assert not over, f"{mrn}: {over}"


def test_a_conversation_on_the_arrival_day_keeps_its_admission(cohorts):
    """A chat dated on the arrival day is the one that brought the patient in, not a ward chat."""
    assert A_CHAT_FROM_THE_WARD_IS_AFTER_ARRIVAL == 0.0
    for _, emr, seeds in cohorts:
        for mrn, encounters in emr.items():
            for session in (seeds.get(mrn) or {}).get("sessions") or ():
                for segment in session.get("segments") or ():
                    assert not the_admission_it_produced(session, segment, encounters), \
                        f"{mrn} {session['session_id']} {segment['segment_id']}"
