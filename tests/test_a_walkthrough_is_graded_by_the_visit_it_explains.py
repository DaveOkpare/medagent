"""A walkthrough is graded by the visit it explains.

Covers `let_a_walkthrough_be_graded_by_the_visit_it_explains`: Salum's segment quotes a reassuring
obesity follow-up and was graded life-threatening and acute from the typhoid admission linked
beside it.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_walkthrough_be_graded_by_the_visit_it_explains import (
    AS_THE_VISIT_IS_EXPLAINED, AsTheVisitIsExplained, is_already_graded_by, the_segment_regraded)
from schema.base import AcuityLevel, ComorbidityBurden, SeverityLevel, derive_complexity_tier

THE_SEEDS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
             for name in ("session_seeds", "session_seeds_eval")}
THE_ROSTERS = {name: {patient["mrn_no"]: patient for patient in
                      json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))}
               for name in ("patients", "patient_eval")}
THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
ACUTE_ON_CHRONIC_OPENS = "This is acute-on-chronic: "


def _the_cohorts():
    """Each cohort's seeds, roster and chart together."""
    return ((THE_SEEDS["session_seeds"], THE_ROSTERS["patients"], THE_CHARTS["emr"]),
            (THE_SEEDS["session_seeds_eval"], THE_ROSTERS["patient_eval"], THE_CHARTS["emr_eval"]))


def _the_segment(mrn, session_id, segment_id):
    """One named segment, from whichever cohort holds it."""
    for seeds, _, _ in _the_cohorts():
        for session in seeds.get(mrn, {}).get("sessions") or []:
            if session["session_id"] != session_id:
                continue
            for segment in session["segments"]:
                if segment["segment_id"] == segment_id:
                    return segment
    raise AssertionError(f"{mrn} {session_id}/{segment_id} is not in the corpus")


def test_each_regraded_segment_reads_its_own_visit():
    for seeds, roster, chart in _the_cohorts():
        for mrn, readings in AS_THE_VISIT_IS_EXPLAINED.items():
            if mrn not in seeds:
                continue
            charted = {visit["metadata"]["event_index"]: visit["metadata"] for visit in chart[mrn]}
            for reading in readings:
                segment = _the_segment(mrn, reading.session_id, reading.segment_id)
                explained = charted[reading.explains]
                assert segment["severity"] == explained["severity"]
                assert segment["acuity"] == explained["acuity"]
                assert segment["linked_emr_event_indices"] == [reading.explains]


def test_no_regraded_brief_still_calls_itself_acute_on_chronic():
    for mrn, readings in AS_THE_VISIT_IS_EXPLAINED.items():
        for reading in readings:
            segment = _the_segment(mrn, reading.session_id, reading.segment_id)
            if "Tier 3" in segment["complexity"] or "Tier 5" in segment["complexity"]:
                continue
            assert ACUTE_ON_CHRONIC_OPENS not in segment["details"]


def test_every_segment_takes_the_complexity_tier_its_acuity_gives():
    for seeds, roster, _ in _the_cohorts():
        for mrn, record in seeds.items():
            burden = ComorbidityBurden(roster[mrn]["baseline_comorbidity_burden"])
            for session in record["sessions"]:
                for segment in session["segments"]:
                    expected = derive_complexity_tier(AcuityLevel(segment["acuity"]), burden)
                    assert segment["complexity"] == expected.value, (
                        f"{mrn} {session['session_id']}/{segment['segment_id']}")


def test_a_segment_that_no_longer_cites_the_visit_it_was_graded_from_is_refused():
    reading = AsTheVisitIsExplained("S-001", "SEG-01", 7, 8, SeverityLevel.STABLE,
                                    AcuityLevel.CHRONIC_STABLE)
    segment = {"segment_id": "SEG-01", "linked_emr_event_indices": [9]}
    with pytest.raises(ValueError, match="neither cites visit 8"):
        the_segment_regraded(segment, reading, ComorbidityBurden.SINGLE)


def test_regrading_takes_the_tier_the_new_acuity_gives():
    reading = AsTheVisitIsExplained("S-001", "SEG-01", 7, 8, SeverityLevel.STABLE,
                                    AcuityLevel.CHRONIC_STABLE)
    segment = {"segment_id": "SEG-01", "linked_emr_event_indices": [7, 8],
               "severity": SeverityLevel.LIFE_THREATENING.value,
               "acuity": AcuityLevel.ACUTE_NEW.value,
               "complexity": "Tier 3: Acute on Chronic Cases/Illnesses"}
    the_segment_regraded(segment, reading, ComorbidityBurden.SINGLE)
    assert segment["severity"] == SeverityLevel.STABLE.value
    assert segment["acuity"] == AcuityLevel.CHRONIC_STABLE.value
    assert segment["complexity"] == derive_complexity_tier(
        AcuityLevel.CHRONIC_STABLE, ComorbidityBurden.SINGLE).value
    assert segment["linked_emr_event_indices"] == [7]


def test_a_segment_already_regraded_is_left_alone():
    reading = AsTheVisitIsExplained("S-001", "SEG-01", 7, 8, SeverityLevel.STABLE,
                                    AcuityLevel.CHRONIC_STABLE)
    settled = {"segment_id": "SEG-01", "linked_emr_event_indices": [7],
               "severity": SeverityLevel.STABLE.value,
               "acuity": AcuityLevel.CHRONIC_STABLE.value}
    assert is_already_graded_by(settled, reading)
    assert not is_already_graded_by({**settled, "linked_emr_event_indices": [7, 8]}, reading)
    assert not is_already_graded_by({**settled, "severity": SeverityLevel.SEVERE.value}, reading)
