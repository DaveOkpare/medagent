"""Each visit's summary is its own, not a copy of an earlier visit's."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_each_visit_tell_its_own_story import AS_ITS_OWN_NOTE_READS, settled

A_COPIED_SUMMARY = "Hanna was seen in clinic with an asthma review."


def a_record(mrn, event_index, summary):
    """One patient, one visit and one conversation quoting that visit."""
    patient = {"mrn_no": mrn,
               "expected_event_timeline": [{"event_index": event_index,
                                            "encounter_summary": summary}]}
    return patient, [{"metadata": {"event_index": event_index}}], \
        {"sessions": [{"segments": [{"details": f'Back then: "{summary}"'}]}]}


def test_a_copied_summary_is_replaced_by_its_own_visits_story():
    patient, encounters, seeds = a_record("PT000681", 3, A_COPIED_SUMMARY)
    assert settled(patient, encounters, seeds)
    written = patient["expected_event_timeline"][0]["encounter_summary"]
    assert written == AS_ITS_OWN_NOTE_READS[("PT000681", 3)]
    assert "peak expiratory flow of 78" in written


def test_the_conversation_quoting_it_follows():
    patient, encounters, seeds = a_record("PT000681", 3, A_COPIED_SUMMARY)
    settled(patient, encounters, seeds)
    assert A_COPIED_SUMMARY not in seeds["sessions"][0]["segments"][0]["details"]


def test_a_visit_nobody_wrote_for_is_left_alone():
    patient, encounters, seeds = a_record("PT999999", 1, A_COPIED_SUMMARY)
    assert settled(patient, encounters, seeds) == {}


def test_every_summary_written_is_distinct_from_every_other():
    assert len(set(AS_ITS_OWN_NOTE_READS.values())) == len(AS_ITS_OWN_NOTE_READS)


def test_every_summary_written_names_the_patient_it_belongs_to():
    first_names = {}
    for name in ("patients.json", "patient_eval.json"):
        for patient in json.loads((ROOT / "src" / "data" / name).read_text()):
            first_names[patient["mrn_no"]] = str(patient["name"]).split()[0]
    for (mrn, _index), summary in AS_ITS_OWN_NOTE_READS.items():
        assert first_names[mrn] in summary, mrn


def test_no_two_cited_visits_of_one_patient_still_share_a_summary():
    """The invariant the pass exists for, read off the corpus."""
    import collections

    for patients_file, seed_file in (("patients.json", "session_seeds.json"),
                                     ("patient_eval.json", "session_seeds_eval.json")):
        seeds = json.loads((ROOT / "src" / "data" / seed_file).read_text())
        for patient in json.loads((ROOT / "src" / "data" / patients_file).read_text()):
            cited = collections.Counter(
                index for session in (seeds.get(patient["mrn_no"]) or {}).get("sessions") or []
                for segment in session["segments"]
                for index in segment.get("linked_emr_event_indices") or [])
            by_summary = collections.Counter(
                str(entry.get("encounter_summary") or "")
                for entry in patient.get("expected_event_timeline") or []
                if cited[entry.get("event_index")] and entry.get("encounter_summary"))
            repeated = [summary for summary, times in by_summary.items() if times > 1]
            assert not repeated, f"{patient['mrn_no']}: {repeated[:1]}"


def test_settling_a_record_twice_changes_nothing_the_second_time():
    patient, encounters, seeds = a_record("PT000024", 7, A_COPIED_SUMMARY)
    assert settled(patient, encounters, seeds)
    assert settled(patient, encounters, seeds) == {}
