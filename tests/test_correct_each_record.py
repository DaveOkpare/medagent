"""The plumbing every per-record pass of the 2026-11-21 sweep runs through.

Covers `correct_each_record`.
"""

import json
from pathlib import Path

from data.corpus_files import read
from sampling.correct_each_record import (
    COHORT_FILES, as_the_corpus_spells_it, correct_each_record, rewritten_by_hand, rewritten_throughout,
    tallied, the_timeline_entry)


def _corpus(directory: Path):
    """A one-patient corpus per cohort, written where `correct_each_record` reads."""
    for cohort, (patients_file, charts_file) in COHORT_FILES.items():
        mrn = "PT1" if cohort == "train" else "EV1"
        (directory / patients_file).write_text(json.dumps([{"mrn_no": mrn, "expected_event_timeline": [
            {"event_index": 1, "encounter_summary": "old"}]}]))
        (directory / charts_file).write_text(json.dumps({mrn: [{"metadata": {"mrn_no": mrn, "event_index": 1},
                                                                 "note": {"note": {"plan": "old"}}}]}))


def _rename(patient, visits):
    changed = sum(rewritten_throughout(visit, lambda text: text.replace("old", "new")) for visit in visits)
    return {"passages renamed": changed}


def test_tallied_adds_tallies_and_drops_the_empty_ones():
    assert tallied({"a": 1, "b": 0}, {"a": 2}) == {"a": 3}
    assert tallied() == {}


def test_a_correction_is_applied_to_each_cohort_and_written(tmp_path):
    _corpus(tmp_path)
    report = correct_each_record(_rename, False, data_dir=tmp_path)
    assert report == {"train": {"passages renamed": 1}, "eval": {"passages renamed": 1}}
    assert read(tmp_path / "emr.json")["PT1"][0]["note"]["note"]["plan"] == "new"
    assert correct_each_record(_rename, False, data_dir=tmp_path) == {"train": {}, "eval": {}}


def test_a_dry_run_reports_and_writes_nothing(tmp_path):
    _corpus(tmp_path)
    assert correct_each_record(_rename, True, data_dir=tmp_path)["train"] == {"passages renamed": 1}
    assert read(tmp_path / "emr.json")["PT1"][0]["note"]["note"]["plan"] == "old"


def test_rewritten_throughout_skips_the_keys_it_is_told_to():
    holder = {"lab_results": [{"name": "old"}], "note": ["old", {"deep": "old"}], "n": 3}
    assert rewritten_throughout(holder, lambda text: text.replace("old", "new")) == 2
    assert holder["lab_results"] == [{"name": "old"}] and holder["note"] == ["new", {"deep": "new"}]


def test_the_timeline_entry_is_found_by_event_index():
    patient = {"expected_event_timeline": [{"event_index": 1}, {"event_index": 2, "x": 1}]}
    assert the_timeline_entry(patient, {"metadata": {"event_index": 2}}) == {"event_index": 2, "x": 1}
    assert the_timeline_entry(patient, {"metadata": {"event_index": 3}}) is None


def test_a_hand_row_rewrites_only_its_own_visit_and_optionally_the_timeline():
    patient = {"expected_event_timeline": [{"event_index": 1, "encounter_summary": "a 9 mg dose"}]}
    visit = {"metadata": {"mrn_no": "X", "event_index": 1}, "note": {"note": {"plan": "give 9 mg"}}}
    rows = (("X", 1, "9 mg", "10 mg"), ("Y", 1, "give", "never"))
    assert rewritten_by_hand(patient, visit, rows) == 1
    assert patient["expected_event_timeline"][0]["encounter_summary"] == "a 9 mg dose"
    assert rewritten_by_hand(patient, {**visit, "note": {"note": {"plan": "give 9 mg"}}}, rows, True) == 2
    assert patient["expected_event_timeline"][0]["encounter_summary"] == "a 10 mg dose"


def test_a_sentence_matches_whatever_space_and_hyphen_the_corpus_wrote():
    assert as_the_corpus_spells_it("9 mg de-escalated").search("9 mg de‑escalated")
