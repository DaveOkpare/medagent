"""A history is no older than the record's own earlier visits allow.

Covers `let_a_condition_be_as_old_as_the_record_makes_it`: a dyslipidaemia announced as new five
years ago in a record that had already assessed it twice and said so in the same note ("despite
statin therapy"), and a low vision of "many years" in an eye that corrected to 6/6 on pinhole ten
months before.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_condition_be_as_old_as_the_record_makes_it import (
    AS_THE_NOTE_READS, AS_THE_SUMMARY_READS)

THE_CHART = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
THE_ROSTER = json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))


def _the_visit(mrn, event_index):
    for visit in THE_CHART.get(mrn) or []:
        if visit["metadata"]["event_index"] == event_index:
            return visit
    raise AssertionError(f"{mrn} has no visit {event_index}")


def _the_entry(mrn, event_index):
    for patient in THE_ROSTER:
        if patient["mrn_no"] != mrn:
            continue
        for entry in patient.get("expected_event_timeline") or []:
            if entry.get("event_index") == event_index:
                return entry
    raise AssertionError(f"{mrn} has no planned event {event_index}")


def test_no_listed_passage_still_claims_the_history_it_claimed():
    for mrn, rows in AS_THE_NOTE_READS.items():
        for event_index, field, was, instead in rows:
            written = (_the_visit(mrn, event_index)["note"]["note"]).get(field)
            assert isinstance(written, str), f"{mrn} e{event_index} {field}"
            assert instead in written, f"{mrn} e{event_index} {field}"
            assert was not in written, f"{mrn} e{event_index} {field}"


def test_no_listed_summary_still_claims_it_either():
    for mrn, rows in AS_THE_SUMMARY_READS.items():
        for event_index, was, instead in rows:
            entry = _the_entry(mrn, event_index)
            stated = entry["encounter_summary"] + " ".join(
                said for stated_list in (entry.get("key_highlights") or {}).values()
                for said in stated_list or [] if isinstance(said, str))
            assert was not in stated, f"{mrn} e{event_index}"


def test_a_statin_is_not_newly_added_where_the_same_note_says_despite_it():
    """The visit announcing the dyslipidaemia reads "despite statin therapy" two sentences on."""
    visit = _the_visit("PT000093", 5)
    written = " ".join(str(value) for value in visit["note"]["note"].values())
    assert "despite statin" in written
    assert "newly added" not in written


def test_the_dyslipidaemia_is_already_assessed_before_the_visit_that_states_it():
    """The premise: two earlier visits assess it, which is why the fifth is a review."""
    earlier = " ".join(str(value) for index in (2, 4)
                       for value in _the_visit("PT000093", index)["note"]["note"].values())
    assert "yslipidaemi" in earlier
    assert "statin" in earlier


def test_no_eye_note_calls_the_low_vision_long_standing():
    """A pinhole lifted her acuity to 6/6 ten months before the first low-vision visit."""
    for event_index in (15, 17):
        written = " ".join(str(value) for value
                           in _the_visit("PT000184", event_index)["note"]["note"].values())
        assert not re.search(r"long[‑‐-]?standing|for many years", written, re.I), \
            event_index
        assert "nystagmus" not in written, event_index


def test_the_refraction_that_corrected_to_six_sixths_is_still_on_file():
    """The visit the comparison now names, which is what makes the duration claim impossible."""
    written = " ".join(str(value) for value in _the_visit("PT000184", 9)["note"]["note"].values())
    assert "6/18" in written and "6/6 OU with pinhole" in written


def test_the_comparison_names_a_visit_the_record_holds():
    assessment = _the_visit("PT000184", 15)["note"]["note"]["assessment"]
    assert "refraction ten months ago" in assessment
    assert "two years ago" not in assessment


# --- a newborn with a history

def test_a_two_day_old_has_no_previous_episode_to_compare_with():
    """Her two visits are a day apart, so neither can look back on the other."""
    for event_index in (1, 2):
        written = " ".join(str(value) for value
                           in _the_visit("PT000064", event_index)["note"]["note"].values())
        assert "at the same visit" not in written, event_index
        assert "previous episode" not in written, event_index


def test_a_drug_course_is_no_longer_than_the_infant_has_lived():
    written = _the_visit("PT000064", 2)["note"]["note"]["subjective"]
    assert "began three days after" not in written
    assert "within a day of starting" in written


def test_the_two_visits_really_are_a_day_apart():
    """The premise: the chart dates them to the first and second days of her life."""
    offsets = {visit["metadata"]["event_index"]: visit["metadata"]["date_offset"]
               for visit in THE_CHART["PT000064"]}
    assert offsets[1] == "-151 days"
    assert offsets[2] == "-5 months"


# --- an admission nobody was admitted to

def test_no_summary_cites_an_admission_the_record_does_not_hold():
    record = json.dumps(THE_CHART["PT000298"], ensure_ascii=False)
    assert "tuberculo" not in record.lower()
    for patient in THE_ROSTER:
        if patient["mrn_no"] != "PT000298":
            continue
        planned = json.dumps(patient["expected_event_timeline"], ensure_ascii=False)
        assert "tuberculous lymphadenitis" not in planned


# --- two years of trying to conceive, in a couple whose child is two

def test_the_infertility_is_secondary_and_dated_from_the_contraception():
    visit = _the_visit("PT000487", 8)
    written = " ".join(str(value) for value in visit["note"]["note"].values())
    assert "Secondary infertility" in written
    assert "unprotected intercourse for approximately two years" not in written


def test_no_vasectomy_is_arranged_while_the_couple_are_being_evaluated():
    written = " ".join(str(value) for value in _the_visit("PT000487", 9)["note"]["note"].values())
    assert "vasectomy service arranged" not in written
    assert "Permanent methods deferred" in written


def test_a_mans_infertility_examination_records_no_female_findings():
    written = " ".join(str(value) for value in _the_visit("PT000487", 8)["note"]["note"].values())
    assert "galactorrhoea" not in written
    assert "hirsutism" not in written
    assert "External genital examination normal" in written


def test_the_child_the_record_holds_is_what_makes_it_secondary():
    """The premise: the family-planning visits put their last child two years back."""
    written = " ".join(str(value) for value in _the_visit("PT000487", 9)["note"]["note"].values())
    assert "last child was born two years ago" in written
