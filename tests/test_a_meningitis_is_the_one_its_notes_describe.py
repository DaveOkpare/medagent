"""A meningitis is the one its own notes describe.

Covers `let_a_meningitis_be_the_one_its_notes_describe`. The checks read each record -- its
diagnosis, its ceftriaxone order, its own prose -- rather than the roster, so a record that drifts
back into an epidemic fails here whichever field it drifts in.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_meningitis_be_the_one_its_notes_describe import (
    AS_THE_NOTE_READS,
    A_SEGMENT_READ_AS_SPORADIC,
    A_VISIT_READ_AS_SPORADIC,
    SPORADIC,
    WHERE_A_SPORADIC_CASE_IS_DISCUSSED,
    WHERE_THE_DIAGNOSES_ARE_LISTED,
    WHERE_THE_PLAN_SUMS_IT_UP,
    the_ceftriaxone_in,
    the_dose_as_written,
    the_entry_at,
    the_meningitis_diagnosed,
    the_note_read_as_sporadic,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
# An epidemic, a cluster, a season or a campaign, but not the "non-epidemic" in the condition name.
AN_EPIDEMIC = re.compile(
    r"(?<!non-)(?<!non‑)epidemic|dry.season meningitis|vaccination campaign|"
    r"cluster of meningitis|meningitis cluster|meningitis.belt", re.I)
A_SPORADIC_DIAGNOSIS = re.compile(r"sporadic", re.I)
# What a single case calls for instead of a campaign.
CHEMOPROPHYLAXIS = re.compile(r"chemoprophylaxis|prophylactic antibiotic|rifampicin", re.I)


@pytest.fixture(scope="module")
def charts():
    both = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return both


@pytest.fixture(scope="module")
def records():
    both = {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    both.update({one["mrn_no"]: one
                 for one in json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))})
    return both


@pytest.fixture(scope="module")
def seeds():
    both = json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "session_seeds_eval.json").read_text(encoding="utf-8")))
    return both


def the_segments_citing(seeds, mrn, at):
    for sitting in seeds.get(mrn, {}).get("sessions", []):
        for segment in sitting.get("segments", []):
            if at in (segment.get("linked_emr_event_indices") or []):
                yield sitting, segment


@pytest.mark.parametrize(("mrn", "at"), A_VISIT_READ_AS_SPORADIC, ids=lambda one: str(one))
def test_the_visit_points_at_the_sporadic_condition(charts, records, mrn, at):
    visit = the_visit_at(charts[mrn], at)
    assert visit["metadata"]["linked_condition"] == SPORADIC
    assert the_entry_at(records[mrn], at)["linked_condition"] == SPORADIC


@pytest.mark.parametrize(("mrn", "at"), A_VISIT_READ_AS_SPORADIC, ids=lambda one: str(one))
def test_the_summary_restates_its_own_diagnosis_and_order(charts, records, mrn, at):
    """Not the template's diagnosis and not the template's hundred milligrams per kilogram."""
    visit = the_visit_at(charts[mrn], at)
    summary = the_entry_at(records[mrn], at)[WHERE_THE_PLAN_SUMS_IT_UP]
    assert f"Diagnosed with {the_meningitis_diagnosed(visit)};" in summary
    assert the_dose_as_written(the_ceftriaxone_in(visit)) in summary
    assert "100 mg/kg" not in summary
    assert CHEMOPROPHYLAXIS.search(summary)


@pytest.mark.parametrize(("mrn", "at"), A_VISIT_READ_AS_SPORADIC, ids=lambda one: str(one))
def test_the_highlight_names_the_diagnosis_the_visit_carries(charts, records, mrn, at):
    diagnosis = the_meningitis_diagnosed(the_visit_at(charts[mrn], at))
    highlights = ((the_entry_at(records[mrn], at).get("key_highlights") or {})
                  .get(WHERE_THE_DIAGNOSES_ARE_LISTED) or [])
    naming = [one for one in highlights if "meningitis" in str(one).lower()]
    assert naming, f"{mrn} E{at} has no meningitis highlight"
    assert all(one == diagnosis for one in naming), naming


@pytest.mark.parametrize(("mrn", "at"), A_VISIT_READ_AS_SPORADIC, ids=lambda one: str(one))
def test_no_epidemic_is_left_anywhere_the_record_states_it(charts, records, seeds, mrn, at):
    """The visit, its note, its planned event, and every segment and brief that cites it."""
    visit = the_visit_at(charts[mrn], at)
    assert not AN_EPIDEMIC.search(json.dumps(visit, ensure_ascii=False))
    assert not AN_EPIDEMIC.search(json.dumps(the_entry_at(records[mrn], at), ensure_ascii=False))
    for _, segment in the_segments_citing(seeds, mrn, at):
        for field in ("specific_condition_name", "category", "details"):
            assert not AN_EPIDEMIC.search(str(segment.get(field) or "")), \
                f"{mrn} {segment['segment_id']} [{field}]"


@pytest.mark.parametrize(("mrn", "at"), A_VISIT_READ_AS_SPORADIC, ids=lambda one: str(one))
def test_the_diagnosis_was_sporadic_all_along(charts, mrn, at):
    """Which is why the epidemic was the side that moved."""
    assert A_SPORADIC_DIAGNOSIS.search(the_meningitis_diagnosed(the_visit_at(charts[mrn], at)))


@pytest.mark.parametrize("row", A_SEGMENT_READ_AS_SPORADIC,
                         ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_the_epidemic_segments_take_the_sporadic_condition(seeds, row):
    sitting = next(one for one in seeds[row.mrn]["sessions"]
                   if one["session_id"] == row.session)
    segment = next(one for one in sitting["segments"] if one["segment_id"] == row.segment)
    assert segment["specific_condition_name"] == SPORADIC
    assert segment["category"] == WHERE_A_SPORADIC_CASE_IS_DISCUSSED


def test_the_epidemic_catalog_entries_keep_their_other_instances(seeds):
    """Converting four segments must not empty a condition the benchmark scores on."""
    held = {}
    for record in seeds.values():
        for sitting in record.get("sessions", []):
            for segment in sitting.get("segments", []):
                name = segment.get("specific_condition_name") or ""
                if AN_EPIDEMIC.search(name) and "mening" in name.lower():
                    held[name] = held.get(name, 0) + 1
    assert held.get("Meningococcal meningitis (meningitis-belt epidemic)", 0) >= 1
    assert held.get("Cerebrospinal meningitis cluster", 0) >= 1


def test_the_infant_summary_describes_an_infant(records):
    """A six-week-old does not report a severe headache; his own note says what he has."""
    summary = the_entry_at(records["EV000087"], 2)[WHERE_THE_PLAN_SUMS_IT_UP]
    assert "severe headache" not in summary
    assert "poor feeding" in summary


def test_the_pass_settles(charts):
    for row in AS_THE_NOTE_READS:
        assert not the_note_read_as_sporadic(the_visit_at(charts[row.mrn], row.at), row)


def test_a_new_reading_is_not_hidden_inside_the_old_one():
    for row in AS_THE_NOTE_READS:
        assert row.instead not in row.was
        assert row.was not in row.instead


def test_the_dry_season_setting_is_left_where_it_is_not_an_epidemic(charts):
    """The meningitis belt has a season whether or not an outbreak is running."""
    assessment = the_visit_at(charts["EV000137"], 5)["note"]["note"]["assessment"]
    assert "dry‑season setting" in assessment or "dry-season setting" in assessment
