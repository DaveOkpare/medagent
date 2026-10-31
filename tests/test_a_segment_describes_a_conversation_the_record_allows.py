"""A segment describes a conversation the record allows.

Covers `let_a_segment_describe_a_conversation_the_record_allows`. Each check reads the record rather
than the roster: the patient's own header, the visit the segment cites, and the three fields a
grading derives.
"""

import json
import pathlib
import re

import pytest

from sampling.add_segment_details import _destination_note
from sampling.conversation import derive_expected_outcome
from sampling.let_a_segment_describe_a_conversation_the_record_allows import (
    A_BRIEF_PHRASE_CORRECTED,
    A_GRADE_CORRECTED,
    A_SEGMENT_REPOINTED,
    the_segment_at,
    the_session_at,
)
from sampling.let_the_brief_say_what_the_segment_holds import (
    THE_DESTINATION_OPENS,
    the_clause_after,
)
from schema.base import (
    AcuityLevel,
    ComorbidityBurden,
    derive_complexity_tier,
    derive_triage_category,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
# What her header says about a body that could have the illness the segment used to name.
SHE_IS_NOT_BREASTFEEDING = "History of prior pregnancy (not currently pregnant or breastfeeding)"


@pytest.fixture(scope="module")
def seeds():
    return json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def records():
    return {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}


@pytest.fixture(scope="module")
def charts():
    return json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))


def the_held_segment(seeds, row):
    return the_segment_at(the_session_at(seeds[row.mrn], row.session), row.segment)


@pytest.mark.parametrize("row", A_SEGMENT_REPOINTED, ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_the_segment_now_names_the_topic_the_record_carries(seeds, row):
    segment = the_held_segment(seeds, row)
    assert segment["specific_condition_name"] == row.instead
    assert segment["category"] == row.category
    assert tuple(segment["linked_emr_event_indices"]) == row.links


@pytest.mark.parametrize("row", A_SEGMENT_REPOINTED, ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_the_new_topic_is_one_a_visit_diagnoses(charts, row):
    """A re-point lands on something the chart actually found, not a likelier-sounding guess."""
    named = [" ".join(d.get("name", "") for d in (v.get("metadata") or {}).get("diagnoses") or [])
             for v in charts[row.mrn]
             if (v.get("metadata") or {}).get("event_index") in row.links]
    assert named, f"{row.mrn} holds no visit {row.links}"
    wanted = row.instead.lower().split()[-1]
    assert any(wanted in one.lower() for one in named), f"{row.instead!r} not in {named}"


@pytest.mark.parametrize("row", A_SEGMENT_REPOINTED, ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_no_brief_in_the_session_still_names_the_old_topic(seeds, row):
    """A sibling brief lists this session's other topics and named it too."""
    sitting = the_session_at(seeds[row.mrn], row.session)
    for one in sitting["segments"]:
        assert row.was not in (one.get("details") or ""), one["segment_id"]
        assert one.get("specific_condition_name") != row.was


def test_the_repointed_patient_has_no_body_for_what_it_used_to_name(records, charts):
    """The reason it moved: her header forbids it and her chart never mentions it."""
    assert records["PT000304"]["pregnancy_status"] == SHE_IS_NOT_BREASTFEEDING
    assert not re.search(r"mastitis|breastfeed|lactat",
                         json.dumps(charts["PT000304"], ensure_ascii=False), re.I)


@pytest.mark.parametrize("row", A_GRADE_CORRECTED, ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_the_grading_is_the_one_the_cited_visit_records(seeds, charts, row):
    segment = the_held_segment(seeds, row)
    assert segment[row.field] == row.instead
    cited = [v for v in charts[row.mrn]
             if (v.get("metadata") or {}).get("event_index") in segment["linked_emr_event_indices"]]
    assert cited, f"{row.mrn} cites no visit"
    assert all((v["metadata"] or {}).get(row.field) == row.instead for v in cited), \
        f"{row.field} disagrees with {[v['metadata'].get(row.field) for v in cited]}"


@pytest.mark.parametrize("row", A_BRIEF_PHRASE_CORRECTED,
                         ids=lambda r: f"{r.mrn}-{r.session}-{r.segment}")
def test_the_brief_no_longer_describes_a_visit_it_does_not_cite(seeds, row):
    details = the_held_segment(seeds, row)["details"]
    assert row.was not in details
    assert row.instead in details


def test_the_brief_describes_a_clinic_visit_because_that_is_what_it_cites(seeds, charts):
    """Her remaining link is an outpatient review, so the brief may not call it an admission."""
    segment = the_held_segment(seeds, A_BRIEF_PHRASE_CORRECTED[0])
    cited = [v for v in charts["PT000070"]
             if v["metadata"]["event_index"] in segment["linked_emr_event_indices"]]
    assert [v["metadata"]["setting"] for v in cited] == ["Outpatient Clinic"]
    assert "admission is behind them" not in segment["details"]


def test_every_touched_segment_holds_the_fields_its_own_grading_derives(seeds, records):
    """The outcome, the triage category and the tier are consequences, never choices."""
    for row in A_SEGMENT_REPOINTED + A_GRADE_CORRECTED:
        segment = the_held_segment(seeds, row)
        patient = records[row.mrn]
        outcome = derive_expected_outcome(segment)
        assert segment["expected_outcome"] == outcome.value
        assert segment["triage_category"] == derive_triage_category(outcome).value
        assert segment["complexity"] == derive_complexity_tier(
            AcuityLevel(segment["acuity"]),
            ComorbidityBurden(patient["baseline_comorbidity_burden"])).value


def test_every_touched_brief_states_the_destination_its_fields_hold(seeds):
    for row in A_SEGMENT_REPOINTED + A_GRADE_CORRECTED:
        segment = the_held_segment(seeds, row)
        details = segment["details"]
        opens = details.index(THE_DESTINATION_OPENS)
        assert details[opens:the_clause_after(details, opens)] == _destination_note(segment)
