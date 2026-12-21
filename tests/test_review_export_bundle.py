"""The patient bundle builders, on small dicts; no corpus file is read."""

import pytest
from review_export.bundle import (
    PatientSource,
    built_bundle,
    built_encounter,
    index_document,
    index_row,
    joined_photos,
    ordered_encounters,
    selected_brief,
)
from review_export.offsets import offset_days
from review_export.rubrics import (
    normalised_criterion,
    normalised_rubric,
    patients_in_rubric_keys,
    segment_key,
    split_segment_key,
)

CRITERION = {"id": "SG-AI-O002", "title": "T", "category": "c", "match_criteria": "m", "weight": 5,
             "phase": "opening", "when": "", "source": "GEN-AI-1"}


def make_source(**overrides) -> PatientSource:
    fields = {
        "patient": {"mrn_no": "PT1", "name": "Ada", "age": "34", "sex": "F", "nationality": "Kenyan",
                    "tier": "Tier 1", "expected_event_timeline": [{"event_index": 1}]},
        "encounters": [{"metadata": {"event_index": 2, "date_offset": "-1 month"}, "vitals": {}},
                       {"metadata": {"event_index": 1, "date_offset": "-13 months"}, "lab_results": [1]}],
        "seeds": {"assistant_identity": {"name": "Bot"}, "linguistic_profile": {"x": 1}, "sessions": [{
            "session_id": "S-1", "date_offset": "-2 months",
            "segments": [{"segment_id": "SEG-01", "details": "seed brief",
                          "available_media": [{"filename": "a.jpg", "patient_facing_description": "my arm"}]},
                         {"segment_id": "SEG-02"}]}]},
        "media_findings": [{"filename": "a.jpg", "patient_facing_description": "x", "image_analysis": "red"}],
        "brief_rewrites": {},
        "rubrics": {"PT1|S-1|SEG-01": {"ai_agent": [CRITERION], "user_agent": []}},
        "cohort": "main",
    }
    return PatientSource(**{**fields, **overrides})


@pytest.mark.parametrize(("raw", "days"), [
    ("-13 months", -390.0), ("-1.4 years", -511.0), ("-2 weeks", -14.0), ("3 days", 3.0),
    ("-1 day", -1.0), ("today", 0.0), ("Now", 0.0),
])
def test_an_offset_converts_to_days_by_the_corpus_unit_lengths(raw, days):
    assert offset_days(raw) == days


def test_a_negative_zero_offset_is_plain_zero():
    assert str(offset_days("-0 days")) == "0.0"


@pytest.mark.parametrize("raw", [None, "", "soon", "-3 fortnights", "months"])
def test_an_unparseable_offset_has_no_days(raw):
    assert offset_days(raw) is None


def test_a_rewritten_brief_wins_over_the_seed_brief():
    assert selected_brief({"k": "rewrite"}, "k", {"details": "seed"}) == "rewrite"


def test_the_seed_brief_is_used_without_a_rewrite():
    assert selected_brief({}, "k", {"details": "seed"}) == "seed"


def test_a_segment_with_no_brief_gets_an_empty_one():
    assert selected_brief({}, "k", {}) == ""


def test_a_photo_joins_the_analysis_of_its_filename():
    media = [{"filename": "a.jpg", "patient_facing_description": "my arm"}]
    findings = [{"filename": "a.jpg", "image_analysis": "red"}]
    assert joined_photos(media, findings) == [{"filename": "a.jpg", "description": "my arm", "analysis": "red"}]


def test_a_photo_without_findings_has_no_analysis():
    photos = joined_photos([{"filename": "b.jpg", "patient_facing_description": "leg"}], [])
    assert photos[0]["analysis"] is None


def test_a_segment_without_media_has_no_photos():
    assert joined_photos(None, [{"filename": "a.jpg"}]) == []


def test_a_criterion_id_is_prefixed_with_its_segment():
    assert normalised_criterion("SEG-01", CRITERION)["id"] == "SEG-01:SG-AI-O002"


def test_a_criterion_id_is_not_prefixed_twice():
    once = normalised_criterion("SEG-01", CRITERION)
    assert normalised_criterion("SEG-01", once)["id"] == "SEG-01:SG-AI-O002"


def test_a_criterion_without_an_origin_gets_segment():
    assert normalised_criterion("SEG-01", CRITERION)["origin"] == "segment"


def test_a_criterion_keeps_a_given_origin_and_its_source():
    criterion = normalised_criterion("SEG-01", {**CRITERION, "origin": "general"})
    assert (criterion["origin"], criterion["source"]) == ("general", "GEN-AI-1")


def test_a_missing_rubric_stays_missing():
    assert normalised_rubric("SEG-01", None) is None


def test_a_rubric_with_one_side_gets_both():
    assert normalised_rubric("SEG-01", {"ai_agent": [CRITERION]})["user_agent"] == []


def test_a_segment_key_splits_back_into_its_parts():
    assert split_segment_key(segment_key("PT1", "S-2", "SEG-03")) == ("PT1", "S-2", "SEG-03")


def test_a_malformed_segment_key_is_refused():
    with pytest.raises(ValueError, match="Not a segment key"):
        split_segment_key("PT1|S-2")


def test_patients_are_selected_from_the_rubric_keys_once_each():
    keys = ["PT2|S-1|SEG-01", "PT1|S-4|SEG-02", "PT2|S-9|SEG-01"]
    assert patients_in_rubric_keys(keys) == ["PT1", "PT2"]


def test_an_encounter_leads_with_its_index_and_offset():
    encounter = built_encounter({"metadata": {"event_index": 3, "date_offset": "-13 months"}, "note": {}})
    assert (encounter["event_index"], encounter["offset_days"]) == (3, -390.0)


def test_an_encounter_keeps_every_other_key_verbatim():
    encounter = built_encounter({"metadata": {"event_index": 1}, "fluid_balance": {"in": 2}})
    assert encounter["fluid_balance"] == {"in": 2}


def test_an_encounter_without_a_parseable_offset_has_none():
    assert built_encounter({"metadata": {"event_index": 1, "date_offset": "??"}})["offset_days"] is None


def test_encounters_are_ordered_by_event_index():
    built = ordered_encounters(make_source().encounters)
    assert [encounter["event_index"] for encounter in built] == [1, 2]


def test_an_encounter_without_an_index_sorts_last():
    built = ordered_encounters([{"metadata": {}}, {"metadata": {"event_index": 5}}])
    assert [encounter["event_index"] for encounter in built] == [5, None]


def test_a_bundle_has_the_contract_keys():
    assert list(built_bundle(make_source())) == [
        "schema_version", "patient_id", "cohort", "patient", "planned_events", "assistant_identity",
        "linguistic_profile", "encounters", "sessions"]


def test_the_planned_events_leave_the_patient_entry():
    bundle = built_bundle(make_source())
    assert "expected_event_timeline" not in bundle["patient"]
    assert bundle["planned_events"] == [{"event_index": 1}]


def test_a_patient_without_seeds_has_no_identity_and_no_sessions():
    bundle = built_bundle(make_source(seeds=None))
    assert (bundle["assistant_identity"], bundle["linguistic_profile"], bundle["sessions"]) == (None, None, [])


def test_a_session_carries_its_offset_in_days():
    assert built_bundle(make_source())["sessions"][0]["offset_days"] == -60.0


def test_a_segment_carries_brief_photos_and_rubric():
    segment = built_bundle(make_source())["sessions"][0]["segments"][0]
    assert segment["brief"] == "seed brief"
    assert segment["photos"][0]["analysis"] == "red"
    assert segment["rubric"]["ai_agent"][0]["id"] == "SEG-01:SG-AI-O002"


def test_a_segment_without_a_rubric_has_a_null_rubric():
    assert built_bundle(make_source())["sessions"][0]["segments"][1]["rubric"] is None


def test_an_index_row_counts_what_the_bundle_holds():
    row = index_row(built_bundle(make_source()))
    assert (row["encounter_count"], row["session_count"], row["segment_count"], row["rubric_segment_count"]) == (
        2, 1, 2, 1)


def test_an_index_row_names_the_patient_with_a_numeric_age():
    row = index_row(built_bundle(make_source()))
    assert (row["patient_id"], row["name"], row["age"], row["sex"], row["nationality"], row["tier"]) == (
        "PT1", "Ada", 34, "F", "Kenyan", "Tier 1")


def test_the_index_lists_each_bundle():
    index = index_document([built_bundle(make_source())])
    assert (index["schema_version"], [row["patient_id"] for row in index["patients"]]) == (1, ["PT1"])


def test_the_default_patient_selection_from_the_real_rubric_file_finds_eight():
    from review_export.corpus import read_rubrics
    assert len(patients_in_rubric_keys(read_rubrics())) == 8
