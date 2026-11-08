"""An imaging report describes the stage the record beside it is treating.

Fourteen cervical studies read "Early-stage cervical carcinoma". Twelve sit beside a mild or
moderate "Squamous cell carcinoma of the cervix" and are the same claim twice; two sat beside
"Locally advanced cervical cancer" graded Severe.
"""

import functools
import json
import pathlib
import re

import pytest

from sampling.let_the_imaging_report_the_stage_the_record_treats import (
    AS_FILED,
    A_PARAMETRIUM_THE_RECORD_FOUND,
    A_RESTATEMENT_SETTLED,
    A_STUDY_SETTLED,
    THE_STAGE_IT_NAMES,
    the_cohort_of,
    the_restatement_settled,
    the_study_settled,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": "emr.json", "eval": "emr_eval.json"}
STUDIES_THE_STAGE_MOVED = 2
NARRATIVES_QUOTING_THEM = 1
# The impressions that agree with a mild or moderate squamous carcinoma, and so were left whole.
EARLY_STAGE_IMPRESSIONS_LEFT_WHOLE = 12
IT_DENIES_THE_SPREAD = re.compile(
    r"without\s+(?:parametrial|nodal|local)\s+invasion|early[‑-]?stage", re.I)
IT_ASSERTS_THE_SPREAD = re.compile(r"locally\s+advanced|metastatic", re.I)


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _studies():
    for cohort in COHORTS:
        for mrn, events in _cohort(cohort).items():
            for event in events:
                for study in event.get("imaging_results") or ():
                    yield mrn, event, study


def _the_visit(mrn, at):
    return the_visit_at(_cohort(the_cohort_of(mrn))[mrn], at)


def test_the_roster_is_the_class_that_was_measured():
    assert len(A_STUDY_SETTLED) == STUDIES_THE_STAGE_MOVED
    assert len(A_RESTATEMENT_SETTLED) == NARRATIVES_QUOTING_THEM


@pytest.mark.parametrize("row", A_STUDY_SETTLED, ids=lambda row: f"{row.mrn}-{row.at}")
def test_every_study_reports_the_extent_its_record_found(row):
    studies = _the_visit(row.mrn, row.at).get("imaging_results") or []
    assert [one for one in studies if one.get("description") == row.described]
    assert not [one for one in studies if one.get("description") == row.was_described]


@pytest.mark.parametrize("row", A_STUDY_SETTLED, ids=lambda row: f"{row.mrn}-{row.at}")
def test_every_moved_study_names_the_registered_stage(row):
    studies = _the_visit(row.mrn, row.at).get("imaging_results") or []
    moved = next(one for one in studies if one.get("description") == row.described)
    assert moved["clinical_impression"] == THE_STAGE_IT_NAMES


@pytest.mark.parametrize("row", A_RESTATEMENT_SETTLED, ids=lambda row: f"{row.mrn}-{row.at}")
def test_every_narrative_quotes_the_study_beside_it(row):
    note = (_the_visit(row.mrn, row.at).get("note") or {}).get("note") or {}
    assert row.instead in note[row.field]
    assert row.was not in note[row.field]


def test_no_study_denies_the_spread_its_own_diagnosis_asserts():
    for mrn, event, study in _studies():
        named = " / ".join(one.get("name", "") for one in event["metadata"].get("diagnoses") or ())
        if not IT_ASSERTS_THE_SPREAD.search(f"{named} {event['metadata'].get('linked_condition')}"):
            continue
        reported = f"{study.get('description', '')} {study.get('clinical_impression', '')}"
        assert not IT_DENIES_THE_SPREAD.search(reported), (mrn, reported)


def test_an_early_stage_impression_beside_a_squamous_carcinoma_is_left_whole():
    """Twelve of the fourteen are a mild or moderate carcinoma reported as what it is."""
    left = [mrn for mrn, event, study in _studies()
            if re.search(r"[Ee]arly[‑-]stage", str(study.get("clinical_impression") or ""))
            and any("Squamous cell carcinoma of the cervix" == one.get("name")
                    for one in event["metadata"].get("diagnoses") or ())]
    assert len(left) == EARLY_STAGE_IMPRESSIONS_LEFT_WHOLE


def test_the_examination_sentence_is_not_touched():
    """The tumour the examinations measure is what the stage was read from."""
    for at in (1, 7):
        note = (_the_visit("PT000489", at).get("note") or {}).get("note") or {}
        assert "left parametrium" in note["hospital_course_narrative"]


def test_a_study_already_written_is_not_written_twice():
    event = {"imaging_results": [{"description": A_PARAMETRIUM_THE_RECORD_FOUND,
                                  "clinical_impression": THE_STAGE_IT_NAMES}]}
    assert the_study_settled(event, A_STUDY_SETTLED[0]) is False


def test_a_study_whose_words_are_gone_is_refused():
    with pytest.raises(ValueError):
        the_study_settled({"imaging_results": [{"description": "a pelvic ultrasound"}]},
                          A_STUDY_SETTLED[0])


def test_a_visit_with_no_study_at_all_is_refused():
    with pytest.raises(ValueError):
        the_study_settled({}, A_STUDY_SETTLED[0])


def test_a_restatement_already_written_is_not_written_twice():
    row = A_RESTATEMENT_SETTLED[0]
    event = {"note": {"note": {row.field: row.instead}}}
    assert the_restatement_settled(event, row) is False


def test_a_restatement_whose_words_are_gone_is_refused():
    row = A_RESTATEMENT_SETTLED[0]
    with pytest.raises(ValueError):
        the_restatement_settled({"note": {"note": {row.field: "nothing of the sort"}}}, row)


def test_the_cohort_is_read_off_the_record_prefix():
    assert the_cohort_of("EV000001") == "eval"
    assert the_cohort_of("PT000489") == "train"


def test_the_template_survives_only_where_the_diagnosis_is_the_early_one():
    """Seven other patients carry the same sentence, every one of them coded early-stage."""
    kept = [mrn for mrn, event, study in _studies()
            if "without parametrial invasion" in str(study.get("description") or "")
            and not any("Squamous cell carcinoma of the cervix" == one.get("name")
                        for one in event["metadata"].get("diagnoses") or ())]
    assert kept == []
    assert AS_FILED not in [study.get("description")
                            for _, event, study in _studies()
                            if any("Locally advanced" in str(one.get("name"))
                                   for one in event["metadata"].get("diagnoses") or ())]
