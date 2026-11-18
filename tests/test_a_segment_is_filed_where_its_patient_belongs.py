"""No segment is filed under a category its patient cannot be in.

Covers `let_a_segment_be_filed_where_its_patient_belongs`, and carries the audit itself: in
neither cohort does a segment that claims the patient's own care or presentation sit under a
life-stage category the patient's age or sex rules out, read at the age the conversation happened.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.condition_profiles import profile_for
from data.corpus_files import DATA_DIR, read
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.integrity_rules import acceptable_categories
from sampling.audit_session_seeds import (
    _age_at, _asks_about_rather_than_has, check_category_demographics)
from sampling.let_a_segment_be_filed_where_its_patient_belongs import (
    AS_THE_SEGMENT_IS_FILED, COHORT_FILES, filed,
    it_still_discusses_what_the_row_was_written_about, the_segment_at)

THE_SEEDS = {cohort: read(DATA_DIR / filename)
             for cohort, filename in COHORT_FILES.items()}
THE_RECORDS = {"train": read(DATA_DIR / "patients.json"),
               "eval": read(DATA_DIR / "patient_eval.json")}
A_SEGMENT_WORTH_TRUSTING = {"train": 10000, "eval": 2000}
ADULT_AGE = 24
# What this pass leaves: the audit's own windows meeting their edges, each argued in its docstring.
THE_EDGES_LEFT_ALONE = {
    ("PT000007", "S-005"), ("PT000007", "S-010"), ("PT000110", "S-001"), ("PT000342", "S-001"),
    ("PT000346", "S-012"), ("PT000437", "S-007"), ("PT000051", "S-018"),
}


def the_segments_of(cohort):
    """Every segment claiming its patient's own care, with the age the conversation happened at."""
    by_record = {patient["mrn_no"]: patient for patient in THE_RECORDS[cohort]}
    for mrn, record in THE_SEEDS[cohort].items():
        patient = by_record.get(mrn)
        if patient is None:
            continue
        for sitting in record.get("sessions") or []:
            age = _age_at(patient["age"],
                          parse_date_offset_days_ago(sitting.get("date_offset") or ""))
            for segment in sitting.get("segments") or []:
                yield mrn, sitting.get("session_id"), segment, age, patient["sex"]


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_the_audit_reads_the_segments_rather_than_finding_none(cohort):
    assert len(list(the_segments_of(cohort))) >= A_SEGMENT_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_no_segment_claims_a_life_stage_its_patient_is_not_in(cohort):
    misfiled = [(mrn, session, segment["segment_id"], round(age, 1), segment["category"],
                 segment["specific_condition_name"])
                for mrn, session, segment, age, sex in the_segments_of(cohort)
                if not segment.get("linked_emr_event_indices")
                and not _asks_about_rather_than_has(segment)
                and (mrn, session) not in THE_EDGES_LEFT_ALONE
                and check_category_demographics(segment["category"],
                                                segment["specific_condition_name"], age, sex)]
    assert misfiled == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_SEGMENT_IS_FILED))
def test_every_measured_segment_is_already_filed_where_it_belongs(cohort):
    assert all(filed(the_segment_at(THE_SEEDS[cohort][row.mrn], row.session, row.segment),
                     row) is False
               for row in AS_THE_SEGMENT_IS_FILED[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_THE_SEGMENT_IS_FILED))
def test_no_segment_is_measured_twice(cohort):
    named = [(row.mrn, row.session, row.segment) for row in AS_THE_SEGMENT_IS_FILED[cohort]]
    assert len(set(named)) == len(named)


@pytest.mark.parametrize("cohort", sorted(AS_THE_SEGMENT_IS_FILED))
def test_every_new_category_fits_the_patient_it_is_filed_for(cohort):
    by_record = {patient["mrn_no"]: patient for patient in THE_RECORDS[cohort]}
    for row in AS_THE_SEGMENT_IS_FILED[cohort]:
        patient = by_record[row.mrn]
        segment = the_segment_at(THE_SEEDS[cohort][row.mrn], row.session, row.segment)
        assert check_category_demographics(row.instead, segment["specific_condition_name"],
                                           float(patient["age"]), patient["sex"]) is None


def test_a_segment_filed_under_neither_category_is_refused():
    row = AS_THE_SEGMENT_IS_FILED["train"][0]
    with pytest.raises(ValueError, match="is filed under"):
        filed({"specific_condition_name": row.topic,
               "category": "Geriatric & Elderly Care"}, row)


def test_a_segment_is_filed_where_the_row_sends_it():
    row = AS_THE_SEGMENT_IS_FILED["train"][0]
    segment = {"specific_condition_name": row.topic, "category": row.was}
    assert filed(segment, row) is True
    assert segment["category"] == row.instead


def test_a_segment_re_topicked_since_the_row_was_written_is_left_alone():
    """Six acne plans became a diabetes, an obesity and a heart failure, and the filing a chronic
    disease takes is right, so the row that moved them off adolescent health says nothing now."""
    row = AS_THE_SEGMENT_IS_FILED["train"][0]
    moved = {"specific_condition_name": "Type 2 Diabetes Mellitus",
             "category": "Chronic Disease & Non-Communicable Disease (NCD) Management"}
    assert it_still_discusses_what_the_row_was_written_about(moved, row) is False
    assert filed(moved, row) is False
    assert moved["category"] == "Chronic Disease & Non-Communicable Disease (NCD) Management"


def test_every_row_names_the_topic_it_was_written_about():
    for cohort, rows in AS_THE_SEGMENT_IS_FILED.items():
        for row in rows:
            assert row.topic, row
            assert row.topic.lower().split()[0] in row.because.lower(), row


def test_a_segment_a_record_does_not_hold_is_not_found():
    record = {"sessions": [{"session_id": "S-001", "segments": [{"segment_id": "SEG-01"}]}]}
    assert the_segment_at(record, "S-001", "SEG-01") is not None
    assert the_segment_at(record, "S-001", "SEG-09") is None
    assert the_segment_at(record, "S-002", "SEG-01") is None


def test_a_question_about_a_condition_is_exempt():
    asking = {"discussion_type": "Educational Inquiry (drug info, myths/beliefs, disease "
                                 "education)"}
    having = {"discussion_type": "New Case Presentation -> Triage -> Recommendation/Booking"}
    assert _asks_about_rather_than_has(asking)
    assert not _asks_about_rather_than_has(having)


def test_a_conversation_is_read_at_the_age_it_happened_at():
    assert _age_at(0.11, 35.0) == pytest.approx(0.0142, abs=0.001)
    assert _age_at(44.0, None) == 44.0
    assert _age_at(1.0, 3650.0) == 0.0


@pytest.mark.parametrize("name, adult_home, old_home", [
    ("Academic stress and burnout", "Mental, Behavioural & Substance Use Health", "Adolescent Health"),
    ("Congenital heart disease",
     "Chronic Disease & Non-Communicable Disease (NCD) Management",
     "Child & Pediatric Health (incl. IMCI Danger Signs)"),
])
def test_a_lifelong_or_adult_condition_may_be_filed_in_its_adult_home_and_in_its_old_one(
        name, adult_home, old_home):
    allowed = acceptable_categories(name, profile_for(name), ADULT_AGE)
    assert {adult_home, old_home} <= allowed


@pytest.mark.parametrize("name, adult_home", [
    ("Academic stress and burnout", "Mental, Behavioural & Substance Use Health"),
    ("Congenital heart disease", "Chronic Disease & Non-Communicable Disease (NCD) Management"),
])
def test_the_adult_home_passes_the_age_gate_at_the_age_the_segments_were_filed(name, adult_home):
    assert check_category_demographics(adult_home, name, ADULT_AGE, "F") is None


def test_the_four_segments_stranded_by_two_rules_are_now_filed_under_an_adult_home():
    stranded = [row for row in AS_THE_SEGMENT_IS_FILED["train"]
                if row.topic in ("Academic stress and burnout", "Congenital heart disease")]
    assert len(stranded) == 4
    assert all(the_segment_at(THE_SEEDS["train"][row.mrn], row.session, row.segment)["category"]
               == row.instead for row in stranded)
