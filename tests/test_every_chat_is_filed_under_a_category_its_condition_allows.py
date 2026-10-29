"""Every conversation is filed under a category its own condition can be filed under.

Covers `let_every_chat_be_filed_under_a_category_its_condition_allows`, the four profiles that
answer for the filings the disease catalog had no home for, and the demographic gate the
corpus-majority refiling pass now offers each move to.

The refutation the pass records is asserted here rather than described: no brief in either cohort
quotes its own category, which is why ninety refilings have nothing in prose to follow. The two
conversations this class does not own are covered by
`test_an_illness_belongs_where_the_patient_lives`.
"""

import json
import pathlib

import pytest

from data.condition_profiles import CONDITION_PROFILES, profile_for
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.integrity_rules import (
    IssueCode,
    acceptable_categories,
    build_patient_context,
    clinical_issues,
    segment_scope,
)
from sampling.let_every_chat_be_filed_under_a_category_its_condition_allows import (
    BRIEFS_QUOTING_THEIR_OWN_CATEGORY,
    ILLNESSES_ANOTHER_PASS_RESTORED,
    FILINGS_DECIDED_BY_THE_NAME_BESIDE_THEM,
    FILINGS_SETTLED,
    FILINGS_THE_CORPUS_MAJORITY_ALSO_FAULTS,
    FILINGS_THE_RULE_FAULTS,
    FILINGS_THE_SCHEMA_ANSWERED,
    NAMES_THE_SCHEMA_NOW_FILES_ITSELF,
    OF_THOSE_AN_EMERGENCY_FILED_AS_CHRONIC_MANAGEMENT,
    OF_THOSE_A_LIFELONG_ILLNESS_FILED_AS_COMMUNICABLE,
    OF_THOSE_A_NUTRITIONAL_DEFICIENCY_FILED_AS_EYE_DISEASE,
    OF_THOSE_A_SHOCK_FILED_AS_A_DIGESTIVE_COMPLAINT,
    OF_THOSE_A_SPORADIC_MENINGITIS_FILED_AS_AN_EPIDEMIC,
    needs_a_filing_its_condition_allows,
)
from sampling.let_the_illness_belong_where_the_patient_lives import (
    AS_THE_BELT_IS_HOME_TO_THEM_AFTER_ALL,
)
from sampling.let_the_segment_be_filed_where_its_condition_belongs import (
    AsThePatientReads,
    a_filing_the_patient_admits,
    how_the_corpus_files_each_condition,
    the_patient_as_the_rule_reads,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("patients.json", "session_seeds.json", "emr.json"),
           "eval": ("patient_eval.json", "session_seeds_eval.json", "emr_eval.json")}
THE_RECAPS = "past_session_summaries.json"
A_SEGMENT_WORTH_TRUSTING = 10000
THE_NAMES_THE_SCHEMA_NOW_FILES_ITSELF = ("Acne management", "Diphtheria",
                                         "Body image or disordered-eating concern",
                                         "Antenatal care booking visit and schedule")
A_PEDIATRIC_FILING = "Child & Pediatric Health (incl. IMCI Danger Signs)"
AN_ADULT = 26.0
A_CHILD = 6.0


def the_segments():
    """Every segment in either cohort, with its patient's rules context and the segment's scope."""
    for patient_file, seed_file, emr_file in COHORTS.values():
        people = {one["mrn_no"]: one
                  for one in json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))}
        seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
        emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
        for mrn, record in seeds.items():
            patient = people.get(mrn)
            if patient is None:
                continue
            context = build_patient_context(patient, emr.get(mrn) or [])
            for session in record.get("sessions") or ():
                scope = segment_scope(context, session)
                for segment in session.get("segments") or ():
                    yield mrn, session, segment, context, scope


def test_the_audit_reads_the_segments_rather_than_finding_none():
    assert sum(1 for _ in the_segments()) >= A_SEGMENT_WORTH_TRUSTING


def test_no_conversation_is_filed_under_a_category_its_condition_forbids():
    misfiled = [(mrn, segment["segment_id"], segment["specific_condition_name"],
                 segment["category"])
                for mrn, _, segment, _, scope in the_segments()
                if needs_a_filing_its_condition_allows(segment, scope.age_then)]
    assert misfiled == []


def test_no_conversation_is_faulted_for_the_category_it_carries():
    faulted = [(mrn, segment["segment_id"])
               for mrn, _, segment, context, scope in the_segments()
               if IssueCode.CATEGORY_MISMATCH in clinical_issues(segment, context, scope)]
    assert faulted == []


def test_every_name_the_schema_now_files_itself_names_a_category():
    for name in THE_NAMES_THE_SCHEMA_NOW_FILES_ITSELF:
        assert CONDITION_PROFILES[name].category, name


def test_every_segment_of_a_name_the_schema_now_files_keeps_the_filing_it_had():
    """The schema answered these rather than moving them, so each is still filed where it was."""
    filings = {name: set() for name in THE_NAMES_THE_SCHEMA_NOW_FILES_ITSELF}
    for _, _, segment, _, _ in the_segments():
        if segment["specific_condition_name"] in filings:
            filings[segment["specific_condition_name"]].add(segment["category"])
    for name, carried in filings.items():
        assert CONDITION_PROFILES[name].category in carried, name


def test_no_brief_quotes_its_own_category():
    quoting = [(mrn, segment["segment_id"]) for mrn, _, segment, _, _ in the_segments()
               if segment["category"] in str(segment.get("details") or "")]
    assert len(quoting) == BRIEFS_QUOTING_THEIR_OWN_CATEGORY


def test_every_filing_the_majority_still_wants_moved_is_one_its_patient_cannot_be_in():
    """The two passes that write a filing agree, so neither takes a turn after the other.

    The one filing the corpus majority still calls an outlier is a diphtheria in a man of
    twenty-six, whose majority home is child health, and the demographic gate refuses it.
    """
    cohorts = [json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
               for _, seed_file, _ in COHORTS.values()]
    filed = how_the_corpus_files_each_condition(cohorts)
    for mrn, session, segment, context, _ in the_segments():
        belongs, outliers = filed.get(
            segment["specific_condition_name"], ("", frozenset()))
        if segment["category"] not in outliers:
            continue
        reader = the_patient_as_the_rule_reads(context.patient, session)
        assert not a_filing_the_patient_admits(belongs, segment, reader), (
            mrn, segment["segment_id"], segment["category"], belongs)


def test_the_census_is_what_it_was_measured_to_be():
    assert FILINGS_THE_RULE_FAULTS == (FILINGS_SETTLED + FILINGS_THE_SCHEMA_ANSWERED
                                       + ILLNESSES_ANOTHER_PASS_RESTORED)
    assert FILINGS_SETTLED == (FILINGS_THE_CORPUS_MAJORITY_ALSO_FAULTS
                               + FILINGS_DECIDED_BY_THE_NAME_BESIDE_THEM)
    assert FILINGS_SETTLED == (OF_THOSE_AN_EMERGENCY_FILED_AS_CHRONIC_MANAGEMENT
                               + OF_THOSE_A_SPORADIC_MENINGITIS_FILED_AS_AN_EPIDEMIC
                               + OF_THOSE_A_NUTRITIONAL_DEFICIENCY_FILED_AS_EYE_DISEASE
                               + OF_THOSE_A_LIFELONG_ILLNESS_FILED_AS_COMMUNICABLE
                               + OF_THOSE_A_SHOCK_FILED_AS_A_DIGESTIVE_COMPLAINT)
    assert NAMES_THE_SCHEMA_NOW_FILES_ITSELF == len(THE_NAMES_THE_SCHEMA_NOW_FILES_ITSELF)
    assert ILLNESSES_ANOTHER_PASS_RESTORED == len(AS_THE_BELT_IS_HOME_TO_THEM_AFTER_ALL)


_A_SEGMENT = {"segment_id": "SEG-01", "specific_condition_name": "Chronic leg ulcer",
              "category": "Dermatology & Wound Care"}


def test_a_filing_the_condition_allows_is_not_faulted():
    assert not needs_a_filing_its_condition_allows(dict(_A_SEGMENT), 40.0)


def test_a_filing_the_condition_forbids_is_faulted():
    segment = dict(_A_SEGMENT, category="Pharmacology & Drug Queries")
    assert needs_a_filing_its_condition_allows(segment, 40.0)


def test_a_condition_the_rule_names_no_filing_for_is_left_alone():
    """A myth the corpus files nowhere in particular is not this rule's to judge."""
    name = "Myth: a bitter herbal concoction is inherently safer than orthodox medicine"
    assert acceptable_categories(name, profile_for(name), 40.0) == set()
    assert not needs_a_filing_its_condition_allows(
        dict(_A_SEGMENT, specific_condition_name=name), 40.0)


def test_the_demographic_gate_refuses_a_pediatric_filing_for_an_adult():
    reader = AsThePatientReads((AN_ADULT, AN_ADULT), "M")
    assert not a_filing_the_patient_admits(
        A_PEDIATRIC_FILING, {"specific_condition_name": "Diphtheria"}, reader)


def test_the_demographic_gate_admits_a_pediatric_filing_for_a_child():
    reader = AsThePatientReads((A_CHILD, A_CHILD), "M")
    assert a_filing_the_patient_admits(
        A_PEDIATRIC_FILING, {"specific_condition_name": "Diphtheria"}, reader)


@pytest.mark.parametrize("offset", ["-0 days", "-24 months"])
def test_the_patient_is_read_at_the_age_they_were_and_the_age_they_are(offset):
    reader = the_patient_as_the_rule_reads({"age": 20.0, "sex": "F"}, {"date_offset": offset})
    days_ago = parse_date_offset_days_ago(offset) or 0.0
    assert reader.ages[1] == 20.0
    assert reader.ages[0] == pytest.approx(20.0 - days_ago / 365.25)
    assert reader.sex == "F"


def test_a_patient_with_no_age_is_read_as_a_newborn_rather_than_crashing():
    reader = the_patient_as_the_rule_reads({}, {})
    assert reader.ages == (0.0, 0.0)
    assert reader.sex == ""
