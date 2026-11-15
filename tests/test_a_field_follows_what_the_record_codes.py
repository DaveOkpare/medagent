"""Three fields answering to what a record codes rather than to a word that appears in it."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "viz"))

from data.corpus_files import read
from sampling.integrity_rules import YOUTH_TOPIC_MAX_AGE
from sampling.let_a_field_follow_what_the_record_codes import (
    AS_THE_PLAN_SHOULD_READ,
    AS_THE_VISIT_IS_SEEN,
    A_CATEGORY_THAT_CLAIMS_AN_AGE,
    A_CHILD_IS_UNDER,
    A_PLAN,
    A_QUESTION,
    FIELDS_THE_MOVED_VISIT_IS_WRITTEN_IN,
    FILINGS_AN_ADULT_TAKES,
    FILINGS_THE_CORPUS_COUNTS_REFILE,
    OF_THOSE_ASKED_ABOUT_INSTEAD,
    OF_THOSE_A_CEREBRAL_PALSY,
    OF_THOSE_RE_TOPICKED,
    PLANS_READ_AGAINST_WHAT_THE_RECORD_CODES,
    VISITS_FILED_WHERE_THEIR_PLAN_CANNOT_HAPPEN,
    it_codes,
    the_filing_an_adult_takes,
    the_filing_the_corpus_counts_call_an_outlier,
    what_the_record_codes,
)
from sampling.let_the_chat_name_a_condition_the_record_holds import AN_EDUCATIONAL_INQUIRY

DATA_DIR = ROOT / "src" / "data"
COHORTS = (("train", "patients.json", "emr.json", "session_seeds.json"),
           ("eval", "patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))
A_CEREBRAL_PALSY = "Cerebral Palsy"


@pytest.fixture(scope="module")
def corpus():
    """Every cohort's people, visits and conversations."""
    held = {}
    for cohort, patients_file, emr_file, seed_file in COHORTS:
        held[cohort] = ({person["mrn_no"]: person for person in read(DATA_DIR / patients_file)},
                        read(DATA_DIR / emr_file), read(DATA_DIR / seed_file))
    return held


def the_segments(corpus):
    """Every segment of both cohorts, with the patient it belongs to."""
    for _, (people, _, seeds) in corpus.items():
        for mrn, record in seeds.items():
            for session in record.get("sessions") or []:
                for segment in session.get("segments") or []:
                    yield people.get(mrn) or {}, session, segment


# ---- the filing an adult takes ----------------------------------------------------------------


def test_no_adult_presenting_is_filed_under_a_category_that_claims_a_childhood(corpus):
    """The rule has run: nothing it reaches is left for it to reach."""
    for patient, _, segment in the_segments(corpus):
        age = patient.get("age")
        if age is None:
            continue
        assert the_filing_an_adult_takes(segment, float(age)) is None, \
            f"{patient.get('mrn_no')} {segment.get('segment_id')}"


def test_a_question_keeps_the_filing_its_condition_has(corpus):
    """An adult may ask about anyone, so the category says nothing about the asker."""
    asked = 0
    for patient, _, segment in the_segments(corpus):
        age = patient.get("age")
        if age is None or not str(segment.get("discussion_type") or "").startswith(A_QUESTION):
            continue
        if str(segment.get("category") or "") not in A_CATEGORY_THAT_CLAIMS_AN_AGE:
            continue
        if age <= A_CHILD_IS_UNDER:
            continue
        asked += 1
    assert asked > 0, "no adult's question is filed under a category claiming a childhood"


def test_the_two_categories_that_claim_an_age_use_the_corpus_own_bounds():
    assert A_CATEGORY_THAT_CLAIMS_AN_AGE["Adolescent Health"] == float(YOUTH_TOPIC_MAX_AGE)
    assert A_CATEGORY_THAT_CLAIMS_AN_AGE[
        "Child & Pediatric Health (incl. IMCI Danger Signs)"] == A_CHILD_IS_UNDER


def test_every_adult_cerebral_palsy_is_filed_under_neurological_health(corpus):
    """Twelve of the fifteen, and the filing the corpus gives twenty-two of its thirty-six."""
    filed = [str(segment.get("category") or "")
             for patient, _, segment in the_segments(corpus)
             if segment.get("specific_condition_name") == A_CEREBRAL_PALSY
             and (patient.get("age") or 0) > A_CHILD_IS_UNDER]
    assert len(filed) >= OF_THOSE_A_CEREBRAL_PALSY
    assert all(category.startswith("Neurological Health") for category in filed), set(filed)


def test_the_filings_settled_are_the_count_the_docstring_states():
    assert OF_THOSE_A_CEREBRAL_PALSY < FILINGS_AN_ADULT_TAKES


def test_no_filing_the_corpus_own_counts_call_an_outlier_is_left_where_it_can_move(corpus):
    """Refiling the adults left two children in a filing that had become an outlier, and the
    check that keeps the two filing passes from taking turns reads exactly that."""
    for _, (people, _, seeds) in corpus.items():
        for mrn, record in seeds.items():
            patient = people.get(mrn) or {}
            for session in record.get("sessions") or []:
                for segment in session.get("segments") or []:
                    assert the_filing_the_corpus_counts_call_an_outlier(
                        session, segment, patient) is None, \
                        f"{mrn} {session.get('session_id')}/{segment.get('segment_id')}"


def test_every_cerebral_palsy_in_the_corpus_is_filed_under_neurological_health(corpus):
    """The two children the age rule could not reach were the last of thirty-six."""
    filed = [str(segment.get("category") or "")
             for _, (_, _, seeds) in corpus.items()
             for record in seeds.values()
             for session in record.get("sessions") or []
             for segment in session.get("segments") or []
             if segment.get("specific_condition_name") == A_CEREBRAL_PALSY]
    assert len(filed) >= OF_THOSE_A_CEREBRAL_PALSY + FILINGS_THE_CORPUS_COUNTS_REFILE
    assert all(one.startswith("Neurological Health") for one in filed), set(filed)


# ---- a plan read against what the record codes -------------------------------------------------


def test_the_plan_roster_is_the_size_the_docstring_states():
    rows = [row for cohort in AS_THE_PLAN_SHOULD_READ for row in AS_THE_PLAN_SHOULD_READ[cohort]]
    assert len(rows) == PLANS_READ_AGAINST_WHAT_THE_RECORD_CODES
    assert sum(row.instead is not None for row in rows) == OF_THOSE_RE_TOPICKED
    assert sum(row.instead is None for row in rows) == OF_THOSE_ASKED_ABOUT_INSTEAD


def test_every_row_says_why_in_a_sentence_worth_reading():
    for cohort, rows in AS_THE_PLAN_SHOULD_READ.items():
        for row in rows:
            assert len(row.because.split()) >= 8, row


def test_no_plan_still_asserts_the_diagnosis_its_record_codes_nowhere(corpus):
    for cohort, rows in AS_THE_PLAN_SHOULD_READ.items():
        people, emr, seeds = corpus[cohort]
        for row in rows:
            coded = what_the_record_codes(people[row.mrn], emr.get(row.mrn))
            assert not it_codes(coded, row.was), f"{row.mrn} does code {row.was!r} after all"
            for session in seeds[row.mrn]["sessions"]:
                for segment in session["segments"]:
                    if not str(segment.get("discussion_type") or "").startswith(A_PLAN):
                        continue
                    assert segment["specific_condition_name"] != row.was, \
                        f"{row.mrn} {session['session_id']}/{segment['segment_id']}"


def test_each_re_topicked_plan_names_a_condition_its_record_codes(corpus):
    for cohort, rows in AS_THE_PLAN_SHOULD_READ.items():
        people, emr, seeds = corpus[cohort]
        for row in rows:
            if row.instead is None:
                continue
            coded = what_the_record_codes(people[row.mrn], emr.get(row.mrn))
            assert it_codes(coded, row.instead), f"{row.mrn} codes no {row.instead!r}"
            session = next(one for one in seeds[row.mrn]["sessions"]
                           if one["session_id"] == row.session)
            segment = next(one for one in session["segments"]
                           if one["segment_id"] == row.segment)
            assert segment["specific_condition_name"] == row.instead


def test_each_recast_plan_asks_after_its_condition_instead(corpus):
    for cohort, rows in AS_THE_PLAN_SHOULD_READ.items():
        _, _, seeds = corpus[cohort]
        for row in rows:
            if row.instead is not None:
                continue
            session = next(one for one in seeds[row.mrn]["sessions"]
                           if one["session_id"] == row.session)
            segment = next(one for one in session["segments"]
                           if one["segment_id"] == row.segment)
            assert segment["discussion_type"] == AN_EDUCATIONAL_INQUIRY
            assert segment["specific_condition_name"] == row.was


def test_no_re_topicked_plan_doubles_a_condition_its_own_session_already_holds(corpus):
    """A session covering one condition twice is what a re-topick has to avoid."""
    for cohort, rows in AS_THE_PLAN_SHOULD_READ.items():
        _, _, seeds = corpus[cohort]
        for row in rows:
            if row.instead is None:
                continue
            session = next(one for one in seeds[row.mrn]["sessions"]
                           if one["session_id"] == row.session)
            named = [one["specific_condition_name"] for one in session["segments"]]
            assert named.count(row.instead) == 1, f"{row.mrn} {row.session}: {named}"


def test_a_record_codes_its_problem_list_and_its_visits_and_not_its_prose(corpus):
    """The reading that passed these seven pooled the prose; this one reads the coded fields."""
    people, emr, _ = corpus["eval"]
    coded = what_the_record_codes(people["EV000080"], emr.get("EV000080"))
    assert it_codes(coded, "Eczema / Atopic Dermatitis")
    assert not it_codes(coded, "Chronic Kidney Disease")


# ---- a visit filed where its own plan can happen -----------------------------------------------


def test_the_setting_roster_is_the_size_the_docstring_states():
    rows = [row for cohort in AS_THE_VISIT_IS_SEEN for row in AS_THE_VISIT_IS_SEEN[cohort]]
    assert len(rows) == VISITS_FILED_WHERE_THEIR_PLAN_CANNOT_HAPPEN


def test_each_moved_visit_is_now_in_the_setting_its_plan_puts_it_in(corpus):
    for cohort, rows in AS_THE_VISIT_IS_SEEN.items():
        _, emr, _ = corpus[cohort]
        for row in rows:
            visit = next(one for one in emr[row.mrn]
                         if one["metadata"]["event_index"] == row.at)
            assert visit["metadata"]["setting"] == row.instead


def test_the_moved_visit_keeps_the_severity_the_corpus_gives_its_illness(corpus):
    """Thirty-nine of the corpus's forty hypertensive urgencies are severe, so severity stands."""
    _, emr, _ = corpus["eval"]
    visit = next(one for one in emr["EV000223"] if one["metadata"]["event_index"] == 17)
    assert visit["metadata"]["severity"] == "Severe"


def test_the_plan_for_a_moved_visit_names_the_setting_it_moved_to(corpus):
    """The setting is written on the visit and on the generator's plan for it, and the viewer
    reads the two against each other."""
    for cohort, rows in AS_THE_VISIT_IS_SEEN.items():
        people, _, _ = corpus[cohort]
        for row in rows:
            planned = next(one for one in people[row.mrn]["expected_event_timeline"]
                           if one["event_index"] == row.at)
            assert planned["care_setting"] == row.instead
            assert FIELDS_THE_MOVED_VISIT_IS_WRITTEN_IN == 2


def test_the_plan_for_the_moved_visit_already_said_so_in_its_own_summary(corpus):
    """What makes the setting the error rather than the severity."""
    people, _, _ = corpus["eval"]
    planned = next(one for one in people["EV000223"]["expected_event_timeline"]
                   if one["event_index"] == 17)
    assert "emergency department" in planned["encounter_summary"].lower()
    assert "admitted" in planned["encounter_summary"].lower()


def test_no_severe_visit_is_held_at_an_outpatient_clinic(corpus):
    """The class the moved visit was the whole of."""
    adrift = [(mrn, one["metadata"]["event_index"])
              for _, (_, emr, _) in corpus.items()
              for mrn, encounters in emr.items()
              for one in encounters
              if one["metadata"].get("severity") == "Severe"
              and one["metadata"].get("setting") == "Outpatient Clinic"]
    assert adrift == []
