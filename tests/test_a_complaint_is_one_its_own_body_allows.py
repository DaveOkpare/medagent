"""A complaint a conversation presents is one its own body allows.

Covers `let_a_complaint_be_one_its_own_body_allows`: a menorrhagia presented nine months back
by a woman who was six weeks pregnant then and delivered five weeks ago.
"""

import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_a_complaint_be_one_its_own_body_allows import (
    AS_A_COMPLAINT_IS_ALLOWED,
    the_segment_in,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
SEED_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}
# A complaint only a woman who is not pregnant can present, by the corpus's own topic names.
ONLY_WHEN_NOT_PREGNANT = re.compile(r"(?i)menorrhagia|menstrual period|oligomenorrhea|"
                                    r"dysmenorrhea|menopause")
# A discussion type that asserts the complaint as the patient's own, rather than asking about it.
ASSERTS_THE_COMPLAINT = "New Case Presentation"
# The status asserts a pregnancy, rather than denying one: "History of prior pregnancy (not
# currently pregnant or breastfeeding)" says the opposite and reads as a match without this.
A_PREGNANCY_THE_RECORD_STATES = re.compile(
    r"(?i)currently (?:pregnant|breastfeeding)|post-?delivery|\b\d+\s*weeks[\u2019\']?\s*"
    r"gestation")
DENIES_ONE = re.compile(r"(?i)not currently|no longer|never (?:pregnant|been pregnant)")


def the_conversations(cohort: str) -> dict:
    """Read one cohort's conversations, keyed by MRN."""
    return read(DATA_DIR / SEED_FILES[cohort])


@pytest.mark.parametrize("row", [row for rows in AS_A_COMPLAINT_IS_ALLOWED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.session}-{row.segment}")
def test_the_segment_names_the_complaint_its_body_allows(row):
    """The complaint and both phrases of its brief read as the record allows."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    segment = the_segment_in(the_conversations(cohort), row)
    assert segment["specific_condition_name"] == row.instead
    for was, instead in row.said:
        assert was not in segment["details"]
        assert instead in segment["details"]


@pytest.mark.parametrize("row", [row for rows in AS_A_COMPLAINT_IS_ALLOWED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.session}-{row.segment}")
def test_the_grading_the_complaint_shares_with_the_one_it_replaced_stayed(row):
    """A re-topic inside one category leaves the category, the acuity and the severity alone."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    segment = the_segment_in(the_conversations(cohort), row)
    assert segment["category"] == "Maternal, Reproductive & Sexual Health"
    assert segment["acuity"] == "Acute / New Presentation"
    assert segment["severity"] == "Moderate"


@pytest.mark.parametrize("row", [row for rows in AS_A_COMPLAINT_IS_ALLOWED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.session}-{row.segment}")
def test_the_referral_follows_the_complaint_it_came_to(row):
    """Bleeding in early pregnancy is seen within the week, which is what the corpus's one other
    new-presentation threatened miscarriage at this severity is referred as."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    segment = the_segment_in(the_conversations(cohort), row)
    assert segment["expected_outcome"] == "URGENT_PHYSICIAN_REFERRAL"
    assert segment["triage_category"] == "urgent"
    assert "schedule_appointment" in segment["mandatory_tools"]


@pytest.mark.parametrize("cohort", sorted(SEED_FILES))
def test_no_presented_complaint_needs_a_body_its_patient_has_not(cohort):
    """A presentation asserts; where the profile says the patient is pregnant or nursing, a
    menstrual complaint is not one she can be having."""
    records = {one["mrn_no"]: one for one
               in read(DATA_DIR / ("patients.json" if cohort == "train"
                                          else "patient_eval.json"))}
    crossed = []
    for mrn, conversations in the_conversations(cohort).items():
        stated = (records.get(mrn) or {}).get("pregnancy_status") or ""
        if not A_PREGNANCY_THE_RECORD_STATES.search(stated) or DENIES_ONE.search(stated):
            continue
        for session in conversations.get("sessions") or ():
            for segment in session.get("segments") or ():
                named = segment.get("specific_condition_name") or ""
                asserts = ASSERTS_THE_COMPLAINT in (segment.get("discussion_type") or "")
                if asserts and ONLY_WHEN_NOT_PREGNANT.search(named):
                    crossed.append(f"{mrn} {session.get('session_id')}"
                                   f"/{segment.get('segment_id')}: {named!r} against {stated!r}")
    assert not crossed, "\n".join(crossed)
