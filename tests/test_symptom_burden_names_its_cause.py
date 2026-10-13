"""A palliative symptom burden names the disease causing it, not a treated virus."""

import json
import re
from pathlib import Path

import pytest

from sampling.let_the_symptom_burden_name_the_disease_it_causes_it import (
    AS_THE_CONVERSATIONS_CALL_IT,
    THE_DISEASE_BEHIND_IT,
    WAS_CODED,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
# Treatment working: a count this high with nothing detectable does not waste anybody.
A_SUPPRESSED_COUNT = re.compile(r"CD4 486")
A_FAILED_REGIMEN = re.compile(r"despite (?:multiple|being on several) ART regimens", re.I)


@pytest.fixture(scope="module")
def corpus():
    """The training cohort's patients, visits and conversations."""
    return ({p["mrn_no"]: p for p in
             json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))},
            json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8")),
            json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8")))


def test_no_visit_claims_advanced_disease_beside_a_suppressed_count(corpus):
    """The contradiction: wasting, candidiasis and palliative care with a CD4 of 486."""
    patients, emr, seeds = corpus
    for mrn, encounters in emr.items():
        for encounter in encounters:
            named = " ".join(str(one.get("name") or "")
                             for one in (encounter.get("metadata") or {}).get("diagnoses") or [])
            if named not in AS_THE_CONVERSATIONS_CALL_IT and WAS_CODED not in named:
                continue
            written = json.dumps(encounter, ensure_ascii=False)
            assert not A_SUPPRESSED_COUNT.search(written), mrn


def test_each_renamed_visit_codes_the_disease_behind_it(corpus):
    _patients, emr, _seeds = corpus
    for (mrn, event), behind in THE_DISEASE_BEHIND_IT.items():
        encounter = next(one for one in emr[mrn]
                         if int((one.get("metadata") or {}).get("event_index") or 0) == event)
        named = [str(one.get("name") or "")
                 for one in (encounter.get("metadata") or {}).get("diagnoses") or []]
        assert behind.diagnosis in named, f"{mrn} ev{event}"
        assert WAS_CODED not in named


def test_the_renamed_visits_no_longer_say_the_treatment_failed(corpus):
    _patients, emr, seeds = corpus
    for (mrn, _event), _behind in THE_DISEASE_BEHIND_IT.items():
        for holder in (emr[mrn], seeds.get(mrn) or {}):
            assert not A_FAILED_REGIMEN.search(json.dumps(holder, ensure_ascii=False)), mrn


def test_a_standing_disease_the_rename_commits_to_is_on_the_list(corpus):
    patients, _emr, _seeds = corpus
    for (mrn, _event), behind in THE_DISEASE_BEHIND_IT.items():
        listed = patients[mrn].get("medical_conditions") or []
        for standing in behind.adds_to_the_list:
            assert standing in listed, f"{mrn} missing {standing}"


def test_no_recap_of_these_visits_names_another_patient(corpus):
    """One of the summaries opened with a different patient's name."""
    patients, _emr, seeds = corpus
    for (mrn, _event), _behind in THE_DISEASE_BEHIND_IT.items():
        given = str(patients[mrn].get("name") or "").split()[0]
        written = json.dumps(seeds.get(mrn) or {}, ensure_ascii=False)
        for other in ("Theoneste", "Divine", "Faith", "Emmanuel"):
            if other == given:
                continue
            assert f"{other} was seen in clinic with progressive wasting" not in written, mrn


def test_the_conversations_about_them_name_what_the_visit_finds(corpus):
    _patients, _emr, seeds = corpus
    renamed = {mrn for mrn, _event in THE_DISEASE_BEHIND_IT}
    for mrn in renamed:
        for session in (seeds.get(mrn) or {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                assert str(segment.get("specific_condition_name") or "") \
                    not in AS_THE_CONVERSATIONS_CALL_IT, mrn
