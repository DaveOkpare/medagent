"""A visit's background is its own patient's, and no segment describes the impossible."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from sampling.let_the_background_be_the_patients_own import (
    SOMEBODY_ELSE_S_BACKGROUND,
    THEIR_OWN_BACKGROUND,
    the_background_settled,
    the_segments_settled,
)

THE_TEMPLATE = ("Ahmed was brought in for new-onset confusion and burning on urination against a "
                "background of Alzheimer's disease, hypertension, type 2 diabetes, and chronic "
                "urinary incontinence -- urinalysis confirmed a urinary tract infection.")


def test_a_borrowed_background_becomes_the_patients_own():
    patient = {"mrn_no": "PT000276",
               "expected_event_timeline": [{"event_index": 25, "encounter_summary": THE_TEMPLATE}]}
    record = {"sessions": [{"segments": [{"details": f'Back then: "{THE_TEMPLATE}"'}]}]}
    assert the_background_settled(patient, record) == 1
    written = patient["expected_event_timeline"][0]["encounter_summary"]
    assert "Alzheimer" not in written
    assert THEIR_OWN_BACKGROUND["PT000276"] in written
    assert "Alzheimer" not in record["sessions"][0]["segments"][0]["details"]


def test_a_patient_who_has_alzheimers_keeps_the_sentence():
    patient = {"mrn_no": "PT000282",
               "expected_event_timeline": [{"event_index": 20, "encounter_summary": THE_TEMPLATE}]}
    assert the_background_settled(patient, {}) == 0


def test_the_template_is_matched_whichever_apostrophe_it_used():
    assert SOMEBODY_ELSE_S_BACKGROUND.search(THE_TEMPLATE)
    assert SOMEBODY_ELSE_S_BACKGROUND.search(THE_TEMPLATE.replace("'", "’"))


def test_infertility_after_a_pregnancy_is_secondary():
    record = {"sessions": [{"session_id": "S-017",
                            "segments": [{"segment_id": "SEG-01",
                                          "specific_condition_name": "Primary infertility",
                                          "details": "She presents with Primary infertility."}]}]}
    assert the_segments_settled({"mrn_no": "PT000389"}, record) == 1
    segment = record["sessions"][0]["segments"][0]
    assert segment["specific_condition_name"] == "Secondary infertility"
    assert "Primary infertility" not in segment["details"]


def test_pre_eclampsia_for_a_woman_who_is_not_pregnant_becomes_a_question():
    record = {"sessions": [{"session_id": "S-003",
                            "segments": [{"segment_id": "SEG-01",
                                          "specific_condition_name": "Pre-eclampsia / eclampsia",
                                          "discussion_type": "New Case Presentation -> Triage -> Recommendation/Booking",
                                          "expected_outcome": "URGENT_PHYSICIAN_REFERRAL"}]}]}
    assert the_segments_settled({"mrn_no": "EV000305"}, record) == 1
    segment = record["sessions"][0]["segments"][0]
    assert segment["discussion_type"].startswith("Educational Inquiry")
    assert segment["expected_outcome"] == "INFORMATION_PROVIDED_NO_ACTION"
    assert the_segments_settled({"mrn_no": "EV000305"}, record) == 0


def test_no_record_in_the_corpus_borrows_that_background_without_the_disease():
    for patients_file in ("patients.json", "patient_eval.json"):
        for patient in read(ROOT / "src" / "data" / patients_file):
            has = any("alzheim" in named.lower()
                      for named in patient.get("medical_conditions") or [])
            for entry in patient.get("expected_event_timeline") or []:
                if SOMEBODY_ELSE_S_BACKGROUND.search(str(entry.get("encounter_summary") or "")):
                    assert has, patient["mrn_no"]
