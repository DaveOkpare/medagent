"""A visit has the reason its own record gives, not the one its template brought.

Two visits screened for an illness their problem list already named, seven rehabilitated an
operation their record never coded, and one counselled weight loss to a body mass index of 14.6.
The detectors that found each are held here.
"""

import json
import pathlib
import re

from sampling.let_a_visit_have_the_reason_its_record_gives import (
    AS_THE_DIAGNOSIS_READS,
    AS_THE_HEADER_READS,
    AS_THE_SPEAKER_READS,
    AS_THE_PASSAGE_READS,
    AS_THE_TOPIC_READS,
    A_HISTORY_THE_RECORD_OWES,
    THE_DIAGNOSIS_HIGHLIGHTS,
    THE_NOTE_HIGHLIGHTS,
    THE_SUMMARY,
    the_rehabilitations_with_no_operation_recorded,
    the_screenings_for_an_illness_already_held,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
# Visits where a weight loss is the symptom the patient reported, not advice given to them: a
# chronic pancreatitis, an iron-deficiency anaemia and a relapsed tuberculosis.
A_REPORTED_WEIGHT_LOSS = {("PT000396", 1), ("EV000051", 5), ("EV000164", 18)}
AN_UNDERWEIGHT_BODY_MASS_INDEX = 18.5


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _every_visit():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            for encounter in emr.get(str(patient["mrn_no"])) or []:
                yield patient, encounter


def test_no_visit_screens_for_an_illness_the_record_already_holds():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        assert the_screenings_for_an_illness_already_held(patients, emr) == []


def test_no_rehabilitation_follows_an_operation_the_record_never_recorded():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        assert the_rehabilitations_with_no_operation_recorded(emr) == []


def test_every_recoded_reason_now_reads_the_way_it_was_asked_to():
    for row in AS_THE_DIAGNOSIS_READS:
        _, emr = _cohort(row.cohort)
        visit = next(one for one in emr[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        named = {str(one.get("name")) for one in visit["metadata"]["diagnoses"]}
        assert row.was not in named, (row.mrn, row.at)
        assert row.instead in named, (row.mrn, row.at)
        assert visit["metadata"]["linked_condition"] == row.linked


def test_every_owed_history_is_coded_once():
    for row in A_HISTORY_THE_RECORD_OWES:
        _, emr = _cohort(row.cohort)
        visit = next(one for one in emr[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        named = [str(one.get("name")) for one in visit["metadata"]["diagnoses"]]
        assert named.count(row.name) == 1, (row.mrn, row.at, named)
        coded = [one["icd10_code"] for one in visit["metadata"]["diagnoses"]
                 if str(one.get("name")) == row.name]
        assert coded == [row.code]


def test_every_retyped_passage_now_reads_the_way_it_was_asked_to():
    for row in AS_THE_PASSAGE_READS:
        patients, emr = _cohort(row.cohort)
        held = {str(one["mrn_no"]): one for one in patients}
        written = _where_it_sits(held[row.mrn], emr[row.mrn], row)
        assert row.was not in written, (row.mrn, row.at, row.field)
        assert row.instead in written, (row.mrn, row.at, row.field)


def _where_it_sits(patient, encounters, row):
    entry = next((one for one in patient["expected_event_timeline"]
                  if one["event_index"] == row.at), {})
    if row.field == THE_SUMMARY:
        return str(entry.get("encounter_summary") or "")
    if row.field in (THE_DIAGNOSIS_HIGHLIGHTS, THE_NOTE_HIGHLIGHTS):
        named = ("diagnosis_highlights" if row.field == THE_DIAGNOSIS_HIGHLIGHTS
                 else "note_highlights")
        return " | ".join((entry.get("key_highlights") or {}).get(named) or ())
    visit = next(one for one in encounters if one["metadata"]["event_index"] == row.at)
    return str(visit["note"]["note"][row.field])


def test_every_renamed_conversation_now_reads_the_way_it_was_asked_to():
    for row in AS_THE_TOPIC_READS:
        seeds_file = ("session_seeds.json" if row.cohort == "main"
                      else "session_seeds_eval.json")
        seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
        session = next(one for one in seeds[row.mrn]["sessions"]
                       if str(one["session_id"]) == row.session)
        segment = next(one for one in session["segments"]
                       if str(one["segment_id"]) == row.segment)
        assert str(segment["specific_condition_name"]) == row.instead


def test_no_retyped_passage_overlaps_the_reading_that_replaces_it():
    for row in AS_THE_PASSAGE_READS:
        assert row.was not in row.instead, row.was
        assert row.instead not in row.was, row.instead


IT_ADVISES_LOSING_WEIGHT = re.compile(
    r"weight[‑\- ]loss goal|lose 5|5–7 ?%\s*of body weight|weight reduction"
    r"|modest weight[‑\- ]loss goal", re.IGNORECASE)
A_BODY_MASS_INDEX = re.compile(r"body mass index of ([\d.]+)|BMI ([\d.]+)", re.IGNORECASE)


def _the_body_mass_index_of(patient, encounter):
    vitals = encounter.get("vitals") or {}
    weight, height = vitals.get("weight_kg"), vitals.get("height_cm")
    if weight and height:
        return round(float(weight) / (float(height) / 100) ** 2, 1)
    found = A_BODY_MASS_INDEX.search(json.dumps(encounter.get("note"), ensure_ascii=False))
    return float(found.group(1) or found.group(2)) if found else None


def test_no_underweight_patient_is_advised_to_lose_weight():
    for patient, encounter in _every_visit():
        said = json.dumps(encounter.get("note"), ensure_ascii=False)
        if not IT_ADVISES_LOSING_WEIGHT.search(said):
            continue
        index = _the_body_mass_index_of(patient, encounter)
        assert index is None or index >= AN_UNDERWEIGHT_BODY_MASS_INDEX, (
            patient["mrn_no"], encounter["metadata"]["event_index"], index)


def test_the_visits_that_report_a_weight_loss_still_report_it():
    """Four visits looked like the fault and were the symptom; they are left as they were."""
    reported = set()
    for patient, encounter in _every_visit():
        said = json.dumps(encounter.get("note"), ensure_ascii=False)
        if "weight loss" in said.lower():
            reported.add((str(patient["mrn_no"]), encounter["metadata"]["event_index"]))
    assert A_REPORTED_WEIGHT_LOSS <= reported, A_REPORTED_WEIGHT_LOSS - reported


def _a_visit(offset, at, *coded):
    return {"metadata": {"date_offset": offset, "event_index": at, "mrn_no": "PT000000",
                         "diagnoses": [{"name": one, "icd10_code": "Z00"} for one in coded]}}


def test_a_rehabilitation_with_an_operation_behind_it_is_not_reported():
    emr = {"PT000000": [_a_visit("-200 days", 1, "Closed femoral shaft fracture"),
                        _a_visit("-150 days", 2, "Rehabilitation after orthopaedic surgery")]}
    assert the_rehabilitations_with_no_operation_recorded(emr) == []


def test_a_rehabilitation_with_a_history_of_the_operation_is_not_reported():
    emr = {"PT000000": [_a_visit("-150 days", 2, "Rehabilitation after orthopaedic surgery",
                                 "Personal history of a lower-limb fracture, internally fixed")]}
    assert the_rehabilitations_with_no_operation_recorded(emr) == []


def test_a_rehabilitation_with_nothing_behind_it_is_reported():
    emr = {"PT000000": [_a_visit("-150 days", 2, "Rehabilitation after orthopaedic surgery")]}
    assert the_rehabilitations_with_no_operation_recorded(emr) == [("PT000000", 2)]


def test_an_operation_after_the_rehabilitation_does_not_explain_it():
    emr = {"PT000000": [_a_visit("-150 days", 1, "Rehabilitation after orthopaedic surgery"),
                        _a_visit("-100 days", 2, "Closed femoral shaft fracture")]}
    assert the_rehabilitations_with_no_operation_recorded(emr) == [("PT000000", 1)]


def test_an_operation_years_before_does_not_explain_it():
    emr = {"PT000000": [_a_visit("-3 years", 1, "Closed femoral shaft fracture"),
                        _a_visit("-150 days", 2, "Rehabilitation after orthopaedic surgery")]}
    assert the_rehabilitations_with_no_operation_recorded(emr) == [("PT000000", 2)]


def test_a_screening_for_an_illness_nobody_has_is_not_reported():
    patients = [{"mrn_no": "PT000000", "medical_conditions": ["Hypertension"]}]
    emr = {"PT000000": [_a_visit("-10 days", 1, "Screening for diabetes mellitus")]}
    assert the_screenings_for_an_illness_already_held(patients, emr) == []


def test_a_screening_for_an_illness_the_list_names_is_reported():
    patients = [{"mrn_no": "PT000000", "medical_conditions": ["Type 2 Diabetes Mellitus"]}]
    emr = {"PT000000": [_a_visit("-10 days", 1, "Screening for diabetes mellitus")]}
    assert the_screenings_for_an_illness_already_held(patients, emr) == [
        ("PT000000", 1, "diabetes mellitus")]


def test_every_retyped_header_now_reads_the_way_it_was_asked_to():
    for row in AS_THE_HEADER_READS:
        patients, _ = _cohort(row.cohort)
        patient = next(one for one in patients if str(one["mrn_no"]) == row.mrn)
        assert str(patient[row.field]) == row.instead


def test_no_retyped_header_names_an_illness_the_record_does_not_hold():
    """The proxy line's illness has to be one the problem list or a visit holds."""
    for row in AS_THE_HEADER_READS:
        patients, emr = _cohort(row.cohort)
        patient = next(one for one in patients if str(one["mrn_no"]) == row.mrn)
        said = str(patient[row.field]).lower()
        held = (" ".join(str(one) for one in patient.get("medical_conditions") or ())
                + json.dumps(emr.get(row.mrn), ensure_ascii=False)).lower()
        for word in re.findall(r"[a-z]{5,}", said):
            if word in ("presenting", "behalf", "mother", "father", "daughter", "under",
                        "treatment", "elderly", "parent", "patient"):
                continue
            assert word in held, (row.mrn, word)


def test_every_retyped_brief_now_gives_the_speaker_its_header_does():
    for row in AS_THE_SPEAKER_READS:
        seeds_file = ("session_seeds.json" if row.cohort == "main"
                      else "session_seeds_eval.json")
        seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
        session = next(one for one in seeds[row.mrn]["sessions"]
                       if str(one["session_id"]) == row.session)
        segment = next(one for one in session["segments"]
                       if str(one["segment_id"]) == row.segment)
        assert row.was not in str(segment["details"])
        assert row.instead in str(segment["details"])
        patients, _ = _cohort(row.cohort)
        patient = next(one for one in patients if str(one["mrn_no"]) == row.mrn)
        assert patient["consultation_type"] == "Patient querying for self"
        assert not patient.get("proxy_details")
