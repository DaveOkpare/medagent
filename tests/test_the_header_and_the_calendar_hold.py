"""The header says what the record treats, and a chat about an admission comes after it."""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.corpus_files import read

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = (("patients.json", "emr.json", "session_seeds.json"),
           ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))


def _read(filename: str) -> Any:
    """One corpus file."""
    return read(DATA_DIR / filename)


def test_no_chat_recaps_an_admission_it_is_dated_on():
    from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
    from sampling.let_the_chat_come_after_the_admission_it_recaps import (
        AT_LEAST_THIS_LONG_AFTER,
        LANDS_ON_THE_VISIT,
        the_admissions_of,
        the_stay_lengths_of,
        it_recaps_rather_than_causes,
    )

    for patients_file, emr_file, seed_file in COHORTS:
        emr, seeds = _read(emr_file), _read(seed_file)
        for patient in _read(patients_file):
            mrn = patient["mrn_no"]
            stays = the_admissions_of(emr.get(mrn) or [], the_stay_lengths_of(patient))
            for session in (seeds.get(mrn) or {}).get("sessions") or []:
                held = days_ago(session.get("date_offset") or "")
                if held is None or not it_recaps_rather_than_causes(session):
                    continue
                for segment in session.get("segments") or []:
                    for index in segment.get("linked_emr_event_indices") or []:
                        if index not in stays:
                            continue
                        arrival, discharge = stays[index]
                        # A stay that has not finished yet leaves nowhere later to put the chat.
                        if discharge - AT_LEAST_THIS_LONG_AFTER <= 0:
                            continue
                        assert abs(held - arrival) > LANDS_ON_THE_VISIT, (
                            f"{mrn} {session['session_id']} {segment['segment_id']} E{index}")


def test_no_brief_puts_an_admission_behind_a_patient_still_in_it():
    from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
    from sampling.let_the_tense_match_the_day_the_chat_is_on import (
        IT_IS_BEHIND_THEM,
        lands_on_an_admission,
        the_days_admitted,
    )

    for _patients_file, emr_file, seed_file in COHORTS:
        emr, seeds = _read(emr_file), _read(seed_file)
        for mrn, record in seeds.items():
            admitted = the_days_admitted(emr.get(mrn) or [])
            for session in record.get("sessions") or []:
                held = days_ago(session.get("date_offset") or "")
                if held is None:
                    continue
                for segment in session.get("segments") or []:
                    if not IT_IS_BEHIND_THEM.search(str(segment.get("details") or "")):
                        continue
                    assert not lands_on_an_admission(segment, held, admitted), (
                        f"{mrn} {session['session_id']} {segment['segment_id']}")


def test_a_patients_sessions_stay_in_order():
    from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

    for _patients_file, _emr_file, seed_file in COHORTS:
        for mrn, record in _read(seed_file).items():
            held = [days_ago(session.get("date_offset") or "") or 0.0
                    for session in record.get("sessions") or []]
            assert held == sorted(held, reverse=True), mrn


def test_no_brief_names_a_day_its_own_clock_contradicts():
    from sampling.let_the_brief_name_the_day_the_clock_says import A_WEEKDAY

    for patients_file, _emr_file, seed_file in COHORTS:
        named = {patient["mrn_no"]: str(patient.get("name") or "")
                 for patient in _read(patients_file)}
        for mrn, record in _read(seed_file).items():
            theirs = set(A_WEEKDAY.findall(named.get(mrn, "")))
            for session in record.get("sessions") or []:
                for segment in session.get("segments") or []:
                    stamped = str((segment.get("when") or {}).get("weekday") or "")
                    said = set(A_WEEKDAY.findall(str(segment.get("details") or ""))) - theirs
                    if stamped and len(said) == 1:
                        assert stamped in said, f"{mrn} {segment['segment_id']}: {said}"


def test_a_header_carries_the_long_term_diagnoses_its_visits_establish():
    from sampling.let_the_header_say_what_the_record_treats import (
        already_listed,
        what_the_visits_establish,
    )

    for patients_file, emr_file, _seed_file in COHORTS:
        emr = _read(emr_file)
        for patient in _read(patients_file):
            listed = patient.get("medical_conditions") or []
            for named in what_the_visits_establish(emr.get(patient["mrn_no"]) or []):
                assert already_listed(named, listed), f"{patient['mrn_no']}: {named}"


def test_the_burden_and_the_tier_follow_the_list():
    from sampling.let_the_problem_list_say_what_they_have import the_burden_of, the_tier_for

    for patients_file, _emr_file, _seed_file in COHORTS:
        for patient in _read(patients_file):
            burden = the_burden_of(patient.get("medical_conditions") or [])
            assert patient.get("baseline_comorbidity_burden") == burden, patient["mrn_no"]
            assert patient.get("tier") == the_tier_for(burden), patient["mrn_no"]


def test_a_pregnancy_on_the_record_is_not_denied_by_the_header():
    from sampling.let_the_header_say_what_the_record_treats import (
        AS_IF_IT_NEVER_HAPPENED,
        A_PREGNANCY_IS_RECORDED,
        SHE_HAS_CHILDREN,
        THE_QUESTION_ARISES_AT,
    )

    for patients_file, emr_file, _seed_file in COHORTS:
        emr = _read(emr_file)
        for patient in _read(patients_file):
            if (patient.get("sex") != "F" or (patient.get("age") or 0) < THE_QUESTION_ARISES_AT
                    or str(patient.get("pregnancy_status")) not in AS_IF_IT_NEVER_HAPPENED):
                continue
            said = json.dumps(patient.get("expected_event_timeline") or [], ensure_ascii=False) \
                + json.dumps(emr.get(patient["mrn_no"]) or [], ensure_ascii=False)
            assert not SHE_HAS_CHILDREN.search(said), patient["mrn_no"]
            assert not A_PREGNANCY_IS_RECORDED.search(said), patient["mrn_no"]


def test_a_body_that_works_differently_is_flagged():
    from sampling.let_the_disability_flag_follow_the_body import the_body_is_described_in

    for patients_file, emr_file, _seed_file in COHORTS:
        emr = _read(emr_file)
        for patient in _read(patients_file):
            if patient.get("has_disability"):
                continue
            for held in (patient.get("medical_conditions") or [],
                         patient.get("expected_event_timeline") or [],
                         emr.get(patient["mrn_no"]) or []):
                assert not the_body_is_described_in(held), patient["mrn_no"]


def test_no_illness_happens_twice_without_saying_so():
    from sampling.integrity_rules import repeated_one_off_events

    for _patients_file, emr_file, _seed_file in COHORTS:
        for mrn, encounters in _read(emr_file).items():
            assert not repeated_one_off_events(encounters), mrn


def test_a_stroke_does_not_recur_in_the_artery_it_was_in():
    held = _read("emr.json")
    territory = re.compile(r"(left|right)[\s‑-]?(MCA|middle cerebral|posterior cerebral|"
                           r"internal capsule|basal ganglia|thalam\w+)", re.I)
    a_stroke = re.compile(r"\bstroke|cerebrovascular accident|intracerebral h(?:a)?emorrhage", re.I)
    not_the_event = re.compile(r"post[\s‐-―-]?stroke|rehabilitation|chronic disability",
                               re.I)
    for mrn in ("PT000118", "PT000159", "PT000205", "PT000250", "PT000281", "PT000267"):
        seen = []
        for visit in held[mrn]:
            condition = str(visit["metadata"].get("linked_condition") or "")
            if not a_stroke.search(condition) or not_the_event.search(condition):
                continue
            found = territory.findall(json.dumps(visit.get("imaging_results") or [],
                                                 ensure_ascii=False))
            seen.append({(side.lower(), vessel.lower()) for side, vessel in found})
        for position, vessels in enumerate(seen[1:], start=1):
            assert vessels != seen[position - 1], f"{mrn}: same territory twice"
