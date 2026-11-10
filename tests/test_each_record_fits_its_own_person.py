"""Each record fits the person it describes: their body, their kidney, their age, their life."""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "viz"))

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = (("patients.json", "emr.json"), ("patient_eval.json", "emr_eval.json"))


def _read(filename: str) -> Any:
    """One corpus file."""
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


def test_no_failing_kidney_is_ordered_a_drug_it_cannot_clear():
    """A staged kidney is read across the record; a fallen rate is read at its own visit.

    Stage four or five does not recover, so a drug those kidneys cannot clear is wrong anywhere in
    the record. A filtration rate below thirty can be an acute injury that comes back, and holding
    a drug through the injury and resuming it after is the care rather than the fault: PT000211's
    rate dips to 26 and 29 at two emergency admissions and stands at 65, 107 and 115 at the clinic
    visits that prescribe metformin.

    The route is part of the contraindication. An NSAID is wrong in these records by mouth or by
    needle and right as a gel, because almost none of a topical dose reaches the organ, so each
    row is checked only against the routes it names.
    """
    from sampling.let_the_prescription_suit_the_body_it_is_for import (
        AS_THE_KIDNEY_ALLOWS,
        the_kidney_is_failing_at,
        the_kidney_is_staged_as_failing,
    )

    for patients_file, emr_file in COHORTS:
        emr = _read(emr_file)
        for patient in _read(patients_file):
            encounters = emr.get(patient["mrn_no"]) or []
            staged = the_kidney_is_staged_as_failing(patient, encounters)
            for encounter in encounters:
                if not staged and not the_kidney_is_failing_at(encounter):
                    continue
                for order in encounter.get("medications") or []:
                    for names, _instead, _said, routes in AS_THE_KIDNEY_ALLOWS:
                        if routes and not routes.search(str(order.get("route") or "")):
                            continue
                        assert not re.search(names, str(order.get("drug_name")), re.I), (
                            f"{patient['mrn_no']} E{encounter['metadata']['event_index']}: "
                            f"{order.get('drug_name')}")


def test_a_topical_anti_inflammatory_is_not_what_a_failing_kidney_cannot_take():
    """The route the row names is the route the contraindication is about.

    An oral diclofenac is barred in a record staging a failing kidney and a topical one is not, so
    the row has to distinguish them rather than match the drug's name alone.
    """
    from sampling.let_the_drug_be_one_the_patient_can_take import SYSTEMIC
    from sampling.let_the_prescription_suit_the_body_it_is_for import AS_THE_KIDNEY_ALLOWS

    barred = [routes for names, _instead, _said, routes in AS_THE_KIDNEY_ALLOWS
              if re.search(names, "diclofenac", re.I)]
    assert barred == [SYSTEMIC]
    assert SYSTEMIC.search("oral")
    assert not SYSTEMIC.search("topical")


def test_no_child_is_off_the_growth_curve():
    from sampling.let_each_catastrophe_belong_to_one_life import (
        MEDIAN_HEIGHT_BY_AGE,
        _on_the_curve,
    )
    from data.clinical_reference import MEDIAN_WEIGHT_BY_AGE
    from data.paediatric_reference import (
        A_PRETERM_INDEX_FLOOR,
        WHAT_A_PRETERM_FIRST_YEAR_ALLOWS,
        states_a_preterm_birth,
    )

    for patients_file, _emr_file in COHORTS:
        for patient in _read(patients_file):
            age = float(patient.get("age") or 0)
            height, weight = patient.get("height_cm"), patient.get("weight_kg")
            if age >= 18 or not height or not weight:
                continue
            whole = (json.dumps(patient, ensure_ascii=False)
                     + json.dumps(_read(_emr_file).get(patient["mrn_no"]) or [],
                                  ensure_ascii=False))
            preterm = states_a_preterm_birth(age, whole)
            least = WHAT_A_PRETERM_FIRST_YEAR_ALLOWS if preterm else 0.6
            for held, table, name in ((height, MEDIAN_HEIGHT_BY_AGE, "height"),
                                      (weight, MEDIAN_WEIGHT_BY_AGE, "weight")):
                median = _on_the_curve(age, table)
                assert least * median <= held <= 1.4 * median, (
                    f"{patient['mrn_no']} at {age}: {name} {held} against a median of "
                    f"{median:.1f}")
            index = weight / ((height / 100) ** 2)
            # Roughly the -3SD line of BMI-for-age across childhood. A child whose record says
            # they are malnourished is allowed below it; that is what the record is recording.
            wasted = re.search(r"malnutrition|wasting|marasmus|kwashiorkor|failure to thrive",
                               whole, re.I)
            floor = A_PRETERM_INDEX_FLOOR if preterm else 10.0 if wasted else 11.5
            assert floor <= index <= 32.0, f"{patient['mrn_no']}: body mass index {index:.1f}"


def test_no_adult_note_cites_a_childs_assessment():
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        A_CHILDS_ASSESSMENT,
        A_CHILD_IS_UNDER,
        SOMEBODY_ELSE_S_CHILD,
    )

    for patients_file, emr_file in COHORTS:
        emr = _read(emr_file)
        for patient in _read(patients_file):
            if (patient.get("age") or 0) < A_CHILD_IS_UNDER:
                continue
            if SOMEBODY_ELSE_S_CHILD.search(str(patient.get("consultation_type") or "")):
                continue
            said = json.dumps(emr.get(patient["mrn_no"]) or [], ensure_ascii=False)
            found = A_CHILDS_ASSESSMENT.search(said)
            assert not found, f"{patient['mrn_no']}: {found.group(0) if found else ''}"


def test_no_record_claims_a_dementia_it_does_not_carry():
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        HAS_ONE,
        IT_CLAIMS_A_DEMENTIA,
    )

    for patients_file, emr_file in COHORTS:
        emr = _read(emr_file)
        for patient in _read(patients_file):
            if HAS_ONE.search(json.dumps(patient.get("medical_conditions") or [],
                                         ensure_ascii=False)):
                continue
            said = json.dumps(emr.get(patient["mrn_no"]) or [], ensure_ascii=False)
            assert not IT_CLAIMS_A_DEMENTIA.search(said), patient["mrn_no"]


def test_a_basal_insulin_moves_across_a_course():
    for _patients_file, emr_file in COHORTS:
        for mrn, encounters in _read(emr_file).items():
            doses = [order.get("dosage") for encounter in encounters
                     for order in encounter.get("medications") or []
                     if "glargine" in str(order.get("drug_name")).lower()]
            if len(doses) >= 3:
                assert len(set(doses)) > 1, f"{mrn}: {len(doses)} orders, all {doses[0]}"


def test_a_christian_does_not_carry_a_quranic_education():
    quranic = re.compile(r"Quran", re.I)
    christian = re.compile(r"Christian|Catholic|Protestant|Orthodox|Anglican|Pentecostal|Zion|"
                           r"Methodist|Baptist|Adventist", re.I)
    for patients_file, _emr_file in COHORTS:
        for patient in _read(patients_file):
            culture = patient.get("sociocultural") or {}
            if quranic.search(str(culture.get("education_level") or "")):
                assert not christian.search(str(culture.get("religion") or "")), patient["mrn_no"]


def test_a_household_is_not_described_as_another_peoples():
    peoples = ("Mossi", "Yoruba", "Igbo", "Hausa", "Fulani", "Amhara", "Oromo", "Kikuyu", "Luo",
               "Maasai", "Baganda", "Muganda", "Acholi", "Banyankole", "Banyarwanda", "Zulu",
               "Xhosa", "Basotho", "Tswana", "Shona", "Ndebele", "Bemba", "Akan", "Wolof",
               "Bambara", "Beti", "Bamileke", "Dinka", "Tigrinya", "Berber", "Swahili")
    for patients_file, _emr_file in COHORTS:
        for patient in _read(patients_file):
            culture = patient.get("sociocultural") or {}
            own = str(culture.get("ethnicity") or "").lower()
            household = str(culture.get("household_structure") or "")
            for people in peoples:
                if re.search(rf"\b{people}\b", household):
                    assert people.lower() in own, f"{patient['mrn_no']}: {people} vs {own}"


def test_each_moved_catastrophe_belongs_to_the_body_it_moved_to():
    from sampling.let_each_catastrophe_belong_to_one_life import WHOSE_LIFE_IT_IS

    patients = {patient["mrn_no"]: patient for patient in _read("patients.json")}
    emr = _read("emr.json")
    seeds = _read("session_seeds.json")
    from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
    for life in WHOSE_LIFE_IT_IS:
        mrn = life.recipient.mrn
        patient, encounters = patients.get(mrn), emr.get(mrn) or []
        assert patient is not None, mrn
        # The cap pass may have taken one of these back off again, which is its job.
        assert 0 < len(encounters) <= len(life.event_indices), mrn
        # The old patient's name, age and chronic diseases do not travel with the illness.
        said = json.dumps(encounters, ensure_ascii=False) + json.dumps(seeds.get(mrn) or {},
                                                                       ensure_ascii=False)
        source = patients[life.from_mrn]
        assert str(source["name"]).split()[0] not in said, mrn
        for condition in source.get("medical_conditions") or []:
            if condition in (patient.get("medical_conditions") or []):
                # A disease the moved visit itself establishes is the new patient's own, however
                # much the old patient also had it.
                continue
            assert condition.lower() not in said.lower(), f"{mrn}: {condition}"
        assert str(patient["age"]) in said or life.recipient.age >= 18, mrn
        # Their session is their current one, and it comes after the visits it talks about.
        sessions = (seeds.get(mrn) or {}).get("sessions") or []
        assert sum(1 for session in sessions if session.get("is_current")) == 1, mrn
        for session in sessions:
            when = days_ago(session.get("date_offset") or "")
            for segment in session.get("segments") or []:
                for index in segment.get("linked_emr_event_indices") or []:
                    visit = next(entry for entry in encounters
                                 if entry["metadata"]["event_index"] == index)
                    assert when < days_ago(visit["metadata"]["date_offset"]), mrn


def test_no_note_is_left_without_a_plan():
    for _patients_file, emr_file in COHORTS:
        for mrn, encounters in _read(emr_file).items():
            for encounter in encounters:
                note = (encounter.get("note") or {}).get("note") or {}
                for field, held in note.items():
                    if field == "operative_log" or not isinstance(held, str):
                        continue
                    assert held.strip(), f"{mrn} E{encounter['metadata']['event_index']}: {field}"
