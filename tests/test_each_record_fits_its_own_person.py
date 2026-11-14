"""Each record fits the person it describes: their body, their kidney, their age, their life."""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "viz"))

from data.corpus_files import read

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = (("patients.json", "emr.json"), ("patient_eval.json", "emr_eval.json"))


def _read(filename: str) -> Any:
    """One corpus file."""
    return read(DATA_DIR / filename)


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


def test_no_adult_thrush_record_gives_an_infants_feeding_advice():
    """Bottles to sterilise, doses after feeds and a refusal to feed belong to a baby's record."""
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        AN_INFANTS_FEEDING_ADVICE,
        A_CHILD_IS_UNDER,
        A_THRUSH,
    )

    for patients_file, emr_file in COHORTS:
        emr = _read(emr_file)
        for patient in _read(patients_file):
            if (patient.get("age") or 0) < A_CHILD_IS_UNDER:
                continue
            for encounter in emr.get(patient["mrn_no"]) or []:
                said = json.dumps(encounter, ensure_ascii=False)
                if not A_THRUSH.search(said):
                    continue
                found = AN_INFANTS_FEEDING_ADVICE.search(said)
                assert not found, (patient["mrn_no"],
                                   encounter["metadata"].get("event_index"),
                                   found.group(0) if found else "")


def test_no_adult_plan_recites_an_infants_feeding_advice():
    """The planned summary is a second copy, and PT000144's was wrong where its note was right."""
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        AN_INFANTS_FEEDING_ADVICE,
        A_CHILD_IS_UNDER,
        A_THRUSH,
    )

    for patients_file, _emr_file in COHORTS:
        for patient in _read(patients_file):
            if (patient.get("age") or 0) < A_CHILD_IS_UNDER:
                continue
            for planned in patient.get("expected_event_timeline") or []:
                summary = str(planned.get("encounter_summary") or "")
                if not A_THRUSH.search(summary):
                    continue
                found = AN_INFANTS_FEEDING_ADVICE.search(summary)
                assert not found, (patient["mrn_no"], planned.get("event_index"),
                                   found.group(0) if found else "")


def test_an_infants_own_thrush_record_keeps_the_advice_written_for_it():
    """The refusal: three infants carry the same template, where every word of it is right."""
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        AN_INFANTS_FEEDING_ADVICE,
        A_CHILD_IS_UNDER,
        A_THRUSH,
    )

    kept = [patient["mrn_no"]
            for patients_file, _emr_file in COHORTS
            for patient in _read(patients_file)
            if (patient.get("age") or 0) < A_CHILD_IS_UNDER
            for planned in patient.get("expected_event_timeline") or []
            if A_THRUSH.search(str(planned.get("encounter_summary") or ""))
            and AN_INFANTS_FEEDING_ADVICE.search(str(planned.get("encounter_summary") or ""))]
    assert sorted(kept) == ["PT000080", "PT000326", "PT000351"]


def test_an_adults_mouth_is_advised_in_the_corpus_own_words():
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        as_an_adult_mouth_is_advised,
    )

    assert as_an_adult_mouth_is_advised(
        "sterilise feeding bottles after each use") == (
        "sterilise any oral care devices after each use")
    assert as_an_adult_mouth_is_advised(
        "Advise sterilisation of feeding bottles") == (
        "Advise sterilisation of any oral care devices")
    assert as_an_adult_mouth_is_advised("given after feeds.") == "given after meals."
    assert as_an_adult_mouth_is_advised(
        "four times daily after each feed") == "four times daily after each meal"
    assert as_an_adult_mouth_is_advised(
        "soreness and reduced feeding") == "soreness and reduced oral intake"
    assert as_an_adult_mouth_is_advised(
        "Return promptly if refusal to feed") == (
        "Return promptly if inability to maintain nutrition")


def test_a_passage_with_none_of_the_advice_is_returned_unchanged():
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        as_an_adult_mouth_is_advised,
    )

    for written in ("warm compresses before feeds", "watch the infant for poor feeding",
                    "continue exclusive breastfeeding", ""):
        assert as_an_adult_mouth_is_advised(written) == written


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


def test_no_summary_closes_with_advice_for_an_age_its_patient_is_not():
    """The trailing branch belongs to nobody in the room, and no carrier was in its group."""
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        AN_INFANT_IS_UNDER,
        A_BRANCH_FOR_ANOTHER_AGE,
        A_CHILD_IS_UNDER,
    )

    for patients_file, _emr_file in COHORTS:
        for patient in _read(patients_file):
            age = patient.get("age")
            for planned in patient.get("expected_event_timeline") or []:
                found = A_BRANCH_FOR_ANOTHER_AGE.search(
                    str(planned.get("encounter_summary") or ""))
                if not found:
                    continue
                under = (AN_INFANT_IS_UNDER if found.group(1).lower().startswith("infant")
                         else A_CHILD_IS_UNDER)
                assert age is not None and age < under, (
                    patient["mrn_no"], planned.get("event_index"), found.group(0))


def test_a_branch_inside_the_patients_own_treatment_is_left_alone():
    """A parenthesised dose or indication qualifies something the visit did, so it stays."""
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        the_branch_for_another_age_cut,
    )

    kept = ("Diagnosed with Scurvy; ascorbic acid 300 mg daily for 1 month (100 mg in children),"
            " dietary counselling on fruit and vegetables, social support review.")
    patient = {"age": 39, "expected_event_timeline": [{"encounter_summary": kept}]}
    assert the_branch_for_another_age_cut(patient) == 0
    assert patient["expected_event_timeline"][0]["encounter_summary"] == kept


def test_the_trailing_branch_is_cut_and_the_sentence_still_closes():
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        the_branch_for_another_age_cut,
    )

    patient = {"age": 24, "expected_event_timeline": [{"encounter_summary": (
        "Diagnosed with Gastro-oesophageal reflux disease; omeprazole for 8 weeks then step down,"
        " reduce alcohol; in infants, smaller more frequent feeds and upright positioning after"
        " feeds.")}]}
    assert the_branch_for_another_age_cut(patient) == 1
    assert patient["expected_event_timeline"][0]["encounter_summary"] == (
        "Diagnosed with Gastro-oesophageal reflux disease; omeprazole for 8 weeks then step down,"
        " reduce alcohol.")


def test_cutting_a_branch_twice_cuts_it_once():
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        the_branch_for_another_age_cut,
    )

    patient = {"age": 30, "expected_event_timeline": [{"encounter_summary": (
        "Diagnosed with Stress urinary incontinence; pelvic floor training, reduce caffeine;"
        " in children timed voiding and fluid schedule.")}]}
    assert the_branch_for_another_age_cut(patient) == 1
    assert the_branch_for_another_age_cut(patient) == 0


def test_an_infant_keeps_the_branch_written_for_infants():
    """The gate is the patient's own age, not the shape of the clause."""
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        the_branch_for_another_age_cut,
    )

    written = ("Diagnosed with Gastro-oesophageal reflux disease; antacid as needed;"
               " in infants, smaller more frequent feeds and upright positioning after feeds.")
    for age, cuts in ((0.4, 0), (1.5, 0), (13, 1), (24, 1)):
        patient = {"age": age, "expected_event_timeline": [{"encounter_summary": written}]}
        assert the_branch_for_another_age_cut(patient) == cuts, age


def test_a_child_keeps_a_branch_written_for_children():
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        the_branch_for_another_age_cut,
    )

    written = ("Diagnosed with Nocturnal enuresis; reassurance and review;"
               " in children timed voiding and fluid schedule.")
    for age, cuts in ((8, 0), (13, 0), (30, 1)):
        patient = {"age": age, "expected_event_timeline": [{"encounter_summary": written}]}
        assert the_branch_for_another_age_cut(patient) == cuts, age


def test_a_profile_planning_no_visit_reports_nothing_for_the_branch():
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        the_branch_for_another_age_cut,
    )

    assert the_branch_for_another_age_cut({}) == 0
    assert the_branch_for_another_age_cut({"age": 30, "expected_event_timeline": []}) == 0


def test_no_small_child_carries_a_surgical_history_an_adult_life_gave():
    """A stab wound in a six-year-old's past surgical history was inflicted on a toddler."""
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        AS_A_CHILDS_PAST_OPERATION_READS,
        A_PAST_OPERATION_FOR_ANOTHER_LIFE,
        A_STAB_WOUND_NEEDS,
    )

    for patients_file, emr_file in COHORTS:
        emr = _read(emr_file)
        for patient in _read(patients_file):
            age = patient.get("age")
            if age is None or age >= A_STAB_WOUND_NEEDS:
                continue
            said = json.dumps(emr.get(patient["mrn_no"]) or [], ensure_ascii=False)
            assert A_PAST_OPERATION_FOR_ANOTHER_LIFE not in said, patient["mrn_no"]
    assert "infancy" in AS_A_CHILDS_PAST_OPERATION_READS


def test_the_adults_who_share_that_template_keep_their_own_history():
    """The sentence is a template; only the one record whose age cannot carry it moved."""
    from sampling.let_no_template_leak_into_a_record_it_is_not_for import (
        A_PAST_OPERATION_FOR_ANOTHER_LIFE,
        A_STAB_WOUND_NEEDS,
    )

    kept = set()
    for patients_file, emr_file in COHORTS:
        emr = _read(emr_file)
        for patient in _read(patients_file):
            said = json.dumps(emr.get(patient["mrn_no"]) or [], ensure_ascii=False)
            if A_PAST_OPERATION_FOR_ANOTHER_LIFE in said:
                kept.add(patient["mrn_no"])
                assert (patient.get("age") or 0) >= A_STAB_WOUND_NEEDS, patient["mrn_no"]
    assert kept == {"PT000012", "PT000076", "PT000347"}, kept


def test_the_repaired_history_still_explains_the_adhesions_its_visit_argues_from():
    """The laparotomy had to stay: the same visit blames the obstruction on its adhesions."""
    emr = _read("emr.json")
    visit = next(one for one in emr["PT000491"] if one["metadata"]["event_index"] == 2)
    assert "laparotomy in infancy for intussusception" in visit["note"]["note"]["subjective"]
    assert "adhesions from the prior laparotomy" in visit["note"]["note"]["assessment"]
