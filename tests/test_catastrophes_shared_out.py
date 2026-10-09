"""Giving a patient's surplus catastrophes to the people they should have happened to."""

from typing import Any, Dict, List, Optional

import pytest

from sampling.disperse_catastrophe_clusters import Recipient
from sampling.share_out_the_catastrophes import (
    AND_NEVER_TWO_WITHIN_DAYS,
    A_PATIENT_CARRIES_AT_MOST,
    Episode,
    Somebody,
    WhoTheCorpusKnows,
    _is_long_term,
    _who_holds_the_consultation,
    a_name_among,
    an_age_the_illness_occurs_at,
    background_from,
    catastrophes_of,
    dispatched_to,
    how_they_are_named,
    is_clustered,
    kept_by,
    shared_out,
    spoken_as,
    the_next_record_number,
    what_the_corpus_knows,
    work_in,
)

CHOLERA = "Cholera with severe dehydration"
TYPHOID = "Typhoid fever with intestinal perforation"


def visit(index: int, offset: str, diagnosis: str, severity: str = "Life Threatening",
          setting: str = "Inpatient Ward", weight: Optional[float] = 62.0) -> Dict[str, Any]:
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": offset,
                         "severity": severity, "setting": setting,
                         "diagnoses": [{"name": name} for name in diagnosis.split(" | ")]},
            "vitals": {"weight_kg": weight}, "note": {"note": {"subjective": "Seen today."}},
            "lab_results": []}


def episode(days: float, index: int = 1, condition: str = CHOLERA,
            weight: Optional[float] = 62.0) -> Episode:
    return Episode(days, index, condition, weight)


def corpus_knowing(*people: Somebody) -> WhoTheCorpusKnows:
    return WhoTheCorpusKnows({}, (), tuple(people), ())


# ---- which visits are catastrophes ---------------------------------------------------------------


def test_a_life_threatening_visit_is_a_catastrophe() -> None:
    assert len(catastrophes_of([visit(1, "-2 months", CHOLERA)])) == 1


def test_a_visit_in_intensive_care_is_a_catastrophe_whatever_its_severity() -> None:
    found = catastrophes_of([visit(1, "-2 months", CHOLERA, severity="Moderate", setting="ICU / Intensive Care")])
    assert len(found) == 1


def test_an_ordinary_visit_is_not_a_catastrophe() -> None:
    assert catastrophes_of([visit(1, "-2 months", "Common cold", severity="Mild")]) == []


def test_a_visit_with_no_readable_date_is_passed_over() -> None:
    assert catastrophes_of([visit(1, "", CHOLERA)]) == []


def test_catastrophes_come_back_most_recent_first() -> None:
    found = catastrophes_of([visit(1, "-2 years", CHOLERA), visit(2, "-1 month", TYPHOID)])
    assert [item.event_index for item in found] == [2, 1]


# ---- which patients are piling them up -----------------------------------------------------------


def test_two_unrelated_catastrophes_inside_a_year_is_a_pile_up() -> None:
    patient = {"medical_conditions": []}
    assert is_clustered(patient, [episode(300.0, 1, CHOLERA), episode(60.0, 2, TYPHOID)])


def test_two_catastrophes_years_apart_are_a_life() -> None:
    patient = {"medical_conditions": []}
    assert not is_clustered(patient, [episode(1000.0, 1, CHOLERA), episode(60.0, 2, TYPHOID)])


def test_the_same_illness_twice_is_a_relapse_not_a_pile_up() -> None:
    patient = {"medical_conditions": []}
    assert not is_clustered(patient, [episode(300.0, 1, CHOLERA), episode(60.0, 2, CHOLERA)])


def test_a_problem_list_that_explains_severe_illness_is_left_alone() -> None:
    patient = {"medical_conditions": ["Sickle Cell Disease", "Chronic kidney disease"]}
    assert not is_clustered(patient, [episode(300.0, 1, CHOLERA), episode(60.0, 2, TYPHOID)])


def test_a_patient_with_no_catastrophes_is_not_clustered() -> None:
    assert not is_clustered({"medical_conditions": []}, [])


# ---- what the patient keeps ----------------------------------------------------------------------


def test_a_patient_keeps_no_more_than_the_cap() -> None:
    episodes = [episode(100.0, 1), episode(600.0, 2), episode(1200.0, 3), episode(2000.0, 4)]
    assert len(kept_by({"medical_conditions": []}, episodes)) == A_PATIENT_CARRIES_AT_MOST


def test_a_patient_never_keeps_two_inside_one_year() -> None:
    episodes = [episode(10.0, 1), episode(60.0, 2), episode(900.0, 3)]
    kept = kept_by({"medical_conditions": []}, episodes)
    assert len(kept) == 2
    assert abs(kept[0].days - kept[1].days) >= AND_NEVER_TWO_WITHIN_DAYS


def test_the_most_recent_catastrophe_is_the_one_kept() -> None:
    episodes = [episode(10.0, 1), episode(60.0, 2)]
    assert kept_by({"medical_conditions": []}, episodes)[0].event_index == 1


def test_a_catastrophe_the_problem_list_explains_is_kept_first() -> None:
    episodes = [episode(10.0, 1, TYPHOID), episode(900.0, 2, "Sickle cell crisis, severe")]
    kept = kept_by({"medical_conditions": ["Sickle cell"]}, episodes)
    assert kept[0].event_index == 2


def test_a_catastrophe_a_conversation_reached_stays_whatever_the_cap_says() -> None:
    episodes = [episode(10.0, 1), episode(20.0, 2), episode(30.0, 3)]
    kept = kept_by({"medical_conditions": []}, episodes, anchored=[episodes[2]])
    assert episodes[2] in kept


# ---- which catastrophes a conversation reached ---------------------------------------------------


def _record(offset: str, condition: str, outcome: str = "SELF_CARE") -> Dict[str, Any]:
    return {"sessions": [{"session_id": "S-001", "date_offset": offset, "segments": [
        {"segment_id": "SEG-01", "specific_condition_name": condition,
         "severity": "Life Threatening", "expected_outcome": outcome}]}]}


def test_an_admission_a_fortnight_after_a_chat_about_it_is_anchored() -> None:
    assert dispatched_to(_record("-70 days", CHOLERA), [episode(60.0)])


def test_an_admission_a_chat_never_mentioned_is_not_anchored() -> None:
    assert dispatched_to(_record("-70 days", "Ingrown toenail"), [episode(60.0)]) == []


def test_an_admission_long_after_the_chat_is_not_anchored() -> None:
    assert dispatched_to(_record("-400 days", CHOLERA), [episode(60.0)]) == []


def test_an_admission_before_the_chat_is_not_anchored() -> None:
    assert dispatched_to(_record("-30 days", CHOLERA), [episode(60.0)]) == []


def test_an_illness_the_two_records_spell_differently_still_matches() -> None:
    """One record codes an anaphylaxis and the next an anaphylactic shock."""
    assert dispatched_to(_record("-70 days", "Anaphylaxis"),
                         [episode(60.0, condition="Anaphylactic shock")])


# ---- grouping into new patients ------------------------------------------------------------------


def test_one_person_may_carry_two_catastrophes_a_year_apart() -> None:
    assert shared_out([episode(100.0, 1), episode(900.0, 2)]) == [[episode(100.0, 1), episode(900.0, 2)]]


def test_two_catastrophes_inside_a_year_need_two_people() -> None:
    assert len(shared_out([episode(100.0, 1), episode(200.0, 2)])) == 2


def test_nobody_carries_more_than_the_cap() -> None:
    groups = shared_out([episode(100.0 + 400 * step, step) for step in range(5)])
    assert all(len(group) <= A_PATIENT_CARRIES_AT_MOST for group in groups)


def test_nothing_to_share_out_makes_nobody() -> None:
    assert shared_out([]) == []


# ---- who the new person is -----------------------------------------------------------------------


def test_a_name_is_drawn_from_people_of_the_same_country_and_sex() -> None:
    known = corpus_knowing(Somebody("Kenyan", "F", 30, "Achieng", "Adhiambo", "Trader", "Luo"),
                           Somebody("Kenyan", "M", 30, "Kipchoge", "Kiptoo", "Farmer", "Kalenjin"))
    given, family = known.names_for("Kenyan", "M")
    assert given == ("Kipchoge",)
    assert set(family) == {"Adhiambo", "Kiptoo"}


def test_a_country_with_nobody_of_that_sex_falls_back_to_the_country() -> None:
    known = corpus_knowing(Somebody("Kenyan", "F", 30, "Achieng", "Adhiambo", "Trader", "Luo"))
    assert known.names_for("Kenyan", "M")[0] == ("Achieng",)


def test_a_name_is_drawn_from_the_people_before_the_country() -> None:
    """Nigeria's pool would cross a Hausa given name with an Igbo family one, which is nobody."""
    import random

    known = corpus_knowing(Somebody("Nigerian", "M", 40, "Usman", "Garba", "Trader", "Hausa"),
                           Somebody("Nigerian", "M", 40, "Emeka", "Okafor", "Farmer", "Igbo"))
    assert a_name_among(None, ("Igbo", "Nigerian", "M"), known, random.Random(1), set()) == \
        "Emeka Okafor"
    assert a_name_among(None, ("Hausa", "Nigerian", "M"), known, random.Random(1), set()) == \
        "Usman Garba"


def test_a_people_the_corpus_barely_knows_falls_back_to_the_country() -> None:
    import random

    known = corpus_knowing(Somebody("Nigerian", "M", 40, "Usman", "Garba", "Trader", "Hausa"),
                           Somebody("Nigerian", "M", 40, "Emeka", "Okafor", "Farmer", "Igbo"))
    drawn = a_name_among(None, ("Tiv", "Nigerian", "M"), known, random.Random(1), set())
    assert drawn is not None


def test_work_is_drawn_from_people_of_about_that_age() -> None:
    known = corpus_knowing(Somebody("Kenyan", "M", 10, "A", "B", "Pupil"),
                           Somebody("Kenyan", "M", 44, "C", "D", "Architect"))
    assert known.work_at("Kenyan", 11) == ("Pupil",)
    assert known.work_at("Kenyan", 45) == ("Architect",)


def test_work_is_never_the_work_the_old_patient_does() -> None:
    import random

    known = corpus_knowing(Somebody("Kenyan", "M", 40, "A", "B", "Architect"),
                           Somebody("Kenyan", "M", 40, "C", "D", "Farmer"))
    assert work_in(("Kenyan", 40), known, random.Random(1), "Architect") == "Farmer"


def test_an_illness_only_children_get_does_not_move_to_an_adult() -> None:
    import random

    known = WhoTheCorpusKnows({"wilms tumour": (2, 7)}, (), (), ())
    age = an_age_the_illness_occurs_at([episode(100.0, 1, "Wilms tumour")], 53, known, random.Random(1))
    assert 2 <= age <= 7


def test_a_body_of_eight_kilograms_is_not_given_a_six_year_old() -> None:
    import random

    known = WhoTheCorpusKnows({}, ((8.0, 1), (9.0, 1), (40.0, 12)), (), ())
    age = an_age_the_illness_occurs_at([episode(100.0, 1, CHOLERA, weight=8.3)], 40,
                                       known, random.Random(1), weight_kg=8.3)
    assert age <= 2


def test_nobody_is_younger_than_the_oldest_visit_moving_to_them() -> None:
    import random

    age = an_age_the_illness_occurs_at([episode(2000.0, 1)], 6, corpus_knowing(), random.Random(1))
    assert age >= 6


def test_a_child_does_not_hold_their_own_consultation() -> None:
    held = _who_holds_the_consultation(Recipient("PT1", "A B", 7, "F", "x", "y", "z"),
                                       {"consultation_type": "Patient querying for self"})
    assert held["consultation_type"].startswith("Mother")
    assert "7-year-old daughter" in held["proxy_details"]


def test_an_adult_keeps_whoever_spoke_in_the_old_record() -> None:
    held = _who_holds_the_consultation(Recipient("PT1", "A B", 70, "F", "x", "y", "z"),
                                       {"consultation_type": "Adult child querying for an elderly parent",
                                        "proxy_details": "Daughter attends"})
    assert held["consultation_type"] == "Adult child querying for an elderly parent"


def test_a_parent_stops_speaking_for_a_grown_patient() -> None:
    held = _who_holds_the_consultation(Recipient("PT1", "A B", 40, "M", "x", "y", "z"),
                                       {"consultation_type": "Mother / Father querying for her child"})
    assert held["consultation_type"] == "Patient querying for self"
    assert held["proxy_details"] is None


# ---- the record the new person is given ----------------------------------------------------------


def test_a_lasting_diagnosis_goes_on_the_problem_list() -> None:
    known = corpus_knowing()
    moved = [visit(1, "-2 months", f"{CHOLERA} | Type 2 Diabetes Mellitus")]
    assert background_from(moved, [episode(60.0)], {}, known) == ["Type 2 Diabetes Mellitus"]


def test_the_catastrophe_itself_is_not_a_problem_list_entry() -> None:
    known = corpus_knowing()
    moved = [visit(1, "-2 months", CHOLERA)]
    assert background_from(moved, [episode(60.0)], {}, known) == []


def test_a_disease_the_moved_note_assumes_moves_with_the_note() -> None:
    known = corpus_knowing()
    moved = [visit(1, "-2 months", CHOLERA)]
    moved[0]["note"]["note"]["subjective"] = "Known epilepsy, on carbamazepine."
    source = {"medical_conditions": ["Epilepsy"]}
    assert background_from(moved, [episode(60.0)], source, known) == ["Epilepsy"]


def test_a_disease_the_moved_note_never_mentions_stays_behind() -> None:
    known = corpus_knowing()
    source = {"medical_conditions": ["Epilepsy"]}
    assert background_from([visit(1, "-2 months", CHOLERA)], [episode(60.0)], source, known) == []


def test_a_crisis_is_not_mistaken_for_the_disease_it_is_a_crisis_of() -> None:
    known = corpus_knowing()
    assert not _is_long_term("Diabetic ketoacidosis in type 1 diabetes", known)


def test_a_standing_diagnosis_is_recognised_however_the_visit_worded_it() -> None:
    assert _is_long_term("Type 2 Diabetes Mellitus", corpus_knowing())


# ---- making the record speak the new patient's name ----------------------------------------------


def test_the_moved_notes_call_the_new_patient_by_their_own_name() -> None:
    named = how_they_are_named({"name": "Rose Namusoke", "age": 53},
                               Recipient("PT1", "Grace Atim", 38, "F", "x", "y", "z"))
    assert spoken_as("Rose Namusoke is a 53-year-old woman.", named) == "Grace Atim is a 38-year-old woman."


def test_a_given_name_on_its_own_is_rewritten_too() -> None:
    named = how_they_are_named({"name": "Rose Namusoke", "age": 53},
                               Recipient("PT1", "Grace Atim", 38, "F", "x", "y", "z"))
    assert spoken_as("Rose reports fever.", named) == "Grace reports fever."


def test_a_number_that_is_not_an_age_is_left_alone() -> None:
    named = how_they_are_named({"name": "Rose Namusoke", "age": 53},
                               Recipient("PT1", "Grace Atim", 38, "F", "x", "y", "z"))
    assert spoken_as("BP 153/90, 1953 birth year.", named) == "BP 153/90, 1953 birth year."


@pytest.mark.parametrize("written,expected", [
    ("aged 53", "aged 38"), ("53 yo", "38 yo"), ("53F", "38F"), ("53-year-old", "38-year-old"),
])
def test_an_age_is_rewritten_however_it_was_written(written: str, expected: str) -> None:
    named = how_they_are_named({"name": "Rose Namusoke", "age": 53},
                               Recipient("PT1", "Grace Atim", 38, "F", "x", "y", "z"))
    assert spoken_as(written, named) == expected


def test_a_patient_with_no_name_is_rewritten_as_nothing() -> None:
    assert how_they_are_named({"name": "", "age": 53},
                              Recipient("PT1", "Grace Atim", 38, "F", "x", "y", "z")) == []


# ---- record numbers ------------------------------------------------------------------------------


def test_a_new_record_number_is_written_the_way_the_cohort_writes_them() -> None:
    assert the_next_record_number([{"mrn_no": "EV000355"}, {"mrn_no": "EV000012"}]) == ("EV", 356)


def test_a_cohort_with_no_patients_still_gives_a_number() -> None:
    assert the_next_record_number([]) == ("PT", 1)


def test_what_the_corpus_knows_is_read_off_the_corpus() -> None:
    patients = [{"mrn_no": "PT1", "name": "Achieng Adhiambo", "age": 30, "sex": "F",
                 "nationality": "Kenyan", "occupation": "Trader", "weight_kg": 61.0,
                 "medical_conditions": ["Epilepsy"]}]
    known = what_the_corpus_knows(patients, {"PT1": [visit(1, "-2 months", CHOLERA)]})
    assert known.ages_by_weight == ((61.0, 30),)
    assert "Epilepsy" in known.chronic_names
    assert known.names_for("Kenyan", "F") == (("Achieng",), ("Adhiambo",))
