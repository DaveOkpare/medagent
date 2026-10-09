"""Giving each patient a name that belongs to one people rather than two."""

from sampling.give_each_name_one_people import (
    renames_for,
    the_name_that_belongs_to_one_people,
    with_these_words_changed,
)


def patient(name: str, sex: str, ethnicity: str, mrn: str = "PT000100") -> dict:
    return {"mrn_no": mrn, "name": name, "sex": sex, "sociocultural": {"ethnicity": ethnicity}}


def test_two_names_from_one_people_are_left_alone() -> None:
    assert the_name_that_belongs_to_one_people(patient("Folake Adeyemi", "F", "Yoruba"), set()) is None


def test_a_name_the_tables_do_not_know_is_left_alone() -> None:
    assert the_name_that_belongs_to_one_people(patient("Grace Mutesi", "F", "Muganda"), set()) is None


def test_a_single_name_is_left_alone() -> None:
    assert the_name_that_belongs_to_one_people(patient("Folake", "F", "Yoruba"), set()) is None


def test_the_family_name_follows_a_given_name_that_matches_the_ethnicity() -> None:
    given, family = the_name_that_belongs_to_one_people(patient("Folake Chukwu", "F", "Yoruba"), set())
    assert given == "Folake" and family != "Chukwu"


def test_the_given_name_follows_a_family_name_that_matches_the_ethnicity() -> None:
    given, family = the_name_that_belongs_to_one_people(patient("Folake Chukwu", "F", "Igbo"), set())
    assert family == "Chukwu" and given != "Folake"


def test_both_names_follow_an_ethnicity_that_neither_matches() -> None:
    given, family = the_name_that_belongs_to_one_people(patient("Folake Chukwu", "F", "Tiv"), set())
    assert given not in ("Folake", "Chukwu") and family not in ("Folake", "Chukwu")


def test_an_ethnicity_the_tables_do_not_know_leaves_the_given_name_and_moves_the_family() -> None:
    given, family = the_name_that_belongs_to_one_people(patient("Folake Chukwu", "F", "Edo"), set())
    assert (given, family) != ("Folake", "Chukwu")


def test_a_given_name_is_drawn_from_the_patients_own_sex() -> None:
    given, _ = the_name_that_belongs_to_one_people(patient("Folake Chukwu", "F", "Igbo"), set())
    man, _ = the_name_that_belongs_to_one_people(patient("Tunde Chukwu", "M", "Igbo"), set())
    assert given != man


def test_a_name_already_in_the_corpus_is_not_handed_out_again() -> None:
    first = the_name_that_belongs_to_one_people(patient("Folake Chukwu", "F", "Yoruba"), set())
    taken = {" ".join(first)}
    second = the_name_that_belongs_to_one_people(patient("Folake Chukwu", "F", "Yoruba"), taken)
    assert second != first


def test_the_same_patient_is_always_given_the_same_name() -> None:
    one = the_name_that_belongs_to_one_people(patient("Folake Chukwu", "F", "Yoruba"), set())
    two = the_name_that_belongs_to_one_people(patient("Folake Chukwu", "F", "Yoruba"), set())
    assert one == two


def test_renaming_records_what_changed_and_claims_the_new_name() -> None:
    taken: set = set()
    renames = renames_for(patient("Folake Chukwu", "F", "Yoruba"), taken)
    assert list(renames) == ["Chukwu"]
    assert f"Folake {renames['Chukwu']}" in taken


def test_a_rename_reaches_every_string_in_a_record() -> None:
    record = {"name": "Folake Chukwu", "sessions": [{"segments": [{"details": "Chukwu attended."}]}],
              "age": 38}
    settled = with_these_words_changed(record, {"Chukwu": "Adeyemi"})
    assert settled["name"] == "Folake Adeyemi"
    assert settled["sessions"][0]["segments"][0]["details"] == "Adeyemi attended."
    assert settled["age"] == 38


def test_a_rename_matches_whole_words_only() -> None:
    settled = with_these_words_changed({"note": "Chukwuemeka and Chukwu"}, {"Chukwu": "Adeyemi"})
    assert settled["note"] == "Chukwuemeka and Adeyemi"


def test_a_possessive_keeps_its_apostrophe() -> None:
    settled = with_these_words_changed({"note": "Chukwu's wound"}, {"Chukwu": "Adeyemi"})
    assert settled["note"] == "Adeyemi's wound"
