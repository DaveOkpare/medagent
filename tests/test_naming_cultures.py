"""The people a name places someone among, and the ethnicity that has to agree with it."""

from data.naming_cultures import places_the_person, the_same_people
from sampling.settle_the_ethnicity_to_the_name import settled, the_people_the_name_places


def patient(name: str, ethnicity: str, language: str = "English") -> dict:
    return {"mrn_no": "EV1", "name": name, "nationality": "Nigerian", "language": language,
            "sociocultural": {"ethnicity": ethnicity, "religion": "Roman Catholic"}}


# ---- what a name places ------------------------------------------------------------------------------


def test_a_name_whose_parts_agree_places_the_person():
    assert places_the_person("Emeka Nnamdi") == "Igbo"


def test_a_name_whose_parts_disagree_places_nobody():
    """Nafula is Luhya and Kamau is Kikuyu: a real name, and not one that settles anything."""
    assert places_the_person("Nafula Kamau") is None


def test_a_name_this_table_does_not_know_places_nobody():
    assert places_the_person("Grace Daniel") is None


def test_one_known_part_is_enough_when_nothing_contradicts_it():
    assert places_the_person("Kevin Kamau") == "Kikuyu"


def test_a_name_that_travels_with_a_faith_places_nobody():
    """Musa, Yusuf, Aisha and Zainab are carried by Hausa, Yoruba and Nupe Muslims alike."""
    assert places_the_person("Musa Yusuf") is None


def test_a_shona_name_is_not_an_igbo_one():
    """Chikwava begins the way many Igbo names do and belongs to neither table."""
    assert places_the_person("Tapiwa Chikwava") is None


# ---- when a recorded ethnicity already says it ---------------------------------------------------------


def test_a_more_precise_label_is_the_same_people():
    assert the_same_people("Akan (Ashanti)", "Akan")


def test_a_compound_label_is_the_same_people():
    assert the_same_people("Fon/Ewe", "Ewe")


def test_neighbours_who_share_names_are_the_same_people():
    assert the_same_people("Ibibio", "Efik")


def test_two_different_peoples_are_not():
    assert not the_same_people("Hausa", "Yoruba")


# ---- which patients move -----------------------------------------------------------------------------


def test_a_name_contradicting_the_ethnicity_moves_it():
    assert the_people_the_name_places(patient("Emeka Nnamdi", "Hausa")) == "Igbo"


def test_a_more_precise_ethnicity_is_kept():
    assert the_people_the_name_places(patient("Akua Sarpong", "Akan (Ashanti)")) is None


def test_the_language_does_not_overrule_the_name():
    """Uche is an Igbo name; a Hausa ethnicity and a Hausa tongue beside it are two fields adrift."""
    assert the_people_the_name_places(patient("Uche Yusuf", "Hausa", "Hausa")) == "Igbo"


# ---- what moving does --------------------------------------------------------------------------------


def test_the_ethnicity_becomes_the_one_the_name_places():
    entry = patient("Tunde Balogun", "Hausa", "Pidgin")
    settled(entry)
    assert entry["sociocultural"]["ethnicity"] == "Yoruba"


def test_the_language_is_left_for_the_sweep_that_settles_tongues():
    entry = patient("Chiamaka Okonkwo", "Yoruba", "Yoruba")
    settled(entry)
    assert entry["sociocultural"]["ethnicity"] == "Igbo" and entry["language"] == "Yoruba"


def test_a_patient_who_needs_nothing_is_untouched():
    entry = patient("Emeka Nnamdi", "Igbo", "Igbo")
    assert settled(entry) is None and entry["sociocultural"]["ethnicity"] == "Igbo"


def test_what_moved_is_reported():
    assert settled(patient("Emeka Nnamdi", "Hausa", "Pidgin")) == ("Emeka Nnamdi", "Hausa", "Igbo")


# ---- the tongue a patient speaks -------------------------------------------------------------------

from sampling.settle_the_language_to_the_name import (  # noqa: E402
    another_peoples_tongue,
    settled as settled_language,
)


def speaker(name: str, language: str) -> dict:
    return patient(name, "Igbo", language)


def test_another_peoples_tongue_is_replaced_by_the_patients_own():
    assert another_peoples_tongue(speaker("Uche Chukwu", "Hausa")) == "Igbo"


def test_a_patient_already_speaking_their_own_tongue_is_left_alone():
    assert another_peoples_tongue(speaker("Uche Chukwu", "Igbo")) is None


def test_a_language_belonging_to_nobody_in_particular_is_left_alone():
    assert another_peoples_tongue(speaker("Uche Chukwu", "English")) is None
    assert another_peoples_tongue(speaker("Uche Chukwu", "Pidgin")) is None


def test_twi_is_akan_and_an_akan_patient_keeps_either():
    assert another_peoples_tongue(patient("Kofi Addo", "Akan", "Twi")) is None
    assert another_peoples_tongue(patient("Kofi Addo", "Akan", "Akan")) is None


def test_a_people_whose_tongue_the_corpus_cannot_write_keeps_the_regional_one():
    """A Ga patient writing Akan is using what Accra uses; the record has no word for Ga."""
    assert another_peoples_tongue(patient("Abigail Tetteh", "Ga", "Akan")) is None


def test_a_name_that_places_nobody_settles_nothing():
    assert another_peoples_tongue(patient("Grace Daniel", "Igbo", "Hausa")) is None


def test_the_tongue_that_was_recorded_becomes_the_second_language():
    entry = speaker("Uche Chukwu", "Hausa")
    settled_language(entry)
    assert entry["language"] == "Igbo" and entry["second_language"] == "Hausa"


def test_a_patient_who_needs_nothing_gains_no_second_language():
    entry = speaker("Uche Chukwu", "English")
    assert settled_language(entry) is None and "second_language" not in entry
