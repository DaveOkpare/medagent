"""The people a name places someone among, and the ethnicity that has to agree with it."""

from data.naming_cultures import places_the_person, the_same_people
from sampling.settle_the_ethnicity_to_the_name import (
    corroborated_by_the_language,
    settled,
    the_people_the_name_places,
)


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


def test_an_ethnicity_the_language_supports_is_kept():
    """Uche Yusuf speaking Hausa is a northern family who gave a child an Igbo name."""
    assert the_people_the_name_places(patient("Uche Yusuf", "Hausa", "Hausa")) is None


def test_the_language_of_a_people_counts_as_support():
    assert corroborated_by_the_language(patient("Kofi Addo", "Akan", "Twi"))


def test_a_lingua_franca_supports_nothing():
    assert not corroborated_by_the_language(patient("Kofi Addo", "Ga", "English"))


# ---- what moving does --------------------------------------------------------------------------------


def test_the_ethnicity_becomes_the_one_the_name_places():
    entry = patient("Tunde Balogun", "Hausa", "Pidgin")
    settled(entry)
    assert entry["sociocultural"]["ethnicity"] == "Yoruba"


def test_a_record_whose_language_is_its_ethnicity_s_own_never_moves():
    """Which is why nothing here has to move a language: such a record is kept as it stands."""
    entry = patient("Chiamaka Okonkwo", "Yoruba", "Yoruba")
    assert settled(entry) is None and entry["language"] == "Yoruba"


def test_a_language_chosen_independently_stays():
    entry = patient("Tunde Balogun", "Hausa", "Pidgin")
    settled(entry)
    assert entry["language"] == "Pidgin"


def test_a_patient_who_needs_nothing_is_untouched():
    entry = patient("Emeka Nnamdi", "Igbo", "Igbo")
    assert settled(entry) is None and entry["sociocultural"]["ethnicity"] == "Igbo"


def test_what_moved_is_reported():
    assert settled(patient("Emeka Nnamdi", "Hausa", "Pidgin")) == ("Emeka Nnamdi", "Hausa", "Igbo")
