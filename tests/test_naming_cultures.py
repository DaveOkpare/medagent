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


# ---- every language a patient speaks, in one ordered list ---------------------------------------

from sampling.hold_the_languages_in_order import spoken_by  # noqa: E402


def speaking(name: str, language, second: str | None = None) -> dict:
    held = {"name": name, "language": language}
    return {**held, "second_language": second} if second else held


def test_the_tongue_the_name_places_them_among_comes_first():
    assert spoken_by(speaking("Ayodele Afolabi", "Hausa", "Yoruba")) == ["Yoruba", "Hausa"]


def test_a_second_language_joins_the_list():
    assert spoken_by(speaking("Uche Chukwu", "Igbo", "Hausa")) == ["Igbo", "Hausa"]


def test_one_language_is_a_list_of_one():
    assert spoken_by(speaking("Uche Chukwu", "Igbo")) == ["Igbo"]


def test_a_name_this_corpus_cannot_place_keeps_the_order_it_had():
    assert spoken_by(speaking("Grace Daniel", "English", "Pidgin")) == ["English", "Pidgin"]


def test_a_people_whose_tongue_the_corpus_cannot_write_keeps_what_it_had():
    """The record has no word for Kikuyu, so a Kikuyu patient's English leads as it did."""
    assert spoken_by(speaking("Njeri Kamau", "English", "Swahili")) == ["English", "Swahili"]


def test_a_language_is_never_listed_twice():
    assert spoken_by(speaking("Uche Chukwu", "Igbo", "Igbo")) == ["Igbo"]


def test_a_list_already_in_order_is_left_as_it_is():
    assert spoken_by(speaking("Ayodele Afolabi", ["Yoruba", "Hausa"])) == ["Yoruba", "Hausa"]


def test_a_list_in_the_wrong_order_is_put_right():
    assert spoken_by(speaking("Ayodele Afolabi", ["Hausa", "Yoruba"])) == ["Yoruba", "Hausa"]


def test_a_patient_with_no_language_recorded_speaks_none():
    assert spoken_by(speaking("Grace Daniel", None)) == []


# ---- the language a patient speaks at home ---------------------------------------------------

from data.naming_cultures import THE_MOTHER_TONGUE_OF  # noqa: E402
from sampling.give_the_patient_their_own_language import (  # noqa: E402
    mother_tongue_of,
    spoken_by as spoken_at_home,
)


def person(ethnicity: str, language) -> dict:
    return {"sociocultural": {"ethnicity": ethnicity}, "language": language}


def test_every_mother_tongue_is_one_the_corpus_can_write():
    from schema.patients import Language
    assert not {tongue for tongue in THE_MOTHER_TONGUE_OF.values()} - {m.value for m in Language}


def test_a_rwandan_speaks_kinyarwanda_before_french():
    assert spoken_at_home(person("Banyarwanda", ["French"])) == ["Kinyarwanda", "French"]


def test_the_language_of_the_street_is_kept_not_replaced():
    assert spoken_at_home(person("Kikuyu", ["Swahili"])) == ["Gikuyu", "Swahili"]


def test_an_ewe_patient_is_not_an_akan_speaker():
    assert spoken_at_home(person("Ewe", ["Akan"])) == ["Ewe", "Akan"]


def test_a_patient_already_speaking_their_own_tongue_is_unchanged():
    assert spoken_at_home(person("Igbo", ["Igbo", "English"])) == ["Igbo", "English"]


def test_a_people_this_corpus_cannot_name_keeps_what_it_had():
    """Adding a language nobody can spell helps nobody."""
    assert spoken_at_home(person("South African Coloured", ["Afrikaans"])) == ["Afrikaans"]


def test_a_language_is_never_listed_twice():
    assert spoken_at_home(person("Igbo", ["Igbo", "Igbo"])) == ["Igbo"]


def test_a_people_with_no_tongue_on_file_reports_none():
    assert mother_tongue_of(person("Nyakyusa", ["Swahili"])) == ""
