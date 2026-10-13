"""Names, peoples, faiths and remedies belong to the people the record names."""

import json
import re
from pathlib import Path

import pytest

from sampling.let_the_record_name_the_patient_it_belongs_to import (
    every_string_about_the_patient,
)
from sampling.let_the_name_and_the_faith_belong_to_the_people import (
    A_NORTHERN_NIGERIAN,
    THE_NAME_THE_PEOPLE_USE,
    THE_PEOPLE_THE_NAME_BELONGS_TO,
    WHAT_THE_FAITH_ACTUALLY_DOES,
    rewritten_throughout,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = (("patients.json", "emr.json", "session_seeds.json"),
           ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))
AGBO = re.compile(r"\bagbo\b", re.I)
EKYOGERO = re.compile(r"ekyogero", re.I)
KHAT = re.compile(r"\bkhat\b", re.I)
A_PRAYER_CAMP = re.compile(r"prayer camp", re.I)
# Where khat and miraa are actually chewed.
CHEWS_KHAT = frozenset({"Ethiopian", "Somali", "Kenyan", "Eritrean", "Djiboutian", "Yemeni"})
# A surname and the people it belongs to. Adjovi is Fon in Benin and sits on the Adja and Ewe
# continuum in Togo, so it is checked only where the review's claim applies.
A_SURNAME_CARRIES = {"Ngcobo": "Zulu", "Okot": "Acholi", "Chikwava": "Shona"}
A_SURNAME_CARRIES_IN = {("Adjovi", "Beninese"): "Fon"}


@pytest.fixture(scope="module")
def everyone():
    """Every patient with their visits and conversations."""
    held = []
    for patient_file, emr_file, seed_file in COHORTS:
        patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
        emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
        seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
        for patient in patients:
            mrn = patient["mrn_no"]
            held.append((patient, emr.get(mrn) or [], seeds.get(mrn) or {}))
    return held


def _prose(patient, visits, seed):
    """Every piece of prose about the patient. The clinician who wrote the note is somebody else:
    five of these records are read by a doctor who shares the surname being moved."""
    return "".join(text for one in (patient, visits, seed)
                   for _c, _k, text in every_string_about_the_patient(one))


def _social(patient, field):
    return str((patient.get("sociocultural") or {}).get(field) or "")


def test_a_surname_agrees_with_the_people_the_record_records(everyone):
    for patient, _visits, _seed in everyone:
        named = str(patient.get("name") or "")
        for surname, people in A_SURNAME_CARRIES.items():
            if surname in named:
                assert _social(patient, "ethnicity") == people, patient["mrn_no"]
        for (surname, nationality), people in A_SURNAME_CARRIES_IN.items():
            if surname in named and str(patient.get("nationality")) == nationality:
                assert _social(patient, "ethnicity") == people, patient["mrn_no"]


def test_no_tamil_surname_sits_on_a_tswana_or_nguni_record(everyone):
    for patient, _visits, _seed in everyone:
        if "Naidoo" in str(patient.get("name") or ""):
            assert "Indian" in _social(patient, "ethnicity"), patient["mrn_no"]


def test_the_corrected_names_are_gone_from_every_record(everyone):
    """A name is written through a record, so moving it has to move all of it."""
    for mrn, renamed in THE_NAME_THE_PEOPLE_USE.items():
        for patient, visits, seed in everyone:
            if patient["mrn_no"] != mrn:
                continue
            assert renamed.was not in str(patient.get("name") or "")
            assert renamed.instead in str(patient.get("name") or "")
            assert renamed.was not in _prose(patient, visits, seed)


def test_the_clinician_who_shares_the_moved_surname_keeps_it(everyone):
    """Dr. Bimpe Musa reads five of these records and is not any of their patients, so moving
    Musa off a patient's name must leave the doctor's alone."""
    kept = 0
    for patient, visits, _seed in everyone:
        renamed = THE_NAME_THE_PEOPLE_USE.get(patient["mrn_no"])
        if renamed is None:
            continue
        authors = [author["name"] for visit in visits
                   for author in [((visit.get("note") or {}).get("author_role") or {})]
                   if renamed.was in str(author.get("name") or "")]
        kept += len(authors)
        assert not str(patient.get("name") or "").endswith(renamed.was)
    assert kept, "expected at least one note still read by an author sharing a moved surname"


def test_every_corrected_people_is_the_one_the_name_belongs_to(everyone):
    held = {patient["mrn_no"]: patient for patient, _v, _s in everyone}
    for mrn, people in THE_PEOPLE_THE_NAME_BELONGS_TO.items():
        assert _social(held[mrn], "ethnicity") == people.ethnicity
        if people.language:
            assert held[mrn]["language"] == list(people.language)


def test_no_faith_that_refuses_a_prayer_camp_attends_one(everyone):
    for patient, visits, seed in everyone:
        religion = _social(patient, "religion")
        if not any(named.search(religion) for named, _instead in WHAT_THE_FAITH_ACTUALLY_DOES):
            continue
        assert not A_PRAYER_CAMP.search(_prose(patient, visits, seed)), patient["mrn_no"]


def test_a_prayer_camp_is_left_where_it_is_a_real_institution(everyone):
    """It is Ghanaian and Nigerian charismatic Christian practice, and common."""
    attending = [patient["mrn_no"] for patient, visits, seed in everyone
                 if A_PRAYER_CAMP.search(_prose(patient, visits, seed))]
    assert attending


def test_no_northern_patient_drinks_a_yoruba_decoction(everyone):
    for patient, visits, seed in everyone:
        if A_NORTHERN_NIGERIAN.search(_social(patient, "ethnicity")):
            assert not AGBO.search(_prose(patient, visits, seed)), patient["mrn_no"]


def test_agbo_is_left_where_pidgin_carries_it(everyone):
    """The review called this an error for Igbo patients; it is not."""
    drinking = [patient["mrn_no"] for patient, visits, seed in everyone
                if AGBO.search(_prose(patient, visits, seed))]
    assert drinking


def test_nobody_drinks_a_babys_bath_water_for_a_fever(everyone):
    """`Ekyogero` is a Luganda herbal bath for an infant, and it was given as a decoction for
    fever -- to Acholi and Basoga patients, whose language it is not."""
    for patient, visits, seed in everyone:
        assert not EKYOGERO.search(_prose(patient, visits, seed)), patient["mrn_no"]


def test_khat_is_chewed_only_where_khat_is_chewed(everyone):
    for patient, visits, seed in everyone:
        if KHAT.search(_prose(patient, visits, seed)):
            assert str(patient.get("nationality")) in CHEWS_KHAT, patient["mrn_no"]


def test_khat_is_mentioned_for_the_horn(everyone):
    """The review said it never was. It is."""
    chewing = {str(patient.get("nationality")) for patient, visits, seed in everyone
               if KHAT.search(_prose(patient, visits, seed))}
    assert chewing & CHEWS_KHAT


def test_a_plain_substitution_is_not_suppressed_by_an_earlier_one():
    """Both mentions in one passage must change, not just the first."""
    held = {"note": "He was chewing khat, and the khat was bought at the market."}
    rewritten_throughout(held, ((" chewing khat", " chewing kola nut"), ("khat", "kola nut")))
    assert "khat" not in held["note"]


def test_a_replacement_that_keeps_its_own_words_is_applied_once():
    held = {"note": "The rate is controlled."}
    pairs = (("The rate is controlled.", "The rate is controlled. The cirrhosis matters."),)
    rewritten_throughout(held, pairs)
    once = held["note"]
    rewritten_throughout(held, pairs)
    assert held["note"] == once
