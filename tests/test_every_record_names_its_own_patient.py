"""A record calls its own patient by their own name, and nothing else by it.

Covers `let_every_record_name_its_own_patient`. The corpus check reads the detector back over
both cohorts; the rest pin each exception, because this corpus hands out given names that are
also ordinary words and a detector without those exceptions rewrote twenty-nine correct passages.
"""

import json
import pathlib

import pytest

from sampling.let_every_record_name_its_own_patient import (
    COHORT_FILES,
    as_the_patients_own,
    named_for_themselves,
    the_given_names_in_use,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
# Given names the corpus really hands out, which are also an analyte, a weekday and plain words.
A_PATIENT = {"mrn_no": "PT000001", "name": "Mukamana Niyonzima"}
IN_USE = frozenset({"Mukamana", "Alpha", "Friday", "Divine", "Joy", "Sarah", "Jean", "Pierre"})


@pytest.fixture(scope="module")
def everyone():
    people = []
    for patients_file, _seeds in COHORT_FILES:
        people += json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    return people


@pytest.fixture(scope="module")
def names_in_use(everyone):
    return the_given_names_in_use(everyone)


# ---- the exceptions ----------------------------------------------------------------------------

@pytest.mark.parametrize("analyte", [
    "Alpha-Fetoprotein: repeated through the stay",
    "Alpha‑Fetoprotein: AFP 2,480 ng/mL",
])
def test_a_hyphenated_term_is_not_a_patient_called_alpha(analyte: str) -> None:
    """Fifteen lab highlights became `Daniel-Fetoprotein` before this exception existed."""
    assert as_the_patients_own(analyte, A_PATIENT, IN_USE) == analyte


def test_a_day_of_the_week_is_not_a_patient_called_friday() -> None:
    """Fourteen briefs had the weekday in this sentence replaced with the patient's name."""
    written = "what brought them here today is that a job they were hired for starts on Friday"
    assert as_the_patients_own(written, A_PATIENT, IN_USE) == written


def test_a_relative_named_as_a_relative_keeps_their_name() -> None:
    written = "She came with her daughter Joy, who waited outside."
    assert as_the_patients_own(written, A_PATIENT, IN_USE) == written


def test_every_part_of_a_hyphenated_name_is_the_patients_own() -> None:
    patient = {"mrn_no": "PT000002", "name": "Jean-Pierre Habimana"}
    written = "Jean-Pierre was brought to the emergency department."
    assert as_the_patients_own(written, patient, IN_USE) == written


def test_a_word_no_patient_is_named_is_left_alone() -> None:
    written = "Admitted to Theatre for debridement."
    assert as_the_patients_own(written, A_PATIENT, IN_USE) == written


# ---- what the pass is for ----------------------------------------------------------------------

def test_another_patients_name_becomes_this_patients_own() -> None:
    assert as_the_patients_own("Sarah was brought in by ambulance.", A_PATIENT, IN_USE) == \
        "Mukamana was brought in by ambulance."


def test_a_name_used_twice_moves_twice() -> None:
    assert as_the_patients_own("Sarah improved, and Sarah went home.", A_PATIENT, IN_USE) == \
        "Mukamana improved, and Mukamana went home."


# ---- boundaries --------------------------------------------------------------------------------

def test_a_passage_with_nothing_in_it_is_returned_unchanged() -> None:
    assert as_the_patients_own("", A_PATIENT, IN_USE) == ""


def test_a_patient_with_no_name_leaves_every_passage_alone() -> None:
    """A nameless record has no name to put in, so the donor's name is better than nothing."""
    written = "Sarah was brought in by ambulance."
    assert as_the_patients_own(written, {"mrn_no": "PT000003", "name": ""}, IN_USE) == written


def test_a_name_at_the_very_start_and_end_is_read_without_running_off_the_passage() -> None:
    """The term guard reads the character on each side, which a name at either edge does not have."""
    assert as_the_patients_own("Sarah", A_PATIENT, IN_USE) == "Mukamana"


def test_a_record_holding_no_timeline_and_no_sessions_rewrites_nothing() -> None:
    assert named_for_themselves({"mrn_no": "PT000004", "name": "Ada Obi"}, {}, IN_USE) == 0


# ---- the corpus --------------------------------------------------------------------------------

@pytest.mark.parametrize("cohort", range(len(COHORT_FILES)))
def test_no_record_in_the_corpus_names_somebody_else(cohort: int, names_in_use) -> None:
    """The invariant the pass closes, read back off the corpus."""
    patients_file, seeds_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    off = [patient["mrn_no"] for patient in patients
           if named_for_themselves(patient, seeds.get(patient["mrn_no"]) or {}, names_in_use)]
    assert off == []


def test_the_corpus_hands_out_the_names_that_made_the_exceptions_necessary(names_in_use) -> None:
    """If these stopped being given names the exceptions would look arbitrary."""
    assert {"Alpha", "Friday"} <= names_in_use
