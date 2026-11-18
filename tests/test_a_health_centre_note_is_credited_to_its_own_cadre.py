"""A health centre's notes are credited to the clinician a health centre is staffed by.

Covers `let_a_health_centre_note_be_credited_to_its_own_cadre`: the hospital specialties that were
only a label on a general consultation, the ones the note itself asserts and so keeps, and the
census of each.
"""

import functools
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from sampling.let_a_health_centre_note_be_credited_to_its_own_cadre import (
    ALREADY_GENERAL,
    AS_A_NOTE_NAMES_IT,
    AT_A_HEALTH_CENTRE,
    A_CADRE_A_CHILD_IS_SEEN_BY,
    A_DOCTOR_IS_TITLED,
    A_GENERALIST,
    CHART_FILES,
    GENERALISTS_THE_TIER_ALREADY_HOLDS,
    NOTES_AT_A_HEALTH_CENTRE,
    OF_THOSE_A_DOCTOR_WITH_A_HOSPITAL_SPECIALTY,
    OF_THOSE_WHOSE_NOTE_IS_THE_VISIT_ITSELF,
    OF_THOSE_WHOSE_NOTE_NAMES_IT,
    OF_THOSE_WHOSE_NOTE_ONLY_MENTIONS_IT,
    OF_THOSE_WHOSE_NOTE_NEVER_NAMES_IT,
    PAEDIATRICIANS_SEEING_A_CHILD,
    the_cadre_settled,
    the_note_is_the_visit_of,
    the_prose_of,
    the_specialty_only_labelling_the_note,
)


@functools.lru_cache(maxsize=2)
def the_charts(cohort):
    return read(ROOT / "src" / "data" / CHART_FILES[cohort])


def every_note_at_a_health_centre():
    """Each note whose author works at a health centre, with its author and its prose."""
    for cohort in CHART_FILES:
        for mrn, events in the_charts(cohort).items():
            for event in events:
                author = (event.get("note") or {}).get("author_role") or {}
                if str(author.get("facility_tier") or "") == AT_A_HEALTH_CENTRE:
                    yield cohort, mrn, event, author


def test_no_health_centre_note_carries_a_specialty_it_never_names():
    """The invariant: a hospital specialty here is asserted by the note or it is not there."""
    labels = [(cohort, mrn, (event.get("metadata") or {}).get("event_index"), was)
              for cohort, mrn, event, _author in every_note_at_a_health_centre()
              if (was := the_specialty_only_labelling_the_note(event)) is not None]
    assert labels == []


def test_the_specialists_left_are_the_ones_their_notes_assert():
    """A renal clinic review, a neurology follow-up: the outreach a health centre really hosts."""
    kept = 0
    for _cohort, _mrn, event, author in every_note_at_a_health_centre():
        specialty = str(author.get("specialty") or "")
        if (specialty in ALREADY_GENERAL or specialty in A_CADRE_A_CHILD_IS_SEEN_BY
                or specialty not in AS_A_NOTE_NAMES_IT):
            continue
        assert re.search(AS_A_NOTE_NAMES_IT[specialty], the_prose_of(event)), specialty
        assert the_note_is_the_visit_of(specialty, the_prose_of(event)), specialty
        kept += 1
    assert kept == OF_THOSE_WHOSE_NOTE_IS_THE_VISIT_ITSELF


def test_the_tier_is_staffed_the_way_the_corpus_staffs_one():
    held = Counter(str(author.get("specialty") or "")
                   for _c, _m, _e, author in every_note_at_a_health_centre())
    assert held[A_GENERALIST] >= GENERALISTS_THE_TIER_ALREADY_HOLDS
    assert sum(held.values()) == NOTES_AT_A_HEALTH_CENTRE
    assert held.most_common(1)[0][0] == A_GENERALIST


def test_the_names_split_into_a_visit_and_a_mention():
    assert (OF_THOSE_WHOSE_NOTE_ONLY_MENTIONS_IT + OF_THOSE_WHOSE_NOTE_IS_THE_VISIT_ITSELF
            == OF_THOSE_WHOSE_NOTE_NAMES_IT)


def test_the_census_adds_up():
    assert (OF_THOSE_WHOSE_NOTE_NEVER_NAMES_IT + OF_THOSE_WHOSE_NOTE_NAMES_IT
            == OF_THOSE_A_DOCTOR_WITH_A_HOSPITAL_SPECIALTY)
    assert OF_THOSE_A_DOCTOR_WITH_A_HOSPITAL_SPECIALTY < NOTES_AT_A_HEALTH_CENTRE


def test_no_facility_tier_was_moved():
    """The repair is the specialty, so no visit is relocated to a better-equipped facility."""
    tiers = Counter(str(((event.get("note") or {}).get("author_role") or {}).get("facility_tier"))
                    for cohort in CHART_FILES
                    for events in the_charts(cohort).values() for event in events)
    assert tiers[AT_A_HEALTH_CENTRE] == NOTES_AT_A_HEALTH_CENTRE


def test_only_a_doctor_is_ever_credited_with_a_doctors_specialty():
    """A doctor stays a doctor: the specialty moves inside the enum the title implies.

    Read on the reading rather than on the corpus, because the corpus titles three of its
    generalists "Dr" without the stop and the untitled authors here are clinical officers and
    nurses holding their own cadres' specialties.
    """
    untitled = an_event("Dermatology", name="Grace Wanjiru")
    assert the_specialty_only_labelling_the_note(untitled) is None
    assert the_cadre_settled(untitled) is False
    assert untitled["note"]["author_role"]["specialty"] == "Dermatology"


def test_every_specialist_left_here_is_a_titled_doctor():
    """The hundred and fifty-one the notes assert are doctors, which is who runs an outreach."""
    for _cohort, _mrn, _event, author in every_note_at_a_health_centre():
        specialty = str(author.get("specialty") or "")
        if (specialty in ALREADY_GENERAL or specialty in A_CADRE_A_CHILD_IS_SEEN_BY
                or specialty not in AS_A_NOTE_NAMES_IT):
            continue
        assert str(author.get("name") or "").startswith(A_DOCTOR_IS_TITLED), specialty


# ==========================================================================
# WHAT THE READING ACCEPTS AND REFUSES
# ==========================================================================

def an_event(specialty, tier=AT_A_HEALTH_CENTRE, name="Dr. Ada Okafor", prose="A consultation."):
    return {"note": {"author_role": {"specialty": specialty, "facility_tier": tier, "name": name},
                     "note": {"assessment": prose}}}


def test_a_label_the_note_never_names_is_moved():
    event = an_event("Dermatology")
    assert the_specialty_only_labelling_the_note(event) == "Dermatology"
    assert the_cadre_settled(event) is True
    assert event["note"]["author_role"]["specialty"] == A_GENERALIST


def test_a_specialty_the_note_names_is_left():
    event = an_event("Neurology", prose="Seen at the neurology follow-up clinic today.")
    assert the_specialty_only_labelling_the_note(event) is None
    assert the_cadre_settled(event) is False


@pytest.mark.parametrize("prose", [
    "Seen at the neurology follow-up clinic today.",
    "Patient presents to the dermatology clinic with a rash.",
    "She attended the cardiology clinic with her daughter.",
    "He presents for routine endocrine follow\u2011up.",
])
def test_a_note_that_is_the_visit_of_the_specialty_is_left(prose):
    event = an_event("Neurology" if "neurology" in prose.lower() else
                     "Dermatology" if "dermatology" in prose.lower() else
                     "Cardiology" if "cardiology" in prose.lower() else "Endocrinology", prose=prose)
    assert the_specialty_only_labelling_the_note(event) is None


@pytest.mark.parametrize("specialty, prose", [
    ("Neurology", "Neurological examination is normal."),
    ("Neurology", "Follow-up in the neurology clinic in 4 weeks."),
    ("Nephrology", "Consider nephrology referral if eGFR falls below 60."),
    ("Dermatology", "No change since his last dermatology review."),
    ("Psychiatry", "Schedule routine psychiatric follow-up in 3 months."),
    ("Endocrinology", "Differentials include endocrine disorders."),
    ("Geriatric Medicine", "Refer to geriatric rehabilitation."),
    ("Obstetrics & Gynecology", "Signature: Dr. Nnamdi, MBBS, Obstetrics & Gynaecology, Primary Health Centre"),
])
def test_a_note_that_only_mentions_the_specialty_is_moved(specialty, prose):
    event = an_event(specialty, prose=prose.lower())
    assert the_specialty_only_labelling_the_note(event) == specialty


def test_a_specialist_at_a_hospital_is_left():
    event = an_event("Cardiology", tier="District/General Hospital")
    assert the_specialty_only_labelling_the_note(event) is None


def test_a_nurse_at_a_health_centre_is_left():
    """An ophthalmic nurse and a psychiatric nurse belong at a health centre, and keep their own."""
    event = an_event("Ophthalmic Nurse", name="Grace Wanjiru")
    assert the_specialty_only_labelling_the_note(event) is None


def test_a_generalist_is_left_alone():
    for specialty in sorted(ALREADY_GENERAL):
        assert the_specialty_only_labelling_the_note(an_event(specialty)) is None


def test_every_paediatrician_here_is_seeing_a_child():
    """The cadre this tier staffs for, which is why it is no part of the reading above."""
    patients = {}
    for name in ("patients.json", "patient_eval.json"):
        for one in read(ROOT / "src" / "data" / name):
            patients[one["mrn_no"]] = one
    seen = 0
    for _cohort, mrn, _event, author in every_note_at_a_health_centre():
        if str(author.get("specialty") or "") not in A_CADRE_A_CHILD_IS_SEEN_BY:
            continue
        assert float(patients[mrn].get("age") or 0) < 18, mrn
        seen += 1
    assert seen == PAEDIATRICIANS_SEEING_A_CHILD
