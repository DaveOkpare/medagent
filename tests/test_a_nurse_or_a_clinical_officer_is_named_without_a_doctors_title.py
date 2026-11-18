"""A nurse, a midwife or a clinical officer is not titled as a doctor.

Covers `let_a_nurse_or_a_clinical_officer_be_named_without_a_doctors_title`: no note is authored by
a cadre that is not a doctor's under a `Dr.` name, and a doctor keeps the title.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_a_nurse_or_a_clinical_officer_be_named_without_a_doctors_title import (
    CHART_FILES, is_a_titled_non_doctor, the_title_dropped)

THE_CHARTS = {cohort: read(DATA_DIR / name) for cohort, name in CHART_FILES.items()}
THE_LEAST_DOCTORS_WORTH_TRUSTING = {"train": 3000, "eval": 500}


def _authors(cohort):
    for events in THE_CHARTS[cohort].values():
        for event in events:
            yield (event.get("note") or {}).get("author_role") or {}


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_nurse_midwife_or_clinical_officer_is_titled_as_a_doctor(cohort):
    assert [author["name"] for author in _authors(cohort) if is_a_titled_non_doctor(author)] == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_doctors_keep_their_title(cohort):
    titled = [author for author in _authors(cohort) if str(author.get("name")).startswith("Dr")]
    assert len(titled) >= THE_LEAST_DOCTORS_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("specialty", [
    "Midwifery / Nursing", "General Clinical Officer", "General/Staff Nurse",
    "Clinical Officer - Pediatrics & Child Health", "Oncology Nurse"])
def test_a_titled_non_doctor_loses_only_the_title(specialty):
    author = {"name": "Dr. Zeinabou Diori", "sex": "F", "specialty": specialty,
              "facility_tier": "Primary Health Centre"}
    assert the_title_dropped(author) is True
    assert author == {"name": "Zeinabou Diori", "sex": "F", "specialty": specialty,
                      "facility_tier": "Primary Health Centre"}


@pytest.mark.parametrize("author", [
    {"name": "Dr. Ibrahim Oyelaran", "specialty": "General Practitioner / Family Medicine"},
    {"name": "Dr. Kwame Mensah", "specialty": "Obstetrics & Gynecology"},
    {"name": "Dossou Sacca", "specialty": "General/Staff Nurse"},
    {"name": "Dr Thandiwe Mkhize", "specialty": "General Practitioner / Family Medicine"},
])
def test_a_doctor_or_an_untitled_nurse_is_left_alone(author):
    before = dict(author)
    assert the_title_dropped(author) is False
    assert author == before
