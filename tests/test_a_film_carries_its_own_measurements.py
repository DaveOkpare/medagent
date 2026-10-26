"""Keeping the measurements inside a shared imaging description one patient's own.

The corpus handed one radiology sentence to dozens of patients at a time, and
`let_no_two_patients_share_a_measurement` gives each of them their own figures inside it. Two
things stopped that working. A small whole number cannot move twelve per cent and still be a whole
number, so a four millimetre midline shift rounded back to four every time and eighteen records
kept it while the pass reported moving it; and the list of films was matched as literal text, so a
film already carrying one patient's measurements was no longer recognised as the film it came from.

The words are not this pass's business. A description with no figure in it -- "Clear lung fields"
-- is the house phrasing radiology writes its normal reports in, and is left alone.
"""

import json
import pathlib
import re

import pytest

from sampling.let_no_two_patients_share_a_measurement import (
    A_FILM_THEY_SHARED,
    A_NUMBER,
    HOW_FAR_A_FILM_MAY_MOVE,
    READINGS_ENOUGH_TO_GO_ROUND,
    however_typed,
    the_film_behind,
    the_film_moved,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = ("emr.json", "emr_eval.json")

A_MIDLINE_SHIFT = "Extensive left MCA territory infarct with mass effect and 4 mm midline shift"
A_SPLEEN = "Small shrunken nodular liver, splenomegaly 15 cm and moderate ascites"
AN_EJECTION_FRACTION = "Severely dilated left ventricle, ejection fraction 20%, pericardial effusion absent"
A_BLADDER = "Distended bladder 900 mL with mild bilateral hydronephrosis"
A_GRADED_LESION = "Well-circumscribed oval hypoechoic solid lesion 19 mm, wider than tall, BI-RADS 3"
SOME_PATIENTS = tuple(f"PT{number:06d}/0" for number in range(1, 61))


def _figures(described):
    return A_NUMBER.findall(described)


def test_a_small_whole_measurement_moves_at_all():
    assert the_film_moved(A_MIDLINE_SHIFT, "PT000042/0") != A_MIDLINE_SHIFT


def test_a_small_whole_measurement_is_never_written_with_a_trailing_nought():
    written = {the_film_moved(A_MIDLINE_SHIFT, seed) for seed in SOME_PATIENTS}
    assert not [one for one in written if ".0 mm" in one]


def test_a_measurement_too_coarse_to_vary_gains_a_decimal_place():
    moved = the_film_moved(A_SPLEEN, "PT000042/0")
    assert "." in _figures(moved)[0], moved


def test_a_measurement_wide_enough_to_vary_keeps_its_own_precision():
    assert "." not in _figures(the_film_moved(A_BLADDER, "PT000042/0"))[0]


def test_a_percentage_is_never_written_with_a_decimal_place():
    for seed in SOME_PATIENTS:
        fraction = the_film_moved(AN_EJECTION_FRACTION, seed).split("fraction ")[1].split("%")[0]
        assert "." not in fraction, fraction


def test_an_ejection_fraction_is_not_steered_by_the_size_of_the_chamber():
    """"Severely dilated" describes the ventricle; the fraction it ejects runs the other way."""
    fractions = {the_film_moved(AN_EJECTION_FRACTION, seed).split("fraction ")[1].split("%")[0]
                 for seed in SOME_PATIENTS}
    assert any(int(one) < 20 for one in fractions) and any(int(one) > 20 for one in fractions)


def test_a_grading_is_not_a_measurement():
    assert "BI-RADS 3" in the_film_moved(A_GRADED_LESION, "PT000042/0")


def test_a_vertebral_level_is_not_a_measurement():
    assert "of T12" in the_film_moved("Acute 30% anterior wedge compression fracture of T12",
                                      "PT000042/0")


# A figure nudged off the whole number it rounded to may sit one tenth beyond the spread.
A_TENTH = 0.1


@pytest.mark.parametrize("film", [A_MIDLINE_SHIFT, A_SPLEEN, A_BLADDER, A_GRADED_LESION])
def test_every_measurement_stays_within_the_spread_the_pass_allows(film):
    for seed in SOME_PATIENTS:
        for was, now in zip(_figures(film), _figures(the_film_moved(film, seed))):
            allowed = float(was) * HOW_FAR_A_FILM_MAY_MOVE + A_TENTH
            assert abs(float(now) - float(was)) <= allowed + 1e-9, (film, seed, was, now)


def test_one_patient_is_given_the_same_measurements_twice():
    assert the_film_moved(A_SPLEEN, "PT000042/0") == the_film_moved(A_SPLEEN, "PT000042/0")


def test_two_patients_are_given_different_measurements():
    assert the_film_moved(A_SPLEEN, "PT000042/0") != the_film_moved(A_SPLEEN, "PT000043/0")


def test_a_film_is_recognised_however_its_typography_is_written():
    typed = A_MIDLINE_SHIFT.replace(" mm", " mm").replace("-", "‑")
    assert the_film_behind(typed) == the_film_behind(A_MIDLINE_SHIFT)


def test_a_film_already_carrying_one_patients_measurements_is_still_recognised():
    assert the_film_behind(the_film_moved(A_SPLEEN, "PT000042/0")) == the_film_behind(A_SPLEEN)


def test_a_film_nobody_else_has_is_not_recognised():
    assert the_film_behind("Clear lung fields") is None


def test_a_second_run_writes_what_the_first_one_wrote():
    once = the_film_moved(the_film_behind(A_SPLEEN), "PT000042/0")
    twice = the_film_moved(the_film_behind(once), "PT000042/0")
    assert once == twice


def test_the_spread_threshold_is_the_one_the_precision_rule_reads():
    assert 2 * 15 * HOW_FAR_A_FILM_MAY_MOVE < READINGS_ENOUGH_TO_GO_ROUND
    assert 2 * 900 * HOW_FAR_A_FILM_MAY_MOVE >= READINGS_ENOUGH_TO_GO_ROUND


def test_no_film_is_listed_under_two_spellings():
    families = [A_NUMBER.sub("#", however_typed(film)) for film in A_FILM_THEY_SHARED]
    assert len(families) == len(set(families))


@pytest.mark.parametrize("emr_file", COHORTS)
def test_every_recognised_film_already_carries_the_measurements_it_is_owed(emr_file):
    """The pass has settled: no record still holds a film's figures as somebody else had them."""
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    unsettled = []
    for mrn, encounters in emr.items():
        for encounter in encounters:
            for position, film in enumerate(encounter.get("imaging_results") or ()):
                described = str(film.get("description") or "")
                found_as = the_film_behind(described)
                if found_as and the_film_moved(found_as, f"{mrn}/{position}") != described:
                    unsettled.append(f"{mrn} E{encounter['metadata']['event_index']}: {described}")
    assert not unsettled, unsettled[:5]


A_FINDING_OF_PNEUMONIA = re.compile(
    r"ground[\s\u2010-\u2015-]*glass|consolidation|infiltrate", re.I)
DENIES_A_PNEUMONIA = re.compile(r"\bno pneumonia\b", re.I)
A_NEGATION = re.compile(r"\b(no|not|without|nil)\b", re.I)
A_CLAUSE = re.compile(r"(?:[.;,]\s+|\n+)")


def _shows_a_pneumonia(described):
    """Whether a description affirms a finding of pneumonia rather than ruling one out."""
    return any(match and not A_NEGATION.search(clause[:match.start()])
               for clause in A_CLAUSE.split(described)
               for match in (A_FINDING_OF_PNEUMONIA.search(clause),))


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_imaging_impression_denies_the_pneumonia_its_own_description_shows(emr_file):
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    contradictions = [f"{mrn} E{encounter['metadata']['event_index']}: {film.get('description')}"
                      for mrn, encounters in emr.items() for encounter in encounters
                      for film in encounter.get("imaging_results") or ()
                      if _shows_a_pneumonia(str(film.get("description") or ""))
                      and DENIES_A_PNEUMONIA.search(str(film.get("clinical_impression") or ""))]
    assert not contradictions, contradictions
