"""Keeping a radiology reading a conclusion rather than a copy of its own findings.

Findings describe what is on the film; the reading names the entity and what follows from it.
Three hundred and eighty-eight studies had a reading that did neither -- three hundred and eleven
repeating the findings word for word, sixty-six holding the half of one sentence that was cut at
its semicolon, and eleven saying "Not stated" in both fields.

A fragment can still be a reading: a head computed tomograph whose findings end "No acute
intracranial abnormality" is concluding, and "Left haemopneumothorax" is the entity its own
findings measure. Those are named rather than rewritten.
"""

import json
import pathlib
import re

import pytest

from sampling.let_the_reading_conclude_what_the_film_shows import (
    AS_THE_FILM_IS_READ,
    AS_THE_STUDY_IS_FILED,
    AS_THE_STUDY_SHOULD_READ,
    A_KEY_THE_SHAPE_DOES_NOT_HOLD,
    it_concludes,
    the_reading_of,
    the_site_a_finding_names,
)
from sampling.let_the_scan_be_the_study_its_view_names import (
    AN_ULTRASOUND,
    A_SONOGRAPHERS_FINDING,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = ("emr.json", "emr_eval.json")
A_FIGURE = re.compile(r"\d+(?:\.\d+)?")


def _studies(emr_file):
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    for mrn, encounters in emr.items():
        for encounter in encounters:
            for study in encounter.get("imaging_results") or ():
                yield f"{mrn} E{encounter['metadata']['event_index']}", study


def test_a_reading_repeating_its_findings_does_not_conclude():
    assert not it_concludes("Displaced midshaft femoral fracture",
                            "Displaced midshaft femoral fracture")


def test_a_reading_cut_from_the_head_of_its_findings_does_not_conclude():
    assert not it_concludes("No evidence of congestion; lungs clear.", "No evidence of congestion;")


def test_a_reading_cut_from_the_tail_of_its_findings_does_not_conclude():
    assert not it_concludes("Cardiomegaly with mild pulmonary congestion; no infiltrates.",
                            "no infiltrates.")


def test_a_fragment_that_names_the_entity_does_conclude():
    assert it_concludes("No haemorrhage or infarct, no mass effect. No acute intracranial "
                        "abnormality.", "No acute intracranial abnormality.")


def test_a_study_with_nothing_stated_does_not_conclude():
    assert not it_concludes("Not stated", "Not stated")


def test_an_empty_field_does_not_conclude():
    assert not it_concludes("", "Cardiogenic pulmonary oedema")


def test_a_reading_that_names_the_entity_concludes():
    assert it_concludes("Medial joint space narrowing, osteophytes and subchondral sclerosis "
                        "bilaterally", "Bilateral medial compartment osteoarthritis, moderate")


def test_a_finding_this_pass_holds_a_reading_for_is_found():
    assert the_reading_of("Displaced midshaft femoral fracture")


def test_a_finding_written_with_surrounding_space_is_still_found():
    assert the_reading_of("  Displaced midshaft femoral fracture  ")


def test_a_finding_this_pass_holds_no_reading_for_is_not_invented():
    assert the_reading_of("Clear lung fields") is None


@pytest.mark.parametrize("finding, site", [
    ("Mild bilateral interstitial markings with a normal cardiac silhouette", "Chest"),
    ("Single 5 cm hypoechoic lesion in the right hepatic lobe", "Abdomen"),
    ("Displaced midshaft femoral fracture", None),
])
def test_the_site_a_finding_names(finding, site):
    assert the_site_a_finding_names(finding) == site


def test_no_reading_repeats_the_finding_it_was_written_for():
    copies = [finding for finding, reading in AS_THE_FILM_IS_READ.items()
              if not it_concludes(finding, reading)]
    assert not copies, copies


def test_no_reading_states_a_figure_its_finding_does_not():
    invented = {finding: sorted(set(A_FIGURE.findall(reading)) - set(A_FIGURE.findall(finding)))
                for finding, reading in AS_THE_FILM_IS_READ.items()
                if set(A_FIGURE.findall(reading)) - set(A_FIGURE.findall(finding))}
    assert not invented, invented


def test_no_two_findings_are_given_the_same_reading():
    readings = list(AS_THE_FILM_IS_READ.values())
    assert len(readings) == len(set(readings))


def test_every_finding_this_pass_holds_a_reading_for_is_still_in_the_corpus():
    """A literal the corpus no longer holds is a row that will never match again."""
    held = {str(study.get("description") or "").strip()
            for cohort in COHORTS for _, study in _studies(cohort)}
    stale = sorted(set(AS_THE_FILM_IS_READ) - held)
    assert not stale, stale


@pytest.mark.parametrize("emr_file", COHORTS)
def test_every_study_is_read_rather_than_repeated(emr_file):
    repeated = [f"{where}: {study.get('clinical_impression')}" for where, study in _studies(emr_file)
                if not it_concludes(str(study.get("description") or ""),
                                    str(study.get("clinical_impression") or ""))]
    assert not repeated, repeated[:5]


@pytest.mark.parametrize("emr_file", COHORTS)
def test_every_study_says_where_it_was_taken(emr_file):
    unsited = [where for where, study in _studies(emr_file)
               if str(study.get("anatomical_site") or "").strip() in ("", "Not stated")]
    assert not unsited, unsited


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_study_carries_a_key_the_shape_does_not_hold(emr_file):
    stray = [f"{where}: {sorted(set(study) & set(A_KEY_THE_SHAPE_DOES_NOT_HOLD))}"
             for where, study in _studies(emr_file)
             if set(study) & set(A_KEY_THE_SHAPE_DOES_NOT_HOLD)]
    assert not stray, stray


@pytest.mark.parametrize("emr_file", COHORTS)
def test_a_finding_reported_in_echoes_was_taken_on_an_ultrasound(emr_file):
    misfiled = [f"{where}: {study.get('modality')}" for where, study in _studies(emr_file)
                if A_SONOGRAPHERS_FINDING.search(str(study.get("description") or ""))
                and study.get("modality") != AN_ULTRASOUND]
    assert not misfiled, misfiled


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_finding_holds_a_readings_own_label_or_a_line_of_management(emr_file):
    intruders = [f"{where}: {study.get('description')}" for where, study in _studies(emr_file)
                 if re.search(r"\bImpression:|placed on low", str(study.get("description") or ""))]
    assert not intruders, intruders


@pytest.mark.parametrize("emr_file", COHORTS)
def test_every_study_this_pass_filled_now_says_something(emr_file):
    filled = {(mrn, event, position) for mrn, rows in AS_THE_STUDY_IS_FILED.items()
              for event, position, _ in rows}
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    for mrn, event, position in sorted(filled):
        encounters = emr.get(mrn)
        if not encounters:
            continue
        visit = [one for one in encounters if one["metadata"]["event_index"] == event]
        assert visit, f"{mrn} has no visit {event}"
        study = (visit[0].get("imaging_results") or [])[position]
        assert "Not stated" not in (str(study.get("description")),
                                    str(study.get("clinical_impression"))), f"{mrn} E{event}"


def test_each_hand_row_names_one_field_of_one_study():
    for mrn, rows in AS_THE_STUDY_SHOULD_READ.items():
        for event, position, field, was, instead in rows:
            assert field in ("description", "clinical_impression"), f"{mrn}: {field}"
            # A replacement containing its own anchor would append on every run.
            assert was != instead and was not in instead, f"{mrn}: {instead}"
            assert isinstance(event, int) and isinstance(position, int)
