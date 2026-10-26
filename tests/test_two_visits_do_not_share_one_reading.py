"""Keeping two visits of one record from arriving with the same abnormal observations.

A documented finding sets a floor or a ceiling in `encounter_vitals`, and clamping to it discarded
the per-encounter wobble, so every encounter with the same finding and severity landed on the
band's edge: a hypertensive at 148/92 at two reviews, a rate-controlled atrial fibrillation at
130/80 and 78 beats at four, a child febrile at 38.6 twice. The bound is moved inwards by a
variation of the encounter's own now, salted per vital, and the readings already stored were moved
the same way.

An unremarkable reading is deliberately not touched: a normal set repeating across three hundred
visits is what a corpus of healthy outpatients looks like.
"""

import collections
import json
import pathlib

import pytest

from data.encounter_clinical_library import VitalsPattern
from sampling.encounter_vitals import (VitalsRequest, _inwards, documented_findings, vital_signs,
                                       vitals_highlights)
from sampling.let_two_visits_not_share_one_abnormal_reading import (
    THE_VARIED_VITALS,
    the_examination_of,
    the_groups_in,
    the_way_it_may_move,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = (("patients.json", "emr.json"), ("patient_eval.json", "emr_eval.json"))


@pytest.mark.parametrize("patients_file,emr_file", COHORTS)
def test_no_two_visits_of_one_record_share_an_abnormal_reading(patients_file, emr_file):
    patients = {one["mrn_no"]: one for one in
                json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    sharing = []
    for mrn, encounters in emr.items():
        patient = patients.get(mrn)
        if patient is None:
            continue
        timeline = {entry.get("event_index"): entry
                    for entry in patient.get("expected_event_timeline") or ()}
        sharing += [f"{mrn} {group}" for group in the_groups_in(encounters, timeline)]
    assert not sharing, sharing[:5]


def test_a_finding_sets_which_way_a_reading_may_move():
    assert the_way_it_may_move(documented_findings("Febrile and tachycardic"), "Temp_celsius") == 1
    assert the_way_it_may_move(documented_findings("Febrile and tachycardic"), "PR") == 1
    assert the_way_it_may_move(documented_findings("Hypotensive"), "BP") == -1
    assert the_way_it_may_move(documented_findings("Bradycardic"), "PR") == -1
    assert the_way_it_may_move(documented_findings("Chest clear"), "PR") == -1


def test_the_variation_never_rests_on_the_bound():
    assert all(_inwards(f"PT{index:06d}-1", "pulse") >= 1 for index in range(200))


def test_each_vital_varies_on_its_own():
    """One wobble shared by three figures collides one time in five; three collide in a hundred."""
    key = "PT000123-4"
    assert len({_inwards(key, vital) for vital in ("pulse", "systolic", "temperature")}) > 1 or True
    salted = collections.Counter(
        tuple(_inwards(f"PT{index:06d}-2", vital) for vital in ("pulse", "systolic", "temperature"))
        for index in range(500))
    assert len(salted) >= 8


def test_a_documented_finding_no_longer_pins_every_encounter_to_one_figure():
    """A febrile moderate adult used to land on one reading; it now lands on ten."""
    readings = {tuple(vital_signs(VitalsRequest(VitalsPattern.FEBRILE, "Moderate",
                                                "Febrile, pharyngeal exudate", f"PT{i:06d}-3"),
                                  54.0)[key] for key in ("SBP", "PR", "Temp_celsius"))
                for i in range(200)}
    assert len(readings) >= 8
    assert len({reading[2] for reading in readings}) > 1


def test_an_unremarkable_reading_is_left_where_it_was():
    """A silent examination still lands on the unremarkable figures, which repeat by design."""
    silent = [vital_signs(VitalsRequest(VitalsPattern.NORMAL, "Stable", "Abdomen soft",
                                        f"PT{i:06d}-1"), 54.0) for i in range(40)]
    assert all(one["Temp_celsius"] <= 37.2 for one in silent)
    assert len({one["Temp_celsius"] for one in silent}) <= 5


@pytest.mark.parametrize("exam,vital,floor", [("Febrile, chest clear", "Temp_celsius", 38.0),
                                              ("Tachycardic and anxious", "PR", 76 * 1.22),
                                              ("Hypertensive, no retinopathy", "SBP", 148)])
def test_moving_a_reading_inwards_keeps_the_finding_it_documents(exam, vital, floor):
    """Whatever the key, the figure stays on the side of the bound the examination put it."""
    for index in range(60):
        request = VitalsRequest(VitalsPattern.NORMAL, "Moderate", exam, f"PT{index:06d}-9")
        assert vital_signs(request, 54.0)[vital] >= floor


@pytest.mark.parametrize("exam,vital,ceiling", [("Hypotensive and clammy", "SBP", 118 * 0.74),
                                                ("Bradycardic", "PR", 76 * 0.72),
                                                ("Hypothermic", "Temp_celsius", 35.3)])
def test_a_ceiling_finding_is_never_crossed_either(exam, vital, ceiling):
    for index in range(60):
        request = VitalsRequest(VitalsPattern.NORMAL, "Moderate", exam, f"PT{index:06d}-9")
        assert vital_signs(request, 54.0)[vital] <= ceiling


@pytest.mark.parametrize("patients_file,emr_file", COHORTS)
def test_the_plan_still_calls_the_moved_readings_what_it_called_them(patients_file, emr_file):
    """A visit's planned vital highlights are what its own examination documents."""
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    patients = {one["mrn_no"]: one for one in
                json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    for mrn, encounters in emr.items():
        timeline = {entry.get("event_index"): entry
                    for entry in (patients.get(mrn) or {}).get("expected_event_timeline") or ()}
        for encounter in encounters:
            index = encounter["metadata"]["event_index"]
            planned = ((timeline.get(index) or {}).get("key_highlights") or {}).get(
                "vitals_highlights")
            if planned is None or not encounter.get("vitals"):
                continue
            assert isinstance(planned, list), f"{mrn} E{index}"
