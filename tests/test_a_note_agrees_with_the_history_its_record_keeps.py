"""A note agrees with the history its own record keeps.

Covers `let_a_note_agree_with_the_history_its_record_keeps`: the six notes denying a history their
chart diagnoses, the two recalling an admission it lacks, and the limb, the clauses, the
occupation, the figures and the operation their own records settle.
"""

import functools
import json
import re
from pathlib import Path

import pytest

from sampling.let_a_note_agree_with_the_history_its_record_keeps import (
    AN_ILLNESS_ITS_OWN_FIGURES_DENY,
    A_DURATION_THE_DELIVERY_DATE_REFUTES,
    AN_OPERATION_THE_RECORD_NEVER_HAD,
    A_CLAUSE_A_CHILD_CANNOT_CARRY,
    A_LIFE_THE_HEADER_GIVES,
    A_VITAL_SETTLED,
    DENIES_A_HISTORY_THE_RECORD_HOLDS,
    DESCRIBES_A_LIMB_THE_RECORD_REMOVED,
    EVERY_PASSAGE_SETTLED,
    RECALLS_AN_ADMISSION_THE_CHART_LACKS,
    APassageSettled,
    recorded,
    settled,
    the_cohort_of,
    the_visit_at,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
A_CHILD_IS_UNDER = 18


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=None)
def _records(cohort):
    rows = json.loads((DATA_DIR / RECORD_FILES[cohort]).read_text(encoding="utf-8"))
    return {row["mrn_no"]: row for row in rows}


def _the_visit(row):
    return the_visit_at(_cohort(the_cohort_of(row.mrn))[row.mrn], row.at)


def _the_passage(row):
    return ((_the_visit(row).get("note") or {}).get("note") or {}).get(row.field) or ""


def _the_passages(event):
    note = (event.get("note") or {}).get("note") or {}
    for key, value in note.items():
        if isinstance(value, str):
            yield key, value
        elif isinstance(value, list):
            for index, item in enumerate(value):
                if isinstance(item, str):
                    yield f"{key}[{index}]", item


def _whole(mrn, at):
    event = the_visit_at(_cohort(the_cohort_of(mrn))[mrn], at)
    return " ".join(passage for _, passage in _the_passages(event))


def test_the_roster_is_the_class_that_was_measured():
    assert len(EVERY_PASSAGE_SETTLED) == 18
    assert len(DENIES_A_HISTORY_THE_RECORD_HOLDS) == 6
    assert len(RECALLS_AN_ADMISSION_THE_CHART_LACKS) == 2
    assert len(DESCRIBES_A_LIMB_THE_RECORD_REMOVED) == 2
    assert len(A_CLAUSE_A_CHILD_CANNOT_CARRY) == 2
    assert len(A_LIFE_THE_HEADER_GIVES) == 1
    assert len(AN_ILLNESS_ITS_OWN_FIGURES_DENY) == 2
    assert len(A_DURATION_THE_DELIVERY_DATE_REFUTES) == 2
    assert len(AN_OPERATION_THE_RECORD_NEVER_HAD) == 1
    assert len(A_VITAL_SETTLED) == 3


@pytest.mark.parametrize("row", EVERY_PASSAGE_SETTLED,
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.field}")
def test_every_passage_reads_the_way_the_record_settles_it(row):
    passage = _the_passage(row)
    assert row.was not in passage
    if row.instead:
        assert row.instead in passage


@pytest.mark.parametrize("row", RECALLS_AN_ADMISSION_THE_CHART_LACKS, ids=lambda row: row.mrn)
def test_a_removed_recall_leaves_a_note_that_still_says_something(row):
    assert len(_the_passage(row)) > 80


@pytest.mark.parametrize("mrn,words", [
    ("PT000176", "4 weeks ago Dieudonne was brought in as an emergency with Suicidal ideation"),
    ("PT000197", "6 months ago Bernadette was admitted to the ward with Atrial fibrillation"),
])
def test_a_recall_the_chart_does_hold_is_left_whole(mrn, words):
    """Three sentences of the same shape name an admission the chart records; none moves."""
    assert any(words in passage for event in _cohort("train")[mrn]
               for _, passage in _the_passages(event))


@pytest.mark.parametrize("mrn,at,illness", [
    ("PT000194", 14, r"peptic ulcer"),
    ("PT000220", 14, r"tuberculosis"),
    ("PT000311", 9, r"urinary tract infection"),
    ("EV000063", 5, r"diabetes"),
    ("EV000127", 9, r"diabetes"),
    ("PT000135", 16, r"diabetes"),
])
def test_no_note_denies_a_history_an_earlier_visit_diagnoses(mrn, at, illness):
    whole = _whole(mrn, at)
    # The gap may not cross a clause boundary: "denies any recent trauma **and** his type 2
    # diabetes is treated with metformin" denies the trauma, not the diabetes.
    denial = re.compile(r"(?:denies|no history of|no known|no previous|no prior)"
                        r"(?:(?!\band\b|\bbut\b)[^.;]){0,40}" + illness, re.I)
    assert denial.search(whole) is None
    assert re.search(illness, whole, re.I) is not None


@pytest.mark.parametrize("mrn,at,words", [
    ("PT000197", 17, "carcinoma of the cervix"),
    ("PT000259", 10, "no known chronic illnesses besides hypertension"),
])
def test_a_denial_the_reading_refutes_is_left_whole(mrn, at, words):
    """Four of the detector's nine hits deny something other than the recorded illness."""
    assert words in _whole(mrn, at)


def test_the_swollen_limb_is_the_one_he_still_has():
    """His visit 3 names the right transtibial residual limb, so the oedema is on the left."""
    stump = _whole("PT000448", 3)
    assert "right" in stump and "residual limb" in stump
    filariasis = _whole("PT000448", 4)
    assert "left leg" in filariasis
    assert not re.search(r"right (?:leg|lower limb)", filariasis, re.I)


def test_no_child_is_counselled_on_drinking():
    for row in A_CLAUSE_A_CHILD_CANNOT_CARRY:
        age = _records(the_cohort_of(row.mrn))[row.mrn]["age"]
        assert age < A_CHILD_IS_UNDER
    assert "safe drinking practices" not in _whole("PT000176", 12)
    assert "improves after a small amount of alcohol" not in _whole("PT000425", 13)


def test_the_tremor_keeps_the_evidence_that_names_it():
    """Taking the alcohol clause out must not take the essential tremor's own features."""
    whole = _whole("PT000425", 13)
    assert "similar tremor is present in his father" in whole
    assert "postural and kinetic tremor" in whole


def test_the_occupation_is_the_one_the_header_gives():
    record = _records("eval")["EV000131"]
    assert record["occupation"] == "Tailor / seamstress"
    assert "domestic worker" not in _whole("EV000131", 15)
    assert "work as a tailor" in _whole("EV000131", 15)


# The thresholds this visit's own plan warns the patient to return on.
THE_NOTES_OWN_RED_FLAGS = {"Temp_celsius": 38.5, "RR": 30}
NOT_HYPOXIC = 94


@pytest.mark.parametrize("row", A_VITAL_SETTLED, ids=lambda row: row.reading)
def test_every_settled_vital_is_the_reading_the_visit_recorded(row):
    here = the_visit_at(_cohort(the_cohort_of(row.mrn))[row.mrn], row.at)
    assert (here.get("vitals") or {}).get(row.reading) == row.instead


@pytest.mark.parametrize("row", A_VITAL_SETTLED, ids=lambda row: row.reading)
def test_no_settled_vital_meets_the_red_flag_its_own_plan_warns_on(row):
    """The plan tells him to return on a fever over 38.5 or a rate over 30, so the visit that
    writes that advice cannot already have met it."""
    if row.reading in THE_NOTES_OWN_RED_FLAGS:
        assert row.instead < THE_NOTES_OWN_RED_FLAGS[row.reading]
    else:
        assert row.instead >= NOT_HYPOXIC


def test_a_fever_is_the_only_settled_vital_above_his_own_range():
    """An upper respiratory infection raises the temperature; it does not drop the saturation."""
    events = _cohort("eval")["EV000059"]
    here = the_visit_at(events, 5)
    for row in A_VITAL_SETTLED:
        elsewhere = [one for one in
                     ((other.get("vitals") or {}).get(row.reading) for other in events
                      if other is not here) if one is not None]
        if row.reading == "Temp_celsius":
            assert row.instead > max(elsewhere)
        else:
            assert min(elsewhere) <= row.instead <= max(elsewhere)


def test_the_respiratory_infection_is_no_longer_months_old():
    whole = _whole("EV000059", 5)
    assert "2–3 months" not in whole
    assert "four days" in whole
    assert "90 %" not in whole


def test_the_vitals_and_the_note_state_the_same_figures():
    """The objective restates the vitals block, so both sides had to move together."""
    event = the_visit_at(_cohort("eval")["EV000059"], 5)
    vitals = event.get("vitals") or {}
    objective = ((event.get("note") or {}).get("note") or {}).get("objective") or ""
    assert f"temperature {vitals['Temp_celsius']}" in objective
    assert f"respiratory rate {vitals['RR']}" in objective
    assert f"{vitals['oxygen_saturation_pct']} %" in objective


def test_the_six_weeks_belong_to_the_visit_that_first_wrote_them():
    """Visit 1 dates the delivery six weeks before itself; visit 2 may not repeat the figure."""
    assert "six weeks since delivery" in _whole("EV000310", 1)
    assert "six weeks since delivery" not in _whole("EV000310", 2)
    # The interval pass re-dates the companion claim in the same note.
    assert "8\u2011months post" in _whole("EV000310", 2) or "8 months post" in _whole(
        "EV000310", 2) or "8\u202fmonths post" in _whole("EV000310", 2)


def test_the_operation_the_record_never_had_is_a_referral_again():
    whole = _whole("PT000489", 2)
    assert "has since been carried out" not in whole
    assert "clear margins" not in whole
    assert "gynaecological oncology" in whole
    # Her later admission is what refutes the claim, and it stays as it is.
    assert "bulky 5 cm cervical lesion" in _whole("PT000489", 7)


def test_a_row_already_written_is_not_written_twice():
    for row in (DENIES_A_HISTORY_THE_RECORD_HOLDS[0],
                RECALLS_AN_ADMISSION_THE_CHART_LACKS[0]):
        event = json.loads(json.dumps(_the_visit(row)))
        assert settled(event, row) is False


def test_a_vital_already_written_is_not_written_twice():
    row = A_VITAL_SETTLED[0]
    event = json.loads(json.dumps(_the_visit(row)))
    assert recorded(event, row) is False


def test_a_row_whose_words_are_gone_is_refused():
    row = APassageSettled("PT000489", 2, "subjective",
                          "The radical nephrectomy", "The radical cystectomy")
    event = json.loads(json.dumps(_the_visit(row)))
    with pytest.raises(ValueError, match="not once"):
        settled(event, row)
