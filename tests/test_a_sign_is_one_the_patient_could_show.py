"""A recorded sign is one the patient's own body could show.

Covers `let_a_sign_be_one_the_patient_could_show`: the paediatric severe-pneumonia template's
expiratory grunt, feeding clause and return precaution, given to adults.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_sign_be_one_the_patient_could_show import (
    AS_AN_ADULT_IS_WARNED,
    AS_THE_CHEST_IS_EXAMINED,
    AS_THE_FEEDING_IS_PLANNED,
    AS_THE_PATIENT_IS_WARNED,
    AsTheFindingReads,
    read_for_an_adult,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
A_YEAR_OF = {"year": 1.0, "month": 1 / 12, "week": 1 / 52, "day": 1 / 365.25}
AN_OFFSET = re.compile(r"-?(\d+(?:\.\d+)?)\s*(year|month|week|day)s?")
AN_ADULT = 15.0
EVERY_ROW = [row for rows in (AS_THE_CHEST_IS_EXAMINED, AS_THE_FEEDING_IS_PLANNED,
                              AS_THE_PATIENT_IS_WARNED)
             for cohort in rows for row in rows[cohort]]


def years_before(offset):
    """How long before today a visit's date offset puts it."""
    return sum(float(figure) * A_YEAR_OF[unit] for figure, unit in AN_OFFSET.findall(str(offset or "")))


def the_charts():
    """Every cohort's chart and the ages its visits were at."""
    for cohort, chart_file in CHART_FILES.items():
        chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
        patients = json.loads(
            (DATA_DIR / ("patients.json" if cohort == "train" else "patient_eval.json")
             ).read_text(encoding="utf-8"))
        ages = {one["mrn_no"]: float(one.get("age") or 0) for one in patients}
        yield cohort, chart, ages


def every_adult_note():
    """Every note written for a patient fifteen or older, as one string."""
    for _, chart, ages in the_charts():
        for mrn, visits in chart.items():
            for visit in visits:
                at = ages[mrn] - years_before((visit.get("metadata") or {}).get("date_offset"))
                if at >= AN_ADULT:
                    yield mrn, (visit.get("metadata") or {}).get("event_index"), json.dumps(
                        (visit.get("note") or {}).get("note") or {}, ensure_ascii=False)


@pytest.fixture(scope="module")
def charts():
    return {cohort: json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
            for cohort, name in CHART_FILES.items()}


def the_note_of(charts, cohort, mrn, at):
    """One visit's note body."""
    return (the_visit_at(charts[cohort][mrn], at).get("note") or {}).get("note") or {}


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_every_row_reads_the_new_way(charts, cohort):
    for rows in (AS_THE_CHEST_IS_EXAMINED, AS_THE_FEEDING_IS_PLANNED, AS_THE_PATIENT_IS_WARNED):
        for row in rows[cohort]:
            written = str(the_note_of(charts, cohort, row.mrn, row.at).get(row.field) or "")
            assert row.instead in written, f"{row.mrn} E{row.at} {row.field}"
            assert row.was not in written, f"{row.mrn} E{row.at} {row.field}"


def test_no_adult_examination_records_an_expiratory_grunt():
    grunting = [(mrn, at) for mrn, at, written in every_adult_note() if "grunting" in written.lower()]
    assert grunting == []


def test_no_adult_plan_offers_a_childs_feeding_clause():
    offered = [(mrn, at) for mrn, at, written in every_adult_note()
               if "if unable to feed" in written.lower()]
    assert offered == []


def test_no_adult_return_precaution_warns_of_inability_to_feed():
    warned = [(mrn, at) for mrn, at, written in every_adult_note()
              if "inability to feed," in written.lower()]
    assert warned == []


def test_a_child_may_still_grunt():
    grunting = [one for _, chart, ages in the_charts() for mrn, visits in chart.items()
                for one in visits
                if ages[mrn] - years_before((one.get("metadata") or {}).get("date_offset")) < AN_ADULT
                and "grunting" in json.dumps((one.get("note") or {}).get("note") or {}).lower()]
    assert grunting, "the paediatric sign should survive in children"


def test_the_adult_warning_is_the_one_the_corpus_already_uses():
    assert AS_AN_ADULT_IS_WARNED == "inability to maintain oral intake"
    written = [mrn for mrn, _, note in every_adult_note() if "maintain oral intake" in note]
    assert len(written) >= len(AS_THE_PATIENT_IS_WARNED["train"])


def test_every_row_keeps_the_findings_beside_the_one_it_removes():
    for row in EVERY_ROW:
        for word in ("nasal flaring", "cyanosis", "recession", "retraction"):
            assert (word in row.was) == (word in row.instead), f"{row.mrn} {word}"


def test_a_passage_already_read_for_an_adult_is_left_alone():
    row = AsTheFindingReads("PT000000", 1, "objective", "flaring, grunting, recession",
                            "flaring, recession")
    assert read_for_an_adult({"objective": "On examination flaring, recession."}, row) is False


def test_a_passage_holding_neither_reading_is_refused():
    row = AsTheFindingReads("PT000000", 1, "objective", "flaring, grunting, recession",
                            "flaring, recession")
    with pytest.raises(ValueError, match="neither reading"):
        read_for_an_adult({"objective": "Chest clear."}, row)


def test_no_row_is_listed_twice():
    seen = [(row.mrn, row.at, row.field, row.was) for row in EVERY_ROW]
    assert len(seen) == len(set(seen))
