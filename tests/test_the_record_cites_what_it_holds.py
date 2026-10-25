"""Holding a note's scene-setting sentence to the admission it names."""

import json
import pathlib
from typing import Any, Dict, List

import pytest

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_the_record_stop_citing_what_it_lost import (
    AN_ADMISSION_IS_CITED,
    Admission,
    citations_settled,
    the_admission_cited,
    the_admissions_in,
    the_illness_cited,
    the_interval_written,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
A_CITATION = ("{when} ago Claudine was in intensive care with {illness}, and that admission is "
              "the background to this consultation. ")


def visit(index: int, offset: str, setting: str = "Outpatient Clinic", illness: str = "",
          **note: str) -> Dict[str, Any]:
    diagnoses = [{"name": illness, "icd10_code": "X00"}] if illness else []
    return {"metadata": {"event_index": index, "date_offset": offset, "setting": setting,
                         "diagnoses": diagnoses},
            "note": {"note": dict(note)}}


def record(when: str, illness: str, **given: Any) -> List[Dict[str, Any]]:
    """An admission six months back, and a visit today citing it as `when ago` for `illness`."""
    opening = A_CITATION.format(when=when, illness=illness)
    return [visit(1, "-6 months", "Inpatient Ward", given.get("admitted_for", "Severe malaria")),
            visit(2, "-0 days", "Outpatient Clinic", "Hypertension",
                  subjective=opening + "She is here for her blood pressure.")]


def test_an_admission_carries_what_it_was_for() -> None:
    held = the_admissions_in(record("5 weeks", "Severe malaria"))
    assert len(held) == 1
    assert "Severe malaria" in held[0].illnesses


def test_an_outpatient_visit_is_not_an_admission() -> None:
    assert the_admissions_in([visit(1, "-6 months", "Outpatient Clinic", "Severe malaria")]) == []


def test_the_sentence_names_its_illness() -> None:
    found = AN_ADMISSION_IS_CITED.search(A_CITATION.format(when="5 weeks", illness="Cholera"))
    assert the_illness_cited(found) == "Cholera"


def _cited(when: str, admissions: List[Admission], asked_on: float = 0.0):
    found = AN_ADMISSION_IS_CITED.search(A_CITATION.format(when=when, illness="Severe malaria"))
    return the_admission_cited(found, asked_on, admissions)


def test_an_admission_for_that_illness_answers_the_citation() -> None:
    assert _cited("5 weeks", [Admission(35.0, ("Severe malaria",))]) is not None


def test_an_admission_for_another_illness_does_not() -> None:
    assert _cited("5 weeks", [Admission(35.0, ("Tuberculous lymphadenitis",))]) is None


def test_a_visit_cannot_be_its_own_background() -> None:
    assert _cited("4 weeks", [Admission(0.0, ("Severe malaria",))]) is None


def test_the_nearest_matching_admission_is_the_one_meant() -> None:
    cited = _cited("5 weeks", [Admission(400.0, ("Severe malaria",)),
                               Admission(33.0, ("Severe malaria",))])
    assert cited is not None and cited.days == 33.0


def test_a_citation_the_record_answers_is_left_alone() -> None:
    encounters = record("5 weeks", "Severe malaria")
    encounters[0]["metadata"]["date_offset"] = "-35 days"
    assert not citations_settled(encounters)
    assert "intensive care" in encounters[1]["note"]["note"]["subjective"]


def test_a_citation_the_record_cannot_answer_goes() -> None:
    encounters = record("4 weeks", "Acute anterior myocardial infarction")
    counted = citations_settled(encounters)
    assert counted["a citation of an admission the record does not hold"] == 1
    assert encounters[1]["note"]["note"]["subjective"] == "She is here for her blood pressure."


def test_an_interval_is_written_from_the_admission_it_names() -> None:
    encounters = record("4 weeks", "Severe malaria")
    counted = citations_settled(encounters)
    assert counted["an interval written from the admission it names"] == 1
    assert "6 months ago Claudine" in encounters[1]["note"]["note"]["subjective"]


def test_rewriting_the_interval_leaves_no_double_plural() -> None:
    encounters = record("4 weeks", "Severe malaria")
    citations_settled(encounters)
    assert "monthss" not in encounters[1]["note"]["note"]["subjective"]


def test_it_settles() -> None:
    for when, illness in (("4 weeks", "Severe malaria"), ("4 weeks", "Tetanus")):
        encounters = record(when, illness)
        citations_settled(encounters)
        assert not citations_settled(encounters)


def test_an_interval_takes_the_unit_that_reads() -> None:
    assert the_interval_written(3.0) == ("3", "day")
    assert the_interval_written(35.0) == ("5", "week")
    assert the_interval_written(180.0) == ("6", "month")
    assert the_interval_written(1200.0) == ("3", "year")


@pytest.fixture(scope="module")
def visits():
    """Every visit in both cohorts, as (record number, the visit, the record's admissions)."""
    held = []
    for name in ("emr.json", "emr_eval.json"):
        for mrn, encounters in json.loads((DATA_DIR / name).read_text(encoding="utf-8")).items():
            admissions = the_admissions_in(encounters)
            held.extend((mrn, encounter, admissions) for encounter in encounters)
    return held


def test_no_note_cites_an_admission_the_record_does_not_hold(visits):
    """A visit read against an admission that is not on the record is a reader sent looking for
    something that was never there."""
    for mrn, encounter, admissions in visits:
        asked_on = parse_date_offset_days_ago(
            str((encounter.get("metadata") or {}).get("date_offset") or ""))
        if asked_on is None:
            continue
        for written in ((encounter.get("note") or {}).get("note") or {}).values():
            if not isinstance(written, str):
                continue
            for found in AN_ADMISSION_IS_CITED.finditer(written):
                assert the_admission_cited(found, asked_on, admissions) is not None, (
                    f"{mrn} visit {encounter['metadata']['event_index']}: {found.group(0)[:90]}")
