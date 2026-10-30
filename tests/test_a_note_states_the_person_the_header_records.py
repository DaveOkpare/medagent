"""A note states the person its own header records.

Covers `let_a_note_state_the_person_the_header_records`: seven notes stating an age above the
patient's own, thirteen passages giving a man a female body, and two stating a life the header
denies.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_note_state_the_person_the_header_records import (
    AS_THE_AGE_SHOULD_READ,
    AS_THE_PASSAGE_SHOULD_READ,
    AS_THE_SUMMARY_SHOULD_READ,
    A_BARE_AGE,
    BRIEFS_QUOTING_THEM,
    BRIEF_FOLLOW_THROUGHS,
    DAYS_IN_A_YEAR,
    NOTES_STATING_AN_AGE_ABOVE_THE_HEADER,
    PASSAGES_GIVING_A_MAN_A_FEMALE_BODY,
    PASSAGES_STATING_A_LIFE_THE_HEADER_DENIES,
    RECORDS_THEY_SIT_IN,
    SUMMARIES_OFFERING_A_SCREEN_WHERE_APPLICABLE,
    a_name_of,
    the_age_at,
    the_age_settled,
    the_summary_of,
    the_visit_of,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
AN_AGE_IN_WORDS = re.compile(r"\b(\d{1,3})[‐‑‒–\s-]*year[‐‑‒–\s-]*old\b", re.I)
# A body only a woman has, named about the patient rather than about a partner. "cervical screening
# where applicable" is a service listed with its own condition attached, so it is not counted.
HER_OWN_BODY = re.compile(r"\b(periods that have stopped|peripartum|erythema of the vulva|vulvar area|"
                          r"bacterial vaginosis|carcinoma of the cervix|"
                          r"cervical screening(?! where applicable))\b", re.I)
# How far above the header an age may read before the visit's date cannot explain it.
A_YEAR_OF_ROUNDING = 1.0


def the_cohorts():
    """Every cohort as its patients by number, its charts and its conversations."""
    for cohort, (patient_file, chart_file, seed_file) in COHORT_FILES.items():
        patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
        yield (cohort,
               {patient["mrn_no"]: patient for patient in patients},
               json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")),
               json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8")))


def the_ages_stated_in_prose():
    """Each age a note states, with the patient it is about and the visit it sits on."""
    for _, patients, charts, _ in the_cohorts():
        for mrn, patient in patients.items():
            if patient.get("age") is None or not str(patient.get("name") or "").strip():
                continue
            bare = re.compile(a_name_of(patient) + A_BARE_AGE)
            for visit in charts.get(mrn) or []:
                index = (visit.get("metadata") or {}).get("event_index")
                for field, written in (((visit.get("note") or {}).get("note")) or {}).items():
                    if not isinstance(written, str):
                        continue
                    for pattern in (AN_AGE_IN_WORDS, bare):
                        for found in pattern.finditer(written):
                            yield mrn, patient, visit, index, field, float(found.group(1))


def test_the_rosters_hold_what_was_measured():
    """The rosters are the counts the docstring reports."""
    assert len(AS_THE_AGE_SHOULD_READ) == NOTES_STATING_AN_AGE_ABOVE_THE_HEADER
    assert len({row.mrn for row in AS_THE_AGE_SHOULD_READ}) == RECORDS_THEY_SIT_IN
    assert (len(AS_THE_PASSAGE_SHOULD_READ) + len(AS_THE_SUMMARY_SHOULD_READ)
            == PASSAGES_GIVING_A_MAN_A_FEMALE_BODY + PASSAGES_STATING_A_LIFE_THE_HEADER_DENIES)


def test_no_note_states_an_age_above_the_patients_own():
    """No past visit can make a patient older than the header says they are today."""
    astray = [(mrn, index, field, said, patient["age"])
              for mrn, patient, _, index, field, said in the_ages_stated_in_prose()
              if said > float(patient["age"]) + A_YEAR_OF_ROUNDING]
    assert astray == []


def test_every_repaired_age_is_the_age_the_visit_gives():
    """Each replacement is the age the header and the visit's own offset agree on."""
    for cohort, patients, charts, _ in the_cohorts():
        for row in AS_THE_AGE_SHOULD_READ:
            if row.cohort != cohort:
                continue
            visit = the_visit_of(charts[row.mrn], row.mrn, row.index)
            assert round(the_age_at(patients[row.mrn], visit)) == row.instead, row.mrn
            note = ((visit.get("note") or {}).get("note")) or {}
            written = str(note.get(row.field) or "")
            bare = re.compile(a_name_of(patients[row.mrn]) + A_BARE_AGE)
            said = [int(found.group(1)) for found in bare.finditer(written)]
            assert row.instead in said, f"{row.mrn} E{row.index}: {said}"
            assert row.was not in said, f"{row.mrn} E{row.index}: {said}"


def test_the_repaired_ages_all_moved_downwards():
    """Every one of the seven was reading older than the patient, never younger."""
    assert all(row.was > row.instead for row in AS_THE_AGE_SHOULD_READ)


def test_no_man_in_the_corpus_is_given_a_female_body():
    """Not one note or summary names a woman's body about a male patient."""
    for _, patients, charts, _ in the_cohorts():
        for mrn, patient in patients.items():
            if patient.get("sex") != "M":
                continue
            for visit in charts.get(mrn) or []:
                index = (visit.get("metadata") or {}).get("event_index")
                for field, written in (((visit.get("note") or {}).get("note")) or {}).items():
                    if not isinstance(written, str):
                        continue
                    found = HER_OWN_BODY.search(written)
                    assert found is None, f"{mrn} E{index} {field}: {found.group(0)}"
            for entry in patient.get("expected_event_timeline") or []:
                found = HER_OWN_BODY.search(str(entry.get("encounter_summary") or ""))
                assert found is None, f"{mrn} summary E{entry['event_index']}: {found.group(0)}"


def test_every_repaired_passage_reads_the_new_way():
    """Each note passage on the roster holds its replacement."""
    for cohort, _, charts, _ in the_cohorts():
        for row in AS_THE_PASSAGE_SHOULD_READ:
            if row.cohort != cohort:
                continue
            note = ((the_visit_of(charts[row.mrn], row.mrn, row.index).get("note") or {}).get("note")) or {}
            assert row.instead in str(note.get(row.field) or ""), f"{row.mrn} E{row.index} {row.field}"


def test_every_repaired_summary_reads_the_new_way():
    """And each summary."""
    for cohort, patients, _, _ in the_cohorts():
        for row in AS_THE_SUMMARY_SHOULD_READ:
            if row.cohort != cohort:
                continue
            written = str(the_summary_of(patients[row.mrn], row.index).get("encounter_summary") or "")
            assert row.instead in written, f"{row.mrn} E{row.index}"


def test_the_briefs_quoting_a_repaired_summary_followed_it():
    """A brief that quoted a settled summary quotes the repaired one."""
    distinct, follows = set(), 0
    for cohort, patients, _, seeds in the_cohorts():
        for row in AS_THE_SUMMARY_SHOULD_READ:
            if row.cohort != cohort:
                continue
            written = str(the_summary_of(patients[row.mrn], row.index).get("encounter_summary") or "")
            for session in (seeds.get(row.mrn) or {}).get("sessions") or []:
                for segment in session.get("segments") or []:
                    if written in str(segment.get("details") or ""):
                        distinct.add((row.mrn, session["session_id"], segment["segment_id"]))
                        follows += 1
    assert len(distinct) == BRIEFS_QUOTING_THEM
    assert follows == BRIEF_FOLLOW_THROUGHS


def test_the_pregnant_pharmacist_is_the_fisherwoman_the_header_records():
    """Her occupation, her pregnancy status and her disability flag all agree with the summary now."""
    patients = {patient["mrn_no"]: patient
                for patient in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    patient = patients["PT000940"]
    written = str(the_summary_of(patient, 1).get("encounter_summary") or "")
    assert patient["occupation"] == "Fisherwoman"
    assert patient["pregnancy_status"] == "No current or prior pregnancy"
    assert patient["has_disability"] is False
    assert "fisherwoman" in written
    assert "pregnant" not in written
    assert "wheelchair" not in written


def test_a_screen_offered_where_applicable_is_left_alone():
    """Three genital-warts summaries in men list the screen with its own condition attached."""
    counted = 0
    for _, patients, _, _ in the_cohorts():
        for patient in patients.values():
            if patient.get("sex") != "M":
                continue
            for entry in patient.get("expected_event_timeline") or []:
                counted += str(entry.get("encounter_summary") or "").count(
                    "cervical screening where applicable")
    assert counted == SUMMARIES_OFFERING_A_SCREEN_WHERE_APPLICABLE


def test_an_age_read_against_a_visit_with_no_offset_is_refused():
    """A visit the pass cannot date cannot settle an age, so it says so."""
    with pytest.raises(ValueError, match="offset"):
        the_age_at({"mrn_no": "PT000777", "age": 40}, {"metadata": {}})


def test_an_age_read_for_a_patient_with_no_age_is_refused():
    """Nor can a header with no age."""
    with pytest.raises(ValueError, match="age None"):
        the_age_at({"mrn_no": "PT000777"}, {"metadata": {"date_offset": "-1 year"}})


def test_a_patient_with_no_name_is_refused():
    """A bare age is read after the patient's own name, so a nameless header cannot be read."""
    with pytest.raises(ValueError, match="no name"):
        a_name_of({"mrn_no": "PT000777", "name": ""})


def test_a_replacement_that_the_visit_denies_is_refused():
    """A roster row whose new age the visit's own offset does not give is refused."""
    patients = {patient["mrn_no"]: patient
                for patient in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    row = AS_THE_AGE_SHOULD_READ[0]._replace(instead=99)
    with pytest.raises(ValueError, match="not 99"):
        the_age_settled(patients[row.mrn], charts[row.mrn], row)


def test_a_year_is_the_length_the_pass_uses():
    """The age at a visit is read with a year of 365.25 days, as the corpus's offsets are."""
    assert DAYS_IN_A_YEAR == pytest.approx(365.25)
