"""A finding is one the rest of its own record supports.

PT000298 was named a major fault in six review rounds and twice marked for deletion. It is not a
uniquely broken record: it is the intersection of six small classes, and it held a part of five of
them. Each class is held down here, and so are the four censuses the refutations rest on, because
a refutation that stops being true should fail rather than go quiet.
"""

import json
import pathlib
import re

from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_a_finding_be_one_the_record_supports import (
    EVERY_READING,
    THE_NOTE_HIGHLIGHTS,
    THE_SUMMARY,
    the_plan_entry_at,
    the_signs_affirmed_in,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
# Most national blood services in these countries take donors up to this age.
THE_OLDEST_A_DONOR_IS = 65
# Extensive oral or oesophageal candidiasis is an AIDS-defining illness. Above this count it does
# not happen, and a record that names the count has answered the question itself.
A_COUNT_THAT_REFUTES_IT = 200
A_YEAR = 365.0

# What the corpus holds, which is the population each class above was measured against and the
# figure that keeps it from drifting. Each was measured before the repair and is held after it:
# fifteen visits described an extensive thrush and four were corrected; nineteen scenes found the
# infection at a donation and seven were given an opener their record supports; forty-one visits
# denied the stigmata and the one that contradicted its own record was corrected. The twenty
# summaries stating a course still state one -- four of them now state the length their note
# orders.
VISITS_DESCRIBING_EXTENSIVE_CANDIDIASIS = 11
SCENES_FINDING_IT_AT_A_DONATION = 12
SUMMARIES_STATING_A_HEPATITIS_C_COURSE = 20
VISITS_DENYING_THE_STIGMATA = 40


def _cohorts():
    for cohort, (patients_file, emr_file) in COHORTS.items():
        yield (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
               json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _every_visit():
    for patients, emr in _cohorts():
        for patient in patients:
            for visit in emr.get(patient["mrn_no"]) or []:
                yield patient, visit


def _every_plan_entry():
    for patients, emr in _cohorts():
        for patient in patients:
            for entry in patient.get("expected_event_timeline") or ():
                yield patient, entry, emr.get(patient["mrn_no"]) or []


def _as_written(visit):
    return json.dumps(visit.get("note"), ensure_ascii=False)


def test_every_reading_now_says_what_its_record_supports():
    for patients, emr in _cohorts():
        held = {str(patient["mrn_no"]): patient for patient in patients}
        for _, rows in EVERY_READING:
            for row in rows:
                patient = held.get(row.mrn)
                if patient is None:
                    continue
                assert row.was not in _where_it_sits(patient, emr, row), (row.mrn, row.at)
                assert row.instead in _where_it_sits(patient, emr, row), (row.mrn, row.at)


def _where_it_sits(patient, emr, row):
    if row.where == THE_SUMMARY:
        return str(the_plan_entry_at(patient, row.at)["encounter_summary"])
    if row.where == THE_NOTE_HIGHLIGHTS:
        entry = the_plan_entry_at(patient, row.at)
        return " | ".join(entry["key_highlights"]["note_highlights"])
    visit = the_visit_at(emr.get(row.mrn) or [], row.at)
    return str(visit["note"]["note"][row.where])


def test_no_reading_overlaps_the_one_that_replaces_it():
    for _, rows in EVERY_READING:
        for row in rows:
            assert row.was not in row.instead, row.was
            assert row.instead not in row.was, row.instead


EXTENSIVE = re.compile(r"(?:extensive|severe|widespread|oesophageal|esophageal)[^.;]{0,40}"
                       r"candidiasis|candidiasis[^.;]{0,30}(?:covering|extensive)", re.I)
A_COUNT = re.compile(r"CD4[^0-9]{0,24}(\d{2,4})", re.I)


def test_no_visit_describes_an_aids_defining_thrush_beside_a_count_that_refutes_it():
    for _, visit in _every_visit():
        said = _as_written(visit)
        if not EXTENSIVE.search(said):
            continue
        counted = [int(one) for one in A_COUNT.findall(said)]
        assert not counted or min(counted) <= A_COUNT_THAT_REFUTES_IT, (
            visit["metadata"]["mrn_no"], visit["metadata"]["event_index"], counted)


def test_the_census_of_visits_describing_an_extensive_thrush_has_not_moved():
    counted = sum(1 for _, visit in _every_visit() if EXTENSIVE.search(_as_written(visit)))
    assert counted == VISITS_DESCRIBING_EXTENSIVE_CANDIDIASIS


A_DONATION = re.compile(r"at blood donation", re.I)
HEPATITIS_C = re.compile(r"hepatitis c", re.I)


def _the_donation_scenes():
    for patient, entry, visits in _every_plan_entry():
        if A_DONATION.search(json.dumps(entry, ensure_ascii=False)):
            yield patient, entry, visits


def test_no_discovery_is_narrated_at_a_visit_that_is_not_the_discovery():
    for patient, entry, _ in _the_donation_scenes():
        when = days_ago(str(entry.get("planned_date_offset") or "")) or 0.0
        earlier = [one.get("event_index") for one in patient["expected_event_timeline"]
                   if HEPATITIS_C.search(str(one.get("linked_condition") or ""))
                   and (days_ago(str(one.get("planned_date_offset") or "")) or 0.0) > when]
        assert not earlier, (patient["mrn_no"], entry.get("event_index"), earlier)


def test_no_scene_dates_a_donation_nobody_of_that_age_gives():
    for patient, entry, _ in _the_donation_scenes():
        when = days_ago(str(entry.get("planned_date_offset") or "")) or 0.0
        assert patient["age"] - when / A_YEAR <= THE_OLDEST_A_DONOR_IS, patient["mrn_no"]


def test_the_census_of_scenes_finding_it_at_a_donation_has_not_moved():
    assert len(list(_the_donation_scenes())) == SCENES_FINDING_IT_AT_A_DONATION


A_COURSE = re.compile(r"(?:sofosbuvir|daclatasvir|velpatasvir)[^.;]{0,80}?for (\d+)\s*weeks", re.I)
WEEKS = re.compile(r"for (\d+)\s*weeks", re.I)


def _the_course_lengths():
    for patient, entry, visits in _every_plan_entry():
        found = A_COURSE.search(str(entry.get("encounter_summary") or ""))
        if not found:
            continue
        visit = the_visit_at(visits, entry.get("event_index"))
        said = _as_written(visit) if visit else ""
        in_the_note = sorted({int(one) for one in WEEKS.findall(said)
                              if re.search(r"(?:sofosbuvir|daclatasvir|velpatasvir)"
                                           r"[^.;]{0,90}for %s\s*weeks" % one, said, re.I)})
        yield patient, entry, int(found.group(1)), in_the_note


def test_no_summary_states_a_course_length_its_own_note_denies():
    for patient, entry, claimed, in_the_note in _the_course_lengths():
        assert not in_the_note or claimed in in_the_note, (
            patient["mrn_no"], entry.get("event_index"), claimed, in_the_note)


def test_the_census_of_summaries_stating_a_course_has_not_moved():
    assert len(list(_the_course_lengths())) == SUMMARIES_STATING_A_HEPATITIS_C_COURSE


DENIES_THE_STIGMATA = re.compile(r"no stigmata of chronic liver disease|"
                                 r"liver and spleen (?:non.palpable|not palpable)", re.I)
CIRRHOSIS = re.compile(r"cirrhos", re.I)


def test_no_examination_denies_the_stigmata_two_earlier_visits_affirmed():
    for patients, emr in _cohorts():
        for patient in patients:
            visits = emr.get(patient["mrn_no"]) or []
            summaries = {one.get("event_index"): str(one.get("encounter_summary") or "")
                         for one in patient.get("expected_event_timeline") or ()}
            for visit in visits:
                if not DENIES_THE_STIGMATA.search(_as_written(visit)):
                    continue
                when = days_ago(str(visit["metadata"]["date_offset"])) or 0.0
                affirmed = [one["metadata"]["event_index"] for one in visits
                            if (days_ago(str(one["metadata"]["date_offset"])) or 0.0) > when
                            and the_signs_affirmed_in(
                                _as_written(one) + " "
                                + summaries.get(one["metadata"]["event_index"], ""))
                            and CIRRHOSIS.search(json.dumps(one, ensure_ascii=False))]
                assert len(affirmed) < 2, (patient["mrn_no"],
                                           visit["metadata"]["event_index"], affirmed)


def test_the_census_of_visits_denying_the_stigmata_has_not_moved():
    counted = sum(1 for _, visit in _every_visit()
                  if DENIES_THE_STIGMATA.search(_as_written(visit)))
    assert counted == VISITS_DENYING_THE_STIGMATA


AN_ELEVATED_ALT = re.compile(r"given elevated ALT", re.I)
A_NORMAL_ALT = re.compile(r"ALT within normal limits|normal ALT|normal alanine aminotransferase|"
                          r"low.normal ALT", re.I)


def test_no_summary_names_a_reason_its_own_note_denies():
    for patient, entry, visits in _every_plan_entry():
        if not AN_ELEVATED_ALT.search(str(entry.get("encounter_summary") or "")):
            continue
        visit = the_visit_at(visits, entry.get("event_index"))
        assert not (visit and A_NORMAL_ALT.search(_as_written(visit))), (
            patient["mrn_no"], entry.get("event_index"))


def test_a_denial_carries_its_whole_sentence():
    """The bug that cost two of the five candidates this pass first found."""
    assert the_signs_affirmed_in("No jaundice, hepatomegaly or splenomegaly.") == []
    assert the_signs_affirmed_in(
        "a soft abdomen without palpable hepatomegaly or splenomegaly, no spider angiomas") == []


def test_a_sentence_with_no_denial_affirms_every_sign_it_names():
    affirmed = the_signs_affirmed_in(
        "Palmar erythema, spider naevi, firm nodular liver edge and splenomegaly.")
    assert len(affirmed) == 4


def test_a_contrastive_word_hands_the_sentence_back():
    assert the_signs_affirmed_in("no ascites but marked palmar erythema") == ["palmar erythema"]


def test_a_denial_does_not_reach_into_the_next_sentence():
    assert the_signs_affirmed_in("No ascites. Spider naevi across the chest.") == ["Spider naevi"]


def test_an_empty_passage_affirms_nothing():
    assert the_signs_affirmed_in("") == []


def test_the_record_whose_hepatitis_c_was_only_in_its_chart_now_lists_it():
    patients, _ = next(iter(_cohorts()))
    held = next(one for one in patients if one["mrn_no"] == "PT000273")
    assert any(HEPATITIS_C.search(one) for one in held["medical_conditions"])
