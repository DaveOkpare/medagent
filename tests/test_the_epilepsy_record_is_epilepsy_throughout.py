"""The epilepsy record is epilepsy throughout.

Covers `let_the_epilepsy_record_be_epilepsy_throughout`: eight records that carried epilepsy on
their problem lists and multiple sclerosis in their codes, their summaries and their prose.
"""

import json
import pathlib
import re

import pytest

from sampling.let_the_epilepsy_record_be_epilepsy_throughout import (
    AS_THE_CODE_SHOULD_READ,
    AS_THE_PASSAGE_SHOULD_READ,
    AS_THE_SUMMARY_SHOULD_READ,
    BRIEFS_QUOTING_THEM,
    CODED_DIAGNOSES_CARRYING_THE_WRONG_CODE,
    EPILEPSY_UNSPECIFIED,
    EXAMINATIONS_RECORDING_CEREBELLAR_SIGNS,
    NAMES_TIDIED_IN_PASSING,
    MULTIPLE_SCLEROSIS,
    PASSAGES_WRITTEN_AS_MULTIPLE_SCLEROSIS,
    RECORDS_CALLING_MULTIPLE_SCLEROSIS_EPILEPSY,
    SUMMARIES_WRITTEN_AS_MULTIPLE_SCLEROSIS,
    THE_CODE_THE_CORPUS_USES_FOR_EPILEPSY_ELSEWHERE,
    VITAMIN_D_TARGETS_AN_ANTISEIZURE_DRUG_EARNS,
    loosely,
    the_one_span,
    the_summary_of,
    the_visit_of,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = (("patients.json", "emr.json", "session_seeds.json"),
                ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))
# The illness's own vocabulary, which an epilepsy record has no use for.
ITS_OWN_VOCABULARY = re.compile(r"relaps|remission|disease[-‑ ]modifying|corticosteroid burst|"
                                r"brain[ /]and[ /]spine|brain/spine", re.I)
# The letters, as a word. "Ms Bizimana" is a courtesy title and does not match.
THE_LETTERS = re.compile(r"\bMS\b")
AN_EPILEPSY_NAME = re.compile(r"epilep", re.I)
A_CEREBELLAR_FINDING = re.compile(r"cerebellar", re.I)
A_VITAMIN_D_TARGET = re.compile(r"25[-‑ ]hydroxyvitamin", re.I)


def the_cohorts():
    """Every cohort as its patients by number, its charts and its conversations."""
    for patient_file, chart_file, seed_file in COHORT_FILES:
        patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
        yield ({patient["mrn_no"]: patient for patient in patients},
               json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")),
               json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8")))


def the_coded_diagnoses():
    """Every coded diagnosis in the corpus, with where it sits."""
    for _, charts, _ in the_cohorts():
        for mrn, events in charts.items():
            for event in events if isinstance(events, list) else []:
                metadata = event.get("metadata") or {}
                for diagnosis in metadata.get("diagnoses") or []:
                    yield mrn, metadata.get("event_index"), diagnosis


def the_notes_of(mrn, charts):
    """Each note field of one record, with the visit and field it came from."""
    for event in charts.get(mrn) or []:
        index = (event.get("metadata") or {}).get("event_index")
        for field, written in (((event.get("note") or {}).get("note")) or {}).items():
            if isinstance(written, str):
                yield index, field, written


def test_the_roster_holds_what_was_measured():
    """The rosters are the counts the docstring reports, across eight records."""
    assert len(AS_THE_CODE_SHOULD_READ) == len({(row.mrn, row.index) for row in AS_THE_CODE_SHOULD_READ})
    assert len(AS_THE_SUMMARY_SHOULD_READ) == SUMMARIES_WRITTEN_AS_MULTIPLE_SCLEROSIS
    assert len(AS_THE_PASSAGE_SHOULD_READ) == PASSAGES_WRITTEN_AS_MULTIPLE_SCLEROSIS
    records = ({row.mrn for row in AS_THE_CODE_SHOULD_READ}
               | {row.mrn for row in AS_THE_SUMMARY_SHOULD_READ}
               | {row.mrn for row in AS_THE_PASSAGE_SHOULD_READ})
    assert len(records) == RECORDS_CALLING_MULTIPLE_SCLEROSIS_EPILEPSY


def test_no_epilepsy_is_coded_as_multiple_sclerosis():
    """Not one coded diagnosis named for epilepsy carries multiple sclerosis's code."""
    astray = [(mrn, index, diagnosis["name"]) for mrn, index, diagnosis in the_coded_diagnoses()
              if AN_EPILEPSY_NAME.search(str(diagnosis.get("name") or ""))
              and str(diagnosis.get("icd10_code")) == MULTIPLE_SCLEROSIS]
    assert astray == []


def test_multiple_sclerosis_is_coded_nowhere_in_the_corpus():
    """The code appears nowhere at all, because the corpus registers no such condition."""
    held = [(mrn, index, diagnosis["name"]) for mrn, index, diagnosis in the_coded_diagnoses()
            if str(diagnosis.get("icd10_code")) == MULTIPLE_SCLEROSIS]
    assert held == []


def test_the_corpus_still_codes_epilepsy_the_way_it_always_did():
    """Every repaired diagnosis now carries the code the corpus already used for epilepsy."""
    counted = sum(1 for _, _, diagnosis in the_coded_diagnoses()
                  if str(diagnosis.get("icd10_code")) == EPILEPSY_UNSPECIFIED)
    assert counted == THE_CODE_THE_CORPUS_USES_FOR_EPILEPSY_ELSEWHERE + CODED_DIAGNOSES_CARRYING_THE_WRONG_CODE


def test_no_coded_name_ends_on_a_stray_comma_or_space():
    """Two names were untidy: one "Epilepsy, " and one kidney stage ending on a space."""
    assert NAMES_TIDIED_IN_PASSING == 2
    astray = [(mrn, index, diagnosis["name"]) for mrn, index, diagnosis in the_coded_diagnoses()
              if str(diagnosis.get("name") or "") != str(diagnosis.get("name") or "").strip().rstrip(",")]
    assert astray == []


def test_the_eight_records_use_none_of_the_illness_vocabulary():
    """No relapse, no remission, no disease-modifying therapy, no corticosteroid burst."""
    records = {row.mrn for row in AS_THE_CODE_SHOULD_READ}
    for patients, charts, seeds in the_cohorts():
        for mrn in records & set(charts):
            for index, field, written in the_notes_of(mrn, charts):
                found = ITS_OWN_VOCABULARY.search(written)
                assert found is None, f"{mrn} E{index} {field}: {found.group(0)}"
            for entry in patients[mrn].get("expected_event_timeline") or []:
                written = str(entry.get("encounter_summary") or "")
                found = ITS_OWN_VOCABULARY.search(written)
                assert found is None, f"{mrn} summary E{entry['event_index']}: {found.group(0)}"
            for session in (seeds.get(mrn) or {}).get("sessions") or []:
                for segment in session.get("segments") or []:
                    written = str(segment.get("details") or "")
                    found = ITS_OWN_VOCABULARY.search(written)
                    assert found is None, f"{mrn} {session['session_id']}: {found.group(0)}"


def test_no_record_in_the_corpus_calls_an_illness_MS():
    """The letters, as a word, are gone from every summary and every brief."""
    for patients, _, seeds in the_cohorts():
        for mrn, patient in patients.items():
            for entry in patient.get("expected_event_timeline") or []:
                assert not THE_LETTERS.search(str(entry.get("encounter_summary") or "")), mrn
            for session in (seeds.get(mrn) or {}).get("sessions") or []:
                for segment in session.get("segments") or []:
                    assert not THE_LETTERS.search(str(segment.get("details") or "")), mrn


def test_every_repaired_summary_reads_the_new_way():
    """Each summary on the roster holds its replacement and not what it replaced."""
    for patients, _, _ in the_cohorts():
        for row in AS_THE_SUMMARY_SHOULD_READ:
            if row.mrn not in patients:
                continue
            written = str(the_summary_of(patients[row.mrn], row.index).get("encounter_summary") or "")
            assert row.instead in written, f"{row.mrn} E{row.index}"
            assert not loosely(row.was).search(written), f"{row.mrn} E{row.index}"


def test_every_repaired_passage_reads_the_new_way():
    """And each note sentence."""
    for _, charts, _ in the_cohorts():
        for row in AS_THE_PASSAGE_SHOULD_READ:
            if row.mrn not in charts:
                continue
            note = ((the_visit_of(charts[row.mrn], row.mrn, row.index).get("note") or {}).get("note")) or {}
            written = str(note.get(row.field) or "")
            assert row.instead in written, f"{row.mrn} E{row.index} {row.field}"


def test_the_briefs_quoting_a_repaired_summary_followed_it():
    """A brief that quoted a summary verbatim quotes the repaired one."""
    followed = 0
    for patients, _, seeds in the_cohorts():
        for row in AS_THE_SUMMARY_SHOULD_READ:
            if row.mrn not in patients:
                continue
            written = str(the_summary_of(patients[row.mrn], row.index).get("encounter_summary") or "")
            for session in (seeds.get(row.mrn) or {}).get("sessions") or []:
                for segment in session.get("segments") or []:
                    if written in str(segment.get("details") or ""):
                        followed += 1
    assert followed >= BRIEFS_QUOTING_THEM


def test_a_cerebellar_finding_is_left_alone():
    """A neurological examination records cerebellar signs about anyone."""
    counted = 0
    records = {row.mrn for row in AS_THE_CODE_SHOULD_READ}
    for _, charts, _ in the_cohorts():
        for mrn in records & set(charts):
            for _, _, written in the_notes_of(mrn, charts):
                counted += len(A_CEREBELLAR_FINDING.findall(written))
    assert counted == EXAMINATIONS_RECORDING_CEREBELLAR_SIGNS


def test_a_vitamin_d_target_is_left_alone():
    """An antiseizure drug depletes vitamin D, so the target is this patient's own."""
    counted = 0
    records = {row.mrn for row in AS_THE_CODE_SHOULD_READ}
    for _, charts, _ in the_cohorts():
        for mrn in records & set(charts):
            for _, _, written in the_notes_of(mrn, charts):
                counted += len(A_VITAMIN_D_TARGET.findall(written))
    assert counted == VITAMIN_D_TARGETS_AN_ANTISEIZURE_DRUG_EARNS


def test_an_anchor_matches_whatever_hyphen_the_note_used():
    """The matcher reads a plain anchor against the corpus's own typography."""
    assert loosely("disease-modifying").search("on disease‑modifying therapy") is not None
    assert loosely("in 12 months").search("in 12 months") is not None
    assert loosely("plain text").search("plain text") is not None


def test_an_anchor_found_twice_is_refused():
    """A span that is not unique cannot be replaced safely, so the pass says so."""
    with pytest.raises(ValueError, match="2 times, not once"):
        the_one_span("relapse and relapse", "relapse", "nowhere")


def test_an_anchor_found_never_is_refused():
    """Nor one that has gone."""
    with pytest.raises(ValueError, match="0 times, not once"):
        the_one_span("nothing of the kind", "relapse", "nowhere")


def test_a_missing_visit_is_refused():
    """A roster row naming a visit the chart has lost says which one."""
    with pytest.raises(KeyError, match="no visit 99"):
        the_visit_of([], "PT000495", 99)


def test_a_missing_planned_event_is_refused():
    """And a row naming an event the timeline has lost."""
    with pytest.raises(KeyError, match="no planned event 99"):
        the_summary_of({"mrn_no": "PT000495", "expected_event_timeline": []}, 99)
