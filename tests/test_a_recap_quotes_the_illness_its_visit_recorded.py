"""A recap quotes the illness its visit recorded.

Covers `let_a_recap_quote_the_illness_its_visit_recorded`: twelve briefs in eleven records whose
quoted summary named a diagnosis the record holds nowhere, left behind when a diversification pass
retyped the cited visit.
"""

import difflib
import json
import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_a_recap_quote_the_illness_its_visit_recorded import (
    AS_THE_RECAP_SHOULD_READ,
    A_RECAP_QUOTES_IT,
    OF_THOSE_ANOTHER_VISIT_IN_THE_SAME_RECORD,
    OF_THOSE_AN_ILLNESS_THE_RECORD_HAS_NOWHERE,
    QUOTES_NAMING_ONE_THE_RECORD_CANNOT_ACCOUNT_FOR,
    RECORDS_THEY_SIT_IN,
    the_cited_visit_of,
    the_segment_of,
    the_summary_of,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
# How the generator's summary shape states the diagnosis. The plan follows the semicolon, so a
# species in parentheses -- "(S. mansoni)" -- stays inside the name.
A_SUMMARY_NAMES_IT = re.compile(r"Diagnosed with ([^;]+);")
# How close a quoted name has to be to one the record holds to be that name spelled differently.
A_NAME_THE_RECORD_HOLDS_ABOVE = 0.72


def the_cohorts():
    """Every cohort as its patients by number, its charts and its conversations."""
    for cohort, (patient_file, chart_file, seed_file) in COHORT_FILES.items():
        patients = read(DATA_DIR / patient_file)
        yield (cohort,
               {patient["mrn_no"]: patient for patient in patients},
               read(DATA_DIR / chart_file),
               read(DATA_DIR / seed_file))


def the_diagnoses_of(patient, events):
    """Every name a record calls a diagnosis, in lower case."""
    held = set()
    for event in events if isinstance(events, list) else []:
        metadata = event.get("metadata") or {}
        held.update(str(item.get("name") or "").lower() for item in metadata.get("diagnoses") or [])
        held.add(str(metadata.get("linked_condition") or "").lower())
    for entry in patient.get("expected_event_timeline") or []:
        held.add(str(entry.get("linked_condition") or "").lower())
        named = A_SUMMARY_NAMES_IT.search(str(entry.get("encounter_summary") or ""))
        if named:
            held.add(named.group(1).strip().lower())
    held.discard("")
    return held


def the_quotes_naming_a_diagnosis():
    """Each brief whose quoted summary states a diagnosis, with the name and what the record holds."""
    for _, patients, charts, seeds in the_cohorts():
        for mrn, conversations in seeds.items():
            patient = patients.get(mrn) or {}
            held = the_diagnoses_of(patient, charts.get(mrn))
            for session in conversations.get("sessions") or []:
                for segment in session.get("segments") or []:
                    quoted = A_RECAP_QUOTES_IT.search(str(segment.get("details") or ""))
                    if quoted is None:
                        continue
                    named = A_SUMMARY_NAMES_IT.search(quoted.group("quote"))
                    if named is None:
                        continue
                    yield mrn, session.get("session_id"), named.group(1).strip().lower(), held


def the_record_holds(name, held):
    """Whether a record holds a name, spelled its way or close to it."""
    if name in held:
        return True
    return max((difflib.SequenceMatcher(None, name, other).ratio() for other in held),
               default=0.0) >= A_NAME_THE_RECORD_HOLDS_ABOVE


def test_the_roster_holds_what_was_measured():
    """The roster is the twelve briefs the docstring reports, across eleven records."""
    rows = [row for rows in AS_THE_RECAP_SHOULD_READ.values() for row in rows]
    assert len(rows) == QUOTES_NAMING_ONE_THE_RECORD_CANNOT_ACCOUNT_FOR
    assert len({row.mrn for row in rows}) == RECORDS_THEY_SIT_IN


def test_no_quote_names_a_diagnosis_the_record_has_nowhere():
    """Every quoted diagnosis is one the patient's own record holds."""
    astray = [(mrn, session, name) for mrn, session, name, held in the_quotes_naming_a_diagnosis()
              if not the_record_holds(name, held)]
    assert astray == []


# Far enough below the 3,677 the pass left that a link repair or a moved conversation does not
# change it, and far enough above zero that a check reading nothing cannot pass.
A_CENSUS_WORTH_TRUSTING = 3000


def test_the_check_reads_the_quotes_naming_a_diagnosis_rather_than_finding_none():
    """An exact count here was edited by every pass that moved a citation; the floor is what matters."""
    assert len(list(the_quotes_naming_a_diagnosis())) >= A_CENSUS_WORTH_TRUSTING


def test_every_repaired_brief_quotes_the_visit_it_cites():
    """Each brief on the roster now quotes the current summary of its one cited visit, verbatim."""
    for cohort, patients, _, seeds in the_cohorts():
        for row in AS_THE_RECAP_SHOULD_READ[cohort]:
            segment = the_segment_of(seeds[row.mrn], row)
            quoted = A_RECAP_QUOTES_IT.search(str(segment.get("details") or ""))
            assert quoted is not None, f"{row.mrn} {row.session} quotes nothing"
            summary = the_summary_of(patients[row.mrn], the_cited_visit_of(segment, row))
            assert quoted.group("quote") == summary, f"{row.mrn} {row.session}"


def test_no_repaired_brief_still_names_the_retired_illness():
    """The illness each cited visit stopped recording is gone from the brief that described it."""
    for cohort, _, _, seeds in the_cohorts():
        for row in AS_THE_RECAP_SHOULD_READ[cohort]:
            details = str(the_segment_of(seeds[row.mrn], row).get("details") or "")
            assert row.retired not in details, f"{row.mrn} {row.session} still says {row.retired}"


def test_a_segment_citing_two_visits_is_refused():
    """A quote cannot be aimed at a record that names two visits, so the pass says so."""
    row = AS_THE_RECAP_SHOULD_READ["train"][0]
    with pytest.raises(ValueError, match="not one visit"):
        the_cited_visit_of({"linked_emr_event_indices": [3, 4]}, row)


def test_a_segment_citing_nothing_is_refused():
    """Nor at a record that names none."""
    row = AS_THE_RECAP_SHOULD_READ["train"][0]
    with pytest.raises(ValueError, match="not one visit"):
        the_cited_visit_of({"linked_emr_event_indices": []}, row)


def test_a_missing_segment_is_refused():
    """A roster row naming a segment the corpus has lost says which one."""
    row = AS_THE_RECAP_SHOULD_READ["train"][0]
    with pytest.raises(KeyError, match=row.session):
        the_segment_of({"sessions": []}, row)


def test_an_event_with_no_summary_reads_as_absent():
    """A timeline that records no summary for an event returns the empty string, not `None`."""
    assert the_summary_of({"expected_event_timeline": [{"event_index": 3}]}, 3) == ""
    assert the_summary_of({}, 3) == ""


def test_the_roster_splits_as_the_docstring_reads_it():
    """Eleven retired names the record has nowhere; one that belongs to another visit in it."""
    nowhere = elsewhere = 0
    for cohort, patients, charts, _ in the_cohorts():
        for row in AS_THE_RECAP_SHOULD_READ[cohort]:
            held = json.dumps([patients[row.mrn], charts[row.mrn]], ensure_ascii=False).lower()
            if row.retired.lower() in held:
                elsewhere += 1
            else:
                nowhere += 1
    assert nowhere == OF_THOSE_AN_ILLNESS_THE_RECORD_HAS_NOWHERE
    assert elsewhere == OF_THOSE_ANOTHER_VISIT_IN_THE_SAME_RECORD
