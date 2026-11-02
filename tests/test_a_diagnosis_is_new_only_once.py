"""A diagnosis is newly made once, not twice in the same record.

PT000418 and PT000287 each coded "HIV infection, newly diagnosed" at two admissions weeks apart,
on the same three drugs and the same CD4 count of 86.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_diagnosis_be_new_only_once import (
    AS_A_SUMMARY_NAMES_IT,
    AsThePassageReads,
    AS_IT_READS_ON_TREATMENT,
    AS_IT_WAS_NEWLY_DIAGNOSED,
    AS_THE_PASSAGE_READS,
    NAMES_CODED_NEW_AT_TWO_VISITS,
    OF_THOSE_AN_EPISODE_STAYS_THE_FIRST,
    RECORDS_DIAGNOSED_TWICE,
    THE_VISITS_DIAGNOSED_AGAIN,
    WHERE_A_DIAGNOSIS_IS_HIGHLIGHTED,
    the_diagnosis_settled,
    the_passage_settled,
    the_timeline_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
IT_IS_NEWLY_MADE = re.compile(r"\bnewly diagnosed\b|\bnew diagnosis\b", re.IGNORECASE)
# An episode stays the first one however many visits review it, so this name may repeat.
AN_EPISODE_STAYS_THE_FIRST = re.compile(r"first[\s‑-]episode", re.IGNORECASE)


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _the_visit(cohort, mrn, at):
    _, emr = _cohort(cohort)
    return next(one for one in emr[mrn]
                if (one.get("metadata") or {}).get("event_index") == at)


def test_no_record_codes_one_newly_made_diagnosis_at_two_visits():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            seen = {}
            for encounter in encounters:
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                    name = str(diagnosis.get("name") or "")
                    if not IT_IS_NEWLY_MADE.search(name):
                        continue
                    seen.setdefault(name, []).append(
                        (encounter.get("metadata") or {}).get("event_index"))
            for name, where in seen.items():
                assert len(where) == 1, (mrn, name, where)


def test_an_episode_may_stay_the_first_at_more_than_one_visit():
    """The refuted half of the class: PT000144 and PT001253 code a first episode twice."""
    repeated = set()
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            seen = {}
            for encounter in encounters:
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                    name = str(diagnosis.get("name") or "")
                    if AN_EPISODE_STAYS_THE_FIRST.search(name):
                        seen.setdefault(name, 0)
                        seen[name] += 1
            if any(count > 1 for count in seen.values()):
                repeated.add(mrn)
    assert len(repeated) == OF_THOSE_AN_EPISODE_STAYS_THE_FIRST


def test_every_moved_visit_codes_the_name_it_now_holds():
    for row in THE_VISITS_DIAGNOSED_AGAIN:
        named = [str(one.get("name")) for one in
                 (_the_visit(row.cohort, row.mrn, row.at).get("metadata") or {})
                 .get("diagnoses") or ()]
        assert row.instead in named, row.mrn
        assert row.was not in named, row.mrn


def test_the_earlier_visit_keeps_the_diagnosis():
    """It is the one that documents the act, so the later visit is the one that moved."""
    for row in THE_VISITS_DIAGNOSED_AGAIN:
        _, emr = _cohort(row.cohort)
        earlier = [str(one.get("name"))
                   for encounter in emr[row.mrn]
                   if (encounter.get("metadata") or {}).get("event_index") < row.at
                   for one in (encounter.get("metadata") or {}).get("diagnoses") or ()]
        assert AS_IT_WAS_NEWLY_DIAGNOSED in earlier, row.mrn


def test_no_moved_visit_still_claims_its_treatment_as_just_begun():
    for row in AS_THE_PASSAGE_READS:
        body = (_the_visit(row.cohort, row.mrn, row.at).get("note") or {}).get("note") or {}
        written = str(body.get(row.field) or "")
        assert row.instead in written, (row.mrn, row.field)
        assert row.was not in written, (row.mrn, row.field)


def test_every_moved_timeline_names_what_its_visit_codes():
    for row in THE_VISITS_DIAGNOSED_AGAIN:
        patients, _ = _cohort(row.cohort)
        patient = next(one for one in patients if str(one["mrn_no"]) == row.mrn)
        planned = next(one for one in patient.get("expected_event_timeline") or ()
                       if one.get("event_index") == row.at)
        highlights = (planned.get("key_highlights") or {}).get(WHERE_A_DIAGNOSIS_IS_HIGHLIGHTED)
        assert row.was not in (highlights or []), row.mrn
        assert AS_A_SUMMARY_NAMES_IT.format(name=row.was) not in \
            str(planned.get("encounter_summary") or ""), row.mrn


def test_a_settled_record_moves_nothing():
    for row in THE_VISITS_DIAGNOSED_AGAIN:
        patients, emr = _cohort(row.cohort)
        patient = next(one for one in patients if str(one["mrn_no"]) == row.mrn)
        assert the_diagnosis_settled(emr[row.mrn], row) == 0, row.mrn
        assert the_timeline_settled(patient, row) == 0, row.mrn
    for row in AS_THE_PASSAGE_READS:
        _, emr = _cohort(row.cohort)
        assert the_passage_settled(emr[row.mrn], row) == 0, row.mrn


def test_a_replacement_inside_its_own_anchor_still_settles():
    """A replacement that is a substring of its own anchor must not be read as settled early.

    Asking whether the new passage is present would call such a row settled before it ran, which
    is how the row for "responded well to ART initiation" first failed to fire.
    """
    row = AsThePassageReads("main", "PT000000", 1, "plan",
                            "responded well to ART initiation", "responded well to ART")
    encounters = [{"metadata": {"event_index": 1},
                   "note": {"note": {"plan": f"The patient {row.was}."}}}]
    assert the_passage_settled(encounters, row) == 1
    assert encounters[0]["note"]["note"]["plan"] == f"The patient {row.instead}."
    assert the_passage_settled(encounters, row) == 0


def test_a_field_holding_neither_reading_is_refused():
    row = AS_THE_PASSAGE_READS[0]
    encounters = [{"metadata": {"event_index": row.at},
                   "note": {"note": {row.field: "Something else entirely."}}}]
    with pytest.raises(ValueError, match="does not hold"):
        the_passage_settled(encounters, row)


def test_the_census_counts_the_class():
    assert len(THE_VISITS_DIAGNOSED_AGAIN) == RECORDS_DIAGNOSED_TWICE
    assert RECORDS_DIAGNOSED_TWICE + OF_THOSE_AN_EPISODE_STAYS_THE_FIRST == \
        NAMES_CODED_NEW_AT_TWO_VISITS
    assert all(row.instead == AS_IT_READS_ON_TREATMENT for row in THE_VISITS_DIAGNOSED_AGAIN)
