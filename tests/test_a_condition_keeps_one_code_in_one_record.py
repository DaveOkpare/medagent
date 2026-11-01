"""One condition keeps one code inside one record.

Eighteen conditions in twelve records carried two codes stating facts that cannot both be true: a
hepatitis B with and without the delta agent, a chronic pancreatitis alcohol-induced and not, a
rheumatoid arthritis seropositive and seronegative, and a cardiomyopathy coded as rheumatic valve
disease. Each is now the one its own record's evidence gives.
"""

import json
import pathlib
import re
from collections import defaultdict

from sampling.let_a_condition_keep_one_code_in_one_record import (
    AS_THE_CODE_READS,
    AS_THE_NAME_READS,
    AS_THE_PASSAGE_READS,
    A_DILATED_CARDIOMYOPATHY,
    CHRONIC_PANCREATITIS_NOT_FROM_ALCOHOL,
    HEPATITIS_B_WITHOUT_THE_DELTA_AGENT,
    OF_THOSE_THE_TWO_CODES_CONTRADICT,
    RECORDS_THOSE_SIT_IN,
    SEROPOSITIVE_RHEUMATOID_ARTHRITIS,
    the_codes_settled,
    the_name_settled,
    the_passage_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
# Pairs that state a per-visit state rather than a fact about the patient, so a record may hold
# both: a sickle cell disease with and without a crisis, an urgency and then an emergency.
A_PAIR_A_RECORD_MAY_HOLD_BOTH_OF = {("D57.0", "D57.1"), ("I16.0", "I16.1"), ("N40.0", "N40.1")}


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _the_codes_by_condition(emr):
    """Every named condition in a cohort and the codes it carries, keyed by record."""
    for mrn, encounters in emr.items():
        held = defaultdict(set)
        for encounter in encounters:
            for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                key = " ".join(re.sub(r"[^a-z ]", " ",
                                      str(diagnosis.get("name") or "").lower()).split())
                code = str(diagnosis.get("icd10_code") or "")
                if key and code:
                    held[key].add(code)
        yield mrn, held


def test_no_record_carries_both_codes_of_a_contradicting_pair():
    contradicting = {(row.was, row.instead) for row in AS_THE_CODE_READS}
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, held in _the_codes_by_condition(emr):
            for key, codes in held.items():
                for pair in contradicting:
                    assert not set(pair) <= codes, f"{mrn} codes {key!r} both ways"


def test_no_code_the_evidence_denies_is_left_anywhere():
    for row in AS_THE_CODE_READS:
        _, emr = _cohort(row.cohort)
        for encounter in emr[row.mrn]:
            for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                assert diagnosis.get("icd10_code") != row.was


def test_the_class_the_docstring_counted_is_the_class_the_roster_names():
    # The roster holds one row per code that moves, so a record with three wrong codes for one
    # condition contributes three rows and one condition.
    assert len({row.mrn for row in AS_THE_CODE_READS}) == RECORDS_THOSE_SIT_IN
    assert len(AS_THE_CODE_READS) >= OF_THOSE_THE_TWO_CODES_CONTRADICT


def test_the_hepatitis_records_all_read_without_the_delta_agent():
    _, emr = _cohort("main")
    hepatitis = [row for row in AS_THE_CODE_READS
                 if row.instead == HEPATITIS_B_WITHOUT_THE_DELTA_AGENT]
    assert len(hepatitis) == 7
    for row in hepatitis:
        coded = {str(diagnosis.get("icd10_code") or "")
                 for encounter in emr[row.mrn]
                 for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ()
                 if str(diagnosis.get("icd10_code") or "") in ("B18.0", "B18.1")}
        assert coded <= {HEPATITIS_B_WITHOUT_THE_DELTA_AGENT}


def test_no_hepatitis_record_claims_a_delta_agent():
    _, emr = _cohort("main")
    for row in AS_THE_CODE_READS:
        if row.instead != HEPATITIS_B_WITHOUT_THE_DELTA_AGENT:
            continue
        said = json.dumps(emr[row.mrn], ensure_ascii=False)
        assert not re.search(r"with delta agent|\bHDV\b|hepatitis D", said, re.IGNORECASE)


def test_the_pancreatitis_records_are_not_coded_alcohol_induced():
    assert len([row for row in AS_THE_CODE_READS
                if row.instead == CHRONIC_PANCREATITIS_NOT_FROM_ALCOHOL]) == 3


def test_the_rheumatoid_record_is_coded_seropositive_as_its_panel_reads():
    _, emr = _cohort("main")
    coded = {str(diagnosis.get("icd10_code") or "")
             for encounter in emr["PT000095"]
             for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ()
             if "rheumatoid" in str(diagnosis.get("name") or "").lower()}
    assert coded == {SEROPOSITIVE_RHEUMATOID_ARTHRITIS}
    said = json.dumps(emr["PT000095"], ensure_ascii=False)
    assert re.search(r"Rheumatoid Factor.{0,80}Positive", said, re.IGNORECASE)


def test_each_cardiomyopathy_record_codes_it_one_way():
    _, emr = _cohort("main")
    for mrn in ("PT000124", "PT000136", "PT000288"):
        coded = {diagnosis["icd10_code"] for encounter in emr[mrn]
                 for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ()
                 if "cardiomyopathy" in str(diagnosis.get("name") or "").lower()
                 and not str(diagnosis.get("name") or "").lower().startswith("chronic heart")}
        assert coded == {A_DILATED_CARDIOMYOPATHY}, mrn


def test_no_cardiomyopathy_record_mentions_rheumatic_disease():
    _, emr = _cohort("main")
    for mrn in ("PT000124", "PT000136", "PT000288"):
        said = json.dumps(emr[mrn], ensure_ascii=False)
        assert not re.search(r"rheumatic", said, re.IGNORECASE), mrn


def test_no_mangled_name_is_left():
    for row in AS_THE_NAME_READS:
        _, emr = _cohort(row.cohort)
        names = {str(diagnosis.get("name") or "")
                 for encounter in emr[row.mrn]
                 for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ()}
        assert row.was not in names
        assert row.instead in names


def test_every_passage_quoting_a_code_reads_the_new_one():
    for row in AS_THE_PASSAGE_READS:
        _, emr = _cohort(row.cohort)
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        written = ((encounter.get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written
        assert row.was not in written


def test_the_rheumatic_prophylaxis_is_gone_from_the_cardiomyopathy():
    _, emr = _cohort("main")
    said = json.dumps(emr["PT000136"], ensure_ascii=False)
    assert "secondary prophylaxis for rheumatic heart disease" not in said


def test_a_per_visit_pair_is_left_alone():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for _, held in _the_codes_by_condition(emr):
            for codes in held.values():
                for pair in A_PAIR_A_RECORD_MAY_HOLD_BOTH_OF:
                    if set(pair) <= codes:
                        return
    raise AssertionError("no per-visit pair survived, so the pass cut more than its class")


def test_a_record_already_coded_one_way_is_left_alone():
    encounters = [{"metadata": {"event_index": 1,
                                "diagnoses": [{"name": "x", "icd10_code": "B18.1"}]}}]
    assert the_codes_settled(encounters, AS_THE_CODE_READS[0]) == 0


def test_a_record_with_no_diagnoses_is_left_alone():
    assert the_codes_settled([{"metadata": {"event_index": 1}}], AS_THE_CODE_READS[0]) == 0
    assert the_codes_settled([], AS_THE_CODE_READS[0]) == 0


def test_a_name_that_is_absent_is_left_alone():
    assert the_name_settled([], AS_THE_NAME_READS[0]) == 0


def test_a_passage_that_is_absent_is_left_alone():
    assert the_passage_settled([], AS_THE_PASSAGE_READS[0]) == 0
    assert the_passage_settled([{"metadata": {"event_index": AS_THE_PASSAGE_READS[0].at}}],
                               AS_THE_PASSAGE_READS[0]) == 0
