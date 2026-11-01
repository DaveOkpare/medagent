"""A pregnancy lasts as long as a pregnancy, and a record carries only the one it has.

Thirteen records claimed a pregnancy at visits more than three hundred days apart. Three held two
dated pregnancies and are right to; the rest had a header clause stamped onto visits outside the
window their own gestational ages give. The three that stay are named here, so a new one appearing
fails rather than going quiet.
"""

import json
import pathlib
import re

from sampling.let_a_pregnancy_last_as_long_as_a_pregnancy import (
    AS_THE_CITATION_READS,
    AS_THE_DIAGNOSIS_READS,
    AS_THE_PREGNANCY_READS,
    A_PREGNANCY_RUNS_FOR_DAYS,
    the_days_a_record_claims_a_pregnancy_over,
    the_records_claiming_too_long_a_pregnancy,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json", "session_seeds.json"),
           "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
# The records that span more than one pregnancy and date each of them, so the wide span is right.
# PT000061 runs five weeks, then thirteen, twenty-five, thirty and thirty-four across a later one.
# EV000101 and EV000126 are each nine weeks twice, years apart. PT000082 is nine weeks ten months
# ago and twenty-four weeks now; PT000449 ten to thirty-three weeks twenty months ago and
# twenty-four weeks now; PT000048 eighteen to twenty weeks three years ago and ten to thirty-eight
# weeks since; EV000023 eight weeks coded two years ago and the one its header gives. EV000046
# dates three, which the span explains and which its age of twenty-one makes a question about the
# generator rather than about the calendar.
WHOSE_SPAN_IS_MORE_THAN_ONE_PREGNANCY = {"PT000048", "PT000061", "PT000082", "PT000449",
                                         "EV000023", "EV000046", "EV000101", "EV000126"}
A_RECORD_WITH_NO_CERVICAL_CANCER = "PT000082"


def _cohort(cohort):
    patients_file, emr_file, seeds_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8")))


def test_only_the_records_dating_more_than_one_pregnancy_still_span_more_than_one():
    spanning = set()
    for cohort in COHORTS:
        patients, emr, _ = _cohort(cohort)
        spanning |= {mrn for mrn, _ in the_records_claiming_too_long_a_pregnancy(patients, emr)}
    assert spanning == WHOSE_SPAN_IS_MORE_THAN_ONE_PREGNANCY


def test_every_retyped_passage_now_reads_the_way_it_was_asked_to():
    for row in AS_THE_PREGNANCY_READS + AS_THE_DIAGNOSIS_READS:
        _, emr, _ = _cohort(row.cohort)
        visit = next((one for one in emr.get(row.mrn) or []
                      if one["metadata"]["event_index"] == row.at), None)
        assert visit is not None, (row.mrn, row.at)
        written = str(visit["note"]["note"].get(row.field) or "")
        assert row.was not in written, (row.mrn, row.at, row.field)
        if row.instead:
            assert row.instead in written, (row.mrn, row.at, row.field)


def test_no_retyped_passage_overlaps_the_reading_that_replaces_it():
    for row in AS_THE_PREGNANCY_READS + AS_THE_DIAGNOSIS_READS:
        assert row.was not in row.instead, row.was
        if row.instead:
            assert row.instead not in row.was, row.instead


def test_every_moved_citation_points_at_a_visit_the_record_holds():
    for row in AS_THE_CITATION_READS:
        _, emr, seeds = _cohort(row.cohort)
        charted = {one["metadata"]["event_index"] for one in emr[row.mrn]}
        session = next(one for one in seeds[row.mrn]["sessions"]
                       if str(one["session_id"]) == row.session)
        segment = next(one for one in session["segments"]
                       if str(one["segment_id"]) == row.segment)
        cited = tuple(segment["linked_emr_event_indices"] or ())
        assert cited == row.instead, (row.mrn, row.session, row.segment, cited)
        assert set(cited) <= charted


A_KIDNEY_INFECTION = re.compile(r"pyelonephritis", re.IGNORECASE)


def test_every_moved_citation_points_at_a_visit_that_holds_its_illness():
    """A care plan may cite a recent review beside the visit that holds the illness."""
    for row in AS_THE_CITATION_READS:
        _, emr, seeds = _cohort(row.cohort)
        session = next(one for one in seeds[row.mrn]["sessions"]
                       if str(one["session_id"]) == row.session)
        segment = next(one for one in session["segments"]
                       if str(one["segment_id"]) == row.segment)
        if not A_KIDNEY_INFECTION.search(str(segment.get("specific_condition_name"))):
            continue
        holding = [at for at in segment["linked_emr_event_indices"]
                   if A_KIDNEY_INFECTION.search(" ".join(
                       str(one.get("name"))
                       for one in next(two for two in emr[row.mrn]
                                       if two["metadata"]["event_index"] == at)
                       ["metadata"]["diagnoses"] or ()))]
        assert holding, (row.mrn, row.session, row.segment,
                         segment["linked_emr_event_indices"])


A_CERVICAL_CANCER = re.compile(r"cervical cancer", re.IGNORECASE)


def test_the_record_whose_cancer_only_its_prose_held_no_longer_names_it():
    for cohort in COHORTS:
        patients, emr, seeds = _cohort(cohort)
        if A_RECORD_WITH_NO_CERVICAL_CANCER not in emr:
            continue
        for blob in (emr[A_RECORD_WITH_NO_CERVICAL_CANCER],
                     seeds.get(A_RECORD_WITH_NO_CERVICAL_CANCER),
                     [one for one in patients
                      if str(one["mrn_no"]) == A_RECORD_WITH_NO_CERVICAL_CANCER]):
            assert not A_CERVICAL_CANCER.search(json.dumps(blob, ensure_ascii=False))


def _a_visit(offset, said):
    return {"metadata": {"date_offset": offset, "event_index": 1, "mrn_no": "PT000000"},
            "note": {"note": {"subjective": said}}}


def test_a_record_claiming_a_pregnancy_once_has_no_span():
    assert the_days_a_record_claims_a_pregnancy_over(
        [_a_visit("-10 days", "She is currently pregnant.")]) is None


def test_a_record_claiming_nothing_has_no_span():
    assert the_days_a_record_claims_a_pregnancy_over(
        [_a_visit("-10 days", "She feels well."),
         _a_visit("-400 days", "She feels well.")]) is None


def test_two_claims_span_the_days_between_them():
    assert the_days_a_record_claims_a_pregnancy_over(
        [_a_visit("-10 days", "She is currently pregnant."),
         _a_visit("-400 days", "a pregnant woman with diabetes")]) == 390.0


def test_a_visit_that_denies_a_pregnancy_is_not_counted():
    assert the_days_a_record_claims_a_pregnancy_over(
        [_a_visit("-10 days", "She is currently pregnant."),
         _a_visit("-400 days", "She is not currently pregnant.")]) is None


def test_a_pre_conception_visit_is_not_a_claim():
    assert the_days_a_record_claims_a_pregnancy_over(
        [_a_visit("-10 days", "She is currently pregnant."),
         _a_visit("-400 days",
                  "Should she become pregnant, the dose will be reassessed.")]) is None


def test_a_pregnancy_runs_no_longer_than_a_pregnancy():
    assert A_PREGNANCY_RUNS_FOR_DAYS == 280
