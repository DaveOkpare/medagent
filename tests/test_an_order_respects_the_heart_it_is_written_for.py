"""An order respects the heart it is written for.

Covers `let_the_order_respect_the_heart_it_is_written_for`: sixteen orders across four records
whose problem list carries a chronic heart failure, fifteen of them non-steroidal
anti-inflammatories and one an oestrogen, and everything the swap leaves behind in the plans,
the highlights, the planned summaries, a brief and a ward's fluid chart.
"""

import json
import pathlib
import re

import pytest

from sampling.let_the_order_respect_the_heart_it_is_written_for import (
    AS_THE_FLUID_NOTE_SHOULD_READ,
    AS_THE_HIGHLIGHT_SHOULD_READ,
    AS_THE_ORDER_SHOULD_READ,
    AS_THE_PASSAGE_SHOULD_READ,
    AS_THE_SUMMARY_SHOULD_READ,
    AS_THE_DURATION_SHOULD_READ,
    BRIEFS_QUOTING_A_SUMMARY,
    COURSES_WRITTEN_ONLY_IN_THE_PROSE,
    DURATIONS_THAT_KEPT_AN_OLD_DOSE,
    FLUID_NOTES_FOLLOWING_AN_ORDER,
    HIGHLIGHTS_FOLLOWING_AN_ORDER,
    OF_THOSE_AN_OESTROGEN,
    OF_THOSE_A_NON_STEROIDAL,
    ORDERS_A_FAILING_HEART_FORBIDS,
    PASSAGES_FOLLOWING_AN_ORDER,
    PLANNED_SUMMARIES_FOLLOWING_AN_ORDER,
    RECORDS_A_PROSE_COURSE_SITS_IN,
    RECORDS_THEY_SIT_IN,
    SENTENCES_ABOUT_A_PATIENT_TAKING_THEM_HERSELF,
    SENTENCES_DENYING_RECENT_USE,
    SENTENCES_DENYING_THE_CONTRAINDICATION,
    SENTENCES_TELLING_A_PATIENT_TO_AVOID_THEM,
    THE_ANALGESIC_A_FAILING_HEART_ALLOWS,
    the_planned_visit_of,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = (("patients.json", "emr.json"), ("patient_eval.json", "emr_eval.json"))
AN_NSAID = re.compile(
    r"ibuprofen|diclofenac|naproxen|indometh|celecoxib|mefenamic|ketorolac|piroxicam|meloxicam",
    re.I)
AN_OESTROGEN = re.compile(r"ethinyl ?[eo]stradiol|combined oral contracept|microgynon", re.I)
A_FAILING_HEART = re.compile(r"heart failure|cardiomyopathy|HFrEF", re.I)
# A sentence that tells the patient to stay off them, reports her taking them herself, or records
# a denial of recent use is the record working as it should. The three predicates are read in
# order, as the pass's own census reads them.
MENTIONS_ONE = re.compile(
    r"NSAID|ibuprofen|diclofenac|naproxen|mefenamic|ketorolac|anti‑inflammator"
    r"|anti-inflammator", re.I)
DENIES_RECENT_USE = re.compile(r"\bdenies\b|\bdenied\b|\bno recent\b", re.I)
TELLS_HER_TO_AVOID_THEM = re.compile(
    r"avoid|cessation|discontinue|stop all|strict|not allow|does not allow|rather than add"
    r"|return for review|limit", re.I)
REPORTS_HER_TAKING_THEM = re.compile(
    r"\breports\b|\bcontinues\b|\btook\b|\btaking\b|\buse of\b|\buse is\b|attributed",
    re.I)
A_COHORT_WORTH_TRUSTING = 1900


def the_cohorts():
    """Every cohort as its patients and their charts."""
    for patient_file, chart_file in COHORT_FILES:
        yield (json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8")),
               json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")))


def the_records_a_failing_heart_lives_in():
    """Each record whose problem list carries a heart failure, with its chart."""
    for patients, charts in the_cohorts():
        for patient in patients:
            listed = patient.get("medical_conditions") or []
            if any(A_FAILING_HEART.search(str(entry)) for entry in listed):
                yield patient, charts.get(patient["mrn_no"]) or []


def the_orders_a_failing_heart_forbids():
    """Each order in those records that gives an NSAID or an oestrogen."""
    for patient, events in the_records_a_failing_heart_lives_in():
        for visit in events:
            for order in visit.get("medications") or []:
                drug = str(order.get("drug_name") or "")
                if AN_NSAID.search(drug) or AN_OESTROGEN.search(drug):
                    yield patient["mrn_no"], visit["metadata"]["event_index"], drug


def test_the_audit_reads_the_cohorts_rather_than_finding_none():
    assert sum(len(patients) for patients, _ in the_cohorts()) >= A_COHORT_WORTH_TRUSTING


def test_no_order_gives_a_drug_the_patients_heart_forbids():
    assert sorted(the_orders_a_failing_heart_forbids()) == []


def test_the_census_the_docstring_states_adds_up():
    assert OF_THOSE_A_NON_STEROIDAL + OF_THOSE_AN_OESTROGEN == ORDERS_A_FAILING_HEART_FORBIDS


def test_every_order_the_roster_names_is_one_row_of_the_census():
    assert len(AS_THE_ORDER_SHOULD_READ) == ORDERS_A_FAILING_HEART_FORBIDS


def test_the_roster_covers_the_records_the_census_counts():
    assert len({row.mrn for row in AS_THE_ORDER_SHOULD_READ}) == RECORDS_THEY_SIT_IN


def test_every_follow_through_roster_is_the_size_the_census_states():
    assert len(AS_THE_PASSAGE_SHOULD_READ) == PASSAGES_FOLLOWING_AN_ORDER
    assert len(AS_THE_HIGHLIGHT_SHOULD_READ) == HIGHLIGHTS_FOLLOWING_AN_ORDER
    assert len(AS_THE_SUMMARY_SHOULD_READ) == PLANNED_SUMMARIES_FOLLOWING_AN_ORDER
    assert len(AS_THE_FLUID_NOTE_SHOULD_READ) == FLUID_NOTES_FOLLOWING_AN_ORDER


def test_every_order_the_roster_names_now_reads_the_new_way():
    for patients, charts in the_cohorts():
        for row in AS_THE_ORDER_SHOULD_READ:
            visit = the_visit_at(charts.get(row.mrn), row.index)
            if visit is None:
                continue
            drugs = [str(order.get("drug_name") or "") for order in visit.get("medications") or []]
            assert row.drug in drugs, f"{row.mrn} {row.index} does not order {row.drug}"
            assert row.was not in drugs, f"{row.mrn} {row.index} still orders {row.was}"


def test_every_replacement_carries_its_own_dose_and_unit():
    for row in AS_THE_ORDER_SHOULD_READ:
        assert row.dosage > 0
        assert row.unit
        assert row.frequency
        assert row.duration


def test_no_passage_the_roster_rewrote_still_reads_the_old_way():
    for patients, charts in the_cohorts():
        for row in AS_THE_PASSAGE_SHOULD_READ:
            visit = the_visit_at(charts.get(row.mrn), row.index)
            if visit is None:
                continue
            written = str(((visit.get("note") or {}).get("note") or {}).get(row.field) or "")
            assert row.was not in written, f"{row.mrn} {row.index} {row.field} still says it"


def test_every_highlight_the_roster_names_now_reads_the_new_way():
    for patients, charts in the_cohorts():
        for patient in patients:
            for row in AS_THE_HIGHLIGHT_SHOULD_READ:
                if row.mrn != patient["mrn_no"]:
                    continue
                planned = the_planned_visit_of(patient, row.index)
                highlights = (planned.get("key_highlights") or {}).get("medication_highlights")
                assert row.instead in highlights
                assert row.was not in highlights


def test_the_only_planned_summary_still_naming_one_is_the_patients_own_use():
    """PT000124 took a diclofenac of his own, and the plan beside it discontinues it."""
    naming = {patient["mrn_no"] for patient, _ in the_records_a_failing_heart_lives_in()
              for planned in patient.get("expected_event_timeline") or []
              if AN_NSAID.search(str(planned.get("encounter_summary") or ""))}
    assert naming == {"PT000124"}


def test_the_replacement_is_the_analgesic_the_corpus_names_everywhere_else():
    swapped = {row.drug for row in AS_THE_ORDER_SHOULD_READ if AN_NSAID.search(row.was)}
    assert swapped == {THE_ANALGESIC_A_FAILING_HEART_ALLOWS}


def test_the_oestrogen_is_replaced_by_a_progestogen_without_one():
    oestrogen = [row for row in AS_THE_ORDER_SHOULD_READ if AN_OESTROGEN.search(row.was)]
    assert len(oestrogen) == OF_THOSE_AN_OESTROGEN
    assert not AN_OESTROGEN.search(oestrogen[0].drug)


def the_sentences_a_failing_heart_record_still_mentions_them_in():
    """Every sentence of those records that names an anti-inflammatory, split by what it says."""
    counted = {"denied": 0, "avoid": 0, "taking": 0}
    for _, events in the_records_a_failing_heart_lives_in():
        for visit in events:
            for written in ((visit.get("note") or {}).get("note") or {}).values():
                if not isinstance(written, str):
                    continue
                for sentence in re.split(r"(?<=[.;])\s+", written):
                    if not MENTIONS_ONE.search(sentence):
                        continue
                    if DENIES_RECENT_USE.search(sentence):
                        counted["denied"] += 1
                    elif TELLS_HER_TO_AVOID_THEM.search(sentence):
                        counted["avoid"] += 1
                    elif REPORTS_HER_TAKING_THEM.search(sentence):
                        counted["taking"] += 1
    return counted


def test_the_sentences_the_pass_left_alone_are_still_there():
    counted = the_sentences_a_failing_heart_record_still_mentions_them_in()
    assert counted["denied"] == SENTENCES_DENYING_RECENT_USE
    assert counted["avoid"] == SENTENCES_TELLING_A_PATIENT_TO_AVOID_THEM
    assert counted["taking"] == SENTENCES_ABOUT_A_PATIENT_TAKING_THEM_HERSELF


def test_the_prose_only_courses_are_the_size_the_census_states():
    prose = [row for row in AS_THE_PASSAGE_SHOULD_READ
             if row.mrn in {"PT000136", "PT000288", "PT000357"}]
    assert len(prose) == COURSES_WRITTEN_ONLY_IN_THE_PROSE
    assert len({row.mrn for row in prose}) == RECORDS_A_PROSE_COURSE_SITS_IN


def test_no_note_argues_that_a_failing_heart_allows_a_course():
    denied = [row for row in AS_THE_PASSAGE_SHOULD_READ if "do not contraindicate" in row.was]
    assert len(denied) == SENTENCES_DENYING_THE_CONTRAINDICATION
    assert "rules out" in denied[0].instead


def test_the_duration_carries_the_dose_of_the_drug_it_names():
    assert len(AS_THE_DURATION_SHOULD_READ) == DURATIONS_THAT_KEPT_AN_OLD_DOSE
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    for row in AS_THE_DURATION_SHOULD_READ:
        visit = the_visit_at(charts.get(row.mrn), row.index)
        durations = [str(order.get("duration") or "")
                     for order in visit.get("medications") or []
                     if str(order.get("drug_name") or "") == row.drug]
        assert row.instead in durations
        assert row.was not in durations


def test_the_brief_that_quoted_a_summary_followed_it():
    seeds = json.loads((DATA_DIR / "session_seeds_eval.json").read_text(encoding="utf-8"))
    quoted = sum(1 for row in AS_THE_SUMMARY_SHOULD_READ if row.mrn in seeds
                 for session in seeds[row.mrn].get("sessions") or []
                 for segment in session.get("segments") or []
                 if row.instead in str(segment.get("details") or ""))
    assert quoted == BRIEFS_QUOTING_A_SUMMARY


def test_a_row_naming_a_visit_the_chart_does_not_hold_is_refused():
    with pytest.raises(ValueError, match="holds no visit"):
        from sampling.let_the_order_respect_the_heart_it_is_written_for import the_visit_of
        the_visit_of("PT000072", [], 11)
