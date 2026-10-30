"""A speech record names the life the patient has.

Covers `let_a_speech_record_name_the_life_the_patient_has`: twenty-one of the twenty-three planned
summaries that carried one template's two-setting clause, the seventeen briefs holding it, the five
histories their own notes refuse, and the twelve sentences a clinician wrote the same way.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_speech_record_name_the_life_the_patient_has import (
    AS_THE_HISTORY_SHOULD_READ,
    AS_THE_SUMMARY_SHOULD_READ,
    AS_THE_PASSAGE_SHOULD_READ,
    AS_THE_SETTING_SHOULD_READ,
    A_CONDITION_WRITTEN_BY_ONE_TEMPLATE,
    BRIEFS_CARRYING_THE_CLAUSE,
    BRIEFS_NAMING_A_SETTING_THE_RECORD_REFUSES,
    HISTORIES_THE_NOTES_REFUSE,
    OF_THOSE_SETTLED_BY_REWRITING_THE_SUMMARY,
    PASSAGES_NAMING_A_SETTING_THE_RECORD_REFUSES,
    OF_THOSE_A_TEENAGERS,
    PLANS_OFFERING_EITHER_SETTING,
    SUMMARIES_RECITING_THE_VISIT_BEFORE_THEM,
    SUMMARIES_BOTH_SETTINGS_FIT,
    SUMMARIES_CARRYING_THE_TWO_SETTING_CLAUSE,
    SUMMARIES_NAMING_A_SETTING_THE_RECORD_REFUSES,
    THE_TEMPLATE_ADJUSTMENTS,
    THE_TEMPLATE_AVOIDANCE,
    the_note_of,
    the_setting_settled,
    the_summary_of,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
A_SPEECH_VISIT = "Speech and language therapy query"
# The two left standing, whose records give them a class and a job both.
BOTH_SETTINGS_FIT = {"PT000251", "PT000298"}
# A service offered in either setting, which is not a claim about the patient.
A_SERVICE_IN_EITHER_SETTING = re.compile(r"school or workplace accommodations|school or employer liaison")
# Below this age the record gives no working life, as `emr_encounter_builder` already reads it.
A_CHILD_IS_UNDER = 13.0
A_GROWN_UP_IS = 18.0


def the_cohorts():
    """Every cohort as its patients by number, its charts and its conversations."""
    for cohort, (patient_file, chart_file, seed_file) in COHORT_FILES.items():
        patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
        yield (cohort,
               {patient["mrn_no"]: patient for patient in patients},
               json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")),
               json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8")))


def the_speech_summaries():
    """Each planned summary of the condition one template writes, with its patient."""
    for _, patients, _, _ in the_cohorts():
        for mrn, patient in patients.items():
            for entry in patient.get("expected_event_timeline") or []:
                if entry.get("linked_condition") == A_SPEECH_VISIT:
                    yield mrn, patient, entry


def the_briefs_carrying_the_clause():
    """Each brief whose text holds the template's two-setting clause."""
    for _, _, _, seeds in the_cohorts():
        for mrn, conversations in seeds.items():
            for session in conversations.get("sessions") or []:
                for segment in session.get("segments") or []:
                    if THE_TEMPLATE_AVOIDANCE in str(segment.get("details") or ""):
                        yield mrn, session.get("session_id"), segment.get("segment_id")


def test_the_condition_is_the_population_it_was_measured_on():
    """The template still writes the twenty-four summaries the docstring counted."""
    assert len(list(the_speech_summaries())) == A_CONDITION_WRITTEN_BY_ONE_TEMPLATE


def test_the_roster_covers_every_summary_the_record_refuses():
    """The twenty-one repaired summaries and the two left standing account for the clause."""
    rows = [row for rows in AS_THE_SETTING_SHOULD_READ.values() for row in rows]
    assert (SUMMARIES_NAMING_A_SETTING_THE_RECORD_REFUSES + SUMMARIES_BOTH_SETTINGS_FIT
            == SUMMARIES_CARRYING_THE_TWO_SETTING_CLAUSE)
    assert {row.mrn for row in rows} & BOTH_SETTINGS_FIT == set()


def test_only_the_two_the_record_allows_still_carry_the_clause():
    """No summary names both settings except the two whose records give them both."""
    carrying = {mrn for mrn, _, entry in the_speech_summaries()
                if THE_TEMPLATE_AVOIDANCE in str(entry.get("encounter_summary") or "")}
    assert carrying == BOTH_SETTINGS_FIT


def test_no_summary_still_refers_to_both_settings_for_its_referral():
    """Nor does any referral offer school and workplace at once, bar those two."""
    carrying = {mrn for mrn, _, entry in the_speech_summaries()
                if THE_TEMPLATE_ADJUSTMENTS in str(entry.get("encounter_summary") or "")}
    assert carrying == BOTH_SETTINGS_FIT


def test_no_brief_names_a_setting_the_record_refuses():
    """Only the briefs of those two patients still voice the two-setting clause."""
    held = list(the_briefs_carrying_the_clause())
    assert {mrn for mrn, _, _ in held} == BOTH_SETTINGS_FIT
    assert (BRIEFS_CARRYING_THE_CLAUSE - BRIEFS_NAMING_A_SETTING_THE_RECORD_REFUSES
            == len(held))


def test_no_child_is_given_a_working_life_by_this_condition():
    """Not one summary of the condition puts a patient under thirteen at work."""
    astray = [mrn for mrn, patient, entry in the_speech_summaries()
              if (patient.get("age") or 0) < A_CHILD_IS_UNDER
              and "at work" in str(entry.get("encounter_summary") or "")]
    assert astray == []


def test_every_repaired_summary_reads_the_new_way():
    """Each roster patient's summaries hold the setting their record gives them."""
    for cohort, patients, _, _ in the_cohorts():
        for row in AS_THE_SETTING_SHOULD_READ[cohort]:
            held = json.dumps(patients[row.mrn].get("expected_event_timeline") or [],
                              ensure_ascii=False)
            for was, _ in row.pairs:
                assert was not in held, f"{row.mrn} still says {was!r}"


def test_a_history_is_the_one_its_own_note_records():
    """Each repaired duration reads as its note does, and no pair of visits crosses."""
    for cohort, patients, _, _ in the_cohorts():
        for row in AS_THE_HISTORY_SHOULD_READ[cohort]:
            summary = str(the_summary_of(patients[row.mrn], row.index)
                          .get("encounter_summary") or "")
            assert row.instead in summary, f"{row.mrn} event {row.index}"
            assert row.was not in summary, f"{row.mrn} event {row.index}"


def test_no_patient_has_two_speech_summaries_reading_alike():
    """Agreeing the durations must not make a review visit a copy of the first presentation."""
    for _, patients, _, _ in the_cohorts():
        for patient in patients.values():
            said = [str(entry.get("encounter_summary") or "")
                    for entry in patient.get("expected_event_timeline") or []
                    if entry.get("linked_condition") == A_SPEECH_VISIT]
            assert len(said) == len(set(said)), patient["mrn_no"]


def test_each_rewritten_summary_is_what_the_record_now_holds():
    """The two rewritten summaries are in the timeline and in every brief that quoted the old one."""
    for cohort, patients, _, seeds in the_cohorts():
        for row in AS_THE_SUMMARY_SHOULD_READ[cohort]:
            entry = the_summary_of(patients[row.mrn], row.index)
            assert entry.get("encounter_summary") == row.instead, f"{row.mrn} E{row.index}"
            held = json.dumps(seeds[row.mrn], ensure_ascii=False)
            assert "avoidance of speaking in class or at work" not in held, row.mrn


def test_a_continuous_history_never_shortens_across_two_visits():
    """The stammer of a patient seen twice is never shorter at the later visit, where it states one."""
    years = {"about 2 years": 2.0, "2 years": 2.0, "3 years": 3.0, "about 3 years": 3.0,
             "the past three years": 3.0, "several years": 4.0, "6 months": 0.5}
    stated = re.compile(r"\bfor (about 2 years|2 years|about 3 years|3 years|the past three years"
                        r"|several years|6 months)\b")
    for _, patients, _, _ in the_cohorts():
        for patient in patients.values():
            seen = []
            for entry in patient.get("expected_event_timeline") or []:
                if entry.get("linked_condition") != A_SPEECH_VISIT:
                    continue
                found = stated.search(str(entry.get("encounter_summary") or ""))
                if found is None:
                    continue
                seen.append((entry["event_index"], years[found.group(1)]))
            for (_, earlier), (_, later) in zip(seen, seen[1:]):
                assert later >= earlier, f"{patient['mrn_no']} {seen}"


def test_every_repaired_passage_reads_the_new_way():
    """Each sentence a clinician wrote in both settings now names the one the record gives."""
    for cohort, _, charts, _ in the_cohorts():
        for row in AS_THE_PASSAGE_SHOULD_READ[cohort]:
            written = str(the_note_of(charts[row.mrn], row.mrn, row.index).get(row.field) or "")
            assert row.instead in written, f"{row.mrn} visit {row.index} {row.field}"
            assert row.was not in written, f"{row.mrn} visit {row.index} {row.field}"


def test_the_census_of_hand_written_passages_is_what_was_measured():
    """The roster of clinician-written sentences is the twelve the docstring reports."""
    rows = [row for rows in AS_THE_PASSAGE_SHOULD_READ.values() for row in rows]
    assert len(rows) == PASSAGES_NAMING_A_SETTING_THE_RECORD_REFUSES
    histories = [row for rows in AS_THE_HISTORY_SHOULD_READ.values() for row in rows]
    rewritten = [row for rows in AS_THE_SUMMARY_SHOULD_READ.values() for row in rows]
    assert len(histories) + OF_THOSE_SETTLED_BY_REWRITING_THE_SUMMARY == HISTORIES_THE_NOTES_REFUSE
    assert len(rewritten) == SUMMARIES_RECITING_THE_VISIT_BEFORE_THEM


def test_a_service_offered_in_either_setting_is_left_alone():
    """The low-vision and epilepsy plans that offer both settings are untouched."""
    offered = teenagers = 0
    for _, patients, _, _ in the_cohorts():
        for patient in patients.values():
            for entry in patient.get("expected_event_timeline") or []:
                found = len(A_SERVICE_IN_EITHER_SETTING.findall(
                    str(entry.get("encounter_summary") or "")))
                offered += found
                teenagers += found if (patient.get("age") or A_GROWN_UP_IS) < A_GROWN_UP_IS else 0
    assert offered == PLANS_OFFERING_EITHER_SETTING
    assert teenagers == OF_THOSE_A_TEENAGERS


def test_the_toddlers_visit_no_longer_reads_as_an_older_childs():
    """Isaac is three: no reading aloud, no school, and no history longer than he has spoken."""
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    note = the_note_of(charts["PT000408"], "PT000408", 16)
    written = " ".join(str(value) for value in note.values())
    assert "read aloud" not in written
    assert "school" not in written
    assert "persisted beyond early childhood" not in written
    assert "6 months" in written


def test_a_setting_substitution_reports_what_it_changed():
    """The substitution counts each phrase it replaced, so a row that finds nothing is visible."""
    row = AS_THE_SETTING_SHOULD_READ["train"][0]
    assert the_setting_settled("nothing of the kind", row) == ("nothing of the kind", 0)
    settled, made = the_setting_settled(f"a {THE_TEMPLATE_AVOIDANCE} b", row)
    assert made == 1
    assert settled == f"a {row.pairs[0][1]} b"


def test_a_history_row_naming_a_missing_event_is_refused():
    """A row keyed on an event the timeline has lost says which patient and which event."""
    with pytest.raises(KeyError, match="no planned event 99"):
        the_summary_of({"mrn_no": "PT000339", "expected_event_timeline": []}, 99)


def test_a_passage_row_naming_a_missing_visit_is_refused():
    """And a row keyed on a visit the chart has lost."""
    with pytest.raises(KeyError, match="no visit 99"):
        the_note_of([], "PT000408", 99)
