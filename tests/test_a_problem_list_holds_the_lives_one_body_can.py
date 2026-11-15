"""A problem list holds the irreversible lives one body can, and nothing more.

`let_no_patient_carry_more_than_two_catastrophes` caps the grave visits a record holds that its
problem list does not explain, so a catastrophe the list itself names is explained by definition
and never counted. Three lists held four irreversible catastrophes through that gap. Two were a
dying body -- a sixty-one-year-old whose kidney, heart and amputated leg are all the diabetes her
list names, and a seventy-eight-year-old closing down in three systems at once -- and two were
twenty-nine-year-olds carrying four unrelated ones.

The cap recorded here is three, which is the corpus's own ceiling once those two are thinned:
twelve records hold three and none holds more. The diabetic fold that lets the sixty-one-year-old
stand is held to the one record it was measured on, so it cannot quietly start excusing others.
"""

import pathlib
import re

from data.corpus_files import read
from sampling.let_a_problem_list_hold_the_lives_one_body_can import (
    AN_ILLNESS_THE_RECORD_LETS_GO,
    AT_MOST_THIS_MANY_LIVES,
    A_DIAGNOSIS_THAT_GOES,
    A_PASSAGE_RETYPED,
    A_SEGMENT_THAT_GOES,
    A_VISIT_THAT_GOES,
    WHOSE_BODY_NO_LONGER_LIMITS_THEM,
    the_catastrophic_lives_in,
    the_life_a_condition_belongs_to,
    the_lives_over_the_cap,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json", "session_seeds.json"),
           "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
# What the corpus holds, which is the figure this test exists to keep from growing.
# Sixteen now: four of the minted patients were built beside records already at the ceiling
# and carry their problem lists, so the ceiling itself still holds and four more sit on it.
LISTS_HOLDING_THREE_LIVES = 16
# The one record whose diabetes owns its kidney, its heart and the leg it took.
WHOSE_DIABETES_OWNS_THE_REST = "PT000197"
# What the thinning leaves each of the two records, by the rule above.
THE_LIVES_EACH_THINNED_RECORD_KEEPS = {"PT000220": 2, "PT000428": 2}


def _cohort(cohort):
    patients_file, emr_file, seeds_file = COHORTS[cohort]
    return (read(DATA_DIR / patients_file),
            read(DATA_DIR / emr_file),
            read(DATA_DIR / seeds_file))


def _every_patient():
    for cohort in COHORTS:
        patients, _, _ = _cohort(cohort)
        yield from patients


def _lives_of(patient):
    return the_catastrophic_lives_in(tuple(patient.get("medical_conditions") or ()))


def test_no_problem_list_holds_more_lives_than_one_body_can():
    for cohort in COHORTS:
        patients, _, _ = _cohort(cohort)
        assert the_lives_over_the_cap(patients) == []


def test_the_ceiling_is_held_by_the_records_it_was_measured_on():
    at_the_ceiling = [str(patient["mrn_no"]) for patient in _every_patient()
                      if len(_lives_of(patient)) == AT_MOST_THIS_MANY_LIVES]
    assert len(at_the_ceiling) == LISTS_HOLDING_THREE_LIVES


def test_each_thinned_record_keeps_the_two_lives_its_chart_is_about():
    held = {str(patient["mrn_no"]): len(_lives_of(patient)) for patient in _every_patient()
            if str(patient["mrn_no"]) in THE_LIVES_EACH_THINNED_RECORD_KEEPS}
    assert held == THE_LIVES_EACH_THINNED_RECORD_KEEPS


def test_the_diabetic_fold_is_held_to_the_one_record_it_was_measured_on():
    folded = []
    for patient in _every_patient():
        listed = tuple(patient.get("medical_conditions") or ())
        counted = {}
        for condition in listed:
            life = the_life_a_condition_belongs_to(str(condition))
            if life is not None:
                counted.setdefault(life, []).append(condition)
        if len(the_catastrophic_lives_in(listed)) < len(counted):
            folded.append(str(patient["mrn_no"]))
    assert folded == [WHOSE_DIABETES_OWNS_THE_REST]


def test_no_thinned_entry_is_still_on_its_problem_list():
    for patient in _every_patient():
        going = AN_ILLNESS_THE_RECORD_LETS_GO.get(str(patient["mrn_no"]))
        if going:
            assert not set(going) & set(patient["medical_conditions"])


def test_no_visit_that_held_only_a_thinned_entry_is_still_charted():
    _, emr, _ = _cohort("main")
    for mrn, going in A_VISIT_THAT_GOES.items():
        charted = {visit["metadata"]["event_index"] for visit in emr[mrn]}
        assert not charted & set(going)


def test_the_plan_and_the_chart_still_count_the_same_visits():
    patients, emr, _ = _cohort("main")
    for patient in patients:
        if str(patient["mrn_no"]) not in A_VISIT_THAT_GOES:
            continue
        charted = [visit["metadata"]["event_index"] for visit in emr[patient["mrn_no"]]]
        planned = [entry["event_index"] for entry in patient["expected_event_timeline"]]
        assert planned == charted
        assert patient["expected_num_encounters"] == len(charted)


def test_no_conversation_cites_a_visit_that_has_gone():
    _, _, seeds = _cohort("main")
    _, emr, _ = _cohort("main")
    for mrn in A_VISIT_THAT_GOES:
        charted = {visit["metadata"]["event_index"] for visit in emr[mrn]}
        for session in seeds[mrn]["sessions"]:
            for segment in session["segments"]:
                cited = set(segment["linked_emr_event_indices"] or ())
                assert cited <= charted, (mrn, segment["segment_id"], cited - charted)


def test_no_conversation_about_a_thinned_entry_is_still_planned():
    _, _, seeds = _cohort("main")
    for row in A_SEGMENT_THAT_GOES:
        for session in seeds[row.mrn]["sessions"]:
            if session["session_id"] != row.session:
                continue
            assert row.segment not in {one["segment_id"] for one in session["segments"]}


def test_no_session_still_discusses_a_topic_the_record_let_go():
    _, _, seeds = _cohort("main")
    for row in A_SEGMENT_THAT_GOES:
        for session in seeds[row.mrn]["sessions"]:
            if session["session_id"] != row.session:
                continue
            assert row.topic not in {str(one["specific_condition_name"])
                                     for one in session["segments"]}


def test_no_recap_names_a_topic_its_session_no_longer_discusses():
    recaps = read(DATA_DIR / "past_session_summaries.json")
    for row in A_SEGMENT_THAT_GOES:
        for summary in recaps.get(row.mrn) or ():
            if str(summary["session_id"]) != row.session:
                continue
            assert row.topic not in [str(topic) for topic in summary["topics"]]


def test_every_session_left_still_holds_a_conversation():
    for cohort in COHORTS:
        _, _, seeds = _cohort(cohort)
        for mrn, record in seeds.items():
            for session in record["sessions"]:
                assert session["segments"], (mrn, session["session_id"])


def test_a_session_that_lost_a_conversation_counts_the_turns_it_has_left():
    _, _, seeds = _cohort("main")
    touched = {(row.mrn, row.session) for row in A_SEGMENT_THAT_GOES}
    for mrn, session_id in touched:
        for session in seeds[mrn]["sessions"]:
            if session["session_id"] != session_id:
                continue
            assert session["total_turns"] == sum(int(one["estimated_turns"])
                                                 for one in session["segments"])


def test_no_recap_names_a_session_its_record_no_longer_has():
    recaps = read(DATA_DIR / "past_session_summaries.json")
    for cohort in COHORTS:
        _, _, seeds = _cohort(cohort)
        for mrn, record in seeds.items():
            held = {str(session["session_id"]) for session in record["sessions"]}
            for summary in recaps.get(mrn) or ():
                assert str(summary["session_id"]) in held, (mrn, summary["session_id"])


def test_no_stray_diagnosis_is_still_coded_at_its_visit():
    _, emr, _ = _cohort("main")
    for mrn, at, name in A_DIAGNOSIS_THAT_GOES:
        for visit in emr[mrn]:
            if visit["metadata"]["event_index"] != at:
                continue
            assert name not in {one["name"] for one in visit["metadata"]["diagnoses"]}


def test_every_retyped_passage_now_reads_the_way_it_was_asked_to():
    _, emr, _ = _cohort("main")
    for row in A_PASSAGE_RETYPED:
        visit = [one for one in emr[row.mrn] if one["metadata"]["event_index"] == row.at]
        assert visit, (row.mrn, row.at)
        written = str(visit[0]["note"]["note"][row.field])
        assert row.was not in written, (row.mrn, row.at, row.field)
        assert row.instead in written, (row.mrn, row.at, row.field)


def test_no_retyped_reading_overlaps_the_one_that_replaces_it():
    for row in A_PASSAGE_RETYPED:
        assert row.was not in row.instead, row.was
        if row.instead:
            assert row.instead not in row.was, row.instead


# The illnesses the two records let go, and the words their notes used for them. The stroke's
# anticoagulation stays: "stroke prophylaxis" is why a patient with atrial fibrillation takes
# apixaban, and says nothing about a stroke having happened.
NO_LONGER_IN_THESE_RECORDS = re.compile(
    r"hemipar|amput|prosthe|stump|crush injury|polio|post.stroke|post.strok|albin|sunburn",
    re.I)
THE_WORDS_EACH_RECORD_KEEPS = {"PT000220": re.compile(r"albin|sunburn", re.I),
                               "PT000428": re.compile(r"(?!)", re.I)}


def test_no_note_recites_an_illness_its_record_let_go():
    _, emr, _ = _cohort("main")
    for mrn, keeps in THE_WORDS_EACH_RECORD_KEEPS.items():
        for visit in emr[mrn]:
            at = visit["metadata"]["event_index"]
            for field, written in visit["note"]["note"].items():
                for said in (written if isinstance(written, list) else [written]):
                    for found in NO_LONGER_IN_THESE_RECORDS.finditer(str(said)):
                        assert keeps.search(found.group(0)), (mrn, at, field, found.group(0))


def test_a_flag_nothing_is_left_to_answer_is_lowered():
    patients, _, _ = _cohort("main")
    for patient in patients:
        if str(patient["mrn_no"]) in WHOSE_BODY_NO_LONGER_LIMITS_THEM:
            assert patient["has_disability"] is False


def test_an_empty_problem_list_holds_no_lives():
    assert the_catastrophic_lives_in(()) == {}


def test_a_list_of_treatable_illnesses_holds_no_lives():
    assert the_catastrophic_lives_in(("Hypertension", "Asthma", "Obesity")) == {}


def test_two_amputations_are_one_life():
    held = the_catastrophic_lives_in(("Below-knee amputation after a landmine blast",
                                      "Transtibial amputation, left"))
    assert list(held) == ["limb"]


def test_an_entry_naming_its_cause_belongs_to_that_cause():
    assert the_life_a_condition_belongs_to(
        "Below-knee amputation after diabetic foot sepsis") == "diabetes"
    assert the_life_a_condition_belongs_to("Below-knee amputation after a landmine blast") == "limb"


def test_a_skin_cancer_that_names_albinism_is_the_albinism():
    held = the_catastrophic_lives_in(("Albinism", "Skin cancer, including albinism-related risk"))
    assert list(held) == ["albinism"]


def test_a_longer_phrase_is_read_before_the_word_it_contains():
    assert the_life_a_condition_belongs_to("Chronic kidney disease, stage 5 (kidney failure)") \
        == "kidney"
    assert the_life_a_condition_belongs_to("Chronic Kidney Disease") is None
