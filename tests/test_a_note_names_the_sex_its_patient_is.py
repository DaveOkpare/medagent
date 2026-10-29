"""A note calls its patient by the sex the record gives them.

Covers `let_a_note_name_the_sex_its_patient_is` and the three passes whose rows had named a sex:
the generic metformin row that fired on a hundred and three visits, two hand rows copied between
patients of different sexes, and one bladder plan.

The audit is the pass's own measurement: in the assessment, the objective examination and the plan
-- the fields written about the patient rather than from what the informant said -- no sentence
carries the other sex's pronoun unless it also names the relative it is about.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_note_name_the_sex_its_patient_is import (
    AS_THE_PATIENT_IS,
    A_RULE_NAMED_A_SEX,
    OF_THOSE_A_GENERIC_ROW_WROTE,
    OF_THOSE_A_HAND_ROW_COPIED,
    OF_THOSE_NO_PASS_WROTE,
    SENTENCES_ABOUT_THE_PERSON_WHO_BROUGHT_THEM,
    SENTENCES_NAMING_THE_OTHER_SEX,
    SENTENCES_SETTLED,
    THE_CLINICIAN_WRITES,
    VISITS_THE_GENERIC_SENTENCE_SITS_IN,
    the_note_of,
    the_sentence_settled,
    the_visit_of,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}
A_CHART_WORTH_TRUSTING = 1900
HIS = re.compile(r"\b(he|him|his)\b", re.I)
HERS = re.compile(r"\b(she|her|hers)\b", re.I)
A_MAN_IN_THE_ROOM = re.compile(
    r"\b(husband|father|son|brother|uncle|grandfather|boy|nephew|male|man|men|grandson|partner|"
    r"spouse|baba|papa|he|him|his)\b", re.I)
A_WOMAN_IN_THE_ROOM = re.compile(
    r"\b(wife|mother|daughter|sister|aunt|grandmother|girl|niece|female|woman|women|"
    r"granddaughter|partner|spouse|mama|maman|she|her)\b", re.I)
A_GENDERED_WORD = re.compile(r"\b(he|him|his|she|her|hers)\b", re.I)


def the_charts():
    """Every patient in either cohort with the visits their chart holds."""
    for patient_file, chart_file in COHORTS.values():
        charts = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
        for patient in json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8")):
            yield patient, charts.get(patient["mrn_no"]) or []


def the_sentences_naming_the_other_sex():
    """Each clinician-written sentence that carries the other sex's pronoun."""
    for patient, events in the_charts():
        sex = str(patient.get("sex") or "")
        if sex not in ("M", "F"):
            continue
        theirs, others = (HERS, A_MAN_IN_THE_ROOM) if sex == "M" else (HIS, A_WOMAN_IN_THE_ROOM)
        for visit in events:
            note = the_note_of(visit)
            for field in THE_CLINICIAN_WRITES:
                for said in re.split(r"(?<=[.;])\s+", str(note.get(field) or "")):
                    if theirs.search(said) and not others.search(said):
                        yield patient, visit["metadata"]["event_index"], field, said


def somebody_else_is_in_the_room(patient, said):
    """Whether a sentence's pronoun belongs to the person who brought the patient.

    Args:
        patient: The patient the record is about.
        said: The sentence.

    Returns:
        Whether the record names a proxy, or the sentence names the relative it is about.
    """
    return (bool(patient.get("proxy_details"))
            or bool(re.search(r"\b(husband|wife|mother|father|daughter|son)\b", said, re.I)))


def test_the_audit_reads_the_charts_rather_than_finding_none():
    assert sum(1 for _ in the_charts()) >= A_CHART_WORTH_TRUSTING


def test_the_only_sentences_left_naming_the_other_sex_are_about_the_informant():
    """Nineteen are in records with a proxy; the other two are about a husband."""
    found = list(the_sentences_naming_the_other_sex())
    assert len(found) == SENTENCES_ABOUT_THE_PERSON_WHO_BROUGHT_THEM
    for patient, index, field, said in found:
        assert somebody_else_is_in_the_room(patient, said), (patient["mrn_no"], index, field, said)


def test_the_sentence_a_generic_rule_writes_names_no_sex():
    """A row that fires on any chart cannot carry a pronoun, whichever one it is."""
    assert not A_GENDERED_WORD.search(A_RULE_NAMED_A_SEX[1])


def test_the_sentence_a_generic_rule_wrote_is_gone_from_every_chart():
    carried = [(patient["mrn_no"], visit["metadata"]["event_index"])
               for patient, events in the_charts() for visit in events
               if A_RULE_NAMED_A_SEX[0] in json.dumps(the_note_of(visit))]
    assert carried == []


def test_the_sentence_without_the_sex_still_sits_where_it_did():
    carried = sum(1 for patient, events in the_charts() for visit in events
                  if A_RULE_NAMED_A_SEX[1] in json.dumps(the_note_of(visit)))
    assert carried == VISITS_THE_GENERIC_SENTENCE_SITS_IN


def test_every_hand_row_has_been_applied_and_its_old_reading_is_gone():
    charts = {cohort: json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
              for cohort, (_, chart_file) in COHORTS.items()}
    for row in AS_THE_PATIENT_IS:
        events = next((holder[row.mrn] for holder in charts.values() if row.mrn in holder), None)
        assert events is not None, row.mrn
        visit = the_visit_of(events, row.index)
        assert visit is not None, (row.mrn, row.index)
        written = str(the_note_of(visit).get(row.field) or "")
        assert row.instead in written, (row.mrn, row.index, row.field)
        assert row.was not in written, (row.mrn, row.index, row.field)
        assert row.reason


def test_every_hand_row_names_the_sex_its_own_patient_is():
    people = {}
    for patient_file, _ in COHORTS.values():
        for patient in json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8")):
            people[patient["mrn_no"]] = patient
    for row in AS_THE_PATIENT_IS:
        sex = people[row.mrn]["sex"]
        theirs = HIS if sex == "M" else HERS
        assert theirs.search(row.instead), (row.mrn, sex, row.instead)


def test_the_census_is_what_it_was_measured_to_be():
    assert SENTENCES_NAMING_THE_OTHER_SEX == (SENTENCES_SETTLED
                                              + SENTENCES_ABOUT_THE_PERSON_WHO_BROUGHT_THEM)
    assert SENTENCES_SETTLED == (OF_THOSE_A_GENERIC_ROW_WROTE + OF_THOSE_A_HAND_ROW_COPIED
                                 + OF_THOSE_NO_PASS_WROTE)
    assert len(AS_THE_PATIENT_IS) == OF_THOSE_A_HAND_ROW_COPIED + OF_THOSE_NO_PASS_WROTE


A_NOTE = {"plan": "A beta‑blocker is avoided because of her asthma."}


def test_a_field_the_passage_is_in_is_settled():
    note = dict(A_NOTE)
    assert the_sentence_settled(note, "plan", "because of her asthma", "because of his asthma")
    assert note["plan"].endswith("because of his asthma.")


def test_a_field_already_settled_is_left_alone():
    note = {"plan": "A beta‑blocker is avoided because of his asthma."}
    assert not the_sentence_settled(note, "plan", "because of her asthma",
                                    "because of his asthma")


def test_a_field_the_note_does_not_hold_is_refused():
    assert not the_sentence_settled({}, "plan", "anything", "anything else")


@pytest.mark.parametrize("hyphen", ["-", "‑"])
def test_the_passage_is_found_whichever_hyphen_the_note_uses(hyphen):
    note = {"plan": f"the red{hyphen}flag symptoms of hypoglycaemia were discussed with her"}
    assert the_sentence_settled(note, "plan", "discussed with her", "discussed with him")


def test_a_visit_the_chart_does_not_hold_is_not_found():
    assert the_visit_of([{"metadata": {"event_index": 1}}], 2) is None
