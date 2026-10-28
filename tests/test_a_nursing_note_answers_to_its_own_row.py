"""No nursing note contradicts a column of the row it was written on.

Covers `let_a_nursing_note_answer_to_its_own_row`, and carries the three audits: in neither cohort
does a nursing note name a state of wakefulness two steps from the consciousness column beside it,
name a vital sign's state against the figure beside it, or correct itself out loud.

It also pins the guards the vitals audit needs, because without them eight hundred and thirteen
sound pairings report twenty-two faults instead of two. A sentence bounds the comparison, a trend
or degree qualifier is read as the qualification it is, and a figure has to sit more than eight per
cent past the threshold before the word describing it is wrong.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_nursing_note_answer_to_its_own_row import (
    AS_THE_FINDING_IS_SETTLED, AS_THE_NOTE_ANSWERS, CHART_FILES, WHERE_THE_NOTE_IS, answered,
    settled, the_round_at, the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
A_CHART_WORTH_TRUSTING = {"train": 15000, "eval": 4000}

# How awake each reading says the patient is, three being fully awake.
THE_LEVELS_OF_WAKEFULNESS = {
    "alert": 3, "awake": 3, "oriented": 3, "drowsy": 2, "sleepy": 2, "confused": 2,
    "disoriented": 2, "lethargic": 2, "obtunded": 1, "stuporous": 1, "unresponsive": 0,
    "unconscious": 0, "comatose": 0,
}
A_WAKEFULNESS_WORD = re.compile(
    r"\b(" + "|".join(THE_LEVELS_OF_WAKEFULNESS) + r")\b", re.I)
A_GLASGOW_SCORE = re.compile(r"\bGCS\s*(\d{1,2})\b|\bE(\d)\s*V(\d)\s*M(\d)\b", re.I)
# Where a Glasgow score sits on the same three-step scale. Eight is the coma threshold rather than
# unresponsiveness -- E2 V2 M4 opens its eyes to pain, makes sounds and withdraws -- so the rung
# below two opens at eight, not nine.
THE_GLASGOW_RUNGS = ((14, 3), (12, 2), (8, 1))

# (column, threshold, +1 where the word claims the figure is above it)
WHAT_A_VITAL_WORD_CLAIMS = {
    "afebrile": ("Temp_celsius", 38.0, -1), "febrile": ("Temp_celsius", 38.0, +1),
    "pyrexial": ("Temp_celsius", 38.0, +1), "hypothermic": ("Temp_celsius", 36.0, -1),
    "tachycardic": ("PR", 100, +1), "bradycardic": ("PR", 60, -1),
    "tachypnoeic": ("RR", 20, +1), "tachypneic": ("RR", 20, +1),
    "hypoxic": ("oxygen_saturation_pct", 92, -1),
    "hypoxaemic": ("oxygen_saturation_pct", 92, -1),
    "hypotensive": ("BP", 90, -1), "hypertensive": ("BP", 140, +1),
}
# A word that qualifies a claim rather than asserting it of this moment.
A_QUALIFIED_CLAIM = re.compile(
    r"\b(trend\w*|still|sub[‑-]?\w+|mild\w*|borderline|improv\w*|settling|resolving|less|"
    r"no longer|previously|earlier|slight\w*|more|became|now|then|but)\b", re.I)
PAST_THE_THRESHOLD = 0.08
A_SELF_CORRECTION = re.compile(r"\?\s*(?:actually|but|no,|correction|rather)\b", re.I)
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")
TWO_STEPS = 2


def the_figure_in(written):
    """The number in a recorded reading, or `None` where it holds none."""
    found = A_FIGURE.search(str(written if written is not None else ""))
    return float(found.group(0)) if found else None


def the_wakefulness_of(said):
    """How awake a consciousness column says the patient is, or `None` where it does not say."""
    written = str(said or "").lower()
    glasgow = A_GLASGOW_SCORE.search(written)
    if glasgow:
        score = (int(glasgow.group(1)) if glasgow.group(1)
                 else sum(int(glasgow.group(part)) for part in (2, 3, 4)))
        return next((level for limit, level in THE_GLASGOW_RUNGS if score >= limit), 0)
    found = [level for word, level in THE_LEVELS_OF_WAKEFULNESS.items()
             if re.search(rf"\b{word}\b", written)]
    return min(found) if found else None


def the_rounds_of(cohort):
    """Every round of every chart, with the patient and visit it was taken at."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for row in event.get("observation_chart") or []:
                yield mrn, at, row


def the_sentences_of(row):
    """Every sentence of one round's nursing note."""
    return [sentence for sentence in re.split(r"[.;]\s*", str(row.get(WHERE_THE_NOTE_IS) or ""))
            if sentence.strip()]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audits_read_the_rounds_rather_than_finding_none(cohort):
    assert len(list(the_rounds_of(cohort))) >= A_CHART_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_note_names_a_wakefulness_two_steps_from_its_own_column(cohort):
    apart = []
    for mrn, at, row in the_rounds_of(cohort):
        column = the_wakefulness_of(row.get("consciousness"))
        if column is None:
            continue
        for sentence in the_sentences_of(row):
            said = [THE_LEVELS_OF_WAKEFULNESS[word.lower()]
                    for word in A_WAKEFULNESS_WORD.findall(sentence)]
            if said and not A_QUALIFIED_CLAIM.search(sentence):
                if abs(min(said) - column) >= TWO_STEPS:
                    apart.append((mrn, at, row.get("day"), row.get("clock_time"), sentence))
    assert apart == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_note_names_a_vital_against_the_figure_beside_it(cohort):
    against = []
    for mrn, at, row in the_rounds_of(cohort):
        vitals = row.get("vitals") or {}
        for sentence in the_sentences_of(row):
            if A_QUALIFIED_CLAIM.search(sentence):
                continue
            for word, (column, limit, direction) in WHAT_A_VITAL_WORD_CLAIMS.items():
                if not re.search(rf"\b{word}\b", sentence, re.I):
                    continue
                raw = vitals.get(column)
                figure = (the_figure_in(str(raw).split("/")[0]) if column == "BP"
                          else the_figure_in(raw))
                if figure is None:
                    continue
                margin = limit * PAST_THE_THRESHOLD
                wrong = figure < limit - margin if direction > 0 else figure > limit + margin
                if wrong:
                    against.append((mrn, at, row.get("day"), word, figure, sentence))
    assert against == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_record_corrects_itself_out_loud(cohort):
    loud = []
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            for field, written in (((event.get("note") or {}).get("note") or {})).items():
                if isinstance(written, str) and A_SELF_CORRECTION.search(written):
                    loud.append((mrn, field))
            for row in event.get("observation_chart") or []:
                if A_SELF_CORRECTION.search(str(row.get(WHERE_THE_NOTE_IS) or "")):
                    loud.append((mrn, row.get("day"), row.get("clock_time")))
    assert loud == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_NOTE_ANSWERS))
def test_every_measured_note_already_answers_to_its_row(cohort):
    chart = THE_CHARTS[cohort]
    assert all(answered(the_visit_at(chart.get(row.mrn) or [], row.at), row) is False
               for row in AS_THE_NOTE_ANSWERS[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_THE_FINDING_IS_SETTLED))
def test_every_measured_finding_already_states_one_thing(cohort):
    chart = THE_CHARTS[cohort]
    assert all(settled(the_visit_at(chart.get(row.mrn) or [], row.at), row) is False
               for row in AS_THE_FINDING_IS_SETTLED[cohort])


@pytest.mark.parametrize("said, level", [
    ("Alert", 3),
    ("GCS 15", 3),
    ("GCS 13 (E4 V4 M5)", 2),
    ("drowsy", 2),
    ("GCS 10 (E4V2M4)", 1),
    ("obtunded", 1),
    ("GCS 6 (E1 V1 M4)", 0),
    ("E2 V2 M4", 1),
    ("Unresponsive, GCS 6", 0),
    ("", None),
    ("Blantyre 3 (GCS 8)", 1),
    ("GCS 7", 0),
])
def test_a_column_says_how_awake_its_patient_is(said, level):
    assert the_wakefulness_of(said) == level


@pytest.mark.parametrize("sentence", [
    "Afebrile trend, tolerating fluids well",
    "Improving, still tachycardic",
    "Night anxiety increased, vitals mildly tachycardic",
    "Temperature now sub-febrile",
    "More alert, tolerating IV fluids",
    "No longer hypotensive",
])
def test_a_qualified_claim_is_not_a_claim_about_this_moment(sentence):
    assert A_QUALIFIED_CLAIM.search(sentence)


@pytest.mark.parametrize("word, figure", [("tachycardic", 100), ("hypotensive", 90),
                                          ("afebrile", 38.0), ("febrile", 37.8)])
def test_a_figure_at_its_own_threshold_does_not_contradict_the_word(word, figure):
    column, limit, direction = WHAT_A_VITAL_WORD_CLAIMS[word]
    margin = limit * PAST_THE_THRESHOLD
    wrong = figure < limit - margin if direction > 0 else figure > limit + margin
    assert not wrong


def test_a_note_is_answered_once_and_then_left_alone():
    row = AS_THE_NOTE_ANSWERS["train"][0]
    event = {"observation_chart": [{"day": row.day, "clock_time": row.clock,
                                    WHERE_THE_NOTE_IS: row.was}]}
    assert answered(event, row) is True
    assert event["observation_chart"][0][WHERE_THE_NOTE_IS] == row.instead
    assert answered(event, row) is False


def test_a_round_the_chart_does_not_hold_is_refused():
    row = AS_THE_NOTE_ANSWERS["train"][0]
    with pytest.raises(ValueError, match="no round"):
        answered({"observation_chart": []}, row)


def test_a_note_saying_neither_reading_is_refused():
    row = AS_THE_NOTE_ANSWERS["train"][0]
    event = {"observation_chart": [{"day": row.day, "clock_time": row.clock,
                                    WHERE_THE_NOTE_IS: "Vitals stable."}]}
    with pytest.raises(ValueError, match="reads"):
        answered(event, row)


def test_a_finding_is_settled_inside_the_section_around_it():
    row = AS_THE_FINDING_IS_SETTLED["train"][0]
    event = {"note": {"note": {row.field: f"General: Alert. {row.was} Lungs: crackles."}}}
    assert settled(event, row) is True
    written = event["note"]["note"][row.field]
    assert written.startswith("General: Alert.")
    assert written.endswith("Lungs: crackles.")
    assert settled(event, row) is False


def test_a_field_without_the_sentence_is_refused():
    row = AS_THE_FINDING_IS_SETTLED["train"][0]
    with pytest.raises(ValueError, match="does not say"):
        settled({"note": {"note": {row.field: "General: Alert."}}}, row)


def test_a_round_is_found_by_the_day_and_time_it_was_taken_at():
    event = {"observation_chart": [{"day": 1, "clock_time": "06:00"},
                                   {"day": 2, "clock_time": "06:00"}]}
    assert the_round_at(event, 2, "06:00") is event["observation_chart"][1]
    assert the_round_at(event, 2, "18:00") is None
    assert the_round_at({}, 1, "06:00") is None
