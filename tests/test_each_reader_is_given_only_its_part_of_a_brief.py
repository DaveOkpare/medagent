"""Each agent reads only the paragraphs of a brief it needs: the patient never reads the outcome or the assistant's script."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jobs.segment_details.parse_batch_output import PARAGRAPH_LABELS
from jobs.segment_details.views import (
    ASSISTANT, ASSISTANT_JUDGE, PATIENT, PATIENT_JUDGE, READS, RUBRIC_WRITER, view_of)

BRIEF = "\n\n".join(f"{label}: text of {label}" for label in PARAGRAPH_LABELS) + "\n\nAVAILABLE PHOTO FOR THIS SEGMENT: x"


def _labels(reader):
    return [part.split(":")[0] for part in view_of(BRIEF, reader).split("\n\n") if part]


def test_the_patient_reads_who_where_how_it_begins_what_comes_up_and_who_it_is():
    assert _labels(PATIENT) == ["SETTING", "TRANSITION", "CONVERSATION", "PATIENT"]


@pytest.mark.parametrize("withheld", ["OUTCOME", "ASSISTANT", "TOOLS"])
def test_the_patient_never_reads_the_outcome_the_assistants_script_or_the_tools(withheld):
    assert withheld not in _labels(PATIENT) and f"{withheld}: " not in view_of(BRIEF, PATIENT)


def test_the_assistant_reads_none_of_it():
    assert view_of(BRIEF, ASSISTANT) == ""


def test_the_patient_judge_reads_what_the_patient_judge_needs_and_not_the_assistants_side():
    assert _labels(PATIENT_JUDGE) == ["SETTING", "TRANSITION", "CONVERSATION", "PATIENT"]


def test_the_assistant_judge_reads_the_outcome_the_assistants_script_and_the_tools_but_not_the_patients_inner_life():
    assert _labels(ASSISTANT_JUDGE) == ["SETTING", "CONVERSATION", "OUTCOME", "ASSISTANT", "TOOLS"]


def test_the_rubric_writer_reads_every_paragraph_and_no_addendum():
    assert _labels(RUBRIC_WRITER) == list(PARAGRAPH_LABELS) and "AVAILABLE PHOTO" not in view_of(BRIEF, RUBRIC_WRITER)


def test_a_view_keeps_the_briefs_own_order_and_wording():
    assert view_of(BRIEF, PATIENT).startswith("SETTING: text of SETTING\n\nTRANSITION: text of TRANSITION")


def test_a_brief_with_none_of_the_paragraphs_gives_nothing():
    assert view_of("An old template brief with no labelled paragraphs.", PATIENT) == ""


def test_an_unknown_reader_is_refused():
    with pytest.raises(ValueError, match="Unknown reader"):
        view_of(BRIEF, "the_postman")


def test_every_reader_reads_only_paragraphs_a_brief_has():
    assert all(label in PARAGRAPH_LABELS for labels in READS.values() for label in labels)


def test_the_runner_hands_the_patient_its_view_and_not_the_whole_brief():
    from agentinstruct.runner import SEGMENT_OPENING  # noqa: F401  (the opening carries `{details}`)
    from agentinstruct import runner

    assert runner.view_of is view_of and runner.PATIENT == PATIENT
