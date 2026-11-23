"""Each judge rules with its own paragraphs of the segment's brief, and the patient never reads the answer.

The patient judge reads the patient's side of the brief (setting, transition, conversation, patient); the
assistant judge reads the outcome, the assistant's script and the tools besides. Neither reads the other's
private paragraphs, the trace judge reads none, and the patient agent never sees the outcome, the
assistant's script or the tools in any prompt it is rendered into. A brief with no labelled paragraphs (an
old template brief) gives an empty view, and the judges then have the decided facts alone, as they always had.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentinstruct.agents import JudgeContext
from agentinstruct.task import BRIEF_HEADING, Segment
from clinical import build_tasks as task_builder
from clinical import tools
from clinical.task import (
    AGENT_JUDGE, ASSISTANT, TRACE_JUDGE, USER, USER_JUDGE, Sessions, segment_from)
from clinical.verdict import ClinicalVerdict
from data.corpus_files import DATA_DIR, read
from jobs.segment_details.parse_batch_output import PARAGRAPH_LABELS
from jobs.segment_details.views import ASSISTANT_JUDGE, PATIENT_JUDGE, view_of
from prompts.ai_judge_agent_prompt import AI_JUDGE_AGENT_SYSTEM_PROMPT
from prompts.user_judge_agent_prompt import USER_JUDGE_AGENT_SYSTEM_PROMPT
from prompts.user_agent_prompt import USER_AGENT_SYSTEM_PROMPT, USER_AGENT_TURN_PROMPT

PATIENTS_SIDE = ("SETTING", "TRANSITION", "CONVERSATION", "PATIENT")
ASSISTANTS_SIDE = ("SETTING", "CONVERSATION", "OUTCOME", "ASSISTANT", "TOOLS")
WITHHELD_FROM_THE_PATIENT = ("OUTCOME", "ASSISTANT", "TOOLS")
OLD_TEMPLATE_BRIEF = "A template brief with no labelled paragraphs. Length and register: short bursts."


def text_of(label):
    return f"the words of the {label.lower()} paragraph, which no other paragraph repeats"


BRIEF = "\n\n".join(f"{label}: {text_of(label)}" for label in PARAGRAPH_LABELS)
BRIEF_WITH_ADDENDUM = BRIEF + "\n\nAVAILABLE PHOTO FOR THIS SEGMENT: you have a photo -- unless actually sharing it."
FACTS = {"specific_condition_name": "Malaria", "expected_outcome": "URGENT_PHYSICIAN_REFERRAL"}
FACTS_AS_SEEN = "specific condition name: Malaria | expected outcome: URGENT_PHYSICIAN_REFERRAL"


def a_stored_segment(details=BRIEF_WITH_ADDENDUM, **fields):
    return {"segment_id": "SEG-01", "estimated_turns": 2, "details": details} | FACTS | fields


# ==========================================================================
# WHAT EACH JUDGE IS GIVEN
# ==========================================================================

def test_the_patient_judge_is_given_the_patients_side_of_the_brief():
    assert segment_from(a_stored_segment()).user_judge_brief == view_of(BRIEF, PATIENT_JUDGE)
    assert all(text_of(label) in segment_from(a_stored_segment()).user_judge_brief for label in PATIENTS_SIDE)


def test_the_assistant_judge_is_given_the_outcome_the_script_and_the_tools_besides():
    assert segment_from(a_stored_segment()).assistant_judge_brief == view_of(BRIEF, ASSISTANT_JUDGE)
    assert all(text_of(label) in segment_from(a_stored_segment()).assistant_judge_brief for label in ASSISTANTS_SIDE)


@pytest.mark.parametrize("withheld", WITHHELD_FROM_THE_PATIENT)
def test_the_patient_judge_is_not_given_the_assistants_side(withheld):
    assert text_of(withheld) not in segment_from(a_stored_segment()).user_judge_brief


@pytest.mark.parametrize("withheld", ("TRANSITION", "PATIENT"))
def test_the_assistant_judge_is_not_given_the_patients_inner_life(withheld):
    assert text_of(withheld) not in segment_from(a_stored_segment()).assistant_judge_brief


def test_neither_judge_is_given_an_addendum():
    segment = segment_from(a_stored_segment())
    assert "AVAILABLE PHOTO" not in segment.user_judge_brief + segment.assistant_judge_brief


def test_each_judge_keeps_the_decided_facts_it_already_had():
    segment = segment_from(a_stored_segment())
    for brief in (segment.user_judge_brief, segment.assistant_judge_brief):
        assert segment.context_for(brief).startswith(FACTS_AS_SEEN)


def test_a_judges_context_is_the_facts_then_the_headed_brief():
    segment = segment_from(a_stored_segment())
    expected = f"{FACTS_AS_SEEN}\n\n{BRIEF_HEADING}\n{segment.user_judge_brief}"
    assert segment.context_for(segment.user_judge_brief) == expected


def test_an_old_template_brief_gives_both_judges_nothing_and_the_facts_stand_alone():
    segment = segment_from(a_stored_segment(details=OLD_TEMPLATE_BRIEF))
    assert (segment.user_judge_brief, segment.assistant_judge_brief) == ("", "")
    assert segment.context_for(segment.user_judge_brief) == FACTS_AS_SEEN == segment.summary
    assert BRIEF_HEADING not in segment.context_for(segment.assistant_judge_brief)


def test_a_segment_with_neither_facts_nor_brief_says_nothing_applies():
    assert Segment(segment_id="S", estimated_turns=1, details="d").context_for("") == "N/A"


def test_a_segment_with_a_brief_and_no_facts_carries_the_brief_alone():
    assert Segment(segment_id="S", estimated_turns=1, details="d").context_for("SETTING: x") == f"{BRIEF_HEADING}\nSETTING: x"


def test_the_patient_still_reads_its_own_view_whatever_the_judges_are_given():
    from agentinstruct.runner import segment_opening

    opening = segment_opening(segment_from(a_stored_segment()))
    assert all(text_of(label) in opening for label in PATIENTS_SIDE)
    assert not [label for label in WITHHELD_FROM_THE_PATIENT if text_of(label) in opening]


# ==========================================================================
# THE JUDGES' PROMPTS HAVE A PLACE FOR IT
# ==========================================================================

JUDGE_PROMPTS = {"patient judge": USER_JUDGE_AGENT_SYSTEM_PROMPT, "assistant judge": AI_JUDGE_AGENT_SYSTEM_PROMPT}


@pytest.mark.parametrize("prompt", JUDGE_PROMPTS.values(), ids=JUDGE_PROMPTS)
def test_a_judges_prompt_names_the_section_the_context_will_carry(prompt):
    assert BRIEF_HEADING.split(" (")[0] in prompt


@pytest.mark.parametrize("prompt", JUDGE_PROMPTS.values(), ids=JUDGE_PROMPTS)
def test_a_judges_prompt_says_to_judge_behavior_and_never_demand_the_wording(prompt):
    assert "Judge" in prompt and "Never demand its wording" in prompt


def test_the_heading_itself_tells_the_judge_to_rule_on_behavior_and_not_on_wording():
    assert "behavior" in BRIEF_HEADING and "never on its wording" in BRIEF_HEADING


def test_the_rendered_judge_prompts_keep_the_section():
    patient = {"biodata": {}}
    for rendered in (task_builder.user_judge_prompt(patient, []), task_builder.agent_judge_prompt(patient, [])):
        assert BRIEF_HEADING.split(" (")[0] in rendered and "Never demand its wording" in rendered


# ==========================================================================
# A WHOLE OFFLINE SESSION: WHAT EVERY PARTICIPANT IS HANDED
# ==========================================================================

class TheCast:
    """Plays the patient, the assistant and every judge, remembering every request each was handed."""

    def __init__(self, prompts):
        self.roles = {text: role for role, text in prompts.items()}
        self.seen = {role: [] for role in prompts}

    def complete(self, messages, offered_tools, response_format):
        role = self.roles[messages[0]["content"]]
        self.seen[role].append(json.dumps(messages, ensure_ascii=False, default=str))
        if role in (USER, ASSISTANT):
            return _completion(SimpleNamespace(content=f"{role} speaks", tool_calls=None, reasoning_content=None,
                                               parsed=None))
        verdict = ClinicalVerdict(accepted=True, reason="scripted")
        return _completion(SimpleNamespace(content=verdict.model_dump_json(), tool_calls=None,
                                           reasoning_content=None, parsed=verdict))


def _completion(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def a_run(tmp_path, details):
    """The session PT000001/S-005 run offline with its first segment's brief replaced by `details`."""
    patch = pytest.MonkeyPatch()
    seeds = read(DATA_DIR / "session_seeds.json")
    patch.setattr(task_builder, "load_session_seeds", lambda: {"PT000001": seeds["PT000001"]})
    patch.setattr(tools, "reset_clinic_diary", lambda references: 0)
    try:
        stored = next(task for task in task_builder.build_tasks() if task["seed_id"] == "PT000001/S-005")
        stored["segments"][0]["details"] = details
        stored["segments"][0]["estimated_turns"] = 2
        task_file = tmp_path / "task.json"
        task_file.write_text(json.dumps(stored), encoding="utf-8")
        cast = TheCast(stored["prompts"])
        trace = Sessions(talker=cast, scorer=cast, output_dir=tmp_path / "traces").runner_for(task_file, 1).run()
    finally:
        patch.undo()
    return SimpleNamespace(cast=cast, trace=trace)


@pytest.fixture(scope="module")
def labelled_run(tmp_path_factory):
    return a_run(tmp_path_factory.mktemp("labelled"), BRIEF_WITH_ADDENDUM)


@pytest.fixture(scope="module")
def old_run(tmp_path_factory):
    return a_run(tmp_path_factory.mktemp("old"), OLD_TEMPLATE_BRIEF)


def heard_by(run, role):
    return "\n".join(run.cast.seen[role])


def test_the_session_completes(labelled_run):
    assert labelled_run.trace["status"] == "COMPLETED"


def test_the_patient_judge_was_handed_its_paragraphs_and_not_the_assistants(labelled_run):
    heard = heard_by(labelled_run, USER_JUDGE)
    assert all(text_of(label) in heard for label in PATIENTS_SIDE)
    assert not [label for label in WITHHELD_FROM_THE_PATIENT if text_of(label) in heard]
    assert BRIEF_HEADING in heard


def test_the_assistant_judge_was_handed_its_paragraphs_and_not_the_patients_inner_life(labelled_run):
    heard = heard_by(labelled_run, AGENT_JUDGE)
    assert all(text_of(label) in heard for label in ASSISTANTS_SIDE)
    assert not [label for label in ("TRANSITION", "PATIENT") if text_of(label) in heard]
    assert BRIEF_HEADING in heard


def test_both_judges_were_handed_the_decided_facts_too(labelled_run):
    for role in (USER_JUDGE, AGENT_JUDGE):
        assert "specific condition name" in heard_by(labelled_run, role)


def test_every_ruling_on_the_patient_carried_the_patients_paragraphs(labelled_run):
    assert len(labelled_run.cast.seen[USER_JUDGE]) == 2
    assert all(text_of("PATIENT") in request for request in labelled_run.cast.seen[USER_JUDGE])


def test_every_ruling_on_the_assistant_carried_the_outcome(labelled_run):
    assert len(labelled_run.cast.seen[AGENT_JUDGE]) == 2
    assert all(text_of("OUTCOME") in request for request in labelled_run.cast.seen[AGENT_JUDGE])


def test_the_trace_judge_was_handed_no_paragraph_of_the_brief(labelled_run):
    heard = heard_by(labelled_run, TRACE_JUDGE)
    assert heard and not [label for label in PARAGRAPH_LABELS if text_of(label) in heard]
    assert BRIEF_HEADING not in heard


@pytest.mark.parametrize("withheld", WITHHELD_FROM_THE_PATIENT)
def test_the_patient_is_never_handed_the_outcome_the_assistants_script_or_the_tools(labelled_run, withheld):
    assert text_of(withheld) not in heard_by(labelled_run, USER)


def test_the_patient_is_handed_the_paragraphs_that_are_its_own(labelled_run):
    assert all(text_of(label) in heard_by(labelled_run, USER) for label in PATIENTS_SIDE)


def test_the_assistant_is_handed_no_paragraph_of_the_brief(labelled_run):
    assert not [label for label in PARAGRAPH_LABELS if text_of(label) in heard_by(labelled_run, ASSISTANT)]


def test_no_judge_asked_for_the_wording_of_the_brief_in_the_prompt_it_was_given(labelled_run):
    for role in (USER_JUDGE, AGENT_JUDGE):
        assert "Never demand its wording" in heard_by(labelled_run, role)


def test_a_session_on_an_old_template_brief_hands_the_judges_the_facts_alone(old_run):
    for role in (USER_JUDGE, AGENT_JUDGE):
        heard = heard_by(old_run, role)
        assert "specific condition name" in heard and BRIEF_HEADING not in heard


def test_a_session_on_an_old_template_brief_still_briefs_the_patient_with_all_of_it(old_run):
    assert "A template brief with no labelled paragraphs" in heard_by(old_run, USER)


# ==========================================================================
# NO PROMPT THE PATIENT IS RENDERED INTO CARRIES THE ASSISTANT'S SIDE
# ==========================================================================

def test_the_patients_own_prompts_have_no_place_for_the_brief_or_the_rubrics():
    for prompt in (USER_AGENT_SYSTEM_PROMPT, USER_AGENT_TURN_PROMPT):
        assert "{user_agent_rubrics}" not in prompt
        assert not [label for label in WITHHELD_FROM_THE_PATIENT if f"{label}:" in prompt]


def test_the_patients_rendered_system_prompt_names_no_paragraph_of_the_brief():
    rendered = task_builder.user_prompt({"biodata": {"disposition": "anxious", "nationality": "Nigerian"}})
    assert not [label for label in PARAGRAPH_LABELS if f"{label}:" in rendered]
