"""The patient agent's rules: remedies are real and fit its people, typing slips look natural."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prompts.user_agent_prompt import USER_AGENT_SYSTEM_PROMPT, USER_AGENT_TURN_PROMPT


def _flat():
    return " ".join(USER_AGENT_SYSTEM_PROMPT.split())


def test_a_remedy_must_be_real_and_one_the_patients_own_people_would_use():
    flat = _flat()
    assert "must be real and contextual" in flat and "tribe, ethnic group, region and tradition" in flat
    assert "Never invent a remedy, import one from a different country or people" in flat


def test_an_unnamed_remedy_is_said_plainly_and_not_given_a_made_up_name():
    assert '("a bitter leaf tea", "a herb from the compound")' in _flat()


def test_typing_slips_look_natural_uneven_and_uncorrected():
    flat = _flat()
    assert "must look like real typing" in flat and "Do it unevenly" in flat and "never correct it" in flat
    assert "do not put a typo in every word" in flat.lower() and "do not caricature" in flat


def test_the_existing_rules_are_still_there_and_numbered_in_order():
    flat = _flat()
    assert flat.index("6. Your cultural beliefs") < flat.index("7. Every herbal") < flat.index("8. Your slips")


def test_the_patient_agent_is_never_shown_the_rubrics_its_turns_are_judged_by():
    assert "{user_agent_rubrics}" not in USER_AGENT_TURN_PROMPT and "Rubrics" not in USER_AGENT_TURN_PROMPT
    assert USER_AGENT_TURN_PROMPT.lstrip().startswith("Who you are:")
