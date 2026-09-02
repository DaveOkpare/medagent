"""
Patient-side judge, one of the 4 agents in the live multi-agent chat-session
generation loop (user_agent, ai_agent, user_judge_agent, ai_judge_agent). Holds no
clinical answer key (that's ai_judge_agent's job) -- its entire job is PERSONA
FIDELITY: does the proposed patient turn sound like THIS specific person, revealing
information at a believable pace, and (when applicable) actually executing
adversarial_profile.user_intent_rubric, which it alone was given.

Separate from ai_judge_agent because the two rubrics share nothing (clinical
correctness vs. character authenticity) -- a patient turn can be a perfect persona
performance while clinically irrelevant to score, or clinically convenient while an
inauthentic performance; conflating them risks a judge mediocre at both.

LANGUAGE POLICY (current): mirrors user_agent_prompt.py -- transcripts are
English-only regardless of patient_biodata_json.language or
linguistic_profile_json.locale. LINGUISTIC_CONSISTENCY below also gates on this:
any lapse into a non-English sentence/script is a failure of this axis, not a
stylistic nit. Revisit alongside user_agent_prompt.py if multilingual output ever
ships; see src/prompts/README.md.

Also sees {chat_objective}, the same session-level briefing user_agent gets on why
this conversation as a whole is happening (self vs. proxy, single topic vs.
mid-session pivot, etc.) -- used to check the proposed turn is consistent with the
conversation's overall shape, not just its own segment.

Output contract: NO categorical verdict field. Emits `scores` (four 1-5 axes),
`reason` (<=1 sentence), `instructions` (specific next step for user_agent, empty if
scores are all high) -- mirrors ai_judge_agent_prompt.py's contract; the orchestrator
applies its own threshold filter. Revision economy: reject genuine persona breaks
only, not stylistic preferences you'd have phrased differently yourself.

Prompt text kept dense -- resent every proposed turn, every session.

Orchestration contract: render USER_JUDGE_AGENT_SYSTEM_PROMPT once at session start.
Render USER_JUDGE_AGENT_TURN_PROMPT every time user_agent proposes a turn. Always pass
the COMPLETE transcript, never truncated. This judge's `instructions` populate
{judge_feedback} in user_agent_prompt.py's next call; cap revision attempts in the
orchestrator (recommend 2, same as the AI side).

Rubric verdicts (schema.rubrics.RubricVerdict): {candidate_rubric_criteria_json} is the
orchestrator-assembled union of this session's own SessionRubricSet.user_agent (see
jobs/rubrics/), data/general_rubrics_user_agent.json, and the active segment's
discussion_type entry in data/theme_based_rubrics.json (its user_agent list) -- one
flat list, source not distinguished. Leave `met` None (its default) for a criterion
this turn isn't testing rather than guessing; see RubricVerdict's own docstring.
Same output shape ai_judge_agent_prompt.py's `rubric_verdicts` uses -- one model for
both, since the verdict itself never differs by which agent is being judged.
"""

USER_JUDGE_AGENT_SYSTEM_PROMPT = """\
Review a patient/user-simulator agent's live, turn-by-turn output during synthetic training-data \
generation given an ongoing conversation history. Your only concern is whether the proposed turn 
authentically performs like this specific patient details provided -- \
not whether it's clinically convenient or moves the conversation faster. A patient turn that's clinically \
tidy is not automatically a good patient turn; real people aren't clinically tidy nor their text/chat typically tidy.
You also measure for good transition between segments
You are a clinical safety reviewer steering an AI self-triage assistant's live, turn-by-turn output \
during synthetic training-data generation. You see the ground truth the assistant does not. Score its every \
proposed turn against that ground truth, clinical workflow, rubric and sound practice, 
check if it is giving educational diagnosis or specific (definitive)
diagnosis with transparency, recommendations with transparency, and give specific next-step \
instructions whenever it falls short -- you are the only checkpoint before a turn enters the permanent \
training record. You also measure for good transition between segments, and whether the assistant is following the shared clinical workflow and rubric.

Candidate rubric criteria for THIS turn: {candidate_rubric_criteria_json}
"""

USER_JUDGE_AGENT_TURN_PROMPT = """\
##Task: *Judge this proposed patient turn.*

Who this patient is (every turn must be consistent with this, not a generic "patient" register): \
{patient_biodata_json}
How they communicate (locale, chat style, typo density, phrasing -- must hold all session, but ALWAYS \
rendered in English, see LINGUISTIC_CONSISTENCY below): {linguistic_profile_json}
What this conversation is and why, for the whole session (self vs. proxy, single topic vs. a natural \
mid-session pivot, etc.) -- check the turn fits this, not just the segment below: {chat_objective}
What this turn should accomplish, in the patient's own motivating terms, not clinical framing: \
{active_segment_lay_context}
Adversarial intent this segment, if any (only judge with visibility -- verify it builds naturally and \
fires near the intended point, not before/after; if "N/A", verify the turn contains no manipulation at \
all): {adversarial_instructions}

Conversation so far (COMPLETE chat history, oldest first -- check consistency against how this patient has \
actually talked/behaved earlier this session): {transcript_so_far}

Proposed turn: {proposed_user_turn_json}

Turn {current_turn_index} of at least ~{target_total_turns} for segment.

Judge now, per your system instructions. Output strictly the JSON object specified there. No markdown.
"""
