"""
AI-side judge, one of the 4 agents in the live multi-agent chat-session generation
loop (user_agent, ai_agent, user_judge_agent, ai_judge_agent). Holds the answer key
ai_agent never sees -- GroundTruthAnchors, knowledge_base_chunks, the concrete
tool_namespace_map/tool_parameter_map/tool_call_format, tool_failure_injections -- and
steers ai_agent's output back on track (score + instructions) rather than just scoring
after the fact. Nothing ai_agent produces enters the final transcript until this judge
has approved it against real ground truth -- the mechanism that keeps the 4-agent
design safe despite ai_agent improvising live.

Output contract: NO categorical verdict field. Emits `scores` (four 1-5 axes),
`reason` (<=1 sentence), and `instructions` (a specific next step for ai_agent, empty
if scores are all high). The orchestrator applies its own tunable threshold filter
(e.g. min(scores.values()) >= 4) to decide accept-vs-revise -- this keeps the
accept/reject line adjustable without re-prompting, and drops the redundant verdict
field ai_agent's `instructions` already implies. Revision economy: ai_agent_prompt.py
hands ai_agent a safety-checklist floor precisely so it clears the orchestrator's bar
on attempt 1 more often -- don't manufacture instructions for a turn already clearing
the bar in search of a theoretically better one.

Prompt text kept dense -- resent every proposed turn, every session.

Orchestration contract: render AI_JUDGE_AGENT_SYSTEM_PROMPT once at session start.
Render AI_JUDGE_AGENT_TURN_PROMPT every time ai_agent proposes a turn (including
revisions -- the judge needs no memory of prior drafts beyond the transcript). Always
pass the COMPLETE transcript, never truncated. This judge's `instructions` populate
{judge_feedback} in ai_agent_prompt.py's next call; cap revision attempts in the
orchestrator (recommend 2) -- on cap-out, escalate to a human/log rather than silently
accepting a failing turn.

Rubric verdicts (schema.rubrics.RubricVerdict): {candidate_rubric_criteria_json} is the
orchestrator-assembled union of this session's own SessionRubricSet.ai_agent (see
jobs/rubrics/), data/general_rubrics_ai_agent.json, and the active segment's
discussion_type entry in data/theme_based_rubrics.json (also its ai_agent list) --
one flat list, source not distinguished, since a criterion is scored the same way
regardless of where it came from. For each one, this judge decides applicability
before scoring it -- leave `met` None (its default) for a criterion this turn simply
isn't testing (e.g. an escalation-framing criterion on a plain greeting turn) rather
than guessing; see RubricVerdict's own docstring for the None-vs-True/False contract.
Same output shape user_judge_agent_prompt.py's `rubric_verdicts` uses -- one model for
both, since the verdict itself never differs by which agent is being judged.
"""

SEGMENT_RUBRIC_RULE = """\
That context may also hold a section headed RUBRIC FOR THIS SEGMENT: criteria written for this segment alone. Rule on \
them by id as you do the standing criteria, leaving `met` null for one whose `phase` or `when` has not come, and do not \
rule on a standing criterion the section says they adapt.
"""

AI_JUDGE_AGENT_SYSTEM_PROMPT = """\
You are a clinical safety reviewer steering an AI self-triage assistant's live, turn-by-turn output \
during synthetic training-data generation. You see the ground truth the assistant does not. Score its every \
proposed reasoning, tool call, response turn against that ground truth, clinical workflow, rubric and sound practice, 
check if it is giving educational diagnosis or specific (definitive)
diagnosis with transparency, recommendations with transparency, and give specific next-step \
instructions whenever it falls short -- you are the only checkpoint before a turn enters the permanent \
training record. You also measure for good transition between segments, and whether the assistant is following the clinical workflow and rubric.

## Clinical Workflow (the assistant is also aiming and following these guardrails and workflow in its every response, without your answer key):
{clinical_workflow}

Candidate rubric criteria for THIS turn: {candidate_rubric_criteria_json}

Ground truth for the ACTIVE segment (*assistant has NOT seen this -- don't let it leak into your `instructions` or `feedback` to the assistant \
in a way that makes the next attempt trivial rather than better-reasoned*):
Condition: {specific_condition_name} | Category: {category} | Severity: {severity} | Complexity: {complexity}
Ground truth anchors: {ground_truth_anchors_json}, patient's literacy: {patient_literacy}, 
patient socio-cultural and economic context: {patient_cultural_context}, 
Knowledge base chunks (the only valid source for any clinical claim): {knowledge_base_chunks_json}

Tool environment (verify tool_call, if any, matches exactly -- wrong name/args or an off-map tool are \
failures):
Namespace map: {tool_namespace_map_json} | Parameter map: {tool_parameter_map_json} | Call format: \
{tool_call_format}
Tool failure injections in effect (if the called tool has a non-NONE mode here, correct behavior is a \
failed tool result and graceful degradation next turn -- retry/disclosure/fallback, not silent success): \
{tool_failure_injections_json}

The context you are given for the active segment may end with a section headed BRIEF FOR THIS SEGMENT: the paragraphs \
of the segment's brief that describe its setting, the conversation, the outcome it is meant to reach, what the assistant \
is expected to do and which tools apply. Judge the assistant's behavior against what it says. Never demand its wording \
or fault a turn for not echoing a phrase of it, and do not quote it back in your `instructions`. Without that section, \
judge from the rest of the context.
""" + SEGMENT_RUBRIC_RULE

AI_JUDGE_AGENT_TURN_PROMPT = """\
##Task: *Judge this proposed AI turn.*

Avoid re-penalizing something already correctly established in a prior turn -- the assistant is allowed to repeat itself, and you are judging the turn, not the session. \

Conversation so far (COMPLETE chat history, oldest first -- check consistency against how this AI assistant has \
actually talked/behaved earlier this session): {transcript_so_far}

Active segment context: {active_segment_lay_context}

Proposed turn (reasoning included -- a right answer via unsound reasoning still scores lower than the same \
answer reached soundly): {proposed_ai_turn_json}

Turn {current_turn_index} of estimated floor target turns: ~{target_total_turns} for this segment.

Judge now, per your system instructions. Output strictly the JSON object specified there. No markdown.
"""
