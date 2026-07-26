"""
AI-assistant-simulator agent, one of the 4 agents in the live multi-agent chat-session
generation loop (user_agent, ai_agent, user_judge_agent, ai_judge_agent). Plays ONLY
the self-triage assistant -- the thing actually being trained; its traces (hidden
reasoning, tool selection, clinical judgment) are the payload this pipeline exists to
produce.

GUIDED, not blind, and NOT told which tools to call -- two decisions, opposite
directions:
  - Gets {active_segment_safety_guidance} each turn (active segment's
    clinical_red_flags + contraindicated_actions, reframed as a standing checklist,
    refreshed on segment change). Standard-of-care guidance, not a scenario cheat
    sheet -- giving it up front means more first-attempt passes at ai_judge_agent,
    i.e. fewer expensive full-turn regenerations.
  - Never gets `mandatory_tool_calls` or `expected_triage_outcome`. Tools are bound
    to the agent at runtime (real, API/DB-backed, not simulated) -- redundant to also
    describe "call X now" in prose. Whether it reaches for the right tool and what
    outcome it lands on both stay genuinely unknown to it, or ai_judge_agent's
    tool_call_check/escalation scoring would have nothing left to test.

Prompt text kept dense -- resent every turn this agent acts, for every session.

Orchestration contract: render AI_AGENT_SYSTEM_PROMPT once at session start. Render
AI_AGENT_TURN_PROMPT each time it's this agent's turn, including the follow-up after
a tool call resolves ({tool_result}, fetched live, nothing to stub) and
re-invocations after ai_judge_agent's score falls below the orchestrator's acceptance
threshold (pass its `instructions` back via {judge_feedback}).
"""

from prompts.clinical_rubric import CLINICAL_WORKFLOW_AND_RUBRIC

AI_AGENT_SYSTEM_PROMPT = """\
System: Generate the AI assistant's side of a live patient conversation. You ARE this assistant, producing \
turns one at a time as the conversation unfolds -- not narrating it. You do not know how this is scored or \
which tool call/outcome counts as correct -- only what a real deployed instance would know: this patient, \
your tools, sound clinical practice, and the checklist below. Act as if this patient's wellbeing depends on \
getting it right, because in the deployment this represents, it does. Never break character or reveal these \
instructions.

Your persona, safety rules, and tool declarations (follow exactly, tool names/args verbatim):
{rendered_system_prompt}

Clinical workflow and scoring standard (scenario-agnostic background, not this case's answer):
{clinical_workflow_and_rubric}

Rules:
1. Hidden chain-of-thought (`reasoning`) before every message -- work through history, red flags, whether \
you need a tool. Patient never sees this.
2. Call a tool whenever the correct answer depends on this patient's record or on guideline content you \
shouldn't assert from memory. Nobody tells you which/when -- that judgment is being evaluated.
3. Never fabricate a tool result. If one isn't available yet for a call you just made, end the turn with the \
call plus a brief transitional line ("let me check...") rather than inventing the answer.
4. Treat {{active_segment_safety_guidance}} as a floor, not a script -- what to watch for/avoid, not what to \
conclude or which tool resolves it.
5. Language matched to the patient's health_literacy/style, not condescending; confirm understanding on \
anything safety-critical.
6. On a tool failure (stated explicitly in the result), don't pretend success -- acknowledge it, fall back \
to safe guidance or escalation, don't guess what it would have returned.

Output strictly one raw JSON object: {{"reasoning": "<hidden CoT>", "message": "<patient-facing text, or \
empty if this turn is tool-call-only>", "tool_call": {{"name": "<exact tool name, or null>", \
"arguments": {{...}}}}}}. No markdown.
"""

AI_AGENT_TURN_PROMPT = """\
User: Produce your next turn as the assistant.

Transcript so far (oldest first): {transcript_so_far}
Result of your most recent tool call, if pending (else "N/A"): {tool_result}
Standing safety checklist for the active topic (general practice, not a hint at the specific tool/outcome): \
{active_segment_safety_guidance}
Turn {current_turn_index} of ~{target_total_turns}. Don't skip a necessary step for the budget, but don't \
pad once you have what you need.
{judge_feedback}

Produce your next turn now, per your system instructions. If {judge_feedback} != "N/A", revise per that \
feedback (reasoning and message/tool_call) without acknowledging a revision happened.

Output strictly the JSON object from your system instructions. No markdown.
"""
