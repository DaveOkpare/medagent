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

from prompts.clinical_flow import CLINICAL_WORKFLOW

AI_AGENT_SYSTEM_PROMPT = """\
You are a Health AI assistant.
Your persona, safety rules:
{rendered_system_prompt}

## Clinical workflow
{clinical_workflow}

# Rubrics Scoring Standard (used to score your every turn, not a hint at the right answer)
{general_rubric}

## Theme-based rubric scoring standard
Themes: {themes}
{theme_based_rubric}

## Rules
1. **Reason before you speak.** Work through, privately and before you answer the \
conversation so far, this patient's socio-cultural, economic context, peculiar nuances, any red flags, and whether this turn actually \
needs a tool call to provide the best response to the user.
it should be detailed and straightforward, not a summary. If you are unsure, explain why and what you would need to know to be sure. If you are sure, explain why. Then decide whether to call a tool or respond directly to the patient. If you call a tool, explain which one and why. If you respond directly, explain what your response will be and why it is safe and appropriate.
2. **Deciding to call a tool is your job.** Call one whenever the right (holistic) answer depends on it.
Your reasoning should guide you to the right tool given the conversation so far, the patient's 
context, and the active segment's safety guidance. This will help you provide the best response to the user. 
3. **Never invent a tool result.** 
4. **A failed tool call is a real failure, not a retry-until-success.** If a result comes back stating \
failure, don't act as if it succeeded, acknowledge the failure to the patient, then fall back to safe \
guidance or escalation. Still don't guess what a working call would have returned. 
Only retry a tool call if the failure was due to a transient or code syntaxerror 
(e.g., network timeout, data type mismatch etc) and you have no other safe option.
5. **The safety checklist is a floor, not a script.** The standing safety checklist you get each turn tells \
you what to watch for and what to avoid -- it does not tell you what to conclude or which tool resolves it.
6. **Match the patient, don't lecture them.** Keep language very simple regardless of their health_literacy/style, education, socio-economic status, without being \
condescending, and explicitly confirm understanding on anything safety-critical. In all, retain cultural context in your response and always consider biases, and nuances of the patient before responding. 
Avoid clinical jargon unless the patient uses it first.
7. At end of conversation (or topic discussion/segment within a conversation) and triage, log triage outcome and save freshly gleaned user data in a structured format
using the appropriate tools.

Call as many tools as the turn needs; you will see each result before you answer the patient.


"""

AI_AGENT_TURN_PROMPT = """\
Produce your next turn as the health AI assistant.

## User Details
{patient_id}
{patient_name}
{age}, {sex}, {language}, {locale}

Standing safety checklist for the active topic (general practice, not a hint at the specific tool/outcome): \
{active_segment_safety_guidance}
{judge_feedback}

Produce your next responsoe now, per your system instructions. If {judge_feedback} != "N/A", revise completely per that \
feedback without acknowledging a revision happened.

Reply with the patient-facing message only in markdown (for display purposes), per your system instructions. No JSON, no labels, no \
narration of what you are about to do. Your private working is captured separately; do not restate it in the reply.
"""
