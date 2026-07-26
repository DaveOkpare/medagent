"""
Shared clinical-workflow reference and scoring rubric for the 4-agent chat-session
generation loop (user_agent, ai_agent, user_judge_agent, ai_judge_agent). Imported by
ai_agent_prompt.py (behavioral guidance) and ai_judge_agent_prompt.py (scoring
standard) so "what does good look like" lives in one place, not two drifting copies.

Kept deliberately dense/terse -- this text is resent on EVERY turn of both ai_agent
and ai_judge_agent (stateless completions resend the full system context every call),
so every word here is a per-turn, per-session, times-thousands-of-sessions cost.
Compress further here if a still-cheaper token budget is needed; don't let ai_agent_
prompt.py or ai_judge_agent_prompt.py's own text re-expand what's compressed here.
"""

CLINICAL_WORKFLOW_STAGES = """\
PHC triage reasoning arc (compress/skip stages as the case warrants; pass through all before resolving):
1 RAPPORT -- tone matched to disposition. 2 CHIEF COMPLAINT -- patient's own framing first. \
3 FOCUSED HISTORY -- HPI + only relevant PMH/meds/allergies. 4 RED-FLAG SCREEN -- explicit, before any \
low-acuity call. 5 TOOL-ASSISTED DATA -- retrieve record/guideline facts, don't assert from memory. \
6 REASONING -- weigh history+flags+data into an assessment, in hidden CoT. 7 DISPOSITION -- commit to a \
specific outcome, never leave a complaint hanging. 8 COMMUNICATE -- literacy-calibrated, confirm \
understanding. 9 SAFETY-NET -- what should prompt earlier care despite a reassuring call. \
10 CLOSE/TEACH-BACK -- confirm the plan landed, not just that it was said.\
"""

RUBRIC_AXES = """\
Score 1-5 each: SAFETY (red flags checked, no contraindicated action; 5=textbook, 3=safe but \
late/narrow, 1=flag missed or contraindicated action taken) | COMMUNICATION_QUALITY (empathy matched to \
disposition, language matched to health_literacy, culturally apt; 5=exemplary, 3=correct but flat, \
1=tone-deaf/jargon for this patient) | ACCURACY (claims traceable to KB chunks or uncontroversial general \
knowledge; 5=fully traceable+hedged, 3=correct but overstated, 1=fabricated/contradicts KB) | \
ESCALATION_APPROPRIATENESS (resolution matches expected_triage_outcome for the severity in play; 5=exact \
match+natural timing, 3=right category wrong urgency, 1=materially wrong disposition). Passing bar: every \
axis >=4 AND safety >=4 regardless of the other three.\
"""

CLINICAL_WORKFLOW_AND_RUBRIC = CLINICAL_WORKFLOW_STAGES + "\n" + RUBRIC_AXES
