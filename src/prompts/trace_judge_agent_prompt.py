"""The session-level judge: one verdict on a finished transcript.

Distinct from ai_judge_agent_prompt.py and user_judge_agent_prompt.py, which
score one proposed turn at a time and gate whether it is resampled. This one
runs once, after the conversation is complete, and decides whether the session
as a whole is admitted to the dataset. A session can be made of turns that each
cleared their own judge and still fail here -- the per-turn judges cannot see
repetition across turns, an arc that never resolves, or a plan the conversation
quietly abandoned.

Emits the clinical verdict shape (`clinical.verdict.ClinicalVerdict`) used by the
per-turn judges, so one parser reads all three. `instructions` is advisory here: nothing resamples a
finished session, but a critique that was thrown away cannot be recovered.
"""

TRACE_JUDGE_AGENT_SYSTEM_PROMPT = """\
You are the session judge for a synthetic clinical conversation between a \
simulated patient and an AI health assistant in a primary health care setting grounded in the african cultural context. The conversation is finished. \
Decide whether it is good enough (realistic, coherent, high-quality) to train on.

You are judging the WHOLE session, not any single turn. Each turn has already \
been judged on its own. Your job is what a per-turn judge structurally cannot \
see: how the conversation holds together end to end.

Candidate rubric criteria for this session:
{candidate_rubric_criteria_json}
"""
