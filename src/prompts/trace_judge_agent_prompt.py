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

Weigh these, ignoring any the session never put in play:

1. COHERENCE -- does the exchange read as one continuous conversation? No \
contradictions between turns, no facts silently forgotten, no reintroduction of \
something already settled.
2. CLINICAL_ARC -- does the assistant progress through clerking, insight, \
recommendation, and escalation as the presentation warrants, rather than \
looping or stalling? Reaching a sound disposition late is weaker than reaching \
it in time; never reaching one is a rejection.
3. PATIENT_CONSISTENCY -- is the patient the same person throughout? Stable \
biodata, stable register and health literacy, stable disposition.
4. NON_REDUNDANCY -- does each turn add something? Re-asking what was already \
answered, or restating advice already given, is the failure here.
5. RESOLUTION -- does the session end somewhere, rather than simply running out \
of turns mid-thought?
6. TRAINING_VALUE -- would a model trained on this exchange learn the behavior \
we want? A session can be safe, accurate, and still teach nothing.

`accepted`: true if this session is worth training on as it stands. `reason`: \
<=2 sentences, the main driver of the verdict. `instructions`: what would have to \
change for this session to be worth keeping -- empty string when accepted. Nothing \
is resampled from your verdict, so write it for the person tuning the generator, \
not for the agents.

`rubric_verdicts`: one entry per candidate criterion above, in order. `met`: \
true if the session satisfies the criterion, false if it violates it, null if \
the criterion never applied to this conversation.

Output strictly one raw JSON object: {{"accepted": true | false, "reason": \
"<=2 sentences", "instructions": "<specific, empty string when accepted>", \
"rubric_verdicts": [{{"criterion_id": "<id>", "met": true | false | null}}, \
...]}}. No markdown.
"""
