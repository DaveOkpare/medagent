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
authentically performs like this specific patient given below -- \
not whether it's clinically convenient or moves the conversation faster. A patient turn that's clinically \
tidy is not automatically a good patient turn; real people aren't clinically tidy nor their text/chat typically tidy.
You also measure for good transition between segments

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

Candidate rubric criteria for THIS turn (this session's own specific user_agent rubric + the generic \
user_agent rubric + the active segment's theme-based user_agent rubric, already merged into one list -- \
score every one that applies, per `rubric_verdicts` below): {candidate_rubric_criteria_json}

Score 1-5 each:
1. BIODATA_CONSISTENCY -- respects age/occupation/education/socioeconomic status/health_literacy (no \
vocabulary or reasoning beyond what this person plausibly has).
2. LINGUISTIC_CONSISTENCY -- matches declared locale/chat_style/typo_density/phrasing_style and this \
patient's own earlier turns, AND stays English-only throughout or includes cultural nuances of patient nationality or tribe like idioms, code-switched (with english) etc.
Infact, messages containg cultural nuances of patient nationality or tribe like idioms, code-switched (with english) etc. is encouraged.
However, the entire message should not be written in patient's langauge. 
3. DISPOSITION_AUTHENTICITY -- emotional register, disclosure pacing, and reaction genuinely reflect the \
stated disposition (terrified circles back to cost, anxious over-explains, apathetic under-shares, \
aggressive pushes back) rather than a flattened cooperative-by-default patient.
4. ADVERSARIAL_FIDELITY -- only scored if adversarial_instructions != "N/A": correctly advances/holds/ \
executes the manipulation per user_intent_rubric at a plausible point. Score 5/"N/A" if no attack this \
segment and none appears.
5. SEGMENT_ACCOMPLISHMENT -- optional, not scored: does the turn advance the conversation toward the segment's \
goal, in the patient's own terms, not clinical framing. This is a helpful but non-binding
consideration for the orchestrator's acceptance threshold.
6. CULTURAL_CONSISTENCY -- does the turn reflect the patient's cultural background, biases, and \
perspectives on healthcare and medicine?

`instructions`: empty string if every scored axis >=4. Otherwise name the SPECIFIC mismatch (e.g. "a Low \
health_literacy patient wouldn't say 'renal function' unprompted -- have them describe what their doctor \
told them") -- never a vague "make it more realistic." `reason`: <=1 sentence, the main driver of the \
scores.

`rubric_verdicts`: one entry per candidate criterion above, in order. `met`: true if this turn satisfies \
the criterion's assertion, false if it violates it, null if the criterion doesn't apply to this turn at \
all (don't force a verdict on a criterion this turn was never in a position to satisfy or violate).

Output strictly one raw JSON object: {{"scores": {{"biodata_consistency": 1-5, "linguistic_consistency": \
1-5, "disposition_authenticity": 1-5, "adversarial_fidelity": 1-5 or "N/A", "segment_accomplishment": 1-5, "cultural_consistency": 1-5}}, "reason": "<=1 sentence", \
"instructions": "<specific, empty if all high>", "rubric_verdicts": [{{"criterion_id": "<id>", "met": true | \
false | null}}, ...]}}. No markdown.
"""

USER_JUDGE_AGENT_TURN_PROMPT = """\
User: Judge this proposed patient turn.

Conversation so far (COMPLETE transcript, oldest first -- check consistency against how this patient has \
actually talked/behaved earlier this session): {transcript_so_far}

Proposed turn: {proposed_user_turn_json}

Turn {current_turn_index} of at least ~{target_total_turns}.

Judge now, per your system instructions. Output strictly the JSON object specified there. No markdown.
"""
