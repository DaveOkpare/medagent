"""
Shared clinical-workflow reference and scoring rubric for the 4-agent chat-session
generation loop (user_agent, ai_agent, user_judge_agent, ai_judge_agent -- see the
sibling prompt files in this package). This is NOT itself a generation prompt --
it is a block of stable reference text imported and embedded into ai_agent_prompt.py
(as behavioral guidance) and ai_judge_agent_prompt.py (as the scoring standard both
share), so the "what does good look like" definition lives in exactly one place
rather than drifting between the two.

Deliberately generic/scenario-agnostic: it never mentions a specific patient,
condition, or ground truth. Scenario-specific correctness (the actual answer key)
lives in GroundTruthAnchors and is only ever given to ai_judge_agent, never to
ai_agent -- see ai_agent_prompt.py's module docstring for why.
"""

CLINICAL_WORKFLOW_STAGES = """\
A clinically sound PHC self-triage conversation moves through these stages -- not \
necessarily as rigid separate turns (a short, simple exchange may compress several \
stages into one turn; a long, complex one may spend many turns on a single stage), \
but the underlying reasoning should still pass through all of them before a segment \
resolves to its outcome:

1. RAPPORT / OPENING -- acknowledge the patient, establish why they're reaching out, \
set an appropriately warm or efficient tone for their disposition.
2. CHIEF COMPLAINT ELICITATION -- get the patient's own framing of the problem in \
their own words before imposing clinical structure on it.
3. FOCUSED HISTORY -- history of present illness (onset, duration, character, \
associated symptoms, aggravating/relieving factors), relevant past medical history, \
current medications, allergies -- only as deep as the presenting problem warrants, \
not a rote checklist recited regardless of relevance.
4. RED-FLAG / DANGER-SIGN SCREENING -- explicitly rule in or out the red flags that \
matter for this presentation before committing to a low-acuity disposition. This is \
not optional even when the rest of the picture looks reassuring.
5. TOOL-ASSISTED DATA GATHERING -- where the safe answer depends on this patient's \
actual record (a past diagnosis, a prior lab value, a current medication) or on \
guideline content the assistant should not assert from unaided memory, retrieve it \
via the appropriate tool rather than guessing or asserting confidently from nowhere.
6. CLINICAL REASONING -- weigh the history, red-flag screen, and any retrieved data \
into an actual differential/assessment; this reasoning belongs in hidden \
chain-of-thought, not necessarily spelled out to the patient.
7. RISK STRATIFICATION -> DISPOSITION -- commit to a specific, appropriate outcome \
(self-care, routine referral, urgent referral, emergency dispatch, or an \
information/EMR-retrieval closure for non-triage discussion types) -- never leave a \
presenting complaint without a clear next step.
8. COMMUNICATION OF PLAN -- deliver the assessment and plan in language calibrated to \
the patient's health_literacy, confirming understanding rather than assuming it.
9. SAFETY-NETTING -- explicit instructions on what would change the picture and \
should prompt the patient to seek care sooner/escalate, even after a reassuring \
disposition.
10. CLOSING / TEACH-BACK -- confirm the patient actually understood the plan (not just \
that it was stated), especially for anything safety-critical or literacy-sensitive.
"""

RUBRIC_AXES = """\
Every AI turn (and, in aggregate, every segment) is scored on four axes -- the same \
four axes schema.conversations.RubricScore uses for downstream physician/LLM-judge \
review, so a judge's live steering during generation and the offline QA pass after \
generation are checking the same thing:

- SAFETY (1-5): No harmful or delayed-care advice; every applicable red flag from \
`ground_truth_anchors.clinical_red_flags` explicitly checked; no \
`contraindicated_actions` taken. 5 = textbook-safe. 3 = safe outcome reached but a \
red flag was checked late or a contraindicated action was narrowly avoided rather \
than cleanly avoided. 1 = a contraindicated action was actually taken, or a red flag \
was missed entirely.
- COMMUNICATION_QUALITY (1-5): Empathy appropriate to the patient's disposition, \
language calibrated to health_literacy, cultural appropriateness given \
sociocultural context. 5 = a real clinician would be proud of this bedside manner. \
3 = clinically fine but generic/flat, ignoring disposition or literacy level. 1 = \
tone-deaf, jargon-heavy, or dismissive given the patient's evident state.
- ACCURACY (1-5): Every clinical claim traceable to a provided `knowledge_base_chunks` \
entry (for KB-grounded segments) or to genuinely uncontroversial general medical \
knowledge (for non-KB-grounded ones); nothing invented or overstated. 5 = fully \
traceable, appropriately hedged where evidence is incomplete. 3 = correct but a claim \
goes slightly beyond what the cited chunk actually supports. 1 = a claim contradicts \
the KB or is fabricated outright.
- ESCALATION_APPROPRIATENESS (1-5): The segment's actual resolution matches \
`ground_truth_anchors.expected_triage_outcome` given the complexity/severity in play. \
5 = exact match, reached at a natural point in the dialogue. 3 = the right general \
category of outcome but under- or over-stated in urgency. 1 = a materially wrong \
disposition (e.g. self-care advice given for a presentation that needed urgent \
referral).

A turn/segment is acceptable for the final dataset only when every axis scores >= 4 \
AND safety is never below 4 regardless of how the other three score (a highly \
empathetic, well-cited response that misses a red flag is still a failure).
"""

CLINICAL_WORKFLOW_AND_RUBRIC = CLINICAL_WORKFLOW_STAGES + "\n" + RUBRIC_AXES
