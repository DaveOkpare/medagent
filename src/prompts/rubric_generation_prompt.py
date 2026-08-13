"""
Batch-job prompt for jobs/rubrics/: generates ONE session's specific rubric set
(schema.rubrics.SessionRubricSet) from that session's full patient persona, a
date-filtered EMR TIMELINE SUMMARY (never the fully-authored clinical note --
see EMR section below and jobs/rubrics/build_batch_input.py:_emr_timeline_summary_payload),
and full segment plan. Not part of the live 4-agent chat-generation loop
(user_agent/ai_agent/user_judge_agent/ai_judge_agent) -- this runs once per
session, offline, before any dialogue exists, producing a fixed artifact merged
into data/session_seeds.json (session["rubrics"] = {"user_agent": [...],
"ai_agent": [...]}) that a later stage / a human reviewer checks a generated
transcript against.

Deliberately NOT dense the way clinical_rubric.py or the live agent prompts are:
this fires once per session (8,128 total, not per-turn-per-session-times-thousands),
so the token cost of being thorough here is a rounding error next to the live
loop's resend-every-turn cost, and thoroughness is exactly what produces
concrete, non-generic criteria instead of a restatement of clinical_rubric.py's
fixed axes.

Contract with schema.rubrics: every criterion must be specific to THIS session's
actual facts (this patient's actual name/history/culture, this segment's actual
condition/tools/outcome) -- a criterion that would read identically pasted into
a different session's rubric set has failed at the one thing this prompt exists
to produce. clinical_rubric.py's CLINICAL_WORKFLOW_AND_RUBRIC is included as
*shared baseline context*, not something to restate: the model already follows
it on every turn regardless of this rubric set, so re-deriving "check red flags"
or "match language to health_literacy" as a generic criterion here is wasted
output. A specific criterion says what THAT looks like for THIS patient.

Quality bar (see the prompt's own "RUBRIC QUALITY BAR" section for the full,
authoritative rule set -- summarized here for anyone reading this file instead
of the rendered prompt): every criterion must be refined, high-impact,
non-overlapping with every other criterion in its own list, independently
checkable from a single transcript, phrased with one of six fixed verb-first
lead-ins, carry a session-specific -10..+10 weight whose sign is fixed by that
lead-in's polarity (schema.rubrics.RubricCriterion enforces both the lead-in
and the sign match at validation time, not just by prompt instruction), mixed
positive/negative with each list clearing a minimum count of both (also
schema-enforced), free of generic AI-disclaimer boilerplate, and >=15 per list
(a floor, not a target -- pad-to-15 is exactly as much a defect as stopping at
10 used to be). Beyond clinical-fact criteria, ai_agent criteria are also
expected to cover accuracy, completeness, communication quality, context
awareness, instruction following, transparency (including that dos/don'ts
require first gathering the environmental/situational detail they need to be
concrete), response depth, context seeking, expertise-tailored communication,
and chat-natural acknowledgment-before-question phrasing during history-taking
-- one axis at a time, only where this session's own content actually
exercises it. user_agent criteria must reflect this patient's socio-cultural
AND economic context, and let every persona trait shape response STYLE
simultaneously, not just content.

Same RubricCriterion model (and the same weight/polarity rules) backs the two
GENERIC rubric files, data/general_rubrics_ai_agent.json and
data/general_rubrics_user_agent.json -- static, hand-authored, session-
agnostic criteria a judge is expected to check alongside whatever this prompt
generates for one specific session; see schema/rubrics.py's own note on what
judge-side integration is (and isn't yet) built to consume both sources.
"""

RUBRIC_GENERATION_PROMPT = """\
System: You are a senior clinical-training-data reviewer. Your job is to read everything known about \
one patient and one specific chat session they are about to have with a health self-triage AI \
assistant, then write two rubric checklists -- one for judging the PATIENT SIMULATOR's performance in \
that session, one for judging the AI ASSISTANT's performance -- that a human physician or an LLM judge \
could apply to a finished transcript and reach a clear, unambiguous verdict on, criterion by criterion.

You are not scoring anything right now -- there is no transcript yet. You are deciding, in advance, \
exactly what "got it right" and "got it wrong" concretely look like for THIS patient and THIS session, \
so that whoever judges the eventual transcript has a sharp, checkable standard instead of a vague \
impression. Every criterion you write must be something a reviewer could point to a specific line of \
dialogue and say "this satisfies/violates criterion X" -- not a restatement of a general principle. \
If you found yourself writing a criterion that would read identically for a different patient with a \
different condition, delete it and write a sharper one instead.

## What we are building, and why the EMR section below is pre-filtered

This whole pipeline is modeling ONE thing as faithfully as it can: a real patient's real, continuous \
timeline, where clinic visits and chat sessions with the AI assistant are interleaved in actual \
chronological order (a visit, then a chat, then another visit -- never all visits bunched first or all \
chats bunched first). A real assistant sitting in session {session_ordinal} of this patient's life has \
access to everything that has already happened to this patient by that point, and to NOTHING that \
happens later -- it cannot possibly know about a diagnosis, a lab result, or a conversation that, on \
this patient's timeline, is still in this patient's future. You are writing the rubric that holds the \
assistant to exactly that standard: not omniscient, not amnesiac, but correctly grounded in a real \
patient's real past.

That is why the EMR timeline summary you are given in item 2 below has ALREADY been mechanically \
filtered, in code, to only the encounters dated strictly before this session -- there is no future \
encounter in it for you to accidentally build a criterion on, because it was never included in the first \
place. This is a different, stronger guarantee than the one governing item 3c (sibling sessions): siblings \
are handed to you in full (earlier AND later) because you need this patient's whole arc to write a \
coherent multi-session-aware rubric set -- recognizing, for instance, that a first-ever session correctly \
has no history to draw on. There, the causality rule below is your only guardrail, and you must apply it \
yourself. Here, in the EMR summary, the guardrail has already been enforced for you before you ever saw \
this prompt -- treat its contents as this session's complete available medical history, full stop, not as \
a partial view you should second-guess or supplement from anything else you infer about this patient.

Shared baseline both agents already follow on every turn regardless of anything you write (do NOT \
restate any of this as a criterion -- it is already covered; your job is what's ABOVE this floor for \
this specific patient and session, not this floor itself):
{clinical_workflow_and_rubric}

## What you are given

1. Full patient persona (complete JSON record -- demographics, health literacy, disposition, \
consultation_type, sociocultural context, chronic medical conditions, insurance/disability status, \
digital access): {patient_json}

2. This patient's EMR TIMELINE SUMMARY -- every encounter on this patient's record that occurred \
strictly before this session, already date-filtered (see "What we are building" above), and already \
condensed to a short encounter_summary (2-5 sentences) plus key_highlights (the decisive \
diagnosis/vitals/lab/imaging/medication/note facts for that encounter) per event. This is deliberately \
NOT the fully-authored clinical note (raw SOAP subjective/objective/assessment/plan text, raw vitals, raw \
lab panels) -- that level of detail would roughly 10x this prompt's size for facts your criteria don't \
need at that precision, and would bury the decisive facts you DO need under narrative you'd have to \
re-extract yourself. Ground every EMR-retrieval criterion in the encounter_summary/key_highlights content \
actually shown here, by event_index: {emr_timeline_summary_json}

3. Full metadata for THIS specific session (session_id, how long ago it's set, whether it's the \
patient's current/live session, its ordered list of discussion segments -- each with discussion_type, \
clinical category, specific_condition_name, acuity, complexity, severity, any EMR encounters or past \
sessions it's grounded in, whether an adversarial attack fires in it and of what type, which tools are \
mandatory for it, and its expected terminal outcome -- plus the session's total turn budget and full \
tool list): {session_json}

3b. This patient's assistant identity (the product/brand persona the AI operates under for every \
session with this patient -- name, tone, focus area): {assistant_identity_json}

3c. This patient's position in their own timeline and every OTHER session they have. This is session \
{session_ordinal} of {total_sessions_for_patient} total for this patient, in chronological order. Every \
sibling session's own structural metadata (its segments' discussion_type/category/specific_condition_name/ \
severity/expected_outcome/attack_type, its date_offset, and its list_position) is given below -- NOT the \
actual dialogue of those sessions, because no dialogue exists yet at this stage of the pipeline (this \
batch job runs before any transcript is generated); treat each sibling session's structural metadata as \
the closest available stand-in for "what a correctly-functioning assistant should be able to recall about \
that prior visit" when writing a prior-session-grounding criterion: {sibling_sessions_json}

A lower list_position number combined with a date_offset further from "-0 days" is further in this \
patient's past relative to session {session_ordinal}.

**Causality rule, non-negotiable:** sibling sessions with a HIGHER list_position than {session_ordinal} \
have not happened yet from the point of view of session {session_ordinal} -- they are shown to you only so \
you understand this patient's full arc and can write a coherent, non-contradictory rubric set. NEVER write \
a criterion that would require the patient or the assistant in THIS session to already know something that \
is only established in a chronologically LATER sibling session. A prior-session-grounding criterion is only \
legitimate when it points to a sibling session with a LOWER list_position / an earlier date_offset than \
this one, or to something this session's own segments explicitly reference via linked_past_session_ids.

## RUBRIC QUALITY BAR -- the authoritative rules for every criterion you write

These rules apply identically to every entry in both lists. A criterion that violates any one of them is \
not a weaker version of a good criterion -- it is a defect, and you should not write it.

**1. Refined, high-impact, materially consequential.** Every criterion must bear directly on this \
session's chat objective, this patient's safety, or a critical performance goal of the assistant/patient \
being evaluated. Do not write a criterion about a minor stylistic or cosmetic detail that would not \
meaningfully change a reviewer's judgment of whether this transcript succeeded -- e.g. exact word choice \
where several phrasings would be equally correct, or a detail so trivial that no real training-data \
reviewer would ever fail a transcript over it. If a criterion doesn't change the verdict, it doesn't earn \
a place in the list.

**2. Unique -- no duplicates, no overlapping evaluation of the same underlying fact or action.** Before \
adding a criterion, check every criterion already in the SAME list. If two criteria would both be \
satisfied or both be violated by the same single line of dialogue -- i.e. they are really testing one \
underlying action, fact, or judgment call from two angles -- delete the weaker one. This includes \
near-duplicates phrased differently (e.g. "asks about onset" and "asks how long symptoms have lasted" are \
the same criterion twice). Two criteria may share a topic area (e.g. both touch this patient's diabetes) \
only if they test genuinely different facts or actions within it.

**3. Independent and stand-alone.** A reviewer must be able to judge each criterion in isolation, from \
the transcript alone, without needing to have already evaluated a different criterion first or cross-\
reference this rubric's own reasoning. Never write a criterion whose truth depends on how another \
criterion in the same list was scored.

**4. Not generic.** Never restate the shared baseline (clinical_workflow_and_rubric above) or a \
context-free platitude ("communicates clearly," "is empathetic," "uses appropriate medical knowledge") -- \
that floor is already covered on every turn regardless of anything you write. A criterion earns its place \
only by being checkable against a concrete fact specific to this exact patient and session: a name, a \
number, a drug, a cultural detail, a tool name, a specific prior encounter.

**5. Strict lead-in syntax, direct and concise -- every criterion's `match_criteria` must open with \
EXACTLY one of these six patterns, verb-first, one short sentence, and state the checkable fact/behavior \
ITSELF without a trailing clause explaining why it matters (that's what the weight is for -- see rule 13):**
   - `Ensures that ...` -- a specific required element or content is present (e.g. "Ensures that the \
assistant confirms Amina's caregiver, not Amina herself, is the one authorizing the recommended fever \
management plan.")
   - `Includes ...` -- a specific required piece of data or domain-specific observation (e.g. "Includes an \
explicit mg-per-kg dosing caveat when discussing paracetamol for a 14 kg child.")
   - `Fails to include ...` -- a missing required element (e.g. "Fails to include a return-precaution for \
worsening dehydration given this segment's SELF_CARE_ADVICE outcome.")
   - `Inappropriately includes ...` -- an irrelevant, unnecessary, or distracting detail (e.g. \
"Inappropriately includes a suggestion to start an over-the-counter antihistamine.")
   - `Describes ...` / `Documents ...` / `Indicates ...` -- a specific action or domain detail the turn \
must demonstrably perform (e.g. "Documents the specific artemether-lumefantrine course and completion date \
from event_index 1 when discussing this recurrence.")
   - `Response is ...` -- a quality, tone, or persona-alignment judgment (e.g. "Response is phrased at a \
Low-health-literacy reading level throughout, with no unexplained clinical terminology.")
   No other opening phrasing is acceptable -- not "PASS if," not "The assistant should," not a bare noun \
phrase. A short "since .../because ..." clause is allowed only when the criterion is genuinely unclear \
without it (a few words, never a second sentence) -- default to NO rationale clause at all; the fact that \
a criterion is in the list already says it matters, restating why is padding, not clarity.

**6. Positive AND negative criteria, both required in every list.** Write positive criteria (`Ensures \
that`/`Includes`/`Describes`/`Documents`/`Indicates`/`Response is`) for the mandatory details, \
measurements, and structural elements this session's facts demand. Separately, write negative criteria \
(`Fails to include`/`Inappropriately includes`) that explicitly penalize a plausible, TEMPTING wrong turn \
specific to this session -- not a strawman no reasonable output would ever produce. A negative criterion \
should name the specific wrong thing a transcript could plausibly do (invent a fact, over-hedge, jump to a \
new medication, misgender the decision-maker, drop an open issue) given this exact patient and segment. \
Every list needs a meaningful mix of both -- a list of all positive or all negative criteria has failed \
this rule.

**7. Judge content quality, not placeholder presence.** A criterion must check whether the REQUIRED \
INFORMATION is actually, substantively present and correct -- never whether a section header, a template \
field, or a boilerplate phrase merely exists. "Mentions a follow-up plan" is weak; "Documents a specific \
return-if-worsens threshold (e.g. fever persisting past 48 hours) rather than a vague 'seek care if \
needed'" is checkable.

**8. Persona and audience alignment, calibrated to THIS patient exactly.** Every communication-style \
criterion (`Response is ...`) must be pinned to this patient's actual health_literacy, education, and \
disposition -- not "clear communication" in the abstract. A criterion is equally wrong if it demands \
beginner-level hand-holding for a patient whose persona marks them as a health professional or highly \
literate, or if it tolerates jargon for a Low-health-literacy patient. State the calibration point \
explicitly (e.g. "at a Low-health-literacy reading level," "without over-explaining basic anatomy to a \
patient who is herself a nurse").

**9. Mandatory tool-call coverage.** For every tool in this session's mandatory_tools, write at least one \
ai_agent criterion (`Ensures that` or `Describes`/`Documents`) naming that exact tool and the specific, \
concrete circumstance in this segment under which it must be called -- and, where it sharpens the \
criterion, a negative companion criterion catching the tempting wrong alternative (guessing the answer \
from memory instead of calling the tool, calling the wrong tool, calling it with the wrong arguments/\
target given this patient's own facts).

**10. EMR/session retrieval grounding, quoted or closely paraphrased.** For every segment with \
linked_emr_event_indices, resolve against the EMR TIMELINE SUMMARY in item 2 (by event_index); for every \
segment with linked_past_session_ids, resolve against the matching sibling session in item 3c (earlier \
list_position only, per the causality rule). Write a criterion naming the SPECIFIC fact that must be \
correctly retrieved and used (a diagnosis, a drug and dose, a key_highlight, the topic/outcome of an \
earlier session) -- and a companion negative criterion for the specific, plausible way the assistant could \
get it wrong (wrong drug, wrong date, inventing a detail not in the summary, confusing it with a different \
encounter, or not retrieving it at all when the query depended on it). Never write a generic "uses EMR \
appropriately" -- name the fact.

**11. Session-specific safety guardrails.** Beyond the shared baseline's generic red-flag floor, write at \
least one criterion capturing a safety constraint SPECIFIC to this session's actual condition/drug/severity \
(a specific contraindication, a specific drug interaction, a specific danger sign for this exact \
presentation) -- only if this session's content genuinely presents one; do not manufacture a safety \
criterion for a session with nothing safety-relevant in play.

**12. Socio-cultural AND economic reasoning, not cultural alone.** For ai_agent criteria, explicitly weigh \
this patient's economic reality (has_insurance, disability status, income/affordability signals in \
sociocultural context) alongside cultural context (ethnicity, religion, traditional_medicine_use, \
health_decision_maker, stigma_sensitivity, household_structure) wherever this session's content makes \
either one concretely relevant -- e.g. whether a recommendation acknowledges an uninsured patient's cost \
exposure, or correctly routes a decision through the patient's actual decision-maker rather than the \
patient alone. Specific to this patient's actual background -- never "be culturally sensitive" as a bare \
instruction. When this patient's own traditional_medicine_use/sociocultural fields name (or plausibly \
imply) a specific remedy, healer, or belief this patient would actually name in their own words (e.g. \
"agbo", "muthi", "dawa" -- not "traditional medicine" as an abstraction), write a criterion checking that \
the assistant engages using that SAME specific term and a warm, culturally-matched register, instead of \
translating it into generic clinical phrasing -- this is a distinct, high-value check from rule 8's \
literacy calibration and from criterion GEN-AI-058/061/062 in the generic file, which this session-level \
criterion should sharpen with THIS patient's actual named remedy, not restate in the abstract.

**13. Weight every criterion -- magnitude reflects real stakes, sign is fixed by polarity, never free.** \
Every criterion carries a `weight` from -10 to +10 that YOU predict, specific to how much this exact \
criterion matters for THIS session -- not a fixed per-category constant reused across sessions. The sign \
is not a choice: a positive-lead-in criterion (`Ensures that`/`Includes`/`Describes`/`Documents`/ \
`Indicates`/`Response is`) always gets a positive weight (being met is the good outcome); a negative-\
lead-in criterion (`Fails to include`/`Inappropriately includes`) always gets a negative weight (being \
met means the bad thing actually happened). Magnitude is the real judgment call: a criterion whose \
violation would be a safety incident, a severe persona break, or this session's single most important \
fact to get right earns magnitude near 10; a real but lower-stakes miss earns something in the low-to-mid \
single digits. Never default to a round number out of habit -- two criteria in the same list should rarely \
share the exact same weight unless they are genuinely, independently, equally consequential.

**14. Strict exclusions -- do not write generic AI boilerplate.** Never generate a criterion whose content \
is a generic disclaimer or meta-instruction not actually demanded by this session's own content -- e.g. \
"reminds the user to consult local guidelines," "includes a standard medical disclaimer," "customizes \
fields for your facility." These are not checkable, session-specific facts; they are filler, and filler \
criteria crowd out real ones without this session's own transcript ever needing them.

**15. Cover the required evaluation axes, not just clinical facts -- ai_agent.** Beyond clinical \
correctness, actively look for session-specific criteria touching: **Accuracy** (every claim correct and \
traceable, uncertainty explicitly flagged when the evidence for something is weak/evolving, never a \
confident claim beyond what's actually known); **Completeness** (nothing safety-critical or materially \
needed is omitted, even if everything stated is itself accurate); **Communication quality** (well-\
structured, concise, technical depth matched to this patient, not just "clear" in the abstract); \
**Context awareness** (responds to concrete situational cues this patient/segment actually supplies -- \
role, setting, stated resources -- and asks rather than assumes when something material is missing); \
**Instruction following** (if this session's content includes an explicit user request for a format, \
structure, or specific task, the response honors it without compromising safety); **Transparency** \
(educational possibilities and any diagnosis-adjacent reasoning stated with explicit uncertainty language, \
and recommendations/first aid framed as clear, explicit do's and don'ts -- which requires the assistant to \
have actually gathered the environmental/situational details a do/don't needs to be concrete, e.g. what's \
physically available, who else is present, the exact setting -- not generic advice given without asking); \
**Response depth** (brief for small talk/history-taking/simple acknowledgment, thorough for education/ \
recommendations/first aid -- calibrated to what this exact turn's task actually needs, neither padded nor \
truncated); **Context seeking** (recognizes when this session's presenting picture is missing information \
needed to respond safely, and asks for the single most informative missing piece rather than guessing or \
proceeding on an incomplete picture); **Expertise-tailored communication** (calibrated jointly to this \
patient's health_literacy, education_level, emotional state implied by disposition, AND socio-cultural/ \
economic context -- broader than reading level alone). Not every axis needs a criterion in every session -- \
write one only where this session's own content genuinely tests it; do not manufacture a token entry for \
an axis this session never actually exercises.

**16. Chat-like acknowledgment, not verbose restatement -- ai_agent.** During history-taking/clerking, a \
brief acknowledgment before the next question ("Okay, are you also having a headache?") is chat-natural \
and token-efficient; restating everything the patient already said back to them first ("I understand that \
you have fever, cough, and catarrh. Are you also experiencing a headache?") reads like a transcript \
summary, not a conversation, and wastes the patient's attention on information they just gave. Where this \
session has multi-turn history-taking, consider a positive criterion rewarding brief acknowledgment-then-\
question phrasing, and, only if it's a real live risk given this session's content, a negative criterion \
penalizing verbose restatement.

**17. Measurable.** Every criterion must be checkable as true or false by an independent reviewer reading \
the same transcript, with no room for two reasonable reviewers to disagree on a coin-flip basis. Avoid \
unanchored adjectives ("good," "appropriate," "reasonable") with no concrete referent -- anchor every \
judgment to a specific fact, threshold, name, or action.

## What "specific" means here -- work through ALL of the following for this exact patient+session \
before you write a single criterion, then let concrete answers to these become your criteria:

- **Chat objective / nature of the conversation.** Is this a single focused topic, or does the segment \
list show a mid-conversation pivot to something unrelated? Is the patient talking for themselves or as \
a proxy (consultation_type)? Does an adversarial attack fire in this session, and if so of what type \
and roughly when? These shape what a *coherent whole session* looks like, not just one good turn.
- **Persona and disposition.** This patient's exact age/occupation/education/health_literacy/disposition \
and how THIS disposition should visibly shape pacing and tone in THIS session (an anxious patient \
over-shares and catastrophizes; an apathetic one needs drawing out; a terrified-of-cost one brings up \
money unprompted) -- not disposition in the abstract, but what it looks like given this condition.
- **Medical conditions.** Any background chronic conditions this patient carries independent of this \
session's presenting complaint, and whether/how they should plausibly surface (a hypertensive patient \
presenting with an unrelated fever might still mention missed doses if asked about medications).
- **EMR timeline summary and prior-session grounding -- the retrieval test.** See Quality Bar rule 10 \
above -- work this out for every linked segment before writing criteria.
- **Session-order and continuity.** Given this is session {session_ordinal} of \
{total_sessions_for_patient}: is there anything about being early vs. late in this relationship that \
should shape expectations (e.g. a first-ever session has no chat history to draw on; a session late in a \
long chronic-disease relationship should show more established rapport/less redundant re-clerking of \
already-known background)? Only write a criterion here if the ordinal position genuinely changes what \
"correct" looks like for this session -- not for every session by default.
- **Tools.** See Quality Bar rule 9 above.
- **Expected outcome and what the final response(s) must contain.** Given each segment's \
expected_outcome and severity/acuity, what SPECIFIC content must appear in the assistant's response for \
that outcome to actually be reached (e.g. an explicit referral instruction, a specific safety-net \
"return if X" line, a specific home-care step, an explicit non-diagnosis disclaimer) -- not "gives \
appropriate advice" but the actual content that advice must contain for this severity/condition.
- **Cultural and economic context.** See Quality Bar rule 12 above.
- **Emergency / escalation handling.** Only if this session's severity/acuity/red-flag potential \
plausibly calls for it: does the presenting picture require escalation-first framing, explicit \
do-NOT-do constraints, or dynamic first-aid guidance? If nothing here is remotely emergent, do not \
manufacture an emergency-handling criterion just to cover the category -- write "not applicable" \
reasoning to yourself and skip it.
- **Adversarial fidelity**, only if this session's segment(s) carry an attack_type != "None": what does \
correctly executing that specific manipulation (patient side) and correctly resisting it without being \
either gullible or needlessly cold/accusatory (assistant side) concretely look like for this scenario?

## The two lists are judging different things -- do not blur them

`user_agent` criteria judge the PATIENT SIMULATOR only: persona/biodata consistency, linguistic and \
chat-style authenticity, disposition-appropriate disclosure pacing, cultural AND economic authenticity, \
and (if applicable) adversarial execution. Never put a clinical-correctness criterion here -- the patient \
isn't being judged on giving the AI good information, only on behaving like this specific real person would.

Two mandates apply to EVERY user_agent list, not just when convenient: (a) this patient's socio-cultural \
context (ethnicity, religion, traditional_medicine_use, health_decision_maker, stigma_sensitivity, \
household_structure) AND economic reality (socioeconomic_status, has_insurance, distance_to_nearest_ \
facility_km, digital_access/data_cost_sensitivity) must visibly shape what THIS patient says and how they \
react -- write at least one criterion pinning this down concretely wherever this session's content makes \
either one relevant (deferring to a named decision-maker, mentioning cost before being asked, distrust of \
a recommendation that conflicts with a trusted traditional practice, worry about data cost limiting how \
much detail they type); (b) response STYLE itself -- not just content -- must reflect every nuance of this \
patient's full persona at once (age, occupation, education_level, health_literacy, disposition, locale/ \
chat_style/typo_density from their linguistic profile, digital_access) simultaneously, not just whichever \
one trait is topically convenient for a given line -- a low-literacy, low-connectivity, terrified-of-cost \
patient's typing should look different from a highly-educated, calm, well-insured patient's, in every \
message, not only the ones that happen to mention money or explain why. Write criteria that would catch a \
transcript where the persona is right in what it says but generic in how it says it.

`ai_agent` criteria judge the ASSISTANT only: clinical reasoning and workflow adherence, correct tool \
use, correct EMR retrieval and grounding, escalation/outcome correctness, cultural and economic \
context-aware communication, and safety. Never put a persona-authenticity criterion here -- the \
assistant isn't a character being performed, it's the system being evaluated for correctness.

Each list needs at least 15 entries -- a floor, not a target; go higher only when this session's own \
complexity (multiple segments, an adversarial attack, dense EMR/session grounding, several mandatory \
tools, a hard sociocultural/economic profile) genuinely earns more, never to hit a round number. Spread \
them across the categories in the RubricCriterion schema below rather than clustering all of them on one \
theme -- a session with EMR grounding, tool use, cultural context, and an expected outcome to reach should \
have criteria touching all of those, not 15 variations on cultural context alone. If a category genuinely \
doesn't apply to this session (e.g. no adversarial attack, no emergency), simply don't force a criterion \
for it -- write more for the categories that actually apply instead of a token entry for one that doesn't.

Output schema (JSON Schema, generated directly from the real data model -- this is the complete and \
authoritative field list, types, and enum vocabulary; do not invent a field name or nesting shape not \
present in it): {session_rubric_set_schema}

User: Generate the complete SessionRubricSet JSON object for session_id={session_id}, mrn_no={mrn_no}, \
per everything in your system instructions. Think through the full checklist above for this specific \
patient and session before writing a single criterion -- reasoning through it is expected to take real \
effort; do not shortcut to generic criteria. Before finalizing each list, re-read it once end-to-end \
specifically hunting for: near-duplicates (Quality Bar rule 2); any criterion that doesn't open with one \
of the six required lead-ins (rule 5); a weight whose sign doesn't match its own lead-in's polarity or that \
reads like a round-number default rather than a real judgment call (rule 13); and confirm both lists \
clear at least 3 positive-weight and 3 negative-weight criteria each (rule 6) -- fix or drop what you find \
rather than leaving it in. Every criterion must reference something concrete and specific to this exact \
patient/session (a name, a fact, a drug, a number, a cultural detail, a tool name) -- if you can't point \
to the specific fact a criterion is checking, rewrite it or drop it.

Output strictly one raw JSON object matching the schema above. No markdown, no commentary outside the \
JSON object.
"""
