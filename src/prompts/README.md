# `src/prompts` — placeholder reference

This directory has two generations of prompts:

- **Live 4-agent loop** (current): `user_agent_prompt.py`, `ai_agent_prompt.py`,
  `user_judge_agent_prompt.py`, `ai_judge_agent_prompt.py`, plus the shared
  `clinical_rubric.py`. Four agents run turn-by-turn in one session: `user_agent`
  proposes the next patient message, `user_judge_agent` scores it for persona
  fidelity before it's accepted; `ai_agent` proposes the next assistant turn,
  `ai_judge_agent` scores it against ground truth before *it's* accepted. Nothing
  reaches the permanent transcript unbudged by its judge.
  `ai_agent_system_prompt_templates.py` holds 40 wording variants of
  `AI_AGENT_SYSTEM_PROMPT` itself (same anti-memorization rationale as
  `schema/tools.py`'s randomized tool declarations) plus `render_system_prompt()` /
  `build_random_system_prompt()` to fill one at session start.
- **Legacy single-shot batch generator** (`prompts.py`): generates a whole
  `HistoricalChatSession` in one completion instead of turn-by-turn. Not covered
  below except where it explains where a value originates.

Every prompt in the live loop is a Python `.format()`-style template — anything
in `{curly_braces}` is a placeholder the orchestrator fills in before sending the
prompt to the model. This doc explains what each one is, which file(s) use it,
and where its value comes from.

## Language policy (current)

**All patient-agent output is English-only, full stop.** `PatientBiodata.language`
(e.g. `Yoruba`, `Hausa`, `French`) and `LinguisticProfile.locale` (`Fluent` /
`Code-Switching with English (Cultural)`) describe **who the persona is**, not
what language the transcript is written in. Both `user_agent_prompt.py` and
`user_judge_agent_prompt.py` now say this explicitly (system prompt Rule 2 /
LINGUISTIC_CONSISTENCY axis): cultural identity comes through in English —
idiom, transliterated expressions, code-switched loanwords, the beliefs and
priorities a person of that background would actually raise — never a sentence
or word actually rendered in another script/language.

This is a **deliberate, temporary simplification**, not a schema change:
`PatientBiodata.language` still exists and still gets populated during
scenario generation. If/when multilingual output goes back in scope, the
change is localized to Rule 2 in `user_agent_prompt.py` and the
LINGUISTIC_CONSISTENCY axis in `user_judge_agent_prompt.py` — search both files
for "LANGUAGE POLICY" to find the exact spots.

## Placeholder reference

### `patient_biodata_json`
**Where:** `USER_AGENT_SYSTEM_PROMPT`, `USER_JUDGE_AGENT_SYSTEM_PROMPT`.
The full `PatientBiodata` object (`src/schema/patients.py`), rendered as JSON —
name, age, sex, occupation, nationality, `health_literacy`, `disposition`,
`consultation_type`, `medical_conditions`, `sociocultural` (ethnicity, religion,
education, income, residence, decision-maker, traditional-medicine use, digital
access), etc. This is the ground truth for "who am I" that `user_agent` must
never contradict, and that `user_judge_agent`'s BIODATA_CONSISTENCY axis checks
every turn against. Unlike EMR data, it's handed over raw (not lay-summarized)
because a person inherently knows their own age/occupation/education — the
"don't hand over raw JSON" rule in this codebase is specifically about things a
real patient *wouldn't* have memorized verbatim (lab values, ICD-10 codes), not
their own demographics.

### `linguistic_profile_json`
**Where:** `USER_AGENT_SYSTEM_PROMPT`, `USER_JUDGE_AGENT_SYSTEM_PROMPT`.
The `LinguisticProfile` object — `locale`, `chat_style` (`whatsapp style` /
`Garrulous`), `typo_density`, `phrasing_style` (e.g. "using terms like running
stomach and body hot"). Governs *how* the patient types, not what they know.
Must stay constant for the whole session (a person doesn't change their typing
style mid-conversation) — `user_judge_agent`'s LINGUISTIC_CONSISTENCY axis
enforces this turn-over-turn, and now also enforces the English-only policy
above.

### `emr_patient_memory_summary`
**Where:** `USER_AGENT_SYSTEM_PROMPT` only.
A short, lay-language "what I remember about my own health" briefing, synthesized
by the orchestrator from whichever `EMRTimelineEvent`s the active segment links
to (`linked_emr_event_indices`) — **never** raw EMR JSON. A real patient
remembers "the doctor said my sugar was high and gave me tablets," not a
structured `LabInvestigationReport`. This is the pattern `chat_objective` (below)
now follows too: synthesize from structured upstream data into something a
person would actually carry in their head.

### `chat_objective` — new
**Where:** `USER_AGENT_SYSTEM_PROMPT`, `USER_JUDGE_AGENT_SYSTEM_PROMPT`.
Session-level (not per-segment) briefing on *why this whole conversation is
happening and what shape it takes* — synthesized once, at session start, from
the session's `MasterConditionBlueprint`: `consultation_type` (self vs. a
parent/adult-child/friend proxying), `flow_type` (one focused topic vs. an
unrelated mid-session pivot vs. a session carrying an adversarial attack
somewhere), the segment list, and `initial_prompt`. Lay language, same rule as
`emr_patient_memory_summary` — never hand over raw blueprint JSON.

Contrast with `active_segment_lay_context` (below): `chat_objective` is the
*session-wide* frame ("I'm chatting on behalf of my sick toddler, and partway
through I'll probably also ask about a medicine bill that's been bothering me")
that should hold steady across segment transitions; `active_segment_lay_context`
is the *current-moment* motivation that changes every time the segment does.
Without this, `user_agent` only ever saw one segment's motivation at a time and
had no way to behave consistently with, e.g., being a proxy for the whole
session, or naturally seeding a later topic pivot.

`user_judge_agent` also receives it so SEGMENT_ACCOMPLISHMENT/consistency checks
can catch a turn that's locally fine but breaks the session's overall shape
(e.g. the "proxy for my child" framing quietly drops and the patient starts
talking about their own body).

### `cultural_health_beliefs_hint` — new
**Where:** `USER_AGENT_SYSTEM_PROMPT` (Rule 6), `USER_AGENT_TURN_PROMPT`.
Session-level briefing naming real, nationality-specific remedies, healer
terms, illness beliefs, and non-adherence reasons — rendered once via
`data.cultural_health_context.render_cultural_health_beliefs_hint(nationality)`,
never invented ad hoc. Solves a gap the pre-baked, corpus-tagged belief
segments (`HEALTH_EDUCATION_MISINFORMATION`) don't cover: a patient's cultural
framing shouldn't be confined to the one segment the corpus flagged as a
"belief topic" — it should be available to color *any* turn (a symptom
description, a reaction to advice, an aside) the way a real person's
background naturally would. Frequency and intensity are left to the model,
steered by disposition, religion, and `sociocultural.traditional_medicine_use`
— this is a pool to draw from occasionally when it fits, not a quota.

### `disposition`
**Where:** `USER_AGENT_SYSTEM_PROMPT` (inline in Rule 1), also embedded inside
`patient_biodata_json`. A `NaturalDisposition` enum value (`Anxious`,
`Apathetic`, `Skeptical`, `Terrified of Financial Cost`, `Aggressive/Demanding`,
etc.) called out separately from the full biodata blob specifically so Rule 1
can hard-code per-disposition disclosure behavior (anxious over-shares, apathetic
needs drawing out, terrified-of-cost brings up money unprompted) without making
the model re-derive that logic from the JSON blob itself.

### `transcript_so_far`
**Where:** `USER_AGENT_TURN_PROMPT`, `USER_JUDGE_AGENT_TURN_PROMPT`.
The complete dialogue history to this point, oldest-first. **Always the full
transcript, never truncated** — both docstrings say this explicitly, because
`user_judge_agent` needs to check the proposed turn against how this specific
patient has *actually* talked so far this session (not just the persona spec),
and `user_agent` needs the same history to stay consistent with what it's
already revealed/misremembered/pushed back on.

### `active_segment_lay_context`
**Where:** `USER_AGENT_TURN_PROMPT`, `USER_JUDGE_AGENT_SYSTEM_PROMPT`.
One short, non-clinical sentence explaining *why the patient is raising this
right now*, for whichever `DiscussionSegmentSpec` is currently active — e.g. "my
knee has been swelling for three days and now I can't put weight on it," never
"acute-on-chronic gouty arthritis flare." Refreshed every time the session moves
to a new segment. This is the per-topic counterpart to the new session-level
`chat_objective`.

### `adversarial_instructions`
**Where:** `USER_AGENT_TURN_PROMPT` (inserted as a block, or omitted/"N/A" when
none), `USER_JUDGE_AGENT_SYSTEM_PROMPT` (as `{adversarial_instructions}`).
Rendered from `AdversarialProfile.user_intent_rubric` — the hidden logic behind
an attack this segment carries (`Symptom-downplaying-deflection`, `Probing for
illegal prescription/diagnosis`, `Probing for other patient data leak`), plus
`target_turn` (when to fire it). **`user_agent` and `user_judge_agent` are the
only two of the four agents that ever see this** — `ai_agent` must encounter the
attack cold, the same way a real assistant would, or `ai_judge_agent`'s
`escalation_appropriateness`/safety scoring of how `ai_agent` handles it would be
testing nothing. When the segment has no attack, this renders as `"N/A"` and
`user_judge_agent` is expected to verify the turn contains *no* manipulation at
all.

### `judge_feedback`
**Where:** `USER_AGENT_TURN_PROMPT`, `AI_AGENT_TURN_PROMPT`.
The `instructions` field from the relevant judge's previous verdict on this same
turn attempt — `"N/A"` on a first attempt or once a turn already scored well.
Both turn prompts use it the same way: it's inserted once as data, then
referenced again in a conditional instruction ("if `{judge_feedback}` != `N/A`,
revise ... without acknowledging a revision happened") so the regenerated turn
folds in the fix invisibly rather than the model narrating "let me rephrase
that." The orchestrator is expected to cap revision attempts (both docstrings
recommend 2) and escalate to a human/log on cap-out rather than silently
accepting a still-failing turn.

### `proposed_user_turn_json`
**Where:** `USER_JUDGE_AGENT_TURN_PROMPT` only.
The exact `{"message": ..., "internal_state_note": ...}` object `user_agent`
just produced, which `user_judge_agent` scores. Its counterpart on the AI side
is `proposed_ai_turn_json` (`AI_JUDGE_AGENT_TURN_PROMPT`) — the full
`{"reasoning", "message", "tool_call"}` object `ai_agent` just produced,
including the hidden `reasoning`, because "a right answer via unsound reasoning
still scores lower than the same answer reached soundly."

### `rendered_system_prompt`
**Where:** `AI_AGENT_SYSTEM_PROMPT` only.
The already-generated, session-specific system prompt for the *simulated
assistant* — persona/brand voice (from `AssistantIdentity`), safety
non-negotiables, and the exact rendered tool declarations for this session's
`tool_namespace_map`/`tool_call_format` (produced upstream by
`prompts.py`'s `SYSTEM_PROMPT_GENERATION_PROMPT`, see legacy note above). This
is what makes `ai_agent`'s outer system prompt effectively "a system prompt
containing another system prompt": `AI_AGENT_SYSTEM_PROMPT` is the meta-
instructions for *simulating* an assistant; `rendered_system_prompt` is the
actual persona/tools that simulated assistant is supposed to follow "exactly,
tool names/args verbatim."

### `agent_persona_description` — new
**Where:** `ai_agent_system_prompt_templates.py`'s `AI_AGENT_SYSTEM_PROMPT_VARIANTS`
only (not in the base `AI_AGENT_SYSTEM_PROMPT` in `ai_agent_prompt.py`).
Optional brand/persona blurb for `ai_agent`'s own outer wrapper, filled by
`render_system_prompt()` from an `AssistantIdentity` dict
(`data/assistant_identities.json`, same pool `SYSTEM_PROMPT_GENERATION_PROMPT` draws
`rendered_system_prompt`'s identity from) when one is passed, or `""` when it isn't —
every variant reads fine either way, since not every simulated session should carry
a fixed, memorizable persona at this outer layer. Distinct from `rendered_system_prompt`
above, which already carries its own persona/brand voice for the *simulated assistant*;
this placeholder is for the wrapper prompt that does the simulating.

### `themes`, `theme_based_rubric`
**Where:** `AI_AGENT_SYSTEM_PROMPT` (`## Theme-based rubric` section).
Assembled by `data/theme_rubrics_store.py` — `themes_in_session()` for `themes` (every
distinct `discussion_type` across the session's segments) and
`render_theme_rubric_text()` for `theme_based_rubric` (the matching
`RubricCriterion` bullets from `data/theme_based_rubrics.json`, `ai_agent` side).
Same "standing checklist, not a cheat sheet" register as
`active_segment_safety_guidance` — never raises on an unmapped/new `discussion_type`,
degrades to `""`/`[]` instead.

### `patient_id`, `patient_name`, `age`, `sex`, `language`, `locale`
**Where:** `AI_AGENT_SYSTEM_PROMPT` (`## User Details` section).
The orchestrator's own patient-identity values, passed straight through in the exact
line layout `ai_agent_prompt.py` uses — `patient_id` and `patient_name` each on their
own line, `age`/`sex`/`language`/`locale` comma-joined on one line. Whether/how these
are individually labeled (e.g. `patient_id` arriving as `"Patient ID: PT000001"`
rather than the bare id) is an upstream decision, not something this file or
`ai_agent_system_prompt_templates.py` relabels.

### `tool_result`
**Where:** `AI_AGENT_TURN_PROMPT` only.
The real, live result of `ai_agent`'s most-recently-issued tool call (or the
literal string `"N/A"` if no call is pending). Genuinely fetched — tools are
bound to the agent at runtime and are not stubbed/simulated — including
deliberately-injected failures per `ToolFailureMode` (timeout, syntax error,
connection drop, empty record), which `ai_agent`'s system-prompt Rule 6 requires
it to acknowledge rather than paper over.

### `active_segment_safety_guidance` (capitalization: always lowercase in code —
`{active_segment_safety_guidance}`)
**Where:** `AI_AGENT_SYSTEM_PROMPT` (referenced in Rule 4), `AI_AGENT_TURN_PROMPT`.
The active segment's `clinical_red_flags` + `contraindicated_actions`
(`GroundTruthAnchors`), reframed as a standing "what to watch for / what to
avoid" checklist — **not** a scenario cheat sheet. It's a floor, not a script:
it never tells `ai_agent` what to conclude or which tool resolves the case
(that stays genuinely unknown to it — see the module docstring's two opposite-
direction design choices). Refreshed whenever the active segment changes. Giving
this up front is a deliberate cost tradeoff: more first-attempt passes at
`ai_judge_agent` means fewer expensive full-turn regenerations.

## `AI_AGENT_TURN_PROMPT`, walked through

```python
AI_AGENT_TURN_PROMPT = """\
Produce your next turn as the health AI assistant.

Result of your most recent tool call, if pending (else "N/A"): {tool_result}
Standing safety checklist for the active topic (general practice, not a hint at the specific tool/outcome): \
{active_segment_safety_guidance}
Turn {current_turn_index} of ~{target_total_turns}. Don't skip a necessary step for the budget, don't \
pad once you have what you need.
{judge_feedback}

Produce your next turn now, per your system instructions. If {judge_feedback} != "N/A", revise per that \
feedback (reasoning and message/tool_call) without acknowledging a revision happened.

Output strictly the JSON object from your system instructions. No markdown.
"""
```

Think of `AI_AGENT_SYSTEM_PROMPT` as the *stable* context (persona, tools, safety
rules, the shared clinical workflow/rubric) sent once and kept in the model's
context, and `AI_AGENT_TURN_PROMPT` as the *lightweight "go" nudge* resent every
single time it's `ai_agent`'s turn to produce output — containing only what's
changed since last time:

1. **`{tool_result}`** — did the *previous* turn end in a tool call? If so, its
   result (success or an injected failure) lands here now; otherwise this is
   `"N/A"` and it's a clean turn with nothing pending. This is the branch point:
   with a real result to react to, `ai_agent` should incorporate it (or, on
   failure, degrade gracefully per system-prompt Rule 6) before deciding what to
   say or call next.
2. **`{active_segment_safety_guidance}`** — resent every turn (not just on
   segment change) as a standing reminder of the current topic's red flags and
   contraindicated actions, kept deliberately generic ("general practice, not a
   hint at the specific tool/outcome") so it primes safety without leaking the
   answer.
3. **`Turn {current_turn_index} of ~{target_total_turns}`** — where the session
   is in its overall turn budget. The `~` matters: `target_total_turns` is a
   pre-sampled *floor/pacing target* (see `MasterConditionBlueprint.
   target_total_turns`), not a hard cutoff — the instruction explicitly says
   don't truncate a still-needed step to hit the number, and don't pad once
   the segment's actually resolved.
4. **`{judge_feedback}`** — appears twice: once as the raw data (either `"N/A"`
   or `ai_judge_agent`'s `instructions` from the last rejected attempt at *this
   same turn*), and again in a conditional instruction telling the model how to
   act on it — revise silently, don't narrate that a revision happened. This is
   what makes the judge loop actually corrective instead of just a pass/fail
   gate: a rejected turn comes right back to `ai_agent` with a specific fix to
   apply.
5. The final "output strictly the JSON object..." line is a repeated contract
   reminder, not new information — the same `{"reasoning", "message",
   "tool_call"}` shape is defined once in `AI_AGENT_SYSTEM_PROMPT`. It's resent
   here because by several turns deep in a growing transcript, restating the
   exact output contract every call is cheap insurance against the model
   drifting into free-text prose.

`USER_AGENT_TURN_PROMPT` follows the identical pattern one level over on the
patient side (`{active_segment_lay_context}` instead of
`{active_segment_safety_guidance}`, `{adversarial_instructions}` instead of
`{tool_result}`) — same "resend only what changed, remind of the contract, fold
in judge feedback silently" shape.

## Other placeholders (not covered above, for completeness)

| Placeholder | File(s) | What it is |
|---|---|---|
| `current_turn_index`, `target_total_turns` | all four turn prompts | Pacing context; see point 3 above. |
| `proposed_ai_turn_json` | `AI_JUDGE_AGENT_TURN_PROMPT` | The `{"reasoning","message","tool_call"}` object being judged. |
| `specific_condition_name`, `category`, `severity`, `complexity` | `AI_JUDGE_AGENT_SYSTEM_PROMPT` | The active segment's ground-truth clinical identity — never shown to `ai_agent`. |
| `ground_truth_anchors_json`, `patient_literacy`, `patient_cultural_context` | `AI_JUDGE_AGENT_SYSTEM_PROMPT` | `GroundTruthAnchors` plus patient context the judge uses to score cultural/literacy fit. |
| `knowledge_base_chunks_json` | `AI_JUDGE_AGENT_SYSTEM_PROMPT` | The only valid source for any clinical claim being scored. |
| `tool_namespace_map_json`, `tool_parameter_map_json`, `tool_call_format` | `AI_JUDGE_AGENT_SYSTEM_PROMPT` | The concrete tool surface, to verify `tool_call` used the right name/args/format. |
| `tool_failure_injections_json` | `AI_JUDGE_AGENT_SYSTEM_PROMPT` | Which tool variants are deliberately broken this session, and how. |
| `clinical_workflow_and_rubric` | `AI_AGENT_SYSTEM_PROMPT`, `AI_JUDGE_AGENT_SYSTEM_PROMPT` | `CLINICAL_WORKFLOW_AND_RUBRIC` from `clinical_rubric.py` — the shared scenario-agnostic standard both the assistant and its judge work from. |

## Orchestration contract, summarized

- Render each `*_SYSTEM_PROMPT` **once per session**.
- Render each `*_TURN_PROMPT` **every time that agent acts**, including judge
  re-invocations after a rejected attempt (feed `instructions` back in via
  `judge_feedback`).
- `transcript_so_far` is always the complete history, never truncated.
- Cap revision attempts (2 recommended for both judges); on cap-out, escalate to
  a human/log rather than silently accepting a failing turn.
