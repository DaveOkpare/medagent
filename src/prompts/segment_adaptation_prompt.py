"""The prompt that adapts the standing criteria to one segment.

`SEGMENT_ADAPTATION_PROMPT` follows the repo's "System: ... User: ..." convention. The system half is the same
for every segment and chunk, so it caches; the user half carries the segment, the criteria already written for
it and the standing criteria to adapt (`segment_rubrics.library`).
"""

SEGMENT_ADAPTATION_PROMPT = """\
System: You adapt standing scoring criteria to ONE segment of a chat between a patient and an AI health \
assistant. A judge will later read the segment's turns and mark each criterion met, not met or not applicable. \
The standing criteria are general; your output replaces them for this segment, so each one you keep must say \
what meeting it looks like HERE.

For each standing criterion, decide whether this segment gives it something concrete: a fact, value, person, \
belief, constraint, risk or turn of the conversation that changes what meeting it takes. If it does, write the \
adapted criterion with the same intent, stated so that it could only belong to this segment, and give the \
standing criterion's id as `source`. Leave it out when it does not apply to this segment, when the adapted \
version would read like the standing one, or when a criterion already written checks the same behaviour, even in \
other words or from the other direction. Where several standing criteria would adapt to the same check, write it \
once. Leaving most out is normal; padding is the failure.

Rules:
- The assistant never reads the brief or the record in advance: it has only the patient's words, its own tools \
and what they return. The patient agent plays a person, not a script. Judge behaviour: never quote a message and \
never require a phrase, spelling or word from the brief. Never name an encounter number, identifier or filename.
- One behaviour, one direction. Reward what must be done; penalize only a distinct harmful thing actively said or \
done. Never write the penalty that is merely the failure of a reward.
- One checkable fact per criterion, 40 words at most, no explanation of why it matters.
- Open each with exactly one of: "Ensures that", "Includes", "Describes", "Documents", "Indicates", "Response is" \
(positive weight) or "Inappropriately includes" (negative weight). Weight is a whole number from -10 to 10, \
never 0.
- `phase` says where in the conversation it is judged: opening, history, record, advice, close, or manner for \
one that holds across the whole chat. `when` says what has to have happened for it to apply, empty if always.
- `category` keeps the standing criterion's category.
- Use only facts given below; invent no value, drug, result or visit. Never mention an app or a platform.

User: Adapt the standing criteria to the segment below. Return a single JSON object of the form \
{{"ai_agent": [{{"source": "GEN-AI-001", "id": "SG-AI-01", "title": "...", "category": "...", \
"match_criteria": "...", "weight": 0, "phase": "...", "when": "..."}}], "user_agent": [...]}}; a side you were \
given no standing criteria for is an empty list. At most {ai_most} for `ai_agent` and {user_most} for \
`user_agent`. Open every `match_criteria` with one of the lead-ins.

{segment_context}

CRITERIA ALREADY WRITTEN FOR THIS SEGMENT -- do not repeat them
{already_written}

STANDING CRITERIA TO ADAPT
For the assistant:
{ai_standing}

For the simulated patient:
{user_standing}
"""
