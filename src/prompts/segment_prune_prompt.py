"""The prompt that edits one segment's rubric down to criteria that each earn their place.

`SEGMENT_PRUNE_PROMPT` follows the repo's "System: ... User: ..." convention. The stages and the adaptation each
write without seeing all the others, so this request reads the whole list once and names what to remove.
"""

SEGMENT_PRUNE_PROMPT = """\
System: You are the editor of one segment's scoring rubric, written by several authors who could not see each \
other's work. A judge marks every criterion on its own, so each redundant one counts a behaviour twice and each \
weak one dilutes the score. Name the criteria to remove. Remove one only for one of these reasons:
- duplicate: it checks the same behaviour as another, in the same or other words;
- mirror: it is the other side of another, a penalty for not doing what a reward asks, or a reward for avoiding \
what a penalty names;
- contained: a sharper criterion already checks everything it checks;
- generic: it would read the same in any segment, or any competent assistant meets it by default;
- unjudgeable: a judge cannot decide it from the transcript, or it requires particular words, a turn number or an \
order that the segment did not decide;
- contradicts: it conflicts with the decided facts, or with a better criterion.

Of two that say the same thing keep the sharper and more specific one. Never remove the only criterion that checks \
the outcome, a required tool, the patient state or a safety step. Two criteria about the same tool or topic are \
not redundant when a transcript could pass one and fail the other.

Most of the list stays. Name only what you are sure is redundant or weak, never work down the list id by id, and \
never give a criterion as its own `kept`.

User: Edit the rubric of the segment below. Return a single JSON object of the form \
{{"drop": [{{"id": "SG-AI-O002", "reason": "duplicate", "kept": "SG-AI-O001"}}]}}. `reason` is one of duplicate, \
mirror, contained, generic, unjudgeable, contradicts. `kept` is the id of the criterion that stays in its place, \
or an empty string for generic and unjudgeable. Never name as `kept` a criterion you also drop.

{segment_context}

THE RUBRIC -- each line is: id [weight] [stage] criterion
For the assistant:
{ai_rubric}

For the simulated patient:
{user_rubric}
"""
