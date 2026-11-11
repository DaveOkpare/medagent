"""Make a rewritten brief hand back the quote the brief it replaces is graded against.

Five thousand two hundred and sixty-five briefs quote an earlier visit's `encounter_summary` word
for word, under one of three openers -- `Back then:`, `what actually happened then:` and
`Context:` -- and `let_a_brief_quote_the_visit_it_cites` keeps that quote equal to the visit the
segment cites. A rewrite that paraphrased the visit instead would not break anything loudly: it
would retire that invariant by construction, and `test_a_brief_quotes_the_visit_it_cites` would
begin failing by design rather than by fault. So the contract is settled before the job runs
rather than discovered after 16,672 briefs come back.

The contract is preservation, not citation, and the corpus decides which. Counted today:

     9,907  cite no visit, and quote nothing
     5,265  cite a visit and quote its recap
     1,500  cite a visit with a recap available, and quote nothing

Requiring a quote wherever a segment cites a visit would therefore impose a rule on 1,500 briefs
that the corpus does not keep. What a rewrite owes is narrower and exact: **the span the brief it
replaces quotes, character for character.** That holds the 5,265 at 5,265, leaves the 1,500 as
free prose, and needs no view of the record -- whether a quote has gone stale against the visit
stays the verifier pass's question, and it requotes from the citation. This pipeline preserves;
that pass corrects.

It also carries the one documented exception for free. EV000102's segment is about obesity, quotes
the obesity admission and cites the routine HIV clinic review beside it, so the pass deliberately
quotes the visit the segment's own topic names. Preserving the span preserves that decision
instead of overruling it.
"""

import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sampling.let_a_brief_quote_the_visit_it_cites import WHERE_A_BRIEF_QUOTES_A_RECAP

# Appended to the brief prompt's system half for this pipeline only, so the shared prompt the
# Doubleword stage also reads is left as it is.
AS_THE_RULE_IS_GIVEN = """

ONE SPAN THAT MUST COME BACK WORD FOR WORD
Some segments arrive with a span marked THE QUOTE THAT MUST COME BACK WORD FOR WORD. Where one is
given, your TRANSITION paragraph must carry it in full and unchanged, inside double quotes,
introduced by exactly one of these three openers:

    Back then: "<the span, word for word>"
    what actually happened then: "<the span, word for word>"
    Context: "<the span, word for word>"

Copy it character for character -- no trimming, no paraphrase, no correcting its wording or
punctuation, nothing added inside the quotation marks, and no quotation mark of your own inside
it. It is a recorded visit that a separate check compares against the record by exact text, so a
paraphrase of it is not a version of it. Write the rest of the brief around the quote. A brief
that does not carry the span back is rejected, and the segment keeps the brief it has.

Where no such span is given, do not invent one: quote nothing under those openers.
"""
# How the span is handed to the model, as the last block of the user message.
AS_THE_QUOTE_IS_HANDED_OVER = """

THE QUOTE THAT MUST COME BACK WORD FOR WORD
{quote}
"""


def every_recap_quoted_in(brief: str) -> List[str]:
    """Every span one brief quotes under one of the three openers.

    Args:
        brief: The brief.

    Returns:
        The quoted spans, in the order the openers are read.
    """
    return [found.group(1) for opener in WHERE_A_BRIEF_QUOTES_A_RECAP
            for found in opener.finditer(brief)]


def the_quote_a_rewrite_owes(brief: str) -> Optional[str]:
    """The span a rewrite of one brief has to hand back.

    Args:
        brief: The brief the rewrite replaces.

    Returns:
        The quoted recap, or `None` where the brief quotes none and so the rewrite owes nothing.
        Where a brief quotes more than one span the longest is owed, because the recap is the
        long one and a brief quoting a patient's phrase as well must not lose the recap to it.
    """
    quoted = every_recap_quoted_in(brief or "")
    return max(quoted, key=len) if quoted else None


def what_the_quote_is_missing(rewritten: str, owed: Optional[str]) -> List[str]:
    """What is wrong with how one rewritten brief carries the span it owes.

    Args:
        rewritten: The rewritten brief.
        owed: The span it has to hand back, or `None` where it owes none.

    Returns:
        One description per rule broken; empty when the span is carried, and empty for a brief
        that owes none, whatever it quotes.
    """
    if owed is None:
        return []
    quoted = every_recap_quoted_in(rewritten)
    if not quoted:
        return ["carries no quote under any of the three openers"]
    if owed in quoted:
        return []
    closest = max(quoted, key=len)
    return [f"quotes something other than the span it owes: {closest[:80]!r}..."]
