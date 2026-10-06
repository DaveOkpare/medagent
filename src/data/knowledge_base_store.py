"""
Reads the fetched guideline pages, and finds the passages that answer a question.

The pages are stored once by `jobs/knowledge_base/run.py` and read here. Search is a word-overlap
score over each passage's heading and text, which is not an embedding and does not pretend to be:
this service has no vector index yet, and a ranking a reader can reproduce by eye is the right thing
to ship until it does. When the index arrives, this is where it plugs in -- the passages already
carry stable ids to embed against.

What the pages say is somebody else's text. It is quoted and cited, never obeyed.
"""

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

KNOWLEDGE_BASE = Path(__file__).resolve().parent / "knowledge_base.json"
# Words too common to tell one passage from another.
TOO_COMMON = frozenset({"the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "for", "with",
                        "on", "that", "this", "it", "as", "be", "by", "from", "at", "can", "may",
                        "has", "have", "was", "were", "not", "but", "if", "they", "their", "which",
                        "who", "what", "when", "how", "all", "more", "than", "also"})
# A word, or a bare numeral. The numeral matters: without it "type 2 diabetes" and "type 1
# diabetes" are the same question, and the answer to one is not the answer to the other.
A_WORD = re.compile(r"[a-z][a-z0-9'-]{2,}|\b\d{1,3}\b")
# A section under one of these headings is the page's apparatus, not its guidance: a contents list
# matches every query that mentions what the page is about, and answers none of them.
NOT_GUIDANCE = re.compile(r"^(?:references?|in this page|contents|further reading|bibliograph|"
                          r"disclaimer|related links?|see also|acknowledge?ments?|author|citation|"
                          r"footnotes?|about (?:us|this)|navigation|media contacts?)\b", re.I)
# What a page is about counts for more than what it mentions in passing. A passage inside a page
# titled "Influenza (seasonal)" answers a question about influenza; a sentence naming influenza
# inside a page about lupus does not, and without this they score the same.
THE_TITLE_IS_WORTH = 6.0
THE_HEADING_IS_WORTH = 3.0
# How much of a passage to quote back. Enough to answer from, short enough to put several in context.
A_QUOTE_IS_AT_MOST = 900


@lru_cache(maxsize=1)
def the_knowledge_base() -> Dict[str, Any]:
    """Everything fetched, read once."""
    if not KNOWLEDGE_BASE.exists():
        return {"documents": [], "failures": []}
    return json.loads(KNOWLEDGE_BASE.read_text(encoding="utf-8"))


def _words(text: str) -> List[str]:
    """The words of a passage worth matching on."""
    return [word for word in A_WORD.findall(text.lower()) if word not in TOO_COMMON]


@lru_cache(maxsize=1)
def _passages() -> List[Dict[str, Any]]:
    """Every section of every page, with the words it can be found by."""
    held = []
    for document in the_knowledge_base().get("documents") or []:
        for section in document.get("sections") or []:
            heading = section.get("heading") or ""
            if NOT_GUIDANCE.match(heading.strip()):
                continue
            written = f"{heading} {section.get('text') or ''}"
            held.append({"section_id": section["section_id"], "document_id": document["document_id"],
                         "title": document.get("title"), "url": document["url"],
                         "source": document.get("source"), "categories": document.get("categories") or [],
                         "heading": section.get("heading"), "text": section.get("text") or "",
                         "counted": Counter(_words(written)),
                         "in_the_title": set(_words(str(document.get("title") or ""))),
                         "in_the_heading": set(_words(heading))})
    return held


@lru_cache(maxsize=1)
def _how_rare_each_word_is() -> Dict[str, float]:
    """How much each word narrows the field, so a common one counts for less."""
    passages = _passages()
    seen = Counter(word for passage in passages for word in passage["counted"])
    return {word: math.log(1 + len(passages) / held) for word, held in seen.items()}


def search(query: str, category: Optional[str] = None, limit: int = 5) -> List[Dict[str, Any]]:
    """The passages that best answer a question.

    Args:
        query: What is being asked, in words.
        category: Narrow to one clinical category the listing names, where that is known.
        limit: How many passages to return.

    Returns:
        The best passages, each with where it came from, so it can be cited.
    """
    asked = Counter(_words(query))
    if not asked:
        return []
    rarity = _how_rare_each_word_is()
    scored = []
    for passage in _passages():
        if category and category not in passage["categories"]:
            continue
        score = sum(rarity.get(word, 0.0) * min(count, passage["counted"][word])
                    for word, count in asked.items() if word in passage["counted"])
        score += THE_TITLE_IS_WORTH * sum(rarity.get(word, 0.0) for word in asked
                                          if word in passage["in_the_title"])
        score += THE_HEADING_IS_WORTH * sum(rarity.get(word, 0.0) for word in asked
                                            if word in passage["in_the_heading"])
        if score > 0:
            scored.append((score, passage))
    scored.sort(key=lambda found: -found[0])
    return [{"section_id": passage["section_id"], "title": passage["title"],
             "heading": passage["heading"], "url": passage["url"], "source": passage["source"],
             "categories": passage["categories"], "score": round(score, 2),
             "quote": passage["text"][:A_QUOTE_IS_AT_MOST]}
            for score, passage in scored[:limit]]
