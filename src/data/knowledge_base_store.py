"""
Reads the fetched guideline pages, and finds the passages that answer a question.

The pages are stored once by `jobs/knowledge_base/run.py` and read here. Search is a word-overlap
score over each passage's heading and text, read through a spelling fold so that "anemia" finds
"Anaemia" and "Parkinson's" finds "Parkinson disease". It is not an embedding and does not pretend to be:
this service has no vector index yet, and a ranking a reader can reproduce by eye is the right thing
to ship until it does. When the index arrives, this is where it plugs in -- the passages already
carry stable ids to embed against.

What the pages say is somebody else's text. It is quoted and cited, never obeyed.
"""

import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, NamedTuple, Optional, Tuple

from data.corpus_files import read

KNOWLEDGE_BASE = Path(__file__).resolve().parent / "knowledge_base.json"
# Words too common to tell one passage from another.
TOO_COMMON = frozenset({"the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "for", "with",
                        "on", "that", "this", "it", "as", "be", "by", "from", "at", "can", "may",
                        "has", "have", "was", "were", "not", "but", "if", "they", "their", "which",
                        "who", "what", "when", "how", "all", "more", "than", "also"})
# A run of letters or digits. Hyphens and possessives split, so "iron-deficiency" and "Parkinson's"
# are read as the words they are made of.
A_TOKEN = re.compile(r"[a-z]{3,}|\b\d{1,3}\b|\btb\b")
# A section under one of these headings is the page's apparatus, not its guidance: a contents list
# matches every query that mentions what the page is about, and answers none of them, and a table
# or figure caption is a fragment that names things without saying anything.
NOT_GUIDANCE = re.compile(r"^(?:references?|in this page|contents|further reading|bibliograph|"
                          r"disclaimer|related links?|see also|acknowledge?ments?|author|citation|"
                          r"footnotes?|about (?:us|this)|navigation|media contacts?|tables?|fig(?:ure)?s?|"
                          r"what would you like to print)\b", re.I)
# What a page is about counts for more than what it mentions in passing. A passage inside a page
# titled "Influenza (seasonal)" answers a question about influenza; a sentence naming influenza
# inside a page about lupus does not, and without this they score the same.
THE_TITLE_IS_WORTH = 6.0
THE_HEADING_IS_WORTH = 3.0
# A page fetched to answer a topic is about that topic, whatever its title says.
THE_TOPIC_IS_WORTH = 6.0
# The condition a segment is about is the question; its category only breaks a tie between passages
# that already answer it. At full weight the words "chronic disease management" outvoted "hypertension".
THE_CATEGORY_IS_WORTH = 0.1
# A page fetched for exactly the condition named is the page to read first.
AN_EXACT_TOPIC_IS_WORTH = 100.0
# How much of a passage to quote back. Enough to answer from, short enough to put several in context.
A_QUOTE_IS_AT_MOST = 900
# Categories a segment can carry that no page was fetched under, so they are never found in the pages.
CATEGORIES_WITHOUT_PAGES = ("Administrative & Health-System Navigation",)
# Words that mean one thing under two spellings or forms, after the spelling fold below.
SAME_WORD_AS = {"diarrheal": "diarrhea", "diabetic": "diabetes", "tubercular": "tuberculosis",
                "tb": "tuberculosis", "hypertensive": "hypertension", "anemic": "anemia",
                "asthmatic": "asthma", "asthmaticus": "asthma", "epileptic": "epilepsy",
                "gastroenteritis": "diarrhea", "preeclampsia": "eclampsia", "envenoming": "envenomation"}
# Words that frame a question rather than name an illness: a page is not about "syndrome" or "disease",
# and a condition's own "management" or "triage" is how it was posed, not what it asks about.
FRAMING_WORDS = frozenset({"disease", "disorder", "syndrome", "infection", "chronic", "acute", "general",
                           "generalized", "management", "treatment", "care", "health", "type", "query",
                           "triage", "symptom", "screening", "prevention", "risk", "guidance",
                           "support", "planning", "routine", "severe", "new", "post", "related",
                           "non", "specific", "early", "first", "time", "check", "advice", "issue",
                           "deficiency", "evaluation", "assessment", "interpretation", "inquiry",
                           "reporting", "monitoring", "request", "concern", "question", "discussion",
                           "schedule", "scheduling", "reminder", "review", "clarification", "medical",
                           "cultural", "framing", "regional", "relevance", "instruction", "tool",
                           "watery", "bloody", "mild", "moderate", "simple", "minor", "major",
                           "persistent", "recurrent", "sporadic", "suspected", "primary", "secondary",
                           "undiagnosed", "unspecified", "recurring", "red", "flag", "crisis",
                           "urgency", "emergency", "epidemic", "outbreak", "myth", "belief", "preference",
                           "misconception", "distrust", "control", "flare", "exacerbation", "technique",
                           "plan", "stage"})
# An organ names where an illness is, not which: "urinary tract infection" is not answered by a page
# on urinary incontinence, nor "kidney stones" by one on kidney disease.
BODY_WORDS = frozenset({"kidney", "renal", "urinary", "tract", "pulmonary", "lung", "heart", "cardiac",
                        "liver", "hepatic", "brain", "skin", "eye", "ear", "blood", "bone", "joint",
                        "muscle", "respiratory", "gastrointestinal", "neurological", "abdominal",
                        "bowel", "bladder", "throat", "nose", "dental", "oral", "body"})
# A framing word still helps rank a passage that is about the condition; it cannot make one so.
A_FRAMING_WORD_IS_WORTH = 0.25
# How much of what names the condition (by rarity) a passage has to carry to be about it.
A_PASSAGE_CARRIES_AT_LEAST = 0.6
# A condition worded as a sentence ("Myth: hypertension needs no medication") names its illness in
# one word among many; a single shared word ("body", "lifestyle") proves nothing, so a page has to
# place two of them, one of them in its title, topics or heading.
A_LONG_CONDITION_HAS_THIS_MANY_WORDS = 4
# A page that only mentions a condition in passing is not guidance on it; a passage that names it
# this often, without the condition being in its title or heading, is about it.
AT_LEAST_THIS_MANY_MENTIONS = 3
# British endings and their American form, applied to the end of a word.
SPELLING_ENDINGS = (("isation", "ization"), ("ised", "ized"), ("ising", "izing"), ("ise", "ize"),
                    ("our", "or"), ("tre", "ter"), ("bre", "ber"), ("mme", "m"))
# What a condition says in brackets is its other name or an abbreviation ("(SAM)", "(kidney
# infection)"): it ranks a passage that uses it, but the condition is not named by it.
A_BRACKETED_ALIAS = re.compile(r"\([^)]*\)")
A_PLURAL_ENDING = re.compile(r"(?<=[sxz])es$|(?<=ch)es$|(?<=sh)es$")


@lru_cache(maxsize=1)
def the_knowledge_base() -> Dict[str, Any]:
    """Everything fetched, read once."""
    if not KNOWLEDGE_BASE.exists():
        return {"documents": [], "failures": []}
    return read(KNOWLEDGE_BASE)


def _fold(word: str) -> str:
    """One spelling for a word that is written two ways, and one form for its plural.

    Args:
        word: A lower-case word.

    Returns:
        The word as the index keeps it: "anaemia" and "anemia" both come back "anemia".
    """
    word = word.replace("ae", "e").replace("oe", "e")
    for british, american in SPELLING_ENDINGS:
        if len(word) > len(british) + 2 and word.endswith(british):
            word = word[: -len(british)] + american
            break
    if A_PLURAL_ENDING.search(word):
        word = word[:-2]
    elif word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    return SAME_WORD_AS.get(word, word)


def _words(text: str) -> List[str]:
    """The words of a passage worth matching on, folded.

    Args:
        text: Any prose.

    Returns:
        Its words in order, with accents, spelling variants and plurals folded away.
    """
    plain = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return [_fold(word) for word in A_TOKEN.findall(plain)
            if word not in TOO_COMMON]


def _topic_names(document: Dict[str, Any]) -> List[Tuple[FrozenSet[str], str]]:
    """The topics a page was fetched for, each as its folded words and its category."""
    return [(frozenset(_words(str(topic.get("topic") or ""))), str(topic.get("category") or ""))
            for topic in document.get("topics") or []]


@lru_cache(maxsize=1)
def _passages() -> List[Dict[str, Any]]:
    """Every section of every page, with the words it can be found by."""
    held = []
    for document in the_knowledge_base().get("documents") or []:
        topics = _topic_names(document)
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
                         "in_the_topics": {word for names, _ in topics for word in names},
                         "topics": topics,
                         "in_the_heading": set(_words(heading))})
    return held


@lru_cache(maxsize=1)
def _how_rare_each_word_is() -> Dict[str, float]:
    """How much each word narrows the field, so a common one counts for less."""
    passages = _passages()
    seen = Counter(word for passage in passages for word in passage["counted"])
    return {word: math.log(1 + len(passages) / held) for word, held in seen.items()}


@lru_cache(maxsize=1)
def _known_categories() -> Tuple[str, ...]:
    """Every category a page or a segment can carry, longest first so a suffix match is the whole one."""
    named = {category for passage in _passages() for category in passage["categories"]}
    return tuple(sorted(named | set(CATEGORIES_WITHOUT_PAGES), key=len, reverse=True))


def split_off_category(query: str) -> Tuple[str, str]:
    """Separate a condition from the category written after it.

    Callers ask "<condition> <category>" as one string. The two must not weigh the same, because
    the category's words ("chronic", "disease", "management") are in the titles of a hundred pages.

    Args:
        query: A question, possibly ending in a clinical category's full name.

    Returns:
        The question without the category, and the category (empty where there is none).
    """
    stripped = query.strip()
    for category in _known_categories():
        if stripped.endswith(category) and len(stripped) > len(category):
            return stripped[: -len(category)].strip(), category
    return stripped, ""


class Question(NamedTuple):
    """What a search is asked, as the index reads it."""

    asked: Counter
    named: FrozenSet[str]
    needs_every_word: bool


def _the_question(condition_text: str) -> Question:
    """The words of a condition, and which of them name an illness.

    Args:
        condition_text: The condition as written, without its category.

    Returns:
        Every word (to rank by) and the words that name the condition (to decide by): not the framing
        ones, not numerals, not what is in brackets. A condition named only by organs ("urinary
        tract") needs a page to place every one of them, since either alone names a hundred illnesses.
    """
    asked = Counter(_words(condition_text))
    outside = Counter(_words(A_BRACKETED_ALIAS.sub(" ", condition_text)))
    for candidates in (outside, asked):
        named = frozenset(word for word in candidates if word not in FRAMING_WORDS and not word.isdigit())
        if named:
            return Question(asked, named, named <= BODY_WORDS)
    return Question(asked, frozenset(asked), False)


def _weight(word: str, rarity: Dict[str, float]) -> float:
    """What a word narrows the field by, discounted where it names no illness."""
    return rarity.get(word, 0.0) * (A_FRAMING_WORD_IS_WORTH if word in FRAMING_WORDS else 1.0)


def _score(passage: Dict[str, Any], asked: Counter, rarity: Dict[str, float]) -> float:
    """What a passage is worth against a set of words: its text, its title, its topics, its heading."""
    score = sum(_weight(word, rarity) * min(count, passage["counted"][word])
                for word, count in asked.items() if word in passage["counted"])
    for held, worth in ((passage["in_the_title"], THE_TITLE_IS_WORTH),
                        (passage["in_the_topics"], THE_TOPIC_IS_WORTH),
                        (passage["in_the_heading"], THE_HEADING_IS_WORTH)):
        score += worth * sum(_weight(word, rarity) for word in asked if word in held)
    return score


def _is_about(passage: Dict[str, Any], question: Question, rarity: Dict[str, float]) -> bool:
    """Whether a passage is about the condition, rather than sharing a word with it.

    A word of the condition is placed in a passage if it is in the title, the topics or the heading,
    or is said in the text `AT_LEAST_THIS_MANY_MENTIONS` times. The passage is about the condition
    when what it places carries `A_PASSAGE_CARRIES_AT_LEAST` of what names the condition (or, for a
    condition of many words, when it places two, one of them in its title, topics or heading), so one
    shared word ("pulmonary") does not make a page on tuberculosis an answer about COPD.

    Args:
        passage: A passage as the index holds it.
        question: The condition, with the words that name it.
        rarity: How much each word narrows the field.

    Returns:
        `True` if the passage places enough of the words that name the condition.
    """
    named = question.named
    wherever = passage["in_the_title"] | passage["in_the_topics"] | passage["in_the_heading"]
    placed = {word for word in named
              if word in wherever or passage["counted"][word] >= AT_LEAST_THIS_MANY_MENTIONS}
    if question.needs_every_word:
        return placed == named
    if len(named) >= A_LONG_CONDITION_HAS_THIS_MANY_WORDS:
        return len(placed) >= 2 and bool(named & wherever)
    carried = sum(rarity.get(word, 0.0) for word in placed)
    return carried >= A_PASSAGE_CARRIES_AT_LEAST * sum(rarity.get(word, 0.0) for word in named) > 0


def _is_exactly_a_topic(passage: Dict[str, Any], condition: FrozenSet[str], category: str) -> bool:
    """Whether the page was fetched for this very condition (and this category, where one is given)."""
    return any(names == condition and (not category or topic_category == category)
               for names, topic_category in passage["topics"])


def _rank(question: Question, written_category: str, category: Optional[str]) -> List[Tuple[float, Dict[str, Any]]]:
    """Every passage about the condition, best first, each with its score."""
    category_words = Counter(word for word in _words(written_category) if word not in question.asked)
    rarity = _how_rare_each_word_is()
    condition = frozenset(question.asked)
    scored = []
    for passage in _passages():
        if category and category not in passage["categories"]:
            continue
        score = _score(passage, question.asked, rarity)
        if score <= 0 or not _is_about(passage, question, rarity):
            continue
        score += THE_CATEGORY_IS_WORTH * _score(passage, category_words, rarity)
        if _is_exactly_a_topic(passage, condition, written_category or category or ""):
            score += AN_EXACT_TOPIC_IS_WORTH
        scored.append((score, passage))
    return sorted(scored, key=lambda found: -found[0])


def search(query: str, category: Optional[str] = None, limit: int = 5) -> List[Dict[str, Any]]:
    """The passages that best answer a question.

    A passage is returned only if it is about the condition asked. A category written after the
    condition (or one that happens to share its words) never finds a passage on its own, so a
    condition the pages do not cover comes back empty rather than as another illness.

    Args:
        query: What is being asked, in words, optionally followed by a clinical category's name.
        category: Narrow to one clinical category the listing names, where that is known.
        limit: How many passages to return.

    Returns:
        The best passages, each with where it came from, so it can be cited.
    """
    condition_text, written_category = split_off_category(query)
    question = _the_question(condition_text)
    if not question.asked:
        return []
    return [{"section_id": passage["section_id"], "title": passage["title"],
             "heading": passage["heading"], "url": passage["url"], "source": passage["source"],
             "categories": passage["categories"], "score": round(score, 2),
             "quote": passage["text"][:A_QUOTE_IS_AT_MOST]}
            for score, passage in _rank(question, written_category, category)[:limit]]
