"""
Learns what each chat topic is, in coding terms, from every link the corpus already makes.

A segment names its topic the way a patient would -- "Typhoid fever", "Chronic leg ulcer care in an
older adult" -- and the visit it links names a diagnosis the way a clerk would, with an ICD-10 code
beside it. Asking whether the two describe the same problem by comparing their words does not work
in either direction: "Medication side-effect reporting" and "Adverse drug reaction" share no word
and are the same thing, while "Severe Asthma Exacerbation" and "Hypovolaemic shock from severe
dehydration" share "severe" and are nothing like each other.

What does work is the corpus's own agreement. A topic used thirty times is linked to the codes that
belong to it thirty times over, so the codes it is paired with repeatedly are the codes it means,
and a code it is paired with once is the outlier. That is learned here rather than written down,
because a hand-kept table of five hundred topics would be wrong the first time a topic was added.

Three things are learned for each topic: the codes the corpus accepts for it, the body of medicine
its codes sit in, and nothing else. A topic linked fewer than five times is not judged at all --
there is no agreement to read -- and saying so is the point of `is_judged`.

Usage:
    from sampling.what_a_chat_topic_is_coded_as import learned_from, is_judged, is_nowhere_near
"""

import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Set, Tuple

# Which body of medicine an ICD-10 code belongs to. The letter is the chapter, except that D is
# split between the neoplasms and the blood, and the external-cause letters say the same thing
# about a patient as the injury letters do.
THE_CHAPTER_A_LETTER_OPENS = {
    "A": "infection", "B": "infection", "C": "neoplasm", "E": "endocrine", "F": "mental",
    "G": "nervous", "H": "eye or ear", "I": "circulatory", "J": "respiratory", "K": "digestive",
    "L": "skin", "M": "musculoskeletal", "N": "genitourinary", "O": "pregnancy",
    "P": "perinatal", "Q": "congenital", "R": "symptom", "S": "injury", "T": "injury",
    "V": "injury", "W": "injury", "X": "injury", "Y": "injury", "Z": "health status",
    "U": "special",
}
A_NEOPLASM_CODE_IS_UNDER = 50
# A chapter that says nothing about which problem a visit was for. A symptom is what a patient
# arrives with and a health status is a circumstance, so either may sit beside anything.
SAYS_NOTHING_ABOUT_THE_PROBLEM = frozenset({"symptom", "health status", "special", "congenital"})
# Where one body of medicine is routinely the cause or the consequence of another, so a topic in
# the one may properly cite a visit coded in the other.
ONE_FOLLOWS_THE_OTHER = frozenset(frozenset(pair) for pair in (
    ("infection", "pregnancy"), ("neoplasm", "infection"), ("respiratory", "perinatal"),
    ("infection", "perinatal"), ("injury", "nervous"), ("injury", "genitourinary"),
    ("injury", "musculoskeletal"), ("endocrine", "genitourinary"), ("endocrine", "circulatory"),
    ("endocrine", "nervous"), ("endocrine", "infection"), ("circulatory", "genitourinary"),
    ("circulatory", "nervous"), ("circulatory", "respiratory"), ("blood", "infection"),
    ("blood", "neoplasm"), ("eye or ear", "respiratory"), ("mental", "nervous"),
    ("digestive", "infection"), ("digestive", "neoplasm"), ("respiratory", "infection"),
    ("genitourinary", "infection"),
))
# Words that qualify a diagnosis without naming one, on top of the clinical filler the viewer
# already discounts. Sharing one of these says nothing about whether two names mean the same
# problem, and sharing "severe" was enough to pass an asthma topic off against a hypovolaemic shock.
SAYS_NOTHING = frozenset((
    "severe", "severely", "mild", "mildly", "moderate", "complicated", "uncomplicated",
    "suspected", "probable", "possible", "recurrent", "stable", "related", "triage", "screening",
    "evaluation", "assessment", "initial", "encounter", "under", "from", "left", "right",
    "bilateral", "unilateral", "known", "early", "late", "life", "threatening", "secondary",
    "primary", "first", "episode", "exacerbation", "attack", "crisis", "advice", "counselling",
    "counseling", "support", "plan", "program", "programme", "prevention", "adult", "child",
    "paediatric", "pediatric", "elderly", "older", "young", "female", "male", "remission",
    "complications", "without", "flare", "care", "management", "control", "stage",
))
# The clinical filler the viewer discounts too, repeated here because this module may not import it.
SAYS_LITTLE = frozenset((
    "acute", "chronic", "condition", "disease", "disorder", "follow", "general", "infection",
    "management", "new", "other", "pain", "presentation", "query", "review", "routine",
    "syndrome", "type", "unspecified",
))
A_SIGNIFICANT_WORD = re.compile(r"[a-z]{4,}")
# How often a topic has to be linked before its pairings mean anything, and how often a code has
# to recur before it counts as one the corpus accepts for that topic.
A_TOPIC_IS_JUDGED_AFTER_LINKS = 5
A_CODE_IS_ACCEPTED_AFTER_LINKS = 2
# And in what share of the topic's links. A count alone is not enough, because a visit is coded
# for everything the patient carries: every diabetic's visit codes their kidneys and their liver
# too, so counting pairings made "Type 2 Diabetes Mellitus" accept thirteen codes including
# hepatitis B and atrial fibrillation -- and a diabetes link was then moved onto a kidney visit
# for being nearer. A code that defines a topic is on most of its visits, not two of them.
A_CODE_IS_ACCEPTED_IN_SHARE = 0.25
# How settled a topic's body of medicine has to be before a departure from it counts.
A_CHAPTER_IS_SETTLED_AT = 0.6
A_CODE_IS_WRITTEN_IN = 3


class Learned(NamedTuple):
    """What the corpus's own links say each topic means.

    Attributes:
        codes: The ICD-10 codes, shortened to the category, that the corpus accepts for each topic.
        chapter: The body of medicine each topic keeps to.
    """

    codes: Dict[str, Set[str]]
    chapter: Dict[str, str]


def as_a_topic_is_keyed(named: str) -> str:
    """One topic name reduced to what makes two of them the same topic.

    Args:
        named: The topic as a segment names it.

    Returns:
        The key.
    """
    return re.sub(r"[^a-z0-9]+", " ", str(named).lower()).strip()


def words_of(text: str) -> Set[str]:
    """The words in a name that say which problem it is.

    Args:
        text: A topic name or a diagnosis name.

    Returns:
        The significant words, qualifiers and clinical filler left out.
    """
    return {word for word in A_SIGNIFICANT_WORD.findall(str(text).lower())
            if word not in SAYS_NOTHING and word not in SAYS_LITTLE}


def words_loosely_of(text: str) -> Set[str]:
    """The words in a name that say which problem it is, reading as loosely as the viewer does.

    `words_of` discards the qualifiers too, which is right for deciding that two names describe
    different problems and wrong for deciding that a record holds nothing about a problem at all.
    The looser reading is what keeps a segment from being left to stand alone beside a visit that
    does record its problem.

    Args:
        text: A topic name or a diagnosis name.

    Returns:
        The significant words, only the clinical filler left out.
    """
    return {word for word in A_SIGNIFICANT_WORD.findall(str(text).lower())
            if word not in SAYS_LITTLE}


def the_chapter_of(code: str) -> str:
    """Which body of medicine one ICD-10 code belongs to.

    Args:
        code: The code, in full or shortened.

    Returns:
        The chapter's name, or the empty string where the code says nothing.
    """
    code = str(code or "").strip().upper()
    if not code:
        return ""
    if code[:1] == "D":
        return ("neoplasm" if code[1:3].isdigit() and int(code[1:3]) < A_NEOPLASM_CODE_IS_UNDER
                else "blood")
    return THE_CHAPTER_A_LETTER_OPENS.get(code[:1], "")


def diagnoses_of(encounter: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What one visit was coded for."""
    return (encounter.get("metadata") or {}).get("diagnoses") or []


def the_codes_on(encounter: Dict[str, Any]) -> Set[str]:
    """Every ICD-10 category one visit was coded in.

    Args:
        encounter: The visit.

    Returns:
        The codes, shortened to the three characters that name the category.
    """
    return {str(named.get("icd10_code") or "")[:A_CODE_IS_WRITTEN_IN].upper()
            for named in diagnoses_of(encounter) if named.get("icd10_code")}


def what_it_was_for(encounter: Dict[str, Any]) -> str:
    """Everything one visit was coded for, written out.

    Args:
        encounter: The visit.

    Returns:
        The diagnosis names, joined.
    """
    return " | ".join(str(named.get("name") or "") for named in diagnoses_of(encounter))


def learned_from(corpus: Iterable[Tuple[Dict[str, Any], Dict[str, Any]]]) -> Learned:
    """Read every link the corpus makes and learn what each topic is coded as.

    Args:
        corpus: One (conversations, visits) pair per cohort, both keyed by record number.

    Returns:
        What the links say each topic means.
    """
    codes: Dict[str, Counter] = defaultdict(Counter)
    chapters: Dict[str, Counter] = defaultdict(Counter)
    for seeds, emr in corpus:
        for mrn, record in seeds.items():
            held = {(e.get("metadata") or {}).get("event_index"): e for e in emr.get(mrn) or []}
            for segment in _every_segment(record):
                topic = as_a_topic_is_keyed(segment.get("specific_condition_name") or "")
                for index in segment.get("linked_emr_event_indices") or []:
                    if topic and (cited := held.get(index)) is not None:
                        on_it = the_codes_on(cited)
                        codes[topic].update(on_it)
                        chapters[topic].update(c for code in on_it if (c := the_chapter_of(code)))
    return Learned(_the_codes_accepted(codes), _the_chapter_settled(chapters))


def _every_segment(record: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    """Every segment in one patient's conversations."""
    return (segment for session in record.get("sessions") or []
            for segment in session.get("segments") or [])


def _the_codes_accepted(codes: Dict[str, Counter]) -> Dict[str, Set[str]]:
    """Which of a topic's codes recur often enough to be codes the corpus accepts for it."""
    accepted = {}
    for topic, counts in codes.items():
        linked = sum(counts.values())
        if linked < A_TOPIC_IS_JUDGED_AFTER_LINKS:
            continue
        most = max(counts.values())
        accepted[topic] = {code for code, seen in counts.items()
                           if seen >= A_CODE_IS_ACCEPTED_AFTER_LINKS
                           and seen >= A_CODE_IS_ACCEPTED_IN_SHARE * most}
    return accepted


def _the_chapter_settled(chapters: Dict[str, Counter]) -> Dict[str, str]:
    """Which body of medicine a topic keeps to, where it keeps to one at all."""
    settled = {}
    for topic, counts in chapters.items():
        total = sum(counts.values())
        chapter, seen = counts.most_common(1)[0]
        if total >= A_TOPIC_IS_JUDGED_AFTER_LINKS and seen / total >= A_CHAPTER_IS_SETTLED_AT:
            settled[topic] = chapter
    return settled


def is_coded(topic: str, learned: Learned) -> bool:
    """Whether the corpus links this topic often enough to say which codes belong to it.

    This is all that is needed to ask whether a visit fits a topic. Asking whether a visit is
    nowhere near one needs the body of medicine as well, which `is_judged` is for.

    Args:
        topic: The topic, keyed.
        learned: What the corpus's links say.

    Returns:
        Whether the topic's codes are known.
    """
    return bool(learned.codes.get(topic))


def is_judged(topic: str, learned: Learned) -> bool:
    """Whether enough is known about this topic to call one of its links wrong.

    Args:
        topic: The topic, keyed.
        learned: What the corpus's links say.

    Returns:
        Whether both the topic's codes and its body of medicine are known.
    """
    return is_coded(topic, learned) and bool(learned.chapter.get(topic))


def fits(topic: str, encounter: Dict[str, Any], learned: Learned) -> bool:
    """Whether a visit is one the corpus would code this topic as.

    Args:
        topic: The topic, keyed.
        encounter: The visit.
        learned: What the corpus's links say.

    Returns:
        Whether the visit carries a code this topic is linked to elsewhere.
    """
    return bool(the_codes_on(encounter) & learned.codes.get(topic, frozenset()))


def is_nowhere_near(named: str, encounter: Dict[str, Any], learned: Learned) -> bool:
    """Whether a link joins a topic to a visit that has nothing to do with it.

    All three readings have to disagree. The code must be one the corpus never pairs with this
    topic, the two names must share no word that says which problem it is, and the bodies of
    medicine must be unrelated. Any one of them alone is wrong often enough to break good links:
    the codes disagree between a gastric and a duodenal ulcer, the words disagree between a
    medication side-effect and an adverse drug reaction, and the chapters disagree between a
    neonatal pneumonia and a pneumonia.

    Args:
        named: The topic as the segment names it.
        encounter: The visit it links.
        learned: What the corpus's links say.

    Returns:
        Whether the link is wrong.
    """
    topic = as_a_topic_is_keyed(named)
    if not is_judged(topic, learned) or fits(topic, encounter, learned):
        return False
    if words_of(named) & words_of(what_it_was_for(encounter)):
        return False
    home = learned.chapter[topic]
    # A comorbidity coded alongside what the visit was for is not what the visit was for, so a
    # health status riding along cannot be what makes the link sound.
    theirs = {c for code in the_codes_on(encounter)
              if (c := the_chapter_of(code))} - SAYS_NOTHING_ABOUT_THE_PROBLEM
    if home in SAYS_NOTHING_ABOUT_THE_PROBLEM or not theirs:
        return False
    return not any(frozenset((home, chapter)) in ONE_FOLLOWS_THE_OTHER for chapter in theirs)
