"""
The axes along which two conversations about the same condition differ.

Eleven patients with diabetic peripheral neuropathy should not open eleven identical
chats. Biodata already separates them -- a 70-year-old fisherman is not a 34-year-old
teacher -- but the complaint itself still needs to differ: one leads with the burning in
the soles, another with numbness, another with the shocks up the thigh; one noticed it at
night, another when a colleague said something; one has already tried the pharmacy, another
a healer, another nothing at all.

This module supplies those axes. The lead complaint is drawn from the condition's own
authored history (data/encounter_clinical_library.py), so it is always a real feature of
that disease rather than an invented one. Everything else -- when it bites, what made them
ask today, what they already tried, what it is costing them -- is drawn from the patient's
own life: their work, their household, whether they turn to traditional remedies.

Each choice is a stable function of the segment it belongs to, so regenerating a brief
gives the same conversation back rather than a fresh roll of the dice.
"""

import hashlib
import re
from enum import Enum
from typing import Any, Dict, Optional, Sequence, Tuple


def stable_choice(options: Sequence[str], axis: str, *keys: str) -> str:
    """One option, chosen reproducibly for a segment and an axis.

    Args:
        options: The options to choose from.
        axis: Names the axis, so two axes of one segment do not move together.
        keys: Identifies the segment.

    Returns:
        The chosen option.
    """
    digest = hashlib.sha256("|".join((axis, *keys)).encode("utf-8")).hexdigest()
    return options[int(digest[:8], 16) % len(options)]


# ==========================================================================
# THE LEAD COMPLAINT
# ==========================================================================

# Fixed expressions whose "and" does not separate two complaints.
_WELDED_PHRASES = ("pins and needles", "wear and tear", "aches and pains", "up and down",
                   "on and off", "black and white")
# Where the list of complaints ends and the context around them begins.
_CONTEXT_TAIL = re.compile(
    r",?\s+(?:for|over|since|after|following|starting|during|with|on a background of|that|which)\s+"
    r"(?:\{duration\}|a |an |the |regular |previous |known |recent |his |her |their )", re.I)
_SPLIT = re.compile(r",\s*|\s+and\s+")
# Fragments that qualify a complaint rather than being one: durations, contexts, timings.
_NOT_A_COMPLAINT = re.compile(
    r"^(for|over|worse|better|with|without|then|starting|following|after|before|since|last|most|"
    r"taking|now|and|plus|during|on a background|in the|at the|no |a review|a check|followed|"
    r"identified|noticed|witnessed)\b", re.I)
# Words that only describe a complaint, never are one. A history listing "a hot, swollen,
# very painful knee" splits into fragments that read as complaints only from "painful knee" on.
_NEVER_A_COMPLAINT_ALONE = frozenset({
    "hot", "swollen", "painful", "red", "tender", "stiff", "weak", "sore", "dry", "itchy", "raised",
    "abdomen", "neck", "limbs", "legs", "leg", "arms", "arm", "palms", "soles", "lip", "lips", "foot",
    "feet", "hand", "hands", "joint", "joints", "fingers", "toes", "ankles", "knee", "knees", "back",
    "chest", "head", "eye", "eyes", "ear", "ears", "skin", "face", "pins", "needles",
})
_PLACEHOLDER = re.compile(r"\{[a-z_]+\}")
# What is left dangling once the duration placeholder is removed.
_DANGLING_TAIL = re.compile(r"\s+(?:ago|before arrival|beforehand|earlier|witnessed|reported)$", re.I)
_EXTRA_SPACE = re.compile(r"\s{2,}")
_ARTICLES = frozenset({"a", "an", "the"})


def _protect_welded(history: str) -> Tuple[str, Dict[str, str]]:
    protected = {}
    for position, phrase in enumerate(_WELDED_PHRASES):
        if phrase in history:
            token = f"\x00{position}\x00"
            protected[token] = phrase
            history = history.replace(phrase, token)
    return history, protected


def _is_complaint(fragment: str) -> bool:
    """Whether a fragment of an authored history reads as something a patient would complain of."""
    if not fragment or _NOT_A_COMPLAINT.match(fragment):
        return False
    words = [word for word in fragment.lower().split() if word not in _ARTICLES]
    return bool(words) and not (len(words) == 1 and words[0] in _NEVER_A_COMPLAINT_ALONE)


def complaints_in(history: str) -> Tuple[str, ...]:
    """The separate complaints an authored presenting history lists.

    The history's trailing context -- how long it has gone on, what the patient was doing,
    what else they are known to have -- is dropped first, so only the complaints are split.

    Args:
        history: A `ClinicalTemplate.history` string.

    Returns:
        Each complaint as the patient might say it, in the order the history gives them.
    """
    protected_history, protected = _protect_welded(history)
    tail = _CONTEXT_TAIL.search(protected_history)
    if tail:
        protected_history = protected_history[:tail.start()]
    found = []
    for fragment in _SPLIT.split(protected_history):
        for token, phrase in protected.items():
            fragment = fragment.replace(token, phrase)
        fragment = _EXTRA_SPACE.sub(" ", _PLACEHOLDER.sub("", fragment)).strip(" .;,")
        fragment = _DANGLING_TAIL.sub("", fragment).strip(" .;,")
        if _is_complaint(fragment):
            found.append(fragment)
    return tuple(found)


def lead_complaint(history: str, *keys: str) -> Optional[str]:
    """Which part of the presentation this patient mentions first.

    Args:
        history: A `ClinicalTemplate.history` string.
        keys: Identifies the segment.

    Returns:
        One complaint from the history, or `None` when the history lists only one.
    """
    complaints = complaints_in(history)
    return stable_choice(complaints, "lead", *keys) if len(complaints) > 1 else None


# ==========================================================================
# THE PATIENT'S WORKING LIFE
# ==========================================================================

class WorkLife(str, Enum):
    """The kind of day an illness interrupts."""

    SCHOOL = "school"
    FIELD = "farming or fishing"
    MARKET = "trading"
    TRADE = "a manual or skilled trade"
    ROAD = "driving"
    OFFICE = "office or professional work"
    HOME = "running a household"
    RETIRED = "retirement"
    DEPENDENT = "life with a long-term disability"
    INFANT = "early childhood"


_WORK_LIFE_KEYWORDS: Tuple[Tuple[WorkLife, Tuple[str, ...]], ...] = (
    (WorkLife.INFANT, ("infant", "newborn", "toddler", "pre-school", "preschool", "not yet in school")),
    (WorkLife.DEPENDENT, ("not employed due to", "unable to work", "disability", "cared for by family")),
    (WorkLife.RETIRED, ("retired", "no longer working", "pensioner")),
    (WorkLife.SCHOOL, ("pupil", "student", "schoolboy", "schoolgirl", "apprentice")),
    (WorkLife.FIELD, ("farmer", "farm", "fisher", "fishing", "herder", "pastoralist", "miner", "plantation")),
    (WorkLife.MARKET, ("trader", "market", "shop", "vendor", "hawker", "seller", "fishmonger", "kiosk")),
    (WorkLife.ROAD, ("driver", "rider", "okada", "conductor", "courier", "boda")),
    (WorkLife.OFFICE, ("teacher", "nurse", "clerk", "civil servant", "officer", "engineer", "accountant",
                       "pharmacist", "designer", "banker", "secretary", "administrator", "lecturer", "journalist")),
    (WorkLife.HOME, ("housewife", "homemaker", "domestic", "caregiver", "carer", "housekeeper", "unemployed")),
)
_MANUAL_TRADES = ("mechanic", "tailor", "seamstress", "bricklayer", "construction", "carpenter", "welder",
                  "electrician", "plumber", "hairdresser", "barber", "butcher", "baker", "cleaner", "guard",
                  "labourer", "laborer", "porter", "painter", "cobbler", "weaver", "blacksmith")
_SCHOOL_AGE_MAX = 18
_INFANT_AGE_MAX = 5


def work_life_of(occupation: str, age: float) -> WorkLife:
    """The working life a patient's day is built around.

    Args:
        occupation: The patient's stated occupation.
        age: The patient's age in years.

    Returns:
        The matching `WorkLife`.
    """
    text = (occupation or "").lower()
    if age <= _INFANT_AGE_MAX:
        return WorkLife.INFANT
    for work_life, keywords in _WORK_LIFE_KEYWORDS:
        if any(keyword in text for keyword in keywords):
            return work_life
    if any(trade in text for trade in _MANUAL_TRADES):
        return WorkLife.TRADE
    return WorkLife.SCHOOL if age <= _SCHOOL_AGE_MAX else WorkLife.HOME


# ==========================================================================
# WHAT THE ILLNESS COSTS THEM
# ==========================================================================

COST_OF_IT: Dict[WorkLife, Tuple[str, ...]] = {
    WorkLife.SCHOOL: (
        "they have missed school over it and are behind on class work",
        "they can sit through lessons but not games or the walk home",
        "a teacher has already sent a note home about it",
        "they are sleeping through the morning and waking for nothing else",
    ),
    WorkLife.FIELD: (
        "they cannot finish a day's weeding without stopping",
        "the harvest is waiting and nobody else can do the work",
        "they have stopped going out to the field at all this week",
        "carrying water from the borehole is what finally defeated them",
    ),
    WorkLife.MARKET: (
        "they have missed two market days and the stall is losing money",
        "they can open the stall but not lift the goods themselves",
        "a relative has been minding the stall for them",
        "they are still trading through it and refuse to stop",
    ),
    WorkLife.TRADE: (
        "they cannot hold a tool steady long enough to finish a job",
        "they have turned customers away this week",
        "the work is piecework, so a day off is a day unpaid",
        "they are working through it and paying for it every night",
    ),
    WorkLife.ROAD: (
        "they have not taken a long trip since it started",
        "they are worried about what happens if it hits at the wheel",
        "a passenger noticed it before they admitted it themselves",
        "they keep driving because the vehicle is rented by the day",
    ),
    WorkLife.OFFICE: (
        "they have been signing off work early all week",
        "colleagues have started asking whether they are alright",
        "they can work but cannot concentrate through a full day",
        "they have used up the leave they had and are still not right",
    ),
    WorkLife.HOME: (
        "the cooking and washing are piling up on somebody else",
        "someone in the household has had to take over what they normally do",
        "they are managing the house but nothing beyond it",
        "they are still doing everything and hiding how much it costs them",
    ),
    WorkLife.DEPENDENT: (
        "it has made them more dependent than they already were, and they resent that",
        "the person who cares for them noticed the change before they mentioned it",
        "they have stopped the little they were still managing for themselves",
        "getting anywhere means asking somebody else, and that person is busy",
    ),
    WorkLife.RETIRED: (
        "they have stopped walking to church or the mosque",
        "they are staying indoors and their family has noticed",
        "they can no longer manage the stairs at home",
        "they have given up the small work they still did for pocket money",
    ),
    WorkLife.INFANT: (
        "the child is feeding less and sleeping badly",
        "the child is unusually quiet and clinging to the mother",
        "the child is still playing, which is what makes this confusing",
        "the child cries through the night and settles by morning",
    ),
}

# ==========================================================================
# WHEN IT BITES, WHAT PROMPTED THE CHAT, WHAT THEY ALREADY TRIED
# ==========================================================================

WHEN_IT_BITES: Tuple[str, ...] = (
    "it is worst first thing in the morning and eases as the day goes on",
    "it builds through the day and is unbearable by evening",
    "it wakes them in the small hours and they cannot get back to sleep",
    "it comes in episodes with completely well spells in between",
    "it is there constantly and has never fully let up",
    "they are convinced it is tied to meals, whether or not that turns out to fit",
    "they have noticed it comes on with exertion and eases with rest",
    "it is worse in the heat and easier when the weather turns",
    "it started mildly and has stepped up week by week",
    "it was at its worst a few days ago and is now slightly better, which is why they hesitated to ask",
)

WHAT_PROMPTED_TODAY: Tuple[str, ...] = (
    "what brought them here today is that somebody else in the household has started complaining of the same thing",
    "what brought them here today is a relative who kept pushing them to ask",
    "what brought them here today is something they read or heard that frightened them",
    "what brought them here today is that a home remedy has stopped working",
    "what brought them here today is that they have run out of the tablets they were managing on",
    "what brought them here today is a bad night that finally decided it",
    "what brought them here today is nothing new -- they simply had airtime and a quiet moment",
    "what brought them here today is a comment from a colleague or neighbour that stuck with them",
    "what brought them here today is a form, a trip or an event coming up that they need to be well for",
    "what brought them here today is that someone they know was recently diagnosed with something serious",
)

_TRIED_BY_TRADITIONAL_USE: Dict[str, Tuple[str, ...]] = {
    "Primarily relies on traditional/spiritual healers before formal care": (
        "they have already seen a healer about it and are asking here because that did not settle it",
        "they have been taking a prepared herbal mixture for it and will mention it only if asked",
        "prayer and fasting have been the plan so far, and this chat is the first step outside that",
    ),
    "Uses traditional/herbal remedies alongside formal care": (
        "they have been treating it at home with a herbal preparation alongside whatever the clinic last gave them",
        "they tried the home remedy first, then a chemist, and are here because neither worked",
        "they are doing both -- the home remedy and the prescribed tablets -- and have not told anyone",
    ),
}
_TRIED_OTHERWISE: Tuple[str, ...] = (
    "they have bought something over the counter from a chemist for it already",
    "they have been taking leftover tablets from a previous illness",
    "they have done nothing at all about it yet and feel slightly foolish about that",
    "a relative gave them tablets of their own to try",
    "they have been managing it with rest and fluids and nothing else",
)


def already_tried(patient: Dict[str, Any], *keys: str) -> str:
    """What this patient has already done about the problem before reaching the assistant.

    Args:
        patient: One `PatientBiodata` record.
        keys: Identifies the segment.

    Returns:
        One sentence fragment.
    """
    traditional_use = (patient.get("sociocultural") or {}).get("traditional_medicine_use", "")
    options = _TRIED_BY_TRADITIONAL_USE.get(traditional_use, _TRIED_OTHERWISE)
    return stable_choice(options, "tried", *keys)


# ==========================================================================
# HOW THE QUESTION ARRIVES
# ==========================================================================

HOW_THEY_ASK: Tuple[str, ...] = (
    "they open with one blunt line and make the assistant draw the rest out",
    "they open with a wall of background before the actual question appears",
    "they open by asking for a specific thing (a drug, a test, a referral) rather than describing a problem",
    "they open by quoting what somebody else told them and asking whether it is true",
    "they open mid-thought, as though continuing a conversation the assistant was not part of",
    "they open by apologising for bothering the service with something small",
    "they open with the worst-case fear first and the facts afterwards",
    "they open by asking a general question that turns out to be about themselves",
)

WHOSE_VOICE_IS_IN_THE_ROOM: Tuple[str, ...] = (
    "a spouse or elder in the household has an opinion on this and it will surface",
    "something seen on social media or heard on the radio is behind the question",
    "a pharmacist or chemist has already told them something, and it may not be right",
    "another relative with the same diagnosis is their reference point for what should happen",
    "nobody else knows they are asking, and keeping it that way matters to them",
    "an employer, school or church is waiting on an answer from them",
)


# ==========================================================================
# THE NOTE THAT GOES INTO A SEGMENT BRIEF
# ==========================================================================

_PRESENTATION_PREFACE = "Keep this person's version of it their own, not the textbook one:"
_INQUIRY_PREFACE = "Keep this exchange this person's own:"


def _joined(parts: Sequence[str]) -> str:
    return "; ".join(part for part in parts if part)


def presentation_note(patient: Dict[str, Any], history: Optional[str], *keys: str) -> str:
    """How one patient's account of their own complaint differs from everybody else's.

    Args:
        patient: One `PatientBiodata` record.
        history: The condition's authored presenting history, when one exists.
        keys: Identifies the segment.

    Returns:
        A sentence for the segment brief.
    """
    lead = lead_complaint(history, *keys) if history else None
    work_life = work_life_of(patient.get("occupation", ""), float(patient.get("age", 0)))
    parts = [
        f"of everything this condition brings, they lead with {lead} and the rest only comes out when asked" if lead else "",
        stable_choice(WHEN_IT_BITES, "bites", *keys),
        already_tried(patient, *keys),
        stable_choice(COST_OF_IT[work_life], "cost", *keys),
        stable_choice(WHAT_PROMPTED_TODAY, "prompt", *keys),
    ]
    return f"{_PRESENTATION_PREFACE} {_joined(parts)}."


def inquiry_note(patient: Dict[str, Any], *keys: str) -> str:
    """How one patient's way of raising a question differs from everybody else's.

    Args:
        patient: One `PatientBiodata` record.
        keys: Identifies the segment.

    Returns:
        A sentence for the segment brief.
    """
    parts = [
        stable_choice(HOW_THEY_ASK, "ask", *keys),
        stable_choice(WHAT_PROMPTED_TODAY, "prompt", *keys),
        stable_choice(WHOSE_VOICE_IS_IN_THE_ROOM, "voice", *keys),
    ]
    return f"{_INQUIRY_PREFACE} {_joined(parts)}."
