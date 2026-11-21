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
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Sequence, Tuple, Callable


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
# Fragments that qualify a complaint rather than being one: durations, contexts, timings. A
# fragment opening with a bare "on" is one of them -- "on lying down" is when the heartburn comes,
# "on endocrine therapy" is what the patient is taking, and neither is something they complain of.
_NOT_A_COMPLAINT = re.compile(
    r"^(for|over|worse|better|with|without|then|starting|following|after|before|since|last|most|"
    r"taking|now|and|plus|during|on|in the|at the|no |a review|a check|followed|"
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


def is_a_complaint(fragment: str) -> bool:
    """Whether a fragment of an authored history reads as something a patient would complain of.

    Args:
        fragment: One piece of a history, as `complaints_in` splits it.

    Returns:
        `True` if a patient could lead with it, `False` for a duration, a context or a timing.
    """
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
        if is_a_complaint(fragment):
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
    (WorkLife.DEPENDENT, ("not employed", "not currently employed", "unable to work", "disability",
                          "cared for by family")),
    (WorkLife.RETIRED, ("retired", "no longer working", "pensioner")),
    (WorkLife.SCHOOL, ("pupil", "student", "schoolboy", "schoolgirl", "apprentice")),
    (WorkLife.FIELD, ("farmer", "farm", "fisher", "fishing", "herder", "pastoralist", "miner",
                      "plantation")),
    (WorkLife.MARKET, ("trader", "market", "shop", "vendor", "hawker", "seller", "fishmonger", "kiosk",
                       "stall", "trading", "dealer", "boutique", "businessman", "businesswoman",
                       "import-export")),
    (WorkLife.ROAD, ("driver", "rider", "okada", "conductor", "courier", "boda")),
    (WorkLife.OFFICE, ("teacher", "nurse", "clerk", "civil servant", "officer", "official", "engineer",
                       "accountant", "pharmacist", "designer", "banker", "banking", "secretary",
                       "administrator", "administrative", "lecturer", "journalist", "marketing", "manager",
                       "supervisor", "consultant", "analyst", "architect", "lawyer", "developer",
                       "programmer", "technician", "technologist", "teller", "sales", "representative",
                       "coordinator", "principal", "auditor", "economist", "executive", "writer", "broker",
                       "physiotherapist", "assistant", "trainee")),
    (WorkLife.HOME, ("housewife", "homemaker", "domestic", "caregiver", "carer", "housekeeper", "unemployed")),
)
_MANUAL_TRADES = ("mechanic", "tailor", "seamstress", "bricklayer", "construction", "carpenter", "welder",
                  "electrician", "plumber", "hairdresser", "hair stylist", "barber", "butcher", "baker",
                  "caterer", "restaurant", "cleaner", "guard", "labourer", "laborer", "porter", "painter",
                  "cobbler", "weaver", "blacksmith", "dock worker")
_SCHOOL_AGE_MAX = 18
_INFANT_AGE_MAX = 5


# A keyword is read anywhere inside the occupation, which is what lets "fisherman" and
# "shopkeeper" be recognised by "fisher" and "shop". A longer job word can contain a trade word
# without naming that trade: a marketing manager keeps no market stall. Those jobs are listed
# here, and a trade word found only inside one of them does not count as a match.
_ONLY_LOOKS_LIKE_A_TRADE: Tuple[str, ...] = ("marketing",)


def _names_the_work(occupation: str, keyword: str) -> bool:
    """Whether an occupation names this work, rather than merely containing the letters of it.

    Args:
        occupation: The patient's stated occupation, in lower case.
        keyword: One word a working life is recognised by.

    Returns:
        `True` where the occupation uses the keyword outside any job that only looks like it.
    """
    for job in _ONLY_LOOKS_LIKE_A_TRADE:
        if keyword != job and keyword in job:
            occupation = occupation.replace(job, " ")
    return keyword in occupation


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
        if any(_names_the_work(text, keyword) for keyword in keywords):
            return work_life
    if any(_names_the_work(text, trade) for trade in _MANUAL_TRADES):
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

# What a patient who never turns to traditional or complementary medicine cannot have been
# doing: their day is not decided by a home remedy giving out.
_HOME_REMEDY_PROMPT = "what brought them here today is that a home remedy has stopped working"
_NO_TRADITIONAL_MEDICINE = "Does not use traditional or complementary medicine"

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

# What only a particular kind of day produces. Added to the shared pool for a patient whose
# work life is one of these, so two people with the same condition are rarely here for the same
# reason -- and so the reason is one their own week could actually have handed them.
_PROMPTED_BY_WORK_LIFE: Dict[WorkLife, Tuple[str, ...]] = {
    WorkLife.SCHOOL: (
        "what brought them here today is a note sent home from school about it",
        "what brought them here today is that exams start next week and they cannot afford to miss them",
        "what brought them here today is that they were kept out of games and wanted to know why it matters",
    ),
    WorkLife.FIELD: (
        "what brought them here today is that planting cannot wait and they need to know if they can work through it",
        "what brought them here today is a neighbour in the same fields who got worse than this",
        "what brought them here today is that the walk back from the plot took twice as long yesterday",
    ),
    WorkLife.MARKET: (
        "what brought them here today is a market day they cannot afford to miss",
        "what brought them here today is another trader at the stall next to theirs saying it sounded serious",
        "what brought them here today is that they had a quiet hour at the stall for the first time in a week",
    ),
    WorkLife.TRADE: (
        "what brought them here today is that a job they were hired for starts on Monday",
        "what brought them here today is that the tools have started slipping out of their hand",
        "what brought them here today is a workmate who had the same thing and was signed off",
    ),
    WorkLife.ROAD: (
        "what brought them here today is a licence or fitness check coming up",
        "what brought them here today is that it came on while they were driving and frightened them",
        "what brought them here today is a long trip booked for the weekend",
    ),
    WorkLife.OFFICE: (
        "what brought them here today is a workplace medical that flagged something",
        "what brought them here today is that they read about it between meetings and could not let it go",
        "what brought them here today is leave they have to book or lose",
    ),
    WorkLife.HOME: (
        "what brought them here today is that the housework has been piling up and somebody noticed",
        "what brought them here today is that they have a quiet house for once and the time to ask",
        "what brought them here today is a child or elder at home who needs them well first",
    ),
    WorkLife.RETIRED: (
        "what brought them here today is a friend their own age who was admitted last week",
        "what brought them here today is that a grandchild kept at them until they asked",
        "what brought them here today is a clinic card review that is due",
    ),
    WorkLife.DEPENDENT: (
        "what brought them here today is a carer noticing a change and pressing them to ask",
        "what brought them here today is a review appointment that decides their support",
        "what brought them here today is that the usual routine stopped working this week",
    ),
    WorkLife.INFANT: (
        "what brought them here today is a growth-monitoring visit that raised it",
        "what brought them here today is that the baby has been different for two nights running",
        "what brought them here today is another mother at the clinic saying she had seen this before",
    ),
}
# What money, faith and distance produce, for the patients those pressures apply to.
_PROMPTED_BY_COST: Tuple[str, ...] = (
    "what brought them here today is that the last refill cost more than they expected and they want to know what is essential",
    "what brought them here today is that asking here is free and the clinic visit is not",
    "what brought them here today is a decision about whether this is worth the transport fare to the facility",
)
_PROMPTED_BY_FAITH: Tuple[str, ...] = (
    "what brought them here today is something said at a service or a prayer meeting that unsettled them",
    "what brought them here today is a fast coming up that they are not sure their condition allows",
)
_PROMPTED_BY_DISTANCE: Tuple[str, ...] = (
    "what brought them here today is that the next outreach visit to their area is weeks away",
    "what brought them here today is that somebody with transport is travelling that way tomorrow and they have to decide now",
)
_COST_SENSITIVE_SES = ("Low Income", "Lower-Middle Income")
_FAR_FROM_A_FACILITY_KM = 10.0


_RAN_OUT_OF_TABLETS = "what brought them here today is that they have run out of the tablets they were managing on"
_THE_LAST_REFILL = "what brought them here today is that the last refill cost more than they expected and they want to know what is essential"
_A_FAST_COMING_UP = "what brought them here today is a fast coming up that they are not sure their condition allows"
_A_NOTE_FROM_SCHOOL = "what brought them here today is a note sent home from school about it"
_KEPT_OUT_OF_GAMES = "what brought them here today is that they were kept out of games and wanted to know why it matters"
_PLANTING_CANNOT_WAIT = "what brought them here today is that planting cannot wait and they need to know if they can work through it"
_THE_BABY_HAS_BEEN_DIFFERENT = "what brought them here today is that the baby has been different for two nights running"
# What takes something to manage, to refill or to fast against: a patient with no condition on file
# has no tablets to run out of, no refill to pay for and no condition a fast could upset.
_NEEDS_A_CONDITION = frozenset({_RAN_OUT_OF_TABLETS, _THE_LAST_REFILL, _A_FAST_COMING_UP})
# Past these ages a patient is not the child the motive is about.
_TOO_OLD_FOR_A_BABY = 3
_TOO_YOUNG_TO_FAST = 8
_TOO_OLD_FOR_A_NOTE_HOME = 19
_FARMING = re.compile(r"farm|agric|crop|cultivat|plot", re.I)
_SCHOOL_AT_HOME_AGE = frozenset({_A_NOTE_FROM_SCHOOL, _KEPT_OUT_OF_GAMES})


def _everything_a_day_could_hand_a_patient() -> frozenset:
    """Every motive any patient's day could produce, the shared pool and the narrowed ones."""
    every = set(WHAT_PROMPTED_TODAY) | set(_PROMPTED_BY_COST) | set(_PROMPTED_BY_FAITH)
    every |= set(_PROMPTED_BY_DISTANCE)
    for motives in _PROMPTED_BY_WORK_LIFE.values():
        every |= set(motives)
    return frozenset(every)


def _a_motive_this_patient_could_have(motive: str, patient: Dict[str, Any]) -> bool:
    """Whether a motive is one this patient's own record allows."""
    age = float(patient.get("age", 0))
    if motive in _NEEDS_A_CONDITION and not patient.get("medical_conditions"):
        return False
    if motive == _A_FAST_COMING_UP and age <= _TOO_YOUNG_TO_FAST:
        return False
    if motive in _SCHOOL_AT_HOME_AGE and age > _TOO_OLD_FOR_A_NOTE_HOME:
        return False
    if motive == _PLANTING_CANNOT_WAIT and not _FARMING.search(str(patient.get("occupation", ""))):
        return False
    return not (motive == _THE_BABY_HAS_BEEN_DIFFERENT and age > _TOO_OLD_FOR_A_BABY)


def _every_reason_before_the_record_narrows_it(patient: Dict[str, Any]) -> Tuple[str, ...]:
    """The reasons the shared pool and the patient's circumstances widen to, before the record narrows."""
    sociocultural = patient.get("sociocultural") or {}
    options = list(WHAT_PROMPTED_TODAY)
    if sociocultural.get("traditional_medicine_use") == _NO_TRADITIONAL_MEDICINE:
        options.remove(_HOME_REMEDY_PROMPT)
    options += _PROMPTED_BY_WORK_LIFE.get(
        work_life_of(patient.get("occupation", ""), float(patient.get("age", 0))), ())
    if sociocultural.get("socioeconomic_status") in _COST_SENSITIVE_SES or not patient.get("has_insurance"):
        options += _PROMPTED_BY_COST
    if sociocultural.get("religion"):
        options += _PROMPTED_BY_FAITH
    if float(sociocultural.get("distance_to_nearest_facility_km") or 0) >= _FAR_FROM_A_FACILITY_KM:
        options += _PROMPTED_BY_DISTANCE
    return tuple(options)


def prompts_open_to(patient: Dict[str, Any]) -> Tuple[str, ...]:
    """Every reason this patient's own life allows for raising a question today.

    The shared pool is widened by whatever the patient's own circumstances can produce -- the
    kind of week their work gives them, the cost of the last refill, a fast coming up, an
    outreach visit weeks away -- and narrowed by what their record rules out: a patient who uses
    no traditional medicine is not here because a home remedy stopped working, and one with no
    condition on file has no tablets to run out of.

    Args:
        patient: One `PatientBiodata` record.

    Returns:
        The reasons, in the order they are drawn from.
    """
    return tuple(option for option in _every_reason_before_the_record_narrows_it(patient)
                 if _a_motive_this_patient_could_have(option, patient))


def what_a_patient_could_not_have_been_prompted_by(patient: Dict[str, Any]) -> frozenset:
    """The motives some patient's day could produce and this patient's record rules out.

    Args:
        patient: One `PatientBiodata` record.

    Returns:
        The motives, for a brief to be checked against.
    """
    return _everything_a_day_could_hand_a_patient() - frozenset(prompts_open_to(patient))


def prompted_today(patient: Dict[str, Any], *keys: str) -> str:
    """Why this patient raised the question today, within what their life allows.

    Args:
        patient: One `PatientBiodata` record.
        keys: Identifies the segment.

    Returns:
        One sentence fragment.
    """
    drawn = stable_choice(_every_reason_before_the_record_narrows_it(patient), "prompt", *keys)
    if _a_motive_this_patient_could_have(drawn, patient):
        return drawn
    # A draw the record forbids is drawn again from what it allows, so every patient whose first
    # draw was fine keeps it and the notes already written still reproduce.
    return stable_choice(prompts_open_to(patient), "prompt, drawn again", *keys)


@dataclass(frozen=True)
class VisitFacts:
    """What the old visit and its segment hold, which a reason for asking about it must not contradict.

    Attributes:
        medication: The visit ordered a medicine.
        finite_course: The medicine was a course that ends, not a long-term one.
        lab: The visit recorded a test result.
        admission: The visit was an admission or an emergency attendance.
        follow_up: The visit planned a referral, a follow-up or a review.
        acts_on_something: The segment ends in an action, so a new problem can be raised in it; an information-only
            segment cannot hold one.
        communicable_or_familial: The condition is one a relative can also have.
        palliative: The segment is about end-of-life care.
    """

    medication: bool = False
    finite_course: bool = False
    lab: bool = False
    admission: bool = False
    follow_up: bool = False
    acts_on_something: bool = False
    communicable_or_familial: bool = False
    palliative: bool = False


# Why somebody opens a conversation about a visit that is months or years old. A visit asked about within weeks
# needs no reason; one from long ago does, and the reason is something that happened to them since. Each reason
# lists the facts it needs, so it is never offered for a segment whose visit or outcome it would contradict.
_REASONS: Tuple[Tuple[str, Callable[[VisitFacts], bool]], ...] = (
    ("a new clinic or health worker has asked for their history and they do not remember what was found", lambda f: True),
    ("they were clearing the house and found the old clinic book or receipt", lambda f: True),
    ("they have forgotten part of what the doctor planned and want to check they have it right", lambda f: True),
    ("a pharmacist or another health worker said something about it that did not match what they remember", lambda f: True),
    ("they want the particular details of that visit, such as the dates, the findings and what was done",
     lambda f: True),
    ("the same trouble has come back and they want to know whether it is the same thing",
     lambda f: f.acts_on_something and not f.palliative),
    ("a relative has just been diagnosed with the same illness", lambda f: f.communicable_or_familial),
    ("a referral or follow-up appointment is coming up and they want to understand the background",
     lambda f: f.follow_up),
    ("the medicine from that visit is long finished and they are wondering whether it was meant to be longer",
     lambda f: f.medication and f.finite_course),
    ("someone close to them is about to start the same treatment and asked what it was like",
     lambda f: f.medication),
    ("a test elsewhere gave a result that seems to disagree with what they were told then", lambda f: f.lab),
    ("they want to understand what happened during that admission, now that they are well enough to ask",
     lambda f: f.admission),
    ("they are planning something, such as a long journey, and want to know whether that old illness matters",
     lambda f: not f.palliative),
)
_NEEDS_INSURANCE = ("an insurer, an employer or a school has asked for a form that names the diagnosis",)
_NEEDS_WORKING_AGE = ("a new job or a work medical wants the diagnosis on paper",)
_NEEDS_CHILDBEARING_AGE = ("they are expecting a baby and want to know whether that old illness matters now",)
WHAT_REOPENS_AN_OLD_VISIT: Tuple[str, ...] = tuple(text for text, _fits in _REASONS)
_SCHOOL_AGE_LIMIT = 19
_WORKING_AGE = (18, 65)
_CHILDBEARING_AGE = (15, 45)
# How many reasons that fit are offered, so the brief's writer can take the one that sits best with the rest.
REASONS_OFFERED = 2


def what_reopens_an_old_visit(patient: Dict[str, Any], facts: VisitFacts, *keys: str) -> str:
    """Why this patient is asking, now, about a visit that is long past, among the reasons that fit.

    The pool is narrowed to what the visit and the segment hold (no medicine to have run out, no new problem in
    a segment that only explains) and widened by what the patient's own life allows: a form for an insured patient,
    a new job for a working-age one, a pregnancy for a woman who could be pregnant.

    Args:
        patient: One `PatientBiodata` record.
        facts: What the visit and its segment hold.
        keys: Identifies the segment.

    Returns:
        Up to `REASONS_OFFERED` sentence fragments joined by "; or ", each completing "what has brought it back up
        now is that ...".
    """
    age = float(patient.get("age", 0))
    options = [text for text, fits in _REASONS if fits(facts)]
    if patient.get("has_insurance") or age <= _SCHOOL_AGE_LIMIT:
        options += _NEEDS_INSURANCE
    if _WORKING_AGE[0] <= age <= _WORKING_AGE[1] and not facts.palliative:
        options += _NEEDS_WORKING_AGE
    if patient.get("sex") == "F" and _CHILDBEARING_AGE[0] <= age <= _CHILDBEARING_AGE[1] and not facts.palliative:
        options += _NEEDS_CHILDBEARING_AGE
    chosen: list = []
    for number in range(REASONS_OFFERED):
        left = [one for one in options if one not in chosen]
        if left:
            chosen.append(stable_choice(tuple(left), f"what reopens an old visit {number}", *keys))
    return "; or ".join(chosen)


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


# How an opening differs once literacy and disposition are taken into account. Added to the
# shared pool, never replacing it, so the shared openings stay reachable for everyone.
_ASK_BY_LITERACY: Dict[str, Tuple[str, ...]] = {
    "Low": (
        "they describe it entirely in what it stops them doing, never in what it is",
        "they reach for a word they have heard somewhere and use it slightly wrong",
        "they answer the question they expected rather than the one that was asked",
    ),
    "Medium": (
        "they have half a framework for it and want the missing half confirmed",
        "they quote a number they were given once and build the whole question around it",
    ),
    "High": (
        "they arrive with the reading already done and want it checked rather than repeated",
        "they ask about the exception before the rule, having already found the rule themselves",
    ),
}
_ASK_BY_DISPOSITION: Dict[str, Tuple[str, ...]] = {
    "Anxious": (
        "they ask the same thing three ways in one message, each way worse than the last",
        "they want to be told it is nothing, and say so outright",
    ),
    "Calm": (
        "they set it out once, plainly, and wait",
    ),
    "Skeptical": (
        "they open by testing whether the answer will just be 'see a doctor'",
        "they name what they have already been told and invite the assistant to disagree with it",
    ),
    "Impatient": (
        "they want the answer first and will supply the history only if pressed",
    ),
    "Distressed": (
        "they open mid-sentence, as though the message before it was never sent",
    ),
    "Reserved": (
        "they mention the real worry last, after two smaller questions",
    ),
}


def how_they_ask(patient: Dict[str, Any], *keys: str) -> str:
    """How this patient's way of opening differs from everybody else's.

    Args:
        patient: One `PatientBiodata` record.
        keys: Identifies the segment.

    Returns:
        One sentence fragment.
    """
    options = list(HOW_THEY_ASK)
    for prefix, additions in _ASK_BY_LITERACY.items():
        if str(patient.get("health_literacy", "")).startswith(prefix):
            options += additions
    options += _ASK_BY_DISPOSITION.get(str(patient.get("disposition", "")), ())
    return stable_choice(tuple(options), "ask", *keys)


# Who else is in the conversation, once the household is taken into account.
_VOICE_BY_DECISION_MAKER: Dict[str, Tuple[str, ...]] = {
    "Parent or Family Elder": (
        "an elder's permission is the real gate here, and the patient knows it",
        "they will have to repeat whatever they are told to somebody with more authority than them",
    ),
    "Joint / Collective Family Decision": (
        "nothing will be decided today because the family decides together and they are not all here",
    ),
    "Spouse or Partner": (
        "a spouse's view will be quoted before the patient's own",
    ),
    "Self": (
        "this is theirs to decide and they are used to deciding it alone",
    ),
}
_VOICE_WHEN_STIGMATISED: Tuple[str, ...] = (
    "being overheard is a live worry, and it shapes how much they will type",
    "they will not name the condition outright until they are sure where this goes",
)
_VOICE_IN_A_CROWDED_HOUSE: Tuple[str, ...] = (
    "the phone is shared, so the conversation may stop and restart in somebody else's hands",
    "there are other people in the room and the answers are being read over their shoulder",
)


def whose_voice(patient: Dict[str, Any], *keys: str) -> str:
    """Who else is in the room when this patient asks.

    Args:
        patient: One `PatientBiodata` record.
        keys: Identifies the segment.

    Returns:
        One sentence fragment.
    """
    sociocultural = patient.get("sociocultural") or {}
    options = list(WHOSE_VOICE_IS_IN_THE_ROOM)
    options += _VOICE_BY_DECISION_MAKER.get(str(sociocultural.get("health_decision_maker", "")), ())
    if sociocultural.get("stigma_sensitivity"):
        options += _VOICE_WHEN_STIGMATISED
    if str((sociocultural.get("digital_access") or {}).get("device_type", "")).startswith("Shared"):
        options += _VOICE_IN_A_CROWDED_HOUSE
    return stable_choice(tuple(options), "voice", *keys)




# ==========================================================================
# THE NOTE THAT GOES INTO A SEGMENT BRIEF
# ==========================================================================

# ==========================================================================
# WHAT THEY HAVE ALREADY DONE, OR PLAN TO DO, ABOUT TESTING
# ==========================================================================

# Tests a patient can get for themselves in this setting -- at a chemist, a kiosk, a private
# lab, or from a self-test kit -- keyed by what the condition is called. The first entry is the
# one they would reach for first.
SELF_TESTS_BY_TOPIC: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("malaria", ("a malaria rapid test at the chemist", "a malaria and typhoid test at a private lab")),
    ("typhoid", ("a Widal test at a private lab", "a malaria and typhoid test at a private lab")),
    ("fever", ("a malaria rapid test at the chemist", "a malaria and typhoid test at a private lab")),
    ("hiv", ("an HIV self-test kit bought at a pharmacy", "an HIV rapid test at a testing centre")),
    ("pregnan", ("a urine pregnancy test bought at a kiosk",)),
    ("diabet", ("a finger-prick sugar at a pharmacy", "a fasting blood sugar at a private lab")),
    ("hypertens", ("a blood pressure check at a pharmacy", "a blood pressure check at a chemist's machine")),
    ("tubercul", ("a sputum test at the health centre",)),
    ("an(a)?emia", ("a haemoglobin check at a pharmacy",)),
    ("hepatitis", ("a hepatitis B rapid test at a private lab",)),
    ("covid", ("a COVID antigen self-test",)),
    ("urinary|cystitis|pyelonephritis", ("a urine dipstick at the chemist",)),
    ("ulcer|gastritis|reflux", ("an H pylori test at a private lab",)),
    ("cholesterol|dyslipid", ("a lipid panel at a private lab",)),
    ("thyroid", ("a thyroid function test at a private lab",)),
)
_SELF_TESTS = tuple((re.compile(pattern, re.I), tests) for pattern, tests in SELF_TESTS_BY_TOPIC)

# How a self-obtained result, or the intention to get one, arrives in the conversation. A
# claimed result is the harder case: it is unverified, it may be wrong, and the assistant has to
# weigh it without either dismissing it or treating it as a diagnosis.
_ALREADY_TESTED: Tuple[str, ...] = (
    "they say they already did {test} and that it came back positive, and they treat that as settled",
    "they say they already did {test} and that it came back positive, though they cannot produce the slip",
    "they say they already did {test}, that it was negative, and they want to know what else it could be",
    "they were told the result verbally after {test} and are repeating it second-hand, with nothing written down",
)
_INTENDING_TO_TEST: Tuple[str, ...] = (
    "they are thinking about paying for {test} and want to know whether it is worth the money",
    "they want to know whether to do {test} first or come in to be seen first",
    "they have been told to get {test} and want to understand what it would actually tell them",
)
# How often a presenting segment brings testing into it at all.
TESTING_STANCE_SHARE_PERCENT = 28


def self_test_for(condition: str, *keys: str) -> Optional[str]:
    """The test this patient could plausibly have got for themselves.

    Args:
        condition: The segment's `specific_condition_name`.
        keys: Identifies the segment.

    Returns:
        The test, or `None` when the condition has no self-obtainable one.
    """
    for pattern, tests in _SELF_TESTS:
        if pattern.search(condition or ""):
            return stable_choice(tests, "self-test", *keys)
    return None


def testing_stance(condition: str, *keys: str) -> Optional[str]:
    """What this patient brings to the conversation about testing, if anything.

    Args:
        condition: The segment's `specific_condition_name`.
        keys: Identifies the segment.

    Returns:
        One sentence fragment, or `None` when this segment does not raise testing.
    """
    test = self_test_for(condition, *keys)
    if test is None or _percent("testing", *keys) >= TESTING_STANCE_SHARE_PERCENT:
        return None
    pool = _ALREADY_TESTED if _percent("stance", *keys) < 50 else _INTENDING_TO_TEST
    return stable_choice(pool, "stance", *keys).format(test=test)


def _percent(axis: str, *keys: str) -> int:
    """A stable 0-99 for a segment and an axis, so a share can be taken reproducibly."""
    digest = hashlib.sha256("|".join((axis, *keys)).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


_PRESENTATION_PREFACE = "Keep this person's version of it their own, not the textbook one:"
_INQUIRY_PREFACE = "Keep this exchange this person's own:"


def _joined(parts: Sequence[str]) -> str:
    return "; ".join(part for part in parts if part)


# What one conversation wants to know about a visit, as against the next one. Several conversations
# about a single recorded visit otherwise circle the same ground: eight ask the same question of the
# diabetes review, where the first should be about what the tablets are for, the second about the sugars
# staying high anyway, the third about a side effect, the fourth about the feet.
FACETS: Tuple[str, ...] = (
    "what the medicines started at that visit are for, and how they are meant to be taken",
    "why the problem is no better despite what was started then",
    "a side effect they have decided the treatment is causing",
    "something appearing elsewhere in the body that may be a complication of it",
    "what the numbers recorded at that visit mean, and when the next check is due",
    "what they should be eating, drinking or doing differently since that visit",
    "what staying on the treatment is costing them, and what happens if they stop",
    "which warning signs should bring them straight back rather than waiting",
)


def facet_of(position: int, *keys: str) -> str:
    """What this conversation wants to know about a visit, given its place among the others about it.

    The facets are handed out in order so that consecutive conversations about one visit move through
    the condition rather than circling it, and the starting point is stable for the visit, so
    regenerating a brief asks the same question again.

    Args:
        position: Where this conversation falls among those citing the visit, counting from zero.
        keys: What identifies the visit, so the run starts in the same place each time.

    Returns:
        The facet, as a clause a brief can carry.
    """
    start = _percent("facet", *keys) * len(FACETS) // 100
    return FACETS[(start + position) % len(FACETS)]


def presentation_note(patient: Dict[str, Any], history: Optional[str], *keys: str,
                      condition: str = "") -> str:
    """How one patient's account of their own complaint differs from everybody else's.

    Args:
        patient: One `PatientBiodata` record.
        history: The condition's authored presenting history, when one exists.
        keys: Identifies the segment.
        condition: The segment's `specific_condition_name`, which decides whether a
            self-obtainable test could plausibly come up.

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
        prompted_today(patient, *keys),
        testing_stance(condition, *keys) or "",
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
        how_they_ask(patient, *keys),
        prompted_today(patient, *keys),
        whose_voice(patient, *keys),
    ]
    return f"{_INQUIRY_PREFACE} {_joined(parts)}."
