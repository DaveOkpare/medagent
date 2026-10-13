"""
Gives away the illnesses a life cannot plausibly carry all at once.

PT000118 is forty-two and his problem list holds eight entries: COPD, chronic heart failure, atrial
fibrillation, alcohol use disorder, asthma, cirrhosis, epilepsy and hypertension. Every one of his
twelve life-threatening admissions decompensates something on that list, so the record is
internally consistent; what it is not is a person. Five unrelated organ systems failing in one
forty-two-year-old, with asthma and COPD side by side, is a sampling artefact wearing a patient's
name.

Counting entries is the wrong measure of that, though, and getting it wrong in the obvious
direction would do real damage. Hypertension, type 2 diabetes, dyslipidaemia and obesity are four
entries and one syndrome, and a seventy-nine-year-old carrying all four is the most ordinary
patient in any clinic on earth; capping the list at three would split the metabolic syndrome down
the middle and invent a contradiction where none existed. So what is counted here is independent
illness -- the systems a problem list reaches into -- and the metabolic cluster counts once however
many of its components are written out.

By that measure the corpus is in better shape than the raw counts suggest. A hundred and thirty-two
main patients carry more than three listed conditions; thirty-seven carry more than three
independent illnesses, which is three and a half per cent, and those are the implausible ones.

Each of the thirty-seven keeps the three illnesses their record is most built around -- the ones
with the most visits behind them -- and the rest go to people created for them, through the same
machinery the surplus catastrophes moved through: the same country, the same town, the same people
and the same means, their own name, age and work, the age read off the ages the corpus already
gives that illness, and every name and age the moved notes and conversations speak aloud made
theirs. Thirty-four patients are thinned, forty-one people are created and seventy-two visits move,
which leaves three records still over the cap and every one of those for a reason: what is left to
give away is entangled with what they keep, or the corpus knows no name for their people.

Three kinds of illness never leave whatever the count. The metabolic cluster, because it is the
most ordinary thing in any clinic and never the implausible part of a list. Anything carried from
birth, because Down syndrome cannot be handed to a stranger. And a lost limb, because an amputation
is a permanent fact about a body.

A visit moves only where every condition it codes belongs to the illness that is moving, so a visit
coding a hypertensive emergency beside chronic kidney disease cannot be torn in half; where an
illness is entangled like that with one the patient keeps, it stays and the next one goes instead.

The prose moves too, which is the hard half. Every note in this corpus recites what else the
patient carries -- "cellulitis on a background of hypertension, obesity and epilepsy" -- so a
record that gives an illness away keeps describing it, and a note that moves carries the old
patient's whole history with it. A hundred and sixty-seven of those recitals are rewritten: the
illness that left is lifted out of the list and the sentence closes over the gap, or the clause
goes entirely when nothing is left to recite. The excision stops where the recital does, because
"on a background of hypertension, obesity and epilepsy, which is stable" names three illnesses and
then says something about the last, and reading "which is stable" as a fourth is how an excision
eats a sentence. Where the sentence carried on about the illness that left, it was a sentence about
that illness and cannot be mended by lifting a name out of it, so it is left exactly as it was.

Usage:
    python src/sampling/let_one_life_carry_one_illness_at_a_time.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_the_record_keep_its_own_clock import (
    AND_MOVES_NO_FURTHER_BACK_THAN,
    A_CITATION_STAYS_WITHIN_DAYS,
    A_CONVERSATION_IS_WITHIN_DAYS,
)
from sampling.share_out_the_catastrophes import (
    COHORTS,
    MRN,
    Corpus,
    Episode,
    a_person_for,
    given_away,
    loaded,
    saved,
    the_next_record_number,
    what_the_corpus_knows,
)

# How many illnesses, each independent of the others, one life carries at a time.
A_LIFE_CARRIES_AT_MOST = 3
# The system each illness belongs to. Everything inside one entry is one illness however many names
# it is written under: the metabolic cluster is one, and a kidney failing from the diabetes and the
# blood pressure in that cluster belongs to it rather than standing on its own.
THE_SYSTEM_EACH_ILLNESS_BELONGS_TO: Tuple[Tuple[str, re.Pattern], ...] = tuple(
    (name, re.compile(pattern, re.I)) for name, pattern in (
        ("the metabolic cluster",
         r"hypertens|type [12] diabet|\bT[12]DM\b|dyslipid|hyperlipid|hypercholesterol|obesity|"
         r"obese|ischemic heart|ischaemic heart|coronary|angina|heart failure|cardiomyopath|"
         r"atrial fibrillat|stroke|cerebrovascular|cerebral infarct|chronic kidney|\bCKD\b|"
         r"diabetic (?:peripheral )?neuropath|diabetic retinopath|diabetic foot|hyperosmolar|"
         r"ketoacidosis|metabolic syndrome|latent autoimmune diabetes|peripheral (?:arterial|vascular)|"
         r"acute kidney injury|\bAKI\b|dialysis|arteriovenous fistula|renal replacement"),
        # Carried from birth, and so never given to anybody else. Placed all the same, because an
        # unplaced illness is one the problem list can lose without this module noticing.
        ("carried from birth",
         r"down syndrome|trisomy 21|spina bifida|cystic fibrosis|congenital"),
        ("the airways", r"\basthma|chronic obstructive|\bCOPD\b|bronchiectasis"),
        ("the liver",
         r"cirrhosis|chronic liver|hepatitis [bc]\b|hepatocellular|chronic hepatitis|"
         r"o?esophageal varic|hepatic encephalopath|alcohol use disorder|alcohol dependence"),
        ("the nervous system",
         r"epilep|seizure|cerebral palsy|post[\s‐-―-]?polio|parkinson|alzheimer|dementia|"
         r"migraine|spinal cord injury|paraplegi|quadripleg|multiple sclerosis|myasthenia|"
         r"guillain|neuropathy, non[\s‐-―-]?diabetic"),
        ("the mind",
         r"depress|bipolar|schizophren|anxiety|post[\s‐-―-]?traumatic stress|"
         r"tramadol|opioid|cannabis|substance|insomnia|psychosis|psychotic"),
        ("the blood", r"sickle cell|thalass|h(?:a)?emophilia|aplastic|\bHbSS\b"),
        ("HIV", r"\bHIV\b|\bAIDS\b|antiretroviral|human immunodeficiency|"
                r"(?:severe |symptomatic )?immunodeficiency"),
        ("a cancer",
         r"cancer|carcinoma|lymphoma|leuka?emia|myeloma|sarcoma|tumour|tumor|metasta"),
        ("the joints and bones",
         r"osteoarthritis|\bback pain\b|rheumatoid|osteoporos|sarcopenia|\bgout\b|lupus|"
         r"spondylosis|frozen shoulder|adhesive capsulitis"),
        ("the skin", r"vitiligo|albinism|eczema|psoriasis|dermatitis|keloid"),
        ("the eyes and ears",
         r"otitis media|glaucoma|cataract|hearing loss|presbycus|presbyop|tympanic|cholesteatoma"),
        ("the thyroid", r"hypothyroid|thyroid|goitre|goiter|thyrotox"),
        ("the waterworks",
         r"prostatic hyperplasia|\bBPH\b|incontinence|urinary retention|urethral stricture"),
        ("a lost limb", r"amputation|amputee|residual limb|transtibial|transfemoral"),
        ("the gut",
         r"peptic ulcer|inflammatory bowel|crohn|ulcerative colitis|coeliac|celiac|"
         r"pancreatic insufficiency|chronic pancreatitis|gastro.o?esophageal reflux"),
        ("tuberculosis", r"tuberculosis\b"),
        ("an allergy", r"allergic rhinitis|peanut|groundnut allerg|food allerg|anaphylaxis"),
    ))
# An illness this table does not place stands on its own and is never moved for being surplus,
# because nothing here knows enough about it to move it safely.
UNPLACED = ""
# Three kinds of illness never leave the person they belong to, whatever the count.
#
# The metabolic cluster, because it is the most ordinary thing in any clinic and never the
# implausible part of a problem list: a patient with four of its components is a patient, and a
# patient without them who has the rest of this record is not.
#
# Anything carried from birth, because it is part of who somebody is rather than something that
# happened to them. Down syndrome cannot be handed to a stranger.
#
# And anything this table does not place, because moving an illness it does not understand is how
# a correction becomes a corruption.
# A lost limb joins them: an amputation is a permanent fact about a body, and handing it to a
# stranger leaves the person it happened to with a stump nobody accounts for.
NEVER_LEAVES = ("the metabolic cluster", "a lost limb", "carried from birth")
CARRIED_FROM_BIRTH = re.compile(
    r"down syndrome|trisomy 21|cerebral palsy|sickle cell|thalass|h(?:a)?emophilia|"
    r"spina bifida|albinism|congenital|cystic fibrosis|\bHbSS\b", re.I)
# A condition that names something congenital in order to explain a risk is not itself congenital.
# "Skin cancer, including albinism-related risk" is a cancer, and a cancer can be somebody else's.
A_RISK_RATHER_THAN_THE_THING = re.compile(
    r"(?:including|related|associated|secondary to|risk of|history of|\brisk\b)", re.I)


def _is_carried_from_birth(condition: str) -> bool:
    """Whether a condition is one somebody was born with, rather than one naming such a thing."""
    if not CARRIED_FROM_BIRTH.search(condition):
        return False
    return not A_RISK_RATHER_THAN_THE_THING.search(condition)


def can_leave(system: str, conditions: Sequence[str]) -> bool:
    """Whether an illness can be given to somebody else at all.

    Args:
        system: The system it belongs to.
        conditions: What the problem list calls it.

    Returns:
        `False` for the metabolic cluster, for anything carried from birth, and for anything this
        module's table does not place.
    """
    if system in NEVER_LEAVES or system not in dict(THE_SYSTEM_EACH_ILLNESS_BELONGS_TO):
        return False
    return not any(_is_carried_from_birth(str(condition)) for condition in conditions)


# The corpus writes a no-break space inside "type 2 diabetes" and a narrow one between a figure and
# its unit, so a pattern written with ordinary spaces places neither. Every name is read with its
# whitespace flattened first, which is the difference between placing an illness and silently
# failing to -- and failing to place one is how an illness gets left asserted of a stranger.
ANY_WHITESPACE = re.compile(r"\s+")


def the_system_of(condition: str) -> str:
    """Which system of the body an illness belongs to.

    Args:
        condition: The illness, as a problem list or a diagnosis names it.

    Returns:
        The system's name, or an empty string where this table does not place it.
    """
    flattened = ANY_WHITESPACE.sub(" ", condition)
    for system, belongs in THE_SYSTEM_EACH_ILLNESS_BELONGS_TO:
        if belongs.search(flattened):
            return system
    return UNPLACED


def the_systems_in(conditions: Sequence[str]) -> Dict[str, List[str]]:
    """Every system a problem list reaches into, and what it lists under each.

    Args:
        conditions: The patient's problem list.

    Returns:
        One entry per system, the unplaced illnesses each standing alone under their own name.
    """
    found: Dict[str, List[str]] = defaultdict(list)
    for condition in conditions or []:
        named = str(condition)
        found[the_system_of(named) or named].append(named)
    return dict(found)


def _coded_at(encounter: Dict[str, Any]) -> List[str]:
    """Everything one visit is coded for."""
    return [str(item.get("name") or "")
            for item in (encounter.get("metadata") or {}).get("diagnoses") or []]


def _as_an_episode(encounter: Dict[str, Any]) -> Optional[Episode]:
    """One visit, in the shape the moving machinery takes."""
    metadata = encounter.get("metadata") or {}
    days = parse_date_offset_days_ago(str(metadata.get("date_offset") or ""))
    if days is None:
        return None
    return Episode(days, int(metadata.get("event_index") or 0), " | ".join(_coded_at(encounter)),
                   (encounter.get("vitals") or {}).get("weight_kg"))


def the_visits_belonging_to(system: str,
                            encounters: Sequence[Dict[str, Any]]) -> Tuple[List[Episode], int]:
    """The visits that can move with one illness, and how many mention it without being movable.

    A visit moves only where every condition it codes belongs to the illness that is moving. A
    visit coding a hypertensive emergency beside chronic kidney disease belongs to both and cannot
    be torn in half, so it stays and is counted as entanglement instead.

    Args:
        system: The system whose visits these would be.
        encounters: The patient's visits.

    Returns:
        The movable visits, and how many other visits mention the system.
    """
    movable: List[Episode] = []
    entangled = 0
    for encounter in encounters or []:
        coded = [name for name in _coded_at(encounter) if name.strip()]
        if not coded:
            continue
        systems = {the_system_of(name) or name for name in coded}
        if systems == {system}:
            episode = _as_an_episode(encounter)
            if episode is not None:
                movable.append(episode)
        elif system in systems:
            entangled += 1
    return movable, entangled


def is_still_in(system: str, encounters: Sequence[Dict[str, Any]]) -> bool:
    """Whether a record still codes an illness at any visit it has kept.

    An illness whose visits were entangled with one the patient keeps does not leave, so it stays
    on the problem list too: taking it off while a visit still codes it is the gap this pass is
    meant to close rather than open.

    Args:
        system: The system to look for.
        encounters: The visits the record has kept.

    Returns:
        `True` where some kept visit still codes it.
    """
    return any(the_system_of(name) == system
               for encounter in encounters or [] for name in _coded_at(encounter))


def is_recited_in(system: str, encounters: Sequence[Dict[str, Any]]) -> bool:
    """Whether any note recites an illness, even where no visit is coded for it.

    A problem list entry with no visit behind it still belongs to the patient if the notes keep
    naming it: PT000148's hypothyroidism is coded at no visit and recited at nine, and taking it
    off his list would leave nine notes describing a disease his file denies.

    Args:
        system: The system to look for.
        encounters: The patient's visits.

    Returns:
        `True` where some note recites it.
    """
    for encounter in encounters or []:
        for written in ((encounter.get("note") or {}).get("note") or {}).values():
            if not isinstance(written, str):
                continue
            for found in A_RECITATION.finditer(written):
                recited, _ = the_illnesses_recited(found.group("items"))
                if any(the_system_of(item) == system for item in recited):
                    return True
    return False


def which_systems_go(systems: Dict[str, List[str]],
                     encounters: Sequence[Dict[str, Any]]) -> List[str]:
    """Which illnesses leave, so that no more than three independent ones remain.

    The three with the most visits behind them stay, because those are what the rest of the record
    was built around. An illness entangled with one of those stays too, and the next one goes
    instead.

    Args:
        systems: Every system the problem list reaches into.
        encounters: The patient's visits.

    Returns:
        Every illness that could go, least supported first, or none where the cap is already met.
        The caller takes them one at a time and asks again, because a refusal leaves a different
        illness the weakest and a successful move may bring the count inside the cap.
    """
    if len(systems) <= A_LIFE_CARRIES_AT_MOST:
        return []
    support = {}
    for system in systems:
        if not can_leave(system, systems[system]):
            continue
        movable, entangled = the_visits_belonging_to(system, encounters)
        support[system] = (len(movable) + entangled, len(movable), entangled)
    # The least supported leaves first; a tie is broken by name so a run is repeatable.
    by_weakest = sorted(support, key=lambda system: (support[system][0], system))
    return [system for system in by_weakest
            if support[system][1] or not support[system][2]]


# A clause in which a note recites the other illnesses the patient carries. Only these three forms
# are touched: each is a list of names and nothing else, so one name can be lifted out of it and
# the sentence still reads. "In a patient with known epilepsy, most likely precipitated by
# non-adherence" is not that -- the illness is the subject of the sentence rather than an item in a
# list, and such a sentence belongs to a visit about that illness, which moves with it.
A_RECITATION = re.compile(
    r"(?P<lead>(?:,\s*)?(?:on|against)\s+a\s+background\s+of\s+|"
    r"(?:,\s*)?\ba\s+background\s+of\s+|(?:,\s*)?\bbackground\s+of\s+|"
    r"\bcomorbidit(?:y|ies)(?:\s+include[sd]?)?\s*[:\u2013-]\s*)"
    r"(?P<items>[^.;\n]+)", re.I)
# Where one recited item ends and the next begins.
BETWEEN_ITEMS = re.compile(r"\s*(?:,\s*and\s+|,\s*|\s+and\s+)", re.I)
# Lifting a whole clause out leaves a gap in front of whatever punctuation followed it.
A_GAP_BEFORE_PUNCTUATION = re.compile(r"\s+(?=[.,;:)])")
A_DOUBLED_SPACE = re.compile(r"[ \t]{2,}")


# A recited list runs until the sentence carries on past it. "On a background of hypertension,
# obesity and epilepsy, which is stable" recites three illnesses and then says something about the
# last; "which is stable" is not a fourth illness, and consuming it as one is how an excision eats
# a sentence. An item that opens with any of these is where the list ended.
THE_SENTENCE_CARRIES_ON = re.compile(
    r"^(?:which|who|whose|that|where|when|while|although|though|but|and|or|so|because|"
    r"is|are|was|were|has|have|had|now|then|most|likely|probably|contributing|contributes|"
    r"noted|documented|reported|all|both|none|neither|requiring|needing|managed|treated|"
    r"making|leaving|giving|complicat\w*|under|without|with|for|in|on|at|to)\b", re.I)
# No illness is named in more words than this; past it the clause has become prose.
AN_ILLNESS_IS_NAMED_IN_AT_MOST = 64
# An item is an illness if this module places it, or if it is named like one. The second test
# catches what the table does not reach -- "Down syndrome" is named like an illness whether or not
# anything here knows which system to file it under -- and refuses what is not one at all, so that
# "on a background of epilepsy, and stable" does not read "stable" as a disease.
AN_ILLNESS_IS_NAMED_LIKE_THIS = re.compile(
    r"\b(?:disease|syndrome|disorder|failure|infection|insufficiency|cancer|carcinoma|palsy|"
    r"injury|loss|deficiency|an?emia|an?emic|pain|itis|osis|opathy|pathy|ulcer|fracture|"
    r"hypertension|diabetes|obesity|asthma|epilepsy|cirrhosis|dementia|stroke|\bHIV\b|"
    r"amputation|tuberculosis|albinism|vitiligo|glaucoma|cataract|hyperplasia|incontinence)\b",
    re.I)


def is_named_like_an_illness(text: str) -> bool:
    """Whether a recited item names an illness at all.

    Args:
        text: One item from a recited list.

    Returns:
        `True` if this module places it, or if it is named the way an illness is named.
    """
    return bool(the_system_of(text)) or bool(AN_ILLNESS_IS_NAMED_LIKE_THIS.search(text))


def the_illnesses_recited(items: str) -> Tuple[List[str], str]:
    """The illnesses a clause recites, and the sentence that carries on after them.

    Args:
        items: Everything the clause holds after its opening words.

    Returns:
        The illnesses, and the remainder of the sentence verbatim.
    """
    recited: List[str] = []
    at = 0
    for gap in list(BETWEEN_ITEMS.finditer(items)) + [None]:
        end = len(items) if gap is None else gap.start()
        text = items[at:end].strip()
        if not text or THE_SENTENCE_CARRIES_ON.match(text) \
                or len(text) > AN_ILLNESS_IS_NAMED_IN_AT_MOST \
                or not is_named_like_an_illness(text):
            return recited, items[at:]
        recited.append(text)
        if gap is None:
            return recited, ""
        at = gap.end()
    return recited, ""


def recited_without(items: str, leaving: Sequence[str]) -> str:
    """One recited list with the departing illnesses taken out of it.

    Args:
        items: What the clause recites.
        leaving: The systems that have left the patient.

    Returns:
        The clause rewritten, or an empty string where nothing is left to recite.
    """
    gone = set(leaving)
    recited, carries_on = the_illnesses_recited(items)
    kept = [text for text in recited if the_system_of(text) not in gone]
    if not kept:
        # Nothing is left to recite. Where the sentence carried on about what has gone, it was a
        # sentence about that illness and cannot be salvaged by lifting a name out of it, so it is
        # left exactly as it was and counted as unresolved.
        return items if carries_on.strip() else ""
    rebuilt = kept[0] if len(kept) == 1 else ", ".join(kept[:-1]) + " and " + kept[-1]
    return f"{rebuilt}, {carries_on.strip()}" if carries_on.strip() else rebuilt


def no_longer_reciting(written: str, leaving: Sequence[str]) -> str:
    """One passage with every recitation of a departing illness taken out of it.

    Args:
        written: The passage.
        leaving: The systems that have left the patient.

    Returns:
        The passage, reciting only what the patient still carries.
    """
    if not leaving:
        return written
    rebuilt, at = [], 0
    for found in A_RECITATION.finditer(written):
        rebuilt.append(written[at:found.start()])
        kept = recited_without(found.group("items"), leaving)
        rebuilt.append((found.group("lead") + kept) if kept else "")
        at = found.end()
    rebuilt.append(written[at:])
    joined = "".join(rebuilt)
    return A_DOUBLED_SPACE.sub(" ", A_GAP_BEFORE_PUNCTUATION.sub("", joined))


def the_notes_stop_reciting(encounters: Any, leaving: Sequence[str]) -> int:
    """Stops a record's notes reciting illnesses that have left it.

    Args:
        encounters: The visits, changed in place.
        leaving: The systems that have left the patient.

    Returns:
        How many note fields changed.
    """
    changed = 0
    for encounter in encounters or []:
        note = (encounter.get("note") or {}).get("note") or {}
        for field, written in list(note.items()):
            if not isinstance(written, str):
                continue
            instead = no_longer_reciting(written, leaving)
            if instead != written:
                note[field] = instead
                changed += 1
    return changed


def _without(conditions: Sequence[str], leaving: Sequence[str]) -> List[str]:
    """The problem list with the illnesses that have left taken off it."""
    gone = set(leaving)
    return [str(condition) for condition in conditions or [] if str(condition) not in gone]


def the_links_let_go(patient: Dict[str, Any], encounters: Any, gone: Sequence[str]) -> int:
    """Unlinks the visits a record keeps from an illness that has left it.

    Each visit says which problem-list entry it belongs to, in its own metadata and again in the
    plan. A visit still pointing at an illness that has gone asks the verifier for a condition the
    list no longer holds, which is how closing one gap opens another.

    Args:
        patient: The patient, whose timeline is changed in place.
        encounters: The visits the record has kept, changed in place.
        gone: The systems that have left.

    Returns:
        How many links were let go.
    """
    departed = set(gone)
    changed = 0
    holders = [encounter.get("metadata") or {} for encounter in encounters or []]
    holders += list(patient.get("expected_event_timeline") or [])
    for holder in holders:
        linked = str(holder.get("linked_condition") or "")
        if not linked or the_system_of(linked) not in departed:
            continue
        holder["linked_condition"] = None
        holder["is_condition_related"] = False
        changed += 1
    return changed


def one_entry_each(conditions: Sequence[str]) -> List[str]:
    """One problem list with no condition on it twice.

    A list naming both "Osteoarthritis" and "Knee osteoarthritis" names one condition twice, and
    the fuller name is the one worth keeping.

    The shorter name has to open or close the longer one. Accepting it anywhere inside made a
    condition that merely mentions another absorb it: nine lists naming both "Albinism" and "Skin
    cancer, including albinism-related risk" are naming two diseases, one of which is the reason
    for the other, and dropping the albinism loses a congenital diagnosis the record is entitled
    to hold.

    Args:
        conditions: The problem list.

    Returns:
        The list, each condition once, longest wording first where two are the same.
    """
    def bare(text: str) -> str:
        return re.sub(r"[^a-z]", "", text.lower())

    kept: List[str] = []
    for condition in sorted((str(item) for item in conditions or []), key=len, reverse=True):
        stripped = bare(condition)
        qualifies = any(bare(other).startswith(stripped) or bare(other).endswith(stripped)
                        for other in kept)
        if stripped and not qualifies:
            kept.append(condition)
    return sorted(kept, key=lambda item: [str(c) for c in conditions].index(item))


def _the_records_stop_reciting_each_other(source: Dict[str, Any], mrn: str, gone: str,
                                          moved_conditions: Sequence[str],
                                          corpus: Corpus) -> Counter:
    """Stops each record reciting the illnesses that now belong to the other one.

    The notes left behind stop naming the illness that went, and the notes that went stop naming
    everything the source kept, because a note that recites another person's diseases has moved
    nobody.

    Args:
        source: The patient the illness left.
        mrn: The new patient's record number.
        gone: The system that moved.
        moved_conditions: What the problem list called the illness that moved.
        corpus: The cohort, corrected in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    stayed = [system for system in the_systems_in(source.get("medical_conditions") or [])]
    changed["a note that stopped reciting what left"] += the_notes_stop_reciting(
        corpus.emr.get(source["mrn_no"]) or [], [gone])
    changed["a visit unlinked from the illness that left"] += the_links_let_go(
        source, corpus.emr.get(source["mrn_no"]) or [], [gone])
    # The moved notes stop reciting everything the new patient does not have, rather than only
    # what the source kept: a note can recite a disease that was on nobody's problem list, and
    # stripping by what stayed behind would leave it asserted of a stranger.
    moved_visits = corpus.emr.get(mrn) or []
    theirs = {gone} | {the_system_of(name) for encounter in moved_visits
                       for name in _coded_at(encounter) if the_system_of(name)}
    not_theirs = [system for system, _ in THE_SYSTEM_EACH_ILLNESS_BELONGS_TO
                  if system not in theirs]
    changed["a note that stopped reciting what is not theirs"] += the_notes_stop_reciting(
        moved_visits, not_theirs)
    moved_patient = next((item for item in corpus.patients if item.get("mrn_no") == mrn), None)
    if moved_patient is not None:
        # The new patient's problem list is the illness that moved, and whatever else their own
        # visits name that did not stay behind. Derived from the notes alone it inherits the old
        # patient's whole comorbidity recital, which is the thing being undone here.
        listed = list(moved_conditions) + [
            str(condition) for condition in moved_patient.get("medical_conditions") or []
            if the_system_of(str(condition)) and the_system_of(str(condition)) not in stayed]
        listed = one_entry_each(listed)
        if listed != (moved_patient.get("medical_conditions") or []):
            moved_patient["medical_conditions"] = listed
            changed["a new problem list set to the illness that moved"] += 1
    return changed


def the_new_record_kept_inside_the_window(mrn: str, corpus: Corpus) -> Counter:
    """Brings a new patient's conversation inside the window the corpus keeps its records in.

    A conversation sits at the date of the visit it discusses, and a visit four years old carries
    its conversation four years back -- outside the two-year window every record here lives in. The
    whole record cannot simply shift forward, because these visits span longer than the window
    does. So the conversation moves to the window's edge, and any citation that would then reach
    further back than a citation may reach is let go, which leaves the segment standing on its own.

    Args:
        mrn: The new patient's record number.
        corpus: The cohort, corrected in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    record = corpus.seeds.get(mrn) or {}
    when_each_visit_was = {
        int((encounter.get("metadata") or {}).get("event_index") or 0): days
        for encounter in corpus.emr.get(mrn) or []
        if (days := parse_date_offset_days_ago(
            str((encounter.get("metadata") or {}).get("date_offset") or ""))) is not None}
    for session in record.get("sessions") or []:
        when = parse_date_offset_days_ago(str(session.get("date_offset") or ""))
        if when is None or when <= A_CONVERSATION_IS_WITHIN_DAYS:
            continue
        session["date_offset"] = f"-{AND_MOVES_NO_FURTHER_BACK_THAN:g} days"
        changed["a conversation brought inside the window"] += 1
        for segment in session.get("segments") or []:
            cited = segment.get("linked_emr_event_indices") or []
            within = [index for index in cited
                      if when_each_visit_was.get(int(index), 0.0)
                      - AND_MOVES_NO_FURTHER_BACK_THAN <= A_CITATION_STAYS_WITHIN_DAYS]
            if within != cited:
                segment["linked_emr_event_indices"] = within
                changed["a citation let go, leaving the segment standing on its own"] += 1
    return changed


def shared_out_across(corpus: Corpus, known: Any, taken: Optional[set] = None) -> Counter:
    """Gives away every patient's surplus illnesses, in place.

    Args:
        corpus: The cohort, corrected in place.
        known: What the whole corpus shows about ages, work and the names each country uses.
        taken: The names already in use across both cohorts.

    Returns:
        What moved.
    """
    taken = corpus.names_taken() if taken is None else taken
    _, number = the_next_record_number(corpus.patients)
    tally: Counter = Counter()
    for source in list(corpus.patients):
        # A planned move can be declined -- the corpus knows no name for that people, or the
        # record turns out to still hold the illness -- which leaves the patient over the cap with
        # a different illness now the weakest. So the choice is made again until nothing more can
        # go, rather than leaving the rest for a second run of the pass to find.
        thinned = False
        for _ in range(len(the_systems_in(source.get("medical_conditions") or [])) + 1):
            encounters = corpus.emr.get(source["mrn_no"]) or []
            systems = the_systems_in(source.get("medical_conditions") or [])
            going = which_systems_go(systems, encounters)
            moved_one = False
            for system in going:
                number, thinned, moved_one = one_illness_moved(
                    source, systems, system, corpus, known, taken, number, tally, thinned)
                if moved_one:
                    # The weakest illness has changed now, so the choice is made again.
                    break
            if not moved_one:
                break
        if thinned:
            tally["patients thinned"] += 1
    return tally


def one_illness_moved(source: Dict[str, Any], systems: Dict[str, List[str]], system: str,
                       corpus: Corpus, known: Any, taken: set, number: int, tally: Counter,
                       thinned: bool) -> Tuple[int, bool, bool]:
    """Gives one illness away, or says why it stayed.

    Args:
        source: The patient the illness is leaving.
        systems: Every system the problem list reaches into.
        system: The one that is going.
        corpus: The cohort, corrected in place.
        known: What the corpus shows about ages, work and names.
        taken: The names already in use.
        number: The next record number to allocate.
        tally: What has changed so far, added to in place.
        thinned: Whether this patient has already lost something.

    Returns:
        The next record number, whether the patient has been thinned, and whether anything moved.
    """
    encounters = corpus.emr.get(source["mrn_no"]) or []
    movable, _ = the_visits_belonging_to(system, encounters)
    if not movable:
        if is_recited_in(system, encounters):
            tally["an illness the notes recite, left on the list"] += 1
            return number, thinned, False
        source["medical_conditions"] = _without(source.get("medical_conditions") or [],
                                                systems[system])
        tally["an illness nothing recorded, taken off the list"] += 1
        return number, True, True
    prefix, _ = the_next_record_number(corpus.patients)
    recipient = a_person_for(source, movable, MRN.format(prefix=prefix, number=number),
                             known, taken)
    if recipient is None:
        tally["an illness left where it was, for want of a name"] += 1
        return number, thinned, False
    if not given_away(source, movable, recipient, corpus, known):
        return number, thinned, False
    # The recitations go first, and only then is the problem list asked whether the record still
    # holds the illness. Asking first keeps the entry on the strength of a recitation that is about
    # to be deleted, which leaves a listing with nothing behind it -- the gap this pass closes.
    tally.update(_the_records_stop_reciting_each_other(
        source, recipient.mrn, system, systems[system], corpus))
    encounters = corpus.emr.get(source["mrn_no"]) or []
    still_theirs = is_still_in(system, encounters) or is_recited_in(system, encounters)
    if still_theirs:
        tally["an illness the record still holds, left on the list"] += 1
    else:
        source["medical_conditions"] = _without(source.get("medical_conditions") or [],
                                                systems[system])
    taken.add(recipient.name)
    tally.update(the_new_record_kept_inside_the_window(recipient.mrn, corpus))
    tally["people created"] += 1
    tally["visits moved"] += len(movable)
    return number + 1, True, not still_theirs


def main() -> None:
    """Let one life carry one illness at a time, and no more than three."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    both_cohorts = {cohort: loaded(cohort) for cohort in sorted(COHORTS)}
    everyone = [patient for corpus in both_cohorts.values() for patient in corpus.patients]
    visits = {mrn: events
              for corpus in both_cohorts.values() for mrn, events in corpus.emr.items()}
    known = what_the_corpus_knows(everyone, visits)
    taken = {str(patient.get("name") or "") for patient in everyone}
    report = {}
    for cohort, corpus in both_cohorts.items():
        report[cohort] = dict(shared_out_across(corpus, known, taken))
        if not arguments.dry_run:
            saved(cohort, corpus)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
