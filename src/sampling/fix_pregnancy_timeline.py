"""Put every mention of a pregnancy in one patient's record on the same pregnancy.

Encounters carry an incidental note that the patient was pregnant and how many weeks along. Those
weeks were chosen per encounter, so one record can date two conceptions months apart, stamp a
pregnancy onto the miscarriage that ended it, or leave a mother 23 weeks pregnant while she is being
treated for postpartum depression. Each stamp is re-dated from the pregnancy the record actually
describes, and dropped where no pregnancy can hold it.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
from schema.conversations import MIN_TOTAL_TURNS

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str, str]] = {
    "train": ("emr.json", "patients.json", "session_seeds.json"),
    "eval": ("emr_eval.json", "patient_eval.json", "session_seeds_eval.json")}

DAYS_PER_WEEK = 7
# A pregnancy stamped at fewer than five weeks predates the missed period that would reveal it, and
# one past forty-two is post-term; neither can be recorded as an incidental finding.
GESTATION_BOUNDS_WEEKS = (5, 42)
MAX_FUNDAL_HEIGHT_CM = 45.0
# Two gestational ages this far apart still describe one pregnancy, allowing for dating by memory.
CONCEPTION_TOLERANCE_DAYS = 21
PREGNANCY_DAYS = 280

INCIDENTAL_DIAGNOSIS = re.compile(r"^Pregnant state, incidental \((\d{1,2}) weeks' gestation\)$")
INCIDENTAL_SENTENCE = re.compile(r"\s*(?:She|He|They) is (\d{1,2}) weeks' pregnant by dates[^.]*\.")
# A note states a gestation in whichever register its author used: "24 weeks gestation", "28 weeks'
# gestation" with a typographic apostrophe, "34-week pregnancy", "9 wk gestation".
# The clause that states a gestation, with the wrapping a note puts around it, so removing it does not
# leave ", ," behind.
GESTATION_CLAUSE = re.compile(
    r",?\s*(?:\(|\b)(?:who is |she is |currently )?(?:at |now )?\d{1,2}\s*[\s\u2010-\u2015-]*(?:weeks?|wks?)['\u2019]?"
    r"\s*(?:pregnant|pregnancy|gestation|of gestation|of pregnancy)(?:\s+by dates)?\)?", re.I)
STATED_GESTATION = re.compile(
    r"(\d{1,2})\s*[\s\u2010-\u2015-]*(?:weeks?|wks?)['\u2019]?\s*"
    r"(?:pregnant|pregnancy|gestation|of gestation|of pregnancy)", re.I)
FUNDAL_HEIGHT = re.compile(r"(?i)(fundal height )(\d+(?:\.\d+)?)( cm)")
# One clause of a note, so a gestation can be read and rewritten without touching its neighbours.
SENTENCE = re.compile(r"[^.;\n]+")
# One sentence of a note with whatever ends it, so a sentence can be dropped and the rest read on.
SENTENCES_WITH_ENDINGS = re.compile(r"[^.;\n]*[.;\n]|[^.;\n]+")
# The other way round a gestation is written: the weeks after the word rather than before it.
PREGNANCY_AT_WEEKS = re.compile(r"pregnan\w*\s+(?:at|of)\s+\d{1,2}\s*[\s\u2010-\u2015-]*(?:weeks?|wks?)", re.I)
# A sentence looking back at an earlier visit states that visit's gestation, not today's.
RECALLED_VISIT = re.compile(r"\b(?:was|were|had been)\b[^.;]*\b(?:reviewed|seen|attended|booked|recorded|diagnosed)\b"
                            r"|\b(?:days?|weeks?|months?|years?) ago\b|\blast (?:visit|review|admission)\b", re.I)
# A pregnancy that has ended, or a body that has just fed a baby, cannot also be carrying one.
PREGNANCY_ENDS = re.compile(r"miscarriage|abortion|ectopic|delivery|delivered|stillbirth|obstructed labou?r"
                            r"|(?<!pre-)(?<!pre)eclampsia|puerperal|post-?partum ha?emorrhage", re.I)
FULL_TERM_WEEKS = 40
# How far a pregnancy had run when the record shows it ending, where the note does not say: an ectopic
# ruptures in the first weeks and a miscarriage is usually first-trimester, so neither dates a
# conception nine months back.
GESTATION_AT_ENDING_WEEKS = ((re.compile(r"ectopic", re.I), 8),
                             (re.compile(r"miscarriage|abortion", re.I), 10),
                             (re.compile(r"(?<!pre-)(?<!pre)eclampsia", re.I), 34))
INCIDENTAL_ICD10 = "Z33.1"
ANTENATAL_SENTENCE = "She is {weeks} weeks' pregnant by dates and booked for antenatal care."
# The field a visit's story is told in, where the pregnancy belongs alongside it.
NARRATIVE_FIELDS = ("subjective", "history_of_presenting_illness", "hospital_course_narrative", "daily_notes")
# The endings that date a pregnancy back over its whole length, so that the visits through it should
# already have recorded it. An ectopic or a miscarriage ends one too early to expect that.
DELIVERY_ENDS = re.compile(
    r"obstructed labou?r|(?<!pre-)(?<!pre)eclampsia|\bdelivery\b|post-?partum ha?emorrhage|puerperal sepsis", re.I)
# A pregnancy that ended in its first weeks. Grouped apart from deliveries, since a miscarriage and a
# delivery two months apart are two pregnancies, not one ending recorded twice.
EARLY_ENDS = re.compile(r"miscarriage|abortion|ectopic|stillbirth", re.I)
# Before this a pregnancy is not yet knowable: the missed period is what brings a woman in.
PREGNANCY_KNOWABLE_DAYS = 35
# A visit this close to the end is part of the delivery rather than a visit through the pregnancy.
DELIVERY_TAIL_DAYS = 14
# Records of one ending this close together describe the same delivery.
SAME_DELIVERY_DAYS = 60
# Finding a pregnancy on a visit that had prescribed one of these is not a reason to leave the
# pregnancy unrecorded: it is the moment the drug is stopped, and the record should show that.
BLOOD_PRESSURE_TERATOGEN = re.compile(r"lisinopril|enalapril|captopril|ramipril|perindopril"
                                      r"|losartan|valsartan|candesartan|telmisartan", re.I)
WITHDRAWN_IN_PREGNANCY = re.compile(r"atorvastatin|simvastatin|rosuvastatin|pravastatin|warfarin"
                                    r"|valpro|methotrexate|isotretinoin", re.I)
# Methyldopa is the blood-pressure drug of longest standing safety record in pregnancy; a statin or an
# anticoagulant has no pregnancy-safe equivalent and is simply withheld until after delivery.
METHYLDOPA = {"drug_name": "methyldopa", "dosage": 250.0, "dosage_unit": "mg", "route": "oral",
              "frequency": "three times daily", "duration": "until delivery", "adherence_status_verified": True}
SUBSTITUTED_PLAN = "stopped on confirming the pregnancy, methyldopa 250 mg oral three times daily in its place"
WITHDRAWN_PLAN = "stopped on confirming the pregnancy, to be restarted after delivery"
# A visit about a body that has already finished a pregnancy, as distinct from the visit at which the
# pregnancy ended: the first is misplaced inside a pregnancy, the second is what closes it.
# How far a conception may sit from a pregnancy's ending and still be that same pregnancy, given the
# ending's own date is the day it was recorded rather than the hour it happened.
CONCEPTION_SLACK_DAYS = 14.0
PREGNANCY_OVER = re.compile(r"post-?partum|puerper|engorge|lactation|miscarriage|abortion|delivery|delivered", re.I)


def _days_ago(event: Dict[str, Any]) -> float:
    """How many days before today this encounter happened."""
    return parse_date_offset_days_ago(event["metadata"].get("date_offset") or "") or 0.0


def _note_fields(event: Dict[str, Any]) -> Dict[str, str]:
    """The encounter's written note fields."""
    return {key: value for key, value in ((event.get("note") or {}).get("note") or {}).items() if isinstance(value, str)}


def _stamp_weeks(event: Dict[str, Any]) -> Optional[int]:
    """The gestation the incidental pregnancy diagnosis claims, or `None` when there is no such diagnosis."""
    for diagnosis in event["metadata"].get("diagnoses") or []:
        match = INCIDENTAL_DIAGNOSIS.match(diagnosis.get("name") or "")
        if match:
            return int(match.group(1))
    return None


def _narrated_weeks(event: Dict[str, Any]) -> Optional[int]:
    """The gestation the encounter's own narrative states for the day of the visit.

    A sentence recalling an earlier visit carries that visit's gestation, and the incidental stamp
    writes a sentence of its own, so neither is the narrative's own figure.

    Args:
        event: The encounter.

    Returns:
        Weeks of gestation, or `None` when the narrative states none.
    """
    for value in _note_fields(event).values():
        for sentence in SENTENCE.finditer(INCIDENTAL_SENTENCE.sub("", value)):
            match = STATED_GESTATION.search(sentence.group(0))
            if match and not RECALLED_VISIT.search(sentence.group(0)):
                return int(match.group(1))
    return None


def _stated_gestations(event: Dict[str, Any]) -> List[int]:
    """Every gestation the encounter states for the day of the visit.

    A note can state two, and they can disagree: an assessment carrying the incidental stamp's own
    figure and a history that says something else entirely. Reading only the first leaves the
    contradiction in place.

    Args:
        event: The encounter.

    Returns:
        The figures stated, in the order they appear.
    """
    stated = []
    for value in _note_fields(event).values():
        for sentence in SENTENCE.finditer(INCIDENTAL_SENTENCE.sub("", value)):
            match = STATED_GESTATION.search(sentence.group(0))
            if match and not RECALLED_VISIT.search(sentence.group(0)):
                stated.append(int(match.group(1)))
    return stated


def _restate_gestation(text: str, weeks: int) -> str:
    """Put `weeks` on every gestation this text states for today, leaving recalled ones alone.

    Args:
        text: One note field.
        weeks: The gestation the pregnancy the record dates puts this visit at.

    Returns:
        The field with today's figures corrected and its layout untouched.
    """
    def restate(sentence: "re.Match") -> str:
        body = sentence.group(0)
        if RECALLED_VISIT.search(body):
            return body
        return STATED_GESTATION.sub(lambda hit: hit.group(0).replace(hit.group(1), str(weeks), 1), body)

    return SENTENCE.sub(restate, text)


def _conception_days_ago(event: Dict[str, Any], weeks: int) -> float:
    """How many days before today the pregnancy this encounter describes began."""
    return _days_ago(event) + weeks * DAYS_PER_WEEK


def _anchors(events: List[Dict[str, Any]]) -> List[float]:
    """Conception days the record fixes in its own right, the firmest first.

    A pregnancy that ended is dated by an event; a gestation stated in a note is dated by a sentence,
    so where the two disagree the ending is the one to date the rest from.

    Args:
        events: The patient's encounters.

    Returns:
        Conception days before today, endings first.
    """
    ended = _conceptions_that_ended(events)
    narrated = sorted({_conception_days_ago(event, weeks)
                       for event in events for weeks in (_narrated_weeks(event),) if weeks})
    return ended + [day for day in narrated
                    if all(abs(day - fixed) > CONCEPTION_TOLERANCE_DAYS for fixed in ended)]


def _weeks_from(conception_days_ago: float, event: Dict[str, Any]) -> Optional[int]:
    """The gestation this encounter falls at within a pregnancy conceived then, if it falls within one."""
    weeks = round((conception_days_ago - _days_ago(event)) / DAYS_PER_WEEK)
    low, high = GESTATION_BOUNDS_WEEKS
    return weeks if low <= weeks <= high else None


def _restamp(event: Dict[str, Any], weeks: Optional[int]) -> None:
    """Re-date the incidental pregnancy to `weeks`, or remove it when `weeks` is `None`."""
    metadata = event["metadata"]
    if weeks is None:
        metadata["diagnoses"] = [entry for entry in metadata.get("diagnoses") or []
                                 if not INCIDENTAL_DIAGNOSIS.match(entry.get("name") or "")]
    else:
        for entry in metadata.get("diagnoses") or []:
            if INCIDENTAL_DIAGNOSIS.match(entry.get("name") or ""):
                entry["name"] = f"Pregnant state, incidental ({weeks} weeks' gestation)"
    note = (event.get("note") or {}).get("note") or {}
    for key, value in _note_fields(event).items():
        replacement = "" if weeks is None else lambda match: match.group(0).replace(match.group(1), str(weeks), 1)
        note[key] = INCIDENTAL_SENTENCE.sub(replacement, value)


def is_postpartum(event: Dict[str, Any]) -> bool:
    """Whether the encounter treats a body that has already finished a pregnancy."""
    return any(PREGNANCY_OVER.search(entry.get("name") or "") for entry in event["metadata"].get("diagnoses") or [])


def _still_carrying_at(conception_days_ago: float, events: List[Dict[str, Any]]) -> bool:
    """Whether a pregnancy conceived then would still be running at a later postpartum visit."""
    return any(conception_days_ago - PREGNANCY_DAYS < _days_ago(event) < conception_days_ago
               for event in events if is_postpartum(event))


def _resolved_weeks(event: Dict[str, Any], anchors: List[float], events: List[Dict[str, Any]]) -> Optional[int]:
    """The gestation this encounter's incidental stamp should carry, `None` when no pregnancy holds it."""
    if is_postpartum(event):
        return None
    narrated = _narrated_weeks(event)
    if narrated:
        return narrated
    for anchor in anchors:
        weeks = _weeks_from(anchor, event)
        if weeks and not _still_carrying_at(anchor, events):
            return weeks
    return None


def _median_conception(stamped: List[Dict[str, Any]]) -> List[float]:
    """A single conception day for a record that never describes its pregnancy directly."""
    conceptions = sorted(_conception_days_ago(event, _stamp_weeks(event)) for event in stamped)
    return [conceptions[len(conceptions) // 2]] if conceptions else []


def _gestation_at_ending(event: Dict[str, Any]) -> int:
    """How far the pregnancy had run at the visit that ended it."""
    recorded = " ".join(entry.get("name") or "" for entry in event["metadata"].get("diagnoses") or [])
    stated = _narrated_weeks(event)
    if stated:
        return stated
    return next((weeks for pattern, weeks in GESTATION_AT_ENDING_WEEKS if pattern.search(recorded)), FULL_TERM_WEEKS)


def _endings(events: List[Dict[str, Any]], matching: "re.Pattern") -> List[Dict[str, Any]]:
    """The encounters whose diagnoses say a pregnancy ended, oldest first."""
    return sorted((event for event in events
                   if any(matching.search(entry.get("name") or "") for entry in event["metadata"].get("diagnoses") or [])),
                  key=lambda event: -_days_ago(event))


def _ending_groups(events: List[Dict[str, Any]], matching: "re.Pattern") -> List[List[Dict[str, Any]]]:
    """The endings grouped into one entry per pregnancy, oldest pregnancy first.

    An eclamptic delivery and the haemorrhage that follows it are two records of one ending, so
    endings within `SAME_DELIVERY_DAYS` are read as one.

    Args:
        events: The patient's encounters.
        matching: The diagnosis names that count as an ending.

    Returns:
        One list of encounters per pregnancy.
    """
    groups: List[List[Dict[str, Any]]] = []
    for event in _endings(events, matching):
        if groups and abs(_days_ago(groups[-1][0]) - _days_ago(event)) <= SAME_DELIVERY_DAYS:
            groups[-1].append(event)
        else:
            groups.append([event])
    return groups


def _conceptions(events: List[Dict[str, Any]], matching: "re.Pattern") -> List[float]:
    """One conception day per pregnancy that ended, dated from whichever record states a gestation."""
    return sorted(_conception_of(group) for group in _ending_groups(events, matching))


def _conception_of(group: List[Dict[str, Any]]) -> float:
    """The conception day one ending implies, preferring the record that states a gestation."""
    dating = next((event for event in group if _narrated_weeks(event)), group[0])
    return _conception_days_ago(dating, _gestation_at_ending(dating))


def _conceptions_that_ended(events: List[Dict[str, Any]]) -> List[float]:
    """The conception day of every pregnancy the record shows coming to an end.

    A pregnancy dated from the review after the birth counts here with the rest. It is the one
    authoritative list, so a stamp this module writes from such a pregnancy is not then judged
    unsupportable by the sweep that checks the stamps against it.
    """
    return sorted(set(_conceptions(events, DELIVERY_ENDS)) | set(_conceptions(events, EARLY_ENDS))
                  | set(_reviews_after_a_birth(events)))


# The shortest interval between one pregnancy ending and the next conception. Ovulation inside the
# first six weeks after a delivery is essentially unreported, so a record showing one is two
# pregnancies written without reference to each other rather than one woman's history.
MIN_INTERPREGNANCY_DAYS = 42


def _event_index(event: Dict[str, Any]) -> int:
    """The event index the encounter was planned as."""
    return int(event["metadata"].get("event_index") or 0)


def _unsupportable_endings(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Endings whose pregnancy would have had to begin before the previous one finished.

    Args:
        events: The patient's encounters.

    Returns:
        The encounters recording those endings, oldest first.
    """
    unsupportable: List[Dict[str, Any]] = []
    settled: Optional[float] = None
    for group in _ending_groups(events, PREGNANCY_ENDS):
        if settled is not None and settled - _conception_of(group) < MIN_INTERPREGNANCY_DAYS:
            unsupportable.extend(group)
            continue
        settled = min(_days_ago(event) for event in group)
    return unsupportable


def _without_the_visit(segments: List[Dict[str, Any]], dropped: Set[int]) -> List[Dict[str, Any]]:
    """The segments that survive losing those visits, carrying the citations they have left.

    A segment whose only subject was a dropped visit goes with it; one that cited it alongside others
    keeps the rest.

    Args:
        segments: The session's segments.
        dropped: The event indices that no longer exist.

    Returns:
        The surviving segments, corrected in place.
    """
    kept = []
    for segment in segments:
        cited = set(segment.get("linked_emr_event_indices") or [])
        remaining = sorted(cited - dropped)
        if cited & dropped and not remaining:
            continue
        segment["linked_emr_event_indices"] = remaining
        kept.append(segment)
    return kept


def _renumbered(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The segments told their new place in the session, which has to stay a run from one."""
    for position, segment in enumerate(segments, start=1):
        when = segment.get("when")
        if isinstance(when, dict):
            when["segment_position"] = position
    return segments


def _forget_the_visit(seed: Optional[Dict[str, Any]], dropped: Set[int]) -> None:
    """Take dropped visits out of every conversation that cited them.

    A session whose remaining segments no longer add up to a conversation goes entirely: the corpus
    holds every session to a turn band, and a two-turn remnant is not a session anyone had.

    Args:
        seed: The patient's session seed, or `None` when they hold no conversations.
        dropped: The event indices that no longer exist.
    """
    if not seed:
        return
    standing = []
    for session in seed.get("sessions") or []:
        segments = session.get("segments") or []
        kept = _without_the_visit(segments, dropped)
        if len(kept) == len(segments):
            standing.append(session)
            continue
        turns = sum(int(segment.get("estimated_turns") or 0) for segment in kept)
        if turns < MIN_TOTAL_TURNS:
            continue
        session["segments"] = _renumbered(kept)
        session["total_turns"] = turns
        standing.append(session)
    seed["sessions"] = standing


def drop_unsupportable_pregnancies(patient: Dict[str, Any], events: List[Dict[str, Any]],
                                   seed: Optional[Dict[str, Any]]) -> int:
    """Take out the pregnancies a record could not have held, and the talk that depended on them.

    A miscarriage a month after a delivery is not a history; it is two pregnancies generated without
    reference to each other. The encounter recording the later ending goes, with its planned event
    and any conversation segment whose only subject was it, which leaves behind the pregnancies the
    rest of the record can actually date.

    Args:
        patient: The patient's biodata entry, whose timeline loses the planned event.
        events: The patient's encounters, removed from in place.
        seed: The patient's session seed, or `None` when they hold no conversations.

    Returns:
        How many encounters were dropped.
    """
    dropped = {_event_index(event) for event in _unsupportable_endings(events)}
    if not dropped:
        return 0
    events[:] = [event for event in events if _event_index(event) not in dropped]
    patient["expected_event_timeline"] = [item for item in patient.get("expected_event_timeline") or []
                                          if item.get("event_index") not in dropped]
    patient["expected_num_encounters"] = len(events)
    _forget_the_visit(seed, dropped)
    return len(dropped)


def _mentions_a_pregnancy(event: Dict[str, Any]) -> bool:
    """Whether this encounter already says the patient was pregnant."""
    return _stamp_weeks(event) is not None or _narrated_weeks(event) is not None


def _stop_order_in_plan(text: str, drug: str, ending: str) -> str:
    """Rewrite the written plan line for a drug that is being stopped."""
    ordered = re.compile(re.escape(drug) + r" [\d.]+ \S+ \S+ [a-z ]+?(?:,[a-z\- ]+)?(?=[.;\n]|$)", re.I)
    return ordered.sub(f"{drug} {ending}", text)


def withdraw_unsafe_orders(event: Dict[str, Any]) -> int:
    """Stop the drugs that must not continue once the pregnancy is known.

    A blood-pressure drug is replaced by methyldopa, which has the longest safety record in pregnancy.
    A statin or an anticoagulant has no pregnancy-safe equivalent and is withheld until after delivery.

    Args:
        event: One encounter, whose orders and written plan are corrected in place.

    Returns:
        How many orders were stopped.
    """
    substituted, withdrawn, kept = [], [], []
    for order in event.get("medications") or []:
        name = str(order.get("drug_name") or "")
        target = (substituted if BLOOD_PRESSURE_TERATOGEN.search(name)
                  else withdrawn if WITHDRAWN_IN_PREGNANCY.search(name) else kept)
        target.append(name if target is not kept else order)
    if not substituted and not withdrawn:
        return 0
    if substituted and all(str(order.get("drug_name")) != METHYLDOPA["drug_name"] for order in kept):
        kept.append(dict(METHYLDOPA))
    event["medications"] = kept
    note = (event.get("note") or {}).get("note") or {}
    for key, value in _note_fields(event).items():
        for drug in substituted:
            value = _stop_order_in_plan(value, drug, SUBSTITUTED_PLAN)
        for drug in withdrawn:
            value = _stop_order_in_plan(value, drug, WITHDRAWN_PLAN)
        note[key] = value
    return len(substituted) + len(withdrawn)


def _ends_a_pregnancy(event: Dict[str, Any]) -> bool:
    """Whether this visit is where a pregnancy ended, rather than one made during it."""
    return any(PREGNANCY_ENDS.search(entry.get("name") or "")
               for entry in event["metadata"].get("diagnoses") or [])


def _deliveries(events: List[Dict[str, Any]]) -> List[float]:
    """The conception day of every pregnancy the record carries to a delivery."""
    return _conceptions(events, DELIVERY_ENDS)


# A postpartum review is the record of a pregnancy that ended, and it says how long ago -- "a routine
# 3-week follow-up after an uncomplicated vaginal delivery", "postpartum recovery at three weeks". A
# record whose only trace of the birth is that review names no delivery in any diagnosis, so without
# reading it no pregnancy is dated and the nine months of visits before it read as though the patient
# had never been pregnant.
IN_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
WEEKS_SINCE = re.compile(rf"(\d{{1,2}}|{'|'.join(IN_WORDS)})\s*[\s\u2010-\u2015-]*weeks?", re.I)
# The weeks only count when the same sentence is about the birth. A review's history mentions plenty of
# other intervals -- "a 2-week history of cough" -- and reading one of those dates the wrong month.
ABOUT_THE_BIRTH = re.compile(r"post-?partum|puerper|since (?:the )?deliver"
                             r"|after\b[^.;]{0,40}deliver|newborn", re.I)
WEEKS_POSTPARTUM_FIELDS = ("subjective", "assessment", "history_of_presenting_illness")
# Where the review states no interval: the routine postnatal check is at six weeks.
DEFAULT_WEEKS_POSTPARTUM = 6
# A visit that calls the patient a breastfeeding mother is describing somebody who already has the
# baby. Several records carry that as a standing descriptor across years, which cannot all be true of
# one infant, so such a visit is left exactly as written rather than being called pregnant on top.
DESCRIBES_NURSING = re.compile(r"breastfeed\w*|breast[\s\u2010-\u2015-]?feeding|lactating"
                               r"|nursing her|her infant|her baby", re.I)
# A visit that has already asked and answered the question settles it for itself.
DENIES_A_PREGNANCY = re.compile(r"not pregnant|pregnancy test (?:was |is )?negative"
                                r"|denies (?:being |any )?pregnan|no evidence of pregnancy", re.I)


def _weeks_postpartum(event: Dict[str, Any]) -> int:
    """How long after the birth a postpartum review was, from the words the review uses.

    Args:
        event: The postpartum visit.

    Returns:
        The number of weeks, defaulting to the routine check where the review states none.
    """
    note = (event.get("note") or {}).get("note") or {}
    for field in WEEKS_POSTPARTUM_FIELDS:
        for sentence in SENTENCE.findall(str(note.get(field) or "")):
            found = WEEKS_SINCE.search(sentence) if ABOUT_THE_BIRTH.search(sentence) else None
            if found:
                written = found.group(1).lower()
                return IN_WORDS.get(written, 0) or int(written)
    return DEFAULT_WEEKS_POSTPARTUM


def _describes_nursing(event: Dict[str, Any]) -> bool:
    """Whether the visit describes the patient as already feeding her baby."""
    return bool(DESCRIBES_NURSING.search(_written(event)))


def _denies_a_pregnancy(event: Dict[str, Any]) -> bool:
    """Whether the visit records that the patient is not pregnant."""
    return bool(DENIES_A_PREGNANCY.search(_written(event)))


def _written(event: Dict[str, Any]) -> str:
    """Everything one visit's note says, as one string."""
    return json.dumps((event.get("note") or {}).get("note") or {}, ensure_ascii=False)


def _reviews_after_a_birth(events: List[Dict[str, Any]]) -> List[float]:
    """The conception day of every pregnancy whose only record is the review after the birth.

    Args:
        events: The patient's encounters.

    Returns:
        One conception day per such pregnancy, those already dated by a delivery left out.
    """
    dated = _deliveries(events)
    found: List[float] = []
    for event in events:
        if not is_postpartum(event) or _ends_a_pregnancy(event):
            continue
        conception = _days_ago(event) + _weeks_postpartum(event) * DAYS_PER_WEEK + PREGNANCY_DAYS
        if any(abs(conception - other) <= PREGNANCY_DAYS for other in dated + found):
            continue
        found.append(conception)
    return found


def _ended_at(events: List[Dict[str, Any]], conception: float) -> float:
    """How many days ago the pregnancy conceived then ended, so no later visit is called pregnant.

    Args:
        events: The patient's encounters.
        conception: How many days ago the pregnancy began.

    Returns:
        The ending's own day, or zero where the record holds none.
    """
    within = [_days_ago(event) for event in _endings(events, PREGNANCY_ENDS)
              if conception >= _days_ago(event) >= conception - PREGNANCY_DAYS]
    return max(within) if within else 0.0


def record_the_pregnancy(events: List[Dict[str, Any]]) -> int:
    """Note the pregnancy on the visits made during it that never mentioned it.

    A delivery dates a pregnancy backwards over nine months. A visit in those months that says nothing
    about it reads as though the patient were not pregnant at the time.

    Args:
        events: The patient's encounters, corrected in place.

    Returns:
        How many encounters gained the pregnancy.
    """
    recorded = 0
    for conception in _deliveries(events) + _reviews_after_a_birth(events):
        if _still_carrying_at(conception, events):
            continue
        for event in events:
            note = (event.get("note") or {}).get("note") or {}
            field = next((name for name in NARRATIVE_FIELDS if isinstance(note.get(name), str)), None)
            weeks = _weeks_from(conception, event)
            known = (conception - PREGNANCY_KNOWABLE_DAYS >= _days_ago(event)
                     >= max(conception - PREGNANCY_DAYS + DELIVERY_TAIL_DAYS, _ended_at(events, conception)))
            if (weeks is None or field is None or not known or _mentions_a_pregnancy(event)
                    or is_postpartum(event) or _ends_a_pregnancy(event) or _describes_nursing(event)
                    or _denies_a_pregnancy(event)):
                continue
            withdraw_unsafe_orders(event)
            event["metadata"].setdefault("diagnoses", []).append(
                {"name": f"Pregnant state, incidental ({weeks} weeks' gestation)", "icd10_code": INCIDENTAL_ICD10})
            note[field] = _sentence(note[field]) + ANTENATAL_SENTENCE.format(weeks=weeks).lstrip()
            recorded += 1
    return recorded


def _sentence(text: str) -> str:
    """The note field with a full stop and a space ready for the sentence that follows it."""
    stripped = text.rstrip()
    return f"{stripped} " if stripped.endswith((".", "!", "?")) else f"{stripped}. "


def correct_fundal_heights(events: List[Dict[str, Any]]) -> int:
    """Record a fundal height in centimetres rather than the patient's own height.

    Args:
        events: One patient's encounters, corrected in place.

    Returns:
        How many note fields were corrected.
    """
    corrected = 0
    for event in events:
        weeks = _narrated_weeks(event)
        note = (event.get("note") or {}).get("note") or {}
        for key, value in _note_fields(event).items():
            match = FUNDAL_HEIGHT.search(value)
            if not weeks or not match or float(match.group(2)) <= MAX_FUNDAL_HEIGHT_CM:
                continue
            note[key] = value.replace(match.group(0), f"{match.group(1)}{weeks}{match.group(3)}")
            corrected += 1
    return corrected


DAYS_PER_MONTH = 30.44
# A visit for a newborn's mother falls a fortnight or so either side of the pregnancy it belongs to.
POSTPARTUM_GAP_DAYS = 14
BEFORE_CONCEPTION_GAP_DAYS = 30


def _as_offset(days_ago: float) -> str:
    """The date offset a record writes for a visit this many days ago."""
    if days_ago < 45:
        return f"-{max(1, round(days_ago / DAYS_PER_WEEK))} weeks"
    return f"-{round(days_ago / DAYS_PER_MONTH)} months"


def _rehomed_days(conception_days_ago: float, events: List[Dict[str, Any]]) -> float:
    """When a postpartum visit sitting inside this pregnancy belongs instead.

    After the pregnancy ends where that date has already passed and no later pregnancy covers it,
    otherwise before it was conceived, with the earlier baby it must be about.
    """
    after_delivery = conception_days_ago - PREGNANCY_DAYS - POSTPARTUM_GAP_DAYS
    if after_delivery > 0 and not _within_a_pregnancy(after_delivery, events):
        return after_delivery
    return conception_days_ago + BEFORE_CONCEPTION_GAP_DAYS


def _within_a_pregnancy(days_ago: float, events: List[Dict[str, Any]]) -> bool:
    """Whether any pregnancy the record narrates was running on that day."""
    return any(conception - PREGNANCY_DAYS < days_ago < conception
               for event in events for weeks in (_narrated_weeks(event),) if weeks
               for conception in (_conception_days_ago(event, weeks),))


def _redate(event: Dict[str, Any], timeline: List[Dict[str, Any]], days_ago: float) -> None:
    """Move one encounter, and the plan item that expects it, to a new date."""
    offset = _as_offset(days_ago)
    event["metadata"]["date_offset"] = offset
    for item in timeline:
        if item.get("event_index") == event["metadata"]["event_index"]:
            item["planned_date_offset"] = offset


def rehome_postpartum_visits(events: List[Dict[str, Any]], timeline: List[Dict[str, Any]]) -> int:
    """Move a visit about a newborn out of the middle of a pregnancy that was still being carried.

    Args:
        events: The patient's encounters, corrected in place.
        timeline: The patient's expected event timeline, corrected in place.

    Returns:
        How many encounters were moved.
    """
    moved = 0
    # The pregnancies are dated once, before anything moves: a move changes what the record dates, and
    # re-reading it mid-pass lets two visits push each other back and forth for ever.
    conceptions, placed = _anchors(events), list(events)
    earliest = max(conceptions, default=0.0)
    for event in placed:
        if not is_postpartum(event) or _narrated_weeks(event) or _ends_a_pregnancy(event):
            continue
        days = _days_ago(event)
        # A visit already older than every pregnancy the record dates is left where it is. Moving it
        # forward costs the conversations that cite it, and walking it further back is how a record
        # describing more conceptions than a person could have had moved the same visit on every run.
        if days >= earliest:
            continue
        carrying = next((conception for conception in conceptions
                         if conception - PREGNANCY_DAYS < days < conception), None)
        if carrying is None:
            continue
        _redate(event, timeline, _rehomed_days(carrying, placed))
        moved += 1
    return moved


# A visit can say "pregnancy" in its ICD code rather than in the diagnosis it spells out: O24 is
# diabetes in pregnancy, and the word never appears in the name.
PREGNANCY_ICD_PREFIXES = ("O0", "O1", "O2", "O3", "O4", "Z33", "Z34", "Z35", "Z36")
# A note that assesses "current pregnancy, early gestation" has recorded the pregnancy as surely as
# an obstetric code would, and a teratogen has to come off either way.
PREGNANCY_IN_PROSE = re.compile(r"\b(?:currently pregnant|current pregnancy|is pregnant|antenatal|"
                                r"in pregnancy|of pregnancy|weeks'? gestation|gravid)\b", re.I)


def _recorded_as_pregnant(event: Dict[str, Any]) -> bool:
    """Whether this encounter records the patient as pregnant, by name, by code, or in the note."""
    entries = event["metadata"].get("diagnoses") or []
    if any("pregnan" in str(entry.get("name") or "").lower() for entry in entries):
        return True
    if any(str(entry.get("icd10_code") or "").startswith(PREGNANCY_ICD_PREFIXES) for entry in entries):
        return True
    if _narrated_weeks(event) is not None:
        return True
    return any(PREGNANCY_IN_PROSE.search(value) for value in _note_fields(event).values())


def strip_gestation_after_an_ending(events: List[Dict[str, Any]]) -> int:
    """Take a current gestation out of a visit that happened after a pregnancy ended.

    A visit five days after a postpartum haemorrhage described the patient as forty-one weeks pregnant,
    and one twenty-four days after an eclamptic delivery had her at thirty-eight. The visit's own note
    says nothing about having given birth, so the visit does not read as postpartum on its own -- but
    the record does, because the ending is right there before it.

    Only a gestation that cannot be a new pregnancy comes out. A woman delivered two years ago and
    twenty weeks pregnant today is carrying again, which is ordinary; what is impossible is a gestation
    whose own conception falls before the ending, because that pregnancy is the one that ended.

    Args:
        events: The patient's encounters, corrected in place.

    Returns:
        How many visits were corrected.
    """
    ended_at = sorted(_days_ago(event) for event in _endings(events, PREGNANCY_ENDS))
    if not ended_at:
        return 0
    corrected = 0
    for event in events:
        weeks = _stamp_weeks(event) or _narrated_weeks(event) or _weeks_after_the_word(event)
        if weeks is None or _ends_a_pregnancy(event):
            continue
        conceived = _conception_days_ago(event, weeks)
        # Days here count backwards from today, so a conception further back than an ending is a
        # larger number and a visit after it is a smaller one. The slack belongs to the conception,
        # whose day is the day the ending was recorded rather than the hour it happened; the visit
        # needs none, because a woman is thirty-four weeks pregnant on the day she delivers at
        # thirty-four weeks and that visit is the pregnancy's own.
        if not any(conceived > ending + CONCEPTION_SLACK_DAYS and _days_ago(event) < ending
                   for ending in ended_at):
            continue
        _restamp(event, None)
        note = (event.get("note") or {}).get("note") or {}
        for field, value in _note_fields(event).items():
            without = _without_gestation_sentences(value)
            if without != value:
                note[field] = without
        corrected += 1
    return corrected


def _weeks_after_the_word(event: Dict[str, Any]) -> Optional[int]:
    """A gestation written the other way round -- "pregnancy at 41 weeks" -- which the stamp misses."""
    for value in _note_fields(event).values():
        found = PREGNANCY_AT_WEEKS.search(value)
        if found:
            digits = re.search(r"\d{1,2}", found.group(0))
            return int(digits.group(0)) if digits else None
    return None


def _without_gestation_sentences(text: str) -> str:
    """The same prose with every sentence that states a gestation taken out.

    Args:
        text: One note field.

    Returns:
        The prose, tidied where a sentence was removed.
    """
    kept = [sentence for sentence in SENTENCES_WITH_ENDINGS.findall(text)
            if not STATED_GESTATION.search(sentence) and not PREGNANCY_AT_WEEKS.search(sentence)]
    settled = "".join(kept)
    return re.sub(r"\s{2,}", " ", settled).strip() if settled.strip() else ""


def strip_gestation_from_postpartum_visits(events: List[Dict[str, Any]]) -> int:
    """Take a current gestation out of a visit about a body that has finished a pregnancy.

    A note treating engorged breasts in a woman who is feeding her baby, which also describes her as
    ten weeks pregnant, has two pregnancies in one sentence. The visit is about the one that ended, so
    the gestation belongs to the other and comes out.

    Args:
        events: The patient's encounters, corrected in place.

    Returns:
        How many note fields were corrected.
    """
    corrected = 0
    for event in events:
        if not is_postpartum(event) or _ends_a_pregnancy(event):
            continue
        note = (event.get("note") or {}).get("note") or {}
        for field, value in _note_fields(event).items():
            without = GESTATION_CLAUSE.sub("", value)
            if without != value:
                note[field] = re.sub(r"\s+([.,;])", r"\1", re.sub(r"\s{2,}", " ", without)).strip()
                corrected += 1
    return corrected


def _dating_anchors(events: List[Dict[str, Any]]) -> List[float]:
    """The conceptions to read every stated gestation against, fixed before anything is rewritten.

    A pregnancy that ended is dated by an event, so it comes first. Where the record only narrates, the
    median of the conceptions its own figures imply stands for the pregnancy: a median is not moved by
    the outliers being brought onto it, which is what stops two notes rewriting each other for ever.

    Args:
        events: The patient's encounters.

    Returns:
        Conception days before today, the endings first.
    """
    ended = _conceptions_that_ended(events)
    narrated = _clustered([_conception_days_ago(event, weeks)
                           for event in events for weeks in _stated_gestations(event)])
    return ended + [day for day in narrated
                    if all(abs(day - fixed) > CONCEPTION_TOLERANCE_DAYS for fixed in ended)]


def _clustered(days: List[float]) -> List[float]:
    """One conception day per group of figures that could be describing the same pregnancy.

    Args:
        days: Conception days implied by the record's own figures.

    Returns:
        The median of each group, oldest group first.
    """
    groups: List[List[float]] = []
    for day in sorted(days):
        if groups and day - groups[-1][-1] <= PREGNANCY_DAYS:
            groups[-1].append(day)
        else:
            groups.append([day])
    return [group[len(group) // 2] for group in groups]


def redate_narrated_gestations(events: List[Dict[str, Any]]) -> int:
    """Correct a gestation a note states that no pregnancy in the record can hold.

    Two visits five months apart cannot both be at ten weeks. Where the record fixes a conception --
    through a delivery, a miscarriage, or a gestation stated elsewhere -- and a note's own figure
    fits none of them, the figure is brought onto the pregnancy the patient was actually carrying.

    Args:
        events: The patient's encounters, corrected in place.

    Returns:
        How many note fields were corrected.
    """
    anchors = _dating_anchors(events)
    corrected = 0
    for event in events:
        stated = _stated_gestations(event)
        if not stated or _ends_a_pregnancy(event):
            continue
        carrying = next((anchor for anchor in anchors if _weeks_from(anchor, event)), None)
        if carrying is None:
            continue
        # A figure within the tolerance is this pregnancy written a few days out, which is how dates
        # are written; rewriting it would only chase the rounding from one pass to the next.
        if all(abs(_conception_days_ago(event, weeks) - carrying) <= CONCEPTION_TOLERANCE_DAYS
               for weeks in stated):
            continue
        fitting = _weeks_from(carrying, event)
        note = (event.get("note") or {}).get("note") or {}
        for field, value in _note_fields(event).items():
            rewritten = _restate_gestation(value, fitting)
            if rewritten != value:
                note[field] = rewritten
                corrected += 1
    return corrected


def stop_teratogens_in_pregnancy(events: List[Dict[str, Any]]) -> int:
    """Stop the drugs that must not continue, on every visit the record shows was during a pregnancy.

    The withdrawal used to run only where this script was itself adding the pregnancy, which left a
    teratogen standing wherever the pregnancy had been recorded by something else.

    Args:
        events: The patient's encounters, corrected in place.

    Returns:
        How many orders were stopped.
    """
    stopped = 0
    for event in events:
        if _recorded_as_pregnant(event) and not is_postpartum(event):
            stopped += withdraw_unsafe_orders(event)
    return stopped


def correct_patient(events: List[Dict[str, Any]], timeline: List[Dict[str, Any]]) -> Counter:
    """Put every pregnancy mention in one patient's record on the same pregnancy.

    Args:
        events: The patient's encounters, corrected in place.
        timeline: The patient's expected event timeline, corrected in place.

    Returns:
        Counts of stamps re-dated, dropped, visits moved, and fundal heights corrected.
    """
    counts: Counter = Counter()
    counts["fundal heights corrected"] += correct_fundal_heights(events)
    counts["postpartum visits moved"] += rehome_postpartum_visits(events, timeline)
    counts["teratogens stopped for a recorded pregnancy"] += stop_teratogens_in_pregnancy(events)
    counts["gestations taken out of postpartum visits"] += strip_gestation_from_postpartum_visits(events)
    counts["gestations taken out of visits after a pregnancy ended"] += strip_gestation_after_an_ending(events)
    counts["gestations brought onto the pregnancy the record dates"] += redate_narrated_gestations(events)
    counts.update(_redate_stamps(events))
    counts["pregnancies noted on the visits during them"] += record_the_pregnancy(events)
    return counts


def _redate_stamps(events: List[Dict[str, Any]]) -> Counter:
    """Move every incidental pregnancy onto the pregnancy the record describes, or take it off."""
    counts: Counter = Counter()
    stamped = [event for event in events if _stamp_weeks(event) is not None]
    if not stamped:
        return counts
    anchors = _anchors(events) or _median_conception(stamped)
    for event in stamped:
        weeks = _resolved_weeks(event, anchors, events)
        if weeks == _stamp_weeks(event):
            continue
        counts["stamps dropped" if weeks is None else "stamps re-dated"] += 1
        _restamp(event, weeks)
    return counts


def run_cohort(name: str, dry_run: bool) -> Counter:
    """Correct every pregnancy timeline in one cohort.

    Args:
        name: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts of the corrections made.
    """
    emr_file, patients_file, seeds_file = COHORT_FILES[name]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    counts: Counter = Counter()
    for patient in patients:
        events = emr.get(patient["mrn_no"]) or []
        counts["pregnancies the record could not hold dropped"] += drop_unsupportable_pregnancies(
            patient, events, seeds.get(patient["mrn_no"]))
        counts.update(correct_patient(events, patient.get("expected_event_timeline") or []))
    if not dry_run:
        for filename, payload in ((emr_file, emr), (patients_file, patients), (seeds_file, seeds)):
            write(DATA_DIR / filename, payload)
    return counts


def main() -> None:
    """Correct pregnancy timelines across the cohorts named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=(*COHORT_FILES, "both"), default="both")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES if args.cohort == "both" else (args.cohort,):
        counts = run_cohort(cohort, args.dry_run)
        print(f"{cohort}: {sum(counts.values())} corrections")
        for label, count in counts.most_common():
            print(f"  {count:4d}  {label}")


if __name__ == "__main__":
    main()
