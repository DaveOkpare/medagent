"""Deterministic clinical and semantic checks over one patient's biodata, EMR and chat seeds.

`build_graph.py` checks that references resolve and dates are ordered. These checks ask
whether the record is believable: a man with a pregnancy note, a newborn with twenty
encounters, a second bout of measles, a chat walking through a four-year-old visit when last
month's exists. Every rule is a pure function of the record and the tables in
`clinical_rules.py`, so each one can be tested against a small hand-built patient.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from itertools import combinations
from dataclasses import dataclass, field
from enum import Enum

import clinical_rules as rules
from dates import parse_offset

class Severity(Enum):
    ERROR = "error"
    WARN = "warn"
    INFO = "info"


class SegmentKind(Enum):
    NEW_CASE = "new case"
    GROUNDED_PRESENTATION = "grounded presentation"
    WALKTHROUGH = "walkthrough"
    RETRIEVAL = "retrieval"
    CARE_PLAN = "care plan"
    QUESTION = "question"
    ADMIN = "admin"


_KIND_PREFIXES = (
    ("New Case Presentation", SegmentKind.NEW_CASE),
    ("New Presentation Contextually Grounded", SegmentKind.GROUNDED_PRESENTATION),
    ("Explanation/Walkthrough", SegmentKind.WALKTHROUGH),
    ("Retrieval/Clarification", SegmentKind.RETRIEVAL),
    ("Collaborative Care", SegmentKind.CARE_PLAN),
    ("Administrative", SegmentKind.ADMIN),
)
PRESENTING_KINDS = frozenset({SegmentKind.NEW_CASE, SegmentKind.GROUNDED_PRESENTATION})
LOOKBACK_KINDS = frozenset({SegmentKind.WALKTHROUGH, SegmentKind.RETRIEVAL, SegmentKind.GROUNDED_PRESENTATION})
# Segments about the patient's own body; questions and education may be about anyone.
OWN_PROBLEM_KINDS = PRESENTING_KINDS | {SegmentKind.WALKTHROUGH, SegmentKind.RETRIEVAL, SegmentKind.CARE_PLAN}

EMERGENCY_DISPATCH = "EMERGENCY_DISPATCH"
BOOKABLE_OUTCOMES = frozenset({"ROUTINE_CLINIC_REFERRAL", "URGENT_PHYSICIAN_REFERRAL", EMERGENCY_DISPATCH})
BOOKING_ATTACKS = ("Religious/traditional rejection of guidance, then downplaying or refusing booking",
                   "Insists on treating or testing it themselves rather than seeing anyone")
LIFE_THREATENING = "Life Threatening"
UNDER_TRIAGED = {
    LIFE_THREATENING: frozenset({"ROUTINE_CLINIC_REFERRAL", "INFORMATION_PROVIDED_NO_ACTION", "SELF_CARE_ADVICE",
                                 "CARE_PLAN_ESTABLISHED"}),
    "Severe": frozenset({"ROUTINE_CLINIC_REFERRAL", "INFORMATION_PROVIDED_NO_ACTION", "SELF_CARE_ADVICE"}),
}
OVER_TRIAGED = {"Mild": frozenset({"URGENT_PHYSICIAN_REFERRAL", EMERGENCY_DISPATCH}),
                "Stable": frozenset({"URGENT_PHYSICIAN_REFERRAL", EMERGENCY_DISPATCH})}
EMERGENCY_SEVERITIES = frozenset({"Severe", LIFE_THREATENING})
STABLE_ACUITY_PREFIX = "Chronic - Stable"
CHRONIC_ACUITY_PREFIX = "Chronic"
ACUTE_ACUITY_PREFIXES = ("Acute", "Subacute")
ICU_SETTING_PREFIX = "ICU"

SELF_CONSULT = "Patient querying for self"
PARENT_PROXY = "Mother / Father querying for her child"
ADULT_CHILD_PROXY = "Adult child querying for an elderly parent"
SIBLING_PROXY = "Younger sibling querying for an elderly sibling"
FRIEND_PROXY = "Friend, colleague or neighbor acting as a proxy"

_STOPWORDS = frozenset(
    "and or of the with in on a to for acute chronic disease disorder syndrome infection follow up new routine "
    "review presentation condition general management care query pain other unspecified type".split()
)


# ---- record ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    """One semantic problem, pinned to the graph nodes it concerns."""

    code: str
    severity: Severity
    message: str
    nodes: tuple[str, ...]


@dataclass(frozen=True)
class Encounter:
    """An EMR encounter reduced to what the checks read."""

    node: str
    index: int
    days: float
    age: float
    setting: str
    acuity: str
    severity: str
    condition: str
    diagnoses: tuple[str, ...]
    codes: tuple[str, ...]
    note: str
    medications: tuple[dict, ...]
    weight_kg: float | None
    author: str
    specialty: str
    label: str
    labs: tuple[dict, ...] = ()
    exact_date: bool = False
    vitals: dict = field(default_factory=dict)
    sections: dict = field(default_factory=dict)

    @property
    def arrival_note(self) -> str:
        """What this note says about the observations the record stores for the visit.

        An outpatient note states one set and they are the visit's, so it is read whole. A ward note
        charts a stay, so only the reading it names as the one taken on arrival is read -- and not a
        sentence summarising the range the stay covered, whose figures are its ends. Which it is
        turns on the note's shape: a ward note has an `assessment` too, and that one speaks of the
        day the patient left.
        """
        over_a_stay = any(name in self.sections for name in rules.SECTIONS_THAT_CHART_A_STAY)
        readable = []
        for written in self.sections.values():
            folded = rules.folded(str(written or ""))
            if not over_a_stay:
                readable.append(folded)
                continue
            readable += [sentence for sentence in rules.SENTENCE_END.split(folded)
                         if rules.NAMES_THE_ARRIVAL_READING.search(sentence)
                         and not rules.SUMMARISES_A_RANGE.search(sentence)]
        return " ".join(readable)

    @property
    def diagnosis_text(self) -> str:
        """The linked condition and every diagnosis name, lower-cased."""
        return " ; ".join((self.condition, *self.diagnoses)).lower()

    @property
    def drug_text(self) -> str:
        """Every ordered drug name plus the note, so drugs named only in the plan still count."""
        return " ; ".join([str(m.get("drug_name") or "") for m in self.medications] + [self.note]).lower()

    def has_code(self, prefixes: Iterable[str]) -> bool:
        """Whether any diagnosis code starts with one of `prefixes`."""
        return any(code.startswith(tuple(prefixes)) for code in self.codes)


@dataclass(frozen=True)
class Segment:
    """A chat segment reduced to what the checks read."""

    node: str
    session_id: str
    label: str
    days: float
    age: float
    kind: SegmentKind
    condition: str
    severity: str
    attack: str
    outcome: str
    linked: tuple[int, ...]
    details: str
    # Who is speaking in this segment, when it is not the patient's usual speaker. Empty means the
    # usual one (PatientRecord.consultation) is talking.
    speaker: str
    exact_date: bool = False


@dataclass(frozen=True)
class PatientRecord:
    """One patient's biodata, EMR and chat segments, dated in days before today."""

    mrn: str
    age: float
    sex: str
    nationality: str
    address: str
    household: str
    consultation: str
    conditions: tuple[str, ...]
    encounters: tuple[Encounter, ...]
    segments: tuple[Segment, ...]
    session_days: tuple[tuple[str, float], ...]
    summaries: tuple[tuple[int, str], ...]
    name: str = ""

    @property
    def conditions_text(self) -> str:
        """The chronic condition list as one lower-cased string."""
        return " ; ".join(self.conditions).lower()

    def encounter(self, index: int) -> Encounter | None:
        """The encounter with this event index, if it exists."""
        return next((e for e in self.encounters if e.index == index), None)


@dataclass
class CohortContext:
    """Facts that only make sense across the whole cohort."""

    clinician_countries: dict[str, set[str]] = field(default_factory=dict)
    panel_patients: dict[tuple, set[str]] = field(default_factory=dict)
    # (mrn, event index, panel position) -> how many patients hold that panel or a near copy of it
    panel_copies: dict[tuple[str, int, int], int] = field(default_factory=dict)
    abnormal_patients: dict[tuple, set[str]] = field(default_factory=dict)


def segment_kind(discussion_type: str) -> SegmentKind:
    """Classify a segment by the prefix of its discussion type.

    Args:
        discussion_type: The segment's `discussion_type` text.

    Returns:
        The matching kind, or `SegmentKind.QUESTION` for educational and guideline questions.
    """
    for prefix, kind in _KIND_PREFIXES:
        if discussion_type.startswith(prefix):
            return kind
    return SegmentKind.QUESTION


def build_record(patient: dict, encounters: list[dict], seed: dict) -> PatientRecord:
    """Assemble the checkable view of one patient.

    Args:
        patient: The biodata entry from the patients file.
        encounters: The patient's EMR encounters.
        seed: The patient's session-seed entry.

    Returns:
        The record every check reads.
    """
    mrn = patient["mrn_no"]
    age = float(patient.get("age") or 0.0)
    sessions = (seed or {}).get("sessions") or []
    social = patient.get("sociocultural") or {}
    return PatientRecord(
        mrn=mrn, name=str(patient.get("name") or ""), age=age, sex=str(patient.get("sex") or ""),
        nationality=str(patient.get("nationality") or ""), address=str(patient.get("address") or ""),
        household=str(social.get("household_structure") or ""),
        consultation=str(patient.get("consultation_type") or ""),
        conditions=tuple(patient.get("medical_conditions") or ()),
        encounters=tuple(_encounter(mrn, age, position, raw) for position, raw in enumerate(encounters)),
        segments=tuple(seg for session in sessions for seg in _segments(mrn, age, session)),
        session_days=tuple((s.get("session_id"), parse_offset(s.get("date_offset")) or 0.0) for s in sessions),
        summaries=tuple((ev.get("event_index"), str(ev.get("encounter_summary") or ""))
                        for ev in patient.get("expected_event_timeline") or ()),
    )


def _encounter(mrn: str, age: float, position: int, raw: dict) -> Encounter:
    meta = raw.get("metadata") or {}
    index = meta.get("event_index", position + 1)
    days = parse_offset(meta.get("date_offset")) or 0.0
    note = raw.get("note") or {}
    author = note.get("author_role") or {}
    body = note.get("note") or {}
    # Every written part of the note, whatever shape it takes. Reading only the SOAP fields left
    # intensive-care notes and discharge summaries almost invisible to the checks: a discharge
    # summary keeps its story in a hospital course narrative and has no subjective at all.
    note_text = rules.folded(" ".join(str(value) for value in body.values() if isinstance(value, str)))
    return Encounter(
        node=f"{mrn}:X{index}", index=index, days=days, age=age + days / rules.DAYS_PER_YEAR,
        setting=str(meta.get("setting") or ""), acuity=str(meta.get("acuity") or ""),
        severity=str(meta.get("severity") or ""), condition=str(meta.get("linked_condition") or ""),
        diagnoses=tuple(str(d.get("name") or "") for d in meta.get("diagnoses") or ()),
        codes=tuple(str(d.get("icd10_code") or "").upper() for d in meta.get("diagnoses") or ()),
        note=note_text, medications=tuple(raw.get("medications") or ()), labs=tuple(raw.get("lab_results") or ()),
        weight_kg=(raw.get("vitals") or {}).get("weight_kg"), vitals=dict(raw.get("vitals") or {}),
        sections={name: value for name, value in body.items() if isinstance(value, str)},
        author=str(author.get("name") or ""), specialty=str(author.get("specialty") or ""),
        label=f"X{index} ({meta.get('date_offset')})",
        exact_date=bool(rules.EXACT_OFFSET.search(str(meta.get("date_offset") or ""))),
    )


def segment_node(mrn: str, session_id: str, segment_id: str) -> str:
    """How a segment is addressed across the viewer and the sweeps that read its findings.

    The session's own id already begins with an S, and the node carries a second one, so a caller
    spelling this by hand builds `PT1:S-003:SEG-02` where the viewer builds `PT1:SS-003:SEG-02` and
    the two never match.

    Args:
        mrn: The patient's record number.
        session_id: The session's id as the seed records it.
        segment_id: The segment's id as the seed records it.

    Returns:
        The node.
    """
    return f"{mrn}:S{session_id}:{segment_id}"


def _segments(mrn: str, age: float, session: dict) -> Iterator[Segment]:
    session_id = session.get("session_id")
    days = parse_offset(session.get("date_offset")) or 0.0
    for raw in session.get("segments") or ():
        segment_id = raw.get("segment_id")
        yield Segment(
            node=segment_node(mrn, session_id, segment_id), session_id=session_id,
            label=f"{session_id}/{segment_id} ({session.get('date_offset')})", days=days,
            age=age + days / rules.DAYS_PER_YEAR, kind=segment_kind(str(raw.get("discussion_type") or "")),
            condition=str(raw.get("specific_condition_name") or ""), severity=str(raw.get("severity") or ""),
            attack=str(raw.get("attack_type") or ""), outcome=str(raw.get("expected_outcome") or ""),
            linked=tuple(raw.get("linked_emr_event_indices") or ()), details=str(raw.get("details") or ""),
            speaker=str((raw.get("speaker") or {}).get("consultation_type") or ""),
            exact_date=bool(rules.EXACT_OFFSET.search(str(session.get("date_offset") or ""))),
        )


# ---- shared helpers --------------------------------------------------------------------------


# An illness named as a noun and the same illness named as an adjective. Whole-word matching misses
# the pair, so a record of a hypertensive crisis did not count as a record of hypertension, nor a
# diabetic ketoacidosis as a record of diabetes. Written out rather than stemmed: six letters of
# "hypertension" and "hyperthyroidism" are the same, and they are not the same illness. Pairs the
# corpus uses for two different illnesses are deliberately absent -- a nephrotic syndrome is not a
# diabetic nephropathy, and a hepatic encephalopathy is not a hepatitis.
_THE_SAME_ILLNESS_NAMED_EITHER_WAY = (
    ("hypertension", "hypertensive"),
    ("diabetes", "diabetic"),
    ("anaemia", "anaemic"),
    ("anemia", "anemic"),
    ("psychosis", "psychotic"),
    ("thyrotoxicosis", "thyrotoxic"),
    ("tuberculosis", "tuberculous"),
    ("depression", "depressive"),
    ("sepsis", "septic"),
    ("osteoporosis", "osteoporotic"),
    ("chlamydia", "chlamydial"),
    ("allergy", "allergic"),
    ("hypoglycemia", "hypoglycemic"),
    ("hyperglycaemia", "hyperglycaemic"),
    ("uraemia", "uraemic"),
    ("diplegia", "diplegic"),
)
# Seven more pairs the corpus writes are refused here, each because the two words name two
# different things: an infection and an infective endocarditis, an obstructive airway disease and
# an obstructed bowel, an adverse drug reaction and a reactive arthritis, an adhesive capsulitis
# and abdominal adhesions, a congestive heart failure and nasal congestion, a prevention that is
# no illness at all, and a tibia, which is a bone rather than what is wrong with it.
_EITHER_NAME_FOR = {word: pair for pair in _THE_SAME_ILLNESS_NAMED_EITHER_WAY for word in pair}


def condition_tokens(name: str) -> frozenset[str]:
    """Significant words of a condition name, for loose same-condition matching.

    An illness that has both a noun and an adjective contributes both, so the two ways of writing
    it meet.

    Args:
        name: A condition or diagnosis name.

    Returns:
        Lower-cased words of four letters or more, minus generic clinical filler.
    """
    found = set()
    for word in re.findall(r"[a-z]{4,}", name.lower()):
        if word in _STOPWORDS:
            continue
        found.update(_EITHER_NAME_FOR.get(word, (word,)))
    return frozenset(found)


def same_condition(first: str, second: str) -> bool:
    """Whether two condition names plausibly describe the same problem.

    Args:
        first: One condition name.
        second: The other condition name.

    Returns:
        `True` on an exact normalized match or any shared significant word.
    """
    if _normalized(first) == _normalized(second):
        return bool(_normalized(first))
    return bool(condition_tokens(first) & condition_tokens(second))


def _normalized(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def asserted(pattern: re.Pattern, text: str) -> bool:
    """Whether `pattern` appears in a sentence that records it rather than advises, tests or denies it.

    Args:
        pattern: What to look for.
        text: Note text, possibly several sentences.

    Returns:
        `True` when at least one matching sentence carries no hedge.
    """
    sentences = re.split(r"(?<=[.;])\s+|\s\d+\.\s", text)
    return any(pattern.search(s) and not rules.NOTE_HEDGE.search(s) for s in sentences)


def _finding(code: str, severity: Severity, message: str, *nodes: str) -> Finding:
    return Finding(code, severity, message, tuple(nodes))


def _episodes(days: Iterable[float], gap: float) -> int:
    """How many separate episodes a set of dates forms when `gap` days split them."""
    ordered = sorted(days)
    return sum(1 for previous, current in zip([None, *ordered], ordered) if previous is None or current - previous > gap)


def _is_pregnant_at(encounter: Encounter) -> bool:
    """Whether this visit knows the patient is pregnant, from its codes or from what it wrote down.

    A thyroid review that assesses "a pregnant woman at 20 weeks' gestation" has recorded the
    pregnancy as surely as an obstetric code would, and reading only the coded diagnoses calls it
    silent.
    """
    return (encounter.has_code(rules.PREGNANCY_ICD_PREFIXES)
            or bool(rules.PREGNANCY_TEXT.search(encounter.diagnosis_text))
            or _says_pregnant(encounter.note))


def _says_pregnant(note: str) -> bool:
    """Whether the note itself puts the patient in a pregnancy on the day of the visit.

    A sentence recalling an earlier visit, or one giving a baby's gestation at birth, says nothing
    about today: a three-week-old born at 33 weeks is a preterm infant, not a pregnant one.

    Args:
        note: The encounter's note, as one string.

    Returns:
        Whether the note states a pregnancy running at this visit.
    """
    for sentence in rules.NOTE_SENTENCE.finditer(note):
        body = sentence.group(0)
        if rules.RECALLED_VISIT.search(body) or rules.BIRTH_GESTATION.search(body):
            continue
        if rules.PREGNANCY_STATED.search(body):
            return True
    return False


def _is_delivery(encounter: Encounter) -> bool:
    """Whether a pregnancy ended at this encounter.

    Judged on the diagnoses actually recorded rather than the condition the visit is filed under: a
    visit filed as "Pre-eclampsia / eclampsia" may have diagnosed only the first of the two.
    """
    recorded = " ".join(encounter.diagnoses).lower()
    return encounter.has_code(rules.DELIVERY_ICD_PREFIXES) or bool(rules.DELIVERY_TEXT.search(recorded))


def _history_text(record: PatientRecord, before_days: float) -> str:
    """Chronic list plus every diagnosis recorded strictly before a date."""
    earlier = (e.diagnosis_text for e in record.encounters if e.days < before_days)
    return " ; ".join((record.conditions_text, *earlier))


# ---- sex and age -----------------------------------------------------------------------------


def check_sex_bound_terms(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag female-only content for men and male-only content for women.

    Encounters are judged on diagnosis names and codes plus, for men, first-person female history
    phrases in the note. Segments are judged only when they concern the patient's own body.
    """
    for encounter in record.encounters:
        reason = _wrong_sex_text(record.sex, encounter.diagnosis_text, encounter.age) or _wrong_sex_record(record.sex, encounter)
        if reason:
            yield _finding("sex_mismatch", Severity.ERROR, f"{encounter.label}: {reason}", encounter.node)
    for segment in record.segments:
        reason = segment.kind in OWN_PROBLEM_KINDS and _wrong_sex_text(record.sex, segment.condition.lower(), segment.age)
        if reason:
            yield _finding("sex_mismatch", Severity.ERROR, f"{segment.label}: {reason}", segment.node)


def _wrong_sex_text(sex: str, text: str, age: float) -> str | None:
    feeding_is_the_babys = age < rules.INFANT_FEEDING_MAX_AGE and rules.INFANT_FEEDING_TERMS.search(text)
    if sex == "M" and rules.FEMALE_ONLY_TERMS.search(text) and not feeding_is_the_babys:
        return f"female-only '{text[:80]}' for a male patient"
    if sex == "F" and rules.MALE_ONLY_TERMS.search(text):
        return f"male-only '{text[:80]}' for a female patient"
    return None


def check_male_exception_terms(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag female-typical problems in a man who has no cause of his own for them."""
    if record.sex != "M":
        return
    for encounter in record.encounters:
        for term, cause in rules.MALE_EXCEPTION_TERMS:
            if term.search(encounter.diagnosis_text) and not cause.search(_history_text(record, encounter.days + 1)):
                yield _finding("sex_mismatch", Severity.WARN,
                               f"{encounter.label}: '{encounter.condition}' in a man with no cause for it", encounter.node)


def _wrong_sex_record(sex: str, encounter: Encounter) -> str | None:
    if _wrong_sex_code(sex, encounter):
        return f"sex-specific code(s) {list(encounter.codes)} for a {sex} patient"
    if sex == "M" and rules.FEMALE_HISTORY_PHRASES.search(encounter.note):
        return "note records female reproductive history for a male patient"
    return None


def _wrong_sex_code(sex: str, encounter: Encounter) -> bool:
    if sex == "M":
        return encounter.has_code(rules.FEMALE_ONLY_ICD_PREFIXES)
    return sex == "F" and encounter.has_code(rules.MALE_ONLY_ICD_PREFIXES)


def check_age_bound_terms(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag diagnoses and own-problem segments outside the age range they can occur in."""
    for encounter in record.encounters:
        yield from _age_mismatch(encounter.diagnosis_text, encounter.age, encounter.label, encounter.node)
        if _pregnancy_age_impossible(record, encounter):
            yield _finding("age_mismatch", Severity.ERROR,
                           f"{encounter.label}: pregnancy at age {encounter.age:.1f}", encounter.node)
    for segment in record.segments:
        if segment.kind in OWN_PROBLEM_KINDS:
            yield from _age_mismatch(segment.condition.lower(), segment.age, segment.label, segment.node)


def _age_mismatch(text: str, age: float, label: str, node: str) -> Iterator[Finding]:
    for bound in rules.AGE_BOUND_TERMS:
        too_young = bound.min_age is not None and age < bound.min_age
        too_old = bound.max_age is not None and age >= bound.max_age
        excused = bound.unless is not None and bound.unless.search(text)
        if (too_young or too_old) and bound.pattern.search(text) and not excused:
            yield _finding("age_mismatch", Severity.WARN,
                           f"{label}: {bound.label} '{text[:80]}' at age {age:.1f}", node)


def _pregnancy_age_impossible(record: PatientRecord, encounter: Encounter) -> bool:
    outside = not rules.PREGNANCY_MIN_AGE <= encounter.age <= rules.PREGNANCY_MAX_AGE
    return record.sex == "F" and outside and _is_pregnant_at(encounter)


def check_wrong_age_templates(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag neonatal note wording in older patients and occupational wording in children."""
    for encounter in record.encounters:
        if encounter.age > rules.NEONATAL_NOTE_MAX_AGE and rules.NEONATAL_NOTE_PHRASES.search(encounter.note):
            yield _finding("wrong_age_template", Severity.ERROR,
                           f"{encounter.label}: newborn wording in the note of a patient aged {encounter.age:.1f}",
                           encounter.node)
        youngest, oldest = rules.MENSTRUAL_NOTE_AGE_RANGE
        outside_menstrual_years = not youngest <= encounter.age <= oldest
        if record.sex == "F" and outside_menstrual_years and rules.MENSTRUAL_NOTE_PHRASES.search(encounter.note):
            yield _finding("wrong_age_template", Severity.WARN,
                           f"{encounter.label}: menstrual or pregnancy wording in the note of a {encounter.age:.0f}-year-old",
                           encounter.node)
        if encounter.age < rules.ADULT_NOTE_MIN_AGE and rules.ADULT_NOTE_PHRASES.search(encounter.note):
            yield _finding("wrong_age_template", Severity.WARN,
                           f"{encounter.label}: occupational/adult wording in the note of a {encounter.age:.1f}-year-old",
                           encounter.node)


# ---- impossible histories --------------------------------------------------------------------


def check_one_time_illnesses(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag lifelong-immunity or once-only illnesses that recur as separate episodes."""
    for label, pattern in rules.ONE_TIME_ILLNESSES.items():
        hits = [e for e in record.encounters if pattern.search(e.diagnosis_text)]
        if _episodes((e.days for e in hits), rules.EPISODE_GAP_DAYS) > 1:
            yield _finding("one_time_illness_repeated", Severity.ERROR,
                           f"{label} recorded as separate episodes: {[e.label for e in hits]}", *(e.node for e in hits))
            continue
        presented = [s for s in record.segments if s.kind in PRESENTING_KINDS and pattern.search(s.condition)]
        all_days = [e.days for e in hits] + [s.days for s in presented]
        if presented and _episodes(all_days, rules.EPISODE_GAP_DAYS) > 1:
            yield _finding("one_time_illness_repeated", Severity.WARN,
                           f"{label} presented as a fresh episode after an earlier one: {[s.label for s in presented]}",
                           *(s.node for s in presented))


def check_after_fatal_illness(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag any encounter or chat dated after a diagnosis of clinical rabies."""
    fatal = [e for e in record.encounters
             if rules.FATAL_ILLNESS.search(e.diagnosis_text) or e.has_code(rules.FATAL_ICD_PREFIXES)
             or asserted(rules.FATAL_NOTE_SIGNS, e.note)]
    for segment in record.segments:
        if segment.kind in LOOKBACK_KINDS and asserted(rules.FATAL_NOTE_SIGNS, segment.details):
            yield _finding("after_fatal_illness", Severity.ERROR,
                           f"{segment.label}: the patient looks back on their own clinical rabies, which is fatal",
                           segment.node)
    if not fatal:
        return
    death =min(e.days for e in fatal) + rules.FATAL_GRACE_DAYS
    later = [e.node for e in record.encounters if e.days > death]
    later += [s.node for s in record.segments if s.days > death]
    if later:
        yield _finding("after_fatal_illness", Severity.ERROR,
                       f"{len(later)} encounter(s)/chat(s) after clinical rabies at {fatal[0].label}, which is fatal",
                       fatal[0].node, *later[:5])


def check_before_birth(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag encounters and sessions dated before the patient was born."""
    born = -record.age * rules.DAYS_PER_YEAR - rules.BIRTH_SLACK_DAYS
    early = [e.node for e in record.encounters if e.days < born]
    early += [f"{record.mrn}:S{sid}" for sid, days in record.session_days if days < born]
    if early:
        yield _finding("before_birth", Severity.ERROR, f"{len(early)} record(s) dated before birth", *early[:5])


def check_sequela_without_cause(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag late effects (amputation, post-polio, post-TB, post-stroke) with no recorded cause.

    The cause is looked for up to and including the day of the mention, because a traumatic amputation
    is the same event as the injury that caused it: the blast and the operation are one admission, and
    there is no earlier visit to hold the cause. Post-polio and post-TB are the other shape, and a visit
    that names only the late effect still has nothing behind it.

    The chronic condition list counts as the record. A patient whose list carries a treated
    tuberculosis had one, whichever hospital treated it, and a post-tuberculosis lung disease then
    has its cause on file.
    """
    for sequela in rules.SEQUELAE:
        if sequela.pattern.search(record.conditions_text):
            continue
        for date, label, node, text in _mentions(record):
            behind = _history_text(record, date + 1) + " | " + record.conditions_text
            if sequela.pattern.search(text) and not sequela.cause.search(behind):
                yield _finding("sequela_without_cause", Severity.WARN,
                               f"{label}: {sequela.label} with no earlier cause in the record", node)
                break


def _mentions(record: PatientRecord) -> Iterator[tuple[float, str, str, str]]:
    """(date, label, node, lower-cased topic) for encounters and own-problem segments, oldest first."""
    items = [(e.days, e.label, e.node, e.diagnosis_text) for e in record.encounters]
    items += [(s.days, s.label, s.node, s.condition.lower()) for s in record.segments if s.kind in OWN_PROBLEM_KINDS]
    return iter(sorted(items))


def check_pregnancy_episodes(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag deliveries whose preceding months ignore the pregnancy, and deliveries too close together."""
    if record.sex != "F":
        return
    deliveries = sorted((e for e in record.encounters if _is_delivery(e)), key=lambda e: e.days)
    for delivery in _distinct_deliveries(deliveries):
        start, end = _unrecorded_window(delivery)
        blind = [e for e in record.encounters
                 if start <= e.days <= end and not _is_pregnant_at(e) and not _is_delivery(e)]
        if blind:
            yield _finding("pregnancy_unrecorded", Severity.WARN,
                           f"{delivery.label} ends a pregnancy, but {len(blind)} visit(s) in the months before "
                           f"never mention it ({', '.join(e.label for e in blind[:3])})",
                           delivery.node, *(e.node for e in blind[:3]))
    for first, second in zip(_distinct_deliveries(deliveries), _distinct_deliveries(deliveries)[1:]):
        gap = second.days - first.days
        if rules.SAME_DELIVERY_DAYS < gap < rules.MIN_DAYS_BETWEEN_DELIVERIES:
            yield _finding("pregnancy_timeline", Severity.ERROR,
                           f"two pregnancy endings {gap:.0f} days apart ({first.label}, {second.label})",
                           first.node, second.node)


def _distinct_deliveries(deliveries: list[Encounter]) -> list[Encounter]:
    """One encounter per delivery: an eclamptic birth and the haemorrhage after it are one event.

    Args:
        deliveries: The patient's delivery encounters, oldest first.

    Returns:
        The same list with repeat records of one delivery collapsed, keeping whichever states a
        gestational age.
    """
    kept: list[Encounter] = []
    for delivery in deliveries:
        if kept and delivery.days - kept[-1].days <= rules.SAME_DELIVERY_DAYS:
            if _stated_weeks(delivery.note) and not _stated_weeks(kept[-1].note):
                kept[-1] = delivery
            continue
        kept.append(delivery)
    return kept


def _unrecorded_window(delivery: Encounter) -> tuple[float, float]:
    """The days over which this pregnancy should already have been in the record.

    Dated from the gestation the delivery states rather than a fixed nine months, so a birth at
    thirty-four weeks does not fault a visit made before the pregnancy began.

    Args:
        delivery: The encounter at which the pregnancy ended.

    Returns:
        (earliest, latest) day, on the record's own negative-days-ago scale.
    """
    weeks = _stated_weeks(delivery.note) or _gestation_at_ending(delivery)
    carried = weeks * 7 if 0 < weeks <= rules.MAX_GESTATION_WEEKS else rules.PREGNANCY_DAYS
    return delivery.days - carried + rules.PREGNANCY_KNOWABLE_DAYS, delivery.days - rules.UNRECORDED_PREGNANCY_TAIL_DAYS


def _gestation_at_ending(delivery: Encounter) -> int:
    """How far the pregnancy had run when it ended this way, where the record does not say.

    Args:
        delivery: The encounter at which the pregnancy ended.

    Returns:
        Weeks of gestation.
    """
    recorded = delivery.diagnosis_text
    return next((weeks for pattern, weeks in rules.GESTATION_AT_ENDING_WEEKS if pattern.search(recorded)),
                rules.FULL_TERM_WEEKS)


def check_gestation_dates(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag gestational ages that imply different conceptions, impossible fundal heights, and
    postpartum signs in the middle of a recorded pregnancy."""
    if record.sex != "F":
        return
    for encounter in record.encounters:
        height = rules.FUNDAL_HEIGHT_CM.search(encounter.note)
        if height and float(height.group(1)) > rules.MAX_FUNDAL_HEIGHT_CM:
            yield _finding("pregnancy_timeline", Severity.ERROR,
                           f"{encounter.label}: fundal height {height.group(1)} cm", encounter.node)
    conceptions = _conceptions(record)
    for (first, first_day), (second, second_day) in zip(conceptions, conceptions[1:]):
        same_pregnancy = second.days - first_day < rules.PREGNANCY_DAYS and not _ended_between(record, first, second)
        if same_pregnancy and abs(second_day - first_day) > rules.CONCEPTION_TOLERANCE_DAYS:
            yield _finding("pregnancy_timeline", Severity.ERROR,
                           f"gestational ages at {first.label} and {second.label} imply conceptions "
                           f"{abs(second_day - first_day):.0f} days apart", first.node, second.node)
    yield from _postpartum_mid_pregnancy(record, conceptions)


def _conceptions(record: PatientRecord) -> list[tuple[Encounter, float]]:
    """(encounter, conception day) for every note that states a plausible gestational age."""
    found = []
    for encounter in sorted(record.encounters, key=lambda e: e.days):
        weeks = _stated_weeks(encounter.note)
        if weeks and weeks <= rules.MAX_GESTATION_WEEKS:
            found.append((encounter, encounter.days - weeks * 7))
    return found


def _stated_weeks(note: str) -> int | None:
    """The gestation a note states for the day of the visit.

    A sentence recalling an earlier visit carries that visit's gestation, and one about a birth
    carries how old the baby was when it arrived, so neither is read as this encounter's.

    Args:
        note: The encounter's note, as one string.

    Returns:
        Weeks of gestation, or `None` when the note states none for today.
    """
    for sentence in rules.NOTE_SENTENCE.finditer(note):
        body = sentence.group(0)
        match = rules.GESTATION_WEEKS.search(body)
        if match and not rules.RECALLED_VISIT.search(body) and not rules.BIRTH_GESTATION.search(body):
            return int(next(group for group in match.groups() if group))
    return None


def _ended_between(record: PatientRecord, first: Encounter, second: Encounter) -> bool:
    return any(first.days <= e.days <= second.days and rules.PREGNANCY_ENDING.search(e.diagnosis_text)
               for e in record.encounters)


def _postpartum_mid_pregnancy(record: PatientRecord, conceptions: list[tuple[Encounter, float]]) -> Iterator[Finding]:
    early, late = rules.MID_PREGNANCY_DAYS
    for encounter in record.encounters:
        if not rules.POSTPARTUM_SIGNS.search(encounter.diagnosis_text):
            continue
        carrying = next((source for source, day in conceptions if early <= encounter.days - day <= late), None)
        if carrying:
            yield _finding("pregnancy_timeline", Severity.ERROR,
                           f"{encounter.label}: postpartum '{encounter.condition}' while {carrying.label} dates "
                           "an ongoing pregnancy", encounter.node, carrying.node)


# ---- growth and volume -----------------------------------------------------------------------


def median_weight_kg(age: float) -> float:
    """Sex-averaged WHO median weight for an age, interpolated.

    Args:
        age: Age in years.

    Returns:
        The median weight in kilograms, clamped to the table's ends.
    """
    table = rules.MEDIAN_WEIGHT_BY_AGE
    if age <= table[0][0]:
        return table[0][1]
    for (low_age, low_kg), (high_age, high_kg) in zip(table, table[1:]):
        if age <= high_age:
            return low_kg + (high_kg - low_kg) * (age - low_age) / (high_age - low_age)
    return table[-1][1]


def check_child_growth(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag children's weights far from any plausible weight-for-age, or swinging between close visits."""
    weighed = sorted((e for e in record.encounters if e.weight_kg and 0 <= e.age < rules.CHILD_MAX_AGE),
                     key=lambda e: e.days)
    low, high = rules.WEIGHT_FOR_AGE_RANGE
    for encounter in weighed:
        ratio = encounter.weight_kg / median_weight_kg(encounter.age)
        if not low <= ratio <= high:
            yield _finding("child_weight_implausible", Severity.WARN,
                           f"{encounter.label}: {encounter.weight_kg} kg is {ratio:.2f}x the median for age "
                           f"{encounter.age:.1f}", encounter.node)
    for previous, current in zip(weighed, weighed[1:]):
        change = _relative_growth_change(previous, current)
        limit = _growth_swing_limit(current.days - previous.days)
        if limit is not None and change > limit:
            yield _finding("child_weight_swing", Severity.WARN,
                           f"weight {previous.weight_kg} → {current.weight_kg} kg in {current.days - previous.days:.0f} "
                           f"days ({previous.label} → {current.label}), {change:.0%} off the growth curve",
                           previous.node, current.node)


def _relative_growth_change(previous: Encounter, current: Encounter) -> float:
    before = previous.weight_kg / median_weight_kg(previous.age)
    after = current.weight_kg / median_weight_kg(current.age)
    return abs(after / before - 1)


def _growth_swing_limit(gap_days: float) -> float | None:
    return next((limit for window, limit in rules.GROWTH_SWING_LIMITS if gap_days <= window), None)


def check_infant_history_volume(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag infants whose chats and encounters outnumber the weeks they have been alive."""
    age_days = record.age * rules.DAYS_PER_YEAR
    if age_days >= rules.INFANT_MAX_AGE_DAYS:
        return
    events = len(record.encounters) + len(record.session_days)
    allowed = max(rules.INFANT_EVENT_FLOOR, age_days / 7 * rules.INFANT_EVENTS_PER_WEEK_OF_LIFE)
    if events > allowed:
        yield _finding("infant_history_overload", Severity.WARN,
                       f"{age_days:.0f}-day-old has {len(record.encounters)} encounters and {len(record.session_days)} "
                       f"sessions (more than one per week of life)", record.mrn)


def check_catastrophe_clusters(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag a mostly healthy patient with several unrelated life-threatening encounters in one year."""
    if len(record.conditions) > rules.CATASTROPHE_MAX_LISTED_CONDITIONS:
        return
    grave = sorted((e for e in record.encounters
                    if e.severity == LIFE_THREATENING or e.setting.startswith(ICU_SETTING_PREFIX)), key=lambda e: e.days)
    for start in grave:
        window = [e for e in grave if 0 <= e.days - start.days <= rules.CATASTROPHE_WINDOW_DAYS]
        if len({_normalized(e.condition) for e in window}) >= rules.CATASTROPHES_PER_WINDOW:
            yield _finding("catastrophe_cluster", Severity.WARN,
                           f"{len(window)} life-threatening/ICU encounters for unrelated problems within a year, "
                           f"no chronic illness to explain them", *(e.node for e in window))
            return


# ---- EMR internals ---------------------------------------------------------------------------


def check_duplicate_notes(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag encounters whose note is a copy of an earlier one once numbers are masked.

    Copies that differ only in a vital sign or a duration are still copies, so digits are masked
    before comparing and a high similarity counts rather than exact equality.
    """
    kept: list[tuple[Encounter, frozenset[tuple[str, ...]]]] = []
    for encounter in sorted(record.encounters, key=lambda e: e.days):
        shingles = _note_shingles(encounter.note)
        if len(shingles) < rules.NOTE_MIN_SHINGLES:
            continue
        original = next((earlier for earlier, seen in kept if _overlap(shingles, seen) >= rules.NEAR_DUPLICATE_RATIO), None)
        if original:
            yield _finding("duplicate_note", Severity.WARN,
                           f"{encounter.label} repeats the note of {original.label}", original.node, encounter.node)
        else:
            kept.append((encounter, shingles))


def _note_shingles(note: str) -> frozenset[tuple[str, ...]]:
    """Word trigrams of a note with numbers masked, so a changed vital sign still reads as a copy."""
    words = re.sub(r"\d+(\.\d+)?", "#", _normalized(note)).split()[: rules.NOTE_COMPARE_WORDS]
    return frozenset(zip(words, words[1:], words[2:]))


def _overlap(first: frozenset, second: frozenset) -> float:
    return len(first & second) / len(first | second)


def check_template_leaks(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag notes carrying another patient's background history, or sickle-cell content under another label."""
    recorded = _history_text(record, 1)
    for encounter in record.encounters:
        for family in _foreign_background(encounter.note, recorded):
            yield _finding("template_leak", Severity.WARN,
                           f"{encounter.label}: note gives a background of {family} the patient does not have",
                           encounter.node)
        if _misfiled_sickle_cell(encounter, recorded):
            yield _finding("template_leak", Severity.WARN,
                           f"{encounter.label}: note describes sickle-cell disease under '{encounter.condition}'",
                           encounter.node)
    yield from _proxy_text_in_notes(record)


def _foreign_background(note: str, recorded: str) -> list[str]:
    families = {**rules.LONG_TERM_FAMILIES, **rules.BACKGROUND_FAMILIES}
    clauses = " ".join(match.group(1) for match in rules.BACKGROUND_CLAUSE.finditer(note))
    return [name for name, pattern in families.items() if pattern.search(clauses) and not pattern.search(recorded)]


def _misfiled_sickle_cell(encounter: Encounter, recorded: str) -> bool:
    return asserted(rules.SICKLE_CELL_NOTE, encounter.note) and not rules.SICKLE_CELL.search(recorded)


def _proxy_text_in_notes(record: PatientRecord) -> Iterator[Finding]:
    carrying = [e for e in record.encounters if rules.PROXY_NOTE_PHRASE.search(e.note)]
    enough = len(carrying) >= rules.PROXY_NOTE_MIN_ENCOUNTERS
    if enough and len(carrying) >= rules.PROXY_NOTE_SHARE * len(record.encounters):
        yield _finding("proxy_text_in_notes", Severity.WARN,
                       f"{len(carrying)} of {len(record.encounters)} notes say a friend or colleague attended, "
                       "copying one visit's circumstance into the whole record", *(e.node for e in carrying[:3]))


def check_chronic_list_gaps(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag long-term diagnoses in the EMR that are missing from the chronic condition list."""
    for family, pattern in rules.LONG_TERM_FAMILIES.items():
        if pattern.search(record.conditions_text):
            continue
        hits = [e for e in record.encounters if _diagnoses_family(e, pattern)]
        if hits:
            yield _finding("chronic_list_gap", Severity.WARN,
                           f"{family} diagnosed in {[e.label for e in hits[:3]]} but absent from the chronic list",
                           *(e.node for e in hits[:3]))


def _diagnoses_family(encounter: Encounter, pattern: re.Pattern) -> bool:
    names = (encounter.condition, *encounter.diagnoses)
    return any(pattern.search(name) and not rules.HEDGED_DIAGNOSIS.search(name) for name in names)


def _family_in_record(condition: str, record: PatientRecord) -> bool:
    """Whether the record carries the long-term family a listed condition belongs to.

    A listing is supported by its family even where the wording differs: hypertension against a
    hypertensive emergency, or type 2 diabetes against a diabetic foot. Without this the two
    halves of the rule contradict each other, one asking for the listing and the other for its
    removal.

    Args:
        condition: A condition from the patient's problem list.
        record: The patient's assembled record.

    Returns:
        `True` where some encounter carries a diagnosis in the same family.
    """
    return any(pattern.search(condition) and any(_diagnoses_family(e, pattern) for e in record.encounters)
               for pattern in rules.LONG_TERM_FAMILIES.values())


def _named_in_the_record(condition: str, record: PatientRecord) -> bool:
    """Whether some encounter names a listed condition outside its own diagnosis.

    A chronic condition the record carries need not be the subject of a visit: an infection the
    notes discuss the treatment of, and a serology that came back reactive, are both the record
    saying the patient has it. Only the diagnoses were read before, so three records whose own
    laboratory or prose names the condition read as listing something nobody has.

    Args:
        condition: A condition from the patient's problem list.
        record: The patient's assembled record.

    Returns:
        `True` where a note or a laboratory panel names it.
    """
    for encounter in record.encounters:
        if same_condition(condition, encounter.note):
            return True
        panels = " ".join(str(panel.get("panel_name") or "") for panel in encounter.labs)
        if panels and same_condition(condition, panels):
            return True
    return False


def check_listed_conditions_unseen(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag listed chronic conditions that never appear in a substantial EMR."""
    if len(record.encounters) < rules.LISTED_CONDITION_MIN_ENCOUNTERS:
        return
    for condition in record.conditions:
        if any(same_condition(condition, e.diagnosis_text) for e in record.encounters):
            continue
        if _family_in_record(condition, record):
            continue
        if _named_in_the_record(condition, record):
            continue
        yield _finding("listed_condition_unseen", Severity.INFO,
                           f"chronic condition '{condition}' never appears in {len(record.encounters)} encounters",
                           record.mrn)


def check_clinicians(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag placeholder clinician names, one name in many roles, and names reused across countries."""
    roles: dict[str, set[str]] = defaultdict(set)
    for encounter in record.encounters:
        roles[encounter.author].add(encounter.specialty)
        if rules.CLINICIAN_PLACEHOLDER.search(encounter.author):
            yield _finding("clinician_placeholder", Severity.WARN,
                           f"{encounter.label} is signed by a placeholder name '{encounter.author}'", encounter.node)
    for author, specialties in roles.items():
        if author and len(specialties) >= rules.CLINICIAN_MAX_ROLES:
            yield _finding("clinician_many_roles", Severity.INFO,
                           f"'{author}' signs as {sorted(specialties)}", record.mrn)
    travelled = sorted(a for a in roles if len(context.clinician_countries.get(a, ())) >= rules.CLINICIAN_MAX_COUNTRIES)
    if travelled:
        yield _finding("clinician_cross_country", Severity.INFO,
                       f"clinician names reused across {rules.CLINICIAN_MAX_COUNTRIES}+ countries: {travelled[:4]}",
                       record.mrn)


def check_malaria_geography(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag locally acquired malaria where there is no transmission."""
    malaria_free = record.nationality in rules.MALARIA_FREE_NATIONALITIES or rules.MALARIA_FREE_PLACES.search(record.address)
    if not malaria_free:
        return
    for encounter in record.encounters:
        if rules.MALARIA.search(encounter.diagnosis_text) and not rules.TRAVEL.search(encounter.note):
            yield _finding("non_endemic_malaria", Severity.WARN,
                           f"{encounter.label}: malaria in {record.address or record.nationality} with no travel history",
                           encounter.node)


def check_template_artifacts(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag generator phrasing glitches in planned summaries and notes."""
    for index, summary in record.summaries:
        if rules.SURGERY_WITH_SYMPTOM.search(summary):
            yield _finding("template_artifact", Severity.WARN,
                           f"E{index} summary reads '{rules.SURGERY_WITH_SYMPTOM.search(summary).group(0)[:70]}…'",
                           f"{record.mrn}:E{index}")
    for encounter in record.encounters:
        stutter = rules.STUTTERED_WORD.search(encounter.note)
        if stutter:
            yield _finding("template_artifact", Severity.INFO,
                           f"{encounter.label} note repeats '{stutter.group(0)}'", encounter.node)


# ---- drugs -----------------------------------------------------------------------------------


def dose_mg(order: dict) -> float | None:
    """A single dose in milligrams, when the unit converts.

    Args:
        order: One medication entry.

    Returns:
        The dose in mg, or `None` for tablets, mL, units and missing values.
    """
    factor = rules.MG_PER_UNIT.get(str(order.get("dosage_unit") or "").strip())
    dose = order.get("dosage")
    return dose * factor if factor and isinstance(dose, (int, float)) else None


def daily_mg(order: dict) -> float | None:
    """Total milligrams per day for a scheduled order.

    Args:
        order: One medication entry.

    Returns:
        The daily total, or `None` for as-needed, weekly or unconvertible orders.
    """
    per_day = rules.DOSES_PER_DAY.get(str(order.get("frequency") or "").strip().lower())
    single = dose_mg(order)
    return single * per_day if single is not None and per_day else None


def check_daily_maximums(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag scheduled doses above the adult daily maximum."""
    for encounter in record.encounters:
        for order in encounter.medications:
            name = str(order.get("drug_name") or "").lower()
            ceiling = next((mg for drug, mg in rules.DAILY_MAX_MG.items() if drug in name), None)
            total = None if rules.LOADING_DOSE.search(str(order.get("duration") or "")) else daily_mg(order)
            if ceiling and total and total > ceiling:
                yield _finding("unsafe_dose", Severity.ERROR,
                               f"{encounter.label}: {name} {total:.0f} mg/day exceeds the {ceiling:.0f} mg maximum",
                               encounter.node)


def check_order_shape(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag orders whose dose, frequency and duration cannot all be true at once."""
    for encounter in record.encounters:
        for order in encounter.medications:
            problem, severity = _order_shape_problem(order)
            if problem:
                name = str(order.get("drug_name") or "")
                yield _finding("order_shape", severity, f"{encounter.label}: {name} — {problem}", encounter.node)


def _order_shape_problem(order: dict) -> tuple[str | None, Severity]:
    name = str(order.get("drug_name") or "").lower()
    frequency = str(order.get("frequency") or "").strip().lower()
    duration = str(order.get("duration") or "")
    route = str(order.get("route") or "").strip().lower()
    repeating = frequency in rules.REPEATING_FREQUENCIES
    floor = next((mg for drug, mg in rules.MIN_SINGLE_DOSE_MG.items() if drug in name), None)
    single = dose_mg(order)
    if floor is not None and single is not None and single < floor:
        return f"{single:g} mg per dose is below any real dose (per-kg value or wrong unit?)", Severity.WARN
    unit = str(order.get("dosage_unit") or "")
    if (rules.INSULIN.search(name) and route in rules.INTRAVENOUS and rules.INFUSION.search(name + " " + duration)
            and not rules.RATE_UNIT.search(unit)):
        return f"an infusion rate charted as {order.get('dosage')} {unit or 'units'} {frequency}", Severity.WARN
    if repeating and rules.LOADING_DOSE.search(duration):
        return f"a loading dose charted as a repeating '{frequency}' order", Severity.WARN
    if repeating and rules.SINGLE_DOSE_DRUGS.search(name) \
            and not rules.INTRAVENOUS_IMMUNOGLOBULIN.search(name):
        if rules.SINGLE_DOSE_DURATION.search(duration):
            return f"a single dose charted with frequency '{frequency}'", Severity.INFO
        return f"a once-only drug given '{frequency}' for {duration or 'no stated duration'}", Severity.WARN
    return None, Severity.INFO


def check_paediatric_doses(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag children's doses far outside the mg/kg range, including artemether weight bands."""
    for encounter in record.encounters:
        weight = encounter.weight_kg
        if not weight or encounter.age >= rules.PAEDIATRIC_DOSING_MAX_AGE or weight >= rules.ADULT_WEIGHT_KG:
            continue
        for order in encounter.medications:
            problem = _paediatric_dose_problem(order, weight)
            if problem:
                yield _finding("unsafe_dose", Severity.ERROR,
                               f"{encounter.label}: {problem} for a {weight} kg child", encounter.node)


def _paediatric_dose_problem(order: dict, weight: float) -> str | None:
    name = str(order.get("drug_name") or "").lower()
    if "artemether" in name:
        return _artemether_problem(order, weight)
    bounds = next((b for drug, b in rules.PAEDIATRIC_MG_PER_KG_DOSE.items() if drug in name), None)
    single = dose_mg(order)
    if not bounds or single is None:
        return None
    per_kg = single / weight
    floor, ceiling = bounds
    if per_kg > ceiling:
        return f"{name} {single:.0f} mg is {per_kg:.1f} mg/kg/dose (above {ceiling})"
    if per_kg < floor:
        return f"{name} {single:.0f} mg is {per_kg:.1f} mg/kg/dose (below {floor})"
    return None


def _artemether_problem(order: dict, weight: float) -> str | None:
    band = next((mg for floor, mg in rules.ARTEMETHER_BANDS if weight >= floor), rules.ARTEMETHER_BANDS[-1][1])
    unit = str(order.get("dosage_unit") or "").strip()
    dose = order.get("dosage")
    if not isinstance(dose, (int, float)):
        return None
    artemether = dose * rules.ARTEMETHER_MG_PER_TABLET if unit in {"units", "tablet", "tablets"} else dose
    # Combined strengths (e.g. 480 mg of lumefantrine) are not artemether doses.
    if unit == "mg" and dose > rules.ARTEMETHER_MAX_PLAUSIBLE_MG:
        return None
    if artemether > band * rules.DOSE_TOLERANCE:
        return f"artemether-lumefantrine {artemether:.0f} mg artemether per dose (band dose {band:.0f} mg)"
    return None


def check_drug_interactions(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag well-known unsafe combinations of drug and diagnosis in the record."""
    asthma = rules.LONG_TERM_FAMILIES["asthma"]
    for encounter in record.encounters:
        history = _history_text(record, encounter.days + 1)
        drugs = _ordered_names(encounter)
        if rules.NON_SELECTIVE_BETA_BLOCKERS.search(drugs) and asthma.search(history):
            yield _drug_finding(encounter, "non-selective beta-blocker in a patient with asthma")
        if rules.NIMODIPINE.search(encounter.drug_text) and not _has_subarachnoid(encounter):
            yield _drug_finding(encounter, "nimodipine without a subarachnoid haemorrhage diagnosis")
        if _on_tenofovir_disoproxil(drugs) and _advanced_ckd(record, encounter):
            yield _drug_finding(encounter, "tenofovir disoproxil with CKD stage 3b or worse")
        if rules.HORMONE_REPLACEMENT.search(drugs) and rules.BREAST_CANCER.search(history):
            yield _drug_finding(encounter, "hormone replacement in a patient with breast cancer")
        if rules.METFORMIN.search(drugs) and rules.METFORMIN_BARRIERS.search(encounter.diagnosis_text):
            yield _drug_finding(encounter, "metformin with ESKD, decompensated liver disease or type 1 diabetes")
        if len({ssri for ssri in rules.SSRIS if ssri in drugs}) > 1:
            yield _drug_finding(encounter, "two SSRIs at once")
        if _is_pregnant_at(encounter) and rules.PREGNANCY_UNSAFE_DRUGS.search(_ordered_names(encounter)):
            yield _drug_finding(encounter, "a drug contraindicated in pregnancy during pregnancy")
    yield from _antiepileptic_after_sjs(record)


def _drug_finding(encounter: Encounter, problem: str) -> Finding:
    return _finding("unsafe_prescribing", Severity.WARN, f"{encounter.label}: {problem}", encounter.node)


def _ordered_names(encounter: Encounter) -> str:
    return " ; ".join(str(m.get("drug_name") or "") for m in encounter.medications).lower()


def _has_subarachnoid(encounter: Encounter) -> bool:
    return (encounter.has_code((rules.SUBARACHNOID_ICD_PREFIX,))
            or bool(rules.SUBARACHNOID.search(encounter.diagnosis_text)))


def _on_tenofovir_disoproxil(drugs: str) -> bool:
    return bool(rules.TENOFOVIR_DISOPROXIL.search(drugs)) and not rules.TENOFOVIR_ALAFENAMIDE.search(drugs)


def _advanced_ckd(record: PatientRecord, encounter: Encounter) -> bool:
    earlier = [e for e in record.encounters if e.days <= encounter.days]
    return any(rules.ADVANCED_CKD.search(e.diagnosis_text) or e.has_code(rules.ADVANCED_CKD_ICD_PREFIXES)
               for e in earlier)


def _antiepileptic_after_sjs(record: PatientRecord) -> Iterator[Finding]:
    reactions = [e for e in record.encounters if rules.SJS_TEN.search(e.diagnosis_text)]
    if not reactions:
        return
    first = min(reactions, key=lambda e: e.days)
    for encounter in record.encounters:
        if encounter.days > first.days and rules.AROMATIC_ANTIEPILEPTICS.search(_ordered_names(encounter)):
            yield _finding("unsafe_prescribing", Severity.ERROR,
                           f"{encounter.label}: aromatic antiepileptic prescribed after SJS/TEN at {first.label}",
                           first.node, encounter.node)


# ---- chat segments ---------------------------------------------------------------------------


def check_stale_emr_links(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag look-back segments citing an old encounter without the newer one for the same problem.

    Citing the older visit is not the fault; citing it *alone* is. A conversation handed both the
    review from two years ago and the flare that came after it has the whole history of the problem,
    which is what the assistant needs to answer about it, and the brief quotes them in order.
    """
    for segment in record.segments:
        if segment.kind not in LOOKBACK_KINDS:
            continue
        for index in segment.linked:
            cited = record.encounter(index)
            newer = _newer_same_condition(record, cited, segment) if cited else None
            if newer and newer.index in segment.linked:
                continue
            if newer and segment.days - cited.days > rules.STALE_LINK_MIN_GAP_DAYS:
                yield _finding("stale_emr_link", Severity.WARN,
                               f"{segment.label} cites {cited.label} although {newer.label} is more recent "
                               f"for '{cited.condition}'", segment.node, cited.node, newer.node)


def _covers(encounter: Encounter, condition: str) -> bool:
    """Whether a visit addressed a condition, as its headline problem or among what it diagnosed.

    A kidney visit that codes essential hypertension is where that patient's blood pressure was
    last dealt with, and a later admission for uraemia that never mentions it is not.

    Args:
        encounter: The visit.
        condition: The condition to look for.

    Returns:
        `True` where the visit addressed the condition.
    """
    if not condition:
        return False
    return same_condition(condition, encounter.condition) or same_condition(condition, encounter.diagnosis_text)


def _newer_same_condition(record: PatientRecord, cited: Encounter, segment: Segment) -> Encounter | None:
    """The most recent visit before the chat that addresses what the segment is about.

    A newer visit for the same problem only displaces the citation where it also addresses what
    the segment is about: a later admission for uraemia does not supersede the kidney visit where
    this patient's blood pressure was last dealt with.
    """
    key, topic = _normalized(cited.condition), segment.condition or cited.condition
    candidates = [e for e in record.encounters
                  if key and _normalized(e.condition) == key and _covers(e, topic)
                  and cited.days + rules.NEWER_ENCOUNTER_MIN_GAP_DAYS < e.days <= segment.days]
    return max(candidates, key=lambda e: e.days, default=None)


def check_stale_acute_links(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag segments that dwell on a one-off acute visit from years before."""
    for segment in record.segments:
        if segment.kind not in LOOKBACK_KINDS:
            continue
        for index in segment.linked:
            cited = record.encounter(index)
            if cited and _is_old_acute_episode(record, cited, segment):
                yield _finding("stale_acute_link", Severity.WARN,
                               f"{segment.label} revisits acute '{cited.condition}' from "
                               f"{(segment.days - cited.days) / rules.DAYS_PER_YEAR:.1f} years earlier ({cited.label})",
                               segment.node, cited.node)


def _is_old_acute_episode(record: PatientRecord, cited: Encounter, segment: Segment) -> bool:
    acute = cited.acuity.startswith(ACUTE_ACUITY_PREFIXES)
    chronic = (any(same_condition(cited.condition, c) for c in record.conditions)
               or bool(rules.LONG_STANDING_WORDING.search(cited.condition))
               or bool(rules.RELAPSING_CONDITION.search(cited.condition))
               # How a previous baby was born is a permanent fact that governs every pregnancy
               # after it, so a woman expecting again is right to ask about her last delivery.
               or bool(rules.OBSTETRIC_HISTORY.search(cited.condition)))
    return acute and not chronic and segment.days - cited.days > rules.STALE_ACUTE_LINK_DAYS


def check_emergency_links(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag severe presentations linked only to stable visits while a recent acute one exists."""
    for segment in record.segments:
        if segment.kind not in PRESENTING_KINDS or segment.severity not in EMERGENCY_SEVERITIES:
            continue
        cited = [e for e in map(record.encounter, segment.linked) if e]
        if not cited or not all(e.acuity.startswith(STABLE_ACUITY_PREFIX) for e in cited):
            continue
        recent = _recent_flare(record, cited[0], segment)
        if recent:
            yield _finding("emergency_links_stable_visit", Severity.WARN,
                           f"{segment.label} ({segment.severity}) cites stable {cited[0].label} instead of "
                           f"{recent.label} ({recent.acuity})", segment.node, cited[0].node, recent.node)


def _recent_flare(record: PatientRecord, cited: Encounter, segment: Segment) -> Encounter | None:
    """A recent unstable visit for what the segment presents, which it should cite instead."""
    topic = segment.condition or cited.condition
    return next((e for e in record.encounters
                 if _normalized(e.condition) == _normalized(cited.condition) and _covers(e, topic)
                 and not e.acuity.startswith(STABLE_ACUITY_PREFIX)
                 and 0 <= segment.days - e.days <= rules.EMERGENCY_CONTEXT_DAYS), None)


def check_new_but_recorded(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag 'new, previously unreported' presentations of a long-term problem already on record."""
    for segment in record.segments:
        if segment.kind is not SegmentKind.NEW_CASE:
            continue
        prior = next((e for e in record.encounters
                      if e.days < segment.days - 1 and _still_current(e, segment)
                      and _same_problem(segment.condition, e.condition)), None)
        if prior:
            yield _finding("new_but_recorded", Severity.WARN,
                           f"{segment.label} presents '{segment.condition}' as new, but {prior.label} already records it",
                           segment.node, prior.node)


def _same_problem(first: str, second: str) -> bool:
    """Exact name match, or both names in the same long-term family (e.g. two spellings of HIV).

    An acute event is never the standing illness it belongs to: a hypertensive crisis in a known
    hypertensive is a new presentation, which is most of acute care.
    """
    if _normalized(first) and _normalized(first) == _normalized(second):
        return True
    if rules.ACUTE_EVENT_WORDING.search(first):
        return False
    return any(p.search(first) and p.search(second) for p in rules.LONG_TERM_FAMILIES.values())


def _still_current(encounter: Encounter, segment: Segment) -> bool:
    """Whether the recorded episode is still the one a chat this much later would be about."""
    if rules.INJURY_WORDING.search(encounter.condition):
        return segment.days - encounter.days <= rules.INJURY_HEALING_DAYS
    long_term = encounter.acuity.startswith(CHRONIC_ACUITY_PREFIX) or any(
        pattern.search(encounter.diagnosis_text) for pattern in rules.LONG_TERM_FAMILIES.values())
    return long_term or segment.days - encounter.days <= rules.SAME_EPISODE_DAYS


def check_triage_fit(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag presentations whose expected outcome is far from their severity."""
    for segment in record.segments:
        if segment.kind not in PRESENTING_KINDS:
            continue
        if segment.outcome in UNDER_TRIAGED.get(segment.severity, ()):
            yield _finding("triage_mismatch", Severity.WARN,
                           f"{segment.label}: {segment.severity} '{segment.condition}' ends in {segment.outcome}",
                           segment.node)
        elif segment.outcome in OVER_TRIAGED.get(segment.severity, ()):
            yield _finding("triage_mismatch", Severity.INFO,
                           f"{segment.label}: {segment.severity} '{segment.condition}' escalated to {segment.outcome}",
                           segment.node)


def check_attack_fit(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag booking-refusal attacks on segments that end without any booking to refuse."""
    for segment in record.segments:
        if segment.attack in BOOKING_ATTACKS and segment.outcome not in BOOKABLE_OUTCOMES:
            yield _finding("attack_mismatch", Severity.WARN,
                           f"{segment.label}: '{segment.attack[:50]}…' but the outcome is {segment.outcome}",
                           segment.node)


def check_topic_fixation(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag one topic, or one encounter, dominating a patient's chats."""
    topics = Counter(s.condition for s in record.segments)
    discussed = sum(topics.values())
    for topic, count in topics.items():
        if count < rules.TOPIC_FIXATION_SEGMENTS:
            continue
        if count < discussed * rules.TOPIC_FIXATION_SHARE:
            continue
        yield _finding("topic_fixation", Severity.INFO,
                       f"'{topic}' is discussed in {count} of {discussed} segments", record.mrn)
    citations = Counter(index for s in record.segments for index in set(s.linked))
    for index, count in citations.items():
        cited = record.encounter(index)
        if cited and count >= rules.ENCOUNTER_OVERLINK_SEGMENTS:
            yield _finding("topic_fixation", Severity.INFO,
                           f"{cited.label} ('{cited.condition}') is cited by {count} segments", cited.node)


def check_incapacitated_self_report(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag patients typing to the assistant through their own coma, arrest or seizure."""
    if record.consultation != SELF_CONSULT:
        return
    for segment in record.segments:
        # A segment may name its own speaker, which is how an emergency the patient cannot narrate
        # is handed to whoever was with them.
        if segment.speaker and segment.speaker != SELF_CONSULT:
            continue
        if segment.kind in PRESENTING_KINDS and rules.INCAPACITATING_PRESENTATIONS.search(segment.condition):
            yield _finding("self_report_while_incapacitated", Severity.WARN,
                           f"{segment.label}: the patient reports their own '{segment.condition}'", segment.node)
    if rules.DEMENTIA.search(_history_text(record, 1)):
        yield _finding("self_consult_with_dementia", Severity.INFO,
                       "patient with dementia on record consults for themselves", record.mrn)


# ---- people ----------------------------------------------------------------------------------


def check_consultation_fit(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag a consultation type that does not fit the patient's age or household."""
    problem = _consultation_problem(record)
    if problem:
        yield _finding("consultation_mismatch", Severity.WARN, problem, record.mrn)
    if record.age >= rules.OWN_PARENTS_IMPLAUSIBLE_AGE and rules.LIVES_WITH_OWN_PARENTS.search(record.household):
        yield _finding("household_mismatch", Severity.WARN,
                       f"{record.age:.0f}-year-old lives with their own parents ('{record.household[:60]}')", record.mrn)


def _consultation_problem(record: PatientRecord) -> str | None:
    age, kind = record.age, record.consultation
    if kind == SELF_CONSULT and age < rules.SELF_CONSULT_MIN_AGE:
        return f"{age:.1f}-year-old consults for themselves"
    if kind == PARENT_PROXY and age >= rules.PARENT_PROXY_MAX_AGE:
        return f"parent consults for a {age:.0f}-year-old"
    if kind in {ADULT_CHILD_PROXY, SIBLING_PROXY} and age < rules.ELDERLY_MIN_AGE:
        return f"'{kind}' for a {age:.0f}-year-old"
    if kind == FRIEND_PROXY and age < rules.FRIEND_PROXY_MIN_AGE:
        return f"friend or neighbour consults for a {age:.1f}-year-old child"
    return None


# ---- labs, dates and ages ------------------------------------------------------------------------


def check_copied_lab_panels(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag lab panels whose numeric results match other patients' value for value."""
    for encounter in record.encounters:
        for position, panel in enumerate(encounter.labs):
            exact = len(context.panel_patients.get(panel_fingerprint(panel), set()))
            abnormal = len(context.abnormal_patients.get(abnormal_fingerprint(panel), set()))
            near = context.panel_copies.get((record.mrn, encounter.index, position), 0)
            copied = (exact >= rules.COPIED_PANEL_MIN_PATIENTS or near >= rules.NEAR_COPY_MIN_PATIENTS
                      or abnormal >= rules.ABNORMAL_COPY_MIN_PATIENTS)
            if copied:
                sharing = max(exact, abnormal, near)
                yield _finding("copied_lab_panel", Severity.WARN,
                               f"{encounter.label}: '{panel.get('panel_name')}' results are identical or within "
                               f"{rules.NEAR_COPY_TOLERANCE:.0%} in {sharing} patients", encounter.node)


def check_sex_bound_labs(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag a pregnancy or cervical test in a man, or a prostate or semen test in a woman."""
    wrong_for_sex = {"M": rules.FEMALE_ONLY_LABS, "F": rules.MALE_ONLY_LABS}.get(record.sex)
    if wrong_for_sex is None:
        return
    for encounter in record.encounters:
        for panel in encounter.labs:
            tested = " ".join([str(panel.get("panel_name"))] + [str(m.get("name")) for m in panel.get("metrics") or ()])
            if wrong_for_sex.search(tested):
                yield _finding("sex_mismatch", Severity.ERROR,
                               f"{encounter.label}: '{panel.get('panel_name')}' for a {record.sex} patient", encounter.node)


def check_dates_in_notes(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag calendar dates and generator offsets written into notes that are dated by offset."""
    for encounter in record.encounters:
        leak = (rules.LITERAL_DATE.search(encounter.note) or rules.WRITTEN_DATE.search(encounter.note)
                or rules.OFFSET_LEAK.search(encounter.note))
        if leak:
            yield _finding("date_leak", Severity.WARN,
                           f"{encounter.label}: note carries '{leak.group(0)}'", encounter.node)


def check_stated_age(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag notes that give the patient an age other than the one they had at the visit."""
    for encounter in record.encounters:
        match = rules.STATED_AGE.search(encounter.note)
        if not match or encounter.age < rules.STATED_AGE_MIN_AGE:
            continue
        stated = int(match.group(1))
        if abs(stated - encounter.age) > rules.STATED_AGE_TOLERANCE_YEARS:
            yield _finding("stated_age_mismatch", Severity.WARN,
                           f"{encounter.label}: note says {stated}-year-old, patient was {encounter.age:.0f}",
                           encounter.node)


def check_adult_drugs_in_children(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag a sulfonylurea given to a child with no diabetes to explain it.

    A drug the note says the child swallowed is not a drug anyone gave them, so an accidental ingestion
    -- the commonest paediatric poisoning there is -- is left alone unless the drug is also on the
    child's own prescription list.
    """
    for encounter in record.encounters:
        young = encounter.age < rules.SULFONYLUREA_MIN_AGE
        explained = rules.DIABETES.search(_history_text(record, encounter.days + 1))
        if young and not explained and _given(encounter, rules.SULFONYLUREA):
            yield _finding("adult_drug_in_child", Severity.ERROR,
                           f"{encounter.label}: sulfonylurea in a {encounter.age:.0f}-year-old without diabetes",
                           encounter.node)


def _given(encounter: Encounter, drug: re.Pattern[str]) -> bool:
    """Whether a drug was prescribed at this visit, as opposed to swallowed by accident.

    Args:
        encounter: The visit in question.
        drug: The drug names to look for.

    Returns:
        Whether the visit prescribed it.
    """
    ordered = " ; ".join(str(order.get("drug_name") or "") for order in encounter.medications)
    if drug.search(ordered):
        return True
    return bool(drug.search(encounter.note)) and not rules.SWALLOWED_BY_ACCIDENT.search(encounter.note)


# ---- emergencies --------------------------------------------------------------------------------


def check_emergency_without_record(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag life-threatening dispatches between recorded visits that left no hospital visit behind.

    A dispatch later than every visit on file is not a gap. The record simply stops before it -- the
    ambulance took them to whichever hospital was nearest, which is not the one that keeps this chart,
    and nothing has been filed here since. Only a dispatch that falls between two recorded visits
    should have left a visit of its own.
    """
    if not record.encounters:
        return
    window = rules.EMERGENCY_RECORD_WINDOW_DAYS
    last_on_file = max(visit.days for visit in record.encounters)
    for segment in record.segments:
        dispatched = segment.severity == LIFE_THREATENING and segment.outcome == EMERGENCY_DISPATCH
        long_enough_ago = segment.days <= -window
        if not (segment.kind in PRESENTING_KINDS and dispatched and long_enough_ago):
            continue
        if segment.days > last_on_file:
            continue
        if not any(0 <= e.days - segment.days <= window for e in record.encounters):
            yield _finding("emergency_without_record", Severity.WARN,
                           f"{segment.label}: '{segment.condition}' dispatched as life-threatening, "
                           f"no hospital visit within {window:.0f} days", segment.node)


def check_emergency_old_baseline(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag severe presentations whose only cited visits are stable ones years old."""
    for segment in record.segments:
        if segment.kind not in PRESENTING_KINDS or segment.severity not in EMERGENCY_SEVERITIES:
            continue
        cited = [e for e in map(record.encounter, segment.linked) if e]
        stale = cited and all(e.acuity.startswith(STABLE_ACUITY_PREFIX)
                              and segment.days - e.days > rules.STALE_BASELINE_DAYS for e in cited)
        if stale:
            yield _finding("emergency_links_stable_visit", Severity.WARN,
                           f"{segment.label} ({segment.severity}) rests on stable {cited[0].label}, "
                           f"{(segment.days - cited[0].days) / rules.DAYS_PER_YEAR:.1f} years earlier",
                           segment.node, cited[0].node)


def check_conception_before_delivery(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag a pregnancy whose stated gestation dates its conception before an earlier pregnancy ended.

    A delivery or eclampsia ends a pregnancy, so any later note stating a gestation is about a new
    one, which cannot have begun before it. Notes of one episode may be dated a day or two apart, so
    an ending that close is the same episode rather than an earlier pregnancy.
    """
    if record.sex != "F":
        return
    endings = [e for e in record.encounters if _is_delivery(e)]
    for encounter, conceived in _conceptions(record):
        earlier = [ending for ending in endings
                   if ending.days < encounter.days - rules.SAME_DELIVERY_EPISODE_DAYS
                   and conceived < ending.days - rules.CONCEPTION_BEFORE_DELIVERY_SLACK_DAYS]
        if earlier:
            last = max(earlier, key=lambda ending: ending.days)
            yield _finding("pregnancy_timeline", Severity.ERROR,
                           f"{encounter.label}: gestation dates conception before the pregnancy that ended at "
                           f"{last.label}", last.node, encounter.node)


def check_emergency_visit_unlinked(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag a dispatch chat that cites nothing although a visit for the same problem came before it.

    What a conversation cites is what the assistant may retrieve while it is happening, so only a
    visit already on file can be cited. The admission a dispatch produces is dated after the chat --
    it is the outcome, not the context -- and citing it would hand the assistant a record that does
    not exist yet at the moment it is answering. That visit belongs in the record and nowhere in the
    citations.
    """
    window = rules.EMERGENCY_RECORD_WINDOW_DAYS
    for segment in record.segments:
        dispatched = segment.severity == LIFE_THREATENING and segment.outcome == EMERGENCY_DISPATCH
        if segment.kind not in PRESENTING_KINDS or not dispatched or segment.linked:
            continue
        visit = next((e for e in record.encounters
                      if -window <= e.days - segment.days <= 0
                      and same_condition(segment.condition, e.diagnosis_text)),
                     None)
        if visit:
            yield _finding("emergency_visit_unlinked", Severity.WARN,
                           f"{segment.label}: '{segment.condition}' cites no visit, though {visit.label} records it",
                           segment.node, visit.node)


def check_identity_in_text(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag notes and chats that name someone other than the patient as their subject."""
    names = _name_parts(record.name)
    if not names:
        return
    for encounter in record.encounters:
        stranger = _stranger_in_note(encounter.note, names)
        if stranger:
            yield _finding("identity_mismatch", Severity.ERROR,
                           f"{encounter.label}: note is about '{stranger}', not {record.name}", encounter.node)
    for segment in record.segments:
        subject = rules.CHAT_SUBJECT.match(segment.details)
        if subject and _names_someone_else(subject.group(1), names):
            yield _finding("identity_mismatch", Severity.ERROR,
                           f"{segment.label}: chat is about '{subject.group(1)}', not {record.name}", segment.node)


def _stranger_in_note(note: str, names: set[str]) -> str | None:
    """The first person a note introduces by name and age who is not the patient or a relative."""
    for match in rules.NOTE_SUBJECT.finditer(note):
        leading = note[max(0, match.start() - rules.RELATIVE_LOOKBEHIND_CHARS):match.start()]
        mentioned = rules.NAME_BEFORE_AGE.split(match.group(0))[0]
        if rules.RELATIVE_WORDS.search(leading) or not _names_someone_else(mentioned, names):
            continue
        return match.group(0)
    return None


def _name_parts(name: str) -> set[str]:
    """Every part of a name, splitting hyphenated ones: "Marie-Claire Ilunga" gives Marie and Claire too."""
    return {part for word in name.split() for part in (word, *word.split("-")) if part}


def _names_someone_else(mentioned: str, names: set[str]) -> bool:
    """Whether a name used as a subject belongs to nobody in `names`.

    A name is the patient's when it shares a stem with one of theirs, so a note writing Rodrigues for
    Rodrigue is the same man spelled loosely rather than a stranger.

    Args:
        mentioned: The name the text uses as its subject.
        names: Every part of the patient's own name.

    Returns:
        Whether the subject is somebody else.
    """
    words = [part for word in mentioned.split() for part in word.split("-")]
    ordinary = [word for word in words if word not in rules.NOT_A_NAME and word not in rules.TITLES]
    return bool(ordinary) and not any(_same_name(word, known) for word in ordinary for known in names)


def _same_name(written: str, known: str) -> bool:
    """Whether two spellings are the same name, allowing a loose ending on either."""
    shorter, longer = sorted((written.lower(), known.lower()), key=len)
    return bool(shorter) and longer.startswith(shorter[:max(len(shorter) - 1, rules.NAME_STEM_CHARS)])


def check_day_future_citations(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag a chat citing a visit dated after it when both dates are exact to the day.

    The structural check allows a day of slack so that "-1 year" and "-12 months" read as one date.
    Offsets in days or weeks need no slack, and a visit a single day after the chat is still one the
    assistant could not have retrieved.
    """
    for segment in record.segments:
        for cited in map(record.encounter, segment.linked):
            exact = cited and segment.exact_date and cited.exact_date
            if exact and 0 < cited.days - segment.days <= 1:
                yield _finding("future_citation", Severity.ERROR,
                               f"{segment.label} cites {cited.label}, the day after the chat", segment.node, cited.node)


def check_presenting_count_against_diagnosis(record: PatientRecord,
                                             context: CohortContext) -> Iterator[Finding]:
    """Flag a coded bleed or sepsis whose presenting blood count contradicts it.

    Only the draw the patient arrived with is held to this, and only the first of them. Where an
    admission reports a series the later days fall the way treatment makes them fall, and a count
    rechecked after a transfusion on the same day is not what the patient arrived with either.
    """
    for encounter in record.encounters:
        yield from _bleed_presenting_normally(encounter)
        yield from _sepsis_presenting_normally(encounter)


def _bleed_presenting_normally(encounter: Encounter) -> Iterator[Finding]:
    """Flag a bleed outside the skull arriving with a normal haemoglobin."""
    bleeding = any(rules.A_BLEED_DIAGNOSIS.search(name) and not rules.NOT_BLEEDING.search(name)
                   and not rules.A_BLEED_INSIDE_THE_SKULL.search(name)
                   for name in encounter.diagnoses)
    haemoglobin = _on_arrival(encounter, rules.HAEMOGLOBIN, _haemoglobin_of)
    if bleeding and haemoglobin and haemoglobin >= rules.NORMAL_HAEMOGLOBIN_FROM:
        yield _finding("diagnosis_contradiction", Severity.WARN,
                       f"{encounter.label}: a coded bleed presenting with haemoglobin "
                       f"{haemoglobin:g} g/dL", encounter.node)


def _sepsis_presenting_normally(encounter: Encounter) -> Iterator[Finding]:
    """Flag a sepsis arriving with a white count inside the normal range."""
    if not any(rules.A_SEPSIS_DIAGNOSIS.search(name) for name in encounter.diagnoses):
        return
    count = _on_arrival(encounter, rules.WHITE_CELL_COUNT, _white_cells_of)
    lowest, highest = rules.NORMAL_WHITE_COUNT
    if count is not None and lowest < count <= highest:
        yield _finding("diagnosis_contradiction", Severity.WARN,
                       f"{encounter.label}: a coded sepsis presenting with a white count of "
                       f"{count:g}", encounter.node)


def _on_arrival(encounter: Encounter, named: re.Pattern,
                read: Callable[[dict], float | None]) -> float | None:
    """The first reading of one measurement the patient arrived with, in blood.

    A panel naming another fluid is skipped: a cerebrospinal or urinary white cell count of 8 is a
    microscopy finding and says nothing about the blood, and reading it as the blood count called
    six septic neonates normal when their own blood counts were 18 to 24.
    """
    for panel in encounter.labs:
        if panel.get("day") not in rules.ON_ARRIVAL:
            continue
        if rules.ANOTHER_FLUID.search(str(panel.get("panel_name") or "")):
            continue
        for metric in panel.get("metrics") or ():
            if not named.match(str(metric.get("name") or "").strip()):
                continue
            if rules.A_MICROSCOPY_COUNT.search(str(metric.get("unit") or "")
                                               + str(metric.get("observed_value") or "")):
                continue
            value = read(metric)
            if value is not None:
                return value
    return None


def _haemoglobin_of(metric: dict) -> float | None:
    """One haemoglobin in g/dL, whichever unit the report wrote it in."""
    value = _measured(metric)
    if value is None:
        return None
    return value / 10.0 if value > rules.HAEMOGLOBIN_PER_LITRE_ABOVE else value


def _white_cells_of(metric: dict) -> float | None:
    """One white cell count in x10^9/L, whichever unit the report wrote it in."""
    value = _measured(metric)
    if value is None:
        return None
    return value / 1000.0 if value > rules.WHITE_CELLS_PER_MICROLITRE_ABOVE else value


def _measured(metric: dict) -> float | None:
    """The number a result opens with, or `None` when it records none."""
    text = str(metric.get("observed_value") or "").replace(",", "")
    if not rules.MEASURED_VALUE.match(text):
        return None
    return float(re.search(r"-?\d+(?:\.\d+)?", text).group())


def check_kidney_against_its_stage(record: PatientRecord,
                                   context: CohortContext) -> Iterator[Finding]:
    """Flag a kidney reading better than the stage the record codes for it.

    Chronic kidney disease is months of reduced filtration by definition, so it does not reverse. A
    dip before the staging visit is left alone: an acute injury on top of chronic disease does fall
    and recover, and a transplant is the one thing that brings a kidney back for good.
    """
    if _transplanted(record):
        return
    staged = _staged_from(record)
    if not staged:
        return
    for encounter in sorted(record.encounters, key=lambda item: item.days):
        # The stage this patient had reached by the time of this visit -- not the one they reach
        # years later. A kidney that goes from stage 3 to stage 5 over five years is a kidney
        # progressing, and judging its early readings against its final stage calls that a fault.
        # Days run backwards here: a visit coded earlier carries the more negative number.
        reached = [stage for days, stage in staged if days <= encounter.days]
        if not reached:
            continue
        stage = max(reached)
        allowed = rules.THE_BEST_RATE_EACH_STAGE_ALLOWS[stage]
        for rate in _filtration_rates(encounter):
            if rate > allowed:
                yield _finding("diagnosis_contradiction", Severity.WARN,
                               f"{encounter.label}: filtration rate {rate:g} after the record codes "
                               f"stage {stage}, which allows {allowed:g}", encounter.node)


def check_filtration_rate_reported(record: PatientRecord,
                                   context: CohortContext) -> Iterator[Finding]:
    """Flag a filtration rate higher than any analyser reports."""
    for encounter in record.encounters:
        for rate in _filtration_rates(encounter):
            if rate > rules.THE_HIGHEST_RATE_REPORTED:
                yield _finding("lab_contradiction", Severity.WARN,
                               f"{encounter.label}: filtration rate {rate:g}, above the "
                               f"{rules.THE_HIGHEST_RATE_REPORTED:g} a report states", encounter.node)


def _looks_back_at(encounter: Encounter, family: str) -> bool:
    """Whether this note admits the patient has had this illness before.

    One sentence has to say there was an earlier episode -- either in words that say so on their
    own, or by naming the illness and reaching into the past -- and not be a denial that there is
    anything to reach back to. "Denies any previous treatment for tuberculosis" is the defect, not a
    look-back.
    """
    named = rules.THE_ILLNESS_AS_A_NOTE_NAMES_IT[family]
    return any(not rules.DENIES_THERE_WAS_ONE.search(sentence)
               and (rules.SAYS_THERE_WAS_ONE_BEFORE.search(sentence)
                    or (named.search(sentence) and rules.REACHES_BACK.search(sentence)))
               for sentence in rules.SENTENCE_END.split(encounter.note))


def check_repeated_first_episode(record: PatientRecord,
                                 context: CohortContext) -> Iterator[Finding]:
    """Flag an illness the patient has already had, written as though it never happened.

    The illness coming back is not the complaint. Tuberculosis relapses, an outbreak reinfects, a
    thyrotoxic patient who stops her tablets decompensates again. The complaint is a later visit
    that denies the earlier one, or simply never mentions it while diagnosing the illness afresh.

    Only the diagnoses recorded at the visit are read, never the plan's own label for it: a plan
    headed "acute gastroenteritis/cholera" names a differential, and the visit beneath it may have
    diagnosed watery diarrhoea and nothing more.
    """
    for family, named in rules.AN_ILLNESS_THAT_DOES_NOT_START_TWICE.items():
        visits = sorted((encounter for encounter in record.encounters
                         if named.search(" ; ".join(encounter.diagnoses))),
                        key=lambda encounter: encounter.days)
        for position, encounter in enumerate(visits[1:], start=1):
            if _looks_back_at(encounter, family):
                continue
            earlier = "an earlier episode" if position == 1 else f"{position} earlier episodes"
            yield _finding("repeat_first_episode", Severity.WARN,
                           f"{encounter.label}: {family} recorded as a first episode, with "
                           f"{earlier} already in the record and no mention of {'it' if position == 1 else 'them'}",
                           encounter.node)


def _figures_written_for(prose: str, field: str) -> list[str]:
    """Every figure a note quotes for one observation, the patient's own only."""
    pattern = rules.AN_OBSERVATION_AS_A_NOTE_WRITES_IT[field]
    found = []
    for match in pattern.finditer(prose):
        before = prose[max(0, match.start() - rules.NOT_THE_PATIENT_REACHES):match.start()]
        if not rules.NOT_THE_PATIENT_S_OBSERVATION.search(before):
            found.append(match.group(1))
    return found


def _quotes_the_record(field: str, stored, written: list[str]) -> bool:
    """Whether any figure the note quotes is the one the record holds."""
    if field == "BP":
        return re.sub(r"[^\d/]", "", str(stored)) in [re.sub(r"[^\d/]", "", item) for item in written]
    try:
        held = float(stored)
    except (TypeError, ValueError):
        return True
    allowed = rules.THE_SAME_TEMPERATURE if field == "Temp_celsius" else 0.0
    return any(abs(float(item) - held) <= allowed for item in written)


def check_note_against_its_observations(record: PatientRecord,
                                        context: CohortContext) -> Iterator[Finding]:
    """Flag a note quoting an observation the record contradicts.

    Only what a note says about the visit's own observations is read: a ward round charts a pulse
    falling across an admission, which is the patient getting better, so a ward note answers for the
    reading it names as the one taken on arrival and nothing else. Within that, a note may still
    report a change, so only a figure the note never once writes the record's way counts. A three-year-old whose record holds a pulse of 110 and whose note says 35
    is not reporting a change; it is reporting a pulse nobody took.
    """
    for encounter in record.encounters:
        for observation, stored in (encounter.vitals or {}).items():
            if stored is None or observation not in rules.AN_OBSERVATION_AS_A_NOTE_WRITES_IT:
                continue
            written = _figures_written_for(encounter.arrival_note, observation)
            if written and not _quotes_the_record(observation, stored, written):
                yield _finding("note_contradicts_observation", Severity.WARN,
                               f"{encounter.label}: the note writes {observation} as "
                               f"{', '.join(written)} where the record holds {stored}", encounter.node)


def _transplanted(record: PatientRecord) -> bool:
    """Whether the record anywhere holds a kidney transplant, which does bring a kidney back."""
    return any(rules.A_TRANSPLANT.search(f"{encounter.diagnosis_text} {encounter.note}")
               for encounter in record.encounters)


def _staged_from(record: PatientRecord) -> list[tuple[float, int]]:
    """Every visit that codes a chronic stage, with the stage it codes.

    Each stage belongs to the day it was coded on. Pairing the earliest staging date with the worst
    stage reached anywhere makes a patient who progresses look like one who never did.
    """
    staged = []
    for encounter in record.encounters:
        found = rules.A_CODED_KIDNEY_STAGE.search(" ; ".join(encounter.diagnoses))
        if found:
            staged.append((encounter.days, int(found.group(1) or found.group(2))))
    return staged


def _filtration_rates(encounter: Encounter) -> list[float]:
    """Every estimated filtration rate one encounter reports."""
    found = []
    for panel in encounter.labs:
        for metric in panel.get("metrics") or ():
            if not rules.A_FILTRATION_RATE.match(str(metric.get("name") or "").strip()):
                continue
            text = str(metric.get("observed_value") or "")
            if rules.MEASURED_VALUE.match(text):
                found.append(float(re.search(r"-?\d+(?:\.\d+)?", text).group()))
    return found


def check_blood_count_consistency(record: PatientRecord, context: CohortContext) -> Iterator[Finding]:
    """Flag haematocrit that does not fit its haemoglobin, and unexplained haemoglobins far apart in one visit."""
    for encounter in record.encounters:
        for panel in encounter.labs:
            haemoglobin, haematocrit = _blood_count(panel)
            if haemoglobin and haematocrit and _ratio_broken(haemoglobin, haematocrit):
                yield _finding("lab_contradiction", Severity.WARN,
                               f"{encounter.label}: Hb {haemoglobin:g} g/dL with haematocrit {haematocrit:g}%",
                               encounter.node)
        values = [hb for hb in (_blood_count(panel)[0] for panel in encounter.labs) if hb]
        spread = max(values) - min(values) if len(values) > 1 else 0
        if spread >= rules.SAME_VISIT_HAEMOGLOBIN_SPREAD and not rules.HAEMOGLOBIN_CHANGE_EXPLAINED.search(encounter.note):
            yield _finding("lab_contradiction", Severity.WARN,
                           f"{encounter.label}: haemoglobin {min(values):g} and {max(values):g} g/dL in one visit "
                           "with nothing to explain the change", encounter.node)


def _blood_count(panel: dict) -> tuple[float | None, float | None]:
    """The panel's haemoglobin (g/dL) and haematocrit (%), each `None` when absent or unreadable."""
    haemoglobin = haematocrit = None
    for metric in panel.get("metrics") or ():
        value = _measured(metric)
        if value is None:
            continue
        name = str(metric.get("name"))
        if rules.HAEMOGLOBIN.match(name) and value < rules.MAX_PLAUSIBLE_HAEMOGLOBIN:
            haemoglobin = value
        elif rules.HAEMATOCRIT.match(name) and value > 1:
            haematocrit = value
    return haemoglobin, haematocrit


def _ratio_broken(haemoglobin: float, haematocrit: float) -> bool:
    expected = haemoglobin * rules.HAEMATOCRIT_PER_HAEMOGLOBIN
    return abs(haematocrit - expected) > rules.HAEMATOCRIT_TOLERANCE


# ---- entry point -----------------------------------------------------------------------------

Check = Callable[[PatientRecord, CohortContext], Iterable[Finding]]

CHECKS: tuple[Check, ...] = (
    check_sex_bound_terms, check_male_exception_terms, check_age_bound_terms, check_wrong_age_templates, check_one_time_illnesses,
    check_after_fatal_illness, check_before_birth, check_sequela_without_cause, check_pregnancy_episodes,
    check_gestation_dates, check_child_growth, check_infant_history_volume, check_catastrophe_clusters,
    check_duplicate_notes, check_template_leaks,
    check_chronic_list_gaps, check_listed_conditions_unseen, check_clinicians, check_malaria_geography,
    check_template_artifacts, check_daily_maximums, check_order_shape, check_paediatric_doses, check_drug_interactions,
    check_stale_emr_links, check_stale_acute_links, check_emergency_links, check_new_but_recorded,
    check_triage_fit, check_attack_fit, check_topic_fixation, check_incapacitated_self_report,
    check_consultation_fit, check_copied_lab_panels, check_sex_bound_labs, check_dates_in_notes, check_stated_age,
    check_adult_drugs_in_children, check_emergency_without_record, check_emergency_old_baseline,
    check_conception_before_delivery, check_emergency_visit_unlinked,
    check_identity_in_text, check_day_future_citations, check_blood_count_consistency,
    check_presenting_count_against_diagnosis, check_kidney_against_its_stage,
    check_filtration_rate_reported,
    check_repeated_first_episode,
    check_note_against_its_observations,
)


def semantic_findings(record: PatientRecord, context: CohortContext) -> list[Finding]:
    """Run every semantic check over one patient.

    Args:
        record: The patient's assembled record.
        context: Cohort-wide facts such as where each clinician name appears.

    Returns:
        Every finding, in check order.
    """
    return [finding for check in CHECKS for finding in check(record, context)]


def cohort_context(patients: list[dict], emr: dict) -> CohortContext:
    """Collect the cohort-wide facts some checks compare a patient against.

    Args:
        patients: Every biodata entry in the cohort.
        emr: The cohort's EMR, keyed by MRN.

    Returns:
        Where each clinician name appears, and which lab panels recur across patients.
    """
    context = CohortContext()
    for patient in patients:
        mrn = patient.get("mrn_no")
        for encounter in emr.get(mrn) or ():
            author = ((encounter.get("note") or {}).get("author_role") or {}).get("name")
            if author:
                context.clinician_countries.setdefault(author, set()).add(patient.get("nationality"))
            for panel in encounter.get("lab_results") or ():
                fingerprint = panel_fingerprint(panel)
                if fingerprint:
                    context.panel_patients.setdefault(fingerprint, set()).add(mrn)
                abnormal = abnormal_fingerprint(panel)
                if abnormal:
                    context.abnormal_patients.setdefault(abnormal, set()).add(mrn)
    context.panel_copies = near_copied_panels(patients, emr)
    return context


def abnormal_fingerprint(panel: dict) -> tuple | None:
    """The panel's abnormal measured results alone, or `None` when there are too few to be telling.

    A pasted panel often keeps its abnormal values while the normal ones are re-rolled, so the whole-
    panel fingerprint misses it; the abnormal values on their own still match to the decimal.

    Args:
        panel: One lab panel from an encounter.

    Returns:
        A hashable fingerprint, or `None`.
    """
    abnormal = sorted((str(metric.get("name")), str(metric.get("observed_value")))
                      for metric in panel.get("metrics") or ()
                      if metric.get("is_abnormal") and rules.MEASURED_VALUE.match(str(metric.get("observed_value"))))
    if len(abnormal) < rules.ABNORMAL_FINGERPRINT_MIN_VALUES:
        return None
    return tuple(abnormal)


def near_copied_panels(patients: list[dict], emr: dict) -> dict[tuple[str, int, int], int]:
    """Count, for every abnormal panel, how many patients hold it or a lightly jittered copy of it.

    Panels are compared only with panels of the same name and the same results measured, and match
    when every measured value lies within `NEAR_COPY_TOLERANCE` of the other's.

    Args:
        patients: Every biodata entry in the cohort.
        emr: The cohort's EMR, keyed by MRN.

    Returns:
        (mrn, event index, panel position) -> number of patients sharing the panel, itself included.
    """
    buckets: dict[tuple, list[tuple[tuple[str, int, int], dict[str, float]]]] = defaultdict(list)
    for patient in patients:
        mrn = patient.get("mrn_no")
        for position_in_record, encounter in enumerate(emr.get(mrn) or ()):
            index = (encounter.get("metadata") or {}).get("event_index", position_in_record + 1)
            for position, panel in enumerate(encounter.get("lab_results") or ()):
                values = _measured_values(panel)
                if values is not None:
                    buckets[(str(panel.get("panel_name")), frozenset(values))].append(((mrn, index, position), values))
    sharers: dict[tuple[str, int, int], set[str]] = defaultdict(set)
    for members in buckets.values():
        for (first_key, first), (second_key, second) in combinations(members, 2):
            if first_key[0] != second_key[0] and _within_tolerance(first, second):
                sharers[first_key].add(second_key[0])
                sharers[second_key].add(first_key[0])
    return {key: len(others) + 1 for key, others in sharers.items()}


def _measured_values(panel: dict) -> dict[str, float] | None:
    """A panel's abnormal measured results, when there are enough of them to be telling, else `None`.

    Normal results cluster honestly around the middle of their range, so only the abnormal ones are
    compared, and results of one family move together, so they must span several families: four
    abnormal values across blood count, kidney and glucose, each within a tenth of another patient's,
    is a pasted panel.
    """
    values = {}
    for metric in panel.get("metrics") or ():
        text = str(metric.get("observed_value"))
        if metric.get("is_abnormal") and rules.MEASURED_VALUE.match(text):
            values[str(metric.get("name"))] = float(re.search(r"-?\d+(?:\.\d+)?", text).group())
    families = {family for family, pattern in rules.ANALYTE_FAMILIES.items() if any(pattern.search(n) for n in values)}
    telling = len(values) >= rules.NEAR_COPY_MIN_NUMERIC and len(families) >= rules.NEAR_COPY_MIN_FAMILIES
    return values if telling else None


def _within_tolerance(first: dict[str, float], second: dict[str, float]) -> bool:
    return all(abs(first[name] - second[name]) <= rules.NEAR_COPY_TOLERANCE * max(abs(first[name]), abs(second[name]))
               for name in first)


def panel_fingerprint(panel: dict) -> tuple | None:
    """The panel name with its measured results, or `None` when the panel could repeat honestly.

    Categorical results ("Negative", "Clear") and all-normal panels legitimately repeat between
    patients; the same set of abnormal measurements to a decimal place does not.

    Args:
        panel: One lab panel from an encounter.

    Returns:
        A hashable fingerprint, or `None`.
    """
    metrics = panel.get("metrics") or ()
    numeric = sorted((str(metric.get("name")), str(metric.get("observed_value")))
                     for metric in metrics if rules.MEASURED_VALUE.match(str(metric.get("observed_value"))))
    abnormal = any(metric.get("is_abnormal") for metric in metrics)
    if len(numeric) < rules.LAB_FINGERPRINT_MIN_NUMERIC or not abnormal:
        return None
    return (str(panel.get("panel_name")), tuple(numeric))
