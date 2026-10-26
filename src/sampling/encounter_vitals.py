"""
Vital signs for a built encounter that agree with its written examination.

A condition's `VitalsPattern` moves the age-appropriate baseline as severity rises, but the
note's examination is what a reader checks the numbers against: "febrile, tachycardic and
hypotensive" must come with a raised temperature, a fast pulse and a low blood pressure, and
an examination silent on fever must not sit next to 38.9°C. So findings documented in the
examination set the abnormal ranges, and every vital sign the examination does not describe
is kept within the unremarkable range for the patient's age.

A finding sets a bound rather than a figure. Clamping to the bound would discard the
per-encounter wobble and land every encounter of the same finding and severity on the band's
edge, which is how sixty-four groups of visits in this corpus came to share one abnormal
reading; so the bound is moved inwards by a variation of the encounter's own, salted per vital.
An unremarkable reading is left where it was: a normal set repeating across three hundred
visits is a corpus of healthy outpatients, not a duplication.
"""

import hashlib
import re
from dataclasses import dataclass
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from data.encounter_clinical_library import VitalsPattern

SEVERITY_STEP = {"Stable": 0, "Mild": 1, "Moderate": 2, "Severe": 3, "Life Threatening": 4}
_ADULT_MIN_AGE = 18
_ADULT_NORMAL = {"PR": 76, "RR": 16, "SBP": 118, "DBP": 76}
_PEDIATRIC_NORMALS: Tuple[Tuple[float, Dict[str, int]], ...] = (
    (0.1, {"PR": 140, "RR": 45, "SBP": 70, "DBP": 42}), (1.0, {"PR": 128, "RR": 38, "SBP": 85, "DBP": 50}),
    (3.0, {"PR": 112, "RR": 28, "SBP": 94, "DBP": 56}), (6.0, {"PR": 98, "RR": 23, "SBP": 100, "DBP": 62}),
    (12.0, {"PR": 88, "RR": 20, "SBP": 108, "DBP": 68}), (_ADULT_MIN_AGE, {"PR": 80, "RR": 17, "SBP": 114, "DBP": 72}),
)
_BASELINE_TEMPERATURE = 36.8
_MIN_RESPIRATORY_RATE = 8
_MIN_SATURATION, _MAX_SATURATION = 78, 100
_BASELINE_SATURATION = 98
_MAX_WOBBLE = 2  # small reproducible per-encounter variation in beats, mmHg and tenths of a degree
_TEMPERATURE_WOBBLE_C = 0.1
# A documented finding sets a floor or a ceiling, and clamping to it discards the wobble: every
# encounter with the same finding and the same severity then lands on the band's edge and reads
# alike. Sixty-four groups of visits in this corpus share one abnormal reading for that reason, a
# hypertensive at 148/92 at two reviews two years apart and a febrile child at 38.6 twice. So the
# bound is moved inwards by a variation of the encounter's own, salted per vital so that two
# encounters have to agree three times over rather than once, and never zero so that no reading
# rests exactly on the edge. The finding stays as true as it was, and an unremarkable reading is
# left exactly where it was: a normal set repeating across three hundred visits is the design.
# Only the three the builder already varies -- the pressure, the pulse and the temperature. The
# respiratory rate and the saturation have never carried a wobble, and moving them by a whole unit
# or a whole point is a change of physiology rather than of measurement noise.
_FINDING_SALT = ("pulse", "systolic", "diastolic", "temperature")


class Finding(Enum):
    """A vital-sign abnormality an examination can document."""

    FEVER = "Fever"
    LOW_GRADE_FEVER = "Low-grade fever"
    HYPOTHERMIA = "Hypothermia"
    TACHYCARDIA = "Tachycardia"
    BRADYCARDIA = "Bradycardia"
    HYPOTENSION = "Hypotension"
    HYPERTENSION = "Raised blood pressure"
    SEVERE_HYPERTENSION = "Severely raised blood pressure"
    TACHYPNOEA = "Tachypnoea"
    HYPOXIA = "Hypoxaemia on room air"
    BORDERLINE_OXYGEN = "Borderline oxygen saturation"


# A phrase this corpus writes with whatever joins its words on the day: an ordinary space, a
# narrow no-break space, a non-breaking hyphen, an en dash. "low-grade fever" with a plain hyphen
# matched one note of the four hundred and eighty-three that write it, so the low-grade finding
# never fired and every low-grade fever was read as a full one -- which would have put a
# temperature of 38.1 or more under an examination that says 37.7. "fast breathing" missed three.
_HOWEVER_JOINED = r"[\s\u202f\u00a0\u2011\u2010\u2013-]+"


def _however_joined(phrase: str) -> str:
    """One finding phrase as a pattern that accepts any of the joiners the notes use."""
    return _HOWEVER_JOINED.join(re.escape(word) for word in phrase.split())


_FINDING_PATTERNS: Dict[Finding, re.Pattern] = {
    Finding.FEVER: re.compile(r"\bfebrile\b|\bfever\b|\bpyrexi", re.I),
    Finding.LOW_GRADE_FEVER: re.compile(_however_joined("low grade fever"), re.I),
    Finding.HYPOTHERMIA: re.compile(r"hypotherm", re.I),
    Finding.TACHYCARDIA: re.compile(r"tachycard|tachyarrhythm", re.I),
    Finding.BRADYCARDIA: re.compile(r"bradycard", re.I),
    Finding.HYPOTENSION: re.compile("|".join((r"hypotensi", r"\bshock",
                                              _however_joined("circulatory collapse"),
                                              _however_joined("impalpable radial pulse"),
                                              _however_joined("thready pulse"), r"mottled")), re.I),
    Finding.HYPERTENSION: re.compile(r"\bhypertensive\b(?! retinopathy)", re.I),
    Finding.SEVERE_HYPERTENSION: re.compile(_however_joined("severely hypertensive"), re.I),
    Finding.TACHYPNOEA: re.compile("|".join((
        r"tachypn", _however_joined("fast breathing"), _however_joined("respiratory distress"),
        _however_joined("breathless at rest"), r"kussmaul", _however_joined("acidotic breathing"),
        r"grunting", r"indrawing", r"recession", _however_joined("accessory muscle"),
        _however_joined("in single words"), _however_joined("unable to speak"))), re.I),
    Finding.HYPOXIA: re.compile(r"hypoxi|cyanos|cyanotic", re.I),
    Finding.BORDERLINE_OXYGEN: re.compile(_however_joined("borderline oxygen"), re.I),
}
_NEGATION = re.compile(r"\b(no|not|without|nil)\b", re.I)
# A negation reaches to the end of its sentence but no further. Splitting the examination on commas
# alone let one "No peripheral oedema." suppress every finding stated after it in the same
# comma-free run -- ninety-four examinations, sixty-eight of them a tachycardia -- including the
# fever in "All observations within normal limits apart from the fever".
_SENTENCE_SEPARATOR = re.compile(r"(?:[.;]\s+|\n+)")
# Within a sentence each comma starts a fresh assertion, except where the comma is only separating
# the items a single negation governs: "no cervical lymphadenopathy, rash or signs of respiratory
# distress" denies all three. Such an item is coordinated and states no figure of its own.
_ITEM_SEPARATOR = re.compile(r",\s+")
_COORDINATED = re.compile(r"\b(or|nor|and)\b", re.I)
_STATES_A_FIGURE = re.compile(r"\d")
_OVERRIDDEN_BY = {Finding.FEVER: Finding.LOW_GRADE_FEVER, Finding.HYPERTENSION: Finding.SEVERE_HYPERTENSION}


def documented_findings(exam: str) -> FrozenSet[Finding]:
    """The vital-sign abnormalities an examination affirms (negated mentions such as "no fast breathing" excluded).

    Args:
        exam: The examination text.

    Returns:
        The affirmed findings.
    """
    found = {finding for sentence in _SENTENCE_SEPARATOR.split(exam)
             for finding in _affirmed_in(sentence)}
    return frozenset(finding for finding in found if _OVERRIDDEN_BY.get(finding) not in found)


def _affirmed_in(sentence: str) -> Set[Finding]:
    """The findings one sentence states, reading each comma-separated assertion in turn."""
    affirmed: Set[Finding] = set()
    governing_negation = False
    for item in _ITEM_SEPARATOR.split(sentence):
        negation = _NEGATION.search(item)
        if negation or not _governed_by(governing_negation, item):
            affirmed |= {finding for finding, pattern in _FINDING_PATTERNS.items()
                         if _affirms(item, pattern, negation)}
        governing_negation = governing_negation or bool(negation)
    return affirmed


def _governed_by(negation_in_an_earlier_item: bool, item: str) -> bool:
    """Whether an earlier negation in the sentence still covers this item."""
    return (negation_in_an_earlier_item and bool(_COORDINATED.search(item))
            and not _STATES_A_FIGURE.search(item))


def _affirms(clause: str, pattern: re.Pattern, negation: Optional[re.Match]) -> bool:
    match = pattern.search(clause)
    return bool(match) and not (negation and negation.start() < match.start())


def normal_vitals(age: float) -> Dict[str, int]:
    """Typical resting pulse, respiratory rate and blood pressure for an age.

    Args:
        age: Age in years.

    Returns:
        Normal values keyed PR, RR, SBP, DBP.
    """
    for max_age, normals in _PEDIATRIC_NORMALS:
        if age <= max_age:
            return normals
    return _ADULT_NORMAL


@dataclass(frozen=True)
class VitalsRequest:
    """What decides an encounter's vital signs."""

    pattern: VitalsPattern
    severity: str
    exam: str
    key: str


def vital_signs(request: VitalsRequest, age: float) -> Dict[str, float]:
    """Pulse, respiration, blood pressure, temperature and saturation consistent with the documented examination.

    Args:
        request: The condition pattern, severity, examination text and encounter key.
        age: The patient's age at the encounter.

    Returns:
        Values keyed PR, RR, SBP, DBP, Temp_celsius, oxygen_saturation_pct.
    """
    findings, step, normal = documented_findings(request.exam), SEVERITY_STEP.get(request.severity, 0), normal_vitals(age)
    wobble = int(hashlib.sha256(request.key.encode("utf-8")).hexdigest()[:8], 16) % (2 * _MAX_WOBBLE + 1) - _MAX_WOBBLE
    shifts = request.pattern.shifts(step)
    patterned = {
        "PR": normal["PR"] * (1 + shifts["pulse"]) + wobble, "RR": normal["RR"] * (1 + shifts["respiration"]),
        "SBP": normal["SBP"] * (1 + shifts["systolic"]) + wobble, "DBP": normal["DBP"] * (1 + shifts["diastolic"]),
        "Temp_celsius": _BASELINE_TEMPERATURE + shifts["temperature"] + wobble * _TEMPERATURE_WOBBLE_C,
        "oxygen_saturation_pct": _BASELINE_SATURATION - shifts["desaturation"],
    }
    inwards = {name: _inwards(request.key, name) for name in _FINDING_SALT}
    reconciled = {**patterned, **_temperature(patterned, findings, step, inwards),
                  **_pulse(patterned, findings, normal, step, inwards),
                  **_blood_pressure(patterned, findings, normal, age, inwards),
                  **_breathing(patterned, findings, normal, step)}
    return {
        "PR": round(reconciled["PR"]), "RR": max(_MIN_RESPIRATORY_RATE, round(reconciled["RR"])),
        "SBP": round(reconciled["SBP"]), "DBP": round(reconciled["DBP"]), "Temp_celsius": round(reconciled["Temp_celsius"], 1),
        "oxygen_saturation_pct": max(_MIN_SATURATION, min(_MAX_SATURATION, round(reconciled["oxygen_saturation_pct"]))),
    }


# Documented findings are rendered within these ranges; undocumented vital signs stay inside the unremarkable ones.
FEVER_MIN_C, FEVER_RISE_PER_STEP_C = 38.1, 0.25
LOW_GRADE_FEVER_RANGE_C = (37.6, 37.9)
HYPOTHERMIA_MAX_C = 35.3
UNREMARKABLE_MAX_TEMPERATURE_C = 37.2
TACHYCARDIA_FRACTION, TACHYCARDIA_BEATS_PER_STEP = 1.22, 4
BRADYCARDIA_FRACTION = 0.72
UNREMARKABLE_PULSE_FRACTIONS = (0.88, 1.12)
HYPOTENSION_SYSTOLIC_FRACTION, HYPOTENSION_DIASTOLIC_FRACTION = 0.74, 0.7
ADULT_SEVERE_HYPERTENSION_MMHG = (186, 118)
ADULT_HYPERTENSION_MMHG = (148, 94)
CHILD_SEVERE_HYPERTENSION_FRACTION, CHILD_HYPERTENSION_FRACTION = 1.35, 1.2
ADULT_UNREMARKABLE_MAX_MMHG = (136, 86)
CHILD_UNREMARKABLE_MAX_FRACTION = 1.12
UNREMARKABLE_MIN_SYSTOLIC_FRACTION, UNREMARKABLE_MIN_DIASTOLIC_FRACTION = 0.86, 0.84
TACHYPNOEA_FRACTION = 1.4
UNREMARKABLE_MAX_RESPIRATION_FRACTION = 1.15
HYPOXIA_MAX_SATURATION, SEVERE_HYPOXIA_EXTRA_DROP = 90, 2
BORDERLINE_SATURATION_RANGE = (93, 94)
UNREMARKABLE_MIN_SATURATION = 96


def _inwards(key: str, vital: str) -> int:
    """How far inside a documented finding's bound this encounter's reading sits.

    Args:
        key: Identifies the encounter.
        vital: Which vital sign, so that each one varies on its own.

    Returns:
        A whole number of at least one, so that no reading rests on the bound itself.
    """
    digest = hashlib.sha256(f"{key}|{vital}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % _MAX_WOBBLE + 1


def _temperature(values: Dict[str, float], findings: FrozenSet[Finding], step: int,
                 inwards: Dict[str, int]) -> Dict[str, float]:
    temperature, inward = values["Temp_celsius"], inwards["temperature"] * _TEMPERATURE_WOBBLE_C
    if Finding.FEVER in findings:
        return {"Temp_celsius": max(temperature, FEVER_MIN_C + FEVER_RISE_PER_STEP_C * step + inward)}
    if Finding.LOW_GRADE_FEVER in findings:
        low, high = LOW_GRADE_FEVER_RANGE_C
        return {"Temp_celsius": min(max(temperature, low + inward), high)}
    if Finding.HYPOTHERMIA in findings:
        return {"Temp_celsius": min(temperature, HYPOTHERMIA_MAX_C - inward)}
    return {"Temp_celsius": min(temperature, UNREMARKABLE_MAX_TEMPERATURE_C)}


def _pulse(values: Dict[str, float], findings: FrozenSet[Finding], normal: Dict[str, int], step: int,
           inwards: Dict[str, int]) -> Dict[str, float]:
    pulse, inward = values["PR"], inwards["pulse"]
    if Finding.TACHYCARDIA in findings:
        return {"PR": max(pulse, normal["PR"] * TACHYCARDIA_FRACTION
                          + TACHYCARDIA_BEATS_PER_STEP * step + inward)}
    if Finding.BRADYCARDIA in findings:
        return {"PR": min(pulse, normal["PR"] * BRADYCARDIA_FRACTION - inward)}
    low, high = UNREMARKABLE_PULSE_FRACTIONS
    return {"PR": min(max(pulse, normal["PR"] * low), normal["PR"] * high)}


def _blood_pressure(values: Dict[str, float], findings: FrozenSet[Finding], normal: Dict[str, int],
                    age: float, inwards: Dict[str, int]) -> Dict[str, float]:
    systolic, diastolic = values["SBP"], values["DBP"]
    up, across = inwards["systolic"], inwards["diastolic"]
    if Finding.HYPOTENSION in findings:
        return {"SBP": min(systolic, normal["SBP"] * HYPOTENSION_SYSTOLIC_FRACTION - up),
                "DBP": min(diastolic, normal["DBP"] * HYPOTENSION_DIASTOLIC_FRACTION - across)}
    raised = _raised_pressure_floor(findings, normal, age)
    if raised:
        return {"SBP": max(systolic, raised[0] + up), "DBP": max(diastolic, raised[1] + across)}
    is_adult = age >= _ADULT_MIN_AGE
    upper = ADULT_UNREMARKABLE_MAX_MMHG if is_adult else (normal["SBP"] * CHILD_UNREMARKABLE_MAX_FRACTION,
                                                         normal["DBP"] * CHILD_UNREMARKABLE_MAX_FRACTION)
    return {"SBP": min(max(systolic, normal["SBP"] * UNREMARKABLE_MIN_SYSTOLIC_FRACTION), upper[0]),
            "DBP": min(max(diastolic, normal["DBP"] * UNREMARKABLE_MIN_DIASTOLIC_FRACTION), upper[1])}


def _raised_pressure_floor(findings: FrozenSet[Finding], normal: Dict[str, int], age: float) -> Tuple[float, ...]:
    """The lowest systolic/diastolic pressure consistent with documented hypertension, or () when none is documented."""
    if Finding.SEVERE_HYPERTENSION in findings:
        adult, child_fraction = ADULT_SEVERE_HYPERTENSION_MMHG, CHILD_SEVERE_HYPERTENSION_FRACTION
    elif Finding.HYPERTENSION in findings:
        adult, child_fraction = ADULT_HYPERTENSION_MMHG, CHILD_HYPERTENSION_FRACTION
    else:
        return ()
    return adult if age >= _ADULT_MIN_AGE else (normal["SBP"] * child_fraction, normal["DBP"] * child_fraction)


def _breathing(values: Dict[str, float], findings: FrozenSet[Finding], normal: Dict[str, int],
               step: int) -> Dict[str, float]:
    respiration, saturation = values["RR"], values["oxygen_saturation_pct"]
    if Finding.TACHYPNOEA in findings:
        respiration = max(respiration, normal["RR"] * TACHYPNOEA_FRACTION + step)
    else:
        respiration = min(respiration, normal["RR"] * UNREMARKABLE_MAX_RESPIRATION_FRACTION)
    if Finding.HYPOXIA in findings:
        is_severe = step >= SEVERITY_STEP["Severe"]
        saturation = min(saturation,
                         HYPOXIA_MAX_SATURATION - SEVERE_HYPOXIA_EXTRA_DROP * is_severe)
    elif Finding.BORDERLINE_OXYGEN in findings:
        low, high = BORDERLINE_SATURATION_RANGE
        saturation = min(max(saturation, low), high)
    else:
        saturation = max(saturation, UNREMARKABLE_MIN_SATURATION)
    return {"RR": respiration, "oxygen_saturation_pct": saturation}


def vitals_highlights(exam: str) -> List[str]:
    """The decisive vital-sign findings of an encounter for its plan item.

    Args:
        exam: The examination text used in the note.

    Returns:
        One highlight per documented finding, or a single normal-range statement.
    """
    findings = documented_findings(exam)
    return [finding.value for finding in Finding if finding in findings] or ["Vital signs within normal limits for age"]
