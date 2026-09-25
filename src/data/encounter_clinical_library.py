"""
Authored clinical content for building EMR encounters: for each condition, how the
patient presents, what examination finds, which investigations are done and what they
show, which drugs are given at what dose, and what the plan and safety-netting are.

Content follows WHO and common African national standard treatment guidelines (e.g. ACT
for uncomplicated malaria and IV artesunate for severe malaria, ORS plus zinc for
diarrhoea, amoxicillin for community-acquired pneumonia). Lab values marked with a
trailing `*` are abnormal. Children's doses are weight-based where the guideline is.

Clinical templates live in the data/encounter_templates package; this module holds the
structures and the lookup.
"""

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Tuple

ABNORMAL_MARKER = "*"
_DOSE_DECIMALS = 3


class VitalsPattern(Enum):
    """How a condition moves vital signs away from the age-appropriate baseline as severity rises.

    Each value is (pulse fraction, respiration fraction, systolic fraction, diastolic fraction,
    temperature rise in °C, oxygen desaturation in %) per severity step above Stable, followed by
    the fever already present at the first step for febrile illnesses.
    """

    NORMAL = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    FEBRILE = (0.07, 0.06, 0.0, 0.0, 0.35, 0.3, 1.0)
    FEBRILE_DEHYDRATED = (0.1, 0.07, -0.05, -0.04, 0.3, 0.3, 1.0)
    DEHYDRATED_SHOCK = (0.12, 0.08, -0.09, -0.09, 0.05, 0.5, 0.0)
    RESPIRATORY = (0.08, 0.2, 0.0, 0.0, 0.25, 2.5, 0.0)
    HYPERTENSIVE = (0.03, 0.02, 0.14, 0.15, 0.0, 0.2, 0.0)
    CARDIAC = (0.1, 0.1, -0.04, -0.03, 0.0, 2.0, 0.0)
    PAIN = (0.07, 0.05, 0.04, 0.03, 0.0, 0.0, 0.0)
    SEPTIC = (0.11, 0.1, -0.09, -0.09, 0.4, 1.2, 1.0)
    NEUROLOGICAL = (0.03, 0.03, 0.06, 0.04, 0.1, 0.8, 0.0)
    BLEEDING = (0.12, 0.07, -0.09, -0.09, 0.0, 0.3, 0.0)

    def shifts(self, step: int) -> Dict[str, float]:
        """Scaled shifts for a severity step (0 = Stable ... 4 = Life Threatening).

        Args:
            step: Severity step.

        Returns:
            Named shift values.
        """
        pulse, respiration, systolic, diastolic, temperature, desaturation, fever_onset = self.value
        onset = fever_onset if step else 0.0
        return {"pulse": pulse * step, "respiration": respiration * step, "systolic": systolic * step,
                "diastolic": diastolic * step, "temperature": onset + temperature * step, "desaturation": desaturation * step}


SPECIMENS = {"blood": "Whole Blood / Serum", "urine": "Random Urine / 24hr Urine", "sputum": "Sputum Culture",
              "stool": "Stool Specimen", "csf": "Cerebrospinal Fluid"}
_MODALITIES = {"xray": "Digital Radiography (X-Ray)", "us": "Ultrasonography (US)", "ct": "Computed Tomography (CT)",
               "mri": "Magnetic Resonance Imaging (MRI)"}


@dataclass(frozen=True)
class LabPanel:
    """One investigation panel; each metric is (name, usual result, severe result, reference range)."""

    panel_name: str
    specimen: str
    metrics: Tuple[Tuple[str, str, str, str], ...]

    def report(self, severe: bool) -> Dict[str, Any]:
        """A `LabInvestigationReport` dict with the results matching the encounter's severity.

        Args:
            severe: Whether the encounter was Severe or worse.

        Returns:
            The report.
        """
        return {"specimen": SPECIMENS[self.specimen], "panel_name": self.panel_name,
                "metrics": [_metric(name, severe_value if severe else usual_value, reference)
                            for name, usual_value, severe_value, reference in self.metrics]}

    def highlight(self, severe: bool) -> str:
        """The panel's abnormal results in one line.

        Args:
            severe: Whether the encounter was Severe or worse.

        Returns:
            Highlight text.
        """
        results = [f"{name} {_clean(severe_value if severe else usual_value)}" for name, usual_value, severe_value, _ in self.metrics
                   if (severe_value if severe else usual_value).endswith(ABNORMAL_MARKER)]
        return f"{self.panel_name}: {', '.join(results) if results else 'within normal limits'}"


def _clean(value: str) -> str:
    return value.rstrip(ABNORMAL_MARKER)


def _metric(name: str, value: str, reference: str) -> Dict[str, Any]:
    return {"name": name, "observed_value": _clean(value), "reference_range": reference,
            "is_abnormal": value.endswith(ABNORMAL_MARKER)}


@dataclass(frozen=True)
class ImagingStudy:
    """One imaging study with its usual and severe-case findings."""

    modality: str
    site: str
    view: str
    finding: str
    impression: str
    severe_finding: Optional[str] = None
    only_when_severe: bool = False

    @property
    def study_name(self) -> str:
        return f"{self.site} {self.modality.upper() if self.modality != 'us' else 'ultrasound'}"

    def report(self, severe: bool) -> Dict[str, str]:
        """An `ImagingInvestigationReport` dict.

        Args:
            severe: Whether the encounter was Severe or worse.

        Returns:
            The report.
        """
        finding = self.severe_finding if severe and self.severe_finding else self.finding
        return {"modality": _MODALITIES[self.modality], "anatomical_site": self.site, "view": self.view,
                "description": finding, "clinical_impression": self.impression}

    def highlight(self) -> str:
        return f"{self.study_name}: {self.impression}"


@dataclass(frozen=True)
class DrugOrder:
    """A drug order: adult dose, and for children either a per-kg dose (capped at the adult dose) or a fixed child dose.

    `dose_step` rounds a per-kg dose to what can actually be given (a whole tablet, a 5 mL spoon of suspension).
    `pediatric_only` marks orders given only to children, such as zinc for diarrhoea.
    """

    drug: str
    dose: float
    unit: str
    route: str
    frequency: str
    duration: str
    per_kg: Optional[float] = None
    child_dose: Optional[float] = None
    dose_step: Optional[float] = None
    pediatric_only: bool = False

    def _weight_based(self, weight_kg: float) -> float:
        dose = self.per_kg * weight_kg
        if self.dose_step is None:
            return min(self.dose, round(dose, 1))
        return min(self.dose, round(max(self.dose_step, round(dose / self.dose_step) * self.dose_step), _DOSE_DECIMALS))

    def record(self, weight_kg: float, is_child: bool) -> Dict[str, Any]:
        """A `MedicationRecord` dict dosed for this patient.

        Args:
            weight_kg: Weight on the encounter date.
            is_child: Whether paediatric dosing applies.

        Returns:
            The medication record.
        """
        dose = self.dose
        if is_child and self.per_kg is not None:
            dose = self._weight_based(weight_kg)
        elif is_child and self.child_dose is not None:
            dose = self.child_dose
        return {"drug_name": self.drug, "dosage": float(dose), "dosage_unit": self.unit, "route": self.route,
                "frequency": self.frequency, "duration": self.duration, "adherence_status_verified": True}


@dataclass(frozen=True)
class ClinicalTemplate:
    """Authored clinical content for one condition.

    The base fields describe the usual presentation. The `severe_*` fields describe how the same condition
    presents, is diagnosed and is managed when an encounter is Severe or Life Threatening; each falls back to
    its base field when not authored. `durations` fill the `{duration}` slot of the history.
    `emergency_presentation` marks acute presentations assessed in the emergency department even when moderate.
    """

    icd10: str
    diagnosis: str
    history: str
    pertinent_negatives: str
    exam: str
    reasoning: str
    plan: str
    safety_net: str
    severe_history: Optional[str] = None
    # Used instead of `history` for a patient below CHILD_HISTORY_MAX_AGE, for conditions that
    # occur at any age but whose usual story is an adult's -- occupational noise, work avoidance,
    # an industrial eye injury.
    child_history: Optional[str] = None
    severe_durations: Tuple[str, ...] = ("2 days", "3 days", "4 days")
    severe_negatives: Optional[str] = None
    severe_exam: Optional[str] = None
    severe_diagnosis: Optional[str] = None
    severe_icd10: Optional[str] = None
    severe_reasoning: Optional[str] = None
    severe_plan: Optional[str] = None
    vitals: VitalsPattern = VitalsPattern.NORMAL
    durations: Tuple[str, ...] = ("2 days", "3 days", "4 days")
    labs: Tuple[LabPanel, ...] = ()
    imaging: Tuple[ImagingStudy, ...] = ()
    drugs: Tuple[DrugOrder, ...] = ()
    severe_drugs: Tuple[DrugOrder, ...] = ()
    hospital_course: str = "improved steadily with treatment and was clinically stable for discharge"
    discharge_condition: str = "Stable, eating and mobilising independently"
    operative_log: Optional[str] = None
    surgical: bool = False
    icu_when_critical: bool = False
    emergency_presentation: bool = False
    # Some conditions occur at any age and in either sex but have one usual story: a fall that breaks
    # an osteoporotic hip, leakage from a pelvic floor weakened by childbirth. Recorded against a young
    # man that story is wrong rather than merely unusual, so `variants` holds the templates used in its
    # place, the first that fits the patient winning.
    variants: Tuple["PatientVariant", ...] = ()


@dataclass(frozen=True)
class PatientVariant:
    """An alternative template for the patients whose presentation the base story does not describe.

    A variant with neither bound fits everyone, which makes it a base template in disguise; author at
    least one bound.
    """

    template: ClinicalTemplate
    max_age: Optional[float] = None
    min_age: Optional[float] = None
    sex: Optional[str] = None

    def fits(self, age: float, sex: str) -> bool:
        """Whether this variant is the one to tell the patient's story.

        Args:
            age: The patient's age in years at the encounter.
            sex: The patient's recorded sex.

        Returns:
            `True` when every bound the variant declares holds.
        """
        if self.max_age is not None and age >= self.max_age:
            return False
        if self.min_age is not None and age < self.min_age:
            return False
        return self.sex is None or self.sex.upper() == sex.upper()


def template_for_patient(template: ClinicalTemplate, age: float, sex: str) -> ClinicalTemplate:
    """The template whose story fits this patient, the base one when no variant does.

    Args:
        template: The condition's base template.
        age: The patient's age in years at the encounter.
        sex: The patient's recorded sex.

    Returns:
        The template to build the encounter from.
    """
    return next((variant.template for variant in template.variants if variant.fits(age, sex)), template)


def diagnosis_entry(template: ClinicalTemplate, severe: bool) -> Tuple[str, str]:
    """The diagnosis name and ICD-10 code recorded for an encounter, the severe presentation's when it has one.

    Args:
        template: The condition's clinical template.
        severe: Whether the encounter was Severe or worse.

    Returns:
        (diagnosis name, ICD-10 code).
    """
    if severe and template.severe_diagnosis:
        return template.severe_diagnosis, template.severe_icd10 or template.icd10
    return template.diagnosis, template.icd10


def clinical_reasoning(template: ClinicalTemplate, severe: bool) -> str:
    """The assessment reasoning for an encounter, the severe presentation's when it has one.

    Args:
        template: The condition's clinical template.
        severe: Whether the encounter was Severe or worse.

    Returns:
        The reasoning text.
    """
    return template.severe_reasoning if severe and template.severe_reasoning else template.reasoning


def lab(panel_name: str, specimen: str, *metrics: Tuple[str, str, str, str]) -> LabPanel:
    """Shorthand constructor for a lab panel.

    Args:
        panel_name: Panel name in full.
        specimen: One of 'blood', 'urine', 'sputum', 'stool', 'csf'.
        *metrics: (name, usual result, severe result, reference range) tuples.

    Returns:
        The lab panel.
    """
    return LabPanel(panel_name, specimen, tuple(metrics))


CLINICAL_TEMPLATES: Dict[str, ClinicalTemplate] = {}


_SPELLING_NOISE = re.compile(r"[^a-z0-9]+")
_TEMPLATES_BY_SPELLING: Dict[str, str] = {}


def spelling_key(condition: str) -> str:
    """What is left of a condition name once case and punctuation stop distinguishing it.

    The corpus records the same condition under more than one spelling (`Acute Gastroenteritis`
    and `Acute gastroenteritis`, `Urinary Tract Infection` and `Urinary tract infection`), and
    an encounter must be buildable under either.

    Args:
        condition: A condition name.

    Returns:
        The name reduced to lower-case words separated by single spaces.
    """
    return _SPELLING_NOISE.sub(" ", condition.lower()).strip()


def register(templates: Dict[str, ClinicalTemplate]) -> None:
    """Add authored templates to the lookup, refusing silent overwrites.

    Args:
        templates: Condition name to template.

    Raises:
        KeyError: If a condition is registered twice, or two conditions differ only in case
            or punctuation, which would make the spelling fallback ambiguous.
    """
    duplicates = set(templates) & set(CLINICAL_TEMPLATES)
    if duplicates:
        msg = f"Clinical templates registered twice: {sorted(duplicates)}"
        raise KeyError(msg)
    collisions = sorted(name for name in templates if spelling_key(name) in _TEMPLATES_BY_SPELLING)
    if collisions:
        msg = f"Clinical templates differ only in case or punctuation: {collisions}"
        raise KeyError(msg)
    CLINICAL_TEMPLATES.update(templates)
    _TEMPLATES_BY_SPELLING.update({spelling_key(name): name for name in templates})


def _canonical_condition(condition: str) -> Optional[str]:
    """The registered template name for a condition: its own, its alias target, or its spelling twin."""
    import data.encounter_templates  # noqa: F401  (registers templates on first use)

    named = TEMPLATE_ALIASES.get(condition, condition)
    if named in CLINICAL_TEMPLATES:
        return named
    return _TEMPLATES_BY_SPELLING.get(spelling_key(named))


def has_template(condition: str) -> bool:
    """Whether an encounter can be built for a condition.

    Args:
        condition: A condition name.

    Returns:
        `True` when the condition, its alias target, or its spelling twin has an authored template.
    """
    return _canonical_condition(condition) is not None


def template_for(condition: str) -> ClinicalTemplate:
    """The authored clinical template for a condition, its alias target, or its spelling twin.

    Args:
        condition: A condition name.

    Returns:
        The clinical template.

    Raises:
        KeyError: If no template is authored for the condition.
    """
    canonical = _canonical_condition(condition)
    if canonical is None:
        msg = f"No clinical template authored for condition: {condition}"
        raise KeyError(msg)
    return CLINICAL_TEMPLATES[canonical]


TEMPLATE_ALIASES: Dict[str, str] = {}
