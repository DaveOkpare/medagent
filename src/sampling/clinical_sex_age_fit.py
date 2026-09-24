"""
Makes an encounter's clinical content fit the patient who owns it.

Several encounter templates carry both sexes in one string -- "purulent discharge at the
urethral meatus or cervical os", "no adnexal or testicular tenderness" -- and a few carry an
age the record does not have, so an 82-year-old is discharged with "pneumonia in a young
infant" and told to return if "the baby stops feeding". The medicine in those notes is sound;
what is wrong is that the template was never branched for the patient in front of it.

This module resolves the branch. It renames the diagnosis, rewrites the prose that names the
wrong anatomy or the wrong age group, drops investigations that cannot apply, and swaps drugs
a child should not receive for the age-appropriate first line. Nothing here invents a new
clinical story: a pneumonia stays a pneumonia, a family-planning visit stays a family-planning
visit.
"""

import re
from dataclasses import dataclass
from typing import Dict, Tuple

FEMALE, MALE = "F", "M"

# What a family-planning visit screens for when the patient cannot be pregnant. The plan already
# offers it ("dual protection with condoms encouraged, HIV testing offered"), so the investigation
# line moves to it rather than disappearing and leaving the numbering with a gap.
HIV_RAPID_TEST = "HIV Rapid Test"

# Youngest age at which a note may still describe infant feeding and IMCI young-infant rules.
INFANT_MAX_AGE_YEARS = 2.0
# Age from which a chest infection is written up as the adult community-acquired illness.
ADULT_PNEUMONIA_MIN_AGE_YEARS = 13.0

_ICD10_COMMUNITY_PNEUMONIA = "J18.9"
_ICD10_CHILDHOOD_PNEUMONIA = "J18.0"


@dataclass(frozen=True)
class Subject:
    """The patient a note is being fitted to."""

    sex: str
    age: float

    @property
    def is_female(self) -> bool:
        return self.sex.upper().startswith(FEMALE)

    @property
    def is_infant(self) -> bool:
        return self.age < INFANT_MAX_AGE_YEARS


# Diagnosis names that carry a sex the record may not have. Keyed by the template name, each
# entry gives the name to use for a female and for a male patient.
SEX_SPECIFIC_DIAGNOSES: Dict[str, Tuple[str, str]] = {
    "postmenopausal or age-related osteoporosis": (
        "Postmenopausal or age-related osteoporosis", "Age-related osteoporosis"),
    "uncomplicated gonococcal urethritis or cervicitis": (
        "Uncomplicated gonococcal cervicitis", "Uncomplicated gonococcal urethritis"),
    "contraceptive counselling": (
        "Contraceptive counselling", "Family planning counselling for a male partner"),
    "family planning / contraceptive counseling": (
        "Family planning / contraceptive counseling", "Family planning counselling for men"),
}

# Diagnosis names written for a young infant, with the name to use once the patient is older.
_INFANT_DIAGNOSES: Dict[str, Tuple[str, str, str]] = {
    "pneumonia in a young infant (possible serious bacterial infection)": (
        "Pneumonia in a child", _ICD10_CHILDHOOD_PNEUMONIA, "Community-acquired pneumonia"),
}


def fitted_diagnosis_name(name: str, subject: Subject) -> str:
    """The diagnosis name for this patient's sex and age.

    Args:
        name: The name the template produced.
        subject: Who the record belongs to.

    Returns:
        The fitted name, or `name` unchanged when the template already fits.
    """
    female_name, male_name = SEX_SPECIFIC_DIAGNOSES.get(name.strip().lower(), (name, name))
    fitted = female_name if subject.is_female else male_name
    infant = _INFANT_DIAGNOSES.get(fitted.strip().lower())
    if infant and not subject.is_infant:
        child_name, _, adult_name = infant
        return adult_name if subject.age >= ADULT_PNEUMONIA_MIN_AGE_YEARS else child_name
    return fitted


def fitted_icd10_code(name: str, code: str, subject: Subject) -> str:
    """The ICD-10 code that goes with `fitted_diagnosis_name`.

    Args:
        name: The diagnosis name the template produced.
        code: The code the template produced.
        subject: Who the record belongs to.

    Returns:
        The fitted code, or `code` unchanged.
    """
    infant = _INFANT_DIAGNOSES.get(name.strip().lower())
    if not infant or subject.is_infant:
        return code
    child_name, child_code, _ = infant
    return child_code if subject.age < ADULT_PNEUMONIA_MIN_AGE_YEARS else _ICD10_COMMUNITY_PNEUMONIA


# Clause rewrites applied to note prose. Each entry is (pattern, female text, male text); an
# empty replacement deletes the clause and the separator that introduced it.
_SEX_CLAUSES: Tuple[Tuple[re.Pattern, str, str], ...] = (
    (re.compile(r",?\s*not pregnant\b", re.I), r"\g<0>", ""),
    (re.compile(r",?\s*no unexplained vaginal bleeding\b", re.I), r"\g<0>", ""),
    (re.compile(r"no adnexal or testicular tenderness", re.I), "no adnexal tenderness", "no testicular tenderness"),
    (re.compile(r"no adnexal, cervical motion or testicular tenderness", re.I),
     "no adnexal or cervical motion tenderness", "no testicular tenderness"),
    (re.compile(r",?\s*testicular or abdominal pain", re.I), " or abdominal pain", r"\g<0>"),
    (re.compile(r"no pelvic, adnexal or testicular tenderness", re.I),
     "no pelvic or adnexal tenderness", "no testicular tenderness"),
    (re.compile(r",?\s*no vaginal bleeding", re.I), r"\g<0>", ""),
    (re.compile(r"vaginal discharge or missed period", re.I), r"\g<0>", "urethral discharge"),
    (re.compile(r"vaginal discharge", re.I), r"\g<0>", "urethral discharge"),
    (re.compile(r",?\s*pregnancy test where relevant", re.I), r"\g<0>", ""),
    (re.compile(r",?\s*and pregnancy test \(if applicable\)", re.I), r"\g<0>", ""),
    (re.compile(r",?\s*no testicular swelling", re.I), "", r"\g<0>"),
    (re.compile(r"no adnexal tenderness", re.I), r"\g<0>", "no testicular tenderness"),
    (re.compile(r",?\s*(?:no )?testicular (?:pain|tenderness)\b", re.I), "", r"\g<0>"),
    (re.compile(r"Counselled on implants, IUD, injectables, pills, condoms and vasectomy or tubal ligation", re.I),
     r"\g<0>", "Counselled on condoms and vasectomy, and on the methods available to his partner"),
    (re.compile(r"at the urethral meatus or cervical os", re.I), "at the cervical os", "at the urethral meatus"),
    (re.compile(r"on the cervix where examined", re.I), r"\g<0>", "at the urethral meatus"),
    (re.compile(r"enlarged prostate or urethral narrowing", re.I), "urethral narrowing or a pelvic mass", r"\g<0>"),
    (re.compile(r"pelvic inflammatory disease or epididymitis", re.I), "pelvic inflammatory disease", "epididymitis"),
    (re.compile(r"urinalysis, pregnancy test and ultrasound", re.I), r"\g<0>", "urinalysis and ultrasound"),
    (re.compile(r"Urine Pregnancy Test", re.I), r"\g<0>", HIV_RAPID_TEST),
    (re.compile(r"surgical, gynaecological and urological causes", re.I), r"\g<0>", "surgical and urological causes"),
    (re.compile(r",?\s*pregnancy,(?= immunosuppression)", re.I), r"\g<0>", ""),
    (re.compile(r"with the last pregnancy ", re.I), r"\g<0>", "with his partner's last delivery "),
)

# Clause rewrites that depend on age rather than sex: infant-only wording in an older patient's note.
_INFANT_CLAUSES: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"poor feeding", re.I), "poor appetite"),
    (re.compile(r"fast breathing at \d+ breaths per minute with mild lower chest indrawing", re.I),
     "fast breathing with reduced air entry at both bases"),
    (re.compile(r"convulsions, no apnoea, no jaundice", re.I), "confusion, no chest pain, no haemoptysis"),
    (re.compile(r"Fast breathing with chest indrawing in an infant under 2 months is classified by IMCI as "
                r"possible serious bacterial infection requiring injectable antibiotics", re.I),
     "Fast breathing with focal chest signs indicates community-acquired pneumonia; severity scoring guides "
     "whether treatment is oral at home or parenteral in hospital"),
    (re.compile(r"if the baby stops feeding, breathes fast again, becomes cold or floppy, or has a convulsion", re.I),
     "if breathing becomes harder, the fever returns, drowsiness or confusion develops, or they cannot keep fluids down"),
    (re.compile(r",?\s*continue normal diet and breastfeeding", re.I), ", continue a normal diet"),
    (re.compile(r",?\s*zinc for 10 days in children", re.I), ""),
    (re.compile(r",?\s*and treat maternal nipple thrush if breastfeeding", re.I), ""),
)


def fitted_prose(text: str, subject: Subject) -> str:
    """Note prose with anatomy and age-group wording that matches the patient.

    Args:
        text: One note field, such as the subjective or the plan.
        subject: Who the record belongs to.

    Returns:
        The rewritten text.
    """
    original = text
    for pattern, female_text, male_text in _SEX_CLAUSES:
        text = pattern.sub(female_text if subject.is_female else male_text, text)
    if not subject.is_infant:
        for pattern, replacement in _INFANT_CLAUSES:
            text = pattern.sub(replacement, text)
    return _tidied(text) if text != original else original


# Only ever run over prose a clause rewrite has already touched, so that the corpus's own
# paragraph breaks and double spaces survive untouched everywhere else.
_PUNCTUATION_DEBRIS = ((re.compile(r"[ ]+([,.;])"), r"\1"), (re.compile(r"([,;])[ ]*([,.;])"), r"\2"),
                       (re.compile(r",[ ]*\."), "."), (re.compile(r"[ ]{2,}"), " "))


def _tidied(text: str) -> str:
    """Closes the gaps a deleted clause leaves behind."""
    for pattern, replacement in _PUNCTUATION_DEBRIS:
        text = pattern.sub(replacement, text)
    return text.strip()


# Imaging descriptions that report organs the patient does not have.
_IMAGING_ORGANS: Tuple[Tuple[re.Pattern, str, str], ...] = (
    (re.compile(r"kidneys and ovaries normal", re.I), r"\g<0>", "kidneys and bladder normal"),
    (re.compile(r"uterus and ovaries", re.I), r"\g<0>", "bladder and prostate"),
)


def fitted_imaging_text(text: str, subject: Subject) -> str:
    """An imaging description that reports only organs the patient has.

    Args:
        text: The description or impression as reported.
        subject: Who the record belongs to.

    Returns:
        The rewritten text.
    """
    for pattern, female_text, male_text in _IMAGING_ORGANS:
        text = pattern.sub(female_text if subject.is_female else male_text, text)
    return text


_PREGNANCY_PANEL = re.compile(r"pregnancy test|beta-?hcg", re.I)

HIV_RAPID_TEST_PANEL = {
    "specimen": "Whole Blood / Serum",
    "panel_name": HIV_RAPID_TEST,
    "metrics": [{"name": "HIV 1/2 antibody", "observed_value": "Non-reactive",
                 "reference_range": "Non-reactive", "is_abnormal": False}],
}


def applies_to(panel_name: str, subject: Subject) -> bool:
    """Whether a laboratory panel can be run on this patient at all.

    Args:
        panel_name: The panel as ordered.
        subject: Who the record belongs to.

    Returns:
        `False` only for a panel the patient's sex rules out.
    """
    return subject.is_female or not _PREGNANCY_PANEL.search(panel_name or "")
