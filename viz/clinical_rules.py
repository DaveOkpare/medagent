"""Reference tables for the semantic cohort checks in `semantic_checks.py`.

Everything here is data, not logic: term patterns, ICD-10 prefixes, drug limits and growth
medians. Keeping them apart from the checks means a false positive is fixed by editing a table
rather than a rule. The viewer stays stdlib-only, so nothing here imports the generator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

DAYS_PER_YEAR = 365.0

# ---- sex- and age-bound terms ----------------------------------------------------------------

FEMALE_ONLY_TERMS = re.compile(
    r"pregnan|postpartum|post-partum|puerper|eclampsia|menstru|menorrh|dysmenorr|amenorr|ovar(y|ian)"
    r"|uter(ine|us)|\bcervix\b|cervical (cancer|carcinoma|intraepithelial|screening)|vagin|vulv|endometri"
    r"|fibroid|mastitis|miscarriage|abortion|ectopic|placent|obstetric|\blabou?r\b|menopaus|breast engorgement",
    re.I,
)
MALE_ONLY_TERMS = re.compile(
    r"prostat|testic|scrot|erectile|priapism|penile|phimosis|hydrocele|varicocele|epididym|orchitis"
    r"|balanitis|male infertility",
    re.I,
)
# Infant feeding is about the baby, whatever the baby's sex.
INFANT_FEEDING_TERMS = re.compile(r"breastfeed|breast-feed|lactation", re.I)
INFANT_FEEDING_MAX_AGE = 2.0

# ICD-10 chapters that settle sex on their own.
FEMALE_ONLY_ICD_PREFIXES = ("O", "N7", "N8", "N9", "C51", "C52", "C53", "C54", "C55", "C56", "C57", "C58")
MALE_ONLY_ICD_PREFIXES = ("N40", "N41", "N42", "N43", "N44", "N45", "N46", "N47", "N48", "N49", "N50",
                          "N51", "C61", "C62", "C63")

# A man's own record should never say these about him.
FEMALE_HISTORY_PHRASES = re.compile(
    r"last menstrual period|\blmp\b|periods? (that )?(have |has )?stopped|last pregnancy|\bgravida\b"
    r"|weeks pregnant|trimester|missed (a )?period|vaginal (discharge|bleeding)|heavy (menstrual )?periods"
    r"|between periods|intermenstrual",
    re.I,
)
# Menstrual wording that cannot describe a young girl or an old woman.
MENSTRUAL_NOTE_PHRASES = re.compile(
    r"missed (a )?period|last menstrual period|\blmp\b|heavy (menstrual )?periods|between periods|weeks pregnant", re.I)
MENSTRUAL_NOTE_AGE_RANGE = (9.0, 60.0)

# Female-typical problems a man has only with a cause of his own.
MALE_EXCEPTION_TERMS = ((re.compile(r"stress (urinary )?incontinence", re.I), re.compile(r"prostat", re.I)),)

PREGNANCY_MIN_AGE = 10.0
PREGNANCY_MAX_AGE = 55.0


@dataclass(frozen=True)
class AgeBound:
    """A term that is implausible below or above an age at the time it is recorded."""

    pattern: re.Pattern
    min_age: float | None
    max_age: float | None
    label: str
    unless: re.Pattern | None = None


# Wording that makes an out-of-age term a piece of history rather than a current diagnosis.
HISTORICAL_MENTION = re.compile(r"\bpast\b|history|sequel|follow.?up", re.I)

AGE_BOUND_TERMS: tuple[AgeBound, ...] = (
    AgeBound(re.compile(r"febrile (seizure|convulsion)|intussusception|kwashiorkor|marasmus|bronchiolitis"
                        r"|\bcroup\b|napkin|diaper|teething|infant colic|developmental milestone"
                        r"|growth monitoring|possible serious bacterial infection|young infant", re.I),
             None, 13.0, "paediatric-only"),
    AgeBound(re.compile(r"neonat|newborn|birth asphyxia|hypoxic.isch", re.I), None, 2.0, "neonatal",
             HISTORICAL_MENTION),
    AgeBound(re.compile(r"menopaus", re.I), 35.0, None, "menopause"),
    AgeBound(re.compile(r"benign prostatic|\bbph\b", re.I), 35.0, None, "prostatic hyperplasia"),
    AgeBound(re.compile(r"presbyop|presbycusis", re.I), 35.0, None, "age-related sensory loss"),
    AgeBound(re.compile(r"dementia|alzheimer", re.I), 45.0, None, "dementia"),
    AgeBound(re.compile(r"osteoporo|osteoarthritis", re.I), 25.0, None, "degenerative joint/bone"),
    AgeBound(re.compile(r"stress (urinary )?incontinence", re.I), 16.0, None, "stress incontinence"),
    AgeBound(re.compile(r"neck of femur|hip fracture|fractured hip|femoral neck", re.I), 40.0, None,
             "fragility hip fracture", re.compile(r"road|traffic|motor|\brta\b|crash|collision|high.energy|height", re.I)),
    AgeBound(re.compile(r"erectile|alcohol (use disorder|dependence|withdrawal)|delirium tremens|silicosis"
                        r"|noise.induced hearing", re.I), 12.0, None, "adult-only"),
)

# Neonatal wording copied into an older patient's note.
NEONATAL_NOTE_PHRASES = re.compile(r"now \d+ (days?|weeks?) old|noticed at birth|born \d+ (days?|weeks?) ago", re.I)
NEONATAL_NOTE_MAX_AGE = 1.0

# Occupational wording copied into a child's note.
ADULT_NOTE_PHRASES = re.compile(
    r"years (of|near) (loud )?machin|metal grinding|battery recycling|hearing protection at work"
    r"|post-retirement|at work\b",
    re.I,
)
ADULT_NOTE_MIN_AGE = 12.0

# ---- one-time, fatal and sequela conditions --------------------------------------------------

# Illnesses that confer lifelong immunity or happen once: a second episode is a copy.
ONE_TIME_ILLNESSES: dict[str, re.Pattern] = {
    "measles": re.compile(r"\bmeasles\b", re.I),
    "mumps": re.compile(r"\bmumps\b", re.I),
    "rubella": re.compile(r"\brubella\b", re.I),
    "chickenpox": re.compile(r"chickenpox|\bvaricella\b(?! zoster)", re.I),
    "yellow fever": re.compile(r"yellow fever", re.I),
    "Marburg": re.compile(r"marburg", re.I),
    "Ebola": re.compile(r"ebola", re.I),
    "hepatitis A": re.compile(r"hepatitis a\b", re.I),
    "birth asphyxia": re.compile(r"birth asphyxia|hypoxic.isch", re.I),
}
# Two mentions further apart than this are two episodes rather than one illness and its review.
EPISODE_GAP_DAYS = 60.0

# Clinical rabies is fatal; the rabies vaccine and post-exposure prophylaxis are not.
FATAL_ILLNESS = re.compile(r"clinical rabies|rabies \(encephalitic|rabies \(paralytic|hydrophobia", re.I)
FATAL_ICD_PREFIXES = ("A82",)
FATAL_GRACE_DAYS = 14.0
# Signs of established rabies written into a note: the diagnosis in all but name.
FATAL_NOTE_SIGNS = re.compile(r"hydrophobia|fear of water|aerophobia|spasms? (on|when) (drinking|swallowing)"
                              r"|tingling[^.]{0,40}(healed|bite)", re.I)
# Sentences that advise, test for or deny something rather than record that it happened:
# "return with tingling at the bite site", "sickle cell status to be checked".
NOTE_HEDGE = re.compile(r"\breturn|\bif\b|watch for|warn|advis|should|\bno\b|\bnot\b|denies|without|exclud"
                        r"|status|screen|\btest|check|rule out|risk"
                        # A sentence that orders a search for something is not a sentence recording it.
                        r"|assess|evaluat|investigat|work-?up|differential|\bsuch as\b", re.I)
# Slack for "-2 years" versus an age of 1.99, so rounding never reads as a record before birth.
BIRTH_SLACK_DAYS = 14.0


@dataclass(frozen=True)
class Sequela:
    """A late effect that needs its cause somewhere earlier in the record."""

    label: str
    pattern: re.Pattern
    cause: re.Pattern


SEQUELAE: tuple[Sequela, ...] = (
    Sequela("amputation", re.compile(r"amput|prosthe", re.I),
            re.compile(r"amputation (performed|surgery)|traumatic amputation|gangrene|diabet|peripheral arter|crush"
                       r"|landmine|blast", re.I)),
    Sequela("post-polio", re.compile(r"post-polio", re.I),
            re.compile(r"poliomyelitis|acute flaccid paralysis|\bpolio\b(?!.*vaccin)", re.I)),
    Sequela("post-TB lung disease", re.compile(r"post-tuberculosis|post-tb", re.I),
            re.compile(r"(?<!post-)tuberculosis|(?<!post-)\btb\b", re.I)),
    Sequela("post-stroke", re.compile(r"post-stroke|after (ischaemic )?stroke|late effect of .*stroke", re.I),
            re.compile(r"(?<!post-)stroke(?! rehab)|cerebral infarction|cerebrovascular accident", re.I)),
)

# ---- long-term conditions that belong on the chronic list ------------------------------------

LONG_TERM_FAMILIES: dict[str, re.Pattern] = {
    "HIV": re.compile(r"\bhiv\b|human immunodeficiency", re.I),
    "diabetes": re.compile(r"diabet|\bdka\b|hyperosmolar", re.I),
    # The pregnancy exclusion is confined to the same clause: a history lists many diagnoses, and a
    # pregnancy recorded elsewhere in it does not make an earlier hypertension gestational.
    "hypertension": re.compile(
        r"(?<!pulmonary )(?<!portal )(?<!intracranial )(?<!gestational )hypertens(ion|ive)(?![^;]*pregnan)", re.I),
    "chronic kidney disease": re.compile(r"chronic kidney|\bckd\b|end.stage (renal|kidney)|dialysis", re.I),
    "heart failure": re.compile(r"heart failure|cardiomyopathy", re.I),
    "epilepsy": re.compile(r"epilep", re.I),
    "asthma": re.compile(r"\basthma", re.I),
    # "mini-stroke" is the lay name for a TIA, which is not a stroke and puts nothing on a problem list.
    "stroke": re.compile(r"(?<!heat )(?<!mini-)(?<!mini)stroke|cerebral infarction", re.I),
    "cancer": re.compile(r"carcinoma|cancer(?! (screening|risk))|lymphoma|leuka?emia|sarcoma|myeloma", re.I),
    "cirrhosis / chronic liver disease": re.compile(r"cirrhosis|chronic hepatitis b|chronic liver", re.I),
    "sickle cell disease": re.compile(r"sickle cell (disease|anaemia|anemia|crisis)|\bhbss\b", re.I),
    "COPD": re.compile(r"\bcopd\b|chronic obstructive", re.I),
    "albinism": re.compile(r"albinism", re.I),
    "paraplegia / spinal cord injury": re.compile(r"parapleg|quadripleg|tetrapleg|spinal cord injury", re.I),
    "Down syndrome": re.compile(r"down syndrome|trisomy 21", re.I),
    "cerebral palsy": re.compile(r"cerebral palsy", re.I),
    # A lost limb is permanent, and the visits it generates afterwards are about the prosthesis and
    # the residual limb rather than about the amputation, so the listing and the encounters that
    # support it are worded differently. Nothing here matches a prosthetic hip or heart valve.
    "limb loss": re.compile(r"amputat|amputee|residual limb|transtibial|transfemoral|"
                            r"acquired absence of (?:lower|upper) limb|"
                            r"prosthetic (?:limb|fit|rehabilitation|assessment|discomfort)", re.I),
}

# A family match inside one of these names is a test, a risk or a screen, not a diagnosis.
# "Evaluation of lower gastrointestinal symptoms for colorectal cancer" is a work-up that names the
# disease it is looking for; so is a query about one. Reading either as a diagnosis asks the problem
# list to carry a cancer nobody has found.
HEDGED_DIAGNOSIS = re.compile(r"screen|\btest|exposure|prophylaxis|\bprep\b|\bpep\b|counsel|\brisk\b|negative"
                              r"|contact|suspect|gestational|family history|evaluation|\bquery\b"
                              r"|under investigation|triage", re.I)

# A comorbidity listed in a note ("background of Alzheimer's, hypertension...") that the patient
# does not have is another patient's template.
BACKGROUND_CLAUSE = re.compile(r"background of ([^.;]+)", re.I)
BACKGROUND_FAMILIES = {"dementia": re.compile(r"dementia|alzheimer", re.I),
                       "urinary incontinence": re.compile(r"incontinence", re.I)}
# Sickle-cell content filed under another condition.
SICKLE_CELL_NOTE = re.compile(r"sickle[\s\u2010-\u2015-]?cell|vaso-?occlusive|avascular necrosis", re.I)
SICKLE_CELL = re.compile(r"sickle", re.I)

# A proxy's one-off reason copied into every clinical note.
PROXY_NOTE_PHRASE = re.compile(r"attended with (a|his|her|their) (friend|colleague|neighbou?r|co-?worker|roommate)"
                               r"|(friend|colleague|neighbou?r|co-?worker|roommate),? who (reports|describes)", re.I)
PROXY_NOTE_MIN_ENCOUNTERS = 3
PROXY_NOTE_SHARE = 0.5

# Two notes sharing this share of word trigrams, once numbers are masked, are one note copied.
NEAR_DUPLICATE_RATIO = 0.8
NOTE_COMPARE_WORDS = 150
NOTE_MIN_SHINGLES = 15

# ---- drugs -------------------------------------------------------------------------------------

DOSES_PER_DAY = {
    "once daily": 1, "every 24 hours": 1, "twice daily": 2, "every 12 hours": 2,
    "three times daily": 3, "every 8 hours": 3, "four times daily": 4, "every 6 hours": 4,
    "every 4 hours": 6,
}
MG_PER_UNIT = {"mg": 1.0, "g": 1000.0, "mcg": 0.001}

# (floor, ceiling) in mg/kg per dose for children. Ceilings sit 1.5x above the usual maximum and
# floors well under the usual minimum, so only a clearly adult or clearly token dose trips them.
PAEDIATRIC_MG_PER_KG_DOSE: dict[str, tuple[float, float]] = {
    "paracetamol": (7.5, 22.5),
    "ibuprofen": (3.0, 15.0),
    "amoxicillin": (10.0, 67.5),
    "metronidazole": (3.0, 15.0),
    "nitrofurantoin": (0.5, 2.7),
    # 1-3 mg/kg a day in divided doses, so 1.5 mg/kg is the usual most per dose; a once-daily
    # order of the whole day's amount is legitimate, which is what the 1.5x ceiling leaves room for.
    "diclofenac": (0.15, 2.25),
}
# How a note says a child came by a drug nobody prescribed them: the commonest paediatric poisoning
# there is, and not a prescribing error.
SWALLOWED_BY_ACCIDENT = re.compile(r"swallow|ingest|accidental|found (?:an? )?(?:open )?strip|"
                                   r"tablets? (?:are |is )?missing|playing near|out of (?:his|her|their) reach"
                                   r"|locked away|grandmother's|grandfather's|relative's", re.I)
PAEDIATRIC_DOSING_MAX_AGE = 12.0
ADULT_WEIGHT_KG = 40.0

# Artemether per dose by weight band (WHO), as (band floor kg, artemether mg).
ARTEMETHER_BANDS = ((35.0, 80.0), (25.0, 60.0), (15.0, 40.0), (5.0, 20.0))
ARTEMETHER_MG_PER_TABLET = 20.0
# Larger "mg" doses are the lumefantrine or combined strength, not artemether.
ARTEMETHER_MAX_PLAUSIBLE_MG = 200.0
DOSE_TOLERANCE = 1.5

# Total mg per day above which the dose is unsafe at any adult size.
DAILY_MAX_MG: dict[str, float] = {
    "atenolol": 100, "lithium": 1800, "tramadol": 400, "paracetamol": 4000, "ibuprofen": 3200,
    "metformin": 3000, "carbamazepine": 1600, "amlodipine": 10, "phenobarbital": 300,
    "phenytoin": 600, "digoxin": 0.25, "atorvastatin": 80, "hydrochlorothiazide": 50,
}
# Single doses below these are a per-kg value, a per-hour rate or the wrong unit, not a dose.
MIN_SINGLE_DOSE_MG: dict[str, float] = {
    "levetiracetam": 125, "carbamazepine": 50, "valpro": 100, "phenytoin": 25, "artesunate": 10,
    "spironolactone": 12.5, "atorvastatin": 5, "amoxicillin": 50,
}
# Drugs given once, whatever the frequency field says.
# Intravenous immunoglobulin is deliberately spread over two to five days -- a gram per kilogram a day
# -- so it is the one immunoglobulin a daily schedule is right for. An anti-D or a rabies
# immunoglobulin is the single dose this pattern is looking for.
INTRAVENOUS_IMMUNOGLOBULIN = re.compile(r"\bivig\b|intravenous immunoglobulin|immunoglobulin \(ivig\)", re.I)
SINGLE_DOSE_DRUGS = re.compile(r"antitoxin|immunoglobulin|toxoid|tetanus-diphtheria|benzathine"
                               r"|tenecteplase|alteplase|streptokinase", re.I)
SINGLE_DOSE_DURATION = re.compile(r"single|once|\bstat\b|1 dose|one dose|^\s*1 day", re.I)
REPEATING_FREQUENCIES = frozenset({"once daily", "every 24 hours", "twice daily", "every 12 hours",
                                   "three times daily", "every 8 hours", "four times daily", "every 6 hours"})
LOADING_DOSE = re.compile(r"loading", re.I)
INSULIN = re.compile(r"insulin", re.I)
# A dose written per unit of time is already a rate, so it needs no period to be read against.
RATE_UNIT = re.compile(r"/\s*(?:hour|hr|min)|per hour", re.I)
INFUSION = re.compile(r"infusion|continuous|/\s*h(ou)?r|per hour", re.I)
INTRAVENOUS = frozenset({"iv", "intravenous"})

NON_SELECTIVE_BETA_BLOCKERS = re.compile(r"propranolol|timolol|carvedilol|labetalol|nadolol|sotalol", re.I)
AROMATIC_ANTIEPILEPTICS = re.compile(r"carbamazepine|oxcarbazepine|lamotrigine|phenytoin|phenobarbital", re.I)
SJS_TEN = re.compile(r"stevens.johnson|toxic epidermal necrolysis|\bsjs\b", re.I)
SSRIS = ("fluoxetine", "sertraline", "paroxetine", "citalopram", "escitalopram", "fluvoxamine")
NIMODIPINE = re.compile(r"nimodipine", re.I)
SUBARACHNOID = re.compile(r"subarachnoid|\bsah\b", re.I)
SUBARACHNOID_ICD_PREFIX = "I60"
TENOFOVIR_DISOPROXIL = re.compile(r"tenofovir(?!\s*alafenamide)|\btdf\b|\btld\b", re.I)
TENOFOVIR_ALAFENAMIDE = re.compile(r"alafenamide|\btaf\b", re.I)
ADVANCED_CKD = re.compile(r"stage (3b|4|5)|end.stage (renal|kidney)|\beskd\b|\besrd\b|dialysis", re.I)
ADVANCED_CKD_ICD_PREFIXES = ("N18.4", "N18.5", "N18.6")
METFORMIN = re.compile(r"metformin", re.I)
# Oestrogen drives a hormone-receptor-positive breast cancer, so replacing it in a woman who has one
# is giving the tumour what it grows on. The menopausal symptoms it was prescribed for are treated
# without hormones instead.
HORMONE_REPLACEMENT = re.compile(r"estradiol|oestradiol|conjugated (?:o?estrogen)|"
                                 r"hormone replacement|\bHRT\b|tibolone|premarin", re.I)
BREAST_CANCER = re.compile(r"breast cancer|breast carcinoma|carcinoma of the breast|"
                           r"(?:ductal|lobular) carcinoma", re.I)
METFORMIN_BARRIERS = re.compile(r"end.stage (renal|kidney)|dialysis|stage [45]\b|decompensated cirrhosis"
                                r"|hepatic encephalopathy|type 1 diabetes", re.I)
PREGNANCY_UNSAFE_DRUGS = re.compile(
    r"lisinopril|enalapril|captopril|ramipril|perindopril|losartan|valsartan|candesartan|telmisartan"
    r"|atorvastatin|simvastatin|rosuvastatin|pravastatin|warfarin|valpro|methotrexate|isotretinoin",
    re.I,
)

# ---- pregnancy episodes ------------------------------------------------------------------------

PREGNANCY_ICD_PREFIXES = ("O1", "O2", "O3", "O4", "Z33", "Z34", "Z35", "Z36")
PREGNANCY_TEXT = re.compile(r"\b\d{1,2} weeks'? (pregnant|gestation|of gestation)|currently pregnant|antenatal"
                            r"|pregnancy", re.I)
# What counts as a note stating this patient is pregnant now. Narrower than the wording accepted in
# a coded diagnosis, because free text says "pregnancy" while advising about future ones, warning
# against a drug in pregnancy, or recording that there is none.
# "a pregnant woman" is almost always somebody else -- the contact a child with rubella must stay
# away from -- so only a stated gestation or a booked antenatal visit counts.
PREGNANCY_STATED = re.compile(r"\b\d{1,2} weeks'? (?:pregnant|gestation|of gestation)|currently pregnant"
                              r"|antenatal (?:care|visit|follow|clinic|booking)", re.I)
# How a previous baby was born, which stays relevant for the rest of a woman's obstetric life.
OBSTETRIC_HISTORY = re.compile(r"miscarriage|abortion|ectopic|delivery|delivered|labour|labor|"
                               r"caesarean|cesarean|stillbirth|post-?partum", re.I)
# Events that end a pregnancy within days. Postpartum mood disorders are excluded: they follow a
# delivery by months and would read as a second one.
# O14 is pre-eclampsia, which is carried on rather than delivered by; O15 is eclampsia, which is not.
DELIVERY_ICD_PREFIXES = ("O15", "O6", "O7", "O80", "O81", "O82", "O83", "O84", "O85", "O86")
DELIVERY_TEXT = re.compile(
    r"obstructed labou?r|(?<!pre-)(?<!pre)eclampsia|\bdelivery\b|post-?partum ha?emorrhage|puerperal sepsis", re.I)
# A delivery implies the woman was pregnant through this window before it.
# Before this a pregnancy is not yet knowable: the missed period is what brings a woman in, so a visit
# in the fortnight either side of conception cannot be faulted for saying nothing about it.
PREGNANCY_KNOWABLE_DAYS = 35.0
# A visit this close to the end belongs to the delivery rather than to the months leading to it.
UNRECORDED_PREGNANCY_TAIL_DAYS = 14.0
GESTATION_WEEKS = re.compile(r"(\d{1,2}) weeks'? (?:pregnant|gestation|of gestation|of pregnancy)"
                             r"|(\d{1,2})[- ]weeks?'? (?:pregnancy|antenatal|gestation)", re.I)
# The corpus writes clinical text with typographic hyphens and thin spaces by design: "20<narrow
# space>weeks gestation" is the same phrase as "20 weeks gestation", and a pattern that only knows
# the plain forms reads the note as silent. What is stored keeps its own spelling; the checks read a
# folded copy.
TYPOGRAPHY = str.maketrans({character: "-" for character in "\u2010\u2011\u2012\u2013\u2014\u2212"}
                           | {character: " " for character in "\u00a0\u2007\u2009\u202f"})


def folded(text: str) -> str:
    """The text with typographic hyphens and thin spaces folded to their plain forms.

    Args:
        text: Clinical prose as it is stored.

    Returns:
        The folded copy, for matching only.
    """
    return text.translate(TYPOGRAPHY)


# One clause of a note, so a gestation is read against the sentence that states it.
NOTE_SENTENCE = re.compile(r"[^.;\n]+")
# A gestation attached to a birth is how old the baby was when it arrived, not a pregnancy anyone is
# carrying now: a three-week-old born at 33 weeks is a preterm infant, not a pregnant one.
BIRTH_GESTATION = re.compile(r"\bborn\b|\bbirth weight\b|\bat birth\b|\bdelivered at\b|\bgestation at birth\b", re.I)
# A sentence looking back at an earlier visit states that visit's gestation, not the one today.
RECALLED_VISIT = re.compile(r"\b(?:was|were|had been)\b[^.;]*\b(?:reviewed|seen|attended|booked|recorded|diagnosed)\b"
                            r"|\b(?:days?|weeks?|months?|years?) ago\b|\blast (?:visit|review|admission)\b", re.I)
FUNDAL_HEIGHT_CM = re.compile(r"fundal height (?:of )?(\d+(?:\.\d+)?)", re.I)
MAX_FUNDAL_HEIGHT_CM = 45.0
MAX_GESTATION_WEEKS = 44
# How far a pregnancy had run when it ended this way, for a record that states no gestation. A
# pregnancy ending in eclampsia is delivered early to end it; an ectopic never reaches the second
# trimester. Dating every ending from nine months instead puts visits inside a pregnancy that had not
# begun.
GESTATION_AT_ENDING_WEEKS = ((re.compile(r"ectopic", re.I), 8),
                             (re.compile(r"miscarriage|abortion", re.I), 10),
                             (re.compile(r"(?<!pre-)(?<!pre)eclampsia", re.I), 34))
FULL_TERM_WEEKS = 40
# How far two gestational ages may disagree about the conception date before they are two stories.
CONCEPTION_TOLERANCE_DAYS = 28.0
PREGNANCY_DAYS = 280.0
POSTPARTUM_SIGNS = re.compile(r"post-?partum|puerper|engorge|milk came in|delivered (a|her) baby", re.I)
PREGNANCY_ENDING = re.compile(r"miscarriage|abortion|ectopic|delivery|delivered|post-?partum|stillbirth", re.I)
# Postpartum wording this far into a pregnancy cannot be about this pregnancy's baby: the upper bound
# is the threshold of viability, beyond which a postpartum visit is a plausible preterm delivery.
MID_PREGNANCY_DAYS = (28.0, 24 * 7.0)
MIN_DAYS_BETWEEN_DELIVERIES = 240.0
SAME_DELIVERY_DAYS = 60.0

# ---- growth ------------------------------------------------------------------------------------

# Sex-averaged WHO median weight (kg) by age in years; interpolated between points.
MEDIAN_WEIGHT_BY_AGE = (
    (0.0, 3.3), (0.083, 4.3), (0.167, 5.3), (0.25, 6.1), (0.333, 6.7), (0.5, 7.6), (0.75, 8.7), (1.0, 9.4),
    (1.5, 10.7), (2.0, 12.0), (3.0, 14.1), (4.0, 16.1), (5.0, 18.1), (6.0, 20.5), (7.0, 22.9), (8.0, 25.5),
    (9.0, 28.5), (10.0, 32.0), (11.0, 36.0), (12.0, 40.5), (13.0, 45.5), (14.0, 50.0), (15.0, 53.5),
    (16.0, 56.5), (17.0, 58.5), (18.0, 60.0),
)
CHILD_MAX_AGE = 18.0
# How far a child's weight-for-age may move relative to itself between two close encounters.
GROWTH_SWING_LIMITS = ((120.0, 0.15), (365.0, 0.25))
WEIGHT_FOR_AGE_RANGE = (0.5, 2.0)

# ---- volume ------------------------------------------------------------------------------------

INFANT_MAX_AGE_DAYS = 365.0
INFANT_EVENTS_PER_WEEK_OF_LIFE = 1.0
INFANT_EVENT_FLOOR = 6
CATASTROPHE_WINDOW_DAYS = 365.0
CATASTROPHES_PER_WINDOW = 4
CATASTROPHE_MAX_LISTED_CONDITIONS = 1
# Fixation is a share of what a record discusses, not a count: a chronic condition in six of
# fifty-one segments is the opposite of fixated, and five of six is the thing worth seeing.
TOPIC_FIXATION_SEGMENTS = 5
TOPIC_FIXATION_SHARE = 0.40
ENCOUNTER_OVERLINK_SEGMENTS = 6
LISTED_CONDITION_MIN_ENCOUNTERS = 6

# ---- links -------------------------------------------------------------------------------------

STALE_LINK_MIN_GAP_DAYS = 365.0
NEWER_ENCOUNTER_MIN_GAP_DAYS = 30.0
STALE_ACUTE_LINK_DAYS = 730.0
# A first "acute" visit for something named as long-standing is the start of a chronic story.
LONG_STANDING_WORDING = re.compile(r"chronic|frailty|long-term|disability|sequel", re.I)
# Problems that go quiet for years and then return. The visit that first worked one up stays the
# right thing for a later conversation to reach for, however long the gap.
RELAPSING_CONDITION = re.compile(r"insomnia|migraine|gout|eczema|atopic dermatitis", re.I)
EMERGENCY_CONTEXT_DAYS = 90.0
SAME_EPISODE_DAYS = 30.0
# A wound heals. An injury recorded longer ago than this is a closed episode, so a fresh cut is a
# fresh cut rather than the same one being presented twice.
INJURY_HEALING_DAYS = 21.0
INJURY_WORDING = re.compile(r"injur|wound|laceration|burn|sprain|fracture|bite|trauma", re.I)
# An acute event in a known chronic illness -- a hypertensive crisis, an asthma attack, a sickle
# cell crisis -- is a new presentation, not the standing disease being reported twice.
ACUTE_EVENT_WORDING = re.compile(r"crisis|attack|exacerbation|decompensat|emergency|flare|ketoacidosis|\bdka\b", re.I)

# ---- people ------------------------------------------------------------------------------------

SELF_CONSULT_MIN_AGE = 13.0
ELDERLY_MIN_AGE = 60.0
FRIEND_PROXY_MIN_AGE = 12.0
PARENT_PROXY_MAX_AGE = 18.0
OWN_PARENTS_IMPLAUSIBLE_AGE = 70.0
LIVES_WITH_OWN_PARENTS = re.compile(r"own parents|parents.in.law|in-laws", re.I)
# Presentations during which the patient cannot be the one typing: fitting without stopping,
# unrousable, confused out of their senses, or paralysed mid-stroke. Somebody who was with them
# narrates these, which is what a segment's own speaker is for. Deliberately excluded are the
# illnesses a patient lives through awake and recounts afterwards -- a seizure they have come round
# from, ketoacidosis, an anaphylaxis they survived, a near-drowning -- and the chronic aftermath of
# a stroke, which survivors discuss for themselves.
INCAPACITATING_PRESENTATIONS = re.compile(
    r"status epilepticus|cardiac arrest|\bcoma\b|unconscious|choking|severe (traumatic )?(brain|head) injury"
    r"|cerebral malaria|delirium|encephalopath|encephalitis|eclampsia|septic shock|hyperosmolar"
    r"|respiratory (arrest|failure)"
    r"|(?<!post-)(?<!post )(?<!mini-)(?<!mini)stroke(?!.*rehabilitation)|cerebrovascular accident|\bCVA\b"
    r"|intracranial (bleed|h(a)?emorrhage)|subarachnoid",
    re.I,
)


DEMENTIA = re.compile(r"dementia|alzheimer", re.I)

CLINICIAN_PLACEHOLDER = re.compile(r"\b(clinical officer|nurse|doctor|midwife)\s*$", re.I)
CLINICIAN_MAX_ROLES = 3
CLINICIAN_MAX_COUNTRIES = 4

# ---- geography ---------------------------------------------------------------------------------

MALARIA = re.compile(r"malaria", re.I)
# A note says where the family had been in its own words: "returned two weeks ago from the lowlands"
# is the same history as "returned from", so the clause is allowed to carry the interval.
TRAVEL = re.compile(r"travel|returned\b[^.;]{0,40}\bfrom|came back\b[^.;]{0,40}\bfrom|visited|trip to", re.I)
MALARIA_FREE_NATIONALITIES = frozenset({"Egyptian", "Moroccan", "Basotho (Lesotho)"})
MALARIA_FREE_PLACES = re.compile(
    r"cape town|johannesburg|soweto|pretoria|tshwane|bloemfontein|durban|gqeberha|port elizabeth|east london"
    r"|stellenbosch|kimberley|khayelitsha|addis ababa|maseru",
    re.I,
)

# ---- template artifacts -----------------------------------------------------------------------

SURGERY_WITH_SYMPTOM = re.compile(
    r"underwent surgery with (?:an? )?[\w ,'-]*?(pain|bleeding|discharge|fever|swelling|injur|wound|blow|lump|vomiting)",
    re.I,
)
STUTTERED_WORD = re.compile(r"\b(\w+)(?: \1\b){2,}", re.I)

# ---- labs ------------------------------------------------------------------------------------

# A panel whose numeric results match another patient's value for value was pasted, not measured.
LAB_FINGERPRINT_MIN_NUMERIC = 3
# A result that starts with a number, whatever unit follows it ("9.4 g/dL", "<0.5 mIU/L"), but not a
# dipstick grade ("2+"), which repeats between patients honestly.
MEASURED_VALUE = re.compile(r"\s*[<>]?\s*-?\d+(?:\.\d+)?(?![\d.]|\s*\+)")
COPIED_PANEL_MIN_PATIENTS = 3
FEMALE_ONLY_LABS = re.compile(r"hcg|pregnancy test|pap smear|cervical cytology|ca-?125", re.I)
MALE_ONLY_LABS = re.compile(r"\bpsa\b|prostate.specific|semen", re.I)

# ---- dates and ages written into notes -----------------------------------------------------------

# Notes are dated by offset; a calendar date inside one was written by the generator's clock.
LITERAL_DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b")
OFFSET_LEAK = re.compile(r"from (the )?index encounter", re.I)
# "a 55-year-old man": the age the note gives the patient on the day of the visit.
STATED_AGE = re.compile(r"\b(?:a|an|this|the)\s+(\d{1,3})[- ]year[- ]old\s+(?:man|woman|male|female|boy|girl"
                        r"|patient|gentleman|lady)\b", re.I)
STATED_AGE_TOLERANCE_YEARS = 1.5
STATED_AGE_MIN_AGE = 2.0

# ---- drugs a child should not be given -----------------------------------------------------------

SULFONYLUREA = re.compile(r"glibenclamide|glimepiride|gliclazide|glipizide|glyburide", re.I)
DIABETES = re.compile(r"diabet", re.I)
SULFONYLUREA_MIN_AGE = 12.0

# ---- emergencies and their records -----------------------------------------------------------------

# An ambulance sent for a life-threatening problem leaves a hospital record within this window.
EMERGENCY_RECORD_WINDOW_DAYS = 14.0
# A stable visit this old is no baseline for today's emergency.
STALE_BASELINE_DAYS = 730.0
# A new pregnancy dated to before the previous delivery, beyond rounding.
CONCEPTION_BEFORE_DELIVERY_SLACK_DAYS = 14.0
# Notes of one episode can be dated a day or two apart; a gestation stated later than this after a
# delivery belongs to a new pregnancy and must date its conception after the delivery.
SAME_DELIVERY_EPISODE_DAYS = 3.0

# A panel whose abnormal results all sit within this fraction of another patient's was copied and
# jittered, not measured. Needs more results than an exact match to rule out coincidence.
NEAR_COPY_TOLERANCE = 0.10
NEAR_COPY_MIN_NUMERIC = 4


# How a note or a chat names the person it is about: "Rose, a 53-year-old seamstress" and
# "Ifrah opens this segment" / "Ifrah's mother wants".
NOTE_SUBJECT = re.compile(r"\b([A-Z][a-z]{2,})(?: [A-Z][a-z]{2,})?,? (?:a |an )?(\d{1,3})[- ]year[- ]old\b")
CHAT_SUBJECT = re.compile(r"^\s*([A-Z][a-z]{2,})(?:'s)?\b")
NOT_A_NAME = frozenset({"The", "This", "That", "Patient", "Caregiver", "Proxy", "User", "Their", "His", "Her",
                        "She", "Day", "Visit", "Chief", "Management", "History", "Known", "Severe", "Acute",
                        "Mother", "Father", "Adult", "Younger", "Friend", "Parent"})
# A named person introduced right after one of these words is a relative, not the patient.
RELATIVE_WORDS = re.compile(r"\b(daughter|son|mother|father|brother|sister|husband|wife|child|grand\w*|niece"
                            r"|nephew|aunt|uncle|cousin|neighbou?r|friend|colleague|relative)\b\W*$", re.I)
RELATIVE_LOOKBEHIND_CHARS = 30
# How much of a name has to match for two spellings to be one person: enough that Rodrigue and
# Rodrigues are the same man, not so little that Ann and Anthony are.
NAME_STEM_CHARS = 4
TITLES = frozenset({"Mr", "Mrs", "Ms", "Miss", "Dr", "Mama", "Baba", "Mzee", "Alhaji", "Hajia", "Madam", "Pastor"})
# Close copies shared by only three patients can be coincidence; exact copies cannot.
NEAR_COPY_MIN_PATIENTS = 5
# Where the name ends in "Rose Namusoke, a 53-year-old" or "Mrs Nwankwo an 81-year-old".
NAME_BEFORE_AGE = re.compile(r",|\s(?:a|an)\s|\s?\d")
# Results within one family move together (haemoglobin with haematocrit, LDL with total cholesterol),
# so similar patients land close by nature. A near copy has to agree across unrelated families.
ANALYTE_FAMILIES: dict[str, re.Pattern] = {
    "blood count": re.compile(r"h(a)?emoglobin|h(a)?ematocrit|red (blood )?cell|\brbc\b|mcv|mch|mean cell|platelet"
                              r"|white|\bwbc\b|\bwcc\b|neutro|lympho", re.I),
    "electrolytes": re.compile(r"sodium|potassium|chloride|bicarbonate|\bna\b|\bk\b", re.I),
    "renal": re.compile(r"creatinine|urea|egfr", re.I),
    "glucose": re.compile(r"glucose|hba1c", re.I),
    "lipids": re.compile(r"cholesterol|triglyceride|\bhdl\b|\bldl\b", re.I),
    "liver": re.compile(r"\balt\b|\bast\b|alkaline phosphatase|\balp\b|bilirubin|albumin|\bggt\b", re.I),
    "coagulation": re.compile(r"\binr\b|prothrombin|\baptt\b", re.I),
}
NEAR_COPY_MIN_FAMILIES = 3

# ---- round 6: day-precise citations, written dates, one draw ---------------------------------------

# Offsets written in days or weeks are exact; months and years round, so only exact ones are held to
# the day when deciding whether a cited visit lies after the chat.
EXACT_OFFSET = re.compile(r"\b(day|week)s?\s*$", re.I)
# Calendar dates in any of the forms the generator wrote: "28 Sep 2026", "September 28, 2026", "09/27/2024".
_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?"
          r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
WRITTEN_DATE = re.compile(rf"\b\d{{1,2}}[ -]{_MONTH}[ -,]*20\d\d\b|\b{_MONTH} \d{{1,2}},? 20\d\d\b"
                          r"|\b\d{1,2}/\d{1,2}/20\d\d\b", re.I)
# Haematocrit runs at about three times the haemoglobin (g/dL to %); a draw far off that ratio is two
# draws pasted together.
HAEMOGLOBIN = re.compile(r"^\s*(?:h(?:a)?emoglobin|hb|hgb)(?: \(hb\))?\s*$", re.I)
HAEMATOCRIT = re.compile(r"^\s*(?:h(?:a)?ematocrit|hct|pcv|packed cell volume)\s*$", re.I)
HAEMATOCRIT_PER_HAEMOGLOBIN = 3.0
HAEMATOCRIT_TOLERANCE = 12.0
MAX_PLAUSIBLE_HAEMOGLOBIN = 25.0
# Haemoglobin values in one visit further apart than this are two patients' bloods, unless the note
# explains a change (a transfusion, a bleed, serial counts on a ward).
SAME_VISIT_HAEMOGLOBIN_SPREAD = 3.0
HAEMOGLOBIN_CHANGE_EXPLAINED = re.compile(r"transfus|units? of (?:blood|packed)|bleed|haemorrhag|hemorrhag|serial|repeat"
                                          r"|\bday \d|post-?op|dilution", re.I)
# Abnormal results repeated value for value across patients, whatever the rest of the panel says.
ABNORMAL_FINGERPRINT_MIN_VALUES = 3
# Round abnormal values (INR 1.3, PT 14 s) can coincide in a few patients; five is a template.
ABNORMAL_COPY_MIN_PATIENTS = 5

# ---- how fast a weight can believably change ------------------------------------------------------

# A flat bound on how many kilograms a weight may move between neighbouring visits asks the wrong
# question. A patient admitted in decompensated heart failure with gross oedema and diuresed hard
# over a fortnight genuinely leaves fifteen kilograms lighter, and the note says so; nobody sheds
# twenty in five days. What makes a change believable is the rate, and the mechanism the visit
# records. These limits are stated here rather than imported from the sweep that corrects the data,
# so that the check can still disagree with it.
WEIGHT_MOVED_BY_FLUID = re.compile(r"ascites|paracentesis|\b(?:o?edema|o?edematous)\b|anasarca"
                                   r"|diures|furosemide|frusemide|dialysis|ultrafiltrat"
                                   r"|fluid overload"
                                   r"|(?:pleural|pericardial|peritoneal|ascitic)\s+effusion"
                                   r"|fluid (?:removal|balance)|dry weight", re.I)
# A mechanism the note denies is no mechanism, and swelling that is not the body's water is not
# one either. "No peripheral oedema" is the commonest sentence in a cardiovascular examination,
# papilloedema is an optic disc under pressure, a knee effusion is millilitres, and an epilepsy
# decompensating shifts nothing at all. Read as mechanisms, these licensed every weight swing in
# the corpus, so this check could not have caught one.
FLUID_RULED_OUT = re.compile(
    r"(?:\bno\b|\bnot\b|\bnor\b|without|denies|denied|\bnil\b|free of|absent|resolved"
    r"|negative for|no sign of|no evidence of|no history of|ruled out)"
    r"(?:[\s\u2010-\u2015-]+\w+){0,4}[\s\u2010-\u2015-]*$", re.I)
NOT_THE_BODYS_WATER = re.compile(r"papill|cerebral|cerebri|macular|corneal|disc|retinal", re.I)
WORDS_BEFORE_A_MECHANISM = 52
WORD_BEFORE_A_MECHANISM = 12


def records_fluid_movement(written: str) -> bool:
    """Whether a record states fluid moving, past everywhere it rules fluid out.

    Args:
        written: Everything the visit says.

    Returns:
        Whether the visit records the kind of fluid movement that shifts weight quickly.
    """
    return any(_is_the_bodys_water(written, found.start())
               for found in WEIGHT_MOVED_BY_FLUID.finditer(written))


def _is_the_bodys_water(written: str, at: int) -> bool:
    """Whether a mechanism named at this position is water the body is actually carrying."""
    before = written[max(0, at - WORDS_BEFORE_A_MECHANISM):at]
    return not (FLUID_RULED_OUT.search(before)
                or NOT_THE_BODYS_WATER.search(before[-WORD_BEFORE_A_MECHANISM:]))
# Aggressive diuresis in decompensated failure, or a dialysis session, shifts a kilogram or two a day.
WEIGHT_FLUID_KG_PER_DAY = 1.5
# However long the gap, fluid stops once the excess is off: gross anasarca is twenty or thirty
# litres at the very worst and a body holds no more.
WEIGHT_FLUID_CEILING_KG = 20.0
# Tissue does not. Cancer cachexia and refeeding both run at a few kilograms a week at the extreme.
WEIGHT_TISSUE_KG_PER_DAY = 0.3
# Two visits on one day still differ by this much: a clinic scale against a ward scale, a patient
# weighed dressed and then in a gown, the day's own fluid. None of it is the weight changing.
WEIGHT_BETWEEN_TWO_SCALES_KG = 4.0


def believable_weight_change(gap_days: float, moved_by_fluid: bool) -> float:
    """The largest believable weight change across one interval, in kilograms.

    Args:
        gap_days: How many days separate the two visits.
        moved_by_fluid: Whether the later visit records fluid being gained or lost.

    Returns:
        The largest change that fits the mechanism.
    """
    # Fluid is a mechanism on top of tissue, not instead of it, so the ceiling on what fluid
    # explains never takes away what time already explains. Capped as an alternative, it called a
    # child's five years of growing from 27.7 kg to 47.7 kg a swing.
    tissue = WEIGHT_TISSUE_KG_PER_DAY * max(gap_days, 0.0)
    fluid = (min(WEIGHT_FLUID_KG_PER_DAY * max(gap_days, 0.0), WEIGHT_FLUID_CEILING_KG)
             if moved_by_fluid else 0.0)
    return max(tissue, fluid, WEIGHT_BETWEEN_TWO_SCALES_KG)


# ---- what a diagnosis commits its own figures to --------------------------------------------------

# A diagnosis is a claim, and the figures beside it have to be able to hold it. These check the claims
# the data passes were built to settle, so none of them can drift back unnoticed: a bleed or a sepsis
# presenting with a normal count, a kidney recovering from a staged chronic disease, a filtration rate
# no analyser reports.

# A diagnosis that is itself a bleed, as opposed to a note that merely mentions bleeding. ICD-10 codes
# peptic ulcer both ways and the negated form is the commoner one, so that is excluded.
A_BLEED_DIAGNOSIS = re.compile(r"h(?:a)?emorrhage|bleeding (?:peptic )?ulcer|variceal bleed"
                               r"|gastrointestinal bleed|h(?:a)?ematemesis|melaena", re.I)
NOT_BLEEDING = re.compile(r"without h(?:a)?emorrhage", re.I)
# The cranium is a closed space: a bleed into it kills without touching the haemoglobin.
A_BLEED_INSIDE_THE_SKULL = re.compile(r"intracranial|subarachnoid|intracerebral|subdural|extradural"
                                      r"|h(?:a)?emorrhagic stroke", re.I)
A_SEPSIS_DIAGNOSIS = re.compile(r"septic shock|severe sepsis|\bsepsis\b|septic(?:aemia|emia)", re.I)
# A bleed big enough to bring somebody in does not leave a normal haemoglobin.
NORMAL_HAEMOGLOBIN_FROM = 11.0
# A sepsis presenting inside the normal white count contradicts itself. Below it the patient is
# leucopenic, which severe sepsis genuinely causes, so that is the finding and not an error.
NORMAL_WHITE_COUNT = (4.0, 11.0)
# The draw a patient arrives with. A single-draw visit records no day at all.
ON_ARRIVAL = (None, 1)

# A coded chronic stage, however a record words it. Only 3, 4 and 5 say anything about the filtration
# rate; stages 1 and 2 are damage with a rate that is still normal.
A_CODED_KIDNEY_STAGE = re.compile(r"(?:CKD|chronic kidney disease)[^.;]{0,40}stage\s*([345])"
                                  r"|stage\s*([345])[^.;]{0,40}chronic kidney", re.I)
# The best rate each stage allows. A record coding the stage is asserting this ceiling.
THE_BEST_RATE_EACH_STAGE_ALLOWS = {3: 59.0, 4: 29.0, 5: 14.0}
# A transplant is the one thing that does bring a kidney back.
A_TRANSPLANT = re.compile(r"transplant|allograft", re.I)
# No analyser reports a filtration rate above this; above it a report reads ">90".
THE_HIGHEST_RATE_REPORTED = 120.0
# How a report names the white cell count, and the magnitude above which it is written per microlitre.
WHITE_CELL_COUNT = re.compile(r"^(?:wbc|white (?:blood )?cells?(?: count)?|total wbc"
                              r"|leu[ck]ocyte count|white cell count)$", re.I)
WHITE_CELLS_PER_MICROLITRE_ABOVE = 200.0
# A laboratory names this assay a dozen ways, and the equation or the unit it appends is not
# part of the name: "eGFR (CKD-EPI)", "Estimated GFR (eGFR)" and "eGFR (mL/min/1.73m2)" are
# the same measurement. Anchoring the name to its end hid 234 readings from every kidney rule.
A_FILTRATION_RATE = re.compile(r"^(?:egfr|estimated\s+(?:glomerular\s+filtration\s+rate|gfr))\b", re.I)
# A panel of another fluid entirely. A cerebrospinal or urinary white cell count is a microscopy
# finding and says nothing about the blood.
ANOTHER_FLUID = re.compile(r"cerebrospinal|\bCSF\b|urinalysis|urine|pleural|ascitic|peritoneal"
                           r"|synovial|stool|sputum", re.I)
# And the units microscopy counts are reported in, for a count sitting in a panel not named for its
# fluid.
A_MICROSCOPY_COUNT = re.compile(r"cells?\s*/\s*[uµ]l|/\s*hpf|per high power", re.I)
# A haemoglobin above this is written in grams per litre.
HAEMOGLOBIN_PER_LITRE_ABOVE = 25.0


# --- an illness recorded as though the patient had never had it -----------------------------------
# Illnesses a record cannot credibly meet for the first time twice. Each may come back -- that is not
# what is being checked -- but a second episode written as a first one, with the history denied and
# the first-line course begun again, is the record contradicting itself.
AN_ILLNESS_THAT_DOES_NOT_START_TWICE = {
    "tuberculosis": re.compile(r"tuberculos|pott's disease|scrofuloderma", re.I),
    "meningitis": re.compile(r"meningitis", re.I),
    "cholera": re.compile(r"cholera", re.I),
    "enteric fever": re.compile(r"enteric fever|typhoid", re.I),
    "thyroid storm": re.compile(r"thyroid storm", re.I),
    "rabies prophylaxis": re.compile(r"(?:dog|animal) bite|post-exposure prophylaxis", re.I),
}
# How a note names each of them when it looks back at one.
THE_ILLNESS_AS_A_NOTE_NAMES_IT = {
    "tuberculosis": re.compile(r"tubercul|\bTB\b|anti-?TB|\bDOTS?\b", re.I),
    "meningitis": re.compile(r"meningit|meningococc", re.I),
    "cholera": re.compile(r"choler|rice-?water", re.I),
    "enteric fever": re.compile(r"enteric|typhoid", re.I),
    "thyroid storm": re.compile(r"thyroid|thyrotox|graves", re.I),
    "rabies prophylaxis": re.compile(r"bite|rabies|prophylaxis|vaccine", re.I),
}
# A note looks back in one of two ways. Some phrases assert a history on their own -- a relapse is a
# relapse, "day 5 of" counts days from a start the record already holds -- and need no illness named
# beside them.
HOW_MANY = (r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
            r"eighteen|twenty|several|a few|a|an)")
SAYS_THERE_WAS_ONE_BEFORE = re.compile(
    r"relapse|recurren|re-?infect|retreatment|second episode|third episode|previously diagnosed"
    r"|completed treatment|already (?:on|receiving) treatment|continuation of|day \d+ of"
    rf"|{HOW_MANY}\s+(?:days?|weeks?|months?)\s+into|treated before|known case of|follow-?up of"
    r"|initiated (?:at|after|during)|since (?:the |his |her )?(?:admission|visit|episode)"
    r"|(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+day of"
    rf"|after {HOW_MANY}\s+(?:days?|weeks?|months?)\s+of|therapy was initiated|treatment initiation"
    r"|continuation phase|intensive phase completed|remainder of treatment"
    r"|currently (?:taking|on|receiving)", re.I)
# The rest need the illness named in the same sentence, because "previous" attaches to a previous
# pregnancy as readily as to a previous episode.
REACHES_BACK = re.compile(
    r"previous|prior|past|earlier|history of|last (?:year|month|week|visit|encounter)"
    rf"|{HOW_MANY}\s+(?:days?|weeks?|months?|years?)\s+ago", re.I)
SENTENCE_END = re.compile(r"(?<=[.;])\s+")
# A sentence that reaches into the past only to deny there is one -- "denies any previous treatment",
# "no prior episode" -- is the very thing this stage exists to find, so it is not a look-back. The
# test is narrow on purpose: "not a new episode" affirms the history, and an unrelated "denies fever"
# in the same sentence says nothing about it either way.
DENIES_THERE_WAS_ONE = re.compile(
    r"\b(?:denies|denied|no|never|without|negative for)\b[^.;]{0,40}?"
    r"\b(?:previous|prior|past|history|episode|treatment|treated|diagnosed|contact)\b", re.I)


# --- a note quoting an observation the record contradicts -----------------------------------------
# How a note writes each observation. The label carries the match, so a bare number elsewhere in the
# sentence is never mistaken for one.
AN_OBSERVATION_AS_A_NOTE_WRITES_IT = {
    "BP": re.compile(r"(?:blood pressure|BP)\s*(?:was |is |of |fell to |rose to )?(\d{2,3}\s*/\s*\d{2,3})", re.I),
    "PR": re.compile(r"(?:pulse|heart rate|PR)(?: rate)?\s*(?:was |is |of |fell to |rose to )?(\d{2,3})\s*(?=bpm|beats)", re.I),
    "Temp_celsius": re.compile(r"(?:temperature|Temp)\s*(?:was |is |of )?(\d{2}(?:\.\d)?)", re.I),
    "RR": re.compile(r"(?:respiratory rate|RR)\s*(?:was |is |of )?(\d{1,2})", re.I),
    "oxygen_saturation_pct": re.compile(r"(?:SpO.|oxygen saturation|sats?)\s*(?:was |is |of |at )?(\d{2,3})\s*(?=%)", re.I),
}
# An outpatient note states one set of observations and they are the visit's, so the whole note is
# read. A ward note is a stay rather than a visit: it charts a pulse falling over days, and only the
# reading it names as the one taken on arrival answers to what the record stores. Which it is turns
# on the note's shape, not on a section's name -- a ward note has an `assessment` too, and that one
# says "vitals have stabilised" about the day the patient left.
SECTIONS_THAT_CHART_A_STAY = ("daily_notes", "hospital_course_narrative", "observations",
                              "operative_log")
NAMES_THE_ARRIVAL_READING = re.compile(
    r"admission vitals|vitals on admission|vitals on presentation|arrival vitals|presenting vitals"
    r"|on arrival|at admission|on presentation", re.I)
# "ranged from a peak of 150/100 to a nadir of 113/63 by day 4" summarises a stay. The figures in it
# are its ends, not the reading taken on arrival, and the record's own sits between them.
SUMMARISES_A_RANGE = re.compile(
    r"\brange[ds]?\b|\bnadir\b|\bpeak\b|rose from|fell from|improved from|varied|\bbetween\b"
    r"|\bto a\b|\d+\s*-\s*\d+\s*(?:/min|bpm|%)", re.I)
SENTENCE_END = re.compile(r"(?<=[.;])\s+")
# The corpus writes "SpO2 96 %" with a thin space and "37.2 C" with a non-breaking one. Folding is
# one character for one, so a match found in the folded copy sits at the same place in the original.
TYPOGRAPHY = str.maketrans({character: "-" for character in "\u2010\u2011\u2012\u2013\u2014\u2212"}
                           | {character: " " for character in "\u00a0\u2007\u2009\u202f"})

# Somebody else's observation, written in the same sentence as the patient's.
NOT_THE_PATIENT_S_OBSERVATION = re.compile(r"(?:fetal|foetal|baby'?s|infant'?s)\s*$", re.I)
NOT_THE_PATIENT_REACHES = 14
# A temperature is written to one decimal, so two readings this close are the same reading.
THE_SAME_TEMPERATURE = 0.05
