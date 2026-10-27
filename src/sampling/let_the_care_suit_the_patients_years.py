"""
Puts care written for one age on the patient whose age it suits.

Six things a record says that belong to a different patient's years.

Fifteen adults with community-acquired pneumonia are given the WHO regimen for severe pneumonia in
a child: intramuscular gentamicin once daily for two days alongside oral amoxicillin, one of them
annotated "≈5 mg/kg per dose", which is a weight-band calculation for a toddler. The adult who
needs a parenteral agent gets one that suits an adult, and the line keeps its place in the plan so
that nothing has to be renumbered around it.

Thirty-one adult measles notes prescribe "vitamin A for children". The vitamin is right -- the
World Health Organization recommends it for measles at any age where deficiency is common -- and
the qualifier is what is wrong, so the qualifier goes.

Thirteen records call a psychosis "late-onset" in someone who is eighteen or thirty-four. Late
onset means after forty, and very late onset after sixty; before that it is a first episode.

Eight infants, the youngest five days old, report a sore throat. A baby reports nothing: a parent
sees a baby refuse the breast, which is what the note should say it saw.

Six newborns are described as presenting "again" with an illness they are too new to have had
before, and a six-year-old is screened with the M-CHAT, which is validated between sixteen and
thirty months.

Delirium precautions in a thirty-five-year-old were on the list of findings this pass was written
from, and are not here: a patient delirious from sepsis, surgery or withdrawal needs them at any
age, and the fault in that record was the "late-onset" beside them.

Four more, found by reading what a record claims a small child said or was counselled.

Four children under five -- the youngest five months -- are seen for reflux and the visit is
written from the adult template: "heartburn and sour regurgitation after meals and on lying down",
"Well, BMI noted, mild epigastric tenderness, no masses", and a plan that counsels weight loss and
less alcohol, caffeine and spicy food before adding "in infants, smaller more frequent feeds". A
baby does not report heartburn; a mother sees regurgitation and a baby's discomfort. Under five the
growth indicator is weight for age, not a body mass index -- one note computes a BMI of 24 for an
infant of five months -- and under two the meals are feeds and the bed is a cot. The plan keeps the
half of itself that was already written for an infant.

A ten-month-old's pneumonia is recapped as "productive cough with rusty sputum, right-sided
pleuritic chest pain and breathlessness ... Febrile, confused ... sputum GeneXpert to exclude TB".
His own note is the paediatric one it should have been copied from: cough, fast breathing and
difficulty feeding, drowsy but rousable, and a nasopharyngeal aspirate, which is how a GeneXpert is
taken from a child who expectorates nothing. An induced sputum, which is a technique for a child
old enough for it, is not touched.

Three children with a first seizure, the youngest two, are told not to drive until they are
seizure-free, to avoid alcohol, and are asked about alcohol and drug use. Three toddlers with
hepatitis A are told to avoid alcohol and keep paracetamol under two grams a day, which is an
adult's ceiling and about four times the dose any of them is given.

Then the symptoms small children are recorded as having told somebody about. Of fifty-two such
passages in the three hundred and ten visits of children under four, most are return precautions
-- a list of what to watch for, which is addressed to the parent -- and these are left. The rest
are claims about the child.

Seventeen of them, in nine records, are the malaria history template: "intermittent fever with
chills, headache, body aches and poor appetite". It is right in the seventy-four adult records
that carry it and not in a toddler, whose mother reports what these same records report everywhere
else -- irritability, poor feeding and less interest in play.

Four infants are described in words that need a patient who can speak. A one-month-old with
meningococcal meningitis has a severe headache and photophobia, and is "febrile, irritable,
confused"; a three-month-old with herpes encephalitis has a headache, odd behaviour and an
expressive dysphasia, which cannot be recorded in a child with no speech to lose; a ten-month-old
is admitted with confusion and disorientation and coded for a delirium, where the condition her
own record links the visit to -- an altered mental status under evaluation -- is the term that
covers an infant; and a one-year-old with an extradural haematoma complains of a headache over the
left parietal region, where her own note records the boggy swelling she was brought in with. A
two-year-old reports neck pain and a three-year-old a pressure-like headache, which is a quality
only the person feeling it can give.

Nothing is put in a record that was not already in it: an unreportable symptom is replaced by what
that record states elsewhere, or by what the corpus's own paediatric histories say, and otherwise
it comes out.

Usage:
    python src/sampling/let_the_care_suit_the_patients_years.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
DAYS_PER_YEAR = 365.25
A_LIFETIME = 200.0


class NotForTheseYears(NamedTuple):
    """Something a record says that suits only part of a life.

    Attributes:
        says: What the record says.
        instead: What to say in its place, with the match's own groups available to it.
        suits_from: The youngest age it suits, in years.
        suits_until: The oldest age it suits, in years.
        needs: What else the record must say for the rule to apply at all.
    """

    says: re.Pattern
    instead: str
    suits_from: float = 0.0
    suits_until: float = A_LIFETIME
    needs: Optional[re.Pattern] = None

    def is_wrong_at(self, years: float) -> bool:
        """Whether a patient of this age is outside the years this suits."""
        return not self.suits_from <= years <= self.suits_until


# A dose per kilogram is how a child is prescribed for, and saying so beside an adult's dose is
# the clearest sign the regimen was written for somebody smaller.
A_WEIGHT_BAND_DOSE = r"\s*\(\s*[≈~]?\s*\d+(?:\.\d+)?\s*mg\s*/\s*kg[^)]{0,24}\)"
# The space this corpus puts between a figure and its unit, which a rewrite has to put back.
BESIDE_A_FIGURE = "\u202f"
AN_ADULT_IS_FROM = 12.0
A_BABY_CANNOT_SPEAK_UNTIL = 2.0
# A symptom felt inside the chest is one the patient has to be old enough to tell somebody about.
A_SYMPTOM_IS_REPORTED_FROM = 5.0
# The World Health Organization's indicator under five is weight for age; a body mass index is
# what is plotted after that, and it is not plotted at all before the second birthday.
GROWTH_IS_READ_FROM_THE_BMI_FROM = 5.0
A_BMI_IS_PLOTTED_FROM = 2.0
# Before this a child is fed rather than taking meals, and sleeps in a cot rather than a bed.
MEALS_REPLACE_FEEDS_FROM = 2.0
# What a reflux plan tells an adult to do, in the one clause the template writes it as.
THE_ADULT_REFLUX_ADVICE = (r"avoid late meals, raise the head of the bed, weight loss and reduce"
                           r" alcohol, caffeine and spicy food; in infants, smaller more frequent"
                           r" feeds and upright positioning after feeds")
A_NEWBORN_IS_UNTIL = 28 / DAYS_PER_YEAR
A_PSYCHOSIS_IS_LATE_FROM = 40.0
# The age from which a patient is guarded against becoming confused as a matter of course.
A_DELIRIUM_IS_GUARDED_AGAINST_FROM = 60.0
THE_MCHAT_SCREENS_FROM = 16 / 12
AND_UNTIL = 30 / 12

WHAT_DOES_NOT_SUIT = (
    # The parenteral half of the WHO regimen for severe pneumonia in a child, put on an adult.
    # The agent changes and the line keeps its shape, so nothing around it needs renumbering.
    NotForTheseYears(
        re.compile(rf"\bgentamicin\s+\d+(?:\.\d+)?\s*mg\s+(?P<how>intramuscular(?:ly)?|IM|I\.M\.)"
                   rf"\s+once daily for\s+\d+\s*(?: )?days?{A_WEIGHT_BAND_DOSE}?", re.I),
        r"ceftriaxone 1 g \g<how> once daily for 3 days",
        suits_until=AN_ADULT_IS_FROM, needs=re.compile(r"pneumonia", re.I)),
    # The vitamin suits any age; the words "for children" do not.
    NotForTheseYears(re.compile(r"(vitamin\s*A\b)\s+for\s+children\b", re.I), r"\1",
                     suits_until=AN_ADULT_IS_FROM),
    # Late onset means after forty, and before that it is a first episode.
    NotForTheseYears(re.compile(r"\blate[\s‐‑-]onset\b(?=[^.]{0,40}?"
                                r"(?:psychotic|psychosis|schizophren))", re.I),
                     "first-episode", suits_from=A_PSYCHOSIS_IS_LATE_FROM),
    # A baby reports nothing. What a parent sees is a baby who will not feed.
    NotForTheseYears(re.compile(r"\ba sore throat\b", re.I), "a reluctance to feed",
                     suits_from=A_BABY_CANNOT_SPEAK_UNTIL),
    NotForTheseYears(re.compile(r"\bsore throat\b", re.I), "reluctance to feed",
                     suits_from=A_BABY_CANNOT_SPEAK_UNTIL),
    # A newborn has not had this before.
    NotForTheseYears(re.compile(r"(\b\w+)\s+again\s+has\b", re.I), r"\1 has",
                     suits_from=A_NEWBORN_IS_UNTIL),
    # Precautions against delirium are what an older patient at risk of becoming confused needs,
    # and a patient delirious from sepsis, surgery or withdrawal needs them at any age. What a
    # young adult admitted with an acute psychosis needs is the work-up that rules an organic
    # cause out, which is why the rule asks for the psychosis and not for the age alone.
    NotForTheseYears(re.compile(r"\bdelirium precautions\b", re.I),
                     "screening for an organic cause",
                     suits_from=A_DELIRIUM_IS_GUARDED_AGAINST_FROM,
                     needs=re.compile(r"psychotic disorder|psychosis|schizophren", re.I)),
    # A dose stated per kilogram is how a child is prescribed for. An adult's dose is a fixed
    # one, and the annotation beside it is the clearest sign the line was written for somebody
    # smaller -- one of these read "Amoxicillin 1000 mg PO twice daily (~23 mg/kg)".
    NotForTheseYears(re.compile(A_WEIGHT_BAND_DOSE), "", suits_until=AN_ADULT_IS_FROM),
    # The M-CHAT is validated between sixteen and thirty months. Past that the Social
    # Communication Questionnaire is the screen that has been.
    NotForTheseYears(re.compile(r"\bM[\s‐‑-]?CHAT\b", re.I),
                     "Social Communication Questionnaire",
                     suits_from=THE_MCHAT_SCREENS_FROM, suits_until=AND_UNTIL),
    # Heartburn is a sensation a patient reports. What is seen in a small child is the
    # regurgitation and the discomfort that goes with it.
    NotForTheseYears(
        re.compile(r"(?:a burning sensation in the chest|heartburn)"
                   r" and sour(?:[\u2011\u2010-]tasting)? regurgitation", re.I),
        "sour regurgitation and discomfort",
        suits_from=A_SYMPTOM_IS_REPORTED_FROM, needs=re.compile(r"reflux", re.I)),
    NotForTheseYears(re.compile(r"Well, BMI noted, mild epigastric tenderness, no masses"),
                     "Well grown, weight for age noted, abdomen soft with no masses",
                     suits_from=GROWTH_IS_READ_FROM_THE_BMI_FROM,
                     needs=re.compile(r"reflux", re.I)),
    # The advice a reflux plan gives an adult, where the same plan already carries the infant's.
    # Two readings of it, the under-twos first: once the feeds have replaced the meals the second
    # row has nothing left to match, so a child of three or four keeps meals and a bed.
    NotForTheseYears(
        re.compile(THE_ADULT_REFLUX_ADVICE),
        "smaller more frequent feeds, upright positioning after feeds and raising the head of"
        " the cot",
        suits_from=MEALS_REPLACE_FEEDS_FROM, needs=re.compile(r"reflux", re.I)),
    NotForTheseYears(
        re.compile(THE_ADULT_REFLUX_ADVICE),
        "smaller more frequent meals, staying upright after eating and raising the head of"
        " the bed",
        suits_from=GROWTH_IS_READ_FROM_THE_BMI_FROM, needs=re.compile(r"reflux", re.I)),
    NotForTheseYears(re.compile(r"late[\u2011\u2010-]night meals", re.I), "late-night feeds",
                     suits_from=MEALS_REPLACE_FEEDS_FROM, needs=re.compile(r"reflux", re.I)),
    NotForTheseYears(re.compile(r"after meals and (?:when|on) lying down", re.I),
                     "after feeds and when laid flat",
                     suits_from=MEALS_REPLACE_FEEDS_FROM, needs=re.compile(r"reflux", re.I)),
    NotForTheseYears(re.compile(r"\s*\(BMI[^)]*\)"), "", suits_from=A_BMI_IS_PLOTTED_FROM),
    # A child who expectorates nothing has no sputum to describe, no chest pain to localise and
    # no sample to give. Each of these is what the visit's own note recorded instead.
    NotForTheseYears(
        re.compile(r"productive cough with rusty sputum,"
                   r" right[\u2011\u2010-]sided pleuritic chest pain and breathlessness", re.I),
        "cough, fast breathing and difficulty feeding",
        suits_from=A_SYMPTOM_IS_REPORTED_FROM, needs=re.compile(r"pneumonia", re.I)),
    NotForTheseYears(re.compile(r"Febrile, confused, tachypnoeic"),
                     "Febrile, drowsy but rousable, tachypnoeic",
                     suits_from=A_SYMPTOM_IS_REPORTED_FROM, needs=re.compile(r"pneumonia", re.I)),
    # An induced sputum is a technique for a child old enough for it, and keeps its name.
    NotForTheseYears(re.compile(r"(?<!induced )sputum GeneXpert", re.I),
                     "a nasopharyngeal aspirate for GeneXpert",
                     suits_from=A_SYMPTOM_IS_REPORTED_FROM, needs=re.compile(r"pneumonia", re.I)),
    # Counselling a child on driving, drinking and an adult's paracetamol ceiling.
    NotForTheseYears(
        re.compile(r",? no driving until seizure[\u2011\u2010-]free per local (?:rules|law)", re.I),
        "", suits_from=AN_ADULT_IS_FROM, needs=re.compile(r"seizure|epilep", re.I)),
    NotForTheseYears(re.compile(r"avoid alcohol, water and heights safety advice", re.I),
                     "water and heights safety advice", suits_from=AN_ADULT_IS_FROM),
    NotForTheseYears(re.compile(r", no alcohol or drug use", re.I), "",
                     suits_from=AN_ADULT_IS_FROM),
    NotForTheseYears(re.compile(r"avoid alcohol and paracetamol above 2\s?g daily", re.I),
                     "keep paracetamol within the weight-band dose",
                     suits_from=AN_ADULT_IS_FROM, needs=re.compile(r"hepatitis", re.I)),
    # The malaria history template, which seventy-four adult records carry correctly. What a
    # mother brings a toddler in with is what these same records say everywhere else.
    NotForTheseYears(
        re.compile(r"intermittent fever with chills, headache, (?:generali[sz]ed )?body aches"
                   r"(?: and (?:a )?(?:poor|reduced) appetite)?", re.I),
        "intermittent fever with chills, irritability, poor feeding and less interest in play",
        suits_from=A_SYMPTOM_IS_REPORTED_FROM),
    # A one-month-old with meningitis. The nuchal rigidity is an examination finding and stays;
    # the headache and the photophobia are not, and the record's own word is irritability.
    NotForTheseYears(
        re.compile(r"high fever, severe headache, neck stiffness, photophobia and vomiting", re.I),
        "high fever, irritability, poor feeding, dislike of being handled and vomiting",
        suits_from=A_SYMPTOM_IS_REPORTED_FROM, needs=re.compile(r"meningitis", re.I)),
    NotForTheseYears(re.compile(r"febrile, irritable, confused"), "febrile, irritable, lethargic",
                     suits_from=A_SYMPTOM_IS_REPORTED_FROM,
                     needs=re.compile(r"meningitis", re.I)),
    NotForTheseYears(re.compile(r"marked nuchal rigidity, photophobia"),
                     "marked nuchal rigidity, irritability on handling",
                     suits_from=A_SYMPTOM_IS_REPORTED_FROM,
                     needs=re.compile(r"meningitis", re.I)),
    # An infant's altered consciousness is what the record's own linked condition calls it.
    NotForTheseYears(re.compile(r"progressive confusion, disorientation and increasing drowsiness"),
                     "increasing drowsiness and reduced responsiveness",
                     suits_from=A_SYMPTOM_IS_REPORTED_FROM),
    NotForTheseYears(re.compile(r"new confusion, disorientation and drowsiness"),
                     "new drowsiness and reduced responsiveness",
                     suits_from=A_SYMPTOM_IS_REPORTED_FROM),
    NotForTheseYears(re.compile(r"Acute confusional state \(delirium\) under evaluation"),
                     "Acute altered mental status under evaluation",
                     suits_from=A_SYMPTOM_IS_REPORTED_FROM),
    # A three-month-old with encephalitis. A dysphasia needs speech to lose.
    NotForTheseYears(
        re.compile(r"high fever, headache, progressive confusion, odd behaviour and a witnessed"
                   r" seizure", re.I),
        "high fever, progressive drowsiness, abnormal movements and a witnessed seizure",
        suits_from=A_SYMPTOM_IS_REPORTED_FROM),
    NotForTheseYears(re.compile(r" with expressive dysphasia but no neck stiffness"),
                     " with no neck stiffness", suits_from=A_SYMPTOM_IS_REPORTED_FROM),
    # A one-year-old after a fall. Her note records the swelling she was brought in with.
    NotForTheseYears(re.compile(r" and complains of headache over the left parietal region"), "",
                     suits_from=A_SYMPTOM_IS_REPORTED_FROM,
                     needs=re.compile(r"head injury|extradural", re.I)),
    NotForTheseYears(re.compile(r"the swelling of the arm and the headache"),
                     "the swelling of the arm and the head injury",
                     suits_from=A_SYMPTOM_IS_REPORTED_FROM,
                     needs=re.compile(r"head injury|extradural", re.I)),
    # A toddler with meningitis, whose neck stiffness its own examination records.
    NotForTheseYears(re.compile(r"irritability, neck pain/headache and refusal to feed"),
                     "irritability and refusal to feed",
                     suits_from=A_SYMPTOM_IS_REPORTED_FROM,
                     needs=re.compile(r"meningitis", re.I)),
    NotForTheseYears(re.compile(r"irritability, a pressure[\u2011\u2010-]like headache and neck"
                                r" stiffness"),
                     "irritability and neck stiffness",
                     suits_from=A_SYMPTOM_IS_REPORTED_FROM,
                     needs=re.compile(r"meningitis", re.I)),
)
# What an adult who needs a parenteral agent for pneumonia is given instead, on the orders list.
A_CHILDS_PARENTERAL_AGENT = re.compile(r"^\s*gentamicin\b", re.I)
AN_ADULTS_INSTEAD = {"drug_name": "ceftriaxone", "dosage": 1.0, "dosage_unit": "g",
                     "route": "intramuscular", "frequency": "once daily", "duration": "3 days"}


def the_age_at(patient: Dict[str, Any], days_ago: Optional[float]) -> float:
    """How old the patient was when something happened.

    Args:
        patient: The patient, whose header age is today's.
        days_ago: How long before today it happened, or `None` for today.

    Returns:
        The age in years.
    """
    return float(patient.get("age") or 0.0) - (days_ago or 0.0) / DAYS_PER_YEAR


def as_it_suits(written: str, years: float, among: str = "") -> str:
    """One passage with everything in it that does not suit the patient's years put right.

    Args:
        written: The passage.
        years: How old the patient was.
        among: The wider record a rule's condition is read against, because a plan names a drug
            in one section and the diagnosis that calls for it in another. Defaults to the passage.

    Returns:
        The passage, saying what it should for a patient of that age.
    """
    for rule in WHAT_DOES_NOT_SUIT:
        if not rule.is_wrong_at(years):
            continue
        if rule.needs is not None and not rule.needs.search(among or written):
            continue
        written = rule.says.sub(lambda found: _as_written(rule.instead, found), written)
    return written


def _as_written(instead: str, found: re.Match) -> str:
    """One replacement expanded, capitalised as the words it replaces were.

    A heading reading "Late-onset psychotic disorder" must not come back as "first-episode
    psychotic disorder", and a phrase mid-sentence must not come back capitalised either.
    """
    written = found.expand(instead)
    if not written[:1].isalpha() or not found.group(0)[:1].isalpha():
        return written
    return written[0].upper() + written[1:] if found.group(0)[0].isupper() else written


def orders_that_suit(encounter: Dict[str, Any], years: float) -> int:
    """Put an order written for a child on an adult to the agent an adult is given, in place.

    Args:
        encounter: The visit, whose orders are corrected in place.
        years: How old the patient was.

    Returns:
        How many orders were changed.
    """
    if years < AN_ADULT_IS_FROM or not re.search(r"pneumonia", _written_of(encounter), re.I):
        return 0
    changed = 0
    for order in encounter.get("medications") or []:
        if A_CHILDS_PARENTERAL_AGENT.match(str(order.get("drug_name") or "")):
            order.update(AN_ADULTS_INSTEAD)
            changed += 1
    return changed


def _notes_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The written note's sections."""
    return (encounter.get("note") or {}).get("note") or {}


def _written_of(encounter: Dict[str, Any]) -> str:
    """Everything one visit says in words, its coded diagnoses included."""
    return " ".join([str((encounter.get("metadata") or {}).get("diagnoses") or "")]
                    + [str(value) for value in _notes_of(encounter).values()
                       if isinstance(value, str)])


def _days_ago(encounter: Dict[str, Any]) -> Optional[float]:
    """When a visit happened, in days before today."""
    return parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset")
                                          or ""))


def notes_that_suit(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Put every visit's prose and orders to the patient's years at that visit, in place.

    Args:
        patient: The patient.
        encounters: Their visits, corrected in place.

    Returns:
        How many passages and orders were changed.
    """
    changed = 0
    for encounter in encounters:
        years = the_age_at(patient, _days_ago(encounter))
        among = _written_of(encounter)
        for section, written in list(_notes_of(encounter).items()):
            if isinstance(written, str) \
                    and (settled := as_it_suits(written, years, among)) != written:
                _notes_of(encounter)[section] = settled
                changed += 1
        changed += diagnoses_that_suit(encounter, years)
        changed += orders_that_suit(encounter, years)
    return changed


def diagnoses_that_suit(encounter: Dict[str, Any], years: float) -> int:
    """Put one visit's coded diagnoses to the patient's years, in place.

    A diagnosis renamed in the note and left alone in the code leaves the visit disagreeing with
    itself about what it was for.

    Args:
        encounter: The visit, whose coded diagnoses are corrected in place.
        years: How old the patient was.

    Returns:
        How many diagnoses were renamed.
    """
    changed = 0
    among = _written_of(encounter)
    for coded in (encounter.get("metadata") or {}).get("diagnoses") or []:
        named = str(coded.get("name") or "")
        if named and (settled := as_it_suits(named, years, among)) != named:
            coded["name"] = settled
            changed += 1
    return changed


def plans_that_suit(patient: Dict[str, Any]) -> int:
    """Put every planned event's summary to the patient's years, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many summaries were changed.
    """
    changed = 0
    for entry in patient.get("expected_event_timeline") or []:
        years = the_age_at(patient, parse_date_offset_days_ago(
            str(entry.get("planned_date_offset") or "")))
        written = str(entry.get("encounter_summary") or "")
        if written and (settled := as_it_suits(written, years)) != written:
            entry["encounter_summary"] = settled
            changed += 1
        changed += _highlights_that_suit(entry, years)
    return changed


def _highlights_that_suit(entry: Dict[str, Any], years: float) -> int:
    """Put one planned event's highlights to the patient's years, in place.

    The highlights quote the visit's own findings, so a finding corrected in the summary is still
    stated here until it is corrected here too.

    Args:
        entry: One planned event, corrected in place.
        years: How old the patient was.

    Returns:
        How many highlights were changed.
    """
    changed = 0
    for heading, stated in ((entry.get("key_highlights") or {})).items():
        for position, written in enumerate(stated or []):
            if isinstance(written, str) and (settled := as_it_suits(written, years)) != written:
                entry["key_highlights"][heading][position] = settled
                changed += 1
    return changed


def chats_that_suit(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Put every conversation's brief to the patient's years, in place.

    Args:
        patient: The patient.
        record: Their conversations, corrected in place.

    Returns:
        How many briefs were changed.
    """
    changed = 0
    for session in record.get("sessions") or []:
        years = the_age_at(patient, parse_date_offset_days_ago(
            str(session.get("date_offset") or "")))
        for segment in session.get("segments") or []:
            written = str(segment.get("details") or "")
            if written and (settled := as_it_suits(written, years)) != written:
                segment["details"] = settled
                changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's care suit the years of the patients it is written for."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted = {"notes and orders": 0, "planned summaries": 0, "conversation briefs": 0}
    for patient in patients:
        counted["notes and orders"] += notes_that_suit(patient, emr.get(patient["mrn_no"]) or [])
        counted["planned summaries"] += plans_that_suit(patient)
        counted["conversation briefs"] += chats_that_suit(patient,
                                                          seeds.get(patient["mrn_no"]) or {})
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let every record's care suit the years of the patient it is written for."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
