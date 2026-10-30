"""
Flags the patients whose own problem list records a body that does not work as it did.

`has_disability` is sampled, not derived. `patient.sample_has_disability` draws it against a
population prevalence of about eleven and a half per cent, conditioned on age and tier, which is
the right way to carry a demographic attribute that most disabled people's records would not
otherwise announce.

It is the wrong way to carry one that the problem list states outright. Fifty-two patients across
the two cohorts have had a leg amputated, live with cerebral palsy, are managing a spinal cord
injury or have Down syndrome, and are recorded as not disabled -- while twenty-four other patients
with those same four conditions are recorded as disabled. The corpus disagrees with itself about
the same diagnosis: cerebral palsy is a disability for six patients and not for eleven, a spinal
cord injury for ten and not for two.

So these four, and only these four, follow the record. They are chosen because nobody has to decide
anything about them: a below-knee amputation is a disability for whoever has had one.

The occupation is read too, where it says what work a body no longer allows: "walks with a limp
from a childhood farm accident that left her with a permanent leg injury", "now limited by the
residual weakness in her legs". That field is read on its own terms rather than through the whole
record, because the words that make it a disability -- permanent, residual, lifelong -- sit beside
an injury in hundreds of notes that are describing pain rather than a lasting change.

A fifth joined them later, by the same test. Ninety-six patients carry "chronic post-stroke
disability" and thirty-three of them are recorded as not disabled -- the same disagreement, over an
entry whose own name is the impairment. The acute stroke itself is not read, because a stroke is an
event and most people who have one recover function.

A later reading went back to "no longer able to work", which the flag still does not follow, and
found that the refusal only disposed of half the question. Ten occupations in the corpus say the
patient has stopped working. Five are flagged disabled and every one of the five is supported --
a cerebral palsy, two dialysis schedules, a post-stroke disability, an HIV wasting syndrome -- which
is the pattern the field is written to. Of the five that are not flagged, one is supported too:
a thirty-year-old long-distance lorry driver with chronic heart failure, chronic obstructive
pulmonary disease and persistent atrial fibrillation, whose two admissions are acute exacerbations,
has genuinely stopped driving lorries, and his flag is left as the sampler drew it because that is
a different claim from the one his occupation makes.

The other four are the fault, and it is in the occupation rather than the flag. A taxi driver with
nothing in her record but a suicidal crisis, another with a giardiasis and no listed conditions at
all, and two lorry drivers whose charts hold a resolved typhoid perforation and a cassava poisoning
are all recorded as no longer able to work, and nothing anywhere in those four records stopped
them. The clause comes off and they keep their trades. Reading the flag against the phrase would
have invented an impairment; reading the phrase against the record takes back a claim the record
never made.

Albinism needed a different reading, because whether it is a disability is a question about
classification rather than about one record, and not one to settle for a cohort from the outside.
What settles it is each patient's own notes. Thirty-two records carry albinism and two of them were
flagged, and the split turned out to be arbitrary: PT000270's notes record that he is blind and say
he is not disabled, while PT000101 has no eye findings at all and says he is. So the eye examination
decides. An albinism patient whose own notes record nystagmus, photophobia, a reduced visual acuity
or blindness is disabled by what was measured in them; one whose notes record no such finding is
left exactly as the cohort has them.

The cohort's flagged prevalence rises because of this, from 11.5 to 20.0 per cent in training. That
is above the general-population figure the sampler aims at, and should be: a cohort assembled around
landmine blasts, road traffic collisions, diabetic foot sepsis and birth asphyxia is not a
population sample, and sixty amputees cannot be made to fit a population rate by recording them as
able-bodied.

Usage:
    python src/sampling/let_the_disability_flag_follow_the_body.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# The conditions whose presence settles the question without anybody having to weigh it: the body
# works differently afterwards and does not go back.
A_BODY_THAT_WORKS_DIFFERENTLY = re.compile(
    r"amputat|transtibial|paraple|quadriple|hemiple|hemipares|cerebral palsy|"
    r"spinal cord injur|Down syndrome|post[\s\u2010-\u2015-]?stroke disabilit", re.I)
# Changes that disable only when the record says they lasted. A concussion is not a disability and
# a Guillain-Barre paralysis usually recovers, so the word alone is not enough: something near it
# has to say the change stayed.
A_CHANGE_THAT_MAY_HAVE_LASTED = re.compile(
    r"post[\s\u2010-\u2015-]?polio|poliomyelitis|paralys|traumatic brain injury|\bTBI\b", re.I)
IT_LASTED = re.compile(r"residual|chronic|permanent|long[\s\u2010-\u2015-]?standing|lifelong|"
                       r"sequela|contractur|wasted|wheelchair|calliper|caliper|crutch|"
                       r"walking aid|severe traumatic brain injury|diffuse axonal", re.I)
# A finding the record names only to say it is not there.
IT_IS_NOT_THERE = re.compile(r"\bno\b[^.;]{0,40}(?:paralys|residual|deficit)|"
                             r"without[^.;]{0,30}(?:paralys|residual|deficit)|"
                             r"mild traumatic brain injury|concussion|denies[^.;]{0,40}paralys|"
                             # An acute flaccid paralysis under surveillance is a suspicion, not
                             # yet a lasting change, and most such cases are not polio.
                             r"suspected poliomyelitis|acute flaccid paralysis", re.I)
# What an occupation says when the work it describes is limited by a body that does not go back:
# "Not employed; walks with a limp from a childhood farm accident that left her with a permanent leg
# injury", "Farmer, now limited by the residual weakness in her legs". Only the occupation is read
# this way, and only where the words say the change stayed: "chronic pain after an injury" appears
# in hundreds of notes and is not a disability.
A_TRADE_A_BODY_LIMITS = re.compile(
    r"(?:permanent|residual|lifelong|lasting|chronic)[^.;]{0,40}?"
    # "Not employed due to lifelong disability" names the thing itself, which the second group
    # had no word for: seven records carry it beside a flag saying no, and twelve carry it beside
    # a flag saying yes. A bare "no longer able to work" is not added, because five of the six
    # records that say it have no impairment anywhere in them -- one has a giardiasis and nothing
    # else -- and a flag that followed the phrase rather than the body would invent one. Four of
    # those five have the clause taken off their occupation instead, by AS_THE_TRADE_SHOULD_READ.
    r"(?:injur|weakness|paralys|impair|deformit|contractur|limp|blind|deaf|disabilit)"
    r"|(?:injur|weakness|paralys|impair|deformit|contractur|limp)[^.;]{0,40}?"
    r"(?:permanent|residual|lifelong|lasting)"
    r"|walks with a (?:limp|stick|frame)|uses a wheelchair|now limited by", re.I)

# A condition whose disabling effect is in the eye, so the eye examination answers for it.
ALBINISM = re.compile(r"albinis", re.I)
# What an examination records when the sight is affected.
THE_SIGHT_IS_AFFECTED = re.compile(r"nystagmus|photophob|visual impair|low vision|\bblind"
                                   r"|visual acuity", re.I)

# What was measured, as the docstring sets it out. A re-run finds nothing.
OCCUPATIONS_SAYING_THE_WORK_HAS_STOPPED = 10
OF_THOSE_FLAGGED_AND_SUPPORTED = 5
OF_THOSE_UNFLAGGED_AND_SUPPORTED = 1
TRADES_THE_RECORD_DOES_NOT_STOP = 4


class AsTheTradeShouldRead(NamedTuple):
    """One occupation claiming an incapacity nothing in its record supports."""

    mrn: str
    was: str
    instead: str
    reason: str


AS_THE_TRADE_SHOULD_READ: Tuple[AsTheTradeShouldRead, ...] = (
    AsTheTradeShouldRead(
        "PT001229", "Was a long-distance lorry driver; no longer able to work",
        "Long-distance lorry driver",
        "a type 2 diabetes, a hypertension and one cassava poisoning, none of which stops her "
        "driving"),
    AsTheTradeShouldRead(
        "PT001245", "Was a taxi driver, now unable to work", "Taxi driver",
        "a suicidal crisis nine months ago, which is not a lasting incapacity"),
    AsTheTradeShouldRead(
        "PT001323", "Was a long-distance lorry driver; no longer able to work",
        "Long-distance lorry driver",
        "an enteric fever with perforation that resolved over two visits"),
    AsTheTradeShouldRead(
        "PT001440", "Was a taxi driver, now unable to work", "Taxi driver",
        "one giardiasis and an empty list of chronic conditions"),
)


def is_disabling(conditions: Any) -> bool:
    """Whether a problem list records a disability outright.

    Args:
        conditions: The patient's chronic conditions.

    Returns:
        Whether one of them is a disability by itself.
    """
    return any(A_BODY_THAT_WORKS_DIFFERENTLY.search(str(condition))
               for condition in conditions or [])


def the_sight_is_affected(encounters: List[Dict[str, Any]]) -> bool:
    """Whether a patient's own notes record a finding that affects their sight.

    Args:
        encounters: Their visits.

    Returns:
        Whether an examination found one.
    """
    return bool(THE_SIGHT_IS_AFFECTED.search(json.dumps(encounters)))


def the_body_is_described_in(held: Any) -> bool:
    """Whether a part of the record describes a body that works differently for good.

    A condition from the settled list counts on its own. One from the list of changes that may
    have lasted counts only when the sentence around it says it lasted, and never when that
    sentence is denying the finding.

    Args:
        held: Any part of the record.

    Returns:
        Whether it describes one.
    """
    said = json.dumps(held, ensure_ascii=False)
    if A_BODY_THAT_WORKS_DIFFERENTLY.search(said):
        return True
    for found in A_CHANGE_THAT_MAY_HAVE_LASTED.finditer(said):
        around = said[max(0, found.start() - 140):found.end() + 140]
        if IT_LASTED.search(around) and not IT_IS_NOT_THERE.search(around):
            return True
    return False


def the_trade_settled(patient: Dict[str, Any]) -> Dict[str, int]:
    """Take an incapacity nothing in the record supports off one patient's occupation, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many corrections were made.
    """
    for row in AS_THE_TRADE_SHOULD_READ:
        if row.mrn != patient.get("mrn_no") or str(patient.get("occupation") or "") != row.was:
            continue
        patient["occupation"] = row.instead
        return {"left the trade their record does not stop them doing": 1}
    return {}


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Flag one patient whose own record describes a disability, in place.

    The problem list is read first because it is the header the flag is meant to summarise, then
    the planned timeline and the notes, because a limb lost at a visit the record holds is just
    as much a disability as one the list happens to name.

    Args:
        patient: The patient, corrected in place.
        encounters: Their visits, read for the body and for the eye examination.

    Returns:
        How many corrections were made.
    """
    trade = the_trade_settled(patient)
    if trade:
        return trade
    if patient.get("has_disability") is True:
        return {}
    conditions = patient.get("medical_conditions") or []
    for where, held in (("their problem list", conditions),
                        ("their planned timeline", patient.get("expected_event_timeline") or []),
                        ("their own notes", encounters)):
        if the_body_is_described_in(held):
            patient["has_disability"] = True
            return {f"flagged disabled, as {where} records": 1}
    if any(ALBINISM.search(str(condition)) for condition in conditions) \
            and the_sight_is_affected(encounters):
        patient["has_disability"] = True
        return {"flagged disabled, as their own eye examination records": 1}
    if A_TRADE_A_BODY_LIMITS.search(str(patient.get("occupation") or "")):
        patient["has_disability"] = True
        return {"flagged disabled, as the work they can do records": 1}
    return {}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Flag one cohort's patients whose problem lists record a disability."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for correction, how_many in settled(patient, emr.get(patient["mrn_no"]) or []).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
    flagged = sum(1 for patient in patients if patient.get("has_disability"))
    counted["flagged disabled in all"] = flagged
    counted["patients"] = len(patients)
    return counted


def main() -> None:
    """Let every disability flag follow the body the record describes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
