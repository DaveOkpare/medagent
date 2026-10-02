"""
Swaps a drug the patient's own record rules out for the one that would be given instead.

Five things in this corpus are ones no prescriber would write. A non-selective beta-blocker in a
patient with asthma can close the airway it is not meant to touch. Tenofovir disoproxil in chronic
kidney disease of stage 3b or worse is the drug that takes the remaining function away. An aromatic
anti-epileptic given to somebody who has already had Stevens-Johnson syndrome invites it back. And
metformin in decompensated liver disease or end-stage kidney disease is the classic lactic acidosis.
And one record established on the kidney-sparing salt of tenofovir changed to the other at an
admission for worsening kidney function. All of them appear in visits written for an emergency, where
the history sat outside the request.

The substitute is the drug the same visit would actually have used: hydralazine where the beta-blocker
was given intravenously to bring a pressure down, a cardioselective beta-blocker where it was an oral
maintenance order, abacavir with dolutegravir where the antiretroviral backbone has to leave the kidney
alone, levetiracetam where the anti-epileptic cannot have a benzene ring in it, and insulin where the
liver and the kidney rule out an oral agent. The note's own prose is rewritten with the order, so the
plan names the drug the chart holds.

Detection is the viewer's own rule rather than a second copy of it: what the checks flag is what this
corrects.

Usage:
    python src/sampling/substitute_contraindicated_drugs.py [--cohort train|eval|both] [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))

import clinical_rules as rules
import semantic_checks as checks

from sampling.paediatric_prescribing import Order, rewritten_plan, with_dose_restated
from schema.EMR import DosageUnit, Frequency
from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

INTRAVENOUS = "intravenous"
ORAL = "oral"
# Brought a pressure down in the moment, where a beta-blocker cannot be used: hydralazine is what a
# district hospital reaches for, at the dose and schedule the withdrawn order was written on.
INSTEAD_OF_A_BETA_BLOCKER_BY_VEIN = ("hydralazine", 10.0)
# An oral beta-blocker still has a place in asthma, provided it only touches the heart.
INSTEAD_OF_A_BETA_BLOCKER_BY_MOUTH = ("bisoprolol", 5.0)
# The backbone that leaves the kidney alone, in place of tenofovir disoproxil.
INSTEAD_OF_TENOFOVIR = ("abacavir/lamivudine/dolutegravir", 600.0)
# The two salts of tenofovir: one spares the kidney and one does not, and a record established on the
# safer salt does not change to the other at an admission for worsening kidney function.
KIDNEY_SPARING_SALT = re.compile(r"tenofovir\s+alafenamide|\bTAF\b", re.I)
KIDNEY_HARMING_SALT = re.compile(r"tenofovir\s+disoproxil(?:\s+fumarate)?|\bTDF\b", re.I)
SPARING_SALT_ORDER = {"drug_name": "tenofovir alafenamide", "dosage": 25.0, "dosage_unit": "mg",
                      "route": "oral", "frequency": Frequency.ONCE_DAILY.value}
# The anti-epileptic with no benzene ring, which is why it does not cross-react after Stevens-Johnson.
INSTEAD_OF_AN_AROMATIC_ANTIEPILEPTIC = ("levetiracetam", 500.0)
# Glucose control where an oral agent cannot be used at all.
INSTEAD_OF_METFORMIN = ("insulin isophane", 10.0)
# Menopausal flushing treated without the hormone that feeds the tumour.
INSTEAD_OF_HORMONE_REPLACEMENT = ("venlafaxine", 37.5)
# A progestogen in a hormone replacement regimen is there to protect the womb lining from the
# oestrogen beside it. Once the oestrogen has gone it has nothing to protect against, so it goes too
# rather than being left standing on its own.
ONLY_WITH_AN_OESTROGEN = re.compile(r"progesterone|progestogen|medroxyprogesterone|norethisterone"
                                    r"|dydrogesterone", re.I)
# Once the hormones have gone, a plan still naming them as the reason for a baseline test is naming a
# treatment nobody is starting.
NAMED_AS_THE_REASON = ((re.compile(r"prior to (?:starting )?hormone replacement therapy", re.I),
                        "prior to starting treatment"),
                       (re.compile(r"[Nn]o contraindications? to hormone (?:replacement )?therapy "
                                   r"(?:were )?identified", re.I),
                        "Hormone therapy is contraindicated by her breast cancer, so a non-hormonal "
                        "option is used"),
                       (re.compile(r"hormone replacement therapy", re.I),
                        "treatment of menopausal symptoms"))
TWICE_DAILY = Frequency.TWICE_DAILY.value
# A drug taken by mouth cannot be given by a vein, and the prose that named the withdrawn drug often
# named its route in the same breath: "IV labetalol" became "IV bisoprolol", which has no IV form.
ONLY_BY_MOUTH = ("bisoprolol", "abacavir/lamivudine/dolutegravir", "levetiracetam", "venlafaxine")
# A visit about a drug is not a visit that should have been given another one: an admission for
# carbamazepine toxicity is about carbamazepine, and swapping it leaves the diagnosis naming a drug
# the chart no longer holds.
ABOUT_THE_DRUG = re.compile(r"toxicity|overdose|poisoning|adverse (?:drug )?(?:effect|reaction)|"
                            r"hypersensitivity|withdrawal|non.?adherence", re.I)


def salt_regressions(record: checks.PatientRecord) -> Dict[int, Dict[str, Order]]:
    """Every visit that changed a patient off the salt their record is established on.

    One record holds tenofovir alafenamide at twenty visits and tenofovir disoproxil at one -- an
    admission for worsening kidney function, which is the visit where the change does most harm and
    the salt the kidney cannot take. What the rest of the record is on is what that visit should hold.

    Args:
        record: The patient as the viewer reads them.

    Returns:
        Event index to {drug name as ordered: the order that replaces it}.
    """
    named = " ; ".join(str(order.get("drug_name") or "")
                       for visit in record.encounters for order in visit.medications)
    if not KIDNEY_SPARING_SALT.search(named):
        return {}
    wanted: Dict[int, Dict[str, Order]] = {}
    for visit in record.encounters:
        for order in visit.medications:
            written = str(order.get("drug_name") or "")
            if KIDNEY_HARMING_SALT.search(written):
                wanted.setdefault(visit.index, {})[written] = _on_the_sparing_salt(order, written)
    return wanted


def _on_the_sparing_salt(order: Dict[str, Any], written: str) -> Order:
    """The same order on the salt that spares the kidney.

    A combination tablet keeps its other two drugs -- only the tenofovir in it changes salt -- and
    keeps its own strength, because the figure belongs to the tablet rather than to one component.

    Args:
        order: The order as recorded.
        written: The drug name as recorded.

    Returns:
        The order to put in its place.
    """
    renamed = KIDNEY_HARMING_SALT.sub(SPARING_SALT_ORDER["drug_name"], written)
    alone = renamed.strip().lower() == SPARING_SALT_ORDER["drug_name"]
    return Order(drug_name=renamed,
                 dosage=SPARING_SALT_ORDER["dosage"] if alone else float(order.get("dosage") or 0),
                 dosage_unit=str(order.get("dosage_unit") or SPARING_SALT_ORDER["dosage_unit"]),
                 route=str(order.get("route") or SPARING_SALT_ORDER["route"]),
                 frequency=str(order.get("frequency") or SPARING_SALT_ORDER["frequency"]),
                 duration=str(order.get("duration") or ""))


def substitutions(record: checks.PatientRecord) -> Dict[int, Dict[str, Order]]:
    """The drug each visit of one patient should have been given, by event index.

    Args:
        record: The patient as the viewer reads them.

    Returns:
        Event index to {drug name as ordered: the order that replaces it}.
    """
    wanted: Dict[int, Dict[str, Order]] = {}
    for finding in checks.check_drug_interactions(record, checks.CohortContext()):
        encounter = next((visit for visit in record.encounters if visit.node in finding.nodes), None)
        if encounter is None:
            continue
        for order in encounter.medications:
            replacement = _instead_of(order, finding.message)
            if replacement is not None:
                wanted.setdefault(encounter.index, {})[str(order.get("drug_name"))] = replacement
    return wanted


def _the_visit_is_about_the_drug(event: Dict[str, Any], drug: str) -> bool:
    """Whether this visit is about the drug itself, which is a reason not to swap it.

    Args:
        event: The visit in question.
        drug: The drug the swap would withdraw.

    Returns:
        Whether a recorded diagnosis names the drug and what it did.
    """
    recorded = " ; ".join([str(event["metadata"].get("linked_condition") or "")]
                          + [str(entry.get("name") or "")
                             for entry in event["metadata"].get("diagnoses") or []])
    stem = drug.split("/")[0].split()[0].lower()
    return stem in recorded.lower() and bool(ABOUT_THE_DRUG.search(recorded))


def _instead_of(order: Dict[str, Any], problem: str) -> Optional[Order]:
    """The order that replaces one contraindicated order, or `None` when it is not the culprit.

    Args:
        order: One medication order as recorded.
        problem: What the viewer said was wrong with the visit.

    Returns:
        The replacement order.
    """
    named = str(order.get("drug_name") or "")
    if "beta-blocker" in problem and rules.NON_SELECTIVE_BETA_BLOCKERS.search(named):
        by_vein = str(order.get("route") or "").lower() != ORAL
        drug, dose = INSTEAD_OF_A_BETA_BLOCKER_BY_VEIN if by_vein else INSTEAD_OF_A_BETA_BLOCKER_BY_MOUTH
        return _like(order, drug, dose, INTRAVENOUS if by_vein else ORAL)
    if "tenofovir" in problem and rules.TENOFOVIR_DISOPROXIL.search(named):
        drug, dose = INSTEAD_OF_TENOFOVIR
        return _like(order, drug, dose, ORAL, frequency=Frequency.ONCE_DAILY.value)
    if "aromatic antiepileptic" in problem and rules.AROMATIC_ANTIEPILEPTICS.search(named):
        drug, dose = INSTEAD_OF_AN_AROMATIC_ANTIEPILEPTIC
        return _like(order, drug, dose, ORAL, frequency=TWICE_DAILY)
    if "hormone replacement" in problem and rules.HORMONE_REPLACEMENT.search(named):
        drug, dose = INSTEAD_OF_HORMONE_REPLACEMENT
        return _like(order, drug, dose, ORAL, frequency=Frequency.ONCE_DAILY.value)
    if "metformin" in problem and rules.METFORMIN.search(named):
        drug, dose = INSTEAD_OF_METFORMIN
        return _like(order, drug, dose, "subcutaneous", frequency=TWICE_DAILY)
    return None


def _like(order: Dict[str, Any], drug: str, dose: float, route: str,
          frequency: Optional[str] = None) -> Order:
    """The replacement written on the schedule the withdrawn order was written on."""
    return Order(drug_name=drug, dosage=dose, dosage_unit=DosageUnit.MG.value, route=route,
                 frequency=frequency or str(order.get("frequency") or Frequency.ONCE_DAILY.value),
                 duration=str(order.get("duration") or ""))


def apply_substitutions(events: List[Dict[str, Any]], wanted: Dict[int, Dict[str, Order]],
                        tally: Counter) -> int:
    """Swap every contraindicated order of one patient, in the chart and in the note.

    Args:
        events: The patient's encounters, corrected in place.
        wanted: Event index to {drug name as ordered: the order that replaces it}.
        tally: Counter of what was swapped, updated in place.

    Returns:
        How many orders were swapped.
    """
    changed = 0
    for event in events:
        replacements = wanted.get(event["metadata"]["event_index"])
        if not replacements:
            continue
        for order in event.get("medications") or []:
            replacement = replacements.get(str(order.get("drug_name")))
            if replacement is None or _the_visit_is_about_the_drug(event, str(order.get("drug_name"))):
                continue
            withdrawn = Order(str(order.get("drug_name")), float(order.get("dosage") or 0),
                              str(order.get("dosage_unit") or ""), str(order.get("route") or ""),
                              str(order.get("frequency") or ""), str(order.get("duration") or ""))
            order.update({"drug_name": replacement.drug_name, "dosage": replacement.dosage,
                          "dosage_unit": replacement.dosage_unit, "route": replacement.route,
                          "frequency": replacement.frequency, "duration": replacement.duration})
            _rewrite_the_plan(event, withdrawn, replacement)
            tally[f"{withdrawn.drug_name} replaced by {replacement.drug_name}"] += 1
            changed += 1
            if replacement.drug_name == INSTEAD_OF_HORMONE_REPLACEMENT[0]:
                changed += _withdraw_the_progestogen(event, tally)
    return changed


def _withdraw_the_progestogen(event: Dict[str, Any], tally: Counter) -> int:
    """Stop the progestogen that was only there to go with the oestrogen just withdrawn.

    Args:
        event: The encounter, corrected in place.
        tally: Counter of what was withdrawn, updated in place.

    Returns:
        How many orders were stopped.
    """
    orders = event.get("medications") or []
    standing = [order for order in orders
                if not ONLY_WITH_AN_OESTROGEN.search(str(order.get("drug_name") or ""))]
    stopped = [order for order in orders if order not in standing]
    event["medications"] = standing
    note = (event.get("note") or {}).get("note") or {}
    for field, written in note.items():
        if not isinstance(written, str):
            continue
        for pattern, instead in NAMED_AS_THE_REASON:
            written = pattern.sub(instead, written)
        note[field] = written
    if not stopped:
        return 0
    for order in stopped:
        named = re.compile(rf"[^.;\n]*\b{re.escape(str(order.get('drug_name')))}[^.;\n]*[.;]?", re.I)
        for field, written in note.items():
            if isinstance(written, str):
                note[field] = re.sub(r"[ \t]{2,}", " ", named.sub("", written)).strip()
        tally[f"{order.get('drug_name')} stopped with the oestrogen it accompanied"] += 1
    return len(stopped)


def _rewrite_the_plan(event: Dict[str, Any], withdrawn: Order, replacement: Order) -> None:
    """Rewrite every sentence of the note that names the withdrawn drug.

    The prose often named the withdrawn drug's route in the same breath, so a sentence reading "IV
    labetalol to target systolic BP" would come out as "IV bisoprolol", which has no intravenous form.
    Where the drug taking its place is only made for the mouth, that route comes out with the name.
    The figure follows the order too, including where the prose names the drug by one word and the
    order names its salt as well.

    Args:
        event: The encounter whose note is corrected in place.
        withdrawn: The order being replaced.
        replacement: The order taking its place.
    """
    note = (event.get("note") or {}).get("note") or {}
    stem = replacement.drug_name.split("/")[0].split()[0]
    for field, written in note.items():
        if not isinstance(written, str):
            continue
        settled = _without_an_impossible_route(rewritten_plan(written, withdrawn, replacement),
                                               replacement.drug_name)
        # The prose often names a drug by one word where the order names the salt as well, so the
        # figure is restated against that word too or it keeps the withdrawn drug's dose.
        settled = with_dose_restated(settled, replacement.drug_name, replacement.dosage,
                                     replacement.dosage_unit)
        settled = with_dose_restated(settled, stem, replacement.dosage, replacement.dosage_unit)
        note[field] = _with_the_regimen_restated(settled, replacement)


# The prose repeats the regimen, and a swap that changes the form changes the schedule with it: a
# weekly patch becomes a daily tablet, so a plan still reading `50 ug once weekly` under the new name
# is the withdrawn drug's schedule. `with_dose_restated` only reaches a figure already written in the
# replacement's own unit, which a patch never is.
# Bounded to the schedule itself, so `twice weekly and review` keeps the words after the schedule.
HOW_OFTEN = (r"(?:once|twice|thrice|three times|four times)\s+(?:a\s+)?(?:daily|weekly|monthly|nightly|"
             r"day|week|month|night)|every\s+\d+\s*(?:hours?|days?|weeks?|h)\b|on alternate days|"
             r"daily|nightly|weekly|monthly")


def _with_the_regimen_restated(text: str, replacement: Order) -> str:
    """Prose in which the replacement carries its own dose, unit and schedule.

    Args:
        text: The plan or narrative, with the replacement's name already in place.
        replacement: The order now standing.

    Returns:
        The prose, reading the regimen the order records.
    """
    figure = int(replacement.dosage) if float(replacement.dosage).is_integer() else replacement.dosage
    written = f"{figure} {replacement.dosage_unit} {replacement.frequency}"
    regimen = re.compile(rf"\b({re.escape(replacement.drug_name)})\s+[\d.]+\s*[^\s,;.]+"
                         rf"(?:\s+(?:{HOW_OFTEN}))?", re.I)
    return regimen.sub(rf"\g<1> {written}", text)


def _without_an_impossible_route(text: str, drug: str) -> str:
    """Prose with no route in front of a drug that is only made for the mouth."""
    if drug not in ONLY_BY_MOUTH:
        return text
    named = re.compile(rf"\b(?:IV|I\.V\.|intravenous(?:ly)?)\s+(?={re.escape(drug)}\b)", re.I)
    return named.sub("", text)


def substitute_cohort(cohort: str, dry_run: bool) -> Counter:
    """Swap every contraindicated order in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was swapped.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        mrn = patient["mrn_no"]
        events = emr.get(mrn) or []
        record = checks.build_record(patient, events, {})
        wanted = substitutions(record)
        for index, orders in salt_regressions(record).items():
            wanted.setdefault(index, {}).update(orders)
        apply_substitutions(events, wanted, tally)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Swaps the drugs the patients' own records rule out."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=(*COHORT_FILES, "both"), default="both")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    names = tuple(COHORT_FILES) if arguments.cohort == "both" else (arguments.cohort,)
    for name in names:
        tally = substitute_cohort(name, arguments.dry_run)
        print(f"{name}: {sum(tally.values())} orders swapped")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
