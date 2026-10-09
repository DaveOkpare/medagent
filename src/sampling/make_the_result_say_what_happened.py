"""
Corrects three results that contradict something the record states plainly elsewhere.

An HIV antibody reported non-reactive in a patient the same record has on antiretroviral therapy.
Fifty patients carry one. The antibody is how the diagnosis was made and it does not revert, so a
patient on treatment is seropositive and the result says so.

An anthrax blood culture reported as Gram-negative bacilli. Bacillus anthracis is a large
Gram-positive rod, which is the finding that puts anthrax on the list in the first place; reported
the other way the culture argues against the diagnosis the visit made from it.

A blood gas whose three numbers cannot all be true. The Henderson-Hasselbalch equation ties the pH,
the carbon dioxide tension and the bicarbonate together, so one of them is wrong. Where the pH is
outside the range a living patient has, the pH is the wrong one and follows the other two; otherwise
the bicarbonate is the derived figure and follows the pH and the gas.

And a bleed arriving with a normal blood count. One visit codes a massive gastrointestinal
haemorrhage from a peptic ulcer and reports a haemoglobin of 11, which is the figure a patient who
has not bled carries. Blood lost from the gut is blood gone; the count follows the bleed, and how
far it follows depends on what the visit calls it.

Usage:
    python src/sampling/make_the_result_say_what_happened.py [--dry-run]
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.derived_results import (
    CARBONIC_ACID_FACTOR,
    CARBONIC_ACID_PKA,
    _bicarbonate,
    as_millimetres_of_mercury,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

A_FIGURE = re.compile(r"^-?\d+(?:[.,]\d+)?")

# The antibody that made the diagnosis, and what it says once a patient is on treatment.
AN_HIV_ANTIBODY = re.compile(r"\bhiv[\s-]*(?:1/2|1|2)?\s*(?:antibody|serology|antibodies|test)", re.I)
IT_DID_NOT_REVERT = "Reactive"
SAYS_NOT_INFECTED = re.compile(r"non.?reactive|negative", re.I)
# What the record says when the patient is being treated for HIV. A single antiretroviral is not
# enough on its own -- lamivudine treats hepatitis B too -- so the combinations are named.
ON_ANTIRETROVIRALS = re.compile(
    r"dolutegravir|efavirenz|nevirapine|atazanavir|lopinavir|ritonavir|raltegravir|darunavir|"
    r"zidovudine|abacavir|antiretroviral therapy|\bART\b|\bTLD\b|\bHAART\b", re.I)
# Tenofovir and lamivudine treat hepatitis B as well, so on their own they are not evidence of HIV
# treatment. Neither is a note that mentions HIV: most of those offer a test or record a negative
# one, and reading them as treatment would turn six hundred screened patients into infected ones.
A_DIAGNOSIS_OF_HIV = re.compile(r"\bHIV\b[^.;|]{0,40}(?:infection|disease|positive|on treatment)|"
                                r"human immunodeficiency virus(?:\s+(?:infection|disease))|\bAIDS\b", re.I)

# The organism and the stain it actually shows.
ANTHRAX = re.compile(r"anthrax|bacillus anthracis", re.I)
A_GRAM_STAIN = re.compile(r"gram[\s‐-―-]*(?:negative|positive)\s*(\w+)?", re.I)
WHAT_ANTHRAX_LOOKS_LIKE = "Gram-positive bacilli"

# The three numbers a blood gas ties together, and the range a living patient's pH lies in.
A_BLOOD_GAS_PH = re.compile(r"^ph\b|^ph\s*\(", re.I)
A_URINE_PH = re.compile(r"urine|dipstick|stool", re.I)
A_CARBON_DIOXIDE = re.compile(r"pco2|paco2|pco₂|carbon dioxide tension", re.I)
A_BICARBONATE = re.compile(r"bicarb|hco3|hco₃", re.I)
# What a result prints before its unit, so that stripping it leaves the unit behind.
A_FIGURE_COMES_FIRST = re.compile(r"^-?\d+(?:\.\d+)?\s*")
A_SURVIVABLE_PH = (6.80, 7.80)
AGREES_WITHIN = 0.15
# The bicarbonate a living patient can have. The floor is what the deepest ketoacidosis reaches
# before the buffer is gone; a report saying less than this has printed a mistake, not a measurement.
A_SURVIVABLE_BICARBONATE = (5.0, 45.0)
# A blood gas that reports a pH and a bicarbonate and no carbon dioxide tension is not a blood gas
# any analyser produces, and it is where an impossible bicarbonate hides: with nothing to check it
# against, it reads as the measurement. So the tension the pair implies is written in beside them.
A_CARBON_DIOXIDE_IS_CALLED = "pCO2"
A_TENSION_IN_MILLIMETRES = "mmHg"
A_NORMAL_TENSION = "35-45 mmHg"
# The tension a living patient breathes at: ten is a marathon of hyperventilation, a hundred and
# thirty is a patient about to stop breathing, and the pair that implies anything outside that has a
# figure of its own wrong.
A_SURVIVABLE_TENSION = (10.0, 130.0)
# How many rounds a record's gases are given to stop changing. Two is what the corpus needs; the
# bound is here so a pair that will not settle cannot spin.
A_GAS_SETTLES_WITHIN_ROUNDS = 6

# A bleed the patient loses blood out of. One inside the skull is different: the skull holds perhaps
# a hundred millilitres before it kills, which is too little to move a haemoglobin at all.
A_BLEED = re.compile(r"h(?:a)?emorrhage|bleeding (?:peptic )?ulcer|variceal bleed|haematemesis|"
                     r"hematemesis|melaena|melena|haematochezia|hematochezia|epistaxis|"
                     r"upper gastrointestinal bleed|lower gastrointestinal bleed|"
                     r"antepartum h|postpartum h|ruptured (?:ectopic|spleen|aneurysm)", re.I)
NOT_A_BLEED = re.compile(r"without h(?:a)?emorrhage", re.I)
A_BLEED_INSIDE_THE_SKULL = re.compile(r"intracranial|subarachnoid|intracerebral|subdural|"
                                      r"extradural|epidural|intraventricular", re.I)
A_HAEMOGLOBIN = re.compile(r"^(?:ha?emoglobin|hb)\b(?!a1)", re.I)
# Above this a haemoglobin is the figure of somebody who has not bled.
A_HAEMOGLOBIN_THAT_HAS_NOT_BLED = 11.0
# What the visit calls the bleed, and the haemoglobin such a bleed leaves. A massive haemorrhage
# takes a patient to a transfusion; a bleed the record does not qualify leaves them anaemic.
A_MASSIVE_BLEED = re.compile(r"massive|severe|life.threatening|exsanguinat|torrential|"
                             r"haemorrhagic shock|hemorrhagic shock", re.I)
AFTER_A_MASSIVE_BLEED = 6.5
AFTER_A_BLEED = 9.2


def _figure_of(metric: Dict[str, Any]) -> Optional[float]:
    """The number a result was reported as."""
    found = A_FIGURE.match(str(metric.get("observed_value") or "").strip())
    return float(found.group(0).replace(",", "")) if found else None


def _written(metric: Dict[str, Any], figure: float, decimals: int) -> None:
    """Put a new figure into a result, keeping whatever unit followed the old one."""
    written = str(metric.get("observed_value") or "")
    unit = written[len(A_FIGURE.match(written.strip()).group(0)):].strip() if A_FIGURE.match(written.strip()) else ""
    metric["observed_value"] = f"{figure:.{decimals}f} {unit}".strip()


def _history_of(encounters: List[Dict[str, Any]]) -> str:
    """Everything one record says in words, for asking what it states elsewhere."""
    spoken = []
    for encounter in encounters:
        spoken += [str(value) for value in ((encounter.get("note") or {}).get("note") or {}).values()
                   if isinstance(value, str)]
        spoken += [str(order.get("drug_name") or "") for order in encounter.get("medications") or []]
        spoken += [item.get("name") or "" for item in (encounter.get("metadata") or {}).get("diagnoses") or []]
    return " ".join(spoken)


def antibodies_that_did_not_revert(encounters: List[Dict[str, Any]]) -> int:
    """Make the HIV antibody of a patient on treatment say they are infected, in place.

    Args:
        encounters: The patient's whole record.

    Returns:
        How many results were corrected.
    """
    # The combination is the evidence; a diagnosis counts only where the record also names a drug
    # that treats nothing else.
    if not ON_ANTIRETROVIRALS.search(_history_of(encounters)) and not _diagnosed_and_treated(encounters):
        return 0
    corrected = 0
    for metric in _every_metric(encounters):
        name, value = str(metric.get("name") or ""), str(metric.get("observed_value") or "")
        if AN_HIV_ANTIBODY.search(name) and SAYS_NOT_INFECTED.search(value):
            metric["observed_value"] = IT_DID_NOT_REVERT
            corrected += 1
    return corrected


def _diagnosed_and_treated(encounters: List[Dict[str, Any]]) -> bool:
    """Whether the record both diagnoses HIV and gives a drug combination used to treat it."""
    diagnosed = " | ".join(item.get("name") or "" for encounter in encounters
                           for item in (encounter.get("metadata") or {}).get("diagnoses") or [])
    ordered = " ; ".join(str(order.get("drug_name") or "") for encounter in encounters
                         for order in encounter.get("medications") or [])
    return bool(A_DIAGNOSIS_OF_HIV.search(diagnosed)
                and re.search(r"tenofovir|lamivudine|emtricitabine", ordered, re.I))


def stains_of_the_wrong_organism(encounters: List[Dict[str, Any]]) -> int:
    """Make an anthrax culture show the Gram-positive rod it is, in place.

    Args:
        encounters: The patient's whole record.

    Returns:
        How many results were corrected.
    """
    # The diagnosis may be made at one visit and the culture reported at another, so the record is
    # asked rather than the visit.
    if not ANTHRAX.search(_history_of(encounters)):
        return 0
    corrected = 0
    for metric in _every_metric(encounters):
        value = str(metric.get("observed_value") or "")
        if A_GRAM_STAIN.search(value) and "positive" not in value.lower():
            metric["observed_value"] = A_GRAM_STAIN.sub(WHAT_ANTHRAX_LOOKS_LIKE, value, count=1)
            corrected += 1
    for encounter in encounters:
        note = (encounter.get("note") or {}).get("note") or {}
        for section, written in list(note.items()):
            if not isinstance(written, str) or "positive" in written.lower():
                continue
            settled = A_GRAM_STAIN.sub(WHAT_ANTHRAX_LOOKS_LIKE, written)
            if settled != written:
                note[section] = settled
                corrected += 1
    return corrected


def _the_unit_of(metric: Dict[str, Any]) -> str:
    """What a report calls the figure it printed, which for a gas decides the equation's units."""
    return A_FIGURE_COMES_FIRST.sub("", str(metric.get("observed_value") or "")).strip()


def _every_metric(encounters: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every result in a run of visits."""
    return [metric for encounter in encounters for panel in encounter.get("lab_results") or []
            for metric in panel.get("metrics") or []]


def _as_the_panel_reads(panel: Dict[str, Any]) -> Tuple[Tuple[str, str], ...]:
    """Every figure a panel prints, for telling whether settling it changed anything."""
    return tuple((str(metric.get("name") or ""), str(metric.get("observed_value") or ""))
                 for metric in panel.get("metrics") or [])


def _the_blood_gas_in(panel: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
    """The pH, carbon dioxide and bicarbonate of one panel, where it is a blood gas at all.

    A panel carrying a pH and a bicarbonate and no tension is given the tension the pair implies,
    because that is the reading an analyser would have printed and the one the other two can be
    checked against.
    """
    metrics = [item for item in panel.get("metrics") or [] if _figure_of(item) is not None]
    named = [(str(item.get("name") or ""), item) for item in metrics]
    acidity = next((item for name, item in named if A_BLOOD_GAS_PH.match(name) and not A_URINE_PH.search(name)), None)
    gas = next((item for name, item in named if A_CARBON_DIOXIDE.search(name)), None)
    base = next((item for name, item in named if A_BICARBONATE.search(name)), None)
    if acidity and base and gas is None:
        gas = _a_tension_written_in(panel, _figure_of(acidity), _figure_of(base))
    return (acidity, gas, base) if acidity and gas and base else None


def the_tension_implied_by(ph: float, bicarbonate: float) -> float:
    """The carbon dioxide tension a pH and a bicarbonate imply, in millimetres of mercury."""
    return bicarbonate / (CARBONIC_ACID_FACTOR * 10 ** (ph - CARBONIC_ACID_PKA))


def _within(figure: float, bounds: Tuple[float, float]) -> float:
    """One figure held inside the range a living patient's is in."""
    return min(max(figure, bounds[0]), bounds[1])


def _a_tension_written_in(panel: Dict[str, Any], ph: Optional[float],
                          bicarbonate: Optional[float]) -> Optional[Dict[str, Any]]:
    """Add to one panel the carbon dioxide tension its pH and bicarbonate imply, in place.

    All three figures come out inside the range a living patient's are in, and consistent with each
    other. The pH and the bicarbonate are held inside their own ranges first; where the tension that
    pair implies is one nobody breathes at, the tension is held too and the bicarbonate -- the
    derived figure, by this module's convention -- is recomputed from the other two.

    Args:
        panel: The blood gas, gaining a reading.
        ph: The pH it reported.
        bicarbonate: The bicarbonate it reported.

    Returns:
        The reading added, or `None` where the panel reports no pair to imply one from.
    """
    if ph is None or bicarbonate is None or bicarbonate <= 0:
        return None
    acidity = _within(ph, A_SURVIVABLE_PH)
    base = _within(bicarbonate, A_SURVIVABLE_BICARBONATE)
    tension = the_tension_implied_by(acidity, base)
    if not A_SURVIVABLE_TENSION[0] <= tension <= A_SURVIVABLE_TENSION[1]:
        tension = _within(tension, A_SURVIVABLE_TENSION)
        base = _bicarbonate(acidity, tension)
    reading = {"name": A_CARBON_DIOXIDE_IS_CALLED,
               "observed_value": f"{tension:.0f} {A_TENSION_IN_MILLIMETRES}",
               "reference_range": A_NORMAL_TENSION,
               "is_abnormal": not 35.0 <= tension <= 45.0}
    panel.setdefault("metrics", []).append(reading)
    return reading


def gases_brought_into_agreement(encounters: List[Dict[str, Any]]) -> int:
    """Make each blood gas's three numbers satisfy the equation that ties them, in place.

    Args:
        encounters: The patient's whole record.

    Returns:
        How many results were corrected.
    """
    corrected = 0
    # Settling a gas can make the next reading of it say something different -- a panel that gains
    # the tension its pair implies is then judged against that tension -- so the sweep repeats until
    # a round changes nothing. One round left four hundred panels for the round after it.
    for _ in range(A_GAS_SETTLES_WITHIN_ROUNDS):
        moved = 0
        for encounter in encounters:
            for panel in encounter.get("lab_results") or []:
                before = _as_the_panel_reads(panel)
                found = _the_blood_gas_in(panel)
                if found is None:
                    continue
                _one_gas_settled(*found)
                # Counted on what changed, not on what was attempted: writing a figure back as
                # itself is not a correction, and counting it made the sweep look unsettled forever.
                moved += int(_as_the_panel_reads(panel) != before)
        corrected += moved
        if not moved:
            break
    return corrected


def _one_gas_settled(acidity: Dict[str, Any], gas: Dict[str, Any], base: Dict[str, Any]) -> int:
    """Settle one blood gas, moving the figure that is derived rather than measured.

    The carbon dioxide goes into the equation in millimetres of mercury whatever the report prints
    it in. Reading a kilopascal as a millimetre makes the bicarbonate seven and a half times too
    small, and a bicarbonate of 1.6 mmol/L then looks like the measurement rather than the slip.
    """
    ph, bicarbonate = _figure_of(acidity), _figure_of(base)
    printed = _figure_of(gas)
    if printed is None or printed <= 0 or bicarbonate is None or bicarbonate <= 0 or ph is None:
        return 0
    carbon_dioxide = as_millimetres_of_mercury(printed, _the_unit_of(gas))
    if not A_SURVIVABLE_BICARBONATE[0] <= bicarbonate <= A_SURVIVABLE_BICARBONATE[1]:
        # A bicarbonate no living patient has is the wrong figure, whatever the other two say.
        held = min(max(bicarbonate, A_SURVIVABLE_BICARBONATE[0]), A_SURVIVABLE_BICARBONATE[1])
        _written(base, held, 1)
        bicarbonate = held
    wanted = CARBONIC_ACID_PKA + math.log10(bicarbonate / (CARBONIC_ACID_FACTOR * carbon_dioxide))
    if abs(wanted - ph) <= AGREES_WITHIN:
        return 0
    if not A_SURVIVABLE_PH[0] <= ph <= A_SURVIVABLE_PH[1]:
        # A pH no living patient has is the wrong figure, whatever the other two say.
        _written(acidity, min(max(wanted, A_SURVIVABLE_PH[0]), A_SURVIVABLE_PH[1]), 2)
        return 1
    _written(base, _bicarbonate(ph, carbon_dioxide), 1)
    return 1


def haemoglobins_that_followed_the_bleed(encounters: List[Dict[str, Any]]) -> int:
    """Bring the haemoglobin of a visit coding a bleed to a figure that bleed leaves, in place.

    Args:
        encounters: The patient's whole record.

    Returns:
        How many results were corrected.
    """
    corrected = 0
    for encounter in encounters:
        named = " | ".join(item.get("name") or ""
                           for item in (encounter.get("metadata") or {}).get("diagnoses") or [])
        if not _bleeds_outwardly(named):
            continue
        wanted = AFTER_A_MASSIVE_BLEED if A_MASSIVE_BLEED.search(named) else AFTER_A_BLEED
        for metric in _every_metric([encounter]):
            figure = _figure_of(metric)
            if (A_HAEMOGLOBIN.match(str(metric.get("name") or "")) and figure is not None
                    and figure >= A_HAEMOGLOBIN_THAT_HAS_NOT_BLED):
                _written(metric, wanted, 1)
                corrected += 1
    return corrected


def _bleeds_outwardly(named: str) -> bool:
    """Whether a visit codes a bleed the patient loses blood out of."""
    return bool(A_BLEED.search(named)) and not NOT_A_BLEED.search(named) \
        and not A_BLEED_INSIDE_THE_SKULL.search(named)


def settled(encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Correct every contradicted result in one record, in place."""
    return {"antibodies corrected": antibodies_that_did_not_revert(encounters),
            "stains corrected": stains_of_the_wrong_organism(encounters),
            "blood gases settled": gases_brought_into_agreement(encounters),
            "bleeds given their count": haemoglobins_that_followed_the_bleed(encounters)}


def _cohort(path: Path, dry_run: bool) -> Dict[str, int]:
    """Correct one cohort's results."""
    emr = json.loads(path.read_text(encoding="utf-8"))
    totals: Dict[str, int] = {}
    for encounters in emr.values():
        for what, many in settled(encounters).items():
            totals[what] = totals.get(what, 0) + many
    if not dry_run:
        write(path, emr)
    return totals


def main() -> None:
    """Make every result say what the rest of its record says."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
