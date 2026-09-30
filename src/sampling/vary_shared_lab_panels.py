"""
Gives a laboratory panel that several patients share values of its own.

One hundred and twenty-six panels are byte-identical across three or more patients: the same fasting
lipid profile in 221 records, the same admission screen in 117. Those are not measurements, they are
one result copied, and a reader comparing two records sees it at once.

Every copy but the first is moved onto its own numbers. Three things do not move. A qualitative
result is left as written, because a negative test reads negative in every record. A value whose
reference range it would carry across is left as written, because moving a potassium of 3.2 into the
normal band changes what the visit was about. And a result the note quotes is restated in the prose
at the same time, so the sentence and the table still hold the same number.

A result computed from others -- the non-HDL cholesterol, the bicarbonate, the eGFR -- is recomputed
afterwards by `sampling/standardize_emr`'s derivation sweep rather than nudged on its own.

Usage:
    python src/sampling/vary_shared_lab_panels.py [--dry-run]
"""

import argparse
import copy
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))

import clinical_rules as rules
import semantic_checks as checks

from data.clinical_text import as_name
from data.derived_results import derived_parameters, recomputed
from data.lab_panels import in_canonical_unit, parameter_named
from data.lab_values import outside_range, reading
from sampling.audit_clinical_correlation import failing_relationships

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# A number written as a result, with whatever leads and follows it -- `13.5 g/dL`, `4,800 cells/uL`.
WRITTEN_NUMBER = re.compile(r"^(\s*)(-?\d[\d,]*(?:\.\d+)?)(.*)$", re.S)
# How far a value may move: enough that two records no longer read as one, not enough to change what
# the result means. Anything that would cross its reference range is left where it is.
VALUE_SPREAD = 0.05
# A panel that is not a byte-for-byte copy but sits within a tenth of a dozen other patients' is still
# one panel. Moving it by the ordinary band leaves it inside that tenth, so a near copy is moved
# further -- far enough to leave the neighbourhood, and still not across its own reference range.
NEAR_COPY_SPREAD = 0.22
# Steps the spread is quantized into, so the offset is reproducible from the key alone.
SPREAD_STEPS = 20
# How far after an analyte's name a quoted figure may sit and still be that analyte's.
QUOTED_WITHIN_CHARACTERS = 60
# Moving one group of copies apart can leave a new group holding the same values, because a value the
# range guard refuses to move stays where it was. Rounds run until no group is left, or until this many
# have run, which is enough for the groups this corpus holds.
MAX_ROUNDS = 6


def shared_fingerprints(patients: List[Dict[str, Any]], emr: Dict[str, Any]) -> Dict[Tuple, List[str]]:
    """Each panel that several patients hold identically, and which patients hold it.

    Args:
        patients: Every patient in both cohorts, since a panel copied across cohorts is still a copy.
        emr: Every patient's encounters, keyed by record number.

    Returns:
        Panel fingerprint to the record numbers holding it, oldest record first.
    """
    context = checks.cohort_context(patients, emr)
    return {fingerprint: sorted(holders) for fingerprint, holders in context.panel_patients.items()
            if len(holders) >= rules.COPIED_PANEL_MIN_PATIENTS}


def vary_panels(patient: Dict[str, Any], events: List[Dict[str, Any]], copied: Dict[Tuple, List[str]],
                tally: Counter, round_number: int = 1,
                near: Optional[Dict[Tuple[str, int, int], int]] = None) -> int:
    """Move one patient's copied panels onto their own numbers, prose included.

    A panel whose restated numbers no longer satisfy the arithmetic between them is put back as it
    was: sharing a result with another record is a smaller fault than a report that contradicts
    itself.

    Args:
        patient: The patient, read for the record number that seeds the offsets and for the age and
            sex a recomputed filtration rate needs.
        events: The patient's encounters, corrected in place.
        copied: Panel fingerprint to the record numbers holding it.
        tally: Counter of what was corrected, updated in place.
        round_number: Which round this is, so a panel moved again moves somewhere new.

    Returns:
        How many panels were given their own values.
    """
    mrn = patient["mrn_no"]
    changed = 0
    for event in events:
        for place, panel in enumerate(event.get("lab_results") or []):
            holders = copied.get(checks.panel_fingerprint(panel))
            shared_loosely = (near or {}).get((mrn, event["metadata"]["event_index"], place), 0)
            loose = shared_loosely >= rules.NEAR_COPY_MIN_PATIENTS
            if (not holders or holders[0] == mrn) and not loose:
                continue
            as_recorded = copy.deepcopy(panel.get("metrics") or [])
            restated = _restated_values(panel, f"{mrn}|{round_number}",
                                        NEAR_COPY_SPREAD if loose else VALUE_SPREAD)
            if not restated:
                continue
            restated.update(_recompute_derived_results(panel, patient))
            if list(failing_relationships(str(panel.get("panel_name")), panel.get("metrics") or [])):
                panel["metrics"] = as_recorded
                tally["a panel left as recorded, because its own arithmetic would not hold"] += 1
                continue
            _quote_the_new_figures(event, restated)
            tally["a panel several patients shared given its own values"] += 1
            changed += 1
    return changed


def _recompute_derived_results(panel: Dict[str, Any], patient: Dict[str, Any]) -> Dict[str, Tuple[str, str]]:
    """Compute a report's indices again from the measured values they follow from.

    A recomputed index is flagged against the range the report records beside it, not against the one
    the derivation carries: a filtration rate written against ">=60" is normal at 74, whatever a
    reference range of ">90" would have said about it.

    Args:
        panel: One laboratory report, corrected in place.
        patient: The patient, read for the age and sex a filtration rate needs.

    Returns:
        Analyte name to (as written, as recomputed), for the indices that changed.
    """
    name = str(panel.get("panel_name"))
    metrics = panel.get("metrics") or []
    held = {}
    for metric in metrics:
        canonical = parameter_named(metric.get("name"), name)
        value = reading(metric.get("observed_value"))
        if canonical is not None and value is not None:
            held.setdefault(canonical, in_canonical_unit(canonical, value, metric.get("observed_value")))
    determined = recomputed(name, held, patient)
    changed: Dict[str, Tuple[str, str]] = {}
    for metric in metrics:
        settled = determined.get(parameter_named(metric.get("name"), name) or "")
        if settled is None:
            continue
        written = str(metric.get("observed_value") or "")
        metric["observed_value"] = settled["observed_value"]
        recorded_range = metric.get("reference_range")
        against_its_own_range = outside_range(settled["observed_value"], recorded_range)
        metric["is_abnormal"] = (settled["is_abnormal"] if against_its_own_range is None
                                 else against_its_own_range)
        if settled["observed_value"] != written:
            changed[str(metric.get("name"))] = (written, settled["observed_value"])
    return changed


def _restated_values(panel: Dict[str, Any], mrn: str, spread: float) -> Dict[str, Tuple[str, str]]:
    """Move every movable value of one panel, and report what each was and became.

    Args:
        panel: One laboratory report, corrected in place.
        mrn: The patient's record number, which seeds the offsets.

    A value arithmetic determines is not moved here: it is recomputed from the measured values it
    follows from once those have been restated.

    Returns:
        Analyte name to (as written, as restated), for the values that moved.
    """
    moved: Dict[str, Tuple[str, str]] = {}
    name = str(panel.get("panel_name"))
    determined = derived_parameters(name)
    for metric in panel.get("metrics") or []:
        if parameter_named(metric.get("name"), name) in determined:
            continue
        written = str(metric.get("observed_value") or "")
        restated = _moved_value(written, f"{mrn}|{name}|{metric.get('name')}", spread)
        if restated in (None, written) or _crosses_its_range(written, restated, metric.get("reference_range")):
            continue
        metric["observed_value"] = restated
        moved[str(metric.get("name"))] = (written, restated)
    return moved


def _moved_value(written: str, key: str, spread: float = VALUE_SPREAD) -> Optional[str]:
    """One value nudged, keeping its units, its precision and its thousands separators.

    Args:
        written: The value as recorded.
        key: What seeds the offset, so the same record always moves the same way.

    Returns:
        The restated value, or `None` when the result holds no number to move.
    """
    found = WRITTEN_NUMBER.match(written)
    if not found:
        return None
    lead, number, tail = found.group(1), found.group(2), found.group(3)
    places = len(number.split(".")[1]) if "." in number else 0
    moved = round(float(number.replace(",", "")) * (1 + spread * _offset(key)), places)
    if moved <= 0:
        return None
    figure = f"{moved:.{places}f}" if places else f"{int(moved):,}" if "," in number else str(int(moved))
    return f"{lead}{figure}{tail}"


def _offset(key: str) -> float:
    """A reproducible offset of at most one, different for every key."""
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16)
    return (digest % (2 * SPREAD_STEPS + 1) - SPREAD_STEPS) / SPREAD_STEPS


def _crosses_its_range(written: str, restated: str, written_range: object) -> bool:
    """Whether moving a value would change which side of its reference range it falls on."""
    before, after = outside_range(written, written_range), outside_range(restated, written_range)
    return before is not None and before != after


def _quote_the_new_figures(event: Dict[str, Any], restated: Dict[str, Tuple[str, str]]) -> None:
    """Rewrite the figures this encounter's note quotes for the values that moved.

    Args:
        event: The encounter whose note is corrected in place.
        restated: Analyte name to (as written, as restated).
    """
    note = (event.get("note") or {}).get("note") or {}
    for field, written in note.items():
        if not isinstance(written, str):
            continue
        for name, (before, after) in restated.items():
            written = _requoted(written, name, before, after)
        note[field] = written


def _requoted(text: str, name: str, before: str, after: str) -> str:
    """Prose with one analyte's quoted figure restated, where the prose quotes it.

    Only a figure the analyte's own name introduces is rewritten, so a number that happens to match
    somewhere else in the note is left alone.

    Args:
        text: One note field.
        name: The analyte as the report names it.
        before: The figure as the note would have quoted it.
        after: The figure as it now reads.

    Returns:
        The restated prose.
    """
    old, new = reading(before), reading(after)
    if old is None or new is None:
        return text
    quoted = re.compile(rf"({re.escape(_shortest_word(name))}[^.;\n]{{0,{QUOTED_WITHIN_CHARACTERS}}}?)"
                        rf"\b{re.escape(_as_written(old))}\b", re.I)
    return quoted.sub(lambda found: found.group(1) + _as_written(new), text)


def _as_written(number: float) -> str:
    """A figure written the way a note writes it, without a trailing `.0`."""
    return f"{number:g}"


def _shortest_word(name: str) -> str:
    """The word of an analyte's name a note is most likely to use: `Potassium`, `Creatinine`."""
    words = as_name(name).split()
    return max(words, key=len) if words else name


def vary_cohorts(dry_run: bool) -> Counter:
    """Give every copied panel in both cohorts its own values.

    Rounds run until no group of records is left sharing a panel, since moving one group apart can leave
    a new one: a value the range guard refuses to move stays where it was in every record that held it.

    Args:
        dry_run: Report without writing.

    Returns:
        Counter of what was corrected.
    """
    patients: List[Dict[str, Any]] = []
    stores: Dict[str, Dict[str, Any]] = {}
    pooled: Dict[str, Any] = {}
    for cohort, (patient_file, emr_file) in COHORT_FILES.items():
        patients += json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
        stores[emr_file] = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
        pooled.update(stores[emr_file])
    by_mrn = {row["mrn_no"]: row for row in patients}
    tally: Counter = Counter()
    for round_number in range(1, MAX_ROUNDS + 1):
        copied = shared_fingerprints(patients, pooled)
        near = checks.near_copied_panels(patients, pooled)
        if not copied and not any(count >= rules.NEAR_COPY_MIN_PATIENTS for count in near.values()):
            break
        moved = 0
        for emr in stores.values():
            for mrn, events in emr.items():
                if mrn in by_mrn:
                    moved += vary_panels(by_mrn[mrn], events, copied, tally, round_number, near)
        if not moved:
            break
    if not dry_run:
        for emr_file, emr in stores.items():
            (DATA_DIR / emr_file).write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    return tally


def main() -> None:
    """Gives every panel several patients share values of its own."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    tally = vary_cohorts(arguments.dry_run)
    print(f"{sum(tally.values())} panels given their own values")
    for reason, count in tally.most_common():
        print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
