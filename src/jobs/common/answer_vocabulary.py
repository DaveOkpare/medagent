"""Brings a reply's words into the vocabulary the schema declares.

A model asked for a schedule answers `once` where the schema writes `once only`, `continuous` where it
writes `continuous infusion`, and `µg` where it writes `mcg`. Those are the same answer spelled another
way, and refusing them throws away a whole encounter over a synonym.

A frequency that carries `as needed` alongside an interval -- `every 6 hours as needed` -- states two
facts in one field. The interval stays in the frequency and the `as needed` moves to the duration,
which is the field that already carries how long an order runs and on what terms.

Anything that is not a synonym is left exactly as answered, so a value the schema genuinely does not
carry is still refused rather than quietly bent into one that it does.
"""

import re
from typing import Any, Dict, List

from schema.EMR import DosageUnit, Frequency, Route

# The same schedule or unit, spelled the way a clinician writes it rather than the way the schema does.
SAME_FREQUENCY = {
    "once": Frequency.ONCE_ONLY.value,
    "stat": Frequency.ONCE_ONLY.value,
    "single dose": Frequency.ONCE_ONLY.value,
    "continuous": Frequency.CONTINUOUS_INFUSION.value,
    "infusion": Frequency.CONTINUOUS_INFUSION.value,
    "daily": Frequency.ONCE_DAILY.value,
    "weekly": Frequency.ONCE_WEEKLY.value,
    "monthly": Frequency.ONCE_MONTHLY.value,
    "prn": Frequency.AS_NEEDED.value,
}
# A route written as every prescription chart writes it.
# Keyed without stops, so "IV", "I.V." and "i.v." are all the one route.
SAME_ROUTE = {"iv": Route.IV.value, "im": Route.IM.value,
              "po": Route.ORAL.value, "by mouth": Route.ORAL.value,
              "sc": Route.SC.value, "sq": Route.SC.value, "subcut": Route.SC.value,
              "sl": Route.SUBLINGUAL.value, "pr": Route.RECTAL.value,
              "neb": Route.INHALED.value, "nebulised": Route.INHALED.value,
              "nebulized": Route.INHALED.value}
SAME_UNIT = {"µg": DosageUnit.MCG.value, "ug": DosageUnit.MCG.value,
             "mcg/kg": DosageUnit.MCG.value, "millimol": DosageUnit.MMOL.value,
             "meq/l": DosageUnit.MEQ.value, "l": DosageUnit.ML.value}
# "every 6 hours as needed for fever" states two facts: the interval, and the terms it runs on. So
# does "as needed for fever", where the interval is the terms themselves.
AS_NEEDED = re.compile(r"\s*\b(?:as needed|prn)\b.*$", re.I)
# Where the medication orders sit, which differs between the stage that writes an encounter and the
# stage that refines one.
ORDER_FIELDS = ("medications", "medication_orders")
KNOWN_FREQUENCIES = frozenset(member.value for member in Frequency)
KNOWN_UNITS = frozenset(member.value for member in DosageUnit)
KNOWN_ROUTES = frozenset(member.value for member in Route)


def in_schema_vocabulary(answered: Dict[str, Any]) -> Dict[str, Any]:
    """One generated encounter with its medication orders spelled the way the schema spells them.

    Args:
        answered: The reply as decoded.

    Returns:
        The same reply, with synonyms folded onto the schema's own words.
    """
    for field in ORDER_FIELDS:
        orders = answered.get(field)
        if isinstance(orders, list):
            answered[field] = [_settled(order) if isinstance(order, dict) else order for order in orders]
    return answered


def _settled(order: Dict[str, Any]) -> Dict[str, Any]:
    """One medication order, with its schedule and its unit brought into the vocabulary."""
    order["frequency"], as_needed = _frequency_and_terms(str(order.get("frequency") or ""))
    if as_needed and "as needed" not in str(order.get("duration") or "").lower():
        order["duration"] = f"{order.get('duration') or ''}, as needed".lstrip(", ")
    order["dosage_unit"] = _unit(str(order.get("dosage_unit") or ""))
    order["route"] = _route(str(order.get("route") or ""))
    return order


def _frequency_and_terms(answered: str) -> tuple:
    """(the schedule as the schema writes it, whether the order was written as needed)."""
    written = answered.strip()
    if written in KNOWN_FREQUENCIES:
        return written, False
    without_terms = AS_NEEDED.sub("", written).strip()
    as_needed = without_terms != written
    settled = SAME_FREQUENCY.get(without_terms.lower(), without_terms)
    if settled not in KNOWN_FREQUENCIES and as_needed:
        return Frequency.AS_NEEDED.value, bool(without_terms)
    return settled, as_needed


def _unit(answered: str) -> str:
    """A dosage unit as the schema writes it, or as answered when it is not a known synonym."""
    written = answered.strip()
    return written if written in KNOWN_UNITS else SAME_UNIT.get(written.lower(), written)


def _route(answered: str) -> str:
    """A route as the schema writes it, or as answered when it is not a known abbreviation."""
    written = answered.strip()
    return written if written in KNOWN_ROUTES else SAME_ROUTE.get(written.lower().replace(".", ""), written)


def every_unit_and_frequency() -> List[str]:
    """Every unit and schedule the schema carries, for a prompt that has to name them."""
    return sorted(KNOWN_UNITS) + sorted(KNOWN_FREQUENCIES)
