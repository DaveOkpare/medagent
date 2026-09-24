"""
Belief topics that have to name a remedy, localised to the patient who raises them.

Two topics in the catalog were written with Yoruba and Nguni remedy names baked into the
string, so a Ugandan or an Ethiopian ended up asking about `agbo`. The idea behind each topic
travels -- every country in the corpus has a bitter herbal preparation people reach for first --
but the name does not, so the name is filled in from `data/cultural_health_context` and dropped
altogether where the catalog records only descriptions of home preparations.

Localising splits one catalog key into one variant per remedy, so `canonical_belief_topic`
maps any variant back to the key the profile and analogue tables are written against.
"""

import re
from typing import Dict, Tuple

from data.cultural_health_context import named_remedy_for

# Canonical topic -> (template naming a remedy, wording for a nationality that names none).
LOCALISABLE_BELIEF_TOPICS: Dict[str, Tuple[str, str]] = {
    "Myth: bitter herbal concoction ('agbo'/'dawa'/'muti') is inherently safer than orthodox medicine": (
        "Myth: bitter herbal concoction ('{remedy}') is inherently safer than orthodox medicine",
        "Myth: a bitter herbal concoction is inherently safer than orthodox medicine"),
    "Preference for herbal concoctions (e.g. 'agbo') as first-line treatment for malaria or typhoid "
    "instead of formal care": (
        "Preference for herbal concoctions (e.g. '{remedy}') as first-line treatment for malaria or typhoid "
        "instead of formal care",
        "Preference for herbal concoctions as first-line treatment for malaria or typhoid instead of formal care"),
}


def _variant_pattern(template: str) -> re.Pattern:
    """The template as a pattern that matches it with any remedy name filled in."""
    before, _, after = template.partition("{remedy}")
    return re.compile(f"{re.escape(before)}[^']+{re.escape(after)}", re.I)


# Each canonical topic, as a pattern that also matches its localised variants.
_VARIANT_PATTERNS: Tuple[Tuple[re.Pattern, str], ...] = tuple(
    (_variant_pattern(named), canonical) for canonical, (named, _) in LOCALISABLE_BELIEF_TOPICS.items()
)


def localised_belief_topic(name: str, nationality: str) -> str:
    """The topic as this patient's own household would name the remedy in it.

    Args:
        name: The catalog topic name.
        nationality: `PatientBiodata.nationality` for the patient raising it.

    Returns:
        The localised topic, or `name` unchanged when the topic names no remedy.
    """
    templates = LOCALISABLE_BELIEF_TOPICS.get(canonical_belief_topic(name))
    if templates is None:
        return name
    named_template, unnamed = templates
    remedy = named_remedy_for(nationality)
    return named_template.format(remedy=remedy) if remedy else unnamed


def canonical_belief_topic(name: str) -> str:
    """The catalog key a localised belief topic came from.

    Args:
        name: A topic name, localised or not.

    Returns:
        The canonical key, or `name` when it is not a localisable belief topic.
    """
    if name in LOCALISABLE_BELIEF_TOPICS:
        return name
    for pattern, canonical in _VARIANT_PATTERNS:
        if pattern.fullmatch(name):
            return canonical
    for canonical, (_, unnamed) in LOCALISABLE_BELIEF_TOPICS.items():
        if name == unnamed:
            return canonical
    return name
