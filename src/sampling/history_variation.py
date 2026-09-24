"""
Rewrites a templated presenting history so two patients do not tell it in the same words.

657 subjectives in the training corpus are shared verbatim across patients once the name is
removed -- fourteen people arrive with "high fever with rigors, right loin pain, vomiting and
burning urination for 1 day. No known kidney stones, not pregnant." The clinical content is
right; what is wrong is that it is one sentence wearing fourteen names, which is exactly the
surface a model learns instead of the medicine.

Only the telling changes here, never the facts. The opening verb moves, the duration is said a
different way, and the order of the pertinent negatives rotates -- three axes that leave every
symptom, every number and every negative exactly where it was. Each choice is a stable function
of the encounter, so the same chart is rewritten the same way every time.
"""

import hashlib
import re
from typing import Sequence, Tuple

# How a note opens on its own patient. The first is what the templates already use.
DIRECT_FRAMES: Tuple[str, ...] = (
    "{name} presents with",
    "{name} reports",
    "{name} has come in with",
    "{name} describes",
    "{name} attends with",
    "{name} gives a history of",
)
# How it opens when somebody else is telling it.
REPORTING_VERBS: Tuple[str, ...] = ("who reports", "who describes", "who gives a history of", "who recounts")

_FRAME_VERBS = tuple(frame.replace("{name} ", "") for frame in DIRECT_FRAMES)
_DIRECT_OPENER = re.compile(r"^(?P<name>[A-Z][\w'\-]*(?:\s[A-Z][\w'\-]*)?)\s+(?:%s)\b"
                            % "|".join(re.escape(verb) for verb in _FRAME_VERBS))
_REPORTING_OPENER = re.compile(r"\b(?:%s)\b" % "|".join(re.escape(verb) for verb in REPORTING_VERBS))
_NEGATIVES = re.compile(r"(?<=\. )((?:[Nn]o [^,.]+)(?:,\s*no [^,.]+){1,4})\.")

_UNITS = "day|days|week|weeks|month|months|year|years"
_DURATION = re.compile(rf"\bfor (\d+) ({_UNITS})\b")
# Every way this module can have said a duration, so a rewrite starts from one canonical form
# and applying it twice gives the same text rather than drifting further each run.
_DURATION_VARIANTS = (
    re.compile(rf"\bfor the past (\d+) ({_UNITS})\b"),
    re.compile(rf"\bover the last (\d+) ({_UNITS})\b"),
    re.compile(rf"\bfor (\d+) ({_UNITS}) now\b"),
)
_SINGULAR_VARIANTS = (
    re.compile(rf"\bfor the past ({_UNITS})\b"),
    re.compile(rf"\bover the last ({_UNITS})\b"),
    re.compile(rf"\bfor a ({_UNITS}) now\b"),
)


def canonical_history(text: str) -> str:
    """The history as the template first wrote it, whatever variant it is in now.

    Args:
        text: The history as currently written.

    Returns:
        The canonical form, which is what two charts are compared on.
    """
    direct = _DIRECT_OPENER.match(text)
    if direct:
        text = text[:direct.start()] + f"{direct.group('name')} presents with" + text[direct.end():]
    text = _REPORTING_OPENER.sub("who reports", text, count=1)
    for pattern in _DURATION_VARIANTS:
        text = pattern.sub(r"for \1 \2", text, count=1)
    for pattern in _SINGULAR_VARIANTS:
        text = pattern.sub(r"for 1 \1", text, count=1)
    return _sorted_negatives(text)


def _sorted_negatives(text: str) -> str:
    """The pertinent negatives in one fixed order, whichever order they are written in."""
    def sort(match: re.Match) -> str:
        items = sorted(item.strip().lower() for item in re.split(r",\s*", match.group(1)))
        return ", ".join([items[0][0].upper() + items[0][1:]] + items[1:]) + "."

    return _NEGATIVES.sub(sort, text, count=1)


def _index(options: Sequence[str], axis: str, key: str) -> int:
    """A stable position in `options` for this encounter and axis."""
    digest = hashlib.sha256(f"{axis}|{key}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % len(options)


def _varied_opener(text: str, key: str) -> str:
    """The history with its opening verb moved off the template's default."""
    direct = _DIRECT_OPENER.match(text)
    if direct:
        frame = DIRECT_FRAMES[_index(DIRECT_FRAMES, "frame", key)]
        return text[:direct.start()] + frame.format(name=direct.group("name")) + text[direct.end():]
    if _REPORTING_OPENER.search(text):
        verb = REPORTING_VERBS[_index(REPORTING_VERBS, "verb", key)]
        return _REPORTING_OPENER.sub(verb, text, count=1)
    return text


def _varied_duration(text: str, key: str) -> str:
    """The history with its duration said a different way, and the same length."""
    def rephrase(match: re.Match) -> str:
        count, unit = match.group(1), match.group(2)
        singular = unit.rstrip("s")
        if count == "1":
            phrasings = (match.group(0), f"for the past {singular}", f"over the last {singular}",
                         f"for a {singular} now")
        else:
            phrasings = (match.group(0), f"for the past {count} {unit}", f"over the last {count} {unit}",
                         f"for {count} {unit} now")
        return phrasings[_index(phrasings, f"duration-{count}{unit}", key)]

    return _DURATION.sub(rephrase, text, count=1)


def _varied_negatives(text: str, key: str) -> str:
    """The history with its pertinent negatives listed in a different order."""
    def rotate(match: re.Match) -> str:
        items = sorted(item.strip().lower() for item in re.split(r",\s*", match.group(1)))
        if len(items) < 2:
            return match.group(0)
        step = _index(items, "negatives", key)
        rotated = items[step:] + items[:step]
        rotated = [item[0].upper() + item[1:] if index == 0 else item[0].lower() + item[1:]
                   for index, item in enumerate(rotated)]
        return ", ".join(rotated) + "."

    return _NEGATIVES.sub(rotate, text, count=1)


def varied_history(text: str, key: str) -> str:
    """One presenting history told in this patient's own words rather than the template's.

    Args:
        text: The subjective or course narrative as written.
        key: Identifies the encounter, so the rewrite is reproducible.

    Returns:
        The rewritten history, with every symptom, number and negative preserved.
    """
    canonical = canonical_history(text)
    return _varied_negatives(_varied_duration(_varied_opener(canonical, key), key), key)
