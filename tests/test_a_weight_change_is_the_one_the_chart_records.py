"""A stated weight change answers to the comparator its own sentence names.

Sixty-two passages in the corpus state a weight change. Most are a diuresis tracked inside one
admission, where the comparator is the admission weight in the visit's own vitals, and a few are a
dialysis session's own swing -- neither is a visit-to-visit claim, and neither is in scope here.
What is in scope is a sentence that says what it is comparing against: the previous visit, or an
earlier weight written out as a figure. Those two are decidable, and thirty-six of them were wrong.

A baseline cited by a record's own first visit is not in scope either. Six notes open on a weight
from months before their chart does -- "up from 84.0 kg 9 months ago", with the body mass index that
weight gave -- and a record cannot refute what it never held.

The tolerance is proportional rather than flat, because a patient reporting "about 2 kg" and a
clinician writing "2.2 kg" are not making the same claim. What no tolerance covers is a reversed
direction, which is why `down from` is checked on its own.
"""

import json
import pathlib
import re

import pytest

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"main": "emr.json", "eval": "emr_eval.json"}
IN_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
A_FIGURE = r"(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)"
BETWEEN_A_FIGURE_AND_ITS_UNIT = "[   ]*"
# The unit on its own, never the one a body mass index is written in.
IN_KILOGRAMS = rf"{BETWEEN_A_FIGURE_AND_ITS_UNIT}(?:kilograms?|kg)\b(?!/)"
# A change whose comparator is the sentence's own: the visit before this one.
AGAINST_THE_PREVIOUS_VISIT = re.compile(
    rf"\b(loss|gain|increase|decrease|lost|gained|risen|put on)\b[^.;]{{0,60}}?{A_FIGURE}"
    rf"{IN_KILOGRAMS}[^.;]{{0,40}}?since (?:the |his |her )?(?:previous|last) visit", re.I)
# An earlier weight written out as a figure, which the chart either holds or does not.
AN_EARLIER_WEIGHT = re.compile(
    rf"\b(?:down|up) from{BETWEEN_A_FIGURE_AND_ITS_UNIT}{A_FIGURE}{IN_KILOGRAMS}"
    rf"|previous recorded weight{BETWEEN_A_FIGURE_AND_ITS_UNIT}{A_FIGURE}{IN_KILOGRAMS}", re.I)
A_FALL_FROM_A_FIGURE = re.compile(rf"\b(\d+(?:\.\d+)?){BETWEEN_A_FIGURE_AND_ITS_UNIT}kg\b(?!/)"
                                  rf"[^.;]{{0,12}}?\(?down from{BETWEEN_A_FIGURE_AND_ITS_UNIT}"
                                  rf"(\d+(?:\.\d+)?){BETWEEN_A_FIGURE_AND_ITS_UNIT}kg", re.I)
FALLING = ("loss", "decrease", "lost")
# A quarter of the claim, and never less than a kilogram and a half: an estimate may be loose.
HOW_FAR_A_CLAIM_MAY_BE = 0.25
AT_LEAST = 1.5
# How near a named earlier weight must come to one the chart holds to count as that weight.
WHAT_ROUNDING_COSTS = 0.6


@pytest.fixture(scope="module")
def charts():
    """Every cohort's charts, keyed by cohort."""
    return {cohort: json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
            for cohort, name in CHART_FILES.items()}


def figure(said):
    """One weight as written, whether in digits or in words."""
    return float(IN_WORDS.get(said.lower(), said))


def the_weights_of(visits):
    """Every weight a chart records, in the order its visits do."""
    return [(visit.get("vitals") or {}).get("weight_kg") for visit in visits]


def the_passages_of(visit):
    """Every written field of a visit's note, with the key it sits under."""
    for field, written in ((visit.get("note") or {}).get("note") or {}).items():
        if isinstance(written, str):
            yield field, written


def where(mrn, visit, field):
    """One passage's address, for a failure to name."""
    return f"{mrn} visit {(visit.get('metadata') or {}).get('event_index')} .{field}"


def a_change_claimed_against_the_previous_visit(charts):
    """Every claim of a change since the previous visit that the chart does not record."""
    for cohort, patients in charts.items():
        for mrn, visits in patients.items():
            weights = the_weights_of(visits)
            for position, visit in enumerate(visits):
                now = weights[position]
                before = next((one for one in reversed(weights[:position]) if one), None)
                if now is None or before is None:
                    continue
                for field, written in the_passages_of(visit):
                    for found in AGAINST_THE_PREVIOUS_VISIT.finditer(written):
                        direction, said = found.group(1), found.group(2)
                        claimed = figure(said)
                        wanted = -claimed if direction.lower() in FALLING else claimed
                        allowed = max(AT_LEAST, claimed * HOW_FAR_A_CLAIM_MAY_BE)
                        if abs((now - before) - wanted) > allowed:
                            yield (f"{where(mrn, visit, field)} claims {found.group(0)!r} "
                                   f"where the chart records {before} -> {now} [{cohort}]")


def an_earlier_weight_the_chart_never_held(charts):
    """Every earlier weight a note writes out that its own chart does not hold."""
    for cohort, patients in charts.items():
        for mrn, visits in patients.items():
            held = [one for one in the_weights_of(visits) if one]
            # The first visit's baseline predates the record, which cannot refute it: six notes
            # cite a weight from months before their chart opens, with the index it gave.
            for visit in visits[1:]:
                for field, written in the_passages_of(visit):
                    for found in AN_EARLIER_WEIGHT.finditer(written):
                        said = figure(next(one for one in found.groups() if one))
                        if not any(abs(said - one) <= WHAT_ROUNDING_COSTS for one in held):
                            yield (f"{where(mrn, visit, field)} names {found.group(0)!r}, "
                                   f"a weight its chart never held [{cohort}]")


def a_fall_to_a_heavier_weight(charts):
    """Every passage reporting a weight as down from a figure below it."""
    for cohort, patients in charts.items():
        for mrn, visits in patients.items():
            for visit in visits:
                for field, written in the_passages_of(visit):
                    for found in A_FALL_FROM_A_FIGURE.finditer(written):
                        now, before = float(found.group(1)), float(found.group(2))
                        if now >= before:
                            yield (f"{where(mrn, visit, field)} reports {found.group(0)!r}, "
                                   f"which is a rise [{cohort}]")


def test_a_change_since_the_previous_visit_is_the_one_the_chart_records(charts):
    """A note comparing against the previous visit states the difference the chart holds."""
    adrift = sorted(a_change_claimed_against_the_previous_visit(charts))
    assert not adrift, "\n".join(adrift)


def test_an_earlier_weight_a_note_names_is_one_its_chart_holds(charts):
    """A note writing an earlier weight out names a weight the chart recorded."""
    adrift = sorted(an_earlier_weight_the_chart_never_held(charts))
    assert not adrift, "\n".join(adrift)


def test_a_weight_reported_as_a_fall_is_below_the_figure_it_falls_from(charts):
    """No tolerance covers a reversed direction, so `down from` is read on its own."""
    adrift = sorted(a_fall_to_a_heavier_weight(charts))
    assert not adrift, "\n".join(adrift)
