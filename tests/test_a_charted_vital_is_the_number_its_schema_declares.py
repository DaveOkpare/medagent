"""Every charted vital is stored as the kind of number `VitalSigns` declares it to be.

Pydantic coerces a string of digits to the integer it spells, so a chart storing "18" where
the schema says `int` validates and reads correctly through the model -- and then disagrees
with every reader that touches the stored JSON. One such reader shipped: the pass that moves
a shocked patient's breathing rate matches the arrival round by equality, so eight stays kept
a charted 18 beside a recorded 22 or 23 until this invariant was written.

The schema supplies the expected type, so this test cannot drift from it as fields are added.
"""

import json
import pathlib
from typing import get_args

import pytest

from schema.EMR import VitalSigns

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"main": "emr.json", "eval": "emr_eval.json"}
AS_THE_SCHEMA_DECLARES_THEM = {
    field: number
    for field, annotated in VitalSigns.model_fields.items()
    for number in (int, float)
    if number in get_args(annotated.annotation)
}
# An integer is a float as far as a reading is concerned, so a declared float accepts both.
ALSO_ACCEPTABLE = {float: (int, float), int: (int,)}


def the_charts(cohort: str) -> dict:
    """Read one cohort's records, keyed by MRN."""
    return json.loads((DATA_DIR / CHART_FILES[cohort]).read_text(encoding="utf-8"))


THE_VITALS_A_CHART_ALWAYS_RECORDS = {"PR", "RR", "Temp_celsius", "oxygen_saturation_pct"}


def test_the_schema_declares_a_number_for_the_vitals_this_pins():
    """The field list this test ranges over is the schema's, and it is not empty."""
    assert set(AS_THE_SCHEMA_DECLARES_THEM) >= THE_VITALS_A_CHART_ALWAYS_RECORDS


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_every_charted_vital_is_stored_as_a_number(cohort):
    """No observation round holds a numeric vital as a string."""
    stringly = [
        f"{mrn} e{event['metadata']['event_index']} day {taken.get('day')}"
        f" {taken.get('clock_time')} {field}={stored!r}"
        for mrn, series in the_charts(cohort).items()
        for event in series
        for taken in (event.get("observation_chart") or [])
        for field, declared in AS_THE_SCHEMA_DECLARES_THEM.items()
        if not isinstance(stored := (taken.get("vitals") or {}).get(field),
                          ALSO_ACCEPTABLE[declared] + (type(None),))
    ]
    assert not stringly, f"{len(stringly)} charted vitals are not numbers: {stringly[:5]}"


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_every_arrival_vital_is_stored_as_a_number(cohort):
    """The arrival observation answers to the same schema its chart rounds do."""
    stringly = [
        f"{mrn} e{event['metadata']['event_index']} {field}={stored!r}"
        for mrn, series in the_charts(cohort).items()
        for event in series
        for field, declared in AS_THE_SCHEMA_DECLARES_THEM.items()
        if not isinstance(stored := (event.get("vitals") or {}).get(field),
                          ALSO_ACCEPTABLE[declared] + (type(None),))
    ]
    assert not stringly, f"{len(stringly)} arrival vitals are not numbers: {stringly[:5]}"
