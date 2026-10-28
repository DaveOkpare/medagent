"""Restate every reference range written in a unit its own result is not written in.

Two hundred and twenty-six results are judged against a range that speaks another unit. A
haemoglobin of 14 g/dL sits beside a range of 110-150 g/L; a child's creatinine of 0.3 mg/dL beside
16-40 umol/L; a haematocrit of 32 % beside 0.40-0.50 L/L. Each pair is two correct statements of
one band in two different units, and `outside_range` reads them as two numbers on one scale,
because that is all a number and a band are once the units are off the page. So a hundred and
fifty-one of them carry a flag the band denies: a normal child's creatinine of 27 micromoles called
raised, a normal haemoglobin of 14 g/dL called abnormal.

The result is the side that stays. Its figure is what the note quotes -- "renal function remained
stable (creatinine 0.81 mg/dL)", "creatinine fell to 0.24 mg/dL", "electrolytes and creatinine
normalised (creatinine 0.65 mg/dL)" -- while not one note in either cohort quotes a band in grams
per litre, micromoles per litre or litres per litre. Moving the figure would leave those sentences
contradicting the panel they read from; moving the band changes nothing anybody wrote down.

Which side moved is the record's own to say, and it says it by arithmetic. A creatinine of 0.3
micromoles per litre, a haemoglobin of 18 grams per litre and a haematocrit of 32 litres per litre
are not low results and not high ones; they are not results. So where the figure can only be read
in the unit it carries, the range is restated in that unit and the flag recomputed from it. Where
both readings are of a result a patient can return, nothing is touched: a urea of 5 beside a range
of 2-6.5 mmol/L is 5 mmol/L or it is 5 mg/dL, both are ordinary, and that is a different repair
with the patient's other panels to read first.

Fifty-seven more are judged against a range that names the result's own unit and still does not
share its scale: a haematocrit of 48.9 beside a band of 0.40-0.50, both of them saying litres per
litre, or 39.8 beside 0.40-0.52 with both saying per cent. There is no unit to convert between
here, because the two sides agree about the unit and disagree about the figure: one of them is a
fraction and the other a percentage. The same arithmetic settles it, because a band of 0.40-0.50
is a band no patient's haematocrit falls in and 40-50 is the band every other blood count in the
corpus is read against. So the band is brought onto the result's scale, the unit is written as
that scale's -- a figure of 48.9 is per cent whatever is printed beside it -- and the flag is
recomputed, which nineteen of them lose: a haematocrit of 48.9 per cent against 40-50 per cent is
an ordinary blood count, and not one of those nineteen notes says otherwise.

Usage:
    python src/sampling/let_a_range_be_written_in_the_unit_its_result_is.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import BAND, NUMBER, outside_range, reading

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}


class AsTheBandConverts(NamedTuple):
    """How one analyte's range reads in the unit its result is written in.

    A millimole of creatinine weighs what creatinine weighs, so restating micromoles per litre as
    milligrams per decilitre is that analyte's arithmetic and no other's. A gram per litre and a
    litre per litre carry no such weight and convert for anything measured in them.
    """

    written_in: str
    read_in: str
    by: float
    to_places: int


# A creatinine weighs 113.12 daltons, so a micromole of it in a litre is 0.0113 milligrams in a
# decilitre; a decilitre is a tenth of a litre; and a fraction is a percentage a hundred times over.
THE_BANDS_THAT_CONVERT: Tuple[AsTheBandConverts, ...] = (
    AsTheBandConverts("umol/L", "mg/dL", 1 / 88.4, 2),
    AsTheBandConverts("g/L", "g/dL", 0.1, 1),
    AsTheBandConverts("L/L", "%", 100.0, 0),
)

# What a living patient's result can be, in the unit the result is written in. These are not
# reference ranges and nothing is flagged against them: they are the span outside which a figure is
# not a measurement at all, which is how this pass knows which of the two units the figure is in.
A_RESULT_A_PATIENT_CAN_RETURN: Dict[str, Tuple[float, float]] = {
    "creatinine": (0.1, 25.0),
    "haemoglobin": (2.0, 25.0),
    "haematocrit": (6.0, 75.0),
}

# The analyte a result measures, under the several spellings the corpus writes it in. A mean cell
# haemoglobin and its concentration are measures of a cell, not of the blood, and are left out, as
# is a glycated haemoglobin, which is a percentage of one. A packed cell volume answers to its
# initials as often as a haemoglobin does.
THE_ANALYTE_NAMED: Dict[str, str] = {
    "creatinine": "creatinine",
    "serum creatinine": "creatinine",
    "creatinine (serum)": "creatinine",
    "creatinine (mg/dl)": "creatinine",
    "haemoglobin": "haemoglobin",
    "hemoglobin": "haemoglobin",
    "hb": "haemoglobin",
    "haemoglobin (hb)": "haemoglobin",
    "hemoglobin (hb)": "haemoglobin",
    "hemoglobin (g/dl)": "haemoglobin",
    "haematocrit": "haematocrit",
    "hematocrit": "haematocrit",
    "hct": "haematocrit",
    "haematocrit (hct)": "haematocrit",
    "hematocrit (hct)": "haematocrit",
}


def the_analyte_of(metric: Dict[str, Any]) -> Optional[str]:
    """The analyte a result measures, or `None` when this pass has no arithmetic for it.

    Args:
        metric: One reading, as recorded.

    Returns:
        The analyte's name, under one spelling.
    """
    return THE_ANALYTE_NAMED.get(str(metric.get("name") or "").strip().lower())


def the_unit_the_result_carries(metric: Dict[str, Any]) -> str:
    """The unit written on a result, read from after its figure as the figure is written.

    Read from after the figure itself rather than after a number formatted again: a creatinine
    recorded as `0.30 mg/dL` keeps its trailing zero, and the space before the unit is sometimes
    the narrow no-break one this corpus writes between every figure and its unit.
    """
    written = str(metric.get("observed_value") or "")
    found = NUMBER.search(written)
    return "" if found is None else written[found.end():].strip()


def the_unit_the_range_carries(metric: Dict[str, Any]) -> str:
    """The unit written on a range, read from after both of its limits."""
    written = str(metric.get("reference_range") or "")
    found = BAND.match(written)
    return "" if found is None else written[found.end():].strip()


def _is_a_result_a_patient_can_return(figure: float, analyte: str) -> bool:
    """Whether a figure, read in the result's own unit, is a measurement at all."""
    floor, ceiling = A_RESULT_A_PATIENT_CAN_RETURN[analyte]
    return floor <= figure <= ceiling


def the_conversion_the_record_settles(metric: Dict[str, Any]) -> Optional[AsTheBandConverts]:
    """How to restate this result's range, or `None` when the record does not settle it.

    The figure must be a measurement in the unit it carries and not one in the unit its range
    carries. Where both readings are measurements the record is ambiguous and is left alone.

    Args:
        metric: One reading, as recorded.

    Returns:
        The conversion to apply to the range's limits.
    """
    analyte = the_analyte_of(metric)
    if analyte is None:
        return None
    figure = reading(metric.get("observed_value"))
    if figure is None or BAND.match(str(metric.get("reference_range") or "")) is None:
        return None
    on_the_result = the_unit_the_result_carries(metric)
    on_the_range = the_unit_the_range_carries(metric)
    for conversion in THE_BANDS_THAT_CONVERT:
        if (on_the_range, on_the_result) != (conversion.written_in, conversion.read_in):
            continue
        read_as_the_range = figure * conversion.by
        if (_is_a_result_a_patient_can_return(figure, analyte)
                and not _is_a_result_a_patient_can_return(read_as_the_range, analyte)):
            return conversion
    return None


def the_scale_the_record_settles(metric: Dict[str, Any]) -> Optional[AsTheBandConverts]:
    """How to restate a range that names the result's own unit and not its scale.

    The two sides agree about the unit, so there is nothing to convert between; what disagrees is
    the scale their figures are on. The record settles that the same way, by arithmetic: the
    result must be a measurement as written and not one on the range's scale, the range's own
    limits must not be measurements as written, and the conversion must make limits of them.

    Both halves of the reading about the result are needed. A child's creatinine of 17 beside a
    band of 16-40, both in micromoles per litre, is a figure that reads as a result in either
    scale -- seventeen micromoles or 0.19 milligrams per decilitre -- and it sits inside its own
    band, so nothing about it is off the scale and it is left alone.

    Args:
        metric: One reading, as recorded.

    Returns:
        The conversion to apply to the range's limits, or `None` when the two share a scale.
    """
    analyte = the_analyte_of(metric)
    if analyte is None:
        return None
    figure = reading(metric.get("observed_value"))
    found = BAND.match(str(metric.get("reference_range") or ""))
    if figure is None or found is None:
        return None
    if the_unit_the_range_carries(metric) != the_unit_the_result_carries(metric):
        return None
    if not _is_a_result_a_patient_can_return(figure, analyte):
        return None
    limits = [reading(found.group(1)), reading(found.group(2))]
    for conversion in THE_BANDS_THAT_CONVERT:
        if _is_a_result_a_patient_can_return(figure * conversion.by, analyte):
            continue
        as_written = all(_is_a_result_a_patient_can_return(limit, analyte) for limit in limits)
        converted = all(_is_a_result_a_patient_can_return(limit * conversion.by, analyte)
                        for limit in limits)
        if converted and not as_written:
            return conversion
    return None


def the_result_restated(written_value: str, conversion: AsTheBandConverts) -> str:
    """One result, with its unit written as the scale its figure is on.

    The figure is untouched. A haematocrit of `48.9 L/L` is a percentage whatever is printed
    beside it, and saying so is what makes the band beside it readable.

    Args:
        written_value: The result as recorded, e.g. `'48.9 L/L'`.
        conversion: The arithmetic between the two scales.

    Returns:
        The result with its unit on the figure's own scale, e.g. `'48.9 %'`.
    """
    return written_value.replace(conversion.written_in, conversion.read_in, 1)


def the_band_restated(written_range: str, conversion: AsTheBandConverts) -> str:
    """One range, written in the unit its result is written in.

    Args:
        written_range: The range as recorded, e.g. `'16-40 umol/L'`.
        conversion: The arithmetic between the two units.

    Returns:
        The range restated, e.g. `'0.18-0.45 mg/dL'`.
    """
    found = BAND.match(written_range)
    if found is None:
        msg = f"Not a band: {written_range!r}"
        raise ValueError(msg)
    limits = (reading(found.group(1)) * conversion.by, reading(found.group(2)) * conversion.by)
    beside = written_range[found.end():].strip()
    said = beside.replace(conversion.written_in, conversion.read_in, 1)
    low, high = (f"{limit:.{conversion.to_places}f}" for limit in limits)
    return f"{low}-{high} {said}".strip()


def restated(metric: Dict[str, Any]) -> Optional[str]:
    """Write one result's range in the result's own unit, and the flag with it, in place.

    Args:
        metric: One reading, as recorded. Modified in place.

    Returns:
        A short word for what was put right, or `None` when nothing needed it.
    """
    conversion = the_conversion_the_record_settles(metric)
    off_the_scale = conversion is None and the_scale_the_record_settles(metric)
    if off_the_scale:
        conversion = off_the_scale
        metric["observed_value"] = the_result_restated(str(metric["observed_value"]), conversion)
    if conversion is None:
        return None
    metric["reference_range"] = the_band_restated(str(metric["reference_range"]), conversion)
    was = bool(metric.get("is_abnormal"))
    abnormal = outside_range(metric.get("observed_value"), metric.get("reference_range"))
    if abnormal is not None:
        metric["is_abnormal"] = abnormal
    if abnormal is not None and abnormal != was:
        return f"a {the_analyte_of(metric)} whose flag the band in its own unit denies"
    if off_the_scale:
        return f"a {the_analyte_of(metric)} band brought onto its result's scale"
    return f"a {the_analyte_of(metric)} range restated in {conversion.read_in}"


def _cohort(path: Path, dry_run: bool) -> Dict[str, int]:
    """Restate one cohort's ranges, counting what each repair put right."""
    emr = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for events in emr.values():
        for event in events:
            for panel in event.get("lab_results") or []:
                for metric in panel.get("metrics") or []:
                    what = restated(metric)
                    if what:
                        counts[what] = counts.get(what, 0) + 1
    if not dry_run:
        write(path, emr)
    return counts


def main() -> None:
    """Restate every range written in a unit its own result is not written in."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
