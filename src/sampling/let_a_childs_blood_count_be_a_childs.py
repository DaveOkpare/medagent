"""Draw every child's haemoglobin from a child's range rather than an adult's.

A hundred and twelve blood counts in thirty-nine children under twelve report a haemoglobin no
child of that age has, and seventy-seven of them report it as normal. A two-month-old admitted with pneumonia is charted at
15.8 grams per decilitre, a nine-week-old at a well-child visit at 15.7, a three-year-old with
status epilepticus at 16.4; each sits inside the band printed beside it, because the band printed
beside it is `11.5-16.5 g/dL`, which is an adult man's. A haemoglobin falls after birth to a
nadir of around eleven at two months and climbs slowly to an adult range in adolescence, so a
figure drawn from the top of an adult band is the one measurement in the panel that says the
record was assembled rather than measured.

The figure is what moves, not the band. The flag on seventy-seven of these is already `false` --
the record's claim is that this child's blood count is normal -- and a figure inside the child's
own normal range makes exactly that claim, while a band restated to the child's range would turn
thirty-three well children into polycythaemic ones. The other thirty-five are flagged, and are
the same template read the other way: PT000137 is charted at 18.6 grams per decilitre on five
consecutive days of a urosepsis admission, PT000262 at 18.3 on five, PT000292 at 18.6 on four,
and not one of those notes says a word about a raised haemoglobin, a haemoconcentration or a
venesection. A finding no note makes and no five consecutive draws vary is the template, so those
move too and the flags follow them. The generic band is also what the corpus
judges eight thousand other haemoglobins against, and a child's figure inside their own range is
inside the generic band too, so nothing is left contradicting.

The series moves, not the draw. A stay reports a haemoglobin at admission, at each monitoring
round and before discharge, and the shape of that series is a clinical statement: PT000021's
septic arthritis falls 15.5, 15.5, 14, 11.5, 11.5 through five days, and moving only the two
figures above the child's range would leave it rising again in the middle. So each stay is
redrawn whole, keeping its direction and keeping any draw the record already placed inside the
child's range -- and three records settle their own figure, because their notes quote one the
panel does not: EV000187's note reads a haemoglobin of 13.1 where the panel says 16, PT000326's
reads 12.3, and PT000252's reads 13.9, which is the one draw of that stay this pass leaves alone.

The red cells follow. A haematocrit is the haemoglobin over the cell haemoglobin concentration and
a red cell count is the haematocrit over the cell volume, so a haemoglobin that moves alone leaves
a panel that cannot have come off one sample. The arithmetic, the precision and the restatement
belong to `draw_the_blood_count_from_its_parts`, which owns this panel, and the size and
concentration it redraws are the ones already recorded: every one of these counts reproduces
itself exactly under that pass, so only the three figures derived from the haemoglobin move with
it.

Five notes quote a haemoglobin this pass moves, and each is restated with its own label beside it
-- `Haemoglobin 16.0 g/dL`, `Hb 15.4 g/dL` -- rather than by the figure alone, which in these
records would also find a weight of 16 kilograms, a 15-centimetre resection and a dose of 160
milligrams.

Twenty-two of these panels judge a derived line against an adult's range, and a child's
haemoglobin divided by the cell volume those same panels report lands below it: a red cell count
of 3.7 against 4.0-5.5, a haematocrit of 34.4 against 36-46. Those ranges are brought to the
child's, from the record's own paediatric bands where it has them and otherwise from the
published interval for that age, so that no line of a redrawn count is left flagged against a
range that was never a child's. The flags themselves are nobody's work here:
`let_each_result_be_flagged_by_its_own_range` reads each value against the range printed beside
it, and running it after this pass settles seventy-nine haematocrits and red cell counts that
were already flagged abnormal beside a haemoglobin called normal.

Four draws end up with a red cell count their printed range calls low, because they carry a cell
volume of 96 to 98 femtolitres that the same panels already flag: a haemoglobin of 12.9 over a
concentration of 37 is a haematocrit of 34.9, and 34.9 over a volume of 97 is 3.6. The panel is
coherent -- large cells, fewer of them, a normal haemoglobin -- and contriving a haemoglobin of
14.4 to raise the count would break a falling series to hide the cell volume behind it.

One thing this pass measures and leaves: the cell volume. Twenty of these children carry a mean
cell volume of 88 to 98 femtolitres against a paediatric band of 70-86 printed on the same panel,
which is the same adult template leaking into the same records, and it is already flagged.
`draw_the_blood_count_from_its_parts` owns that figure and places it inside the rung the count
stands in, so moving it means moving a child out of the normocytic rung the corpus reads as
normal, and that is a repair with its own argument to make.

What is left alone is the other direction. Twenty-six readings in twenty children are called low
by a band whose floor stands a tenth to half a gram above the floor this pass would read for that
age -- 11.4 against 11.5 in a four-year-old, 11.8 against 12.0 in an eight-year-old. Published
paediatric reference intervals differ from each other by more than that, the flag agrees with the
band printed beside it, and calling a four-year-old at 11.4 mildly anaemic is a reading a
clinician makes. Nothing there is a fault.

Usage:
    python src/sampling/let_a_childs_blood_count_be_a_childs.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import outside_range
from sampling.draw_the_blood_count_from_its_parts import (
    the_line_restated, the_lines_of, the_red_cells_redrawn)
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# The narrow no-break space this corpus writes between a figure and its unit.
BESIDE = " "


class AsTheCountIsRedrawn(NamedTuple):
    """One stay's haemoglobin series, as a child's.

    The panels are named by their position in the visit's own lab results, because a stay draws
    the same panel several times under the same name and it is the order of the draws that carries
    the trend. A figure of `None` leaves that draw where the record already placed it.
    """

    mrn: str
    at: int
    series: Tuple[Tuple[int, Optional[float]], ...]
    because: str


class AsTheBandIsAChilds(NamedTuple):
    """One derived line of a redrawn count whose range is an adult's, and the child's range."""

    mrn: str
    at: int
    panel: int
    measures: str
    was: str
    instead: str


class AsTheNoteIsRestated(NamedTuple):
    """One sentence quoting a haemoglobin this pass moved, with the label it is quoted under."""

    mrn: str
    at: int
    was: str
    instead: str


AS_THE_COUNT_IS_REDRAWN: Dict[str, Tuple[AsTheCountIsRedrawn, ...]] = {
    "train": (
        AsTheCountIsRedrawn("PT000015", 2, ((0, 13.0),),
                            "a five-year-old screened for anaemia, and found not to have it"),
        AsTheCountIsRedrawn("PT000019", 4, ((0, 11.6),),
                            "an eight-week-old at the physiological nadir"),
        AsTheCountIsRedrawn("PT000021", 13,
                            ((0, 13.2), (5, 13.0), (10, 12.0), (13, None), (16, None)),
                            "a falling course through septic arthritis, kept falling"),
        AsTheCountIsRedrawn("PT000064", 4, ((0, 11.6),),
                            "a nine-week-old at a well-child screen"),
        AsTheCountIsRedrawn("PT000137", 1,
                            ((2, 13.8), (3, 13.6), (4, 13.4), (5, 13.2), (6, 13.0)),
                            "a paraplegic child's urosepsis, five daily counts of one figure"),
        AsTheCountIsRedrawn("PT000137", 4,
                            ((9, 13.5), (10, 13.3), (11, 13.1), (12, 12.9), (13, 12.8)),
                            "the same child's second urosepsis admission"),
        AsTheCountIsRedrawn("PT000160", 3, ((0, 13.0), (1, None), (2, 13.0)),
                            "a toddler's pertussis admission, around the draw already in range"),
        AsTheCountIsRedrawn("PT000160", 6, ((1, 12.1),), "a fifteen-month-old screened as well"),
        AsTheCountIsRedrawn("PT000170", 2, ((0, 14.0), (1, 12.2)),
                            "before and after an ileocaecal resection"),
        AsTheCountIsRedrawn("PT000189", 5, ((2, 12.4),), "a ten-month-old's febrile seizure"),
        AsTheCountIsRedrawn("PT000189", 15, ((0, 12.0),),
                            "low in range at the presentation of a Wilms tumour"),
        AsTheCountIsRedrawn("PT000207", 1, ((1, 11.8),), "a four-year-old's sepsis on arrival"),
        AsTheCountIsRedrawn("PT000207", 2, ((1, 12.6),),
                            "a count the note reads as not suggesting anaemia"),
        AsTheCountIsRedrawn("PT000208", 8, ((1, 13.6), (2, 13.0), (3, 13.0)),
                            "falling through a viral haemorrhagic fever"),
        AsTheCountIsRedrawn("PT000236", 4, ((1, 11.9),), "a six-month-old's developmental screen"),
        AsTheCountIsRedrawn("PT000247", 3, ((1, 13.7),),
                            "high in range in a dehydrated child with dysentery"),
        AsTheCountIsRedrawn("PT000247", 5, ((0, 12.5),), "a well child after a viral illness"),
        AsTheCountIsRedrawn("PT000252", 10, ((2, None), (3, None), (4, 13.3), (5, None), (6, None)),
                            "the one draw of the stay that broke its own fall"),
        AsTheCountIsRedrawn("PT000262", 1,
                            ((2, 13.4), (6, 13.2), (9, 13.0), (12, 12.8), (15, 12.7)),
                            "a five-year-old's urosepsis, five draws of one figure"),
        AsTheCountIsRedrawn("PT000262", 3,
                            ((2, 13.2), (3, 13.0), (4, 12.9), (5, 12.8), (6, 12.8)),
                            "the same child's second admission"),
        AsTheCountIsRedrawn("PT000275", 2, ((4, 13.0), (5, 13.0), (6, 13.0)),
                            "stable through a brucellar spondylodiscitis, as the note reads it"),
        AsTheCountIsRedrawn("PT000275", 3, ((0, 13.0),),
                            "before the reduction of an intussusception"),
        AsTheCountIsRedrawn("PT000292", 2, ((5, 14.3),),
                            "a haemoglobin that rose before discharge from a type 1 reaction"),
        AsTheCountIsRedrawn("PT000292", 5, ((0, 13.6),),
                            "the same child's influenza-like illness"),
        AsTheCountIsRedrawn("PT000292", 9,
                            ((14, 13.4), (15, 13.2), (16, 13.0), (17, 12.8), (18, 12.6)),
                            "a cirrhotic child, falling through five monitoring draws"),
        AsTheCountIsRedrawn("PT000305", 7, ((0, 12.9),), "a four-year-old's diphtheria"),
        AsTheCountIsRedrawn("PT000305", 9, ((0, 13.0), (1, 13.0)),
                            "a cellulitis admission and its response"),
        AsTheCountIsRedrawn("PT000305", 11, ((0, 13.0), (1, 12.7)),
                            "a second cellulitis admission"),
        AsTheCountIsRedrawn("PT000305", 13, ((0, 13.1),), "before the care of an open wound"),
        AsTheCountIsRedrawn("PT000320", 3, ((0, 12.0),), "a four-month-old with pertussis"),
        AsTheCountIsRedrawn("PT000326", 4,
                            ((1, 11.6), (2, 12.0), (3, 12.1), (4, None), (5, 12.3)),
                            "a nine-week-old's sepsis, recovering to the figure its note quotes"),
        AsTheCountIsRedrawn("PT000326", 5, ((0, 11.7),), "the same infant at three months, well"),
        AsTheCountIsRedrawn("PT000332", 1, ((2, 12.3),),
                            "a count the note reads as a normal haemoglobin"),
        AsTheCountIsRedrawn("PT000332", 3, ((2, 12.5),), "a three-year-old in status epilepticus"),
        AsTheCountIsRedrawn("PT000332", 8, ((11, 12.4), (12, 12.2)),
                            "a second status admission and its daily count"),
        AsTheCountIsRedrawn("PT000340", 5, ((2, 12.0),), "an eleven-month-old's febrile seizure"),
        AsTheCountIsRedrawn("PT000340", 7, ((0, 12.4),), "the same infant at a year, well"),
        AsTheCountIsRedrawn("PT000361", 7, ((0, 13.6), (1, 13.3), (2, 12.9)),
                            "a dehydrated child with pertussis, falling as she was rehydrated"),
        AsTheCountIsRedrawn("PT000361", 9, ((0, 13.0), (1, 13.0), (2, 12.8)),
                            "a second pertussis admission, mildly dehydrated"),
        AsTheCountIsRedrawn("PT000361", 10, ((1, 12.6),), "the same child screened as well"),
        AsTheCountIsRedrawn("PT000362", 1, ((2, 12.2),), "a two-year-old's epilepsy screen"),
        AsTheCountIsRedrawn("PT000362", 5, ((0, 13.3),),
                            "high in range in a child vomiting with an intussusception"),
        AsTheCountIsRedrawn("PT000362", 6, ((0, 13.1),), "a second intussusception"),
        AsTheCountIsRedrawn("PT000362", 14, ((6, 12.6), (7, 12.4)),
                            "a status admission and its daily count"),
        AsTheCountIsRedrawn("PT000362", 15, ((2, 12.0),),
                            "a four-year-old after an accidental overdose"),
        AsTheCountIsRedrawn("PT000362", 16, ((0, 13.0),), "the same child's otitis media"),
        AsTheCountIsRedrawn("PT000396", 1, ((1, 13.4),),
                            "an eleven-year-old with chronic pancreatitis"),
        AsTheCountIsRedrawn("PT000408", 2, ((0, 12.1),), "a two-year-old's influenza-like illness"),
        AsTheCountIsRedrawn("PT000408", 13, ((3, 13.0),),
                            "the one draw of a pyelonephritis stay above its own series"),
        AsTheCountIsRedrawn("PT000542", 1, ((2, 13.2),),
                            "a twelve-year-old's pyelonephritis with sepsis"),
        AsTheCountIsRedrawn("PT000552", 1,
                            ((0, 12.0), (1, 11.9), (2, 11.7), (3, 11.6), (4, 11.8)),
                            "a five-month-old's pneumonia through four monitoring draws"),
        AsTheCountIsRedrawn("PT000553", 1, ((0, 12.0),),
                            "a ten-month-old's community-acquired pneumonia"),
        AsTheCountIsRedrawn("PT000744", 1, ((0, 12.0),),
                            "a seventeen-month-old after a corrosive ingestion"),
        AsTheCountIsRedrawn("PT001215", 1, ((2, 12.0),), "a thirteen-month-old's febrile seizure"),
    ),
    "eval": (
        AsTheCountIsRedrawn("EV000034", 6,
                            ((2, 14.0), (3, 13.7), (4, 13.6), (5, 13.3), (6, None)),
                            "falling through a meningococcal meningitis to the draw already in range"),
        AsTheCountIsRedrawn("EV000086", 6, ((0, 12.8), (1, 12.6), (2, 12.7)),
                            "a one-year-old's intussusception"),
        AsTheCountIsRedrawn("EV000096", 1, ((10, 16.4), (11, 15.8)),
                            "a three-week-old haemoconcentrated by severe dehydration"),
        AsTheCountIsRedrawn("EV000187", 3, ((1, 12.0),),
                            "a seven-month-old climbing back from the nadir"),
        AsTheCountIsRedrawn("EV000187", 4, ((2, 13.0),), "the same infant a month later"),
        AsTheCountIsRedrawn("EV000187", 5, ((1, 13.0),), "the figure this visit's own note quotes"),
        AsTheCountIsRedrawn("EV000196", 1, ((1, 12.9),), "a one-year-old's febrile illness"),
        AsTheCountIsRedrawn("EV000210", 1, ((2, 14.2),), "a ten-year-old's epilepsy screen"),
        AsTheCountIsRedrawn("EV000214", 4, ((2, None), (6, 13.0), (7, 12.6)),
                            "after a saline bolus, from the baseline already in range"),
    ),
}


# A red cell count is the haematocrit over the cell volume, so a child's haemoglobin divided by an
# adult's cell volume gives a count below an adult's range -- and twenty-two of these panels print
# an adult's range beside it. Those ranges are brought to the child's, from the record's own
# paediatric bands where it has them (PT000019 prints `3.5-5.0 x10^12/L (infant 1-3 months)` and
# `30-40 %` for this very infant) and otherwise from the published interval for that age: 3.1-4.5
# at two to six months, 3.6-5.2 to two years, 3.7-5.3 to six, 4.0-5.2 to twelve.
AS_THE_BAND_IS_A_CHILDS: Dict[str, Tuple[AsTheBandIsAChilds, ...]] = {
    "train": (
        AsTheBandIsAChilds("PT000019", 4, 0, "Haematocrit", "45-65 %", "30-40 %"),
        AsTheBandIsAChilds("PT000021", 13, 10, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.6-5.2 x10^12/L"),
        AsTheBandIsAChilds("PT000189", 5, 2, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.6-5.2 x10^12/L"),
        AsTheBandIsAChilds("PT000207", 2, 1, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.7-5.3 x10^12/L"),
        AsTheBandIsAChilds("PT000305", 7, 0, "Red Blood Cell Count",
                           "4.5-5.5 x10^12/L", "3.7-5.3 x10^12/L"),
        AsTheBandIsAChilds("PT000305", 9, 0, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.7-5.3 x10^12/L"),
        AsTheBandIsAChilds("PT000305", 11, 1, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.7-5.3 x10^12/L"),
        AsTheBandIsAChilds("PT000305", 13, 0, "Red Blood Cell Count",
                           "4.5-5.5 x10^12/L (age 5)", "3.7-5.3 x10^12/L (age 5)"),
        AsTheBandIsAChilds("PT000326", 4, 1, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.5-5.0 x10^12/L"),
        AsTheBandIsAChilds("PT000332", 3, 2, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.7-5.3 x10^12/L"),
        AsTheBandIsAChilds("PT000340", 7, 0, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.6-5.2 x10^12/L"),
        AsTheBandIsAChilds("PT000396", 1, 1, "Red Blood Cell Count",
                           "4.5-5.9 x10^12/L", "4.0-5.2 x10^12/L"),
        AsTheBandIsAChilds("PT000408", 2, 0, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.7-5.3 x10^12/L"),
        AsTheBandIsAChilds("PT000542", 1, 2, "Red Blood Cell Count",
                           "4.2-5.4 x10^12/L", "4.0-5.2 x10^12/L"),
        AsTheBandIsAChilds("PT000552", 1, 0, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.1-4.5 x10^12/L"),
        AsTheBandIsAChilds("PT000552", 1, 1, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.1-4.5 x10^12/L"),
        AsTheBandIsAChilds("PT000552", 1, 2, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.1-4.5 x10^12/L"),
        AsTheBandIsAChilds("PT000552", 1, 3, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.1-4.5 x10^12/L"),
        AsTheBandIsAChilds("PT000744", 1, 0, "Haematocrit", "36-46 %", "33-39 %"),
    ),
    "eval": (
        AsTheBandIsAChilds("EV000187", 3, 1, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.6-5.2 x10^12/L"),
        AsTheBandIsAChilds("EV000187", 4, 2, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.6-5.2 x10^12/L"),
        AsTheBandIsAChilds("EV000214", 4, 7, "Red Blood Cell Count",
                           "4.0-5.5 x10^12/L", "3.6-5.2 x10^12/L"),
    ),
}


# Every note or timeline sentence quoting a haemoglobin this pass moves. Quoted with its label,
# because the figure alone also names a weight, a resection and a dose in these same records.
AS_THE_NOTE_IS_RESTATED: Dict[str, Tuple[AsTheNoteIsRestated, ...]] = {
    "train": (
        AsTheNoteIsRestated("PT000275", 3, f"Haemoglobin 16.0{BESIDE}g/dL",
                            f"Haemoglobin 13{BESIDE}g/dL"),
        AsTheNoteIsRestated("PT000275", 3, "haemoglobin 16.0 g/dL", "haemoglobin 13 g/dL"),
        AsTheNoteIsRestated("PT000332", 3, f"Hb 15.4{BESIDE}g/dL", f"Hb 12.5{BESIDE}g/dL"),
        AsTheNoteIsRestated("PT000340", 5, "Haemoglobin 16.0 g/dL", "Haemoglobin 12 g/dL"),
        AsTheNoteIsRestated("PT000553", 1, f"Hb 14.9{BESIDE}g/dL", f"Hb 12.0{BESIDE}g/dL"),
    ),
    "eval": (
        AsTheNoteIsRestated("EV000187", 5, f"haemoglobin 13.1{BESIDE}g/dL",
                            f"haemoglobin 13{BESIDE}g/dL"),
    ),
}


def the_visit_at(events: List[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_entry_at(timeline: List[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One entry of a record's timeline, found by the event index it numbers itself with."""
    return next((entry for entry in timeline if entry.get("event_index") == at), None)


def the_count_redrawn(event: Dict[str, Any], mrn: str, at: int,
                      series: Tuple[Tuple[int, Optional[float]], ...]) -> int:
    """Put one stay's haemoglobin series into its panels, with the red cells that follow.

    Args:
        event: The visit, rewritten in place.
        mrn: The record, read for the seed the red cells are drawn from.
        at: The visit's event index, read for the same seed.
        series: Each panel's position in this visit and the haemoglobin it should hold.

    Returns:
        How many panels were redrawn.

    Raises:
        ValueError: If a named position holds no blood count with a haemoglobin.
    """
    panels = event.get("lab_results") or []
    redrawn = 0
    for position, figure in series:
        if figure is None:
            continue
        if position >= len(panels):
            msg = f"No panel {position} of {mrn} visit {at}"
            raise ValueError(msg)
        lines = the_lines_of(panels[position].get("metrics") or [])
        if "haemoglobin" not in lines:
            msg = f"No haemoglobin in panel {position} of {mrn} visit {at}"
            raise ValueError(msg)
        if the_line_restated(lines["haemoglobin"], figure) is None:
            continue
        metrics = panels[position].get("metrics") or []
        the_red_cells_redrawn(the_lines_of(metrics), f"{mrn}:{at}:{position}")
        if outside_range(lines["haemoglobin"].metric.get("observed_value"),
                         lines["haemoglobin"].metric.get("reference_range")):
            msg = (f"{mrn} visit {at} panel {position}: a haemoglobin of {figure} falls outside "
                   f"{lines['haemoglobin'].metric.get('reference_range')!r}")
            raise ValueError(msg)
        redrawn += 1
    return redrawn


def the_band_brought_to_the_child(event: Dict[str, Any], row: AsTheBandIsAChilds) -> bool:
    """Write a child's range over an adult's on one derived line, in place.

    Args:
        event: The visit holding the panel, rewritten in place.
        row: The line and the two ranges.

    Returns:
        Whether the range was written, which is `False` once it already reads the child's.

    Raises:
        ValueError: If the panel holds no such line, or it reads neither range.
    """
    panels = event.get("lab_results") or []
    if row.panel >= len(panels):
        msg = f"No panel {row.panel} of {row.mrn} visit {row.at}"
        raise ValueError(msg)
    for metric in panels[row.panel].get("metrics") or []:
        if str(metric.get("name") or "").strip() != row.measures:
            continue
        written = str(metric.get("reference_range") or "")
        if written == row.instead:
            return False
        if written != row.was:
            msg = (f"{row.mrn} visit {row.at} panel {row.panel} judges its {row.measures} "
                   f"against {written!r}, not {row.was!r}")
            raise ValueError(msg)
        metric["reference_range"] = row.instead
        return True
    msg = f"No {row.measures} in panel {row.panel} of {row.mrn} visit {row.at}"
    raise ValueError(msg)


def the_prose_restated(event: Dict[str, Any], entry: Optional[Dict[str, Any]],
                       row: AsTheNoteIsRestated) -> int:
    """Restate one quotation of a moved haemoglobin wherever the visit makes it.

    Args:
        event: The visit, whose note is rewritten in place.
        entry: The visit's timeline entry, rewritten in place, or `None` where it has none.
        row: The quotation and what it should now read.

    Returns:
        How many fields were restated.
    """
    restated = 0
    for holder in (((event.get("note") or {}).get("note") or {}), entry or {}):
        for field, written in list(holder.items()):
            if not isinstance(written, str) or row.was not in written:
                continue
            holder[field] = the_passage_settled(written, row.was, row.instead)
            restated += 1
    return restated


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Redraw one cohort's children's counts, counting the panels and the quotations."""
    seeds_file, chart_file = COHORT_FILES[cohort]
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    by_record = {patient["mrn_no"]: patient for patient in seeds}
    counts: Dict[str, int] = {}
    for row in AS_THE_COUNT_IS_REDRAWN[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if the_count_redrawn(event, row.mrn, row.at, row.series):
            counts[row.because] = counts.get(row.because, 0) + 1
    for row in AS_THE_BAND_IS_A_CHILDS[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if the_band_brought_to_the_child(event, row):
            counts["a derived line judged against a child's range"] = counts.get(
                "a derived line judged against a child's range", 0) + 1
    for row in AS_THE_NOTE_IS_RESTATED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        patient = by_record.get(row.mrn)
        if event is None or patient is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        entry = the_entry_at(patient.get("expected_event_timeline") or [], row.at)
        if the_prose_restated(event, entry, row):
            counts["a sentence quoting a haemoglobin that moved"] = counts.get(
                "a sentence quoting a haemoglobin that moved", 0) + 1
    if not dry_run:
        write(DATA_DIR / chart_file, chart)
        write(DATA_DIR / seeds_file, seeds)
    return counts


def main() -> None:
    """Draw every child's haemoglobin from a child's range rather than an adult's."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run)
                      for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
