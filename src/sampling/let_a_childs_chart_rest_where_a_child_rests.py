"""Let a child's recovery chart rest where a child of that age rests.

A paediatric observation chart starts at a correctly raised reading and declines smoothly, and the
decline is modelled on an adult's resting rate, so the tail lands below anything a child of that
age can be. PT000019 is sixteen days old and his chart runs a pulse of 157 down to 86 and a
respiratory rate of 52 down to 24; a newborn resting at 86 and 24 is not a newborn.

Only readings a child of that age physiologically cannot have are moved. A floor is set from the
lower limit of a resting rate for each band -- a pulse of 100 and a rate of 30 under three months,
90 and 20 between one and three years, 60 and 14 between six and twelve -- and a chart is touched
only when one of its readings falls under it. That leaves alone the many low-normal readings a
corpus of ill children legitimately holds: a seven-year-old at a pulse of 68 and a teenager at 70
are both fine, and only three charts in the six-to-twelve band and one above it are touched at all.
Sixty-three charts are, almost all of them under six.

Where a chart is touched, the series is rescaled rather than clamped. The admission reading stays,
the shape of the decline stays, and the tail lands on the resting rate the corpus's own well
children of that age hold -- a pulse of 124 and a rate of 30 under three months, 101 and 22 between
one and three years -- read as the tenth percentile of its own Mild and Stable outpatient readings
and never below the physiological floor. PT000019's pulse becomes 157 down to 124 and his rate 52
down to 30, which is a newborn recovering.

A hundred and sixty-two sentences quote a reading that moved, in the notes and in the nursing
notes of the rows themselves, and each is substituted with it. Eight fields need the substitutions
made through a placeholder because one of them writes a figure another was looking for: PT000262's
narrative moves a pulse of 78 to 90 and of 88 to 96 while also moving 90 to 97 and 96 to 101.

One row is superseded and has been dropped. EV000034's visit 6 wrote the pulse of its daily notes
from 73 to 92, which put a resting figure beside the word "tachycardic"; on 2026-11-13 `48312b7`
read that word against the arrival reading its own clause names and wrote 110, the pulse the chart
holds at admission. Substituting the sentence again would undo that. The three rows of the same
visit's observations, which quote the resting end of the series rather than the arrival, stand.

Five visits carry no observation chart at all and a single resting rate under the floor: two
infants at a routine immunisation and a mild gastroenteritis breathing 22 and 24, a febrile infant
with a viral upper respiratory infection breathing 24, and two school-age children at an outpatient
clinic breathing 12. Each takes a resting rate for its age, the febrile infant a little above it at
34, and each states the figure in its own objective, which is substituted with it.

PT000362's visit 15 is left exactly as it is. Its respiratory rate of 8 belongs to an accidental
paediatric drug overdose graded life-threatening, and the note states it as a finding -- "RR 8
breaths/min" beside a pulse of 138 and a pressure of 80/50. That is respiratory depression, which
is the diagnosis and not a drift to lift.

What is not touched is the temperature or the saturation, whose floors a child shares with an
adult, or the early warning score, which is a severity index of the corpus's own and not computed
from the vitals.

Usage:
    python src/sampling/let_a_childs_chart_rest_where_a_child_rests.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
WHERE_THE_PULSE_IS = "PR"
WHERE_THE_RATE_IS = "RR"
# The lowest resting pulse and respiratory rate a child of each band can hold, and the resting
# reading the corpus's own well children of that band hold, which is where a recovery lands.
THE_FLOOR_OF_EACH_BAND = {"under 3 months": (100, 30), "3-12 months": (100, 25),
                          "1-3 years": (90, 20), "3-6 years": (80, 18),
                          "6-12 years": (60, 14), "12-18 years": (55, 11)}
WHERE_EACH_BAND_RESTS = {"under 3 months": (124, 30), "3-12 months": (116, 28),
                         "1-3 years": (101, 22), "3-6 years": (90, 22),
                         "6-12 years": (82, 16), "12-18 years": (78, 14)}


class AtTheRound(NamedTuple):
    """One vitals block of a visit and what its pulse and rate should read.

    The index counts the block at the head of the visit as nought and each charted round after it,
    so a reading is found where it sits rather than by its value. A chart holds the same figure at
    several rounds and a rescale can write a figure another round still holds, so a mapping by
    value would move a reading twice.
    """

    index: int
    pulse_was: Optional[float]
    pulse: Optional[int]
    rate_was: Optional[float]
    rate: Optional[int]


class AsTheTailRests(NamedTuple):
    """One chart whose decline ran past where a child of its patient's age rests."""

    mrn: str
    at: int
    band: str
    rounds: Tuple[AtTheRound, ...]


AS_THE_TAIL_RESTS: Dict[str, Tuple[AsTheTailRests, ...]] = {
    "train": (
        AsTheTailRests("PT000189", 2, "3-12 months", (
            AtTheRound(0, None, None, 22, 28),
        )),
        AsTheTailRests("PT000337", 2, "3-12 months", (
            AtTheRound(0, None, None, 24, 28),
        )),
        AsTheTailRests("PT000340", 1, "under 3 months", (
            AtTheRound(0, None, None, 24, 34),
        )),
        AsTheTailRests("PT000019", 1, "under 3 months", (
            AtTheRound(2, 140, 149, 48, 49),
            AtTheRound(3, 130, 144, 44, 46),
            AtTheRound(4, 125, 142, 40, 43),
            AtTheRound(5, 115, 137, 36, 39),
            AtTheRound(6, 110, 135, 34, 38),
            AtTheRound(7, 105, 133, 32, 36),
            AtTheRound(8, 100, 131, 30, 35),
            AtTheRound(9, 95, 128, 28, 33),
            AtTheRound(10, 92, 127, 26, 32),
            AtTheRound(11, 90, 126, 26, 32),
            AtTheRound(12, 88, 125, 25, 31),
            AtTheRound(13, 86, 124, 24, 30),
            AtTheRound(14, 86, 124, 24, 30),
        )),
        AsTheTailRests("PT000021", 13, "1-3 years", (
            AtTheRound(2, 120, 123, 30, 31),
            AtTheRound(3, 118, 122, 29, 30),
            AtTheRound(4, 115, 120, 28, 29),
            AtTheRound(5, 110, 118, 27, 28),
            AtTheRound(6, 105, 116, 25, 27),
            AtTheRound(7, 100, 114, 24, 26),
            AtTheRound(8, 95, 111, 22, 25),
            AtTheRound(9, 92, 110, 20, 23),
            AtTheRound(10, 90, 109, 20, 23),
            AtTheRound(11, 88, 108, 19, 23),
            AtTheRound(12, 85, 107, 19, 23),
            AtTheRound(13, 84, 106, 18, 22),
            AtTheRound(14, 80, 105, 18, 22),
            AtTheRound(15, 78, 104, 18, 22),
            AtTheRound(16, 76, 103, 18, 22),
            AtTheRound(17, 74, 102, 18, 22),
            AtTheRound(18, 72, 101, 18, 22),
        )),
        AsTheTailRests("PT000021", 16, "1-3 years", (
            AtTheRound(2, 130, 135, None, None),
            AtTheRound(3, 115, 124, None, None),
            AtTheRound(4, 110, 120, None, None),
            AtTheRound(5, 105, 117, None, None),
            AtTheRound(6, 100, 113, None, None),
            AtTheRound(7, 98, 111, None, None),
            AtTheRound(8, 96, 110, None, None),
            AtTheRound(9, 90, 105, None, None),
            AtTheRound(10, 88, 104, None, None),
            AtTheRound(11, 85, 102, None, None),
            AtTheRound(12, 84, 101, None, None),
        )),
        AsTheTailRests("PT000109", 9, "6-12 years", (
            AtTheRound(2, None, None, 32, 33),
            AtTheRound(3, None, None, 28, 29),
            AtTheRound(4, None, None, 24, 26),
            AtTheRound(5, None, None, 22, 24),
            AtTheRound(6, None, None, 20, 22),
            AtTheRound(7, None, None, 20, 22),
            AtTheRound(8, None, None, 18, 20),
            AtTheRound(9, None, None, 16, 19),
            AtTheRound(10, None, None, 15, 18),
            AtTheRound(11, None, None, 14, 17),
            AtTheRound(12, None, None, 14, 17),
            AtTheRound(13, None, None, 14, 17),
            AtTheRound(14, None, None, 13, 16),
        )),
        AsTheTailRests("PT000137", 5, "6-12 years", (
            AtTheRound(2, None, None, 18, 19),
            AtTheRound(3, None, None, 16, 18),
            AtTheRound(4, None, None, 16, 18),
            AtTheRound(5, None, None, 15, 18),
            AtTheRound(6, None, None, 15, 18),
            AtTheRound(7, None, None, 14, 17),
            AtTheRound(8, None, None, 14, 17),
            AtTheRound(9, None, None, 14, 17),
            AtTheRound(10, None, None, 13, 16),
            AtTheRound(11, None, None, 13, 16),
            AtTheRound(12, None, None, 13, 16),
            AtTheRound(13, None, None, 13, 16),
            AtTheRound(14, None, None, 13, 16),
            AtTheRound(15, None, None, 12, 16),
            AtTheRound(16, None, None, 12, 16),
            AtTheRound(17, None, None, 12, 16),
            AtTheRound(18, None, None, 12, 16),
        )),
        AsTheTailRests("PT000160", 3, "3-12 months", (
            AtTheRound(2, 130, 137, 40, 42),
            AtTheRound(3, 120, 132, 38, 40),
            AtTheRound(4, 115, 130, 36, 39),
            AtTheRound(5, 110, 128, 34, 38),
            AtTheRound(6, 105, 126, 32, 37),
            AtTheRound(7, 100, 123, 30, 35),
            AtTheRound(8, 98, 122, 28, 34),
            AtTheRound(9, 95, 121, 26, 33),
            AtTheRound(10, 92, 120, 24, 32),
            AtTheRound(11, 90, 119, 22, 30),
            AtTheRound(12, 88, 118, 20, 29),
            AtTheRound(13, 85, 116, 18, 28),
            AtTheRound(14, 84, 116, 18, 28),
        )),
        AsTheTailRests("PT000170", 2, "1-3 years", (
            AtTheRound(2, 110, 119, 28, 30),
            AtTheRound(3, 100, 114, 24, 27),
            AtTheRound(4, 95, 112, 22, 26),
            AtTheRound(5, 90, 110, 20, 25),
            AtTheRound(6, 85, 108, 18, 24),
            AtTheRound(7, 80, 106, 18, 24),
            AtTheRound(8, 78, 105, 16, 23),
            AtTheRound(9, 75, 104, 16, 23),
            AtTheRound(10, 72, 103, 15, 22),
            AtTheRound(11, 70, 102, 15, 22),
            AtTheRound(12, 68, 101, 15, 22),
        )),
        AsTheTailRests("PT000170", 3, "1-3 years", (
            AtTheRound(2, 122, 123, None, None),
            AtTheRound(3, 118, 121, None, None),
            AtTheRound(4, 110, 116, None, None),
            AtTheRound(5, 105, 113, None, None),
            AtTheRound(6, 100, 110, None, None),
            AtTheRound(7, 98, 109, None, None),
            AtTheRound(8, 96, 108, None, None),
            AtTheRound(9, 94, 107, None, None),
            AtTheRound(10, 92, 106, None, None),
            AtTheRound(11, 90, 105, None, None),
            AtTheRound(12, 88, 103, None, None),
            AtTheRound(13, 86, 102, None, None),
            AtTheRound(14, 84, 101, None, None),
        )),
        AsTheTailRests("PT000196", 6, "1-3 years", (
            AtTheRound(2, 145, 147, 30, 31),
            AtTheRound(3, 138, 142, 28, 29),
            AtTheRound(4, 130, 137, 26, 28),
            AtTheRound(5, 122, 131, 24, 27),
            AtTheRound(6, 115, 126, 22, 25),
            AtTheRound(7, 110, 122, 20, 24),
            AtTheRound(8, 105, 119, 20, 24),
            AtTheRound(9, 100, 115, 20, 24),
            AtTheRound(10, 95, 112, 18, 23),
            AtTheRound(11, 92, 110, 18, 23),
            AtTheRound(12, 90, 108, 18, 23),
            AtTheRound(13, 88, 107, 18, 23),
            AtTheRound(14, 86, 105, 18, 23),
            AtTheRound(15, 84, 104, 17, 22),
            AtTheRound(16, 82, 102, 17, 22),
            AtTheRound(17, 80, 101, 17, 22),
            AtTheRound(18, 80, 101, 17, 22),
        )),
        AsTheTailRests("PT000208", 9, "3-6 years", (
            AtTheRound(0, 100, 107, None, None),
            AtTheRound(1, 100, 107, None, None),
            AtTheRound(2, 110, 112, 22, 23),
            AtTheRound(3, None, None, 22, 23),
            AtTheRound(4, 108, 111, 21, 23),
            AtTheRound(5, 100, 107, 20, 23),
            AtTheRound(6, 96, 104, 20, 23),
            AtTheRound(7, 88, 100, 18, 22),
            AtTheRound(8, 84, 98, 18, 22),
            AtTheRound(9, 80, 96, 17, 22),
            AtTheRound(10, 78, 94, 16, 22),
            AtTheRound(11, 76, 93, 16, 22),
            AtTheRound(12, 74, 92, 15, 22),
            AtTheRound(13, 72, 91, 15, 22),
            AtTheRound(14, 70, 90, 15, 22),
        )),
        AsTheTailRests("PT000213", 4, "under 3 months", (
            AtTheRound(2, 135, 140, 42, 43),
            AtTheRound(3, 130, 139, 38, 40),
            AtTheRound(4, 125, 137, 36, 38),
            AtTheRound(5, 118, 135, 34, 37),
            AtTheRound(6, 112, 133, 32, 36),
            AtTheRound(7, 108, 132, 30, 34),
            AtTheRound(8, 105, 131, 28, 33),
            AtTheRound(9, 100, 129, 27, 32),
            AtTheRound(10, 96, 128, 26, 31),
            AtTheRound(11, 92, 127, 25, 31),
            AtTheRound(12, 88, 125, 24, 30),
            AtTheRound(13, 84, 124, 24, 30),
            AtTheRound(14, 84, 124, 24, 30),
        )),
        AsTheTailRests("PT000225", 3, "under 3 months", (
            AtTheRound(2, 150, 153, None, None),
            AtTheRound(3, 138, 147, None, None),
            AtTheRound(4, 130, 143, None, None),
            AtTheRound(5, 124, 140, None, None),
            AtTheRound(6, 118, 137, None, None),
            AtTheRound(7, 112, 134, None, None),
            AtTheRound(8, 108, 132, None, None),
            AtTheRound(9, 104, 130, None, None),
            AtTheRound(10, 100, 128, None, None),
            AtTheRound(11, 96, 126, None, None),
            AtTheRound(12, 94, 125, None, None),
            AtTheRound(13, 92, 124, None, None),
            AtTheRound(14, 92, 124, None, None),
        )),
        AsTheTailRests("PT000225", 4, "under 3 months", (
            AtTheRound(2, 130, 139, 38, 40),
            AtTheRound(3, 120, 136, 34, 38),
            AtTheRound(4, 115, 135, 32, 36),
            AtTheRound(5, 108, 132, 30, 35),
            AtTheRound(6, 100, 130, 28, 34),
            AtTheRound(7, 96, 129, 26, 33),
            AtTheRound(8, 94, 128, 25, 32),
            AtTheRound(9, 88, 126, 24, 31),
            AtTheRound(10, 86, 126, 24, 31),
            AtTheRound(11, 84, 125, 22, 30),
            AtTheRound(12, 82, 125, 22, 30),
            AtTheRound(13, 80, 124, 22, 30),
            AtTheRound(14, 80, 124, 22, 30),
        )),
        AsTheTailRests("PT000247", 12, "3-6 years", (
            AtTheRound(2, 92, 95, None, None),
            AtTheRound(3, 88, 94, None, None),
            AtTheRound(4, 85, 94, None, None),
            AtTheRound(5, 80, 93, None, None),
            AtTheRound(6, 78, 93, None, None),
            AtTheRound(7, 76, 92, None, None),
            AtTheRound(8, 74, 92, None, None),
            AtTheRound(9, 72, 92, None, None),
            AtTheRound(10, 70, 91, None, None),
            AtTheRound(11, 68, 91, None, None),
            AtTheRound(12, 66, 90, None, None),
            AtTheRound(13, 65, 90, None, None),
            AtTheRound(14, 64, 90, None, None),
        )),
        AsTheTailRests("PT000252", 10, "3-6 years", (
            AtTheRound(2, 105, 108, None, None),
            AtTheRound(3, 100, 105, None, None),
            AtTheRound(4, 96, 103, None, None),
            AtTheRound(5, 94, 102, None, None),
            AtTheRound(6, 92, 101, None, None),
            AtTheRound(7, 90, 100, None, None),
            AtTheRound(8, 88, 100, None, None),
            AtTheRound(9, 86, 99, None, None),
            AtTheRound(10, 84, 98, None, None),
            AtTheRound(11, 82, 97, None, None),
            AtTheRound(12, 80, 96, None, None),
            AtTheRound(13, 78, 95, None, None),
            AtTheRound(14, 76, 94, None, None),
            AtTheRound(15, 74, 93, None, None),
            AtTheRound(16, 72, 92, None, None),
            AtTheRound(17, 70, 91, None, None),
            AtTheRound(18, 68, 90, None, None),
        )),
        AsTheTailRests("PT000252", 11, "3-6 years", (
            AtTheRound(2, 105, 107, 24, 25),
            AtTheRound(3, 100, 104, 22, 25),
            AtTheRound(4, 98, 103, 20, 24),
            AtTheRound(5, 95, 101, 20, 24),
            AtTheRound(6, 92, 99, 18, 23),
            AtTheRound(7, 90, 98, 18, 23),
            AtTheRound(8, 88, 97, 17, 23),
            AtTheRound(9, 85, 95, 16, 22),
            AtTheRound(10, 83, 94, 16, 22),
            AtTheRound(11, 80, 92, 15, 22),
            AtTheRound(12, 78, 91, 15, 22),
            AtTheRound(13, 76, 90, 15, 22),
            AtTheRound(14, 76, 90, 15, 22),
        )),
        AsTheTailRests("PT000262", 1, "3-6 years", (
            AtTheRound(0, 99, 102, None, None),
            AtTheRound(1, 99, 102, None, None),
            AtTheRound(2, None, None, 22, 23),
            AtTheRound(3, 100, 102, 20, 23),
            AtTheRound(4, 95, 99, 18, 22),
            AtTheRound(5, 92, 98, 18, 22),
            AtTheRound(6, 90, 97, 17, 22),
            AtTheRound(7, 88, 96, 16, 22),
            AtTheRound(8, 86, 94, 16, 22),
            AtTheRound(9, 84, 93, 15, 22),
            AtTheRound(10, 84, 93, 15, 22),
            AtTheRound(11, 80, 91, 15, 22),
            AtTheRound(12, 80, 91, 15, 22),
            AtTheRound(13, 78, 90, 15, 22),
            AtTheRound(14, 78, 90, 15, 22),
        )),
        AsTheTailRests("PT000262", 3, "3-6 years", (
            AtTheRound(2, 92, 95, 22, 23),
            AtTheRound(3, 88, 94, 20, 23),
            AtTheRound(4, 84, 94, 18, 22),
            AtTheRound(5, 80, 93, 18, 22),
            AtTheRound(6, 78, 92, 17, 22),
            AtTheRound(7, 76, 92, 16, 22),
            AtTheRound(8, 74, 92, 16, 22),
            AtTheRound(9, 72, 91, 16, 22),
            AtTheRound(10, 70, 91, 15, 22),
            AtTheRound(11, 68, 90, 15, 22),
            AtTheRound(12, 68, 90, 15, 22),
            AtTheRound(13, 66, 90, 15, 22),
            AtTheRound(14, 66, 90, 15, 22),
        )),
        AsTheTailRests("PT000275", 2, "3-6 years", (
            AtTheRound(2, 105, 107, 24, 25),
            AtTheRound(3, 100, 104, 22, 25),
            AtTheRound(4, 95, 101, 20, 24),
            AtTheRound(5, 92, 99, 18, 23),
            AtTheRound(6, 90, 98, 18, 23),
            AtTheRound(7, 88, 97, 16, 22),
            AtTheRound(8, 86, 96, 16, 22),
            AtTheRound(9, 84, 95, 16, 22),
            AtTheRound(10, 82, 94, 15, 22),
            AtTheRound(11, 80, 92, 15, 22),
            AtTheRound(12, 78, 91, 15, 22),
            AtTheRound(13, 76, 90, 15, 22),
            AtTheRound(14, 76, 90, 15, 22),
        )),
        AsTheTailRests("PT000275", 7, "3-6 years", (
            AtTheRound(0, 93, 95, None, None),
            AtTheRound(1, 93, 95, None, None),
            AtTheRound(2, None, None, 22, 23),
            AtTheRound(3, 88, 94, 20, 23),
            AtTheRound(4, 85, 93, 19, 22),
            AtTheRound(5, 80, 92, 18, 22),
            AtTheRound(6, 78, 92, 18, 22),
            AtTheRound(7, 75, 92, 17, 22),
            AtTheRound(8, 74, 92, 17, 22),
            AtTheRound(9, 72, 91, 16, 22),
            AtTheRound(10, 70, 91, 16, 22),
            AtTheRound(11, 68, 90, 15, 22),
            AtTheRound(12, 66, 90, 15, 22),
            AtTheRound(13, 65, 90, 15, 22),
            AtTheRound(14, 65, 90, 15, 22),
        )),
        AsTheTailRests("PT000300", 2, "3-6 years", (
            AtTheRound(2, 100, 104, None, None),
            AtTheRound(3, 95, 101, None, None),
            AtTheRound(4, 92, 100, None, None),
            AtTheRound(5, 90, 99, None, None),
            AtTheRound(6, 88, 97, None, None),
            AtTheRound(7, 86, 96, None, None),
            AtTheRound(8, 85, 96, None, None),
            AtTheRound(9, 84, 95, None, None),
            AtTheRound(10, 82, 94, None, None),
            AtTheRound(11, 80, 93, None, None),
            AtTheRound(12, 78, 92, None, None),
            AtTheRound(13, 76, 91, None, None),
            AtTheRound(14, 75, 90, None, None),
        )),
        AsTheTailRests("PT000305", 9, "3-6 years", (
            AtTheRound(2, 120, 123, 22, 25),
            AtTheRound(3, 110, 116, 20, 24),
            AtTheRound(4, 105, 112, 18, 23),
            AtTheRound(5, 100, 108, 18, 23),
            AtTheRound(6, 95, 104, 17, 23),
            AtTheRound(7, 90, 100, 16, 22),
            AtTheRound(8, 88, 99, 16, 22),
            AtTheRound(9, 85, 97, 16, 22),
            AtTheRound(10, 80, 93, 15, 22),
            AtTheRound(11, 78, 92, 15, 22),
            AtTheRound(12, 78, 92, 15, 22),
            AtTheRound(13, 76, 90, 15, 22),
            AtTheRound(14, 76, 90, 15, 22),
        )),
        AsTheTailRests("PT000305", 11, "3-6 years", (
            AtTheRound(2, None, None, 22, 25),
            AtTheRound(3, None, None, 20, 24),
            AtTheRound(4, None, None, 18, 24),
            AtTheRound(5, None, None, 18, 24),
            AtTheRound(6, None, None, 16, 23),
            AtTheRound(7, None, None, 14, 22),
            AtTheRound(8, None, None, 14, 22),
            AtTheRound(9, None, None, 14, 22),
            AtTheRound(10, None, None, 13, 22),
            AtTheRound(11, None, None, 13, 22),
            AtTheRound(12, None, None, 13, 22),
            AtTheRound(13, None, None, 13, 22),
            AtTheRound(14, None, None, 13, 22),
        )),
        AsTheTailRests("PT000320", 4, "3-12 months", (
            AtTheRound(2, 130, 138, 40, 41),
            AtTheRound(3, 120, 133, 36, 39),
            AtTheRound(4, 110, 129, 32, 36),
            AtTheRound(5, 100, 125, 30, 35),
            AtTheRound(6, 95, 123, 28, 33),
            AtTheRound(7, 90, 121, 26, 32),
            AtTheRound(8, 85, 119, 24, 31),
            AtTheRound(9, 80, 117, 22, 29),
            AtTheRound(10, 78, 116, 22, 29),
            AtTheRound(11, 78, 116, 20, 28),
            AtTheRound(12, 78, 116, 20, 28),
            AtTheRound(13, 78, 116, 20, 28),
            AtTheRound(14, 78, 116, 20, 28),
        )),
        AsTheTailRests("PT000326", 4, "under 3 months", (
            AtTheRound(2, 130, 139, 38, 41),
            AtTheRound(3, 120, 136, 34, 39),
            AtTheRound(4, 115, 134, 30, 36),
            AtTheRound(5, 110, 132, 28, 35),
            AtTheRound(6, 105, 131, 26, 34),
            AtTheRound(7, 100, 129, 24, 33),
            AtTheRound(8, 98, 129, 22, 32),
            AtTheRound(9, 95, 128, 20, 31),
            AtTheRound(10, 92, 127, 20, 31),
            AtTheRound(11, 90, 126, 19, 31),
            AtTheRound(12, 88, 125, 18, 30),
            AtTheRound(13, 86, 125, 18, 30),
            AtTheRound(14, 84, 124, 18, 30),
        )),
        AsTheTailRests("PT000337", 8, "1-3 years", (
            AtTheRound(2, 118, 121, None, None),
            AtTheRound(3, 110, 117, None, None),
            AtTheRound(4, 105, 114, None, None),
            AtTheRound(5, 100, 112, None, None),
            AtTheRound(6, 98, 111, None, None),
            AtTheRound(7, 95, 109, None, None),
            AtTheRound(8, 92, 107, None, None),
            AtTheRound(9, 90, 106, None, None),
            AtTheRound(10, 88, 105, None, None),
            AtTheRound(11, 85, 104, None, None),
            AtTheRound(12, 84, 103, None, None),
            AtTheRound(13, 82, 102, None, None),
            AtTheRound(14, 80, 101, None, None),
        )),
        AsTheTailRests("PT000341", 11, "1-3 years", (
            AtTheRound(2, 115, 119, 28, 29),
            AtTheRound(3, 108, 115, 24, 26),
            AtTheRound(4, 105, 113, 22, 25),
            AtTheRound(5, 100, 110, 20, 23),
            AtTheRound(6, 98, 108, 20, 23),
            AtTheRound(7, 95, 107, 19, 23),
            AtTheRound(8, 94, 106, 19, 23),
            AtTheRound(9, 92, 105, 18, 22),
            AtTheRound(10, 90, 103, 18, 22),
            AtTheRound(11, 88, 102, 18, 22),
            AtTheRound(12, 88, 102, 18, 22),
            AtTheRound(13, 86, 101, 18, 22),
            AtTheRound(14, 86, 101, 18, 22),
        )),
        AsTheTailRests("PT000341", 14, "1-3 years", (
            AtTheRound(2, 130, 137, 28, 29),
            AtTheRound(3, 115, 128, 24, 26),
            AtTheRound(4, 110, 125, 22, 25),
            AtTheRound(5, 100, 118, 20, 23),
            AtTheRound(6, 95, 115, 20, 23),
            AtTheRound(7, 90, 112, 20, 23),
            AtTheRound(8, 90, 112, 20, 23),
            AtTheRound(9, 85, 109, 18, 22),
            AtTheRound(10, 80, 106, 18, 22),
            AtTheRound(11, 78, 105, 18, 22),
            AtTheRound(12, 75, 103, 18, 22),
            AtTheRound(13, 72, 101, 18, 22),
        )),
        AsTheTailRests("PT000359", 7, "3-6 years", (
            AtTheRound(2, 100, 105, 22, 25),
            AtTheRound(3, 92, 101, 20, 24),
            AtTheRound(4, 88, 100, 18, 23),
            AtTheRound(5, 84, 98, 18, 23),
            AtTheRound(6, 80, 96, 17, 23),
            AtTheRound(7, 78, 95, 16, 22),
            AtTheRound(8, 76, 94, 16, 22),
            AtTheRound(9, 74, 93, 15, 22),
            AtTheRound(10, 72, 92, 15, 22),
            AtTheRound(11, 70, 91, 15, 22),
            AtTheRound(12, 68, 90, 15, 22),
            AtTheRound(13, 68, 90, 15, 22),
        )),
        AsTheTailRests("PT000361", 7, "3-6 years", (
            AtTheRound(2, None, None, 24, 25),
            AtTheRound(3, None, None, 22, 24),
            AtTheRound(4, None, None, 20, 23),
            AtTheRound(5, None, None, 22, 24),
            AtTheRound(6, None, None, 20, 23),
            AtTheRound(7, None, None, 20, 23),
            AtTheRound(8, None, None, 19, 23),
            AtTheRound(9, None, None, 19, 23),
            AtTheRound(10, None, None, 18, 22),
            AtTheRound(11, None, None, 18, 22),
            AtTheRound(12, None, None, 18, 22),
            AtTheRound(13, None, None, 17, 22),
        )),
        AsTheTailRests("PT000361", 9, "3-6 years", (
            AtTheRound(2, 105, 107, 24, 25),
            AtTheRound(3, 100, 104, 22, 25),
            AtTheRound(4, 98, 102, 20, 24),
            AtTheRound(5, 96, 101, 20, 24),
            AtTheRound(6, 94, 100, 19, 24),
            AtTheRound(7, 92, 99, 18, 23),
            AtTheRound(8, 90, 98, 18, 23),
            AtTheRound(9, 88, 96, 17, 23),
            AtTheRound(10, 86, 95, 16, 23),
            AtTheRound(11, 84, 94, 16, 23),
            AtTheRound(12, 82, 92, 15, 22),
            AtTheRound(13, 80, 91, 15, 22),
            AtTheRound(14, 78, 90, 14, 22),
        )),
        AsTheTailRests("PT000362", 14, "3-6 years", (
            AtTheRound(2, 102, 104, 20, 24),
            AtTheRound(3, 98, 102, 18, 24),
            AtTheRound(4, 95, 100, 16, 23),
            AtTheRound(5, 92, 98, 14, 23),
            AtTheRound(6, 90, 97, 12, 22),
            AtTheRound(7, 88, 96, 20, 24),
            AtTheRound(8, 86, 95, 18, 24),
            AtTheRound(9, 84, 94, 16, 23),
            AtTheRound(10, 82, 92, 14, 23),
            AtTheRound(11, 80, 91, 12, 22),
            AtTheRound(12, 78, 90, 12, 22),
        )),
        AsTheTailRests("PT000388", 2, "under 3 months", (
            AtTheRound(2, 150, 164, None, None),
            AtTheRound(3, 130, 153, None, None),
            AtTheRound(4, 120, 147, None, None),
            AtTheRound(5, 110, 141, None, None),
            AtTheRound(6, 100, 136, None, None),
            AtTheRound(7, 96, 133, None, None),
            AtTheRound(8, 94, 132, None, None),
            AtTheRound(9, 90, 130, None, None),
            AtTheRound(10, 88, 129, None, None),
            AtTheRound(11, 85, 127, None, None),
            AtTheRound(12, 83, 126, None, None),
            AtTheRound(13, 80, 124, None, None),
            AtTheRound(14, 80, 124, None, None),
        )),
        AsTheTailRests("PT000400", 5, "1-3 years", (
            AtTheRound(2, 108, 112, 26, 27),
            AtTheRound(3, 100, 109, 24, 26),
            AtTheRound(4, 95, 108, 22, 25),
            AtTheRound(5, 92, 107, 20, 24),
            AtTheRound(6, 88, 106, 20, 24),
            AtTheRound(7, 85, 105, 19, 24),
            AtTheRound(8, 84, 105, 18, 23),
            AtTheRound(9, 80, 104, 18, 23),
            AtTheRound(10, 78, 103, 18, 23),
            AtTheRound(11, 76, 103, 17, 22),
            AtTheRound(12, 74, 102, 17, 22),
            AtTheRound(13, 72, 102, 16, 22),
            AtTheRound(14, 70, 101, 16, 22),
        )),
        AsTheTailRests("PT000403", 5, "3-6 years", (
            AtTheRound(2, 130, 131, None, None),
            AtTheRound(3, 120, 124, None, None),
            AtTheRound(4, 110, 116, None, None),
            AtTheRound(5, 100, 108, None, None),
            AtTheRound(6, 95, 105, None, None),
            AtTheRound(7, 92, 102, None, None),
            AtTheRound(8, 88, 99, None, None),
            AtTheRound(9, 84, 96, None, None),
            AtTheRound(10, 80, 93, None, None),
            AtTheRound(11, 78, 92, None, None),
            AtTheRound(12, 76, 90, None, None),
        )),
        AsTheTailRests("PT000408", 12, "1-3 years", (
            AtTheRound(2, 115, 119, 30, 31),
            AtTheRound(3, 110, 117, 28, 29),
            AtTheRound(4, 105, 114, 26, 28),
            AtTheRound(5, 100, 111, 24, 26),
            AtTheRound(6, 98, 110, 22, 25),
            AtTheRound(7, 95, 108, 20, 23),
            AtTheRound(8, 94, 108, 20, 23),
            AtTheRound(9, 90, 105, 20, 23),
            AtTheRound(10, 88, 104, 19, 23),
            AtTheRound(11, 85, 103, 19, 23),
            AtTheRound(12, 84, 102, 19, 23),
            AtTheRound(13, 82, 101, 18, 22),
            AtTheRound(14, 82, 101, 18, 22),
        )),
        AsTheTailRests("PT000408", 13, "1-3 years", (
            AtTheRound(2, 115, 119, None, None),
            AtTheRound(3, 110, 116, None, None),
            AtTheRound(4, 108, 115, None, None),
            AtTheRound(5, 106, 114, None, None),
            AtTheRound(6, 102, 112, None, None),
            AtTheRound(7, 100, 110, None, None),
            AtTheRound(8, 98, 109, None, None),
            AtTheRound(9, 96, 108, None, None),
            AtTheRound(10, 94, 107, None, None),
            AtTheRound(11, 92, 106, None, None),
            AtTheRound(12, 90, 105, None, None),
            AtTheRound(13, 88, 103, None, None),
            AtTheRound(14, 88, 103, None, None),
            AtTheRound(15, 86, 102, None, None),
            AtTheRound(16, 86, 102, None, None),
            AtTheRound(17, 84, 101, None, None),
            AtTheRound(18, 84, 101, None, None),
        )),
        AsTheTailRests("PT000430", 2, "1-3 years", (
            AtTheRound(2, 122, 123, None, None),
            AtTheRound(3, 118, 121, None, None),
            AtTheRound(4, 110, 117, None, None),
            AtTheRound(5, 105, 114, None, None),
            AtTheRound(6, 100, 111, None, None),
            AtTheRound(7, 95, 108, None, None),
            AtTheRound(8, 92, 107, None, None),
            AtTheRound(9, 90, 105, None, None),
            AtTheRound(10, 88, 104, None, None),
            AtTheRound(11, 86, 103, None, None),
            AtTheRound(12, 85, 103, None, None),
            AtTheRound(13, 84, 102, None, None),
            AtTheRound(14, 82, 101, None, None),
        )),
        AsTheTailRests("PT000481", 1, "under 3 months", (
            AtTheRound(2, 150, 153, None, None),
            AtTheRound(3, 140, 147, None, None),
            AtTheRound(4, 135, 145, None, None),
            AtTheRound(5, 130, 142, None, None),
            AtTheRound(6, 125, 139, None, None),
            AtTheRound(7, 120, 136, None, None),
            AtTheRound(8, 118, 135, None, None),
            AtTheRound(9, 115, 134, None, None),
            AtTheRound(10, 110, 131, None, None),
            AtTheRound(11, 108, 130, None, None),
            AtTheRound(12, 105, 128, None, None),
            AtTheRound(13, 100, 125, None, None),
            AtTheRound(14, 98, 124, None, None),
        )),
        AsTheTailRests("PT000491", 1, "3-6 years", (
            AtTheRound(2, 94, 96, 22, 23),
            AtTheRound(3, 92, 95, 21, 23),
            AtTheRound(4, 90, 95, 20, 23),
            AtTheRound(5, 88, 94, 20, 23),
            AtTheRound(6, 85, 93, 19, 22),
            AtTheRound(7, 84, 93, 18, 22),
            AtTheRound(8, 80, 92, 18, 22),
            AtTheRound(9, 78, 92, 18, 22),
            AtTheRound(10, 78, 92, 17, 22),
            AtTheRound(11, 77, 92, 17, 22),
            AtTheRound(12, 76, 91, 16, 22),
            AtTheRound(13, 75, 91, 16, 22),
            AtTheRound(14, 74, 91, 16, 22),
            AtTheRound(15, 73, 91, 16, 22),
            AtTheRound(16, 72, 90, 16, 22),
            AtTheRound(17, 71, 90, 16, 22),
            AtTheRound(18, 70, 90, 16, 22),
            AtTheRound(19, 76, 91, 16, 22),
            AtTheRound(20, 74, 91, 16, 22),
            AtTheRound(21, 74, 91, 16, 22),
            AtTheRound(22, 73, 91, 15, 22),
            AtTheRound(23, 72, 90, 15, 22),
        )),
        AsTheTailRests("PT000491", 5, "3-6 years", (
            AtTheRound(2, 98, 104, 22, 24),
            AtTheRound(3, 92, 101, 20, 24),
            AtTheRound(4, 90, 100, 18, 23),
            AtTheRound(5, 88, 99, 18, 23),
            AtTheRound(6, 84, 97, 18, 23),
            AtTheRound(7, 82, 96, 17, 22),
            AtTheRound(8, 80, 95, 16, 22),
            AtTheRound(9, 78, 94, 16, 22),
            AtTheRound(10, 76, 93, 16, 22),
            AtTheRound(11, 74, 92, 16, 22),
            AtTheRound(12, 72, 91, 16, 22),
            AtTheRound(13, 70, 90, 16, 22),
            AtTheRound(14, 70, 90, 16, 22),
        )),
        AsTheTailRests("PT000521", 1, "under 3 months", (
            AtTheRound(2, 130, 140, 38, 40),
            AtTheRound(3, 115, 136, 30, 36),
            AtTheRound(4, 105, 133, 28, 35),
            AtTheRound(5, 100, 132, 26, 34),
            AtTheRound(6, 95, 131, 24, 32),
            AtTheRound(7, 90, 129, 22, 31),
            AtTheRound(8, 85, 128, 20, 30),
            AtTheRound(9, 80, 127, 20, 30),
            AtTheRound(10, 78, 126, 20, 30),
            AtTheRound(11, 76, 126, 20, 30),
            AtTheRound(12, 74, 125, 20, 30),
            AtTheRound(13, 72, 125, 20, 30),
            AtTheRound(14, 70, 124, 20, 30),
            AtTheRound(15, 70, 124, 20, 30),
            AtTheRound(16, 70, 124, 20, 30),
            AtTheRound(17, 70, 124, 20, 30),
            AtTheRound(18, 70, 124, 20, 30),
        )),
        AsTheTailRests("PT000552", 1, "3-12 months", (
            AtTheRound(2, 130, 138, None, None),
            AtTheRound(3, 120, 134, None, None),
            AtTheRound(4, 110, 130, None, None),
            AtTheRound(5, 105, 128, None, None),
            AtTheRound(6, 100, 126, None, None),
            AtTheRound(7, 100, 126, None, None),
            AtTheRound(8, 98, 125, None, None),
            AtTheRound(9, 95, 124, None, None),
            AtTheRound(10, 92, 122, None, None),
            AtTheRound(11, 90, 122, None, None),
            AtTheRound(12, 88, 121, None, None),
            AtTheRound(13, 85, 120, None, None),
            AtTheRound(14, 84, 119, None, None),
            AtTheRound(15, 82, 118, None, None),
            AtTheRound(16, 80, 118, None, None),
            AtTheRound(17, 78, 117, None, None),
            AtTheRound(18, 76, 116, None, None),
        )),
        AsTheTailRests("PT000554", 1, "6-12 years", (
            AtTheRound(3, None, None, 20, 21),
            AtTheRound(4, None, None, 18, 20),
            AtTheRound(5, None, None, 18, 20),
            AtTheRound(6, None, None, 17, 19),
            AtTheRound(7, None, None, 16, 19),
            AtTheRound(8, None, None, 16, 19),
            AtTheRound(9, None, None, 16, 19),
            AtTheRound(10, None, None, 15, 18),
            AtTheRound(11, None, None, 15, 18),
            AtTheRound(12, None, None, 15, 18),
            AtTheRound(13, None, None, 14, 17),
            AtTheRound(14, None, None, 14, 17),
            AtTheRound(15, None, None, 14, 17),
            AtTheRound(16, None, None, 13, 17),
            AtTheRound(17, None, None, 12, 16),
            AtTheRound(18, None, None, 12, 16),
        )),
        AsTheTailRests("PT000604", 1, "3-6 years", (
            AtTheRound(2, 115, 118, None, None),
            AtTheRound(3, 108, 113, None, None),
            AtTheRound(4, 100, 107, None, None),
            AtTheRound(5, 95, 104, None, None),
            AtTheRound(6, 92, 101, None, None),
            AtTheRound(7, 88, 99, None, None),
            AtTheRound(8, 84, 96, None, None),
            AtTheRound(9, 80, 93, None, None),
            AtTheRound(10, 78, 91, None, None),
            AtTheRound(11, 78, 91, None, None),
            AtTheRound(12, 78, 91, None, None),
            AtTheRound(13, 76, 90, None, None),
            AtTheRound(14, 76, 90, None, None),
        )),
        AsTheTailRests("PT000773", 1, "1-3 years", (
            AtTheRound(0, 90, 101, None, None),
            AtTheRound(1, 90, 101, None, None),
            AtTheRound(2, 95, 101, 24, 26),
            AtTheRound(3, 88, 101, 22, 25),
            AtTheRound(4, 84, 101, 20, 24),
            AtTheRound(5, 80, 101, 18, 23),
            AtTheRound(6, 78, 101, 18, 23),
            AtTheRound(7, 76, 101, 17, 23),
            AtTheRound(8, 74, 101, 16, 22),
            AtTheRound(9, 74, 101, 16, 22),
            AtTheRound(10, 72, 101, 15, 22),
        )),
        AsTheTailRests("PT000990", 1, "3-6 years", (
            AtTheRound(0, 99, 102, None, None),
            AtTheRound(1, 99, 102, None, None),
            AtTheRound(3, 100, 102, None, None),
            AtTheRound(4, 95, 99, None, None),
            AtTheRound(5, 92, 98, None, None),
            AtTheRound(6, 88, 96, None, None),
            AtTheRound(7, 85, 94, None, None),
            AtTheRound(8, 84, 93, None, None),
            AtTheRound(9, 82, 92, None, None),
            AtTheRound(10, 80, 91, None, None),
            AtTheRound(11, 80, 91, None, None),
            AtTheRound(12, 78, 90, None, None),
        )),
        AsTheTailRests("PT001319", 1, "1-3 years", (
            AtTheRound(0, 99, 101, None, None),
            AtTheRound(1, 99, 101, None, None),
            AtTheRound(2, 95, 101, 30, 31),
            AtTheRound(3, 92, 101, 28, 30),
            AtTheRound(4, 88, 101, 24, 27),
            AtTheRound(5, 85, 101, 22, 26),
            AtTheRound(6, 82, 101, 20, 24),
            AtTheRound(7, 80, 101, 20, 24),
            AtTheRound(8, 78, 101, 19, 24),
            AtTheRound(9, 76, 101, 18, 23),
            AtTheRound(10, 74, 101, 18, 23),
            AtTheRound(11, 73, 101, 18, 23),
            AtTheRound(12, 72, 101, 17, 23),
            AtTheRound(13, 71, 101, 16, 22),
            AtTheRound(14, 70, 101, 16, 22),
        )),
        AsTheTailRests("PT001347", 1, "3-6 years", (
            AtTheRound(0, 99, 102, None, None),
            AtTheRound(1, 99, 102, None, None),
            AtTheRound(2, None, None, 28, 29),
            AtTheRound(3, 92, 99, 24, 27),
            AtTheRound(4, 88, 97, 22, 26),
            AtTheRound(5, 85, 96, 20, 24),
            AtTheRound(6, 80, 94, 18, 23),
            AtTheRound(7, 78, 93, 18, 23),
            AtTheRound(8, 76, 92, 17, 23),
            AtTheRound(9, 74, 91, 16, 22),
            AtTheRound(10, 72, 90, 16, 22),
        )),
    ),
    "eval": (
        AsTheTailRests("EV000135", 1, "6-12 years", (
            AtTheRound(0, None, None, 12, 16),
        )),
        AsTheTailRests("EV000210", 4, "6-12 years", (
            AtTheRound(0, None, None, 12, 16),
        )),
        AsTheTailRests("EV000034", 6, "3-6 years", (
            AtTheRound(2, 108, 109, 24, 25),
            AtTheRound(3, 100, 105, 22, 25),
            AtTheRound(4, 95, 102, 20, 24),
            AtTheRound(5, 90, 100, 18, 23),
            AtTheRound(6, 88, 99, 18, 23),
            AtTheRound(7, 85, 98, 18, 23),
            AtTheRound(8, 82, 96, 17, 23),
            AtTheRound(9, 80, 95, 16, 22),
            AtTheRound(10, 78, 94, 16, 22),
            AtTheRound(11, 76, 93, 15, 22),
            AtTheRound(12, 75, 92, 15, 22),
            AtTheRound(13, 74, 92, 15, 22),
            AtTheRound(14, 73, 92, 15, 22),
            AtTheRound(15, 72, 91, 15, 22),
            AtTheRound(16, 71, 90, 15, 22),
            AtTheRound(17, 70, 90, 15, 22),
            AtTheRound(18, 70, 90, 15, 22),
        )),
        AsTheTailRests("EV000045", 4, "3-6 years", (
            AtTheRound(2, 140, 142, None, None),
            AtTheRound(3, 130, 133, None, None),
            AtTheRound(4, 125, 129, None, None),
            AtTheRound(5, 115, 121, None, None),
            AtTheRound(6, 110, 117, None, None),
            AtTheRound(7, 105, 113, None, None),
            AtTheRound(8, 100, 108, None, None),
            AtTheRound(9, 95, 104, None, None),
            AtTheRound(10, 90, 100, None, None),
            AtTheRound(11, 88, 98, None, None),
            AtTheRound(12, 85, 96, None, None),
            AtTheRound(13, 80, 92, None, None),
            AtTheRound(14, 78, 90, None, None),
        )),
        AsTheTailRests("EV000049", 6, "1-3 years", (
            AtTheRound(2, 105, 110, 26, 27),
            AtTheRound(3, 100, 109, 24, 26),
            AtTheRound(4, 95, 107, 22, 25),
            AtTheRound(5, 90, 106, 20, 24),
            AtTheRound(6, 88, 106, 20, 24),
            AtTheRound(7, 85, 105, 18, 23),
            AtTheRound(8, 82, 105, 18, 23),
            AtTheRound(9, 78, 104, 18, 23),
            AtTheRound(10, 75, 103, 17, 23),
            AtTheRound(11, 72, 102, 16, 22),
            AtTheRound(12, 70, 102, 16, 22),
            AtTheRound(13, 68, 101, 15, 22),
            AtTheRound(14, 66, 101, 15, 22),
        )),
        AsTheTailRests("EV000086", 6, "1-3 years", (
            AtTheRound(2, 115, 121, None, None),
            AtTheRound(3, 110, 119, None, None),
            AtTheRound(4, 105, 117, None, None),
            AtTheRound(5, 100, 115, None, None),
            AtTheRound(6, 98, 114, None, None),
            AtTheRound(7, 95, 113, None, None),
            AtTheRound(8, 92, 112, None, None),
            AtTheRound(9, 90, 111, None, None),
            AtTheRound(10, 88, 110, None, None),
            AtTheRound(11, 86, 109, None, None),
            AtTheRound(12, 84, 108, None, None),
            AtTheRound(13, 82, 108, None, None),
            AtTheRound(14, 80, 107, None, None),
            AtTheRound(15, 78, 106, None, None),
            AtTheRound(16, 78, 106, None, None),
            AtTheRound(17, 76, 105, None, None),
            AtTheRound(18, 74, 104, None, None),
            AtTheRound(19, 72, 103, None, None),
            AtTheRound(20, 70, 103, None, None),
            AtTheRound(21, 68, 102, None, None),
            AtTheRound(22, 66, 101, None, None),
            AtTheRound(23, 66, 101, None, None),
            AtTheRound(24, 66, 101, None, None),
        )),
        AsTheTailRests("EV000096", 1, "under 3 months", (
            AtTheRound(2, 150, 166, 48, 49),
            AtTheRound(3, 130, 155, 44, 45),
            AtTheRound(4, 120, 150, 42, 44),
            AtTheRound(5, 110, 145, 38, 40),
            AtTheRound(6, 100, 140, 36, 38),
            AtTheRound(7, 95, 137, 34, 37),
            AtTheRound(8, 90, 134, 32, 35),
            AtTheRound(9, 85, 132, 30, 33),
            AtTheRound(10, 80, 129, 28, 32),
            AtTheRound(11, 78, 128, 28, 32),
            AtTheRound(12, 75, 127, 27, 31),
            AtTheRound(13, 73, 126, 26, 30),
            AtTheRound(14, 70, 124, 26, 30),
        )),
        AsTheTailRests("EV000125", 1, "12-18 years", (
            AtTheRound(2, 110, 113, None, None),
            AtTheRound(3, 105, 110, None, None),
            AtTheRound(4, 100, 107, None, None),
            AtTheRound(5, 96, 104, None, None),
            AtTheRound(6, 92, 102, None, None),
            AtTheRound(7, 85, 97, None, None),
            AtTheRound(8, 80, 94, None, None),
            AtTheRound(9, 78, 93, None, None),
            AtTheRound(10, 76, 92, None, None),
            AtTheRound(11, 74, 90, None, None),
            AtTheRound(12, 72, 89, None, None),
            AtTheRound(13, 70, 88, None, None),
            AtTheRound(14, 68, 87, None, None),
            AtTheRound(15, 66, 86, None, None),
            AtTheRound(16, 65, 85, None, None),
            AtTheRound(17, 64, 84, None, None),
            AtTheRound(18, 62, 83, None, None),
            AtTheRound(19, 60, 82, None, None),
            AtTheRound(20, 58, 80, None, None),
            AtTheRound(21, 58, 80, None, None),
            AtTheRound(22, 56, 79, None, None),
            AtTheRound(23, 55, 79, None, None),
            AtTheRound(24, 54, 78, None, None),
        )),
        AsTheTailRests("EV000176", 3, "3-6 years", (
            AtTheRound(2, 105, 108, None, None),
            AtTheRound(3, 100, 105, None, None),
            AtTheRound(4, 95, 102, None, None),
            AtTheRound(5, 90, 100, None, None),
            AtTheRound(6, 85, 98, None, None),
            AtTheRound(7, 80, 95, None, None),
            AtTheRound(8, 78, 94, None, None),
            AtTheRound(9, 80, 95, None, None),
            AtTheRound(10, 78, 94, None, None),
            AtTheRound(11, 76, 93, None, None),
            AtTheRound(12, 76, 93, None, None),
            AtTheRound(13, 78, 94, None, None),
            AtTheRound(14, 72, 91, None, None),
            AtTheRound(15, 70, 90, None, None),
            AtTheRound(16, 70, 90, None, None),
            AtTheRound(17, 70, 90, None, None),
        )),
        AsTheTailRests("EV000187", 1, "under 3 months", (
            AtTheRound(2, 150, 162, 44, 46),
            AtTheRound(3, 130, 149, 38, 41),
            AtTheRound(4, 120, 143, 35, 39),
            AtTheRound(5, 115, 140, 34, 38),
            AtTheRound(6, 110, 137, 32, 36),
            AtTheRound(7, 105, 134, 30, 35),
            AtTheRound(8, 100, 130, 28, 33),
            AtTheRound(9, 95, 127, 26, 32),
            AtTheRound(10, 92, 125, 25, 31),
            AtTheRound(11, 90, 124, 24, 30),
            AtTheRound(12, 90, 124, 24, 30),
            AtTheRound(13, 90, 124, 24, 30),
        )),
        AsTheTailRests("EV000196", 5, "1-3 years", (
            AtTheRound(2, 115, 119, None, None),
            AtTheRound(3, 108, 115, None, None),
            AtTheRound(4, 100, 110, None, None),
            AtTheRound(5, 95, 107, None, None),
            AtTheRound(6, 92, 105, None, None),
            AtTheRound(7, 90, 104, None, None),
            AtTheRound(8, 88, 103, None, None),
            AtTheRound(9, 88, 103, None, None),
            AtTheRound(10, 86, 102, None, None),
            AtTheRound(11, 85, 101, None, None),
            AtTheRound(12, 85, 101, None, None),
            AtTheRound(13, 85, 101, None, None),
            AtTheRound(14, 85, 101, None, None),
            AtTheRound(15, 85, 101, None, None),
        )),
        AsTheTailRests("EV000196", 8, "1-3 years", (
            AtTheRound(2, 118, 122, 30, 31),
            AtTheRound(3, 110, 119, 28, 30),
            AtTheRound(4, 105, 117, 26, 29),
            AtTheRound(5, 100, 115, 24, 28),
            AtTheRound(6, 95, 113, 22, 27),
            AtTheRound(7, 92, 112, 20, 26),
            AtTheRound(8, 90, 111, 20, 26),
            AtTheRound(9, 88, 110, 19, 25),
            AtTheRound(10, 85, 109, 18, 25),
            AtTheRound(11, 80, 107, 18, 25),
            AtTheRound(12, 78, 106, 17, 24),
            AtTheRound(13, 75, 105, 16, 24),
            AtTheRound(14, 72, 104, 15, 23),
            AtTheRound(15, 70, 103, 14, 23),
            AtTheRound(16, 68, 102, 14, 23),
            AtTheRound(17, 66, 101, 13, 22),
            AtTheRound(18, 65, 101, 13, 22),
        )),
        AsTheTailRests("EV000204", 1, "3-6 years", (
            AtTheRound(2, 105, 108, 28, 29),
            AtTheRound(3, 100, 105, 26, 28),
            AtTheRound(4, 96, 102, 24, 27),
            AtTheRound(5, 92, 100, 22, 25),
            AtTheRound(6, 90, 99, 20, 24),
            AtTheRound(7, 88, 97, 20, 24),
            AtTheRound(8, 86, 96, 19, 24),
            AtTheRound(9, 90, 99, 20, 24),
            AtTheRound(10, 88, 97, 19, 24),
            AtTheRound(11, 86, 96, 18, 23),
            AtTheRound(12, 84, 95, 18, 23),
            AtTheRound(13, 82, 94, 18, 23),
            AtTheRound(14, 80, 92, 17, 23),
            AtTheRound(15, 78, 91, 17, 23),
            AtTheRound(16, 76, 90, 16, 22),
        )),
        AsTheTailRests("EV000214", 3, "3-12 months", (
            AtTheRound(2, 130, 136, None, None),
            AtTheRound(3, 122, 132, None, None),
            AtTheRound(4, 118, 130, None, None),
            AtTheRound(5, 110, 126, None, None),
            AtTheRound(6, 105, 124, None, None),
            AtTheRound(7, 100, 121, None, None),
            AtTheRound(8, 98, 120, None, None),
            AtTheRound(9, 95, 119, None, None),
            AtTheRound(10, 92, 117, None, None),
            AtTheRound(11, 90, 116, None, None),
            AtTheRound(12, 90, 116, None, None),
        )),
        AsTheTailRests("EV000214", 4, "3-12 months", (
            AtTheRound(2, 130, 138, 38, 39),
            AtTheRound(3, 115, 132, 30, 35),
            AtTheRound(4, 110, 130, 28, 34),
            AtTheRound(5, 105, 128, 26, 33),
            AtTheRound(6, 100, 126, 24, 32),
            AtTheRound(7, 95, 125, 22, 31),
            AtTheRound(8, 90, 123, 20, 30),
            AtTheRound(9, 85, 121, 18, 29),
            AtTheRound(10, 80, 119, 18, 29),
            AtTheRound(11, 78, 118, 17, 29),
            AtTheRound(12, 75, 117, 16, 28),
            AtTheRound(13, 72, 116, 16, 28),
            AtTheRound(14, 72, 116, 16, 28),
        )),
        AsTheTailRests("EV000361", 1, "1-3 years", (
            AtTheRound(2, 138, 141, 38, 41),
            AtTheRound(3, 130, 138, 35, 39),
            AtTheRound(4, 120, 135, 30, 37),
            AtTheRound(5, 115, 134, 28, 36),
            AtTheRound(6, 110, 132, 26, 35),
            AtTheRound(7, 108, 132, 24, 34),
            AtTheRound(8, 105, 131, 22, 33),
            AtTheRound(9, 100, 129, 20, 32),
            AtTheRound(10, 98, 129, 20, 32),
            AtTheRound(11, 96, 128, 19, 31),
            AtTheRound(12, 94, 128, 18, 31),
            AtTheRound(13, 92, 127, 18, 31),
            AtTheRound(14, 90, 126, 18, 31),
            AtTheRound(15, 88, 126, 17, 30),
            AtTheRound(16, 86, 125, 16, 30),
            AtTheRound(17, 84, 125, 16, 30),
            AtTheRound(18, 82, 124, 16, 30),
        )),
    ),}


class AsTheQuoteFollows(NamedTuple):
    """One sentence quoting a reading that moved, and how often its field says it."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str
    times: int


AS_THE_QUOTE_FOLLOWS: Dict[str, Tuple[AsTheQuoteFollows, ...]] = {
    "train": (
        AsTheQuoteFollows("PT000189", 2, "note.objective",
                          "22\u202fbreaths/min", "28\u202fbreaths/min", 1),
        AsTheQuoteFollows("PT000337", 2, "note.objective",
                          "24\u202fbreaths/min", "28\u202fbreaths/min", 1),
        AsTheQuoteFollows("PT000340", 1, "note.objective",
                          "24 breaths per minute", "34 breaths per minute", 1),
        AsTheQuoteFollows("PT000019", 1, "note.hospital_course_narrative",
                          "110\u202fbpm", "135\u202fbpm", 1),
        AsTheQuoteFollows("PT000019", 1, "note.hospital_course_narrative",
                          "115\u202fbpm", "137\u202fbpm", 1),
        AsTheQuoteFollows("PT000019", 1, "note.hospital_course_narrative",
                          "125\u202fbpm", "142\u202fbpm", 1),
        AsTheQuoteFollows("PT000019", 1, "note.hospital_course_narrative",
                          "24\u202f/min", "30\u202f/min", 1),
        AsTheQuoteFollows("PT000019", 1, "note.hospital_course_narrative",
                          "86\u202fbpm", "124\u202fbpm", 1),
        AsTheQuoteFollows("PT000021", 13, "note.observations",
                          "90\u202fbpm", "109\u202fbpm", 1),
        AsTheQuoteFollows("PT000021", 16, "note.hospital_course_narrative",
                          "110\u202fbpm", "120\u202fbpm", 1),
        AsTheQuoteFollows("PT000021", 16, "note.hospital_course_narrative",
                          "84\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("PT000109", 9, "note.assessment",
                          "20/min", "22/min", 1),
        AsTheQuoteFollows("PT000109", 9, "note.daily_notes",
                          "14/min", "17/min", 1),
        AsTheQuoteFollows("PT000109", 9, "note.daily_notes",
                          "18/min", "20/min", 1),
        AsTheQuoteFollows("PT000109", 9, "note.daily_notes",
                          "22/min", "24/min", 1),
        AsTheQuoteFollows("PT000109", 9, "note.observations",
                          "14 breaths/min", "17 breaths/min", 1),
        AsTheQuoteFollows("PT000170", 2, "note.observations",
                          "16/min", "23/min", 1),
        AsTheQuoteFollows("PT000170", 2, "note.observations",
                          "78\u202fbpm", "105\u202fbpm", 1),
        AsTheQuoteFollows("PT000196", 6, "note.observations",
                          "17\u202fbreaths/min", "22\u202fbreaths/min", 1),
        AsTheQuoteFollows("PT000196", 6, "note.observations",
                          "80\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("PT000208", 9, "note.observations",
                          "100\u202fbpm", "107\u202fbpm", 1),
        AsTheQuoteFollows("PT000208", 9, "note.observations",
                          "18\u202f/min", "22\u202f/min", 1),
        AsTheQuoteFollows("PT000208", 9, "note.observations",
                          "80\u202fbpm", "96\u202fbpm", 1),
        AsTheQuoteFollows("PT000213", 4, "note.hospital_course_narrative",
                          "118\u202fbpm", "135\u202fbpm", 1),
        AsTheQuoteFollows("PT000213", 4, "note.hospital_course_narrative",
                          "130\u202fbpm", "139\u202fbpm", 1),
        AsTheQuoteFollows("PT000213", 4, "note.hospital_course_narrative",
                          "24\u202f/min", "30\u202f/min", 1),
        AsTheQuoteFollows("PT000213", 4, "note.hospital_course_narrative",
                          "84\u202fbpm", "124\u202fbpm", 1),
        AsTheQuoteFollows("PT000225", 3, "note.discharge_condition",
                          "92\u202fbpm", "124\u202fbpm", 1),
        AsTheQuoteFollows("PT000225", 3, "note.hospital_course_narrative",
                          "92\u202fbpm", "124\u202fbpm", 1),
        AsTheQuoteFollows("PT000225", 4, "note.hospital_course_narrative",
                          "115\u202fbpm", "135\u202fbpm", 1),
        AsTheQuoteFollows("PT000225", 4, "note.hospital_course_narrative",
                          "24\u202f/min", "31\u202f/min", 1),
        AsTheQuoteFollows("PT000225", 4, "note.hospital_course_narrative",
                          "88\u202fbpm", "126\u202fbpm", 1),
        AsTheQuoteFollows("PT000252", 10, "note.observations",
                          "68\u202fbpm", "90\u202fbpm", 1),
        AsTheQuoteFollows("PT000252", 11, "note.hospital_course_narrative",
                          "76\u202fbpm", "90\u202fbpm", 1),
        AsTheQuoteFollows("PT000262", 1, "note.hospital_course_narrative",
                          "100\u202fbpm", "102\u202fbpm", 1),
        AsTheQuoteFollows("PT000262", 1, "note.hospital_course_narrative",
                          "15/min", "22/min", 1),
        AsTheQuoteFollows("PT000262", 1, "note.hospital_course_narrative",
                          "18/min", "22/min", 1),
        AsTheQuoteFollows("PT000262", 1, "note.hospital_course_narrative",
                          "20/min", "23/min", 1),
        AsTheQuoteFollows("PT000262", 1, "note.hospital_course_narrative",
                          "22/min", "23/min", 1),
        AsTheQuoteFollows("PT000262", 1, "note.hospital_course_narrative",
                          "78\u202fbpm", "90\u202fbpm", 1),
        AsTheQuoteFollows("PT000262", 1, "note.hospital_course_narrative",
                          "80\u202fbpm", "91\u202fbpm", 1),
        AsTheQuoteFollows("PT000262", 1, "note.hospital_course_narrative",
                          "84\u202fbpm", "93\u202fbpm", 1),
        AsTheQuoteFollows("PT000262", 1, "note.hospital_course_narrative",
                          "86\u202fbpm", "94\u202fbpm", 1),
        AsTheQuoteFollows("PT000262", 1, "note.hospital_course_narrative",
                          "88\u202fbpm", "96\u202fbpm", 1),
        AsTheQuoteFollows("PT000262", 1, "note.hospital_course_narrative",
                          "90\u202fbpm", "97\u202fbpm", 1),
        AsTheQuoteFollows("PT000262", 1, "note.hospital_course_narrative",
                          "92\u202fbpm", "98\u202fbpm", 1),
        AsTheQuoteFollows("PT000262", 1, "note.hospital_course_narrative",
                          "95\u202fbpm", "99\u202fbpm", 1),
        AsTheQuoteFollows("PT000262", 1, "note.hospital_course_narrative",
                          "99\u202fbpm", "102\u202fbpm", 1),
        AsTheQuoteFollows("PT000262", 3, "note.hospital_course_narrative",
                          "15/min", "22/min", 1),
        AsTheQuoteFollows("PT000262", 3, "note.hospital_course_narrative",
                          "66\u202fbpm", "90\u202fbpm", 1),
        AsTheQuoteFollows("PT000275", 2, "note.hospital_course_narrative",
                          "15\u202f/min", "22\u202f/min", 1),
        AsTheQuoteFollows("PT000275", 2, "note.hospital_course_narrative",
                          "76\u202fbpm", "90\u202fbpm", 1),
        AsTheQuoteFollows("PT000275", 7, "note.hospital_course_narrative",
                          "15\u202f/min", "22\u202f/min", 1),
        AsTheQuoteFollows("PT000275", 7, "note.hospital_course_narrative",
                          "65\u202fbpm", "90\u202fbpm", 1),
        AsTheQuoteFollows("PT000275", 7, "note.hospital_course_narrative",
                          "80\u202fbpm", "92\u202fbpm", 1),
        AsTheQuoteFollows("PT000275", 7, "note.hospital_course_narrative",
                          "93\u202fbpm", "95\u202fbpm", 1),
        AsTheQuoteFollows("PT000300", 2, "note.hospital_course_narrative",
                          "100 bpm", "104 bpm", 1),
        AsTheQuoteFollows("PT000300", 2, "note.hospital_course_narrative",
                          "92 bpm", "100 bpm", 1),
        AsTheQuoteFollows("PT000300", 2, "note.hospital_course_narrative",
                          "95 bpm", "101 bpm", 1),
        AsTheQuoteFollows("PT000305", 9, "note.hospital_course_narrative",
                          "105\u202fbpm", "112\u202fbpm", 1),
        AsTheQuoteFollows("PT000305", 9, "note.hospital_course_narrative",
                          "95\u202fbpm", "104\u202fbpm", 1),
        AsTheQuoteFollows("PT000320", 4, "note.hospital_course_narrative",
                          "110\u202fbpm", "129\u202fbpm", 1),
        AsTheQuoteFollows("PT000320", 4, "note.hospital_course_narrative",
                          "24/min", "31/min", 1),
        AsTheQuoteFollows("PT000320", 4, "note.hospital_course_narrative",
                          "78\u202fbpm", "116\u202fbpm", 1),
        AsTheQuoteFollows("PT000320", 4, "note.hospital_course_narrative",
                          "85\u202fbpm", "119\u202fbpm", 1),
        AsTheQuoteFollows("PT000337", 8, "note.hospital_course_narrative",
                          "90\u202fbpm", "106\u202fbpm", 1),
        AsTheQuoteFollows("PT000341", 11, "note.hospital_course_narrative",
                          "100\u202fbpm", "110\u202fbpm", 1),
        AsTheQuoteFollows("PT000341", 14, "note.hospital_course_narrative",
                          "115\u202fbpm", "128\u202fbpm", 1),
        AsTheQuoteFollows("PT000341", 14, "note.hospital_course_narrative",
                          "18/min", "22/min", 1),
        AsTheQuoteFollows("PT000341", 14, "note.hospital_course_narrative",
                          "72\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("PT000359", 7, "note.hospital_course_narrative",
                          "100\u202fbpm", "105\u202fbpm", 1),
        AsTheQuoteFollows("PT000359", 7, "note.hospital_course_narrative",
                          "15/min", "22/min", 1),
        AsTheQuoteFollows("PT000359", 7, "note.hospital_course_narrative",
                          "68\u202fbpm", "90\u202fbpm", 1),
        AsTheQuoteFollows("PT000359", 7, "note.hospital_course_narrative",
                          "70\u202fbpm", "91\u202fbpm", 1),
        AsTheQuoteFollows("PT000359", 7, "note.hospital_course_narrative",
                          "88\u202fbpm", "100\u202fbpm", 1),
        AsTheQuoteFollows("PT000361", 7, "note.hospital_course_narrative",
                          "17\u202f/min", "22\u202f/min", 2),
        AsTheQuoteFollows("PT000361", 9, "note.hospital_course_narrative",
                          "14\u202f/min", "22\u202f/min", 1),
        AsTheQuoteFollows("PT000361", 9, "note.hospital_course_narrative",
                          "16\u202f/min", "23\u202f/min", 1),
        AsTheQuoteFollows("PT000361", 9, "note.hospital_course_narrative",
                          "17\u202f/min", "23\u202f/min", 1),
        AsTheQuoteFollows("PT000361", 9, "note.hospital_course_narrative",
                          "20\u202f/min", "24\u202f/min", 1),
        AsTheQuoteFollows("PT000361", 9, "note.hospital_course_narrative",
                          "78\u202fbpm", "90\u202fbpm", 1),
        AsTheQuoteFollows("PT000361", 9, "note.hospital_course_narrative",
                          "84\u202fbpm", "94\u202fbpm", 1),
        AsTheQuoteFollows("PT000361", 9, "note.hospital_course_narrative",
                          "88\u202fbpm", "96\u202fbpm", 1),
        AsTheQuoteFollows("PT000361", 9, "note.hospital_course_narrative",
                          "96\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("PT000388", 2, "note.hospital_course_narrative",
                          "80\u202fbpm", "124\u202fbpm", 1),
        AsTheQuoteFollows("PT000403", 5, "note.observations",
                          "76\u202fbpm", "90\u202fbpm", 1),
        AsTheQuoteFollows("PT000408", 12, "note.hospital_course_narrative",
                          "100\u202fbpm", "111\u202fbpm", 1),
        AsTheQuoteFollows("PT000408", 12, "note.hospital_course_narrative",
                          "18/min", "22/min", 1),
        AsTheQuoteFollows("PT000408", 12, "note.hospital_course_narrative",
                          "82\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("PT000408", 13, "note.hospital_course_narrative",
                          "108\u202fbpm", "115\u202fbpm", 1),
        AsTheQuoteFollows("PT000408", 13, "note.hospital_course_narrative",
                          "115\u202fbpm", "119\u202fbpm", 1),
        AsTheQuoteFollows("PT000430", 2, "note.daily_notes",
                          "95\u202fbpm", "108\u202fbpm", 1),
        AsTheQuoteFollows("PT000430", 2, "note.observations",
                          "82\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("PT000491", 1, "note.daily_notes",
                          "15/min", "22/min", 1),
        AsTheQuoteFollows("PT000491", 1, "note.daily_notes",
                          "72\u202fbpm", "90\u202fbpm", 1),
        AsTheQuoteFollows("PT000491", 1, "note.observations",
                          "16/min", "22/min", 1),
        AsTheQuoteFollows("PT000491", 1, "note.observations",
                          "18/min", "22/min", 1),
        AsTheQuoteFollows("PT000491", 1, "note.observations",
                          "76\u202fbpm", "91\u202fbpm", 1),
        AsTheQuoteFollows("PT000491", 1, "note.observations",
                          "80\u202fbpm", "92\u202fbpm", 1),
        AsTheQuoteFollows("PT000491", 5, "note.hospital_course_narrative",
                          "88\u202fbpm", "99\u202fbpm", 1),
        AsTheQuoteFollows("PT000491", 5, "note.hospital_course_narrative",
                          "98\u202fbpm", "104\u202fbpm", 1),
        AsTheQuoteFollows("PT000521", 1, "note.daily_notes",
                          "90\u202fbpm", "129\u202fbpm", 1),
        AsTheQuoteFollows("PT000521", 1, "note.observations",
                          "70\u202fbpm", "124\u202fbpm", 1),
        AsTheQuoteFollows("PT000604", 1, "note.daily_notes",
                          "92\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("PT000604", 1, "note.observations",
                          "78\u202fbpm", "91\u202fbpm", 1),
        AsTheQuoteFollows("PT000773", 1, "note.hospital_course_narrative",
                          "18/min", "23/min", 1),
        AsTheQuoteFollows("PT000773", 1, "note.hospital_course_narrative",
                          "22/min", "25/min", 1),
        AsTheQuoteFollows("PT000773", 1, "note.hospital_course_narrative",
                          "24/min", "26/min", 1),
        AsTheQuoteFollows("PT000773", 1, "note.hospital_course_narrative",
                          "80\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("PT000773", 1, "note.hospital_course_narrative",
                          "88\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("PT000773", 1, "note.hospital_course_narrative",
                          "90\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("PT000773", 1, "note.hospital_course_narrative",
                          "95\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("PT000990", 1, "note.hospital_course_narrative",
                          "80\u202fbpm", "91\u202fbpm", 1),
        AsTheQuoteFollows("PT000990", 1, "note.hospital_course_narrative",
                          "82\u202fbpm", "92\u202fbpm", 1),
        AsTheQuoteFollows("PT000990", 1, "note.hospital_course_narrative",
                          "92\u202fbpm", "98\u202fbpm", 1),
        AsTheQuoteFollows("PT000990", 1, "note.hospital_course_narrative",
                          "95\u202fbpm", "99\u202fbpm", 1),
        AsTheQuoteFollows("PT000990", 1, "note.hospital_course_narrative",
                          "99\u202fbpm", "102\u202fbpm", 1),
        AsTheQuoteFollows("PT001319", 1, "note.daily_notes",
                          "16/min", "22/min", 1),
        AsTheQuoteFollows("PT001319", 1, "note.daily_notes",
                          "70\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("PT001319", 1, "note.observations",
                          "16/min", "22/min", 1),
        AsTheQuoteFollows("PT001319", 1, "note.observations",
                          "70\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("PT001319", 1, "note.observations",
                          "99\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("PT001347", 1, "note.hospital_course_narrative",
                          "16/min", "22/min", 1),
        AsTheQuoteFollows("PT001347", 1, "note.hospital_course_narrative",
                          "74\u202fbpm", "91\u202fbpm", 1),
        AsTheQuoteFollows("PT001347", 1, "note.hospital_course_narrative",
                          "85\u202fbpm", "96\u202fbpm", 1),
        AsTheQuoteFollows("PT001347", 1, "note.hospital_course_narrative",
                          "92\u202fbpm", "99\u202fbpm", 1),
        AsTheQuoteFollows("PT001347", 1, "note.hospital_course_narrative",
                          "99\u202fbpm", "102\u202fbpm", 1),
    ),
    "eval": (
        AsTheQuoteFollows("EV000135", 1, "note.objective",
                          "12\u202fbreaths per minute", "16\u202fbreaths per minute", 1),
        AsTheQuoteFollows("EV000210", 4, "note.objective",
                          "12/min", "16/min", 1),
        AsTheQuoteFollows("EV000034", 6, "note.observations",
                          "15/min", "22/min", 1),
        AsTheQuoteFollows("EV000034", 6, "note.observations",
                          "73\u202fbpm", "92\u202fbpm", 1),
        AsTheQuoteFollows("EV000034", 6, "note.observations",
                          "75\u202fbpm", "92\u202fbpm", 1),
        AsTheQuoteFollows("EV000045", 4, "note.observations",
                          "78\u202fbpm", "90\u202fbpm", 1),
        AsTheQuoteFollows("EV000049", 6, "note.hospital_course_narrative",
                          "20/min", "24/min", 1),
        AsTheQuoteFollows("EV000049", 6, "note.hospital_course_narrative",
                          "22/min", "25/min", 1),
        AsTheQuoteFollows("EV000049", 6, "note.hospital_course_narrative",
                          "90\u202fbpm", "106\u202fbpm", 1),
        AsTheQuoteFollows("EV000049", 6, "note.hospital_course_narrative",
                          "95\u202fbpm", "107\u202fbpm", 1),
        AsTheQuoteFollows("EV000086", 6, "note.observations",
                          "70\u202fbpm", "103\u202fbpm", 1),
        AsTheQuoteFollows("EV000096", 1, "note.hospital_course_narrative",
                          "110 bpm", "145 bpm", 1),
        AsTheQuoteFollows("EV000096", 1, "note.hospital_course_narrative",
                          "120 bpm", "150 bpm", 1),
        AsTheQuoteFollows("EV000096", 1, "note.hospital_course_narrative",
                          "150 bpm", "166 bpm", 1),
        AsTheQuoteFollows("EV000096", 1, "note.hospital_course_narrative",
                          "38/min", "40/min", 1),
        AsTheQuoteFollows("EV000096", 1, "note.hospital_course_narrative",
                          "42/min", "44/min", 1),
        AsTheQuoteFollows("EV000096", 1, "note.hospital_course_narrative",
                          "48/min", "49/min", 1),
        AsTheQuoteFollows("EV000096", 1, "note.hospital_course_narrative",
                          "78 bpm", "128 bpm", 1),
        AsTheQuoteFollows("EV000125", 1, "note.daily_notes",
                          "64 bpm", "84 bpm", 1),
        AsTheQuoteFollows("EV000125", 1, "note.daily_notes",
                          "80 bpm", "94 bpm", 1),
        AsTheQuoteFollows("EV000125", 1, "note.observations",
                          "54\u202fbpm", "78\u202fbpm", 1),
        AsTheQuoteFollows("EV000125", 1, "note.observations",
                          "65\u202fbpm", "85\u202fbpm", 1),
        AsTheQuoteFollows("EV000176", 3, "note.observations",
                          "70\u202fbpm", "90\u202fbpm", 1),
        AsTheQuoteFollows("EV000176", 3, "note.observations",
                          "78\u202fbpm", "94\u202fbpm", 1),
        AsTheQuoteFollows("EV000187", 1, "note.hospital_course_narrative",
                          "100\u202fbpm", "130\u202fbpm", 1),
        AsTheQuoteFollows("EV000187", 1, "note.hospital_course_narrative",
                          "28/min", "33/min", 1),
        AsTheQuoteFollows("EV000196", 5, "note.hospital_course_narrative",
                          "100\u202fbpm", "110\u202fbpm", 1),
        AsTheQuoteFollows("EV000196", 5, "note.hospital_course_narrative",
                          "90\u202fbpm", "104\u202fbpm", 1),
        AsTheQuoteFollows("EV000196", 8, "note.observations",
                          "13\u202f/min", "22\u202f/min", 1),
        AsTheQuoteFollows("EV000196", 8, "note.observations",
                          "65\u202fbpm", "101\u202fbpm", 1),
        AsTheQuoteFollows("EV000204", 1, "note.observations",
                          "100\u202fbpm", "105\u202fbpm", 1),
        AsTheQuoteFollows("EV000204", 1, "note.observations",
                          "22\u202f/min", "25\u202f/min", 1),
        AsTheQuoteFollows("EV000214", 3, "note.daily_notes",
                          "110\u202fbpm", "126\u202fbpm", 1),
        AsTheQuoteFollows("EV000214", 3, "note.daily_notes",
                          "130\u202fbpm", "136\u202fbpm", 1),
        AsTheQuoteFollows("EV000214", 3, "note.observations",
                          "90\u202fbpm", "116\u202fbpm", 1),
        AsTheQuoteFollows("EV000214", 4, "note.hospital_course_narrative",
                          "28\u202f/min", "34\u202f/min", 1),
        AsTheQuoteFollows("EV000361", 1, "note.daily_notes",
                          "100\u202fbpm", "129\u202fbpm", 1),
        AsTheQuoteFollows("EV000361", 1, "note.daily_notes",
                          "20\u202f/min", "32\u202f/min", 1),
        AsTheQuoteFollows("EV000361", 1, "note.observations",
                          "108\u202fbpm", "132\u202fbpm", 1),
        AsTheQuoteFollows("EV000361", 1, "note.observations",
                          "20\u202f/min", "32\u202f/min", 1),
    ),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_vitals_of(event: Dict[str, Any]) -> Tuple[Dict[str, Any], ...]:
    """Every vitals block of one visit: the one at its head and one for each charted round."""
    places = [event.get("vitals") or {}]
    places += [row.get("vitals") or {} for row in event.get("observation_chart") or []]
    return tuple(places)


def rested(event: Dict[str, Any], row: AsTheTailRests) -> int:
    """Rescale one visit's pulses and rates to where its patient's age rests, in place.

    Args:
        event: The visit whose vitals are rewritten in place.
        row: The rounds its own chart was measured to need, found by where they sit.

    Returns:
        How many readings were written.

    Raises:
        ValueError: If a round holds neither the reading measured nor the one it should become, or
            if a reading anywhere in the visit is under the floor and was not measured.
    """
    places = the_vitals_of(event)
    written = 0
    for found in row.rounds:
        if found.index >= len(places):
            msg = f"{row.mrn} visit {row.at} has no round {found.index}"
            raise ValueError(msg)
        vitals = places[found.index]
        for where, was, instead in ((WHERE_THE_PULSE_IS, found.pulse_was, found.pulse),
                                    (WHERE_THE_RATE_IS, found.rate_was, found.rate)):
            if instead is None:
                continue
            held = vitals.get(where)
            if held == instead:
                continue
            if held != was:
                msg = (f"{row.mrn} visit {row.at} round {found.index} holds a {where} of "
                       f"{held}, not {was}")
                raise ValueError(msg)
            vitals[where] = instead
            written += 1
    floor = THE_FLOOR_OF_EACH_BAND[row.band]
    for vitals in places:
        for where, limit in ((WHERE_THE_PULSE_IS, floor[0]), (WHERE_THE_RATE_IS, floor[1])):
            held = vitals.get(where)
            if held is not None and held < limit:
                msg = (f"{row.mrn} visit {row.at} still holds a {where} of {held}, "
                       f"under the floor of {limit}")
                raise ValueError(msg)
    return written


def the_quotes_followed(event: Dict[str, Any], rows: Tuple[AsTheQuoteFollows, ...]) -> int:
    """Substitute every quoted reading of one field at once, in place.

    Counted against the field as it stands and then made through a placeholder, so no substitution
    can read another's output, and a settled field is recognised by its new figures rather than by
    the absence of its old ones.

    Args:
        event: The visit whose note or nursing note is rewritten in place.
        rows: Every measured quotation of one field of that visit.

    Returns:
        How many quotations were substituted.

    Raises:
        ValueError: If a field does not quote a figure as often as it was measured to.
    """
    held, key = the_field_of(event, rows[0].field)
    if held is None:
        msg = f"{rows[0].mrn} visit {rows[0].at} has no {rows[0].field}"
        raise ValueError(msg)
    text = held.get(key) or ""
    quotes_every_reading_measured = all(text.count(one.was) == one.times for one in rows)
    if not quotes_every_reading_measured:
        if all(text.count(one.instead) >= one.times for one in rows):
            return 0
        wrong = next(one for one in rows if text.count(one.was) != one.times)
        msg = (f"{wrong.mrn} visit {wrong.at} {wrong.field} says {wrong.was!r} "
               f"{text.count(wrong.was)} times, not {wrong.times}")
        raise ValueError(msg)
    for position, one in enumerate(rows):
        text = text.replace(one.was, f"\x00{position}\x00")
    for position, one in enumerate(rows):
        text = text.replace(f"\x00{position}\x00", one.instead)
    held[key] = text
    return len(rows)


def the_field_of(event: Dict[str, Any], named: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """The object holding one named passage and the key it sits under.

    A quotation lives either in a field of the note, written `note.assessment`, or in the nursing
    note of one charted round, written `chart.3`.

    Args:
        event: One visit.
        named: Where the passage is.

    Returns:
        The object and the key, or `(None, "")` where the visit has no such passage.
    """
    where, _, rest = named.partition(".")
    if where == "note":
        note = (event.get("note") or {}).get("note") or {}
        return (note, rest) if rest in note else (None, "")
    rounds = event.get("observation_chart") or []
    position = int(rest)
    return (rounds[position], "nursing_note") if position < len(rounds) else (None, "")


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Rest one cohort's paediatric charts where their patients' ages rest.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = read(path)
    counts: Dict[str, int] = {}
    for row in AS_THE_TAIL_RESTS[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written = rested(event, row)
        if written:
            counts["a reading under the floor of its own age"] = counts.get(
                "a reading under the floor of its own age", 0) + written
    quoted: Dict[tuple, list] = {}
    for quote in AS_THE_QUOTE_FOLLOWS[cohort]:
        quoted.setdefault((quote.mrn, quote.at, quote.field), []).append(quote)
    for (mrn, at, _), rows in quoted.items():
        event = the_visit_at(chart.get(mrn) or [], at)
        if event is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        followed = the_quotes_followed(event, tuple(rows))
        if followed:
            counts["a sentence quoting a reading that moved"] = counts.get(
                "a sentence quoting a reading that moved", 0) + followed
    if counts and not dry_run:
        write(path, chart)
    return counts


def main() -> None:
    """Let every child's recovery chart rest where a child of that age rests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
