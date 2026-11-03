"""Let a five-part differential sum to a hundred.

A white cell differential names the five kinds of cell as shares of the whole, so the five add to a
hundred. In 7,741 panels they do. In a hundred and fourteen they do not, and they miss by two very
different distances.

Eighty-six miss by three to eighteen, which is a differential that was written rather than counted:
a group A streptococcal pharyngitis reading 85, 13, 5, 1, 1, and a pertussis reading a lymphocyte
share of 97 beside a neutrophil share of 11, which comes to 113. The narrative of one of them says
so out loud -- "marked lymphocytosis (WBC 34.6 ×10⁹/L, lymphocytes 113 %)" -- and a share of 113
per cent is not a share.

Twenty-eight miss by eighty-four to ninety-two, because they are not shares at all. They are the
absolute counts in cells times ten to the ninth per litre, with a per-cent sign on them: a
tuberculous pleural effusion reading 4.5, 3.5, 0.6, 0.3 and 0.1, which is a white cell count of
nine and its differential. Seven of the twenty-eight sum to their panel's own white cell count
exactly, which is what says so.

One correction answers both. Each of the five is rewritten as its share of their own sum, which is
what a differential is, and the rounding residue goes on the largest share, which it distorts
least. That keeps every clinical reading: the pharyngitis stays neutrophil-dominant at 81, the
pertussis keeps a marked lymphocytosis at 85, and the pleural effusion's three draws read 50/39,
46/45 and 40/51, a lymphocyte predominance arriving across the stay, which is what tuberculosis
does. Nothing is invented, because a share is arithmetic on the figures already there.

The shares are written as whole numbers, which is what the corpus writes: of the 38,000 fractions
in its well-formed differentials, 37,660 carry no decimal place.

Four sentences quote a share that moved, including the two that printed a lymphocyte share over a
hundred, and each is substituted with it.

Usage:
    python src/sampling/let_a_differential_sum_to_a_hundred.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
WHERE_THE_VALUE_IS = "observed_value"
A_WHOLE_DIFFERENTIAL = 100


class AtTheFraction(NamedTuple):
    """One fraction of a differential, found where it sits in its panel."""

    metric: int
    was: str
    instead: str


class AsTheDifferentialSumsToAHundred(NamedTuple):
    """One differential whose five fractions do not add to a hundred."""

    mrn: str
    at: int
    panel: int
    fractions: Tuple[AtTheFraction, ...]


AS_THE_DIFFERENTIAL_SUMS_TO_A_HUNDRED: Dict[str, Tuple[AsTheDifferentialSumsToAHundred, ...]] = {
    "train": (
        AsTheDifferentialSumsToAHundred("PT000004", 1, 1, (
            AtTheFraction(9, "85 %", "81 %"),
            AtTheFraction(10, "13 %", "12 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000004", 23, 0, (
            AtTheFraction(9, "83 %", "79 %"),
            AtTheFraction(10, "15 %", "14 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000028", 6, 0, (
            AtTheFraction(9, "75 %", "78 %"),
            AtTheFraction(10, "13 %", "14 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000031", 22, 0, (
            AtTheFraction(8, "88 %", "81 %"),
            AtTheFraction(9, "16 %", "15 %"),
            AtTheFraction(11, "0.5 %", "0 %"),
            AtTheFraction(12, "0.5 %", "0 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000034", 25, 0, (
            AtTheFraction(9, "11 %", "10 %"),
            AtTheFraction(10, "97 %", "85 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000040", 6, 2, (
            AtTheFraction(8, "4.5 %", "50 %"),
            AtTheFraction(9, "3.5 %", "39 %"),
            AtTheFraction(10, "0.6 %", "7 %"),
            AtTheFraction(11, "0.3 %", "3 %"),
            AtTheFraction(12, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000040", 6, 3, (
            AtTheFraction(8, "4.0 %", "46 %"),
            AtTheFraction(9, "3.8 %", "45 %"),
            AtTheFraction(10, "0.5 %", "6 %"),
            AtTheFraction(11, "0.15 %", "2 %"),
            AtTheFraction(12, "0.05 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000040", 6, 4, (
            AtTheFraction(8, "3.2 %", "40 %"),
            AtTheFraction(9, "4.0 %", "51 %"),
            AtTheFraction(10, "0.5 %", "6 %"),
            AtTheFraction(11, "0.2 %", "2 %"),
            AtTheFraction(12, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000053", 23, 0, (
            AtTheFraction(9, "81 %", "78 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000055", 12, 0, (
            AtTheFraction(9, "82 %", "86 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000057", 18, 1, (
            AtTheFraction(8, "83 %", "80 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000058", 11, 0, (
            AtTheFraction(9, "75 %", "78 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000092", 13, 4, (
            AtTheFraction(9, "84 %", "80 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000098", 23, 2, (
            AtTheFraction(8, "75 %", "79 %"),
            AtTheFraction(9, "15 %", "16 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000128", 3, 2, (
            AtTheFraction(9, "80 %", "77 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000128", 7, 2, (
            AtTheFraction(8, "77 %", "80 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000136", 12, 7, (
            AtTheFraction(8, "76 %", "79 %"),
            AtTheFraction(9, "15 %", "16 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000161", 13, 1, (
            AtTheFraction(9, "82 %", "78 %"),
            AtTheFraction(10, "16 %", "15 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000171", 10, 5, (
            AtTheFraction(9, "55 %", "57 %"),
            AtTheFraction(10, "30 %", "31 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000182", 22, 1, (
            AtTheFraction(9, "81 %", "78 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000203", 6, 0, (
            AtTheFraction(9, "84 %", "81 %"),
            AtTheFraction(10, "13 %", "12 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000210", 13, 3, (
            AtTheFraction(8, "88 %", "81 %"),
            AtTheFraction(9, "15 %", "14 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000215", 13, 0, (
            AtTheFraction(9, "73 %", "71 %"),
            AtTheFraction(10, "19 %", "18 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000216", 11, 2, (
            AtTheFraction(8, "80 %", "77 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000230", 4, 0, (
            AtTheFraction(9, "85 %", "79 %"),
            AtTheFraction(10, "15 %", "14 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000239", 4, 2, (
            AtTheFraction(8, "81 %", "88 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000244", 11, 0, (
            AtTheFraction(9, "83 %", "80 %"),
            AtTheFraction(10, "13 %", "12 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000246", 13, 8, (
            AtTheFraction(8, "78 %", "80 %"),
            AtTheFraction(11, "1.5 %", "2 %"),
            AtTheFraction(12, "0.5 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000255", 22, 2, (
            AtTheFraction(9, "76 %", "80 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000255", 25, 2, (
            AtTheFraction(9, "75 %", "78 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000268", 13, 1, (
            AtTheFraction(2, "8.0 %", "66 %"),
            AtTheFraction(3, "2.5 %", "21 %"),
            AtTheFraction(12, "0.5 %", "4 %"),
            AtTheFraction(4, "0.8 %", "7 %"),
            AtTheFraction(13, "0.2 %", "2 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000268", 13, 4, (
            AtTheFraction(2, "5.0 %", "59 %"),
            AtTheFraction(3, "2.5 %", "29 %"),
            AtTheFraction(12, "0.5 %", "6 %"),
            AtTheFraction(4, "0.3 %", "4 %"),
            AtTheFraction(13, "0.2 %", "2 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000275", 5, 1, (
            AtTheFraction(9, "77 %", "80 %"),
            AtTheFraction(10, "14 %", "15 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000291", 10, 6, (
            AtTheFraction(9, "75 %", "78 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000295", 15, 1, (
            AtTheFraction(9, "55 %", "57 %"),
            AtTheFraction(10, "30 %", "31 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000302", 8, 0, (
            AtTheFraction(9, "88 %", "84 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000314", 13, 7, (
            AtTheFraction(9, "81 %", "78 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000334", 8, 2, (
            AtTheFraction(9, "84 %", "79 %"),
            AtTheFraction(10, "15 %", "14 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000349", 4, 1, (
            AtTheFraction(9, "83 %", "78 %"),
            AtTheFraction(10, "16 %", "15 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000361", 7, 0, (
            AtTheFraction(9, "14 %", "11 %"),
            AtTheFraction(10, "113 %", "86 %"),
            AtTheFraction(11, "3 %", "2 %"),
            AtTheFraction(12, "1.5 %", "1 %"),
            AtTheFraction(13, "0.5 %", "0 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000361", 9, 0, (
            AtTheFraction(9, "13 %", "11 %"),
            AtTheFraction(10, "100 %", "85 %"),
            AtTheFraction(11, "4 %", "3 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000363", 5, 1, (
            AtTheFraction(9, "61 %", "59 %"),
            AtTheFraction(10, "32 %", "31 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000389", 17, 1, (
            AtTheFraction(9, "77 %", "74 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000394", 23, 14, (
            AtTheFraction(8, "83 %", "80 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000407", 21, 1, (
            AtTheFraction(2, "8.0 %", "69 %"),
            AtTheFraction(3, "2.5 %", "22 %"),
            AtTheFraction(11, "0.5 %", "4 %"),
            AtTheFraction(12, "0.4 %", "3 %"),
            AtTheFraction(13, "0.2 %", "2 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000407", 21, 4, (
            AtTheFraction(2, "5.5 %", "58 %"),
            AtTheFraction(3, "3.0 %", "32 %"),
            AtTheFraction(11, "0.6 %", "6 %"),
            AtTheFraction(12, "0.3 %", "3 %"),
            AtTheFraction(13, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000407", 21, 7, (
            AtTheFraction(2, "4.5 %", "61 %"),
            AtTheFraction(3, "2.5 %", "33 %"),
            AtTheFraction(11, "0.4 %", "5 %"),
            AtTheFraction(12, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000414", 14, 1, (
            AtTheFraction(9, "81 %", "78 %"),
            AtTheFraction(10, "16 %", "15 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000435", 14, 5, (
            AtTheFraction(9, "70 %", "73 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000465", 16, 0, (
            AtTheFraction(9, "77 %", "80 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000497", 3, 1, (
            AtTheFraction(9, "63 %", "61 %"),
            AtTheFraction(10, "30 %", "29 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000544", 1, 4, (
            AtTheFraction(9, "50 %", "48 %"),
            AtTheFraction(10, "30 %", "29 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000553", 1, 0, (
            AtTheFraction(9, "76 %", "78 %"),
            AtTheFraction(10, "15 %", "16 %"),
            AtTheFraction(12, "0.5 %", "1 %"),
            AtTheFraction(13, "0.5 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000588", 1, 0, (
            AtTheFraction(9, "76 %", "79 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000611", 1, 0, (
            AtTheFraction(9, "83 %", "80 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000740", 2, 11, (
            AtTheFraction(8, "70 %", "67 %"),
            AtTheFraction(9, "24 %", "23 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000740", 3, 2, (
            AtTheFraction(9, "70 %", "64 %"),
            AtTheFraction(10, "28 %", "26 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000836", 1, 2, (
            AtTheFraction(1, "12.0 %", "85 %"),
            AtTheFraction(10, "1.0 %", "7 %"),
            AtTheFraction(11, "0.5 %", "4 %"),
            AtTheFraction(12, "0.4 %", "3 %"),
            AtTheFraction(13, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000836", 1, 3, (
            AtTheFraction(1, "9.0 %", "81 %"),
            AtTheFraction(10, "1.2 %", "11 %"),
            AtTheFraction(11, "0.5 %", "5 %"),
            AtTheFraction(12, "0.2 %", "2 %"),
            AtTheFraction(13, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000836", 1, 4, (
            AtTheFraction(1, "5.0 %", "55 %"),
            AtTheFraction(10, "2.5 %", "28 %"),
            AtTheFraction(11, "0.8 %", "9 %"),
            AtTheFraction(12, "0.5 %", "6 %"),
            AtTheFraction(13, "0.2 %", "2 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000840", 1, 2, (
            AtTheFraction(9, "89 %", "85 %"),
            AtTheFraction(10, "12 %", "11 %"),
            AtTheFraction(12, "0.5 %", "0 %"),
            AtTheFraction(13, "0.5 %", "0 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000868", 1, 1, (
            AtTheFraction(9, "85 %", "81 %"),
            AtTheFraction(10, "15 %", "14 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000873", 1, 2, (
            AtTheFraction(9, "83 %", "80 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000876", 1, 0, (
            AtTheFraction(9, "89 %", "85 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000903", 1, 1, (
            AtTheFraction(9, "82 %", "79 %"),
            AtTheFraction(10, "15 %", "14 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000911", 1, 0, (
            AtTheFraction(9, "76 %", "79 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000959", 1, 4, (
            AtTheFraction(8, "86 %", "80 %"),
            AtTheFraction(9, "13 %", "12 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT000960", 1, 0, (
            AtTheFraction(9, "82 %", "79 %"),
            AtTheFraction(10, "14 %", "13 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001031", 1, 2, (
            AtTheFraction(9, "86 %", "82 %"),
            AtTheFraction(10, "15 %", "14 %"),
            AtTheFraction(12, "0.4 %", "0 %"),
            AtTheFraction(13, "0.5 %", "0 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001039", 2, 4, (
            AtTheFraction(8, "74 %", "80 %"),
            AtTheFraction(9, "14 %", "15 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001054", 1, 1, (
            AtTheFraction(1, "12.0 %", "84 %"),
            AtTheFraction(2, "1.5 %", "10 %"),
            AtTheFraction(11, "0.5 %", "3 %"),
            AtTheFraction(12, "0.3 %", "2 %"),
            AtTheFraction(13, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001054", 1, 4, (
            AtTheFraction(1, "6.0 %", "66 %"),
            AtTheFraction(2, "2.5 %", "27 %"),
            AtTheFraction(11, "0.4 %", "4 %"),
            AtTheFraction(12, "0.2 %", "2 %"),
            AtTheFraction(13, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001106", 1, 1, (
            AtTheFraction(8, "89 %", "86 %"),
            AtTheFraction(9, "11 %", "10 %"),
            AtTheFraction(11, "0.5 %", "0 %"),
            AtTheFraction(12, "0.5 %", "0 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001131", 1, 0, (
            AtTheFraction(8, "83 %", "80 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001157", 1, 0, (
            AtTheFraction(8, "75 %", "80 %"),
            AtTheFraction(9, "14 %", "15 %"),
            AtTheFraction(11, "0.5 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001163", 1, 3, (
            AtTheFraction(9, "45 %", "43 %"),
            AtTheFraction(10, "40 %", "39 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001201", 1, 0, (
            AtTheFraction(9, "91 %", "86 %"),
            AtTheFraction(10, "10 %", "9 %"),
        )),
        # Her admission was the first event on her chart until
        # `let_a_walkthrough_have_the_visit_it_walks_through` wrote down the diabetes review in
        # front of it; `at` is the event index, not the list position, so this row follows it.
        AsTheDifferentialSumsToAHundred("PT001205", 2, 7, (
            AtTheFraction(9, "5.1 %", "60 %"),
            AtTheFraction(10, "2.6 %", "30 %"),
            AtTheFraction(11, "0.5 %", "6 %"),
            AtTheFraction(12, "0.3 %", "3 %"),
            AtTheFraction(13, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001246", 1, 1, (
            AtTheFraction(2, "8.0 %", "67 %"),
            AtTheFraction(3, "2.0 %", "17 %"),
            AtTheFraction(11, "1.0 %", "8 %"),
            AtTheFraction(12, "0.7 %", "6 %"),
            AtTheFraction(13, "0.3 %", "2 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001246", 1, 2, (
            AtTheFraction(2, "5.5 %", "59 %"),
            AtTheFraction(3, "2.5 %", "26 %"),
            AtTheFraction(11, "0.7 %", "7 %"),
            AtTheFraction(12, "0.5 %", "5 %"),
            AtTheFraction(13, "0.3 %", "3 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001246", 1, 3, (
            AtTheFraction(2, "4.0 %", "51 %"),
            AtTheFraction(3, "2.8 %", "36 %"),
            AtTheFraction(11, "0.6 %", "8 %"),
            AtTheFraction(12, "0.3 %", "4 %"),
            AtTheFraction(13, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001250", 1, 5, (
            AtTheFraction(9, "76 %", "79 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001258", 1, 0, (
            AtTheFraction(2, "76 %", "78 %"),
            AtTheFraction(3, "15 %", "16 %"),
            AtTheFraction(12, "1.5 %", "2 %"),
            AtTheFraction(13, "0.5 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001299", 1, 2, (
            AtTheFraction(9, "74 %", "79 %"),
            AtTheFraction(10, "15 %", "16 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001332", 1, 0, (
            AtTheFraction(9, "77 %", "80 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001374", 1, 0, (
            AtTheFraction(9, "90 %", "84 %"),
            AtTheFraction(10, "12 %", "11 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001381", 1, 1, (
            AtTheFraction(9, "5.5 %", "61 %"),
            AtTheFraction(10, "2.0 %", "22 %"),
            AtTheFraction(11, "0.6 %", "7 %"),
            AtTheFraction(2, "0.8 %", "9 %"),
            AtTheFraction(12, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001381", 1, 2, (
            AtTheFraction(9, "4.5 %", "59 %"),
            AtTheFraction(10, "2.0 %", "27 %"),
            AtTheFraction(11, "0.5 %", "7 %"),
            AtTheFraction(2, "0.3 %", "4 %"),
            AtTheFraction(12, "0.2 %", "3 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001403", 1, 2, (
            AtTheFraction(9, "77 %", "74 %"),
            AtTheFraction(10, "16 %", "15 %"),
        )),
        AsTheDifferentialSumsToAHundred("PT001414", 1, 9, (
            AtTheFraction(9, "70 %", "62 %"),
            AtTheFraction(10, "32 %", "29 %"),
            AtTheFraction(11, "5 %", "4 %"),
        )),
    ),
    "eval": (
        AsTheDifferentialSumsToAHundred("EV000002", 2, 0, (
            AtTheFraction(8, "82 %", "79 %"),
            AtTheFraction(9, "15 %", "14 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000021", 5, 1, (
            AtTheFraction(9, "77 %", "74 %"),
            AtTheFraction(10, "16 %", "15 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000032", 5, 8, (
            AtTheFraction(9, "60 %", "62 %"),
            AtTheFraction(10, "25 %", "26 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000033", 1, 2, (
            AtTheFraction(2, "12.1 %", "75 %"),
            AtTheFraction(3, "2.8 %", "17 %"),
            AtTheFraction(4, "0.6 %", "4 %"),
            AtTheFraction(5, "0.5 %", "3 %"),
            AtTheFraction(6, "0.2 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000033", 1, 3, (
            AtTheFraction(2, "8.4 %", "69 %"),
            AtTheFraction(3, "3.0 %", "25 %"),
            AtTheFraction(4, "0.5 %", "4 %"),
            AtTheFraction(5, "0.2 %", "2 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000033", 1, 4, (
            AtTheFraction(2, "4.2 %", "55 %"),
            AtTheFraction(3, "2.5 %", "33 %"),
            AtTheFraction(4, "0.5 %", "7 %"),
            AtTheFraction(5, "0.3 %", "4 %"),
            AtTheFraction(6, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000083", 4, 0, (
            AtTheFraction(8, "75 %", "78 %"),
            AtTheFraction(9, "15 %", "16 %"),
            AtTheFraction(11, "0.5 %", "1 %"),
            AtTheFraction(12, "0.5 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000090", 7, 0, (
            AtTheFraction(8, "75 %", "79 %"),
            AtTheFraction(9, "12 %", "13 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000101", 6, 1, (
            AtTheFraction(1, "8.0 %", "66 %"),
            AtTheFraction(2, "2.0 %", "17 %"),
            AtTheFraction(11, "1.0 %", "8 %"),
            AtTheFraction(12, "0.8 %", "7 %"),
            AtTheFraction(13, "0.2 %", "2 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000101", 6, 2, (
            AtTheFraction(1, "5.5 %", "58 %"),
            AtTheFraction(2, "2.5 %", "26 %"),
            AtTheFraction(11, "1.0 %", "11 %"),
            AtTheFraction(12, "0.4 %", "4 %"),
            AtTheFraction(13, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000101", 6, 3, (
            AtTheFraction(1, "4.2 %", "54 %"),
            AtTheFraction(2, "2.8 %", "36 %"),
            AtTheFraction(11, "0.5 %", "6 %"),
            AtTheFraction(12, "0.2 %", "3 %"),
            AtTheFraction(13, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000145", 6, 0, (
            AtTheFraction(1, "12.0 %", "80 %"),
            AtTheFraction(10, "2.0 %", "13 %"),
            AtTheFraction(11, "0.6 %", "4 %"),
            AtTheFraction(12, "0.3 %", "2 %"),
            AtTheFraction(13, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000145", 6, 1, (
            AtTheFraction(1, "6.0 %", "64 %"),
            AtTheFraction(10, "2.5 %", "26 %"),
            AtTheFraction(11, "0.5 %", "5 %"),
            AtTheFraction(12, "0.3 %", "3 %"),
            AtTheFraction(13, "0.2 %", "2 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000150", 7, 0, (
            AtTheFraction(9, "75 %", "79 %"),
            AtTheFraction(10, "15 %", "16 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000217", 8, 0, (
            AtTheFraction(8, "84 %", "79 %"),
            AtTheFraction(9, "15 %", "14 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000224", 5, 0, (
            AtTheFraction(9, "83 %", "81 %"),
            AtTheFraction(12, "0.5 %", "0 %"),
            AtTheFraction(13, "0.5 %", "0 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000234", 4, 0, (
            AtTheFraction(9, "81 %", "78 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000438", 1, 2, (
            AtTheFraction(9, "12.0 %", "80 %"),
            AtTheFraction(10, "1.5 %", "10 %"),
            AtTheFraction(11, "0.9 %", "6 %"),
            AtTheFraction(12, "0.5 %", "3 %"),
            AtTheFraction(13, "0.1 %", "1 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000438", 1, 3, (
            AtTheFraction(9, "9.0 %", "75 %"),
            AtTheFraction(10, "1.5 %", "12 %"),
            AtTheFraction(11, "0.8 %", "7 %"),
            AtTheFraction(12, "0.5 %", "4 %"),
            AtTheFraction(13, "0.2 %", "2 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000438", 1, 4, (
            AtTheFraction(9, "5.2 %", "61 %"),
            AtTheFraction(10, "2.0 %", "24 %"),
            AtTheFraction(11, "0.6 %", "7 %"),
            AtTheFraction(12, "0.5 %", "6 %"),
            AtTheFraction(13, "0.2 %", "2 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000444", 1, 0, (
            AtTheFraction(8, "82 %", "79 %"),
            AtTheFraction(9, "15 %", "14 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000449", 1, 0, (
            AtTheFraction(8, "73 %", "70 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000474", 1, 2, (
            AtTheFraction(9, "83 %", "78 %"),
            AtTheFraction(10, "16 %", "15 %"),
        )),
        AsTheDifferentialSumsToAHundred("EV000474", 2, 2, (
            AtTheFraction(8, "77 %", "80 %"),
        )),
    ),
}


class AsTheQuoteFollows(NamedTuple):
    """One sentence quoting a share that moved, and how often its field says it."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str
    times: int


AS_THE_QUOTE_FOLLOWS: Dict[str, Tuple[AsTheQuoteFollows, ...]] = {
    "train": (
        AsTheQuoteFollows("PT000361", 7, "note.hospital_course_narrative",
                          "lymphocytes 113\u202f%", "lymphocytes 86\u202f%", 1),
        AsTheQuoteFollows("PT000361", 9, "note.hospital_course_narrative",
                          "lymphocytes 100\u202f%", "lymphocytes 85\u202f%", 1),
        AsTheQuoteFollows("PT000740", 2, "note.hospital_course_narrative",
                          "70\u202f% neutrophils", "67\u202f% neutrophils", 1),
        AsTheQuoteFollows("PT000740", 2, "note.hospital_course_narrative",
                          "24\u202f% lymphocytes", "23\u202f% lymphocytes", 1),
    ),
    "eval": (
    ),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def summed(event: Dict[str, Any], row: AsTheDifferentialSumsToAHundred) -> int:
    """Rewrite one differential's fractions as their shares of their own sum, in place.

    Args:
        event: The visit whose panel is rewritten in place.
        row: The fractions its own panel was measured to need.

    Returns:
        How many fractions were written.

    Raises:
        ValueError: If the panel is gone, or a fraction reads neither value.
    """
    panels = event.get("lab_results") or []
    if row.panel >= len(panels):
        msg = f"{row.mrn} visit {row.at} has no panel {row.panel}"
        raise ValueError(msg)
    metrics = panels[row.panel].get("metrics") or []
    written = 0
    for fraction in row.fractions:
        if fraction.metric >= len(metrics):
            msg = f"{row.mrn} visit {row.at} panel {row.panel} has no metric {fraction.metric}"
            raise ValueError(msg)
        held = metrics[fraction.metric].get(WHERE_THE_VALUE_IS)
        if held == fraction.instead:
            continue
        if held != fraction.was:
            msg = (f"{row.mrn} visit {row.at} panel {row.panel} metric {fraction.metric} "
                   f"reads {held!r}, not {fraction.was!r}")
            raise ValueError(msg)
        metrics[fraction.metric][WHERE_THE_VALUE_IS] = fraction.instead
        written += 1
    return written


def the_quotes_followed(event: Dict[str, Any], rows: Tuple[AsTheQuoteFollows, ...]) -> int:
    """Substitute every quoted share of one field at once, in place.

    Counted against the field as it stands and then made through a placeholder, so no substitution
    can read another's output.

    Args:
        event: The visit whose note is rewritten in place.
        rows: Every measured quotation of one field of that visit.

    Returns:
        How many quotations were substituted.

    Raises:
        ValueError: If a field does not quote a share as often as it was measured to.
    """
    note = (event.get("note") or {}).get("note") or {}
    key = rows[0].field.partition(".")[2]
    text = note.get(key) or ""
    if all(text.count(one.was) == one.times for one in rows):
        pass
    elif all(text.count(one.instead) >= one.times for one in rows):
        return 0
    else:
        wrong = next(one for one in rows if text.count(one.was) != one.times)
        msg = (f"{wrong.mrn} visit {wrong.at} {key} says {wrong.was!r} "
               f"{text.count(wrong.was)} times, not {wrong.times}")
        raise ValueError(msg)
    for position, one in enumerate(rows):
        text = text.replace(one.was, f"\x00{position}\x00")
    for position, one in enumerate(rows):
        text = text.replace(f"\x00{position}\x00", one.instead)
    note[key] = text
    return len(rows)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Make one cohort's differentials sum to a hundred.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for row in AS_THE_DIFFERENTIAL_SUMS_TO_A_HUNDRED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written = summed(event, row)
        if written:
            counts["a fraction rewritten as its own share"] = counts.get(
                "a fraction rewritten as its own share", 0) + written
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
            counts["a sentence quoting a share that moved"] = counts.get(
                "a sentence quoting a share that moved", 0) + followed
    if counts and not dry_run:
        write(path, chart)
    return counts


def main() -> None:
    """Let every five-part differential sum to a hundred."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
