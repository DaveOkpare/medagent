"""Let a filtration rate be the one the race-free equation gives.

An estimated glomerular filtration rate is computed from a creatinine, an age and a sex, and the
corpus computes it: of the 4,449 adult pairs where the two figures can be compared and the answer
is not simply "over ninety", 4,099 agreed with CKD-EPI 2021 within a tenth before this pass and all
of them do after it. That is also the equation `data/derived_results.filtration_rate` implements,
and it beats CKD-EPI 2009 and MDRD on the corpus's own numbers.

Of the 350 that disagreed, 213 disagreed the same way: the recorded rate was the race-free answer
multiplied by 1.159, which is the Black-race coefficient CKD-EPI 2021 removed. The ratios cluster
between 1.22 and 1.25 once rounding is allowed for, and no other equation explains them. In a
cohort of African patients that is not a rounding difference. It is the bias the 2021 equation was
published to remove, because reading a Black patient's kidneys as working better than they are
delays referral, delays transplant listing and delays dialysis. The other 137 scattered either way
by between a tenth and a quarter with no single explanation, which is a rate written rather than
computed.

All 350 now read what their own creatinine gives, and three things follow them.

Thirty-one sentences cite a rate that moved and are substituted with it. Only sentences naming the
rate are touched: the figure is read beside "eGFR", "glomerular filtration rate" or "mL/min", which
leaves out the thirty-nine places where the same integer was an unrelated number.

Two clinical statements answer to a rate rather than quoting it. PT000054's visit 2 assessed
"Chronic kidney disease, stage 1" from a rate of 95; at 82 that is stage 2, which is where her own
visit 1 already staged her. And PT000200's plan read "Hold metformin until eGFR >38", a threshold
written from the patient's own mistaken rate; it becomes 45, the band above which metformin needs
no caution, so the instruction is a guideline rather than an echo.

The flags follow too: `let_each_result_be_flagged_by_its_own_range` corrected 44 after this pass.

What does not follow is the staging of the records that state one. Fifteen notes name a CKD stage
and 161 rates cross a band, but a stage is assigned on a reduction persisting three months, so a
single visit's rate crossing a boundary does not restage a patient. PT000383's chart says so itself
-- "cardiorenal syndrome (rising creatinine, falling eGFR)" beside a stage 3 that its own rates dip
below. The three notes that looked like they claimed normal kidneys beside a rate under sixty turned
out to be a plan instruction, a trend statement and a twelve-hourly monitoring note, none of them a
claim that the kidneys were normal.

Children are left alone. CKD-EPI is an adult equation -- it reads a two-month-old at 194 mL/min --
and the corpus's 896 paediatric pairs match neither it nor the Schwartz formula consistently, so
there is nothing to recompute them against.

Usage:
    python src/sampling/let_a_filtration_rate_be_race_free.py [--dry-run]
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
# What the retired coefficient multiplied a Black patient's rate by.
THE_COEFFICIENT_THAT_WAS_REMOVED = 1.159


class AsTheRateIsRecomputed(NamedTuple):
    """One filtration rate carrying the coefficient the 2021 equation removed."""

    mrn: str
    at: int
    panel: int
    metric: int
    was: str
    instead: str


AS_THE_RATE_IS_RECOMPUTED: Dict[str, Tuple[AsTheRateIsRecomputed, ...]] = {
    "train": (
        AsTheRateIsRecomputed("PT000049", 16, 21, 7,
                              "40 mL/min/1.73m2", "36 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000069", 9, 0, 6,
                              "53 mL/min/1.73m2", "45 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000069", 10, 2, 6,
                              "53 mL/min/1.73m2", "45 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000098", 6, 0, 2,
                              "78 mL/min/1.73m2", "67 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000136", 20, 1, 6,
                              "55 mL/min/1.73m2", "48 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000190", 12, 1, 8,
                              "58 mL/min/1.73m2", "49 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000222", 15, 0, 6,
                              "28 mL/min/1.73m2", "23 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000240", 11, 2, 8,
                              "57 mL/min/1.73m2", "49 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000240", 24, 1, 6,
                              "37 mL/min/1.73m2", "33 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000250", 11, 0, 7,
                              "25 mL/min/1.73m2", "20 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000288", 6, 1, 1,
                              "58 mL/min/1.73m2", "48 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000364", 12, 3, 7,
                              "55 mL/min/1.73m²", "48 mL/min/1.73m²"),
        AsTheRateIsRecomputed("PT000405", 11, 14, 6,
                              "70 mL/min/1.73m2", "61 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000458", 16, 14, 6,
                              "78 mL/min/1.73m2", "64 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000191", 2, 1, 6,
                              "37 mL/min/1.73m2", "31 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000787", 1, 3, 6,
                              "89 mL/min/1.73m2", "81 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000796", 1, 0, 6,
                              "38 mL/min/1.73m2", "32 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000796", 1, 1, 6,
                              "55 mL/min/1.73m2", "48 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000796", 1, 4, 6,
                              "87 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000844", 1, 5, 6,
                              "78 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000844", 1, 6, 6,
                              "78 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000844", 1, 7, 6,
                              "78 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000844", 1, 8, 6,
                              "78 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000844", 1, 9, 6,
                              "78 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000885", 1, 12, 6,
                              "51 mL/min/1.73m2", "45 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000885", 1, 14, 6,
                              "74 mL/min/1.73m2", "65 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000885", 1, 15, 6,
                              "86 mL/min/1.73m2", "75 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000900", 1, 2, 6,
                              "86 mL/min/1.73m2", "70 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000926", 2, 3, 6,
                              "89 mL/min/1.73m2", "75 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001005", 1, 0, 6,
                              "26 mL/min/1.73m2", "22 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001018", 1, 4, 6,
                              "71 mL/min/1.73m2", "61 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001018", 1, 5, 6,
                              "78 mL/min/1.73m2", "66 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001018", 1, 6, 6,
                              "78 mL/min/1.73m2", "66 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001018", 1, 7, 6,
                              "78 mL/min/1.73m2", "66 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001064", 1, 0, 6,
                              "87 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001064", 2, 0, 6,
                              "87 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001122", 1, 4, 6,
                              "27 mL/min/1.73m2", "23 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001122", 1, 5, 6,
                              "37 mL/min/1.73m2", "31 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001122", 1, 6, 6,
                              "37 mL/min/1.73m2", "32 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001122", 1, 7, 6,
                              "37 mL/min/1.73m2", "32 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001177", 1, 1, 6,
                              "59 mL/min/1.73m2", "52 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001177", 1, 2, 6,
                              "84 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001203", 1, 14, 6,
                              "39 mL/min/1.73m2", "34 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001229", 1, 1, 6,
                              "58 mL/min/1.73m2", "52 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001285", 1, 7, 6,
                              "59 mL/min/1.73m2", "50 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001285", 1, 8, 6,
                              "59 mL/min/1.73m2", "49 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001286", 1, 0, 6,
                              "38 mL/min/1.73m2", "34 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001286", 1, 2, 6,
                              "59 mL/min/1.73m2", "53 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001298", 1, 16, 6,
                              "73 mL/min/1.73m2", "64 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001298", 1, 18, 6,
                              "78 mL/min/1.73m2", "69 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001304", 1, 6, 6,
                              "102 mL/min/1.73m2", "90 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001304", 1, 8, 6,
                              "102 mL/min/1.73m2", "90 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 1, 2, 6,
                              "82 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 1, 5, 6,
                              "81 mL/min/1.73m2", "72 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 1, 6, 6,
                              "81 mL/min/1.73m2", "72 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 2, 4, 6,
                              "78 mL/min/1.73m2", "69 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 2, 5, 6,
                              "78 mL/min/1.73m2", "69 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 2, 6, 6,
                              "82 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 2, 7, 6,
                              "78 mL/min/1.73m2", "69 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 2, 9, 6,
                              "78 mL/min/1.73m2", "69 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001354", 1, 15, 6,
                              "53 mL/min/1.73m2", "47 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001366", 1, 2, 6,
                              "43 mL/min/1.73m2", "39 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001378", 1, 9, 6,
                              "83 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001378", 1, 10, 6,
                              "83 mL/min/1.73m2", "72 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001378", 1, 11, 6,
                              "83 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001384", 1, 3, 6,
                              "88 mL/min/1.73m2", "74 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001119", 1, 7, 6,
                              "73 mL/min/1.73m2", "65 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000005", 2, 0, 6,
                              "51 mL/min/1.73m2", "59 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000013", 5, 2, 1,
                              "66 mL/min/1.73m2", "80 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000018", 7, 3, 6,
                              "68 mL/min/1.73m2", "58 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000031", 19, 1, 2,
                              "33 mL/min/1.73m2", "28 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000031", 19, 3, 2,
                              "45 mL/min/1.73m2", "38 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000045", 12, 1, 6,
                              "31 mL/min/1.73m2", "35 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000045", 12, 4, 6,
                              "56 mL/min/1.73m2", "66 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000045", 27, 1, 6,
                              "78 mL/min/1.73m2", "87 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000054", 1, 3, 1,
                              "80 mL/min/1.73m²", "72 mL/min/1.73m²"),
        AsTheRateIsRecomputed("PT000054", 2, 2, 1,
                              "95 mL/min/1.73m²", "82 mL/min/1.73m²"),
        AsTheRateIsRecomputed("PT000056", 24, 5, 2,
                              "34 mL/min/1.73m2", "29 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000056", 24, 6, 6,
                              "32 mL/min/1.73m2", "26 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000056", 24, 10, 2,
                              "42 mL/min/1.73m2", "49 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000057", 21, 0, 2,
                              "37 mL/min/1.73m2", "32 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000096", 10, 12, 7,
                              "72 mL/min/1.73m2", "81 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000118", 16, 1, 6,
                              "29 mL/min/1.73m2", "32 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000118", 29, 0, 7,
                              "77 mL/min/1.73m2", "86 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000124", 6, 1, 1,
                              "29 mL/min/1.73m2", "33 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000124", 11, 2, 6,
                              "28 mL/min/1.73m2", "23 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000136", 14, 13, 6,
                              "48 mL/min/1.73m2", "54 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000146", 10, 0, 7,
                              "93 mL/min/1.73m2", "77 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000195", 10, 0, 9,
                              "47 mL/min/1.73m2", "40 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000195", 25, 1, 6,
                              "54 mL/min/1.73m2", "64 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000200", 11, 0, 7,
                              "38 mL/min/1.73m2", "43 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000210", 13, 1, 6,
                              "27 mL/min/1.73m2", "32 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000210", 17, 32, 7,
                              "63 mL/min/1.73m2", "54 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000210", 17, 34, 7,
                              "53 mL/min/1.73m2", "63 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000211", 10, 0, 7,
                              "31 mL/min/1.73m2", "26 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000211", 11, 0, 8,
                              "37 mL/min/1.73m2", "42 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000211", 11, 4, 8,
                              "33 mL/min/1.73m2", "29 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000211", 13, 0, 6,
                              "35 mL/min/1.73m2", "29 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000220", 23, 15, 6,
                              "45 mL/min/1.73m2", "38 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000220", 23, 16, 6,
                              "45 mL/min/1.73m2", "52 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000222", 20, 0, 6,
                              "28 mL/min/1.73m2", "33 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000223", 6, 0, 1,
                              "51 mL/min/1.73m2", "45 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000223", 14, 2, 1,
                              "50 mL/min/1.73m2", "43 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000235", 3, 3, 6,
                              "78 mL/min/1.73m2", "69 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000240", 11, 0, 8,
                              "33 mL/min/1.73m2", "28 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000240", 11, 1, 8,
                              "45 mL/min/1.73m2", "53 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000240", 11, 3, 8,
                              "70 mL/min/1.73m2", "63 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000242", 22, 6, 6,
                              "60 mL/min/1.73m2", "72 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000255", 18, 1, 7,
                              "40 mL/min/1.73m2", "48 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000288", 17, 8, 2,
                              "17 mL/min/1.73m2", "20 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000291", 10, 14, 3,
                              "68 mL/min/1.73m2", "57 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000291", 10, 15, 3,
                              "78 mL/min/1.73m2", "66 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000291", 10, 16, 3,
                              "85 mL/min/1.73m2", "74 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000291", 10, 17, 3,
                              "93 mL/min/1.73m2", "78 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000291", 10, 18, 3,
                              "93 mL/min/1.73m2", "78 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000296", 4, 0, 1,
                              "39 mL/min/1.73m2", "43 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000296", 6, 1, 1,
                              "22 mL/min/1.73m2", "25 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000296", 17, 0, 1,
                              "19 mL/min/1.73m2", "22 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000296", 27, 0, 1,
                              "19 mL/min/1.73m2", "22 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000301", 12, 1, 6,
                              "26 mL/min/1.73m2", "31 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000301", 13, 5, 2,
                              "26 mL/min/1.73m2", "30 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000301", 13, 7, 2,
                              "26 mL/min/1.73m2", "30 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000311", 4, 13, 6,
                              "70 mL/min/1.73m2", "57 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000314", 4, 0, 7,
                              "68 mL/min/1.73m2", "78 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000314", 6, 0, 7,
                              "68 mL/min/1.73m2", "78 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000314", 9, 0, 3,
                              "68 mL/min/1.73m2", "77 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000314", 15, 2, 7,
                              "95 mL/min/1.73m2", "85 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000314", 19, 0, 7,
                              "68 mL/min/1.73m2", "76 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000314", 20, 0, 7,
                              "68 mL/min/1.73m2", "76 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000314", 23, 1, 7,
                              "68 mL/min/1.73m2", "76 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000314", 26, 0, 7,
                              "68 mL/min/1.73m2", "76 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000321", 7, 0, 2,
                              "85 mL/min/1.73m2", "99 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000321", 16, 2, 6,
                              "55 mL/min/1.73m2", "49 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000321", 21, 3, 6,
                              "61 mL/min/1.73m2", "54 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000342", 1, 0, 7,
                              "71 mL/min/1.73m2", "83 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000342", 7, 0, 2,
                              "95 mL/min/1.73m2", "83 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000342", 10, 0, 7,
                              "30 mL/min/1.73m2", "35 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000342", 10, 1, 7,
                              "51 mL/min/1.73m2", "60 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000342", 13, 1, 7,
                              "71 mL/min/1.73m2", "80 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000348", 23, 2, 1,
                              "95 mL/min/1.73m2", "78 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000354", 21, 0, 6,
                              "37 mL/min/1.73m2", "31 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000364", 12, 2, 7,
                              "45 mL/min/1.73m²", "38 mL/min/1.73m²"),
        AsTheRateIsRecomputed("PT000383", 2, 0, 1,
                              "38 mL/min/1.73m2", "33 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000383", 4, 0, 1,
                              "38 mL/min/1.73m2", "33 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000383", 18, 7, 6,
                              "35 mL/min/1.73m2", "29 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000383", 22, 8, 1,
                              "35 mL/min/1.73m2", "30 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000383", 22, 12, 6,
                              "35 mL/min/1.73m2", "29 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000383", 22, 13, 1,
                              "35 mL/min/1.73m2", "30 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000383", 27, 2, 1,
                              "35 mL/min/1.73m2", "30 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000406", 2, 0, 3,
                              "70 mL/min/1.73m2", "87 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000406", 17, 0, 6,
                              "32 mL/min/1.73m2", "27 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000417", 6, 1, 6,
                              "36 mL/min/1.73m2", "31 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000435", 16, 14, 6,
                              "55 mL/min/1.73m2", "64 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000441", 7, 0, 2,
                              "85 mL/min/1.73m2", "102 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000446", 18, 2, 6,
                              "42 mL/min/1.73m2", "36 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000457", 6, 0, 3,
                              "80 mL/min/1.73m2", "72 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000475", 1, 0, 6,
                              "65 mL/min/1.73m2", "76 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000475", 2, 0, 1,
                              "65 mL/min/1.73m2", "75 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000483", 9, 1, 6,
                              "96 mL/min/1.73m2", "86 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000494", 25, 0, 6,
                              "26 mL/min/1.73m2", "31 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000721", 2, 1, 7,
                              "68 mL/min/1.73m2", "77 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000730", 2, 3, 6,
                              "47 mL/min/1.73m2", "38 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000787", 1, 1, 6,
                              "36 mL/min/1.73m2", "33 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000787", 1, 4, 6,
                              "94 mL/min/1.73m2", "85 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000791", 1, 0, 6,
                              "33 mL/min/1.73m2", "37 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000792", 1, 5, 6,
                              "85 mL/min/1.73m2", "95 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000796", 1, 2, 6,
                              "49 mL/min/1.73m2", "42 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000796", 1, 3, 6,
                              "69 mL/min/1.73m2", "58 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000796", 1, 5, 6,
                              "100 mL/min/1.73m2", "83 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000806", 1, 8, 6,
                              "65 mL/min/1.73m2", "59 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000806", 1, 9, 6,
                              "65 mL/min/1.73m2", "59 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000806", 1, 10, 6,
                              "65 mL/min/1.73m2", "59 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000819", 1, 0, 6,
                              "48 mL/min/1.73m2", "39 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000819", 1, 1, 6,
                              "69 mL/min/1.73m2", "57 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000819", 1, 2, 6,
                              "100 mL/min/1.73m2", "82 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000819", 2, 0, 6,
                              "48 mL/min/1.73m2", "40 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000825", 1, 0, 6,
                              "88 mL/min/1.73m2", "100 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000829", 1, 3, 6,
                              "81 mL/min/1.73m2", "94 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000829", 1, 5, 6,
                              "82 mL/min/1.73m2", "95 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000829", 1, 6, 6,
                              "84 mL/min/1.73m2", "97 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000829", 1, 8, 6,
                              "85 mL/min/1.73m2", "97 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000829", 1, 9, 6,
                              "86 mL/min/1.73m2", "97 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000832", 1, 2, 6,
                              "83 mL/min/1.73m2", "98 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000832", 1, 3, 6,
                              "84 mL/min/1.73m2", "98 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000832", 1, 5, 6,
                              "86 mL/min/1.73m2", "99 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000832", 1, 6, 6,
                              "86 mL/min/1.73m2", "99 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000832", 1, 8, 6,
                              "86 mL/min/1.73m2", "99 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000865", 1, 1, 6,
                              "31 mL/min/1.73m2", "37 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000885", 1, 13, 6,
                              "49 mL/min/1.73m2", "42 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000902", 1, 3, 6,
                              "86 mL/min/1.73m2", "74 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000902", 1, 4, 6,
                              "86 mL/min/1.73m2", "74 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000902", 1, 6, 6,
                              "86 mL/min/1.73m2", "74 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000902", 1, 7, 6,
                              "86 mL/min/1.73m2", "74 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000902", 1, 9, 6,
                              "86 mL/min/1.73m2", "74 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000915", 1, 4, 6,
                              "91 mL/min/1.73m2", "74 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000915", 1, 5, 6,
                              "90 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000915", 1, 6, 6,
                              "91 mL/min/1.73m2", "74 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000915", 1, 7, 6,
                              "91 mL/min/1.73m2", "74 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000915", 1, 8, 6,
                              "91 mL/min/1.73m2", "74 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000926", 1, 3, 6,
                              "90 mL/min/1.73m2", "77 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000933", 1, 1, 6,
                              "105 mL/min/1.73m2", "89 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000948", 1, 1, 6,
                              "37 mL/min/1.73m2", "33 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000983", 1, 15, 6,
                              "79 mL/min/1.73m2", "94 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000983", 1, 16, 6,
                              "80 mL/min/1.73m2", "96 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000983", 1, 17, 6,
                              "80 mL/min/1.73m2", "96 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000983", 1, 18, 6,
                              "80 mL/min/1.73m2", "96 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000983", 1, 19, 6,
                              "80 mL/min/1.73m2", "96 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001014", 1, 1, 6,
                              "60 mL/min/1.73m2", "70 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001018", 1, 3, 6,
                              "62 mL/min/1.73m2", "55 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001030", 1, 16, 6,
                              "77 mL/min/1.73m2", "92 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001053", 1, 9, 5,
                              "85 mL/min/1.73m2", "96 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001053", 1, 13, 5,
                              "85 mL/min/1.73m2", "96 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001076", 1, 3, 6,
                              "101 mL/min/1.73m2", "87 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001076", 1, 6, 6,
                              "101 mL/min/1.73m2", "87 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001076", 2, 7, 6,
                              "103 mL/min/1.73m2", "88 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001076", 2, 8, 6,
                              "102 mL/min/1.73m2", "88 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001076", 2, 9, 6,
                              "102 mL/min/1.73m2", "88 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001100", 1, 2, 6,
                              "98 mL/min/1.73m2", "87 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001108", 1, 12, 6,
                              "40 mL/min/1.73m2", "45 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001108", 1, 13, 6,
                              "40 mL/min/1.73m2", "45 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001108", 1, 14, 6,
                              "40 mL/min/1.73m2", "45 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001108", 1, 15, 6,
                              "40 mL/min/1.73m2", "45 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001108", 1, 16, 6,
                              "40 mL/min/1.73m2", "45 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001122", 1, 8, 6,
                              "102 mL/min/1.73m2", "85 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001130", 1, 2, 3,
                              "100", "82"),
        AsTheRateIsRecomputed("PT001136", 1, 2, 6,
                              "71 mL/min/1.73m2", "85 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001136", 1, 3, 6,
                              "70 mL/min/1.73m2", "84 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001158", 1, 3, 6,
                              "88 mL/min/1.73m2", "101 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001158", 1, 4, 6,
                              "83 mL/min/1.73m2", "95 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001158", 1, 5, 6,
                              "88 mL/min/1.73m2", "101 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001158", 1, 6, 6,
                              "87 mL/min/1.73m2", "99 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001177", 1, 0, 6,
                              "32 mL/min/1.73m2", "29 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001182", 1, 5, 6,
                              "101 mL/min/1.73m2", "84 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001190", 1, 1, 6,
                              "28 mL/min/1.73m2", "32 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001190", 1, 2, 6,
                              "36 mL/min/1.73m2", "40 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001190", 1, 3, 6,
                              "36 mL/min/1.73m2", "43 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001210", 1, 1, 6,
                              "80 mL/min/1.73m2", "89 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001210", 1, 7, 6,
                              "80 mL/min/1.73m2", "89 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001210", 1, 8, 6,
                              "80 mL/min/1.73m2", "89 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001210", 1, 9, 6,
                              "80 mL/min/1.73m2", "89 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001210", 1, 10, 6,
                              "80 mL/min/1.73m2", "89 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001221", 1, 1, 6,
                              "95 mL/min/1.73m2", "81 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001223", 1, 1, 6,
                              "71 mL/min/1.73m2", "84 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001223", 1, 5, 6,
                              "71 mL/min/1.73m2", "84 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001244", 1, 2, 6,
                              "27 mL/min/1.73m2", "30 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001252", 1, 2, 6,
                              "52 mL/min/1.73m2", "60 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001263", 1, 3, 7,
                              "73 mL/min/1.73m2", "59 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001269", 1, 1, 6,
                              "71 mL/min/1.73m2", "80 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001269", 1, 9, 6,
                              "71 mL/min/1.73m2", "80 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001269", 1, 10, 6,
                              "71 mL/min/1.73m2", "80 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001269", 1, 11, 6,
                              "71 mL/min/1.73m2", "80 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001269", 1, 12, 6,
                              "74 mL/min/1.73m2", "84 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001269", 1, 13, 6,
                              "77 mL/min/1.73m2", "87 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001276", 1, 0, 6,
                              "38 mL/min/1.73m2", "31 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001286", 1, 1, 6,
                              "47 mL/min/1.73m2", "42 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001298", 1, 17, 6,
                              "76 mL/min/1.73m2", "66 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001304", 1, 7, 6,
                              "102 mL/min/1.73m2", "88 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001326", 1, 13, 6,
                              "39 mL/min/1.73m2", "46 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001326", 1, 14, 6,
                              "74 mL/min/1.73m2", "87 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001326", 1, 15, 6,
                              "74 mL/min/1.73m2", "87 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001326", 1, 16, 6,
                              "74 mL/min/1.73m2", "87 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001326", 1, 17, 6,
                              "74 mL/min/1.73m2", "87 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 1, 3, 6,
                              "61 mL/min/1.73m2", "54 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 1, 4, 6,
                              "76 mL/min/1.73m2", "67 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 2, 8, 6,
                              "76 mL/min/1.73m2", "67 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 2, 10, 6,
                              "76 mL/min/1.73m2", "67 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001352", 1, 2, 6,
                              "53 mL/min/1.73m2", "62 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001364", 2, 5, 6,
                              "84 mL/min/1.73m2", "96 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001364", 2, 12, 6,
                              "84 mL/min/1.73m2", "96 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001387", 1, 7, 3,
                              "63 mL/min/1.73m2", "55 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001392", 1, 6, 3,
                              "90 mL/min/1.73m2", "80 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001392", 1, 7, 3,
                              "90 mL/min/1.73m2", "80 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001392", 1, 9, 3,
                              "90 mL/min/1.73m2", "80 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001403", 1, 14, 6,
                              "70 mL/min/1.73m²", "84 mL/min/1.73m²"),
    ),
    "eval": (
        AsTheRateIsRecomputed("EV000083", 1, 1, 6,
                              "88 mL/min/1.73m²", "71 mL/min/1.73m²"),
        AsTheRateIsRecomputed("EV000119", 2, 2, 6,
                              "78 mL/min/1.73m2", "69 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000119", 7, 3, 6,
                              "85 mL/min/1.73m2", "72 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000119", 7, 4, 6,
                              "86 mL/min/1.73m2", "72 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000144", 1, 2, 6,
                              "85 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000172", 14, 2, 6,
                              "78 mL/min/1.73m²", "64 mL/min/1.73m²"),
        AsTheRateIsRecomputed("EV000220", 2, 2, 6,
                              "85 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000392", 1, 4, 6,
                              "73 mL/min/1.73m2", "61 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000392", 1, 5, 6,
                              "75 mL/min/1.73m2", "63 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000392", 1, 6, 6,
                              "78 mL/min/1.73m2", "64 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000436", 1, 1, 6,
                              "80 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000460", 1, 0, 6,
                              "23 mL/min/1.73m2", "20 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000460", 1, 1, 6,
                              "23 mL/min/1.73m2", "20 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000467", 1, 12, 6,
                              "70 mL/min/1.73m2", "62 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000467", 1, 13, 6,
                              "73 mL/min/1.73m2", "62 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000467", 1, 14, 6,
                              "73 mL/min/1.73m2", "62 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000491", 1, 5, 6,
                              "72 mL/min/1.73m2", "65 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000491", 1, 6, 6,
                              "72 mL/min/1.73m2", "63 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000011", 5, 3, 6,
                              "31 mL/min/1.73m2", "38 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000011", 5, 4, 6,
                              "31 mL/min/1.73m2", "38 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000040", 1, 2, 6,
                              "68 mL/min/1.73m2", "82 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000046", 9, 2, 6,
                              "95 ml/min/1.73m2", "81 ml/min/1.73m2"),
        AsTheRateIsRecomputed("EV000046", 9, 3, 6,
                              "98 ml/min/1.73m2", "87 ml/min/1.73m2"),
        AsTheRateIsRecomputed("EV000054", 1, 0, 6,
                              "42 mL/min/1.73m2", "35 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000085", 2, 1, 6,
                              "95 mL/min/1.73m²", "77 mL/min/1.73m²"),
        AsTheRateIsRecomputed("EV000088", 13, 4, 6,
                              "50 mL/min/1.73m2", "59 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000104", 7, 2, 6,
                              "95 ml/min/1.73m2", "85 ml/min/1.73m2"),
        AsTheRateIsRecomputed("EV000104", 9, 4, 6,
                              "95 mL/min/1.73m2", "85 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000104", 9, 5, 6,
                              "95 mL/min/1.73m2", "85 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000104", 9, 6, 6,
                              "95 mL/min/1.73m2", "85 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000104", 9, 7, 6,
                              "95 mL/min/1.73m2", "85 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000104", 9, 8, 6,
                              "95 mL/min/1.73m2", "85 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000104", 10, 2, 6,
                              "95 mL/min/1.73m2", "85 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000104", 10, 7, 6,
                              "94 mL/min/1.73m2", "85 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000104", 10, 9, 6,
                              "94 mL/min/1.73m2", "85 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000114", 9, 2, 3,
                              "35 mL/min/1.73m2", "40 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000119", 12, 2, 6,
                              "95 mL/min/1.73m2", "83 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000123", 4, 1, 6,
                              "49 mL/min/1.73m2", "43 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000124", 6, 3, 6,
                              "95 mL/min/1.73m²", "85 mL/min/1.73m²"),
        AsTheRateIsRecomputed("EV000151", 2, 1, 6,
                              "≥90 mL/min/1.73m²", "≥80 mL/min/1.73m²"),
        AsTheRateIsRecomputed("EV000172", 8, 2, 6,
                              "55 mL/min/1.73m²", "64 mL/min/1.73m²"),
        AsTheRateIsRecomputed("EV000172", 9, 2, 6,
                              "78 mL/min/1.73m2", "65 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000173", 12, 4, 6,
                              "92 mL/min/1.73m2", "74 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000173", 12, 5, 6,
                              "95 mL/min/1.73m2", "83 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000220", 3, 1, 6,
                              "92 mL/min/1.73m2", "82 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000237", 2, 0, 6,
                              "90 mL/min/1.73m²", "78 mL/min/1.73m²"),
        AsTheRateIsRecomputed("EV000237", 3, 2, 6,
                              "90 mL/min/1.73m2", "78 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000248", 2, 1, 6,
                              "68 mL/min/1.73m2", "54 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000272", 1, 1, 6,
                              "95 mL/min/1.73m2", "80 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000323", 4, 2, 6,
                              "72 mL/min/1.73m2", "82 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000392", 1, 2, 6,
                              "64 mL/min/1.73m2", "53 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000392", 1, 3, 6,
                              "68 mL/min/1.73m2", "56 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000394", 1, 1, 6,
                              "26 mL/min/1.73m2", "30 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000394", 2, 1, 6,
                              "32 mL/min/1.73m2", "37 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000394", 2, 2, 6,
                              "45 mL/min/1.73m2", "52 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000394", 2, 3, 6,
                              "45 mL/min/1.73m2", "52 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000394", 2, 6, 6,
                              "65 mL/min/1.73m2", "76 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000394", 2, 7, 6,
                              "69 mL/min/1.73m2", "80 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000394", 2, 8, 6,
                              "72 mL/min/1.73m2", "84 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000408", 1, 14, 6,
                              "70 ml/min/1.73m²", "58 ml/min/1.73m²"),
        AsTheRateIsRecomputed("EV000426", 1, 2, 6,
                              "64 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000427", 1, 6, 6,
                              "103 mL/min/1.73m2", "89 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000467", 1, 11, 6,
                              "52 mL/min/1.73m2", "44 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000471", 1, 4, 6,
                              "85 mL/min/1.73m2", "101 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000471", 1, 5, 6,
                              "86 mL/min/1.73m2", "102 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000478", 1, 2, 6,
                              "41 mL/min/1.73m2", "46 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000481", 1, 2, 4,
                              "81 mL/min/1.73m2", "90 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000484", 1, 5, 6,
                              "64 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000484", 1, 6, 6,
                              "65 mL/min/1.73m2", "72 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000484", 1, 7, 6,
                              "65 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000487", 2, 1, 6,
                              "26 mL/min/1.73m2", "30 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000487", 2, 2, 6,
                              "26 mL/min/1.73m2", "30 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000487", 2, 3, 6,
                              "26 mL/min/1.73m2", "30 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000487", 2, 4, 6,
                              "26 mL/min/1.73m2", "30 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000487", 2, 5, 6,
                              "26 mL/min/1.73m2", "30 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000487", 2, 6, 6,
                              "26 mL/min/1.73m2", "30 mL/min/1.73m2"),
    ),
}


class AsTheQuoteFollows(NamedTuple):
    """One sentence citing a filtration rate that moved, and how often it says it."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str
    times: int


AS_THE_QUOTE_FOLLOWS: Dict[str, Tuple[AsTheQuoteFollows, ...]] = {
    "train": (
        AsTheQuoteFollows("PT000031", 19, "assessment",
                          "eGFR 45", "eGFR 38", 1),
        AsTheQuoteFollows("PT000054", 2, "assessment",
                          "eGFR 95", "eGFR 82", 1),
        AsTheQuoteFollows("PT000124", 6, "plan",
                          "eGFR 29", "eGFR 33", 1),
        AsTheQuoteFollows("PT000223", 6, "assessment",
                          "eGFR 51", "eGFR 45", 1),
        AsTheQuoteFollows("PT000223", 14, "assessment",
                          "eGFR of 50", "eGFR of 43", 1),
        AsTheQuoteFollows("PT000296", 4, "objective",
                          "eGFR 39", "eGFR 43", 1),
        AsTheQuoteFollows("PT000296", 6, "assessment",
                          "eGFR of 22", "eGFR of 25", 1),
        AsTheQuoteFollows("PT000296", 17, "objective",
                          "eGFR 19", "eGFR 22", 1),
        AsTheQuoteFollows("PT000296", 27, "objective",
                          "eGFR 19", "eGFR 22", 1),
        AsTheQuoteFollows("PT000301", 13, "daily_notes",
                          "eGFR 26", "eGFR 30", 1),
        AsTheQuoteFollows("PT000321", 16, "objective",
                          "glomerular filtration rate of roughly 55", "glomerular filtration rate of roughly 49", 1),
        AsTheQuoteFollows("PT000348", 23, "objective",
                          "eGFR 95", "eGFR 78", 1),
        AsTheQuoteFollows("PT000383", 2, "assessment",
                          "eGFR 38", "eGFR 33", 1),
        AsTheQuoteFollows("PT000383", 2, "objective",
                          "eGFR 38", "eGFR 33", 1),
        AsTheQuoteFollows("PT000383", 4, "assessment",
                          "eGFR 38", "eGFR 33", 1),
        AsTheQuoteFollows("PT000383", 27, "assessment",
                          "eGFR ~35", "eGFR ~30", 1),
        AsTheQuoteFollows("PT000383", 27, "objective",
                          "eGFR 35", "eGFR 30", 1),
        AsTheQuoteFollows("PT000446", 18, "objective",
                          "glomerular filtration rate of 42", "glomerular filtration rate of 36", 1),
        AsTheQuoteFollows("PT000475", 1, "assessment",
                          "eGFR 65", "eGFR 76", 1),
        AsTheQuoteFollows("PT001130", 1, "hospital_course_narrative",
                          "eGFR rose from 100", "eGFR rose from 82", 1),
        AsTheQuoteFollows("PT001392", 1, "hospital_course_narrative",
                          "eGFR 90", "eGFR 80", 2),
    ),
    "eval": (
        AsTheQuoteFollows("EV000011", 5, "daily_notes",
                          "eGFR 31", "eGFR 38", 2),
        AsTheQuoteFollows("EV000054", 1, "assessment",
                          "eGFR 42", "eGFR 35", 1),
        AsTheQuoteFollows("EV000248", 2, "assessment",
                          "eGFR 68", "eGFR 54", 1),
        AsTheQuoteFollows("EV000248", 2, "objective",
                          "glomerular filtration rate 68", "glomerular filtration rate 54", 1),
        AsTheQuoteFollows("EV000394", 2, "assessment",
                          "72 mL/min", "84 mL/min", 1),
        AsTheQuoteFollows("EV000394", 2, "daily_notes",
                          "32 mL/min", "37 mL/min", 1),
        AsTheQuoteFollows("EV000394", 2, "daily_notes",
                          "45 mL/min", "52 mL/min", 1),
        AsTheQuoteFollows("EV000394", 2, "daily_notes",
                          "65 mL/min", "76 mL/min", 1),
        AsTheQuoteFollows("EV000394", 2, "daily_notes",
                          "69 mL/min", "80 mL/min", 1),
        AsTheQuoteFollows("EV000394", 2, "daily_notes",
                          "72 mL/min", "84 mL/min", 1),
    ),
}


class AsTheReadingFollows(NamedTuple):
    """One clinical statement that answers to a rate rather than quoting it."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str
    because: str


AS_THE_READING_FOLLOWS: Dict[str, Tuple[AsTheReadingFollows, ...]] = {
    "train": (
        AsTheReadingFollows(
            "PT000054", 2, "assessment",
            "Chronic kidney disease, stage\u202f1", "Chronic kidney disease, stage\u202f2",
            "a rate of 82 is stage 2, and visit 1 already staged her there"),
        AsTheReadingFollows(
            "PT000200", 11, "plan",
            "Hold metformin until eGFR >38", "Hold metformin until eGFR >45",
            "a threshold written from the patient's own rate, set to the guideline band"),
    ),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_metric_at(event: Dict[str, Any], panel: int, metric: int) -> Optional[Dict[str, Any]]:
    """One metric of one panel of a visit, found by where it sits."""
    panels = event.get("lab_results") or []
    if panel >= len(panels):
        return None
    metrics = panels[panel].get("metrics") or []
    return metrics[metric] if metric < len(metrics) else None


def recomputed(event: Dict[str, Any], row: AsTheRateIsRecomputed) -> bool:
    """Write one filtration rate to the one its own creatinine gives, in place.

    Args:
        event: The visit whose panel is rewritten in place.
        row: Where the rate sits and the two readings of it.

    Returns:
        Whether the rate was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the metric is gone, or reads neither value.
    """
    metric = the_metric_at(event, row.panel, row.metric)
    if metric is None:
        msg = f"{row.mrn} visit {row.at} has no metric {row.metric} in panel {row.panel}"
        raise ValueError(msg)
    written = metric.get(WHERE_THE_VALUE_IS)
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} visit {row.at} reads {written!r}, not {row.was!r}"
        raise ValueError(msg)
    metric[WHERE_THE_VALUE_IS] = row.instead
    return True


def the_quotes_followed(event: Dict[str, Any], rows: Tuple[AsTheQuoteFollows, ...]) -> int:
    """Substitute every cited rate of one field at once, in place.

    Counted against the field as it stands and then made through a placeholder, so no substitution
    can read another's output, and a settled field is recognised by its new figures rather than by
    the absence of its old ones.

    Args:
        event: The visit whose note is rewritten in place.
        rows: Every measured quotation of one field of that visit.

    Returns:
        How many quotations were substituted.

    Raises:
        ValueError: If a field does not cite a figure as often as it was measured to.
    """
    note = (event.get("note") or {}).get("note") or {}
    field = rows[0].field
    written = note.get(field) or ""
    if all(written.count(row.was) == row.times for row in rows):
        pass
    elif all(written.count(row.instead) >= row.times for row in rows):
        return 0
    else:
        wrong = next(row for row in rows if written.count(row.was) != row.times)
        msg = (f"{wrong.mrn} visit {wrong.at} {field} says {wrong.was!r} "
               f"{written.count(wrong.was)} times, not {wrong.times}")
        raise ValueError(msg)
    for position, row in enumerate(rows):
        written = written.replace(row.was, f"\x00{position}\x00")
    for position, row in enumerate(rows):
        written = written.replace(f"\x00{position}\x00", row.instead)
    note[field] = written
    return len(rows)


def the_reading_followed(event: Dict[str, Any], row: AsTheReadingFollows) -> bool:
    """Write one clinical statement to what the recomputed rate makes it, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The field and the two readings of the statement.

    Returns:
        Whether the field was written, which is `False` once it already reads the new statement.

    Raises:
        ValueError: If the field says neither.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.instead in written:
        return False
    if row.was not in written:
        msg = f"{row.mrn} visit {row.at} {row.field} does not say {row.was!r}"
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Recompute one cohort's race-adjusted filtration rates.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for row in AS_THE_RATE_IS_RECOMPUTED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if recomputed(event, row):
            counts["a rate its own creatinine denies"] = counts.get(
                "a rate its own creatinine denies", 0) + 1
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
            counts["a sentence citing a rate that moved"] = counts.get(
                "a sentence citing a rate that moved", 0) + followed
    for reading in AS_THE_READING_FOLLOWS[cohort]:
        event = the_visit_at(chart.get(reading.mrn) or [], reading.at)
        if event is None:
            msg = f"No visit {reading.at} of {reading.mrn}"
            raise ValueError(msg)
        if the_reading_followed(event, reading):
            counts[reading.because] = counts.get(reading.because, 0) + 1
    if counts and not dry_run:
        write(path, chart)
    return counts


def main() -> None:
    """Let every filtration rate this pass measured be the race-free one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
