"""Let every named finding in a note answer to the figure stated beside it.

Thirteen clauses name an abnormality and then print the measurement that denies it. A child's
`mild neutrophilic leukocytosis (WBC 7 ×10⁹/L)` against a panel band of 5-12. A `mild
hyponatraemia (Na 136 mmol/L)` against a band of 135-145. Six patients `tachycardic` at 82 to 93
beats a minute. One problem list headed `Hyperglycaemia` over a random glucose of 3.1 mmol/L,
which is the opposite finding, and over a panel that measured 6 mmol/L.

The figure is almost always the chart's. Every pulse named here is the figure the observation
chart records at the round the clause describes -- PT001337's 90 bpm is the day 2 06:00 entry, and
PT000269's 85 bpm the day 2 06:00 entry -- so it is the word that goes, not the measurement. Three
exceptions: PT000893's arrival pulse is 73 at the vitals block and at the 00:00 round, and 85
appears nowhere in the record; PT000406's admission glucose is 6 mmol/L in two panels of the same
visit, and 7.8 mmol/L at its last daily draw.

A growth rate is read the same way. Two notes state a weight gain in grams per kilogram per day,
and PT000454's 9 is suboptimal for a 33-week preterm while PT000388's 18 sits inside the 15-to-20
band such a baby is aimed at -- and 1.8 kg at birth to 4.6 kg at seven weeks is that rate written
out. So PT000454's "suboptimal growth" stands and PT000388's "slow" and "suboptimal" go, in the
two blocks that say them. Every other grams-per-kilogram-per-day figure in the corpus is a protein
intake and not a gain at all.

Four readings are refused rather than repaired, because the word is sound:

- A problem list's `Essential hypertension -- well controlled (BP 118/76 mmHg)` names a standing
  diagnosis, not today's reading. Twenty-nine lines read that way by design.
- `Modest hyperglycaemia (fasting glucose 110 mg/dL)` is correct: a fasting sample is judged
  against 100, not against the 140 a random one is.
- `Hypertension -- Vitals: BP 131/94 mmHg` is hypertensive at the diastolic, which a systolic-only
  test cannot see.
- `Borderline hypotensive (BP 100/60 mmHg)` and four more like it sit in the low-normal band,
  where the hedged word is ordinary clinical language.

A pulse word is read a second way, because the notes often print its figure with no measurement
name at all -- `tachycardic (85 bpm)` -- and the table above looks for the name between the two.
`bpm` measures nothing else, so for this word the unit identifies the measurement on its own. That
reading finds fifteen more adults, and most of their figures are the chart's: PT000775's 85 bpm,
PT001160's and PT000861's are each the arrival round, and the stays run down from there. Three are
the figure's fault rather than the word's -- PT001302 arrived at 125 bpm and 85 is where the pulse
had fallen to by day 14, PT001170's 59 bpm appears nowhere in the record against an arrival round
of 96, and PT000112's 95 bpm and 150/95 mmHg are neither of them in the record, whose own figures
are 85 bpm and 136/86. Two sentences lose a second word with the first: PT000115's `hypertensive
(114/76 mmHg)`, which the pressure reading above cannot see either, because that one also wants
the name `BP` in front of the figure, and PT000112's pressure, which stays hypertensive at the
diastolic and only moves its reading.

A pressure word is read the same second way, and for the same reason: the notes mostly print the
reading with no `BP` in front of it. Making the name optional takes the pairs read from 293 to 519
and finds seven more adults, every one of whose readings is the chart's arrival round -- so again
it is the word that goes. Two of the seven deny themselves in so many words, `hypertensive within
normal limits (120/76 mmHg)`, a phrase the corpus writes in those two records and nowhere else.
PT000457's 132/83 is the one that is not simply normal: it is above optimal without reaching the
140/90 a hypertension needs, so its reading is stated rather than renamed normotensive. Reading
the name as optional also brings a plan's `aim for BP <130/80 mmHg` into reach, which measures
nothing and is refused: a bound the plan aims at cannot deny the heading above it.

The pulse reading is made for adults only. A well infant's pulse reaches a hundred and sixty and
a school-age child's a hundred and thirty, so the twenty-two paediatric claims in the corpus --
a two-month-old at 157 bpm in septic shock, a five-year-old at 132 with a spreading cellulitis --
are the top of a normal band rather than a figure that denies its word, and they stay as their own
clinician wrote them. The one exception needs no band at all: PT000604's 72 bpm appears nowhere in
a four-year-old's record whose every round reads 125 and over, and 72 would be slow for that age
rather than fast. Nine adult claims between the denial line and a hundred stay for the band's own
reason: `mild tachycardia (PR 100 bpm)` is ordinary clinical language on the threshold itself. The
pressure reading is gated the same way, though it currently excludes nothing: a well two-year-old
runs at 90/55, which the adult bound would call hypotensive, and the gate is there so that the
first paediatric claim written is not faulted by an adult's numbers.

Usage:
    python src/sampling/let_a_named_finding_answer_to_its_own_figure.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_a_trend_run_the_way_its_figures_do import (
    AS_THE_NOTES_SPELL_IT, A_FIGURE, BESIDE, the_visit_at)
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

_SPACED = r"[\s" + BESIDE + r" ]*"
# The table below is written in ASCII; these are the two further spellings the notes print, on top
# of the units `let_a_trend_run_the_way_its_figures_do` already knows.
AS_A_NOTE_SPELLS_IT = AS_THE_NOTES_SPELL_IT + (("--", "–"),)
A_UNIT_BESIDE_A_FIGURE = r"mg/dL|g/dL|mmol/L|umol/L|mg/L|bpm|%|x10\^9/L|uL"
A_FIGURE_BEFORE_ITS_UNIT = re.compile(
    r"(\d) (?=(?:/?(?:" + A_UNIT_BESIDE_A_FIGURE + r")|\d{3}\b))")


class AsTheWordIsJudged(NamedTuple):
    """One named finding, the measurement it is about, and the figures that would bear it out."""

    word: str
    measures: str
    unit: str
    above: Optional[float]
    below: Optional[float]
    margin: float


# A word is read as denied only when its figure misses the bound by the margin, so that a finding
# sitting on its own threshold is never called a contradiction.
THE_WORDS_A_FIGURE_CAN_DENY: Tuple[AsTheWordIsJudged, ...] = (
    AsTheWordIsJudged(r"hypo-?natr(?:ae|e)mia", r"Na\+?|sodium", "mmol/L", None, 135, 1),
    AsTheWordIsJudged(r"hyper-?natr(?:ae|e)mia", r"Na\+?|sodium", "mmol/L", 145, None, 1),
    AsTheWordIsJudged(r"hypo-?kal(?:ae|e)mia", r"K\+?|potassium", "mmol/L", None, 3.5, 0.1),
    AsTheWordIsJudged(r"hyper-?kal(?:ae|e)mia", r"K\+?|potassium", "mmol/L", 5.1, None, 0.1),
    AsTheWordIsJudged(r"leu[kc]ocytosis", r"WBC|WCC|white[\s‑-]*(?:blood[\s‑-]*)?"
                      r"cell[\s‑-]*count|white cells", "x10^9/L", 11.0, None, 0.5),
    AsTheWordIsJudged(r"leu[kc]op(?:ae|e)nia", r"WBC|WCC|white[\s‑-]*(?:blood[\s‑-]*)?"
                      r"cell[\s‑-]*count", "x10^9/L", None, 4.0, 0.2),
    AsTheWordIsJudged(r"thrombocytop(?:ae|e)nia", r"platelets?|PLT", "x10^9/L", None, 150, 10),
    AsTheWordIsJudged(r"thrombocytosis", r"platelets?|PLT", "x10^9/L", 400, None, 20),
    AsTheWordIsJudged(r"hypoglyc(?:ae|e)mia", r"glucose|RBG|CBG", "mmol/L", None, 3.9, 0.2),
    AsTheWordIsJudged(r"hypoglyc(?:ae|e)mia", r"glucose|RBG|CBG", "mg/dL", None, 70, 4),
    AsTheWordIsJudged(r"hyperglyc(?:ae|e)mia", r"glucose|RBG|CBG", "mmol/L", 7.8, None, 0.4),
    AsTheWordIsJudged(r"neutrop(?:ae|e)nia", r"neutrophils?", "x10^9/L", None, 1.5, 0.1),
    AsTheWordIsJudged(r"tachycardi[ac]", r"PR|HR|pulse|heart[\s‑-]*rate", "bpm", 100, None, 5),
    AsTheWordIsJudged(r"bradycardi[ac]", r"PR|HR|pulse|heart[\s‑-]*rate", "bpm", None, 60, 3),
)

# A blood pressure is two figures over a solidus, and either of them can bear the word out, so it
# is read on its own rather than through the table above.
# The name is read as optional for the same reason it is for a pulse: the commonest spelling in the
# corpus prints none -- "hypertensive (116/76 mmHg)" -- and two numbers over a solidus in the same
# clause as a pressure word are a pressure, nothing else. Making it optional takes the pairs read
# from 293 to 519.
A_PRESSURE_CLAIMED = re.compile(
    r"(hypo-?tensi(?:on|ve)|hyper-?tensi(?:on|ve))([^.;\d]{0,70}?)"
    r"(?:\b(?:BP|blood[\s‑-]*pressure)\b" + _SPACED + r"(?:of|at|=|:)?" + _SPACED + r")?"
    + r"(\d{2,3})/(\d{2,3})", re.I)
# Hypertension needs a systolic of 140 or a diastolic of 90; a pressure under both of these by a
# clear margin denies the word. Hypotension needs a systolic under 90 or a diastolic under 60.
A_PRESSURE_IS_DENIED_UNDER = {"hyper": (135, 85)}
A_PRESSURE_IS_DENIED_OVER = {"hypo": (110, 65)}
# A bound the plan aims at is not a measurement of anything, so "aim for BP <130/80" states no
# reading that could deny the heading above it. Reading the name as optional is what brings these
# into reach at all, so the guard arrives with it.
A_TARGET_NOT_A_READING = re.compile(
    r"(?:aim|target|goal|keep|maintain|below|under|above|over)[^.;]{0,30}$"
    r"|[<>\u2264\u2265]" + _SPACED + r"$", re.I)

# A pulse word may print its figure with no measurement name between the two -- "tachycardic
# (85 bpm)", "tachycardia up to 90 bpm" -- which the table above cannot see, because it looks for
# the name. `bpm` measures nothing but a pulse, so for this one word the unit identifies the
# measurement on its own and the name is read as optional.
A_PULSE_CLAIMED = re.compile(
    r"(tachycardi[ac]\w*)" + _SPACED + r"(?:up to" + _SPACED + r")?\(?" + _SPACED
    + r"(?:(?:PR|HR|pulse|heart[\s\u2011-]*rate)" + _SPACED + r"(?:of|at|=|:)?" + _SPACED + r")?"
    + r"(\d{2,3})(?:" + _SPACED + r"[\u2013-]" + _SPACED + r"\d{2,3})?" + _SPACED
    + r"(?:bpm|beats|/min)", re.I)
# A resting pulse is fast above a hundred, and a figure this far under it denies the word.
A_PULSE_IS_FAST_ABOVE = 100.0
A_PULSE_IS_DENIED_AT = 90.0
# A child's normal pulse reaches a hundred and sixty in infancy and a hundred and thirty at school
# age, so an adult bound would call a well child tachycardic. The figures below are the top of each
# normal band rather than a diagnostic line, which is why this reading is made for adults only and
# every paediatric claim in the corpus is left as its own clinician wrote it.
AN_ADULT_FROM = 16

# A word the sentence says is gone, planned for, or denied is not claiming the finding.
A_FINDING_SPOKEN_OF_OTHERWISE = re.compile(
    r"\b(?:no evidence|no sign|ruled out|excluded|resolv\w*|resolution|settl\w*|correct\w*|"
    r"normalis\w*|normaliz\w*|no longer|improv\w*|without|absen\w*|denie\w*|free of|cleared|"
    r"recover\w*|avoid\w*|prevent\w*|risk of|watch\w*|monitor\w*|if |should|would|guard\w*)\b",
    re.I)
# The plainest denial of all is the word "no" immediately in front of the finding -- "No
# hyperglycaemia to account for it" -- and the list above does not reach it, because a sentence-wide
# search for a bare "no" would also swallow "no recent weight loss" beside a finding that is being
# claimed. So this one is read against the words directly before the finding, not the sentence.
A_FINDING_DENIED_OUTRIGHT = re.compile(r"\b(?:no|not|nil|never)\s+(?:\w+\s+){0,2}$", re.I)
# A sentence that carries a finding from one state to another states the second figure, not the
# first, so the word at its start is not being denied by the figure at its end.
A_PROGRESSION = re.compile(r"\b(?:progress\w*|from\b[^.]{0,80}\bto\b)", re.I)
# A pressure named as a standing diagnosis says nothing about today's reading, and a drug class
# named after it says nothing at all.
A_STANDING_DIAGNOSIS = re.compile(
    r"\b(?:essential|primary|chronic|known|history of|controll?ed|stable|target|unchanged|"
    r"regimen|therapy|antihypertensives?|decompensat\w*|risk factor|acceptable)\b", re.I)
# A fasting glucose is judged against 100, not against the 140 a random sample is.
A_SAMPLE_JUDGED_ANOTHER_WAY = re.compile(r"\bfasting\b", re.I)


class AsTheFindingAnswers(NamedTuple):
    """One clause whose named finding its own figure denies, and the reading the chart supports."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str
    because: str


AS_THE_FINDING_ANSWERS_TO_ITS_FIGURE: Dict[str, Tuple[AsTheFindingAnswers, ...]] = {
    "train": (
        AsTheFindingAnswers(
            "PT000491", 5, "hospital_course_narrative",
            "Electrolytes showed mild hyponatraemia (Na 136 mmol/L).",
            "Electrolytes showed a sodium at the lower limit of normal (Na 136 mmol/L).",
            "136 sits inside the panel's own 135-145 band and the series rises to 138"),
        AsTheFindingAnswers(
            "PT000320", 4, "hospital_course_narrative",
            "a mild neutrophilic leukocytosis",
            "a neutrophil predominance",
            "the infant's own band is 5-15, so a count of 10 is mid-range, and the 70 % sits at"
            " the top of 45-70"),
        AsTheFindingAnswers(
            "PT000332", 7, "hospital_course_narrative",
            "neutrophilic leukocytosis",
            "a neutrophil predominance",
            "the child's own band is 5-12, so a count of 7 is mid-range"),
        AsTheFindingAnswers(
            "PT001411", 1, "hospital_course_narrative",
            "Full blood count showed mild leukocytosis",
            "Full blood count was normal",
            "8.9 sits inside the panel's own 4.0-11.0 band and no later draw leaves it"),
        AsTheFindingAnswers(
            "PT000406", 16, "hospital_course_narrative",
            "Hyperglycaemia - Random glucose 3.1 mmol/L on admission; corrected to 7.0 mmol/L",
            "Glycaemic control -- Random glucose 6 mmol/L on admission and 7.8 mmol/L",
            "3.1 mmol/L is the opposite finding, and two panels of this visit measure 6 mmol/L on"
            " admission and 7.8 mmol/L at the last daily draw"),
        AsTheFindingAnswers(
            "PT000269", 10, "hospital_course_narrative",
            "tachycardia (PR 85 bpm) in the early morning",
            "a modest rise in pulse (PR 85 bpm) in the early morning",
            "85 bpm is the day 2 06:00 round, and no round of the stay reaches 100"),
        AsTheFindingAnswers(
            "PT000310", 15, "hospital_course_narrative",
            "and mild tachycardia (PR 82 bpm)",
            "and a pulse of 82 bpm",
            "82 bpm is the day 2 12:00 round, and the stay peaks at 85"),
        AsTheFindingAnswers(
            "PT000431", 10, "hospital_course_narrative",
            ", tachycardic (PR 90 bpm) and hypoxic",
            " and hypoxic",
            "90 bpm is the arrival round and the stay's peak; the pulse stays in the vitals block"
            " and the observation chart, where the hypoxia and the fever are borne out"),
        AsTheFindingAnswers(
            "PT000893", 2, "daily_notes",
            "tachycardia (HR 85 bpm)",
            "a pulse of 73 bpm",
            "the vitals block and the 00:00 arrival round both record 73 bpm, and 85 appears"
            " nowhere in the record"),
        AsTheFindingAnswers(
            "PT001337", 1, "hospital_course_narrative",
            "a transient tachycardia (PR 90 bpm at 06:00)",
            "a transient rise in pulse (PR 90 bpm at 06:00)",
            "90 bpm is the day 2 06:00 round and the stay's peak"),
        AsTheFindingAnswers(
            "PT001374", 2, "hospital_course_narrative",
            "tachycardic (PR 93 bpm) and mildly hypertensive (BP 120/73 mmHg) with",
            "with a pulse of 93 bpm, a blood pressure of 120/73 mmHg and",
            "both figures are the arrival round's, and neither a pulse of 93 nor a pressure of"
            " 120/73 bears its word out"),
        AsTheFindingAnswers(
            "PT000388", 4, "subjective",
            "is now 7 weeks old and has had slow weight gain",
            "is now 7 weeks old and has been gaining weight steadily",
            "18 g/kg/day is inside the 15-20 a preterm's growth is aimed at, and 1.8 kg at birth"
            " to 4.6 kg at seven weeks is the catch-up that rate describes"),
        AsTheFindingAnswers(
            "PT000388", 4, "assessment",
            "2. Suboptimal weight gain despite regular breastfeeding.",
            "2. Appropriate catch-up weight gain on regular breastfeeding.",
            "the same rate, named in the block that prints it; PT000454's 9 g/kg/day is the"
            " comparison, and that record's suboptimal growth stands"),
        AsTheFindingAnswers(
            "PT000218", 15, "hospital_course_narrative",
            "and hypertensive (BP 128/78)",
            "and normotensive (BP 128/78)",
            "128/78 is the arrival round's pressure; the tachycardia beside it at 110 bpm is the"
            " chart's and stands"),
        AsTheFindingAnswers(
            "PT000081", 5, "daily_notes",
            "tachycardic 85", "pulse 85",
            "85 bpm is the arrival round and the stay's peak, and the stay runs down to 68"),
        AsTheFindingAnswers(
            "PT000115", 18, "daily_notes",
            "tachycardic (80\u202fbpm) and hypertensive (114/76\u202fmmHg)",
            "with a pulse of 80\u202fbpm and a blood pressure of 114/76\u202fmmHg",
            "80 bpm is the arrival round and the stay peaks at 81; 114/76 is neither"
            " hypertensive, so the sentence's second word goes with the first"),
        AsTheFindingAnswers(
            "PT000253", 7, "hospital_course_narrative",
            "and mildly tachycardic (85", "and had a pulse (85",
            "85 bpm is the admission round and the stay's peak, falling to 62 by discharge"),
        AsTheFindingAnswers(
            "PT000409", 8, "hospital_course_narrative",
            "hypertensive borderline (120/76\u202fmmHg), tachycardic (85\u202fbpm) and complained",
            "with a blood pressure of 120/76\u202fmmHg and a pulse of 85\u202fbpm, and complained",
            "both are the arrival round's figures, and 120/76 is not a borderline pressure any"
            " more than 85 bpm is a fast pulse"),
        AsTheFindingAnswers(
            "PT000418", 9, "hospital_course_narrative",
            "with tachycardia up to 90", "with a pulse up to 90",
            "90 bpm is the day 1 peak of the whole chart, which starts at 78"),
        AsTheFindingAnswers(
            "PT000852", 1, "hospital_course_narrative",
            "tachycardic (85\u202fbpm) but haemodynamically stable (BP",
            "and haemodynamically stable (PR 85\u202fbpm, BP",
            "the sentence already calls her haemodynamically stable, which 85 bpm is; the pulse"
            " joins the readings that say so"),
        AsTheFindingAnswers(
            "PT000861", 1, "hospital_course_narrative",
            "mildly tachycardic (85\u202fbpm) and modestly",
            "with a pulse of 85\u202fbpm and modestly",
            "85 bpm is the arrival round and the stay's peak"),
        AsTheFindingAnswers(
            "PT000996", 1, "hospital_course_narrative",
            "tachycardic (90\u202fbpm) and had extensive",
            "with a pulse of 90\u202fbpm and had extensive",
            "90 bpm is the arrival round; the chart reaches 102 on day 5, which is not what a"
            " clause about the arrival is describing"),
        AsTheFindingAnswers(
            "PT001160", 1, "hospital_course_narrative",
            "mildly tachycardic (85\u202fbpm) and had a tender",
            "with a pulse of 85\u202fbpm and had a tender",
            "85 bpm is the arrival round and the stay peaks at 92"),
        AsTheFindingAnswers(
            "PT001244", 1, "hospital_course_narrative",
            "tachycardic (85", "with a pulse (85",
            "85 bpm is the arrival round and the stay peaks at 90, in a cholera the same sentence"
            " describes as having a weak thready pulse"),
        AsTheFindingAnswers(
            "PT001269", 1, "hospital_course_narrative",
            "tachycardic (85\u202fbpm) and had a Glasgow",
            "with a pulse of 85\u202fbpm, and had a Glasgow",
            "85 bpm is the arrival round and the stay peaks at 92"),
        AsTheFindingAnswers(
            "PT001302", 1, "daily_notes",
            "tachycardia (85\u202fbpm) and a painful",
            "tachycardia (125\u202fbpm) and a painful",
            "here the word stands and the figure moves: the arrival round is 125 bpm, which is"
            " the stay's peak, and 85 is where the pulse has fallen to by day 14"),
        AsTheFindingAnswers(
            "PT000775", 1, "hospital_course_narrative",
            "tachycardic (85\u202fbpm) and had widespread",
            "with a pulse of 85\u202fbpm and had widespread",
            "85 bpm is the arrival round and the stay peaks at 92"),
        AsTheFindingAnswers(
            "PT001170", 1, "hospital_course_narrative",
            "tachycardic (59\u202fbpm) and had a GCS",
            "with a pulse of 96\u202fbpm and had a GCS",
            "59 bpm appears nowhere in the record and would be a slow pulse, not a fast one; the"
            " arrival round and the stay's peak are both 96"),
        AsTheFindingAnswers(
            "PT001209", 1, "hospital_course_narrative",
            "tachycardia (90\u202fbpm) and marked wasting",
            "a pulse of 90\u202fbpm and marked wasting",
            "90 bpm is the arrival round and the stay peaks at 95"),
        AsTheFindingAnswers(
            "PT000112", 11, "daily_notes",
            "hypertension (150/95 mmHg) and tachycardia (95",
            "hypertension (136/86 mmHg) and a pulse (85",
            "neither figure is in the record: the vitals block and the first two rounds hold"
            " 136/86 and 85 bpm, and 136/86 is still hypertensive at the diastolic, so that"
            " word stays and only its reading moves"),
        AsTheFindingAnswers(
            "PT000604", 1, "daily_notes",
            "tachycardia (72\u202fbpm) and deep",
            "a pulse of 125\u202fbpm and deep",
            "the one paediatric claim decidable without a paediatric band: 72 bpm appears nowhere"
            " and would be slow for a four-year-old, whose arrival round reads 125"),
        AsTheFindingAnswers(
            "PT000088", 13, "hospital_course_narrative",
            "mildly hypotensive (117/76", "normotensive (117/76",
            "117/76 is the arrival round and the stay holds 115 to 118 systolic throughout; the"
            " bradycardia named in the same clause at 55 bpm is real and stays"),
        AsTheFindingAnswers(
            "PT000274", 4, "hospital_course_narrative",
            "mildly hypertensive (118/76", "normotensive (118/76",
            "118/76 is the arrival round and the stay falls to 112/72"),
        AsTheFindingAnswers(
            "PT000749", 1, "hospital_course_narrative",
            "hypertensive within normal limits (120/76", "normotensive (120/76",
            "the phrase denies itself, and 120/76 is the arrival round: within normal limits is"
            " the half of it the record supports"),
        AsTheFindingAnswers(
            "PT000844", 1, "hospital_course_narrative",
            "hypertensive within normal limits (119/76", "normotensive (119/76",
            "the same self-denying phrase, which the corpus writes in these two records only"),
        AsTheFindingAnswers(
            "PT001333", 2, "hospital_course_narrative",
            "hypertensive 116/76", "normotensive 116/76",
            "116/76 is the arrival round and the stay reaches 119/80"),
        AsTheFindingAnswers(
            "PT001354", 1, "hospital_course_narrative",
            "hypertensive 119/76", "normotensive 119/76",
            "119/76 is the arrival round and the stay holds 117 to 120 systolic"),
        AsTheFindingAnswers(
            "PT000457", 24, "hospital_course_narrative",
            "hypertensive (132/83\u202fmmHg), pulse",
            "with a blood pressure of 132/83\u202fmmHg, pulse",
            "132/83 is the arrival round, and it is above optimal without reaching the 140/90 a"
            " hypertension needs, so the reading is stated rather than renamed normotensive"),
    ),
    "eval": (),
}


def as_a_note_writes_it(written: str) -> str:
    """One ASCII-written clause respelled the way the notes print it.

    Args:
        written: The clause as a table row spells it.

    Returns:
        The clause with the notes' unit spellings, dashes and narrow no-break spaces.
    """
    respelled = A_FIGURE_BEFORE_ITS_UNIT.sub(r"\1" + BESIDE, written)
    for in_ascii, as_printed in AS_A_NOTE_SPELLS_IT:
        respelled = respelled.replace(in_ascii, as_printed)
    return respelled


def the_prose_of(event: Dict[str, Any]) -> Iterator[Tuple[str, str]]:
    """Every written field of one visit's note, with the name it is held under.

    Args:
        event: One visit.

    Yields:
        The field's name and what it says.
    """
    for field, written in ((event.get("note") or {}).get("note") or {}).items():
        if isinstance(written, str) and written:
            yield field, written


def the_sentence_around(written: str, a_word_starts_at: int) -> str:
    """The sentence a word is written in.

    Args:
        written: The field holding it.
        a_word_starts_at: Where the word begins.

    Returns:
        The sentence, cut at the stops, semicolons and line breaks either side of the word.
    """
    opens = max(written.rfind(stop, 0, a_word_starts_at) for stop in (".", ";", "\n")) + 1
    closes = [found for found in (written.find(".", a_word_starts_at),
                                 written.find("\n", a_word_starts_at)) if found != -1]
    return written[opens:min(closes) if closes else len(written)]


def the_figure_denies(figure: float, row: AsTheWordIsJudged) -> bool:
    """Whether one figure misses, by the margin, the bound its word needs.

    Args:
        figure: The measurement written beside the word.
        row: The word and the figures that would bear it out.

    Returns:
        `True` where the figure denies the word.
    """
    if row.below is not None:
        return figure >= row.below + row.margin
    return figure <= row.above - row.margin


def _the_word_is_claimed_in(sentence: str) -> bool:
    """Whether a sentence claims its finding rather than denying, hedging or recalling it."""
    return not (A_FINDING_SPOKEN_OF_OTHERWISE.search(sentence)
                or A_PROGRESSION.search(sentence)
                or A_SAMPLE_JUDGED_ANOTHER_WAY.search(sentence))


def _as_the_word_reads(row: AsTheWordIsJudged) -> re.Pattern:
    """One word and the first figure of its own measurement after it, with nothing between."""
    return re.compile(
        r"(" + row.word + r")[^.;\d]{0,70}?\b(?:" + row.measures + r")\b" + _SPACED
        + r"(?:of|at|=|:)?" + _SPACED + r"(" + A_FIGURE + r")" + _SPACED + r"([^\s,;)]*)",
        re.I)


def _the_unit_read(written: str) -> str:
    """One unit as the table spells it, whichever way the note printed it."""
    for in_ascii, as_printed in AS_A_NOTE_SPELLS_IT:
        if written == as_printed:
            return in_ascii
    return written


def the_findings_a_figure_denies(written: str) -> Iterator[Tuple[str, float, str]]:
    """Every named finding in one field that the figure beside it denies.

    Args:
        written: One written field of a note.

    Yields:
        The word as it is written, the figure beside it, and the sentence holding both.
    """
    for row in THE_WORDS_A_FIGURE_CAN_DENY:
        for found in _as_the_word_reads(row).finditer(written):
            if _the_unit_read(found.group(3)) != row.unit:
                continue
            figure = float(found.group(2).replace(",", "").replace(BESIDE, ""))
            sentence = the_sentence_around(written, found.start())
            if A_FINDING_DENIED_OUTRIGHT.search(written[:found.start()][-40:]):
                continue
            if the_figure_denies(figure, row) and _the_word_is_claimed_in(sentence):
                yield found.group(1), figure, sentence.strip()


def the_pressures_a_reading_denies(written: str, age: Optional[float]
                                   ) -> Iterator[Tuple[str, str, str]]:
    """Every pressure word in one adult field that the reading beside it denies.

    Args:
        written: One written field of a note.
        age: Whose record it is. A child is not read, for the reason the pulse reading is not:
            a well two-year-old runs at 90/55, which the adult bound would call hypotensive.

    Yields:
        The word as it is written, the reading, and the sentence holding both.
    """
    if age is None or age < AN_ADULT_FROM:
        return
    for found in A_PRESSURE_CLAIMED.finditer(written):
        claim = "hypo" if found.group(1).lower().startswith("hypo") else "hyper"
        systolic, diastolic = float(found.group(3)), float(found.group(4))
        under = A_PRESSURE_IS_DENIED_UNDER.get(claim)
        over = A_PRESSURE_IS_DENIED_OVER.get(claim)
        denied = ((under is not None and systolic < under[0] and diastolic < under[1])
                  or (over is not None and systolic >= over[0] and diastolic >= over[1]))
        sentence = the_sentence_around(written, found.start())
        if denied and _the_word_is_claimed_in(sentence) and not A_STANDING_DIAGNOSIS.search(
                sentence) and not A_TARGET_NOT_A_READING.search(written[:found.end(2)]):
            yield found.group(1), f"{found.group(3)}/{found.group(4)}", sentence.strip()


def the_pulses_a_figure_denies(written: str, age: Optional[float]
                               ) -> Iterator[Tuple[str, float, str]]:
    """Every tachycardia named in one adult field that the pulse beside it denies.

    Args:
        written: One written field of a note.
        age: Whose record it is. A child is not read at all, because the figures a paediatric
            band allows are the top of normal rather than a line a clinician would not cross.

    Yields:
        The word as it is written, the pulse beside it, and the sentence holding both.
    """
    if age is None or age < AN_ADULT_FROM:
        return
    for found in A_PULSE_CLAIMED.finditer(written):
        pulse = float(found.group(2))
        sentence = the_sentence_around(written, found.start())
        if A_FINDING_DENIED_OUTRIGHT.search(written[:found.start()][-40:]):
            continue
        if pulse <= A_PULSE_IS_DENIED_AT and _the_word_is_claimed_in(sentence):
            yield found.group(1), pulse, sentence.strip()


def the_finding_answered(event: Dict[str, Any], row: AsTheFindingAnswers) -> bool:
    """Make one clause's named finding answer to the figure stated beside it.

    Args:
        event: The visit holding it, corrected in place.
        row: The clause to redraw and the reading the chart supports.

    Returns:
        `True` where the field changed, `False` where the clause already reads that way.
    """
    body = ((event.get("note") or {}).get("note") or {})
    if row.field not in body:
        msg = f"{row.mrn} visit {row.at} has no {row.field}"
        raise ValueError(msg)
    was = body[row.field]
    body[row.field] = the_passage_settled(
        was, as_a_note_writes_it(row.was), as_a_note_writes_it(row.instead))
    return body[row.field] != was


def _cohort(path: Path, cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Settle one cohort's named findings, counting what changed."""
    emr = json.loads(path.read_text(encoding="utf-8"))
    answered: List[str] = []
    for row in AS_THE_FINDING_ANSWERS_TO_ITS_FIGURE[cohort]:
        event = the_visit_at(emr.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"{row.mrn} has no visit {row.at}"
            raise ValueError(msg)
        if the_finding_answered(event, row):
            answered.append(f"{row.mrn} e{row.at}")
    if not dry_run:
        write(path, emr)
    return {"a named finding answered to its own figure": len(answered), "answered": answered}


def main() -> None:
    """Let every named finding in a note answer to the figure stated beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, cohort, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
