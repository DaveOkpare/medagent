"""Let a shocked heart answer to the pressure its own visit records.

225 visits record a systolic under the pressure their patient is hypotensive at, together
with a pulse under a hundred. Hypotensive shock with an unmoved pulse is not a presentation;
the pairs repeat verbatim -- 87/53 with PR 85 seventy-two times, 80/50 with 85, 90 or 99 --
which is what identifies them as one vitals template rather than 225 measurements. Across the
whole corpus PR 78 and PR 85 carry a third of every event between them.

Two classes are left alone. Twelve visits are autonomic failure, where orthostatic
hypotension with a calm pulse is the correct picture, and one is not in shock at all:
EV000209's stable nine-year-old reads 89/63, and a child is hypotensive under 70 plus twice
her age, so an adult's ninety would have called a normal pressure shock.

The figures are the corpus's own. 314 of its shock visits are written correctly, and the
pulse they pair with each pressure band is the centre each row takes -- 119 at a systolic of
80 to 84, 107 at 85 to 89, higher throughout for a child. Reading between the bands rather
than at one keeps a patient's 85/53 and 84/53 two beats apart instead of twelve. Inside that
band the record's own measurements place it: a lighter body and a higher fever each run
faster, a cirrhotic is already vasodilated and cannot mount the full rise, and nothing
leaves the span the corpus's own records occupy. The result is more varied than the
precedent it is drawn from -- 36 values over 225 visits, against the house's 52 over 314,
whose own largest group is 42 records on one figure.

Every pulse has four homes and all four move together: the arrival `vitals`, the first
`observation_chart` round, which is that same observation and holds the same figure in all
130 charted stays, the note's own restatement of it, and the encounter summary in the
patient record.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

from data import corpus_files
from sampling.warning_score import moved_by, what_a_pulse_scores

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}


class AsAShockPulseIsSettled(NamedTuple):
    """One visit's arrival pulse, and the figure its own pressure asks for."""

    mrn: str
    at: int
    was: int
    instead: int


AS_A_SHOCK_PULSE_IS_SETTLED: Dict[str, Tuple[AsAShockPulseIsSettled, ...]] = {
    "train": (
        AsAShockPulseIsSettled("PT000006", 26, 85, 130),  # 85/53, age 60, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000012", 7, 78, 104),  # 84/50, age 19, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("PT000012", 17, 76, 101),  # 87/53, age 19, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("PT000012", 19, 74, 107),  # 87/53, age 19, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("PT000013", 26, 85, 132),  # 76/49, age 24, Septic shock
        AsAShockPulseIsSettled("PT000017", 19, 85, 109),  # 87/53, age 36, Puff adder (Bitis arietans) enveno
        AsAShockPulseIsSettled("PT000022", 25, 85, 111),  # 87/53, age 44, Anaphylaxis from hymenoptera sting
        AsAShockPulseIsSettled("PT000025", 5, 90, 118),  # 71/46, age 14, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("PT000026", 10, 99, 142),  # 80/48, age 7, Anaphylaxis from hymenoptera sting
        AsAShockPulseIsSettled("PT000028", 6, 85, 118),  # 84/53, age 34, Puerperal sepsis with septic shock
        AsAShockPulseIsSettled("PT000030", 9, 90, 115),  # 72/46, age 13, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("PT000031", 24, 85, 108),  # 75/49, age 54, Generalised peritonitis from perfo
        AsAShockPulseIsSettled("PT000038", 6, 90, 115),  # 74/46, age 13, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("PT000042", 7, 85, 109),  # 87/53, age 32, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT000046", 13, 85, 114),  # 75/49, age 24, Anaphylaxis from hymenoptera sting
        AsAShockPulseIsSettled("PT000048", 21, 85, 112),  # 86/53, age 35, Puff adder (Bitis arietans) enveno
        AsAShockPulseIsSettled("PT000050", 3, 85, 114),  # 76/49, age 30, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT000053", 6, 76, 101),  # 87/53, age 41, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("PT000053", 21, 85, 114),  # 77/49, age 41, Anaphylaxis from hymenoptera sting
        AsAShockPulseIsSettled("PT000056", 26, 85, 132),  # 75/49, age 39, Septic shock
        AsAShockPulseIsSettled("PT000061", 12, 77, 101),  # 87/53, age 23, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("PT000066", 12, 85, 117),  # 84/53, age 25, Pneumococcal meningitis
        AsAShockPulseIsSettled("PT000073", 19, 85, 114),  # 75/49, age 83, Pneumococcal meningitis
        AsAShockPulseIsSettled("PT000074", 3, 78, 101),  # 87/53, age 39, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("PT000074", 6, 75, 104),  # 87/53, age 39, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("PT000075", 10, 85, 135),  # 78/49, age 69, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000075", 17, 78, 133),  # 76/44, age 69, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000077", 5, 90, 111),  # 73/46, age 18, Penetrating abdominal gunshot woun
        AsAShockPulseIsSettled("PT000082", 22, 85, 111),  # 87/53, age 41, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT000083", 15, 85, 110),  # 87/53, age 27, Carpet viper (Echis) envenomation 
        AsAShockPulseIsSettled("PT000085", 22, 84, 117),  # 80/50, age 49, Recurrent cholera with severe dehy
        AsAShockPulseIsSettled("PT000089", 6, 85, 129),  # 74/49, age 45, Septic shock
        AsAShockPulseIsSettled("PT000090", 2, 76, 102),  # 87/53, age 42, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("PT000090", 4, 78, 105),  # 87/53, age 42, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("PT000092", 13, 85, 128),  # 85/53, age 54, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000110", 4, 75, 110),  # 87/53, age 55, Sickle cell disease with acute ana
        AsAShockPulseIsSettled("PT000110", 8, 77, 113),  # 87/53, age 55, Sickle cell disease with acute ana
        AsAShockPulseIsSettled("PT000119", 6, 85, 133),  # 75/49, age 49, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000125", 18, 85, 106),  # 87/53, age 33, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000125", 20, 87, 109),  # 87/53, age 33, Recurrent cholera with severe dehy
        AsAShockPulseIsSettled("PT000128", 7, 85, 130),  # 74/49, age 23, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000136", 12, 85, 113),  # 87/53, age 72, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000147", 9, 85, 110),  # 87/53, age 37, Puff adder (Bitis arietans) enveno
        AsAShockPulseIsSettled("PT000149", 4, 85, 137),  # 78/49, age 39, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000149", 9, 85, 112),  # 87/53, age 39, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000149", 14, 85, 134),  # 84/53, age 39, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000156", 2, 85, 114),  # 87/53, age 59, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000165", 3, 90, 118),  # 84/50, age 16, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000171", 9, 85, 109),  # 87/53, age 32, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT000179", 13, 99, 164),  # 70/44, age 10, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000185", 5, 90, 132),  # 72/46, age 16, Septic shock
        AsAShockPulseIsSettled("PT000200", 18, 85, 110),  # 78/49, age 60, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("PT000203", 9, 77, 101),  # 87/53, age 34, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("PT000203", 15, 75, 104),  # 87/53, age 34, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("PT000210", 21, 85, 106),  # 87/53, age 46, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000215", 4, 85, 116),  # 85/53, age 35, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT000216", 8, 88, 113),  # 86/50, age 37, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT000224", 12, 90, 133),  # 72/46, age 15, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000229", 10, 85, 110),  # 87/53, age 20, Anaphylaxis from hymenoptera sting
        AsAShockPulseIsSettled("PT000230", 5, 85, 132),  # 74/49, age 29, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000239", 17, 85, 134),  # 76/49, age 29, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000243", 10, 85, 130),  # 74/49, age 31, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000245", 6, 90, 120),  # 82/50, age 16, Penetrating abdominal gunshot woun
        AsAShockPulseIsSettled("PT000246", 15, 85, 134),  # 77/49, age 34, Septic shock
        AsAShockPulseIsSettled("PT000257", 17, 85, 136),  # 78/49, age 26, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000258", 16, 85, 112),  # 77/49, age 41, Generalised peritonitis from perfo
        AsAShockPulseIsSettled("PT000263", 10, 85, 112),  # 87/53, age 57, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT000267", 6, 85, 107),  # 87/53, age 51, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000269", 20, 74, 101),  # 87/53, age 40, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("PT000280", 13, 85, 113),  # 76/49, age 43, Pneumococcal meningitis
        AsAShockPulseIsSettled("PT000289", 3, 85, 111),  # 75/49, age 43, Generalised peritonitis from perfo
        AsAShockPulseIsSettled("PT000299", 5, 85, 106),  # 87/53, age 43, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000310", 13, 85, 110),  # 87/53, age 28, Recurrent cholera with severe dehy
        AsAShockPulseIsSettled("PT000317", 6, 85, 117),  # 84/53, age 22, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT000334", 15, 85, 113),  # 75/49, age 77, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("PT000336", 8, 85, 115),  # 84/53, age 27, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT000345", 9, 85, 112),  # 87/53, age 23, Pneumococcal meningitis
        AsAShockPulseIsSettled("PT000348", 21, 85, 113),  # 76/49, age 19, Generalised peritonitis from perfo
        AsAShockPulseIsSettled("PT000353", 7, 85, 113),  # 86/53, age 26, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT000355", 3, 77, 110),  # 87/53, age 38, Sickle cell disease with acute ana
        AsAShockPulseIsSettled("PT000355", 7, 75, 113),  # 87/53, age 38, Sickle cell disease with acute ana
        AsAShockPulseIsSettled("PT000355", 13, 74, 116),  # 87/53, age 38, Sickle cell disease with acute ana
        AsAShockPulseIsSettled("PT000363", 17, 85, 108),  # 87/53, age 49, Tension pneumothorax
        AsAShockPulseIsSettled("PT000369", 15, 85, 110),  # 75/49, age 23, Marburg virus disease (confirmed)
        AsAShockPulseIsSettled("PT000377", 24, 85, 113),  # 77/49, age 58, Anaphylaxis from hymenoptera sting
        AsAShockPulseIsSettled("PT000379", 9, 85, 110),  # 87/53, age 26, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000381", 9, 85, 113),  # 76/49, age 54, Anaphylaxis from hymenoptera sting
        AsAShockPulseIsSettled("PT000381", 10, 85, 110),  # 87/53, age 54, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000386", 9, 85, 129),  # 75/49, age 30, Septic shock
        AsAShockPulseIsSettled("PT000389", 17, 85, 136),  # 78/49, age 35, Septic shock
        AsAShockPulseIsSettled("PT000405", 9, 85, 113),  # 76/49, age 33, Penetrating abdominal gunshot woun
        AsAShockPulseIsSettled("PT000406", 13, 85, 110),  # 77/49, age 85, Pneumococcal meningitis
        AsAShockPulseIsSettled("PT000415", 2, 90, 136),  # 75/46, age 16, Septic shock
        AsAShockPulseIsSettled("PT000444", 6, 85, 110),  # 87/53, age 34, Puerperal sepsis with septic shock
        AsAShockPulseIsSettled("PT000451", 5, 85, 113),  # 76/49, age 40, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("PT000489", 13, 85, 116),  # 85/53, age 34, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT000496", 12, 85, 125),  # 87/53, age 38, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000498", 3, 85, 111),  # 87/53, age 25, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000513", 1, 99, 120),  # 70/44, age 16, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("PT000536", 1, 85, 132),  # 76/49, age 42, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000539", 1, 85, 134),  # 76/49, age 26, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000540", 1, 85, 132),  # 75/49, age 23, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000542", 1, 90, 161),  # 71/46, age 12, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000550", 1, 85, 114),  # 76/49, age 41, Pneumococcal meningitis
        AsAShockPulseIsSettled("PT000551", 1, 90, 120),  # 84/50, age 13, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000557", 1, 99, 164),  # 70/44, age 12, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000574", 1, 85, 114),  # 75/49, age 34, Pneumococcal meningitis
        AsAShockPulseIsSettled("PT000576", 1, 99, 162),  # 69/44, age 12, Septic shock
        AsAShockPulseIsSettled("PT000583", 1, 90, 135),  # 84/50, age 12, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000584", 1, 99, 145),  # 67/44, age 18, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000592", 1, 78, 101),  # 87/53, age 37, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("PT000594", 1, 85, 137),  # 78/49, age 49, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000608", 1, 85, 112),  # 75/49, age 37, Anaphylaxis from hymenoptera sting
        AsAShockPulseIsSettled("PT000611", 1, 85, 132),  # 77/49, age 43, Septic shock
        AsAShockPulseIsSettled("PT000616", 1, 85, 111),  # 76/49, age 53, Carpet viper (Echis) envenomation 
        AsAShockPulseIsSettled("PT000619", 1, 90, 112),  # 74/46, age 20, Generalised peritonitis from perfo
        AsAShockPulseIsSettled("PT000719", 1, 75, 101),  # 87/53, age 42, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("PT000761", 1, 85, 110),  # 87/53, age 73, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000763", 1, 90, 106),  # 80/50, age 76, Generalised peritonitis from perfo
        AsAShockPulseIsSettled("PT000772", 1, 90, 119),  # 83/50, age 20, Penetrating abdominal gunshot woun
        AsAShockPulseIsSettled("PT000787", 1, 90, 117),  # 80/50, age 31, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("PT000788", 1, 99, 117),  # 80/50, age 62, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("PT000796", 1, 90, 118),  # 80/50, age 87, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("PT000801", 1, 85, 114),  # 86/53, age 38, Puff adder (Bitis arietans) enveno
        AsAShockPulseIsSettled("PT000806", 1, 85, 117),  # 85/53, age 40, Penetrating abdominal gunshot woun
        AsAShockPulseIsSettled("PT000812", 1, 85, 112),  # 87/53, age 45, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000816", 1, 85, 118),  # 84/53, age 39, Anaphylaxis from hymenoptera sting
        AsAShockPulseIsSettled("PT000817", 1, 85, 113),  # 87/53, age 73, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000817", 2, 78, 116),  # 87/53, age 73, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000845", 1, 85, 136),  # 80/50, age 45, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000853", 1, 85, 128),  # 87/53, age 45, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000857", 1, 85, 112),  # 86/53, age 24, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT000865", 1, 85, 112),  # 87/53, age 23, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000866", 1, 85, 116),  # 80/50, age 47, Carpet viper (Echis) envenomation 
        AsAShockPulseIsSettled("PT000867", 1, 85, 118),  # 80/50, age 28, Generalised peritonitis from perfo
        AsAShockPulseIsSettled("PT000878", 1, 85, 107),  # 80/50, age 44, Puff adder (Bitis arietans) enveno
        AsAShockPulseIsSettled("PT000884", 1, 85, 112),  # 87/53, age 25, Tension pneumothorax
        AsAShockPulseIsSettled("PT000891", 1, 85, 111),  # 87/53, age 76, Cholera with severe dehydration (r
        AsAShockPulseIsSettled("PT000893", 1, 85, 119),  # 80/50, age 48, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT000893", 2, 73, 115),  # 75/56, age 48, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT000909", 1, 85, 110),  # 87/53, age 59, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000916", 2, 98, 131),  # 81/51, age 66, Obstructed infected kidney from a 
        AsAShockPulseIsSettled("PT000922", 1, 90, 119),  # 81/50, age 42, Pneumococcal meningitis
        AsAShockPulseIsSettled("PT000943", 1, 85, 114),  # 86/53, age 48, Generalised peritonitis from perfo
        AsAShockPulseIsSettled("PT000948", 1, 85, 112),  # 87/53, age 36, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000985", 1, 99, 118),  # 80/50, age 31, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT000994", 1, 85, 137),  # 80/50, age 82, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT000995", 1, 90, 138),  # 80/50, age 53, Septic shock
        AsAShockPulseIsSettled("PT001022", 1, 85, 112),  # 87/53, age 32, Puerperal sepsis with septic shock
        AsAShockPulseIsSettled("PT001027", 1, 99, 116),  # 80/50, age 68, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT001031", 1, 85, 130),  # 86/53, age 49, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT001036", 1, 85, 110),  # 87/53, age 28, Marburg virus disease (confirmed)
        AsAShockPulseIsSettled("PT001039", 1, 99, 132),  # 80/50, age 59, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT001039", 2, 89, 135),  # 85/42, age 59, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT001042", 1, 85, 111),  # 87/53, age 28, Carpet viper (Echis) envenomation 
        AsAShockPulseIsSettled("PT001045", 1, 90, 118),  # 80/50, age 28, Penetrating abdominal gunshot woun
        AsAShockPulseIsSettled("PT001057", 1, 85, 115),  # 86/53, age 21, Puerperal sepsis with septic shock
        AsAShockPulseIsSettled("PT001063", 1, 85, 137),  # 80/50, age 42, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT001068", 1, 85, 118),  # 84/53, age 31, Puerperal sepsis with septic shock
        AsAShockPulseIsSettled("PT001070", 1, 85, 138),  # 80/50, age 23, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT001072", 1, 85, 118),  # 84/53, age 29, Pneumococcal meningitis
        AsAShockPulseIsSettled("PT001076", 1, 85, 114),  # 85/53, age 87, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT001076", 2, 85, 116),  # 84/53, age 87, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT001085", 1, 85, 138),  # 80/50, age 60, Acute pyelonephritis with sepsis
        AsAShockPulseIsSettled("PT001088", 1, 85, 112),  # 87/53, age 84, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT001120", 1, 85, 112),  # 87/53, age 75, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT001135", 1, 99, 119),  # 80/50, age 35, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT001137", 1, 99, 119),  # 80/50, age 74, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT001163", 1, 85, 137),  # 80/50, age 35, Septic shock
        AsAShockPulseIsSettled("PT001179", 1, 85, 112),  # 87/53, age 25, Tension pneumothorax
        AsAShockPulseIsSettled("PT001190", 1, 85, 112),  # 87/53, age 51, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT001233", 2, 99, 135),  # 81/53, age 38, Obstructed infected kidney from a 
        AsAShockPulseIsSettled("PT001244", 1, 85, 111),  # 87/53, age 65, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT001247", 1, 85, 117),  # 84/53, age 28, Puerperal sepsis with septic shock
        AsAShockPulseIsSettled("PT001251", 1, 85, 113),  # 86/53, age 33, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT001273", 1, 85, 115),  # 85/53, age 74, Pneumococcal meningitis
        AsAShockPulseIsSettled("PT001274", 1, 85, 115),  # 86/53, age 65, Anaphylaxis from hymenoptera sting
        AsAShockPulseIsSettled("PT001279", 1, 85, 112),  # 87/53, age 58, Tension pneumothorax
        AsAShockPulseIsSettled("PT001282", 1, 85, 118),  # 80/50, age 28, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT001290", 1, 85, 119),  # 80/50, age 75, Carpet viper (Echis) envenomation 
        AsAShockPulseIsSettled("PT001297", 1, 85, 111),  # 87/53, age 73, Penetrating abdominal gunshot woun
        AsAShockPulseIsSettled("PT001305", 1, 85, 111),  # 87/53, age 46, Pneumococcal meningitis
        AsAShockPulseIsSettled("PT001315", 1, 85, 119),  # 80/50, age 39, Pneumococcal meningitis
        AsAShockPulseIsSettled("PT001317", 1, 90, 119),  # 82/50, age 66, Carpet viper (Echis) envenomation 
        AsAShockPulseIsSettled("PT001321", 1, 85, 117),  # 84/53, age 38, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT001327", 1, 85, 111),  # 87/53, age 76, Tension pneumothorax
        AsAShockPulseIsSettled("PT001352", 1, 85, 111),  # 87/53, age 43, Cholera with severe dehydration
        AsAShockPulseIsSettled("PT001360", 1, 85, 118),  # 80/50, age 58, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("PT001368", 1, 85, 113),  # 86/53, age 42, Puff adder (Bitis arietans) enveno
        AsAShockPulseIsSettled("PT001394", 1, 85, 115),  # 85/53, age 69, Penetrating abdominal gunshot woun
        AsAShockPulseIsSettled("PT001403", 1, 85, 117),  # 80/50, age 29, Pneumococcal meningitis
        AsAShockPulseIsSettled("PT001404", 1, 85, 116),  # 85/53, age 72, Pneumococcal meningitis
        AsAShockPulseIsSettled("PT001404", 2, 85, 118),  # 84/53, age 72, Recurrent pneumococcal meningitis
    ),
    "eval": (
        AsAShockPulseIsSettled("EV000010", 11, 85, 138),  # 78/49, age 77, Septic shock
        AsAShockPulseIsSettled("EV000018", 18, 85, 110),  # 86/53, age 77, Puff adder (Bitis arietans) enveno
        AsAShockPulseIsSettled("EV000019", 11, 85, 138),  # 78/49, age 49, Septic shock
        AsAShockPulseIsSettled("EV000022", 2, 85, 116),  # 84/53, age 23, Puff adder (Bitis arietans) enveno
        AsAShockPulseIsSettled("EV000028", 6, 85, 110),  # 87/53, age 32, Marburg virus disease (confirmed)
        AsAShockPulseIsSettled("EV000028", 7, 85, 114),  # 78/49, age 32, Generalised peritonitis from perfo
        AsAShockPulseIsSettled("EV000065", 20, 77, 101),  # 87/53, age 57, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("EV000065", 22, 78, 104),  # 87/53, age 57, Decompensated cirrhosis with varic
        AsAShockPulseIsSettled("EV000081", 1, 85, 111),  # 76/49, age 53, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("EV000088", 13, 85, 107),  # 74/49, age 63, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("EV000090", 7, 85, 136),  # 77/49, age 29, Septic shock
        AsAShockPulseIsSettled("EV000095", 7, 85, 111),  # 76/49, age 23, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("EV000168", 12, 85, 128),  # 74/49, age 32, Septic shock
        AsAShockPulseIsSettled("EV000175", 9, 85, 114),  # 85/53, age 20, Saw-scaled viper (Echis pyramidum 
        AsAShockPulseIsSettled("EV000202", 13, 85, 113),  # 76/49, age 30, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("EV000209", 10, 99, 142),  # 80/48, age 9, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("EV000212", 21, 85, 114),  # 87/53, age 94, Recurrent cholera with severe dehy
        AsAShockPulseIsSettled("EV000218", 5, 85, 116),  # 76/49, age 35, Generalised peritonitis from perfo
        AsAShockPulseIsSettled("EV000223", 14, 85, 113),  # 86/53, age 26, Polytrauma from a road traffic col
        AsAShockPulseIsSettled("EV000279", 4, 85, 116),  # 86/53, age 72, Marburg virus disease (confirmed)
        AsAShockPulseIsSettled("EV000325", 1, 85, 112),  # 74/49, age 26, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("EV000325", 2, 84, 124),  # 67/51, age 26, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("EV000326", 1, 85, 114),  # 75/49, age 43, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("EV000326", 2, 85, 115),  # 77/49, age 43, Hypovolaemic shock from severe deh
        AsAShockPulseIsSettled("EV000365", 1, 85, 112),  # 75/49, age 19, Generalised peritonitis from perfo
        AsAShockPulseIsSettled("EV000393", 1, 85, 111),  # 87/53, age 40, Cholera with severe dehydration
        AsAShockPulseIsSettled("EV000393", 2, 83, 114),  # 87/53, age 40, Cholera with severe dehydration, r
        AsAShockPulseIsSettled("EV000394", 1, 80, 110),  # 89/56, age 63, Cholera with severe dehydration
        AsAShockPulseIsSettled("EV000462", 1, 92, 125),  # 86/66, age 83, Amoebiasis
        AsAShockPulseIsSettled("EV000472", 1, 85, 118),  # 80/50, age 23, Pneumococcal meningitis
        AsAShockPulseIsSettled("EV000473", 1, 85, 136),  # 80/50, age 75, Septic shock
        AsAShockPulseIsSettled("EV000485", 1, 99, 117),  # 80/50, age 88, Cholera with severe dehydration
    ),
}


def the_pulse_written_as(figure: int) -> re.Pattern[str]:
    """A pattern for this pulse where the prose says it is one.

    A respiratory rate and an oxygen saturation share the figure's shape, so only a reading
    under a pulse label, or carrying a pulse's own unit, is matched.

    Args:
        figure: The pulse to look for.

    Returns:
        A compiled pattern whose first group is the figure itself.
    """
    return re.compile(
        rf"((?:(?:PR|HR|pulse|heart[\s\u2011-]*rate)\s*(?:of|at|=|:)?\s*{figure})"
        rf"|(?:{figure}(?=\s*(?:bpm|beats))))", re.I)


# A pressure this high is a recovered one, so a pulse belonging to it is a later reading and
# not the arrival observation. A reading belongs to the pressure nearest before it, which is
# the only way to read the summaries' own shape: every one of them says "observations moved
# from BP 76/49, PR 85 to BP 132/88, PR 85 by day 5", where the same figure appears twice and
# only the first of the two is this visit's shock pulse.
A_RECOVERED_SYSTOLIC = 100
A_PRESSURE_WRITTEN = re.compile(r"(\d{2,3})/\d{2,3}")
# How far from a reading its own pressure can stand.
THE_CLAUSE_AROUND_IT = 60
# A reading introduced as where something started is the arrival one, whatever pressure the
# rest of the sentence has reached: "a sustained 136/92 mmHg by day 5, with heart rate falling
# from 85" is describing the stay, and 85 is where the stay began.
WHERE_THE_READING_STARTED = re.compile(r"\bfrom\b[^.;]{0,24}$", re.I)
THE_FROM_REACHES = 30


def beside_a_recovered_pressure(said: str, at: int, ends: int) -> bool:
    """Whether the reading at this position belongs to a pressure that has recovered.

    Args:
        said: The passage being read.
        at: Where the reading starts.
        ends: Where it ends.

    Returns:
        `True` if the pressure nearest the reading is at or above the recovered threshold.
    """
    if WHERE_THE_READING_STARTED.search(said[max(0, at - THE_FROM_REACHES):at]):
        return False
    before = [found for found in A_PRESSURE_WRITTEN.finditer(
        said[max(0, at - THE_CLAUSE_AROUND_IT):at])]
    if before:
        return int(before[-1].group(1)) >= A_RECOVERED_SYSTOLIC
    after = A_PRESSURE_WRITTEN.search(said[ends:ends + THE_CLAUSE_AROUND_IT])
    return bool(after) and int(after.group(1)) >= A_RECOVERED_SYSTOLIC


def restated_in(said: str, row: AsAShockPulseIsSettled) -> Tuple[str, int]:
    """Move every pulse this passage restates.

    Args:
        said: The passage to read.
        row: The visit whose pulse has moved.

    Returns:
        The passage, and how many readings moved in it.
    """
    moved = 0

    def instead(found: re.Match[str]) -> str:
        nonlocal moved
        if beside_a_recovered_pressure(said, found.start(), found.end()):
            return found.group(1)
        moved += 1
        return found.group(1).replace(str(row.was), str(row.instead))

    return the_pulse_written_as(row.was).sub(instead, said), moved


def charted_on_arrival(rounds: List[Dict[str, Any]], row: AsAShockPulseIsSettled) -> bool:
    """Move the arrival round's pulse, which is the arrival observation itself.

    The round's warning score answers to the pulse, so it moves by the band the pulse has
    crossed. Left alone, 124 arrival rounds understated their patient by a median of two
    points against a corpus whose own median gap is nothing.

    Returns:
        `True` if the round moved, `False` otherwise.
    """
    if not rounds:
        return False
    arrival = rounds[0]
    vitals = arrival.get("vitals")
    if not isinstance(vitals, dict) or vitals.get("PR") != row.was:
        return False
    vitals["PR"] = row.instead
    stored = arrival.get("early_warning_score")
    if isinstance(stored, int):
        arrival["early_warning_score"] = moved_by(
            stored, what_a_pulse_scores(row.was), what_a_pulse_scores(row.instead))
    return True


def _charts(cohort: str) -> Dict[str, int]:
    """Move each visit's arrival pulse, its arrival round and its note's restatement."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = json.loads(path.read_text(encoding="utf-8"))
    moved: Dict[str, int] = {}
    for row in AS_A_SHOCK_PULSE_IS_SETTLED[cohort]:
        for event in charts.get(row.mrn) or ():
            if event["metadata"]["event_index"] != row.at:
                continue
            vitals = event.get("vitals") or {}
            if vitals.get("PR") == row.was:
                vitals["PR"] = row.instead
                moved["a pulse the pressure beside it denies"] = moved.get(
                    "a pulse the pressure beside it denies", 0) + 1
            if charted_on_arrival(event.get("observation_chart") or [], row):
                moved["its arrival round"] = moved.get("its arrival round", 0) + 1
            body = (event.get("note") or {}).get("note") or {}
            for field, said in body.items():
                if not isinstance(said, str):
                    continue
                body[field], count = restated_in(said, row)
                if count:
                    moved["a note restating it"] = moved.get("a note restating it", 0) + count
    if moved:
        corpus_files.write(path, charts)
    return moved


def _records(cohort: str) -> Dict[str, int]:
    """Move the encounter summary that restates each visit's pulse."""
    path = DATA_DIR / RECORD_FILES[cohort]
    people = json.loads(path.read_text(encoding="utf-8"))
    by_mrn = {person["mrn_no"]: person for person in people}
    moved = 0
    for row in AS_A_SHOCK_PULSE_IS_SETTLED[cohort]:
        person = by_mrn.get(row.mrn)
        if not person:
            continue
        for item in person.get("expected_event_timeline") or ():
            if item.get("event_index") != row.at:
                continue
            said = item.get("encounter_summary")
            if isinstance(said, str):
                item["encounter_summary"], count = restated_in(said, row)
                moved += count
    if moved:
        corpus_files.write(path, people)
    return {"a summary restating it": moved} if moved else {}


def main() -> Dict[str, Dict[str, int]]:
    """Settle both cohorts.

    Returns:
        What moved in each cohort, empty where the cohort was already settled.
    """
    settled = {}
    for cohort in CHART_FILES:
        counts = {**_charts(cohort), **_records(cohort)}
        if counts:
            settled[cohort] = counts
    return settled


if __name__ == "__main__":
    print(main())
