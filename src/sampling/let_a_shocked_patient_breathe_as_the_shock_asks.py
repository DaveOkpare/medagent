"""Let a shocked patient's breathing answer to the shock its own visit records.

265 arrivals record a pressure their patient is hypotensive at together with a breathing rate
the shock has not moved. 237 of them read exactly 18 and 23 read 16, which are the corpus's
two template rates: of 8,393 arrivals that are not in shock, 3,615 read exactly 16, and of 448
that are, 242 read exactly 18. Hypoperfusion drives the breathing through the acidosis it
causes, so a rate that has not moved off the template is the template, not an observation.

Three classes are left alone. 157 arrivals already breathe above the template and are what
this is drawn from. 14 have a cause that depresses the breathing instead of driving it --
opioid overdose, myxoedema coma, a raised intracranial pressure -- where a calm rate is the
right picture. And 12 are autonomic failure, where the low pressure is orthostatic and brings
no hypoperfusion with it, so nothing is driving the breathing at all; those are the same
records the pulse pass exempts, for the same reason.

The figures are the corpus's own. 115 of its shock arrivals are written above the template,
and the rate they pair with each pressure band is the centre each row takes -- 20 at a
systolic of 70 to 74, 23 at 80 to 84, 24 at 85 to 89 -- read between the bands rather than at
one. Inside that band the record's own measurements place it: a fever and a low saturation
each drive the breathing faster, and so does a pulse that has risen further, because the
breathing and the heart are compensating for the same thing. Nothing leaves the span the
corpus's own records occupy. The result covers all twelve rates between 19 and 30 that those
records use, and its largest group is 26 per cent of the class against the house's own 22.

No child is in the class: all 50 paediatric shock arrivals already breathe above the template.
No encounter summary states a breathing rate. The rate has three homes -- the arrival
`vitals`, the first `observation_chart` round, and the note's own restatement of it.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple, Any

from data import corpus_files
from sampling.warning_score import (
    moved_by, what_a_breathing_rate_scores)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}


class AsABreathingRateIsSettled(NamedTuple):
    """One visit's arrival breathing rate, and the rate its own shock asks for."""

    mrn: str
    at: int
    was: int
    instead: int


AS_A_BREATHING_RATE_IS_SETTLED: Dict[str, Tuple[AsABreathingRateIsSettled, ...]] = {
    "train": (
        AsABreathingRateIsSettled("PT000006", 26, 18, 29),  # 85/53, PR 130, T38.9, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000009", 16, 18, 23),  # 87/53, PR 109, T37.0, Severe acute pancreatitis with
        AsABreathingRateIsSettled("PT000011", 9, 18, 22),  # 85/53, PR 105, T36.7, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT000011", 11, 18, 22),  # 86/53, PR 105, T36.8, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT000012", 7, 17, 21),  # 84/50, PR 104, T36.6, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("PT000012", 17, 16, 22),  # 87/53, PR 101, T36.8, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("PT000012", 19, 16, 22),  # 87/53, PR 101, T36.6, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("PT000013", 26, 18, 27),  # 76/49, PR 132, T39.4, Septic shock
        AsABreathingRateIsSettled("PT000017", 19, 18, 23),  # 87/53, PR 109, T37.0, Puff adder (Bitis arietans) en
        AsABreathingRateIsSettled("PT000022", 25, 18, 28),  # 87/53, PR 111, T37.1, Anaphylaxis from hymenoptera s
        AsABreathingRateIsSettled("PT000028", 6, 18, 24),  # 84/53, PR 118, T37.2, Puerperal sepsis with septic s
        AsABreathingRateIsSettled("PT000031", 24, 18, 20),  # 75/49, PR 108, T37.2, Generalised peritonitis from p
        AsABreathingRateIsSettled("PT000042", 7, 18, 23),  # 87/53, PR 109, T37.0, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT000046", 13, 18, 25),  # 75/49, PR 114, T36.9, Anaphylaxis from hymenoptera s
        AsABreathingRateIsSettled("PT000048", 21, 18, 23),  # 86/53, PR 112, T36.8, Puff adder (Bitis arietans) en
        AsABreathingRateIsSettled("PT000050", 3, 18, 21),  # 76/49, PR 114, T36.8, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT000053", 6, 16, 22),  # 87/53, PR 101, T36.8, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("PT000053", 21, 18, 25),  # 77/49, PR 114, T37.1, Anaphylaxis from hymenoptera s
        AsABreathingRateIsSettled("PT000056", 26, 18, 27),  # 75/49, PR 132, T39.3, Septic shock
        AsABreathingRateIsSettled("PT000058", 7, 18, 23),  # 87/53, PR 109, T37.0, Severe acute pancreatitis with
        AsABreathingRateIsSettled("PT000061", 12, 16, 22),  # 87/53, PR 101, T36.9, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("PT000066", 12, 18, 24),  # 84/53, PR 117, T37.2, Pneumococcal meningitis
        AsABreathingRateIsSettled("PT000073", 19, 18, 21),  # 75/49, PR 114, T37.2, Pneumococcal meningitis
        AsABreathingRateIsSettled("PT000074", 3, 16, 22),  # 87/53, PR 101, T37.0, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("PT000074", 6, 16, 22),  # 87/53, PR 101, T36.7, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("PT000075", 10, 18, 29),  # 78/49, PR 135, T39.6, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000075", 17, 18, 28),  # 76/44, PR 133, T39.5, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000082", 22, 18, 23),  # 87/53, PR 111, T36.9, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT000083", 15, 18, 23),  # 87/53, PR 110, T37.0, Carpet viper (Echis) envenomat
        AsABreathingRateIsSettled("PT000089", 6, 18, 26),  # 74/49, PR 129, T39.2, Septic shock
        AsABreathingRateIsSettled("PT000090", 2, 16, 22),  # 87/53, PR 102, T36.8, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("PT000090", 4, 16, 22),  # 87/53, PR 102, T37.0, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("PT000092", 13, 18, 29),  # 85/53, PR 128, T38.9, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000098", 9, 18, 23),  # 87/53, PR 109, T36.6, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000098", 13, 18, 23),  # 87/53, PR 105, T36.7, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000101", 2, 18, 23),  # 87/53, PR 105, T37.0, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000101", 5, 18, 23),  # 87/53, PR 109, T36.6, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000110", 4, 16, 23),  # 87/53, PR 110, T36.7, Sickle cell disease with acute
        AsABreathingRateIsSettled("PT000110", 8, 16, 23),  # 87/53, PR 110, T36.9, Sickle cell disease with acute
        AsABreathingRateIsSettled("PT000119", 2, 18, 23),  # 87/53, PR 105, T36.7, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000119", 4, 18, 23),  # 87/53, PR 109, T36.8, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000119", 6, 18, 27),  # 75/49, PR 133, T39.3, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000119", 7, 18, 26),  # 85/53, PR 105, T36.8, Anaphylaxis
        AsABreathingRateIsSettled("PT000120", 9, 18, 26),  # 78/49, PR 114, T37.0, Tension haemopneumothorax from
        AsABreathingRateIsSettled("PT000121", 12, 18, 22),  # 86/53, PR 105, T36.8, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT000125", 18, 18, 22),  # 87/53, PR 106, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000125", 20, 18, 22),  # 87/53, PR 106, T37.2, Recurrent cholera with severe 
        AsABreathingRateIsSettled("PT000128", 7, 18, 26),  # 74/49, PR 130, T39.2, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000136", 12, 18, 24),  # 87/53, PR 113, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000138", 10, 18, 23),  # 87/53, PR 109, T36.8, Severe acute pancreatitis with
        AsABreathingRateIsSettled("PT000147", 9, 18, 23),  # 87/53, PR 110, T37.0, Puff adder (Bitis arietans) en
        AsABreathingRateIsSettled("PT000149", 4, 18, 29),  # 78/49, PR 137, T39.6, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000149", 9, 18, 23),  # 87/53, PR 112, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000149", 14, 18, 30),  # 84/53, PR 134, T38.9, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000156", 2, 18, 24),  # 87/53, PR 114, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000161", 12, 18, 21),  # 77/49, PR 113, T36.9, Ruptured tubal ectopic pregnan
        AsABreathingRateIsSettled("PT000171", 9, 18, 23),  # 87/53, PR 109, T36.9, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT000175", 20, 18, 26),  # 78/49, PR 114, T37.2, Anaphylaxis
        AsABreathingRateIsSettled("PT000192", 10, 18, 23),  # 87/53, PR 109, T36.6, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000197", 14, 18, 23),  # 87/53, PR 105, T36.8, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000200", 18, 18, 21),  # 78/49, PR 110, T37.2, Hypovolaemic shock from severe
        AsABreathingRateIsSettled("PT000203", 9, 16, 22),  # 87/53, PR 101, T36.9, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("PT000203", 15, 16, 22),  # 87/53, PR 101, T36.7, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("PT000210", 21, 18, 22),  # 87/53, PR 106, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000215", 3, 18, 23),  # 87/53, PR 109, T36.7, Severe acute pancreatitis with
        AsABreathingRateIsSettled("PT000215", 4, 18, 24),  # 85/53, PR 116, T36.7, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT000220", 8, 18, 23),  # 87/53, PR 109, T36.6, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000220", 10, 16, 22),  # 79/59, PR 118, T36.8, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000220", 15, 18, 23),  # 87/53, PR 105, T36.8, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000220", 19, 16, 20),  # 80/56, PR 101, T37.0, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000229", 10, 18, 28),  # 87/53, PR 110, T37.1, Anaphylaxis from hymenoptera s
        AsABreathingRateIsSettled("PT000230", 5, 18, 27),  # 74/49, PR 132, T39.2, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000239", 17, 18, 28),  # 76/49, PR 134, T39.4, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000239", 18, 18, 27),  # 86/53, PR 105, T36.9, Anaphylaxis
        AsABreathingRateIsSettled("PT000243", 10, 18, 26),  # 74/49, PR 130, T39.2, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000246", 15, 18, 28),  # 77/49, PR 134, T39.5, Septic shock
        AsABreathingRateIsSettled("PT000257", 17, 18, 29),  # 78/49, PR 136, T39.6, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000258", 16, 18, 21),  # 77/49, PR 112, T37.2, Generalised peritonitis from p
        AsABreathingRateIsSettled("PT000263", 10, 18, 23),  # 87/53, PR 112, T37.0, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT000267", 6, 18, 23),  # 87/53, PR 107, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000269", 20, 16, 22),  # 87/53, PR 101, T36.6, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("PT000278", 16, 18, 23),  # 87/53, PR 109, T36.8, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000280", 13, 18, 21),  # 76/49, PR 113, T37.2, Pneumococcal meningitis
        AsABreathingRateIsSettled("PT000288", 23, 18, 23),  # 87/53, PR 109, T36.8, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000289", 3, 18, 20),  # 75/49, PR 111, T37.2, Generalised peritonitis from p
        AsABreathingRateIsSettled("PT000299", 5, 18, 22),  # 87/53, PR 106, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000310", 13, 18, 23),  # 87/53, PR 110, T37.2, Recurrent cholera with severe 
        AsABreathingRateIsSettled("PT000317", 6, 18, 24),  # 84/53, PR 117, T36.6, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT000323", 20, 18, 25),  # 87/53, PR 105, T38.9, Obstructed infected kidney fro
        AsABreathingRateIsSettled("PT000334", 15, 18, 21),  # 75/49, PR 113, T36.9, Hypovolaemic shock from severe
        AsABreathingRateIsSettled("PT000336", 8, 18, 23),  # 84/53, PR 115, T36.6, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT000345", 9, 18, 24),  # 87/53, PR 112, T37.2, Pneumococcal meningitis
        AsABreathingRateIsSettled("PT000346", 15, 18, 25),  # 87/53, PR 105, T38.9, Obstructed infected kidney fro
        AsABreathingRateIsSettled("PT000348", 21, 18, 21),  # 76/49, PR 113, T37.2, Generalised peritonitis from p
        AsABreathingRateIsSettled("PT000352", 5, 18, 22),  # 87/53, PR 105, T37.0, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT000353", 7, 18, 23),  # 86/53, PR 113, T36.8, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT000355", 3, 16, 23),  # 87/53, PR 110, T36.9, Sickle cell disease with acute
        AsABreathingRateIsSettled("PT000355", 7, 16, 23),  # 87/53, PR 110, T36.7, Sickle cell disease with acute
        AsABreathingRateIsSettled("PT000355", 13, 16, 23),  # 87/53, PR 110, T36.6, Sickle cell disease with acute
        AsABreathingRateIsSettled("PT000357", 6, 18, 23),  # 87/53, PR 105, T36.6, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000357", 7, 18, 23),  # 87/53, PR 109, T36.8, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000363", 17, 18, 27),  # 87/53, PR 108, T37.2, Tension pneumothorax
        AsABreathingRateIsSettled("PT000369", 15, 18, 20),  # 75/49, PR 110, T36.9, Marburg virus disease (confirm
        AsABreathingRateIsSettled("PT000371", 21, 18, 20),  # 76/49, PR 112, T36.8, Ruptured tubal ectopic pregnan
        AsABreathingRateIsSettled("PT000375", 9, 18, 22),  # 85/53, PR 105, T36.7, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT000375", 10, 18, 22),  # 86/53, PR 105, T36.8, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT000377", 24, 18, 25),  # 77/49, PR 113, T37.1, Anaphylaxis from hymenoptera s
        AsABreathingRateIsSettled("PT000379", 9, 18, 23),  # 87/53, PR 110, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000381", 9, 18, 25),  # 76/49, PR 113, T37.0, Anaphylaxis from hymenoptera s
        AsABreathingRateIsSettled("PT000381", 10, 18, 23),  # 87/53, PR 110, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000386", 8, 18, 25),  # 87/53, PR 105, T38.9, Obstructed infected kidney fro
        AsABreathingRateIsSettled("PT000386", 9, 18, 27),  # 75/49, PR 129, T39.3, Septic shock
        AsABreathingRateIsSettled("PT000389", 17, 18, 29),  # 78/49, PR 136, T39.6, Septic shock
        AsABreathingRateIsSettled("PT000405", 9, 18, 20),  # 76/49, PR 113, T36.8, Penetrating abdominal gunshot 
        AsABreathingRateIsSettled("PT000406", 13, 18, 21),  # 77/49, PR 110, T37.2, Pneumococcal meningitis
        AsABreathingRateIsSettled("PT000429", 15, 18, 22),  # 85/53, PR 105, T36.7, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT000429", 17, 18, 22),  # 87/53, PR 105, T37.0, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT000434", 1, 18, 23),  # 87/53, PR 109, T37.0, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000434", 4, 18, 23),  # 87/53, PR 105, T37.0, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000444", 6, 18, 24),  # 87/53, PR 110, T37.2, Puerperal sepsis with septic s
        AsABreathingRateIsSettled("PT000451", 5, 18, 21),  # 76/49, PR 113, T37.0, Hypovolaemic shock from severe
        AsABreathingRateIsSettled("PT000453", 15, 18, 23),  # 87/53, PR 105, T36.9, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000453", 19, 14, 22),  # 76/57, PR 115, T36.6, Atrial fibrillation with rapid
        AsABreathingRateIsSettled("PT000474", 1, 18, 22),  # 84/53, PR 105, T36.6, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT000489", 13, 18, 24),  # 85/53, PR 116, T36.7, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT000496", 12, 18, 29),  # 87/53, PR 125, T39.1, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000498", 3, 18, 23),  # 87/53, PR 111, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000536", 1, 18, 27),  # 76/49, PR 132, T39.4, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000539", 1, 18, 28),  # 76/49, PR 134, T39.4, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000540", 1, 18, 27),  # 75/49, PR 132, T39.3, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000547", 1, 18, 20),  # 76/49, PR 112, T36.8, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT000550", 1, 18, 21),  # 76/49, PR 114, T37.2, Pneumococcal meningitis
        AsABreathingRateIsSettled("PT000562", 1, 18, 19),  # 74/49, PR 110, T36.6, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT000574", 1, 18, 21),  # 75/49, PR 114, T37.2, Pneumococcal meningitis
        AsABreathingRateIsSettled("PT000579", 1, 18, 20),  # 76/49, PR 112, T36.8, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT000592", 1, 16, 22),  # 87/53, PR 101, T37.0, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("PT000594", 1, 18, 29),  # 78/49, PR 137, T39.6, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000603", 1, 18, 19),  # 74/49, PR 110, T36.6, Ruptured tubal ectopic pregnan
        AsABreathingRateIsSettled("PT000608", 1, 18, 24),  # 75/49, PR 112, T36.9, Anaphylaxis from hymenoptera s
        AsABreathingRateIsSettled("PT000611", 1, 18, 28),  # 77/49, PR 132, T39.5, Septic shock
        AsABreathingRateIsSettled("PT000616", 1, 18, 20),  # 76/49, PR 111, T36.8, Carpet viper (Echis) envenomat
        AsABreathingRateIsSettled("PT000621", 1, 18, 20),  # 76/49, PR 112, T36.8, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT000623", 1, 18, 21),  # 77/49, PR 113, T36.9, Primary postpartum haemorrhage
        AsABreathingRateIsSettled("PT000719", 1, 16, 22),  # 87/53, PR 101, T36.7, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("PT000746", 1, 18, 26),  # 80/50, PR 114, T37.2, Anaphylaxis
        AsABreathingRateIsSettled("PT000761", 1, 18, 23),  # 87/53, PR 110, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000801", 1, 18, 24),  # 86/53, PR 114, T36.8, Puff adder (Bitis arietans) en
        AsABreathingRateIsSettled("PT000803", 1, 18, 22),  # 80/50, PR 113, T36.9, Ruptured tubal ectopic pregnan
        AsABreathingRateIsSettled("PT000806", 1, 18, 24),  # 85/53, PR 117, T36.7, Penetrating abdominal gunshot 
        AsABreathingRateIsSettled("PT000812", 1, 18, 23),  # 87/53, PR 112, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000816", 1, 18, 28),  # 84/53, PR 118, T36.7, Anaphylaxis from hymenoptera s
        AsABreathingRateIsSettled("PT000817", 1, 18, 24),  # 87/53, PR 113, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000817", 2, 17, 24),  # 87/53, PR 113, T37.1, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000837", 1, 18, 22),  # 80/50, PR 112, T36.8, Ruptured tubal ectopic pregnan
        AsABreathingRateIsSettled("PT000845", 1, 18, 29),  # 80/50, PR 136, T39.3, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000850", 1, 18, 22),  # 80/50, PR 114, T37.0, Primary postpartum haemorrhage
        AsABreathingRateIsSettled("PT000853", 1, 18, 30),  # 87/53, PR 128, T39.2, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT000857", 1, 18, 23),  # 86/53, PR 112, T36.8, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT000865", 1, 18, 23),  # 87/53, PR 112, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000866", 1, 18, 22),  # 80/50, PR 116, T37.0, Carpet viper (Echis) envenomat
        AsABreathingRateIsSettled("PT000867", 1, 18, 23),  # 80/50, PR 118, T37.2, Generalised peritonitis from p
        AsABreathingRateIsSettled("PT000878", 1, 18, 21),  # 80/50, PR 107, T37.0, Puff adder (Bitis arietans) en
        AsABreathingRateIsSettled("PT000884", 1, 18, 28),  # 87/53, PR 112, T37.2, Tension pneumothorax
        AsABreathingRateIsSettled("PT000890", 1, 18, 22),  # 80/50, PR 113, T36.9, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT000891", 1, 18, 23),  # 87/53, PR 111, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000893", 1, 18, 23),  # 80/50, PR 119, T36.9, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT000909", 1, 18, 23),  # 87/53, PR 110, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000912", 1, 18, 21),  # 80/50, PR 111, T36.7, Ruptured tubal ectopic pregnan
        AsABreathingRateIsSettled("PT000916", 1, 18, 25),  # 87/53, PR 105, T38.9, Obstructed infected kidney fro
        AsABreathingRateIsSettled("PT000916", 2, 16, 27),  # 81/51, PR 131, T38.6, Obstructed infected kidney fro
        AsABreathingRateIsSettled("PT000935", 1, 18, 22),  # 87/53, PR 105, T36.9, Severe acute pancreatitis with
        AsABreathingRateIsSettled("PT000943", 1, 18, 24),  # 86/53, PR 114, T37.2, Generalised peritonitis from p
        AsABreathingRateIsSettled("PT000948", 1, 18, 23),  # 87/53, PR 112, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT000979", 1, 18, 25),  # 87/53, PR 105, T38.9, Obstructed infected kidney fro
        AsABreathingRateIsSettled("PT000994", 1, 18, 30),  # 80/50, PR 137, T39.4, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT001022", 1, 18, 24),  # 87/53, PR 112, T37.2, Puerperal sepsis with septic s
        AsABreathingRateIsSettled("PT001031", 1, 18, 30),  # 86/53, PR 130, T39.0, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT001036", 1, 18, 24),  # 87/53, PR 110, T37.1, Marburg virus disease (confirm
        AsABreathingRateIsSettled("PT001042", 1, 18, 23),  # 87/53, PR 111, T37.0, Carpet viper (Echis) envenomat
        AsABreathingRateIsSettled("PT001043", 1, 18, 23),  # 87/53, PR 109, T36.7, Severe acute pancreatitis with
        AsABreathingRateIsSettled("PT001057", 1, 18, 24),  # 86/53, PR 115, T37.2, Puerperal sepsis with septic s
        AsABreathingRateIsSettled("PT001063", 1, 18, 30),  # 80/50, PR 137, T39.4, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT001065", 1, 18, 22),  # 87/53, PR 105, T37.0, Severe acute pancreatitis with
        AsABreathingRateIsSettled("PT001068", 1, 18, 24),  # 84/53, PR 118, T37.2, Puerperal sepsis with septic s
        AsABreathingRateIsSettled("PT001070", 1, 18, 30),  # 80/50, PR 138, T39.5, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT001072", 1, 18, 24),  # 84/53, PR 118, T37.2, Pneumococcal meningitis
        AsABreathingRateIsSettled("PT001076", 1, 18, 23),  # 85/53, PR 114, T36.7, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT001076", 2, 18, 23),  # 84/53, PR 116, T36.6, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT001085", 1, 18, 30),  # 80/50, PR 138, T39.3, Acute pyelonephritis with seps
        AsABreathingRateIsSettled("PT001088", 1, 18, 23),  # 87/53, PR 112, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT001120", 1, 18, 23),  # 87/53, PR 112, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT001123", 1, 18, 25),  # 87/53, PR 105, T38.9, Obstructed infected kidney fro
        AsABreathingRateIsSettled("PT001145", 1, 18, 25),  # 87/53, PR 105, T38.9, Obstructed infected kidney fro
        AsABreathingRateIsSettled("PT001163", 1, 18, 29),  # 80/50, PR 137, T39.3, Septic shock
        AsABreathingRateIsSettled("PT001179", 1, 18, 28),  # 87/53, PR 112, T37.2, Tension pneumothorax
        AsABreathingRateIsSettled("PT001190", 1, 18, 23),  # 87/53, PR 112, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT001198", 1, 18, 25),  # 87/53, PR 105, T38.9, Obstructed infected kidney fro
        AsABreathingRateIsSettled("PT001228", 1, 18, 26),  # 80/50, PR 111, T36.7, Tension haemopneumothorax from
        AsABreathingRateIsSettled("PT001233", 1, 18, 25),  # 87/53, PR 105, T38.9, Obstructed infected kidney fro
        AsABreathingRateIsSettled("PT001233", 2, 18, 28),  # 81/53, PR 135, T38.8, Obstructed infected kidney fro
        AsABreathingRateIsSettled("PT001235", 1, 18, 22),  # 80/50, PR 113, T36.9, Acute bleeding under evaluatio
        AsABreathingRateIsSettled("PT001240", 1, 18, 26),  # 80/50, PR 113, T36.9, Tension haemopneumothorax from
        AsABreathingRateIsSettled("PT001244", 1, 18, 23),  # 87/53, PR 111, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT001247", 1, 18, 24),  # 84/53, PR 117, T37.2, Puerperal sepsis with septic s
        AsABreathingRateIsSettled("PT001248", 1, 18, 22),  # 80/50, PR 113, T36.9, Ruptured tubal ectopic pregnan
        AsABreathingRateIsSettled("PT001251", 1, 18, 23),  # 86/53, PR 113, T36.8, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT001273", 1, 18, 24),  # 85/53, PR 115, T37.2, Pneumococcal meningitis
        AsABreathingRateIsSettled("PT001274", 1, 18, 28),  # 86/53, PR 115, T36.9, Anaphylaxis from hymenoptera s
        AsABreathingRateIsSettled("PT001279", 1, 18, 28),  # 87/53, PR 112, T37.2, Tension pneumothorax
        AsABreathingRateIsSettled("PT001282", 1, 18, 22),  # 80/50, PR 118, T36.9, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT001290", 1, 18, 23),  # 80/50, PR 119, T37.0, Carpet viper (Echis) envenomat
        AsABreathingRateIsSettled("PT001297", 1, 18, 23),  # 87/53, PR 111, T37.0, Penetrating abdominal gunshot 
        AsABreathingRateIsSettled("PT001305", 1, 18, 24),  # 87/53, PR 111, T37.2, Pneumococcal meningitis
        AsABreathingRateIsSettled("PT001315", 1, 18, 23),  # 80/50, PR 119, T37.2, Pneumococcal meningitis
        AsABreathingRateIsSettled("PT001321", 1, 18, 24),  # 84/53, PR 117, T36.6, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT001327", 1, 18, 28),  # 87/53, PR 111, T37.2, Tension pneumothorax
        AsABreathingRateIsSettled("PT001335", 1, 18, 22),  # 80/50, PR 113, T36.9, Primary postpartum haemorrhage
        AsABreathingRateIsSettled("PT001352", 1, 18, 23),  # 87/53, PR 111, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("PT001360", 1, 18, 22),  # 80/50, PR 118, T36.9, Polytrauma from a road traffic
        AsABreathingRateIsSettled("PT001368", 1, 18, 23),  # 86/53, PR 113, T36.8, Puff adder (Bitis arietans) en
        AsABreathingRateIsSettled("PT001394", 1, 18, 24),  # 85/53, PR 115, T36.7, Penetrating abdominal gunshot 
        AsABreathingRateIsSettled("PT001397", 1, 18, 27),  # 86/53, PR 105, T36.8, Tension haemopneumothorax from
        AsABreathingRateIsSettled("PT001403", 1, 18, 23),  # 80/50, PR 117, T37.2, Pneumococcal meningitis
        AsABreathingRateIsSettled("PT001404", 1, 18, 24),  # 85/53, PR 116, T37.2, Pneumococcal meningitis
        AsABreathingRateIsSettled("PT001404", 2, 18, 24),  # 84/53, PR 118, T37.2, Recurrent pneumococcal meningi
        AsABreathingRateIsSettled("PT001405", 1, 18, 26),  # 80/50, PR 112, T37.0, Anaphylaxis
        AsABreathingRateIsSettled("PT001412", 1, 18, 27),  # 87/53, PR 105, T37.1, Anaphylaxis
    ),
    "eval": (
        AsABreathingRateIsSettled("EV000005", 7, 18, 21),  # 78/49, PR 114, T37.0, Primary postpartum haemorrhage
        AsABreathingRateIsSettled("EV000010", 11, 18, 29),  # 78/49, PR 138, T39.6, Septic shock
        AsABreathingRateIsSettled("EV000018", 18, 18, 23),  # 86/53, PR 110, T36.8, Puff adder (Bitis arietans) en
        AsABreathingRateIsSettled("EV000019", 11, 18, 29),  # 78/49, PR 138, T39.6, Septic shock
        AsABreathingRateIsSettled("EV000022", 2, 18, 23),  # 84/53, PR 116, T36.6, Puff adder (Bitis arietans) en
        AsABreathingRateIsSettled("EV000028", 6, 18, 24),  # 87/53, PR 110, T37.0, Marburg virus disease (confirm
        AsABreathingRateIsSettled("EV000028", 7, 18, 22),  # 78/49, PR 114, T37.2, Generalised peritonitis from p
        AsABreathingRateIsSettled("EV000041", 5, 18, 20),  # 76/49, PR 112, T36.8, Ruptured tubal ectopic pregnan
        AsABreathingRateIsSettled("EV000065", 20, 16, 22),  # 87/53, PR 101, T36.9, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("EV000065", 22, 16, 22),  # 87/53, PR 101, T37.0, Decompensated cirrhosis with v
        AsABreathingRateIsSettled("EV000081", 1, 18, 21),  # 76/49, PR 111, T37.0, Hypovolaemic shock from severe
        AsABreathingRateIsSettled("EV000088", 13, 18, 19),  # 74/49, PR 107, T36.8, Hypovolaemic shock from severe
        AsABreathingRateIsSettled("EV000090", 7, 18, 28),  # 77/49, PR 136, T39.5, Septic shock
        AsABreathingRateIsSettled("EV000095", 7, 18, 21),  # 76/49, PR 111, T37.0, Hypovolaemic shock from severe
        AsABreathingRateIsSettled("EV000168", 12, 18, 26),  # 74/49, PR 128, T39.2, Septic shock
        AsABreathingRateIsSettled("EV000175", 9, 18, 23),  # 85/53, PR 114, T36.7, Saw-scaled viper (Echis pyrami
        AsABreathingRateIsSettled("EV000202", 13, 18, 21),  # 76/49, PR 113, T37.0, Hypovolaemic shock from severe
        AsABreathingRateIsSettled("EV000212", 21, 18, 24),  # 87/53, PR 114, T37.2, Recurrent cholera with severe 
        AsABreathingRateIsSettled("EV000218", 5, 18, 21),  # 76/49, PR 116, T37.2, Generalised peritonitis from p
        AsABreathingRateIsSettled("EV000223", 14, 18, 23),  # 86/53, PR 113, T36.8, Polytrauma from a road traffic
        AsABreathingRateIsSettled("EV000229", 20, 18, 25),  # 87/53, PR 105, T38.9, Obstructed infected kidney fro
        AsABreathingRateIsSettled("EV000279", 4, 18, 24),  # 86/53, PR 116, T36.9, Marburg virus disease (confirm
        AsABreathingRateIsSettled("EV000325", 1, 18, 20),  # 74/49, PR 112, T36.8, Hypovolaemic shock from severe
        AsABreathingRateIsSettled("EV000325", 2, 17, 24),  # 67/51, PR 124, T37.1, Hypovolaemic shock from severe
        AsABreathingRateIsSettled("EV000326", 1, 18, 21),  # 75/49, PR 114, T36.9, Hypovolaemic shock from severe
        AsABreathingRateIsSettled("EV000326", 2, 18, 21),  # 77/49, PR 115, T37.1, Hypovolaemic shock from severe
        AsABreathingRateIsSettled("EV000358", 1, 18, 24),  # 75/49, PR 111, T36.7, Tension haemopneumothorax from
        AsABreathingRateIsSettled("EV000365", 1, 18, 20),  # 75/49, PR 112, T37.2, Generalised peritonitis from p
        AsABreathingRateIsSettled("EV000393", 1, 18, 23),  # 87/53, PR 111, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("EV000393", 2, 17, 23),  # 87/53, PR 111, T37.2, Cholera with severe dehydratio
        AsABreathingRateIsSettled("EV000394", 2, 18, 29),  # 85/50, PR 150, T36.7, Severe cholera, ongoing
        AsABreathingRateIsSettled("EV000395", 1, 18, 25),  # 87/53, PR 105, T38.9, Obstructed infected kidney fro
        AsABreathingRateIsSettled("EV000420", 1, 18, 22),  # 87/53, PR 105, T36.9, Severe acute pancreatitis with
        AsABreathingRateIsSettled("EV000463", 1, 18, 26),  # 80/50, PR 111, T36.9, Anaphylaxis
        AsABreathingRateIsSettled("EV000463", 2, 18, 26),  # 84/53, PR 105, T36.7, Anaphylaxis
        AsABreathingRateIsSettled("EV000472", 1, 18, 23),  # 80/50, PR 118, T37.2, Pneumococcal meningitis
        AsABreathingRateIsSettled("EV000473", 1, 18, 29),  # 80/50, PR 136, T39.3, Septic shock
        AsABreathingRateIsSettled("EV000481", 1, 18, 26),  # 80/50, PR 112, T37.0, Anaphylaxis
    ),
}

# A pressure this high is a recovered one, so a rate belonging to it is a later reading. A
# reading belongs to the pressure nearest before it, and one introduced as where something
# started is the arrival reading whatever the sentence has since reached.
A_RECOVERED_SYSTOLIC = 100
A_PRESSURE_WRITTEN = re.compile(r"(\d{2,3})/\d{2,3}")
THE_CLAUSE_AROUND_IT = 60
WHERE_THE_READING_STARTED = re.compile(r"\bfrom\b[^.;]{0,24}$", re.I)
THE_FROM_REACHES = 30


def the_rate_written_as(figure: int) -> re.Pattern[str]:
    """A pattern for this breathing rate where the prose says it is one.

    A pulse and a saturation share the figure's shape, so only a reading under a breathing
    label, or carrying one of its units, is matched.

    Args:
        figure: The rate to look for.

    Returns:
        A compiled pattern whose first group is the figure itself.
    """
    return re.compile(
        rf"((?:(?:RR|respiratory[\s\u2011-]*rate|resp(?:iration)?s?)\s*(?:of|at|=|:)?\s*{figure})"
        rf"|(?:{figure}(?=\s*(?:/min|breaths|/minute))))", re.I)


def beside_a_recovered_pressure(said: str, at: int, ends: int) -> bool:
    """Whether the reading at this position belongs to a pressure that has recovered.

    Returns:
        `True` if the pressure nearest the reading is at or above the recovered threshold.
    """
    if WHERE_THE_READING_STARTED.search(said[max(0, at - THE_FROM_REACHES):at]):
        return False
    before = list(A_PRESSURE_WRITTEN.finditer(said[max(0, at - THE_CLAUSE_AROUND_IT):at]))
    if before:
        return int(before[-1].group(1)) >= A_RECOVERED_SYSTOLIC
    after = A_PRESSURE_WRITTEN.search(said[ends:ends + THE_CLAUSE_AROUND_IT])
    return bool(after) and int(after.group(1)) >= A_RECOVERED_SYSTOLIC


def restated_in(said: str, row: AsABreathingRateIsSettled) -> Tuple[str, int]:
    """Move every breathing rate this passage restates for the arrival.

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

    return the_rate_written_as(row.was).sub(instead, said), moved


def charted_on_arrival(rounds: List[Dict[str, Any]], row: AsABreathingRateIsSettled) -> bool:
    """Move the arrival round's rate, which is the arrival observation itself.

    The round's warning score answers to the breathing rate, so it moves by the band the rate
    has crossed rather than being recomputed, which would discard the record's own offset
    from the standard.

    Returns:
        `True` if the round moved, `False` otherwise.
    """
    if not rounds:
        return False
    arrival = rounds[0]
    vitals = arrival.get("vitals")
    if not isinstance(vitals, dict) or vitals.get("RR") != row.was:
        return False
    vitals["RR"] = row.instead
    stored = arrival.get("early_warning_score")
    if isinstance(stored, int):
        arrival["early_warning_score"] = moved_by(
            stored, what_a_breathing_rate_scores(row.was),
            what_a_breathing_rate_scores(row.instead))
    return True


def _cohort(cohort: str) -> Dict[str, int]:
    """Move each visit's arrival rate, its arrival round and its note's restatement."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = json.loads(path.read_text(encoding="utf-8"))
    moved: Dict[str, int] = {}

    def count(key: str, by: int = 1) -> None:
        moved[key] = moved.get(key, 0) + by

    for row in AS_A_BREATHING_RATE_IS_SETTLED[cohort]:
        for event in charts.get(row.mrn) or ():
            if event["metadata"]["event_index"] != row.at:
                continue
            vitals = event.get("vitals") or {}
            if vitals.get("RR") == row.was:
                vitals["RR"] = row.instead
                count("a breathing rate the shock has not moved")
            if charted_on_arrival(event.get("observation_chart") or [], row):
                count("its arrival round")
            body = (event.get("note") or {}).get("note") or {}
            for field, said in body.items():
                if not isinstance(said, str):
                    continue
                body[field], found = restated_in(said, row)
                if found:
                    count("a note restating it", found)
    if moved:
        corpus_files.write(path, charts)
    return moved


def main() -> Dict[str, Dict[str, int]]:
    """Settle both cohorts.

    Returns:
        What moved in each cohort, empty where the cohort was already settled.
    """
    return {cohort: counts for cohort in CHART_FILES if (counts := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
