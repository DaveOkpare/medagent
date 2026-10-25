"""Keeping an industrial exposure in a life that could have supplied it.

Silicosis takes ten to thirty years of silica and shows itself long afterwards, so a bank
supervisor, a pharmacist or a retired civil servant can have it -- from the quarry they worked
before the job they hold now, which is how the record has to say it. An irritant hand dermatitis
flaring with engine oils and solvents belongs to hands that are in them.

Not every incidental activity is an occupation: most households in this corpus farm a plot
alongside whatever they are paid for, so a teacher, a tailor, a truck driver and a seven-year-old
stung by bees or bitten by a snake "while farming" are all left alone.
"""

import json
import pathlib
import re

import pytest

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = (("patients.json", "emr.json"), ("patient_eval.json", "emr_eval.json"))
SENTENCE = re.compile(r"[^.;\n]+[.;]?")
# The exposure put down to work the patient did. A clinical sentence that merely names silica
# -- "silica exposure raises the risk of tuberculosis", "advise cessation of further dust
# exposure" -- attributes nothing to anybody and is not read here.
A_SILICA_EXPOSURE = re.compile(r"quarrying|quarry work|stone[\s\u2011-]?crushing|quarry worker|"
                               r"quarry and stone", re.I)
A_DUSTY_TRADE = re.compile(r"miner|mining|quarr|construct|bricklay|stone|mason|weld|foundry|"
                           r"factory|labor|labour|driller|engineer|day laborer", re.I)
# The exposure spoken of as finished, or as belonging to work the patient no longer does.
IT_IS_BEHIND_THEM = re.compile(r"\bbefore\b|\bearlier\b|\bformer\w*\b|used to\b|years (?:he|she) "
                               r"spent|\bretired\b|\bprevious\w*\b|no longer", re.I)
# Engine oils and solvents put in the patient's own hands at work.
IT_IS_THEIR_OWN_WORK = re.compile(r"(?:handling|works with|working with|handles) engine oils and "
                                  r"solvents", re.I)
A_TRADE_WITH_MACHINES = re.compile(r"mechanic|driver|rider|logistic|workshop|garage|machin|"
                                   r"engineer|electrician|factory|fitter|welder", re.I)


@pytest.fixture(scope="module")
def everyone():
    """Every patient with their visits."""
    held = []
    for patient_file, emr_file in COHORTS:
        emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
        for patient in json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8")):
            held.append((patient, emr.get(patient["mrn_no"]) or []))
    return held


def _passages(patient, encounters):
    """Every written passage about one patient: their notes and their planned summaries."""
    for entry in patient.get("expected_event_timeline") or ():
        yield f"timeline {entry.get('event_index')}", str(entry.get("encounter_summary") or "")
    for encounter in encounters:
        for field, written in ((encounter.get("note") or {}).get("note") or {}).items():
            if isinstance(written, str):
                yield f"visit {encounter['metadata']['event_index']} {field}", written


def test_a_silica_exposure_outside_a_dusty_trade_is_spoken_of_as_past(everyone):
    for patient, encounters in everyone:
        if A_DUSTY_TRADE.search(str(patient.get("occupation") or "")):
            continue
        for where, written in _passages(patient, encounters):
            for sentence in SENTENCE.findall(written):
                if not A_SILICA_EXPOSURE.search(sentence):
                    continue
                assert IT_IS_BEHIND_THEM.search(sentence), (
                    f"{patient['mrn_no']} ({patient.get('occupation')}) {where}: "
                    f"{sentence.strip()[:120]}")


def test_engine_oils_are_in_the_hands_of_somebody_who_works_with_them(everyone):
    for patient, encounters in everyone:
        if A_TRADE_WITH_MACHINES.search(str(patient.get("occupation") or "")):
            continue
        for where, written in _passages(patient, encounters):
            found = IT_IS_THEIR_OWN_WORK.search(written)
            assert found is None, (f"{patient['mrn_no']} ({patient.get('occupation')}) {where}: "
                                   f"{found.group(0)}")
