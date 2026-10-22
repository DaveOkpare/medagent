"""Take the diseases nobody has out of the backgrounds that list them.

A note that opens "on a background of hypertension, type 2 diabetes mellitus, dyslipidaemia and
obesity" is quoting the patient's problem list, so every name in it has to be on that list or
diagnosed somewhere in the record. Seventy clauses name something that is neither: a dyslipidaemia
and an obesity carried along behind a real hypertension and a real diabetes, an Alzheimer's disease
in a record with no cognitive assessment in it, a mixed dementia in a record about kidneys.

Only an affirmative background is read. "No known diabetes", "denies a history of hypertension" and
a red-flag list ("return if you develop fever, spreading redness or ulceration") all name a disease
the patient does not have, correctly, so a clause under a negation is left alone.

The item is removed from the list and the list is rewritten with its own punctuation. A clause every
one of whose names is absent is reported rather than emptied, because what is left is a sentence
with no subject, which wants a reading by hand.

Usage:
    python src/sampling/let_the_background_list_only_what_the_record_holds.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.corpus_files import write
import semantic_checks as checks

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# The chronic diseases a background clause names. A clause may also name an acute episode, which is
# not read here: an acute illness belongs to the visit that treated it, not to the problem list.
THE_CHRONIC_DISEASES: Tuple[str, ...] = (
    "hypertension", "type 2 diabetes mellitus", "type 1 diabetes", "dyslipidaemia", "dyslipidemia",
    "obesity", "chronic kidney disease", "chronic heart failure", "asthma", "copd", "epilepsy",
    "cirrhosis", "chronic liver disease", "hepatitis b", "hepatitis c", "sickle cell disease",
    "albinism", "cervical cancer", "breast cancer", "colorectal cancer", "prostate cancer",
    "osteoarthritis", "rheumatoid arthritis", "bipolar", "schizophrenia", "major depressive disorder",
    "recurrent depressive disorder", "alzheimer", "dementia", "parkinson", "cerebral palsy",
    "down syndrome", "atrial fibrillation", "systemic lupus erythematosus", "hashimoto",
    "hypothyroidism", "hyperthyroidism", "peptic ulcer disease", "inflammatory bowel disease",
    "chronic lower back pain", "vitiligo", "psoriasis", "glaucoma", "benign prostatic hyperplasia",
)
# HIV is left to `let_the_header_be_written_for_this_record`, which reads the screening result and
# the antiretrovirals rather than the name: a record writes it as "HIV/AIDS (on ART)", "HIV
# infection" and "HIV (unsuppressed)", and matching the bare word cut four lists that were right.

# How a note opens an affirmative background, and the words that make one a denial instead. The
# hyphen is a class because the notes join "co-morbid" with a non-breaking hyphen as often as a
# plain one.
#
# "In a 57-year-old woman with ..." is deliberately not read, though it opens a background too. The
# clause that follows it carries bracketed figures -- "obesity (BMI 33.2)", "chronic hepatitis B
# (HBsAg positive, HBV DNA 1,800 IU/mL)" -- and cutting an item out of one of those reliably left a
# bracket behind. Those few are read by hand in `let_each_named_record_say_one_thing` instead.
_HYPHEN = r"[\u2010-\u2015-]?"
A_BACKGROUND = re.compile(
    rf"(?:on a background of|against a background of|co{_HYPHEN}morbidit(?:y|ies)[^:.]{{0,20}}:?"
    rf"|co{_HYPHEN}morbid|in a patient with"
    rf"|superimposed on(?: her| his| a)?(?: known)?)\s+([^.;]{{0,200}})",
    re.IGNORECASE)
IT_IS_A_DENIAL = re.compile(r"\b(no|denies|without|never|negative for|rule out|exclude|screen)\b",
                            re.IGNORECASE)
# A disease name that is a different illness under a qualifier: portal and pulmonary hypertension
# are not the hypertension a problem list means.
IT_IS_ANOTHER_ILLNESS = re.compile(r"\b(?:portal|pulmonary|intracranial|ocular|gestational)\s+$",
                                   re.IGNORECASE)
HOW_FAR_BACK_A_DENIAL_REACHES = 60
# An item in a background list, bounded by the punctuation that separates one from the next. Only a
# short noun phrase qualifies: anything longer has run out of the list and into the prose after it,
# and rewriting that is how a pass turns "evidenced by creatinine 6.8" into part of a problem list.
AN_ITEM_IS_A_NOUN_PHRASE_UNDER = 60
IT_HAS_BECOME_PROSE = re.compile(r"\b(?:is|are|was|were|remains?|evidenced|consistent|with|which|"
                                 r"and the|presents?|reports?|denies|shows?|confirms?)\b",
                                 re.IGNORECASE)


# The pairs the corpus spells both ways. `same_condition` reads the words, so "dyslipidaemia" in a
# note does not match "Dyslipidemia" on the list, and a clause naming a disease the patient has
# would be cut for being spelled the other way.
EITHER_SPELLING: Tuple[Tuple[str, str], ...] = (("aemia", "emia"), ("oedema", "edema"),
                                                ("haem", "hem"), ("oesoph", "esoph"),
                                                ("paed", "ped"), ("anaem", "anem"),
                                                ("diarrhoea", "diarrhea"))


def however_it_is_spelled(disease: str) -> FrozenSet[str]:
    """One disease name in each spelling the corpus uses for it.

    Args:
        disease: The name as a note writes it.

    Returns:
        That name and its other spellings.
    """
    spellings = {disease}
    for british, american in EITHER_SPELLING:
        spellings |= {one.replace(british, american) for one in spellings}
        spellings |= {one.replace(american, british) for one in spellings}
    return frozenset(spellings)


def the_record_holds(mrn_conditions: Sequence[str], disease: str) -> bool:
    """Whether a disease is on the problem list or diagnosed anywhere in the record.

    Args:
        mrn_conditions: Every condition the list and the visits between them name.
        disease: The disease a background clause names.

    Returns:
        `True` where the record accounts for it, however either of them is spelled.
    """
    return any(checks.same_condition(spelling, held)
               for spelling in however_it_is_spelled(disease)
               for held in mrn_conditions)


def the_item_around(written: str, start: int, end: int, opens_at: int, limit: int) -> Tuple[int, int]:
    """Where the list item holding a disease name begins and ends.

    The scan counts brackets, because an item carries its own qualifier in them -- "chronic heart
    failure (NYHA II)", "chronic hepatitis B (HBsAg positive, HBV DNA 1,800 IU/mL)" -- and a comma
    or a closing bracket inside one does not end the item. The item also never begins before the
    clause's own first item, or a cut takes the words that introduce the background with it.

    Args:
        written: The field.
        start: Where the disease name begins.
        end: Where it ends.
        opens_at: Where the clause's first item begins.
        limit: Where the clause being read ends.

    Returns:
        The item's own span, separators excluded.
    """
    return _backward_to_a_separator(written, start, opens_at), \
        _forward_to_a_separator(written, end, limit)


def _forward_to_a_separator(written: str, end: int, limit: int) -> int:
    """Where the item ends: the first separator at bracket depth zero."""
    depth = 0
    position = end
    while position < limit:
        if written[position] == "(":
            depth += 1
        elif written[position] == ")":
            if depth == 0:
                return position
            depth -= 1
        elif depth == 0:
            for mark in (", ", " and ", ";", " –", " -"):
                if written.startswith(mark, position):
                    return position
            if written[position] == ".":
                return position
        position += 1
    return limit


def _backward_to_a_separator(written: str, start: int, opens_at: int) -> int:
    """Where the item begins: just after the last separator at bracket depth zero."""
    depth = 0
    position = start
    while position > opens_at:
        position -= 1
        if written[position] == ")":
            depth += 1
        elif written[position] == "(":
            if depth == 0:
                return position + 1
            depth -= 1
        elif depth == 0:
            for mark in (", ", " and ", ": ", "– ", "- "):
                if written.startswith(mark, position):
                    return position + len(mark)
    return opens_at


def the_item_cut(written: str, opens: int, closes: int) -> str:
    """The field with one list item and the separator attached to it removed.

    The separator before the item is taken where there is one, so the remaining items keep the
    punctuation they were written with and nothing else in the sentence moves.

    Args:
        written: The field.
        opens: Where the item begins.
        closes: Where it ends.

    Returns:
        The field without that item.
    """
    for mark in (", ", " and "):
        if written[:opens].endswith(mark):
            return written[:opens - len(mark)] + written[closes:]
    for mark in (", ", " and "):
        if written[closes:].startswith(mark):
            return written[:opens] + written[closes + len(mark):]
    return written[:opens] + written[closes:]


def the_punctuation_tidied(written: str) -> str:
    """One field with the punctuation a removed item left behind closed up.

    Args:
        written: The field, after a cut.

    Returns:
        The field without a dangling comma or an emptied parenthesis.
    """
    for was, instead in ((",.", "."), (", .", "."), (",;", ";"), (" ()", ""), ("()", ""),
                         (" ,", ","), ("( ", "("), (" )", ")")):
        written = written.replace(was, instead)
    return written


def the_backgrounds_settled(encounters: Sequence[Dict[str, Any]],
                            held: Sequence[str]) -> Tuple[int, List[str]]:
    """Take the absent diseases out of every affirmative background in one record, in place.

    Args:
        encounters: The patient's visits, corrected in place.
        held: Every condition the record accounts for.

    Returns:
        How many fields changed, and the items too long to be a list item.
    """
    changed = 0
    skipped: List[str] = []
    for encounter in encounters:
        body = (encounter.get("note") or {}).get("note") or {}
        for field, written in list(body.items()):
            if not isinstance(written, str):
                continue
            settled = written
            while True:
                cut = _the_next_absent_item(settled, held)
                if cut is None:
                    break
                opens, closes, why = cut
                if why:
                    skipped.append(f"E{encounter['metadata']['event_index']} [{field}]: {why}")
                    break
                settled = the_punctuation_tidied(the_item_cut(settled, opens, closes))
            if settled != written:
                body[field] = settled
                changed += 1
    return changed, skipped


def _every_name_is_absent(written: str, opens: int, closes: int, held: Sequence[str]) -> bool:
    """Whether no item in a clause names a disease the record accounts for.

    Args:
        written: The field.
        opens: Where the clause begins.
        closes: Where it ends.
        held: Every condition the record accounts for.

    Returns:
        `True` where the clause would be left empty by the cuts.
    """
    named = [disease for disease in THE_CHRONIC_DISEASES
             if disease in written[opens:closes].lower()]
    return bool(named) and not any(the_record_holds(held, disease) for disease in named)


def _the_next_absent_item(written: str, held: Sequence[str]):
    """The span of the first list item naming a disease the record does not hold."""
    for match in A_BACKGROUND.finditer(written):
        clause_end = match.end(1)
        # Decided before any cut: once the items come off one at a time, the last one no longer
        # looks like the whole clause and the sentence is emptied instead of reported. What should
        # stand in place of an emptied clause is a judgement about the record, not a deletion.
        if _every_name_is_absent(written, match.start(1), clause_end, held):
            return match.start(1), clause_end, written[match.start():clause_end]
        for disease in THE_CHRONIC_DISEASES:
            for named in re.finditer(re.escape(disease), written[match.start(1):clause_end],
                                     re.IGNORECASE):
                if the_record_holds(held, disease):
                    continue
                start = match.start(1) + named.start()
                if IT_IS_ANOTHER_ILLNESS.search(written[max(0, start - 20):start]):
                    continue
                if start >= clause_end:
                    continue
                opens, closes = the_item_around(written, start, match.start(1) + named.end(),
                                                match.start(1), clause_end)
                item = written[opens:closes]
                # One item may name two illnesses -- "cirrhosis from hepatitis C" -- and it stays
                # whole as long as the record accounts for any of them.
                if any(the_record_holds(held, other) for other in THE_CHRONIC_DISEASES
                       if other != disease and other in item.lower()):
                    continue
                if len(item) > AN_ITEM_IS_A_NOUN_PHRASE_UNDER or IT_HAS_BECOME_PROSE.search(item):
                    return opens, closes, item
                # A clause with nothing left to name is a sentence with no subject, and what should
                # stand in its place is a judgement about the record rather than a deletion. It is
                # reported for a reading by hand.
                if opens == match.start(1) and closes >= clause_end:
                    return opens, closes, written[match.start():clause_end]
                return opens, closes, ""
    return None


def the_conditions_the_record_accounts_for(patient: Dict[str, Any],
                                           encounters: Sequence[Dict[str, Any]]) -> List[str]:
    """Every condition the problem list and the visits between them name.

    Args:
        patient: The patient.
        encounters: Their visits.

    Returns:
        The condition names, with repeats.
    """
    held = list(patient.get("medical_conditions") or ())
    for encounter in encounters:
        held.append(str(encounter["metadata"].get("linked_condition") or ""))
        held += [diagnosis["name"] for diagnosis in encounter["metadata"].get("diagnoses") or ()]
    return held


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Settle one cohort's background clauses."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    changed = 0
    emptied: Dict[str, List[str]] = {}
    for patient in patients:
        encounters = emr.get(patient["mrn_no"]) or []
        held = the_conditions_the_record_accounts_for(patient, encounters)
        took, blank = the_backgrounds_settled(encounters, held)
        changed += took
        if blank:
            emptied[patient["mrn_no"]] = blank
    if changed and not dry_run:
        write(DATA_DIR / emr_file, emr)
    counted: Dict[str, Any] = {}
    if changed:
        counted["an absent disease taken out of a background that listed it"] = changed
    if emptied:
        counted["an item too long to be a list item, left for a reading by hand"] = emptied
    return counted


def main() -> None:
    """Let the background list only what the record holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
