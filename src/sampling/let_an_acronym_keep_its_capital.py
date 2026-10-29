"""Let an acronym opening a management plan keep the capital it was written with.

Every template-built encounter summary is one sentence built as `<name> was seen in clinic with
<history>. <exam>. Diagnosed with <diagnosis>; <plan>.`, and the builder joins the plan on through
`_sentence_continuation`, which lowercased the first letter so the clause would read as a
continuation rather than as a new sentence. That is right for a plan opening `Oxygen by mask` and
wrong for one opening `SAFE strategy`: forty of the three hundred and eighty-six clinical
templates open their plan on one of sixteen acronyms, and every one of them came through the join
with the acronym's first letter lowered. Seven hundred and seventy clauses in the corpus say that a
child with cerebral malaria was given `iV artesunate`, that a woman with trachoma was put on the
`sAFE strategy`, and that a man in diabetic ketoacidosis was treated on the `dKA protocol`.

The roster is the templates themselves rather than a predicate over the prose. A template plan
whose second character is a capital is opening on an acronym -- `ACE`, `ACS`, `ATLS`, `CBT`, `CT`,
`DKA`, `HBsAg`, `ICU`, `IM`, `IV`, `MRI`, `ORS`, `PSA`, `SAFE`, `VIA`, `WHO` -- and the two hundred
and eighty-five other plan heads are ordinary capitalised prose that the join is right to lower.
Nothing outside that roster is read, so the sixty-odd mixed-case clinical terms the corpus
spells deliberately -- `dL`, `mL`, `fL`, `pH`, `eGFR`, `mIU`, `uL`, `aPTT`, `hCG`, `mU`, `vWF`,
`hMG`, `pCO2`, `mRNA`, `aVF`, `iNOS`, `eLENA` and the rest -- are never candidates in the first
place.

The mechanism is confirmed by where the fault stands. All seven hundred and seventy occurrences
sit immediately after `"; "` and not one stands anywhere else in a sentence, which is the join and
nothing but the join. The corpus also says what the casing should have been: eleven of the sixteen
forms appear after `"; "` in the right case elsewhere -- `; IV` a hundred and seventy-eight times,
`; CT` forty-six, `; MRI` forty -- and one clause holds both at once, prescribing `iV fluids, IV
metoclopramide and parenteral nutrition`.

Four things were refuted on the way.

* Counting `\\b[a-z][A-Z]{1,5}\\b` over the files as text reports an `n`-prefixed family --
  fifty-one `nHEENT`, forty-two `nAVAILABLE`, nine `nBP`, and twenty more -- that is not words at
  all. It is the JSON escape for a newline, `\\n`, followed by a heading, read as text instead of
  as a string. Over the parsed strings the whole family collapses to a single `nHEENT`, and that
  one is a different fault: `PT000301`'s visit 24 objective holds six literal backslash-n
  sequences where it means six line breaks. One thousand seven hundred and forty-three literal
  `\\n` stand in the corpus, they are a class of their own, and this pass leaves every one of them.
* `sAFE` is not a glued-on prefix. It is the WHO trachoma strategy -- surgery, antibiotics, facial
  cleanliness, environmental improvement -- and all fifty occurrences are the single plan head
  `SAFE strategy: single-dose azithromycin for patient and household`, lowercased by the join like
  the other fifteen.
* Widening the count to three or more capitals, or to an acronym carrying a digit, finds nothing
  further broken: `pCO2`, `pO2`, `sFRP4`, `eGFR`, `aPTT` and `mIU` are all written as intended.
  Widening it the other way does find one more form, because an acronym can carry a lower-case
  letter of its own and then no all-capitals pattern can see it: `hBsAg` stands for `HBsAg` twice.
* The class is not quite only the join. One further occurrence stands mid-sentence, in `PT000350`'s
  visit 4 plan, which prescribes `insulin lispro 5 units tID` against two hundred and eighty-eight
  `TID` elsewhere in the corpus and eleven `tid`. No clause-joining pass can explain it, and it is
  corrected here as the one straggler of the same class.

The same sentence is kept in several places, so every copy is corrected in one sweep: a plan
item's `encounter_summary` in the chart is quoted into the patient's `expected_event_timeline` and
again into the `details` of the brief for any chat about that visit. Four hundred and eighty-two of
the occurrences are an `encounter_summary` and two hundred and eighty-eight a brief's `details`,
across `patients.json` (340), `session_seeds.json` (236), `patient_eval.json` (115),
`session_seeds_eval.json` (51), `eval_pilot_40_sessions.json` (16), `emr_eval.json` (10) and
`emr.json` (2). The pass reads every corpus file rather than a list of those seven, so a copy
somewhere else cannot be the one left behind.

The builder is corrected with the corpus, so the fault cannot come back: `_sentence_continuation`
now lowercases a plan head only where the head is prose, and leaves one that carries a capital of
its own alone.

Usage:
    python src/sampling/let_an_acronym_keep_its_capital.py [--dry-run]
"""

import argparse
import json
from collections import Counter
from typing import Any, Dict, Tuple

import data.encounter_templates  # noqa: F401  importing the package registers every template
from data.corpus_files import DATA_DIR, write
from data.encounter_clinical_library import CLINICAL_TEMPLATES

# What was measured, as the docstring sets it out. A second run reports zero.
PLAN_HEADS_LOWERCASED_BY_THE_JOIN = 770
# The templates the roster is read off, and the prose heads the join is still right to lower.
TEMPLATES_WHOSE_PLAN_OPENS_ON_AN_ACRONYM = 40
PROSE_PLAN_HEADS_THE_JOIN_IS_RIGHT_TO_LOWER = 285
OF_THOSE_AN_ENCOUNTER_SUMMARY = 482
OF_THOSE_A_BRIEF_S_DETAILS = 288
THE_DOSE_ABBREVIATION_NO_JOIN_EXPLAINS = 1
# The one straggler of the class that the clause join cannot account for.
THE_DOSE_ABBREVIATION = "TID"
AS_A_DOSE_WAS_MISTYPED = ("5 units tID", f"5 units {THE_DOSE_ABBREVIATION}")
# Mixed-case terms the corpus spells deliberately; none is a plan head, so none is a candidate.
AS_A_TERM_IS_SPELLED_ON_PURPOSE = ("dL", "mL", "fL", "pH", "eGFR", "mIU", "uL", "aPTT", "hCG",
                                   "mU", "vWF", "hMG", "pCO2", "pO2", "mRNA", "aVF", "aVL", "kU",
                                   "dB", "iNOS", "eLENA", "iFR", "tPA", "rTMS", "bOPV")


def the_plan_heads_that_carry_a_capital() -> Dict[str, str]:
    """The acronyms the clinical templates open a management plan on.

    A plan head whose second character is a capital is an acronym, which the sentence join has no
    business lowering; every other head is ordinary capitalised prose.

    Returns:
        Each head as the join left it, mapped to the head as the template writes it.
    """
    heads = {plan.split()[0] for template in CLINICAL_TEMPLATES.values()
             for plan in (template.plan, template.severe_plan)
             if plan and len(plan) > 1 and plan[1].isupper()}
    return {f"{head[0].lower()}{head[1:]}": head for head in heads}


AS_A_HEAD_WAS_LOWERCASED: Dict[str, str] = the_plan_heads_that_carry_a_capital()


def the_text_restored(text: str) -> Tuple[str, Counter]:
    """One string with every lowercased acronym given its capital back.

    A plan head is only restored where it opens a clause, after the `"; "` the builder joins on,
    because that join is the whole mechanism and an acronym standing anywhere else in a sentence is
    not this pass's business.

    Args:
        text: The string as the corpus holds it.

    Returns:
        The string with the acronyms restored, and a tally of which were restored.
    """
    restored = Counter()
    settled = text
    for was, head in AS_A_HEAD_WAS_LOWERCASED.items():
        opens, instead = f"; {was} ", f"; {head} "
        if opens in settled:
            restored[head] += settled.count(opens)
            settled = settled.replace(opens, instead)
    mistyped, retyped = AS_A_DOSE_WAS_MISTYPED
    if mistyped in settled:
        restored[THE_DOSE_ABBREVIATION] += settled.count(mistyped)
        settled = settled.replace(mistyped, retyped)
    return settled, restored


def the_record_restored(node: Any) -> Tuple[Any, Counter]:
    """One record with every lowercased acronym in it given its capital back.

    Args:
        node: Any part of a corpus file.

    Returns:
        The part with the acronyms restored, and a tally of which were restored.
    """
    if isinstance(node, str):
        return the_text_restored(node)
    restored: Counter = Counter()
    if isinstance(node, dict):
        for key, value in node.items():
            node[key], counted = the_record_restored(value)
            restored += counted
    elif isinstance(node, list):
        for index, value in enumerate(node):
            node[index], counted = the_record_restored(value)
            restored += counted
    return node, restored


def the_files_restored(dry_run: bool) -> Dict[str, Counter]:
    """Restore every lowercased acronym in every corpus file that holds one.

    Every file is read rather than the seven that were measured to hold the fault, because the same
    encounter summary is quoted into a patient's timeline and into a brief's details, and a copy
    left behind would be the one that stops reading like the others.

    Args:
        dry_run: Report what would change without writing it.

    Returns:
        A tally per file, for the files that hold any.
    """
    restored: Dict[str, Counter] = {}
    for path in sorted(DATA_DIR.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        _, counted = the_record_restored(payload)
        if not counted:
            continue
        restored[path.name] = counted
        if not dry_run:
            write(path, payload)
    return restored


def main() -> None:
    """Report, and unless asked not to, write the restored acronyms."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would change without writing it")
    arguments = parser.parse_args()
    restored = the_files_restored(arguments.dry_run)
    for name, counted in restored.items():
        said = ", ".join(f"{head} {held}" for head, held in counted.most_common())
        print(f"acronyms given their capital back in {name}: {sum(counted.values())} ({said})")
    print("acronyms given their capital back in all: "
          f"{sum(sum(counted.values()) for counted in restored.values())}")


if __name__ == "__main__":
    main()
