"""Let the condition EV000127's insulin treats be named type 2 diabetes.

Abdullahi Mohamud's record registers "Metabolic Syndrome" and then treats it, from his first visit
onwards, with long-term basal insulin. Insulin is the right drug for him -- at a filtration rate of
thirteen metformin is contraindicated, so insulin is the only hypoglycaemic left -- but no one is
put on basal insulin for metabolic syndrome. His own record keeps saying so in other words: visit 1
grades his "blood glucose within target", visit 13 justifies an antibiotic by the "diabetes
component of metabolic syndrome", and six of his seven sessions are themed on a diabetes lifestyle
plan. The name was the only thing that did not say diabetes, so the name changes.

`let_every_drug_have_an_indication_the_record_gives` found the same gap and left it, because
renaming a chronic condition is a bigger decision than a drug sweep makes. It has now been made.

The rename is cheap because nothing is graded by it. No chat segment is about this condition and
none links the visit that carries it, so no brief is repointed and no difficulty moves; the planned
timeline's `medication_highlights` already read insulin glargine; the visit is not template-built,
so no encounter template answers for it; and `Type 2 Diabetes Mellitus` is already a profiled
chronic condition for ages twelve and over, with a wider severity range than metabolic syndrome, so
his stable visit stays inside it. `condition_analogues` has no entry for either name and reads
through a `.get`, so it is unaffected. His seven past session summaries name the condition nowhere.

Four things change beyond the name itself.

* Visit 2's assessment argued the diagnosis from the metabolic syndrome criteria, ending on
  "impaired fasting glucose". A man on basal insulin with an HbA1c of 6.1 % does not have impaired
  fasting glucose; he has diabetes at target. The assessment now reads the HbA1c against the
  diabetic target and keeps the cluster -- central obesity, hypertension, raised triglycerides, low
  HDL -- as what sits around the diabetes rather than as what defines it.
* The three lab indications naming the syndrome name diabetes instead.
* Visit 13's "diabetes component of metabolic syndrome" becomes the condition itself.
* The planned timeline's own summary of visit 2 prescribed "metformin 500 mg oral twice daily".
  Nothing else does: the chart's medications, the plan's own `medication_highlights` and the pilot
  extract's copy of the note all give insulin glargine 10 units subcutaneously. The summary was the
  one dissenting voice and it loses, in the pilot extract's stale copy of the same highlight too.

The diagnosis code follows the name: E88.8 in the chart and E88.81 in the pilot extract both become
E11.9, which is what the corpus's other 660 records of type 2 diabetes are coded.
"""

import argparse
import json
from typing import Any, Dict, NamedTuple, Tuple

from data.corpus_files import DATA_DIR, write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

THE_PATIENT_BEING_RENAMED = "EV000127"
THE_CONDITION_THAT_WAS = "Metabolic Syndrome"
THE_CONDITION_IT_IS = "Type 2 Diabetes Mellitus"
# Every file that holds a word of his, and how to find him in it.
WHERE_HIS_RECORD_IS_KEPT_BY_MRN = ("emr_eval.json", "session_seeds_eval.json")
WHERE_HIS_RECORD_IS_LISTED = ("patient_eval.json", "eval_pilot_40_sessions.json")
# What was measured: the fields the pass moves, of which fifty-one held the old diagnosis and ten
# held a reading that changes with it. A re-run finds nothing, which is what makes the pass settle.
FIELDS_THE_PASS_MOVES = 52
FIELDS_THE_OLD_DIAGNOSIS_WAS_WRITTEN_IN = 51
FIELDS_WHOSE_READING_CHANGES = 10


class AsThePassageReads(NamedTuple):
    """One passage whose reasoning, not only whose name, answers to the new diagnosis."""

    was: str
    instead: str


AS_A_PASSAGE_IS_REWRITTEN: Tuple[AsThePassageReads, ...] = (
    # The condition's own visit: the diagnosis is now argued from the glycaemia, and the syndrome's
    # criteria become the cluster around it.
    AsThePassageReads(
        "Metabolic syndrome, currently stable, in the context of chronic kidney disease stage 3 and"
        " longstanding epilepsy. The patient meets the criteria for metabolic syndrome (central"
        " obesity, hypertension, elevated triglycerides, low HDL, and impaired fasting glucose)."
        " Lipid profile and glycaemic indices remain abnormal despite current therapy.",
        "Type 2 diabetes mellitus, currently stable, in the context of chronic kidney disease stage"
        " 3 and longstanding epilepsy. An HbA1c of 6.1 % on basal insulin sits below the 7 % target"
        " appropriate to his age and comorbidity. The cardiometabolic features that cluster with it"
        " persist: central obesity, hypertension, elevated triglycerides and low HDL. The lipid"
        " profile remains abnormal despite current therapy."),
    AsThePassageReads(
        "Assess glycaemic control as part of metabolic syndrome management.",
        "Assess glycaemic control as part of diabetes management."),
    AsThePassageReads(
        "Baseline lipid assessment as part of metabolic syndrome management",
        "Baseline lipid assessment as part of cardiovascular risk management in diabetes"),
    AsThePassageReads(
        "Evaluation of glycaemic control for metabolic syndrome",
        "Evaluation of glycaemic control in type 2 diabetes"),
    AsThePassageReads(
        "risk factors (chronic kidney disease, diabetes component of metabolic syndrome)",
        "risk factors (chronic kidney disease, type 2 diabetes)"),
    # The planned summary of the same visit, in the patient record and in the pilot extract.
    AsThePassageReads(
        "Metabolic syndrome, stable presentation on a background of Chronic Kidney Disease,"
        " Epilepsy. Central obesity with raised BP, triglycerides and fasting glucose, and low HDL"
        " meets metabolic syndrome criteria.",
        "Type 2 diabetes mellitus, stable presentation on a background of Chronic Kidney Disease,"
        " Epilepsy. A raised fasting glucose and HbA1c on basal insulin confirm type 2 diabetes,"
        " with central obesity, raised BP, high triglycerides and low HDL clustering around it."),
    AsThePassageReads(
        "2. metformin 500 mg oral twice daily, long-term.",
        "2. insulin glargine 10 units subcutaneous once daily, long-term."),
    AsThePassageReads(
        "metformin for impaired fasting glucose, statin and BP control",
        "basal insulin for glycaemic control, statin and BP control"),
    AsThePassageReads(
        "insulin glargine for impaired fasting glucose, statin and BP control",
        "insulin glargine for glycaemic control, statin and BP control"),
    # The pilot extract kept the drug highlight the live plan has since corrected.
    AsThePassageReads("metformin 500.0mg", "insulin glargine 10 units once daily"),
)
# The name wherever it is simply named: his condition list, two linked conditions, a diagnosis, a
# highlight, and the background clause of thirteen other visits. The replacement never contains the
# phrase it replaces, so none of these can fire twice.
AS_THE_NAME_IS_WRITTEN: Tuple[Tuple[str, str], ...] = (
    (THE_CONDITION_THAT_WAS, THE_CONDITION_IT_IS),
    ("Metabolic syndrome", "Type 2 diabetes mellitus"),
    ("metabolic syndrome", "type 2 diabetes"),
    ("E88.81", "E11.9"),
    ("E88.8", "E11.9"),
)


def the_string_renamed(written: str) -> str:
    """One field with the old diagnosis read as the new one.

    The rewritten passages go first, because each of them holds the old name inside a sentence that
    the blanket rename would leave half true.

    Args:
        written: The field as the record holds it.

    Returns:
        The field, unchanged where the old name has already gone from it.
    """
    for passage in AS_A_PASSAGE_IS_REWRITTEN:
        if passage.was in written:
            written = the_passage_settled(written, passage.was, passage.instead)
    for was, instead in AS_THE_NAME_IS_WRITTEN:
        written = written.replace(was, instead)
    return written


def the_record_renamed(node: Any) -> Tuple[Any, int]:
    """One patient's record with every mention of the old diagnosis renamed, and how many moved.

    Args:
        node: Any part of their record.

    Returns:
        The part, and the number of strings in it that changed.
    """
    if isinstance(node, dict):
        moved = 0
        for key, value in node.items():
            node[key], counted = the_record_renamed(value)
            moved += counted
        return node, moved
    if isinstance(node, list):
        moved = 0
        for index, value in enumerate(node):
            node[index], counted = the_record_renamed(value)
            moved += counted
        return node, moved
    if isinstance(node, str):
        renamed = the_string_renamed(node)
        return renamed, int(renamed != node)
    return node, 0


def his_record_in(payload: Any) -> Any:
    """His record, however the file that holds it is keyed.

    Args:
        payload: One corpus file, keyed by record number or listed.

    Returns:
        His entry.

    Raises:
        KeyError: If the file does not hold him at all.
    """
    if isinstance(payload, dict):
        return payload[THE_PATIENT_BEING_RENAMED]
    found = next((one for one in payload
                  if one.get("mrn_no") == THE_PATIENT_BEING_RENAMED), None)
    if found is None:
        msg = f"{THE_PATIENT_BEING_RENAMED} is not in this file"
        raise KeyError(msg)
    return found


def the_files_renamed(dry_run: bool) -> Dict[str, int]:
    """Rename the condition in every file that names it, in place.

    Args:
        dry_run: Report what would change without writing it.

    Returns:
        How many fields moved in each file.
    """
    moved: Dict[str, int] = {}
    for filename in WHERE_HIS_RECORD_IS_KEPT_BY_MRN + WHERE_HIS_RECORD_IS_LISTED:
        path = DATA_DIR / filename
        payload = json.loads(path.read_text(encoding="utf-8"))
        _, counted = the_record_renamed(his_record_in(payload))
        moved[filename] = counted
        if counted and not dry_run:
            write(path, payload)
    return moved


def main() -> None:
    """Report, and unless asked not to, write the rename."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would change without writing it")
    arguments = parser.parse_args()
    moved = the_files_renamed(arguments.dry_run)
    for filename, counted in moved.items():
        print(f"fields renamed in {filename}: {counted}")
    print(f"fields renamed in all: {sum(moved.values())}")


if __name__ == "__main__":
    main()
