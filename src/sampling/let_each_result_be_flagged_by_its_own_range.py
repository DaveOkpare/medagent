"""Set each laboratory result's abnormal flag from the range printed beside it.

Every metric in the corpus carries three things: a value, the reference range it is judged against,
and `is_abnormal`. Six thousand seven hundred and thirty of them carry a flag the other two
contradict -- a mean cell haemoglobin of 34 pg against a range of 27-33 flagged normal, a
haemoglobin of 16.3 g/dL against 11.5-16.5 flagged abnormal, a red cell count of 6.7 x10^12/L
against 4.5-5.9 flagged normal. The flag is what a reader's eye goes to and what the viewer colours,
so a wrong one is a result misread before it is read.

There is nothing to decide here: the value and the range are both on the page, and `outside_range`
is the same reading a clinician makes of them. Where the two cannot be compared as numbers -- a
titre, a viral load on a different exponent -- the flag is left exactly as it stands, because
guessing at it would be worse than inheriting it.

A qualitative answer is read where it is as plain as a number. Against a reference that means
nothing was found -- negative, non-reactive, no growth, absent, no significant growth, normal
flora -- a result that answers with an organism's name answers that something was found. Fifteen
name a Plasmodium, an E. coli or a pneumococcus and are flagged normal, against five hundred and
fifty-six of their own kind that are flagged.

A culture that grows an organism is positive by definition, so naming one answers the question
whatever is printed as the range. Thirty-eight blood cultures name an E. coli, a Staphylococcus
aureus or a meningococcus against a range of "-", "N/A" or "Not stated" and are flagged normal; a
bacteraemia is not a normal result. A culture can still name an organism and be negative, and one
does: "E. coli <10^3 CFU/mL" against "No significant growth" is the contamination that phrase is
printed for, and it keeps the normal flag it has. A report that only denies a finding -- "negative for
Mycobacterium tuberculosis" -- found nothing, however many words it takes; read only against a
range that itself means nothing was found, because "No clot after 20 minutes" against "Clots
within 20 minutes" is incoagulable blood and is the abnormal result its own range names.

A dipstick and a microscopy are reported on a ladder, and the corpus has decided every rung of it
but one. It flags none of its six thousand nine hundred and sixty-six negatives and equivocals,
and all six hundred and forty-six of its results of one plus and above, all hundred and
thirty-four of its many, numerous and heavy loads. A little is the rung it has never settled:
fifty-five per cent of its traces are flagged and eighteen per cent of its fews, which is a coin
toss standing where a convention should be. Which way a little goes is the analyte's to say. A
healthy urine holds a few red cells, a few epithelial cells and a trace of protein, and this
corpus's own notes read them that way -- "trace protein only", "only trace protein and no blood",
"urine protein trace, all stable compared with prior values". Ketones, bacteria, ova and sugar do
not belong in the specimen at all, so any amount of them is a finding.

A result still in the laboratory is neither normal nor abnormal: three cultures still incubating at
forty-eight hours were flagged abnormal for not having grown anything yet.

A range that qualifies itself by a figure is read for the word it is written around, because
"Undetectable (<50 copies/mL)" is the range an undetectable viral load answers exactly, and three
of them were flagged abnormal for giving the answer their own range prints.

Fourteen ranges state an abnormal result rather than a normal one -- "Positive" for Salmonella
Typhi, "Detected" for Mycobacterium tuberculosis -- which makes the range unreadable and a negative
result against it read as the expected answer. Each is set to the term the corpus uses for that
analyte elsewhere.

What is still left alone: a range that is not a range at all. Eighteen hundred and fifty-three
results are judged against "Not applicable", "N/A", "Not stated" or a bare dash -- a blood group, an
antibiotic sensitivity, a result whose range nobody wrote down -- and nothing can be read from them.

Usage:
    python src/sampling/let_each_result_be_flagged_by_its_own_range.py [--dry-run]
"""

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.lab_values import outside_range

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

# A reference range that is a word rather than a span, saying the test found nothing.
IT_MEANS_NOTHING_WAS_FOUND = frozenset({
    "negative", "non-reactive", "nonreactive", "non reactive", "not detected", "not detectable",
    "undetectable", "absent", "no growth", "not isolated", "none", "nil", "none seen", "not seen",
    "no significant growth", "no enteric pathogens", "no organisms", "no organisms seen",
    "normal flora", "sterile", "no ova/parasites, no blood", "no growth after 48 hrs",
})
# An answer saying something was found, in the words the corpus answers with.
IT_MEANS_SOMETHING_WAS_FOUND = frozenset({
    "positive", "reactive", "detected", "isolated", "present", "seen",
})
# An organism has a name, and naming one on a culture that should have grown nothing is the
# finding itself. Five hundred and fifty-six of these are flagged; fifteen name a Plasmodium, an
# E. coli or a pneumococcus and are flagged normal.
AN_ORGANISM_WAS_NAMED = re.compile(
    r"\b(e\.? ?coli|escherichia|klebsiella|proteus|pseudomonas|staphylococcus|streptococcus|"
    r"enterococcus|salmonella|shigella|vibrio|neisseria|haemophilus|mycobacterium|candida|"
    r"cryptococcus|listeria|acinetobacter|citrobacter|enterobacter|serratia|plasmodium|"
    r"p\.? falciparum|schistosoma|entamoeba|giardia|ascaris|trypanosoma|gram[\s\u2010-\u2015-]"
    r"?(?:negative|positive)|acid[\s\u2010-\u2015-]?fast|bacilli|diplococci|cocci)", re.I)

# The ladder a dipstick and a microscopy are reported on. Nothing is never flagged; more than a
# little always is -- the corpus flags all six hundred and forty-six of its results of one plus
# and above, all hundred and thirty-four of its many, numerous and heavy loads, and none of its
# six thousand nine hundred and sixty-six negatives and equivocals. A little is the one rung it
# has never decided: fifty-five per cent of its traces are flagged and eighteen per cent of its
# fews, which is a coin toss standing where a convention should be.
NOTHING_ON_THE_LADDER = frozenset({"negative", "nil", "-", "none", "none seen", "absent",
                                   "not seen", "no growth"})
A_LITTLE_ON_THE_LADDER = frozenset({"+/-", "+/\u2011", "trace", "occasional", "scanty", "scant",
                                    "few"})
MORE_THAN_A_LITTLE_ON_THE_LADDER = frozenset({
    "+", "1+", "++", "2+", "+++", "3+", "++++", "4+", "moderate", "many", "numerous",
    "heavy load seen", "profuse", "large", "strongly positive", "weakly positive",
    "positive (large)", "positive (moderate)", "positive (small)",
})
# Which way a little goes is the analyte's to say. A healthy urine holds a few red cells, a few
# epithelial cells and a trace of protein, and the notes read them that way -- "trace protein
# only", "only trace protein and no blood", "urine protein trace, all stable". Nothing on this
# list belongs in the specimen at all, so any amount of it is a finding: a trace of ketones, a few
# bacteria, one schistosome ovum, sugar in urine.
IT_IS_NORMALLY_PRESENT_IN_SMALL_NUMBERS = re.compile(
    r"protein|albumin|\bblood\b|h[ae]maturia|leukocyte|leucocyte|white blood|\bwbcs?\b|"
    r"red blood|\brbcs?\b|epithelial|pus cell|urobilinogen", re.I)

# A culture report can name an organism only to say it is not there -- "negative for
# Mycobacterium tuberculosis", "No Entamoeba organisms detected". Two of those three are flagged
# abnormal for naming what they rule out.
A_DENIAL = re.compile(r"\b(no|not|none|nil|without|negative for|absent)\b", re.I)

# A report that opens by denying a finding and affirms nothing afterwards found nothing, however
# many words it takes to say so: "negative for Mycobacterium tuberculosis", "No pathogenic
# bacteria isolated". Read only against a reference that itself means nothing was found, because
# "No clot after 20 minutes" against "Clots within 20 minutes" is incoagulable blood and is the
# abnormal result its own range names.
IT_OPENS_BY_DENYING = re.compile(
    r"^(negative for|no\b|none\b|not detected|nil\b|absent\b|not isolated|sterile)", re.I)
IT_AFFIRMS_SOMETHING = re.compile(r"\b(positive|detected|isolated|seen|grew|present)\b", re.I)
# Where a denial ends. "Detected" and "isolated" are usually the denial's own verb -- "No
# Entamoeba organisms detected" -- so an affirmation only escapes the denial in a clause of its
# own, and a clause joined by "or" is one more item the denial covers: "No ova, parasites, or
# leukocytes seen" denies all three.
A_CLAUSE_BREAK = re.compile(r"[;,]\s*|\s+but\s+|\s+however\s+", re.I)
IT_CONTINUES_THE_LIST = re.compile(r"^\s*(or|and|nor)\b", re.I)

# A culture that grows an organism is positive by definition, so naming one answers the question
# whatever is printed as the range -- and thirty-eight blood cultures name an E. coli, a
# Staphylococcus aureus or a meningococcus against a range of "-", "N/A" or "Not stated" and are
# flagged normal. A culture can still name an organism and be negative: below about ten thousand
# colonies per millilitre the growth is contamination, which is what "No significant growth" is
# printed for.
IT_IS_BELOW_THE_SIGNIFICANT_COUNT = re.compile(r"<\s*10\^?[0-3]\b|<\s*1?0{1,3}\s*cfu", re.I)

# A result still in the laboratory is neither normal nor abnormal, whatever else it says.
IT_IS_NOT_BACK_YET = re.compile(r"\bpending\b|\bawait|\bin progress\b|\bordered\b", re.I)

A_SPAN_OF_FIGURES = re.compile(r"\d")

# Fourteen ranges state an abnormal result instead of a normal one -- a reference of "Positive" for
# Salmonella Typhi, of "Detected" for Mycobacterium tuberculosis. A range like that cannot be read
# at all, and a negative result against it reads as the expected answer. Each becomes the term the
# corpus uses for that analyte elsewhere: "Negative" for the ketones it prints eleven hundred and
# fifty-four times, "Not detected" for the rifampicin resistance it prints sixty-two times, and
# "Not applicable" for a blood group and a receptor status, which have no normal value.
# The patient, the visit, the analyte, the range and what it should read.
AS_THE_RANGE_SHOULD_READ: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "PT000031": ((22, "Bacillus anthracis DNA", "Positive", "Not detected"),),
    "PT000057": ((29, "Salmonella Typhi", "Positive", "Negative"),),
    "PT000113": ((5, "Rh", "Positive", "Not applicable"),),
    "PT000178": ((2, "H. pylori antigen", "Detected", "Negative"),),
    "PT000342": ((25, "Troponin I", "Positive", "Negative"),),
    "PT000357": ((12, "Rifampicin resistance", "Detected", "Not detected"),
                 (12, "HIV antibody", "Positive", "Negative")),
    "PT000387": ((22, "Ketones", "Positive", "Negative"),
                 (23, "Ketones", "Positive", "Negative")),
    "PT000398": ((3, "Mycobacterium tuberculosis", "Detected", "Not detected"),),
    "PT000503": ((1, "Rift Valley fever RNA", "Detected", "Not detected"),),
    "PT000687": ((2, "HER2", "Positive", "Not applicable"),),
    "PT000719": ((1, "Rh", "Positive", "Not applicable"),),
    "PT001087": ((1, "Yellow fever virus RNA", "Detected", "Not detected"),),
}


def _the_term_a_range_names(reference: Any) -> str:
    """The word a range is written around, with any figures it qualifies itself by dropped.

    A viral load's range is printed "Undetectable (<50 copies/mL)", and the word in front of the
    figures is the one a qualitative answer is judged against.

    Args:
        reference: The range printed beside the result.

    Returns:
        The range's leading term, in lower case.
    """
    against = re.sub(r"\s+", " ", str(reference or "")).strip().lower()
    return re.sub(r"\s*[(<].*$", "", against).strip()


# `Positive (45 IU/mL)` and `Positive (3+)` are a positive answer with its measurement after it.
A_MEASUREMENT_IN_BRACKETS = re.compile(r"\s*\([^)]*\d[^)]*\)\s*$")


def _an_organism_grew(said: str) -> bool:
    """Whether a report names an organism it found, rather than one it ruled out.

    Args:
        said: The result, in lower case with its spacing settled.

    Returns:
        `True` where an organism is named and not denied.
    """
    named = AN_ORGANISM_WAS_NAMED.search(said)
    denial = A_DENIAL.search(said)
    return bool(named) and not (denial and denial.start() < named.start())


def _it_denies_any_finding(said: str) -> bool:
    """Whether a report opens by denying a finding and affirms none afterwards.

    Args:
        said: The result, in lower case with its spacing settled.

    Returns:
        `True` where the whole report is a denial.
    """
    if not IT_OPENS_BY_DENYING.match(said):
        return False
    return not any(IT_AFFIRMS_SOMETHING.search(clause) and not IT_CONTINUES_THE_LIST.match(clause)
                   for clause in A_CLAUSE_BREAK.split(said)[1:])


def the_answer_found_something(observed: Any, reference: Any) -> Optional[bool]:
    """Whether a qualitative result says something was found, where that is plain.

    Args:
        observed: The result as the panel reports it.
        reference: The range printed beside it.

    Returns:
        `True` or `False` where the pair is a plain yes or no, and `None` where it is anything
        else -- a figure, a result still pending, a trace, a count of cells.
    """
    said = re.sub(r"\s+", " ", str(observed or "")).strip().lower()
    opening = A_MEASUREMENT_IN_BRACKETS.sub("", said)
    if opening in IT_MEANS_SOMETHING_WAS_FOUND:
        said = opening
    against = _the_term_a_range_names(reference)
    if against not in IT_MEANS_NOTHING_WAS_FOUND or A_SPAN_OF_FIGURES.search(said):
        return None
    if said in IT_MEANS_SOMETHING_WAS_FOUND or _an_organism_grew(said):
        return True
    if said in IT_MEANS_NOTHING_WAS_FOUND or _it_denies_any_finding(said):
        return False
    return None


def the_rung_found_something(metric: Dict[str, Any]) -> Optional[bool]:
    """Whether a result reported on a ladder says more was there than should have been.

    Args:
        metric: One entry of a panel's `metrics`, read for its value and the analyte it measures.

    Returns:
        `True` or `False` where the rung settles it, and `None` where the value is not a rung.
    """
    said = re.sub(r"\s+", " ", str(metric.get("observed_value") or "")).strip().lower()
    if said in NOTHING_ON_THE_LADDER:
        return False
    if said in MORE_THAN_A_LITTLE_ON_THE_LADDER:
        return True
    if said in A_LITTLE_ON_THE_LADDER:
        analyte = str(metric.get("name") or "")
        return not IT_IS_NORMALLY_PRESENT_IN_SMALL_NUMBERS.search(analyte)
    return None


def the_culture_grew_something(metric: Dict[str, Any]) -> Optional[bool]:
    """Whether a result names an organism it grew, which answers the question on its own.

    Args:
        metric: One entry of a panel's `metrics`.

    Returns:
        `True` where an organism grew, `False` where the count printed beside it is below the
        significant one, and `None` where no organism is named.
    """
    said = re.sub(r"\s+", " ", str(metric.get("observed_value") or "")).strip().lower()
    if not _an_organism_grew(said):
        return None
    return not IT_IS_BELOW_THE_SIGNIFICANT_COUNT.search(said)


def the_flag_a_metric_deserves(metric: Dict[str, Any]) -> Optional[bool]:
    """Whether one result is abnormal, where its own value and range settle it.

    Args:
        metric: One entry of a panel's `metrics`.

    Returns:
        `True` or `False` where the pair can be read, and `None` where it cannot.
    """
    observed, reference = metric.get("observed_value"), metric.get("reference_range")
    if IT_IS_NOT_BACK_YET.search(str(observed or "")):
        return False
    # Each reader is asked only where the one before it could not read the pair. Falling through
    # on a `False` instead would lose every result a reader found to be inside its own range.
    for reader in (lambda: outside_range(observed, reference),
                 lambda: the_answer_found_something(observed, reference),
                 lambda: the_rung_found_something(metric),
                 lambda: the_culture_grew_something(metric)):
        beyond = reader()
        if beyond is not None:
            return beyond
    return None


def _the_ranges_corrected(mrn: str, event: Dict[str, Any], tally: Counter) -> int:
    """The ranges written down for one visit set to the term its analyte is judged against.

    Args:
        mrn: The patient's number.
        event: One visit, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many ranges changed.
    """
    rows = [row for row in AS_THE_RANGE_SHOULD_READ.get(mrn, ())
            if row[0] == event["metadata"]["event_index"]]
    changed = 0
    for _, analyte, was, instead in rows:
        for panel in event.get("lab_results") or ():
            for metric in panel.get("metrics") or ():
                if metric.get("name") == analyte and metric.get("reference_range") == was:
                    metric["reference_range"] = instead
                    tally["a range stating an abnormal result"] += 1
                    changed += 1
    return changed


def the_flags_settled(emr: Dict[str, Any], tally: Counter) -> int:
    """Set every comparable result's abnormal flag from its own value and range.

    Args:
        emr: One cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many flags changed.
    """
    changed = 0
    for mrn, events in emr.items():
        for event in events:
            changed += _the_ranges_corrected(mrn, event, tally)
            for panel in event.get("lab_results") or ():
                for metric in panel.get("metrics") or ():
                    beyond = the_flag_a_metric_deserves(metric)
                    if beyond is None or metric.get("is_abnormal") == beyond:
                        continue
                    metric["is_abnormal"] = beyond
                    tally["a result flagged normal, outside its own range" if beyond
                          else "a result flagged abnormal, inside its own range"] += 1
                    changed += 1
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    path = DATA_DIR / COHORT_FILES[cohort]
    emr = read(path)
    tally: Counter = Counter()
    if the_flags_settled(emr, tally) and not dry_run:
        write(path, emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} flags corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
