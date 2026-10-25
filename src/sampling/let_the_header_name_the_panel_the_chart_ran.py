"""Let each lab highlight name a panel the encounter beside it actually ran.

Five thousand nine hundred and fifty-three lab highlights name a panel their own encounter does not
hold. They are not one fault but four, and only measuring them apart tells you which.

Nineteen hundred are the same test under another name. A header saying "Renal Function Panel" over
an encounter holding "Electrolytes and Renal Function", "Urinalysis" over "Urinalysis (Dipstick)",
"CBC" or "FBC" over "Full Blood Count", "HbA1c" over "Hemoglobin A1c": the test was run and the two
halves of the record call it different things. Those are renamed to the spelling the chart uses, so
the header and the chart can be read against each other. The groups are written out by hand, because
a renal panel and a renal function panel are the same test while a sputum smear and a sputum
GeneXpert are not, and no amount of string similarity knows the difference.

Thirty-one are a bug in somebody's renaming. The alpha-fetoprotein of twenty-nine patients is
reported as "Mamadou-Fetoprotein", "Faith-Fetoprotein", "Johan-Fetoprotein" -- their own first name,
written over the Greek letter by a pass that took "Alpha" for a person. Their charts still say
Alpha-Fetoprotein, so the header is put back.

Thirteen are not laboratory results at all: a chest radiograph, an ECG, a head CT filed among the
bloods. Those move to the imaging highlights, where the same encounter already keeps its films.

The remaining four thousand name a test the encounter has no panel for at all, and what to do with
one of those depends on whether it says anything. A highlight reading "Thyroid Function Tests:
within normal limits" over an encounter with no thyroid panel and a note that never mentions the
thyroid is an empty claim, and it comes out. One reading "Filarial Antigen Test: W. bancrofti
circulating antigen Positive" is a finding, and a finding is kept whatever the chart is missing:
there the chart's panel list is the incomplete side, and the honest alternative -- inventing the
other thirteen lines of a blood count so the header has something to point at -- is worse than
leaving the two halves to disagree. Those are counted and reported rather than touched.

A highlight with no panel name at all, such as "LDL cholesterol 4.3 mmol/L" or "Hemoglobin
3.0 g/dL", is a result on its own and is never dropped; it is not claiming a panel to be missing
from.

Usage:
    python src/sampling/let_the_header_name_the_panel_the_chart_ran.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.clinical_text import folded
from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# A qualifier a header adds to a panel name without naming a different test.
A_PARENTHETICAL = re.compile(r"\s*\([^)]*\)\s*$")
A_TRAILING_QUALIFIER = re.compile(
    r"\s*[–—-]\s*(monitoring|sensitivit\w*|result\w*|repeat)\b.*$", re.IGNORECASE)
HOW_MANY_QUALIFIERS_A_NAME_CARRIES = 2

# The first name of a patient, written over the Greek letter by a pass that took it for a person.
A_NAME_WHERE_THE_LETTER_BELONGS = re.compile(r"\b(?!Alpha\b)[A-Z][a-z]+([-\u2011])Fetoprotein\b")
AS_THE_ANALYTE_IS_NAMED = "Alpha"

# Highlights that are pictures rather than results, and the list they belong in.
IT_IS_A_PICTURE = re.compile(
    r"^(chest (radiograph|x[-‑]?ray)|ecg|electrocardiogram|head ct|digital radiography"
    r"|abdominal ultrasound|echocardiogram)\b", re.IGNORECASE)
WHERE_PICTURES_GO = "imaging_highlights"
WHERE_RESULTS_GO = "lab_highlights"

# Names for one test, each group's first entry naming the group. Hand-written: a renal panel and a
# renal function panel are one test, a sputum smear and a sputum GeneXpert are two.
THE_SAME_TEST_CALLED: Tuple[Tuple[str, ...], ...] = (
    ("electrolytes and renal function", "renal function panel", "renal panel", "renal function",
     "renal chemistry panel", "serum electrolytes", "electrolytes",
     "serum electrolytes & renal function", "basic metabolic panel", "comprehensive metabolic panel",
     "serum chemistry panel", "serum creatinine", "serum creatinine/egfr", "serum creatinine/bun",
     "bun/creatinine", "creatinine", "serum sodium", "serum potassium", "serum bicarbonate",
     "cardiac & renal panel", "comprehensive metabolic panel with ketones",
     "comprehensive metabolic panel and nt-probnp", "electrolyte disturbances", "serum uric acid"),
    ("full blood count", "cbc", "fbc", "complete blood count", "hemoglobin", "haemoglobin",
     "peripheral blood smear"),
    ("random blood glucose", "blood glucose", "fasting/random blood glucose",
     "capillary blood glucose", "capillary glucose", "glucose", "serum glucose", "fasting glucose",
     "point-of-care blood glucose", "glucose monitoring"),
    ("hemoglobin a1c", "hba1c", "glycemic panel", "glycemic/metabolic panel"),
    ("blood glucose and hba1c", "fasting blood glucose and hba1c"),
    ("urinalysis (dipstick)", "urinalysis", "urinalysis dipstick", "urine dipstick",
     "urinalysis (dipstick and microscopy)"),
    ("urine microscopy", "urine microscopy (terminal urine)"),
    ("fasting lipid profile", "lipid panel", "lipid profile"),
    ("liver function tests", "liver function panel", "liver enzymes", "alt/ast", "serum bilirubin",
     "serum albumin"),
    ("arterial blood gas", "abg", "venous blood gas", "arterial/venous blood gas", "arterial ph",
     "anion gap", "point-of-care arterial blood gas", "arterial blood gas (venous surrogate)",
     "metabolic acidosis"),
    ("c-reactive protein", "crp", "inflammatory markers"),
    ("nt-probnp", "bnp", "bnp/nt-probnp", "b-type natriuretic peptide (bnp)"),
    ("cardiac troponin i", "troponin", "troponin i", "cardiac troponin i (0 and 3 hours)",
     "cardiac markers", "cardiac enzyme panel"),
    ("blood culture", "blood cultures", "blood culture sensitivity", "blood culture sensitivities",
     "blood culture result"),
    ("blood group and crossmatch", "blood group", "group and crossmatch", "type & crossmatch"),
    ("coagulation screen", "coagulation profile", "inr", "coagulation screen (inr)"),
    ("malaria rapid diagnostic test", "malaria rapid test", "rapid malaria test",
     "blood film for malaria parasites", "malaria diagnostics", "blood smear",
     "malaria rapid diagnostic test (rdt) or blood smear microscopy", "malaria parasite density"),
    ("serum lactate", "lactate"),
    ("stool microscopy", "stool studies", "stool microscopy and culture", "stool culture",
     "parasitology", "stool rapid test"),
    ("serum ketones", "blood ketones", "blood ketones and glucose", "serum/urine ketones",
     "urine ketones", "urine ketone test", "beta-hydroxybutyrate", "serum ketone assay",
     "serum ketone level", "ketone monitoring"),
    ("thyroid function tests", "thyroid panel"),
    ("vitamin b12", "serum vitamin b12", "serum vitamin b12 and folate"),
    ("sputum genexpert mtb/rif", "genexpert", "genexpert (mtb/rif)"),
    ("urine albumin-creatinine ratio", "urine protein-creatinine ratio"),
    ("creatine kinase", "serum creatine kinase"),
    ("helicobacter pylori stool antigen", "h. pylori testing", "h. pylori stool antigen"),
    ("serum mast cell tryptase", "serum tryptase"),
    ("prostate-specific antigen", "prostate panel"),
    ("sputum culture and sensitivity", "sputum smear", "afb smear",
     "sputum smear microscopy for afb"),
    ("fine needle aspiration cytology", "fine-needle aspiration cytology", "fna pathology"),
    ("hiv treatment monitoring", "hiv monitoring", "cd4 count"),
    ("iron studies", "ferritin"),
)

# A summary that states no result. A highlight saying this about a test the encounter has no record
# of is an empty claim; one that carries a figure or a finding is content, whatever the chart lacks.
IT_STATES_NO_RESULT = ("within normal limits", "repeated through the stay")
# The longest word of a panel's name is what a note would use if it mentioned the test at all.
A_WORD_WORTH_SEARCHING_FOR = 4


def _without_qualifiers(name: str) -> str:
    """A panel name with the qualifiers that do not change which test it is taken off."""
    settled = folded(name)
    for _ in range(HOW_MANY_QUALIFIERS_A_NAME_CARRIES):
        settled = A_TRAILING_QUALIFIER.sub("", A_PARENTHETICAL.sub("", settled))
    return settled.strip(" &")


def _the_groups() -> Dict[str, str]:
    """Every name in `THE_SAME_TEST_CALLED`, and the one its group is known by."""
    known: Dict[str, str] = {}
    for group in THE_SAME_TEST_CALLED:
        for name in group:
            known[folded(name)] = group[0]
            known[_without_qualifiers(name)] = group[0]
    return known


THE_GROUP_OF = _the_groups()


def the_test_named(name: str) -> str:
    """Which test a panel name names, however the record spells it.

    Args:
        name: A panel name as a header or a chart writes it.

    Returns:
        The group's name where the name belongs to one, else the name with its qualifiers taken off.
    """
    return THE_GROUP_OF.get(folded(name)) or THE_GROUP_OF.get(_without_qualifiers(name)) \
        or _without_qualifiers(name)


def the_panels_the_chart_ran(encounter: Dict[str, Any]) -> Dict[str, str]:
    """Each test this encounter ran, and the name its chart gives it.

    Args:
        encounter: One EMR event.

    Returns:
        The test's group name to the panel name as recorded.
    """
    ran: Dict[str, str] = {}
    for panel in encounter.get("lab_results") or ():
        name = (panel.get("panel_name") or "").strip()
        if name:
            ran.setdefault(the_test_named(name), name)
    return ran


def the_note_mentions(prose: str, name: str) -> bool:
    """Whether the note mentions this test, by the longest word of its name.

    Args:
        prose: Every note field of the encounter, run together.
        name: The panel name the header gives.

    Returns:
        Whether the test is mentioned.
    """
    words = [word for word in folded(name).replace("/", " ").split()
             if len(word) > A_WORD_WORTH_SEARCHING_FOR]
    if not words:
        return False
    longest = max(words, key=len)
    return re.search(re.escape(longest), prose, re.IGNORECASE) is not None


def _the_prose_of(encounter: Dict[str, Any]) -> str:
    """Every note field of one encounter, run together for searching."""
    note = (encounter.get("note") or {}).get("note") or {}
    return " ".join(written for written in note.values() if isinstance(written, str))


def the_analyte_restored(highlight: str) -> str:
    """One highlight with a patient's name taken back out of the alpha-fetoprotein.

    The hyphen the record used is kept, because the chart's own spelling of the analyte varies and
    rewriting it would only set this pass against the renaming below.

    Args:
        highlight: The highlight as stored.

    Returns:
        The highlight, with the letter back in front of the analyte.
    """
    return A_NAME_WHERE_THE_LETTER_BELONGS.sub(
        lambda found: f"{AS_THE_ANALYTE_IS_NAMED}{found.group(1)}Fetoprotein", highlight)


def the_highlight_renamed(highlight: str, ran: Dict[str, str]) -> Optional[str]:
    """One highlight with its panel named as the chart names it, or `None` to leave it.

    Args:
        highlight: The highlight as stored, in "Panel: summary" form.
        ran: What the encounter ran, from `the_panels_the_chart_ran`.

    Returns:
        The renamed highlight, or `None`.
    """
    if ":" not in highlight:
        return None
    name, summary = highlight.split(":", 1)
    charted = ran.get(the_test_named(name.strip()))
    if charted is None or charted == name.strip():
        return None
    return f"{charted}:{summary}"


def the_pictures_moved(entry: Dict[str, Any], tally: Counter) -> int:
    """Move any film or tracing out of one entry's results and in with its imaging.

    Needs no chart: a chest radiograph is not a laboratory panel whatever the encounter ran.

    Args:
        entry: One timeline entry, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many highlights moved.
    """
    highlights = (entry.get("key_highlights") or {}).get(WHERE_RESULTS_GO) or []
    pictures = [highlight for highlight in highlights if IT_IS_A_PICTURE.match(highlight)]
    if not pictures:
        return 0
    entry["key_highlights"].setdefault(WHERE_PICTURES_GO, []).extend(pictures)
    entry["key_highlights"][WHERE_RESULTS_GO] = [highlight for highlight in highlights
                                                 if highlight not in pictures]
    tally["a picture filed among the results"] += len(pictures)
    return len(pictures)


def the_analytes_restored(entry: Dict[str, Any], tally: Counter) -> int:
    """Take any patient's name back out of this entry's alpha-fetoprotein.

    Needs no chart either, which matters: a timeline can name an event the record never wrote.

    Args:
        entry: One timeline entry, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many highlights changed.
    """
    highlights = (entry.get("key_highlights") or {}).get(WHERE_RESULTS_GO) or []
    changed = 0
    for position, highlight in enumerate(highlights):
        restored = the_analyte_restored(highlight)
        if restored != highlight:
            highlights[position] = restored
            tally["an alpha-fetoprotein wearing the patient's own name"] += 1
            changed += 1
    return changed


def the_highlights_read_against(entry: Dict[str, Any], encounter: Dict[str, Any],
                                tally: Counter) -> int:
    """Name each of one entry's panels as its encounter names it, and drop the empty claims.

    Args:
        entry: One timeline entry, corrected in place.
        encounter: The EMR event it refers to.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many highlights changed.
    """
    highlights = (entry.get("key_highlights") or {}).get(WHERE_RESULTS_GO) or []
    ran = the_panels_the_chart_ran(encounter)
    prose = _the_prose_of(encounter)
    kept: List[str] = []
    changed = 0
    for highlight in highlights:
        renamed = the_highlight_renamed(highlight, ran)
        if renamed is not None:
            kept.append(renamed)
            tally["a panel the chart ran under another name"] += 1
            changed += 1
            continue
        if ":" not in highlight:
            kept.append(highlight)
            continue
        name, summary = highlight.split(":", 1)
        if summary.strip() not in IT_STATES_NO_RESULT:
            kept.append(highlight)
            continue
        if the_test_named(name.strip()) in ran or the_note_mentions(prose, name.strip()):
            kept.append(highlight)
            continue
        tally["an empty summary of a test the encounter has no record of"] += 1
        changed += 1
    if kept != highlights:
        entry["key_highlights"][WHERE_RESULTS_GO] = kept
    return changed


def the_highlights_settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
                           tally: Counter) -> int:
    """Settle every lab highlight of one record against the panels its encounters ran.

    Args:
        patient: The patient, corrected in place.
        encounters: Their whole record, read for the panels and the notes.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many highlights changed.
    """
    changed = 0
    for entry in patient.get("expected_event_timeline") or ():
        if not (entry.get("key_highlights") or {}).get(WHERE_RESULTS_GO):
            continue
        changed += the_analytes_restored(entry, tally)
        changed += the_pictures_moved(entry, tally)
        beside = the_encounter_the_entry_is_about(encounters, entry)
        if beside is not None:
            changed += the_highlights_read_against(entry, beside, tally)
    return changed


def the_encounter_the_entry_is_about(encounters: List[Dict[str, Any]], entry: Dict[str, Any]
                                    ) -> Optional[Dict[str, Any]]:
    """The visit a timeline entry describes, found by the number it carries.

    Three hundred and ninety-four records number their visits with gaps in them, so counting
    `event_index` places into the list arrives at a visit several admissions later, or runs past
    the end of it and reads the entry against nothing at all.

    Args:
        encounters: The record's visits.
        entry: One entry of its planned timeline.

    Returns:
        The visit the entry is about, or `None` where the record holds no such visit.
    """
    index = entry.get("event_index")
    if not index:
        return None
    return next((encounter for encounter in encounters
                 if (encounter.get("metadata") or {}).get("event_index") == index), None)


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    path = DATA_DIR / patient_file
    patients = json.loads(path.read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    changed = sum(the_highlights_settled(patient, emr.get(patient["mrn_no"]) or [], tally)
                  for patient in patients)
    if changed and not dry_run:
        write(path, patients)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} highlights settled")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
