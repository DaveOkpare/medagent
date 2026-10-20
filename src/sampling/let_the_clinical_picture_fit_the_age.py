"""
Settles five pieces of clinical content that belong to a different age or a different body.

**A second hypertensive emergency at twenty-four and nobody looks for why.** A woman of
twenty-four carries "essential hypertension" on amlodipine 10 mg and hydrochlorothiazide 25 mg,
both at the top of their range, and inside two years she is in intensive care twice with a
hypertensive emergency, papilloedema, 3+ proteinuria and a rising creatinine. Her first review
dismisses secondary causes as "low probability", which at twenty-four with pressures like these is
not a conclusion anybody is entitled to. The intensive-care admission now does the work: a
computed tomographic angiogram of the renal arteries, the string-of-beads of fibromuscular
dysplasia on the right, and a referral for angioplasty. Essential hypertension at twenty-four was
never the diagnosis; it is the one disease a young woman with this picture nearly always has.

**Contraceptive counselling at fifty-four.** A woman of fifty-four with Down syndrome, obesity,
hypertension and diabetes is counselled on "spacing or limiting future births", told her last
pregnancy was two years ago, and placed in WHO Medical Eligibility category 1 "for all reversible
methods". At fifty-four the consultation is about when contraception can stop, not when it should
start, and the eligibility is not category 1: a body mass index over thirty with raised blood
pressure puts combined hormonal methods in category 3 or 4 and leaves the progestogen-only and
intrauterine methods as the ones she can have.

**Posterior-column signs in a two-year-old.** A child of two is recorded as reporting
"pins-and-needles sensations in both feet", with "vibration sense reduced" and a question of
excessive alcohol. Nutritional vitamin B12 deficiency in a toddler on a plant-based diet is real
and the diagnosis stays; what changes is the examination, because a two-year-old cannot report a
paraesthesia and vibration sense cannot be tested in one. What she shows instead is what these
children show: she has stopped walking as she did, lost words she had, and has a fine tremor of
the hands and head.

**A first migraine at eighty-one and at ninety-two.** Two patients have a new unilateral
throbbing headache recorded as "migraine without aura", one at eighty-one and one at ninety-two.
A first headache after fifty is a red flag and after eighty it is almost never a migraine. The
older man's becomes the cervicogenic headache his degenerative spine explains, after giant-cell
arteritis is excluded; the woman's becomes the recurrence of a migraine she had before her
menopause, which is what a migrainous headache at eighty-one is when the inflammatory markers are
normal. Both now carry the screen that age demands.

Usage:
    python src/sampling/let_the_clinical_picture_fit_the_age.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_record_name_the_patient_it_belongs_to import every_string_about_the_patient

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

_GAP = r"[\s  ]*"
_HYPHEN = r"[‐-―-]"

# What each visit should read, by patient and event index.
AS_THE_AGE_REQUIRES: Dict[Tuple[str, int], Tuple[Tuple[str, str], ...]] = {
    # The first review, which rules out a secondary cause it has not looked for.
    ("PT000067", 1): (
        (rf"Differential considerations such as secondary hypertension \(renal artery stenosis, "
         rf"endocrine causes\) are low probability given normal electrolytes, renal function and "
         rf"lack of suggestive clinical features\.",
         "At twenty-two, hypertension needing two drugs at full dose is not assumed to be "
         "essential: a secondary cause is looked for, and renal artery imaging, plasma "
         "aldosterone and renin, and urinary metanephrines are requested with this panel."),),
    # The intensive-care admission, which finds it.
    ("PT000067", 9): (
        (rf"No evidence of myocardial infarction or intracranial haemorrhage was found\.",
         "No evidence of myocardial infarction or intracranial haemorrhage was found. The "
         "secondary screen requested at her first review was completed here: computed "
         "tomographic angiography of the renal arteries shows the beaded appearance of "
         "fibromuscular dysplasia in the mid and distal right renal artery with a seventy per "
         "cent stenosis, the left artery being normal, and her aldosterone, renin and urinary "
         "metanephrines are all normal. This is the diagnosis her age and her pressures pointed "
         "to from the start, and she is referred for renal angioplasty."),),
    # Contraception at fifty-four, and the eligibility her body actually carries.
    ("PT000031", 20): (
        (rf"Mukamana presents requesting contraceptive advice to space or limit future births\."
         rf"{_GAP}The last pregnancy was two years ago\.",
         "Mukamana comes with her sister to ask whether she still needs the contraception she has "
         "been using, now that her periods have become infrequent. Her last pregnancy was "
         "nineteen years ago."),
        (rf"WHO Medical Eligibility Criteria place her in category 1 for all reversible methods; "
         rf"she is therefore eligible for implants, intra{_HYPHEN}uterine devices, injectables, "
         rf"combined oral contraceptives and progestogen{_HYPHEN}only pills\.",
         "At fifty-four the question is when contraception can safely stop: a year after the last "
         "period, or at fifty-five, whichever comes first. Her eligibility is not category 1 "
         "across the board. A body mass index of 32.5 with treated hypertension puts combined "
         "oral contraceptives in WHO category 3 to 4, so those are not offered; the "
         "progestogen-only pill, the implant and both intra-uterine devices remain category 1 "
         "and are what she may continue with."),
        (rf"Counselling included method effectiveness, potential side{_HYPHEN}effects and expected "
         rf"return to fertility\.",
         "Counselling was given at a pace she could follow, with her sister present and her own "
         "agreement sought at each step, and covered what the menopause will mean for her."),
        (rf"2\.{_GAP}Counselling performed on implants, intra{_HYPHEN}uterine device, injectable "
         rf"progestogen, combined oral contraceptive pill, progestogen{_HYPHEN}only pill, male "
         rf"condom and permanent methods \(tubal ligation, vasectomy\)\.{_GAP}Patient expressed "
         rf"preference for a hormonal implant; device will be provided today with instructions on "
         rf"insertion site care\.",
         "2. Counselling performed on the progestogen-only pill, the implant and the "
         "intra-uterine devices, which are the methods her blood pressure and weight allow. She "
         "prefers to keep the implant she has, which is replaced today, and to review in a year "
         "to see whether it is still needed."),
        (rf"1\.{_GAP}Investigations: Urine pregnancy test to rule out pregnancy before hormonal "
         rf"method initiation\.",
         "1. Investigations: follicle-stimulating hormone is not used to decide this at her age; "
         "the decision rests on a year of amenorrhoea, and a urine pregnancy test is done today "
         "before the implant is replaced."),),
    # A two-year-old's examination, written for an adult.
    ("PT000021", 9): (
        (rf"has a sore smooth \(beefy\) tongue and experiences pins{_HYPHEN}and{_HYPHEN}needles "
         rf"sensations in both feet\.{_GAP}There is no history of melena, visible bleeding, weight "
         rf"loss, or excessive alcohol exposure\.",
         "has a sore, smooth tongue, and has stopped walking as steadily as she did two months "
         "ago. The mother says she has lost words she already had and no longer feeds herself with "
         "a spoon. There is no blood in the stool and no visible bleeding, and the family eats no "
         "animal foods."),
        (rf"The child appears pale with a smooth beefy tongue\.{_GAP}Vibration sense is reduced, "
         rf"ankle reflexes are absent and gait is slightly unsteady\.",
         "The child appears pale with a smooth tongue. She is hypotonic, has a fine tremor of the "
         "hands and head at rest, and has regressed from walking unaided to cruising along the "
         "furniture. Ankle reflexes are absent. Vibration and joint-position sense cannot be "
         "tested at her age."),
        (rf"Macrocytic anaemia with glossitis and posterior{_HYPHEN}column signs points to B12 "
         rf"deficiency rather than iron deficiency\.",
         "Macrocytic anaemia with glossitis, hypotonia, tremor and developmental regression is the "
         "way B12 deficiency presents in a toddler, and points away from iron deficiency."),
        (rf"re{_HYPHEN}evaluate neuropathic signs at three months",
         "re-assess her tone, her tremor and the words and skills she has regained at three "
         "months"),),
    # A migraine first recorded at eighty-one.
    ("EV000185", 4): (
        (rf"Migraine without aura \(ICD{_HYPHEN}10 G43\.9\), mild severity, occurring on a "
         rf"background of chronic kidney disease, chronic liver disease\.{_GAP}No red{_HYPHEN}flag "
         rf"features; medication overuse unlikely\.",
         "A new headache at eighty-one is not called a migraine until the things that mimic one "
         "at this age are excluded. Giant-cell arteritis is screened for and is not present: the "
         "temporal arteries are pulsatile and not tender, there is no jaw claudication and no "
         "visual loss, and the inflammatory markers are normal. On that footing this is the "
         "recurrence of a migraine without aura that she had before her menopause and has not had "
         "for thirty years, which is the one pattern a migrainous headache at her age fits, on a "
         "background of chronic kidney disease and chronic liver disease. No medication overuse."),
        (rf"She denies thunderclap onset, fever, neck stiffness, focal weakness or any change in "
         rf"pattern\.",
         "She denies thunderclap onset, fever, neck stiffness, focal weakness, jaw claudication, "
         "scalp tenderness or visual loss, and says she had headaches like these as a young woman "
         "which stopped around the time her periods did."),),
    # A migraine first recorded at ninety-two, which the note itself calls a change.
    ("EV000385", 1): (
        (rf"Migraine without aura \(G43\.9\), mild severity\.{_GAP}The presentation meets "
         rf"diagnostic criteria for migraine and lacks red{_HYPHEN}flag features\.{_GAP}No "
         rf"evidence of medication overuse at this stage\.{_GAP}This represents a change from the "
         rf"tension{_HYPHEN}type headache documented seven months ago\.",
         "A headache that changes its pattern at ninety-two is a secondary headache until proved "
         "otherwise. Giant-cell arteritis is excluded: the temporal arteries are pulsatile and not "
         "tender, there is no jaw claudication or visual loss, and the inflammatory markers are "
         "normal. With that excluded, the cervical spine accounts for it -- the pain is "
         "reproduced by neck rotation and he has the restricted range and crepitus of advanced "
         "cervical spondylosis -- so this is a cervicogenic headache with migrainous features, "
         "which is what the tension-type headache documented seven months ago has become. No "
         "medication overuse."),
        (rf"There is no thunderclap onset, fever, neck stiffness, focal weakness or change in "
         rf"pattern\.",
         "There is no thunderclap onset, fever, neck stiffness, focal weakness, jaw claudication "
         "or visual loss, and his daughter says the pain is worst when he turns his head to one "
         "side."),
        (rf"Discuss prophylactic therapy: consider low{_HYPHEN}dose propranolol if migraines "
         rf"become frequent \(>4 per month\) or disabling, after cardiovascular assessment\.",
         "Discuss prophylaxis: propranolol is not used, because his chronic obstructive pulmonary "
         "disease rules a beta-blocker out and he is ninety-two; physiotherapy for the neck and a "
         "low dose of amitriptyline at night are the options if the headaches become frequent."),),
}
# The diagnosis each visit should carry once the picture is settled.
AS_THE_DIAGNOSIS_SHOULD_READ: Dict[Tuple[str, int], Tuple[Tuple[str, str, str], ...]] = {
    ("PT000067", 9): (("Hypertensive emergency",
                       "Hypertensive emergency on fibromuscular dysplasia of the right renal "
                       "artery", "I16.1"),),
    ("EV000185", 4): (("Migraine without aura",
                       "Migraine without aura, recurrence of a disorder last active before the "
                       "menopause", "G43.0"),),
    ("EV000385", 1): (("Migraine without aura",
                       "Cervicogenic headache with migrainous features, giant-cell arteritis "
                       "excluded", "R51.9"),),
}
# The angiogram the intensive-care admission now holds.
WHAT_THE_ANGIOGRAM_SHOWED = {
    ("PT000067", 9): {
        "day": 3, "modality": "Computed Tomography (CT)", "anatomical_site": "Renal arteries",
        "view": "Arterial phase with reconstructions",
        "indication": "Secondary hypertension screen in a 24-year-old with a second hypertensive "
                      "emergency",
        "description": "Beaded, string-of-beads appearance of the mid and distal right renal "
                       "artery with a 70 per cent stenosis and post-stenotic dilatation; left "
                       "renal artery normal; no aortic involvement and no adrenal mass.",
        "clinical_impression": "Medial fibromuscular dysplasia of the right renal artery, the "
                               "cause of her hypertension.",
    },
}


def the_prose_settled(encounter: Dict[str, Any], readings: Tuple[Tuple[str, str], ...]) -> int:
    """Apply one visit's readings to every piece of its prose, in place.

    A reading whose replacement already stands is skipped, because several of them keep the
    sentence they extend.

    Args:
        encounter: The visit, corrected in place.
        readings: Pattern and replacement pairs.

    Returns:
        How many pieces of prose changed.
    """
    changed = 0
    for container, key, written in list(every_string_about_the_patient(encounter)):
        corrected = written
        for pattern, instead in readings:
            if instead in corrected:
                continue
            corrected = re.sub(pattern, instead, corrected)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_diagnosis_settled(encounter: Dict[str, Any],
                          readings: Tuple[Tuple[str, str, str], ...]) -> int:
    """Put one visit's diagnosis onto the one the settled picture carries, in place.

    Args:
        encounter: The visit, corrected in place.
        readings: (old name, new name, code) for each diagnosis that changes.

    Returns:
        How many diagnoses changed.
    """
    changed = 0
    for diagnosis in encounter["metadata"].get("diagnoses") or []:
        for was, instead, code in readings:
            if diagnosis.get("name") == was:
                diagnosis["name"] = instead
                diagnosis["icd10_code"] = code
                changed += 1
    return changed


def the_film_added(encounter: Dict[str, Any], film: Dict[str, Any]) -> int:
    """Add the study the settled picture rests on, in place.

    Args:
        encounter: The visit, corrected in place.
        film: The study.

    Returns:
        1 if it was added, 0 if it already stood.
    """
    films = encounter.setdefault("imaging_results", [])
    if any(str(held.get("anatomical_site")) == film["anatomical_site"] for held in films):
        return 0
    films.append(dict(film))
    return 1


def settled(mrn: str, encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Settle one record's clinical content onto the age it belongs to, in place.

    Args:
        mrn: The patient's number.
        encounters: Their visits, corrected in place.

    Returns:
        A tally of what changed.
    """
    counted: Dict[str, int] = {}

    def tally(what: str, how_many: int) -> None:
        if how_many:
            counted[what] = counted.get(what, 0) + how_many

    for encounter in encounters:
        where = (mrn, encounter["metadata"]["event_index"])
        tally("a line written for another age or another body",
              the_prose_settled(encounter, AS_THE_AGE_REQUIRES.get(where, ())))
        tally("a diagnosis the settled picture changes",
              the_diagnosis_settled(encounter, AS_THE_DIAGNOSIS_SHOULD_READ.get(where, ())))
        film = WHAT_THE_ANGIOGRAM_SHOWED.get(where)
        if film:
            tally("the study the diagnosis rests on", the_film_added(encounter, film))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's clinical content onto the ages it belongs to."""
    emr_file = COHORT_FILES[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for mrn, encounters in emr.items():
        for name, how_many in settled(mrn, encounters).items():
            counted[name] = counted.get(name, 0) + how_many
    if counted and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let the clinical picture fit the age it is written for."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
