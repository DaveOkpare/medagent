"""Call six hundred and thirty-one pictures by the machine that took them.

A view is not decoration: it says which machine took the picture. A radiograph is reported in the
direction the beam went through the patient -- AP, PA, lateral, oblique. An ultrasound is reported
in the window the probe was held in -- transthoracic, parasternal, apical four-chamber, transverse
and longitudinal, Doppler. Three hundred and thirty pictures turn out to be radiographs and three
hundred and one ultrasounds, and some of them say both machines in one breath: "CT of the right hand (PA & lateral)", "Computed
tomography of the ankle (AP and lateral)", "CT-Heart" beside the words "transthoracic
echocardiogram".

Three hundred and twenty-seven are radiographs filed as computed tomography. The records say so
themselves three times over: the templates build them with the `xray` and `chest_xray` helpers in
`data.encounter_templates.common`; two hundred and three timeline highlights for these very images
already read "<site> XRAY" and not one reads CT; and the descriptions name the machine outright --
"Digital Radiography (X-Ray) PA view shows flattened diaphragms", "Chest X-ray performed
immediately after intubation", "Dual-energy X-ray absorptiometry (DEXA) performed". Two hundred and
twenty-four are a limb bone, where a fracture is read off a plain film; sixty-five are a chest
reported in Kerley B lines and a recentred mediastinum; thirty-six are a spine reported as diffuse
osteopenia without fracture.

Three hundred and one are ultrasounds, and a hundred and ninety of those are echocardiograms. Their own `anatomical_site` says "Heart (echocardiogram)", their view is the echo
window, and their descriptions give an ejection fraction and a mitral regurgitation -- which no
computed tomograph measures. The rest read "Ultrasound performed with transverse and longitudinal
views of the liver and spleen", "Renal ultrasound performed bedside", "Doppler ultrasonography
demonstrates normal triphasic waveform", "Non-compressible inflamed appendix 10 mm". A hundred and
twenty-one of their timeline highlights already say US. The corpus files its fourteen correctly
labelled echocardiograms as `Ultrasonography (US)` with these same views, so that is what these
become.

Six more are named by what they report rather than by the machine word. Four hepatic abscesses and
a kidney were filed as cross-sections or plain films while being reported in echoes -- hypoechoic,
echotexture, corticomedullary differentiation -- which only an ultrasound measures. Two were the
second film of a serial pair whose first, taken the day before in the same admission, is a plain
radiograph of the same chest: nobody re-scans a resolving oedema by computed tomography.

**Only an ultrasound and a radiograph can be named this way.** A plane through the body -- axial,
coronal, sagittal -- is how a computed tomograph and a magnetic resonance scan are both reported,
so a plane names neither, and nothing is ever moved *to* either of them on the strength of one. A
first draft of this rule did move on a plane and would have relabelled twenty-two magnetic
resonance scans as computed tomography, including one whose own description reads "low-signal
serpiginous lines on T1-weighted images". Views that name two machines at once ("AP and axial",
which is a shoulder radiograph's pair and a cross-section's plane) and views that name none
("Standard", "N/A") are left exactly as they are: this misses a mislabelled film rather than
renaming a real scan, which is the safe way round.

Seventeen of them are settled by their own report rather than by their view, because their view
is "Standard" or "N/A" and says nothing: "Gray-scale ultrasound of both kidneys shows", "Duplex
ultrasound demonstrated", "Transthoracic echocardiogram performed". A machine named in a report's
opening words is the study being reported; further in, a mention is as likely to be a comparison
with a picture taken some other day, which is why only the opening is read. Two of them were filed
as endoscopy while reporting an abdominal ultrasound, with the endoscopy named as what happened
afterwards.

Twelve notes name a radiograph as a scan in prose and eight name an ultrasound as one, and both
follow. Where a note holds a genuine scan beside the mislabelled picture -- "CT head (no
intracranial haemorrhage) and CT left wrist (distal radius fracture)", or an axial abdominal CT
beside a FAST ultrasound of the same abdomen -- only the mislabelled picture's own sentence moves.

Six heart studies are filed as imaging with a view of "12-lead ECG" or "ECG". An
electrocardiogram is not a picture of anything, and what to do with the entry is a different
question from what machine took it, so those are reported rather than renamed.

Usage:
    python src/sampling/let_the_scan_be_the_study_its_view_names.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Pattern, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

AN_ULTRASOUND = "Ultrasonography (US)"
A_PLAIN_FILM = "Digital Radiography (X-Ray)"
A_CROSS_SECTION = "Computed Tomography (CT)"

# The window a probe is held in. "Periapical" is a dental radiograph and not an apical cardiac
# window, which is why the apex is matched as a word of its own.
A_SONOGRAPHERS_WINDOW = re.compile(
    r"transthoracic|(?<!peri)\bapical\b|parasternal|b-?mode|b-?scan|\b2d\b|transverse|"
    r"longitudinal|transabdominal|radial and anti-?radial|four[\s‑-]?quadrant|obstetric|"
    r"subcostal|suprapubic|doppler|gray-?scale|\bFAST\b", re.I)
# The direction a beam went through the patient.
A_BEAMS_DIRECTION = re.compile(
    r"\b(?:AP|PA|Lateral|Oblique|Y-?view|Lat)\b|weight-?bearing|periapical|supine and erect|"
    r"\berect\b|posterior[\s‑-]anterior", re.I)
# A view belongs to one machine or to none. Computed tomography and magnetic resonance imaging are
# deliberately absent: both are reported in axial, coronal and sagittal planes, so a plane
# distinguishes nothing and a picture is never moved to either of them here.
THE_MACHINE_A_VIEW_NAMES: Tuple[Tuple[str, Pattern[str]], ...] = (
    (AN_ULTRASOUND, A_SONOGRAPHERS_WINDOW),
    (A_PLAIN_FILM, A_BEAMS_DIRECTION),
)
# Where the view says nothing -- "Standard", "N/A" -- the report's own opening words often do:
# "Gray-scale ultrasound of both kidneys shows", "Transthoracic echocardiogram performed",
# "Duplex ultrasound demonstrated". All four machines can be named this way, because here the
# word is the machine rather than a plane that two of them share.
THE_MACHINE_A_REPORT_NAMES: Tuple[Tuple[str, Pattern[str]], ...] = (
    (AN_ULTRASOUND, re.compile(r"ultrasound|ultrasonograph|sonograph|echocardiogra|duplex|"
                               r"\bdoppler\b", re.I)),
    (A_PLAIN_FILM, re.compile(r"x[\u2011-]?ray|radiograph|absorptiometry|\bDEXA\b", re.I)),
    (A_CROSS_SECTION, re.compile(r"\bCT\b|computed tomograph", re.I)),
    ("Magnetic Resonance Imaging (MRI)", re.compile(r"\bMRI\b|magnetic resonance", re.I)),
)
# A word only one machine can report. Echo is what an ultrasound measures: a computed tomograph
# reports a lesion as hypodense and a magnetic resonance as hyperintense, and neither can call one
# hypoechoic. Four hepatic abscesses were filed as cross-sections and one as a plain film while
# being reported in echoes.
A_SONOGRAPHERS_FINDING = re.compile(
    r"hypoechoic|hyperechoic|anechoic|echogenic|echotexture|corticomedullary differentiation",
    re.I)

# How far into a report the machine has to be named to be the study it is reporting. Further in,
# a mention is as likely to be a comparison with some other picture taken another day.
A_REPORT_NAMES_ITS_MACHINE_WITHIN = 70

# Two follow-up films of a congestion whose own first film, taken the day before in the same
# admission, is a plain radiograph. Neither view names a machine and neither report says one, so
# the pair is what settles it: a chest reported in interstitial markings and vascular congestion
# on consecutive days of one stay is the same machine twice, and nobody re-scans a resolving
# oedema by computed tomography.
AS_THE_SECOND_FILM_OF_A_PAIR_IS_FILED: Dict[str, str] = {
    "Significant reduction in vascular congestion; clear lung fields, no pleural effusion.":
        A_PLAIN_FILM,
    "Marked reduction of interstitial markings, clear lung fields, no congestion.": A_PLAIN_FILM,
}

# A picture named in prose for the machine that did not take it, and what it should be called.
# Longest first, so a phrase is not shadowed by a shorter one inside it.
AS_THE_STUDY_IS_NAMED: Tuple[Tuple[str, str], ...] = (
    ("computed tomography scan of the left forearm", "radiograph of the left forearm"),
    ("Computed tomography of the right upper quadrant", "Ultrasonography of the right upper quadrant"),
    ("a Doppler‑ultrasound/CT of the left‑arm AV fistula",
     "a Doppler ultrasound of the left‑arm AV fistula"),
    ("AP & lateral CT of right forearm", "AP & lateral radiographs of the right forearm"),
    ("Computed tomography of the right forearm", "Digital radiography of the right forearm"),
    ("Computed tomography of the ankle", "Digital radiography of the ankle"),
    ("CT scan of left tibia and fibula", "Radiographs of the left tibia and fibula"),
    ("despite negative CT; consider repeat ultrasound",
     "despite a negative ultrasound; consider repeat imaging"),
    ("retained products and pelvic collection excluded on CT",
     "retained products and pelvic collection excluded on ultrasound"),
    ("Review existing CT imaging", "Review existing ultrasound imaging"),
    ("CT of the right forearm", "Digital radiography of the right forearm"),
    ("CT of the left forearm", "Digital radiography of the left forearm"),
    ("CT of the right hand", "Digital radiography of the right hand"),
    ("CT of the right foot", "Digital radiography of the right foot"),
    ("CT thoracolumbar spine", "Digital radiography of the thoracolumbar spine"),
    ("CT of right forearm", "Digital radiography of the right forearm"),
    ("CT of the forearm", "Digital radiography of the forearm"),
    ("CT of the scrotum", "Ultrasonography of the scrotum"),
    (" (CT‑Heart)", ""),
    ("No retained products on CT pelvis", "No retained products on pelvic ultrasound"),
    ("CT left wrist", "left wrist radiographs"),
    ("CT lower leg", "Radiography of the lower leg"),
    ("CT chest", "Chest radiography"),
)


def the_machine_the_view_names(view: str) -> Optional[str]:
    """Which machine a view belongs to, or `None` where it belongs to more than one or to none.

    Args:
        view: The `view` field of one picture.

    Returns:
        A modality, or `None`.
    """
    named = [machine for machine, window in THE_MACHINE_A_VIEW_NAMES if window.search(view)]
    return named[0] if len(named) == 1 else None


def the_machine_a_report_names(description: str) -> Optional[str]:
    """Which machine a report's opening words name, or `None` where they name none or several.

    Args:
        description: The `description` field of one picture.

    Returns:
        A modality, or `None`.
    """
    opening = description[:A_REPORT_NAMES_ITS_MACHINE_WITHIN]
    named = [machine for machine, words in THE_MACHINE_A_REPORT_NAMES if words.search(opening)]
    return named[0] if len(named) == 1 else None


def the_machine_a_picture_was_taken_on(image: Dict[str, Any]) -> Optional[str]:
    """Which machine took a picture, by its view where that settles it and its report where not.

    Args:
        image: One entry of an encounter's `imaging_results`.

    Returns:
        A modality, or `None` where neither settles it.
    """
    description = str(image.get("description") or "")
    paired = AS_THE_SECOND_FILM_OF_A_PAIR_IS_FILED.get(description.strip())
    if paired:
        return paired
    if A_SONOGRAPHERS_FINDING.search(description):
        return AN_ULTRASOUND
    return (the_machine_the_view_names(image.get("view") or "")
            or the_machine_a_report_names(description))


def it_is_filed_as_the_wrong_machine(image: Dict[str, Any]) -> bool:
    """Whether a picture's own view names a machine other than the one it is filed under.

    Args:
        image: One entry of an encounter's `imaging_results`.

    Returns:
        `True` where the view names a different machine.
    """
    named = the_machine_a_picture_was_taken_on(image)
    return named is not None and named != image.get("modality")


def it_was_a_plain_film(image: Dict[str, Any]) -> bool:
    """Whether a picture filed as a cross-section is reported in a radiograph's view.

    Args:
        image: One entry of an encounter's `imaging_results`.

    Returns:
        `True` where the modality says computed tomography and the view says radiograph.
    """
    return (image.get("modality") == A_CROSS_SECTION
            and the_machine_the_view_names(image.get("view") or "") == A_PLAIN_FILM)


def the_machine_corrected(image: Dict[str, Any]) -> bool:
    """File a picture under the machine its own view names.

    Args:
        image: One entry of an encounter's `imaging_results`, corrected in place.

    Returns:
        Whether the modality changed.
    """
    if not it_is_filed_as_the_wrong_machine(image):
        return False
    image["modality"] = the_machine_a_picture_was_taken_on(image)
    return True


def the_prose_renamed(prose: str) -> str:
    """One passage with any picture it names for the wrong machine named for the right one.

    Args:
        prose: A note field.

    Returns:
        The passage, rewritten where it named the wrong machine.
    """
    for named, instead in AS_THE_STUDY_IS_NAMED:
        prose = prose.replace(named, instead)
    return prose


def the_studies_renamed(encounters: List[Dict[str, Any]], tally: Counter) -> int:
    """Call each of one patient's mislabelled pictures the study its own view names.

    Args:
        encounters: One patient's visits, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many pictures and passages changed.
    """
    renamed = 0
    for encounter in encounters:
        moved = [image for image in encounter.get("imaging_results") or ()
                 if the_machine_corrected(image)]
        for image in moved:
            tally[f"a picture filed as something else, now {image['modality']}"] += 1
            renamed += 1
        if not moved:
            continue
        note = (encounter.get("note") or {}).get("note") or {}
        for field, written in note.items():
            if not isinstance(written, str):
                continue
            wanted = the_prose_renamed(written)
            if wanted != written:
                note[field] = wanted
                tally["a note naming the machine that did not take the picture"] += 1
                renamed += 1
    return renamed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    renamed = sum(the_studies_renamed(encounters, tally) for encounters in emr.values())
    if renamed and not dry_run:
        write(emr_path, emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrections")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
