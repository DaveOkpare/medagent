"""
Gives each patient their own figures where the corpus handed the same ones to dozens of them.

One sentence of ultrasound appears in fifty-eight records word for word: "Small echogenic kidneys
(right 8.4 cm, left 8.6 cm) with reduced corticomedullary differentiation". Another is in
fifty-seven: "Mildly swollen right kidney without hydronephrosis or stones". A hundred and eight
imaging descriptions are shared by four or more patients, between them a thousand two hundred and
eighty-eight films, and a hundred and twenty-two patients have a urine albumin-creatinine ratio of
exactly 8 mg/mmol.

Two kidneys are never the same size, so the figures inside those sentences move: each patient gets
their own, drawn from the measurement's own plausible spread and anchored to their record number
so that it is theirs and stays theirs. The words do not change -- the finding, the laterality and
the clinical impression are the radiologist's and are left alone -- only the centimetres and the
millimetres.

Not every repeated figure is a template. A white-cell differential is read as whole percentages
that have to add to a hundred, so sixty per cent neutrophils is the commonest honest answer and is
left alone; a urine nitrite is positive or negative and cannot be varied; and a sodium of 138 is
the middle of the range, which most people's sodium is. What moves is a figure that is abnormal,
shared by ten or more patients, and reported finely enough that two patients sharing it exactly is
a coincidence rather than a measurement: a haemoglobin, a creatinine, an albumin-creatinine ratio.
Each stays on the abnormal side of its own reference range, so a low haemoglobin stays low and an
albuminuria stays an albuminuria.

Where a note quotes the figure in prose -- "the ultrasound showed small echogenic kidneys (right
8.4 cm, left 8.6 cm)" -- the prose moves with it, so the note and the panel still agree.

Usage:
    python src/sampling/let_no_two_patients_share_a_measurement.py [--dry-run]
"""

import argparse
import hashlib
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

# How far a figure may move: enough that no two records match, little enough that the finding is
# the same one.
HOW_FAR_A_FIGURE_MAY_MOVE = 0.18
# A film's own words say which way its figures may move. "Small echogenic kidneys" at nine
# centimetres are not small, so a sentence that calls a thing small moves its figures down and one
# that calls a thing enlarged moves them up; the rest may go either way.
HOW_FAR_A_FILM_MAY_MOVE = 0.12
IT_IS_SMALLER_THAN_IT_SHOULD_BE = re.compile(
    r"\bsmall|shrunken|reduced|atroph|thinned|narrow|contracted|hypoplas", re.I)
IT_IS_LARGER_THAN_IT_SHOULD_BE = re.compile(
    r"enlarged|swollen|extensive|\blarge|bulky|dilated|distended|hypertroph|megal", re.I)
# A number that grades or names rather than measures. BI-RADS 3 is a category, and a nodal level
# is an anatomical name, so neither is a figure that can be a little different in another patient.
IT_GRADES_RATHER_THAN_MEASURES = re.compile(
    r"(?:BI-?RADS|grade|stage|class|score|Child[\s\u2010-\u2015-]Pugh|NYHA|Gleason|TNM|level|"
    r"type|Hounsfield|Tanner|zone|segment|Murray|Alvarado)[\s\u2010-\u2015-]*[IVXivx]*$", re.I)

A_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w])")
# A measure is only moved when nothing else in the record is computed from it and no note asserts
# a trend in it. A creatinine has a filtration rate beside it, a haemoglobin has a haematocrit and
# three cell indices, a weight has a body-mass index, an HbA1c has a glycaemic course written
# across visits -- move any of those and two figures that agreed stop agreeing. These fourteen are
# read once, stand alone, and are the ones a template gives away.
# A measure is only moved when nothing else in the record is computed from it, no note asserts a
# trend in it, and its abnormal range is wide enough for two patients sharing a value exactly to
# be a coincidence. A creatinine has a filtration rate beside it, a haemoglobin has a haematocrit
# and three cell indices, an HbA1c has a glycaemic course written across visits -- move any of
# those and two figures that agreed stop agreeing. A lactate, a C-reactive protein and a
# fibrinogen are honestly repetitive: their abnormal range holds a couple of dozen reportable
# values, so hundreds of patients sharing one is arithmetic, not a template. These eight run from
# single figures to the hundreds and thousands, and a shared value in them is a template.
A_MEASURE_THAT_STANDS_ALONE = re.compile(
    r"^(?:ACR|albumin[\s\u2010-\u2015-]creatinine ratio|urine albumin[^)]*ratio|ferritin|"
    r"D[\s\u2010-\u2015-]?dimer|creatine kinase|CK|troponin[\w\s]*|amylase|serum amylase|"
    r"lipase|serum lipase|uric acid|serum uric acid)\b", re.I)
A_CATEGORY = re.compile(r"^[^\d]*$|positive|negative|reactive|trace|nil|detected|normal|abnormal|"
                        r"undetectable|present|absent", re.I)


# The figures the corpus handed to four or more patients at once, read off it once and written
# down here rather than looked for each run. Holding the list fixed is what lets the pass settle:
# once a record no longer carries the shared literal, there is nothing here for it to match, and
# two patients whose own figures happen to land on the same value are a coincidence rather than a
# template to be chased round for ever.
A_FILM_THEY_SHARED: Tuple[str, ...] = (
    "2.1 cm cervical mass without parametrial invasion or hydronephrosis",
    "4 cm irregular enhancing mass on the posterior bladder wall with wall calcification, no hydronephrosis or lymphadenopathy",
    "6 mm calculus at the right vesicoureteric junction with mild hydronephrosis",
    "6 mm perimembranous VSD with left-to-right shunt and dilated left heart",
    "Biconvex 18 mm left temporal extradural haematoma with 6 mm midline shift and overlying skull fracture",
    "Bulky uterus with a 4 cm intramural fibroid, endometrium 8 mm, ovaries normal",
    "Circumferential mid-oesophageal wall thickening over 6 cm with enlarged paraoesophageal nodes, no liver lesions",
    "Dilated left pampiniform plexus veins up to 3.4 mm with reflux on Valsalva, normal testes",
    "Dilated left ventricle with global hypokinesia, ejection fraction 32%, moderate mitral regurgitation",
    "Distended bladder 900 mL with mild bilateral hydronephrosis",
    "Endotracheal tube 4 cm above the carina, clear lungs",
    "Enhancing left lateral tongue mass 26 mm with an enlarged necrotic level Ib node",
    "Enlarged ovaries with more than 20 peripheral follicles each, normal endometrium",
    "Extensive left MCA territory infarct with mass effect and 4 mm midline shift",
    "Extensive left MCA territory infarct with mass effect and 4 mm midline shift",
    "Irregular sigmoid wall thickening 5 cm with pericolic nodes, no distant metastases",
    "Multiple gallstones with gallbladder wall thickening of 5 mm and pericholecystic fluid, common bile duct 5 mm",
    "Non-compressible blind-ending tubular structure 9 mm with periappendiceal fat stranding",
    "Non‑compressible inflamed appendix 11 mm with peri‑appendiceal collection and free fluid",
    "Periportal fibrosis (Symmers pattern) with splenomegaly and portal vein 14 mm",
    "Periportal fibrosis (Symmers pattern) with splenomegaly and portal vein 14 mm",
    "Prostate volume 48 mL, post-void residual 90 mL, no hydronephrosis",
    "Round 32 mm hypoechoic node with loss of fatty hilum and necrosis",
    "Round 32 mm hypoechoic node with loss of fatty hilum and necrosis",
    "Severely dilated left ventricle, ejection fraction 20%, pericardial effusion absent",
    "Single intrauterine gestational sac with fetal pole, CRL 22 mm, fetal heart present, small subchorionic haematoma",
    "Single live intrauterine fetus, growth appropriate for 24 weeks gestation, normal amniotic fluid volume.",
    "Small echogenic kidneys (right 8.4 cm, left 8.6 cm) with reduced corticomedullary differentiation",
    "Small echogenic kidneys (right 8.4 cm, left 8.6 cm) with reduced corticomedullary differentiation",
    "Small shrunken nodular liver, splenomegaly 15 cm and moderate ascites",
    "Target sign 3.5 cm in the right upper quadrant with preserved blood flow",
    "Well-circumscribed oval hypoechoic solid lesion 19 mm, wider than tall, BI-RADS 3",
    "Well-defined oval hypoechoic lesion 21 x 14 mm, wider than tall, with no posterior shadowing and no abnormal axillary node",
)
A_VALUE_THEY_SHARED: Tuple[Tuple[str, str], ...] = (
    ("ACR", "30 mg/mmol"),
    ("ACR", "46 mg/mmol"),
    ("ACR", "8 mg/mmol"),
    ("Ferritin", "8 ug/L"),
    ("Lipase", "1,240 U/L"),
    ("Troponin I", "0.06 ng/mL"),
    ("Troponin I", "0.07 ng/mL"),
    ("Troponin I", "0.08 ng/mL"),
    ("Troponin I", "0.12 ng/mL"),
    ("Troponin I", "1.8 ng/mL"),
    ("Troponin I", "12.6 ng/mL"),
    ("Troponin I", "4.6 ng/mL"),
)


def _spread(seed: str) -> float:
    """A stable fraction in [-1, 1] for one patient and one measure.

    Args:
        seed: What the figure belongs to.

    Returns:
        The fraction to move the figure by.
    """
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") / 0x7FFFFFFF) - 1.0


def _as_written(value: float, like: str) -> str:
    """One figure written the way the figure it replaces was written.

    Args:
        value: The new figure.
        like: The old figure, whose decimal places are kept.

    Returns:
        The new figure as a string.
    """
    places = len(like.split(".")[1]) if "." in like else 0
    written = f"{value:.{places}f}"
    return written if places else str(int(round(value)))


def the_range_in(reference: str) -> Tuple[Optional[float], Optional[float]]:
    """The low and high bounds a reference range states, where it states them.

    Args:
        reference: The reference range as the panel writes it.

    Returns:
        (low, high), either of which may be `None`.
    """
    said = str(reference or "")
    between = re.search(r"(\d+(?:\.\d+)?)\s*[-‐-―]\s*(\d+(?:\.\d+)?)", said)
    if between:
        return float(between.group(1)), float(between.group(2))
    above = re.search(r"[>≥]\s*(\d+(?:\.\d+)?)", said)
    if above:
        return float(above.group(1)), None
    below = re.search(r"[<≤]\s*(\d+(?:\.\d+)?)", said)
    if below:
        return None, float(below.group(1))
    return None, None


def the_figure_moved(was: str, seed: str, reference: str = "") -> str:
    """One figure moved to a patient's own, kept on the same side of its reference range.

    Args:
        was: The figure as written.
        seed: What it belongs to, so the move is stable and the patient's own.
        reference: The reference range, where there is one to stay outside of.

    Returns:
        The new figure as a string.
    """
    value = float(was)
    if value == 0:
        return was
    moved = value * (1 + _spread(seed) * HOW_FAR_A_FIGURE_MAY_MOVE)
    low, high = the_range_in(reference)
    if low is not None and value < low:
        moved = min(moved, low - max(low * 0.02, 0.1))
    if high is not None and value > high:
        moved = max(moved, high + max(high * 0.02, 0.1))
    if low is not None and high is not None and low <= value <= high:
        moved = min(max(moved, low), high)
    written = _as_written(max(moved, 0.1), was)
    return written if written != was else was


def the_film_moved(described: str, seed: str) -> str:
    """One imaging description with its own measurements.

    Args:
        described: The description as written.
        seed: The patient and film it belongs to.

    Returns:
        The description with each figure moved, each in the direction its own words allow.
    """
    downward = bool(IT_IS_SMALLER_THAN_IT_SHOULD_BE.search(described))
    upward = bool(IT_IS_LARGER_THAN_IT_SHOULD_BE.search(described))

    def one(found: "re.Match[str]") -> str:
        was = found.group(1)
        value = float(was)
        if value == 0 or IT_GRADES_RATHER_THAN_MEASURES.search(described[:found.start(1)]):
            return was
        fraction = _spread(f"{seed}/{found.start()}/{was}") * HOW_FAR_A_FILM_MAY_MOVE
        if downward and not upward:
            fraction = -abs(fraction)
        elif upward and not downward:
            fraction = abs(fraction)
        return _as_written(max(value * (1 + fraction), 0.1), was)

    return A_NUMBER.sub(one, described)


def settled(mrn: str, encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Give one patient their own figures, in place.

    Args:
        mrn: The patient's number.
        encounters: Their visits, corrected in place.

    Returns:
        A tally of what moved.
    """
    films, values = set(A_FILM_THEY_SHARED), set(A_VALUE_THEY_SHARED)
    counted = {"a film measurement that was somebody else's too": 0,
               "an abnormal value that was somebody else's too": 0}
    for encounter in encounters:
        said: List[Tuple[str, str]] = []
        for position, film in enumerate(encounter.get("imaging_results") or []):
            described = str(film.get("description") or "")
            if described not in films:
                continue
            instead = the_film_moved(described, f"{mrn}/{position}")
            if instead != described:
                film["description"] = instead
                said.append((described, instead))
                counted["a film measurement that was somebody else's too"] += 1
        for panel in encounter.get("lab_results") or []:
            for metric in panel.get("metrics") or []:
                name, was = str(metric.get("name")), str(metric.get("observed_value"))
                if (name, was) not in values:
                    continue
                figure = A_NUMBER.search(was)
                if not figure:
                    continue
                moved = the_figure_moved(figure.group(1), f"{mrn}/{name}",
                                         str(metric.get("reference_range") or ""))
                instead = was[:figure.start(1)] + moved + was[figure.end(1):]
                if instead != was:
                    metric["observed_value"] = instead
                    said.append((was, instead))
                    counted["an abnormal value that was somebody else's too"] += 1
        for container, key, written in list(every_string_about_the_patient(encounter)):
            corrected = written
            for was, instead in said:
                corrected = corrected.replace(was, instead)
            if corrected != written:
                container[key] = corrected
    return {name: how_many for name, how_many in counted.items() if how_many}


def _cohorts(dry_run: bool) -> Dict[str, Dict[str, int]]:
    """Give every patient their own figures."""
    held = {cohort: json.loads((DATA_DIR / path).read_text(encoding="utf-8"))
            for cohort, path in COHORT_FILES.items()}
    counted: Dict[str, Dict[str, int]] = {}
    for cohort, emr in held.items():
        tally: Dict[str, int] = {}
        for mrn, encounters in emr.items():
            for name, how_many in settled(mrn, encounters).items():
                tally[name] = tally.get(name, 0) + how_many
        counted[cohort] = tally
        if tally and not dry_run:
            write(DATA_DIR / COHORT_FILES[cohort], emr)
    return counted


def main() -> None:
    """Let no two patients share a measurement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_cohorts(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
