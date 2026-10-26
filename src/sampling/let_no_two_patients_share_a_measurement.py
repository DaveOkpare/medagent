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

A small whole number has nowhere to go within twelve per cent of itself: a four millimetre midline
shift rounds back to four every time, so eighteen records kept it while the pass reported moving
it, and fifteen centimetres of spleen reaches only thirteen to seventeen, which thirty patients
cannot share out. Those figures now take the decimal place the modality reports them with anyway.
An ejection fraction is reported in whole per cent, so it takes whole steps instead, and it stops
being steered by the size words beside it: the chamber in "severely dilated left ventricle,
ejection fraction 20%" is large while the fraction is small, and reading "dilated" as the
fraction's own direction sent every one of them up and left them sharing again.

A film is recognised by its wording with every figure in it read as a blank, so a description
already carrying one patient's measurements is still known for the film it came from, and the
figures a patient gets are computed from that film rather than from whatever stands in front of
us. That is what makes a second run recompute what the first one wrote instead of wandering on.

A hundred and fourteen shared descriptions have no figure in them at all -- "Clear lung fields",
"No haemorrhage, infarct, mass or midline shift" -- and are left alone. Radiology writes its
normal report in a house phrasing, and two reporters agreeing on it is how the discipline reads.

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
# A moved figure is quoted in the patient's own expected timeline as well as in the note, and a
# highlight left on the figure the panel no longer holds is a record contradicting itself.
PATIENT_FILES = {"main": "patients.json", "eval": "patient_eval.json"}

# How far a figure may move: enough that no two records match, little enough that the finding is
# the same one.
HOW_FAR_A_FIGURE_MAY_MOVE = 0.18
# A film's own words say which way its figures may move. "Small echogenic kidneys" at nine
# centimetres are not small, so a sentence that calls a thing small moves its figures down and one
# that calls a thing enlarged moves them up; the rest may go either way.
HOW_FAR_A_FILM_MAY_MOVE = 0.12
# How many distinct readings a figure's own spread must hold before it can be reported whole.
# Fewer than this and the patients sharing the film land back on the same few values.
READINGS_ENOUGH_TO_GO_ROUND = 8
IT_IS_SMALLER_THAN_IT_SHOULD_BE = re.compile(
    r"\bsmall|shrunken|reduced|atroph|thinned|narrow|contracted|hypoplas", re.I)
IT_IS_LARGER_THAN_IT_SHOULD_BE = re.compile(
    r"enlarged|swollen|extensive|\blarge|bulky|dilated|distended|hypertroph|megal", re.I)
# A number that grades or names rather than measures. BI-RADS 3 is a category, and a nodal level
# is an anatomical name, so neither is a figure that can be a little different in another patient.
IT_GRADES_RATHER_THAN_MEASURES = re.compile(
    r"(?:BI-?RADS|grade|stage|class|score|Child[\s\u2010-\u2015-]Pugh|NYHA|Gleason|TNM|level|"
    r"type|Hounsfield|Tanner|zone|segment|Murray|Alvarado)[\s\u2010-\u2015-]*[IVXivx]*$", re.I)

# A figure that measures how well something works rather than how big it is. The size words in
# "Severely dilated left ventricle, ejection fraction 20%" describe the chamber, and the fraction
# runs the other way.
A_FUNCTION_RATHER_THAN_A_SIZE = re.compile(
    r"(?:ejection fraction|fractional shortening|saturation|velocity|clearance)[^\d]*$", re.I)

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


def however_typed(described: str) -> str:
    """One description with the typography the corpus varies freely flattened out.

    Fourteen films were written with a non-breaking hyphen, a narrow space or a gap before the
    percent sign: the same film to a reader, a different string to a list.

    Args:
        described: The description as written.

    Returns:
        The description with hyphens, spaces and the gap before a percent sign made ordinary.
    """
    plain = re.sub(r"[\u2010-\u2015\u2212]", "-", described)
    plain = re.sub(r"[\s\u00a0\u202f]+", " ", plain)
    return re.sub(r"\s+%", "%", plain).strip()


# The films the corpus handed to several patients at once, each written here as it was first
# found. A record is matched to one of these by its wording with every figure read as a blank, so
# a film already carrying one patient's measurements is still recognised as the film it came from.
A_FILM_THEY_SHARED: Tuple[str, ...] = (
    "2.1 cm cervical mass without parametrial invasion or hydronephrosis",
    "2.6 cm hyperdense haematoma in the left thalamus with intraventricular extension and no midline shift",
    "4 cm irregular enhancing mass on the posterior bladder wall with wall calcification, no hydronephrosis or lymphadenopathy",
    "6 mm calculus at the right vesicoureteric junction with mild hydronephrosis",
    "6 mm perimembranous VSD with left-to-right shunt and dilated left heart",
    "9 cm arterially enhancing right lobe liver mass with portal venous washout, no portal vein thrombosis",
    "9 cm solid heterogeneous mass arising from the left kidney with claw sign, IVC patent",
    "Acute 30% anterior wedge compression fracture of T12",
    "Biconvex 18\u202fmm left temporal extradural haematoma with 6\u202fmm midline shift and overlying skull fracture",
    "Both ovaries enlarged with multiple small peripheral follicles and increased stroma, endometrium 6 mm",
    "Bulky uterus with a 4 cm intramural fibroid, endometrium 8 mm, ovaries normal",
    "Circumferential mid-oesophageal wall thickening over 6 cm with enlarged paraoesophageal nodes, no liver lesions",
    "Dilated left pampiniform plexus veins up to 3.4 mm with reflux on Valsalva, normal testes",
    "Dilated left ventricle with global hypokinesia, ejection fraction 32%, moderate mitral regurgitation",
    "Distended bladder 900 mL with mild bilateral hydronephrosis",
    "Endotracheal tube 4\u202fcm above the carina, clear lungs",
    "Enhancing left lateral tongue mass 26 mm with an enlarged necrotic level Ib node",
    "Enlarged ovaries with more than 20 peripheral follicles each, normal endometrium",
    "Extensive left MCA territory infarct with mass effect and 4\u202fmm midline shift",
    "Extensive left posterior cerebral artery territory infarct involving the occipital lobe and thalamus, with mass effect and 3 mm midline shift",
    "Irregular sigmoid wall thickening 5 cm with pericolic nodes, no distant metastases",
    "Irregular spiculated hypoechoic mass 34 mm with posterior shadowing and abnormal axillary node, BI-RADS 5",
    "Left haemopneumothorax with 2 cm apical rim and blunted costophrenic angle",
    "Multiple gallstones with gallbladder wall thickening of 5 mm and pericholecystic fluid, common bile duct 5 mm",
    "Non-compressible blind-ending tubular structure 9 mm with periappendiceal fat stranding",
    "Non\u2011compressible blind\u2011ending tubular structure 9\u202fmm with peri\u2011appendiceal fat stranding",
    "Non\u2011compressible inflamed appendix 11\u202fmm with periappendiceal collection and free fluid",
    "Non\u2011compressible inflamed appendix 11\u202fmm with peri\u2011appendiceal collection and free fluid",
    "Oval 14 mm node with preserved fatty hilum",
    "Periportal fibrosis (Symmers pattern) with splenomegaly and portal vein 14\u202fmm",
    "Prostate volume 48 mL, post-void residual 90 mL, no hydronephrosis",
    "Right pneumothorax with 2.5 cm interpleural distance at the hilum, no mediastinal shift",
    "Round 32\u202fmm hypoechoic node with loss of fatty hilum and necrosis",
    "Severely dilated left ventricle, ejection fraction 20%, pericardial effusion absent",
    "Single intrauterine gestational sac with fetal pole, CRL 22 mm, fetal heart present, small subchorionic haematoma",
    "Single live intrauterine fetus, growth appropriate for 24 weeks gestation, normal amniotic fluid volume.",
    "Small (13 mm) hypodensity in the left internal capsule with no mass effect and no haemorrhage",
    "Small echogenic kidneys (right 8.4\u202fcm, left 8.6\u202fcm) with reduced corticomedullary differentiation",
    "Small shrunken nodular liver, splenomegaly 15 cm and moderate ascites",
    "Target sign 3.5 cm in the right upper quadrant with preserved blood flow",
    "Well-circumscribed oval hypoechoic solid lesion 19 mm, wider than tall, BI-RADS 3",
    "Well-defined oval hypoechoic lesion 21 x 14 mm, wider than tall, with no posterior shadowing and no abnormal axillary node",
)
_THE_FILM_EACH_FAMILY_WAS_FOUND_AS: Dict[str, str] = {
    A_NUMBER.sub("#", however_typed(film)): film for film in A_FILM_THEY_SHARED}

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


def _as_written(value: float, like: str, extra_places: int = 0) -> str:
    """One figure written the way the figure it replaces was written.

    Args:
        value: The new figure.
        like: The old figure, whose decimal places are kept.
        extra_places: Decimal places to add to the old figure's, where its own are too few to
            hold a move at all.

    Returns:
        The new figure as a string.
    """
    places = (len(like.split(".")[1]) if "." in like else 0) + extra_places
    written = f"{value:.{places}f}"
    return written if places else str(int(round(value)))


def _how_finely_to_report(value: float, reported_whole: bool) -> int:
    """Decimal places a figure needs beyond its own for its spread to hold distinct readings.

    Twelve per cent either side of a four millimetre midline shift is a tenth of a millimetre
    wide, so written whole it rounds back to four every time. Even fifteen centimetres of spleen
    reaches only thirteen to seventeen, which thirty patients cannot share out.

    Args:
        value: The figure as measured.
        reported_whole: Whether the figure is a percentage, which is never written with a decimal.

    Returns:
        Decimal places to add to the ones the figure was written with.
    """
    if reported_whole:
        return 0
    readings_within_reach = 2 * value * HOW_FAR_A_FILM_MAY_MOVE
    return 0 if readings_within_reach >= READINGS_ENOUGH_TO_GO_ROUND else 1


def _clear_of_a_whole_number(moved: float, value: float, like: str, places: int) -> float:
    """A figure nudged off the whole number it rounds to, where it is reported with a decimal.

    A midline shift written "4.0 mm" is the old reading in a new costume, and no radiologist
    writes the nought.

    Args:
        moved: The figure the spread asked for.
        value: The figure as measured.
        like: The figure as written.
        places: Decimal places being added to the written figure's own.

    Returns:
        The figure to write.
    """
    step = 0.1 ** places * (1 if moved > value else -1)
    while _as_written(moved, like, places).endswith(".0"):
        moved += step
    return moved


def _a_whole_step_off(value: float, moved: float, upward: bool, like: str) -> str:
    """A whole figure moved by whole steps, for a percentage a decimal place would misreport.

    Args:
        value: The figure as measured.
        moved: The figure the spread asked for.
        upward: Whether the spread moved it up.
        like: The figure as written.

    Returns:
        The figure as a string, differing from `like`.
    """
    steps = max(1, int(abs(moved - value)))
    return _as_written(value + (steps if upward else -steps), like)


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
        steered = not A_FUNCTION_RATHER_THAN_A_SIZE.search(described[:found.start(1)])
        if steered and downward and not upward:
            fraction = -abs(fraction)
        elif steered and upward and not downward:
            fraction = abs(fraction)
        moved = max(value * (1 + fraction), 0.1)
        reported_whole = described[found.end(1):found.end(1) + 2].lstrip().startswith("%")
        places = _how_finely_to_report(value, reported_whole)
        if places:
            moved = _clear_of_a_whole_number(moved, value, was, places)
        written = _as_written(moved, was, places)
        return written if written != was else _a_whole_step_off(value, moved, fraction > 0, was)

    return A_NUMBER.sub(one, described)


def the_film_behind(described: str) -> Optional[str]:
    """The shared film a description is one patient's copy of, where it is one.

    Args:
        described: The description as written.

    Returns:
        The film as first found, or `None` where the description is nobody else's.
    """
    return _THE_FILM_EACH_FAMILY_WAS_FOUND_AS.get(A_NUMBER.sub("#", however_typed(described)))


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Give one patient their own figures, in place.

    Args:
        patient: Their record, whose expected timeline quotes the figures too.
        encounters: Their visits, corrected in place.

    Returns:
        A tally of what moved.
    """
    mrn = str(patient.get("mrn_no") or "")
    values = set(A_VALUE_THEY_SHARED)
    counted = {"a film measurement that was somebody else's too": 0,
               "an abnormal value that was somebody else's too": 0}
    said_anywhere: List[Tuple[str, str]] = []
    for encounter in encounters:
        said: List[Tuple[str, str]] = []
        for position, film in enumerate(encounter.get("imaging_results") or []):
            described = str(film.get("description") or "")
            found_as = the_film_behind(described)
            if found_as is None:
                continue
            instead = the_film_moved(found_as, f"{mrn}/{position}")
            if instead != described:
                film["description"] = instead
                said.append((described, instead))
                said_anywhere.append((described, instead))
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
                    said_anywhere.append((f"{name} {was}", f"{name} {instead}"))
                    counted["an abnormal value that was somebody else's too"] += 1
        _restated(encounter, said)
    _restated(patient, said_anywhere)
    return {name: how_many for name, how_many in counted.items() if how_many}


def _restated(held: Any, said: List[Tuple[str, str]]) -> None:
    """Every quotation of a moved figure brought to the figure it now is.

    A bare value is a substring of other people's figures -- "8 ug/L" sits inside "38 ug/L" -- so
    what is carried beyond the encounter holding the panel is anchored to the analyte's own name.

    Args:
        held: Any part of a record.
        said: What moved, as (before, after).
    """
    for container, key, written in list(every_string_about_the_patient(held)):
        corrected = written
        for was, instead in said:
            corrected = corrected.replace(was, instead)
        if corrected != written:
            container[key] = corrected


def _cohorts(dry_run: bool) -> Dict[str, Dict[str, int]]:
    """Give every patient their own figures."""
    held = {cohort: json.loads((DATA_DIR / path).read_text(encoding="utf-8"))
            for cohort, path in COHORT_FILES.items()}
    rosters = {cohort: json.loads((DATA_DIR / path).read_text(encoding="utf-8"))
               for cohort, path in PATIENT_FILES.items()}
    counted: Dict[str, Dict[str, int]] = {}
    for cohort, emr in held.items():
        tally: Dict[str, int] = {}
        for patient in rosters[cohort]:
            encounters = emr.get(str(patient.get("mrn_no") or "")) or []
            for name, how_many in settled(patient, encounters).items():
                tally[name] = tally.get(name, 0) + how_many
        counted[cohort] = tally
        if tally and not dry_run:
            write(DATA_DIR / COHORT_FILES[cohort], emr)
            write(DATA_DIR / PATIENT_FILES[cohort], rosters[cohort])
    return counted


def main() -> None:
    """Let no two patients share a measurement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_cohorts(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
