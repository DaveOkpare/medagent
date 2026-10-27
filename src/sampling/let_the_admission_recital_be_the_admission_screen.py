"""Rewrite the admission laboratory recital of a discharge summary from its own admission screen.

Sixty-six hospital discharge summaries open their course narrative with a recital of the admission
bloods, and sixty-five of them recite the same ones: `leukocytosis (WCC 16.8 ×10⁹/L)`, `hyponatraemia
(Na 131 mmol/L)`, `hypokalaemia (K 3.2 mmol/L)`, `impaired renal function (creatinine 162 µmol/L)`
and `hypoglycaemia (RBG 3.1 mmol/L)`, in that order, in records of scabies, Parkinson's disease,
recurrent depression, herpes encephalitis and acute kidney injury alike. A white cell count of 16.8
repeated verbatim across sixty-five unrelated admissions is not sixty-five measurements.

Each of those visits holds the panel the sentence claims to report. Every `Admission Screen` in the
corpus measures exactly these six analytes -- haemoglobin, white cell count, sodium, potassium,
creatinine and a random glucose -- and its figures differ from record to record, which is what
individual data looks like. So the panel is the measurement and the sentence is a template, and the
sentence is rebuilt from the panel: each clause takes the figure the screen recorded, and the word
in front of it is the one the figure earns.

Where the screen denies a finding the clause is dropped, because a sentence may not name an
abnormality the chart does not hold. For fifteen of the sixty-six the screen denies all six, so
nothing of the recital survives and it becomes what the screen says it is -- a normal admission
screen. PT000277's closing `all consistent with a secondary bacterial infection and mild
dehydration` goes with them, being a conclusion drawn from six findings that were never there.
What the screen does not measure survives the emptying: PT000457's recital of six figures its
screen denies keeps the C-reactive protein of 145 mg/L that another panel of that visit holds.

A grading word goes too. `marked leucocytosis` and `mild hyponatraemia` graded the template's
figures, not the patient's, so the clause states the plain finding and lets the figure beside it
say how far it is from the range. Anything the screen does not measure is left exactly as written:
the C-reactive protein two of these recitals quote, and the clinical comment several of them close
with.

One recital is exempt. PT000871's sentence is not a list of admission results but an account of a
day -- `Day 1 was marked by severe neuritic pain (pain score 7 at 12:00) and a modest inflammatory
response (WCC 16.8 ×10⁹/L, CRP 96 mg/L)` -- and rebuilding it as a recital would make nonsense of
the sentence it is.

Usage:
    python src/sampling/let_the_admission_recital_be_the_admission_screen.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import BAND, reading

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

# The narrow no-break space this corpus writes between every figure and its unit.
BESIDE = chr(0x202F)
_SPACED = r"[\s" + BESIDE + r" ]*"
# The white cell count the template recites, which is what marks a recital as the template's.
THE_TEMPLATE_COUNT = re.compile(r"WC?C?" + _SPACED + r"16\.8", re.I)
# The panel a recital reports, named the same way in every one of these records.
THE_ADMISSION_SCREEN = "admission screen"
# Where the recital's lead-in ends and its list of findings begins.
A_LEAD_IN = re.compile(r"^(.*?\b(?:showed|revealed|demonstrated|confirmed|found)\b\s+)")
# Ordinary whitespace, which a sentence spread over lines is collapsed on. The narrow no-break
# space this corpus writes beside a figure is content and is left exactly where it is.
ON_ONE_LINE = re.compile(r"[ \t\n\r\f\v]+")
# How a narrative spells a unit the panel beside it writes plainly.
AS_THE_PROSE_SPELLS_IT = {"umol/L": "µmol/L", "x10^9/L": "×10⁹/L"}


class AsTheScreenRecites(NamedTuple):
    """One analyte of the admission screen, and the finding each side of its range earns.

    `low` and `high` are the words a result below or above the range earns, or `None` where that
    side is not a finding a recital names: a creatinine below its range is not one. `to_places` is
    how many decimals the narrative writes that analyte with, which is not always how many the
    panel writes it with: a haemoglobin recorded `12 g/dL` is written `12.0 g/dL` in prose.
    """

    analyte: str
    named: str
    label: str
    low: Optional[str]
    high: Optional[str]
    to_places: int


THE_SCREEN_RECITES: Tuple[AsTheScreenRecites, ...] = (
    AsTheScreenRecites("haemoglobin", r"a?emoglobin$|^hb$", "Hb", "anaemia", "polycythaemia", 1),
    AsTheScreenRecites("white cells", r"white (blood )?cell count$", "WCC",
                       "leucopenia", "leukocytosis", 1),
    AsTheScreenRecites("sodium", r"^sodium$", "Na", "hyponatraemia", "hypernatraemia", 0),
    AsTheScreenRecites("potassium", r"^potassium$", "K", "hypokalaemia", "hyperkalaemia", 1),
    AsTheScreenRecites("creatinine", r"^creatinine$", "creatinine", None,
                       "impaired renal function", 0),
    AsTheScreenRecites("glucose", r"glucose", "glucose", "hypoglycaemia", "hyperglycaemia", 1),
)

# Which analyte a clause is about. Read in this order: every one of these words ends in "aemia", so
# a loose test for anaemia claims hyponatraemia, hypokalaemia and hypoglycaemia as well.
A_CLAUSE_IS_ABOUT: Tuple[Tuple[str, Any], ...] = (
    ("sodium", re.compile(r"hypo\s*na|hyper\s*na|hyponatr|hypernatr|\bsodium\b|\bNa⁺?\b", re.I)),
    ("potassium", re.compile(r"hypo\s*kal|hyper\s*kal|\bpotassium\b|\bK⁺?\b", re.I)),
    ("glucose", re.compile(r"hypoglyc|hyperglyc|dysglyc|\bglucose\b|\bRBG\b", re.I)),
    ("white cells", re.compile(r"leu[kc]ocytosis|leu[kc]openia|white cell|\bWCC?\b|\bWBC\b", re.I)),
    ("creatinine", re.compile(r"creatinine|creat|\bCr\b|renal (?:function|impairment)|"
                              r"kidney injury", re.I)),
    ("haemoglobin", re.compile(r"(?<![a-z])an(?:ae|e)mi|\bHb\b|a?emoglobin", re.I)),
)

# What a recital becomes when its screen found nothing: the lead-ins vary too much to complete,
# and several of them name the screen already, so the sentence is replaced whole.
A_NORMAL_SCREEN = "The admission screen was within normal limits."
# A clause that comments on the findings rather than being one of them. It is kept, but joined with
# a comma: "and which were monitored closely" is not a finding the list can end on.
A_COMMENT_ON_THE_FINDINGS = re.compile(
    r"^\s*(?:which|all|both|these|reflecting|consistent|suggesting|in keeping)\b", re.I)


class AsTheRecitalIsExempt(NamedTuple):
    """One sentence that holds the template's count without being a recital of admission bloods."""

    mrn: str
    at: int
    because: str


AS_THE_RECITAL_IS_EXEMPT: Dict[str, Tuple[AsTheRecitalIsExempt, ...]] = {
    "train": (
        AsTheRecitalIsExempt("PT000871", 1,
                             "an account of a day, not a list of admission results"),
        AsTheRecitalIsExempt("PT001122", 1,
                             "a day's observations, whose vitals and pain score are not the screen's"),
    ),
    "eval": (),
}


def as_the_prose_spells_it(written: str, to_places: int) -> str:
    """One result, written the way the narrative around it writes one.

    Args:
        written: The result as the panel records it, e.g. `'12 g/dL'`.
        to_places: How many decimals the narrative gives this analyte.

    Returns:
        The result with its unit spelled as prose spells it, e.g. `'12.0 g/dL'`.
    """
    for plainly, in_prose in AS_THE_PROSE_SPELLS_IT.items():
        written = written.replace(plainly, in_prose)
    figure = reading(written)
    if figure is not None:
        found = re.match(r"\s*-?\d[\d,]*(?:\.\d+)?", written)
        written = f"{figure:.{to_places}f}{written[found.end():]}"
    return written.replace(" ", BESIDE)


def the_side_of_the_range(metric: Dict[str, Any]) -> Optional[str]:
    """Which side of its range a result fell on, or `None` when the two cannot be compared.

    Args:
        metric: One reading, as recorded.

    Returns:
        `'low'`, `'high'`, `'normal'`, or `None`.
    """
    value = reading(metric.get("observed_value"))
    band = BAND.match(str(metric.get("reference_range") or ""))
    if value is None or band is None:
        return None
    low, high = reading(band.group(1)), reading(band.group(2))
    if low is None or high is None:
        return None
    return "low" if value < low else ("high" if value > high else "normal")


def the_admission_screen_of(visit: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The panel a visit calls its admission screen, which is the one a recital reports."""
    return next((panel for panel in visit.get("lab_results") or []
                 if (panel.get("panel_name") or "").strip().lower() == THE_ADMISSION_SCREEN), None)


def what_the_screen_found(panel: Dict[str, Any]) -> Dict[str, str]:
    """Each analyte the screen measured, as the finding its figure earns.

    Args:
        panel: One admission screen, as recorded.

    Returns:
        The clause for each analyte the screen found something in, by analyte.
    """
    found: Dict[str, str] = {}
    for recites in THE_SCREEN_RECITES:
        for metric in panel.get("metrics") or []:
            name = (metric.get("name") or "").strip().lower()
            if "mean cell" in name or recites.analyte in found:
                continue
            if not re.search(recites.named, name):
                continue
            side = the_side_of_the_range(metric)
            word = recites.low if side == "low" else (recites.high if side == "high" else None)
            if word is None:
                found[recites.analyte] = ""
                continue
            figure = as_the_prose_spells_it(str(metric.get("observed_value")), recites.to_places)
            found[recites.analyte] = f"{word} ({recites.label}{BESIDE}{figure})"
    return found


def the_recital_in(body: str) -> Optional[str]:
    """The sentence of a narrative that recites the template's admission bloods."""
    return next((sentence for sentence in re.split(r"(?<=\.)\s+", body)
                 if THE_TEMPLATE_COUNT.search(sentence)), None)


def _joined(items: List[str]) -> str:
    """A list of findings, written as a sentence lists them."""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def the_recital_rebuilt(sentence: str, found: Dict[str, str]) -> Optional[str]:
    """One recital, as the admission screen beside it reads.

    Args:
        sentence: The recital as written, on one line.
        found: What the screen found, by analyte, from `what_the_screen_found`.

    Returns:
        The rebuilt sentence, or `None` when the sentence has no lead-in to rebuild from.
    """
    lead = A_LEAD_IN.match(sentence)
    if lead is None:
        return None
    ends_with_a_stop = sentence.rstrip().endswith(".")
    kept: List[str] = []
    comments: List[str] = []
    recited: List[str] = []
    for item in re.split(r"[,;]\s*|\s+and\s+", sentence[lead.end():].strip().rstrip(".")):
        about = next((analyte for analyte, names in A_CLAUSE_IS_ABOUT if names.search(item)), None)
        if about is None:
            (comments if A_COMMENT_ON_THE_FINDINGS.match(item) else kept).append(item)
            continue
        if found.get(about) and about not in recited:
            recited.append(about)
            kept.append(found[about])
    if not recited:
        # Nothing of the recital survives, so only a result it quoted from another panel can:
        # a clinical aside and a conclusion drawn from the findings go with the findings.
        measured = [item for item in kept if any(letter.isdigit() for letter in item)]
        return (lead.group(1) + _joined(measured) + "." if measured else A_NORMAL_SCREEN)
    return (lead.group(1) + _joined(kept) + "".join(f", {aside}" for aside in comments)
            + ("." if ends_with_a_stop else ""))


def _the_visit_at(events: List[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One patient's visit by the index it is numbered with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def _cohort(path: Path, cohort: str, dry_run: bool) -> Dict[str, int]:
    """Rebuild one cohort's recitals, counting what each repair put right."""
    emr = json.loads(path.read_text(encoding="utf-8"))
    exempt = {(row.mrn, row.at) for row in AS_THE_RECITAL_IS_EXEMPT[cohort]}
    tally: Dict[str, int] = {}
    for mrn, events in emr.items():
        for event in events:
            written = (event.get("note") or {}).get("note") or {}
            body = written.get("hospital_course_narrative") or ""
            recital = the_recital_in(body)
            if recital is None or (mrn, (event.get("metadata") or {}).get("event_index")) in exempt:
                continue
            screen = the_admission_screen_of(event)
            if screen is None:
                msg = f"{mrn} recites an admission screen it does not hold"
                raise ValueError(msg)
            flat = ON_ONE_LINE.sub(" ", recital).strip()
            rebuilt = the_recital_rebuilt(flat, what_the_screen_found(screen))
            if rebuilt is None:
                msg = f"{mrn} recital has no lead-in to rebuild from: {flat[:60]!r}"
                raise ValueError(msg)
            if rebuilt == flat:
                continue
            written["hospital_course_narrative"] = body.replace(recital, rebuilt, 1)
            what = ("a recital its screen denies entirely" if rebuilt.endswith(A_NORMAL_SCREEN)
                    else "a recital rebuilt from its own screen")
            tally[what] = tally.get(what, 0) + 1
    if not dry_run:
        write(path, emr)
    return tally


def main() -> None:
    """Rewrite every templated admission recital from the screen it claims to report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, cohort, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
