"""
Corrects clinical notes that describe the wrong patient, or the wrong occasion.

Three things go wrong when notes are generated from templates and then edited in bulk.
A circumstance belonging to one chat -- who came along that day -- gets copied into every
note the patient has. A template written for one condition leaves its wording inside another
patient's note, so a laceration reads as sickle-cell disease, or a living patient's record
describes an illness nobody survives. And a background diagnosis mentioned in passing spreads
to patients who do not have it.

Each corrector below is a named rewrite over one note, so what it changes and why can be read
off the function, and `--dry-run` reports what would change without writing.

Usage:
    python src/sampling/fix_note_content.py [--cohort train|eval|both] [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {
    "train": (DATA_DIR / "patients.json", DATA_DIR / "emr.json"),
    "eval": (DATA_DIR / "patient_eval.json", DATA_DIR / "emr_eval.json"),
}

# "Ada attended with a friend, who reports ..." -- the chat's circumstance, not the visit's.
ACCOMPANIED_BY_A_FRIEND = re.compile(
    r"\s*attended with (?:a|his|her|their) (?:friend|colleague|neighbou?r|co-?worker|roommate),?\s*"
    r"who (reports|describes|gives|recounts|relates|states)\b", re.I)


# "... on a background of Hypertension, Type 2 Diabetes Mellitus" -- named from the patient's
# problem list at the time the note was written, and left behind when that list changed.
BACKGROUND_CLAUSE = re.compile(r",?\s*(?:on|against|with)(?: a)? background of ([^.;]+)", re.I)


# A plan line reads "<drug> <dose> <route> <frequency>, <duration>". Where the duration says
# the dose is given once, the frequency column was standing in for it and now contradicts the
# corrected order, so the line is rewritten to say it once.
PLAN_FREQUENCY_PHRASES = (
    (re.compile(r"\b(?:every 24 hours|once daily|once only), (single[ a-z0-9-]* dose\b)", re.I), r"as a \1"),
    (re.compile(r"\b(?:every 24 hours|once daily|once only), (loading dose\b)", re.I), r"as a \1"),
    (re.compile(r"\b(?:every 24 hours|once daily|once only), (days \d[^.,;]*)", re.I), r"on \1"),
    (re.compile(r"\b(?:every 24 hours|once daily|once only), (single infusion\b)", re.I), r"as a \1"),
    (re.compile(r"\b(?:every 24 hours|once daily), (2 drops[^.,;]*)", re.I), r"as \1"),
    (re.compile(r"\bon scheduled days, (days? \d[^.,;]*)", re.I), r"on \1"),
)

# The duration vocabulary once offered "since this morning", which the histories that end in "ago"
# turned into "since this morning ago".
SINCE_THIS_MORNING = re.compile(r"(?:since )?this morning ago", re.I)


class NoteContext:
    """One encounter's note, with the patient facts a corrector needs to judge it."""

    def __init__(self, patient: Dict[str, Any], event: Dict[str, Any]):
        self.patient = patient
        self.event = event
        metadata = event.get("metadata") or {}
        self.condition = metadata.get("linked_condition") or ""
        self.diagnoses = " ".join(entry.get("name") or "" for entry in metadata.get("diagnoses") or [])
        self.age = float(patient.get("age") or 0)
        self.sex = patient.get("sex") or ""
        self.background = " ".join(patient.get("medical_conditions") or [])
        self.occupation = str(patient.get("occupation") or "")

    def has_background(self, named: str) -> bool:
        """Whether a diagnosis named in the note is one this patient actually carries."""
        listed = [entry.lower() for entry in self.patient.get("medical_conditions") or []]
        wanted = _folded_name(named)
        return any(wanted in _folded_name(entry) or _folded_name(entry) in wanted for entry in listed)

    def names_one_condition(self, named: str) -> bool:
        """Whether this phrase is a condition in its own right rather than several joined by 'and'.

        "Grief and Bereavement" is one condition; "hypertension and chronic kidney disease" is two,
        and the difference decides whether the phrase may be split before each half is checked.
        """
        wanted = _folded_name(named)
        return any(wanted == _folded_name(entry) or wanted in _folded_name(entry)
                   for entry in self.patient.get("medical_conditions") or [])

    @property
    def medications(self) -> list:
        """The encounter's structured medication orders, which the written plan must agree with."""
        return self.event.get("medications") or []

    @property
    def recorded(self) -> str:
        """Everything this visit is formally recorded as being about."""
        return f"{self.condition} {self.diagnoses} {self.background}"


# Silicosis follows years of dust and declares itself decades later, and lead poisoning reaches people
# who live beside the yard as well as those who work in it. Where the patient's job supplies neither,
# the note names the exposure they could actually have had rather than one their record contradicts.
DUSTY_WORK = re.compile(r"min(er|ing)|quarr|stone|construct|bricklay|mason|weld|foundr|cement|"
                        r"labou?rer|carpent|mechanic|driver|rider|factory|artisan", re.I)
LEAD_WORK = re.compile(r"batter|scrap|smelt|solder|paint|recycl|mechanic|artisan|informal|welder|factory", re.I)
EXPOSURE_REWRITES = (
    (DUSTY_WORK, re.compile(r"after years of quarrying and stone crushing without a respirator", re.I),
     "after years of quarrying and stone crushing in earlier working life, without a respirator"),
    (LEAD_WORK, re.compile(r",? working in battery recycling", re.I),
     ", living beside an informal battery-recycling yard"),
    (LEAD_WORK, re.compile(r"Occupational lead exposure", re.I), "Environmental lead exposure"),
    (LEAD_WORK, re.compile(r"occupational health notification", re.I), "public health notification"),
)


def reconcile_exposure(text: str, context: NoteContext) -> str:
    """Name an exposure the patient could have had, given the work their record gives them.

    Args:
        text: One note field.
        context: The note's patient and encounter.

    Returns:
        The field with any exposure its author's job contradicts rewritten.
    """
    for work, clause, replacement in EXPOSURE_REWRITES:
        if not work.search(context.occupation):
            text = clause.sub(replacement, text)
    return text


PREGNANCY_RECORDED = re.compile(r"pregnan", re.I)
NOT_PREGNANT_NEGATIVE = re.compile(r",?\s*not pregnant\b", re.I)
PREGNANCY_BRANCHES = (
    (re.compile(r"Vitamin A 200,000 IU on days 1, 2 and 14 \(lower daily dosing if pregnant\)", re.I),
     "Vitamin A 10,000 IU daily for 14 days, the lower dosing used in pregnancy"),
)


def resolve_pregnancy_branch(text: str, context: NoteContext) -> str:
    """Take the branch a template left open, for a visit the record shows was during a pregnancy.

    Args:
        text: One note field.
        context: The note's patient and encounter.

    Returns:
        The field with the pregnancy alternative chosen and the contradicted negative struck.
    """
    if not PREGNANCY_RECORDED.search(context.diagnoses):
        return text
    for conditional, replacement in PREGNANCY_BRANCHES:
        text = conditional.sub(replacement, text)
    return NOT_PREGNANT_NEGATIVE.sub("", text)


# Symptoms only a female body produces. "Cervical" is left out on purpose: a cervical spine is not a
# cervix. A male infertility work-up legitimately investigates the female partner, so a sentence that
# names her is left alone -- it is only the patient's own symptom list that cannot hold these.
FEMALE_ONLY_SYMPTOM = re.compile(r"vagina|menstrua|\bperiods?\b|uterine|uterus|ovarian|ovary|cervix", re.I)
NAMES_THE_PARTNER = re.compile(r"partner|wife|spouse|female|couple|she\b|her\b", re.I)
SENTENCE = re.compile(r"[^.;:\n]+")


def strike_impossible_symptoms(text: str, context: NoteContext) -> str:
    """Remove a symptom the patient's own body cannot produce from their own symptom list.

    An infertility work-up in a man properly investigates his partner too, so a sentence that names
    her keeps everything it says. What is struck is a female-only symptom sitting in a list of what to
    watch for in *him*. Only the offending sentences are rewritten, spliced back into the text as it
    was: rebuilding the whole field would reflow every numbered plan and bulleted list in the corpus.

    Args:
        text: One note field.
        context: The note's patient and encounter.

    Returns:
        The field with those items removed.
    """
    if not str(context.sex).upper().startswith("M") or not FEMALE_ONLY_SYMPTOM.search(text):
        return text
    edited, cursor = [], 0
    for sentence in SENTENCE.finditer(text):
        body = sentence.group(0)
        if not FEMALE_ONLY_SYMPTOM.search(body) or NAMES_THE_PARTNER.search(body):
            continue
        kept = [item for item in body.split(", ") if not FEMALE_ONLY_SYMPTOM.search(item)]
        edited.append(text[cursor: sentence.start()] + ", ".join(kept))
        cursor = sentence.end()
    return "".join(edited) + text[cursor:] if edited else text


def drop_companion_clause(text: str, context: NoteContext) -> str:
    """Remove who came along, which belongs to the conversation rather than the record.

    A parent or carer accompanying a child or a dependent adult is clinically relevant and is
    written into the note by the encounter builder; a friend who happened to be free that day
    is a detail of one chat, and copying it into every note misrepresents the record.

    Args:
        text: One note field.
        context: The note's patient and encounter.

    Returns:
        The field with the companion clause removed.
    """
    return ACCOMPANIED_BY_A_FRIEND.sub(lambda match: f" {match.group(1).lower()}", text)


def restate_background(text: str, context: NoteContext) -> str:
    """Name the long-term conditions this patient actually has, or say nothing.

    The clause is written from the problem list as it stood when the note was generated, so a
    later correction to that list leaves the note asserting diagnoses the patient never had.
    Only those are struck out: a note is not given conditions it did not name, since an old
    visit legitimately predates a diagnosis the patient has since acquired.

    Args:
        text: One note field.
        context: The note's patient and encounter.

    Returns:
        The field with untrue diagnoses struck from its background clause.
    """
    match = BACKGROUND_CLAUSE.search(text)
    if match is None:
        return text
    listed = [name for part in _named_conditions(match.group(1)) for name in _conjuncts(part, context)]
    kept = [named for named in listed if context.has_background(named)]
    clause = match.group(0)
    lead_in = clause[: clause.lower().index("background of")]
    replacement = f"{lead_in}background of {', '.join(kept)}" if kept else ""
    return text[:match.start()] + replacement + text[match.end():]


# The corpus writes clinical text with typographic hyphens, so "long-standing" and "long\u2011standing"
# must compare equal.
_NAME_TYPOGRAPHY = str.maketrans({character: "-" for character in "\u2010\u2011\u2012\u2013\u2014\u2212"}
                                 | {character: " " for character in "\u00a0\u2007\u2009\u202f"})
CONJUNCTION = re.compile(r"\s+and\s+", re.I)


def _folded_name(name: str) -> str:
    """A condition name with typographic punctuation folded, for comparing."""
    return " ".join(name.translate(_NAME_TYPOGRAPHY).lower().split())


def _conjuncts(part: str, context: "NoteContext") -> list:
    """One background item, split where it names two conditions joined by 'and'.

    Args:
        part: One comma-separated item of a background clause.
        context: The note's patient, which says whether the phrase is one condition or two.

    Returns:
        The conditions the phrase names.
    """
    if context.names_one_condition(part) or not CONJUNCTION.search(part):
        return [part]
    return [half.strip() for half in CONJUNCTION.split(part) if half.strip()]


def _named_conditions(clause: str) -> list:
    """The individual diagnoses a background clause lists, keeping bracketed qualifiers intact."""
    parts, depth, current = [], 0, ""
    for character in clause:
        depth += {"(": 1, ")": -1}.get(character, 0)
        if character == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += character
    parts.append(current.strip())
    return [part for part in parts if part]


def restate_duration(text: str, context: NoteContext) -> str:
    """Give the duration of a story told in the past tense a single time reference.

    Args:
        text: One note field.
        context: The note's patient and encounter.

    Returns:
        The field with the duration read once.
    """
    return SINCE_THIS_MORNING.sub("about 12 hours ago", text)


# A plan line names the order it came from: "<drug> <dose> <unit> <route> <frequency>, <duration>".
# The duration runs to the end of its sentence, and a full stop inside a number does not end one:
# "potassium below 5.5" is one duration, not a duration that stops at "5".
_ORDERED_AS = "([\\d.]+) (\\S+) (\\S+) (" + "|".join((
    r"every \d+ hours", "once daily", "twice daily", "three times daily", "four times daily",
    "once only", "continuous infusion", "as needed", "weekly", "monthly", "every other day",
    "on scheduled days", "once weekly", "once monthly")) + r")(,\s*(?:[^.;\n]|\.(?=\d))*)?"


# A note writes a route in whichever register its author used; only a route that names a different
# way into the body contradicts the order.
ROUTE_SYNONYMS = {"po": "oral", "orally": "oral", "iv": "intravenous", "intravenously": "intravenous",
                  "im": "intramuscular", "intramuscularly": "intramuscular", "sc": "subcutaneous",
                  "subcut": "subcutaneous", "subcutaneously": "subcutaneous", "sl": "sublingual",
                  "pr": "rectal", "rectally": "rectal", "neb": "inhalation", "inhaled": "inhalation"}


def _same_route(written: str, ordered: str) -> bool:
    """Whether a route as written names the same way into the body as the order does."""
    return ROUTE_SYNONYMS.get(written.lower(), written.lower()) == (ordered or "").lower()


def _as_written(dosage: Any) -> str:
    """A dose as a plan line writes it, without the trailing zero a stored float carries."""
    return f"{float(dosage):g}" if isinstance(dosage, (int, float)) else str(dosage)


def align_plan_orders(text: str, context: NoteContext) -> str:
    """Make each written plan line state the order the encounter actually holds.

    The line was rendered from the order when the note was written. Correcting an order afterwards
    leaves the sentence behind, so the record prescribes one thing and reads as another.

    Args:
        text: One note field.
        context: The note's patient and encounter.

    Returns:
        The field with each plan line restated from its own order.
    """
    for order in context.medications:
        drug = order.get("drug_name") or ""
        if not drug:
            continue
        text = re.sub(f"({re.escape(drug)}) {_ORDERED_AS}",
                      lambda match: _restated(match, order), text, flags=re.I)
    return text


def _restated(match: "re.Match", order: Dict[str, Any]) -> str:
    """One plan line rewritten from its order, keeping the author's spelling of the drug and route."""
    written_drug, _, _, written_route, _, written_duration = match.groups()
    route = written_route if _same_route(written_route, order.get("route")) else order.get("route")
    duration = f", {order.get('duration')}" if written_duration and order.get("duration") else written_duration or ""
    return (f"{written_drug} {_as_written(order.get('dosage'))} {order.get('dosage_unit')} "
            f"{route} {order.get('frequency')}{duration}")


def align_plan_frequency(text: str, context: NoteContext) -> str:
    """Make the written plan agree with the corrected order for a dose given once.

    The plan sentence was rendered from the order's frequency column, which used to carry a
    daily schedule for drugs given once. With the order corrected, the sentence would read
    "once only, single dose"; it should simply say the dose is given once.

    Args:
        text: One note field.
        context: The note's patient and encounter.

    Returns:
        The field with its plan lines reading as one-off doses.
    """
    for pattern, replacement in PLAN_FREQUENCY_PHRASES:
        text = pattern.sub(replacement, text)
    return text


CORRECTORS: Tuple[Tuple[str, Callable[[str, NoteContext], str]], ...] = (
    ("a plan line that no longer stated its own order", align_plan_orders),
    ("a plan line whose schedule contradicted a dose given once", align_plan_frequency),
    ("a duration that read its time reference twice", restate_duration),
    ("a companion from one chat copied through the record", drop_companion_clause),
    ("a symptom the patient's own body cannot produce", strike_impossible_symptoms),
    ("a conditional left unresolved for a patient the record shows was pregnant", resolve_pregnancy_branch),
    ("an exposure the patient's own work could not have given them", reconcile_exposure),
    ("a background of conditions the patient does not have", restate_background),
)


def correct_note(event: Dict[str, Any], patient: Dict[str, Any], tally: Counter) -> bool:
    """Apply every corrector to one encounter's note.

    Args:
        event: The EMR event, updated in place.
        patient: The patient the note belongs to.
        tally: Counter of what changed, updated in place.

    Returns:
        Whether anything changed.
    """
    note = ((event.get("note") or {}).get("note")) or {}
    context = NoteContext(patient, event)
    changed = False
    for field, text in list(note.items()):
        if not isinstance(text, str) or not text:
            continue
        rewritten = text
        for reason, corrector in CORRECTORS:
            after = corrector(rewritten, context)
            if after != rewritten:
                tally[reason] += 1
                rewritten = after
        if rewritten != text:
            note[field] = _tidied(rewritten)
            changed = True
    return changed


def _tidied(text: str) -> str:
    """Close the gaps a removed clause leaves behind."""
    return re.sub(r"\s{2,}", " ", text).replace(" ,", ",").strip()


def fix_cohort(name: str, dry_run: bool) -> Counter:
    """Correct one cohort's notes.

    Args:
        name: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_path, emr_path = COHORT_FILES[name]
    patients = {entry["mrn_no"]: entry for entry in json.loads(patient_path.read_text(encoding="utf-8"))}
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for mrn, events in emr.items():
        patient = patients.get(mrn)
        if patient is None:
            continue
        for event in events:
            correct_note(event, patient, tally)
    if not dry_run:
        emr_path.write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    return tally


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=["train", "eval", "both"], default="both")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for name in (["train", "eval"] if arguments.cohort == "both" else [arguments.cohort]):
        tally = fix_cohort(name, arguments.dry_run)
        print(f"{name}: {sum(tally.values())} note fields corrected")
        for reason, count in tally.most_common():
            print(f"  {count:>5}  {reason}")


if __name__ == "__main__":
    main()
