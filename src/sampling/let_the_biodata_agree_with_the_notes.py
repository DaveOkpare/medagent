"""
Makes a patient's biodata say what their own notes say about them.

Two fields deny something the record describes in detail.

Thirty-two women are filed as not currently pregnant while a note of theirs reports a viable
intra-uterine gestation with a fetal pole and a heartbeat, or an antenatal visit at a stated number
of weeks. Where that note is recent enough for the pregnancy still to be running, the field follows
it; where it is older than a pregnancy lasts, the record is describing a pregnancy that has since
ended and the field already says so.

Fourteen patients have a residual limb and a prosthesis described at a visit -- stump care, a
below-knee residual limb, difficulty using a prosthetic arm -- and no amputation anywhere on their
problem list. The limb is gone either way; it is the list that is incomplete, and the side and level
the note gives are what goes on it.

And a problem list that leaves off what the visits diagnose. Three records are admitted with a
diabetic ketoacidosis or a large-territory ischaemic stroke and carry an empty list; a ketoacidosis
is an episode of a diabetes and a stroke leaves a patient post-stroke, and both are what a list is
for. Two more name a sequela whose cause is nowhere: a post-tuberculosis lung disease in a record
that never had tuberculosis, and a prosthetic-related residual limb pain in one that never had an
amputation. The patient plainly had both -- at another hospital, which is ordinary -- so the list
says so.

Usage:
    python src/sampling/let_the_biodata_agree_with_the_notes.py [--dry-run]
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
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# A clause that denies what follows it rather than recording it.
DENIED = re.compile(r"\b(?:denies|denied|deny|no|without|negative for|nil|not|nor)\b", re.I)

# What the record says when the patient is pregnant now, and what the field should then read.
A_PREGNANCY_UNDER_WAY = re.compile(r"\b\d+\s*weeks.{0,14}gestation|\bantenatal\b|intra-?uterine gestation|"
                                   r"\bgravid\b|fetal (?:pole|heart)", re.I)
FILED_AS_NOT_PREGNANT = re.compile(r"not currently pregnant", re.I)
PREGNANT_NOW = "Currently pregnant"
# And what it should read once the pregnancy has ended, by whether the record has her feeding.
# Five records filed a woman as pregnant while every visit she has is for postpartum depression,
# because this only ever read the field forward: a record that understated a pregnancy was
# corrected and a record that had already delivered was not.
FILED_AS_PREGNANT = re.compile(r"\bcurrently pregnant\b", re.I)
BREASTFEEDING_NOW = "Currently breastfeeding (post-delivery)"
A_PREGNANCY_BEHIND_HER = "History of prior pregnancy (not currently pregnant or breastfeeding)"
SHE_IS_FEEDING = re.compile(r"breastfeed|lactat|nursing her (?:baby|infant)|expressed (?:breast )?milk",
                            re.I)
# A pregnancy lasts about this long, so a note older than this describes one that has since ended.
A_PREGNANCY_RUNS_FOR_DAYS = 280.0
# What the coding says when the pregnancy has ended, which it does whatever the antenatal notes say.
A_DELIVERY_HAPPENED = re.compile(r"\bdeliver|live ?birth|stillbirth|caesarean|normal labour|"
                                 r"second stage|puerper|postpartum", re.I)

# What the record says when a limb has been amputated, and what goes on the problem list.
A_LIMB_IS_GONE = re.compile(r"prosthe(?:sis|tic)\s*(?:limb|leg|arm|foot|hand)|\bamputee\b|"
                            r"residual limb|stump (?:care|sock|oedema|edema)", re.I)
ALREADY_LISTED = re.compile(r"amputat", re.I)
A_LEVEL = re.compile(r"\b(below[\s‐-―-]?knee|above[\s‐-―-]?knee|below[\s‐-―-]?elbow|"
                     r"above[\s‐-―-]?elbow|trans[\s-]?tibial|trans[\s-]?femoral|digit|toe|finger)\b", re.I)
A_SIDE = re.compile(r"\b(left|right)\b", re.I)
AN_AMPUTATION = "{level} amputation{side}"
A_LIMB_WITHOUT_A_LEVEL = "Limb amputation"

# The diseases a problem list carries, each recognised however a visit words it, and the name the
# list gives it. These are the families a record is read by, held here rather than imported: the
# viewer keeps its own copy and checks this pass's work against it independently.
A_LASTING_DISEASE = (
    ("HIV infection", re.compile(r"\bhiv\b|human immunodeficiency", re.I)),
    ("Diabetes mellitus", re.compile(r"diabet|\bDKA\b|hyperosmolar", re.I)),
    ("Hypertension", re.compile(r"(?<!pulmonary )(?<!portal )(?<!intracranial )"
                                r"(?<!gestational )hyperten", re.I)),
    ("Chronic kidney disease", re.compile(r"chronic kidney|\bckd\b|end.stage (?:renal|kidney)|"
                                          r"dialysis", re.I)),
    ("Chronic heart failure", re.compile(r"heart failure|cardiomyopathy", re.I)),
    ("Epilepsy", re.compile(r"epilep", re.I)),
    ("Asthma", re.compile(r"\basthma", re.I)),
    ("Chronic post-stroke care", re.compile(r"(?<!heat )(?<!mini-)(?<!mini)stroke|"
                                            r"cerebral infarction", re.I)),
    ("Chronic Liver Disease / Cirrhosis", re.compile(r"cirrhosis|chronic hepatitis b|"
                                                     r"chronic liver", re.I)),
    ("Sickle Cell Disease", re.compile(r"sickle cell (?:disease|anaemia|anemia|crisis)|\bhbss\b", re.I)),
    ("COPD", re.compile(r"\bcopd\b|chronic obstructive", re.I)),
    ("Albinism", re.compile(r"albinism", re.I)),
    ("Paraplegia from spinal cord injury", re.compile(r"parapleg|quadripleg|tetrapleg|"
                                                      r"spinal cord injury", re.I)),
)

# A finding that is the lasting mark of something earlier, what the record would have to say for
# that earlier thing to be on file, and what the list carries when it is not.
A_SEQUELA_OF_SOMETHING = (
    (re.compile(r"post-tuberculosis|post-tb\b", re.I),
     re.compile(r"(?<!post-)tuberculosis|(?<!post-)\btb\b", re.I),
     "Previous pulmonary tuberculosis, treated"),
    (re.compile(r"post-polio", re.I),
     re.compile(r"poliomyelitis|acute flaccid paralysis|\bpolio\b(?!.*vaccin)", re.I),
     "Previous poliomyelitis"),
    (re.compile(r"amput|prosthe", re.I),
     re.compile(r"amputation (?:performed|surgery)|traumatic amputation|gangrene|diabet|"
                r"peripheral arter|crush|landmine|blast", re.I),
     "Traumatic amputation"),
    (re.compile(r"post-stroke|after (?:ischaemic )?stroke|late effect of .*stroke", re.I),
     re.compile(r"(?<!post-)stroke(?! rehab)|cerebral infarction|cerebrovascular accident", re.I),
     "Chronic post-stroke care"),
)


def _sections(encounter: Dict[str, Any]) -> List[str]:
    """The written note's sections, which is where the record describes the patient in prose."""
    return [str(value) for value in ((encounter.get("note") or {}).get("note") or {}).values()
            if isinstance(value, str)]


def stated(text: str, phrase: re.Pattern) -> Optional[re.Match]:
    """The first place a phrase is stated in its own sentence rather than listed among denials.

    Args:
        text: One note section.
        phrase: What to look for.

    Returns:
        The match, or `None` where every mention is a denial.
    """
    for found in phrase.finditer(text):
        sentence = text.rfind(".", 0, found.start()) + 1
        if not DENIED.search(text[sentence:found.start()]):
            return found
    return None


def _days_of(encounter: Dict[str, Any]) -> Optional[float]:
    """How many days ago a visit happened."""
    return parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or ""))


def the_pregnancy_still_running(encounters: List[Dict[str, Any]]) -> bool:
    """Whether a note describes a pregnancy recent enough to still be under way.

    Args:
        encounters: The patient's whole record.

    Returns:
        Whether the patient is pregnant now.
    """
    delivered = [days for encounter in encounters
                 if (days := _days_of(encounter)) is not None
                 and A_DELIVERY_HAPPENED.search(_diagnoses_of(encounter))]
    for encounter in encounters:
        days = _days_of(encounter)
        if days is None or days > A_PREGNANCY_RUNS_FOR_DAYS:
            continue
        # A pregnancy the record then delivers has ended, however recent the antenatal note is.
        if any(born <= days for born in delivered):
            continue
        if any(stated(section, A_PREGNANCY_UNDER_WAY) for section in _sections(encounter)):
            return True
    return False


def the_pregnancy_already_over(encounters: List[Dict[str, Any]]) -> Optional[str]:
    """What the field should read where the record has the pregnancy behind her.

    Args:
        encounters: The patient's whole record.

    Returns:
        The status the record supports, or `None` where it does not put a pregnancy behind her.
    """
    if the_pregnancy_still_running(encounters):
        return None
    if not any(A_DELIVERY_HAPPENED.search(_diagnoses_of(encounter))
               or any(stated(section, A_DELIVERY_HAPPENED) for section in _sections(encounter))
               for encounter in encounters):
        return None
    feeding = any(stated(section, SHE_IS_FEEDING)
                  for encounter in encounters for section in _sections(encounter))
    return BREASTFEEDING_NOW if feeding else A_PREGNANCY_BEHIND_HER


def the_amputation_described(encounters: List[Dict[str, Any]]) -> Optional[str]:
    """The amputation a note describes, named as a problem list names one.

    Every mention across the record is read, not the first: one visit says "residual limb" and
    another says "left below-knee residual limb", and the second is the one worth listing.

    Args:
        encounters: The patient's whole record.

    Returns:
        The diagnosis to add, or `None` where no note describes a missing limb.
    """
    named = []
    for encounter in encounters:
        for section in _sections(encounter) + [_diagnoses_of(encounter)]:
            for found in A_LIMB_IS_GONE.finditer(section):
                around = section[max(0, found.start() - 90):found.end() + 90]
                level = _the_most_specific_level(around)
                if level is None:
                    continue
                side = A_SIDE.search(around)
                named.append(AN_AMPUTATION.format(
                    level=level.group(1).strip().capitalize(),
                    side=f", {side.group(1).lower()}" if side else ""))
    if named:
        return max(named, key=len)
    return A_LIMB_WITHOUT_A_LEVEL if _a_limb_is_described(encounters) else None


def _a_limb_is_described(encounters: List[Dict[str, Any]]) -> bool:
    """Whether any note describes a missing limb at all."""
    return any(A_LIMB_IS_GONE.search(section) for encounter in encounters
               for section in _sections(encounter) + [_diagnoses_of(encounter)])


def _the_most_specific_level(around: str) -> Optional[re.Match]:
    """The level a passage names, preferring the one that says most.

    A note reading "right residual limb and difficulty using her prosthetic arm" names both a limb
    and an arm, and an arm amputation is the more useful entry.
    """
    found = list(A_LEVEL.finditer(around))
    return max(found, key=lambda item: len(item.group(1))) if found else None


def diseases_the_record_diagnoses(patient: Dict[str, Any],
                                  encounters: List[Dict[str, Any]]) -> List[str]:
    """The lasting diseases this record's visits diagnose and its problem list leaves off.

    Args:
        patient: The patient, read for the list they carry.
        encounters: Their whole record.

    Returns:
        The names to add.
    """
    diagnosed = " | ".join(_diagnoses_of(encounter) for encounter in encounters)
    listed = " | ".join(str(item) for item in patient.get("medical_conditions") or [])
    return [name for name, pattern in A_LASTING_DISEASE
            if pattern.search(diagnosed) and not pattern.search(listed)]


def causes_the_record_implies(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
                              record: Dict[str, Any]) -> List[str]:
    """What a sequela in this record says the patient had, where nothing else on file says it.

    The conversations count as the record. A patient whose only mention of a post-tuberculosis lung
    disease is a chat about it has still had tuberculosis, and the list is where that goes.

    Args:
        patient: The patient, read for the list they carry.
        encounters: Their visits.
        record: Their conversations.

    Returns:
        The names to add.
    """
    # The sequela may be mentioned anywhere, including a conversation. Its cause has to have been
    # diagnosed, so that is looked for in the diagnoses and the conversations' own subjects rather
    # than in the prose: a note listing tuberculosis among the things it is not is not a diagnosis
    # of tuberculosis.
    spoken = " | ".join(_everything_said(encounters) + _everything_asked(record))
    diagnosed = " | ".join([_diagnoses_of(encounter) for encounter in encounters]
                           + _everything_asked(record))
    listed = " | ".join(str(item) for item in patient.get("medical_conditions") or [])
    found = []
    for sequela, cause, name in A_SEQUELA_OF_SOMETHING:
        if sequela.search(spoken) and not cause.search(diagnosed + " | " + listed):
            found.append(name)
    return found


def _everything_asked(record: Dict[str, Any]) -> List[str]:
    """Every illness the patient's conversations are about."""
    return [str(segment.get("specific_condition_name") or "")
            for session in record.get("sessions") or []
            for segment in session.get("segments") or []]


def _diagnoses_of(encounter: Dict[str, Any]) -> str:
    """Everything one visit was coded for."""
    return " | ".join(item.get("name") or ""
                      for item in (encounter.get("metadata") or {}).get("diagnoses") or [])


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
            record: Dict[str, Any] = None) -> Dict[str, int]:
    """Make one patient's biodata agree with their own notes, in place.

    Args:
        patient: The patient, corrected in place.
        encounters: Their visits.
        record: Their conversations, which are part of the record a sequela's cause may sit in.

    Returns:
        How many fields were corrected, by kind.
    """
    counts = {"pregnancies recorded": 0, "amputations listed": 0, "diseases listed": 0}
    filed = str(patient.get("pregnancy_status") or "")
    if FILED_AS_NOT_PREGNANT.search(filed) and the_pregnancy_still_running(encounters):
        patient["pregnancy_status"] = PREGNANT_NOW
        counts["pregnancies recorded"] = 1
    elif FILED_AS_PREGNANT.search(filed) and not FILED_AS_NOT_PREGNANT.search(filed):
        if (instead := the_pregnancy_already_over(encounters)) is not None:
            patient["pregnancy_status"] = instead
            counts["pregnancies recorded"] = 1
    listed = patient.get("medical_conditions") or []
    if not any(ALREADY_LISTED.search(str(item)) for item in listed) \
            and not ALREADY_LISTED.search(" ".join(_everything_said(encounters))):
        amputation = the_amputation_described(encounters)
        if amputation is not None:
            patient["medical_conditions"] = list(listed) + [amputation]
            counts["amputations listed"] = 1
    wanted = (diseases_the_record_diagnoses(patient, encounters)
              + causes_the_record_implies(patient, encounters, record or {}))
    if wanted:
        carried = list(patient.get("medical_conditions") or [])
        # Counted by what was added rather than by what was wanted: a name already on the list is
        # not a correction, and counting it reported the same disease on every run for ever.
        added = [name for name in wanted if name not in carried]
        if added:
            patient["medical_conditions"] = carried + added
            counts["diseases listed"] = len(added)
    return counts


def _everything_said(encounters: List[Dict[str, Any]]) -> List[str]:
    """Every word the record holds, for asking whether it already says something."""
    spoken = []
    for encounter in encounters:
        spoken += _sections(encounter)
        spoken += [item.get("name") or ""
                   for item in (encounter.get("metadata") or {}).get("diagnoses") or []]
    return spoken


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's biodata."""
    patients_file, emr_file, seeds_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    totals: Dict[str, int] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        for what, many in settled(patient, emr.get(mrn) or [], seeds.get(mrn) or {}).items():
            totals[what] = totals.get(what, 0) + many
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
    return totals


def main() -> None:
    """Make every patient's biodata say what their own notes say."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
