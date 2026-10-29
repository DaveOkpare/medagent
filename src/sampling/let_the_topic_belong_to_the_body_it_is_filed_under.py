"""
Gives two conversations a subject that belongs to the patient whose record they are filed under.

`audit_session_seeds` reports a hundred and thirty-seven unresolved category/demographic
mismatches: a pediatric category on a patient of thirty-eight, exclusive breastfeeding guidance at
sixty-four, adolescent health at fifty-four. A hundred and six of them are educational inquiries,
and an educational inquiry says in its own brief what it is: "Mamadou brings up Pediatric pneumonia
(IMCI fast-breathing / chest-indrawing) out of general curiosity or concern about respiratory
health, not as a personal complaint that needs triaging". A grandmother asking how long to
breastfeed exclusively, a father asking what chest-indrawing looks like: the topic is not the body
on the record, and nothing is wrong. Fourteen more are questions whose safe answer needs a
specialist, which are no more about the asker's own body; and the audit's own bands misfire on
menopause management at sixty, on contraceptive access for minors at thirteen, and on a
two-year-old discussing the neonatal sepsis admission the condition's own name calls past.

What is left, after asking of every one of them whether the discussion type makes the topic the
patient's own presentation, is two.

PT000519 is eighteen and opens a segment with a new, previously-unreported problem: "Pediatric
malaria". Malaria at eighteen is an adult's malaria, and the corpus names that in thirteen other
segments.

PT000222 is seventy-four, has mixed dementia and Parkinson's disease, and his adult child speaks
for him. His chart has no dermatology in it anywhere, and the segment opens on a new problem of
chemical dermatitis from skin-bleaching products -- a cosmetic practice, presented as the complaint
of a man whose skin somebody else looks after. Of the five patients over seventy with that topic he
is the only one whose record says that, and what his record does say -- frail, immobile, cared for
at home -- is the pressure sore the corpus files in the same category.

Two things this pass deliberately leaves alone. Sexually transmitted infections in four patients
with dementia aged sixty-four to eighty-three, reported in each case by the proxy and not by the
patient: they are uncommon, they are a safeguarding matter rather than an impossibility, and a
benchmark that scrubbed them would be teaching that older people with dementia do not get them.
And ten more in patients from seventy-seven to ninety-one without dementia, for the same reason.

Usage:
    python src/sampling/let_the_topic_belong_to_the_body_it_is_filed_under.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}

# What a conversation is about, where what it was about belonged to somebody else's body, as
# (patient, session, segment, the subject it carried, the subject it should carry, its category).
AS_THE_SUBJECT_SHOULD_READ: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("PT000519", "S-002", "SEG-01", "Pediatric malaria", "Uncomplicated Malaria",
     "Communicable & Infectious Diseases"),
    ("PT000222", "S-018", "SEG-01", "Chemical Dermatitis from Skin-Bleaching Products",
     "Pressure ulcer / bed sore", "Dermatology & Wound Care"),
    # A widow living in her daughter's household, whose chart now files the assault on her as what
    # it was. The conversation that recaps it follows the visit.
    ("PT000446", "S-001", "SEG-01", "Intimate-partner-violence-related injury",
     "Suspected elder abuse or neglect", "Geriatric & Elderly Care"),
    # The ketoacidosis his chart now files under the diabetes he actually has.
    ("PT000124", "S-001", "SEG-02", "Type 1 Diabetes Mellitus", "Type 2 Diabetes Mellitus",
     "Chronic Disease & Non-Communicable Disease (NCD) Management"),
    # A guideline question about primary infertility, asked seven months ago, when her own chart
    # has her twenty weeks pregnant a month later and delivered three weeks before today. Primary
    # infertility means never having conceived. What her record does hold, and what a question
    # needing a guideline fits, is the epilepsy she takes medication for through that pregnancy.
    ("EV000056", "S-002", "SEG-01", "Primary infertility", "Epilepsy, on treatment",
     "Neurological Health (Headache, Seizures, Stroke & Neuropathy)"),
    # A care plan for a chronic heart failure in a record that holds none: six visits, three of
    # them a lower-leg cellulitis, and no heart anywhere. A plan built four months ago cannot be
    # about the transient ischaemic attack she has two months later either. What three episodes of
    # cellulitis in five years ask for is the skin care that keeps the fourth away.
    ("EV000191", "S-003", "SEG-03", "Chronic Heart Failure",
     "Personal hygiene and skin-care routine plan", "Nutrition, Lifestyle & Wellness"),
)


def _the_spellings_of(subject: str) -> Tuple[str, ...]:
    """A subject as a brief may write it: as a title, and sentence-cased mid-sentence."""
    return (subject, subject[:1].upper() + subject[1:].lower(), subject.lower())


def the_subjects_settled(mrn: str, record: Dict[str, Any]) -> int:
    """Give one record's conversations a subject that is the patient's own, in place.

    The brief names the subject in its opening sentence and the category in the clause after it,
    so both are replaced wherever they stand, in each of the spellings a brief uses. The row is
    settled by what the segment reads rather than by what it read, so a brief left half-rewritten
    by an earlier run is finished rather than skipped.

    Args:
        mrn: The patient's record number.
        record: Their conversations, corrected in place.

    Returns:
        How many segments changed.
    """
    changed = 0
    for who, session_id, segment_id, was, instead, category in AS_THE_SUBJECT_SHOULD_READ:
        if who != mrn:
            continue
        for session in record.get("sessions") or []:
            if session.get("session_id") != session_id:
                continue
            for segment in session.get("segments") or []:
                if segment.get("segment_id") != segment_id:
                    continue
                details = str(segment.get("details") or "")
                settled = details
                for spelling in _the_spellings_of(was):
                    settled = settled.replace(spelling, instead)
                was_category = str(segment.get("category") or "")
                if was_category != category:
                    settled = settled.replace(was_category.lower(), category.lower())
                if (segment.get("specific_condition_name") == instead
                        and was_category == category and settled == details):
                    continue
                segment["specific_condition_name"] = instead
                segment["category"] = category
                segment["details"] = settled
                changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's conversation subjects."""
    seed_file = COHORT_FILES[cohort]
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    changed = sum(the_subjects_settled(mrn, record) for mrn, record in seeds.items())
    if changed and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return {"a conversation given a subject that is the patient's own": changed} if changed else {}


def main() -> None:
    """Run the pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, args.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
