"""Stop nine records reporting an HIV-positive patient as HIV-negative.

Fifteen passages read an HIV test as negative inside a record that holds HIV. Two of them say so
in the same breath as the treatment that makes it impossible: "HIV rapid test is non-reactive,
consistent with his known antiretroviral regimen", and "End-stage HIV/AIDS -- patient remains on
palliative regimen; HIV rapid test today non-reactive". Antibody does not disappear on treatment;
what a suppressed patient has is a reactive serology and an undetectable viral load, both of which
their own charts already record.

Which half is wrong depends on when the record says the patient was diagnosed.

Seven records are established on antiretroviral therapy, or are being confirmed after a screen, and
their own lab panel for that very encounter reads Reactive. There the prose is wrong, and it is
rewritten to the reactive serology and the viral load the chart holds.

Two records are the other way round. PT000376's rapid test is filed Reactive at a shingles visit
thirteen months before the confirmatory test and the first antiretroviral prescription, and
PT000367's is filed Reactive six years before either -- in both, nobody acted on a positive result
for over a year, which no clinic does. Their notes read non-reactive, and their diagnosis is filed
later, so the lab panel is what is wrong: these were the negative screens that came before
seroconversion. PT000367 keeps the reactive screen at the chronic-cough visit that leads into his
tuberculosis admission and his antiretrovirals, so the record still shows how he came to be
diagnosed.

Run `let_the_header_state_the_result_the_chart_holds` after this pass, so the header highlights
follow the corrected panels.

Usage:
    python src/sampling/let_the_record_agree_on_the_hiv_result.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

_GAP = r"[\s  ]+"
_HYPHEN = r"[‐-―-]"

# Prose that reports a negative result the encounter's own panel contradicts, as
# (patient, event, field, written, instead).
AS_THE_RESULT_IS_WRITTEN: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("PT000294", 9, "objective",
     "HIV rapid test is non-reactive, consistent with his known antiretroviral regimen.",
     "HIV serology remains reactive, as it does on treatment, and his last viral load was "
     "suppressed on his antiretroviral regimen."),
    ("PT000298", 8, "hospital_course_narrative",
     "4. Prevention of co-infection - HIV rapid test negative on admission; HBV testing ordered.",
     "4. Prevention of further co-infection - HIV serology reactive on admission with the viral "
     "load suppressed on treatment; HBV testing ordered."),
    ("PT000298", 10, "hospital_course_narrative",
     "albumin 38 g/L; HIV test non-reactive.",
     "albumin 38 g/L; HIV serology reactive, as on every previous test."),
    ("PT000298", 10, "hospital_course_narrative",
     "patient remains on palliative regimen; HIV rapid test today non-reactive, no change in "
     "management.",
     "patient remains on palliative regimen; HIV serology reactive today as before, no change in "
     "management."),
    ("PT000153", 4, "assessment",
     "3. HIV infection - rapid test non-reactive (baseline test pending confirmatory testing "
     "given risk factors).",
     "3. HIV infection - rapid test reactive, with confirmatory testing pending."),
    ("PT000233", 3, "hospital_course_narrative",
     "HIV rapid test remained non-reactive.",
     "HIV serology remained reactive, with her viral load suppressed on treatment."),
    ("PT000233", 5, "hospital_course_narrative",
     "an HIV rapid test was non-reactive.",
     "an HIV rapid test was reactive, as it is on treatment."),
    ("EV000107", 7, "objective",
     "An HIV rapid test is non-reactive.",
     "An HIV rapid test is reactive, as it remains on treatment."),
    ("EV000201", 1, "assessment",
     "HIV status confirmed non-reactive on rapid test.",
     "HIV status confirmed on rapid test, with an undetectable viral load on treatment."),
    ("EV000216", 17, "hospital_course_narrative",
     "potassium 4.3 mmol/L and a non-reactive HIV test.",
     "potassium 4.3 mmol/L and a reactive HIV test with an undetectable viral load."),
)

# Screens filed as reactive more than a year before anyone acted on them, as
# (patient, event, panel, instead).
AS_THE_SCREEN_CAME_BACK: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000376", 6, "HIV Rapid Test", "Non-reactive"),
    ("PT000367", 1, "HIV Rapid Test", "Non-reactive"),
    ("PT000367", 4, "HIV Rapid Test", "Non-reactive"),
    ("PT000367", 9, "HIV Rapid Test", "Non-reactive"),
    ("PT000367", 12, "HIV Rapid Test", "Non-reactive"),
)


def however_it_is_written(phrase: str) -> re.Pattern:
    """A pattern matching `phrase` whatever spaces and hyphens the stored text used.

    Args:
        phrase: The sentence to match, written with ASCII punctuation.

    Returns:
        The compiled pattern.
    """
    words = [re.sub(r"\\?-", _HYPHEN, re.escape(word)) for word in phrase.split()]
    return re.compile(_GAP.join(words))


def _the_event(events: Any, event_index: int) -> Dict[str, Any]:
    """The event at this index, or an empty event where the record has none."""
    if not events or not 1 <= event_index <= len(events):
        return {}
    return events[event_index - 1]


def the_prose_corrected(emr: Dict[str, Any], tally: Counter) -> int:
    """Rewrite every passage reporting a result the chart contradicts.

    Args:
        emr: One cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for mrn, event_index, field, written, instead in AS_THE_RESULT_IS_WRITTEN:
        note = (_the_event(emr.get(mrn), event_index).get("note") or {}).get("note") or {}
        text = note.get(field)
        if not isinstance(text, str):
            continue
        settled = however_it_is_written(written).sub(instead.replace("\\", "\\\\"), text)
        if settled != text:
            note[field] = settled
            tally["a note reporting an HIV-positive patient as negative"] += 1
            changed += 1
    return changed


def the_screens_corrected(emr: Dict[str, Any], tally: Counter) -> int:
    """Put each unacted-on reactive screen back to the negative result it must have been.

    Args:
        emr: One cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many panels changed.
    """
    changed = 0
    for mrn, event_index, panel_name, instead in AS_THE_SCREEN_CAME_BACK:
        for panel in _the_event(emr.get(mrn), event_index).get("lab_results") or ():
            if (panel.get("panel_name") or "").strip() != panel_name:
                continue
            for metric in panel.get("metrics") or ():
                if metric.get("observed_value") != instead:
                    metric["observed_value"] = instead
                    tally["a reactive screen nobody acted on for a year"] += 1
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
    emr = json.loads(path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    changed = the_prose_corrected(emr, tally) + the_screens_corrected(emr, tally)
    if changed and not dry_run:
        write(path, emr)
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
