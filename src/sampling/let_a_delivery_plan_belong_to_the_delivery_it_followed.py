"""Let a delivery plan belong to the delivery it followed.

Hashing every note body of four hundred characters or more found one group of 22,336 shared by more
than one patient: an eclampsia delivery plan, identical in three records. (It is shared by none of
them now. `let_a_ward_note_be_written_in_the_wards_own_shape` has since rewritten all three as
discharge summaries, which distributes that plan across a course narrative naming each patient's
own figures and a post-discharge plan of under four hundred characters.) Sharing a protocol
is not a fault -- magnesium sulphate for twenty-four hours after the last fit, hourly reflexes,
four-hourly observations and a six-week postnatal review are the same care whoever receives them --
and each of the three notes names its own mode of delivery, its own infant, weight, Apgars and
blood loss, and says "the perineum" or "the abdominal wound" accordingly.

One sentence of the shared plan does not travel. "Oxytocin 10 IU was given with the anterior
shoulder" describes a manoeuvre of vaginal birth: the anterior shoulder is delivered, and the
oxytocin goes in as it is. There is no anterior shoulder in a caesarean section. Nine records carry
the sentence, five after a vaginal delivery, where it is right, and four after an emergency
caesarean, where it is not. Each of those four says "emergency caesarean section" in its own
subjective and again in its own assessment, so the sentence is the single outlier in its own note,
and it takes the plain statement a caesarean record can make instead.

Nothing else of either delivery's vocabulary has crossed over. No vaginal delivery's note mentions
a uterine incision, a lower segment or an abdominal wound, and no caesarean's mentions a perineal
tear, an episiotomy or a second stage of labour.

Usage:
    python src/sampling/let_a_delivery_plan_belong_to_the_delivery_it_followed.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# Where a SOAP note keeps the sentence. Four of these nine visits have since been rewritten as
# discharge summaries by `let_a_ward_note_be_written_in_the_wards_own_shape`, which puts it in the
# hospital course instead, so the sentence is looked for in whichever part of the note holds it.
WHERE_THE_PLAN_IS = "plan"
AS_A_SHOULDER_IS_DELIVERED = "Oxytocin 10 IU was given with the anterior shoulder."
AS_A_CAESAREAN_DELIVERS = "Oxytocin 10 IU was given at delivery of the baby."


class AtTheDelivery(NamedTuple):
    """One caesarean whose plan was written for a vaginal birth."""

    mrn: str
    at: int


AS_THE_PLAN_FOLLOWS_THE_DELIVERY: Dict[str, Tuple[AtTheDelivery, ...]] = {
    "train": (AtTheDelivery("PT000348", 19), AtTheDelivery("PT000450", 8),
              AtTheDelivery("PT000981", 1)),
    "eval": (AtTheDelivery("EV000314", 2),),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def it_was_a_caesarean(event: Dict[str, Any]) -> bool:
    """Whether a visit's own diagnoses say the baby was delivered by caesarean section."""
    named = " ".join(diagnosis.get("name") or ""
                     for diagnosis in (event.get("metadata") or {}).get("diagnoses") or []).lower()
    return "caesarean" in named or "cesarean" in named


def followed(event: Dict[str, Any]) -> bool:
    """Say when the oxytocin went in the way a caesarean record can say it, in place.

    Args:
        event: The visit whose note is rewritten in place.

    Returns:
        Whether the note was written, which is `False` once it already reads the new sentence.

    Raises:
        ValueError: If the visit is not a caesarean, or no part of its note says either sentence.
    """
    if not it_was_a_caesarean(event):
        msg = (f"visit {(event.get('metadata') or {}).get('event_index')} is not a caesarean, "
               "so its anterior shoulder is its own")
        raise ValueError(msg)
    note = (event.get("note") or {}).get("note") or {}
    held = {field: body for field, body in note.items() if isinstance(body, str)}
    if any(AS_A_CAESAREAN_DELIVERS in body for body in held.values()):
        return False
    where = next((field for field, body in held.items()
                  if AS_A_SHOULDER_IS_DELIVERED in body), None)
    if where is None:
        msg = "no part of the note says the oxytocin went in with the anterior shoulder"
        raise ValueError(msg)
    note[where] = held[where].replace(AS_A_SHOULDER_IS_DELIVERED, AS_A_CAESAREAN_DELIVERS)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give one cohort's caesarean plans a sentence their own delivery can hold.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    written = 0
    for row in AS_THE_PLAN_FOLLOWS_THE_DELIVERY[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += followed(event)
    if written and not dry_run:
        write(path, chart)
    return {"a caesarean plan delivering an anterior shoulder": written} if written else {}


def main() -> None:
    """Let every delivery plan belong to the delivery it followed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
