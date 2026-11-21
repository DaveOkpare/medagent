"""Let a persona carry no small slip the record contradicts.

Four small header faults, each too small for a pass of its own and each decided by the record.

- Retired at 32 to 45 with nothing to say why. Twelve patients are `Retired ...` before 46; six of them are
  the reason itself (a post-stroke disability, a heart failure with cirrhosis, an asthma that ends dock work, a
  type 2 diabetes) and are left. The other five train patients and one eval patient have no disability and
  no chronic condition: a retired bank manager of 34 (PT000998), a tailor of 32 (PT001173), farmers, a nurse
  and a bank teller of 44 and 45, and a food-stall owner of 32 (EV000402). The occupation takes the corpus's own
  form for a stated reason ("Retired fisherman, now unable to work due to ..."): `, took early retirement`. The
  word `Retired` stays first, so the patient's working life, which `presentation_axes.work_life_of` reads and
  the brief's two working-life clauses are drawn from, is the same (the pass refuses a change that moves it).
- A household of "Nuclear family, lives with spouse and children" beside Divorced (PT001463) or Widowed
  (PT001472, PT001514), the field the dispersals redraw on the copied personas. None has a chart and no brief
  quotes the household. A divorced woman who consults for herself becomes "Single-parent household, raising
  children alone"; the two widowed parents, whose adult children are the ones messaging, "Lives with adult
  children who help provide care".
- A health decision maker of "Spouse / Partner" for a 2-year-old (PT000744) and "Self" for a 4-year-old
  (PT001141); the 97 other children under ten, and every one of the 33 aged 12 to 14 bar two who consult for
  themselves, have "Parent or Family Elder". Both become that.
- Two briefs that say "that visit" about a visit the patient does not have (PT000664, PT000659, which have no
  chart and no link): the cultural-grounding block `inject_cultural_sessions` wrote for them quotes a dialysis
  plan and a venous-insufficiency plan beside a malaria question and a gum-disease question. The block, and the
  diet clause and the angle on "that visit" inside it, come out.

Usage:
    python src/sampling/let_a_persona_carry_no_small_slip.py [--dry-run]
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping

from data.corpus_files import read, write
from data.presentation_axes import work_life_of
from sampling.correct_each_record import correct_each_record

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SEEDS_FILE = "session_seeds.json"
A_PATIENT_IS_RETIRED_EARLY_BELOW = 46.0
TOOK_EARLY_RETIREMENT = ", took early retirement"
THE_HOUSEHOLD_A_RECORD_ALLOWS: Mapping[str, str] = {
    "PT001463": "Single-parent household, raising children alone",
    "PT001472": "Lives with adult children who help provide care",
    "PT001514": "Lives with adult children who help provide care",
}
THE_DECISION_MAKER_A_CHILD_HAS = "Parent or Family Elder"
A_CHILD_DECIDES_NOTHING_BELOW = 6.0
THE_DECISION_MAKERS_A_CHILD_CANNOT_HAVE = ("Self", "Spouse / Partner")
# Patients whose brief quotes a visit they do not have.
BRIEFS_QUOTING_A_VISIT_THEY_LACK = ("PT000664", "PT000659")
# The block runs to the sentence the length pass appends, or to the end; a space is kept before that sentence.
THE_CULTURAL_BLOCK = re.compile(r"\s*Cultural grounding for this segment:.*?(?=\s*Length and register:|$)", re.S)


def is_retired_with_no_reason(patient: Dict[str, Any]) -> bool:
    """Whether a young patient is retired and nothing in the record says why.

    Args:
        patient: The patient.

    Returns:
        `True` for a retiree under 46 with no disability, no chronic condition and no stated reason.
    """
    occupation = str(patient.get("occupation") or "")
    return (occupation.startswith("Retired") and float(patient.get("age") or 0.0) < A_PATIENT_IS_RETIRED_EARLY_BELOW
            and not patient.get("has_disability") and not patient.get("medical_conditions")
            and "early retirement" not in occupation and "unable to work" not in occupation)


def patient_settled(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Mend one patient's small header slips, in place.

    Args:
        patient: The patient, corrected in place.
        visits: The patient's visits; unused, here because the correction runner hands them over.

    Returns:
        What changed, by reason.

    Raises:
        ValueError: If a retirement reason would move the patient's working life.
    """
    done = {"retired early with a reason": 0, "household beside a marital status": 0, "child's decision maker": 0}
    social = patient["sociocultural"]
    if is_retired_with_no_reason(patient):
        settled = f"{patient['occupation']}{TOOK_EARLY_RETIREMENT}"
        if work_life_of(settled, float(patient["age"])) != work_life_of(patient["occupation"], float(patient["age"])):
            msg = f"{patient['mrn_no']}: {settled!r} would move the patient's working life"
            raise ValueError(msg)
        patient["occupation"] = settled
        done["retired early with a reason"] = 1
    household = THE_HOUSEHOLD_A_RECORD_ALLOWS.get(patient["mrn_no"])
    if household and social["household_structure"] != household:
        social["household_structure"] = household
        done["household beside a marital status"] = 1
    if (float(patient["age"]) < A_CHILD_DECIDES_NOTHING_BELOW
            and social["health_decision_maker"] in THE_DECISION_MAKERS_A_CHILD_CANNOT_HAVE):
        social["health_decision_maker"] = THE_DECISION_MAKER_A_CHILD_HAS
        done["child's decision maker"] = 1
    return {reason: count for reason, count in done.items() if count}


def briefs_settled(dry_run: bool) -> int:
    """Take the cultural-grounding block out of the briefs that quote a visit their patient lacks.

    Args:
        dry_run: Report without writing.

    Returns:
        How many briefs changed.
    """
    seeds = read(DATA_DIR / SEEDS_FILE)
    changed = 0
    for mrn in BRIEFS_QUOTING_A_VISIT_THEY_LACK:
        for sitting in seeds[mrn]["sessions"]:
            for segment in sitting["segments"]:
                settled = THE_CULTURAL_BLOCK.sub("", segment["details"])
                if settled != segment["details"]:
                    segment["details"] = settled
                    changed += 1
    if changed and not dry_run:
        write(DATA_DIR / SEEDS_FILE, seeds)
    return changed


def main() -> None:
    """Let every persona carry no small slip."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report = correct_each_record(patient_settled, arguments.dry_run)
    report["briefs"] = briefs_settled(arguments.dry_run)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
