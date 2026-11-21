"""Let the assistant's market be one its patient's nationality fits.

An assistant identity names a `primary_market` ("Kenya", "Horn of Africa", "Pan-African") and says it in the
last sentence of its mission ("serving communities throughout South Africa"). The train cohort draws an
identity from the pool whose market `data.nationality_market_fit` allows for the patient's nationality, so
all 1,531 of its pairs fit, and over a nationality's acceptable markets it draws in proportion to the pool
(every market's observed count is within 15 per cent of the pool-proportional count, bar the Sahel). The
evaluation cohort was built by a sampler that did not: 258 of its 495 patients (52 per cent) hold a market
that does not fit them. EV000002 and EV000003 are Rwandans whose assistant serves "communities throughout
South Africa"; "Lusophone Africa" is given to 46 patients, none of them Lusophone, and the fit table names
no nationality it fits. 275 of the 495 (market, nationality) pairs never occur in train.

The pass redraws the market of each mismatched evaluation patient from the markets their nationality
allows, in proportion to how many identities of the pool carry each (train's own coupling), keyed by the
record number so a second run draws the same. The sentence of the mission that names the market follows;
the assistant's name, company, tagline, tone, focus and founding type are kept. A fitting identity is left
alone. The evaluation pilot's copy follows where it holds the same identity.

Usage:
    python src/sampling/let_the_assistant_market_fit_the_patient_nationality.py [--dry-run]
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from data.assistant_identities_store import load_assistant_identities
from data.corpus_files import read, write
from data.nationality_market_fit import acceptable_markets_for, market_fits_nationality

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("session_seeds.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "patient_eval.json")}
PILOT_EXTRACT = "eval_pilot_40_sessions.json"


def identities_by_market() -> Counter:
    """How many identities of the pool carry each market.

    Returns:
        The count by market, which is the weight a market is drawn with.
    """
    return Counter(identity["primary_market"] for identity in load_assistant_identities())


def the_market_drawn_for(patient: Dict[str, Any], pool: Counter) -> str:
    """The market a patient's assistant serves, drawn from those their nationality fits.

    Args:
        patient: The patient, whose record number keys the draw.
        pool: Identities per market, from `identities_by_market`.

    Returns:
        A market the fit table allows for the patient's nationality.

    Raises:
        ValueError: If no market the nationality fits is in the pool.
    """
    markets = sorted(market for market in acceptable_markets_for(patient["nationality"]) if pool[market])
    if not markets:
        msg = f"No assistant market fits nationality {patient['nationality']!r}"
        raise ValueError(msg)
    rng = random.Random(f"assistant market of {patient['mrn_no']}")
    return rng.choices(markets, weights=[pool[market] for market in markets], k=1)[0]


def identity_in_market(identity: Dict[str, Any], market: str) -> Dict[str, Any]:
    """An identity whose market, and the mission sentence that names it, are another market.

    Args:
        identity: The assistant identity as stored.
        market: The market to serve.

    Returns:
        A copy with `primary_market` and the one mention in `mission_description` changed.

    Raises:
        ValueError: If the mission does not name the identity's market exactly once.
    """
    was = identity["primary_market"]
    mission = identity["mission_description"]
    if mission.count(was) != 1:
        msg = f"{identity['identity_id']}'s mission names {was!r} {mission.count(was)} times, not once"
        raise ValueError(msg)
    return {**identity, "primary_market": market, "mission_description": mission.replace(was, market)}


def record_settled(record: Dict[str, Any], patient: Dict[str, Any], pool: Counter) -> int:
    """Give one patient an assistant whose market fits them, in place.

    Args:
        record: The patient's seed record.
        patient: The patient.
        pool: Identities per market.

    Returns:
        1 where the identity changed, else 0.
    """
    identity = record["assistant_identity"]
    if market_fits_nationality(identity["primary_market"], patient["nationality"]):
        return 0
    record["assistant_identity"] = identity_in_market(identity, the_market_drawn_for(patient, pool))
    return 1


def settle_cohort(cohort: str, dry_run: bool) -> int:
    """Settle the assistant markets of one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        How many identities changed.
    """
    seeds_file, patients_file = COHORT_FILES[cohort]
    seeds = read(DATA_DIR / seeds_file)
    people = {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}
    pool = identities_by_market()
    changed = sum(record_settled(record, people[mrn], pool) for mrn, record in seeds.items())
    if changed and not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return changed


def settle_pilot(dry_run: bool) -> int:
    """Carry the settled identities into the evaluation pilot's copies.

    Args:
        dry_run: Report without writing.

    Returns:
        How many copies changed; a copy holding another identity than the cohort's is left alone.
    """
    seeds = read(DATA_DIR / COHORT_FILES["eval"][0])
    extract: List[Dict[str, Any]] = read(DATA_DIR / PILOT_EXTRACT)
    changed = 0
    for one in extract:
        settled = seeds[one["mrn_no"]]["assistant_identity"]
        copy = one["assistant_identity"]
        if copy["identity_id"] == settled["identity_id"] and copy != settled:
            one["assistant_identity"] = dict(settled)
            changed += 1
    if changed and not dry_run:
        write(DATA_DIR / PILOT_EXTRACT, extract)
    return changed


def main() -> None:
    """Let every assistant serve a market its patient's nationality fits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report = {cohort: settle_cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}
    report["pilot extract"] = settle_pilot(arguments.dry_run)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
