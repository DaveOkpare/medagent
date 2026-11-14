"""Let a stay's pulse fall as the pressure it is compensating for comes back.

69 charts that open in shock hold a pulse series that is not a trajectory. 67 carry a cliff --
a fall of twenty-five beats or more between two consecutive rounds, and EV000209's drops
forty-seven in fifteen minutes -- and 2 run a compensating pulse upward while the pressure is
being restored. The cliffs are this corpus's own doing: raising the arrival pulse to the
figure its pressure asks for left the rounds after it reading the old template, so each chart
now begins with one true observation and continues with the series it used to have.

The remaining 193 charts that open in shock are already trajectories and are left alone, as
are the 979 whose pressure never recovers.

Every round's pulse is recomputed from figures the chart already holds, not imputed. The
arrival pulse is the measurement, the chart's own pressure at each round is the position, and
the end is where the corpus's own recovered stays finish: of 259 stays that opened in shock
and ended above 110 systolic, the median closing pulse is 70 and only 13 end at or above 100,
so a stay whose own final pulse is still compensating closes at 70 instead. The pressure
series is not smooth -- PT000576 dips overnight on day 2, with its pressure, breathing and
warning score all falling together -- and because the pulse is placed by that pressure it
inherits the same shape, rising again where the patient genuinely deteriorates -- but only
where it genuinely does: a pressure within ten of the best the stay has reached is the wobble
of a recovered patient, and answering to it swung EV000209 between 70 and 79 four times. No
round goes below the stay's own lowest charted pulse either, because a child rests faster than
an adult and two rebuilt rounds had dropped under the floor a six-to-twelve-year-old rests at.
Each round's
warning score answers to its pulse, so it moves by the band the pulse has crossed; recomputing
the aggregate instead would flatten exactly the hand-written shape this is preserving.

A measurement this pass does not make: 71 charts read as running the pulse up while the
pressure recovered, and only these 2 survive reading them. Most were a normal pressure
drifting upward, which is no recovery at all, and PT000088's myxoedema coma is the opposite
of a fault -- a pulse of 55 rising to 72 is what thyroxine does.
"""

import re
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

from data import corpus_files
from data.corpus_files import read
from sampling.warning_score import moved_by, what_a_pulse_scores

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
A_SYSTOLIC = re.compile(r"^\s*(\d{2,3})\s*/")
# Where the corpus's own 259 recovered stays finish.
A_RECOVERED_PULSE = 70
# A closing pulse at or above this is still compensating, so it is not where a stay ends.
STILL_COMPENSATING = 100
# A pressure that has slipped this far below the best the stay has reached is a deterioration
# the pulse should answer; anything less is the reading-to-reading wobble of a recovered
# patient, which should not swing the pulse at all.
WHAT_A_DETERIORATION_READS_MMHG = 10


class AsATrajectoryIsSettled(NamedTuple):
    """One stay whose pulse series is rebuilt against its own pressure."""

    mrn: str
    at: int


AS_A_TRAJECTORY_IS_SETTLED: Dict[str, Tuple[AsATrajectoryIsSettled, ...]] = {
    "train": (
        AsATrajectoryIsSettled("PT000006", 26),  # 14 rounds, a cliff of 40
        AsATrajectoryIsSettled("PT000013", 26),  # 18 rounds, a cliff of 37
        AsATrajectoryIsSettled("PT000031", 24),  # 22 rounds, a cliff of 28
        AsATrajectoryIsSettled("PT000056", 26),  # 18 rounds, a cliff of 37
        AsATrajectoryIsSettled("PT000089", 6),  # 18 rounds, a cliff of 34
        AsATrajectoryIsSettled("PT000092", 13),  # 14 rounds, a cliff of 36
        AsATrajectoryIsSettled("PT000110", 4),  # 13 rounds, a cliff of 30
        AsATrajectoryIsSettled("PT000110", 8),  # 18 rounds, a cliff of 30
        AsATrajectoryIsSettled("PT000149", 14),  # 14 rounds, a cliff of 39
        AsATrajectoryIsSettled("PT000185", 5),  # 18 rounds, a cliff of 37
        AsATrajectoryIsSettled("PT000216", 8),  # 17 rounds, a cliff of 27
        AsATrajectoryIsSettled("PT000220", 15),  # 13 rounds, climbed out of shock
        AsATrajectoryIsSettled("PT000246", 15),  # 18 rounds, a cliff of 42
        AsATrajectoryIsSettled("PT000317", 6),  # 19 rounds, a cliff of 35
        AsATrajectoryIsSettled("PT000336", 8),  # 18 rounds, a cliff of 27
        AsATrajectoryIsSettled("PT000355", 3),  # 18 rounds, a cliff of 25
        AsATrajectoryIsSettled("PT000355", 7),  # 13 rounds, a cliff of 25
        AsATrajectoryIsSettled("PT000355", 13),  # 14 rounds, a cliff of 34
        AsATrajectoryIsSettled("PT000363", 17),  # 17 rounds, a cliff of 26
        AsATrajectoryIsSettled("PT000379", 9),  # 12 rounds, a cliff of 32
        AsATrajectoryIsSettled("PT000386", 9),  # 18 rounds, a cliff of 34
        AsATrajectoryIsSettled("PT000389", 17),  # 18 rounds, a cliff of 44
        AsATrajectoryIsSettled("PT000415", 2),  # 18 rounds, a cliff of 36
        AsATrajectoryIsSettled("PT000453", 15),  # 13 rounds, climbed out of shock
        AsATrajectoryIsSettled("PT000489", 13),  # 16 rounds, a cliff of 28
        AsATrajectoryIsSettled("PT000496", 12),  # 14 rounds, a cliff of 33
        AsATrajectoryIsSettled("PT000498", 3),  # 14 rounds, a cliff of 33
        AsATrajectoryIsSettled("PT000576", 1),  # 18 rounds, a cliff of 52
        AsATrajectoryIsSettled("PT000611", 1),  # 18 rounds, a cliff of 37
        AsATrajectoryIsSettled("PT000741", 1),  # 14 rounds, a cliff of 32
        AsATrajectoryIsSettled("PT000772", 1),  # 19 rounds, a cliff of 27
        AsATrajectoryIsSettled("PT000787", 1),  # 18 rounds, a cliff of 32
        AsATrajectoryIsSettled("PT000806", 1),  # 20 rounds, a cliff of 29
        AsATrajectoryIsSettled("PT000817", 2),  # 14 rounds, a cliff of 29
        AsATrajectoryIsSettled("PT000853", 1),  # 15 rounds, a cliff of 36
        AsATrajectoryIsSettled("PT000866", 1),  # 14 rounds, a cliff of 26
        AsATrajectoryIsSettled("PT000893", 2),  # 26 rounds, a cliff of 25
        AsATrajectoryIsSettled("PT000916", 2),  # 12 rounds, a cliff of 26
        AsATrajectoryIsSettled("PT000943", 1),  # 17 rounds, a cliff of 26
        AsATrajectoryIsSettled("PT000995", 1),  # 18 rounds, a cliff of 43
        AsATrajectoryIsSettled("PT001031", 1),  # 14 rounds, a cliff of 38
        AsATrajectoryIsSettled("PT001039", 1),  # 14 rounds, a cliff of 27
        AsATrajectoryIsSettled("PT001039", 2),  # 14 rounds, a cliff of 27
        AsATrajectoryIsSettled("PT001076", 1),  # 17 rounds, a cliff of 26
        AsATrajectoryIsSettled("PT001076", 2),  # 17 rounds, a cliff of 36
        AsATrajectoryIsSettled("PT001088", 1),  # 14 rounds, a cliff of 34
        AsATrajectoryIsSettled("PT001163", 1),  # 18 rounds, a cliff of 45
        AsATrajectoryIsSettled("PT001233", 2),  # 13 rounds, a cliff of 40
        AsATrajectoryIsSettled("PT001251", 1),  # 17 rounds, a cliff of 25
        AsATrajectoryIsSettled("PT001282", 1),  # 26 rounds, a cliff of 28
        AsATrajectoryIsSettled("PT001290", 1),  # 14 rounds, a cliff of 29
        AsATrajectoryIsSettled("PT001315", 1),  # 18 rounds, a cliff of 27
        AsATrajectoryIsSettled("PT001321", 1),  # 17 rounds, a cliff of 25
        AsATrajectoryIsSettled("PT001360", 1),  # 24 rounds, a cliff of 26
        AsATrajectoryIsSettled("PT001394", 1),  # 19 rounds, a cliff of 27
        AsATrajectoryIsSettled("PT001403", 1),  # 18 rounds, a cliff of 29
        AsATrajectoryIsSettled("PT001414", 1),  # 14 rounds, a cliff of 36
    ),
    "eval": (
        AsATrajectoryIsSettled("EV000010", 11),  # 18 rounds, a cliff of 43
        AsATrajectoryIsSettled("EV000019", 11),  # 18 rounds, a cliff of 43
        AsATrajectoryIsSettled("EV000028", 7),  # 24 rounds, a cliff of 26
        AsATrajectoryIsSettled("EV000090", 7),  # 18 rounds, a cliff of 44
        AsATrajectoryIsSettled("EV000168", 12),  # 18 rounds, a cliff of 36
        AsATrajectoryIsSettled("EV000209", 10),  # 17 rounds, a cliff of 47
        AsATrajectoryIsSettled("EV000218", 5),  # 24 rounds, a cliff of 30
        AsATrajectoryIsSettled("EV000223", 14),  # 17 rounds, a cliff of 33
        AsATrajectoryIsSettled("EV000325", 2),  # 18 rounds, a cliff of 32
        AsATrajectoryIsSettled("EV000462", 1),  # 14 rounds, a cliff of 25
        AsATrajectoryIsSettled("EV000472", 1),  # 18 rounds, a cliff of 26
        AsATrajectoryIsSettled("EV000473", 1),  # 18 rounds, a cliff of 41
    ),
}


def the_pressures_and_pulses(rounds: List[Dict[str, Any]]) -> List[Tuple[int, int, int]]:
    """Each round's systolic and pulse, with where it sits in the chart.

    Args:
        rounds: The visit's `observation_chart`.

    Returns:
        One `(systolic, pulse, index)` for every round that records both.
    """
    charted = []
    for where, taken in enumerate(rounds):
        vitals = taken.get("vitals") or {}
        pulse, pressure = vitals.get("PR"), vitals.get("BP")
        seen = A_SYSTOLIC.match(pressure) if isinstance(pressure, str) else None
        if isinstance(pulse, int) and seen:
            charted.append((int(seen.group(1)), pulse, where))
    return charted


def as_a_trajectory(charted: List[Tuple[int, int, int]]) -> Dict[int, int]:
    """The pulse each round should read, placed by that round's own pressure.

    The arrival pulse is kept as the measurement it is, and the stay closes either on its own
    final pulse or, where that is still compensating, on the figure the corpus's own recovered
    stays close at.

    Args:
        charted: Each round's systolic, pulse and index, in chart order.

    Returns:
        The pulse for each round index that should change.
    """
    arrival_systolic, arrival_pulse, _ = charted[0]
    final_systolic, final_pulse, final_where = charted[-1]
    closes_at = final_pulse if final_pulse < STILL_COMPENSATING else A_RECOVERED_PULSE
    # A child rests faster than an adult, and the stay's own lowest charted pulse is a figure
    # the corpus already accepts for this patient, so no rebuilt round goes under it.
    rests_no_slower_than = min(pulse for _, pulse, _ in charted)
    closes_at = max(closes_at, rests_no_slower_than)
    span = final_systolic - arrival_systolic
    settled = {}
    best_so_far = arrival_systolic
    for systolic, pulse, where in charted[1:]:
        best_so_far = max(best_so_far, systolic)
        if where == final_where:
            instead = closes_at
        else:
            # The pressure the round answers to is the best the stay has reached, unless it has
            # genuinely slipped below it, which keeps a recovered patient's wobble out of the
            # pulse while still letting a real deterioration raise it.
            answers_to = (systolic if best_so_far - systolic >= WHAT_A_DETERIORATION_READS_MMHG
                          else best_so_far)
            share = ((answers_to - arrival_systolic) / span if span
                     else where / max(1, len(charted) - 1))
            share = max(0.0, min(1.0, share))
            instead = int(round(arrival_pulse + (closes_at - arrival_pulse) * share))
        instead = max(instead, rests_no_slower_than)
        if instead != pulse:
            settled[where] = instead
    return settled


def _cohort(cohort: str) -> Dict[str, int]:
    """Rebuild each listed stay's pulse series and report how many rounds moved."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    rebuilt, rounds_moved = 0, 0
    for row in AS_A_TRAJECTORY_IS_SETTLED[cohort]:
        for event in charts.get(row.mrn) or ():
            if event["metadata"]["event_index"] != row.at:
                continue
            rounds = event.get("observation_chart") or []
            charted = the_pressures_and_pulses(rounds)
            if len(charted) < 3:
                continue
            settled = as_a_trajectory(charted)
            for where, instead in settled.items():
                taken = rounds[where]
                was = taken["vitals"]["PR"]
                taken["vitals"]["PR"] = instead
                stored = taken.get("early_warning_score")
                if isinstance(stored, int):
                    taken["early_warning_score"] = moved_by(
                        stored, what_a_pulse_scores(was), what_a_pulse_scores(instead))
            if settled:
                rebuilt += 1
                rounds_moved += len(settled)
    if rebuilt:
        corpus_files.write(path, charts)
    return {"a stay whose pulse was not a trajectory": rebuilt,
            "a round within it": rounds_moved} if rebuilt else {}


def main() -> Dict[str, Dict[str, int]]:
    """Settle both cohorts.

    Returns:
        What moved in each cohort, empty where the cohort was already settled.
    """
    return {cohort: counts for cohort in CHART_FILES if (counts := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
