"""`briefs.run build` and `submit` can be narrowed to the segments named."""

import pytest

from briefs.run import _as_the_commands_are_given, _the_ids_asked_for

NAMED = ["segmentdetails::train::PT000001::S-001::SEG-01", "segmentdetails::eval::PT000002::S-002::SEG-03"]


@pytest.mark.parametrize("command", ["build", "submit"])
def test_the_named_segments_are_the_ones_asked_for(command):
    arguments = _as_the_commands_are_given().parse_args([command, "--only", *NAMED])
    assert _the_ids_asked_for(arguments) == NAMED


def test_every_segment_is_asked_for_when_none_is_named():
    assert _the_ids_asked_for(_as_the_commands_are_given().parse_args(["build"])) is None


def test_naming_segments_and_asking_for_the_pilot_are_refused_together():
    with pytest.raises(SystemExit):
        _as_the_commands_are_given().parse_args(["build", "--pilot", "--only", NAMED[0]])


def test_naming_nothing_after_only_is_refused():
    with pytest.raises(SystemExit):
        _as_the_commands_are_given().parse_args(["build", "--only"])
