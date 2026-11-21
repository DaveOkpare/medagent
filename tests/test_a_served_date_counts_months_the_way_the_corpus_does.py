"""The sandbox dates a visit with the corpus's own 30-day months and 365-day years."""

from datetime import datetime, timedelta

import pytest

from sandbox.db import ANCHOR, resolve_date_offset


@pytest.mark.parametrize("offset, days_back", [("-1 days", 1), ("-1 day", 1), ("-2 weeks", 14),
                                               ("-4 months", 120), ("-121 days", 121),
                                               ("-1 year", 365), ("-2 years", 730)])
def test_an_offset_counts_back_in_the_corpus_s_units(offset, days_back):
    assert ANCHOR - resolve_date_offset(offset) == timedelta(days=days_back)


def test_a_month_written_beside_the_same_days_is_the_same_day():
    assert resolve_date_offset("-4 months") == resolve_date_offset("-120 days")


def test_four_months_is_more_recent_than_one_hundred_and_twenty_one_days_ago():
    """The calendar reading dated "-4 months" 122 days back, older than "-121 days"."""
    assert resolve_date_offset("-4 months") > resolve_date_offset("-121 days")


def test_an_offset_is_counted_from_the_anchor_it_is_given():
    anchor = datetime(2024, 3, 31)
    assert resolve_date_offset("-1 months", anchor) == anchor - timedelta(days=30)


def test_an_unsigned_offset_counts_forward():
    assert resolve_date_offset("3 days") - ANCHOR == timedelta(days=3)


def test_a_fractional_amount_is_kept():
    assert ANCHOR - resolve_date_offset("-0.5 days") == timedelta(hours=12)


def test_zero_is_the_anchor_itself():
    assert resolve_date_offset("-0 days") == ANCHOR


@pytest.mark.parametrize("offset", ["", "yesterday", "-3 fortnights", "-x days"])
def test_an_unparseable_offset_is_refused(offset):
    with pytest.raises(ValueError, match="unparseable date offset"):
        resolve_date_offset(offset)
