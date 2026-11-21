"""A batch run's real spend is tallied from the usage its replies carry, at batch rates."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from briefs.spend import Spend, spend_of


def _usage(uncached=0, read=0, write_1h=0, write_5m=0, output=0):
    return SimpleNamespace(input_tokens=uncached, cache_read_input_tokens=read, output_tokens=output,
                           cache_creation_input_tokens=write_1h + write_5m,
                           cache_creation=SimpleNamespace(ephemeral_1h_input_tokens=write_1h,
                                                          ephemeral_5m_input_tokens=write_5m))


def _result(usage, kind="succeeded"):
    return SimpleNamespace(result=SimpleNamespace(type=kind, message=SimpleNamespace(usage=usage)))


def test_uncached_input_and_output_are_priced_at_half_the_standard_rate():
    spend = Spend()
    spend.add(_usage(uncached=1_000_000, output=1_000_000))
    assert spend.dollars == pytest.approx(2.0 + 10.0)


def test_a_cache_read_costs_a_twentieth_of_input_and_a_one_hour_write_twice_input():
    spend = Spend()
    spend.add(_usage(read=1_000_000, write_1h=1_000_000))
    assert spend.dollars == pytest.approx(2.0 * 0.05 + 2.0 * 2.0)


def test_a_five_minute_write_costs_one_and_a_quarter_times_input():
    spend = Spend()
    spend.add(_usage(write_5m=1_000_000))
    assert spend.dollars == pytest.approx(2.0 * 1.25)


def test_a_reply_without_the_write_breakdown_counts_its_writes_as_five_minute_ones():
    usage = SimpleNamespace(input_tokens=0, output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=500,
                            cache_creation=None)
    spend = Spend()
    spend.add(usage)
    assert spend.cache_write_tokens == {"ephemeral_5m": 500, "ephemeral_1h": 0}


def test_only_successful_replies_are_counted():
    spend = spend_of([_result(_usage(output=10)), _result(None, kind="errored"), _result(_usage(output=5))])
    assert (spend.replies, spend.output_tokens) == (2, 15)


def test_the_cache_hit_share_is_the_reads_over_everything_cacheable():
    spend = Spend()
    spend.add(_usage(read=900, write_1h=100))
    assert spend.as_dict()["cache_read_share_of_cacheable"] == 0.9


def test_a_run_with_nothing_cacheable_has_no_hit_share_and_no_per_reply_cost():
    summary = Spend().as_dict()
    assert summary["cache_read_share_of_cacheable"] is None and summary["dollars_a_reply"] is None


def test_the_dollars_a_reply_divide_the_total_by_the_replies():
    spend = Spend()
    spend.add(_usage(output=1_000_000))
    spend.add(_usage(output=1_000_000))
    assert spend.as_dict()["dollars_a_reply"] == 10.0


def test_a_cheaper_model_prices_the_same_tokens_lower():
    opus, haiku = Spend(model="claude-opus-5-5"), Spend(model="claude-haiku-5-5")
    for spend in (opus, haiku):
        spend.add(_usage(uncached=1_000_000, read=1_000_000, output=1_000_000))
    assert haiku.dollars < opus.dollars / 10
    assert haiku.dollars == pytest.approx(0.05 + 0.05 * 0.1 + 0.25)


def test_a_models_spend_names_the_model_in_its_summary():
    assert Spend(model="claude-haiku-5-5").as_dict()["model"] == "claude-haiku-5-5"
