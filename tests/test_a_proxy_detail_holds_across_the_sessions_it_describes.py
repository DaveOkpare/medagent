"""A proxy's reason is one that can hold for the length of the record it describes.

Covers `let_a_proxy_detail_hold_across_the_sessions_it_describes`: a one-off reason is rewritten for a record
spanning more than a month and left for a short one, the relationship survives, and no long record's proxy
still says today, currently or a recent injury.
"""

import re
from functools import lru_cache
from pathlib import Path

import pytest

from data.corpus_files import read
from sampling.let_a_proxy_detail_hold_across_the_sessions_it_describes import (
    A_MONTH_IN_DAYS,
    THE_STANDING_REASONS,
    proxy_settled,
    span_in_days,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
ONE_OFF = next(old for old in THE_STANDING_REASONS if "dominant hand" in old)
ONE_OFF_WORDS = re.compile(r"\b(today|currently|recent|recently|recovers|too unwell to type|just hospitalized)\b", re.I)


def _record(*offsets):
    return {"sessions": [{"date_offset": offset} for offset in offsets]}


def test_a_record_is_as_long_as_the_days_between_its_first_and_last_session():
    assert span_in_days(_record("-1 year", "-1 month")) == 335
    assert span_in_days(_record("-3 days")) == 0
    assert span_in_days({"sessions": []}) is None


def test_a_one_off_reason_on_a_long_record_is_rewritten_and_the_relationship_survives():
    patient = {"proxy_details": ONE_OFF}
    assert proxy_settled(patient, _record("-1 year", "-1 month")) == 1
    assert patient["proxy_details"] == THE_STANDING_REASONS[ONE_OFF]
    assert "colleague is messaging on his behalf" in patient["proxy_details"]


def test_a_short_record_keeps_a_reason_that_was_that_days():
    patient = {"proxy_details": ONE_OFF}
    assert proxy_settled(patient, _record("-3 days", f"-{A_MONTH_IN_DAYS} days")) == 0
    assert patient["proxy_details"] == ONE_OFF


def test_a_settled_reason_is_settled_again_by_nothing():
    patient = {"proxy_details": ONE_OFF}
    proxy_settled(patient, _record("-1 year", "-1 month"))
    assert proxy_settled(patient, _record("-1 year", "-1 month")) == 0


def test_a_patient_with_no_proxy_is_left_alone():
    assert proxy_settled({"proxy_details": None}, _record("-1 year", "-1 day")) == 0


def test_no_standing_reason_is_a_one_off():
    assert [new for new in THE_STANDING_REASONS.values() if ONE_OFF_WORDS.search(new)] == []


@lru_cache(maxsize=None)
def _train():
    return read(DATA_DIR / "patients.json"), read(DATA_DIR / "session_seeds.json")


def test_no_long_record_keeps_a_reason_that_was_one_afternoons():
    patients, seeds = _train()
    assert [one["mrn_no"] for one in patients
            if one.get("proxy_details") in THE_STANDING_REASONS
            and (span_in_days(seeds.get(one["mrn_no"]) or {}) or 0) > A_MONTH_IN_DAYS] == []
