"""`audit_emr_content` and `backfill_past_session_summaries` write only when asked to.

The audit used to rewrite `emr.json` on every run unless told not to, and the backfill ran and wrote
on `--help`. Both are read-only by default now, which is the one thing worth holding for scripts people
run to look.
"""

import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling import audit_emr_content, backfill_past_session_summaries


@pytest.fixture
def the_audit(monkeypatch):
    """The audit with its corpus replaced by one drift fix, and a spy where it would write."""
    written = []
    result = {"counts": Counter(), "changelog": ["PT000001 event 1: severity"], "flagged": {}}
    monkeypatch.setattr(audit_emr_content, "load_patients", lambda: [])
    monkeypatch.setattr(audit_emr_content, "load_emr", lambda: {})
    monkeypatch.setattr(audit_emr_content, "audit_and_fix", lambda patients, emr: result)
    monkeypatch.setattr(audit_emr_content, "save_emr", lambda emr: written.append(emr))
    return written


@pytest.mark.parametrize("arguments", [[], ["--dry-run"]])
def test_the_audit_does_not_write_the_drift_fixes_unless_told_to(the_audit, monkeypatch, arguments):
    monkeypatch.setattr(sys, "argv", ["audit_emr_content", *arguments])
    audit_emr_content.main()
    assert the_audit == []


def test_the_audit_writes_the_drift_fixes_with_fix(the_audit, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["audit_emr_content", "--fix"])
    audit_emr_content.main()
    assert len(the_audit) == 1


def test_the_audit_with_fix_and_dry_run_still_does_not_write(the_audit, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["audit_emr_content", "--fix", "--dry-run"])
    audit_emr_content.main()
    assert the_audit == []


@pytest.fixture
def the_backfill(monkeypatch):
    """The backfill with a spy where it would write the summaries."""
    written = []
    monkeypatch.setattr(backfill_past_session_summaries, "build_for_cohort", lambda path: {"PT000001": []})
    monkeypatch.setattr(backfill_past_session_summaries, "write", lambda path, payload: written.append(path))
    return written


def test_the_backfill_help_prints_usage_and_writes_nothing(the_backfill, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["backfill_past_session_summaries", "--help"])
    with pytest.raises(SystemExit) as stopped:
        backfill_past_session_summaries.main()
    assert stopped.value.code == 0 and "--dry-run" in capsys.readouterr().out
    assert the_backfill == []


def test_the_backfill_dry_run_writes_nothing(the_backfill, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["backfill_past_session_summaries", "--dry-run"])
    backfill_past_session_summaries.main()
    assert the_backfill == []


def test_the_backfill_writes_without_it(the_backfill, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["backfill_past_session_summaries"])
    backfill_past_session_summaries.main()
    assert len(the_backfill) == 1
