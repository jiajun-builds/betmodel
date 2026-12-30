"""A price stored but never published must be published on a later tick (D64)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("republish_due", ROOT / "scripts" / "republish_due.py")
due = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(due)

NOW = datetime(2027, 1, 9, 16, 0, tzinfo=timezone.utc)


@pytest.fixture()
def league(tmp_path, monkeypatch):
    def write(priced, published, failed_at=None):
        pd.DataFrame([{"fetched_at": "2026-08-20T10:00:00.123456Z"}, {"fetched_at": priced}]).to_csv(
            tmp_path / "history.csv", index=False)
        (tmp_path / "signals.json").write_text(json.dumps({"generated_at": published}))
        pending = [{"kind": "bet", "failed_at": failed_at}] if failed_at else []
        (tmp_path / "outbox.json").write_text(json.dumps({"pending": pending, "sent": []}))
        return due.reason("ligamx", NOW)

    monkeypatch.setattr(due.paths, "for_league", lambda _: SimpleNamespace(
        public_json=lambda name: str(tmp_path / f"{name}.json"),
        capture_history_csv=str(tmp_path / "history.csv"),
        alert_outbox_json=str(tmp_path / "outbox.json")))
    return write


def test_only_a_price_the_published_file_has_not_seen_is_owed(league):
    assert league("2027-01-09T15:00:00Z", "2027-01-09T15:00:20Z") == ""
    assert "2027-01-09T15:00:00Z" in league("2027-01-09T15:00:00Z", "2027-01-09T14:20:00Z")


def test_a_refused_alert_is_owed_for_a_few_hours_and_then_not(league):
    seen = ("2027-01-09T10:00:00Z", "2027-01-09T10:00:20Z")
    assert "Telegram" in league(*seen, failed_at="2027-01-09T15:00:00Z")
    assert league(*seen, failed_at="2027-01-09T10:00:20Z") == ""


def test_the_command_tells_the_workflow(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setattr(due, "reason", lambda league, now: "x" if league == "ligamx" else "")
    assert due.main(["csl"]) == 0 and due.main(["all"]) == 0
    assert out.read_text() == "due=false\ndue=true\n"
