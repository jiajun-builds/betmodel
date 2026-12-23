"""The board's Fetch button: a capture tick that skips one league's pacing.

A Fetch is an ordinary capture in every way that matters -- same pending set,
same quota floor, same unpriced sightings, same opener proof -- so a price it
takes is exactly as good as one a scheduled tick takes, and no better. These tests
hold that, and the few places where it is allowed to differ: which league skips
its interval, the reason the row carries, and the republish that tells the board
what it found.
"""

from __future__ import annotations

import pathlib
from datetime import datetime, timezone

import pandas as pd
import pytest
import yaml

from betmodel import cli
from betmodel.config import load_league
from betmodel.odds import capture_open as co
from betmodel.odds import capture_status as cs
from betmodel.odds import provenance
from betmodel.odds.capture_store import HISTORY_COLUMNS

ROOT = pathlib.Path(__file__).parents[2]
WORKFLOW = ROOT / ".github/workflows/capture.yml"
LIGAMX = load_league("ligamx")


# --------------------------------------------------------------------------- #
# the CLI
# --------------------------------------------------------------------------- #

def test_only_the_named_league_skips_its_pacing(monkeypatch):
    calls = {}

    def fake(league, config, **kw):
        calls[league] = (kw["ignore_schedule"], kw["trigger"])
        return {}

    monkeypatch.setattr(co, "capture_opens", fake)
    assert cli.main(["all", "capture-opens", "--ignore-schedule-for", "ligamx"]) == 0
    assert calls["ligamx"] == (True, co.TRIGGER_MANUAL)
    assert calls["csl"] == (False, co.TRIGGER_SCHEDULE), (
        "a Fetch for one league must leave every other league on its own schedule"
    )


def test_an_unknown_league_is_refused_before_anything_runs(monkeypatch):
    monkeypatch.setattr(co, "capture_opens", lambda *a, **k: pytest.fail("ran"))
    assert cli.main(["all", "capture-opens", "--ignore-schedule-for", "nope"]) == 2


def test_an_unknown_trigger_is_refused():
    with pytest.raises(ValueError, match="trigger"):
        co.capture_opens("ligamx", LIGAMX, trigger="button", dry_run=True)


# --------------------------------------------------------------------------- #
# what a manual price is recorded as
# --------------------------------------------------------------------------- #

def _capture_one_row(monkeypatch, tmp_path, trigger):
    pending = [co.Pending(fixture=None, missing=(LIGAMX.odds.book("pinnacle"),))]
    monkeypatch.setattr(co, "pending_fixtures", lambda *a, **k: pending)
    monkeypatch.setattr(co, "_capture_oddsapiio", lambda *a, **k: ([], [], 0))
    monkeypatch.setattr(co, "_capture_pinnapi",
                        lambda *a, **k: ([{"home_team": "A", "away_team": "B"}], [], 1))
    seen = {}

    def fake_append(frame, **kw):
        seen.update(kw)
        return frame, len(frame)

    monkeypatch.setattr(co.capture_store, "append_snapshots", fake_append)
    co.capture_opens(
        "ligamx", LIGAMX, ignore_schedule=True, trigger=trigger,
        now=datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc),
        history_path=str(tmp_path / "h.csv"), watch_path=str(tmp_path / "w.csv"),
    )
    return seen["capture_reason"]


def test_a_manual_price_says_so(monkeypatch, tmp_path):
    reason = _capture_one_row(monkeypatch, tmp_path, co.TRIGGER_MANUAL)
    assert reason.endswith(co.MANUAL_REASON_SUFFIX)
    assert reason.startswith("first-seen open price @ ")


def test_a_scheduled_price_is_unchanged(monkeypatch, tmp_path):
    reason = _capture_one_row(monkeypatch, tmp_path, co.TRIGGER_SCHEDULE)
    assert reason == "first-seen open price @ 2026-12-02T12:00:00Z"


def test_a_manual_price_is_still_a_polled_opener():
    """The classifier matches substrings, and `manual` is close to two of them.

    `manual-backfill` and `manually add` classify a row as MANUAL, which is not a
    provable open. A Fetch is polling like any tick, and if its suffix ever
    matched one of those markers every price it took would silently lose the
    proof the anchor gate demands.
    """
    reason = "first-seen open price @ 2026-12-02T12:00:00Z" + co.MANUAL_REASON_SUFFIX
    cls = provenance.classify("open", reason)
    assert cls == provenance.POLLED
    assert provenance.is_provable_open(cls)


# --------------------------------------------------------------------------- #
# the status the board reads
# --------------------------------------------------------------------------- #

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)


def _files(tmp_path):
    fixtures = tmp_path / "upcoming.csv"
    fixtures.write_text(
        "Season,Round,Date,Time,Home,Away,kickoff_utc\n"
        "Apertura 2026,Semifinals,2026-12-03,20:00,Toluca,Cruz Azul,2026-12-04T02:00:00Z\n"
        "Apertura 2026,Semifinals,2026-12-30,20:00,Cruz Azul,Toluca,2026-12-31T02:00:00Z\n"
        "Apertura 2026,Semifinals,2026-12-01,20:00,Leon,Atlas,2026-12-02T02:00:00Z\n"
    )
    history = tmp_path / "history.csv"
    row = {c: "" for c in HISTORY_COLUMNS}
    row.update(commence_time="2026-12-04T02:00:00Z", home_team="Toluca",
               away_team="Cruz Azul", bookmaker="duel", home_odds="2.0",
               draw_odds="3.4", away_odds="3.6", fetched_at="2026-12-01T09:00:00Z",
               snapshot_type="open")
    pd.DataFrame([row]).to_csv(history, index=False)
    watch = tmp_path / "watch.csv"
    watch.write_text(
        "home_team,away_team,bookmaker,first_seen_unpriced_at,last_seen_unpriced_at\n"
        "Toluca,Cruz Azul,pinnacle,2026-11-30T10:00:00Z,2026-12-02T11:00:00Z\n"
    )
    return dict(history_path=str(history), watch_path=str(watch),
                fixtures_path=str(fixtures))


def test_each_book_reports_where_it_stands(tmp_path):
    status = cs.capture_status("ligamx", LIGAMX, now=NOW, **_files(tmp_path))
    by_fixture = {(f["home_team"], f["away_team"]): f for f in status}

    assert ("Leon", "Atlas") not in by_fixture, "a fixture already kicked off is gone"

    first = {b["book"]: b for b in by_fixture[("Toluca", "Cruz Azul")]["books"]}
    assert first["duel"]["status"] == cs.STATUS_OPEN
    assert first["duel"]["captured_at"] == "2026-12-01T09:00:00Z"
    assert first["duel"]["odds"] == {"home": 2.0, "draw": 3.4, "away": 3.6}
    assert first["pinnacle"]["odds"] is None, "no price is not a price"
    assert first["pinnacle"]["status"] == cs.STATUS_UNPRICED
    assert first["pinnacle"]["last_checked_at"] == "2026-12-02T11:00:00Z"

    later = {b["book"]: b for b in by_fixture[("Cruz Azul", "Toluca")]["books"]}
    assert later["pinnacle"]["status"] == cs.STATUS_OUTSIDE
    assert later["pinnacle"]["window_opens_at"] == "2026-12-10T02:00:00Z"  # 21 days out
    assert later["duel"]["status"] == cs.STATUS_OUTSIDE


def test_a_book_inside_its_window_never_seen_is_waiting(tmp_path):
    files = _files(tmp_path)
    pathlib.Path(files["watch_path"]).write_text(
        "home_team,away_team,bookmaker,first_seen_unpriced_at,last_seen_unpriced_at\n")
    status = cs.capture_status("ligamx", LIGAMX, now=NOW, **files)
    first = {b["book"]: b for b in status[0]["books"]}
    assert first["pinnacle"]["status"] == cs.STATUS_WAITING


def test_only_polled_books_are_listed(tmp_path):
    status = cs.capture_status("ligamx", LIGAMX, now=NOW, **_files(tmp_path))
    listed = {b["book"] for b in status[0]["books"]}
    assert listed == {b.key for b in LIGAMX.odds.polled_books}


def test_the_id_is_the_one_signals_json_uses(tmp_path):
    from betmodel.fixtures.upcoming import Fixture
    from betmodel.signals.engine import fixture_id

    status = cs.capture_status("ligamx", LIGAMX, now=NOW, **_files(tmp_path))
    expected = fixture_id(LIGAMX, Fixture(
        "Toluca", "Cruz Azul", datetime(2026, 12, 4, 2, tzinfo=timezone.utc), "Semifinals",
        "Apertura 2026"))
    assert status[0]["fixture_id"] == expected


# --------------------------------------------------------------------------- #
# the workflow
# --------------------------------------------------------------------------- #

def _steps():
    spec = yaml.safe_load(WORKFLOW.read_text())
    return {s.get("name"): s for s in spec["jobs"]["capture"]["steps"]}


def test_the_forced_league_reaches_the_command_only_through_validation():
    """It is dispatch input, so it never touches a command line unchecked."""
    steps = _steps()
    plan = steps["Resolve which league and which ticks"]["run"]
    assert "^[a-z0-9_]+$" in plan
    opens = steps["Opening lines"]
    assert opens["env"]["FORCE"] == "${{ steps.plan.outputs.force }}"
    assert '--ignore-schedule-for "$FORCE"' in opens["run"]
    assert "client_payload.force" not in opens["run"]


def test_a_fetch_still_takes_closing_lines():
    """A Fetch dispatch can replace a pending tick, so it must do that tick's job.

    The closes step is not gated on `force`; it runs whenever `only` allows, and
    the board sends `only: both`.
    """
    closes = _steps()["Closing lines"]
    assert "force" not in closes["if"]


def test_a_fetch_republishes_whatever_it_found():
    steps = _steps()
    for name in ("Republish signals", "Commit the published tree"):
        assert "steps.plan.outputs.force != ''" in steps[name]["if"]


def test_a_fetch_run_is_titled_with_its_request():
    spec = yaml.safe_load(WORKFLOW.read_text())
    assert "client_payload.request" in spec["run-name"]
