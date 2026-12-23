"""Pinnacle's openers are caught for the league, not for our schedule (D54)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from betmodel.config import load_league
from betmodel.odds import capture_open as co
from betmodel.odds.capture_store import HISTORY_COLUMNS, append_snapshots
from betmodel.odds.reduce import collapse_opens
from betmodel.providers import pinnapi

LIGAMX = load_league("ligamx")
T0 = datetime(2027, 5, 10, 6, 0, tzinfo=timezone.utc)
KICKOFF = "2027-05-14T03:00:00Z"
KEY = ("FC Juarez", "Cruz Azul", "2027-05-13", "pinnacle")
FILLER = [{"event_id": i, "league_id": 1, "home": "A", "away": "B", "starts": KICKOFF}
          for i in range(400)]


def _event(ml=(2.9, 3.3, 2.5), starts=KICKOFF, event_id=7):
    line = None if ml is None else dict(zip(("home", "draw", "away"), ml))
    return {"event_id": event_id, "league_id": 2242, "home": "FC Juarez",
            "away": "Cruz Azul", "starts": starts, "periods": {"num_0": {"money_line": line}}}


@pytest.fixture()
def world(tmp_path, monkeypatch):
    monkeypatch.delenv(pinnapi.SNAPSHOT_DIR_ENV, raising=False)
    files = {k: str(tmp_path / n) for k, n in dict(
        history_path="h.csv", watch_path="w.csv", fixtures_path="f.csv").items()}
    # A match played last week: the season is on, and the next round is not drawn yet.
    pd.DataFrame(columns=HISTORY_COLUMNS).to_csv(files["history_path"], index=False)
    append_snapshots(pd.DataFrame([{
        "event_id": "pinnapi:1", "commence_time": "2027-05-08T03:00:00Z", "home_team": "Leon",
        "away_team": "Atlas", "home_odds": 2, "draw_odds": 3, "away_odds": 4,
        "bookmaker": "pinnacle", "market": "h2h", "fetched_at": "2027-05-01T03:00:00Z"}]),
        path=files["history_path"], snapshot_type="open", capture_reason="x")

    class World:
        polls = 0

        def schedule(self, *kickoffs):
            with open(files["fixtures_path"], "w") as f:
                f.write("Season,Round,Date,Time,Home,Away,kickoff_utc\n")
                for k in kickoffs:
                    f.write(f"Clausura 2027,Final,{k[:10]},03:00,FC Juarez,Cruz Azul,{k}\n")

        def tick(self, minutes, *events, healthy=True):
            def snapshot(_now, client=None):
                self.polls += 1
                return {"events": list(events) + (FILLER if healthy else [])}, 1
            monkeypatch.setattr(pinnapi, "soccer_snapshot", snapshot)
            return co.capture_opens("ligamx", LIGAMX, now=T0 + timedelta(minutes=minutes),
                                    providers=("pinnapi",), **files)

        def opener(self):
            return collapse_opens("ligamx", LIGAMX, history_path=files["history_path"],
                                  watch_path=files["watch_path"]).get(KEY)
    w = World()
    w.schedule()
    return w


def test_an_opener_pinnacle_posted_before_our_schedule_had_the_match_is_proven(world):
    world.tick(0)
    world.tick(20, _event())
    world.tick(40, _event(ml=(3.4, 3.4, 2.2)))        # already moved
    world.schedule(KICKOFF)                            # discovery finds it
    world.tick(60, _event(ml=(3.6, 3.4, 2.1)))
    got = world.opener()
    assert got["proof"] == "observed"
    assert (got["home_odds"], got["captured_at"]) == (2.9, pd.Timestamp(T0 + timedelta(minutes=20)))


def test_a_match_already_up_at_the_first_listing_proves_nothing(world):
    world.tick(0, _event())
    world.schedule(KICKOFF)
    world.tick(20, _event())
    assert world.opener()["proof"] != "observed"


def test_an_outage_before_the_price_is_not_an_absence(world):
    world.tick(0)
    for minutes in (20, 40, 60):
        world.tick(minutes, healthy=False)
    world.tick(80, _event())
    world.schedule(KICKOFF)
    world.tick(100, _event())
    assert world.opener()["proof"] != "observed"       # blind for 80 minutes


def test_a_match_relisted_under_a_new_id_did_not_open_twice(world):
    world.tick(0)
    world.tick(20, _event())
    world.tick(40)
    world.schedule(KICKOFF)
    world.tick(60, _event(ml=(3.6, 3.4, 2.1), event_id=8))
    assert world.opener()["home_odds"] == 2.9


def test_a_match_moved_to_another_day_is_a_new_market(world):
    world.tick(0)
    world.tick(20, _event(starts="2027-05-12T03:00:00Z"))
    world.schedule(KICKOFF)
    world.tick(40, _event(ml=(3.1, 3.4, 2.3)))
    got = world.opener()
    assert got["home_odds"] == 3.1 and got["proof"] == "observed"


def test_the_listing_is_not_watched_out_of_season(world, tmp_path):
    pd.DataFrame(columns=HISTORY_COLUMNS).to_csv(tmp_path / "h.csv", index=False)
    world.tick(0)
    assert world.polls == 0
