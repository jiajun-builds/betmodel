"""Duel's soonest fixtures every five minutes, for what ten used to cost (D55)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from betmodel.config import ConfigError, load_league
from betmodel.config.schema import BookConfig
from betmodel.odds import capture_open as co
from betmodel.odds.capture_store import HISTORY_COLUMNS, load_history

LIGAMX = load_league("ligamx")
T0 = datetime(2027, 1, 4, 0, 0, tzinfo=timezone.utc)
CLUBS = ["Atlante", "Atlas", "Club America", "Cruz Azul", "FC Juarez", "Guadalajara", "Leon",
         "Monterrey", "Necaxa", "Pachuca", "Puebla", "Queretaro", "Santos Laguna", "Tijuana",
         "Tigres UANL", "Toluca", "UNAM Pumas", "Atletico San Luis"]


@pytest.fixture()
def world(tmp_path, monkeypatch):
    files = {k: str(tmp_path / n) for k, n in dict(
        history_path="h.csv", watch_path="w.csv", fixtures_path="f.csv").items()}
    pd.DataFrame(columns=HISTORY_COLUMNS).to_csv(files["history_path"], index=False)

    class World:
        spent, asked, listings = 0, Counter(), 0
        opens: dict = {}

        def rounds(self, n):
            self.events = [{"id": "canary", "home": "x", "away": "y",
                            "date": "2027-02-01T00:00:00Z"}]
            with open(files["fixtures_path"], "w") as f:
                f.write("Season,Round,Date,Time,Home,Away,kickoff_utc\n")
                for r in range(n):
                    for i in range(9):
                        h, a = CLUBS[2 * i + r % 2], CLUBS[2 * i + 1 - r % 2]
                        k = f"2027-01-{9 + 3 * r:02d}T{i + 10:02d}:00:00Z"
                        f.write(f"Clausura 2027,{r + 1},{k[:10]},03:00,{h},{a},{k}\n")
                        self.events.append({"id": f"{r}-{i}", "home": h, "away": a, "date": k})

        def tick(self, now, **kw):
            return co.capture_opens("ligamx", LIGAMX, now=now, providers=("oddsapiio",),
                                    **files, **kw)

        def history(self):
            return load_history(files["history_path"])
    w = World()

    class Client:
        league_slugs = ("a",)

        def __init__(self, *_, **__):
            self.requests = 0

        def upcoming_events(self, days, **__):
            self.requests += 1; w.spent += 1; w.listings += 1
            return [e for e in w.events
                    if e["id"] == "canary" or pd.Timestamp(e["date"]) <= w.now + timedelta(days=days)]

        def iter_batches(self, ids):
            return [ids[i:i + 10] for i in range(0, len(ids), 10)]

        def multi_odds(self, ids, books):
            self.requests += 1; w.spent += 1
            w.asked.update(ids)
            line = [{"name": "ML", "odds": [{"home": "2", "draw": "3", "away": "4"}]}]
            return [{"id": i, "bookmakers": {"Duel": line}} for i in ids
                    if i == "canary" or w.opens.get(i, w.end) <= w.now]
    monkeypatch.setattr(co.oddsapiio, "OddsApiIoClient", Client)

    def day(start=T0, ticks=288):
        w.end = start + timedelta(days=99)
        for n in range(ticks):
            w.now = start + timedelta(minutes=5 * n, seconds=45)
            w.tick(w.now)
    w.day = day
    return w


@pytest.mark.parametrize("rounds", [1, 2, 3])
def test_a_day_never_costs_more_than_the_old_ceiling(world, rounds):
    world.rounds(rounds)
    world.day()
    assert world.spent <= 432
    assert min(world.asked[f"0-{i}"] for i in range(9)) == 288      # soonest: every tick


def test_no_fixture_is_starved(world):
    world.rounds(3)
    world.day(ticks=24)
    assert all(world.asked[f"{r}-{i}"] >= 4 for r in range(3) for i in range(9))


def test_an_opener_is_banked_on_the_tick_after_it_appears(world):
    world.rounds(1)
    world.opens = {"0-0": T0 + timedelta(minutes=62)}
    world.day(ticks=20)
    (row,) = world.history().itertuples()
    assert row.fetched_at == "2027-01-04T01:05:45Z"


def test_duel_is_watched_three_weeks_out_and_the_listing_reaches_as_far(world):
    """D60. Either limit left at the league's fortnight hides the fixture."""
    world.rounds(1)                                    # first kickoff 9 January, 10:00
    world.day(start=datetime(2026, 12, 20, tzinfo=timezone.utc), ticks=3)
    assert world.asked["0-0"] == 3
    world.asked.clear()
    world.day(start=datetime(2026, 12, 18, tzinfo=timezone.utc), ticks=3)
    assert not world.asked


def test_an_unlisted_pairing_is_looked_for_again_soon(world):
    world.rounds(1)
    late = world.events.pop()
    world.day(ticks=2)
    world.events.append(late)
    world.day(start=T0 + timedelta(minutes=10), ticks=4)
    assert world.asked["0-8"] >= 1


@pytest.mark.parametrize("kw", [dict(fast_interval_minutes=10), dict(fast_interval_minutes=3),
                                dict(fast_interval_minutes=5, provider="pinnapi"),
                                dict(fast_interval_minutes=5, poll_interval_minutes=None)])
def test_a_fast_interval_that_cannot_work_is_refused(kw):
    with pytest.raises(ConfigError):
        BookConfig(**{**dict(key="duel", provider="oddsapiio", role="bet",
                             poll_interval_minutes=10), **kw})
