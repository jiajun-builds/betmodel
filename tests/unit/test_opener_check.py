"""Pinnacle's opener is shown beside a bet and decides nothing (D67)."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from betmodel.config import load_league
from betmodel.odds import capture_watch
from betmodel.odds.capture_store import HISTORY_COLUMNS
from betmodel.publish import contract, public
from betmodel.signals import engine, opener_check
from betmodel.signals.ev import devig

NOW = datetime(2026, 12, 30, 5, 30, tzinfo=timezone.utc)
ODDS = (2.21, 3.52, 3.21)


def check(**changes):
    return opener_check.check("pinnacle", **{**dict(
        anchor_odds=None, captured_at="", best_odds={"home": 2.68}, on_file=False,
        last_unpriced=None, now=NOW), **changes})


def test_a_price_above_the_openers_fair_odds_is_backed_and_one_below_is_not():
    fair = 1 / devig(ODDS)[0]
    for odds, expected in ((fair + 0.01, True), (fair, False), (fair - 0.01, False)):
        got = check(anchor_odds=ODDS, on_file=True, best_odds={"home": odds})
        assert got.status == opener_check.OPEN
        assert got.agrees == {"home": expected, "draw": None, "away": None}
        assert got.fair["home"] == pytest.approx(fair)


def test_not_up_needs_a_recent_look():
    assert check(last_unpriced=NOW - timedelta(minutes=20)).status == opener_check.NOT_OPEN
    assert check(last_unpriced=NOW - timedelta(hours=3)).status == opener_check.UNKNOWN
    assert check().status == opener_check.UNKNOWN


def test_an_unproven_price_is_neither_the_opener_nor_its_absence():
    got = check(on_file=True, last_unpriced=NOW - timedelta(minutes=5))
    assert (got.status, got.fair) == (opener_check.UNKNOWN, None)


MATCH = '"Clausura 2027",2,2027-01-16,01:00,Atlas,Leon,2027-01-17T01:00:00Z'
HOURS = {h: (NOW + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ") for h in (-26, -1, 0)}


@pytest.fixture()
def build(tmp_path):
    """One match Duel opened an hour ago. ``pinnacle`` is its price, ``looked`` the hour it
    was last seen unpriced."""
    def go(pinnacle=None, looked=0, config=load_league("ligamx")):
        def price(book, odds):
            return {"event_id": f"x:{book}", "commence_time": "2027-01-17T01:00:00Z",
                    "home_team": "Atlas", "away_team": "Leon", "home_odds": odds[0],
                    "draw_odds": odds[1], "away_odds": odds[2], "bookmaker": book,
                    "market": "h2h", "last_update": HOURS[-1], "fetched_at": HOURS[-1],
                    "snapshot_type": "open",
                    "capture_reason": f"first-seen open price @ {HOURS[-1]}"}
        rows = [price("duel", (2.5, 3.4, 2.8))] + ([price("pinnacle", pinnacle)] if pinnacle else [])
        pd.DataFrame(rows).reindex(columns=HISTORY_COLUMNS).to_csv(tmp_path / "h.csv", index=False)
        pd.DataFrame([{"home_team": "Atlas", "away_team": "Leon", "bookmaker": book,
                       "matchday": "2027-01-16", "first_seen_unpriced_at": HOURS[-26],
                       "last_seen_unpriced_at": HOURS[at]}
                      for book, at in (("duel", -1), ("pinnacle", looked))]).reindex(
            columns=capture_watch.COLUMNS).to_csv(tmp_path / "w.csv", index=False)
        (tmp_path / "f.csv").write_text(
            "Season,Round,Date,Time,Home,Away,kickoff_utc\n" + MATCH + "\n")
        (tmp_path / "s.csv").write_text(
            "Home Team,Away Team,Home Win Probability,Draw Probability,Away Win Probability\n"
            "Atlas,Leon,0.46,0.27,0.27\n")
        (tmp_path / "t.csv").write_text("Team,WeightedMatches\nAtlas,40\nLeon,40\n")
        at = {k: str(tmp_path / v) for k, v in dict(
            simulations_path="s.csv", fixtures_path="f.csv", history_path="h.csv",
            watch_path="w.csv", team_stats_path="t.csv", alerts_path="none.json").items()}
        signals = engine.build_signals("ligamx", config, now=NOW, **at)
        return public.signals_payload(config, signals, NOW)
    return go


def test_the_bet_is_the_same_whatever_the_opener_says(build):
    rows = {name: build(**kw)["signals"][0] for name, kw in {
        "agrees": dict(pinnacle=(2.2, 3.5, 3.3), looked=-1),
        "rejects": dict(pinnacle=(2.9, 3.5, 2.4), looked=-1),
        "not up": dict(looked=0), "feed down": dict(looked=-26)}.items()}
    assert {n: r["opener"]["status"] for n, r in rows.items()} == {
        "agrees": "open", "rejects": "open", "not up": "not_open", "feed down": "unknown"}
    assert rows["agrees"]["opener"]["sides"]["home"]["agrees"] is True
    assert rows["rejects"]["opener"]["sides"]["home"]["agrees"] is False
    for row in rows.values():
        assert row["state"] == "bet"
        assert row["bet"] == rows["agrees"]["bet"] and row["min_odds"] == rows["agrees"]["min_odds"]


def test_a_late_price_is_not_called_the_opener(build):
    # last seen unpriced a day before the price: nobody can say it was the first
    row = build(pinnacle=(2.2, 3.5, 3.3), looked=-26)["signals"][0]
    assert row["opener"] == {"book": "pinnacle", "status": "unknown",
                             "captured_at": None, "sides": None}


def test_a_league_that_pools_the_opener_publishes_none(build):
    ligamx = load_league("ligamx")
    pooled = replace(ligamx, signals=replace(ligamx.signals, debias=replace(
        ligamx.signals.debias, method="market_anchor", pool_weight=0.38)))
    assert build(pinnacle=(2.2, 3.5, 3.3), looked=-1, config=pooled)["signals"][0]["opener"] is None


@pytest.mark.parametrize("opener", [
    {"status": "not_open", "sides": {}}, {"status": "open", "sides": None}, {"status": "up"}])
def test_the_contract_refuses_a_status_that_contradicts_its_prices(build, opener):
    payload = build()
    payload["signals"][0]["opener"] = opener
    with pytest.raises(contract.ContractError):
        contract.validate_signals(payload)
