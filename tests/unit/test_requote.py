"""The bet book's price when the anchor lands: recorded once, and judged on (D51, D56)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from betmodel.config import load_league
from betmodel.config.schema import ConfigError
from betmodel.odds import requote as rq
from betmodel.odds.capture_store import HISTORY_COLUMNS
from betmodel.providers import oddsapiio

#: No shipped league re-quotes since D64; the capability is what a return to the anchor needs.
LIGAMX = load_league("ligamx")
LIGAMX = replace(LIGAMX, odds=replace(LIGAMX.odds, open=replace(
    LIGAMX.odds.open, requote_after_anchor=True, record_after_anchor=False)))
NOW = datetime(2027, 1, 2, 12, 20, tzinfo=timezone.utc)


def _open(book, at, event_id="oddsapiio:55", home="FC Juarez"):
    return {"event_id": event_id, "commence_time": "2027-01-09T03:00:00Z", "home_team": home,
            "away_team": "Cruz Azul", "home_odds": "2.9", "draw_odds": "3.3",
            "away_odds": "2.5", "bookmaker": book, "market": "h2h", "fetched_at": at,
            "snapshot_type": "open"}


class Client:
    def __init__(self, reply):
        self.reply, self.requests, self.asked = reply, 0, []

    def iter_batches(self, ids):
        return [ids]

    def multi_odds(self, ids, books):
        self.requests += 1
        self.asked.append(ids)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


QUOTE = [{"id": 55, "bookmakers": {"Duel": [
    {"name": "ML", "odds": [{"home": "2.7", "draw": "3.3", "away": "2.6"}]}]}}]


@pytest.fixture()
def run(tmp_path):
    history, out = tmp_path / "h.csv", tmp_path / "bet_requote.csv"

    def go(*opens, reply=QUOTE, now=NOW, config=LIGAMX):
        pd.DataFrame(opens).reindex(columns=HISTORY_COLUMNS).to_csv(history, index=False)
        client = Client(reply)
        stats = rq.requote("ligamx", config, now=now, history_path=str(history),
                           requote_path=str(out), client=client)
        return stats, client, rq.load(str(out))
    return go


STALE = _open("duel", "2026-12-30T09:00:00Z")
ANCHOR = _open("pinnacle", "2027-01-02T12:20:00Z", "pinnapi:9")


def test_a_stale_opener_is_requoted_once(run):
    stats, client, rows = run(STALE, ANCHOR)
    assert client.asked == [["55"]] and stats["requoted"] == 1
    assert rows.loc[0, "open_home_odds"] == "2.9" and rows.loc[0, "home_odds"] == "2.7"
    stats, client, rows = run(STALE, ANCHOR)
    assert client.requests == 0 and len(rows) == 1


@pytest.mark.parametrize("opens,now", [
    ((STALE,), NOW),                                                        # no anchor yet
    ((_open("duel", "2027-01-02T12:20:00Z"), ANCHOR), NOW),                 # opened with it
    ((_open("duel", "2027-01-02T12:25:00Z"), ANCHOR), NOW.replace(minute=25)),  # after it
    ((STALE, ANCHOR), NOW.replace(hour=13)),                                # too late to say
])
def test_nothing_is_asked_when_there_is_nothing_to_learn(run, opens, now):
    stats, client, rows = run(*opens, now=now)
    assert client.requests == 0 and rows.empty


def test_a_refusal_or_a_blank_records_nothing_and_is_retried(run):
    for reply in (oddsapiio.RateLimited("spent"), []):
        stats, client, rows = run(STALE, ANCHOR, reply=reply)
        assert client.requests == 1 and rows.empty
    assert run(STALE, ANCHOR)[0]["requoted"] == 1


def test_a_league_that_did_not_ask_for_it_spends_nothing(run):
    assert run(STALE, ANCHOR, config=load_league("csl"))[1].requests == 0


def test_an_anchor_recalled_from_the_listing_counts_from_when_it_was_adopted(run):
    recalled = {**ANCHOR, "fetched_at": "2027-01-02T04:00:00Z", "capture_reason":
                "first-seen open price @ 2027-01-02T04:00:00Z from the league listing, "
                "adopted 2027-01-02T12:20:00Z"}
    assert run(STALE, recalled)[0]["requoted"] == 1


def test_latest_is_keyed_and_shaped_like_an_opener(run, tmp_path):
    run(STALE, ANCHOR)
    got = rq.latest(str(tmp_path / "bet_requote.csv"))
    (key, value), = got.items()
    assert key == ("FC Juarez", "Cruz Azul", "2027-01-08", "duel")
    assert (value["home_odds"], value["away_odds"]) == (2.7, 2.6) and "proof" not in value


def test_the_match_table_keeps_the_opener():
    """The engine judges on the re-quote (D56); research and `matches.csv` do not."""
    src = Path(rq.__file__).resolve().parents[1]
    readers = {p.name for p in src.rglob("*.py")
               if "bet_requote" in p.read_text() or "import requote" in p.read_text()}
    assert readers == {"paths.py", "requote.py", "cli.py", "engine.py"}


# --- record-only (D66) --------------------------------------------------------------

RECORD = replace(LIGAMX, odds=replace(LIGAMX.odds, open=replace(
    LIGAMX.odds.open, requote_after_anchor=False, record_after_anchor=True)))


def _recheck(tmp_path):
    return rq.load(str(tmp_path / "bet_requote.csv"), rq.RECHECK_COLUMNS)


def test_record_only_says_which_sides_were_still_on_offer(run, tmp_path):
    """2.9 / 3.3 / 2.5 became 2.7 / 3.3 / 2.6: the home price had gone."""
    stats, client, _ = run(STALE, ANCHOR, config=RECORD)
    assert client.requests == 1 and stats["requoted"] == 1
    assert _recheck(tmp_path).loc[0, "survived"] == "draw away"
    assert run(STALE, ANCHOR, config=RECORD)[1].requests == 0


def test_record_only_writes_down_a_price_that_vanished_and_keeps_asking(run, tmp_path):
    """Left out, every price that was pulled would be missing from the survival rate."""
    assert run(STALE, ANCHOR, config=RECORD, reply=[])[0]["requoted"] == 0
    rows = _recheck(tmp_path)
    assert len(rows) == 1 and (rows.loc[0, "home_odds"], rows.loc[0, "survived"]) == ("", "")
    run(STALE, ANCHOR, config=RECORD)
    assert list(_recheck(tmp_path)["survived"]) == ["", "draw away"]


def test_a_refused_request_is_not_a_vanished_price(run, tmp_path):
    run(STALE, ANCHOR, config=RECORD, reply=oddsapiio.RateLimited("spent"))
    assert _recheck(tmp_path).empty


def test_nothing_that_decides_reads_the_record():
    """No bet, alert or board may move because the record is on: not the engine, and not
    the commit step, whose list of price files is what triggers a republish."""
    src = Path(rq.__file__).resolve().parents[1]
    assert {p.name for p in src.rglob("*.py") if "bet_recheck" in p.read_text()} == {
        "paths.py", "requote.py"}
    root = src.parents[1]
    assert "bet_recheck" not in (root / ".github/actions/commit-data/action.yml").read_text()


def test_the_two_modes_cannot_both_be_on():
    with pytest.raises(ConfigError, match="set one"):
        replace(LIGAMX.odds.open, record_after_anchor=True)


@pytest.mark.parametrize("config,fails", [(RECORD, False), (LIGAMX, True)])
def test_a_broken_record_never_fails_the_capture(monkeypatch, config, fails):
    from betmodel import cli

    def broken(*args, **kwargs):
        raise RuntimeError("anything")
    monkeypatch.setattr(cli, "load_league", lambda league: config, raising=False)
    monkeypatch.setattr("betmodel.config.load_league", lambda league: config)
    monkeypatch.setattr("betmodel.odds.capture_open.capture_opens", lambda *a, **k: {})
    monkeypatch.setattr(rq, "requote", broken)
    args = SimpleNamespace(dry_run=False, providers=None, ignore_schedule=False)
    if fails:
        with pytest.raises(RuntimeError):
            cli._capture_opens("ligamx", args)
    else:
        assert cli._capture_opens("ligamx", args) == 0
