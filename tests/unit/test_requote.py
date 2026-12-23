"""The bet book's price when the anchor lands: recorded once, deciding nothing (D51)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from betmodel.config import load_league
from betmodel.odds import requote as rq
from betmodel.odds.capture_store import HISTORY_COLUMNS
from betmodel.providers import oddsapiio

LIGAMX = load_league("ligamx")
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


def test_nothing_that_decides_reads_it():
    src = Path(rq.__file__).resolve().parents[1]
    readers = {p.name for p in src.rglob("*.py")
               if "bet_requote" in p.read_text() or "odds.requote" in p.read_text()}
    assert readers == {"paths.py", "requote.py", "cli.py"}
