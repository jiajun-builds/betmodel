"""Liga MX's anchor reads PinnAPI, with The Odds API behind it (D49).

What must hold: an outage is never a sighting, a healthy feed without the league
is one, the fallback's price is taken and its silence is not, and moving the
anchor to a faster cadence does not void the openers already on file.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from betmodel.config import ConfigError, load_league
from betmodel.config.schema import BookConfig
from betmodel.odds import capture_open as co
from betmodel.odds import capture_store, capture_watch, pinnacle_shadow
from betmodel.odds.capture_store import HISTORY_COLUMNS
from betmodel.odds.reduce import _proof_gap, collapse_opens
from betmodel.providers import http, pinnapi

LIGAMX = load_league("ligamx")
NOW = datetime(2027, 1, 2, 12, 20, tzinfo=timezone.utc)      # PinnAPI's slot, not the fallback's
KICKOFF = "2027-01-09T03:00:00Z"


def _event(home="FC Juarez", away="Cruz Azul", ml=(2.9, 3.3, 2.5), starts=KICKOFF,
           league_id=2242, event_id=7):
    line = None if ml is None else dict(zip(("home", "draw", "away"), ml))
    return {"event_id": event_id, "league_id": league_id, "league_name": f"L{league_id}",
            "home": home, "away": away, "starts": starts, "parent_id": None,
            "special": None, "periods": {"num_0": {"money_line": line}}}


FILLER = [_event("A", "B", league_id=1, event_id=1000 + i) for i in range(400)]


@pytest.fixture()
def tick(tmp_path, monkeypatch):
    """Runs one capture tick on a PinnAPI payload; returns (stats, opens, unpriced)."""
    monkeypatch.delenv(pinnapi.SNAPSHOT_DIR_ENV, raising=False)
    fixtures, history, watch = (tmp_path / n for n in ("f.csv", "h.csv", "w.csv"))
    fixtures.write_text("Season,Round,Date,Time,Home,Away,kickoff_utc\n"
                        f"Clausura 2027,1,2027-01-08,03:00,FC Juarez,Cruz Azul,{KICKOFF}\n")
    pd.DataFrame(columns=HISTORY_COLUMNS).to_csv(history, index=False)

    def run(*events, filler=True, stale=False, error=None, now=NOW, **kw):
        def snapshot(_now, client=None):
            if error:
                raise error
            return {"events": list(events) + (FILLER if filler else []), "stale": stale}, 1
        monkeypatch.setattr(pinnapi, "soccer_snapshot", snapshot)
        stats = co.capture_opens(
            "ligamx", LIGAMX, now=now, providers=("pinnapi", "theoddsapi"),
            history_path=str(history), watch_path=str(watch), fixtures_path=str(fixtures), **kw)
        seen = capture_watch.load_watch(str(watch)) if watch.exists() else pd.DataFrame()
        return stats, capture_store.load_history(str(history)), seen

    run.paths = dict(history_path=str(history), watch_path=str(watch))
    return run


def _fallback(monkeypatch, *, rows=True):
    calls = []

    def fake(league, config, pending, books, **kw):
        calls.append([b.provider for b in books])
        fixture, book = pending[0].fixture, pending[0].missing[0]
        prices = dict(home_odds=2.8, draw_odds=3.3, away_odds=2.6, last_update="x")
        row = co._row(fixture=fixture, book=book, prices=prices, event={"id": "abc"},
                      fetched_at=co.stamp(kw["now"]))
        return ([row] if rows else []), [(fixture.home, fixture.away, book.key)], 1
    monkeypatch.setattr(co, "_capture_theoddsapi", fake)
    return calls


def test_a_price_is_banked_as_pinnapis(tick):
    stats, opens, _ = tick(_event())
    row = opens.iloc[0]
    assert (row.bookmaker, row.regions, row.event_id) == ("pinnacle", "pinnapi", "pinnapi:7")
    assert (row.home_odds, row.draw_odds, row.away_odds) == ("2.9", "3.3", "2.5")
    assert stats["appended"] == 1


@pytest.mark.parametrize("wait, proof", [(40, "observed"), (60, "window")])
def test_the_proof_tolerates_fifty_minutes_of_silence(tick, wait, proof):
    tick(_event(ml=None))
    tick(_event(), now=NOW + timedelta(minutes=wait), ignore_schedule=True)
    # A capture long under way, so `window` is what is left without `observed`.
    history = capture_store.load_history(tick.paths["history_path"])
    history.loc[len(history)] = dict.fromkeys(HISTORY_COLUMNS, "") | {
        "fetched_at": "2026-08-12T09:00:00Z", "snapshot_type": "close"}
    history.to_csv(tick.paths["history_path"], index=False)
    opens = collapse_opens("ligamx", LIGAMX, **tick.paths)
    assert opens[("FC Juarez", "Cruz Azul", "2027-01-08", "pinnacle")]["proof"] == proof


def test_a_healthy_feed_without_the_league_is_an_unpriced_sighting(tick):
    """Every round opens from an empty slate; discarding this loses each first opener."""
    stats, _, seen = tick()
    assert stats["unpriced"] == 1 and len(seen) == 1


@pytest.mark.parametrize("kw", [dict(filler=False), dict(stale=True),
                                dict(error=pinnapi.RateLimited("day", "9")),
                                dict(error=http.HttpError("down"))],
                         ids=["empty", "stale", "spent", "down"])
def test_a_feed_that_cannot_be_believed_records_nothing_and_spends_nothing_more(
        tick, monkeypatch, kw):
    calls = _fallback(monkeypatch)
    stats, opens, seen = tick(**kw)
    assert opens.empty and seen.empty and calls == [], "12:20 is not the fallback's slot"
    assert stats["refused"] == 1


def test_the_fallbacks_price_is_taken_and_its_silence_is_not(tick, monkeypatch):
    calls = _fallback(monkeypatch, rows=False)
    on_slot = NOW.replace(minute=0)
    _, opens, seen = tick(filler=False, now=on_slot)
    assert calls == [["theoddsapi"]] and opens.empty and seen.empty
    _fallback(monkeypatch)
    _, opens, _ = tick(filler=False, now=on_slot)
    assert opens.iloc[0].regions == "theoddsapi" and opens.iloc[0].event_id == "abc"
    assert co.FALLBACK_REASON_SUFFIX in opens.iloc[0].capture_reason


def test_a_fetch_reaches_the_fallback_off_its_slot(tick, monkeypatch):
    calls = _fallback(monkeypatch)
    tick(filler=False, ignore_schedule=True)
    assert len(calls) == 1


def test_a_healthy_feed_never_spends_the_metered_account(tick, monkeypatch):
    calls = _fallback(monkeypatch)
    tick(_event(ml=None), ignore_schedule=True)
    assert calls == []


def test_an_unmapped_club_is_named_by_its_opponent_and_the_day(tick):
    _, opens, _ = tick(_event(home="Bravos of Juarez"))
    assert opens.iloc[0].home_team == "FC Juarez"


@pytest.mark.parametrize("event", [
    _event(home="Bravos of Juarez", away="La Maquina"),            # neither side named
    _event(home="Bravos of Juarez", starts="2027-01-15T03:00:00Z"),  # not that day
    _event(starts="2027-01-15T03:00:00Z"),                         # the pairing, another day
], ids=["both-unknown", "unknown-other-day", "other-day"])
def test_what_could_be_the_fixture_is_neither_priced_nor_called_unpriced(tick, event):
    _, opens, seen = tick(event)
    assert opens.empty and seen.empty


def test_a_refiled_league_is_not_an_unpriced_one(tick):
    stats, opens, _ = tick(_event(league_id=9999))
    assert opens.empty and stats["unpriced"] == 0


def test_openers_from_before_the_move_keep_the_gap_they_were_taken_at():
    hours = lambda *a: _proof_gap(LIGAMX, "pinnacle", *a) / pd.Timedelta(hours=1)
    assert hours("theoddsapi", "first-seen open price @ x") == 5.0
    assert hours("pinnapi", "first-seen open price @ x") == pytest.approx(50 / 60)
    assert hours("theoddsapi", "x" + co.FALLBACK_REASON_SUFFIX) == pytest.approx(50 / 60)


def test_closes_stay_on_the_odds_api_and_csl_has_not_moved():
    assert "pinnacle" in LIGAMX.odds.close.books and LIGAMX.odds.close.credential == "ligamx"
    assert load_league("csl").odds.book("pinnacle").provider == "theoddsapi"


def test_a_league_on_pinnapi_is_not_shadowed():
    assert pinnacle_shadow.watch("ligamx", LIGAMX, now=NOW, force=True)["requests"] == 0


def test_steps_of_one_run_share_a_response(tmp_path, monkeypatch):
    monkeypatch.setenv(pinnapi.SNAPSHOT_DIR_ENV, str(tmp_path))

    class Client:
        requests = 0

        def prematch(self, sport_id):
            Client.requests += 1
            return {"events": FILLER, "stale": False}
    for _ in range(2):
        pinnapi._SNAPSHOTS.clear()      # a new process
        payload, _spent = pinnapi.soccer_snapshot(NOW, client=Client())
        assert len(payload["events"]) == 400
    assert Client.requests == 1
    pinnapi._SNAPSHOTS.clear()


def test_a_fallback_needs_an_interval():
    with pytest.raises(ConfigError, match="declared together"):
        BookConfig(key="p", provider="pinnapi", role="anchor", fallback_provider="theoddsapi")
