"""The anchor starts watching a fixture when a bet book opens it (D47).

A Pinnacle opener calibrates only if we saw the fixture unpriced first, and
recently enough to rule out an earlier price. Every anchor the proof gate refused
between the cutover and 2026-12-03 -- 8 for CSL, 11 for Liga MX -- was on a
fixture a soft book had opened first, most of them 3-5 days before kickoff came
inside Pinnacle's own lookahead. Pinnacle opened in that gap while nobody asked.

So a soft-book opener now does two things for the anchor: it puts the fixture in
the anchor's window from then on, at the anchor's own interval, and the tick that
captures it asks the anchor at once. The proof itself does not change: a price
Pinnacle was already showing when we first asked is still refused.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone

import pandas as pd
import pytest

from betmodel.config import ConfigError, load_league
from betmodel.config.schema import BookConfig
from betmodel.odds import capture_open as co
from betmodel.odds import capture_status as cs
from betmodel.odds.capture_store import HISTORY_COLUMNS

def _windowed(config, days=11):
    """``config`` with a Pinnacle window shorter than Duel's, which is what D47 is about.

    Liga MX's own is as long as Duel's since D61; CSL's is not."""
    books = tuple(dataclasses.replace(b, lookahead_days=days) if b.key == "pinnacle" else b
                  for b in config.odds.books)
    return dataclasses.replace(config, odds=dataclasses.replace(config.odds, books=books))


LIGAMX = _windowed(load_league("ligamx"))
PINNACLE = LIGAMX.odds.book("pinnacle")
DUEL = LIGAMX.odds.book("duel")

#: 12:10 UTC: Duel (every 10 minutes) is due, Pinnacle (every 20) is not.
NOW = datetime(2026, 12, 2, 12, 10, tzinfo=timezone.utc)
#: 12.6 days out: inside Duel's window, outside a Pinnacle one of 11 days.
FAR = "2026-12-15T02:00:00Z"
#: 5.6 days out: inside both.
NEAR = "2026-12-08T02:00:00Z"


def _row(home, away, kickoff, book, fetched="2026-12-01T09:00:00Z"):
    row = {c: "" for c in HISTORY_COLUMNS}
    row.update(commence_time=kickoff, home_team=home, away_team=away, bookmaker=book,
               home_odds="2.0", draw_odds="3.4", away_odds="3.6",
               fetched_at=fetched, snapshot_type="open", market="h2h")
    return row


def _files(tmp_path, *history_rows, kickoff=FAR):
    fixtures = tmp_path / "upcoming.csv"
    fixtures.write_text(
        "Season,Round,Date,Time,Home,Away,kickoff_utc\n"
        f"Clausura 2027,1,2026-12-14,20:00,Toluca,Cruz Azul,{kickoff}\n"
    )
    history = tmp_path / "history.csv"
    pd.DataFrame(list(history_rows), columns=HISTORY_COLUMNS).to_csv(history, index=False)
    watch = tmp_path / "watch.csv"
    watch.write_text("home_team,away_team,bookmaker,first_seen_unpriced_at,"
                     "last_seen_unpriced_at\n")
    return dict(history_path=str(history), watch_path=str(watch),
                fixtures_path=str(fixtures))


# --------------------------------------------------------------------------- #
# the window rule
# --------------------------------------------------------------------------- #

FAR_KO = datetime(2026, 12, 15, 2, tzinfo=timezone.utc)


def test_outside_its_lookahead_the_anchor_is_not_asked_until_a_bet_book_opens():
    assert not co.in_window(PINNACLE, LIGAMX, kickoff=FAR_KO, now=NOW)
    assert co.in_window(PINNACLE, LIGAMX, kickoff=FAR_KO, now=NOW, opened_by={"duel"})


def test_only_a_bet_book_opens_the_window():
    """A reference book quoting early says nothing about the market we bet into."""
    assert not co.in_window(PINNACLE, LIGAMX, kickoff=FAR_KO, now=NOW,
                            opened_by={"betfair_ex_eu", "polymarket"})


def test_a_book_without_the_setting_keeps_its_lookahead():
    plain = dataclasses.replace(PINNACLE, watch_after_bet_open=False)
    assert not co.in_window(plain, LIGAMX, kickoff=FAR_KO, now=NOW, opened_by={"duel"})


def test_both_leagues_anchor_follows_the_bet_books():
    for league in ("csl", "ligamx"):
        config = load_league(league)
        anchor = config.odds.book(config.signals.debias.anchor_book)
        assert anchor.watch_after_bet_open, league


def test_a_bet_book_cannot_follow_itself():
    with pytest.raises(ConfigError, match="watch_after_bet_open"):
        BookConfig(key="duel", provider="oddsapiio", role="bet",
                   watch_after_bet_open=True)


# --------------------------------------------------------------------------- #
# the pending set
# --------------------------------------------------------------------------- #

def test_a_far_fixture_a_bet_book_opened_is_pending_for_the_anchor(tmp_path):
    files = _files(tmp_path, _row("Toluca", "Cruz Azul", FAR, "duel"))
    pending = co.pending_fixtures("ligamx", LIGAMX, books=(PINNACLE,), now=NOW,
                                  history_path=files["history_path"],
                                  fixtures_path=files["fixtures_path"])
    assert [p.missing for p in pending] == [(PINNACLE,)]


def test_a_far_fixture_nobody_opened_is_not(tmp_path):
    files = _files(tmp_path)
    assert co.pending_fixtures("ligamx", LIGAMX, books=(PINNACLE,), now=NOW,
                               history_path=files["history_path"],
                               fixtures_path=files["fixtures_path"]) == []


def test_opens_this_tick_has_not_written_yet_count(tmp_path):
    files = _files(tmp_path)
    just = co.opened_in([_row("Toluca", "Cruz Azul", FAR, "duel")], LIGAMX)
    pending = co.pending_fixtures("ligamx", LIGAMX, books=(PINNACLE,), now=NOW,
                                  history_path=files["history_path"],
                                  fixtures_path=files["fixtures_path"], opened=just)
    assert len(pending) == 1


def test_an_opener_on_another_matchday_does_not_count(tmp_path):
    """A pairing is not a fixture: the earlier meeting's opener is not this one's."""
    files = _files(tmp_path, _row("Toluca", "Cruz Azul", "2026-11-20T02:00:00Z", "duel"))
    assert co.pending_fixtures("ligamx", LIGAMX, books=(PINNACLE,), now=NOW,
                               history_path=files["history_path"],
                               fixtures_path=files["fixtures_path"]) == []


# --------------------------------------------------------------------------- #
# the same tick
# --------------------------------------------------------------------------- #

def _tick(monkeypatch, files, soft_rows, **kw):
    """Run one capture tick; return what the anchor provider was asked, if anything."""
    asked = {}

    def soft(league, config, pending, *, now, dry_run, haul, **_):
        return list(soft_rows), [], 1

    def anchor(league, config, pending, books, *, now, dry_run, haul, **_):
        asked["books"] = tuple(b.key for b in books)
        asked["fixtures"] = [p.fixture.key for p in pending]
        return [], [], 1

    monkeypatch.setattr(co, "_capture_oddsapiio", soft)
    monkeypatch.setattr(co, "_capture_pinnapi", anchor)
    co.capture_opens("ligamx", LIGAMX, now=kw.pop("now", NOW), **files, **kw)
    return asked


def test_the_tick_that_captures_a_soft_opener_asks_the_anchor_at_once(monkeypatch, tmp_path):
    files = _files(tmp_path)
    asked = _tick(monkeypatch, files, [_row("Toluca", "Cruz Azul", FAR, "duel")])
    assert asked == {"books": ("pinnacle",), "fixtures": [("Toluca", "Cruz Azul")]}


def test_inside_the_lookahead_too(monkeypatch, tmp_path):
    """The Liga MX quarterfinals: soft opened 20-30 minutes before the anchor's slot."""
    files = _files(tmp_path, kickoff=NEAR)
    asked = _tick(monkeypatch, files, [_row("Toluca", "Cruz Azul", NEAR, "duel")])
    assert asked["books"] == ("pinnacle",)


def test_no_soft_opener_this_tick_leaves_the_anchor_on_its_schedule(monkeypatch, tmp_path):
    files = _files(tmp_path, _row("Toluca", "Cruz Azul", FAR, "duel"))
    assert _tick(monkeypatch, files, []) == {}, (
        "an opener from an earlier tick widens the window but does not wake the "
        "anchor off its slot; it is asked at its next one"
    )


def test_an_anchor_already_held_is_not_asked_again(monkeypatch, tmp_path):
    files = _files(tmp_path, _row("Toluca", "Cruz Azul", FAR, "pinnacle"))
    assert _tick(monkeypatch, files, [_row("Toluca", "Cruz Azul", FAR, "duel")]) == {}


def test_a_reference_book_opening_does_not_wake_the_anchor(monkeypatch, tmp_path):
    files = _files(tmp_path, kickoff=NEAR)
    assert _tick(monkeypatch, files,
                 [_row("Toluca", "Cruz Azul", NEAR, "betfair_ex_eu")]) == {}


def test_the_anchor_on_its_own_slot_is_asked_once(monkeypatch, tmp_path):
    files = _files(tmp_path, kickoff=NEAR)
    asked = _tick(monkeypatch, files, [_row("Toluca", "Cruz Azul", NEAR, "duel")],
                  now=datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc))
    assert asked["books"] == ("pinnacle",)


# --------------------------------------------------------------------------- #
# the board
# --------------------------------------------------------------------------- #

def _pinnacle_status(tmp_path, *rows):
    status = cs.capture_status("ligamx", LIGAMX, now=NOW, **_files(tmp_path, *rows))
    return {b["book"]: b for b in status[0]["books"]}["pinnacle"]


def test_the_board_shows_the_anchor_watching_once_a_bet_book_opened(tmp_path):
    entry = _pinnacle_status(tmp_path, _row("Toluca", "Cruz Azul", FAR, "duel"))
    assert entry["status"] == cs.STATUS_WAITING
    assert entry["window_opens_at"] is None


def test_the_board_still_shows_outside_when_nothing_opened(tmp_path):
    entry = _pinnacle_status(tmp_path)
    assert entry["status"] == cs.STATUS_OUTSIDE
    assert entry["window_opens_at"] == "2026-12-04T02:00:00Z"
