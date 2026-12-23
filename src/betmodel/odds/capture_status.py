"""Where each upcoming fixture stands with each polled book, for the board.

The board's Fetch button is worth pressing only while some book still owes an
opening price, and whether one does -- and when it was last asked -- was not
published anywhere. `signals.json` lists a fixture only once something has
priced it, so the fixtures the button exists for were not on the board at all.

Read-only, and read by nothing that decides. It summarises the capture history
and `capture_watch.csv`; it never feeds a signal, a proof or a calibration.

Statuses, per (fixture, book):

``open``
    An opening price is on file. ``captured_at`` is when it was taken and ``odds``
    is the price, for every book: `signals.json` quotes only the books we bet at,
    so without it the anchor's opener was published nowhere.
``unpriced``
    Asked inside the book's window and not yet quoting. ``last_checked_at`` is
    the latest sighting.
``waiting``
    Inside the window but never seen unpriced: the next poll is the first look.
``outside_window``
    Kickoff is further out than the book's lookahead, so it is not being asked
    yet. ``window_opens_at`` says when it will be. A book that follows the bet
    books (D47) may be asked sooner, as soon as a bet book opens the fixture.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from betmodel import paths
from betmodel.config.schema import LeagueConfig
from betmodel.dates import local_matchday
from betmodel.fixtures.upcoming import load_upcoming
from betmodel.odds import capture_store, capture_watch
from betmodel.odds.capture_open import in_window

STATUS_OPEN = "open"
STATUS_UNPRICED = "unpriced"
STATUS_WAITING = "waiting"
STATUS_OUTSIDE = "outside_window"
STATUSES = (STATUS_OPEN, STATUS_UNPRICED, STATUS_WAITING, STATUS_OUTSIDE)


def _utc(moment) -> str | None:
    if moment is None or (isinstance(moment, float) and pd.isna(moment)):
        return None
    if isinstance(moment, pd.Timestamp):
        moment = moment.to_pydatetime()
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def _opened_at(
    config: LeagueConfig, history_path: str
) -> dict[tuple[str, str, str, str], tuple[pd.Timestamp | None, dict]]:
    """``(home, away, local matchday, book) -> (when its open was taken, its odds)``."""
    history = capture_store.load_history(history_path)
    if history.empty:
        return {}
    opens = history[history["snapshot_type"] == "open"]
    kickoffs = pd.to_datetime(opens["commence_time"], utc=True,
                              format="ISO8601", errors="coerce")
    fetched = pd.to_datetime(opens["fetched_at"], utc=True,
                             format="ISO8601", errors="coerce")
    prices = [pd.to_numeric(opens[f"{side}_odds"], errors="coerce")
              for side in ("home", "draw", "away")]
    out: dict[tuple[str, str, str, str], tuple[pd.Timestamp | None, dict]] = {}
    for home, away, book, kickoff, at, *line in zip(
        opens["home_team"], opens["away_team"], opens["bookmaker"], kickoffs, fetched,
        *prices
    ):
        if pd.isna(kickoff):
            continue
        key = (str(home), str(away),
               local_matchday(kickoff.to_pydatetime(), config.timezone), str(book))
        odds = {side: None if pd.isna(price) else float(price)
                for side, price in zip(("home", "draw", "away"), line)}
        held = out.get(key)
        if pd.isna(at):
            out.setdefault(key, (None, odds))
        elif held is None or held[0] is None or at < held[0]:
            out[key] = (at, odds)
    return out


def capture_status(
    league: str,
    config: LeagueConfig,
    *,
    now: datetime | None = None,
    history_path: str | None = None,
    watch_path: str | None = None,
    fixtures_path: str | None = None,
) -> list[dict]:
    """One entry per upcoming fixture, with one status per polled book."""
    from betmodel.signals.engine import fixture_id  # the one construction of an id

    now = now or datetime.now(timezone.utc)
    lp = paths.for_league(league)
    opened = _opened_at(config, history_path or lp.capture_history_csv)
    watch = watch_path or lp.capture_watch_csv
    last_seen = capture_watch.watched_until(watch)
    first_seen = capture_watch.watched_before(watch)

    out: list[dict] = []
    for fixture in sorted(load_upcoming(fixtures_path or lp.upcoming_fixtures_csv),
                          key=lambda f: f.kickoff):
        if fixture.kickoff <= now:
            continue
        day = local_matchday(fixture.kickoff, config.timezone)
        opened_by = {b for (h, a, d, b) in opened
                     if (h, a, d) == (fixture.home, fixture.away, day)}
        books = []
        for book in config.odds.polled_books:
            entry = {"book": book.key, "role": book.role, "status": "",
                     "captured_at": None, "last_checked_at": None,
                     "window_opens_at": None, "odds": None}
            key = (fixture.home, fixture.away, day, book.key)
            if key in opened:
                entry["status"] = STATUS_OPEN
                at, entry["odds"] = opened[key]
                entry["captured_at"] = _utc(at)
            else:
                days = book.lookahead_days or config.odds.open.lookahead_days
                opens_at = fixture.kickoff - timedelta(days=days)
                watch_key = (fixture.home, fixture.away, book.key, day)
                seen = (capture_watch.lookup(last_seen, *watch_key)
                        or capture_watch.lookup(first_seen, *watch_key))
                # The capture's own rule, so a book that follows the bet books
                # is not shown as outside its window while it is being asked.
                if not in_window(book, config, kickoff=fixture.kickoff, now=now,
                                 opened_by=opened_by):
                    entry["status"] = STATUS_OUTSIDE
                    entry["window_opens_at"] = _utc(opens_at)
                elif seen is not None:
                    entry["status"] = STATUS_UNPRICED
                    entry["last_checked_at"] = _utc(seen)
                else:
                    entry["status"] = STATUS_WAITING
            books.append(entry)
        out.append({
            "fixture_id": fixture_id(config, fixture),
            "kickoff_utc": _utc(fixture.kickoff),
            "round": fixture.round,
            "home_team": fixture.home,
            "away_team": fixture.away,
            "books": books,
        })
    return out
