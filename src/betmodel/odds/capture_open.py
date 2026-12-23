"""Capture opening 1X2 lines. No predicted window, for any book.

A ``(fixture, book)`` pair is pending from the moment the fixture enters the
lookahead until that book's open is stored or the match kicks off. The first
price the provider reports for a pending pair **is** the opening line. Polling
often enough makes "first reported" within a tick of "first posted", and unlike a
predicted window the failure mode is a slightly late capture rather than no
capture at all. The window it replaces missed 17% of opens outright and
backfilled them with a mid-market price.

**The per-(fixture, book) gate is the whole defence and must never be
simplified back to per-fixture.** Two books do not open together: measured on one
slate, one priced six of ten fixtures and the other nine of ten. So a request
made because one book is still missing will also return the other book's
*current* price, and storing that as an open would overwrite an opening line
banked days earlier with a mid-market one. Dedup cannot save us: at least one
book stamps every fixture with a single shared feed-refresh timestamp, so its
``last_update`` moves whether or not its price did.

**Quota discipline.** An idle tick, where every fixture in the lookahead has an
open from every book, spends nothing, and most ticks are idle. The lookahead is
what makes that possible: a league that publishes its whole season would
otherwise keep every fixture pending forever and spend the cap every tick on
matches months away that no book has priced. Pending is ordered
soonest-kickoff-first, so an overflowing set spends its budget on the lines
opening now.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone

import pandas as pd

from betmodel import paths, teams
from betmodel.dates import local_matchday, stamp
from betmodel.config.schema import BookConfig, LeagueConfig
from betmodel.fixtures.upcoming import Fixture, load_upcoming
from betmodel.odds import capture_store, capture_watch, pinnacle_listing
from betmodel.providers import http, oddsapiio, pinnapi, theoddsapi

log = logging.getLogger(__name__)


class QuotaRefused(RuntimeError):
    """A metered provider was not called because the account is under its floor.

    Its own exception because the caller has to be able to tell it apart from a
    tick that legitimately found nothing: one is the pipeline working and the
    other is the pipeline quietly not running, and they look identical in the
    numbers a tick returns.
    """


@dataclass
class Haul:
    """What one provider has captured so far this tick, filled as it goes.

    Passed in rather than returned, because a return is exactly what an error
    takes away. odds-api.io answers in batches of ten, and a 429 on a later
    batch discarded every earlier one: their prices were already in hand, they
    were the first ever reported for those books, and the exception unwound
    past the only code that would have written them. One provider failing
    outright -- an outage, a 403 -- likewise discarded what the other had
    captured earlier in the same tick. An opening line not banked on the tick
    it was first seen is not deferred: the next tick takes a later price in its
    place, and a later price is not an opener.
    """

    rows: list[dict] = field(default_factory=list)
    unpriced: list[tuple[str, str, str, str]] = field(default_factory=list)
    requests: int = 0
    #: Taken from a fallback provider; says so in ``capture_reason``.
    fallback: bool = False
    #: Openers read back from the league listing's memory (D54): each row with the
    #: sighting that proves it and when that was. Written under their own times.
    recalled: list[tuple[dict, tuple[str, str, str, str], str]] = field(default_factory=list)


@dataclass(frozen=True)
class Pending:
    """A fixture still owed an open, and exactly which books still owe it.

    Carrying ``missing`` on the entry rather than recomputing it downstream is
    what keeps the per-book gate honest.
    """

    fixture: Fixture
    missing: tuple[BookConfig, ...]


def captured_open_books(
    league: str, config: LeagueConfig, *, history_path: str | None = None
) -> dict[tuple[str, str, str], set[str]]:
    """``(home, away, local matchday) -> books that already have an open row``.

    **The matchday is part of the key, and leaving it out cost real captures.**
    Keyed on the pair alone, the original date's open marked the replacement as
    already captured, so the book was never asked again and the rescheduled
    fixture was served the price of a listing that no longer existed. Four live
    instances when this landed, including UNAM Pumas v Leon moved from 2026-09-06
    to 2026-09-10, and CSL's Zhejiang v Wuhan moved from 2026-08-08 to 2026-09-18
    -- six weeks.

    **An ordered pair repeats only when a match is rescheduled.** A double
    round-robin gives A v B and B v A, which are different keys, so the same
    ordered pair appearing twice in a season is one match on two dates -- the
    original and its replacement. Every instance found when this landed was
    exactly that, and each pair carried the same round number to prove it:
    UNAM Pumas v Leon and Puebla v Toluca both round 7, Zhejiang v Wuhan both
    round 22.

    What the matchday stops is therefore not a mix-up between two meetings but a
    voided market being quoted as a live one. A postponed fixture's original
    price belongs to a market that was cancelled; serving it as the replacement's
    opening price prices a bet you cannot place.

    The replacement now returns to the pending set, which is also what lets its
    new opener be *proven*: it gets polled while still unpriced, and
    `capture_watch` banks the sighting. The four already in flight cannot have
    that -- nobody was watching them under their new dates -- so they carry the
    weak `window` proof and the anchor gate will refuse them. That is the
    conservative outcome and it is correct; it self-corrects from the next
    postponement onward.
    """
    history = capture_store.load_history(
        history_path or paths.for_league(league).capture_history_csv
    )
    if history.empty:
        return {}
    opens = history[history["snapshot_type"] == "open"]
    kickoffs = pd.to_datetime(opens["commence_time"], utc=True,
                              format="ISO8601", errors="coerce")
    out: dict[tuple[str, str, str], set[str]] = {}
    for home, away, book, kickoff in zip(
        opens["home_team"], opens["away_team"], opens["bookmaker"], kickoffs
    ):
        if pd.isna(kickoff):
            # No usable kickoff means no matchday to file it under. Skipping
            # leaves the fixture pending, which spends a request; claiming it
            # under some other matchday would suppress one silently.
            continue
        day = local_matchday(kickoff.to_pydatetime(), config.timezone)
        out.setdefault((str(home), str(away), day), set()).add(str(book))
    return out


def bet_opened(opened_by: set[str] | frozenset[str], config: LeagueConfig) -> bool:
    """Whether any bet book is among the books that have opened a fixture."""
    return bool(set(opened_by) & {b.key for b in config.odds.bet_books})


def in_window(
    book: BookConfig,
    config: LeagueConfig,
    *,
    kickoff: datetime,
    now: datetime,
    opened_by: set[str] | frozenset[str] = frozenset(),
    lookahead_days: int | None = None,
) -> bool:
    """Whether ``book`` is to be asked about a fixture kicking off at ``kickoff``.

    Inside the book's lookahead, or -- for a book that follows the bet books
    (``watch_after_bet_open``, D47) -- once any bet book has opened the fixture.
    One rule, read by the capture and by the board's status alike, so the board
    never says a book is not being asked while the capture is asking it.

    ``lookahead_days``, when given, overrides every book's own lookahead.
    """
    days = (lookahead_days if lookahead_days is not None
            else book.lookahead_days or config.odds.open.lookahead_days)
    if kickoff <= now + timedelta(days=days):
        return True
    return book.watch_after_bet_open and bet_opened(opened_by, config)


def opened_in(rows: list[dict], config: LeagueConfig) -> dict[tuple[str, str, str], set[str]]:
    """``(home, away, local matchday) -> books`` for opens captured but not yet written.

    The tick writes its rows once, at the end, so a later provider in the same
    tick would otherwise not know what an earlier one just found.
    """
    out: dict[tuple[str, str, str], set[str]] = {}
    for row in rows:
        kickoff = pd.to_datetime(row.get("commence_time"), utc=True, errors="coerce")
        if pd.isna(kickoff):
            continue
        day = local_matchday(kickoff.to_pydatetime(), config.timezone)
        out.setdefault((str(row["home_team"]), str(row["away_team"]), day),
                       set()).add(str(row["bookmaker"]))
    return out


def pending_fixtures(
    league: str,
    config: LeagueConfig,
    *,
    books: tuple[BookConfig, ...],
    now: datetime | None = None,
    lookahead_days: int | None = None,
    history_path: str | None = None,
    fixtures_path: str | None = None,
    opened: dict[tuple[str, str, str], set[str]] | None = None,
) -> list[Pending]:
    """Fixtures inside the lookahead still missing an open from at least one book.

    Three conditions and no window arithmetic. Kickoff must still be ahead, since
    a started match's pre-match line is gone and keeping it pending burns
    requests forever. Kickoff must be inside the lookahead. And some book must
    still owe an open.

    **The lookahead is per book**, because the books do not publish at the same
    time and their accounts do not bill at the same rate. Asking a book about a
    fixture it will not price for another fortnight is a request with a known
    answer, and on a monthly allowance those are what exhaust it. A book that
    follows the bet books is asked from the first bet-book opener on, whatever
    its lookahead says (D47; see `in_window`).

    ``opened`` adds opens this tick has captured but not yet written.
    """
    now = now or datetime.now(timezone.utc)
    captured = captured_open_books(league, config, history_path=history_path)
    for key, just in (opened or {}).items():
        captured[key] = captured.get(key, set()) | just

    fixtures = fixtures_path or paths.for_league(league).upcoming_fixtures_csv
    pending: list[Pending] = []
    for fixture in load_upcoming(fixtures):
        if fixture.kickoff <= now:
            continue
        have = captured.get(
            (*fixture.key, local_matchday(fixture.kickoff, config.timezone)), set()
        )
        missing = tuple(
            b for b in books
            if b.key not in have and in_window(
                b, config, kickoff=fixture.kickoff, now=now, opened_by=have,
                lookahead_days=lookahead_days)
        )
        if missing:
            pending.append(Pending(fixture, missing))
    return sorted(pending, key=lambda p: p.fixture.kickoff)


#: Soft books first: what they open this tick wakes the anchor (D47).
PROVIDER_ORDER = ("oddsapiio", "pinnapi", "theoddsapi")

#: Who asked for a capture. A scheduled tick, or the board's Fetch button.
TRIGGER_SCHEDULE = "schedule"
TRIGGER_MANUAL = "manual"
TRIGGERS = (TRIGGER_SCHEDULE, TRIGGER_MANUAL)

#: Appended to ``capture_reason`` for a price a manual fetch took. A suffix, so
#: the reason still starts the way every open's reason always has.
MANUAL_REASON_SUFFIX = " (manual fetch)"

#: And for a price taken from a book's fallback provider while its own could not
#: answer (D49). `reduce` reads it: such a price is judged by the primary's
#: tolerated gap, not by the slower cadence the fallback once ran at.
FALLBACK_REASON_SUFFIX = " (fallback provider)"

#: And for an opener the league listing had seen before our schedule asked (D54).
#: Followed by when it was adopted, which is when a signal could first exist.
RECALLED_REASON_SUFFIX = " from the league listing, adopted"

#: How near a fixture, ahead or just played, keeps the league listing watched while
#: nothing is pending. The liguilla's pairings are drawn after the round before.
SEASON_AHEAD_DAYS = 14
SEASON_BEHIND_DAYS = 14


def _in_season(league: str, now: datetime, history_path: str | None,
               fixtures_path: str | None) -> bool:
    lp = paths.for_league(league)
    ahead = now + timedelta(days=SEASON_AHEAD_DAYS)
    if any(now < f.kickoff <= ahead
           for f in load_upcoming(fixtures_path or lp.upcoming_fixtures_csv)):
        return True
    history = capture_store.load_history(history_path or lp.capture_history_csv)
    if history.empty:
        return False
    kickoffs = pd.to_datetime(history["commence_time"], utc=True, format="ISO8601",
                              errors="coerce")
    return bool(((kickoffs <= now)
                 & (kickoffs > now - timedelta(days=SEASON_BEHIND_DAYS))).any())


#: The timer's dispatch grid. Must match the Worker's cron in
#: ``tools/capture-timer/wrangler.toml``: the pacing below snaps the clock back to
#: this grid to recover which tick it is running for, and a mismatch would snap to
#: slots the timer never fires on.
TIMER_TICK_MINUTES = 5


def books_for(config: LeagueConfig, provider: str) -> tuple[BookConfig, ...]:
    """Polled books belonging to one provider, in declared order."""
    return tuple(b for b in config.odds.polled_books if b.provider == provider)


def books_due(
    config: LeagueConfig, provider: str, now: datetime
) -> tuple[BookConfig, ...]:
    """Those of ``provider``'s books whose own interval has come round.

    ``poll_interval_minutes`` was carried into the config for every book and then
    never read: `polled_books` tests it for truthiness and the number itself was
    ignored, so a book declared at 180 minutes was polled exactly as often as one
    declared at 10. The intervals in the YAML described an intent the code did
    not implement, which is worse than not having them.

    Paced off the clock rather than off stored state. The timer fires on fixed
    five-minute boundaries, so "minutes since midnight is a multiple of the
    interval" needs nothing remembered between runs, cannot drift, and is
    trivially predictable when reading a log. Intervals must divide the day
    evenly for that to hold, which the schema enforces.

    **The clock is snapped back to the timer's grid first, and that is not a
    detail.** The first version tested ``now`` directly, and ``now`` is when this
    code runs, not when the tick fired: the workflow has to be queued, a runner
    started and dependencies installed, which lands the check 60 to 90 seconds
    late. A tick dispatched at :40 evaluated at :41, ``41 % 10`` was never zero,
    and every provider was declined on every tick. Opening-line capture stopped
    dead for twenty-two hours and reported success the whole time, because a tick
    that declines to spend looks exactly like a tick with nothing pending.

    Snapping means the question asked is "which tick am I", which is the question
    that was always meant. It tolerates any startup lag shorter than one tick; a
    run delayed by more than five minutes lands in the next slot and skips, which
    for a ten-minute book costs ten minutes.

    A missed tick skips that slot rather than delaying it. That is acceptable
    where it applies: the anchor's opening line appears a median of 165 hours
    before kickoff, so losing one three-hour slot costs nothing. It would not be
    acceptable for closes, which is why those are gated on kickoff proximity by
    the timer instead, and never on a modulus.
    """
    minutes = now.hour * 60 + now.minute
    slot = minutes - (minutes % TIMER_TICK_MINUTES)
    due = tuple(
        b for b in books_for(config, provider)
        if slot % (b.fast_interval_minutes or b.poll_interval_minutes) == 0
    )
    log.debug("%s: %02d:%02d resolves to slot %02d:%02d, due: %s",
              provider, now.hour, now.minute, slot // 60, slot % 60,
              [b.key for b in due] or "nothing")
    return due


def _event_matchday(value, timezone_name: str) -> str | None:
    """The local matchday of a provider's own kickoff, or None if it gave none."""
    if not value:
        return None
    kickoff = pd.to_datetime(value, utc=True, format="ISO8601", errors="coerce")
    if pd.isna(kickoff):
        return None
    return local_matchday(kickoff.to_pydatetime(), timezone_name)


def _sighting(fixture: Fixture, book: BookConfig, config: LeagueConfig
              ) -> tuple[str, str, str, str]:
    """An unpriced sighting, of this fixture and not of the pairing (D50)."""
    return (fixture.home, fixture.away, book.key,
            local_matchday(fixture.kickoff, config.timezone))


def _priced_pairs(priced: set[tuple[str, str, str]]) -> set[tuple[str, str]]:
    return {(home, away) for home, away, _ in priced}


def _knockout(fixture: Fixture) -> bool:
    """A round named rather than numbered: Quarterfinals, Final, Play-in."""
    label = str(fixture.round or "").strip()
    return bool(label) and not label.isdigit()


def _slug_order(slugs: tuple[str, ...], pending: list[Pending]) -> list[str]:
    """The league's odds-api.io slugs, the phase we are waiting on first.

    odds-api.io files a knockout stage under its own slug
    (``mexico-liga-mx-apertura-playoffs``), and the listing walk bills every
    slug it tries. Waiting on a quarterfinal and asking the regular-season slugs
    first cost two empty listings a tick, which on a three-request budget left
    nothing for the odds. Without the playoff slug at all, the Apertura 2026
    quarterfinals were pending against a listing of zero events. Stable within
    each group, so the configured order still breaks ties.
    """
    playoffs_first = any(_knockout(p.fixture) for p in pending)
    return sorted(slugs, key=lambda slug: ("playoffs" in slug) != playoffs_first)


#: How old a remembered listing may be. Fixtures join it days or weeks ahead.
LISTING_MAX_MINUTES = 60
#: And while a pending fixture is missing from it, as a new pairing is at first.
LISTING_RETRY_MINUTES = 20


def _remembered_events(path: str, now: datetime) -> dict | None:
    """The last listing bought, ``{"at": datetime, "events": [...]}``, or ``None`` (D55).

    A poll used to buy the listing every time to learn ids that change about once a
    week, and that was a third or more of what it spent.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle)
        at = datetime.fromisoformat(doc["listed_at"].replace("Z", "+00:00"))
        events = [{k: str(e[k]) for k in ("id", "home", "away", "date")}
                  for e in doc["events"]]
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning("%s unreadable (%s); listing again", os.path.basename(path), exc)
        return None
    # Too old to trust at any price: a match may have moved. Asking about it by a
    # stale date is how a price ends up under the wrong meeting.
    if not timedelta(0) <= now - at <= timedelta(minutes=2 * LISTING_MAX_MINUTES):
        return None
    return {"at": at, "events": events}


def _remember_events(path: str, events: list[dict], now: datetime) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"listed_at": stamp(now), "events": [
            {k: str(e.get(k) or "") for k in ("id", "home", "away", "date")}
            for e in events]}, handle, indent=0, ensure_ascii=False)
        handle.write("\n")


def _canary(events: list[dict], targets: set[str], now: datetime) -> str | None:
    """A listed event, not one we are asking about, most likely to be priced.

    **Why every ``odds/multi`` request carries one.** The endpoint omits an event
    until a market is posted, so a batch of fixtures nobody has priced comes back
    empty -- and an empty response is also what a provider-side blank looks like,
    so it records no sighting. A week out that is every batch on most ticks. The
    unpriced sighting was then refreshed only on the ticks where some other
    fixture in the batch happened to be priced, hours apart, and the opener that
    followed failed the proof's gap check: Duel earned ``observed`` on 8 of 39
    Liga MX openers in October, on a fixture we had been watching all along.

    An event already priced, asked about alongside, makes the response non-empty
    whenever the provider is answering, which is what lets the targets' absence
    count as evidence. The soonest future kickoff is the one most likely to have
    a market. No canary -- nothing else listed -- is the old behaviour, and the
    empty response still proves nothing.
    """
    best: tuple[pd.Timestamp, str] | None = None
    for event in events:
        event_id = str(event.get("id") or "")
        if not event_id or event_id in targets:
            continue
        kickoff = pd.to_datetime(event.get("date"), utc=True, format="ISO8601",
                                 errors="coerce")
        if pd.isna(kickoff) or kickoff.to_pydatetime() <= now:
            continue
        if best is None or kickoff < best[0]:
            best = (kickoff, event_id)
    return None if best is None else best[1]


def _same_meeting(pending: Pending, event_day: str | None, timezone_name: str) -> bool:
    """Whether a listed event is this pending fixture, not another meeting of the pair.

    **Team names alone are not enough, and it banked one price twice.** A
    fixture list can carry a postponed match under both its old and its new
    date, and on the pair alone the replacement's price was stored as the
    opener of both: Leon v Atletico San Luis, 2026-09-12 and 2026-09-14, one
    Pinnacle event and one Duel event each written under two kickoffs. The
    provider's own kickoff says which meeting it is quoting, as it already does
    for the closes (`capture_close.extract_rows`). A day rather than an instant,
    because the two sources disagree by minutes on the same match.

    An event with no readable kickoff falls back to the pair, the old
    behaviour. Refusing it would stop the capture outright on a provider that
    omits the field, which is a worse failure than the one this prevents.
    """
    if event_day is None:
        return True
    return event_day == local_matchday(pending.fixture.kickoff, timezone_name)


def _row(
    *, fixture: Fixture, book: BookConfig, prices: dict, event: dict, fetched_at: str
) -> dict:
    return {
        # Namespaced per the provider's own convention: the id is part of the
        # dedup key, so a row written under the wrong form is a different row.
        "event_id": capture_store.stored_event_id(
            book.provider, event.get("id", "")),
        "commence_time": stamp(fixture.kickoff),
        "api_home_team": str(event.get("home", event.get("home_team", ""))),
        "api_away_team": str(event.get("away", event.get("away_team", ""))),
        "home_team": fixture.home,
        "away_team": fixture.away,
        "home_odds": prices["home_odds"],
        "draw_odds": prices["draw_odds"],
        "away_odds": prices["away_odds"],
        "bookmaker": book.key,
        "market": "h2h",
        "regions": book.provider,
        "last_update": prices.get("last_update", ""),
        "fetched_at": fetched_at,
    }


# --------------------------------------------------------------------------- #
# odds-api.io: the bet books
# --------------------------------------------------------------------------- #

def _capture_oddsapiio(
    league: str,
    config: LeagueConfig,
    pending: list[Pending],
    *,
    now: datetime,
    dry_run: bool,
    haul: Haul | None = None,
    events_path: str | None = None,
    forced: bool = True,
) -> tuple[list[dict], list[tuple[str, str, str, str]], int]:
    haul = Haul() if haul is None else haul
    if dry_run:
        # "Decide only" has to mean spending nothing, and this provider bills per
        # request including the event listing. The pending set is the decision.
        return [], [], 0

    provider = config.odds.providers["oddsapiio"]
    client = oddsapiio.OddsApiIoClient(
        provider.require("league_slugs"),
        sport=provider.get("sport", "football"),
        base_url=provider.get("base_url", oddsapiio.BASE_URL),
        credential=provider.get("credential", "default"),
    )
    mapping = teams.for_league(league)
    wanted = {p.fixture.key for p in pending}

    def ours(listing: list[dict]) -> bool:
        return any(
            (mapping.to_standard(str(e.get("home") or "")),
             mapping.to_standard(str(e.get("away") or ""))) in wanted
            for e in listing
        )

    fast = not forced and any(b.fast_interval_minutes for b in config.odds.bet_books)
    events_path = events_path or paths.for_league(league).oddsapiio_events_json
    minutes = now.hour * 60 + now.minute
    slot = minutes - minutes % TIMER_TICK_MINUTES
    #: A tick only the fast interval brought here: one request, soonest fixtures.
    between = fast and all(
        slot % b.poll_interval_minutes for p in pending for b in p.missing
        if b.poll_interval_minutes)
    events = _remembered_events(events_path, now) if fast else None
    if events is not None and not between:
        named = {(mapping.to_standard(e["home"]), mapping.to_standard(e["away"]))
                 for e in events["events"]}
        unlisted = [p for p in pending if p.fixture.key not in named]
        age = (now - events["at"]).total_seconds() / 60
        if age >= LISTING_MAX_MINUTES - 1 or (unlisted and age >= LISTING_RETRY_MINUTES - 1):
            events = None
    if events is None:
        try:
            # As far as the furthest-looking book that is owed one: a listing cut at
            # the league's own lookahead would hide what a longer one asks about.
            events = client.upcoming_events(
                max(b.lookahead_days or config.odds.open.lookahead_days
                    for p in pending for b in p.missing),
                slugs=_slug_order(client.league_slugs, pending),
                accept=ours,
            )
        finally:
            # Read off the client, never counted here: the listing walks the
            # league's slugs and is one request or several. See `requests` there.
            haul.requests = client.requests
        if fast and events:
            _remember_events(events_path, events, now)
    else:
        events = events["events"]

    by_key: dict[tuple[str, str], list[dict]] = {}
    unmapped: list[str] = []
    for event in events:
        raw_home = str(event.get("home") or "")
        raw_away = str(event.get("away") or "")
        home = mapping.to_standard(raw_home)
        away = mapping.to_standard(raw_away)
        if home and away:
            by_key.setdefault((home, away), []).append(event)
        else:
            unmapped.append(f"{raw_home} v {raw_away}")
            # Not only in the nothing-matched warning below. A listing where
            # most fixtures match and one club does not used to drop that
            # club's matches without a word, every tick.
            for raw, std in ((raw_home, home), (raw_away, away)):
                if std is None:
                    teams.report_unmapped(league, "odds-api.io event listing", raw)

    matched = []
    for p in pending:
        event = next(
            (e for e in by_key.get(p.fixture.key, ())
             if _same_meeting(p, _event_matchday(e.get("date"), config.timezone),
                              config.timezone)),
            None,
        )
        if event is not None:
            matched.append((p, event))
    if not matched:
        # Say so, and say it with the join that failed. This return spends the
        # listing request, records no unpriced sighting and appends nothing, so
        # without a line here it is indistinguishable from a tick that had
        # nothing to do -- and it repeats every poll interval for as long as the
        # condition lasts. CSL's soft books went six days like this, green the
        # whole way, on `captured: 0` and nothing else.
        #
        # The two names are the diagnosis. A fixture absent from the listing is
        # the provider's to fix; one present but unmapped is a row in
        # team_name_mapping.csv.
        log.warning(
            "%s/oddsapiio: listing has %d event(s), none of the %d pending "
            "fixture(s) among them; pending=%s; unmapped in listing=%s",
            league, len(events), len(pending),
            [p.fixture.label for p in pending], unmapped or "none",
        )
        return haul.rows, haul.unpriced, haul.requests
    if len(matched) < len(pending):
        found = {id(p) for p, _ in matched}
        log.info("%s/oddsapiio: %d of %d pending fixture(s) in the listing; absent=%s",
                 league, len(matched), len(pending),
                 [p.fixture.label for p in pending if id(p) not in found])

    fetched_at = stamp(now)
    budget = config.odds.open.max_requests
    if fast:
        # Two on the book's own slot and one between, so ten minutes cost what a
        # ten-minute poll was already allowed: 3, or 432 a day of the key's 500.
        budget = min(budget, 1 if between else 2)

    ids = [str(event.get("id")) for _, event in matched]
    matched_by_id = {str(event.get("id")): (p, event) for p, event in matched}
    canary = _canary(events, set(ids), now)
    if canary is None:
        batches = client.iter_batches(ids)
    else:
        # One slot per request for the canary, so every request carries it.
        size = oddsapiio.MULTI_BATCH_SIZE - 1
        batches = (ids[i:i + size] + [canary] for i in range(0, len(ids), size))
        log.info("%s/oddsapiio: canary event %s rides with each batch", league, canary)
    if fast:
        # The soonest fixtures are the ones about to open, so they are asked every
        # tick. Whatever is left of a slot's budget goes round the others in turn:
        # in order, the last ones would never be reached.
        batches = list(batches)
        first, rest = batches[:1], batches[1:]
        turn = (slot // 10) % len(rest) if rest else 0
        batches = first + rest[turn:] + rest[:turn]
    #: Fixtures in a batch the endpoint answered with nothing at all. See below.
    blank: list[str] = []
    done = 0
    for batch in batches:
        if haul.requests >= budget:
            log.info("%s/oddsapiio: request budget %d reached (%d spent); %d "
                     "matched fixture(s) left for the next tick",
                     league, budget, haul.requests, len(ids) - done)
            break
        # Each batch is banked into `haul` before the next is asked for, so a
        # 429 or an outage on batch three leaves batches one and two written.
        try:
            quoted = client.multi_odds(
                batch, oddsapiio.books_from_config(config.odds.books))
        finally:
            haul.requests = client.requests
        done += sum(1 for i in batch if i in matched_by_id)
        quoted_by_id = {str(q.get("id", q.get("eventId", ""))): q for q in quoted}

        # **An empty response records nothing.** `odds/multi` omits a book, or
        # the whole event, until a market is posted, so an event missing from a
        # response that carried other events is evidence nobody has priced it.
        # A response carrying nothing at all is not: it is equally what a
        # provider-side blank looks like, and the two are indistinguishable from
        # here. Manufacturing a sighting from it would let a later price be
        # certified `observed` on an outage, which is the one thing this whole
        # mechanism exists to prevent. Withholding costs a `window` proof;
        # inventing costs the series its meaning.
        if not quoted_by_id:
            blank += [
                matched_by_id[i][0].fixture.label for i in batch if i in matched_by_id
            ]
            continue

        for event_id in batch:
            entry = matched_by_id.get(event_id)
            if entry is None:
                continue
            pend, event = entry
            quote = quoted_by_id.get(event_id)
            for book in pend.missing:
                if book.provider != "oddsapiio":
                    continue
                prices = (
                    oddsapiio.extract_ml(
                        quote, oddsapiio.Book(book.provider_name or book.key, book.key)
                    )
                    if quote is not None else None
                )
                if prices is None:
                    # Absent is not an error: it is what "has not opened yet"
                    # looks like, and it is the evidence the opener proof needs.
                    # Absent because the entry omitted this book, and absent
                    # because the response omitted the whole event, mean the same
                    # thing here and are recorded the same way. Only the first
                    # used to be, which is why the polled soft books had earned
                    # `observed` nought times in 117 opening prices.
                    haul.unpriced.append(
                        _sighting(pend.fixture, book, config))
                    continue
                haul.rows.append(_row(fixture=pend.fixture, book=book, prices=prices,
                                      event=event, fetched_at=fetched_at))

    if blank:
        # INFO, not WARNING. Every fixture in a batch being unpriced is ordinary
        # a week out, and a warning that fires on the ordinary case is one nobody
        # reads by the time it matters.
        log.info("%s/oddsapiio: odds/multi returned nothing for a whole batch; "
                 "no sighting recorded for %d fixture(s): %s",
                 league, len(blank), blank)
    return haul.rows, haul.unpriced, haul.requests


# --------------------------------------------------------------------------- #
# The Odds API: the anchor book
# --------------------------------------------------------------------------- #

def _capture_theoddsapi(
    league: str,
    config: LeagueConfig,
    pending: list[Pending],
    books: tuple[BookConfig, ...],
    *,
    now: datetime,
    dry_run: bool,
    haul: Haul | None = None,
) -> tuple[list[dict], list[tuple[str, str, str, str]], int]:
    """One billed request returns the whole slate, so pending only decides
    whether to spend at all."""
    haul = Haul() if haul is None else haul
    provider = config.odds.providers["theoddsapi"]
    credential = books[0].credential
    client = theoddsapi.TheOddsApiClient(
        provider.require("sport_key"),
        credential=credential,
        base_url=provider.get("base_url", theoddsapi.BASE_URL),
        market=provider.get("market", "h2h"),
    )

    quota = client.quota()
    if quota.below(config.odds.quota_floor):
        # Raised, not just logged. A refusal here is indistinguishable in the
        # returned stats from an honest "nothing new to capture" -- same zero
        # rows, same zero requests -- and the workflow step still exits green, so
        # the league silently stops anchoring and nothing downstream notices.
        # That has already happened once: the CSL account sat under its floor for
        # three days and only a human reading the config against the output
        # caught it.
        log.warning("skipping: %s has %s requests left, floor is %d",
                    theoddsapi.key_env_for(credential), quota.remaining,
                    config.odds.quota_floor)
        raise QuotaRefused(
            f"{theoddsapi.key_env_for(credential)} has {quota.remaining} "
            f"requests left, floor is {config.odds.quota_floor}"
        )
    if dry_run:
        return [], [], 0

    haul.requests = 1  # before the call: one that raises may still have billed
    events = client.odds(bookmakers=[b.key for b in books])
    mapping = teams.for_league(league)
    fetched_at = stamp(now)

    # A pair can be pending on two matchdays -- a postponed original and its
    # replacement -- so it maps to a list, and the provider's own kickoff picks.
    wanted: dict[tuple[str, str], list[Pending]] = {}
    for p in pending:
        wanted.setdefault(p.fixture.key, []).append(p)
    priced: set[tuple[str, str, str]] = set()
    #: Pairs the response quotes on a matchday no pending fixture has, and the
    #: days it quotes them on. See the withholding below.
    elsewhere: dict[tuple[str, str], set[str]] = {}

    for record in theoddsapi.iter_prices(events):
        home = mapping.to_standard(str(record["api_home_team"]))
        away = mapping.to_standard(str(record["api_away_team"]))
        day = _event_matchday(record["commence_time"], config.timezone)
        pend = next(
            (p for p in wanted.get((home, away), ())
             if _same_meeting(p, day, config.timezone)),
            None,
        ) if home and away else None
        if pend is None:
            if (home, away) in wanted:
                elsewhere.setdefault((home, away), set()).add(str(day))
            continue
        book = next((b for b in pend.missing if b.key == record["bookmaker"]), None)
        if book is None:
            continue  # this book already has an open: the per-book gate
        outcomes = record["outcomes"]
        prices = {
            "home_odds": outcomes.get(record["api_home_team"]),
            "draw_odds": outcomes.get("Draw"),
            "away_odds": outcomes.get(record["api_away_team"]),
            "last_update": record["last_update"],
        }
        if not all(prices[k] for k in ("home_odds", "draw_odds", "away_odds")):
            continue
        priced.add((pend.fixture.home, pend.fixture.away, book.key))
        haul.rows.append(_row(fixture=pend.fixture, book=book, prices=prices,
                              event={"id": record["event_id"],
                                     "home": record["api_home_team"],
                                     "away": record["api_away_team"]},
                              fetched_at=fetched_at))

    # **An event we cannot name proves nothing about the fixture it may be.** A
    # pending fixture missing from the response is recorded as unpriced, which is
    # what later certifies its price `observed`. If the fixture is in the
    # response under a name the mapping does not know, it looks missing while
    # the book is quoting it -- and every tick until the mapping is fixed would
    # bank a fresh sighting, so the first price taken afterwards, however late,
    # would pass as the opener. A fixture that could be the unnamed event is
    # therefore withheld: each side that does map must match it, and an event
    # with neither side mapped could be any of them.
    unnamed = []
    for event in events or []:
        raw_home = str(event.get("home_team") or "")
        raw_away = str(event.get("away_team") or "")
        home = mapping.to_standard(raw_home)
        away = mapping.to_standard(raw_away)
        if not (home and away):
            unnamed.append((raw_home, raw_away, home, away))
    withheld = {
        p.fixture.key for p in pending
        if any((h is None or h == p.fixture.home) and (a is None or a == p.fixture.away)
               for _, _, h, a in unnamed)
    }
    # **Nor does a quote for the pairing on another day.** The book is pricing
    # this pairing; the meeting check refuses the price because the days
    # disagree, and that refusal is right, but the fixture is not unpriced. The
    # watch keys on the pairing without its date, so a sighting minted here is
    # one the corrected fixture inherits, and its first price would pass as
    # `observed` however late it came. On 2026-11-24 SofaScore held placeholder
    # dates for four Apertura quarterfinals that Pinnacle was quoting on the
    # real ones, and all four were recorded unpriced.
    for key in elsewhere:
        mine = sorted(local_matchday(p.fixture.kickoff, config.timezone)
                      for p in wanted[key])
        if key not in _priced_pairs(priced):
            log.warning(
                "%s/theoddsapi: %s v %s is quoted on %s but pending on %s; no "
                "unpriced sighting recorded -- the schedule's date may be wrong",
                league, key[0], key[1], sorted(elsewhere[key]), mine,
            )
        withheld.add(key)
    if unnamed:
        log.warning(
            "%s/theoddsapi: unmapped team(s) in the response %s; no unpriced sighting "
            "recorded for %s -- add them to the league's team mapping",
            league, [f"{h} v {a}" for h, a, _, _ in unnamed],
            sorted(f"{h} v {a}" for h, a in withheld) or "none",
        )

    # Into `haul` only now. `priced` is incomplete until the whole response is
    # read, and a sighting taken from a half-read one could mark unpriced a book
    # this very response quoted -- which would certify its next price `observed`.
    unpriced = [
        _sighting(p.fixture, b, config)
        for p in pending for b in p.missing
        if b in books and (p.fixture.home, p.fixture.away, b.key) not in priced
        and p.fixture.key not in withheld
    ]
    haul.unpriced.extend(unpriced)
    if not events:
        # INFO, not WARNING, and the sightings stand. Between rounds the book has
        # simply priced nothing yet, and that is the observation the opener proof
        # needs: withholding it would leave every round opening from an empty
        # slate with the weak proof, and the anchor gate refuses those. Logged so
        # that a run of empty responses while the book is known to be quoting
        # can be seen for what it is.
        log.info("%s/theoddsapi: the response carried no events; recorded %d "
                 "unpriced sighting(s)", league, len(unpriced))
    return haul.rows, haul.unpriced, haul.requests


# --------------------------------------------------------------------------- #
# PinnAPI: the anchor book, from Pinnacle's own feed (D49)
# --------------------------------------------------------------------------- #

def _identify(event: dict, pending: list[Pending], mapping, timezone_name: str
              ) -> tuple[str | None, str | None]:
    """The event's clubs, naming an unmapped one from the schedule when it is certain.

    A club plays once a day. So inside the league's own events, one club we can
    name, on its own side, on the matchday of a fixture we are waiting for, *is*
    that fixture, however the feed spells the opponent. Anything less stays
    unnamed. PinnAPI's spellings were known for 5 of 19 clubs when the anchor
    moved here, and the alternative was to refuse the opener of every fixture
    whose name was still missing.
    """
    home = mapping.to_standard(str(event.get("home") or ""))
    away = mapping.to_standard(str(event.get("away") or ""))
    if bool(home) == bool(away):
        return home, away
    day = _event_matchday(event.get("starts"), timezone_name)
    if day is None:
        return home, away
    fits = {p.fixture.key for p in pending
            if (p.fixture.home == home if home else p.fixture.away == away)
            and local_matchday(p.fixture.kickoff, timezone_name) == day}
    return fits.pop() if len(fits) == 1 else (home, away)


def _capture_pinnapi(
    league: str,
    config: LeagueConfig,
    pending: list[Pending],
    books: tuple[BookConfig, ...],
    *,
    now: datetime,
    dry_run: bool,
    haul: Haul | None = None,
    listing_path: str | None = None,
) -> tuple[list[dict], list[tuple[str, str, str, str]], int]:
    """Pinnacle's openers from PinnAPI. One request covers every league.

    Raises when the feed cannot be believed (`pinnapi.require_healthy`): nothing
    in such a payload is a sighting, and the caller asks the fallback instead.

    **A healthy feed with none of the league's events is evidence.** Between
    rounds Pinnacle takes the league down, and every round then opens from an
    empty slate; withholding those sightings would refuse the first opener of
    each. What would make it a lie is the league being filed somewhere else, so
    with no league events the whole listing is searched for the pending pairings,
    and one found elsewhere is withheld.
    """
    haul = Haul() if haul is None else haul
    if dry_run:
        return [], [], 0
    provider = config.odds.providers["pinnapi"]
    payload, haul.requests = pinnapi.soccer_snapshot(now)
    pinnapi.require_healthy(payload)

    zone = config.timezone
    mapping = teams.for_league(league)
    events = pinnapi.league_events(payload, league_id=provider.get("league_id"),
                                   league_name=provider.get("league_name"))
    listing_path = listing_path or paths.for_league(league).pinnacle_listing_json
    listing = pinnacle_listing.remember(
        pinnacle_listing.load(listing_path), events, now=now,
        day_of=lambda starts: _event_matchday(starts, zone))
    pinnacle_listing.save(listing_path, listing)
    withheld: set[tuple[str, str]] = set()
    if not events:
        wanted = {p.fixture.key for p in pending}
        strays: dict[tuple[str, str], set[str]] = {}
        for event in payload["events"]:
            key = (mapping.to_standard(str(event.get("home") or "")),
                   mapping.to_standard(str(event.get("away") or "")))
            if key in wanted:
                strays.setdefault(key, set()).add(str(event.get("league_name")))
        withheld |= set(strays)
        if strays:
            log.warning("%s/pinnapi: no %s events, but pending pairings are listed "
                        "under %s; no unpriced sighting recorded for them -- the "
                        "league may have been refiled", league,
                        provider.get("league_name"), strays)
        else:
            log.info("%s/pinnapi: %s is not up in a listing of %d events; nothing of "
                     "it is priced yet", league, provider.get("league_name"),
                     len(payload["events"]))

    by_pair: dict[tuple[str, str], list[tuple[dict, str | None]]] = {}
    unnamed: list[tuple[str | None, str | None]] = []
    for event in events:
        for raw in (event.get("home"), event.get("away")):
            if mapping.to_standard(str(raw or "")) is None:
                teams.report_unmapped(league, "PinnAPI", str(raw))
        home, away = _identify(event, pending, mapping, zone)
        if home and away:
            by_pair.setdefault((home, away), []).append(
                (event, _event_matchday(event.get("starts"), zone)))
        else:
            unnamed.append((home, away))

    fetched_at = stamp(now)
    for p in pending:
        fixture = p.fixture
        listed = by_pair.get(fixture.key, [])
        # Priced first: Pinnacle can hold a placeholder beside the real listing.
        mine = [e for e, day in listed if _same_meeting(p, day, zone)]
        event = next((e for e in mine if pinnapi.moneyline(e)), None)
        owed = [b for b in p.missing if b in books]
        if event is not None:
            day = local_matchday(fixture.kickoff, zone)
            first = pinnacle_listing.first_priced(
                listing, mine, day)
            if first is not None and first["first_priced_at"] < fetched_at:
                # Pinnacle opened this before our schedule was asking about it, and
                # the listing's memory saw that happen. The opener is that price at
                # that time, not today's.
                log.info("%s/pinnapi: %s was first priced at %s, before it was being "
                         "asked about; that price is the opener", league, fixture.label,
                         first["first_priced_at"])
                home_odds, draw_odds, away_odds = first["odds"]
                haul.recalled += [(
                    _row(fixture=fixture, book=book, fetched_at=first["first_priced_at"],
                         event={"id": first["event_id"], "home": first["home"],
                                "away": first["away"]},
                         prices={"home_odds": home_odds, "draw_odds": draw_odds,
                                 "away_odds": away_odds,
                                 "last_update": first["first_priced_at"]}),
                    _sighting(fixture, book, config), first["last_absent_at"])
                    for book in owed]
                continue
            home_odds, draw_odds, away_odds = pinnapi.moneyline(event)
            for book in owed:
                if first is not None and first["last_absent_at"]:
                    haul.recalled.append(
                        ({}, _sighting(fixture, book, config), first["last_absent_at"]))
                haul.rows.append(_row(
                    fixture=fixture, book=book, fetched_at=fetched_at,
                    event={"id": event.get("event_id"), "home": event.get("home"),
                           "away": event.get("away")},
                    # The feed carries no time for a price, only for the
                    # response, so when we read it is the honest answer.
                    prices={"home_odds": home_odds, "draw_odds": draw_odds,
                            "away_odds": away_odds, "last_update": fetched_at}))
            continue
        if listed and not mine:
            log.warning("%s/pinnapi: %s is listed on %s but pending on %s; no "
                        "unpriced sighting recorded -- the schedule's date may be "
                        "wrong", league, fixture.label,
                        sorted({str(day) for _, day in listed}),
                        local_matchday(fixture.kickoff, zone))
            continue
        if fixture.key in withheld or any(
            (h is None or h == fixture.home) and (a is None or a == fixture.away)
            for h, a in unnamed
        ):
            continue
        haul.unpriced.extend(_sighting(fixture, b, config) for b in owed)
    return haul.rows, haul.unpriced, haul.requests


def _capture_fallback(
    league: str,
    config: LeagueConfig,
    pending: list[Pending],
    *,
    now: datetime,
    dry_run: bool,
    force: bool,
) -> Haul | None:
    """Ask the books' fallback provider, or ``None`` when it is not its turn.

    **Its prices are taken and its silences are not.** The Odds API listed a
    fixture unpriced for hours after Pinnacle had opened it (D48), and a sighting
    like that is what certified a late price as the opener. Discarded here, a
    price it does return is judged against the last time the *primary* saw the
    fixture unpriced.
    """
    minutes = now.hour * 60 + now.minute
    slot = minutes - minutes % TIMER_TICK_MINUTES
    asked = {
        b.key: replace(b, provider=b.fallback_provider, fallback_provider="",
                       fallback_interval_minutes=None)
        for p in pending for b in p.missing
        if b.fallback_provider == "theoddsapi"
        and (force or slot % b.fallback_interval_minutes == 0)
    }
    owed = [Pending(p.fixture, tuple(asked[b.key] for b in p.missing if b.key in asked))
            for p in pending]
    owed = [p for p in owed if p.missing]
    if not owed:
        return None
    haul = Haul()
    haul.rows, _, haul.requests = _capture_theoddsapi(
        league, config, owed, tuple(asked.values()), now=now, dry_run=dry_run)
    haul.unpriced = []
    haul.fallback = True
    return haul


def woken_by_bet_opens(
    league: str,
    config: LeagueConfig,
    provider: str,
    opened: dict[tuple[str, str, str], set[str]],
    *,
    already: tuple[BookConfig, ...],
    now: datetime,
    history_path: str | None = None,
    fixtures_path: str | None = None,
) -> tuple[BookConfig, ...]:
    """Books that follow the bet books and should be asked this tick, off schedule.

    A bet book opening a fixture is the moment the market on it starts, and the
    follower may open minutes later: waiting for its own slot -- two hours for
    Liga MX's Pinnacle -- would leave exactly the gap in which it is seen priced
    without ever having been seen unpriced, and its opener refused (D47). So the
    first bet-book opener of a fixture the follower still owes asks the follower
    at once.

    Spend is bounded by the trigger: only opens captured *this tick* count, and a
    fixture has one first bet-book opener per book, so this fires a handful of
    times a round rather than every tick. One request covers the whole league.
    """
    if not opened:
        return ()
    candidates = tuple(
        b for b in books_for(config, provider)
        if b.watch_after_bet_open and b not in already
    )
    if not candidates:
        return ()
    fresh = {key for key, books in opened.items() if bet_opened(books, config)}
    if not fresh:
        return ()
    pending = pending_fixtures(
        league, config, books=candidates, now=now,
        history_path=history_path, fixtures_path=fixtures_path, opened=opened,
    )
    owed = {
        b.key
        for p in pending
        if (*p.fixture.key, local_matchday(p.fixture.kickoff, config.timezone)) in fresh
        for b in p.missing
    }
    return tuple(b for b in candidates if b.key in owed)


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #

def capture_opens(
    league: str,
    config: LeagueConfig,
    *,
    providers: tuple[str, ...] = PROVIDER_ORDER,
    ignore_schedule: bool = False,
    trigger: str = "schedule",
    now: datetime | None = None,
    dry_run: bool = False,
    history_path: str | None = None,
    watch_path: str | None = None,
    fixtures_path: str | None = None,
    listing_path: str | None = None,
    events_path: str | None = None,
) -> dict[str, int]:
    """One capture tick. Returns what it did.

    ``providers`` selects which books to poll, because they run on different
    cadences: the bet books are cheap enough to poll every few minutes while the
    anchor is metered by the month. The schedule itself lives in the workflow,
    not here.

    ``trigger`` says who asked. A manual fetch (the board's Fetch button) is the
    same capture in every respect -- same pending set, same quota floor, same
    unpriced sightings, same proof -- and differs only in the ``capture_reason``
    it leaves, so a price it took can be told apart afterwards.
    """
    if trigger not in TRIGGERS:
        raise ValueError(f"unknown capture trigger {trigger!r}; one of {TRIGGERS}")
    now = now or datetime.now(timezone.utc)
    lp = paths.for_league(league)
    # Beside the history in use, so a replay on copies never writes the live ones.
    beside = os.path.dirname(history_path) if history_path else lp.root
    listing_path = listing_path or os.path.join(
        beside, os.path.basename(lp.pinnacle_listing_json))
    events_path = events_path or os.path.join(
        beside, os.path.basename(lp.oddsapiio_events_json))
    history_path = history_path or lp.capture_history_csv
    watch_path = watch_path or lp.capture_watch_csv
    stats = {"pending": 0, "captured": 0, "appended": 0, "unpriced": 0,
             "requests": 0, "refused": 0}

    hauls: list[Haul] = []
    refusals: list[str] = []

    # **What was captured is written whatever happens after it.** The loop is
    # inside `try` and the write is in `finally`, so an error from either
    # provider -- caught below or not -- costs only what it interrupted. It used
    # to cost the tick: rows were gathered across both providers and written
    # once at the end, so an outage on the second provider threw away the
    # first provider's openers along with its own, and a 429 on a later
    # odds/multi batch threw away the earlier batches. The error still
    # propagates after the write, so the step fails exactly as before.
    try:
        for provider in providers:
            if not books_for(config, provider):
                continue
            books = (books_for(config, provider) if ignore_schedule
                     else books_due(config, provider, now))
            woken = ()
            # What the providers before this one found, not yet written.
            opened = opened_in([r for h in hauls for r in h.rows], config)
            if not ignore_schedule:
                woken = woken_by_bet_opens(
                    league, config, provider, opened, already=books, now=now,
                    history_path=history_path, fixtures_path=fixtures_path,
                )
                if woken:
                    log.info("%s/%s: %s not due, asked now: a bet book has just "
                             "opened a fixture it still owes (D47)", league, provider,
                             ", ".join(b.key for b in woken))
                    books = books + woken
            if not books:
                log.info("%s/%s: not due this tick, spending nothing", league, provider)
                continue
            pending = pending_fixtures(
                league, config, books=books, now=now,
                history_path=history_path, fixtures_path=fixtures_path,
                opened=opened,
            )
            stats["pending"] += len(pending)
            if not pending and not (provider == "pinnapi" and not dry_run and _in_season(
                    league, now, history_path, fixtures_path)):
                log.info("%s/%s: nothing pending, spending nothing", league, provider)
                continue
            haul = Haul()
            hauls.append(haul)
            try:
                if provider == "oddsapiio":
                    rows, unpriced, used = _capture_oddsapiio(
                        league, config, pending, now=now, dry_run=dry_run, haul=haul,
                        events_path=events_path, forced=ignore_schedule)
                elif provider == "pinnapi":
                    rows, unpriced, used = _capture_pinnapi(
                        league, config, pending, books, now=now, dry_run=dry_run,
                        haul=haul, listing_path=listing_path)
                else:
                    rows, unpriced, used = _capture_theoddsapi(
                        league, config, pending, books, now=now, dry_run=dry_run,
                        haul=haul)
                # The return is the contract and `haul` is how a partial result
                # survives an error, so on success the return is what counts.
                haul.rows, haul.unpriced, haul.requests = rows, unpriced, used
            except (pinnapi.RateLimited, pinnapi.Unavailable, http.HttpError) as exc:
                if provider != "pinnapi":
                    raise
                # Blind, not idle: this tick saw nothing it may believe. The
                # fallback can still bank a price; the primary's own silence
                # leaves the proof to lapse, which is what a gap should do.
                log.warning("%s/pinnapi: cannot answer, %s; no sighting recorded",
                            league, exc)
                try:
                    spare = _capture_fallback(
                        league, config, pending, now=now, dry_run=dry_run,
                        force=ignore_schedule or bool(woken))
                except (QuotaRefused, http.HttpError) as spare_exc:
                    log.warning("%s: the anchor's fallback cannot answer either, %s",
                                league, spare_exc)
                    stats["refused"] += 1
                    continue
                if spare is None:
                    log.info("%s: the anchor's fallback is not due this tick", league)
                    stats["refused"] += 1
                else:
                    hauls.append(spare)
                    log.info("%s: the anchor's fallback returned %d opener(s)",
                             league, len(spare.rows))
                continue
            except (QuotaRefused, oddsapiio.RateLimited) as exc:
                # One provider being out of credit must not stop the other: the
                # soft books and the anchor are different accounts, and losing
                # both because one is spent would turn a degraded tick into a
                # dead one.
                #
                # A rate limit is the same shape and belongs here rather than in
                # a traceback. It used to escape, failing the step after fifteen
                # minutes of blind backoff, which held the shared concurrency
                # group and cancelled the ticks behind it. Whatever it
                # interrupted is lost; whatever came before it is in `haul` and
                # is written below.
                log.warning("%s/%s: refused, %s; keeping %d row(s) and %d unpriced "
                            "sighting(s) taken before it", league, provider, exc,
                            len(haul.rows), len(haul.unpriced))
                stats["refused"] += 1
                refusals.append(f"{provider}: {exc}")
                continue
            except Exception as exc:
                log.error("%s/%s: failed, %s: %s; writing the %d row(s) and %d "
                          "unpriced sighting(s) taken before it, then failing the "
                          "tick", league, provider, type(exc).__name__, exc,
                          len(haul.rows), len(haul.unpriced))
                raise
    finally:
        recalled = [x for h in hauls for x in h.recalled]
        all_rows = [r for h in hauls for r in h.rows] + [r for r, _, _ in recalled if r]
        all_unpriced = [u for h in hauls for u in h.unpriced]
        stats["requests"] = sum(h.requests for h in hauls)
        stats["captured"] = len(all_rows)
        stats["unpriced"] = len(all_unpriced)
        if not dry_run:
            if all_unpriced:
                capture_watch.record_unpriced(
                    all_unpriced, path=watch_path,
                    observed_at=stamp(now),
                )
            for _, sighting, seen_at in recalled:
                if seen_at:
                    capture_watch.record_recalled(sighting, path=watch_path,
                                                  observed_at=seen_at)
            for row, _, _ in recalled:
                if row:
                    _, appended = capture_store.append_snapshots(
                        pd.DataFrame([row]), path=history_path, snapshot_type="open",
                        capture_reason=(f"first-seen open price @ {row['fetched_at']}"
                                        f"{RECALLED_REASON_SUFFIX} {stamp(now)}"))
                    stats["appended"] += appended
            for fallback in (False, True):
                rows = [r for h in hauls if h.fallback is fallback for r in h.rows]
                if not rows:
                    continue
                _, appended = capture_store.append_snapshots(
                    pd.DataFrame(rows),
                    path=history_path,
                    snapshot_type="open",
                    capture_reason=(
                        f"first-seen open price @ {stamp(now)}"
                        + (FALLBACK_REASON_SUFFIX if fallback else "")
                        + (MANUAL_REASON_SUFFIX if trigger == TRIGGER_MANUAL else "")
                    ),
                )
                stats["appended"] += appended
    return stats
