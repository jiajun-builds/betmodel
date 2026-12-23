"""Opening-line capture: the pending set and the per-book gate.

The gate is the whole defence of the opening-line series. Two books do not open
together, so a request made because one is missing also returns the other's
*current* price, and storing that as an open would overwrite a genuine opening
line with a mid-market one. Dedup cannot help: one book stamps every fixture
with a shared feed-refresh timestamp, so its last_update moves regardless.
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from betmodel.config import load_league
from betmodel.odds import capture_open as co
from betmodel.odds import capture_store
from betmodel.providers import oddsapiio, theoddsapi

NOW = datetime(2026, 8, 28, 9, 0, tzinfo=timezone.utc)


def _fixtures(tmp_path, rows):
    path = tmp_path / "upcoming.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Home", "Away", "kickoff_utc"])
        writer.writeheader()
        for home, away, kickoff in rows:
            writer.writerow({
                "Home": home, "Away": away,
                "kickoff_utc": kickoff.isoformat().replace("+00:00", "Z"),
            })
    return str(path)


def _history(tmp_path, rows):
    path = str(tmp_path / "history.csv")
    if rows:
        capture_store.append_snapshots(
            pd.DataFrame(rows), path=path, snapshot_type="open"
        )
    return path


def _open_row(home, away, book, kickoff=None):
    # The kickoff must be the fixture's own: the pending gate keys on the local
    # matchday, so a row filed under a different day is a different fixture.
    kickoff = kickoff or (NOW + timedelta(days=3))
    return {
        "event_id": f"{home}-{away}-{book}",
        "commence_time": kickoff.isoformat().replace("+00:00", "Z"),
        "api_home_team": home, "api_away_team": away,
        "home_team": home, "away_team": away,
        "home_odds": "2.1", "draw_odds": "3.3", "away_odds": "3.4",
        "bookmaker": book, "market": "h2h", "regions": "oddsapiio",
        "last_update": "2026-08-20T10:00:00Z", "fetched_at": "2026-08-20T10:00:05Z",
    }


def _pending(tmp_path, fixtures, history, league="csl"):
    config = load_league(league)
    return co.pending_fixtures(
        league, config,
        books=co.books_for(config, "oddsapiio"),
        now=NOW,
        fixtures_path=_fixtures(tmp_path, fixtures),
        history_path=_history(tmp_path, history),
    )


# --------------------------------------------------------------------------- #
# the per-book gate
# --------------------------------------------------------------------------- #

def test_a_book_that_already_has_an_open_is_not_asked_again(tmp_path):
    """The invariant that stops a mid-market price overwriting an opener."""
    pending = _pending(
        tmp_path,
        [("A", "B", NOW + timedelta(days=3))],
        [_open_row("A", "B", "duel")],
    )
    assert len(pending) == 1
    assert [b.key for b in pending[0].missing] == ["onexbet"], (
        "duel already opened this fixture and must not be requested again"
    )


def test_a_fixture_with_every_book_captured_is_not_pending_at_all(tmp_path):
    pending = _pending(
        tmp_path,
        [("A", "B", NOW + timedelta(days=3))],
        [_open_row("A", "B", "duel"), _open_row("A", "B", "onexbet")],
    )
    assert pending == []


# --------------------------------------------------------------------------- #
# what is pending
# --------------------------------------------------------------------------- #

def test_a_started_match_is_dropped(tmp_path):
    """Its pre-match line is gone, and keeping it pending burns a request every
    tick forever."""
    assert _pending(tmp_path, [("A", "B", NOW - timedelta(hours=1))], []) == []


def test_a_fixture_beyond_the_lookahead_is_not_pending_yet(tmp_path):
    """Without this, a league that publishes its whole season keeps every fixture
    pending forever and spends the cap on matches months away."""
    far = NOW + timedelta(days=load_league("csl").odds.open.lookahead_days + 5)
    assert _pending(tmp_path, [("A", "B", far)], []) == []


def test_the_anchor_window_covers_a_whole_round_before_pinnacle_posts_it(tmp_path):
    """Pinnacle posts a round at once, so the window must reach its last match.

    Replays Liga MX round 11, after an international break. Pinnacle was last
    confirmed unpriced at 2026-10-02T02:01Z and had the round up by 04:01Z. A
    fixture not pending on that tick is never seen unpriced, so its opener can
    only earn `window` and the anchor gate refuses it. Under the old 8-day window
    that was every fixture but the first, and all seven that were published.
    """
    config = load_league("ligamx")
    last_unpriced = datetime(2026, 10, 2, 2, 0, tzinfo=timezone.utc)
    round_11 = [
        ("Puebla", "Leon", datetime(2026, 10, 10, 1, 0, tzinfo=timezone.utc)),
        ("Tigres UANL", "Toluca", datetime(2026, 10, 10, 3, 0, tzinfo=timezone.utc)),
        ("FC Juarez", "Tijuana", datetime(2026, 10, 10, 23, 0, tzinfo=timezone.utc)),
        ("Atlas", "Guadalajara", datetime(2026, 10, 11, 1, 0, tzinfo=timezone.utc)),
        ("Club America", "Monterrey", datetime(2026, 10, 11, 3, 10, tzinfo=timezone.utc)),
        ("Pachuca", "Necaxa", datetime(2026, 10, 11, 23, 10, tzinfo=timezone.utc)),
        ("UNAM Pumas", "Cruz Azul", datetime(2026, 10, 12, 1, 15, tzinfo=timezone.utc)),
    ]
    pending = co.pending_fixtures(
        "ligamx", config,
        books=(config.odds.book("pinnacle"),),
        now=last_unpriced,
        fixtures_path=_fixtures(tmp_path, round_11),
        history_path=_history(tmp_path, []),
    )
    anchor = config.signals.debias.anchor_book
    waiting = {p.fixture.key for p in pending if anchor in [b.key for b in p.missing]}
    assert waiting == {(h, a) for h, a, _ in round_11}


def test_pending_is_ordered_soonest_first(tmp_path):
    """An overflowing set must spend its budget on the lines opening now."""
    pending = _pending(tmp_path, [
        ("C", "D", NOW + timedelta(days=9)),
        ("A", "B", NOW + timedelta(days=2)),
        ("E", "F", NOW + timedelta(days=5)),
    ], [])
    assert [p.fixture.home for p in pending] == ["A", "E", "C"]


# --------------------------------------------------------------------------- #
# spending
# --------------------------------------------------------------------------- #

def test_an_idle_tick_spends_nothing(tmp_path):
    """Most ticks are idle, so this is the property the whole budget rests on."""
    config = load_league("csl")
    stats = co.capture_opens(
        "csl", config, providers=("oddsapiio",),
        now=NOW,
        fixtures_path=_fixtures(tmp_path, [("A", "B", NOW - timedelta(days=1))]),
        history_path=_history(tmp_path, []),
        watch_path=str(tmp_path / "watch.csv"),
    )
    assert stats == {"pending": 0, "captured": 0, "appended": 0, "unpriced": 0,
                     "requests": 0, "refused": 0}


def test_a_dry_run_decides_without_spending(tmp_path):
    """This provider bills per request, including the event listing, so "decide
    only" has to mean touching neither endpoint."""
    stats = co.capture_opens(
        "csl", load_league("csl"), providers=("oddsapiio",), dry_run=True, now=NOW,
        fixtures_path=_fixtures(tmp_path, [("A", "B", NOW + timedelta(days=2))]),
        history_path=_history(tmp_path, []),
        watch_path=str(tmp_path / "watch.csv"),
    )
    assert stats["pending"] == 1
    assert stats["requests"] == 0


# --------------------------------------------------------------------------- #
# credentials
# --------------------------------------------------------------------------- #

def test_each_league_names_its_own_odds_api_io_key():
    """A key is entitled to a fixed, small number of bookmakers, and the two
    leagues bet three distinct books between them, so they cannot share one."""
    creds = {
        lg: load_league(lg).odds.providers["oddsapiio"].require("credential")
        for lg in ("csl", "ligamx")
    }
    assert creds["csl"] != creds["ligamx"]
    assert oddsapiio.key_env_for(creds["csl"]) == "ODDS_API_IO_KEY_CSL"
    assert oddsapiio.key_env_for(creds["ligamx"]) == "ODDS_API_IO_KEY_LIGAMX"


def test_a_named_credential_falls_back_to_the_shared_key(monkeypatch):
    monkeypatch.delenv("ODDS_API_IO_KEY_CSL", raising=False)
    monkeypatch.setenv("ODDS_API_IO_KEY", "shared")
    assert oddsapiio.api_key("csl") == "shared"


def test_an_account_under_its_floor_is_a_refusal_not_an_empty_tick(tmp_path, monkeypatch):
    """The two look identical in the numbers, and only one of them is fine.

    A refused tick returns no rows and spends no requests, exactly like a tick
    with nothing to do, and the workflow step exits green either way. That is how
    the CSL anchor stopped being captured for three days without anything
    noticing. `refused` is what tells them apart.
    """
    def _refuse(*args, **kwargs):
        raise co.QuotaRefused("THE_ODDS_API_KEY_CSL has 48 requests left, floor is 50")

    monkeypatch.setattr(co, "_capture_theoddsapi", _refuse)
    config = load_league("csl")
    stats = co.capture_opens(
        "csl", config, providers=("theoddsapi",),
        now=NOW, ignore_schedule=True,
        fixtures_path=_fixtures(tmp_path, [("A", "B", NOW + timedelta(days=2))]),
        history_path=_history(tmp_path, []),
        watch_path=str(tmp_path / "watch.csv"),
    )
    assert stats["refused"] == 1
    assert stats["captured"] == 0 and stats["requests"] == 0


def test_one_provider_running_out_does_not_take_the_other_down(tmp_path, monkeypatch):
    """The soft books and the anchor are different accounts. Losing both because
    one is spent would turn a degraded tick into a dead one."""
    def _refuse(*args, **kwargs):
        raise co.QuotaRefused("out of credit")

    seen = []

    def _soft(league, config, pending, **kwargs):
        seen.append("oddsapiio")
        return [], [], 1

    monkeypatch.setattr(co, "_capture_theoddsapi", _refuse)
    monkeypatch.setattr(co, "_capture_oddsapiio", _soft)
    stats = co.capture_opens(
        "csl", load_league("csl"), providers=("theoddsapi", "oddsapiio"),
        now=NOW, ignore_schedule=True,
        fixtures_path=_fixtures(tmp_path, [("A", "B", NOW + timedelta(days=2))]),
        history_path=_history(tmp_path, []),
        watch_path=str(tmp_path / "watch.csv"),
    )
    assert seen == ["oddsapiio"], "the healthy provider still ran"
    assert stats["refused"] == 1 and stats["requests"] == 1


# --------------------------------------------------------------------------- #
# a spent request that answers nothing must say so
# --------------------------------------------------------------------------- #

class _StubClient:
    """Stands in for the odds-api.io client, spending nothing."""

    def __init__(self, events, quoted=None):
        self._events = events
        self._quoted = quoted or []
        self.batches: list[list[str]] = []
        #: What the real client counts at the wire; one per call here.
        self.requests = 0

    league_slugs = ("regular",)

    def upcoming_events(self, lookahead_days, *, slugs=None, accept=None):
        self.requests += 1
        return self._events

    def iter_batches(self, event_ids):
        for i in range(0, len(event_ids), 10):
            yield list(event_ids[i:i + 10])

    def multi_odds(self, event_ids, books):
        self.requests += 1
        self.batches.append(list(event_ids))
        return [q for q in self._quoted if str(q.get("id")) in set(event_ids)]


def _one_pending(tmp_path):
    return _pending(
        tmp_path,
        [("Wuhan Three Towns", "Henan Songshan Longmen", NOW + timedelta(days=6))],
        [],
    )


def _run(monkeypatch, tmp_path, client):
    monkeypatch.setattr(oddsapiio, "OddsApiIoClient", lambda *a, **k: client)
    return co._capture_oddsapiio(
        "csl", load_league("csl"), _one_pending(tmp_path), now=NOW, dry_run=False,
    )


def test_a_listing_without_our_fixtures_says_so(monkeypatch, tmp_path, caplog):
    """Six days of CSL blackout printed `captured: 0` and nothing else.

    The request is spent, no unpriced sighting is recorded, and the tick is
    indistinguishable from one that had nothing to do -- every ten minutes, for
    as long as it lasts. The names are the diagnosis, so they are in the line.
    """
    client = _StubClient([{"id": "1", "home": "Some Other", "away": "Fixture"}])
    with caplog.at_level("WARNING"):
        rows, unpriced, used = _run(monkeypatch, tmp_path, client)
    assert (rows, unpriced, used) == ([], [], 1)
    assert client.batches == [], "nothing matched, so nothing should be asked"
    message = caplog.text
    assert "none of the" in message
    assert "Wuhan Three Towns v Henan Songshan Longmen" in message


def test_a_listing_name_our_mapping_cannot_resolve_is_named(monkeypatch, tmp_path, caplog):
    """The other half of the diagnosis, and the half we can actually fix."""
    client = _StubClient([{"id": "1", "home": "Wuhan Yangtze", "away": "Henan FC"}])
    with caplog.at_level("WARNING"):
        _run(monkeypatch, tmp_path, client)
    assert "Wuhan Yangtze v Henan FC" in caplog.text


def test_a_whole_batch_coming_back_empty_records_no_sighting(monkeypatch, tmp_path, caplog):
    """Indistinguishable from a provider-side blank, so it proves nothing.

    An unpriced sighting is what lets a later price be certified `observed`.
    Minting one from an empty response would certify a price captured after an
    outage as the book's opener, which is exactly the failure the proof exists
    to prevent. Withholding costs a weaker proof; inventing costs the series.
    """
    event = {"id": "7", "home": "Wuhan Three Towns", "away": "Henan Songshan Longmen"}
    client = _StubClient([event], quoted=[])
    with caplog.at_level("INFO"):
        rows, unpriced, _ = _run(monkeypatch, tmp_path, client)
    assert (rows, unpriced) == ([], [])
    assert client.batches == [["7"]], "it was asked about"
    assert "returned nothing for a whole batch" in caplog.text
    assert "WARNING" not in caplog.text, "ordinary a week out; must not cry wolf"


def _listed(event_id, home, away, kickoff):
    return {"id": event_id, "home": home, "away": away,
            "date": kickoff.isoformat().replace("+00:00", "Z")}


def _priced_entry(event_id):
    return {"id": event_id, "bookmakers": {"Duel": [{
        "name": oddsapiio.ML_MARKET, "odds": [{"home": 1.9, "draw": 3.5, "away": 4.0}],
        "updatedAt": "2026-08-28T08:00:00Z"}]}}


TARGET = ("Wuhan Three Towns", "Henan Songshan Longmen")


def test_a_priced_canary_turns_an_all_unpriced_batch_into_evidence(monkeypatch, tmp_path):
    """The batch a week out, where nobody has priced anything, used to come back
    empty and record nothing. Duel's last sighting then went stale for hours and
    its opener failed the proof's gap check: 8 of 39 Liga MX openers in October
    were `observed`. A listed event that is already priced rides along, so the
    provider's answer is non-empty and the target's absence means unpriced."""
    events = [_listed("7", *TARGET, NOW + timedelta(days=6)),
              _listed("99", "Shanghai Port", "Beijing Guoan", NOW + timedelta(hours=20))]
    client = _StubClient(events, quoted=[_priced_entry("99")])
    rows, unpriced, used = _run(monkeypatch, tmp_path, client)
    assert client.batches == [["7", "99"]]
    assert rows == [], "the canary is asked about, never banked"
    assert {u[:2] for u in unpriced} == {TARGET}
    assert {u[2] for u in unpriced} == {"onexbet", "duel"}
    assert used == 2, "the canary takes a slot, not a request"


def test_a_canary_that_also_comes_back_empty_still_proves_nothing(monkeypatch, tmp_path):
    """An empty answer is still indistinguishable from a provider blank."""
    events = [_listed("7", *TARGET, NOW + timedelta(days=6)),
              _listed("99", "Shanghai Port", "Beijing Guoan", NOW + timedelta(hours=20))]
    client = _StubClient(events, quoted=[])
    rows, unpriced, _ = _run(monkeypatch, tmp_path, client)
    assert client.batches == [["7", "99"]]
    assert (rows, unpriced) == ([], [])


def test_the_canary_is_the_soonest_future_event_we_are_not_asking_about():
    events = [_listed("7", *TARGET, NOW + timedelta(days=6)),
              _listed("1", "A", "B", NOW - timedelta(hours=1)),     # kicked off
              _listed("2", "C", "D", NOW + timedelta(days=2)),
              _listed("3", "E", "F", NOW + timedelta(hours=3)),
              {"id": "4", "home": "G", "away": "H"}]                # no kickoff
    assert co._canary(events, {"7"}, NOW) == "3"
    assert co._canary(events, {"7", "2", "3"}, NOW) is None


def test_every_batch_carries_the_canary(monkeypatch, tmp_path):
    """One slot each, so the proof does not hold for the first batch only."""
    names = [("Shanghai Port", "Beijing Guoan"), ("Shandong Taishan", "Chengdu Rongcheng"),
             ("Shanghai Shenhua", "Qingdao West Coast"), ("Dalian Yingbo", "Tianjin Jinmen Tiger"),
             ("Yunnan Yukun", "Wuhan Three Towns"), ("Zhejiang Professional", "Henan Songshan Longmen"),
             ("Qingdao Hainiu", "Shenzhen Xinpengcheng"), ("Beijing Guoan", "Chongqing Tonglianglong"),
             ("Changchun Yatai", "Meizhou Hakka"), ("Henan Songshan Longmen", "Shanghai Port")]
    kickoff = NOW + timedelta(days=6)
    pending = _pending(tmp_path, [(h, a, kickoff) for h, a in names], [])
    events = [_listed(str(i), h, a, kickoff) for i, (h, a) in enumerate(names)]
    events.append(_listed("99", "Liaoning Tieren", "Qingdao Hainiu", NOW + timedelta(hours=5)))
    client = _StubClient(events, quoted=[_priced_entry("99")])
    monkeypatch.setattr(oddsapiio, "OddsApiIoClient", lambda *a, **k: client)
    co._capture_oddsapiio("csl", load_league("csl"), pending, now=NOW, dry_run=False)
    assert len(pending) == 10
    assert [len(b) for b in client.batches] == [10, 2], "nine targets and the canary, then one"
    assert all(b[-1] == "99" for b in client.batches)


def test_an_event_missing_from_a_populated_response_is_an_unpriced_sighting(
    monkeypatch, tmp_path
):
    """The fix. `odds/multi` omits the whole event until a market is posted.

    That omission is evidence nobody has priced it -- the same evidence as an
    entry that omits the book -- and it was being thrown away. The polled soft
    books had earned `observed` nought times in 117 opening prices because of it.

    Two fixtures asked about and one answered, because that is what makes the
    silence about the other meaningful: the provider answered and had data.
    """
    pending = _pending(
        tmp_path,
        [("Wuhan Three Towns", "Henan Songshan Longmen", NOW + timedelta(days=6)),
         ("Shanghai Port", "Beijing Guoan", NOW + timedelta(days=6))],
        [],
    )
    events = [
        {"id": "7", "home": "Wuhan Three Towns", "away": "Henan Songshan Longmen"},
        {"id": "8", "home": "Shanghai Port", "away": "Beijing Guoan"},
    ]
    client = _StubClient(events, quoted=[{"id": "8", "bookmakers": {}}])
    monkeypatch.setattr(oddsapiio, "OddsApiIoClient", lambda *a, **k: client)
    rows, unpriced, _ = co._capture_oddsapiio(
        "csl", load_league("csl"), pending, now=NOW, dry_run=False,
    )
    assert rows == []
    # Both: the one the response omitted entirely, and the one it carried
    # without a market. They mean the same thing and are recorded the same way.
    assert {u[:2] for u in unpriced} == {
        ("Wuhan Three Towns", "Henan Songshan Longmen"),
        ("Shanghai Port", "Beijing Guoan"),
    }
    assert {u[2] for u in unpriced} == {"onexbet", "duel"}


def test_a_book_that_simply_has_not_opened_is_not_reported_as_missing(
    monkeypatch, tmp_path, caplog
):
    """`unpriced` is the normal state and the opener proof's evidence.

    Warning on it would make the log noisiest exactly when the pipeline is
    working, which is how a real warning stops being read.
    """
    event = {"id": "7", "home": "Wuhan Three Towns", "away": "Henan Songshan Longmen"}
    client = _StubClient([event], quoted=[{"id": "7", "bookmakers": {}}])
    with caplog.at_level("WARNING"):
        rows, unpriced, _ = _run(monkeypatch, tmp_path, client)
    assert rows == []
    assert {u[2] for u in unpriced} == {"onexbet", "duel"}
    assert "returned no entry" not in caplog.text


def test_a_priced_book_still_produces_a_row(monkeypatch, tmp_path):
    """The happy path, pinned because the batch loop was restructured around it.

    Only the book that is actually quoted yields a row; the other is recorded as
    unpriced from the same entry, which is the per-book gate doing its job.
    """
    event = {"id": "7", "home": "Wuhan Three Towns", "away": "Henan Songshan Longmen"}
    quote = {
        "id": "7",
        "bookmakers": {
            "1xbet": [{
                "name": oddsapiio.ML_MARKET,
                "odds": [{"home": 2.1, "draw": 3.3, "away": 3.4}],
                "updatedAt": "2026-08-28T08:00:00Z",
            }],
        },
    }
    client = _StubClient([event], quoted=[quote])
    rows, unpriced, used = _run(monkeypatch, tmp_path, client)
    assert [(r["bookmaker"], r["home_odds"]) for r in rows] == [("onexbet", 2.1)]
    assert rows[0]["home_team"] == "Wuhan Three Towns"
    assert [u[2] for u in unpriced] == ["duel"], "the book with no market"
    assert used == 2, "one listing, one odds/multi"


# --------------------------------------------------------------------------- #
# two meetings of the same pair are two fixtures
# --------------------------------------------------------------------------- #

def test_a_second_meeting_is_not_covered_by_the_first_meeting_s_open(tmp_path):
    """Keyed on the pair alone, the replay was never asked about again.

    Two clubs meet twice a season, and again whenever a postponed match is
    replayed. UNAM Pumas v Leon was published twice, both rows quoting duel at
    2.00 from the one capture taken for the earlier date; CSL's postponed
    Zhejiang v Wuhan was carrying a price captured six weeks before its new
    kickoff. Neither book was ever re-asked, because the pair already had an open.
    """
    first = NOW + timedelta(days=3)
    replay = NOW + timedelta(days=10)
    pending = _pending(
        tmp_path,
        [("A", "B", first), ("A", "B", replay)],
        [_open_row("A", "B", "duel", first), _open_row("A", "B", "onexbet", first)],
    )
    assert [p.fixture.kickoff for p in pending] == [replay], (
        "the first meeting is covered; the second is a different fixture"
    )
    assert [b.key for b in pending[0].missing] == ["onexbet", "duel"]


def test_a_kickoff_nudged_within_the_day_is_still_the_same_fixture(tmp_path):
    """Drift must not mint a fixture, or the capture writes a mid-market open.

    Every repeated pairing in the current stores but one differs by 5 to 120
    minutes on the same local day -- a schedule provider adjusting a time, not a
    second match. Treating those as new would send the capture to fetch an
    "opening" price for a fixture that opened weeks ago, which is exactly the
    failure the per-book gate exists to prevent.
    """
    scheduled = NOW + timedelta(days=3)
    pending = _pending(
        tmp_path,
        [("A", "B", scheduled + timedelta(minutes=10))],
        [_open_row("A", "B", "duel", scheduled),
         _open_row("A", "B", "onexbet", scheduled)],
    )
    assert pending == []


# --------------------------------------------------------------------------- #
# the anchor path: what an unpriced sighting may be minted from
# --------------------------------------------------------------------------- #

class _StubOddsApi:
    """Stands in for The Odds API client, spending nothing."""

    def __init__(self, events):
        self._events = events

    def quota(self):
        return theoddsapi.Quota(remaining=400, used=100, sport_available=True)

    def odds(self, *, bookmakers=None, **kwargs):
        return self._events


def _run_anchor(monkeypatch, tmp_path, events, kickoff=NOW + timedelta(days=6)):
    monkeypatch.setattr(theoddsapi, "TheOddsApiClient", lambda *a, **k: _StubOddsApi(events))
    config = load_league("csl")
    books = co.books_for(config, "theoddsapi")
    pending = co.pending_fixtures(
        "csl", config, books=books, now=NOW,
        fixtures_path=_fixtures(
            tmp_path, [("Wuhan Three Towns", "Henan Songshan Longmen", kickoff)]),
        history_path=_history(tmp_path, []),
    )
    return co._capture_theoddsapi("csl", config, pending, books, now=NOW, dry_run=False)


def _event(home, away):
    return {"id": "e1", "commence_time": "2026-09-03T11:00:00Z",
            "home_team": home, "away_team": away, "bookmakers": []}


def test_an_unnamed_event_that_could_be_the_fixture_mints_no_sighting(
        monkeypatch, tmp_path, caplog):
    """The fixture may be right there under a name we cannot resolve.

    Recording it unpriced every tick until the mapping is fixed would let the
    first price taken afterwards, however late, be certified `observed`.
    """
    with caplog.at_level("WARNING"):
        rows, unpriced, used = _run_anchor(
            monkeypatch, tmp_path, [_event("Wuhan Yangtze", "Henan Songshan Longmen")])
    assert (rows, unpriced, used) == ([], [], 1)
    assert "Wuhan Yangtze v Henan Songshan Longmen" in caplog.text


def test_an_unnamed_event_that_cannot_be_the_fixture_withholds_nothing(
        monkeypatch, tmp_path):
    """A side that maps to a different club rules the fixture out."""
    _, unpriced, _ = _run_anchor(
        monkeypatch, tmp_path, [_event("Unknown FC", "Shanghai Port")])
    assert unpriced == [("Wuhan Three Towns", "Henan Songshan Longmen", "pinnacle", "2026-09-03")]


def test_an_empty_response_still_records_the_sighting(monkeypatch, tmp_path, caplog):
    """Between rounds the book has priced nothing, and that is the observation.

    Withholding it would leave every round that opens from an empty slate with
    the weak proof, which the anchor gate refuses. It is logged instead.
    """
    with caplog.at_level("INFO"):
        rows, unpriced, _ = _run_anchor(monkeypatch, tmp_path, [])
    assert rows == []
    assert unpriced == [("Wuhan Three Towns", "Henan Songshan Longmen", "pinnacle", "2026-09-03")]
    assert "carried no events" in caplog.text


# --------------------------------------------------------------------------- #
# the provider's own kickoff decides which meeting a price belongs to
# --------------------------------------------------------------------------- #

def _priced(commence):
    home, away = "Wuhan Three Towns", "Henan Songshan Longmen"
    return {
        "id": "e1", "commence_time": commence, "home_team": home, "away_team": away,
        "bookmakers": [{"key": "pinnacle", "markets": [{
            "key": "h2h", "last_update": "2026-08-28T08:00:00Z",
            "outcomes": [{"name": home, "price": 2.1}, {"name": "Draw", "price": 3.3},
                         {"name": away, "price": 3.4}],
        }]}],
    }


def test_a_price_for_another_meeting_is_not_banked_as_this_one_s_opener(
        monkeypatch, tmp_path):
    """Leon v Atletico San Luis was listed on 09-12 and on 09-14, and one
    Pinnacle event was written as the opener of both. Pending here is the
    stale date alone, as it was on the tick that banked the second copy."""
    rows, _, _ = _run_anchor(monkeypatch, tmp_path, [_priced("2026-09-02T11:00:00Z")],
                             kickoff=NOW + timedelta(days=2, hours=2))  # 2026-08-30
    assert rows == []


def test_a_kickoff_nudged_within_the_day_is_still_banked(monkeypatch, tmp_path):
    rows, _, _ = _run_anchor(monkeypatch, tmp_path, [_priced("2026-09-03T09:40:00Z")])
    assert [(r["bookmaker"], r["home_odds"]) for r in rows] == [("pinnacle", 2.1)]


def test_an_event_without_a_kickoff_falls_back_to_the_pair(monkeypatch, tmp_path):
    """Refusing it would stop the capture on a provider that omits the field."""
    rows, _, _ = _run_anchor(monkeypatch, tmp_path, [_priced(None)])
    assert len(rows) == 1


def test_a_listed_event_on_another_day_is_not_this_fixture(monkeypatch, tmp_path):
    """The same guard on the soft books' path, which banked Duel twice for the
    same Leon v Atletico San Luis event."""
    event = {"id": "7", "home": "Wuhan Three Towns", "away": "Henan Songshan Longmen",
             "date": "2026-09-10T11:00:00Z"}
    client = _StubClient([event])
    rows, unpriced, used = _run(monkeypatch, tmp_path, client)
    assert (rows, unpriced, used) == ([], [], 1)
    assert client.batches == [], "no other meeting of the pair may be asked about"


def test_a_listed_event_on_the_same_day_is_asked_about(monkeypatch, tmp_path):
    event = {"id": "7", "home": "Wuhan Three Towns", "away": "Henan Songshan Longmen",
             "date": "2026-09-03T11:00:00Z"}
    client = _StubClient([event])
    _run(monkeypatch, tmp_path, client)
    assert client.batches == [["7"]]


# --------------------------------------------------------------------------- #
# an error costs what it interrupted, never what came before it
# --------------------------------------------------------------------------- #

def _quote(event_id, provider_name="1xbet"):
    return {
        "id": event_id,
        "bookmakers": {provider_name: [{
            "name": oddsapiio.ML_MARKET,
            "odds": [{"home": 2.1, "draw": 3.3, "away": 3.4}],
            "updatedAt": "2026-08-28T08:00:00Z",
        }]},
    }


class _OneByOne(_StubClient):
    """Batches of one, and a scripted failure on a chosen batch.

    Batches of one so that two fixtures make two batches; the real size is ten.
    """

    def __init__(self, events, quoted, *, fail_on, error):
        super().__init__(events, quoted)
        self._fail_on = fail_on
        self._error = error

    def iter_batches(self, event_ids):
        for event_id in event_ids:
            yield [event_id]

    def multi_odds(self, event_ids, books):
        if len(self.batches) + 1 == self._fail_on:
            self.requests += 1  # the call went out; it is the answer that failed
            self.batches.append(list(event_ids))
            raise self._error
        return super().multi_odds(event_ids, books)


_TWO = [("Wuhan Three Towns", "Henan Songshan Longmen"), ("Shanghai Port", "Beijing Guoan")]


def _two_batch_tick(monkeypatch, tmp_path, error):
    events = [{"id": str(i), "home": h, "away": a} for i, (h, a) in enumerate(_TWO, 7)]
    client = _OneByOne(events, [_quote("7")], fail_on=2, error=error)
    monkeypatch.setattr(oddsapiio, "OddsApiIoClient", lambda *a, **k: client)
    history = _history(tmp_path, [])
    watch = str(tmp_path / "watch.csv")
    fixtures = _fixtures(tmp_path, [(h, a, NOW + timedelta(days=6)) for h, a in _TWO])

    def run():
        return co.capture_opens(
            "csl", load_league("csl"), providers=("oddsapiio",),
            now=NOW, ignore_schedule=True,
            fixtures_path=fixtures, history_path=history, watch_path=watch,
        )
    return run, history, watch, client


def test_a_429_on_a_later_batch_keeps_the_batches_before_it(monkeypatch, tmp_path):
    """Batch one's price was in hand and was the first ever reported for it.

    The rate limit on batch two unwound past the only code that wrote anything,
    so batch one's opener was lost and the next tick banked a later price in its
    place -- which is not an opener, and is filed as one.
    """
    run, history, watch, client = _two_batch_tick(
        monkeypatch, tmp_path, oddsapiio.RateLimited("window resets in 3415s"))
    stats = run()

    assert client.batches == [["7"], ["8"]]
    stored = capture_store.load_history(history)
    assert [(r.home_team, r.bookmaker) for r in stored.itertuples()] == [
        ("Wuhan Three Towns", "onexbet")
    ]
    assert stats["appended"] == 1
    assert stats["refused"] == 1, "still reported as a refusal"
    assert stats["requests"] == 3, "listing + two odds/multi, the failed one included"
    # And batch one's sighting of the book that had not opened, which is what
    # lets that book's eventual opener be proven.
    seen = pd.read_csv(watch)
    assert set(seen["bookmaker"]) == {"duel"}
    assert set(seen["home_team"]) == {"Wuhan Three Towns"}


def test_an_outage_mid_batch_still_fails_the_tick_but_writes_what_it_had(
        monkeypatch, tmp_path):
    """The exit code is the only failure signal the workflow has, so an outage
    still raises; it just no longer takes the earlier batches with it."""
    from betmodel.providers import http

    run, history, _, _ = _two_batch_tick(
        monkeypatch, tmp_path, http.HttpError("HTTP 503", status=503))
    with pytest.raises(http.HttpError):
        run()
    stored = capture_store.load_history(history)
    assert list(stored["home_team"]) == ["Wuhan Three Towns"]


def test_one_provider_failing_outright_keeps_the_other_provider_s_captures(
        monkeypatch, tmp_path):
    """Rows were gathered across both providers and written once at the end.

    So an outage on the anchor threw away the soft books' openers taken
    moments earlier in the same tick, which no later tick can recover.
    """
    from betmodel.providers import http

    def _soft(league, config, pending, **kwargs):
        p = pending[0]
        row = co._row(fixture=p.fixture, book=p.missing[0],
                      prices={"home_odds": 2.1, "draw_odds": 3.3, "away_odds": 3.4},
                      event={"id": "7"}, fetched_at="2026-08-28T09:00:05Z")
        return [row], [(p.fixture.home, p.fixture.away, "duel")], 2

    def _down(*_a, **_k):
        raise http.HttpError("The Odds API: HTTP 502", status=502)

    monkeypatch.setattr(co, "_capture_oddsapiio", _soft)
    monkeypatch.setattr(co, "_capture_theoddsapi", _down)
    history = _history(tmp_path, [])
    watch = str(tmp_path / "watch.csv")
    with pytest.raises(http.HttpError):
        co.capture_opens(
            "csl", load_league("csl"), providers=("oddsapiio", "theoddsapi"),
            now=NOW, ignore_schedule=True,
            fixtures_path=_fixtures(tmp_path, [("A", "B", NOW + timedelta(days=2))]),
            history_path=history, watch_path=watch,
        )
    stored = capture_store.load_history(history)
    assert [(r.home_team, r.bookmaker) for r in stored.itertuples()] == [("A", "onexbet")]
    assert list(pd.read_csv(watch)["bookmaker"]) == ["duel"]


# --------------------------------------------------------------------------- #
# the request count is the wire's, not a tally kept beside it
# --------------------------------------------------------------------------- #

class _Wire:
    """odds-api.io at the transport: replays responses, records every call."""

    def __init__(self, responses):
        self._responses = iter(responses)
        self.calls: list[str] = []

    def get(self, url, params=None):
        self.calls.append(url.rsplit("/v3/", 1)[-1])
        outcome = next(self._responses)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _Resp:
    def __init__(self, payload):
        self.headers = {}
        self.status_code = 200
        self._payload = payload

    def json(self):
        return self._payload


def _ligamx_tick(monkeypatch, tmp_path, responses, fixtures):
    monkeypatch.setenv("ODDS_API_IO_KEY_LIGAMX", "test")
    monkeypatch.setattr(oddsapiio.time, "sleep", lambda _s: None)
    config = load_league("ligamx")
    provider = config.odds.providers["oddsapiio"]
    client = oddsapiio.OddsApiIoClient(provider.require("league_slugs"),
                                       credential=provider.require("credential"))
    wire = _Wire(responses)
    client._http = wire
    monkeypatch.setattr(oddsapiio, "OddsApiIoClient", lambda *a, **k: client)
    pending = _pending(tmp_path, fixtures, [], league="ligamx")
    rows, _, used = co._capture_oddsapiio("ligamx", config, pending, now=NOW,
                                          dry_run=False)
    return rows, used, wire


_PUEBLA_LEON = [("Puebla", "Leon", NOW + timedelta(days=6))]


def test_every_listing_request_is_counted_not_just_the_first(monkeypatch, tmp_path):
    """Liga MX's listing walks two slugs, Clausura first, so for the whole of
    the Apertura it is two requests. It was recorded as one, the per-tick budget
    let an extra batch through, and D24's 432-a-day ceiling did not hold.
    """
    event = {"id": "7", "home": "Puebla", "away": "Leon"}
    rows, used, wire = _ligamx_tick(monkeypatch, tmp_path, [
        _Resp([]),                                  # the Clausura: nothing
        _Resp([event]),                             # the Apertura
        _Resp([_quote("7", "Duel")]),               # odds/multi
    ], _PUEBLA_LEON)
    assert wire.calls == ["events", "events", "odds/multi"]
    assert used == len(wire.calls) == 3
    assert [r["bookmaker"] for r in rows] == ["duel"]


def test_a_retried_request_is_counted_as_two(monkeypatch, tmp_path):
    """A 503 retried is two calls on the wire, and the cap is the provider's.

    Here that spends Liga MX's whole budget of three on the listing, so the
    odds request waits for the next tick rather than going over.
    """
    from betmodel.providers import http

    event = {"id": "7", "home": "Puebla", "away": "Leon"}
    _, used, wire = _ligamx_tick(monkeypatch, tmp_path, [
        _Resp([]),
        http.HttpError("HTTP 503", status=503),
        _Resp([event]),
    ], _PUEBLA_LEON)
    assert wire.calls == ["events", "events", "events"]
    assert used == len(wire.calls) == 3


def test_the_budget_is_spent_against_the_real_count(monkeypatch, tmp_path):
    """Liga MX's budget is three: two listing requests leave room for one batch,
    not two. The rest wait for the next tick, soonest kickoff first."""
    assert load_league("ligamx").odds.open.max_requests == 3
    names = [("Puebla", "Leon"), ("Atlas", "Guadalajara"), ("Pachuca", "Necaxa"),
             ("Tigres UANL", "Toluca"), ("FC Juarez", "Tijuana"),
             ("Club America", "Monterrey"), ("UNAM Pumas", "Cruz Azul"),
             ("Santos Laguna", "Mazatlan"), ("Queretaro", "Atletico San Luis"),
             ("Leon", "Puebla"), ("Guadalajara", "Atlas")]
    events = [{"id": str(i), "home": h, "away": a} for i, (h, a) in enumerate(names)]
    _, used, wire = _ligamx_tick(
        monkeypatch, tmp_path,
        [_Resp([]), _Resp(events), _Resp([{"id": "0", "bookmakers": {}}])],
        [(h, a, NOW + timedelta(days=2, hours=i)) for i, (h, a) in enumerate(names)],
    )
    assert wire.calls == ["events", "events", "odds/multi"], "eleven is two batches"
    assert used == 3


# --------------------------------------------------------------------------- #
# a knockout stage is listed under its own slug
# --------------------------------------------------------------------------- #

LIGAMX_SLUGS = ("mexico-liga-mx-clausura", "mexico-liga-mx-apertura",
                "mexico-liga-mx-apertura-playoffs", "mexico-liga-mx-clausura-playoffs")


def _pending_round(round_):
    fixture = co.Fixture(home="Pachuca", away="Guadalajara",
                         kickoff=NOW + timedelta(days=1), round=round_)
    return co.Pending(fixture=fixture, missing=())


def test_a_pending_knockout_round_asks_the_playoff_slugs_first():
    """The Apertura 2026 quarterfinals were listed only under the playoff slug,
    and asking the two regular slugs first spent two of three requests on empty
    listings, every tick."""
    order = co._slug_order(LIGAMX_SLUGS, [_pending_round("Quarterfinals")])
    assert order[:2] == ["mexico-liga-mx-apertura-playoffs",
                         "mexico-liga-mx-clausura-playoffs"]


def test_a_regular_round_keeps_the_configured_order():
    order = co._slug_order(LIGAMX_SLUGS, [_pending_round("17")])
    assert order == list(LIGAMX_SLUGS)


def test_a_round_without_a_label_is_not_a_knockout():
    assert co._slug_order(LIGAMX_SLUGS, [_pending_round("")]) == list(LIGAMX_SLUGS)


def _walking_client(monkeypatch, listings):
    client = oddsapiio.OddsApiIoClient(LIGAMX_SLUGS)
    asked = []

    def get(path, **params):
        asked.append(params["league"])
        return listings.get(params["league"], [])

    monkeypatch.setattr(client, "get", get)
    return client, asked


QF_EVENT = {"id": "1", "home": "Pachuca", "away": "Guadalajara"}
OTHER = {"id": "2", "home": "Leon", "away": "Toluca"}


def test_the_walk_stops_at_the_first_listing_holding_our_fixtures(monkeypatch):
    client, asked = _walking_client(monkeypatch, {
        "mexico-liga-mx-apertura": [OTHER],
        "mexico-liga-mx-apertura-playoffs": [QF_EVENT],
    })
    events = client.list_events(NOW, NOW + timedelta(days=14),
                                accept=lambda ev: any(e["id"] == "1" for e in ev))
    assert events == [QF_EVENT]
    assert asked == ["mexico-liga-mx-clausura", "mexico-liga-mx-apertura",
                     "mexico-liga-mx-apertura-playoffs"], "and no further"


def test_a_good_first_guess_costs_one_request(monkeypatch):
    client, asked = _walking_client(monkeypatch, {
        "mexico-liga-mx-apertura-playoffs": [QF_EVENT]})
    order = co._slug_order(LIGAMX_SLUGS, [_pending_round("Quarterfinals")])
    client.list_events(NOW, NOW + timedelta(days=14), slugs=order,
                       accept=lambda ev: True)
    assert asked == ["mexico-liga-mx-apertura-playoffs"]


def test_refusing_every_listing_still_returns_the_first_non_empty_one(monkeypatch):
    """Never less than the old first-non-empty rule: the fixture-absent warning
    downstream needs the listing to say what was there instead."""
    client, asked = _walking_client(monkeypatch, {"mexico-liga-mx-apertura": [OTHER]})
    events = client.list_events(NOW, NOW + timedelta(days=14), accept=lambda ev: False)
    assert events == [OTHER]
    assert len(asked) == len(LIGAMX_SLUGS)


def test_the_capture_passes_the_phase_and_the_stop_rule(monkeypatch, tmp_path):
    seen = {}

    class _Recording(_StubClient):
        league_slugs = LIGAMX_SLUGS

        def upcoming_events(self, lookahead_days, *, slugs=None, accept=None):
            seen["slugs"], seen["accept"] = slugs, accept
            return super().upcoming_events(lookahead_days)

    client = _Recording([QF_EVENT])
    monkeypatch.setattr(oddsapiio, "OddsApiIoClient", lambda *a, **k: client)
    config = load_league("ligamx")
    fixture = co.Fixture(home="Pachuca", away="Guadalajara",
                         kickoff=NOW + timedelta(days=1), round="Quarterfinals")
    pending = [co.Pending(fixture=fixture, missing=co.books_for(config, "oddsapiio"))]
    co._capture_oddsapiio("ligamx", config, pending, now=NOW, dry_run=False)
    assert seen["slugs"][0] == "mexico-liga-mx-apertura-playoffs"
    assert seen["accept"]([QF_EVENT]) and not seen["accept"]([OTHER])


# --------------------------------------------------------------------------- #
# a quote on another day is not an unpriced sighting
# --------------------------------------------------------------------------- #

def test_a_pairing_quoted_on_another_day_mints_no_sighting(monkeypatch, tmp_path, caplog):
    """SofaScore held placeholder dates for four Apertura 2026 quarterfinals that
    Pinnacle was quoting on the real ones, and all four were recorded unpriced.
    The watch keys on the pairing without its date, so the corrected fixture
    would inherit the sighting and its first price, however late, would pass as
    `observed`. Refusing the price is right; calling the fixture unpriced is not."""
    with caplog.at_level("WARNING"):
        rows, unpriced, _ = _run_anchor(monkeypatch, tmp_path,
                                        [_priced("2026-09-05T11:00:00Z")])
    assert rows == [], "another meeting's price is never this one's opener"
    assert unpriced == []
    assert "quoted on ['2026-09-05'] but pending on ['2026-09-03']" in caplog.text


def test_a_pairing_listed_unpriced_on_another_day_is_still_unpriced(monkeypatch, tmp_path):
    """No book quotes the pairing at all, so the fixture is unpriced whatever its
    date: nothing here can certify a later price wrongly."""
    event = _event("Wuhan Three Towns", "Henan Songshan Longmen")
    event["commence_time"] = "2026-09-05T11:00:00Z"
    _, unpriced, _ = _run_anchor(monkeypatch, tmp_path, [event])
    assert unpriced == [("Wuhan Three Towns", "Henan Songshan Longmen", "pinnacle", "2026-09-03")]


def test_a_quote_on_the_fixture_s_own_day_is_still_banked(monkeypatch, tmp_path):
    rows, unpriced, _ = _run_anchor(monkeypatch, tmp_path,
                                    [_priced("2026-09-03T11:00:00Z")])
    assert [r["bookmaker"] for r in rows] == ["pinnacle"]
    assert unpriced == []
