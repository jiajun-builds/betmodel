"""PinnAPI watched beside The Odds API, without touching anything that decides (D48).

On 2026-12-04 Pinnacle opened Guadalajara v Monterrey at 09:31 UTC. The Odds API
still listed it unpriced at 12:01 and the opener was taken at 14:01, certified
`observed` by that 12:01 sighting. The shadow exists to measure that lag against
a second source before the anchor is moved to it, and it is only a measurement
if a missing league, a stale feed or an unmapped name cannot pass for "unpriced".
"""

from __future__ import annotations

import dataclasses
import pathlib
from datetime import datetime, timezone

import pandas as pd
import pytest
import yaml

from betmodel import cli
from betmodel.config import load_league
from betmodel.odds import pinnacle_shadow as shadow
from betmodel.odds.capture_store import HISTORY_COLUMNS
from betmodel.providers import http, pinnapi

def _on_the_odds_api(config):
    """Liga MX as it stood in the shadow: a league whose anchor is on PinnAPI is
    not shadowed (D49), and these fixtures are Liga MX's."""
    books = tuple(
        dataclasses.replace(b, provider="theoddsapi", fallback_provider="", lookahead_days=11,
                            fallback_interval_minutes=None) if b.key == "pinnacle" else b
        for b in config.odds.books)
    return dataclasses.replace(config, odds=dataclasses.replace(config.odds, books=books))


LIGAMX = _on_the_odds_api(load_league("ligamx"))
WORKFLOW = pathlib.Path(__file__).parents[2] / ".github/workflows/capture.yml"
#: 12:00 UTC, on the 20-minute grid.
NOW = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
KICKOFF = "2026-12-07T02:06:00Z"


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    pinnapi._SNAPSHOTS.clear()
    monkeypatch.setenv(pinnapi.KEY_ENV, "test-key")
    yield
    pinnapi._SNAPSHOTS.clear()


def _event(home="Chivas Guadalajara", away="Monterrey", *, ml=(1.9434, 3.54, 3.97),
           league_id=2242, starts=KICKOFF, parent_id=None, special=None, event_id=1):
    line = None if ml is None else dict(zip(("home", "draw", "away"), ml))
    return {"event_id": event_id, "league_id": league_id,
            "league_name": "Mexico - Liga MX" if league_id == 2242 else "Other",
            "home": home, "away": away, "starts": starts, "parent_id": parent_id,
            "special": special, "periods": {"num_0": {"money_line": line}}}


class FakeClient:
    def __init__(self, *events, stale=False):
        self.payload = {"events": list(events), "stale": stale, "last_change": 1}
        self.requests = 0

    def prematch(self, sport_id=pinnapi.SOCCER):
        self.requests += 1
        return self.payload


def _files(tmp_path, *, kickoff=KICKOFF):
    fixtures = tmp_path / "upcoming.csv"
    fixtures.write_text(
        "Season,Round,Date,Time,Home,Away,kickoff_utc\n"
        f"Apertura 2026,Semifinals,2026-12-06,20:06,Guadalajara,Monterrey,{kickoff}\n"
    )
    history = tmp_path / "history.csv"
    pd.DataFrame(columns=HISTORY_COLUMNS).to_csv(history, index=False)
    return dict(history_path=str(history), fixtures_path=str(fixtures),
                shadow_path=str(tmp_path / "shadow.csv"))


def _run(tmp_path, client, files=None, **kw):
    files = files or _files(tmp_path)
    stats = shadow.watch("ligamx", LIGAMX, now=kw.pop("now", NOW), client=client,
                         **files, **kw)
    path = pathlib.Path(files["shadow_path"])
    frame = shadow.load(str(path)) if path.exists() else None
    return stats, frame


# --------------------------------------------------------------------------- #
# the provider
# --------------------------------------------------------------------------- #

def test_a_match_is_read_without_its_derived_events():
    """Draw No Bet and BTTS come as child events under the match's own names."""
    payload = {"events": [
        _event(event_id=1),
        _event(event_id=2, parent_id=1, special="Draw No Bet", ml=(1.44, None, 2.79)),
        _event(event_id=3, league_id=6423),
    ]}
    events = pinnapi.league_events(payload, league_id=2242, league_name=None)
    assert [e["event_id"] for e in events] == [1]


def test_a_league_can_be_matched_by_name():
    payload = {"events": [_event()]}
    assert pinnapi.league_events(payload, league_id=None, league_name="Mexico - Liga MX")


def test_a_moneyline_without_a_draw_is_not_a_price():
    assert pinnapi.moneyline(_event(ml=(1.44, None, 2.79))) is None
    assert pinnapi.moneyline(_event()) == (1.9434, 3.54, 3.97)


def test_one_request_serves_every_league_in_a_tick():
    client = FakeClient(_event())
    assert pinnapi.soccer_snapshot(NOW, client=client)[1] == 1
    assert pinnapi.soccer_snapshot(NOW, client=client)[1] == 0
    assert client.requests == 1


def test_a_daily_refusal_says_which_window(monkeypatch):
    client = pinnapi.PinnapiClient()

    def refuse(*a, **k):
        raise http.HttpError("429", status=429, body='{"error":"rate_limited","window":"day"}',
                             headers={"retry-after": "3600"})

    monkeypatch.setattr(http.HttpClient, "json", refuse)
    with pytest.raises(pinnapi.RateLimited) as caught:
        client.prematch()
    assert caught.value.window == "day"
    assert caught.value.retry_after == "3600"
    assert client.requests == 1


# --------------------------------------------------------------------------- #
# the watch
# --------------------------------------------------------------------------- #

def test_a_priced_fixture_is_recorded_with_its_price(tmp_path):
    stats, frame = _run(tmp_path, FakeClient(_event()))
    row = frame.iloc[0]
    assert (row.home_team, row.away_team, row.matchday) == ("Guadalajara", "Monterrey", "2026-12-06")
    assert row.first_priced_at == "2026-12-05T12:00:00Z"
    assert (row.home_odds, row.draw_odds, row.away_odds) == ("1.9434", "3.54", "3.97")
    assert stats["requests"] == 1


def test_an_unlisted_fixture_is_recorded_absent_and_then_priced(tmp_path):
    files = _files(tmp_path)
    other = _event("Cruz Azul", "Deportivo Toluca", starts="2026-12-06T03:00:00Z", event_id=9)
    _, frame = _run(tmp_path, FakeClient(other), files)
    assert frame.iloc[0].first_absent_at == "2026-12-05T12:00:00Z"
    assert frame.iloc[0].first_priced_at == ""

    later = datetime(2026, 12, 5, 12, 20, tzinfo=timezone.utc)
    _, frame = _run(tmp_path, FakeClient(other, _event()), files, now=later)
    row = frame.iloc[0]
    assert row.first_absent_at == "2026-12-05T12:00:00Z"
    assert row.last_absent_at == "2026-12-05T12:00:00Z"
    assert row.first_priced_at == "2026-12-05T12:20:00Z"


def test_a_listed_fixture_without_a_full_moneyline_is_absent(tmp_path):
    _, frame = _run(tmp_path, FakeClient(_event(ml=None)))
    assert frame.iloc[0].last_absent_at and not frame.iloc[0].first_priced_at


def test_a_priced_fixture_is_not_asked_about_again(tmp_path):
    files = _files(tmp_path)
    _run(tmp_path, FakeClient(_event()), files)
    later = datetime(2026, 12, 5, 12, 20, tzinfo=timezone.utc)
    client = FakeClient(_event(ml=(2.5, 3.0, 3.0)))
    stats, frame = _run(tmp_path, client, files, now=later)
    assert client.requests == 0 and stats["watched"] == 0
    assert frame.iloc[0].home_odds == "1.9434", "the first price is the one kept"


@pytest.mark.parametrize("client", [
    FakeClient(stale=True),
    FakeClient(_event("Some", "Club", league_id=1)),   # the league is not listed at all
], ids=["stale", "league-missing"])
def test_an_absence_that_proves_nothing_records_nothing(tmp_path, client):
    _, frame = _run(tmp_path, client)
    assert frame is None


def test_an_unmapped_name_withholds_the_fixture_it_could_be(tmp_path):
    stats, frame = _run(tmp_path, FakeClient(_event("CD Chivas Rayadas", "Monterrey")))
    assert stats["withheld"] == 1 and frame is None


def test_a_pairing_listed_on_another_day_is_not_absent(tmp_path):
    stats, frame = _run(tmp_path, FakeClient(_event(starts="2026-12-10T02:06:00Z")))
    assert stats["withheld"] == 1 and frame is None


def test_off_the_grid_or_without_a_key_it_spends_nothing(tmp_path, monkeypatch):
    client = FakeClient(_event())
    _run(tmp_path, client, now=datetime(2026, 12, 5, 12, 5, tzinfo=timezone.utc))
    monkeypatch.delenv(pinnapi.KEY_ENV)
    _run(tmp_path, client)
    assert client.requests == 0


def test_forced_it_asks_off_the_grid(tmp_path):
    client = FakeClient(_event())
    _run(tmp_path, client, now=datetime(2026, 12, 5, 12, 5, tzinfo=timezone.utc), force=True)
    assert client.requests == 1


def test_a_refusal_is_logged_not_raised(tmp_path):
    class Refusing(FakeClient):
        def prematch(self, sport_id=pinnapi.SOCCER):
            raise pinnapi.RateLimited("day", "3600")

    stats, frame = _run(tmp_path, Refusing())
    assert frame is None and stats["requests"] == 0


def test_it_writes_nothing_but_its_own_file(tmp_path):
    files = _files(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    _run(tmp_path, FakeClient(_event()), files)
    after = {p: p.read_bytes() for p in tmp_path.iterdir()}
    changed = {p.name for p in after if before.get(p) != after[p]}
    assert changed == {"shadow.csv"}


def test_it_watches_what_the_anchor_watches(tmp_path):
    """Outside Pinnacle's lookahead and unopened by a soft book: not asked (D47)."""
    files = _files(tmp_path, kickoff="2026-12-20T02:06:00Z")
    client = FakeClient(_event(starts="2026-12-20T02:06:00Z"))
    stats, _ = _run(tmp_path, client, files)
    assert stats["watched"] == 0 and client.requests == 0


# --------------------------------------------------------------------------- #
# wiring
# --------------------------------------------------------------------------- #

def test_the_cli_asks_off_the_grid_for_the_same_reasons_as_the_books(monkeypatch):
    calls = {}
    monkeypatch.setattr(shadow, "watch",
                        lambda league, config, **kw: calls.__setitem__(league, kw["force"]))
    cli.main(["all", "capture-shadow", "--new-fixtures-in", "ligamx"])
    assert calls == {"csl": False, "ligamx": True}
    cli.main(["all", "capture-shadow", "--ignore-schedule"])
    assert calls == {"csl": True, "ligamx": True}


def test_the_workflow_runs_the_shadow_without_letting_it_fail_the_tick():
    spec = yaml.safe_load(WORKFLOW.read_text())
    steps = {s.get("name"): s for s in spec["jobs"]["capture"]["steps"]}
    step = steps["Pinnacle shadow (PinnAPI)"]
    assert step["continue-on-error"] is True
    assert step["env"]["PINNAPI_KEY"] == "${{ secrets.PINNAPI_KEY }}"
    assert "capture-shadow" in step["run"]
    assert steps["Commit the Pinnacle shadow"]["with"]["paths"] == "data/*/pinnacle_shadow.csv"
    names = list(steps)
    assert names.index("Commit opening lines") < names.index("Pinnacle shadow (PinnAPI)")


def test_liga_mx_is_matched_by_its_probed_id():
    assert LIGAMX.odds.providers["pinnapi"].get("league_id") == 2242
