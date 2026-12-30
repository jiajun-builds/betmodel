"""Liga MX from Duel's price to the Telegram message, with the shipped settings (D64).

Every stage has its own tests. This one is about the joins between them, which is where a
league goes quiet, or says something it should not, while every stage passes: the capture
history is reduced, the engine decides, the contract is written, and the notifier compares
it with what was published before. Only the network is replaced.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from betmodel import paths
from betmodel.config import load_league
from betmodel.dates import local_matchday, stamp
from betmodel.notify import telegram
from betmodel.odds import capture_watch
from betmodel.odds.capture_store import HISTORY_COLUMNS
from betmodel.publish import public
from betmodel.signals.engine import build_signals

KICKOFF = "2027-01-17T01:00:00Z"
OPENED = datetime(2027, 1, 9, 15, 0, tzinfo=timezone.utc)
CONFIG = load_league("ligamx")
#: Duel's opener is 2.50 on the home side: fair odds of 2.17 make it +15%, 2.33 make it +7%.
EDGE, NO_EDGE = (0.46, 0.27, 0.27), (0.43, 0.27, 0.30)


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """A league folder the test can move through time, and an inbox."""
    files = {name: str(tmp_path / name) for name in (
        "history.csv", "watch.csv", "fixtures.csv", "sims.csv", "stats.csv", "meta.json",
        "signals.json", "outbox.json")}
    (tmp_path / "stats.csv").write_text("Team,WeightedMatches\nAtlas,40\nLeon,40\n")
    opens, sightings = [], []

    def duel_opens(after_hours=0.0, kickoff=KICKOFF, home=2.5):
        """The match is listed at ``kickoff`` and Duel prices it, seen unpriced before."""
        at = OPENED + timedelta(hours=after_hours)
        day = local_matchday(datetime.fromisoformat(kickoff.replace("Z", "+00:00")), CONFIG.timezone)
        (tmp_path / "fixtures.csv").write_text(
            "Season,Round,Date,Time,Home,Away,kickoff_utc\n"
            f"Clausura 2027,2,{day},01:00,Atlas,Leon,{kickoff}\n")
        bank("duel", at, day, kickoff, home)

    def pinnacle_opens(after_hours, home):
        at = OPENED + timedelta(hours=after_hours)
        day = local_matchday(datetime.fromisoformat(KICKOFF.replace("Z", "+00:00")), CONFIG.timezone)
        bank("pinnacle", at, day, KICKOFF, home)

    def bank(book, at, day, kickoff, home):
        opens.append({
            "event_id": f"oddsapiio:{len(opens)}", "commence_time": kickoff, "home_team": "Atlas",
            "away_team": "Leon", "home_odds": home, "draw_odds": 3.4, "away_odds": 2.8,
            "bookmaker": book, "market": "h2h", "regions": "oddsapiio",
            "last_update": stamp(at), "fetched_at": stamp(at), "snapshot_type": "open",
            "capture_reason": f"first-seen open price @ {stamp(at)}"})
        sightings.append({
            "home_team": "Atlas", "away_team": "Leon", "bookmaker": book, "matchday": day,
            "first_seen_unpriced_at": stamp(at - timedelta(hours=1)),
            "last_seen_unpriced_at": stamp(at - timedelta(minutes=10))})
        pd.DataFrame(opens).reindex(columns=HISTORY_COLUMNS).to_csv(files["history.csv"], index=False)
        pd.DataFrame(sightings).reindex(columns=capture_watch.COLUMNS).to_csv(
            files["watch.csv"], index=False)

    duel_opens()
    inbox, published = [], {"rows": []}
    monkeypatch.setenv(telegram.TOKEN_ENV, "test")
    monkeypatch.setenv(telegram.CHAT_ENV, "test")
    monkeypatch.setattr(telegram, "send", lambda token, chat, text, **_: tick.telegram_up and not inbox.append(text))
    monkeypatch.setattr(telegram, "previous_signals", lambda path: published["rows"])

    def tick(after_hours, probabilities, version=CONFIG.model_version):
        """One publish and notify, ``after_hours`` after Duel opened. Returns the row and
        the messages it sent."""
        now = OPENED + timedelta(hours=after_hours)
        pd.DataFrame([["Atlas", "Leon", *probabilities]], columns=[
            "Home Team", "Away Team", "Home Win Probability", "Draw Probability",
            "Away Win Probability"]).to_csv(files["sims.csv"], index=False)
        (tmp_path / "meta.json").write_text(json.dumps({"model_version": version}))
        signals = build_signals(
            "ligamx", CONFIG, now=now, simulations_path=files["sims.csv"],
            fixtures_path=files["fixtures.csv"], history_path=files["history.csv"],
            watch_path=files["watch.csv"], team_stats_path=files["stats.csv"],
            alerts_path=files["outbox.json"], model_meta_path=files["meta.json"])
        payload = public.signals_payload(CONFIG, signals, now)
        (tmp_path / "signals.json").write_text(json.dumps(payload))
        del inbox[:]
        telegram.notify("ligamx", CONFIG, signals_path=files["signals.json"],
                        outbox_path=files["outbox.json"], now=now)
        published["rows"] = payload["signals"]      # what the workflow then commits
        return payload["signals"][0], list(inbox)

    tick.telegram_up, tick.duel_opens, tick.published = True, duel_opens, published
    tick.pinnacle_opens = pinnacle_opens
    return tick


def test_an_edge_on_a_fresh_opener_is_one_message_at_that_price(world):
    row, sent = world(0.1, EDGE)
    assert row["state"] == "bet" and row["bet"]["books"] == ["duel"]
    assert row["model"]["method"] == "raw"            # no Pinnacle price was needed
    assert len(sent) == 1
    assert "下注信号" in sent[0] and "Atlas vs Leon" in sent[0] and "主胜" in sent[0]
    assert "2.50" in sent[0] and "2.17" in sent[0]     # Duel's price and the model's fair odds
    assert world(0.3, EDGE)[1] == []                  # the next republish says nothing


def test_a_bet_stands_as_its_price_ages_and_is_withdrawn_when_the_model_moves(world):
    world(0.1, EDGE)
    row, sent = world(72, EDGE)
    assert (row["state"], sent) == ("bet", [])
    row, sent = world(96, NO_EDGE)
    assert row["state"] == "" and len(sent) == 1
    assert "信号撤回" in sent[0] and "赔率未动" in sent[0]
    # the edge returns, on a price now four days old: not a new bet
    row, sent = world(120, EDGE)
    assert (row["state"], row["bet"], sent) == ("stale_price", None, [])


@pytest.mark.parametrize("home, agrees, verdict", [(2.0, True, "✅ 同意"), (3.2, False, "⚠️ 不同意")])
def test_a_bet_is_sent_whatever_the_opener_says_of_it(world, home, agrees, verdict):
    world.pinnacle_opens(-1, home)
    row, sent = world(0.1, EDGE)
    said = row["opener"]["sides"]["home"]
    assert row["state"] == "bet" and said["agrees"] is agrees
    assert len(sent) == 1 and "下注信号" in sent[0]
    assert f"Fair odds (Pinnacle): <b>{said['fair']:.2f}</b> {verdict}" in sent[0]


def test_the_opener_arriving_or_changing_its_mind_is_not_a_message(world):
    row, sent = world(0.1, EDGE)
    assert row["opener"]["status"] == "unknown" and len(sent) == 1
    assert "Fair odds (Pinnacle): 暂无数据" in sent[0]
    world.pinnacle_opens(5, 3.2)
    row, sent = world(5.1, EDGE)
    assert (row["state"], row["opener"]["sides"]["home"]["agrees"], sent) == ("bet", False, [])
    # an opener is banked once, so a flip can only come from the published file
    world.published["rows"][0]["opener"]["sides"]["home"]["agrees"] = True
    row, sent = world(5.2, EDGE)
    assert (row["opener"]["sides"]["home"]["agrees"], sent) == (False, [])
    # and what is withdrawn later is the model's change, told without the opener
    sent = world(24, NO_EDGE)[1]
    assert len(sent) == 1 and "信号撤回" in sent[0] and "Pinnacle" not in sent[0]


def test_an_edge_the_refit_finds_on_an_old_price_is_not_a_bet(world):
    assert world(0.1, NO_EDGE)[1] == []
    row, sent = world(20, EDGE)
    assert (row["state"], sent) == ("stale_price", [])


def test_nothing_fires_on_the_previous_models_odds(world):
    """Between merging a new model and the next refit, the file still holds the old one's."""
    row, sent = world(0.1, EDGE, version="v1.2")
    assert (row["state"], sent) == ("paused", [])
    row, sent = world(1, EDGE)
    assert row["state"] == "bet" and len(sent) == 1


def test_a_match_whose_date_moves_is_not_a_second_bet(world):
    """Monterrey v Guadalajara, December 2026: listed on three dates in two days, each with
    its own Duel opener. The bet already placed is on the match, not on the date."""
    assert len(world(0.1, EDGE)[1]) == 1
    world.duel_opens(4, "2027-01-18T01:00:00Z", home=2.45)
    row, sent = world(4.1, EDGE)
    assert (row["state"], sent) == ("bet", [])
    row, sent = world(30, EDGE)                       # and it stands under the new date
    assert (row["state"], sent) == ("bet", [])
    # a postponement is a new market: the first bet is void at the book
    world.duel_opens(48, "2027-01-27T01:00:00Z", home=2.45)
    assert len(world(48.1, EDGE)[1]) == 1


def test_an_alert_telegram_refused_is_retried_only_while_the_price_is_fresh(world):
    world.telegram_up = False
    assert world(0.1, EDGE)[1] == []
    world.telegram_up = True
    assert len(world(1, EDGE)[1]) == 1                # still on offer: sent now, once
    assert world(1.2, EDGE)[1] == []


def test_a_refused_alert_is_dropped_once_the_price_is_old(world):
    world.telegram_up = False
    world(0.1, EDGE)
    world.telegram_up = True
    row, sent = world(20, EDGE)                       # nor a withdrawal of a bet never seen
    assert (row["state"], sent) == ("stale_price", [])
    assert world(21, EDGE)[1] == []


def test_a_bet_dropped_from_the_published_file_is_not_announced_again(world):
    """The daily refresh and a capture tick can publish at once, and one file wins."""
    assert len(world(0.1, EDGE)[1]) == 1
    world.published["rows"] = []
    row, sent = world(5, EDGE)
    assert (row["state"], sent) == ("bet", [])


def test_the_capture_job_can_publish_without_the_model_dependencies():
    """The five-minute job installs no scipy. An import of the model from the publishing
    path would stop every alert, in the one job that has no test of its own."""
    import subprocess
    import sys

    code = ("import sys; sys.modules['scipy'] = None\n"
            "import betmodel.cli, betmodel.publish.public, betmodel.signals.engine\n"
            "import betmodel.notify.telegram, betmodel.notify.close_report\n"
            "import betmodel.signals.anchor_rescue, betmodel.odds.capture_open\n")
    root = paths.__file__.rsplit("/betmodel/", 1)[0]
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={"PYTHONPATH": root, "PATH": "/usr/bin:/bin"})
    assert done.returncode == 0, done.stderr[-600:]
