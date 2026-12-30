"""The walk-forward harness that trials a model setting (D34).

A research script, so what is pinned is only what would make its numbers wrong
without anyone noticing: that it prices each fixture from strictly earlier
matches, and that a trialled setting actually reaches the fit.
"""

from __future__ import annotations

import importlib.util
import os

import numpy as np
import pandas as pd

from dataclasses import replace

from betmodel.config import load_league

_SPEC = importlib.util.spec_from_file_location(
    "walkforward",
    os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "walkforward.py"),
)
walkforward = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(walkforward)

START = "2026-08-01"


def _anchored_ligamx():
    """Liga MX under the anchored rule it ran until D64, which is what its captures test."""
    config = load_league("ligamx")
    return replace(config, signals=replace(
        config.signals, debias=load_league("csl").signals.debias))


def test_a_short_window_is_priced_and_scored():
    config = load_league("csl")
    frame = walkforward.predict("csl", config, START)
    assert len(frame) > 0
    assert (pd.to_datetime(frame["_day"]) >= pd.Timestamp(START)).all()
    sums = frame[["raw_h", "raw_d", "raw_a"]].sum(axis=1)
    assert np.allclose(sums, 1.0)

    table = walkforward.report(walkforward.score("csl", config, frame))
    assert "all" in table.index
    assert table.loc["all", "fixtures"] == len(frame)


def test_a_fixture_is_priced_only_from_earlier_matches(tmp_path):
    """Pricing a match with its own result, or a later one, in the training set
    would flatter every score the harness reports. Deleting every match after
    the first priced day must leave that day's prices unchanged."""
    config = load_league("csl")
    full = walkforward.predict("csl", config, START)
    first_day = full["_day"].min()

    matches = pd.read_csv(walkforward.paths.for_league("csl").matches_csv)
    kept = matches[walkforward.parse_date_only_series(matches["Date"]) <= first_day]
    trimmed_path = tmp_path / "matches.csv"
    kept.to_csv(trimmed_path, index=False)
    trimmed = walkforward.predict("csl", config, START, matches_path=str(trimmed_path))

    columns = ["raw_h", "raw_d", "raw_a"]
    assert len(trimmed) > 0
    assert np.allclose(full[full["_day"] == first_day][columns].sort_index().to_numpy(),
                       trimmed[columns].sort_index().to_numpy())


def test_a_trialled_setting_reaches_the_fit():
    config = walkforward.configure(load_league("ligamx"), xi=0.004, blend=0.5, shrink=0)
    assert config.model.xi == 0.004
    assert (config.model.xg_blend.xg, config.model.xg_blend.goals) == (0.5, 0.5)
    assert config.model.shrinkage.enabled is False


def test_a_book_can_be_replayed_on_its_own():
    """How a paused league earns a book back (D35): its bets, not the best of all."""
    config = load_league("ligamx")
    frame = walkforward.predict("ligamx", config, "2026-07-01")
    every = walkforward.score("ligamx", config, frame)
    duel = walkforward.score("ligamx", config, frame, book="duel")
    none = walkforward.score("ligamx", config, frame, book="no-such-book")
    assert duel["clv"].notna().sum() <= every["clv"].notna().sum()
    assert none["clv"].notna().sum() == 0


def _fixture(kickoff: str) -> pd.DataFrame:
    """One played fixture whose raw model sees a big home edge at Duel."""
    return pd.DataFrame([{
        "Season": "Apertura 2026", "Res": "H", "Home": "Toluca", "Away": "Puebla",
        "kickoff_utc": kickoff, "raw_h": 0.70, "raw_d": 0.18, "raw_a": 0.12,
        "evidence": 40.0,
        "pinnacle_open_h": 2.00, "pinnacle_open_d": 3.60, "pinnacle_open_a": 3.90,
        "pinnacle_close_h": 1.90, "pinnacle_close_d": 3.70, "pinnacle_close_a": 4.20,
        "duel_open_h": 2.50, "duel_open_d": 3.40, "duel_open_a": 3.00,
    }])


def _opens(captured: str, proof: str) -> dict:
    return {("Toluca", "Puebla", "2026-10-17", "pinnacle"): {
        "home_odds": 2.00, "draw_odds": 3.60, "away_odds": 3.90,
        "captured_at": pd.Timestamp(captured), "last_update": "", "proof": proof,
    }}


#: When this league's capture began, as `capture_watch.watching_since` reads it.
CAPTURE_BEGAN = pd.Timestamp("2026-08-12T09:03:11Z")


def test_after_the_cutover_only_an_admitted_anchor_calibrates():
    """A `window` anchor is refused, as the engine refuses it, and an unanchored
    fixture does not bet however large its raw edge. In Liga MX's Duel replay
    every bet had come from exactly such fixtures."""
    config = _anchored_ligamx()
    frame = _fixture("2026-10-18T01:00:00Z")

    def score(opens):
        return walkforward.score("ligamx", config, frame, opens=opens,
                                 gate_from=CAPTURE_BEGAN)

    observed = score(_opens("2026-10-10T04:01:00Z", "observed"))
    assert observed.loc[0, "side"] == "home" and not observed.loc[0, "unanchored"]

    for opens in (_opens("2026-10-10T04:01:00Z", "window"), {}):
        refused = score(opens)
        assert refused.loc[0, "unanchored"]
        assert np.isnan(refused.loc[0, "clv"]) and refused.loc[0, "side"] == ""

    # Captured before the cutover, it is `legacy` and calibrates, as in the engine.
    legacy = score(_opens("2026-08-30T04:01:00Z", "window"))
    assert legacy.loc[0, "side"] == "home"


def test_an_unanchored_fixture_does_not_bet_before_the_cutover_either():
    """The cutover sets how strong an anchor's proof must be; it does not date the
    refusal of a fixture with no anchor. Liga MX's August Duel bets were these."""
    config = _anchored_ligamx()
    frame = _fixture("2026-08-21T01:00:00Z")
    scored = walkforward.score("ligamx", config, frame, opens={}, gate_from=CAPTURE_BEGAN)
    assert scored.loc[0, "unanchored"] and scored.loc[0, "side"] == ""


def test_before_capture_began_the_historical_replay_is_unchanged():
    """No capture proof exists for these, so the match table's opener is used and
    a fixture without one is priced raw, which is how D31 measured the rule."""
    config = load_league("ligamx")
    frame = _fixture("2026-08-10T01:00:00Z").assign(
        pinnacle_open_h=np.nan, pinnacle_open_d=np.nan, pinnacle_open_a=np.nan)
    scored = walkforward.score("ligamx", config, frame, opens={}, gate_from=CAPTURE_BEGAN)
    assert scored.loc[0, "side"] == "home" and not scored.loc[0, "unanchored"]
    ungated = walkforward.score("ligamx", config, frame, anchor_gate=False)
    assert np.allclose(scored[["p_h", "p_d", "p_a"]], ungated[["p_h", "p_d", "p_a"]])


def test_no_live_bet_is_made_without_an_admitted_anchor():
    config = _anchored_ligamx()
    frame = walkforward.predict("ligamx", config, "2026-07-01")
    scored = walkforward.score("ligamx", config, frame, book="duel")
    assert scored["unanchored"].any()
    assert scored.loc[scored["unanchored"], "clv"].isna().all()
