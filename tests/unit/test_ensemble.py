"""The Liga MX ensemble (D63).

What is pinned is what would make it wrong quietly: that nothing dated on or after
the day asked about can reach a price, that the match's own odds are never read,
that the shipped code still says what the tested model said, and that a gap in the
data falls back to production instead of publishing a hole.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from betmodel import paths
from betmodel.config import ConfigError, load_league
from betmodel.config.schema import EnsembleConfig, StateSpaceConfig
from betmodel.models import ensemble, run
from betmodel.models.dc import fit_from_csv
from betmodel.models.poisson import Outcome

CUT = pd.Timestamp("2025-03-07")
#: A day with matches on it, so a same-day leak has something to leak.
MATCH_DAY = pd.Timestamp("2025-03-08")
FIXTURES = pd.DataFrame({
    "Home": ["Club America", "Tijuana", "Toluca"],
    "Away": ["Guadalajara", "Monterrey", "Puebla"],
    "Round": ["11", "11", "Final"],
})
#: What the model chosen in research/ligamx_model_upgrade priced on CUT.
PINNED = [[0.536168957, 0.254113658, 0.209717386],
          [0.305865973, 0.262684291, 0.431449736],
          [0.729982451, 0.165076729, 0.104940819]]


@pytest.fixture(scope="module")
def config():
    return load_league("ligamx")


@pytest.fixture(scope="module")
def frame():
    """The committed match table up to mid-2025, so later data cannot move a test."""
    table = pd.read_csv(paths.for_league("ligamx").matches_csv, low_memory=False)
    day = ensemble.team_offset.played_history(table)["_day"].reindex(table.index)
    return table[day < "2025-06-01"].reset_index(drop=True)


@pytest.fixture(scope="module")
def built(frame, config):
    return ensemble.Ensemble(frame, config)


@pytest.fixture(scope="module")
def priced(built):
    return built.price(FIXTURES, CUT)


def test_probabilities_are_probabilities(priced):
    assert np.isfinite(priced).all() and (priced > 0).all()
    assert priced.sum(1) == pytest.approx(1.0)


def test_nothing_on_or_after_the_day_reaches_a_price(frame, config, built):
    """Results, xG and closes from the day on are replaced by nonsense."""
    poisoned = frame.copy()
    day = ensemble.team_offset.played_history(poisoned)["_day"].reindex(poisoned.index)
    late = (day >= MATCH_DAY).to_numpy()
    assert late.sum() > 50 and (day == MATCH_DAY).any()
    rng = np.random.default_rng(0)
    for column in ("HG", "AG", "HxG", "AxG", "HExpG+", "AExpG+"):
        poisoned[column] = pd.to_numeric(poisoned[column], errors="coerce").astype(float)
        poisoned.loc[late, column] = rng.uniform(0, 6, late.sum())
    for leg in "hda":
        poisoned.loc[late, f"pinnacle_close_{leg}"] = rng.uniform(2.6, 3.4, late.sum())
    scrambled = ensemble.Ensemble(poisoned, config)
    clean = built.price(FIXTURES, MATCH_DAY)
    assert np.abs(scrambled.price(FIXTURES, MATCH_DAY) - clean).max() == 0.0
    # nor when the caller's day carries a time, which would let that day's results in
    evening = MATCH_DAY + pd.Timedelta(hours=23)
    assert np.abs(scrambled.price(FIXTURES, evening) - clean).max() == 0.0


def test_openers_are_never_read(frame, config, priced):
    blind = frame.drop(columns=[c for c in frame if "_open_" in c])
    assert np.abs(ensemble.Ensemble(blind, config).price(FIXTURES, CUT) - priced).max() == 0.0


def test_it_still_says_what_the_tested_model_said(priced):
    assert priced == pytest.approx(np.array(PINNED), abs=1e-6)


def test_the_knockout_stage_is_priced_differently(built):
    regular = FIXTURES.assign(Round="11")
    assert np.abs(built.price(regular, CUT)[2] - built.price(FIXTURES, CUT)[2]).max() > 1e-4


def test_a_missing_xg_does_not_spoil_the_rest(frame, config):
    """A match table row waiting for its xG is normal, and must cost only itself."""
    gap = frame.copy()
    day = ensemble.team_offset.played_history(gap)["_day"].reindex(gap.index)
    last = day[day < CUT].idxmax()
    gap.loc[last, ["HxG", "AxG", "HExpG+", "AExpG+"]] = np.nan
    out = ensemble.Ensemble(gap, config).price(FIXTURES, CUT)
    assert np.isfinite(out).all()


def test_a_club_nobody_has_seen_is_not_priced(built):
    odd = pd.DataFrame({"Home": ["Newcomers"], "Away": ["Toluca"], "Round": ["1"]})
    assert np.isnan(built.price(odd, CUT)).all()


def test_without_enough_history_the_correction_is_production(built):
    early = pd.Timestamp("2023-12-20")
    f = FIXTURES.iloc[:2]
    production = built.production(f, early)
    assert np.isnan(built.correction(f, early, production)).all()
    assert np.isfinite(built.price(f, early)).all()


def test_the_filter_trusts_a_close_more_than_a_scoreline():
    """One match, read two ways: the close says even, the score says 4-0."""
    row = dict(_day=pd.Timestamp("2025-01-10"), Season="s", Home="A", Away="B",
               HG=4.0, AG=0.0, HxG=np.nan, AxG=np.nan, close_h=0.42, close_d=0.28, close_a=0.30)
    both = ensemble.StateSpaceRating("AB", StateSpaceConfig()).fit(pd.DataFrame([row]))
    score = ensemble.StateSpaceRating("AB", StateSpaceConfig()).fit(
        pd.DataFrame([{**row, "close_h": np.nan, "close_d": np.nan, "close_a": np.nan}]))
    gap = lambda f: f.mean[0] - f.mean[1]
    assert 0 < gap(both) < gap(score)


def test_a_pairing_takes_its_next_fixtures_round(monkeypatch, frame, config, caplog):
    asked = {}

    class Stub:
        stand_ins = {"learned correction": 2}
        def __init__(self, *args): ...
        def price(self, pairs, day):
            asked["pairs"] = pairs
            return np.array([[0.5, 0.3, 0.2] if h == "Atlas" else [0.1, 0.2, 0.7]
                             for h in pairs["Home"]])

    monkeypatch.setattr(ensemble, "Ensemble", Stub)
    upcoming = pd.DataFrame({"Date": ["2025-05-20", "2025-05-10", "2025-02-01"],
                             "Home": ["Atlas"] * 3, "Away": ["Leon"] * 3,
                             "Round": ["1", "Semifinals", "5"]})      # the last is long gone
    out = ensemble.price_pairings(frame, config, ["Atlas", "Leon"], CUT, upcoming)
    rounds = asked["pairs"].set_index(["Home", "Away"])["Round"]
    assert rounds[("Atlas", "Leon")] == "Semifinals" and rounds[("Leon", "Atlas")] == 1
    # each price stays with its own pairing, the right way round
    assert out == {("Atlas", "Leon"): Outcome(0.5, 0.3, 0.2),
                   ("Leon", "Atlas"): Outcome(0.1, 0.2, 0.7)}
    assert "learned correction could not price 2 of 2" in caplog.text


def test_only_a_named_round_is_a_knockout():
    rounds = pd.Series(["1", 17, "Final", "Play-in", None, np.nan, ""], dtype=object)
    assert ensemble.is_knockout(rounds).tolist() == [False, False, True, True, False, False, False]


@pytest.mark.parametrize("fixture_file", ["listed", "empty", "missing"])
def test_the_model_stage_publishes_the_ensemble(monkeypatch, tmp_path, fixture_file):
    """The wiring: what the stage writes is the ensemble's price, asked with the
    fixture list, and a damaged list does not stop it."""
    real = paths.for_league("ligamx")
    listing = tmp_path / "upcoming.csv"
    if fixture_file == "listed":
        listing.write_text("Season,Round,Date,Time,Home,Away,kickoff_utc\n"
                           "S,Final,2027-05-20,01:00,Atlas,Leon,2027-05-21T01:00:00Z\n")
    elif fixture_file == "empty":
        listing.write_text("")

    class Paths:
        upcoming_fixtures_csv = str(listing)
        simulations_csv, team_stats_csv = str(tmp_path / "sims.csv"), str(tmp_path / "stats.csv")
        team_offsets_csv, model_meta_json = str(tmp_path / "off.csv"), str(tmp_path / "meta.json")
        matches_csv = real.matches_csv
        def ensure_dirs(self): ...

    asked = {}

    def price(frame, config, clubs, day, upcoming=None, auxiliary=None):
        asked["upcoming"] = upcoming
        return {("Atlas", "Leon"): Outcome(0.5, 0.3, 0.2)}

    monkeypatch.setattr(run.paths, "for_league", lambda league: Paths())
    monkeypatch.setattr(run.ensemble, "price_pairings", price)
    run.run_model("ligamx", today=pd.Timestamp("2026-12-30"))
    sims = pd.read_csv(tmp_path / "sims.csv").set_index(["Home Team", "Away Team"])
    assert sims.loc[("Atlas", "Leon"), ["Home Win Probability", "Draw Probability",
                                        "Away Win Probability"]].tolist() == [0.5, 0.3, 0.2]
    # the engine fires nothing on a file that does not name the configured model (D64)
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["model_version"] == load_league("ligamx").model_version
    if fixture_file == "listed":
        assert asked["upcoming"]["Round"].tolist() == ["Final"]
    else:
        assert asked["upcoming"] is None


def test_the_simulations_carry_it_and_keep_the_fit_where_it_is_silent(config):
    fit, _ = fit_from_csv(paths.for_league("ligamx").matches_csv, config)
    said = Outcome(0.5, 0.3, 0.2)
    sims = run.simulations_frame(fit, config, "2026-12-13", priced={("Atlas", "Leon"): said})
    plain = run.simulations_frame(fit, config, "2026-12-13")
    p = ["Home Win Probability", "Draw Probability", "Away Win Probability"]
    changed = (sims["Home Team"] == "Atlas") & (sims["Away Team"] == "Leon")
    assert tuple(sims.loc[changed, p].iloc[0]) == said
    pd.testing.assert_frame_equal(sims[~changed], plain[~changed])
    assert list(sims) == list(plain)


def test_only_liga_mx_runs_it():
    assert load_league("ligamx").model.ensemble.enabled is True
    assert load_league("csl").model.ensemble.enabled is False


def test_every_current_club_has_a_location(config):
    upcoming = pd.read_csv(paths.for_league("ligamx").upcoming_fixtures_csv)
    clubs = set(upcoming["Home"]) | set(upcoming["Away"])
    assert clubs <= set(config.model.ensemble.locations)


@pytest.mark.parametrize("raw, message", [
    ({"state_space": {"xg_sdd": 1}}, "unknown settings"),
    ({"weight": 0.5}, "unknown settings"),
    ({"state_space_weight": 1.5}, "state_space_weight"),
    ({"state_space": {"close_sd": 0}}, "close_sd"),
    ({"state_space": {"close_sd": float("nan")}}, "finite number"),
    ({"state_space": {"xg_sd": None}}, "finite number"),
    ({"state_space": {"min_closes": 0}}, "min_closes"),
    ({"correction": {"min_matches": 80.9}}, "whole number"),
    ({"correction": {"tournament_carry": 0}}, "tournament_carry"),
    ({"locations": {"Atlas": [1, 2]}}, "locations"),
])
def test_a_wrong_setting_is_refused(raw, message):
    with pytest.raises(ConfigError, match=message):
        EnsembleConfig.parse(raw, "model.ensemble")


def test_the_yaml_states_every_setting():
    """Defaults in code and values in YAML must not drift apart unseen."""
    import yaml
    with open("leagues/ligamx.yml", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)["model"]["ensemble"]
    parsed = load_league("ligamx").model.ensemble
    for part in ("state_space", "correction"):
        assert set(raw[part]) == {f.name for f in dataclasses.fields(getattr(parsed, part))}
