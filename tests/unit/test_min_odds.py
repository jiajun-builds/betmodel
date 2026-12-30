"""The lowest acceptable price agrees with the decision it describes (D62)."""

from dataclasses import replace

import pytest

from betmodel.config import load_league
from betmodel.signals import debias, engine
from betmodel.signals.ev import expected_value, min_odds

P = (0.318, 0.241, 0.441)


@pytest.mark.parametrize("p", [0.02, 0.229, 0.25, 0.441, 0.5, 0.55, 0.9])
@pytest.mark.parametrize("bar", [0.0, 0.10, 0.20])
def test_the_floor_clears_the_bar_and_a_cent_less_does_not(p, bar):
    floor = min_odds(p, bar)
    assert expected_value(p, floor) > bar
    below = expected_value(p, round(floor - 0.01, 2))
    assert below is None or below <= bar


@pytest.mark.parametrize("p", [None, 0.0, float("nan"), 1.5])
def test_no_probability_no_floor(p):
    assert min_odds(p, 0.10) is None


def test_the_bar_is_the_leagues_own_and_the_draw_has_one_though_it_never_fires():
    got = engine._min_odds(load_league("ligamx"), P, debias.MARKET_ANCHOR)
    assert got == {"home": 3.46, "draw": 4.57, "away": 2.5}
    assert "draw" not in load_league("ligamx").signals.sides


def test_an_uncalibrated_or_thin_fixture_has_no_floor():
    config, none = load_league("csl"), {"home": None, "draw": None, "away": None}
    assert engine._min_odds(config, P, debias.RAW) == none
    assert engine._min_odds(config, P, debias.MARKET_ANCHOR, ("Atlante",)) == none
    # a league that bets the model's own odds has one before Pinnacle opens (D64)
    assert engine._min_odds(load_league("ligamx"), P, debias.RAW)["away"] == 2.5


def test_a_floor_above_the_odds_cap_is_not_a_price_to_look_for():
    config = load_league("ligamx")
    capped = replace(config, signals=replace(config.signals, odds_cap=3.0))
    got = engine._min_odds(capped, P, debias.MARKET_ANCHOR)
    assert (got["home"], got["away"]) == (None, 2.5)
