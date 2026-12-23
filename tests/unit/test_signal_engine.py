"""The signal decision.

The frozen baseline covers one league's firing path but not the other's, whose
best row sat at 0.196 against a 0.20 threshold. So the state machine is exercised
directly here, with quotes constructed to sit either side of each bar.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pandas as pd
import pytest
from scipy.optimize import brentq

from dataclasses import replace

from betmodel.config import load_league
from betmodel.dates import local_matchday
from betmodel.config.schema import DebiasConfig
from betmodel.fixtures.upcoming import Fixture
from betmodel.signals import debias
from betmodel.signals.engine import Best, Quote, _decide, fixture_id
from betmodel.signals.ev import devig


def _quote(book, side, odds, ev, proof="observed"):
    return Quote(book=book, side=side, odds=odds, ev=ev, proof=proof)


def _decide_with(league, quotes, *, method=debias.MARKET_ANCHOR, config=None, thin=()):
    """``method`` is what the de-bias actually produced for this fixture.

    It defaults to the anchored path because that is the state every other test
    here is about; the raw case has its own tests below.
    """
    config = config or load_league(league)
    best: dict[str, Best] = {}
    for side in ("home", "draw", "away"):
        same = [q for q in quotes if q.side == side]
        if same:
            winner = max(same, key=lambda q: q.odds)
            best[side] = Best(winner.book, winner.odds, winner.ev)
    return _decide(config, quotes, best, method, thin)


# --------------------------------------------------------------------------- #
# the bars
# --------------------------------------------------------------------------- #

def test_edge_above_the_threshold_fires():
    pick, state, ev, books = _decide_with("csl", [_quote("onexbet", "home", 3.0, 0.25)])
    assert (pick, state, books) == ("home", "bet", ("onexbet",))
    assert ev == 0.25


def test_edge_at_the_threshold_does_not_fire():
    """Strictly greater. The frozen CSL board's best row sat at 0.196 against a
    0.20 bar and correctly published nothing."""
    assert _decide_with("csl", [_quote("onexbet", "home", 3.0, 0.20)])[1] == ""


def test_a_long_shot_over_the_cap_is_surfaced_but_not_bettable():
    pick, state, _, books = _decide_with("csl", [_quote("onexbet", "home", 9.0, 0.40)])
    assert (pick, state) == ("home", "odds_cap")
    assert books == (), "a greyed row must show no book to bet with"


def test_state_is_bet_exactly_when_a_book_is_named():
    """The invariant that keeps every displayed logo a bet you should place."""
    for quotes in ([_quote("onexbet", "home", 3.0, 0.25)],
                   [_quote("onexbet", "home", 9.0, 0.40)],
                   [_quote("onexbet", "home", 3.0, 0.05)]):
        _, state, _, books = _decide_with("csl", quotes)
        assert (state == "bet") == bool(books)


# --------------------------------------------------------------------------- #
# pick first, then cap
# --------------------------------------------------------------------------- #

def test_adding_a_book_can_remove_a_bet():
    """Deliberate and inherited. The pick is chosen on the best price and only
    then checked against the cap, so a better price that is untouchable greys the
    row rather than falling back to a worse one. The long-shot tail is the
    least-edge slice; a row whose best price cannot be taken is not a row to bet.
    """
    alone = _decide_with("csl", [_quote("duel", "home", 6.5, 0.30)])
    assert alone[1] == "bet"

    with_second = _decide_with("csl", [
        _quote("duel", "home", 6.5, 0.30),
        _quote("onexbet", "home", 8.0, 0.60),
    ])
    assert with_second[1] == "odds_cap"


def test_the_highest_ev_side_wins_not_the_highest_odds():
    pick, _, _, _ = _decide_with("csl", [
        _quote("onexbet", "home", 3.0, 0.25),
        _quote("onexbet", "away", 6.0, 0.50),
    ])
    assert pick == "away"


def test_a_league_that_does_not_bet_the_draw_never_picks_it():
    pick, state, _, _ = _decide_with("csl", [_quote("onexbet", "draw", 4.0, 0.90)])
    assert (pick, state) == ("", "")


def test_a_league_that_bets_the_draw_can_pick_it():
    """No shipped league bets the draw since D34; the capability still holds."""
    config = load_league("ligamx")
    config = replace(config, signals=replace(config.signals, allow_draw=True, paused=False))
    pick, state, _, _ = _decide_with("ligamx", [_quote("duel", "draw", 4.0, 0.30)],
                                     config=config)
    assert (pick, state) == ("draw", "bet")


def test_a_paused_league_records_the_would_be_bet_without_betting_it():
    """The row keeps its pick and EV -- that is the record the league will be
    judged on -- but carries no book to place, so nothing reads it as a bet."""
    config = load_league("csl")
    paused = replace(config, signals=replace(config.signals, paused=True))
    pick, state, ev, books = _decide_with(
        "csl", [_quote("onexbet", "home", 3.0, 0.30)], config=paused)
    assert (pick, state, books) == ("home", "paused", ())
    assert ev == 0.30


def test_pausing_is_checked_last_so_an_unanchored_edge_still_says_so():
    """Otherwise the anchor rescue, which looks for `unanchored`, would stop
    buying anchors for a paused league, and the capture would quietly change."""
    config = load_league("csl")
    paused = replace(config, signals=replace(config.signals, paused=True))
    _, state, _, _ = _decide_with("csl", [_quote("onexbet", "home", 3.0, 0.30)],
                                  config=paused, method=debias.RAW)
    assert state == "unanchored"


def test_liga_mx_does_not_pick_the_draw_until_it_has_evidence():
    """Under the anchor a draw signal is a soft book against Pinnacle's no-vig
    draw, a bet the validating backtest held once in 145 (D34)."""
    pick, state, _, _ = _decide_with("ligamx", [_quote("duel", "draw", 4.0, 0.30)])
    assert (pick, state) == ("", "")


# --------------------------------------------------------------------------- #
# the provenance gate
# --------------------------------------------------------------------------- #

def test_an_unproven_price_cannot_fire_where_proof_is_required():
    assert load_league("ligamx").signals.require_price_proof is True
    assert _decide_with("ligamx", [_quote("duel", "home", 3.0, 0.30, proof="")])[1] == ""


def test_there_is_no_fallback_to_a_worse_but_proven_side():
    """Choosing a bet on the strength of its paperwork rather than its edge."""
    pick, state, _, _ = _decide_with("ligamx", [
        _quote("duel", "home", 3.0, 0.40, proof=""),
        _quote("duel", "away", 2.0, 0.20, proof="observed"),
    ])
    assert (pick, state) == ("", "")


def test_proof_is_not_required_where_the_league_has_no_evidence_yet():
    """One league has no unpriced-observation history at all, so requiring proof
    there would publish nothing."""
    assert load_league("csl").signals.require_price_proof is False
    assert _decide_with("csl", [_quote("onexbet", "home", 3.0, 0.30, proof="")])[1] == "bet"


# --------------------------------------------------------------------------- #
# identity
# --------------------------------------------------------------------------- #

def test_the_fixture_id_uses_the_local_matchday_not_the_utc_one():
    """A 19:00 kickoff in a UTC-6 league falls on the next UTC day, and naming
    the fixture by that day names a day nobody played on."""
    config = load_league("ligamx")
    fixture = Fixture(
        home="Necaxa", away="Cruz Azul",
        kickoff=datetime(2026, 8, 29, 1, 0, tzinfo=timezone.utc), round="6",
        season="Apertura 2026",
    )
    assert fixture_id(config, fixture) == "MEX-apertura-2026-6-2026-08-28-necaxa-cruz-azul"


def test_a_fixture_is_named_by_its_own_season_not_the_configs():
    """The config names one season and a list can hold two; a rollover must not
    rename a match already published."""
    config = load_league("ligamx")
    at = datetime(2027, 1, 9, 3, 0, tzinfo=timezone.utc)
    named = lambda season: fixture_id(config, Fixture("Atlas", "Leon", at, "1", season))
    assert named("Clausura 2027").startswith("MEX-clausura-2027-1-")
    assert named("Apertura 2026").startswith("MEX-apertura-2026-1-")
    assert named("") == fixture_id(config, Fixture("Atlas", "Leon", at, "1", config.season))


def test_accents_do_not_reach_an_identifier():
    config = load_league("ligamx")
    fixture = Fixture(
        home="Club América", away="León",
        kickoff=datetime(2026, 8, 29, 1, 0, tzinfo=timezone.utc), round="6",
    )
    assert fixture_id(config, fixture).endswith("club-america-leon")


# --------------------------------------------------------------------------- #
# de-vig
# --------------------------------------------------------------------------- #

def _log_devig(odds):
    """The logarithmic function, solved independently of the implementation.

    ``p_i = q_i ** k`` for the ``k`` that makes the triple sum to one. Solved
    with a different root finder than the engine's bisection, so this states the
    method rather than restating the code.
    """
    q = [1.0 / o for o in odds]
    k = brentq(lambda k: sum(x ** k for x in q) - 1.0, 1e-6, 100.0)
    return tuple(x ** k for x in q)


def test_the_devig_is_the_logarithmic_function_not_a_proportional_shave():
    odds = (2.1, 3.3, 3.4)
    fair = devig(odds)
    assert fair == pytest.approx(_log_devig(odds))
    assert sum(fair) == pytest.approx(1.0)

    # The distinction is not academic: proportional shaves every price by the
    # same fraction, the logarithmic function shaves the longshot harder. On this
    # triple the draw moves nearly four tenths of a point, which is the scale the
    # anchor correction itself operates at.
    total = sum(1.0 / o for o in odds)
    proportional = tuple((1.0 / o) / total for o in odds)
    assert fair[0] > proportional[0]
    assert fair[1] < proportional[1]
    assert fair[2] < proportional[2]


def test_a_vig_free_triple_is_returned_unchanged():
    """k solves to exactly 1 when the book has no margin, so the method is the
    identity there -- the same fixed point proportional normalisation has."""
    assert devig((3.0, 3.0, 3.0)) == pytest.approx((1 / 3, 1 / 3, 1 / 3))
    assert devig((2.0, 4.0, 4.0)) == pytest.approx((0.5, 0.25, 0.25))


def test_a_price_at_or_below_evens_falls_back_rather_than_failing():
    """No exponent pulls an implied probability of 1.0 below itself. Callers
    reject such a triple before it gets here; the function stays total anyway."""
    fair = devig((1.0, 5.0, 6.0))
    assert sum(fair) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# de-bias
# --------------------------------------------------------------------------- #

#: The draw replacement, as Liga MX runs it and CSL did before D38.
DRAW_ONLY = DebiasConfig(method="market_anchor", lam=1.0, anchor_book="pinnacle")


def test_full_anchoring_replaces_the_draw_with_the_market_and_keeps_the_sum():
    config = DRAW_ONLY
    probabilities, method = debias.apply((0.45, 0.25, 0.30), config,
                                         anchor_odds=(2.1, 3.3, 3.4))
    assert method == "market_anchor"
    assert probabilities[1] == pytest.approx(_log_devig((2.1, 3.3, 3.4))[1])
    assert sum(probabilities) == pytest.approx(1.0)


def test_home_and_away_keep_their_relative_strength():
    config = DRAW_ONLY
    raw = (0.45, 0.25, 0.30)
    out, _ = debias.apply(raw, config, anchor_odds=(2.1, 3.3, 3.4))
    assert out[0] / out[2] == pytest.approx(raw[0] / raw[2])


def test_liga_mx_pools_with_csls_weight():
    """D40: Liga MX has openers for one tournament only, so the weight is CSL's,
    taken unfitted, rather than one estimated on 45 fixtures."""
    assert load_league("ligamx").signals.debias.pool_weight == pytest.approx(0.38)


def test_csl_pools_all_three_outcomes_with_the_anchor():
    """D38: the home/away split had been left entirely to the model, which is
    where its error lives. Pooling covers all three, the model at weight 0.38."""
    config = load_league("csl").signals.debias
    assert config.pool_weight == pytest.approx(0.38)
    raw, odds = (0.45, 0.25, 0.30), (2.1, 3.3, 3.4)
    out, method = debias.apply(raw, config, anchor_odds=odds)
    assert method == "market_anchor"
    market = _log_devig(odds)
    logs = [0.38 * math.log(m) + 0.62 * math.log(a) for m, a in zip(raw, market)]
    total = sum(math.exp(x) for x in logs)
    assert out == pytest.approx(tuple(math.exp(x) / total for x in logs))
    assert out[0] / out[2] != pytest.approx(raw[0] / raw[2])


def test_the_pool_runs_from_the_model_to_the_anchor():
    raw, odds = (0.45, 0.25, 0.30), (2.1, 3.3, 3.4)
    assert debias.pool(raw, odds, 1.0) == pytest.approx(raw)
    assert debias.pool(raw, odds, 0.0) == pytest.approx(_log_devig(odds))
    for w in (0.2, 0.38, 0.7):
        assert sum(debias.pool(raw, odds, w)) == pytest.approx(1.0)


def test_the_pool_moves_the_side_the_model_overrates_toward_the_market():
    """The failure it exists for: the model likes the underdog, the market does
    not, and the threshold picks exactly that side."""
    raw, odds = (0.24, 0.24, 0.52), (6.0, 4.9, 1.45)
    pooled = debias.pool(raw, odds, 0.38)
    assert _log_devig(odds)[0] < pooled[0] < raw[0]


def test_a_pooled_fixture_with_no_anchor_still_ships_raw_and_cannot_fire():
    config = load_league("csl")
    out, method = debias.apply((0.45, 0.25, 0.30), config.signals.debias, anchor_odds=None)
    assert method == "raw"
    state = _decide_with("csl", [_quote("onexbet", "home", 3.0, 0.35)], method=method)[1]
    assert state == "unanchored"


def test_a_fixture_with_no_anchor_ships_the_raw_grid():
    """The normal state for a fixture no anchor book has opened. Not a failure,
    and the method label records which path ran."""
    raw = (0.45, 0.25, 0.30)
    out, method = debias.apply(raw, load_league("csl").signals.debias, anchor_odds=None)
    assert (out, method) == (raw, "raw")


# --------------------------------------------------------------------------- #
# the anchor gate
# --------------------------------------------------------------------------- #

def test_an_edge_found_on_raw_probabilities_is_surfaced_but_never_bet():
    """The bar was cleared using numbers the league says are the wrong ones.

    A fixture's prices arrive over a window -- the soft books minutes after it
    appears, the anchor on its own slower poll -- so an edge computed before the
    anchor lands is an edge against an uncalibrated grid. Measured on 664
    walk-forward fixtures, anchoring moves log loss by -0.008 (95% CI
    [-0.015, -0.001]) and shifts a fixture's EV in either direction by several
    points, which is more than enough to move one across a 0.20 bar.
    """
    pick, state, ev, books = _decide_with(
        "csl", [_quote("onexbet", "home", 3.0, 0.25)], method=debias.RAW
    )
    assert state == "unanchored"
    assert books == (), "an empty book list is what stops it being presented as a bet"
    assert pick == "home", "the provisional side is still worth showing"
    assert ev == 0.25


def test_the_anchor_gate_only_applies_where_the_league_asked_for_an_anchor():
    """A league configured `none` is not waiting for anything, so raw IS its answer."""
    config = load_league("csl")
    unanchored_league = replace(
        config,
        signals=replace(config.signals, debias=DebiasConfig(method="none")),
    )
    pick, state, _, books = _decide_with(
        "csl", [_quote("onexbet", "home", 3.0, 0.25)],
        method=debias.RAW, config=unanchored_league,
    )
    assert (pick, state, books) == ("home", "bet", ("onexbet",))


def test_an_unanchored_edge_is_reported_as_unanchored_not_as_over_the_cap():
    """Both bars are decided from an EV the anchor gate has just called suspect,
    so the reason given is the one that came first."""
    _, state, _, books = _decide_with(
        "csl", [_quote("onexbet", "home", 12.0, 0.9)], method=debias.RAW
    )
    assert state == "unanchored", "the cap verdict rests on the same doubtful EV"
    assert books == ()


def test_an_anchored_edge_still_fires_normally():
    """The gate must not be a blanket suppressor."""
    _, state, _, books = _decide_with(
        "csl", [_quote("onexbet", "home", 3.0, 0.25)], method=debias.MARKET_ANCHOR
    )
    assert (state, books) == ("bet", ("onexbet",))


# --------------------------------------------------------------------------- #
# the anchor must be a proven opener
# --------------------------------------------------------------------------- #

def _fixture_row(home="A", away="B", days=5):
    from datetime import timedelta
    return Fixture(home=home, away=away, round="1",
                   kickoff=datetime.now(timezone.utc) + timedelta(days=days))


def test_an_unproven_anchor_is_treated_as_no_anchor(monkeypatch):
    """`reduce` has always derived this proof; the signal path never asked.

    A Pinnacle price we simply happen to hold is not evidence of an opening line.
    It may have been posted after the market moved, and the backtest that
    validates this strategy was run on true openers, so firing on it would be
    running an untested variant rather than a weaker version of the same thing.
    """
    from betmodel.signals import engine

    priced = {"home_odds": 2.0, "draw_odds": 3.4, "away_odds": 4.0,
              "captured_at": None, "last_update": "", "provenance": "", "lead_h": 120.0}
    config = load_league("csl")

    row = _fixture_row()
    day = local_matchday(row.kickoff, config.timezone)

    def _opens(*_a, **_k):
        return {
            ("A", "B", day, "pinnacle"): {**priced, "proof": ""},      # unproven
            ("A", "B", day, "duel"): {**priced, "proof": "window", "away_odds": 6.0},
        }

    monkeypatch.setattr(engine.reduce_module, "collapse_opens", _opens)
    monkeypatch.setattr(engine, "load_upcoming", lambda *_a, **_k: [row])
    monkeypatch.setattr(engine, "_model_probabilities",
                        lambda *a, **k: {("A", "B"): (0.30, 0.24, 0.46)},
                        raising=False)

    built = engine.build_signals("csl", config)
    assert built, "the fixture is priced, so it must produce a row"
    assert built[0].debias_method == debias.RAW
    assert built[0].state != "bet", "an unproven anchor must not produce a bet"


def test_a_proven_anchor_still_calibrates(monkeypatch):
    """The counterpart, so the gate above cannot pass by suppressing everything."""
    from betmodel.signals import engine

    priced = {"home_odds": 2.0, "draw_odds": 3.4, "away_odds": 4.0,
              "captured_at": None, "last_update": "", "provenance": "", "lead_h": 120.0}
    config = load_league("csl")

    row = _fixture_row()
    day = local_matchday(row.kickoff, config.timezone)

    def _opens(*_a, **_k):
        return {
            ("A", "B", day, "pinnacle"): {**priced, "proof": "window"},
            ("A", "B", day, "duel"): {**priced, "proof": "window", "away_odds": 6.0},
        }

    monkeypatch.setattr(engine.reduce_module, "collapse_opens", _opens)
    monkeypatch.setattr(engine, "load_upcoming", lambda *_a, **_k: [row])
    monkeypatch.setattr(engine, "_model_probabilities",
                        lambda *a, **k: {("A", "B"): (0.30, 0.24, 0.46)})

    built = engine.build_signals("csl", config)
    assert built and built[0].debias_method == debias.MARKET_ANCHOR


def test_an_edge_that_was_gone_when_the_anchor_landed_is_not_an_edge(monkeypatch, tmp_path):
    """Duel opened at 6.0 days before Pinnacle and was at 3.6 when Pinnacle opened (D56)."""
    from betmodel.signals import engine

    at = pd.Timestamp.now(tz="UTC").floor("s") - pd.Timedelta(minutes=10)
    base = {"home_odds": 2.0, "draw_odds": 3.4, "away_odds": 4.0, "last_update": "",
            "provenance": "", "lead_h": 120.0, "proof": "observed"}
    config, row = load_league("ligamx"), _fixture_row()
    day = local_matchday(row.kickoff, config.timezone)
    monkeypatch.setattr(engine.reduce_module, "collapse_opens", lambda *_a, **_k: {
        ("A", "B", day, "pinnacle"): {**base, "captured_at": at},
        ("A", "B", day, "duel"): {**base, "away_odds": 6.0,
                                  "captured_at": at - pd.Timedelta(days=3)}})
    monkeypatch.setattr(engine, "load_upcoming", lambda *_a, **_k: [row])
    monkeypatch.setattr(engine, "_model_probabilities",
                        lambda *a, **k: {("A", "B"): (0.45, 0.28, 0.27)})
    monkeypatch.setattr(engine, "team_evidence", lambda *_a, **_k: {})
    path = tmp_path / "bet_requote.csv"

    def judged():
        built = engine.build_signals("ligamx", config, requote_path=str(path))[0]
        quote = next(q for q in built.quotes if q.side == "away")
        return built.state, quote.odds, quote.proof

    assert judged() == ("paused", 6.0, "observed")              # the would-be bet
    path.write_text(
        "home_team,away_team,matchday,bookmaker,requoted_at,home_odds,draw_odds,away_odds\n"
        f"A,B,{day},duel,{at.isoformat()},2.1,3.4,3.6\n")
    assert judged() == (engine.STATE_NONE, 3.6, "observed")


# --------------------------------------------------------------------------- #
# the proof cutover
# --------------------------------------------------------------------------- #

def _anchor(proof, captured):
    return {"home_odds": 2.0, "draw_odds": 3.4, "away_odds": 4.0,
            "proof": proof, "captured_at": captured}


#: A key no exemption covers, for the cases that are about the proof alone.
UNEXEMPT = ("csl", "A", "B", "2026-09-01", "pinnacle")


def test_an_anchor_banked_before_the_cutover_keeps_the_weaker_proof():
    """Refusing them would retroactively void prices captured correctly under the
    rules of the day: the evidence the strong proof needs was not being recorded."""
    from betmodel.signals.engine import ANCHOR_PROOF_CUTOVER as C, _anchor_admission
    from datetime import timedelta

    assert _anchor_admission(UNEXEMPT, _anchor("window", C - timedelta(days=1)))


def test_an_anchor_banked_after_the_cutover_must_earn_the_strong_proof():
    from betmodel.signals.engine import ANCHOR_PROOF_CUTOVER as C, _anchor_admission
    from datetime import timedelta

    assert not _anchor_admission(UNEXEMPT, _anchor("window", C + timedelta(days=1)))
    assert _anchor_admission(UNEXEMPT, _anchor("observed", C + timedelta(days=1)))


def test_no_proof_is_never_enough_on_either_side_of_the_cutover():
    from betmodel.signals.engine import ANCHOR_PROOF_CUTOVER as C, _anchor_admission
    from datetime import timedelta

    assert not _anchor_admission(UNEXEMPT, _anchor("", C - timedelta(days=1)))
    assert not _anchor_admission(UNEXEMPT, _anchor("", C + timedelta(days=1)))


def test_the_admission_says_which_case_it_was():
    """A boolean cannot be published. `market_anchor` alone does not distinguish
    a proven opener from one a human waved through, and the board reads the
    published payload rather than this function."""
    from betmodel.signals import engine
    from datetime import timedelta

    C = engine.ANCHOR_PROOF_CUTOVER
    assert _anchor_admission_of("observed", C + timedelta(days=1)) == engine.ANCHOR_OBSERVED
    assert _anchor_admission_of("window", C - timedelta(days=1)) == engine.ANCHOR_LEGACY


def _anchor_admission_of(proof, captured):
    from betmodel.signals.engine import _anchor_admission
    return _anchor_admission(UNEXEMPT, _anchor(proof, captured))


# --------------------------------------------------------------------------- #
# exemptions: a human opening the strictest gate by hand
# --------------------------------------------------------------------------- #

def _exempted_case():
    """One declared exemption and the anchor it is pinned to."""
    from betmodel.signals.engine import ANCHOR_PROOF_EXEMPTIONS
    key, ex = next(iter(ANCHOR_PROOF_EXEMPTIONS.items()))
    anchor = {
        "home_odds": ex.odds[0], "draw_odds": ex.odds[1], "away_odds": ex.odds[2],
        "proof": "window", "captured_at": ex.captured_at,
    }
    return key, ex, anchor


def test_an_exemption_admits_the_capture_it_names():
    from betmodel.signals.engine import ANCHOR_EXEMPT, _anchor_admission
    key, _, anchor = _exempted_case()
    assert _anchor_admission(key, anchor) == ANCHOR_EXEMPT


def test_an_exemption_does_not_travel_to_a_different_capture():
    """The pin is the point. A repaired row, an earlier price found, a fixture
    rescheduled -- any of them means the price under the exemption is not the one
    that was examined, and the fixture goes back to unanchored."""
    from betmodel.signals.engine import _anchor_admission
    from datetime import timedelta
    key, ex, anchor = _exempted_case()

    assert not _anchor_admission(key, {**anchor, "captured_at": ex.captured_at + timedelta(minutes=1)})
    assert not _anchor_admission(key, {**anchor, "home_odds": ex.odds[0] + 0.01})
    assert not _anchor_admission(key, {**anchor, "draw_odds": ex.odds[1] + 0.01})
    assert not _anchor_admission(key, {**anchor, "away_odds": ex.odds[2] + 0.01})


def test_an_exemption_does_not_travel_to_another_fixture_or_book():
    from betmodel.signals.engine import _anchor_admission
    key, _, anchor = _exempted_case()
    league, home, away, day, book = key

    for other in (
        (league, home, away, day, "betfair_ex_eu"),
        (league, home, "Someone Else", day, book),
        (league, home, away, "2026-09-20", book),
        ("csl", home, away, day, book),
    ):
        assert not _anchor_admission(other, anchor), other


def test_an_exemption_still_needs_some_proof():
    """It relaxes `observed` to `window`, not to nothing. An anchor with no proof
    at all may have been quoting before anyone ever looked, which is the case no
    amount of reasoning after the fact can settle."""
    from betmodel.signals.engine import _anchor_admission
    key, _, anchor = _exempted_case()
    assert not _anchor_admission(key, {**anchor, "proof": ""})


def test_every_exemption_states_what_was_examined():
    """The only thing between an exemption and a rubber stamp is the reason, and
    a reason nobody had to write is one nobody had to have."""
    from betmodel.signals.engine import ANCHOR_PROOF_EXEMPTIONS
    for key, ex in ANCHOR_PROOF_EXEMPTIONS.items():
        assert len(ex.why) > 200, f"{key}: say what was examined"
        assert ex.last_seen_unpriced < ex.captured_at, key
        assert ex.blind_hours > 0, key


def _remembered(league, home, away, day):
    from betmodel import paths, teams
    from betmodel.odds import pinnacle_listing
    names = teams.for_league(league)
    for e in pinnacle_listing.load(paths.for_league(league).pinnacle_listing_json)["events"]:
        if (names.to_standard(e["home"]), names.to_standard(e["away"]), e["matchday"]) == (home, away, day):
            return {**dict(zip(("home_odds", "draw_odds", "away_odds"), e["odds"])),
                    "captured_at": datetime.fromisoformat(e["first_priced_at"].replace("Z", "+00:00")),
                    "proof": "observed" if e["last_absent_at"] else "window"}
    return None


def test_every_exemption_still_matches_the_data_it_was_written_against():
    """A pin that has quietly detached is doing nothing, and looks identical to
    one that is working. Reducing the real capture history is what tells them
    apart: if this fails the price on file is not the price that was examined."""
    from betmodel.config import load_league
    from betmodel.odds import reduce as reduce_module
    from betmodel.signals.engine import ANCHOR_PROOF_EXEMPTIONS

    by_league: dict[str, dict] = {}
    for (league, home, away, day, book), ex in ANCHOR_PROOF_EXEMPTIONS.items():
        if league not in by_league:
            by_league[league] = reduce_module.collapse_opens(league, load_league(league))
        anchor = by_league[league].get((home, away, day, book))
        if anchor is None:
            # Not adopted yet: the league listing still holds it, and that is the
            # row the capture will bank (D54).
            anchor = _remembered(league, home, away, day)
        assert anchor is not None, f"{league} {home} v {away} {day}: no anchor on file"
        assert anchor["captured_at"] == ex.captured_at, f"{home} v {away}: captured_at moved"
        held = (anchor["home_odds"], anchor["draw_odds"], anchor["away_odds"])
        assert held == ex.odds, f"{home} v {away}: the price on file is {held}"
        assert anchor["proof"] != "observed", (
            f"{home} v {away}: this anchor now earns the strong proof on its own; "
            "delete the exemption"
        )


def test_the_cutover_expires_by_itself():
    """It applies to evidence, not to a stretch of calendar. Every fixture kicks
    off, so once none predates it the constant is dead and can be deleted."""
    from betmodel.signals.engine import ANCHOR_PROOF_CUTOVER
    assert ANCHOR_PROOF_CUTOVER.tzinfo is not None, "a naive boundary would compare wrong"


# --------------------------------------------------------------------------- #
# thin evidence
# --------------------------------------------------------------------------- #

def test_a_club_with_too_little_history_cannot_be_bet_on():
    """Shrinkage regularises a thin rating without making it trustworthy.

    Its target is the league mean, which for a promoted side is the wrong prior:
    it pulls a club nobody has seen toward average and therefore overrates it.
    Measured on Atlante six matches in, the model sat 6.0 points above Pinnacle's
    no-vig line on its own fixture -- the difference between a -1.5% price and a
    +21.3% signal.
    """
    pick, state, ev, books = _decide_with(
        "csl", [_quote("onexbet", "home", 3.0, 0.25)], thin=("Atlante",)
    )
    assert state == "thin_evidence"
    assert books == (), "surfaced, never bet"
    assert (pick, ev) == ("home", 0.25), "the edge is still worth showing"


def test_a_thin_club_is_reported_before_a_missing_anchor():
    """Both mean the number is not to be trusted, but only one is fixable by a
    request: an anchor can be fetched, matches can only be played."""
    _, state, _, _ = _decide_with(
        "csl", [_quote("onexbet", "home", 3.0, 0.25)],
        method=debias.RAW, thin=("Atlante",),
    )
    assert state == "thin_evidence"


def test_both_clubs_are_checked_not_just_the_one_backed():
    """A fixture is only as well understood as its worse understood side."""
    for thin in (("Home FC",), ("Away FC",)):
        _, state, _, _ = _decide_with(
            "csl", [_quote("onexbet", "home", 3.0, 0.25)], thin=thin
        )
        assert state == "thin_evidence", thin


def test_a_league_that_sets_no_threshold_is_unaffected():
    _, state, _, books = _decide_with("csl", [_quote("onexbet", "home", 3.0, 0.25)])
    assert (state, books) == ("bet", ("onexbet",))


def test_missing_team_stats_disables_the_check_rather_than_muting_the_league(tmp_path):
    """Failing the other way would make a missing sidecar look like a drought."""
    from betmodel.signals.engine import team_evidence
    assert team_evidence("csl", str(tmp_path / "absent.csv")) == {}
