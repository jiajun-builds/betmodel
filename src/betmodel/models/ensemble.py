"""Two views of a match, averaged (D63): a rating filter and a learned correction.

The production fit and its club offset (D38, D40) price a match from one kind of
rating. This module adds two others and publishes their equal logarithmic pool:

**The state-space rating** (``state_space``). One strength per club, in units of
``log(P home / P away)``, that drifts from day to day and jumps when a tournament
starts. Every played match is read three ways -- its no-vig close, its xG
difference and its goal difference -- each with its own noise, so the filter
weighs a precise close against a noisy scoreline rather than being told how.

**The learned correction** (``correction``). Production's own home share, moved by
a ridge regression that learned, on past matches priced a week ahead, what
separated production from the close: a rating built from past closes, a faster
xG rating, recent form, the knockout stage, altitude and distance.

**No price of the match being priced is ever read.** Past closes are training data,
as they already are for the club offset; the match's own opener enters, if at all,
only in ``signals.debias``.

Everything is computed as of a day, from matches strictly before it. The learned
part is refitted on the first of each month and in between applies that month's
coefficients to today's features, which is how it was tested. Where it has too
little to learn from, production's price stands in for it.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import poisson

from betmodel.config.schema import CorrectionConfig, LeagueConfig, StateSpaceConfig
from betmodel.models import team_offset
from betmodel.models.auxiliary import AuxiliaryRows
from betmodel.models.poisson import Outcome
from betmodel.signals.ev import devig

log = logging.getLogger(__name__)

#: One degree of longitude, in degrees of latitude, at Mexico's latitude.
_LONGITUDE_SCALE = 0.92
_GOALS = np.arange(10)

SHARE_COLUMNS = ("production", "market", "fast", "xg_form", "goal_form",
                 "knockout", "altitude", "distance")
DRAW_COLUMNS = ("production_draw", "market_draw", "fast_draw", "lopsided")


def _logit(p):
    return np.log(p / (1.0 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _split(share_logit, draw):
    """``(home, draw, away)`` rows from a home-share logit and a draw probability."""
    share = _sigmoid(share_logit)
    return np.column_stack([(1 - draw) * share, draw, (1 - draw) * (1 - share)])


def is_knockout(rounds: pd.Series) -> np.ndarray:
    """Regular rounds are numbered and the liguilla's are named.

    A blank is a regular round: the schedule provider sometimes leaves one out, and
    it has never been a knockout tie.
    """
    label = rounds.astype("string").str.strip().fillna("")
    return (pd.to_numeric(label, errors="coerce").isna() & (label != "")).to_numpy(bool)


def prepare(frame: pd.DataFrame, config: LeagueConfig) -> pd.DataFrame:
    """Played matches with their day, no-vig close and that close's margin."""
    history = team_offset.played_history(frame).reset_index(drop=True)
    prefix = config.odds.book(config.model.team_offset.book).schema_prefix
    for column in ("HxG", "AxG", "HG", "AG", "HExpG+", "AExpG+"):
        history[column] = pd.to_numeric(history[column], errors="coerce").astype(float)
    odds = history[[f"{prefix}_close_{leg}" for leg in "hda"]].apply(
        pd.to_numeric, errors="coerce").to_numpy(float)
    fair, margin = np.full((len(history), 3), np.nan), np.full(len(history), np.nan)
    for i in np.flatnonzero(np.isfinite(odds).all(1) & (odds > 1.0).all(1)):
        fair[i], margin[i] = devig(tuple(odds[i])), (1.0 / odds[i]).sum() - 1.0
    history["close_h"], history["close_d"], history["close_a"] = fair.T
    history["close_margin"] = margin
    return history


# --------------------------------------------------------------------------- #
# the state-space rating
# --------------------------------------------------------------------------- #

class StateSpaceRating:
    """A Kalman filter over club strengths, home advantage and two level offsets.

    The offsets let goals and xG sit at a different home edge from the close's
    without dragging it.
    """

    def __init__(self, clubs: Iterable[str], settings: StateSpaceConfig):
        self.s = settings
        self.index = {c: i for i, c in enumerate(sorted(set(clubs)))}
        n = self.n = len(self.index)
        self.mean = np.zeros(n + 3)          # clubs, home, goals offset, xG offset
        self.mean[n] = settings.home_start
        self.cov = np.diag([settings.prior_var] * n + [settings.home_prior_var]
                           + [settings.offset_prior_var] * 2)
        self.draw = None

    def _read(self, design, value, variance):
        gain = self.cov @ design
        gain_scale = design @ gain + variance
        self.mean += gain * (value - design @ self.mean) / gain_scale
        self.cov -= np.outer(gain, gain) / gain_scale

    def fit(self, past: pd.DataFrame) -> "StateSpaceRating":
        s, n, clubs = self.s, self.n, np.arange(self.n)
        day = season = None
        columns = ["_day", "Season", "Home", "Away", "HG", "AG", "HxG", "AxG",
                   "close_h", "close_a"]
        for d, tournament, home, away, hg, ag, hxg, axg, ch, ca in past[columns].itertuples(
                index=False, name=None):
            if day is not None:
                gap = max((d - day).days, 0)
                self.cov[clubs, clubs] += s.drift_per_day * gap
                self.cov[n, n] += s.home_drift_per_day * gap
                if tournament != season:
                    self.cov[clubs, clubs] += s.tournament_jump
            day, season = d, tournament
            design = np.zeros(n + 3)
            design[self.index[home]], design[self.index[away]], design[n] = 1.0, -1.0, 1.0
            if np.isfinite(ch):
                self._read(design, np.log(ch / ca), s.close_sd ** 2)
            for offset, scored, conceded, sd in ((n + 1, hg, ag, s.goals_sd),
                                                 (n + 2, hxg, axg, s.xg_sd)):
                if np.isfinite(scored) and np.isfinite(conceded):
                    shifted = design.copy()
                    shifted[offset] = 1.0
                    self._read(shifted, s.goal_to_logit * (scored - conceded),
                               (s.goal_to_logit * sd) ** 2)
        close = past[["close_h", "close_d", "close_a"]].dropna().to_numpy(float)
        if len(close) >= s.min_closes:
            gap = np.log(close[:, 0] / close[:, 2])
            self.draw = np.linalg.lstsq(np.column_stack([np.ones(len(gap)), gap ** 2]),
                                        _logit(close[:, 1]), rcond=None)[0]
        return self

    def price(self, fixtures: pd.DataFrame) -> np.ndarray:
        """1X2 rows; NaN for an unseen club or before the draw curve can be fitted."""
        out = np.full((len(fixtures), 3), np.nan)
        if self.draw is None:
            return out
        for k, (home, away) in enumerate(zip(fixtures["Home"], fixtures["Away"])):
            if home in self.index and away in self.index:
                gap = self.mean[self.index[home]] - self.mean[self.index[away]] + self.mean[self.n]
                out[k] = _split(gap, _sigmoid(self.draw[0] + self.draw[1] * gap ** 2))[0]
        return out


# --------------------------------------------------------------------------- #
# the pieces the correction learns from
# --------------------------------------------------------------------------- #

def _design(frame: pd.DataFrame, index: Mapping[str, int], away_sign: float) -> np.ndarray:
    x = np.zeros((len(frame), len(index) + 1))
    x[:, -1] = 1.0
    for column, sign in (("Home", 1.0), ("Away", away_sign)):
        at = frame[column].map(index)
        known = at.notna().to_numpy()
        x[np.flatnonzero(known), at[known].astype(int)] += sign
    return x


def market_rating(past: pd.DataFrame, fixtures: pd.DataFrame, day: pd.Timestamp,
                  settings: CorrectionConfig) -> np.ndarray:
    """Club ratings inferred from past closes: home-share logit and draw logit."""
    used = past[(past["_day"] >= day - pd.DateOffset(months=settings.market_window_months))
                & (past["close_margin"] <= settings.max_close_margin)]
    if len(used) < settings.min_closes:
        return np.full((len(fixtures), 2), np.nan)
    index = {c: i for i, c in enumerate(sorted(set(used["Home"]) | set(used["Away"])))}
    weight = np.exp(-settings.market_xi * (day - used["_day"]).dt.days.to_numpy())
    share = _logit(used["close_h"] / (used["close_h"] + used["close_a"])).to_numpy()
    draw = _logit(used["close_d"]).to_numpy()
    out = []
    for target, sign, ridge in ((share, -1.0, settings.market_ridge),
                                (draw, 1.0, settings.market_draw_ridge)):
        x = _design(used, index, sign)
        penalty = np.eye(x.shape[1]) * ridge
        penalty[-1, -1] = 1e-9
        beta = np.linalg.solve((x * weight[:, None]).T @ x + penalty, x.T @ (weight * target))
        out.append(_design(fixtures, index, sign) @ beta)
    return np.column_stack(out)


def fast_rating(past: pd.DataFrame, fixtures: pd.DataFrame, day: pd.Timestamp,
                settings: CorrectionConfig) -> np.ndarray:
    """A ridge Poisson on the xG blend that discounts every earlier tournament.

    Squads turn over between tournaments, so each one begun since a match
    multiplies its weight by ``tournament_carry``. Tournaments are counted by
    half-year, which is how this league's calendar runs.
    """
    out = np.full((len(fixtures), 2), np.nan)
    used = past.dropna(subset=["HExpG+", "AExpG+"])
    if len(used) < settings.min_fast_matches:
        return out
    index = {c: i for i, c in enumerate(sorted(set(used["Home"]) | set(used["Away"])))}
    n, m = len(index), len(used)
    home, away, row = (used["Home"].map(index).to_numpy(), used["Away"].map(index).to_numpy(),
                       np.arange(m))
    half = used["_day"].dt.year * 2 + (used["_day"].dt.month >= 7)
    begun = (day.year * 2 + (day.month >= 7)) - half.to_numpy()
    weight = np.tile(np.exp(-settings.fast_xi * (day - used["_day"]).dt.days.to_numpy())
                     * settings.tournament_carry ** begun, 2)
    y = np.concatenate([used["HExpG+"], used["AExpG+"]]).astype(float)
    x = np.zeros((2 * m, 2 * n + 2))         # attack, defence, level, home
    x[row, home], x[row, n + away], x[row, -1] = 1.0, -1.0, 1.0
    x[m + row, away], x[m + row, n + home], x[:, -2] = 1.0, -1.0, 1.0
    penalty = np.r_[np.full(2 * n, settings.fast_ridge), 1e-6, 1e-6]
    beta = np.zeros(2 * n + 2)
    beta[-2] = np.log(np.average(y, weights=weight))
    for _ in range(25):
        mean = np.exp(x @ beta)
        step = np.linalg.solve((x * (weight * mean)[:, None]).T @ x + np.diag(penalty),
                               x.T @ (weight * (y - mean)) - penalty * beta)
        beta += step
        if np.abs(step).max() < 1e-9:
            break
    for k, (h, a) in enumerate(zip(fixtures["Home"], fixtures["Away"])):
        if h not in index or a not in index:
            continue
        h, a = index[h], index[a]
        rates = np.exp([beta[-2] + beta[-1] + beta[h] - beta[n + a],
                        beta[-2] + beta[a] - beta[n + h]])
        grid = np.outer(*(poisson.pmf(_GOALS, r) for r in rates))
        win, draw, loss = np.tril(grid, -1).sum(), np.trace(grid), np.triu(grid, 1).sum()
        out[k] = _logit(win / (win + loss)), _logit(draw / grid.sum())
    return out


def recent_form(past: pd.DataFrame, fixtures: pd.DataFrame, matches: int) -> np.ndarray:
    """Mean xG and goal difference over each club's last matches, home minus away."""
    xg, goals = past["HxG"] - past["AxG"], past["HG"] - past["AG"]
    long = pd.concat([
        pd.DataFrame({"club": past[side], "day": past["_day"], "xg": sign * xg, "goals": sign * goals})
        for side, sign in (("Home", 1.0), ("Away", -1.0))]).sort_values("day", kind="stable")
    mean = long.groupby("club").tail(matches).groupby("club")[["xg", "goals"]].mean()
    return np.column_stack([
        (fixtures["Home"].map(mean[c]) - fixtures["Away"].map(mean[c])).astype(float).fillna(0.0)
        for c in ("xg", "goals")])


def geography(fixtures: pd.DataFrame, locations: Mapping[str, tuple[float, float, float]]) -> np.ndarray:
    """How much higher the home ground is (km), and the length of the trip (tens of degrees)."""
    out = np.zeros((len(fixtures), 2))
    for k, (home, away) in enumerate(zip(fixtures["Home"], fixtures["Away"])):
        if home in locations and away in locations:
            (lat, lon, alt), (lat2, lon2, alt2) = locations[home], locations[away]
            out[k] = (alt - alt2) / 1000.0, np.hypot(lat - lat2, (lon - lon2) * _LONGITUDE_SCALE) / 10.0
    return out


def _ridge(x: np.ndarray, y: np.ndarray, penalty: float):
    """Ridge on standardised columns with a free intercept; returns the predictor."""
    centre, scale = x.mean(0), x.std(0) + 1e-9
    z = np.column_stack([(x - centre) / scale, np.ones(len(x))])
    beta = np.linalg.solve(z.T @ z + np.diag(np.r_[np.full(x.shape[1], penalty), 1e-9]), z.T @ y)
    return lambda v: np.column_stack([(v - centre) / scale, np.ones(len(v))]) @ beta


# --------------------------------------------------------------------------- #
# the ensemble
# --------------------------------------------------------------------------- #

class Ensemble:
    """The league's history, ready to price any match as of any day.

    Building it replays the production fit over the past, once for each match day
    and once for a week before it, which is where the time goes. Pricing never
    reads a row dated on or after the day asked about, so one instance can price
    a whole walk-forward.
    """

    def __init__(self, frame: pd.DataFrame, config: LeagueConfig,
                 auxiliary: Sequence[AuxiliaryRows] | None = None):
        self.config, self.settings = config, config.model.ensemble
        self.auxiliary = auxiliary
        self.history = prepare(frame, config)
        days = sorted(self.history["_day"].unique())
        priced = team_offset.walk_forward(self.history, config, days, auxiliary)
        self.residuals = team_offset.residuals(self.history, priced, config)
        self.training = self._training_rows(days)
        self._fits: dict = {}
        self.stand_ins: dict[str, int] = {}

    def _before(self, day: pd.Timestamp) -> pd.DataFrame:
        return self.history[self.history["_day"] < day]

    def production(self, fixtures: pd.DataFrame, day: pd.Timestamp) -> np.ndarray:
        """The production fit with its club offset, as of ``day``."""
        day = pd.Timestamp(day).normalize()
        past = self._before(day)
        asked = pd.DataFrame({"Home": fixtures["Home"].to_numpy(),
                              "Away": fixtures["Away"].to_numpy(), "_day": day},
                             index=range(len(self.history), len(self.history) + len(fixtures)))
        priced = team_offset.walk_forward(pd.concat([past, asked]), self.config, [day], self.auxiliary)
        offsets = team_offset.estimate(self.residuals, day, self.config.model.team_offset) \
            if self.config.model.team_offset.enabled else team_offset.Offsets()
        out = np.full((len(fixtures), 3), np.nan)
        for k, (index, row) in enumerate(asked.iterrows()):
            if index in priced.index:
                p = priced.loc[index]
                out[k] = offsets.adjust(Outcome(p["raw_h"], p["raw_d"], p["raw_a"]),
                                        row["Home"], row["Away"])
        return out

    def features(self, fixtures: pd.DataFrame, day: pd.Timestamp,
                 production: np.ndarray) -> pd.DataFrame:
        s = self.settings.correction
        past = self._before(day)
        past = past[past["_day"] >= day - pd.DateOffset(months=s.window_months)]
        f = pd.DataFrame(index=fixtures.index)
        with np.errstate(invalid="ignore"):
            f["production"] = _logit(production[:, 0] / (production[:, 0] + production[:, 2]))
            f["production_draw"] = _logit(production[:, 1])
        f[["market", "market_draw"]] = market_rating(past, fixtures, day, s)
        f[["fast", "fast_draw"]] = fast_rating(past, fixtures, day, s)
        f[["xg_form", "goal_form"]] = recent_form(past, fixtures, s.form_matches)
        f["knockout"] = is_knockout(fixtures["Round"]).astype(float)
        f[["altitude", "distance"]] = geography(fixtures, self.settings.locations)
        f["lopsided"] = f["production"] ** 2
        return f

    def _training_rows(self, days) -> pd.DataFrame:
        """What the correction would have seen ``lead_days`` before each past match."""
        s, rows = self.settings.correction, []
        for match_day in days:
            day = match_day - pd.Timedelta(days=s.lead_days)
            if len(self._before(day)) < s.min_matches:
                continue
            played = self.history[self.history["_day"] == match_day]
            f = self.features(played, day, self.production(played, day))
            usable = played["close_margin"] <= s.max_close_margin
            share = _logit(played["close_h"] / (played["close_h"] + played["close_a"]))
            f["y"] = (share - f["production"]).where(usable)
            f["y_draw"] = _logit(played["close_d"]).where(usable)
            f["_day"] = match_day
            rows.append(f)
        if not rows:
            return pd.DataFrame(columns=["_day", "y", "y_draw", *SHARE_COLUMNS, *DRAW_COLUMNS])
        return pd.concat(rows).dropna()

    def correction(self, fixtures: pd.DataFrame, day: pd.Timestamp,
                   production: np.ndarray) -> np.ndarray:
        """Production moved by what past closes taught; NaN where it cannot say."""
        s, start = self.settings.correction, day.replace(day=1)
        if start not in self._fits:
            seen = self.training[self.training["_day"] < start]
            self._fits[start] = None if len(seen) < s.min_matches else (
                _ridge(seen[list(SHARE_COLUMNS)].to_numpy(float), seen["y"].to_numpy(float), s.ridge),
                _ridge(seen[list(DRAW_COLUMNS)].to_numpy(float), seen["y_draw"].to_numpy(float), s.ridge))
        out = np.full((len(fixtures), 3), np.nan)
        if self._fits[start] is None:
            return out
        f = self.features(fixtures, day, production)
        ok = np.isfinite(f.to_numpy(float)).all(1)
        if ok.any():
            share, draw = self._fits[start]
            f = f[ok]
            out[ok] = _split(f["production"].to_numpy() + share(f[list(SHARE_COLUMNS)].to_numpy(float)),
                             _sigmoid(draw(f[list(DRAW_COLUMNS)].to_numpy(float))))
        return out

    def price(self, fixtures: pd.DataFrame, day: pd.Timestamp) -> np.ndarray:
        """1X2 rows for ``fixtures`` (``Home``, ``Away``, ``Round``) as of ``day``.

        NaN only where production itself cannot price the pairing. ``stand_ins``
        says how many rows of the last call had production in place of each view.
        """
        day = pd.Timestamp(day).normalize()      # a time of day would admit that day's results
        production = self.production(fixtures, day)
        past = self._before(day)
        rating = StateSpaceRating(set(past["Home"]) | set(past["Away"]),
                                  self.settings.state_space).fit(past).price(fixtures)
        learned = self.correction(fixtures, day, production)
        views = [np.where(np.isfinite(v).all(1, keepdims=True), v, production) for v in (rating, learned)]
        priceable = np.isfinite(production).all(1)
        self.stand_ins = {
            name: int((priceable & ~np.isfinite(view).all(1)).sum())
            for name, view in (("state-space rating", rating), ("learned correction", learned))}
        w = self.settings.state_space_weight
        pooled = np.exp(w * np.log(views[0]) + (1 - w) * np.log(views[1]))
        return pooled / pooled.sum(1, keepdims=True)


def price_pairings(frame: pd.DataFrame, config: LeagueConfig, clubs: Iterable[str],
                   day: pd.Timestamp, upcoming: pd.DataFrame | None = None,
                   auxiliary: Sequence[AuxiliaryRows] | None = None) -> dict[tuple[str, str], Outcome]:
    """Every ordered pairing of ``clubs``, for ``simulations.csv``.

    A pairing's round is that of its next fixture on or after ``day``, because the
    knockout stage is priced differently; one with no fixture is a regular round.
    """
    day = pd.Timestamp(day).normalize()
    clubs = [str(c) for c in clubs]
    missing = sorted(set(clubs) - set(config.model.ensemble.locations))
    if missing:
        log.warning("%s: no location for %s in model.ensemble.locations; their trips are "
                    "priced as no distance and no altitude", config.id, ", ".join(missing))
    rounds: dict = {}
    if upcoming is not None and len(upcoming):
        ahead = upcoming.assign(_day=pd.to_datetime(upcoming["Date"]))
        for row in ahead[ahead["_day"] >= day].sort_values("_day").itertuples():
            rounds.setdefault((row.Home, row.Away), row.Round)
    pairs = pd.DataFrame([(h, a, rounds.get((h, a), 1)) for h in clubs for a in clubs if h != a],
                         columns=["Home", "Away", "Round"])
    model = Ensemble(frame, config, auxiliary)
    priced = model.price(pairs, day)
    for view, count in model.stand_ins.items():
        if count:
            log.warning("%s: the %s could not price %d of %d pairings; the plain model stands "
                        "in for it there", config.id, view, count, len(pairs))
    return {(h, a): Outcome(*map(float, p))
            for h, a, p in zip(pairs["Home"], pairs["Away"], priced) if np.isfinite(p).all()}
