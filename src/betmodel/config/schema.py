"""Typed league configuration.

Every value here was a module-level constant in one of the two pre-merge repos.
The point of moving them is that the engine stops knowing which league it is
running: it reads a :class:`LeagueConfig` and behaves accordingly.

Validation is deliberately strict and happens at load time. A silently wrong
parameter is far more expensive than a refused start, because the pipeline runs
unattended in CI and publishes to a live board.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

# A book's role decides what its price is allowed to do, not merely where it
# came from. Kept as an enum-ish tuple so an unknown role is a load error.
BOOK_ROLES = ("bet", "anchor", "reference")

#: Stage network requirement. ``residential`` means the provider blocks
#: datacenter IPs, so the stage cannot run on a stock CI runner without a
#: residential egress path. This is a property of the provider, not the league.
NETWORKS = ("cloud", "residential")

DEBIAS_METHODS = ("none", "market_anchor")




class ConfigError(ValueError):
    """A league config is malformed. Always fatal; never degrade to a default."""


def _req(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"{where}: missing required key {key!r}")
    return mapping[key]


def _one_of(value: Any, allowed: Sequence[str], where: str) -> str:
    if value not in allowed:
        raise ConfigError(f"{where}: {value!r} is not one of {list(allowed)}")
    return str(value)


# --------------------------------------------------------------------------- #
# providers and sources
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ProviderConfig:
    """An upstream API and its league-specific parameters.

    Parameters stay an open mapping so a new provider can be introduced by
    adding a module plus YAML, without editing this schema. Access them through
    :meth:`require` so a missing one fails with the league's name attached.
    """

    name: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def require(self, key: str) -> Any:
        if key not in self.params:
            raise ConfigError(
                f"provider {self.name!r}: missing parameter {key!r}"
            )
        return self.params[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)


@dataclass(frozen=True)
class SourceConfig:
    """Where one kind of input data comes from, and whether CI can reach it."""

    provider: str
    network: str
    params: Mapping[str, Any] = field(default_factory=dict)

    @property
    def needs_residential_ip(self) -> bool:
        return self.network == "residential"

    def require(self, key: str) -> Any:
        if key not in self.params:
            raise ConfigError(
                f"source via {self.provider!r}: missing parameter {key!r}"
            )
        return self.params[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)

    @classmethod
    def parse(cls, raw: Mapping[str, Any], where: str) -> "SourceConfig":
        provider = str(_req(raw, "provider", where))
        network = _one_of(raw.get("network", "cloud"), NETWORKS, f"{where}.network")
        params = {k: v for k, v in raw.items() if k not in ("provider", "network")}
        return cls(provider=provider, network=network, params=params)


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class XgBlend:
    """Weights of the continuous scoring target ``ExpG+ = xg*xG + goals*G``.

    Both leagues fit on a blend rather than on goals, and each weight was chosen
    by walk-forward search (CSL 0.7/0.3, Liga MX 0.5/0.5, D41). They are judged
    per league, so the weights stay per-league.
    """

    xg: float
    goals: float

    def __post_init__(self) -> None:
        total = self.xg + self.goals
        if abs(total - 1.0) > 1e-9:
            raise ConfigError(
                f"model.xg_blend must sum to 1.0, got {self.xg} + {self.goals} = {total}"
            )
        if self.xg < 0 or self.goals < 0:
            raise ConfigError("model.xg_blend weights must be non-negative")


@dataclass(frozen=True)
class Shrinkage:
    """Empirical-Bayes shrink of team coefficients, ``w = n / (n + k)``."""

    enabled: bool = False
    k: float = 6.0

    def __post_init__(self) -> None:
        if self.enabled and self.k <= 0:
            raise ConfigError("model.shrinkage.k must be > 0 when enabled")


@dataclass(frozen=True)
class TeamOffset:
    """A per-club correction learned from where the market closed (D38).

    The xG ratings of some clubs sit persistently off the market's, and the market
    is the one that is right: it moves further away from the model by the close,
    and a placebo with the club labels shuffled makes the forecast worse rather
    than better. So the model's home share, in logit units, is shifted by
    ``kappa + delta_home - delta_away``, fitted by weighted ridge regression to the
    residual between the ``book``'s no-vig close and what the model said *at the
    time* about every match of the last ``window_months``.

    ``xi`` is the per-day decay of a residual's weight and ``lam`` the ridge
    penalty on each club's delta; the league-wide ``kappa`` is unpenalised. Fewer
    than ``min_history`` residuals and no correction is applied at all.
    """

    enabled: bool = False
    xi: float = 0.008
    lam: float = 4.0
    window_months: int = 18
    min_history: int = 30
    book: str = "pinnacle"

    def __post_init__(self) -> None:
        if self.enabled:
            if not 0 < self.xi < 1:
                raise ConfigError(f"model.team_offset.xi out of range: {self.xi}")
            if self.lam <= 0:
                raise ConfigError("model.team_offset.lam must be > 0")
            if self.window_months <= 0:
                raise ConfigError("model.team_offset.window_months must be > 0")

    @classmethod
    def parse(cls, raw: Mapping[str, Any]) -> "TeamOffset":
        return cls(
            enabled=bool(raw.get("enabled", False)),
            xi=float(raw.get("xi", 0.008)),
            lam=float(raw.get("lam", 4.0)),
            window_months=int(raw.get("window_months", 18)),
            min_history=int(raw.get("min_history", 30)),
            book=str(raw.get("book", "pinnacle")),
        )


_AUX_ID_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789_")


@dataclass(frozen=True)
class AuxiliarySource:
    """Matches from another competition, pooled into this league's fit (D42).

    Evidence for the ratings and nothing else: an auxiliary competition has no
    odds, no anchor and no signals, and its clubs are never priced until they
    have played in the primary league. The rows are down-weighted by ``weight``
    on top of their Dixon-Coles weight, and with ``own_level`` they get their own
    intercept and home-advantage shift, so a weaker division's lower scoring and
    smaller home edge cannot drag the primary league's down.

    ``file`` names a CSV in the league's data directory, so an auxiliary can
    never read or write outside it. ``source`` is where the xG stage refreshes
    it from; without one the file is maintained by hand.
    """

    id: str
    name: str
    file: str
    weight: float
    own_level: bool = True
    enabled: bool = True
    source: SourceConfig | None = None

    def __post_init__(self) -> None:
        where = f"model.auxiliary[{self.id!r}]"
        if not self.id or not set(self.id) <= _AUX_ID_CHARS:
            raise ConfigError(
                f"model.auxiliary: id {self.id!r} must be lowercase letters, digits or '_'"
            )
        if (not self.file.endswith(".csv") or os.path.basename(self.file) != self.file
                or self.file.startswith(".")):
            raise ConfigError(
                f"{where}.file: {self.file!r} must be a plain .csv file name in the "
                "league's data directory"
            )
        if not 0.0 < self.weight <= 1.0:
            raise ConfigError(
                f"{where}.weight out of (0, 1]: {self.weight}. It multiplies the "
                "Dixon-Coles weight; 0 is `enabled: false`, and above 1 would make "
                "another competition count for more than this one"
            )
        if self.source is not None and self.source.provider == "sofascore":
            self.source.require("unique_tournament_id")

    @classmethod
    def parse(cls, raw: Mapping[str, Any], where: str) -> "AuxiliarySource":
        if not isinstance(raw, Mapping):
            raise ConfigError(f"{where}: expected a mapping, got {type(raw).__name__}")
        source_raw = raw.get("source")
        return cls(
            id=str(_req(raw, "id", where)),
            name=str(_req(raw, "name", where)),
            file=str(_req(raw, "file", where)),
            weight=float(_req(raw, "weight", where)),
            own_level=bool(raw.get("own_level", True)),
            enabled=bool(raw.get("enabled", True)),
            source=SourceConfig.parse(source_raw, f"{where}.source") if source_raw else None,
        )


def _parse_auxiliary(raw: Any, where: str) -> tuple[AuxiliarySource, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ConfigError(f"{where}: expected a list, got {type(raw).__name__}")
    parsed = tuple(
        AuxiliarySource.parse(item, f"{where}[{i}]") for i, item in enumerate(raw)
    )
    for attribute in ("id", "file"):
        values = [getattr(a, attribute) for a in parsed]
        dupes = {v for v in values if values.count(v) > 1}
        if dupes:
            raise ConfigError(f"{where}: duplicate {attribute}s {sorted(dupes)}")
    return parsed


@dataclass(frozen=True)
class StateSpaceConfig:
    """The rating filter of the ensemble (D63). Strengths are ``log(P home / P away)``."""

    close_sd: float = 0.4                #: noise of one past close, as a reading of strength
    xg_sd: float = 0.7                   #: noise of one xG difference, in goals
    goals_sd: float = 1.6                #: noise of one goal difference, in goals
    goal_to_logit: float = 1.25          #: strength per goal of difference
    drift_per_day: float = 0.0004        #: variance a club's strength gains a day
    tournament_jump: float = 0.03        #: and once more when a tournament starts
    prior_var: float = 0.5
    home_start: float = 0.4
    home_prior_var: float = 0.05
    home_drift_per_day: float = 0.00002
    offset_prior_var: float = 0.02
    min_closes: int = 30                 #: closes needed before the draw curve is fitted

    def __post_init__(self) -> None:
        for name in ("close_sd", "xg_sd", "goals_sd", "goal_to_logit", "prior_var",
                     "home_prior_var", "offset_prior_var"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"model.ensemble.state_space.{name} must be > 0")
        for name in ("drift_per_day", "tournament_jump", "home_drift_per_day"):
            if getattr(self, name) < 0:
                raise ConfigError(f"model.ensemble.state_space.{name} must be >= 0")
        if self.min_closes < 2:
            raise ConfigError("model.ensemble.state_space.min_closes must be >= 2: "
                              "the draw curve has two coefficients")


@dataclass(frozen=True)
class CorrectionConfig:
    """The learned correction of the ensemble (D63)."""

    ridge: float = 30.0                  #: per standardised column, in matches
    lead_days: int = 7                   #: how far ahead past matches are re-priced to learn from
    min_matches: int = 80
    window_months: int = 24
    form_matches: int = 10
    max_close_margin: float = 0.05       #: a wider close is not a yardstick (D40)
    market_xi: float = 0.008             #: the rating built from past closes
    market_ridge: float = 1.0
    market_draw_ridge: float = 8.0
    market_window_months: int = 18
    min_closes: int = 30
    fast_xi: float = 0.0015              #: the faster xG rating
    fast_ridge: float = 3.0
    tournament_carry: float = 0.5        #: weight kept per tournament begun since a match
    min_fast_matches: int = 60

    def __post_init__(self) -> None:
        for name in ("ridge", "market_ridge", "market_draw_ridge", "fast_ridge", "min_matches",
                     "window_months", "form_matches", "market_window_months", "max_close_margin"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"model.ensemble.correction.{name} must be > 0")
        if self.lead_days < 0 or min(self.market_xi, self.fast_xi) < 0:
            raise ConfigError("model.ensemble.correction: lead_days and decays must be >= 0")
        if not 0 < self.tournament_carry <= 1:
            raise ConfigError("model.ensemble.correction.tournament_carry out of (0, 1]")


def _known(cls, raw: Any, where: str):
    """Build a settings class from YAML, refusing a misspelt key."""
    raw = raw or {}
    fields = cls.__dataclass_fields__
    unknown = sorted(set(raw) - set(fields))
    if unknown:
        raise ConfigError(f"{where}: unknown settings {unknown}")
    values = {}
    for name, value in raw.items():
        kind = type(fields[name].default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ConfigError(f"{where}.{name}: expected a finite number, got {value!r}")
        if kind is int and value != int(value):
            raise ConfigError(f"{where}.{name}: expected a whole number, got {value!r}")
        values[name] = kind(value)
    return cls(**values)


@dataclass(frozen=True)
class EnsembleConfig:
    """Two further views of a match, pooled in place of the plain 1X2 (D63).

    ``locations`` is ``{club: (latitude, longitude, altitude in metres)}``. A club
    without one is priced as if its trips were no distance.
    """

    enabled: bool = False
    state_space_weight: float = 0.5
    state_space: StateSpaceConfig = field(default_factory=StateSpaceConfig)
    correction: CorrectionConfig = field(default_factory=CorrectionConfig)
    locations: Mapping[str, tuple[float, float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.state_space_weight <= 1.0:
            raise ConfigError("model.ensemble.state_space_weight out of [0, 1]")

    @classmethod
    def parse(cls, raw: Mapping[str, Any], where: str) -> "EnsembleConfig":
        unknown = sorted(set(raw) - set(cls.__dataclass_fields__))
        if unknown:
            raise ConfigError(f"{where}: unknown settings {unknown}")
        locations = {}
        for club, spot in (raw.get("locations") or {}).items():
            if not isinstance(spot, (list, tuple)) or len(spot) != 3:
                raise ConfigError(f"{where}.locations[{club!r}]: expected [latitude, longitude, altitude]")
            locations[str(club)] = tuple(float(v) for v in spot)
        return cls(
            enabled=bool(raw.get("enabled", False)),
            state_space_weight=float(raw.get("state_space_weight", 0.5)),
            state_space=_known(StateSpaceConfig, raw.get("state_space"), f"{where}.state_space"),
            correction=_known(CorrectionConfig, raw.get("correction"), f"{where}.correction"),
            locations=locations,
        )


@dataclass(frozen=True)
class ModelConfig:
    xi: float                       # Dixon-Coles time decay
    lookback_months: int            # training window
    min_train: int                  # refuse to fit below this many matches
    max_goals: int                  # scoreline grid truncation
    xg_blend: XgBlend
    shrinkage: Shrinkage
    draw_calibration_alpha: float   # 1.0 = identity; see note below
    ah_lines: tuple[float, ...] = ()
    team_offset: TeamOffset = field(default_factory=TeamOffset)
    #: Other competitions pooled into the fit as evidence (D42). Empty = off.
    auxiliary: tuple[AuxiliarySource, ...] = ()
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)

    @property
    def enabled_auxiliary(self) -> tuple[AuxiliarySource, ...]:
        return tuple(a for a in self.auxiliary if a.enabled)

    def __post_init__(self) -> None:
        if not 0 < self.xi < 1:
            raise ConfigError(f"model.xi out of range: {self.xi}")
        if self.lookback_months <= 0:
            raise ConfigError("model.lookback_months must be > 0")
        if self.min_train <= 0:
            raise ConfigError("model.min_train must be > 0")
        # The grid is truncated at max_goals; too small silently loses tail mass.
        if not 5 <= self.max_goals <= 40:
            raise ConfigError(f"model.max_goals out of range: {self.max_goals}")
        if self.draw_calibration_alpha <= 0:
            raise ConfigError("model.draw_calibration_alpha must be > 0")

    @property
    def draw_calibration_is_identity(self) -> bool:
        """At alpha 1.0 the calibration step is a no-op.

        Both leagues now sit at 1.0: the draw bias it used to correct turned out
        to be an artifact of a fitter that truncated non-integer goals. It is
        kept as a knob rather than deleted so the correction can be re-derived
        if a future league genuinely needs one.
        """
        return abs(self.draw_calibration_alpha - 1.0) < 1e-12

    @classmethod
    def parse(cls, raw: Mapping[str, Any], where: str) -> "ModelConfig":
        blend_raw = _req(raw, "xg_blend", where)
        shrink_raw = raw.get("shrinkage", {}) or {}
        return cls(
            xi=float(_req(raw, "xi", where)),
            lookback_months=int(_req(raw, "lookback_months", where)),
            min_train=int(raw.get("min_train", 100)),
            max_goals=int(_req(raw, "max_goals", where)),
            xg_blend=XgBlend(
                xg=float(_req(blend_raw, "xg", f"{where}.xg_blend")),
                goals=float(_req(blend_raw, "goals", f"{where}.xg_blend")),
            ),
            shrinkage=Shrinkage(
                enabled=bool(shrink_raw.get("enabled", False)),
                k=float(shrink_raw.get("k", 6.0)),
            ),
            draw_calibration_alpha=float(raw.get("draw_calibration_alpha", 1.0)),
            ah_lines=tuple(float(x) for x in raw.get("ah_lines", ())),
            team_offset=TeamOffset.parse(raw.get("team_offset", {}) or {}),
            auxiliary=_parse_auxiliary(raw.get("auxiliary"), f"{where}.auxiliary"),
            ensemble=EnsembleConfig.parse(raw.get("ensemble") or {}, f"{where}.ensemble"),
        )


# --------------------------------------------------------------------------- #
# odds
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class BookConfig:
    """One bookmaker, and what the pipeline is allowed to do with its price.

    ``role`` is the load-bearing field:

    * ``bet``       — a price we could actually take. EV is computed against it
                      and a signal can fire on it.
    * ``anchor``    — never bet; feeds the de-bias step. Its opener is shown on the
                      board for reference only (D61).
    * ``reference`` — captured for research and CLV, shown at most as context.

    ``poll_interval_minutes`` replaces the two pre-merge capture mechanisms with
    one knob. The predicted-open-window machinery existed to ration a 500/month
    provider; measured usage was ~10% of that allowance while the window itself
    missed 17% of opens and backfilled them with a Now line, which is not an
    opening price. Uniform polling at a provider-appropriate cadence is both
    simpler and more accurate.
    """

    key: str                       # canonical stored key, e.g. "onexbet"
    provider: str                  # which provider module fetches it
    role: str
    provider_name: str = ""        # the provider's own spelling, e.g. "1xbet"
    label: str = ""                # human display name
    poll_interval_minutes: int | None = None   # None = not polled for opens
    #: How far ahead of kickoff this book is worth asking about. ``None`` falls
    #: back to ``odds.open.lookahead_days``.
    #:
    #: Per book because the books do not publish at the same time and the
    #: accounts do not bill at the same rate. Pinnacle does not price a fixture
    #: until roughly a week out -- measured median 6.1 days, max 7.0 -- so under a
    #: 21-day league lookahead every anchor slot spent a request asking about
    #: fixtures that provably could not be priced yet. On a monthly allowance that
    #: is where the allowance went, and it ran out at the end of the period
    #: exactly when the anchor was needed.
    lookahead_days: int | None = None
    #: Also ask about any fixture a bet book has already opened, however far out
    #: its kickoff is. Meant for the anchor (D47).
    #:
    #: A Pinnacle opener is calibration only if we saw the fixture unpriced
    #: first, and continuously enough to rule out an earlier price. Every anchor
    #: the proof gate refused since the cutover was on a fixture a soft book had
    #: opened first, most of them 3-5 days before the fixture entered Pinnacle's
    #: lookahead: Pinnacle opened somewhere in that gap while nobody was asking.
    #: A soft opener is a dated, free signal that the market on this fixture has
    #: started, so the anchor starts watching it then, at its own interval.
    watch_after_bet_open: bool = False
    #: Where to ask when ``provider`` cannot answer, and how often (D49). Its
    #: prices are taken; its silence is never recorded as an unpriced sighting.
    fallback_provider: str = ""
    #: Ask about the soonest fixtures this often, between the full polls (D55).
    #: ``poll_interval_minutes`` stays the interval every fixture is owed, and the
    #: one the opener proof is judged by. odds-api.io books only.
    fast_interval_minutes: int | None = None
    fallback_interval_minutes: int | None = None
    credential: str = "default"    # which API account to spend
    schema_prefix: str | None = None   # column prefix in matches.csv; None = store only
    url: str = ""                      # where a human would go to take this price

    def __post_init__(self) -> None:
        where = f"odds.books[{self.key}]"
        _one_of(self.role, BOOK_ROLES, f"{where}.role")
        if not self.key or self.key != self.key.lower():
            raise ConfigError(f"{where}: key must be lowercase")
        if self.lookahead_days is not None and self.lookahead_days <= 0:
            raise ConfigError(f"{where}.lookahead_days must be > 0")
        if self.watch_after_bet_open and self.role == "bet":
            # A bet book's own opener is what would trigger it, so on a bet book
            # the flag can only mean a misreading of what it is for.
            raise ConfigError(f"{where}.watch_after_bet_open is for a book that is "
                              "not itself a bet book")
        if self.fallback_provider == self.provider:
            raise ConfigError(f"{where}.fallback_provider repeats its provider")
        if bool(self.fallback_provider) != (self.fallback_interval_minutes is not None):
            raise ConfigError(f"{where}: fallback_provider and "
                              "fallback_interval_minutes are declared together")
        if self.fallback_interval_minutes is not None and (
                self.fallback_interval_minutes <= 0
                or 1440 % self.fallback_interval_minutes
                or self.fallback_interval_minutes % 5):
            raise ConfigError(f"{where}.fallback_interval_minutes must divide 1440 "
                              "evenly and be a multiple of 5")
        if self.fast_interval_minutes is not None and (
                self.provider != "oddsapiio" or not self.poll_interval_minutes
                or self.fast_interval_minutes <= 0 or self.fast_interval_minutes % 5
                or self.poll_interval_minutes <= self.fast_interval_minutes
                or self.poll_interval_minutes % self.fast_interval_minutes):
            raise ConfigError(f"{where}.fast_interval_minutes must be a multiple of 5 that "
                              "divides a longer poll_interval_minutes, on odds-api.io")
        if self.poll_interval_minutes is not None:
            if self.poll_interval_minutes <= 0:
                raise ConfigError(f"{where}.poll_interval_minutes must be > 0")
            # The interval is applied as "minutes since midnight is a multiple of
            # this", so one that does not divide the day evenly would fire at an
            # inconsistent time each day and skip the slot straddling midnight.
            if 1440 % self.poll_interval_minutes:
                raise ConfigError(
                    f"{where}.poll_interval_minutes must divide 1440 evenly, "
                    f"got {self.poll_interval_minutes}")
            # The timer fires every five minutes, so a book asking for a finer
            # cadence than that would simply never come due on some slots.
            if self.poll_interval_minutes % 5:
                raise ConfigError(
                    f"{where}.poll_interval_minutes must be a multiple of the "
                    f"5-minute timer tick, got {self.poll_interval_minutes}")


    @property
    def is_bet_book(self) -> bool:
        return self.role == "bet"

    @classmethod
    def parse(cls, raw: Mapping[str, Any], where: str) -> "BookConfig":
        key = str(_req(raw, "key", where))
        return cls(
            key=key,
            provider=str(_req(raw, "provider", where)),
            role=str(_req(raw, "role", where)),
            provider_name=str(raw.get("provider_name", "") or ""),
            label=str(raw.get("label", "") or key),
            poll_interval_minutes=(
                int(raw["poll_interval_minutes"])
                if raw.get("poll_interval_minutes") is not None else None
            ),
            lookahead_days=(
                int(raw["lookahead_days"])
                if raw.get("lookahead_days") is not None else None
            ),
            watch_after_bet_open=bool(raw.get("watch_after_bet_open", False)),
            fallback_provider=str(raw.get("fallback_provider", "") or ""),
            fallback_interval_minutes=(
                int(raw["fallback_interval_minutes"])
                if raw.get("fallback_interval_minutes") is not None else None
            ),
            fast_interval_minutes=(
                int(raw["fast_interval_minutes"])
                if raw.get("fast_interval_minutes") is not None else None
            ),
            credential=str(raw.get("credential", "default")),
            schema_prefix=raw.get("schema_prefix", key),
            url=str(raw.get("url", "") or ""),
        )


@dataclass(frozen=True)
class CloseConfig:
    """Closing-line capture: a burst inside a short pre-kickoff window.

    ``window_minutes`` is how early we start trying; ``target_minutes`` is how
    close to kickoff a capture has to land before the fixture is considered
    finalised and stops costing quota. Anything caught outside the window is
    discarded rather than stored: a price taken hours out is not a close, and
    storing one as if it were poisons every CLV number computed afterwards.
    """

    books: tuple[str, ...]
    window_minutes: float = 60.0
    target_minutes: float = 5.0
    credential: str = "default"
    min_remaining: int = 50

    def __post_init__(self) -> None:
        if not self.books:
            raise ConfigError("odds.close.books must not be empty")
        if self.window_minutes <= 0:
            raise ConfigError("odds.close.window_minutes must be > 0")
        if not 0 < self.target_minutes <= self.window_minutes:
            raise ConfigError(
                "odds.close.target_minutes must be > 0 and <= window_minutes"
            )

    @classmethod
    def parse(cls, raw: Mapping[str, Any], where: str) -> "CloseConfig":
        return cls(
            books=tuple(str(b) for b in _req(raw, "books", where)),
            window_minutes=float(raw.get("window_minutes", 60.0)),
            target_minutes=float(raw.get("target_minutes", 5.0)),
            credential=str(raw.get("credential", "default")),
            min_remaining=int(raw.get("min_remaining", 50)),
        )


@dataclass(frozen=True)
class OpenConfig:
    """Opening-line capture: continuous polling of a pending set.

    A ``(fixture, book)`` pair is pending from the moment the fixture enters the
    lookahead until the book prices it or the match kicks off. There is no
    predicted window: the first price we ever see for a pending pair is its
    opener, and ``capture_watch`` records that we were watching beforehand.
    """

    lookahead_days: int = 21
    max_requests: int = 4
    #: Ask the bet books again when the anchor lands, and judge the edge on the
    #: answer instead of an opener that may be days old (D51, D56).
    requote_after_anchor: bool = False
    #: The same question, only written down: nothing that prices, publishes or
    #: alerts reads the answer (D66).
    record_after_anchor: bool = False

    def __post_init__(self) -> None:
        if self.requote_after_anchor and self.record_after_anchor:
            raise ConfigError("odds.open: requote_after_anchor and record_after_anchor "
                              "ask the same question; set one")
        if self.lookahead_days <= 0:
            raise ConfigError("odds.open.lookahead_days must be > 0")
        if self.max_requests <= 0:
            raise ConfigError("odds.open.max_requests must be > 0")

    @classmethod
    def parse(cls, raw: Mapping[str, Any], where: str) -> "OpenConfig":
        return cls(
            lookahead_days=int(raw.get("lookahead_days", 21)),
            max_requests=int(raw.get("max_requests", 4)),
            requote_after_anchor=bool(raw.get("requote_after_anchor", False)),
            record_after_anchor=bool(raw.get("record_after_anchor", False)),
        )


@dataclass(frozen=True)
class OddsConfig:
    books: tuple[BookConfig, ...]
    close: CloseConfig
    open: OpenConfig
    providers: Mapping[str, ProviderConfig] = field(default_factory=dict)
    quota_floor: int = 50

    def __post_init__(self) -> None:
        keys = [b.key for b in self.books]
        dupes = {k for k in keys if keys.count(k) > 1}
        if dupes:
            raise ConfigError(f"odds.books: duplicate keys {sorted(dupes)}")
        for b in self.books:
            if b.provider not in self.providers:
                raise ConfigError(
                    f"odds.books[{b.key}]: provider {b.provider!r} is not declared "
                    f"under odds.providers ({sorted(self.providers)})"
                )
            if b.fallback_provider and b.fallback_provider not in self.providers:
                raise ConfigError(
                    f"odds.books[{b.key}]: fallback_provider {b.fallback_provider!r} "
                    "is not declared under odds.providers")
        unknown = set(self.close.books) - set(keys)
        if unknown:
            raise ConfigError(
                f"odds.close.books references undeclared books: {sorted(unknown)}"
            )
        if not self.bet_books:
            raise ConfigError("odds.books: at least one book must have role 'bet'")

    @property
    def bet_books(self) -> tuple[BookConfig, ...]:
        """Books a signal may fire on, in declared order.

        Order is load-bearing: it sets published column order and breaks ties
        when two books quote the same best price.
        """
        return tuple(b for b in self.books if b.role == "bet")

    @property
    def polled_books(self) -> tuple[BookConfig, ...]:
        return tuple(b for b in self.books if b.poll_interval_minutes)

    def book(self, key: str) -> BookConfig:
        for b in self.books:
            if b.key == key:
                return b
        raise ConfigError(f"odds.books: no book with key {key!r}")

    @classmethod
    def parse(cls, raw: Mapping[str, Any], where: str) -> "OddsConfig":
        providers = {
            name: ProviderConfig(name=name, params=dict(params or {}))
            for name, params in (raw.get("providers") or {}).items()
        }
        return cls(
            books=tuple(
                BookConfig.parse(b, f"{where}.books") for b in _req(raw, "books", where)
            ),
            close=CloseConfig.parse(_req(raw, "close", where), f"{where}.close"),
            open=OpenConfig.parse(raw.get("open", {}) or {}, f"{where}.open"),
            providers=providers,
            quota_floor=int(raw.get("quota_floor", 50)),
        )


# --------------------------------------------------------------------------- #
# signals
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class DebiasConfig:
    """Market-anchored correction of the model's draw probability.

    ``market_anchor`` replaces the model draw with the anchor book's no-vig draw,
    shrunk by ``lam``; at ``lam = 1.0`` the model contributes nothing to the draw
    and only splits the remaining mass between home and away. ``none`` leaves the
    model untouched.

    ``pool_weight``, when set, widens the correction from the draw to all three
    outcomes: a logarithmic pool ``p_i ∝ model_i ** w * anchor_i ** (1 - w)``,
    with ``w`` the model's weight. ``lam`` then has nothing to act on and must be
    left at its default (D38).

    The anchor's margin comes off with the logarithmic function devig
    (``signals.ev.devig``), not a proportional shave -- see D32. That is a
    property of the engine rather than a per-league setting: two leagues devigging
    differently would make their thresholds incomparable.
    """

    method: str = "none"
    lam: float = 1.0
    anchor_book: str | None = None
    pool_weight: float | None = None

    def __post_init__(self) -> None:
        _one_of(self.method, DEBIAS_METHODS, "signals.debias.method")
        if self.method == "market_anchor":
            if not self.anchor_book:
                raise ConfigError(
                    "signals.debias: market_anchor requires anchor_book"
                )
            if not 0.0 <= self.lam <= 1.0:
                raise ConfigError(f"signals.debias.lam out of [0,1]: {self.lam}")
        if self.pool_weight is not None:
            if self.method != "market_anchor":
                raise ConfigError("signals.debias.pool_weight requires market_anchor")
            if not 0.0 <= self.pool_weight <= 1.0:
                raise ConfigError(
                    f"signals.debias.pool_weight out of [0,1]: {self.pool_weight}"
                )
            if self.lam != 1.0:
                raise ConfigError(
                    "signals.debias: lam shrinks the draw replacement, which "
                    "pool_weight does not perform; set one or the other"
                )

    @property
    def enabled(self) -> bool:
        return self.method != "none"

    @classmethod
    def parse(cls, raw: Mapping[str, Any]) -> "DebiasConfig":
        return cls(
            method=str(raw.get("method", "none")),
            lam=float(raw.get("lam", raw.get("lambda", 1.0))),
            anchor_book=raw.get("anchor_book"),
            pool_weight=(
                float(raw["pool_weight"]) if raw.get("pool_weight") is not None else None
            ),
        )


@dataclass(frozen=True)
class SignalConfig:
    """When a modelled edge becomes a bet.

    ``ev_min`` is a fraction, never percentage points, everywhere inside the
    engine. The two pre-merge repos disagreed on this and the disagreement
    reached the board, which now guesses the unit from the data.
    """

    ev_min: float
    odds_cap: float | None = None
    allow_draw: bool = False
    require_price_proof: bool = False
    #: Weighted matches a team needs before a fixture of theirs may fire.
    #:
    #: Shrinkage regularises a thin rating; it does not make it trustworthy. The
    #: empirical-Bayes target is the *league* mean, and for a promoted side that is
    #: the wrong prior -- it pulls a team we have barely seen toward average and
    #: therefore overrates them. Measured on Atlante, six matches in: the model put
    #: them 6.0 points above Pinnacle's no-vig line on their own fixture, which
    #: turned a -1.5% price into a +21.3% signal.
    #:
    #: Weighted rather than raw, because that is what the coefficients actually
    #: rest on. For the case this exists for -- a side promoted mid-window, whose
    #: matches are all recent and barely decayed -- the two agree within 5%
    #: (Atlante: 6 raw, 5.8 weighted), while weighting also covers a team that has
    #: stopped playing.
    #:
    #: Zero disables the check.
    min_team_evidence: float = 0.0
    #: The league still prices every fixture and still says which ones would
    #: fire, but none of them is a bet. For a league whose bettable prices have
    #: stopped matching the evidence behind its threshold: the would-be bets keep
    #: accruing as a record, which is how the league earns its way back.
    paused: bool = False
    #: How old a price may be when a bet on it is first published (D64). A bet already
    #: published stands. None disables the check: a league calibrated on the anchor
    #: fires when the anchor lands, whatever the age of the bet book's opener.
    max_price_age_hours: float | None = None
    debias: DebiasConfig = field(default_factory=DebiasConfig)

    def __post_init__(self) -> None:
        # A threshold above 1.0 almost certainly means someone wrote percent.
        if not 0.0 < self.ev_min < 1.0:
            raise ConfigError(
                f"signals.ev_min must be a fraction in (0,1), got {self.ev_min}; "
                "percentage points are not accepted"
            )
        if self.odds_cap is not None and self.odds_cap <= 1.0:
            raise ConfigError(f"signals.odds_cap must be > 1.0, got {self.odds_cap}")
        if self.min_team_evidence < 0:
            raise ConfigError("signals.min_team_evidence must be >= 0")
        if self.max_price_age_hours is not None and not self.max_price_age_hours > 0:
            raise ConfigError("signals.max_price_age_hours must be > 0")

    @property
    def sides(self) -> tuple[str, ...]:
        return ("home", "draw", "away") if self.allow_draw else ("home", "away")

    @classmethod
    def parse(cls, raw: Mapping[str, Any], where: str) -> "SignalConfig":
        return cls(
            ev_min=float(_req(raw, "ev_min", where)),
            odds_cap=(float(raw["odds_cap"]) if raw.get("odds_cap") is not None else None),
            allow_draw=bool(raw.get("allow_draw", False)),
            require_price_proof=bool(raw.get("require_price_proof", False)),
            min_team_evidence=float(raw.get("min_team_evidence", 0.0)),
            paused=bool(raw.get("paused", False)),
            max_price_age_hours=(float(raw["max_price_age_hours"])
                                 if raw.get("max_price_age_hours") is not None else None),
            debias=DebiasConfig.parse(raw.get("debias", {}) or {}),
        )


# --------------------------------------------------------------------------- #
# publish / notify
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PublishConfig:
    """How this league appears in the published contract.

    The canonical contract under ``public/`` is identical for every league and
    always expresses EV as a fraction.

    ``published`` is the difference between a league that exists in this repo and
    a league that is in production. The capture timer discovers its work from the
    published manifest, so a league added for development is otherwise dispatched
    for real captures the moment it is published, against credentials nobody set
    up for it. It is a separate question from ``validated``: that one warns a
    reader about the numbers, this one decides whether there is anything for a
    reader to see.
    """

    validated: bool = False
    caveat: str = ""
    published: bool = True

    @classmethod
    def parse(cls, raw: Mapping[str, Any], where: str) -> "PublishConfig":
        return cls(
            validated=bool(raw.get("validated", False)),
            caveat=str(raw.get("caveat", "") or ""),
            published=bool(raw.get("published", True)),
        )


@dataclass(frozen=True)
class NotifyConfig:
    telegram: bool = False

    @classmethod
    def parse(cls, raw: Mapping[str, Any]) -> "NotifyConfig":
        return cls(telegram=bool(raw.get("telegram", False)))


# --------------------------------------------------------------------------- #
# the league
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LeagueConfig:
    """Everything that makes one league different from another."""

    id: str
    name: str
    code: str
    season: str
    timezone: str
    total_rounds: int
    sources: Mapping[str, SourceConfig]
    model: ModelConfig
    odds: OddsConfig
    signals: SignalConfig
    publish: PublishConfig
    notify: NotifyConfig = field(default_factory=NotifyConfig)
    model_name: str = ""
    model_version: str = ""

    def __post_init__(self) -> None:
        for required in ("fixtures", "xg"):
            if required not in self.sources:
                raise ConfigError(f"sources: missing required source {required!r}")
        # A de-bias anchor has to name a book that exists and is declared an
        # anchor. Pointing it at a bet book would let the price we intend to
        # take also define the probability we price it against.
        anchor = self.signals.debias.anchor_book
        if anchor:
            book = self.odds.book(anchor)
            if book.role != "anchor":
                raise ConfigError(
                    f"signals.debias.anchor_book {anchor!r} has role {book.role!r}; "
                    "the de-bias anchor must be declared role 'anchor'"
                )
        # The team offset is learned from a stored close, so its book has to be
        # one whose closes reach the match table.
        offset = self.model.team_offset
        if offset.enabled and not self.odds.book(offset.book).schema_prefix:
            raise ConfigError(
                f"model.team_offset.book {offset.book!r} has no schema_prefix, "
                "so the match table holds no close for it"
            )
        if self.total_rounds <= 0:
            raise ConfigError("total_rounds must be > 0")

    @property
    def residential_stages(self) -> tuple[str, ...]:
        """Stages that cannot run on a stock CI runner.

        Drives which workflow job needs a residential egress path, so the answer
        is data rather than a hardcoded league name in a YAML workflow.
        """
        return tuple(
            sorted(k for k, s in self.sources.items() if s.needs_residential_ip)
        )

    @classmethod
    def parse(cls, raw: Mapping[str, Any], where: str) -> "LeagueConfig":
        sources = {
            kind: SourceConfig.parse(cfg or {}, f"{where}.sources.{kind}")
            for kind, cfg in (_req(raw, "sources", where)).items()
        }
        return cls(
            id=str(_req(raw, "id", where)),
            name=str(_req(raw, "name", where)),
            code=str(_req(raw, "code", where)),
            season=str(_req(raw, "season", where)),
            timezone=str(_req(raw, "timezone", where)),
            total_rounds=int(_req(raw, "total_rounds", where)),
            sources=sources,
            model=ModelConfig.parse(_req(raw, "model", where), f"{where}.model"),
            odds=OddsConfig.parse(_req(raw, "odds", where), f"{where}.odds"),
            signals=SignalConfig.parse(_req(raw, "signals", where), f"{where}.signals"),
            publish=PublishConfig.parse(_req(raw, "publish", where), f"{where}.publish"),
            notify=NotifyConfig.parse(raw.get("notify", {}) or {}),
            model_name=str(raw.get("model_name", "") or ""),
            model_version=str(raw.get("model_version", "") or ""),
        )
