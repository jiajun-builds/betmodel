"""Turn model probabilities and captured prices into signals.

One engine for every league. What differed between the two merged pipelines was
never the logic, it was five settings: which books may be bet, how much edge is
enough, whether the draw is bettable, whether a long-shot cap applies, and
whether a price has to be provably an opener.

The record it produces carries the general form, a quote per (book, side), and
the two projections of it that the pre-merge boards displayed fall out
afterwards. One published a column per book, the other a single composite best
price; both are views of the same quotes.

Two rules are worth stating because they are easy to get subtly wrong.

**The pick is chosen on the best price, then the cap is applied.** Not the
reverse. So adding a second book can remove a bet that the first would have
fired alone, when the better price is over the long-shot cap. That ordering is
deliberate and inherited: the long-shot tail is the least-edge slice, and a row
where the best available price is untouchable is not a row to bet at a worse one.

**A price must be one you could have taken.** Expected value against a price
nobody offered is a number about nothing, so a book with no opening line
contributes no quote at all rather than a null one.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from betmodel import paths
from betmodel.config.schema import LeagueConfig
from betmodel.dates import local_matchday
from betmodel.fixtures.upcoming import Fixture, load_upcoming
from betmodel.odds import capture_watch
from betmodel.odds import reduce as reduce_module
from betmodel.odds import requote as requote_module
from betmodel.signals import debias as debias_module
from betmodel.signals import held, opener_check
from betmodel.signals.ev import expected_value, min_odds

log = logging.getLogger(__name__)

#: A fixture with no pick, as published. The two pipelines spelled the empty
#: state differently; this is the internal one and the legacy exporters render it.
NO_PICK = ""

#: Anchors captured before this were judged under the old opener proof, which
#: could not tell a recent unpriced sighting from a stale one -- the last sighting
#: was simply not recorded. They keep the weaker `window` proof. Anything captured
#: since has to earn `observed`, because from here the evidence to earn it exists.
#:
#: A dated boundary rather than a grace period: it applies to evidence, not to a
#: stretch of calendar, and it expires by itself because every fixture kicks off.
#: Delete it once no upcoming fixture has an anchor older than this.
ANCHOR_PROOF_CUTOVER = datetime(2026, 8, 31, 18, 0, tzinfo=timezone.utc)

STATE_BET = "bet"
STATE_ODDS_CAP = "odds_cap"
#: The edge cleared, but on probabilities the league's own config says are not
#: the ones to judge with -- the anchor had not been captured when this ran.
#: Surfaced, never bet.
STATE_UNANCHORED = "unanchored"
#: The edge cleared, but one of the teams has too little history for its rating to
#: be worth betting on. Surfaced, never bet -- and unlike the anchor, no request
#: fixes it: only matches do.
STATE_THIN_EVIDENCE = "thin_evidence"
#: Every gate passed, but the league is paused: its bettable prices no longer
#: match the evidence behind its threshold. Published as a record of what would
#: have fired, never bet -- and never alerted, since `bet` stays null.
#: Also what a league publishes while the model on file is not the one its config
#: names, which is the case from a merge until the next refit.
STATE_PAUSED = "paused"
#: The edge cleared, but on a price captured too long ago to call it on offer. Only
#: ever a first appearance: a bet already published stands however old its price.
STATE_STALE_PRICE = "stale_price"
STATE_NONE = ""


def slugify(value: str) -> str:
    """Lowercase, accent-free, hyphenated. Used only for identifiers."""
    decomposed = unicodedata.normalize("NFKD", str(value))
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "-", stripped.lower()).strip("-")


def make_fixture_id(code: str, season: str, round_label: str, local_date, home: str, away: str) -> str:
    """Assemble an identifier from its parts.

    Shared so signals and results cannot construct the same fixture's identity
    differently, which would silently break the join between them.

    The round may be a stage name rather than a number: knockout ties are filed
    under names like "Quarterfinals", and "28" says far less about a match.
    """
    return "-".join([
        code,
        slugify(season),
        slugify(str(round_label)) or "0",
        local_date.strftime("%Y-%m-%d"),
        slugify(home),
        slugify(away),
    ])


def fixture_id(config: LeagueConfig, fixture: Fixture) -> str:
    """Stable identifier, and the join key across every published file.

    Derived rather than stored, so there is exactly one construction of a
    fixture's identity and no file can disagree with another about it.

    The date is the league's **local** matchday, not the UTC one. A 19:00 kickoff
    in a UTC-6 league falls on the next UTC day, and calling that its date names
    a fixture by a day nobody played on. The mistake hides in a league whose
    kickoffs sit in the middle of the UTC day and appears the moment one does
    not, which is the worst way for it to appear.
    """
    local = fixture.kickoff.astimezone(ZoneInfo(config.timezone))
    # The row's own season, so a list holding two tournaments names each by its
    # own and a rollover needs no edit. `results_payload` reads it the same way.
    return make_fixture_id(
        config.code, fixture.season or config.season, fixture.round or "0", local,
        fixture.home, fixture.away,
    )


@dataclass(frozen=True)
class Quote:
    """One book's price for one outcome, and what we know about it."""

    book: str
    side: str
    odds: float
    ev: float
    captured_at: str = ""
    last_update: str = ""
    proof: str = ""

    @property
    def is_proven_opener(self) -> bool:
        return bool(self.proof)


@dataclass(frozen=True)
class Best:
    """The best price available on one outcome, and who is offering it."""

    book: str
    odds: float
    ev: float


@dataclass(frozen=True)
class Signal:
    """Everything decided about one fixture."""

    fixture_id: str
    home_team: str
    away_team: str
    kickoff: datetime
    round: str
    probabilities: tuple[float, float, float]
    #: Before de-bias. Carried because one published file uses these and another
    #: uses the corrected ones, so the same fixture appears with two different
    #: probabilities and nothing in either file says which is which.
    raw_probabilities: tuple[float, float, float]
    debias_method: str
    quotes: tuple[Quote, ...]
    best: dict[str, Best]
    pick: str
    state: str
    ev: float | None
    #: Highest-EV bettable side BEFORE any threshold. Distinct from ``pick``,
    #: which is empty unless the edge cleared. Provenance and price age describe
    #: the price we would have taken, so they follow this rather than the pick:
    #: a row that did not fire still says which price it was judged on.
    top_side: str = ""
    books: tuple[str, ...] = ()
    anchor_odds: tuple[float, float, float] | None = None
    anchor_last_update: str = ""
    anchor_captured_at: str = ""
    #: Why the anchor was admitted: "observed", "exempt", "legacy", or "" when
    #: the fixture is not anchored at all. Published, because "market_anchor"
    #: alone cannot tell a proven opener from one a human waved through.
    anchor_proof: str = ""
    #: Per side, the lowest price that would clear the bar, or None where no price
    #: would: a thin club, or no calibration yet. The draw has one even where draws
    #: are never bet, for the reader's own comparison (D62).
    min_odds: dict[str, float | None] = field(default_factory=dict)
    #: What the anchor's opener says of the prices above, for the reader only (D67).
    #: None where the opener is already part of ``probabilities``.
    opener: opener_check.OpenerCheck | None = None

    @property
    def fires(self) -> bool:
        return self.state == STATE_BET

    @property
    def top_quote(self) -> "Quote | None":
        """The quote behind :attr:`top_side`, whether or not it fired."""
        if not self.top_side or self.top_side not in self.best:
            return None
        book = self.best[self.top_side].book
        return next(
            (q for q in self.quotes if q.side == self.top_side and q.book == book), None
        )

    def quotes_for(self, book: str) -> dict[str, Quote]:
        return {q.side: q for q in self.quotes if q.book == book}


def _model_probabilities(
    league: str, path: str | None = None
) -> dict[tuple[str, str], tuple[float, float, float]]:
    """1X2 per ordered pairing, from the fitted simulations.

    Read rather than refitted. One pipeline refitted inside its exporter, which
    meant a published probability could differ from the one the same model wrote
    minutes earlier for no reason a reader could see.
    """
    frame = pd.read_csv(path or paths.for_league(league).simulations_csv)
    return {
        (str(row["Home Team"]), str(row["Away Team"])): (
            float(row["Home Win Probability"]),
            float(row["Draw Probability"]),
            float(row["Away Win Probability"]),
        )
        for _, row in frame.iterrows()
    }


def _model_is_current(league: str, config: LeagueConfig, path: str | None = None) -> bool:
    """Whether the probabilities on file came from the model the config names.

    Merging a new model changes the config at once and the fitted file only at the
    next refit. In between, a league that bets the model's own odds would be betting
    the old model's. Asked only of an ensemble league, the one kind that does.
    """
    if not config.model.ensemble.enabled:
        return True
    try:
        with open(path or paths.for_league(league).model_meta_json, encoding="utf-8") as handle:
            fitted = json.load(handle).get("model_version")
    except (OSError, ValueError, AttributeError):
        fitted = None
    if fitted == config.model_version:
        return True
    log.error("%s: the model on file is %s and the config names %s; nothing fires until "
              "the next refit", league, fitted or "unversioned", config.model_version)
    return False


def _side_index(side: str) -> int:
    return {"home": 0, "draw": 1, "away": 2}[side]


def team_evidence(league: str, path: str | None = None) -> dict[str, float]:
    """Weighted matches behind each team's rating, from the fitted stats.

    Empty when the file is missing, which disables the check rather than
    suppressing every signal: a league that has not fitted yet has no signals to
    suppress anyway, and failing the other way would make a missing sidecar look
    like a league-wide edge drought.
    """
    stats = path or paths.for_league(league).team_stats_csv
    if not os.path.exists(stats):
        log.warning("%s: no team_stats at %s; team evidence unchecked", league, stats)
        return {}
    frame = pd.read_csv(stats)
    if "Team" not in frame or "WeightedMatches" not in frame:
        return {}
    return {
        str(t): float(w)
        for t, w in zip(frame["Team"], frame["WeightedMatches"])
        if pd.notna(w)
    }


@dataclass(frozen=True)
class AnchorExemption:
    """One anchor admitted to calibrate although its proof is the weak one.

    **Pinned to a single capture, not to a fixture.** Every field below is
    checked against the anchor the reducer actually produces, so the exemption
    covers one price taken at one moment and nothing else. If the capture history
    changes -- a row repaired, an earlier price found, a fixture rescheduled --
    the pin stops matching and the fixture returns to `unanchored` rather than
    quietly extending the exemption to a price nobody examined.

    ``why`` is not decoration. An exemption is a human overriding the one gate
    that stands between the published probabilities and an untested variant of
    the strategy, and the only thing separating that from a rubber stamp is a
    statement of what was examined.
    """

    captured_at: datetime
    odds: tuple[float, float, float]
    #: Last moment the anchor book was CONFIRMED unpriced. The gap between this
    #: and ``captured_at`` is the whole question: it is how long the price could
    #: have been up before we took it.
    last_seen_unpriced: datetime
    why: str

    @property
    def blind_hours(self) -> float:
        return (self.captured_at - self.last_seen_unpriced).total_seconds() / 3600.0


#: ``(league, home, away, local matchday, book) -> AnchorExemption``.
#:
#: **Read the whole of this before adding one.** `_anchor_is_a_proven_opener` is
#: the strictest gate in the tool and it exists because the evidence validating
#: the strategy was gathered on true opening prices. Every entry here is a bet
#: that a particular price is an opener on grounds other than the proof, and the
#: cost of being wrong is not a bad bet -- it is a published probability that the
#: backtest does not describe.
#:
#: The bar is therefore narrow. An entry is justified when the blind window
#: exists because *we* stopped watching, not because the book was already
#: quoting: a confirmed unpriced sighting on the same fixture, a capture outage
#: with an identified cause, and a lead time still inside the book's own
#: publication window. Being fairly sure the price looks like an opener is not a
#: reason; the gate refuses that on purpose.
ANCHOR_PROOF_EXEMPTIONS: dict[tuple[str, str, str, str, str], AnchorExemption] = {
    ("ligamx", "Monterrey", "Cruz Azul", "2026-09-19", "pinnacle"): AnchorExemption(
        captured_at=datetime(2026, 9, 13, 7, 1, 54, tzinfo=timezone.utc),
        odds=(2.34, 3.59, 2.90),
        last_seen_unpriced=datetime(2026, 9, 12, 19, 1, 57, tzinfo=timezone.utc),
        why=(
            "Pinnacle was confirmed unpriced at 2026-09-12T19:01:57Z and this "
            "price was taken 12h later, 162h (6.75 days) before kickoff -- "
            "inside Pinnacle's own measured publication window of 6.1 days "
            "median and 7.0 max, so it is an opener by every test except the "
            "one we could not run. The blind window is ours: no capture of any "
            "kind was committed between 2026-09-12T19:02Z and 2026-09-13T06:19Z "
            "on either league, an outage whose cause is no longer recoverable "
            "-- Actions log retention had passed by the time it was "
            "investigated on 09-18. Nothing about the price is in doubt; what "
            "is missing is our own sighting."
        ),
    ),
}

#: Clausura 2027, round 1: ``(home, away, local matchday, odds)`` as first listed.
_CLAUSURA_2027_ROUND_1 = (
    ("Atlante", "Queretaro", "2027-01-08", (2.21, 3.52, 3.21)),
    ("Atlas", "Leon", "2027-01-08", (2.38, 3.48, 2.94)),
    ("FC Juarez", "Cruz Azul", "2027-01-08", (4.91, 4.47, 1.5988)),
    ("Atletico San Luis", "UNAM Pumas", "2027-01-09", (2.56, 3.46, 2.72)),
    ("Tigres UANL", "Santos Laguna", "2027-01-09", (1.8621, 3.9, 3.91)),
    ("Club America", "Necaxa", "2027-01-09", (1.4695, 4.94, 5.86)),
    ("Tijuana", "Guadalajara", "2027-01-09", (3.62, 3.54, 2.04)),
    ("Toluca", "Puebla", "2027-01-10", (1.3333, 5.75, 7.67)),
    ("Pachuca", "Monterrey", "2027-01-10", (2.32, 3.53, 3.01)),
)
#: **The owner's decision (D60), and outside the bar above**: here the book was
#: already quoting when we first looked. What stands in for our sighting is the
#: owner's own, of when the round went up.
ANCHOR_PROOF_EXEMPTIONS.update({
    ("ligamx", home, away, day, "pinnacle"): AnchorExemption(
        captured_at=datetime(2026, 12, 23, 13, 21, 14, tzinfo=timezone.utc),
        odds=odds,
        last_seen_unpriced=datetime(2026, 12, 23, 9, 43, tzinfo=timezone.utc),
        why=(
            "The owner checked by hand on 2026-12-23 that Pinnacle posted round 1 "
            "at 09:43 that morning, and asked for the price we hold to count as "
            "observed this once. It is the first one PinnAPI gave us, at 13:21:14Z "
            "on its first live listing for this league, so it is up to 3.6 hours "
            "later than the opener and may have moved from it. 09:43 is the posting "
            "time as reported, not a sighting of ours, and is read as UTC."
        ),
    )
    for home, away, day, odds in _CLAUSURA_2027_ROUND_1
})

#: Why an anchor was admitted, published so a consumer can tell the cases apart.
ANCHOR_OBSERVED = capture_watch.OBSERVED
ANCHOR_EXEMPT = "exempt"
#: Captured before the cutover, when the strong proof was not yet being recorded.
ANCHOR_LEGACY = "legacy"


def _anchor_admission(key: tuple[str, str, str, str, str], anchor: dict) -> str:
    """Why this anchor may calibrate, or "" if it may not.

    The strong proof is a confirmed unpriced sighting shortly before the price;
    the weak one only says the fixture entered the lookahead after capture began,
    which for a pipeline that has been running for months is satisfied by nearly
    everything and says nothing about whether anyone was watching when the book
    actually priced *this* fixture.

    Only the strong proof is accepted from here on. Anchors banked earlier keep the
    weak one, because the evidence the strong one needs was not being recorded yet
    and refusing them would retroactively void prices that were captured correctly
    under the rules of the day.

    Returning the reason rather than a boolean is what lets the published payload
    say which case a row is. An exempted anchor calibrates exactly like an
    observed one and a board that cannot tell them apart is the failure D29
    describes, in miniature.
    """
    proof = anchor.get("proof")
    if not proof:
        return ""
    captured = anchor.get("captured_at")
    if captured is None or captured < ANCHOR_PROOF_CUTOVER:
        return ANCHOR_LEGACY
    if proof == capture_watch.OBSERVED:
        return ANCHOR_OBSERVED

    exemption = ANCHOR_PROOF_EXEMPTIONS.get(key)
    if exemption is None:
        return ""
    # Every field, because the point of the pin is that it covers one price.
    if captured != exemption.captured_at:
        return ""
    held = (anchor.get("home_odds"), anchor.get("draw_odds"), anchor.get("away_odds"))
    if tuple(held) != exemption.odds:
        return ""
    return ANCHOR_EXEMPT


def build_signals(
    league: str,
    config: LeagueConfig,
    *,
    now: datetime | None = None,
    simulations_path: str | None = None,
    fixtures_path: str | None = None,
    history_path: str | None = None,
    watch_path: str | None = None,
    team_stats_path: str | None = None,
    requote_path: str | None = None,
    alerts_path: str | None = None,
    model_meta_path: str | None = None,
) -> list[Signal]:
    """Every upcoming fixture that some book has priced.

    A fixture nobody has priced is left out entirely rather than published with
    empty odds columns. There is nothing to decide about it, and a row that
    cannot fire is noise on a board whose job is to show what can.
    """
    now = now or datetime.now(timezone.utc)
    model = _model_probabilities(league, simulations_path)
    if (model_meta_path or not simulations_path) and not _model_is_current(
            league, config, model_meta_path):
        config = replace(config, signals=replace(config.signals, paused=True))
    standing = (
        held.load(alerts_path or paths.for_league(league).alert_outbox_json)
        if config.signals.max_price_age_hours else []
    )
    evidence = (
        team_evidence(league, team_stats_path)
        if config.signals.min_team_evidence else {}
    )
    opens = reduce_module.collapse_opens(
        league, config, history_path=history_path, watch_path=watch_path
    )
    anchor_key = config.signals.debias.anchor_book
    default_requotes = paths.for_league(league).bet_requote_csv
    if history_path:      # a replay on frozen captures must not read live re-quotes
        default_requotes = os.path.join(os.path.dirname(history_path),
                                        os.path.basename(default_requotes))
    requoted = requote_module.latest(
        requote_path or default_requotes
    ) if config.odds.open.requote_after_anchor else {}
    checks_opener = bool(anchor_key) and (
        config.signals.debias.method != debias_module.MARKET_ANCHOR)
    unpriced_at = capture_watch.watched_until(
        watch_path or paths.for_league(league).capture_watch_csv
    ) if checks_opener else {}

    signals: list[Signal] = []
    fixtures = fixtures_path or paths.for_league(league).upcoming_fixtures_csv
    for fixture in load_upcoming(fixtures):
        if fixture.kickoff <= now:
            continue
        raw = model.get(fixture.key)
        if raw is None:
            # A promoted side appears in a fixture list before it appears in any
            # training window. Skipping is correct: league-average strength for a
            # club nobody has seen is a fabricated probability.
            log.debug("no model probabilities for %s", fixture.label)
            continue

        # The anchor has to be a *proven* opener, not merely the earliest price we
        # happen to hold for that book. `reduce` already derives the proof from
        # `capture_watch` -- either we saw the book unpriced beforehand, or the
        # fixture entered the lookahead after capture began -- and until now
        # nothing asked for it.
        #
        # This is the difference between the strategy and an untested variant of
        # it. The backtest establishing long-run +CLV on the soft books was run on
        # true opening prices; calibrating against a price Pinnacle posted after
        # the market had already moved may well be fine, but nothing measured says
        # so. Unproven is therefore treated as absent, which sends the fixture down
        # the unanchored path and stops it firing.
        # Keyed by matchday too, so a second meeting of the same two clubs
        # cannot be handed the first meeting's price. See `local_matchday`.
        day = local_matchday(fixture.kickoff, config.timezone)
        anchor = (
            opens.get((fixture.home, fixture.away, day, anchor_key))
            if anchor_key else None
        )
        admission = (
            _anchor_admission((league, fixture.home, fixture.away, day, anchor_key),
                              anchor)
            if anchor is not None else ""
        )
        anchor_on_file = anchor is not None
        if anchor is not None and not admission:
            log.info("%s: anchor for %s is not a proven opener (%r); treating as absent",
                     league, fixture.label, anchor.get("proof") or "no proof")
            anchor = None
        elif admission == ANCHOR_EXEMPT:
            # WARNING, not INFO. This is the one gate a human can open by hand,
            # and a line nobody reads is how it stops being a deliberate act.
            log.warning(
                "%s: anchor for %s admitted by exemption, not by proof "
                "(%r, blind for %.1fh)",
                league, fixture.label, anchor.get("proof") or "no proof",
                ANCHOR_PROOF_EXEMPTIONS[
                    (league, fixture.home, fixture.away, day, anchor_key)
                ].blind_hours,
            )
        anchor_odds = (
            (anchor["home_odds"], anchor["draw_odds"], anchor["away_odds"])
            if anchor else None
        )
        probabilities, method = debias_module.apply(
            raw, config.signals.debias, anchor_odds=anchor_odds
        )

        quotes: list[Quote] = []
        for book in config.odds.bet_books:
            record = opens.get((fixture.home, fixture.away, day, book.key))
            if record is None:
                continue  # no price is not a price
            # What the book was offering when the anchor landed, where its opener
            # was already old by then. The edge is judged on a price that could be
            # taken when the edge first existed; the opener's proof still stands
            # for having watched this market from the start (D56).
            record = {**record, **requoted.get(
                (fixture.home, fixture.away, day, book.key), {})}
            for side in ("home", "draw", "away"):
                odds = record[f"{side}_odds"]
                value = expected_value(probabilities[_side_index(side)], odds)
                if value is None:
                    continue
                quotes.append(Quote(
                    book=book.key, side=side, odds=float(odds), ev=value,
                    captured_at=_iso(record["captured_at"]),
                    last_update=record["last_update"], proof=record["proof"],
                ))

        best: dict[str, Best] = {}
        for side in ("home", "draw", "away"):
            candidates = [q for q in quotes if q.side == side]
            if not candidates:
                continue
            # Ties break on declared book order, which is why bet_books order is
            # load-bearing: max() keeps the first maximal element.
            winner = max(candidates, key=lambda q: q.odds)
            best[side] = Best(book=winner.book, odds=winner.odds, ev=winner.ev)

        if not quotes and anchor_odds is None:
            continue  # nobody has priced it; there is nothing to decide

        allowed = {s: b for s, b in best.items() if s in config.signals.sides}
        top_side = max(allowed, key=lambda s: allowed[s].ev) if allowed else ""

        # Both teams, because a fixture is only as well understood as its worse
        # understood side: a strong rating for one club tells you nothing about a
        # match against a club nobody has seen.
        thin = tuple(
            t for t in (fixture.home, fixture.away)
            if config.signals.min_team_evidence
            and evidence.get(t, float("inf")) < config.signals.min_team_evidence
        )
        pick, state, pick_ev, books = _decide(
            config, quotes, best, method, thin, now=now,
            standing=frozenset(
                (e["side"], e["book"]) for e in standing
                if held.same_match(e, fixture.home, fixture.away, fixture.kickoff)),
        )
        signals.append(Signal(
            fixture_id=fixture_id(config, fixture),
            home_team=fixture.home, away_team=fixture.away,
            kickoff=fixture.kickoff, round=fixture.round,
            probabilities=probabilities, raw_probabilities=raw, debias_method=method,
            quotes=tuple(quotes), best=best,
            pick=pick, state=state, ev=pick_ev, top_side=top_side, books=books,
            anchor_odds=anchor_odds,
            anchor_last_update=(anchor or {}).get("last_update", ""),
            anchor_captured_at=_iso((anchor or {}).get("captured_at")),
            anchor_proof=admission if anchor else "",
            min_odds=_min_odds(config, probabilities, method, thin),
            opener=opener_check.check(
                anchor_key, anchor_odds=anchor_odds,
                captured_at=_iso((anchor or {}).get("captured_at")),
                best_odds={s: b.odds for s, b in best.items()},
                on_file=anchor_on_file, now=now,
                last_unpriced=capture_watch.lookup(
                    unpriced_at, fixture.home, fixture.away, anchor_key, day),
            ) if checks_opener else None,
        ))
    return signals


def _min_odds(
    config: LeagueConfig, probabilities: tuple[float, float, float], method: str,
    thin: tuple[str, ...] = (),
) -> dict[str, float | None]:
    """The lowest price per side whose EV clears the bar, given everything else.

    The draw is included where `allow_draw` is off, though `_decide` never picks it:
    it is a yardstick for the reader, and `allow_draw` says it cannot fire.

    Silent where `_decide` would refuse any price. Uncalibrated probabilities get
    none: a number to bet at is a signal, and an uncalibrated signal is not one.
    """
    rules = config.signals
    refused = bool(thin) or (rules.debias.method == debias_module.MARKET_ANCHOR
                             and method != debias_module.MARKET_ANCHOR)
    out: dict[str, float | None] = {}
    for i, side in enumerate(("home", "draw", "away")):
        floor = None
        if not refused:
            floor = min_odds(probabilities[i], rules.ev_min)
            if floor is not None and rules.odds_cap and floor > rules.odds_cap:
                floor = None
        out[side] = floor
    return out


def _on_offer(quote: Quote, limit_hours: float | None, now: datetime | None) -> bool:
    """Whether a price is recent enough to be the one the book is showing.

    The model is refitted daily and its odds move, so an edge can appear on a price
    captured days ago. That price is most likely gone. An unknown age is too old.
    """
    if not limit_hours:
        return True
    try:
        captured = datetime.fromisoformat(quote.captured_at.replace("Z", "+00:00"))
        return (now or datetime.now(timezone.utc)) - captured <= timedelta(hours=limit_hours)
    except (TypeError, ValueError):
        return False


def _decide(
    config: LeagueConfig, quotes: list[Quote], best: dict[str, Best], method: str,
    thin: tuple[str, ...] = (), *, now: datetime | None = None,
    standing: frozenset[tuple[str, str]] = frozenset(),
) -> tuple[str, str, float | None, tuple[str, ...]]:
    """Pick the side, then decide whether it is bettable.

    ``standing`` holds the ``(side, book)`` bets on this fixture the reader has been sent.
    """
    signals_config = config.signals
    candidates = {s: b for s, b in best.items() if s in signals_config.sides}
    if not candidates:
        return NO_PICK, STATE_NONE, None, ()

    pick = max(candidates, key=lambda s: candidates[s].ev)
    chosen = candidates[pick]
    if chosen.ev <= signals_config.ev_min:
        return NO_PICK, STATE_NONE, None, ()

    # The edge cleared, but one of the clubs is barely in the training window, and
    # shrinkage regularises a thin rating without making it trustworthy: its target
    # is the league mean, which for a promoted side is the wrong prior and
    # overrates them. Reported before the anchor check because it is the more
    # fundamental problem and the one no request can fix -- an anchor can be
    # fetched, matches can only be played.
    if thin:
        return pick, STATE_THIN_EVIDENCE, chosen.ev, ()

    # The edge cleared, but on the raw grid: this league is configured to judge
    # against the anchor and the anchor was not captured when this ran. Surfaced
    # rather than fired, the same shape the odds cap uses -- `books` stays empty
    # so a displayed book is always a bet to place, and `bet` stays null so the
    # board and the notifier reach the same conclusion from the same field.
    #
    # Checked before the proof and cap tests because both of those rest on an EV
    # computed from probabilities we have just said are the wrong ones. The pick
    # is provisional for the same reason: anchoring replaces the draw and
    # rescales the other two, so a different side can win once it lands.
    if (signals_config.debias.method == debias_module.MARKET_ANCHOR
            and method != debias_module.MARKET_ANCHOR):
        return pick, STATE_UNANCHORED, chosen.ev, ()

    # A price must be provably the book's opener where the league requires it.
    # Deliberately no fallback to a lower-EV side with a proven price: that would
    # be choosing a bet on the strength of its paperwork.
    if signals_config.require_price_proof:
        winner = next(
            (q for q in quotes if q.side == pick and q.book == chosen.book), None
        )
        if winner is None or not winner.is_proven_opener:
            return NO_PICK, STATE_NONE, None, ()

    if signals_config.odds_cap is not None and chosen.odds > signals_config.odds_cap:
        # Surfaced but not bettable. signal_books stays empty so the invariant
        # holds: a displayed book is always a bet you should actually place.
        return pick, STATE_ODDS_CAP, chosen.ev, ()

    # A bet is announced only at a price that can still be taken. One already
    # announced stands: its price ageing is not a reason to withdraw it.
    def available(quote: Quote) -> bool:
        return ((quote.side, quote.book) in standing
                or _on_offer(quote, signals_config.max_price_age_hours, now))

    taken = next((q for q in quotes if q.side == pick and q.book == chosen.book), None)
    if taken is not None and not available(taken):
        return pick, STATE_STALE_PRICE, chosen.ev, ()

    clearing = tuple(
        q.book for q in quotes
        if q.side == pick
        and available(q)
        and q.ev > signals_config.ev_min
        and (signals_config.odds_cap is None or q.odds <= signals_config.odds_cap)
    )
    order = [b.key for b in config.odds.bet_books]
    clearing = tuple(sorted(set(clearing), key=order.index))

    # Last, not first. A paused row is exactly a bet that every other gate let
    # through, so the record it leaves is the one the league will be judged on
    # when it asks to be switched back on. Checked earlier, it would also hide an
    # unanchored edge from the anchor rescue, and the capture would change.
    if signals_config.paused:
        return pick, STATE_PAUSED, chosen.ev, ()
    return pick, STATE_BET, chosen.ev, clearing


def _iso(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, pd.Timestamp):
        return value.isoformat(timespec="seconds").replace("+00:00", "Z")
    return str(value)
