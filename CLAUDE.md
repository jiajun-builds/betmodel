# CLAUDE.md

Read this before changing anything. It says what the tool is *for*, and most bad
changes here come from optimising a part without knowing what the whole is doing.

## What this tool does

Two layers, and they meet in one place. **Liga MX is on a different rule since D64**: its bets
are the model's own odds against Duel's opener, with no Pinnacle calibration. What this file says
about calibration, the anchor's proof and `unanchored` decides bets for CSL only.

**The model layer.** On a schedule it fetches xG and match results, fits the
league's model, and produces team strengths and 1X2 outcome probabilities. Each
club's persistent gap to Pinnacle's close is then taken off the home/away split
(`model.team_offset`; D38 for CSL, D40 for Liga MX). For Liga MX that is one input to an
average of two further models (`model.ensemble`, D63).

China League One is pooled into the CSL fit as **auxiliary evidence**
(`model.auxiliary`, D42): half-weighted, on its own scoring level and home
advantage, so a promoted club arrives with a rating. It is never priced, never
counted as evidence (`Matches`/`WeightedMatches` and `min_team_evidence` are
CSL-only) and has no odds or signals. Do not give it a league file.

**The odds monitoring layer.** It watches Pinnacle and the betting platforms.
Pinnacle's **opening** price calibrates the model's output. The calibrated
probabilities are then compared against the betting platforms' prices, and a
comparison that clears the league's EV threshold is a signal: it goes to Telegram
and onto the board.

When new data changes the model and a signal is invalidated or no longer clears
the bar, that is also worth a message — saying what changed and why the signal is
withdrawn.

## Where things stand (2026-12-30)

Dated on purpose: check it against `leagues/*.yml` and `public/` before relying on it.

- **CSL** is out of season (last match 2026-11-08) and its fixture list is empty, so it
  publishes no signals. Re-test the 0.38 pool weight before it restarts (D58).
- **Liga MX is live on trial** (D64), Telegram on: a home or away price at Duel more than 10%
  above the model's fair odds, first published on a price under 3 hours old. Clausura 2027
  round 1 is 8-10 January.
- **What judges it** is `research/ligamx_direct/PLAN.md`, after the Clausura final. Looking
  earlier is allowed; the only thing a look may do is pause. Grade with its `score.py`.
- **After merging a change to an ensemble league's model, run `refresh`**: nothing fires until the
  fitted file carries the config's `model_version`.

`docs/DECISIONS.md` is a log, so old entries describe old rules. Its "In force today"
table says which value holds; the YAML wins if they differ.

## The three captures, and why each exists

A fixture's prices are captured three times, for three unrelated reasons. Confusing
them is the most expensive mistake available in this repo.

| Capture | Why | Timing |
|---|---|---|
| **Pinnacle opening price** | calibrates the model. `debias.apply` combines the model with the anchor's no-vig price (logarithmic-function devig, D32). CSL pools all three outcomes, `model^0.38 · anchor^0.62`, because the home/away split is where the model's error turned out to be (D38). Liga MX did the same until D64; now the price is only shown beside each bet, as agreeing or not, and decides nothing (D67) | median about 6 days before kickoff, but the spread is wide: a whole round goes up at once, and Clausura 2027's round 1 was up 16-18 days ahead. **Do not assume Pinnacle is first**: a soft book was captured first on 79 of 107 Liga MX fixtures and 18 of 37 CSL ones (D47) |
| **Betting platform opening prices** (CSL: 1xBet and Duel; Liga MX: Duel only) | the price you actually bet. The edge lives in the gap between the calibrated model and that opener; at Duel it is nearly all on matches Duel posted *before* Pinnacle (D58) | median 6-7 days before kickoff, up to 13 |
| **Pinnacle closing price** | after the fact, for CLV. The closing line is the market's final word and the yardstick for whether the strategy has edge | a 15-minute window before kickoff |

**Nothing between open and close is captured.** It is neither bet into nor
calibrated against. A league can ask its bet book again when Pinnacle's opener lands and judge the
edge on that (`odds.open.requote_after_anchor`, D51, D56); none does since D64. Liga MX asks and
only writes the answer to `bet_recheck.csv` (D66): never let a bet, alert or board read it.

The board's **Fetch** button runs the opening-price capture for one league now
instead of at its interval (D45). It is the same capture, under the same proof,
and it only helps while a book still owes an open.

## The principles

**A signal must be calibrated with Pinnacle's TRUE opening price, or it is not
published** (CSL; the owner suspended this for Liga MX, D64). Not to Telegram, not to
the board. This is not a preference, it is what keeps the tool inside the evidence that validates it: the backtest that
establishes long-run +CLV on the soft books was run on true opening prices. A
signal calibrated on a later Pinnacle price is not a weaker version of the
strategy, it is an untested variant, and nothing says the two are equivalent.
The only way round it is `ANCHOR_PROOF_EXEMPTIONS` in `signals/engine.py`: one pinned
price, by the owner's decision, published as `exempt` (D33, D60). Never add one yourself.

**An uncalibrated signal is a fake signal.** It is noise. It does not get a
warning message, a hint, or a tentative alert — pushing it only adds confusion to
a decision. Silence is correct.

**A better opening price is worth a second message.** When 1xBet opens above Duel
on the side already signalled, or the reverse, that is real new information and
deserves a push. It is still subject to the rule above.

**The board and Telegram must agree.** They read the same `state` field from the
same published payload, and the reason they agree is that the engine decides
once. Do not add a filter to one side.

## Why an EV threshold rather than EV > 0

EV above zero is not an edge. The model has error and the vig is a wall, so a
threshold (CSL 0.20, Liga MX 0.10) selects edges large enough to survive both.
Neither is validated under today's calibration. CSL's was a backtest result under the
old one; D38 changed the calibration, re-tested the bar and kept 0.20 only because no
other choice was stable. Liga MX's 0.10 is on trial (D64). Calibrating differently
invalidates a threshold: re-test it.

## Things that will bite you

**The capture history is the irreplaceable asset, not the model.** An opening
line exists only while the bookmaker shows it, so
`data/<league>/odds_capture_history.csv` is append-only and committed. A model can be
refitted; treat a missed price as gone. Two providers claim to keep history and neither
has replaced a capture: The Odds API sells snapshots of Pinnacle (untried, and its feed
runs late), and odds-api.io's price path returned 404 for all 17 finished matches asked
(D57).

**Pinnacle does not wait for our schedule.** The anchor watches the whole league and
remembers when each match was first priced (`pinnacle_listing.json`, D54), so a
knockout pairing or a wrong date no longer costs the proof.

**The anchor's proof is checked, and it is the strictest gate in the tool.**
`reduce.py` derives a `proof` for every opening price via
`capture_watch.opener_proof`, from what `capture_watch.csv` recorded about seeing
a (fixture, book) *unpriced* beforehand. `build_signals` then refuses any anchor
that is not `observed` — the strong proof — for anything captured after
`ANCHOR_PROOF_CUTOVER`, and an anchor refused means the fixture publishes
`unanchored` and cannot fire, unless that exact price is exempted by hand.

Expect that gate to be where a missing signal turns out to live. On 2026-09-06 a
Necaxa v Puebla edge of +15.5% went unpublished because fourteen rows of
`capture_watch.csv` were written with microsecond timestamps and a reader that
inferred one format from the first row dropped every one of them. The proof was
withheld, the real opener was treated as absent, and everything downstream
behaved exactly as designed. When a signal is missing, read the proof first.

**The bet price is gated far more weakly**, and knowing the difference matters.
`require_price_proof` is on for Liga MX and off for CSL, and where it is on it accepts
any non-empty proof, so `window` passes — and `window` says only that the fixture
entered the lookahead after capture began, which for a pipeline running since July is
very nearly a tautology. Of the soft-book openers since the proof cutover, 56 of 184 are
`observed` (2026-12-23); the rest are `window`.

**A tick that could not reach a provider is not an idle tick, and they keep
looking alike.** Both return no rows, and the workflow step exits green either
way. Four cases have now had to be told apart by hand, so assume a fifth. The
CSL Odds API account sat under its floor and stopped anchoring the league —
twice, once for three days; `QuotaRefused` made that one legible. Then
odds-api.io began returning a listing with none of our fixtures in it and
`_capture_oddsapiio` returned at `if not matched` saying nothing, six days of it.
Then a 429 escaped as an unhandled error after fifteen minutes of blind backoff,
which on a concurrency group shared with the closes cancels the ticks queued
behind it. Then PinnAPI answered `0 events` with `stale: false` for hours (D49).
Each now says what it is. **Keep it that way: a path that spends a
request and records nothing must log why, and nothing may outlive its
five-minute tick.**

**The Odds API is hours late with Pinnacle, and a late "unpriced" forges the
proof.** On 2026-12-04 Pinnacle opened a semifinal at 09:31; The Odds API still
listed it unpriced at 12:01, and the 14:01 capture passed as `observed`. **Liga
MX's anchor reads PinnAPI now (D49)**, every 20 minutes, with The Odds API as the
fallback while PinnAPI is blind: the fallback's price is taken, its "unpriced" never
is. PinnAPI does not flag its own outages -- an empty feed says `stale: false` -- so
a listing under 300 events is an outage and a healthy one without the league is a
real sighting. CSL's anchor is still The Odds API, with PinnAPI in the shadow
(`capture-shadow`, `pinnacle_shadow.csv`, D48).

**The providers have opposite economics.** odds-api.io bills 500 per *day* per
league; each Odds API account bills 500 per *month*; PinnAPI allows 100 a *day* for
everything, and one request is the whole soccer listing. Polling them at one rate
either starves the cheap one or drains the expensive one. See D25 in
`docs/DECISIONS.md`.

**The open lookahead is per book now.** The league-wide value (21 days for CSL,
14 for Liga MX) is the default. Pinnacle overrides it with 8 for CSL, where a
longer window spent the monthly allowance asking questions whose answer was
known. For Liga MX both Duel (D60) and Pinnacle (D61) look 21 days out: neither
provider bills by the question. A shorter one goes blind after an international break.
Pinnacle prices a whole *round* at once, so a fixture is not priced "about 7
days out". The window has to reach the round's last match before the round goes
up, or that match is never seen unpriced and its anchor is refused (D39). A
book's own `lookahead_days` beats the league's. Pinnacle also starts watching a
fixture as soon as a soft book opens it, and the tick that captures that opener
asks Pinnacle there and then (D47): most refused anchors were on a fixture a soft
book opened first, often days before Pinnacle's window. That widens the watch, never
the proof.

**A fixture is a pairing on a matchday, never a pairing.** Every key that
identifies a fixture carries `dates.local_matchday`. An ordered pair repeats
within a season only when a match is **rescheduled** — a double round-robin
gives A v B and B v A, which are different keys — so a repeat is one match on
two dates, and serving the original's price for the replacement quotes a market
that was cancelled. Four fixtures were doing exactly that, one from six weeks
earlier. It is a *day* and not a kickoff on purpose: providers nudge kickoff
times by minutes, and a key that treats drift as a new fixture sends the capture
to write today's mid-market line into an open slot.

**So does an unpriced sighting (D50).** `capture_watch.csv` was keyed without the day,
and 15 of Liga MX's openers were certified by a sighting of the pair's *next*
meeting, made after the price. A sighting later than the price proves nothing.

**A rescheduled fixture cannot inherit its old opener's proof, and should not.**
It re-enters the pending set under its new date with nothing on file, so it is
polled while unpriced and the replacement market's opener is banked with
`observed`. The ones already in flight when this landed have only `window` and
the anchor gate refuses them, which is right: nobody was watching those
listings, so nothing proves the price we hold was first.

**The golden baseline is G1's, and only G1's.** `tests/golden/<league>/inputs`
and `model` are the frozen pre-merge match history and coefficients, and G1 asks
whether the merged fitter reproduces them to floating point. It passes with no
exemptions and the evidence cannot be recreated -- the source repositories are
archived -- so do not regenerate those files. G3, which asked the same question
of the published *decisions*, was retired on 2026-08-31: the changes since the
merge have been deliberate ones it could only absorb as exemptions, both its
firing rows were bets the engine now correctly refuses, and the shape it compared
against had no consumer left. What replaced it is the unit tests that state the
rules directly -- a signal must be calibrated, a club the model has barely seen is
not bettable -- which say why a signal fires rather than that one August fixture
came out a particular way.

**Alert dedup keys on `(fixture_id, side, book)`** and the baseline is the
previously committed signals file, read with `git show HEAD:`. A run whose commit
never lands re-alerts next time. The fixture is compared without its round
(`telegram.fixture_key`), so a corrected or relabelled round is not a new bet. A
send Telegram refuses goes to `data/<league>/alert_outbox.json`, committed with
the signals file, and is retried next run if it still stands. What was delivered is
kept there too, under `sent` (`signals/held.py`): a bet already held on that match, side
and book is not sent again, even if the match moves by up to 3 days (D64).

## Where things are

`leagues/<id>.yml` holds every league-specific parameter; a new league needs that and
`data/<id>/team_name_mapping.csv`, and nothing under `src/`. `data/` is committed and
its git history IS the database. `public/` is the published contract the board reads,
defined in `src/betmodel/publish/contract.py`. Read `docs/DECISIONS.md` before changing
a number.

## Commands

`betmodel <league> <stage>`; `betmodel --help` lists the stages. `python` may not be on
PATH, and the env's `betmodel` is an editable install of the main checkout, so from a
worktree set `PYTHONPATH` or a script silently runs main's code (pytest is unaffected):

```bash
PYTHONPATH=$PWD/src /opt/homebrew/Caskroom/miniconda/base/envs/betmodel/bin/python -m betmodel.cli <league> <stage> --dry-run
/opt/homebrew/Caskroom/miniconda/base/envs/betmodel/bin/python -m pytest -q
```
