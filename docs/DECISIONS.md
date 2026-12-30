# Design decisions

A log, oldest first. An entry says what was true and decided on its date and is not
rewritten later, so an old entry can describe a rule that has since been replaced. Where
that happened, an italic line under its heading names the entry that replaced it. The
early entries were written during the merge, against its frozen pre-merge output.

## In force today (2026-12-30)

Check `leagues/*.yml` before relying on a number here: the YAML is what runs.

| | CSL | Liga MX | decided in |
|---|---|---|---|
| status | live, out of season | live on trial, Telegram on | D64 |
| `ev_min` | 0.20, not validated under D38's calibration | 0.10 over the model's own odds, on trial | D38, D64 |
| what would settle it | nothing registered | `research/ligamx_direct/PLAN.md`, after the Clausura final | D64 |
| draws | never bet | never bet | D34 |
| calibration | all three outcomes, `model^0.38 · opener^0.62` | none: the model's own odds | D38, D64 |
| de-vig | logarithmic function | the same | D32 |
| team offset | on, `lam` 4 | on, `lam` 2 | D38, D40 |
| model decay `xi` | 0.004 | 0.0015 | D34, D40 |
| target blend, xG / goals | 0.7 / 0.3 | 0.5 / 0.5 | D41 |
| auxiliary evidence | China League One at 0.5 | none | D42 |
| published 1X2 | the fit with its team offset | the ensemble: a state-space rating and a learned correction, averaged | D63 |
| bet books polled | 1xBet and Duel, 10 min, 21 days out | Duel, 10 min (nine soonest every 5), 21 days out | D55, D60 |
| Pinnacle openers from | The Odds API, hourly, 8 days out | PinnAPI, 20 min, 21 days out; The Odds API as fallback, prices only | D49, D61 |
| Pinnacle closes from | The Odds API | The Odds API | D49 |
| price an edge is judged on | the bet book's opener | the opener, and no more than 3 hours old when the bet is first published | D64 |
| anchor admitted if | `observed`, or a pinned exemption | the same rule, but no bet depends on it | D33, D64 |
| opener beside a bet | not shown: already in the odds | shown on Telegram and the board, decides nothing | D67 |

---

## D1 — The Now line is retired. Only the Pinnacle open anchors the model.

*Superseded in part: Liga MX has been anchored since D30, all three outcomes since D38 and D40, and `public/legacy/` is gone (D26). Pinnacle's opener is on the board since D61. Still true: only the opener anchors.*

**Decided 2026-08-28.**

Three prices exist for a fixture and they answer different questions. The
**open** is the price before the market has digested the information. The
**close** is the price after it has. The **Now line** is whatever it is at this
instant.

Only the open has a decision role. It is the anchor the model's draw probability
is calibrated against, and it is the price a signal is bet at. The Now line
informs nothing: by the time it is fetched, the bet has either fired on an
opening price or it has not.

The two pipelines had drifted into using it differently, and neither use
survives scrutiny:

* Chinese Super League never published it. It fed the fixture-inclusion gate,
  some archive columns nobody reads, and `backfill_open` — the path that wrote a
  Now line into an open slot and produced the 20 contaminated rows.
* Liga MX published it as `pinnacle_*_odds`, shown on the board as a reference
  price. That was an oversight. Comparing a bet book's *opening* price against
  Pinnacle's *current* price puts the two on different points of the market's
  life, which is not a comparison.

**Consequences**

1. The separate Now-line fetch is deleted from both leagues. It was a billed
   request that duplicated one the open poll already makes: the same `/odds`
   call with `bookmakers=pinnacle` returns the current price, and whether that
   price is "the open" or "the Now line" is decided by whether an open is
   already stored, not by making a second request.
2. Liga MX's published `pinnacle_*_odds` fields are filled from the Pinnacle
   **open** instead. The fields stay populated so the downstream board keeps
   working, and the comparison becomes like-for-like.
3. `backfill_open` goes with it, which is what stops new contaminated rows.

**Accepted difference against the golden baseline**

Liga MX `public/legacy/ligamx/upcoming_market_comparison.json`, fields
`pinnacle_home_odds`, `pinnacle_draw_odds`, `pinnacle_away_odds`,
`pinnacle_last_update`, `pinnacle_fetched_at`. These will differ from the frozen
output because their source changed from the current price to the opening price.
Every other field in every other file must still match exactly.

**Deliberately NOT done yet**

Enabling market-anchored de-bias for Liga MX. The intent is that both leagues
calibrate the draw against the Pinnacle open, but Liga MX has zero Pinnacle opens
captured today, so there is nothing to anchor to until polling accumulates them.
Turning it on also changes which bets fire, which is a strategy decision that
needs a backtest, not a side effect of a merge. Revisit once opens exist and the
gates have passed.

---

## D2 — One scoreline grid for every league: 0 to 9.

**Decided 2026-08-28.**

The two fitters used grids of different sizes, and worse, read a field of the
same name differently: one built `arange(max_goals)` and the other
`arange(max_goals + 1)`, so the same number meant a 10-cell grid in one and an
11-cell grid in the other. `max_goals` now means the highest scoreline modelled,
unambiguously, and both leagues use 9.

**Measured cost of the reduction**, at Liga MX's scoring rates (mean targets
1.587 home, 1.197 away):

| case | probability mass outside a 10-cell grid |
|---|---|
| typical fixture | 7.2e-06 |
| a fixture at lambda 3.0 | 1.1e-03 |
| a fixture at lambda 3.5 | 3.3e-03 |

Orders of magnitude below the model's own uncertainty, and the 1X2 aggregation
renormalises, so the residual effect is second order.

**Accepted difference against the golden baseline**

Liga MX model outputs shift slightly. **Measured**: at most 1.1e-04 on a 1X2
probability across all 342 team pairings, which is about one hundredth of a
percentage point against a signal threshold of ten percent. Chinese Super League
is unaffected, since its grid was already 10 cells.

**How gate G1 handles this**

Two separate checks, so a porting bug cannot hide behind a deliberate change:

1. **Faithful port.** Fit each league with its pre-merge optimiser settings and
   grid size, and require the parameters to reproduce the frozen output tightly.
   This answers "is the merged fitter the same mathematics".
2. **Applied change.** Fit again with the unified settings and report the delta.
   This answers "how much did the decisions above move the numbers", and the
   answer has to be consistent with the table above.

---

## D3 — One optimiser setting, the tighter one.

**Decided 2026-08-28.**

The two fitters used different starting points and different convergence
tolerances. Liga MX set `ftol=1e-12, gtol=1e-10`; Chinese Super League used
scipy's defaults, which are far looser. The objective is convex, so both reach
the same optimum in principle, but "in principle" is not a claim to make about a
number that reaches a bet, so it was measured.

Liga MX's settings are adopted for both. Measured on the CSL training window:

| setting | log-likelihood | max gradient | score equation |
|---|---|---|---|
| scipy defaults | -509.7319474717 | 2.30e-03 | (0.999996, 1.000007) |
| ftol 1e-12, gtol 1e-10 | -509.7319470621 | 5.59e-04 | (0.999999, 1.000000) |

The tighter setting is closer to the optimum on every axis: higher likelihood, a
gradient four times smaller, and a score equation an order of magnitude nearer
1.0. The frozen CSL output is slightly under-converged.

**Accepted difference against the golden baseline**

CSL attack and defence coefficients move by at most 9.3e-05, which is a relative
2e-04 on a coefficient of order 0.5 and about 0.01% on a fitted scoring rate. Liga
MX is unaffected: its pre-merge settings were already these.

**Why this does not weaken gate G1**

G1 keeps both settings available and runs two checks. Fitting with each league's
pre-merge settings must reproduce its frozen coefficients to floating-point
precision, which proves the merged fitter is the same mathematics. Fitting with
the unified settings then reports the delta, which measures the decision. A
porting bug cannot hide inside the second number, because the first would fail.

Measured faithful-port result: max coefficient difference 5.6e-16 for CSL and
3.0e-15 for Liga MX. That is floating-point noise.

---

## D4 — 1X2 probabilities are read directly, not recovered from a zero handicap.

**Decided 2026-08-28.**

Both pre-merge pipelines produced their 1X2 figures like this:

```python
home = probs.asian_handicap("home", 0)
away = probs.asian_handicap("away", 0)
draw = 1 - home - away
```

It gives the right answer, and it is worth being precise about why. The library
defines a zero-line "win" as push-excluded, so at line 0 it is exactly the
outright win probability. Its own docstring calls that method
backward-compatible and directs anything careful to `asian_handicap_probs`.

**The cost is fragility, not accuracy.** The draw is a residual of two numbers
that come from a market where the draw is a push. If that zero-line convention
ever became push-adjusted, the standard reading of an Asian 0, then home and away
would sum to one and the draw would silently become zero. Nothing would raise.

It is also redundant. The same call already returns the draw:

```
asian_handicap_probs('home', 0) -> {'win': 0.798, 'push': 0.133, 'lose': 0.069}
```

The push component **is** the draw. It was being discarded and reconstructed by
subtraction.

A third route existed as well, in the signal engine, summing the scoreline grid
by goal difference and renormalising. So three pieces of code computed the same
three numbers three ways.

**All three are now one call**, `model.outcome_probabilities(home, away)`, which
reads the grid's own 1X2. Measured agreement before collapsing them, over the
sampled pairings:

| route | max difference from the direct read |
|---|---|
| zero-handicap detour | 3.9e-16 |
| raw grid sums | 2.2e-16 |

**Accepted difference against the golden baseline**: none. This is a rewrite of
the expression, not of the value. A test pins the equivalence, so a library
upgrade that changes the zero-line convention is caught rather than shipped.

---

## D5 — Chinese Super League gains a reducer, and the master tables get the same odds columns.

**Decided 2026-08-28.**

Only one of the two pipelines ever reduced its capture history into its match
table. Liga MX did; Chinese Super League did not, and read opening prices
straight out of the history at signal time instead. Its match table does carry
odds columns, heavily populated, but those are historical imports rather than
anything the capture loop wrote.

**What changes, and what does not.** CSL's published signals do not move at all:
the signal engine reads the history, not the match table, so this touches only
what the research and CLV layers see. Replaying the history writes 210 values
into blanks that were never filled, and overwrites nothing.

**Two facts found while wiring it up.**

The provenance filter earns its place immediately. Of 160 usable CSL open rows,
20 are excluded as not being opening prices at all, on `onexbet` and `pinnacle`.
Without that filter a reducer would have written mid-market placeholders into the
opening-line columns, which is the exact corruption the opening-line series
cannot survive. Liga MX loses none.

CSL has no `duel_*` or `betfair_*` columns, so 147 captured values had nowhere to
go. Captured data with no column is silent waste, so `missing_columns()` now
surfaces it rather than counting it, and `merge(create_columns=True)` adds them.
Column creation is off by default: growing a tracked file's schema should be a
deliberate migration step, never a side effect of a routine capture tick.

**How gate G2 reads**

Replaying the history must be a no-op for the league that was already reduced.
Measured: Liga MX writes 0 and keeps 36, so every value the reducer would produce
is already present and identical. For CSL there is nothing to replay against, so
the gate is that every write lands in a blank and none overwrites.

---

## D6 — One unambiguous kickoff column, required rather than derived.

**Decided 2026-08-28.**

Three stages decide *when* to act: the open poller decides what is still pending,
the close poller decides what is inside its window, and the signal engine decides
what is still upcoming. All three are wrong in the same way if the kickoff is
wrong, and none of them would raise.

One pipeline had already learned this. Its match table's `Time` column mixes
local and UTC, the ambiguity fabricated a result once, and it responded by
writing an explicit `kickoff_utc` and never reading `Date`/`Time` again. The
other pipeline was still parsing the pair and calling the result UTC, which is
correct for that league today and is exactly the assumption that failed
elsewhere.

The loader now requires `kickoff_utc` and refuses to derive one. CSL's file has
been backfilled from its documented-UTC pair as a one-time migration, and the
fixtures stage writes the column from here on.

**Accepted difference against the golden baseline**: none. The derived values are
identical to what the old parse produced for that league; what changed is that
the assumption is now stated in the data instead of held in a comment.

---

## D7 — odds-api.io credentials are per league.

**Decided 2026-08-28.**

A key on this provider is entitled to a fixed, small number of bookmakers, and
the refusal is explicit: *"You're allowed max 2 bookmakers. Allowed: 1xbet,
Duel."* The two leagues bet three distinct books between them, so they cannot
share a key, and the split is now part of each league's config rather than a
global environment variable.

The same refusal exposed a second problem. The client described the 403 body as
"the authoritative entitlement list, unlike the catalogue endpoint which goes
stale" and then discarded it, which turned a self-explaining error into a guess
and cost real time. Refusals now carry a redacted excerpt of the body, and name
which credential and which environment variable were refused.

**Not a production issue.** A local `.env` in one source repo holds a stale copy
of the other league's key; the repository secret is correct and the live capture
loop is unaffected.

---

## D8 — `price_quality` is deferred with Polymarket.

Its only input is the Polymarket snapshot store, and that provider is deferred to
the evaluation phase because no production path reads it. Porting a module with
no inputs would move dead code rather than merge anything. It travels with the
evaluation layer.

---

## D9 — A fixture is named by its local matchday.

**Decided 2026-08-28.**

`fixture_id` is the join key across every published file, and it embeds a date.
That date is now the kickoff converted to the league's own timezone, not UTC.

A 19:00 kickoff in a UTC-6 league falls on the next UTC day, so naming the
fixture by the UTC date names a day nobody played on. The bug hides completely in
a league whose kickoffs sit in the middle of the UTC day and appears the instant
one does not, which is the worst way for it to appear: it looked like the engine
had failed to produce seven of nine Liga MX fixtures, when it had produced all
nine under names differing by one day.

**Accepted difference against the golden baseline**: none. This restores the
identifiers both pre-merge exporters already produced; the UTC reading was
introduced by the merge and caught by replaying the baseline.

---

## D10 — Model probabilities are read, not refitted, inside the signal path.

One pipeline refitted the model inside its exporter. The other read the fitted
simulations. Refitting means a published probability can differ from the one the
same model wrote minutes earlier, for no reason visible to a reader, and it puts
a several-second fit inside a path that runs on every capture tick.

The engine now reads `simulations.csv`. Verified by replay: probabilities match
the frozen baseline to 3.3e-16 for the league that refitted, and exactly for the
one that read.

**Accepted difference against the golden baseline.** The refitting league's
`match_predictions.json` published probabilities from that in-exporter fit, which
differ from the frozen simulations in the seventh decimal. On one of eight rows
that is enough to move a sixth-decimal rounding, so `away_win_prob` and the fair
odds derived from it differ by one unit in the last published place. Every other
field of every other row matches exactly, and the other league matches
completely.

---

## D11 — What the two legacy shapes disagreed about.

Rendering both pre-merge payloads from one engine turned up three field-level
inversions that had never been visible because each pipeline only ever saw its
own. All three are reproduced exactly by the compatibility exporter and all three
are gone from the canonical contract.

**`kickoff_at` and `match_time` mean opposite things.** One shape puts
league-local time with an offset in `kickoff_at` and UTC time-of-day in
`match_time`; the other puts UTC in `kickoff_at` and local time-of-day in
`match_time`. Both parse to the right instant, so nothing downstream ever broke,
but a consumer reading them as one contract is reading two.

**The envelope timestamp is stamped in different zones**, league-local in one and
UTC in the other. Same inversion, one level up.

**"The book" means two things in one row.** `price_proof`, `price_captured_at`
and `price_age_h` describe the price the row was *judged* on, which is the
best-expected-value side whether or not it cleared the bar. `bookmaker` and
`last_update` describe the price to actually *bet*, which is empty when nothing
fires. Reproducing this needed both notions kept separate; conflating them put
provenance on seven rows that should have had none, or stripped it from seven
that should.

The canonical contract has one UTC field, one zone, and one explicit distinction
between the judged price and the bettable one.

---

## D12 — The match history gains an explicit kickoff, because its date column means three different things.

**Decided 2026-08-28, after a dry run refused to write.**

Classifying every row of one league's match history against provider truth:

| season | league-local | UK-local | UTC | unresolved |
|---|---|---|---|---|
| Apertura 2026 | 27 | 0 | 0 | 0 |
| Clausura 2026 | 38 | 41 | 1 | 80 |

The UK-local block is the stretch backfilled from a public archive that stamps
kickoffs in UK time. So the `Date` and `Time` columns do not carry a timezone,
they carry whichever timezone the source that wrote each row happened to use.

**This is not only a merge-key problem.** The published `fixture_id` embeds a
date, and the results file derives its date from this column while the signals
file derives it from the provider's kickoff. A row stamped in UK time yields an
identifier one day off the one the signal used, and the join between a signal and
its outcome breaks silently, which is the whole reason results are published.

**Three changes.**

The fixture sync keys on the team pairing within a two-day tolerance instead of
on the date. A pairing does not recur within two days, which makes it unambiguous
where the date is not. Keying on the date reported 98 additions where the answer
was none; writing them would have duplicated a third of a season.

The sync writes `kickoff_utc` onto every row it identifies, so the ambiguity
stops propagating. 212 rows stamped on the first run.

The results publisher prefers that column and falls back to `Date` only where it
is absent.

**`Date` and `Time` are left alone.** Several seasons of research reference them,
and rewriting them would silently move rows other work is keyed to. They are
superseded, not corrected.

---

## D13 — Three layers use time, and only one of them is about a reader.

**Decided 2026-08-28.**

**Storage and computation: UTC, without exception.** Every stored timestamp ends
in `Z`, every comparison happens in UTC. The bug that prompted this was a match
history whose date column violated it, carrying whichever timezone the source
that wrote each row happened to use.

**Identity: the league's own local matchday.** Not display. A match belongs to
the day it was played in its own country, and naming a 19:00 kickoff in a UTC-6
league by the next UTC date names a day nobody played on. Frozen, because
published identifiers must keep matching the ones already issued.

**Display: one timezone, and it is the reader's.** Previously each league was
shown in its own zone, which put two timezones in one inbox and answered a
question nobody asked. A Liga MX kickoff shown as "19:00" sounds like an evening;
for a reader in London it is two in the morning. Only the second tells them
whether to be at a screen. `BETMODEL_DISPLAY_TZ` overrides, defaulting to
Europe/London.

The distinction matters because these three pull in different directions, and the
pre-merge pipelines conflated them: a display convenience, local kickoff time,
had leaked into the published contract, where two shapes then disagreed about
which field carried it.

---

## D14 — xG arrives twice, and the first figure is sometimes a zero.

**Decided 2026-08-29, after measuring.**

The provider publishes a figure within minutes of full time and revises it after
review. Measured across the two leagues on the fourteen most recent matches
each: **8 of 14 revised for one league, 3 of 14 for the other**, by as much as
0.41 on a mean around 1.5. A pipeline that fetches once and never looks again
trains on the provisional number permanently.

Worse, in the minutes after full time the provider serves xG as **0.0** before
computing it. Zero is a plausible-looking number that a fitter accepts as a real
observation. The frozen pre-merge history already contained three such rows, all
inside the training window, including a match that finished 3-2 recorded as
having created no chances at all. Under that league's blend that match entered
the fit at 0.9 instead of roughly 3.1.

**Three changes.** Every played match inside a seven-day review window is
refetched regardless of what is stored, and written only when the value actually
differs. An all-zero pair is treated as not-yet-published rather than as a
measurement. And an all-zero pair already stored is treated as missing, so it is
refetched and cleared if still unpublished.

Applied: one league had six placeholder rows, three of which resolved to real
values and three of which were cleared to blank. Its xG coverage fell from 910 to
907, which is the correct direction: three rows now say they have no xG instead
of claiming zero.

**The limit, stated.** A revision landing after seven days is missed. Revisions
were measured to settle within a few days, so the window has margin, but that is
an assumption rather than a guarantee. A full-history audit would close it and is
deferred with the evaluation layer.

---

## D15 — The staleness monitor runs whatever happened before it.

The xG merge never erases, so a feed that stops leaves the previous values in
place and every downstream stage rebuilds green on stale data. One fetcher sat
wedged for ten days with nothing reporting a problem.

The check compares the xG frontier against the results frontier, not against the
xG feed's own state: when a fetcher dies that side freezes whole, so any
self-consistency check on it alone sees nothing wrong. Two conditions are both
required, a gap in days and a number of stranded played matches, because a
provider does not cover every fixture and alerting on a single gap trains the
reader to ignore the channel.

It runs as the last step of the refresh workflow under `if: always()`. A monitor
that only runs when the thing it monitors succeeded is silent exactly when it is
needed: if the xG stage fails or never runs, that is the condition to alert on.

---

## D16 — What the acceptance test found.

**Run 2026-08-29.** The claim under test: adding a league costs one
`leagues/<id>.yml` plus one team-name mapping CSV, and nothing under `src/`.

The claim did not hold on the first attempt. Three things had to change, and each
was a real gap rather than a concession:

**A new league had no match table, and every stage assumed one existed.** The
fixtures stage is what creates it, but it read the file before merging into it.
So onboarding meant hand-building a CSV with exactly the right columns, including
odds columns derived from that league's own book list. The stage now bootstraps
one, deriving those columns from the same source the reducer uses so the two
cannot disagree.

**Two tests enumerated the leagues**, including one named "available leagues is
discovered not hardcoded" which asserted a two-element tuple. It broke the moment
a third league arrived, which is precisely the failure it was written to prevent.
Both now assert the mechanism: what is on disk is what comes back.

**The contract gate assumed every discovered league had a full data set.** A
league being onboarded legitimately has no model and no history, so the gate
failed for it and adding a league broke CI. It now skips a league with no fitted
model, states that it did, and separately requires such a league to be marked
unvalidated and to carry a caveat, so onboarding cannot put an untuned signal in
front of a reader.

**A fourth, found on the second pass.** A gate asserted every league had at
least one quote. A league with no captured odds legitimately has none, so it now
skips such a league but requires at least one to have quotes, or the assertion
would be vacuous. Same family as the other two: a test that assumed every league
looks like the leagues that already existed.

**What the test confirmed.** With those fixed, the league loads, is discovered by
the CLI and the manifest, fetches its own fixtures, and is refused by the model
with a legible reason until it has a training target. No league identifier
appears anywhere in `src/`.

**What the test does not prove.** The parameters in the new league's YAML are
borrowed from the closest existing league, not fitted. Adding a league is cheap;
making its signals mean anything is not, and the config says so with
`validated: false` and a caveat.

## D17 — Existing in the repository and being in production are two different things.

The acceptance test added a league, and publishing it enlisted it in production.
That was not an accident of the test: the capture timer discovers which leagues
to dispatch captures for by reading `public/index.json`, so appearing in the
manifest *is* the enlistment. A league added to prove the abstraction was
therefore dispatched for real captures against credentials nobody had created
for it, and every opening tick for it failed:

```
RuntimeError: no odds-api.io key: set ODDS_API_IO_KEY
```

Four of the last twenty capture runs were this and nothing else.

**No quota was burned.** The providers run in the order `("oddsapiio",
"theoddsapi")`, and the first raised, so the stage aborted before reaching the
account that mattered — the one with 82 of 500 requests left until it resets.
The cost was a red workflow, not lost data. It could easily have been the other
way round with the order reversed.

**The decision.** `publish.published` gates whether a league appears in the
manifest, whether its canonical files are written, and whether its compatibility
payload is written. It defaults to true, so no existing league changes meaning,
and it is deliberately separate from `validated`: that one warns a reader about
the numbers, this one decides whether there is a reader at all.

**Why not simply give the new league a credential.** Because the general problem
is not this league. Any league added from now on is dispatched for captures the
moment it is published, and the natural order of work — add the league, look at
the fixtures, tune the parameters, then arrange the accounts — has publication
happening before credentials exist. The flag makes that order legal.

**What did not change.** The producer still names no league anywhere. The
withholding is a field on the league, read by the manifest builder, so G4 still
proves the list is discovered rather than written.

## D18 — One format for a stored timestamp, and one column deliberately exempt.

Every stamp was written through a bare `isoformat()`, which keeps whatever
precision its source carried. A provider's value arrives to the second; this
pipeline's own clock arrives to the microsecond. Both were written to the same
column, so `fetched_at` held two formats at once and a strict parse of it
raised — which is how it was found, while reading the column for something else.

**It is a regression, not an inheritance.** Both pre-merge pipelines published
seconds; the frozen baselines show `2026-08-25T12:25:16Z`. The merge introduced
the microseconds and shipped them downstream: the compatibility payload the board
reads carried `2026-08-29T11:14:59.055821Z`. Nothing broke, because the board
parses with `new Date()`, which is forgiving. G3 never caught it because it
excludes generation-time fields, correctly — they differ on every run by design.

`dates.stamp()` is now the one way a timestamp is written to storage, matching
`publish.contract.utc` on the publishing side. Eighteen already-written rows were
normalised.

**`last_update` is exempt, and the reason is not cosmetic.** It is the book's own
clock and part of the dedup key. Normalising it would re-identify the row: two
genuinely distinct ticks a fraction of a second apart would collapse into one,
and every affected row — 56 in one league, 35 in the other — would look new to
the upstream sync and be appended a second time. It is stored exactly as the
provider sent it, whatever precision that is. The first attempt at this change
did truncate it, along with rewriting 680 lines of historical `capture_reason`
prose, before the diff was read.

**`capture_reason` is exempt too, for a different reason.** It is free text
describing what a run did, some of it written by pipelines that no longer exist.
Its wording is a record, not a field to reformat.

## D19 — An unreachable provider is not an empty result.

The first refresh run in CI reported success having fetched nothing. Every
SofaScore call had failed at the TCP level — the residential proxy was refusing
connections — and each stage read the empty answer as "the provider has nothing
new for you", logged a warning, and returned cleanly:

```
WARNING no seasons for tournament 11621
WARNING ligamx: the fixture provider returned nothing; leaving files alone
INFO    ligamx: xg {'missing': 0, 'in_review': 15, 'fetched': 0, 'written': 0}
```

Three leagues, nothing fetched, green tick. The `allow_empty_upcoming` guard —
which exists precisely to refuse an empty fixture list — never fired, because the
stage had already returned two hundred lines earlier on the "provider returned
nothing" path.

**The distinction is made where it is known.** `_get(strict=True)` already
existed and already said, in its own docstring, that it exists "so a caller
cannot mistake it for an empty result". It was used on one deep call and not on
`seasons()`, which is the first call every SofaScore-backed stage makes and the
one that gates all the others. It is strict now.

**A 404 stays an answer.** A tournament id that does not exist is a real reply,
and escalating it would make a typo in a league YAML look like a proxy outage.

**Why this matters more than the outage that exposed it.** A refresh that fails
is visible within minutes. A refresh that fetches nothing and says it succeeded
is discovered days later, by someone reading a number that stopped moving. The
leagues stay independent — one league's outage still does not stop another's —
but the run's exit code carries the failure, which it already did.

## D19b — The same swallow, one layer up.

Fixing the provider layer (D19) made the stage exit 1, and the run still went
green:

```
ERROR   ligamx fixtures failed: SofaScore GET /unique-tournament/11621/seasons failed
##[error]Process completed with exit code 1
...
6. Fixtures: success
```

Both fetch steps carried a bare `continue-on-error: true`. The intent is sound
and worth keeping: a provider outage should still leave the model refitted and
published from the data already on disk, because yesterday's numbers beat no
numbers. What was missing is that nothing afterwards remembered it had happened.

The steps now carry ids, and a final always-run step fails the job if either
fetch failed. Everything still runs; the run just stops claiming it worked.

**The general shape.** Two independent layers each turned a failure into a
success, and each looked locally reasonable — one read an empty list as an empty
answer, the other let a step fail so later steps could run. It took an actual
outage to reveal either. Any place that degrades rather than stops needs
somewhere downstream that still knows it degraded.

## D20 — The staleness monitor cannot double as the failure channel.

With D19 and D19b in place a broken refresh finally goes red. The question that
followed — would anyone be told — has a worse answer than expected.

Three channels existed, and none of them reports a failed run promptly:

| channel | what it actually reports |
|---|---|
| GitHub email on a failed scheduled run | the run, but only if a per-account notification setting is on |
| Telegram, from the xG staleness check | data going stale, at a 3-day threshold |
| Telegram, from the capture timer Worker | whether a `repository_dispatch` was accepted, not what it ran |

The staleness monitor is the one that looks like coverage and is not. It is
deliberately `if: always()`, precisely so it still runs when the fetch above it
failed — good design for what it measures. But it measures the age of the data,
not the health of the run, and at three days a refresh broken on Monday is
silent until Thursday. Two different events, two different latencies; using one
as the alarm for the other buys three days of quiet.

The failing step now sends its own alert with the run URL. Two details are
deliberate:

**It uses `curl`, not the package.** The alert has to arrive when the failure is
the package refusing to import, which is exactly when the CLI cannot be asked to
report anything. Routing it through `notify.telegram` would make the alerting
depend on the thing most likely to be broken.

**The send is best-effort.** A failed alert logs and is swallowed, so it can
never replace the failure it exists to report.

It also catches `job.status == 'failure'`, so a step failing anywhere in the
job — not only the two fetches — reports through the same place.

**What is still not covered.** The capture ticks have no such alert. They run
every five minutes, so alerting per failure would be noise, and the right shape
there is a digest or a dead-man's switch rather than a per-run message. Left
undone deliberately, not overlooked: a missed capture is unrecoverable, so it
deserves a better answer than the one that fits here.

## D21 — A stored event id follows its own provider's convention, not a tidy rule.

`event_id` is part of `DEDUP_KEY`, so the form of the id *is* the row's identity.
Both pre-merge pipelines wrote odds-api.io ids as `oddsapiio:72055150` and The
Odds API ids bare. The merged capture wrote `str(event["id"])` for everything, so
the first three odds-api.io opens it captured went in bare — the same captures
upstream had, under a different identity.

**What it did not break.** The opener gate keys on `(home, away, book)`, not on
the id, so no fixture was ever re-opened and no later price was recorded as an
opening line. That is the failure this would have caused if the gate had been
built the obvious way.

**What it would have broken.** The reconciliation due before the old
repositories are archived: all three rows would have been imported a second time,
as duplicate captures of the same quote. Repairing them dropped the Liga MX
delta from 40 rows to 37.

**Why the asymmetry stays.** Namespacing everything is the tidier rule and it is
the wrong one here. 677 stored rows carry bare The Odds API ids; restyling them
would re-identify every one, exactly as truncating `last_update` would have
(D18). The rule is "write what this provider's history already contains", and a
test asserts every row on disk satisfies it.

**Third time this shape has appeared.** `last_update`, `fetched_at`, and now
`event_id`: a column whose format looks cosmetic but is load-bearing because
something downstream keys on it. The distinction that matters each time is
whether the field is part of an identity or merely describes one.

## D22 — Two trees, two failure modes, one commit.

Committing was the last place that treated everything alike. `git pull --rebase`
was applied to `data/` and `public/` together, described in a comment as
rebasing "this append-only change" — true of the capture histories, false of the
published JSON, which is regenerated in full every run. Two whole generated
documents have no meaningful diff to carry, so any concurrent publish conflicted,
and the retry loop replayed the same conflict three times and gave up. It cost
two failed runs in one afternoon.

**Append-only merges; regenerated is resolved.** `.gitattributes` gives the two
capture histories Git's built-in `union` driver, so two writers appending
different rows now merge losslessly instead of conflicting. Everything else is a
function of that data, so a `derived: true` commit resolves what is left in
favour of this run and continues, rather than failing a push and losing the
data rows along with it.

**Rehearsed, not reasoned about.** Three things were wrong on the first attempt
and a scratch-repo simulation of a real race found all three:

1. `--ours` during a rebase is the branch being landed on, and `--theirs` is the
   commit being replayed. The intuitive reading is backwards, so the resolution
   would have kept the wrong side.
2. Splitting into two commits — clean-looking, since it classifies each tree
   separately — leaves the other tree unstaged, and `git pull --rebase` refuses
   to run on a dirty tree.
3. `--autostash`, the obvious fix for (2), is worse than the problem: the stash
   reapplies over the rebased tree, conflicts, and leaves `<<<<<<<` markers
   inside the published JSON, which then gets committed and served to the board.

So it stays one commit, which keeps the tree clean, and the classification lives
in `.gitattributes` and the resolver rather than in the commit boundaries.

**A guard where the reasoning could rot.** If a conflict ever reaches the
resolver in one of the two append-only histories, the union driver did not apply
— a shallow checkout, a stale action ref — and picking a side would discard
opening lines that cannot be recaptured. That case fails loudly instead.

## D23 — A dead-man's switch for the captures, not a failure alert.

D20 left the capture ticks deliberately uncovered, and this is the shape that
fits them.

Alerting per failed run is noise at a five-minute cadence. Alerting on the data
is worse than noise, it is wrong: an idle tick with no fixture in its window
correctly appends nothing, so a healthy quiet stretch and a total outage look
identical from the rows. The tracker already carries this trap in a comment about
its own staleness tolerance.

What is never normal is the workflow not running at all, or running and never
once succeeding in 24 hours. Both mean down rather than idle. `scripts/
check_capture_health.py` checks exactly those two and is run once a day from the
refresh, which already holds the Telegram credentials.

**Cancelled runs count as neither.** Concurrency cancels an overlapping tick by
design. Counting those as failures would make a busy matchday — precisely when
captures matter most — look like an outage.

**Deliberately forgiving.** One success in the window is enough to stay quiet. A
threshold tight enough to catch partial degradation would fire on the ordinary
transient failures this pipeline sees daily, and an alarm that cries wolf is
worse than the gap it filled. Measured against the live repo when written: 88
succeeded, 5 failed.

**It reports without failing the refresh.** Failing its host would conflate a
capture outage with a refresh outage, and the refresh has its own alert for its
own failures.

## D24 — The poll interval was in every config and read by nothing.

*The intervals have changed: see "In force today". The pacing rule stands.*

Every book carried `poll_interval_minutes` — 10 for the bet books, 180 for the
anchor — and the number was never used. `polled_books` tested it for truthiness
and threw it away, so a book declared at 180 minutes was polled exactly as often
as one declared at 10. The whole cadence came from one line in the timer,
`minute % 15 === 0`, applied to every book alike.

**Which is backwards, because the two providers have opposite economics.**
odds-api.io bills 500 per *day* per league; each Odds API account bills 500 per
*month*, and there are two of them (see D25 for how they are allocated). Polling them at one rate means either starving the cheap one or
draining the expensive one, and it was draining the expensive one: the anchor was
being offered 96 ticks a day against a monthly allowance. The account was down to
49 of 500 with two days left in the period, which is what prompted looking.

| | before | after |
|---|---|---|
| bet books (500/day each) | every 15m, 288/day, 58% of cap | every 10m, 432/day worst case |
| anchor (500/month, shared) | every 15m, 192/day | every 180m, 16/day |

**Paced off the clock, not off stored state.** "Minutes since midnight is a
multiple of the interval" needs nothing remembered between runs, cannot drift,
and is predictable from a timestamp in a log. The schema now enforces what that
requires: the interval must divide 1440 evenly, or it would fire at a different
wall-clock time each day and skip the slot straddling midnight; and it must be a
multiple of the five-minute tick, or the book would simply never come due.

**A missed tick skips its slot rather than delaying it**, which is only
acceptable because of what it applies to. The anchor's opening line appears a
median of 165 hours before kickoff, so losing a three-hour slot costs nothing.
Closes have a hard deadline and no backfill at any price, so they are gated on
kickoff proximity in the timer and never on a modulus.

**The timer now offers an open tick every five minutes** and lets the capture
decline it. Pacing belongs where the differing economics can be expressed, which
is the league config, not one modulus covering every book.

**Honest about the remaining risk.** 432/day is 86% of the bet books' cap, and
that is a worst case rather than a forecast: requests are spent only while a
fixture is still pending an open, and the pending set empties as books post their
lines. If it ever bites, the fix is one number in the YAML, which is now a number
that means something.

## D25 — One Odds API account per league, not one per role.

The plan allocated the two accounts by role: one for opening polls, one for
closing captures, reasoning that a continuous job and a bursty job have
different rhythms and should not share. Measured after a month:

| account | role | used |
|---|---|---|
| A | both leagues' anchor opens | **451 / 500** |
| B | both leagues' closes | 102 / 500 |

553 of 1000 requests used, and one account at 90% while the other sat at 20%.
Role is the wrong axis precisely *because* the rhythms differ: it puts every
league's continuous half on one allowance and every league's bursty half on the
other, so the split is as lopsided as the rhythms are.

Per league, both land near 58%. It also matches how odds-api.io credentials were
already allocated (D7), so both providers now answer "which key?" the same way,
and a league that exhausts its quota can no longer starve the other one.

**What this gives up.** A third league needs a third account, or has to share one
and reintroduce the coupling. Role-based scales to any number of leagues on two
accounts, which is what the plan was buying. That trade is worth making at two
leagues and should be revisited at four, not defended.

**Which league got which account** matters this week and not after: the account
with 49 requests left went to the league that does not play again until after the
1 September reset, and the healthy one to the league playing tonight.

**The failure mode this hides.** `api_key()` falls back to the shared
`THE_ODDS_API_KEY` when a league's own variable is missing, so a credential the
workflow forgets to inject does not fail — it quietly bills the wrong account
until that account runs out. A test asserts every credential the config names is
actually passed by the workflow.

## D26 — The compatibility tree is deleted; its renderer is not.

*Superseded: `publish/legacy.py` and gate G3 were deleted on 2026-08-31 (eb2fb920). Unit tests that state the rules replaced them.*

`public/legacy/` existed so the board kept working across the cutover on a
two-field edit. The board reads `public/index.json` now, so the tree is gone,
along with the `legacy` publish stage and its place in `all`.

`publish/legacy.py` stays. Its own docstring always gave the reason: rendering
the pre-merge shapes from the merged engine is the only way to compare its output
against what the two pipelines actually published, field by field, against a
frozen baseline — "gate G3, and it is worth more than the compatibility". That
was true while the compatibility was load-bearing and it is still true now that
it is not.

**What deleting it would actually cost.** G3 is not a migration artifact that
expires with the migration. It is a standing regression test on the signal
engine: change how a price is picked, how a probability is de-biased, how a tie
between books is broken, and thirty-eight fields per row stop matching a baseline
captured from production. Nothing else in the suite covers that surface. The
trade would be a live regression test for 222 lines of dead-to-production code,
which is the wrong way round.

**What is deliberately given up, and what now bounds it.** The baseline ages: it
is frozen at the moment of the merge, so every legitimate future change to the
engine has to be registered as an accepted difference rather than silently
passing. That much is the same mechanism that made every behaviour change in this
migration explicit.

The danger is not that the gate breaks. It is that each exemption is a field G3
stops checking, the pressure to add one always arrives singly and with a good
reason, and a golden test that has been hollowed out keeps passing while covering
less. So the exemption list is bounded: at most a quarter of the published fields,
currently 6 of 38 and 6 of 31. If that bound is ever hit, the answer is not to
raise it — it is that the frozen baseline no longer describes the engine closely
enough to be evidence, and it should be re-captured with the differences
re-derived, or the gate retired honestly instead of kept as decoration. A second
test refuses an exemption naming a field no league publishes any more, since a
stale entry makes the list look larger than the surface it covers and quietly
breaks the measurement.

The module is relabelled so no one mistakes it for a publishing path. Nothing
should ever be written against those shapes again.

## D27 — A watchdog inside the thing it watches reports nothing.

*Since then the timer also starts the refresh, so GitHub's scheduler no longer does. The timer checks that the refresh ran; the capture dead-man's switch (D23) runs inside the refresh.*

GitHub's scheduled trigger skipped the daily refresh entirely on 29 and 31
August. Not delayed, not failed — no run at all. The consequence on the 31st: two
Liga MX matches finished overnight and stayed listed as upcoming fixtures, their
results and xG unfetched, the model unrefitted, for eight hours.

**Nothing reported it, and the reason is that both alarms were in the wrong
place.** D20 put a failure alert in the refresh's last step, and D23 put the
capture dead-man's switch there too, on the reasoning that a daily job is the
right cadence for a daily check. Both are steps inside `refresh.yml`. A workflow
that never starts runs none of its steps, so a missing run and a healthy morning
produce exactly the same evidence: no red run to notice, no message, and a board
that looks fine because it is faithfully serving yesterday.

The capture dead-man's switch had the same blind spot for the same reason, and
would have missed a capture outage on any day the refresh did not run.

**Moved to the capture timer**, which is a Cloudflare cron — the one trigger in
this pipeline that has never missed, and the documented reason that timer exists
at all rather than using GitHub's scheduler. It checks once a day, two hours
after the refresh's own cron so a late run is not called a missing one, and it
asks the Actions API directly when `refresh.yml` last succeeded.

**It declines to alert when it cannot tell.** If the API call fails, the answer is
"unknown", not "overdue" — a watchdog that cries wolf on its own blind spot gets
muted, and a muted watchdog is worse than none.

**The general rule this cost twice to learn:** a check on a scheduled job cannot
live in that job. It has to be reachable when the thing it watches is not running
at all, which is the only failure mode where it matters.

## D28 — The clock at execution time is not the clock at dispatch time.

D24 paced each book by `minutes-since-midnight % poll_interval == 0`, reading the
clock inside the capture. The clock inside the capture is not when the tick fired.
The workflow has to be queued, a runner started and dependencies installed, which
lands the check 60 to 90 seconds late — a tick dispatched at :40 evaluates at :41,
`41 % 10` is never zero, and every provider is declined.

**Opening-line capture stopped completely for twenty-two hours and every run
reported success.** That is the part worth keeping: a tick that declines to spend
produces exactly the same log and the same green tick as a tick with nothing
pending. The stats line even reads `pending: 0`, because the pending set is
computed after the due check and is never reached. Nothing distinguished "paced
off" from "nothing to do", so nothing could have alerted.

Measured cost: zero Chinese Super League opens and zero Liga MX opens taken
automatically in that window; the three Liga MX rows that exist came from two
manual runs made for an unrelated reason. Opening lines are not recoverable and
no provider sells them retroactively, so whatever opened in those hours is gone.

**The fix is to ask which tick this run belongs to**, by snapping the clock back
to the timer's five-minute grid before the modulus. That was always the intended
question; reading the raw clock was a way of asking it that happens to be wrong by
one runner startup. It tolerates any lag shorter than a tick, and a longer one
costs a single skipped slot rather than silence.

**Three guards, because this failed silently:** the grid constant is asserted
against the Worker's actual cron, so the two cannot drift apart; the due
resolution is logged with the slot it picked, so a future instance of this is
visible in one line; and the pacing is tested at six realistic startup lags rather
than at the instant of the tick, which is the only condition it was ever checked
under before.

**The wider lesson, which cost the second twenty-two hours today.** Every one of
these — the swallowed provider outage, the workflow that reported success on zero
fetches, the schedule that never fired, and now this — is the same shape: a
component that declines to act looks identical to a component with nothing to do.
The distinction has to be made explicit at the point where it is known, or it
cannot be recovered downstream.

## D29 — A whole league falling back to raw is not the fallback working.

`signals.debias.apply` returns the raw grid when a fixture has no anchor price,
and its docstring calls that fallback silent by design: no anchor book has opened
that match yet, which is the normal early state of a round, and the `method` label
on each signal records which path ran. That reasoning is right per fixture and
wrong per league.

The Chinese Super League is configured for `market_anchor` and published raw
probabilities for three days. Its last Pinnacle opening line was 23 August, taken
by the pre-merge pipeline; none of the 41 September fixtures had one, because the
anchor poll was refused by its own quota floor — 49 requests against a floor of
50. Every individual fallback was legitimate. The aggregate was a league running
uncalibrated under a config that said otherwise, and the only thing that surfaced
it was reading the config and the output side by side by hand.

**The correction is much larger than the plan assumed.** The plan estimated a
market-anchored draw moves EV by roughly 1.3 percentage points and reasoned that
this was negligible against a 20-point threshold. Measured across six fixtures it
is 2.3 to 6.4 points, in the same direction every time: the model under-prices the
draw, the anchor raises it, home and away surrender mass proportionally, and every
EV falls. A fixture at 21% raw lands near 15% anchored. That is the difference
between a signal and a false one, and the estimate that dismissed it was wrong by
a factor of two to five.

Nothing was lost this time — CSL fired exactly one signal in the raw window and it
survives the correction, 25.5% to 22.3% — but that is luck, not margin.

**The check is on the published share, not on any single row**, because the
distinction that matters is exactly the one a per-row check cannot see. It is
deliberately forgiving at half the fixtures: early in a round most legitimately
have no anchor, and an alarm that fires on a normal Monday gets muted. A league
configured `debias: none` is not judged at all, and neither is a league between
rounds — dividing by zero would make the check itself the failure.

## D30 — Liga MX anchors the draw too, and the correction runs both ways.

*Superseded in part: Liga MX no longer bets the draw (D34), and the anchor is pooled with all three outcomes (D40).*

The league's config had carried its own precondition since the merge: "Reference
for now, anchor later… this league has zero Pinnacle opens captured, so there is
nothing to anchor to until polling accumulates them." It now has an opening line
for every priced fixture, so the anchor is on, and Pinnacle's role moves from
`reference` to `anchor` because the schema requires it — role decides only what is
bettable, and an anchor is never bet.

**This matters more here than in the other league, because this one bets the
draw.** `allow_draw` is true for Liga MX and false for the Chinese Super League,
so the outcome the model prices worst is the one Liga MX will actually take a
position on, and the anchor is the correction for exactly that.

| | before | after |
|---|---|---|
| firing signals | 5 | 4 |
| UNAM Pumas v Leon | +12.7% | **+7.3%**, below the 10 bar |
| Atlas v Atlante | +25.9% | +21.3% |
| Atletico San Luis v Guadalajara | +37.7% | **+40.3%** |
| Cruz Azul v Santos Laguna, draw | −17.1% | **+0.2%** |

**Correcting an earlier claim.** D29 recorded the correction as "downward every
time", measured on six Chinese Super League fixtures. That is a property of those
six, not of the method. Here it moves both ways, because the model's draw estimate
sits on either side of the market's: where the model over-prices the draw the
anchor lowers it and hands mass back to home and away, raising their EV. The
Cruz Azul draw moved seventeen points, from a raw estimate of 0.159 against the
market's 0.193 — the largest single error the anchor has caught, and on the side
this league bets.

**A signal was dropped, and that is the point rather than a cost.** UNAM Pumas was
firing on an under-priced draw. It is exactly the false positive the estimate in
the plan — 1.3 points, negligible against the bar — said would not happen.

**Gate G3 still passes, and not because it was updated.** The frozen Liga MX
baseline was captured when this league had no Pinnacle opens at all, so the replay
finds no anchor, falls back to raw as it always did, and reproduces the old output
exactly. The gate is unaffected because the change cannot reach the inputs it
replays. That is luck rather than design, and the next behaviour change will not
have it.


## D31 — Liga MX's threshold is validated on closing-line value, not on profit.

*Superseded: this evidence is Betano's, on the uncalibrated rule. The league is unvalidated and paused (D35, D52, D57).*

The league shipped `validated: false` with a caveat naming two blockers. Both were
downstream: the board hardcoded CSL's 0.20 bar, so a Liga MX signal between its own
0.10 threshold and 0.20 was painted as a thin edge the producer had in fact
backtested and fired on; and the opener proof the contract carries on every quote
was never displayed, so "opening price" appeared beside prices that had not earned
the name. Both are fixed and deployed, so the flag is flipped.

**The threshold was re-measured rather than taken on trust.** Walk-forward over the
464 Betano openers in the match table, refitting per matchday so nothing is scored
on data it trained on, the EV >= 10% rule fired 177 bets between 2024-03 and
2026-08 at mean odds 4.09 and a 33.9% strike rate.

| | |
|---|---|
| CLV against Pinnacle's no-vig close (n=114) | **+0.0730**, 95% CI [+0.0329, +0.1128] |
| flat-stake P&L | +30.27 units over 177 bets, ROI +17.1% |
| per-bet P&L | +0.171, 95% CI [-0.096, +0.463] |

**The CLV interval is the result; the P&L interval is not.** At mean odds above 4
a 177-bet sample cannot separate a 17% ROI from zero, and quoting the ROI as the
finding would be reading noise. Beating the close by 7.3 points of expected value,
with the interval clear of zero and positive in four of five seasons, is the part
that survives.

**What this does not establish.** It measures the *uncalibrated* rule. The strategy
that runs today anchors the model on Pinnacle's opening price, and the history has
33 of those against 464 Betano openers -- 21 fixtures carry both, which is no
sample at all. So the selection measured here is not quite the selection made
today. Calibration is a measured improvement to the probabilities (D29, and the
CSL walk-forward: log loss -0.008, 95% CI [-0.015, -0.001]), so the live rule
should select at least as well -- but "should" is an inference, and it changes
*which* bets fire, not just how confident they are.

Closing that gap needs Pinnacle openers to accumulate under the capture the anchor
work put in place. It is a reason to keep measuring, not a reason to withhold the
flag: the threshold has real evidence behind it and the board can now show it
honestly, which is exactly what the caveat asked for.


## D32 — The de-vig is the logarithmic function, not a proportional shave.

`ev.devig` normalised the inverse prices: every leg divided by the same total, so
the book's margin came off each one as a flat fraction. It is now the
**logarithmic function** method — the margin is modelled as a power applied to the
fair probability, `q_i = p_i ** (1/k)`, and the fair grid is recovered as

    p_i = q_i ** k,   for the single k with sum(q_i ** k) = 1

found by bisection. `k` is unique because every implied probability sits in
`(0, 1)`, which makes the sum strictly decreasing in `k`. A margin-free triple
solves to `k = 1` and comes back untouched, the same fixed point proportional had.

**Why it is a different answer and not a tidier one.** Proportional assumes the
book charges the same percentage on the favourite and the 12/1 shot. It does not:
margin is loaded onto the longshot, and the logarithmic function reproduces that
shape by shaving each leg in proportion to its own log-probability rather than by
a constant factor. On a real anchor triple (2.10 / 3.30 / 3.40) the two disagree
by 0.8 points on the favourite and 0.4 on the draw — and the draw is the entire output of `debias.apply`.

**Measured across the current board**, 15 anchored fixtures in the two leagues:

| | |
|---|---|
| anchored draw, change vs proportional | **−0.51 pts median**, range −0.20 to −1.07 |
| direction | down on every one of the 15 |
| EV on the judged side | **+0.35 to +0.95 pts**, up on all 5 |
| firing signals | 4 before, 4 after — no row changed state |

The direction is not a coincidence of these fifteen. Legs above a crossover
implied probability gain against proportional and legs below it lose, and in all
327 Pinnacle triples in the capture history the draw is never the shortest of the
three prices — 167 times the longest, 160 times the middle — so it always sits on
the losing side of that crossover. The de-vigged draw comes out lower on every one
of the 327. The freed mass goes to home and away pro rata, which is why EV moves
up on the bet side.

**It is engine-wide and not a league setting.** Two leagues devigging differently
would make their EV thresholds incomparable, and the whole point of a threshold is
that it is a backtest result carried across fixtures. `signals.debias` has no
knob for this, deliberately.

**What this costs, stated rather than buried.** The thresholds are backtest
results measured under the old devig — including D31's CLV of +0.0730 against
"Pinnacle's no-vig close", where the close was devigged proportionally. By the
rule this repo runs on, calibrating differently makes the validating evidence a
measurement of something adjacent rather than of what ships. The change is smaller
than the anchor correction itself (D30 moved EV by up to 17 points; this moves it
by under one) and it did not move a single row across a bar, so nothing is being
bet today that was not being bet yesterday. But the honest statement is that the
CLV interval now describes a devig the engine no longer uses, and re-running that
walk-forward under the logarithmic function is outstanding work, not a formality
already done.

**Re-run, 2026-09-25.** `scripts/walkforward.py ligamx` refits the production
recipe before every match date from 2024-01. It replays the rule as it stood:
EV >= 10% on the best Betano or Duel opener, draws allowed, the evidence gate
applied, and the anchor wherever a Pinnacle opener exists. Every bet is scored
against Pinnacle's close under the logarithmic devig.

| | bets | CLV |
|---|---|---|
| all | 145 | **+0.0473**, 95% CI [+0.0120, +0.0835] |
| Clausura 2024 | 52 | +0.0378 |
| Apertura 2024 | 33 | +0.0666 |
| Apertura 2025 | 37 | +0.0845 |
| Clausura 2026 | 7 | +0.0760 |
| Apertura 2026 | 16 | **-0.0601**, [-0.1027, -0.0152] |

The finding survives: the interval is clear of zero, and four of the five
tournaments that fired are positive. The devig accounts for under a point of
the gap from D31's +0.0730; on the same bets the proportional close gives about
0.8 points more. The rest is sample. This replay adds the Apertura 2026 closes
that the reducer had been failing to join, and applies the evidence gate that
D31's did not.

**The current tournament is the exception, and the live bets agree with it.**
Since 09-01 the engine has fired 12 Liga MX bets and 8 have a close. They
average **-7.6% CLV**, and 1 of 8 is positive. All 12 were on Duel, while the
evidence above is almost entirely Betano openers: the match table holds 42
played fixtures with a Duel opener against 464 with Betano. So the live rule is
betting a book the
threshold was never measured on. That is recorded here, not acted on, and it
is the next thing to measure.

Draws were 1 of the 145 bets, which is why D34 turns them off.


## D33 — The anchor gate can be opened by hand, once, in writing, for one price.

`_anchor_admission` is the strictest gate in the tool and D29 says why: the
evidence establishing +CLV on the soft books was gathered on true opening prices,
so calibrating on anything else publishes an untested variant under a config that
claims otherwise. Until now the gate had no override at all, which was the right
place to start — a gate with an escape hatch built before anyone needs one gets
used before anyone needs one.

**What made one necessary.** On 2026-09-13 Pinnacle's opening price for
Monterrey v Cruz Azul was captured with the weak `window` proof. Not because the
price was doubtful:

| | |
|---|---|
| confirmed unpriced | 2026-09-12T19:01:57Z |
| captured | 2026-09-13T07:01:54Z, **12.0h blind** |
| lead time | 162.0h — 6.75 days before kickoff |
| Pinnacle's own publication window | median 6.1 days, hard max 7.0 |

The price sits inside the window in which Pinnacle demonstrably opens, and we
have a confirmed sighting of the book unpriced twelve hours earlier. What is
missing is not evidence about the price, it is our own observation: no capture of
any kind was committed on either league between 2026-09-12T19:02Z and
2026-09-13T06:19Z. The cause is no longer recoverable — by the time it was
investigated on 09-18, Actions log retention had passed.

That distinction is the whole basis for the exemption, and it is the one the
`max_gap` test cannot make. The test asks "was anyone watching", which is exactly
right as a default, because the usual reason for a gap is that the book was
already quoting. Here the gap has an identified shape and the fixture has a
sighting of its own.

**An exemption is pinned to a capture, not granted to a fixture.** Every field —
`captured_at`, all three prices — is checked against what the reducer produces. A
repaired row, an earlier price found, a rescheduled fixture: any of them detaches
the pin and the fixture returns to `unanchored` rather than extending the
exemption to a price nobody looked at. A test reduces the real history and fails
if the pin has detached, because a pin that has quietly come loose is doing
nothing and looks identical to one that is working.

It relaxes `observed` to `window`. It does not relax it to nothing: an anchor
with no proof at all may have been quoting before anyone ever looked, which is
the case no reasoning after the fact can settle.

**What it buys, stated plainly: not a bet.** Anchored, the fixture's best side
goes from +2.5% to **−0.3%** and fires nothing. Nothing was recovered and nothing
is now being bet that was not being bet before. What changes is that four of nine
published rows were carrying probabilities the league's own config says are not
the ones to judge with, and now five of nine are not — which is also what stops
D29's alert, at 56% against its 50% bar. Silencing an alert is a bad reason to
open a gate, so it is worth being explicit that the alert moving is a consequence
here and not the motive: the motive is that the probabilities on that row were
wrong in a direction we can measure, by 2.8 points on the judged side.

**The published payload now says which case a row is.** `model.anchor_proof`
carries `observed`, `exempt`, `legacy` or null beside `model.method`. `method`
says the correction ran; this says what it was allowed to run on. A board that
cannot tell an exempted anchor from a proven one is D29's failure in miniature,
and the run log says it too — at WARNING, because a gate a human can open by hand
stops being a deliberate act the moment nobody reads the line.

**The four fixtures this does not cover.** Puebla v Atlante, Atletico San Luis v
Necaxa, Toluca v Santos Laguna and Queretaro v Leon have no Pinnacle opener at
all: the Liga MX account fell under its floor at 2026-09-14T17:01Z and every
anchor poll was refused for four days. There is nothing to exempt. An opening
line not taken is gone, and no provider sells it back.


## D34 — CSL's time decay is 0.004. Liga MX's settings were trialled and left. Liga MX stops betting the draw.

*Liga MX's blend moved to 0.5 later, in D41. The rest stands.*

**Decided 2026-09-25.** Every number below comes from `scripts/walkforward.py`,
which refits the production recipe before every match date and replays the
signal rule on the historical openers. Each change was chosen on an earlier
period and judged on a later one; a setting picked and scored on the same data
proves nothing.

**CSL: `xi` 0.001 -> 0.004.** At 0.001 the decay has a half-life of 693 days,
so last season weighs almost as much as last week. Chosen on 2024 alone, faster
decay predicted Pinnacle's close better, all the way to the edge of the grid.
Held out on 2025-26:

| `xi` | cross-entropy vs close | log loss | bets | CLV at EV > 0.20 |
|---|---|---|---|---|
| 0.001 | 0.5957 | 0.9876 | 72 | +0.1065 [+0.0412, +0.1756] |
| **0.004** | **0.5927** | 0.9882 | 65 | **+0.1427** [+0.0726, +0.2121] |
| 0.008 | 0.5927 | 0.9925 | 76 | +0.1343 [+0.0680, +0.1991] |

Cross-entropy is on the home share, the only part the model still sets once the
anchor has fixed the draw. 0.004 is taken over 0.008 for three reasons:

- The two predict the close equally well.
- 0.008's log loss on results is worse.
- At 0.008 the current clubs' ratings would rest on a median of 14 weighted
  matches.

The log-loss move at 0.004 is +0.0006, well inside noise, which is why D31's
rule is followed: judged on the close, not on the result. Over the whole sample
the rule goes from +0.0898 on 123 bets to +0.1370 on 104. The EV threshold
stays at 0.20: CLV at 0.20 improved without moving it, so no new bar is needed.

**What it changes elsewhere.** A club's weighted evidence roughly halves: the
median for the current field falls from 41 to 23. CSL has no
`min_team_evidence` today, but any future one must be set on this scale.

G1 used to fit with the live league config, so changing `xi` would have failed
the frozen-baseline gate for a reason unrelated to the fitter. G1 now pins the
pre-merge `xi` and window itself. It still asks only whether the fitter
reproduces the frozen output; the golden files are untouched.

No CSL fixture was priced when this landed, so no published signal moved. The
daily refresh refits under the new decay, and the round of 2026-10-09 is the
first priced by it. `model_version` is v2.9.

**Liga MX: trialled, not changed.** The full-sample search suggested
`xi` 0.004, blend 0.5 and shrinkage off, at +0.0769 CLV on 130 bets against
+0.0469 on 144. It did not survive holding out 2026:

| from 2026-01 | cross-entropy vs close | log loss | bets | CLV at EV > 0.10 |
|---|---|---|---|---|
| unchanged | 0.6147 | 1.0381 | 23 | -0.0187 |
| blend 0.5 | 0.6120 | 1.0338 | 16 | -0.0463 |
| `xi` 0.003, blend 0.5 | 0.6115 | 1.0340 | 20 | -0.0582 |
| `xi` 0.004, blend 0.5, no shrinkage | 0.6096 | 1.0413 | 15 | -0.0432 |

Every candidate predicts the close better, but none selects better bets, and
selection is the job. Dropping shrinkage loses the most on results, because it
is what holds a thin club like Atlante near the mean. The settings stay as
they are. Revisit once Apertura 2026 has played out: its closes are back in the
table now that the reducer joins them.

**Liga MX stops betting the draw.** D30 anchored the draw because this league
bet it. But the anchor makes the model's draw *be* Pinnacle's no-vig opening
draw, so a draw signal is only a soft book's draw against Pinnacle's. The bet
the threshold was validated on held that once in 145 (D32's re-run), and none
of the 12 bets fired since 09-01 was a draw. That makes an anchored draw
exactly what CLAUDE.md calls an untested variant, so `allow_draw` is off until
anchored draw quotes have CLV evidence of their own. Nothing is withdrawn by
it. The anchor stays on: it still corrects the home and away probabilities, and
the draw EV stays visible on every quote.


## D35 — Liga MX is paused until Duel has evidence of its own.

*Still paused, but the condition for unpausing is replaced: D52 found 50 bets at 0.10 out of reach and registered a forward test instead.*

**Decided 2026-09-26.** Betano stopped answering on 2026-08-13 and was dropped
from polling, so Duel is the only book this league can bet. The evidence behind
the 0.10 threshold is Betano's. Replayed per book with
`scripts/walkforward.py ligamx --book <key>`:

| book | bets | CLV |
|---|---|---|
| Betano, 2024-01 to 2026-08 | 131 | **+0.0547** [+0.0166, +0.0923] |
| Duel, 2026-08 to 2026-09 | 15 | **-0.0206** [-0.0745, +0.0452] |

**The live bets agree.** Of the 12 fired since 09-01, all on Duel, 9 now have a
close. The 8 with a captured close average -7.6% CLV, and 2 of the 9 are
positive.

The model is also weaker this tournament: Apertura 2026's result log loss is
1.076, the worst on record. With Betano placing only 3 bets in Apertura 2026,
the book and the tournament cannot be fully separated. Both point the same way.

**Sixteen of those closes were entered by hand** on 2026-09-26, and they carry
a median margin of 5.8%. The captured Pinnacle closes sit at 3.5% (90th
percentile 3.8%), so some of these are probably not Pinnacle closes, or not
closing prices. Necaxa v Atlante's close is identical to Leon v Atlas's
opener.

Blanking the 16 moves only the Duel figure, to -0.0452 on 14 bets. The live
average, -3.3% with them, rests on one hand-entered close: Cruz Azul v Club
America at +31%. The decision does not turn on them either way.

**What pausing means.** A new switch, `signals.paused`. The engine still
prices every fixture and still runs every gate, but where it would have fired
it publishes `paused`: the pick and EV are kept, with no `bet` and no book.

The check is deliberately last. That way a paused row is exactly a would-be
bet, which is the record Duel will be judged on. An unanchored edge still says
`unanchored`, so the anchor rescue, and with it the capture, is unchanged.

Because the engine decides it, both consumers follow on their own:
- the tracker's feed lists only `bet` rows, and Liga MX leaves it;
- its matches view lists every fixture, and Liga MX stays in it with its model
  probabilities and quotes.

That is CLAUDE.md's rule that the board and Telegram agree because the engine
decides once. No filter was added downstream.

- **Telegram off**, so the two live signals are withdrawn without a message.
- **`publish.validated` false**, with a caveat, so the board says why the
  league is there but not bettable.
- **Captures unchanged.**

**Unpause** when `scripts/walkforward.py ligamx --book duel` shows about 50 bets
with a CLV interval clear of zero, or when a book the threshold was validated on
answers again. Then set `paused` false, `validated` true and Telegram back on,
all together.

## D36 — SofaScore is read from www, not the api host.

The 2026-09-30 refresh failed both fetches:

```
ERROR   ligamx fixtures failed: SofaScore GET /unique-tournament/11621/seasons failed:
        ... returned HTTP 403 after 4 attempt(s)
ERROR   csl xg failed: SofaScore GET /unique-tournament/649/seasons failed: ...
```

This time it was not the proxy. G0, re-run an hour later, drew a Comcast
residential exit and got 403 on 16 of 16 requests. The same call from a home
connection got the same answer. The refusal comes from SofaScore's own Varnish
edge, which labels it `"reason": "challenge"` or `"Forbidden"` depending on
which browser is impersonated, so no retry or exit IP gets past it.

The same paths under `https://www.sofascore.com/api/v1`, which the website
itself calls, return 200. The provider, run unchanged against that host,
resolved seasons, paged fixtures and returned xG for both leagues. Necaxa v
Atlante came back at (2.33, 0.71), the figure already in `matches.csv`, so this
is the same data behind a different host, not a different feed.

**The proxy stays, and it is still needed.** G0 run on the fix branch against
www passed 4 of 4 through a residential exit, one request each, while its
no-proxy control was refused 16 of 16 from an Azure IP. The host changed; the
rule that the egress must be residential did not.

**If www starts refusing too,** the next thing to check is whether the website
still loads its data from `/api/v1` at all. A host swap works only while that
path is public, and SofaScore moving the api host behind a challenge suggests
it is working toward closing it.


## D37 — After each round, a report of which games have a closing line.

Seven of Liga MX matchday 10's nine Pinnacle closes, 2026-09-26..28, were never
taken. The Liga MX Odds API account had 4 requests left against a close floor of
5: 6e16ce40 had moved the league back onto it believing it reset on 09-24, and it
had not. Every close tick in the round found its fixture, refused to spend,
logged a WARNING and exited green. The dead-man's switch (D23) watches whether
runs succeed, and they all did. Nobody knew until a human read the history four
days later.

**So the outcome is reported, not the runs.** `betmodel <league> close-report`
runs on every capture tick and, once every game of a round has been played --
two hours after the last kickoff -- sends one Telegram message listing each game
as ✅ captured, ⚠️ early (taken more than `target_minutes` out, CLV still
computable) or ❌ missing (no CLV). When something is missing, it adds the close
account's balance from the free `/sports` probe, which is what would have named
the cause on 2026-09-28.

**One message per round, and only after it ends.** Asked for that way. A miss is
final at kickoff, so the report could go earlier; the cost of waiting is that a
fixable cause, like an exhausted account, can take the rest of the round with it
before anyone hears. A postponed game more than four days out does not hold the
round open: the report counts it as still to play, and it is reported on its own
as the round's 补赛 once played.

**"Captured" is the rule CLV uses**, mirrored from `reduce`: the latest close from
the finalisation book, taken 0 to 6 hours before kickoff. A report that called a
close captured when the CLV figure could not use it would be worse than none.

**Not gated on `notify.telegram`.** Liga MX turned that off when it paused, and
its closes are the record D35 decides the unpause on.

**Sent once.** `data/<league>/close_report.csv` records each game reported,
written only after Telegram accepts the message and committed by the tick. It is
append-only and merges through the union driver like the capture histories.


## D38 — CSL corrects each club by its gap to the market, and pools all three outcomes with the opener.

**Decided 2026-10-12.** CSL only; Liga MX is untouched and both features default
off.

**What the live season showed.** The eight bets fired since July averaged
**−11.9% CLV** on the six with a close, and the higher the EV the worse the CLV
(correlation −0.75). Almost all of that EV was the model disagreeing with
Pinnacle's opener: the soft-book opener sat at or below Pinnacle's no-vig price
on every one. The disagreement was not random. It belonged to particular clubs
and lasted whole seasons: the model rated Qingdao Hainiu, Tianjin and Qingdao
West Coast above the market in both halves of 2026 and Shanghai Port below it.
Club-level gaps correlated +0.52 from the first half to the second, and in the
second half the market moved further from the model's view of a club by the
close, not toward it (−0.5). The close is the right yardstick here: on results
the model carries nothing beyond it (logistic coefficient −0.12 ± 0.21).

Two things were ruled out first. Tuning `xi`, the blend or shrinkage cannot fix
it: across 27 combinations every one leaves the model's information beyond the
opener negative in 2026H2. And the manual openers the backtests rest on are
sound: an overlap test of 41 fixtures from the same source against the live
captures agreed (`research/overlap_test/`).

**Two changes.**

1. **`model.team_offset`.** Each match the model priced in the last 18 months
   leaves a residual, `logit(close home share) − logit(model home share)`. The
   model is the one *at the time* (a walk-forward refit), and the close is
   Pinnacle's, no-vig. A weighted ridge regression reads the residuals as
   `kappa + delta_home − delta_away`, with weights `exp(−0.008 · age)` and
   penalty 4. The model's home/away split is shifted by that amount; its draw
   is not touched. `models/team_offset.py`; written to `team_offsets.csv`.
2. **`signals.debias.pool_weight: 0.38`.** The opener no longer replaces only
   the draw. All three outcomes are pooled,
   `p ∝ model^0.38 · opener^0.62`. Replacing the draw alone had left the
   home/away split entirely to the model, which is where its error was.

**How it was chosen, and judged.** The plan and its pass criteria were written
before the test set was looked at (`research/model_calibration/PLAN.md`). Every
choice was made on 2024–25 (474 fixtures); 2026 (178) was used once. The
primary metric is three-way cross-entropy against Pinnacle's no-vig close.
Differences are against the previous calibration, with paired bootstrap 95% CIs.

| | 2026 hold-out | 2026H1 | 2026H2 | 2024–25 (chosen on) |
|---|---|---|---|---|
| team offset only | −0.0037 [−0.0058, −0.0017] | −0.0041 | −0.0028 | −0.0031 |
| pool, draw kept anchored (HA) + offset | −0.0064 [−0.0107, −0.0027] | −0.0067 | −0.0055 | −0.0056 |
| **pool, all three (HDA) + offset** | **−0.0065 [−0.0107, −0.0030]** | −0.0069 | −0.0057 | −0.0056 |
| opener alone, for reference | −0.0043 [−0.0100, +0.0008] | −0.0037 | −0.0060 | −0.0039 |

Log loss on results moves the same way (−0.0070) and its CI includes zero, as it
should at this sample size.

Checks against overfitting, all passed:

- **Placebo.** Shuffling the club labels before fitting, 20 times, made the
  hold-out *worse* on average (+0.0031). The best of the 20 was still worse
  (+0.0012). So the gain is information about the clubs, not generic
  shrinkage.
- **Neighbours.** Eight neighbouring `(xi, lam)` settings all improve the
  hold-out (−0.0021 to −0.0037), in step with how they did on 2024–25.
- **Weight.** Fitted on 2024 alone `w` is 0.27; fitted on 2025 alone it is 0.54.
  Those are not close. But the hold-out barely cares: −0.0063 / −0.0065 /
  −0.0062 at 0.27 / 0.38 / 0.54.
- **Production equals research.** `scripts/walkforward.py` and the engine's
  `debias.apply` reproduce the research probabilities to 4e-16.

**HA versus HDA could not be told apart.** HA minus HDA on the hold-out:
+0.00017 [−0.00028, +0.00071]. By the plan's rule the training metric decides,
and it favoured HDA by a hair. HDA was also fractionally ahead on every split.
So the draw is pooled rather than kept anchored, but that choice is the weakest
part of this decision.

**What it does to the bets.** The calibrated EV is much smaller, so far fewer
fixtures clear 0.20:

| at `ev_min` 0.20 | before | after |
|---|---|---|
| 2024–25 replay | 73 bets, CLV +16.9% | 31 bets, +25.8% |
| 2026 replay | 32 bets, +5.3% | 5 bets, +17.4% |

Of the six 2026 live bets with a close, none fires under the new calibration.
That skips five that lost on the close and one that gained (+16.4%).

**What this does not establish.**

- **No CLV evidence.** Five hold-out bets is no evidence of CLV, and none is
  claimed: the claim is better probabilities.
- **The threshold has not been re-validated.** 0.20 was validated under the old
  calibration. By this repo's own rule (CLAUDE.md, "Why an EV threshold"), the
  calibration changed, so the threshold now rests on evidence for something
  adjacent. It is kept because the descriptive CLV did not get worse at it, not
  because it was re-derived.
- **The pooled forecast still does not beat the opener alone in 2026H2**
  (−0.0057 against −0.0060). In the current market the model adds little, and
  the change mostly makes it say so by staying quiet.

**Threshold re-validated, 2026-10-12: 0.20 is kept, and it is not validated
either.** The procedure was the same as above: the plan was written first, the
choice made on 2024–25, and 2026 used once (`research/threshold/PLAN.md`). The
objective was total CLV at flat stakes, among thresholds whose mean-CLV CI
clears zero.

Under the new calibration EV now ranks CLV. On 2024–25 the CLV-on-EV slope is
+0.77 [+0.45, +1.17]. On 2026 the point estimate is still positive, +0.60
[−0.38, +0.88], but the CI includes zero. Under the old calibration the
relation ran the other way.

On 2024–25, total CLV is a plateau from 0.025 to 0.075: 17.6, 17.5, 17.6 units
against 8.0 at 0.20. The arg-max, 0.025, is not stable:

- 2024 alone picks 0.075 and 2025 alone picks 0.025;
- across 500 bootstrap resamples the picks split 33% / 21% / 33% over 0.025 /
  0.05 / 0.075, and 0.20 is never picked.

By the plan an unstable choice keeps the existing value, so `ev_min` stays
0.20.

On 2026 no two thresholds can be told apart:

| | bets | mean CLV | total |
|---|---|---|---|
| 0.025 | 88 | +1.6% | +1.39 |
| 0.075 | 39 | +3.2% | +1.24 |
| 0.20 | 5 | +17.4% | +0.87 |

Every one of these intervals spans zero. The fall in mean CLV from 2024–25 to
2026 is the market change this entry starts from. That is a reason to doubt
that the training plateau carries over, not to lower the bar on it.

**EV inflation, tested 2026-10-12 (`research/ev_correction/`).** The suspicion
was that a flat EV bar lands on overrated underdogs. Under the old calibration
that was true, for two reasons.

The first is structural. Reaching EV 0.20 needs a logit disagreement with the
opener of +0.28 on a 15% side but +0.90 on a 65% side, and the model's logit
error is roughly the same size at every price (sd 0.34–0.43). So noise clears
the bar most easily on underdogs.

The second is a bias. Before any selection, sides above 4.0 carried +0.06 to
+0.09 of EV against the close. Once selected, underdogs were inflated about
three times as much as favourites (+0.22 against +0.07 at EV > 0.05).

Under this calibration the bias before selection is at most 0.015 in every
odds band, and selected underdogs and favourites are inflated alike. The
pre-registered extra correction did not pass:

- the rule was "bet only where EV is positive with 84% posterior probability",
  its uncertainty taken from the model's own logit error;
- at equal bet counts it cut the underdog share sharply (35% to 13% on
  2024–25) but did not raise CLV;
- so EV ranking is kept.

What is left is a common inflation of about 0.10 on 2026's selected bets. It
falls on both sides alike, which is what a pool weight fitted on 2024–25 would
leave behind in a market where the model now adds little.

**The uncertainty rule failed validation, 2026-10-12, and is not adopted
(`research/uncertainty_rule/`).** The rule bets when EV ≥ 1 × SD(EV). Its
uncertainty model holds: on held-out seasons the standardised error has sd 0.94
to 1.11, about 1.0 in every odds band, and 72% coverage at one sd.

It fails on two counts. First, non-inferiority at the selectivity actually
bet: 36 bets over three seasons, CLV −2.7 points against EV > 0.20, CI
[−10.3, +4.5]. The CI cannot rule out a 5-point loss. Second, composition: it
over-corrects to 14% underdogs against a 46% base, with 11 favourites under
1.8 picked to EV > 0.20's 2.

Pooled over the three seasons, EV > 0.20 under this calibration picks 42%
underdogs, near the base. The 80% in 2026 is four bets out of five.

## D39 — Liga MX's anchor window is 11 days, because Pinnacle publishes by round.

*Superseded: the window is 21 days since D61, and the anchor reads PinnAPI since D49. That Pinnacle publishes by round still holds.*

On 2026-10-10 the de-bias check reported Liga MX at 0 of 7 published signals
anchored. Every one of the seven had a Pinnacle opening price on file. Every one
carried the weak `window` proof, and the anchor gate refuses that after
`ANCHOR_PROOF_CUTOVER`, so all seven published `unanchored` on raw probabilities.

| fixture | kickoff (UTC) | Pinnacle open captured | lead |
|---|---|---|---|
| FC Juarez v Tijuana | 10-10 23:00 | 10-03 00:01 | 7.96d |
| Queretaro v Atlante | 10-10 23:00 | 10-03 00:01 | 7.96d |
| Atlas v Guadalajara | 10-11 01:00 | 10-03 02:01 | 7.96d |
| Club America v Monterrey | 10-11 03:10 | 10-03 04:01 | 7.96d |
| Atletico San Luis v Santos Laguna | 10-11 23:00 | 10-04 00:01 | 7.96d |
| Pachuca v Necaxa | 10-11 23:10 | 10-04 00:01 | 7.97d |
| UNAM Pumas v Cruz Azul | 10-12 01:15 | 10-04 02:01 | 7.96d |

A lead of 7.96 days on every row is the signature of the window's edge, not of
Pinnacle. Each fixture became pending when its kickoff came inside 8 days, the
next two-hourly poll found it already priced, and there was no unpriced sighting
before it for `opener_proof` to use. The round's one `observed` anchor dates the
publication: Puebla v Leon, the first match, was seen unpriced at 10-02T02:01Z
and priced at 04:01Z. Tigres v Toluca crossed the edge at 03:00 and was priced at
the 04:01 poll too. So the whole round went up at once, about 7.9 days before its
first match and 9.9 before its last.

**The 7.0-day ceiling was right about what it measured, and it measured the wrong
thing.** It came from 75 captures in back-to-back rounds, where Pinnacle posts the
next round while the current one is still being played. Round 11 followed the
international break (round 10 ended 09-28), so there was no round in play to wait
for. The ceiling describes when a fixture gets *its* price in a normal week. The
window has to cover when the *round* gets its price, and a round spans about two
days.

**11 = the round's 7.9-day lead + a ~2-day span + a day of margin.** Replaying
round 11, the 02:00 tick then sees all seven fixtures unpriced and the 04:00 tick
banks every one as `observed`. A test pins exactly that against the real config,
and under the old 8 it returns Puebla v Leon alone, which is what happened.

**No higher spend ceiling.** The anchor is billed per tick, not per fixture, and
the two-hourly budget (12 a day, ~360 a month, plus ~96 closes) already assumed
every tick spends, because in season the 8-day pending set was never empty
(measured 09-04..09-14). A wider window adds only the ticks during a break, the
same days on which the 8-day window was blind.

**The seven are not rescued, and should not be.** Nobody saw those listings
unpriced, so nothing proves the price held is the first one Pinnacle posted. That
is the case the gate exists for. Liga MX is paused anyway (D35), so no bet was
withheld. What was lost is calibrated records for the round.

**CSL keeps 8.** It shows none of this signature: its two `window` anchors since
the cutover were captured at 4.7 and 5.7 days, for other reasons. It is exposed to
the same mechanism at its next break, though, and the de-bias check now says
which case it is seeing: an anchor never captured, or one captured and refused
on its proof. This one was reported as "not being captured", which pointed at the
provider when the cause was in the proof.

## D40 — Liga MX corrects clubs by their market offset and pools with the opener, as CSL. Its time decay stays.

**Decided 2026-10-14.** D38's two changes, replicated on Liga MX under the same
protocol: the plan and its pass criteria were written before any test-set
comparison (`research/ligamx_calibration/PLAN.md`), every setting was chosen on
2024–25 (633 closes), and 2026 (96 closes) was used once. The primary metric is
cross-entropy against Pinnacle's no-vig close. CLV is description only.

**Two data differences from CSL shaped the protocol.**

- **Some closes are not a yardstick.** Archive closes carry a 2.9–3.5% margin
  and captured ones 3.3–4.7%. About twenty Apertura 2026 closes that were never
  captured sit at 5.6–6.8%, which is D35's suspect hand entries. A close above a
  5% margin is excluded from every score and from fitting a weight. The offsets
  read every close in the table, as production does. Fitting them without the
  excluded closes changes nothing (test −0.0051 against −0.0053).
- **Pinnacle openers exist for one tournament only.** 45 Apertura 2026 fixtures
  have an opener and a clean close; 2024–25 has four. So the pool weight cannot
  be chosen on 2024–25 and tested on 2026, and CSL's 0.38 is taken unfitted.

**`model.xi` 0.0015 → 0.004 did not pass, and is not changed.** Train chose
0.004 (−0.0015 [−0.0022, −0.0008]). On 2026 it was −0.0014 [−0.0037, +0.0009]:
the same size, better in both tournaments, and an interval that includes zero.
2024 alone picks 0.006 and 2025 alone 0.003. This is underpowered rather than
refuted. 2026 had also been looked at for `xi` in D34, so it was never a clean
hold-out for this parameter.

**`model.team_offset`: xi 0.008, lam 2, window 18 months.** The plan had chosen
these on top of the model `xi` of 0.004. Once that failed, they were re-chosen on
train at 0.0015. That contingency was not in the plan and is recorded as such.
It picked the same corner of the grid.

| offset on vs off | 2026 | Clausura 2026 | Apertura 2026 | 2024–25 |
|---|---|---|---|---|
| home-share cross-entropy | **−0.0053 [−0.0091, −0.0015]** | −0.0026 | −0.0066 | −0.0092 |

Checks:

- **Placebo.** Twenty placebos with the clubs shuffled averaged +0.0034 on 2026,
  which is worse, and the best was −0.0015.
- **Neighbours.** All nine neighbours improve 2026 (−0.0018 to −0.0054).
- **Log loss** on results moves −0.0038, with an interval that includes zero.

Fitted today the offsets come from 283 residuals for 19 clubs: Atlante −0.32,
FC Juarez −0.17, Guadalajara +0.30, Leon +0.25. Atlante is the club whose
promoted-side overrating `min_team_evidence` was introduced for.

**`signals.debias.pool_weight: 0.38`.** On the 45 fixtures with an opener, the
three-way cross-entropy against the draw-only anchor was −0.0060
[−0.0128, −0.0011]. It was better in both halves by date, and log loss was not
worse. At 0.27 and 0.54 the result is −0.0065 and −0.0050, so it is not
sensitive to the borrowed weight.

The user asked for a weight re-estimated each matchday, so that was tested too.
It was fitted on every earlier fixture with an opener once twenty existed. It
settles at 0.10–0.16, but on the 28 fixtures it covers:

- it is indistinguishable from the fixed weight (−0.0003 [−0.0009, +0.0003]);
- its second half is +0.0006, which fails the plan's both-halves rule.

The fixed weight needs no new code. The opener alone scores about the same as
any pool, so here, as in CSL's 2026H2, the model adds little once the opener
is known.

**All together, on 2026, against the previous calibration (production path):**

| | before | change |
|---|---|---|
| home-share cross-entropy, 96 closes | 0.6219 | **−0.0090 [−0.0139, −0.0045]** |
| three-way cross-entropy, 45 with an opener | 1.0268 | **−0.0107 [−0.0169, −0.0054]** |
| log loss on results, 263 | 1.0492 | −0.0040 [−0.0159, +0.0084] |

The production path, `walkforward.predict` and `score` on the committed config,
reproduces the research probabilities to 4e-16.

**What it does to the bets, which are paused (D35).** The Duel replay goes from
16 bets at −1.6% CLV to 6 at −4.4%, neither of which is evidence of anything.
The four fixtures currently published `paused` all drop below the bar. The
largest move is Cruz Azul v FC Juarez away at 7.8, from +0.140 to −0.176.

**What this does not establish.**

- **The 0.10 threshold has not been re-validated.** The calibration changed, so
  by CLAUDE.md's rule it now rests on evidence for something adjacent. It cannot
  fire while the league is paused, which is why it was not done here. It must be
  done before `paused` comes off.
- **The pool rests on 45 fixtures from one tournament.** The rolling estimate
  says this league's model deserves less weight than CSL's.
- **`xi` is open.** Retest it once Apertura 2026's remaining closes and the next
  tournament's are in.
- **Clausura 2026 has a close for 32 of 167 matches.** That stretch of the
  offsets' window is thin.

**A confirmatory re-test is registered before its data exists.** It runs once,
after Apertura 2026's regular season, on its 56 fixtures from 2026-10-12 to
2026-11-22. Nothing new is searched; three frozen candidates are checked:

- model `xi` 0.004;
- a Liga MX-fitted weight of 0.137 against 0.38;
- the pool itself against the draw-only anchor.

At that size a true effect equal to D40's estimate would pass about 13% of the
time for `xi` and about 52% for the pool. So an interval that includes zero is
recorded as not yet evidenced, not as refuted. The same frozen candidates are
then tested once more, after Clausura 2027, on fixtures from 2026-11-23 only.
The rules are in the plan.

`model_version` is v1.1.


## D41 — Liga MX's target is half xG, half goals.

**Decided 2026-10-14.** `model.xg_blend` 0.25/0.75 → 0.5/0.5, chosen on 2024–25
by `research/ligamx_calibration/scripts/step5_blend.py`. That script refits the
full production recipe (`xi` 0.0015, shrinkage, D40's offsets and pool) before
every match date, with nothing else changed.

**Where 0.25 came from.** It was carried over unchanged from the pre-merge
repository, and the only justification is a comment, "walk-forward RPS search".
No script, period or result survives. The search was probably run on the fitter
that floored its target (see `models/poisson.py`), but that is inferred, not
checked. Truncation is not needed to explain the number, though. Scored on
results, this league genuinely leans to goals:

- Log loss is lowest at 0.0 in three of four training seasons.
- The whole surface from 0 to 0.5 sits inside ±0.002, about one standard error.

So a results-based search could land anywhere in that range, and 0.25 was one
such landing. Pinnacle's close is the less noisy yardstick, and it disagrees.
Every training season wants more xG than 0.25: 0.70, 0.75, 0.45 and 0.90.

**Why 0.5 and not the optimum.** On 2024–25 the close is best at 0.70, but log
loss on results rises with every step above about 0.1. The requirement was that
log loss get no worse. 0.5 is the smallest move whose close cross-entropy cannot
be told from the optimum's (+0.00014 [−0.00002, +0.00030]). It costs half of
0.70's training log loss.

| 0.5 against 0.25 | close home-share cross-entropy | log loss on results |
|---|---|---|
| train 2024–25 (633 closes / 680 results) | −0.00049 [−0.00070, −0.00028] | +0.00078 [−0.00079, +0.00233] |
| **2026 (96 / 263)** | **−0.00060 [−0.00122, −0.00007]** | −0.00019 [−0.00248, +0.00205] |
| Clausura 2026 / Apertura 2026 | −0.00061 / −0.00059 | −0.00011 / −0.00034 |

Log loss on 2026 goes from 1.04525 to 1.04506. On 2024–25 it goes from 0.96934
to 0.97012. Over the whole walk-forward it is 0.99051 → 0.99102. That
is worse, inside noise, and recorded rather than rounded away. At 0.70, 2026 log
loss is level (−0.00002) and Clausura 2026 is worse, which is the other reason
0.70 was not taken.

**2026 is not a clean hold-out for this parameter.** D34 had already trialled
0.5 on it. The grid here also printed 2026 next to 2024–25 before the selection
rule was written down. What the choice does rest on is the rule itself, which
uses training data only. The registered re-test's data (from 2026-10-12) did not
exist when this was run.

**Against D34.** D34 found blend 0.5 better on the close but worse at picking
bets, and kept 0.25. That was before D40's offsets and pool. On the current
recipe the replay, which is description only, now moves the same way as the
close:

- all books: 116 bets at +14.6% CLV → 106 at +16.5%;
- Duel: 6 bets at −4.4% → 4 at −2.6%.

**`model_name`** was "Negative Binomial with Dixon-Coles Time Decay". It was
kept knowingly stale for gate G3, which was retired on 2026-08-31. It is now
"Weighted Poisson on xG and goals with Dixon-Coles Time Decay". `model_version`
is v1.2.

**What it changes.** The xg stage recomputes every row's target before the model
stage, so the next daily refresh refits on the new blend. The committed
`matches.csv` is not rewritten here. The league is paused (D35), so no published
bet moves.

**What this does not establish.**

- **The effect is small.** −0.0006 on the close, against −0.0053 for D40's
  offsets. Once offsets and pool are on, the blend matters little.
- **The 0.10 threshold is still unvalidated**, as D40 already said. The model
  changed again, so it must be re-validated before `paused` comes off.
- **D40's registered re-test** compares its frozen candidates against the
  production configuration of the day. That configuration now includes this
  blend.

## D42 — China League One is auxiliary evidence in the CSL fit.

**Decided 2026-11-11.** CSL only. Liga MX has no auxiliary and is untouched.

**The problem.** A promoted club enters the CSL with no CSL matches. The model
either refuses to price it or rates it on a handful of games, and the handful is
exactly when the market knows the club better than we do. Its League One season
is real evidence about it, and we were throwing it away.

**The shape.** League One matches are pooled into the same weighted
continuous-Poisson fit (`model.auxiliary` in `leagues/csl.yml`;
`models/auxiliary.py`, `models/poisson.py`, `models/dc.py`). Each match weighs
its Dixon-Coles weight times 0.5. League One gets its own intercept shift and its
own home-advantage shift:

    log lambda_home = c + gamma + attack_home + defence_away + home_advantage + eta
    log lambda_away = c + gamma + attack_away + defence_home

so the gap between the divisions is read only from clubs that played in both,
which is the honest source of it. The `xg` stage keeps
`data/csl/league_one_matches.csv` current from SofaScore (tournament 782).

**Why this shape.** The September 2026 walk-forward on the four promoted clubs
of 2025–26:

- pooled at 0.5 on League One's own level, cross-entropy against Pinnacle's
  close fell 2.26 (×1000), 95% CI [−4.89, −0.36];
- 0.25 and 0.5 could not be told apart; 1.0 was slightly worse;
- CLV was unchanged (+14.0% against +13.7%);
- all of the gain was in promoted-club fixtures; no other fixture moved.

League One's home advantage is smaller (0.24 against the CSL's 0.28). Pooled on
the CSL's level it pulls the CSL's down, which is why it has its own.

**The invariants**, each stated by a test in `tests/unit/test_auxiliary.py`:

1. Off means identical: no auxiliary fits to the same floating point as before.
   G1 is green with no exemption, and the walk-forward with `--aux-weight 0` is
   byte-identical to the one before this change.
2. The primary's weighting does not move. The window, the as-of date and the
   Dixon-Coles reference date come from the CSL table alone; League One rows
   after the CSL's latest match are left out; `min_train` counts CSL rows.
3. Down-weighted, and on its own level, as above.
4. Only CSL clubs are priced. `team_stats.csv` and `simulations.csv` list the
   clubs with a CSL match in the window, as before.
5. League One is not evidence. `Matches` and `WeightedMatches`, which
   `min_team_evidence` reads, count CSL matches at their undiluted weight.
   League One's are in the appended `AuxMatches` and `AuxWeightedMatches`.
6. No leak in the replay. Each replayed day's fit gets League One rows strictly
   before that day, through the same `auxiliary.select` production uses.
7. A blank target stays blank, and an all-zero xG pair is stored blank.
8. A failed League One sync logs what it did not do and leaves the CSL's xG
   stage standing.

**Rejected.**

- **A `leagues/league_one.yml`.** A league file means captures, an anchor and a
  threshold, and none of that has evidence behind it here.
- **Weight 1.0.** Slightly worse than 0.5 in the same walk-forward.
- **Pricing from League One alone.** A fixture priced with no CSL match behind a
  club scored very poorly (excess about 195). A club is priced once it has
  played a CSL match, and not before.
- **Counting it as evidence.** It would let League One matches carry a club past
  `min_team_evidence`, i.e. make a fixture able to fire on another division's
  data. The evidence columns stay CSL-only.

**Limits.** The evidence is four promoted clubs, and CLV did not move. This is
worth having before a season starts; it is not worth betting on by itself. The
next real test is the 2027 promoted clubs. The reported level shift is the
intercept's given the clubs' ratings, which are centred over both divisions, so
its sign alone does not say which division scores more. A League One club
missing from `team_name_mapping.csv`'s `sofascore_team` column is two clubs to
the fitter, and the division gap loses one of its few bridges.

**Validation rerun (2026-11-11).** The September figures above predate D38, and
on today's model the gain is much smaller. Same fixtures paired, excess
cross-entropy against Pinnacle's close (x1000), League One at 0.5 on its own
level against off, by `scripts/walkforward.py csl` and `--aux-weight 0`:

| Fixtures | Difference | 95% interval | n |
|---|---|---|---|
| 2024 | 0.00 | — | 238 |
| 2025 | -0.08 | [-0.50, +0.28] | 236 |
| 2026 | -0.41 | [-0.95, +0.07] | 212 |
| 2025-26 | -0.23 | [-0.58, +0.07] | 448 |
| 2025-26, promoted clubs | -0.97 | [-2.39, +0.28] | 105 |
| 2025-26, everyone else | -0.01 | [-0.11, +0.09] | 343 |

The direction is the September one and every interval includes zero. D38's
offset and the opener pool already take most of what League One was correcting,
which is the home/away split of a club the model has barely seen. Weights 0.25
and 1.0 gave -0.23 and -0.24, and a shared level -0.19, so none of the choices
can be told apart; 0.5 on its own level is kept because it is the one that was
argued for in advance. The rule fired 21 times in 2025-26 either way, at CLV
+21.8% with League One and +17.4% without, which on 21 bets is not a
difference. So this goes in as a change that does no measurable harm to any
fixture and probably helps the promoted ones, not as a demonstrated gain, and
`enabled: false` in `leagues/csl.yml` takes it out again.

2026 League One xG is 191 of 240: SofaScore published none for rounds 1-7.

## D43 — Newly scheduled fixtures are discovered every half hour, and only added.

Opening prices are polled only for fixtures on the upcoming list, and the full
fixture sync rewrites that list once a day. A regular season is scheduled months
ahead, so the daily cadence never cost an opener there: of the Pinnacle openers
refused since the anchor cutover, none was a fixture we had not yet listed. A
knockout round is the case it does cost. Liga MX's Apertura 2026 quarterfinals
were set by the last regular-season match at 2026-11-23 03:10Z, were priced
within hours, and were absent from the list until the next day's refresh. No
opener for them could be proven, so none could anchor.

`betmodel <league> discover` asks SofaScore for the season's scheduled events
only (`events/next`, about four requests for Liga MX's two tournaments) and
appends any future fixture not already listed under that pairing and local
matchday. It runs on the capture tick, before the opens, on the league's
`sources.fixtures.discover_interval_minutes` slot (30 for Liga MX), so a new
tie is polled within half an hour of SofaScore listing it.

**It only adds, and that is the design rather than a limitation.** It never
removes or rewrites a row, never touches `matches.csv`, never stamps the
fixtures' freshness, and never writes an empty list. The full sync stays the
authority with all its guards, and replaces whatever discovery added on its next
run. The worst a wrong discovery can do is add a row for one day.

**Its commit is the one that yields.** The refresh rewrites the upcoming list
whole, so a rebase conflict between the two means a newer complete list has
landed. The capture tick commits discovery separately with
`yield_on_conflict`, which drops that commit, and only that commit, rather than
resolving it. The opens commit after it carries prices that cannot be
recaptured and must never inherit the conflict. Rehearsed in scratch repositories:
collision, collision over an unpushed closing-line commit, and no collision.

**What it does not fix.** A round a book prices before SofaScore lists it is
still seen priced on arrival. For the liguilla that gap is SofaScore's
bracket-update delay, which we do not control. The CSL is not opted in: its
schedule is on TheSportsDB and it has no knockout stage.

## D45 — The board can ask for a capture now, and it is the same capture.

*Liga MX's Pinnacle is asked every 20 minutes since D49, not two-hourly.*

The opening times moved around too much for a fixed poll to be the only way to
look. Pinnacle is asked hourly in the CSL and two-hourly in Liga MX, so an opener
that appears just after a poll waits up to that long to be taken, and the board
had no way to say "look now". It also could not show the fixtures the question
is about: `signals.json` lists a fixture only once something has priced it.

**What a Fetch is.** A `tick` dispatch from the board, carrying
`force: <league>` and a request id. The workflow runs the whole tick as usual and
passes `--ignore-schedule-for <league>` to `capture-opens`, so that one league
asks every polled book now instead of waiting for its interval. Then it
republishes, whatever it found.

**What it is not.** It is not a different capture and cannot be a better one.
The pending set, the quota floor, the unpriced sightings and the opener proof are
untouched, so a Fetch can only shorten the gap between a book opening and our
taking its price. It cannot help a fixture whose opener is already on file: the
engine reads openers only, the anchor and the bet price alike, and a current
price is never fetched for those. Nothing is refitted either; the fit depends on
results and xG, which a price does not change.

Three details carry the weight:

- **The dispatch is a whole tick.** GitHub keeps one pending run per
  concurrency group and a new dispatch replaces the one waiting. A Fetch that
  carried only its own league's opens could displace a tick that was about to
  take a closing line, so it sends `league: all, only: both` and does that tick's
  job too.
- **The reason says manual, the class says polled.** A price a Fetch takes is
  recorded as `first-seen open price @ … (manual fetch)`. The provenance
  classifier matches substrings and `manual-backfill` / `manually add` mean MANUAL,
  which is not a provable open; a test holds the suffix clear of both.
- **`meta.json` now carries `capture.fixtures`**: per upcoming fixture, per polled
  book, `open` / `unpriced` / `waiting` / `outside_window` with the relevant
  time. Display only. It is what lets the board list an unpriced fixture and say
  when it was last asked.

Spend is one Odds API request per press per league with something pending, plus
the odds-api.io batches. The board rate-limits the button; the quota floor still
refuses below it.

## D46 — A fixture discovery adds is asked about at once, by every book.

*Liga MX's Pinnacle is asked every 20 minutes since D49, not two-hourly.*

Liga MX's Apertura 2026 semifinal Monterrey v Guadalajara reached the schedule
through discovery at 11:31 on 2026-11-30. Pinnacle is polled two-hourly, so it
was first asked at 12:01, and by then it was already quoting the fixture. No
unpriced sighting was ever recorded, the opener's proof was `window`, the anchor
gate refused it, and the fixture published `raw`, as `unanchored`. That was the
gate working: nothing shows that price was the first one posted.

What cannot be told from the record is whether Pinnacle opened before 11:31 or
inside the half hour after it. Before 11:31 is D43's known limit: a book that
prices a round before SofaScore lists it is seen priced on arrival. The half
hour is ours, and this closes it.

**How.** `discover` names to the workflow the leagues it just added fixtures to
(`discovered=` on the step output, one line for the whole run). The opening-lines
step of the same tick passes `--new-fixtures-in <leagues>`, and those leagues ask
every polled book now instead of at its interval. It is a scheduled capture in
every other respect: the reason it records is the ordinary one, and the pending
set, quota floor and proof are untouched.

**Why keyed on discovery, not on "no sighting yet".** A pending fixture can lack
a sighting for reasons that persist: a book quoting it on another day than the
schedule says, or under a name the mapping does not know. Neither records a
sighting, on purpose, so "poll whatever has never been seen" would spend an Odds
API request every five minutes until the schedule or the mapping was fixed.
Discovery adds a fixture exactly once, so it spends at most one extra request per
newly listed fixture, which in the liguilla is a few a round.

A fixture whose kickoff moves is covered when discovery is what adds the new
row, as it did for this one at 16:31 the same day.

**What it does not fix.** The daily refresh can also add fixtures, and those wait
for the next interval as before. Nor does it do anything about a book that
prices a pairing before SofaScore lists it.

## D47 — The anchor starts watching a fixture when a bet book opens it.

*Liga MX's windows and spend have changed since: PinnAPI (D49), 21 days (D61). The rule stands in both leagues.*

Every anchor the proof gate refused between the cutover and 2026-12-03 was on a
fixture a soft book had opened first: CSL 8 of 8, Liga MX 11 of 11. Measured
from the capture history and `capture_watch.csv`:

| case | fixtures | soft opener ahead of the anchor capture |
|---|---|---|
| CSL round 30 (kickoff 2026-11-08) | 8 | 85.8 h |
| Liga MX round 11 (2026-10-10..12, under the old 8-day window) | 7 | 82-128 h |
| Liga MX quarterfinals (2026-11-26..27) | 4 | 20-30 min |

In the first two rows the soft book opened 12-13 days out, while kickoff was
still outside Pinnacle's lookahead. Pinnacle went up somewhere in the next few
days with nobody asking, so when the fixture crossed into the window it was
already priced, had never been seen unpriced, and its opener was refused. The
last row is the anchor's two-hour slot: the soft book opened just after one.

The assumption these numbers break was written into the CSL config: "the soft
books open about a day after the anchor". Over the openers since the cutover a
soft book was captured first for 18 of 37 CSL fixtures and 79 of 107 Liga MX
ones.

**What changes.** A book with `watch_after_bet_open` -- Pinnacle in both
leagues -- is asked about a fixture once any bet book has opened it, however far
out the kickoff, at its own interval. And the tick that captures a bet-book
opener for a fixture the anchor still owes asks the anchor in that same tick,
off its schedule. One rule (`capture_open.in_window`) decides the window for the
capture and for the board's status, so the board does not show the anchor as
outside its window while it is being asked.

**What does not.** The proof. A soft opener is a reason to start looking, never
evidence about Pinnacle, and a Pinnacle price that was already up when we first
asked is refused exactly as before. That was the user's call between this and a
weaker "captured alongside the soft opener" proof, which would calibrate on a
price the backtest never saw. It also cannot help when Pinnacle opens before the
soft books *and* before its own lookahead, the CSL round-30 shape without a soft
opener ahead of it; that loss is accepted, and the 8-day CSL window stays.

**Spend.** Replayed over the same three months, the wider window adds about 27
Odds API requests a month for CSL in season and 4 for Liga MX, whose 11-day
window already covered most of it. The same-tick ask adds about 3 and 16: it can
fire only on a tick that appended a bet-book opener for a fixture the anchor still
owes, which happens a few times a round, and one request covers the whole league.
odds-api.io is untouched; its 10-minute cadence was already 86% of its daily
allowance at worst and stays where it is.

**An ordering detail.** A tick writes its rows once, at the end, so the anchor's
provider would not see an opener the soft provider found a moment earlier. The
capture passes the unwritten opens forward (`opened_in`), which relies on
`oddsapiio` running before `theoddsapi` -- the default order, and the one the
workflow uses.

## D48 — PinnAPI watches Pinnacle in the shadow before it is trusted with the anchor.

*Decided for Liga MX by D49. The shadow now watches CSL alone.*

**The Odds API is late with Pinnacle, and the lateness forges proofs.** Pinnacle
opened Guadalajara v Monterrey (semifinal, second leg) at 09:31 UTC on
2026-12-04, at the same moment Duel did; this was checked by hand. The Odds API
still listed it unpriced at 12:01, and the opener was taken at 14:01. That 12:01
sighting is what certified the 14:01 price `observed`, so a price four and a half
hours after the open passed the strictest gate in the tool as the opener. The
fixture was `paused` and published nothing, so nothing was lost this time. But
the gate can only be as honest as the provider's sense of "not priced yet", and
here that was wrong by hours.

**PinnAPI** (pinnapi.com) relays Pinnacle's own prematch feed. One request
returns every prematch soccer event, about 2,600 and 5 MB, so one request a
tick covers both leagues. The free key allows 100 a day, with no expiry. It was
probed once on 2026-12-04: Liga MX is league 2242, its prices matched The Odds
API's Pinnacle opener to the cent (it keeps four decimals where The Odds API
keeps two), and it marks a feed that has stopped moving as `stale`.

**The shadow.** `capture-shadow` asks PinnAPI about every fixture the anchor is
watching (the same `in_window`, D47), every 20 minutes and whenever the tick had
a reason to ask the books off their interval. It records per fixture when PinnAPI
showed it unpriced and when it first showed a price, at what, in
`data/<league>/pinnacle_shadow.csv`. It writes nothing else, nothing that decides
reads that file, and the workflow step may fail without failing the tick.

An absence is only recorded when the listing could have shown the fixture: not
while the feed is `stale`, not when the league has no events in the listing,
not when an unmapped team name could be the fixture, and not when the pairing is
listed on another day. These are the rules the real capture follows, because a
false "unpriced" is exactly the failure being measured.

**What decides the switch.** The two legs of the Apertura 2026 final. For each
anchor, compare PinnAPI's first price with The Odds API's capture time and
price, and its last unpriced sighting with The Odds API's. If PinnAPI is never
later and its prices are Pinnacle's, the anchor moves to it for openers at a
20-30 minute cadence. Closing lines stay on The Odds API: a daily allowance spent
by noon would lose the evening's closes, and those cannot be bought back.

**Spend.** 72 requests a day on the 20-minute grid, plus the off-interval asks,
inside 100. A refusal (`RateLimited`, with its window) is logged and records
nothing.

## D49 — Liga MX's anchor reads PinnAPI, with The Odds API behind it.

**Why.** The shadow (D48) covered both legs of the Apertura final and PinnAPI had
Pinnacle's price earlier on both. On the first The Odds API was at least 20 minutes
late; on the second its two-hour cadence alone explains the gap. The Odds API's lateness is not only lost time:
its late "unpriced" is what certifies a stale price `observed`.

**It was not a clean win.** On 10-11 December PinnAPI also answered `0 prematch
events` with `stale=False` for hours. An empty feed is never called stale, so the
flag cannot be relied on. A healthy listing is about 1,500-2,600 events, so one
below 300 (`MIN_SOCCER_EVENTS`) is treated as an outage. That separates two things
the shadow had to lump together:

| the listing | means | recorded |
|---|---|---|
| stale, or under 300 events | PinnAPI is blind | nothing; the fallback is asked |
| healthy, no Liga MX events | Pinnacle has nothing up | an unpriced sighting |
| healthy, our pairing listed elsewhere or on another day | unclear | nothing for that fixture |

**The fallback takes prices, never silences.** While PinnAPI is blind The Odds API
is asked, on its old two-hour slot. A price it has is real. Its "unpriced" is hours
late, so it is thrown away. Rows it supplied say `(fallback provider)`.

**The proof is tighter.** `observed` means seen unpriced within 2.5 poll intervals.
At 20 minutes that is 50 minutes, where The Odds API's two hours allowed five. A
fallback price is held to the same 50, so after a long outage the anchor is
refused, which is right. Openers already on file are judged at the interval they
were captured under (`reduce._proof_gap`), so the switch voids none of them.

**Spend.** 72 requests a day on the grid, 28 of the key's 100 left for off-interval
asks. The steps of one job share a response (`PINNAPI_SNAPSHOT_DIR`).

**Not moved.** Closing lines stay on The Odds API, for D48's reason. CSL stays on it
too, and its shadow goes on: PinnAPI has not yet been seen through a CSL opening.

**What is untested.** No key exists outside GitHub's secrets, so this was tested on
fakes and against the shadow's logs, not on a live call. Only 5 of 19 clubs have a
confirmed Pinnacle spelling. An unmapped club is identified from its opponent and
matchday where that is unambiguous, and logged either way. Watch the first round.

## D50 — An unpriced sighting belongs to a matchday, like everything else.

`capture_watch.csv` was keyed on the pairing and the book. When a pair met again,
the later meeting overwrote the earlier one's sightings, and nothing checked that a
sighting came *before* the price. **15 of Liga MX's 134 `observed` openers were
certified by a sighting made after the price**; CSL had none in 51.

The file has a `matchday` column now, and `opener_proof` refuses a sighting later
than the price. Nine of the fifteen were recovered from git history, as the file
stood when each price was taken, and added as dated rows. The other six had no such
sighting. Four of them predate `ANCHOR_PROOF_CUTOVER`. Liga MX has 124 `observed`
now. No number in D52 moved.

## D51 — The bet book is asked again when the anchor lands, as a measurement.

*Superseded in part by D56: the engine now judges the edge on this price.*

A signal is priced on the bet book's opener but cannot exist before Pinnacle's.
**When the anchor landed, 51% of Duel's openers were over an hour old, 43% over six
hours and 34% over a day.** Nothing on file says whether those prices could still be
taken, so a CLV measured on them may belong to a bet nobody could place.

So when an anchor opener is banked and Duel's opener is more than five minutes
older, Duel is asked once more and the answer goes to `bet_requote.csv`. It costs
one request, since the opener's row carries the event id. It is let go after 30
minutes, because a price from an hour later answers another question.

This is the one exception to "nothing between open and close is captured", and it is
a measurement: reduce, the engine and the board do not read the file, and a test
holds that. The bet price of a signal is still the opener. Liga MX only
(`odds.open.requote_after_anchor`).

## D52 — Liga MX's 0.10 threshold is not validated at Duel, and it stays paused.

Registered in `research/ligamx_threshold/PLAN.md` before it was run. 79 fixtures had
an admitted Pinnacle opener, a Duel opener and a clean close.

| EV above | bets | mean CLV | 95% CI |
|---|---|---|---|
| 0 | 38 | +3.4% | -2.5 to +10.9 |
| 0.025 | 19 | +11.5% | +2.2 to +25.0 |
| 0.05 | 15 | +13.2% | +1.4 to +29.3 |
| 0.075 | 11 | +18.4% | +4.2 to +39.0 |
| **0.10** | **7** | **+26.1%** | **+6.7 to +55.0** |

- **0.10 fails for want of bets**: 7, where the plan asked for 20. That is "not
  shown", not "refuted". No lower bar met its own test either.
- **EV does rank CLV** (slope +1.46, CI +0.06 to +2.06), but one fixture carries it.
  Without Queretaro v Necaxa (EV +0.44, CLV +1.07) the slope's interval includes
  zero and 0.10 is 6 bets at +12.6%.
- **Most of these prices were old when the signal would have fired** (D51). Of
  those under six hours old, 2 clear 0.10.
- With the model's weight at zero, Duel against Pinnacle's opener alone, the table
  looks much the same. The edge, if there is one, is mostly Duel being slow.

**D35's condition for unpausing is out of reach.** About 50 bets at 0.10 is some
seven times this sample, so years. A forward test for Clausura 2027 is registered in
the same plan, scored on the price Duel was offering when the anchor landed.

**The calibration was re-tested the same day and does not change.** On the 56
fixtures from 2026-10-16 to 11-22 (D40's registered hold-out): the three-outcome
pool is confirmed (-0.0031, CI -0.0052 to -0.0010), while a slower decay and a
lighter model weight are not evidenced and are not adopted.

**Corrected 2026-12-23: three of these 79 openers were not openers.** Cruz Azul v Toluca,
Guadalajara v Monterrey and the final's second leg were certified by a false "unpriced"
(D48, D59). Without them, 76 fixtures:

| EV above | bets | mean CLV | 95% CI |
|---|---|---|---|
| 0 | 35 | +2.5% | -3.7 to +10.3 |
| 0.05 | 13 | +11.3% | -1.0 to +29.5 |
| 0.10 | 5 | +26.4% | +1.4 to +65.0 |

The slope of CLV on EV is +1.48 with an interval of -0.22 to +2.08, so **the one registered
test that passed (T1) no longer does**. Without Queretaro v Necaxa too, 0.05 is +3.4% on 12.
Unvalidated and paused, as before, on less evidence than was reported.

## D53 — A fixture's season comes from the match, not from the config.

SofaScore files the whole of Clausura 2027 under a season it calls "Apertura 2026",
and the sync copied that label onto all 153 fixtures. The phase now comes from the
event's own tournament name and the year from the local kickoff. Published fixture
ids use the row's season, so the id is right in the weeks when one tournament is
ending and the next is already listed. `season` in the config is the fallback.

## D54 — Pinnacle's openers are caught for the league, not for our schedule.

**Why 67 of 166 Liga MX fixtures had no admitted anchor.**

| cause | fixtures | state |
|---|---|---|
| before Pinnacle capture began on 29 August (rounds 1-6) | 47 | gone, unless bought back (D57) |
| priced before our window opened (round 11) | 8 | D39 widened the window |
| the liguilla: priced before our schedule had the pairing, or while it had the wrong day | 6 | **open until now** |
| the Odds API account under its floor, or silent for hours | 4 | D49 moved provider |
| postponed matches, before the matchday key | 2 | fixed 2026-09-06 |

Fourteen of the twenty we could have had share one cause: we ask about matches *we*
know of, inside a window *we* chose, and Pinnacle does not wait for either. PinnAPI
returns the whole league in the request we already make, so the league is what is
watched now. `pinnacle_listing.json` keeps, for each event, the first price seen, when,
and the healthy listing just before that did not have it. When the fixture reaches our
schedule its opener is adopted at its own time with its own proof.

It is the same evidence as before, "absent from a healthy listing", under the same
50-minute limit. An outage is still not an absence, a match already up in the first
listing still proves nothing, and one moved to another day is still a new market.

The listing is watched while a fixture is within 14 days either side, because a
knockout pairing is drawn when nothing is pending. Spend is unchanged at 72 a day.

**It would not have rescued the threshold test.** See D57.

## D55 — Duel's soonest fixtures are asked every five minutes.

**Measured first.** Two different delays were being confused.

- **October's was a blackout.** The 500-a-day key was spent by about 20:15 UTC on the
  Saturdays and Sundays sampled, and every Duel poll was refused until midnight: close
  to four hours, in the window when weekend matches end and books post the next round.
  Counting requests properly (2026-10-31) ended it. No refusal in the samples since.
- **What was left was the interval.** Since the canary (2026-11-23) an opener
  on a fixture already being polled was caught one ten-minute poll after its last
  unpriced sighting; the exceptions are new or re-dated knockout pairings. A third or more of each
  poll went on buying the event listing again, to learn ids that change weekly.

The listing is remembered now (`oddsapiio_events.json`, an hour at most, twenty minutes
while a pairing is missing from it), and the request it frees asks about the nine
soonest fixtures between the full polls. The others take turns.

Same simulated weeks, the code on main against this, on the real Clausura schedule with
Duel's measured leads and the 500 cap (100 openers):

| minutes from posted to captured | before | after |
|---|---|---|
| mean | 4.9 | **2.8** |
| 95th percentile | 9.5 | **4.9** |
| worst | 10.0 | 12.8 |
| most requests in a day | 432 | 432 |

The worst case is a later-round fixture whose turn was taken by the hourly listing; 4
of 100 waited longer than five minutes. The proof is still judged by the ten-minute
interval, so nothing on file is re-judged.

## D56 — The edge is judged on a price that could be taken.

This reverses "the bet price of a signal is the opener", for Liga MX.

**That rule assumed the two openers are near each other in time. At Duel they are
not.** Of the 15 fixtures above EV 0.05, 12 rested on a Duel price at least 4.5 hours
old when Pinnacle's opener arrived, and the median was four days. The largest, Queretaro
v Necaxa, was 129 hours old. An old soft price against a new sharp one is what an edge
that no longer exists looks like.

So where a re-quote exists (D51) the engine uses it for the odds and the EV. The
opener's proof still stands, since it is about having watched the market from the
start. With no re-quote, because the opener was fresh or Duel did not answer, nothing
changes. `matches.csv` keeps openers. The forward test is scored on the same price, so
what is tested and what would fire are one rule. CSL is unchanged: it is live, and its
threshold was measured on openers.

## D57 — Why the threshold test failed, and what would settle it.

**Not the missing anchors.** Admitting every refused one adds 18 usable fixtures and no
bet above 0.10. At the rate seen, all 166 fixtures would have given about 15 bets, and
the plan needed 20.

**0.10 was never a bar for this number.** D31 measured it on the model's *raw* EV at
Betano, where it fired on 38% of openers. D40 then pooled the model 38/62 with
Pinnacle's opener, which pulls every EV toward the market, and the bar stayed. On the
calibrated EV at Duel it fires on 9%. The raw rule D31 validated does not hold here
either: +8.1% CLV on 13 bets, interval -6.8 to +28.1, and nothing without its best bet.

**Lowering the bar is not the fix.** At 0.05 Liga MX shows +13.2%, but the same rule on
CSL's Duel openers, the only independent evidence there is, shows +2.1% on 8 bets
(-8.8 to +14.0).

**The bets it did find are mostly old prices.** Above EV 0.05, Duel fires on 12 of the
35 fixtures whose price was 4.5 hours old or more when the anchor landed, and on 3 of
the 44 where it was fresher: 34% against 7%. Either Duel is slow and the old price was
still there, which is the strategy working, or it had moved and the edge was never
available. The record cannot say which, and that is the question everything else waits
on.

`ev_min` therefore stays 0.10 and the league stays paused. Two things could settle it
sooner than the end of Clausura 2027, and both contradict this repo's belief that no
provider keeps openers:

1. **odds-api.io's `/odds/movements`** documents an opening price, its time and later
   changes, and names Duel. If it answers for finished matches it says which of those
   edges were still there. `scripts/probe_movements.py` asks, read-only.
   **Asked 2026-12-23: it does not.** All 17 finished matches tried, from August to the
   final nine days earlier, returned 404. Not a 403, so the key was not what was
   refused. Whether it answers for a match still to be played is untested.
2. **The Odds API sells history**: snapshots every five minutes since September 2022,
   Liga MX included, on paid plans from $30 a month. It does not carry Duel. It could
   recover Pinnacle's openers for the 47, and for the Betano years D31 had to measure
   uncalibrated. Its Pinnacle feed runs late (D48), so what it calls an opener may not be.

## D58 — Pinnacle's opener does the work, the model adds little to it, and the edge is in who posts first.

**Measured 2026-12-23, nothing in the engine changed.** `research/anchor_value/`.
Exploratory, small samples since July; intervals are 95% bootstraps by fixture.

**Is Pinnacle's opener needed? At Duel, yes.** Model-only bets above EV 0.05 made +0.5%
CLV on 34 Liga MX bets (-7.1 to +9.6), and pooled with the opener +13.2% on 17 (+3.1 to
+27.3). On CSL at Duel neither works: -12.5% on 39 and -11.6% on 12. It was not always
so. At the archive books the model alone was enough: 1xBet 2025 on, +5.2% on 228
against +9.7% on 123 pooled; Betano, which has almost no Pinnacle openers beside it, +13.2% on 94 in
2024 and +8.7% on 56 since.

**What does the model add once the opener is in? Nothing measurable in Liga MX.** The
opener alone picks 18 bets at +13.6%, the pool 17 at +13.2%, 14 of them the same, and
the pool is no closer to the close (-0.14 of 8.0, -1.23 to +0.81, KL x1000). On CSL it
helped over 2025-26 as a whole (-2.24 of 19.7, -3.24 to -1.27) and has hurt since 15
July (+2.20 of 16.2, +0.61 to +4.02). The 0.38 weight should be re-tested before CSL
restarts; it was not re-tuned here, on the data that raised the doubt.

**Do we lose by waiting? The edge is all in the matches Duel posts first.** Those are 60
of 111, by a median of 65 hours, and hold 16 of the 17 pooled edges. When Pinnacle is
first, Duel opens on top of it: their openers differ by 0.09 in logit against 0.22.

What waiting costs depends on whether Duel's old price is still there, which the record
cannot say (D57). On those 16 edges:

| Duel's price when Pinnacle lands | CLV |
|---|---|
| unchanged | +15.1% (+4.8 to +29.0) |
| moved to Pinnacle's, with Duel's margin | -1.4% (-9.0 to +8.6) |

**Acting before Pinnacle is not supported yet.** On the matches Duel posts first the line
does move toward the model, by +0.63 of the gap (+0.10 to +0.97), and where Pinnacle is
first it does not (-0.41, -1.05 to +0.19). But bets made at once return +6.8% on 18 (-4.4
to +21.3), median +1.7%, +0.9% without the best one. With the match-day fit it read
+9.7%: that fit had seen results up to 13 days after the price, so the early question
must be asked with the model as of the posting. CSL does not repeat it: model-only bets
at 1xBet, on the matches it posted first, made -17.7% on 6.

So the anchor rule stands. The re-quote (D51) measures the cost of waiting from Clausura
2027, and F3 in `research/anchor_value/PLAN.md` tests acting early, once, after the final.

**Corrected 2026-12-23** for the three false openers (D59): pooled edges +11.5% on 15 (+0.5
to +27.0), the opener alone +12.1% on 16 (+1.6 to +27.3), the model alone -0.4% on 33. On
the 14 edges Duel posts first, +13.6% at the old price and -1.2% at Pinnacle's. Same reading.

## D59 — Betting Duel's early prices without Pinnacle is not clearly better, so it is not switched on.

*"On this branch", below, has been on `main` since 2026-12-23.*

**Measured 2026-12-23, nothing in the engine changed.** The owner's case: Duel posts before
Pinnacle, so act on Duel's price at once. `research/anchor_value/scripts/6_early_rules.py`,
model refitted as of each posting day, clubs below `min_team_evidence` left out. Intervals
are 95% bootstraps by fixture. Exploratory.

**Duel does post first**, on 60 of 111 Liga MX matches. On 39 of them we recorded Pinnacle
still unpriced after Duel's price, on 32 more than six hours after. (The Odds API can report
that late, D48, but by hours.)

**Posting first does not make the price soft.** Its distance to Pinnacle's close (KL x1000)
is 10.2 when Duel is first and 9.9 when Pinnacle is. Betano's was 15.1, against 9.4 for the
model, and that is why the model alone beat Betano. At Duel-first the model is 9.2 against
10.2: -1.0, -7.0 to +3.2.

**Acting at once against waiting**, EV above 0.05, the same 60 matches:

| | bets | CLV | hours after Duel's price |
|---|---|---|---|
| act at once, model only | 16 | +10.2% (-1.5 to +26.5) | 0 |
| wait, Duel's price still there | 14 | +16.5% (+5.3 to +32.5) | median 66, worst 165 |
| wait, Duel moved to Pinnacle's, judged again | 7 | +14.3% (-3.6 to +34.4) | the same |

Early's median is +2.0%, and +3.8% without Queretaro v Necaxa, where the line went from 1.52
to about 2.5. Twelve rules were tried: the model, a rating built only from Pinnacle's past
closes, a blend, each raw and shrunk toward Duel's price by a weight chosen on Betano. The
best, the shrunk model, made +18.5% on 10 (+3.7 to +41.3), +8.7% without that match. One of
twelve, on ten bets, is a lead and not a result. In total CLV, early beats waiting only if
Duel's old price survives less than about half the time.

**The biggest obstacle is sample size.** Liga MX yields about one early bet a week. Showing
a true CLV of +10% takes roughly 30 to 60 bets, +5% over 120. No rule for one league can be
confirmed quickly, whichever rule it is.

**What would be quick is more leagues.** The rating from past closes is as close to the
close as the xG model (Liga MX +0.08, -0.83 to +1.02; CSL -1.07, -3.03 to +0.90), so another
league does not need xG. PinnAPI's one request already carries every league, and CSL's
odds-api.io key is idle until the season restarts. Whether Duel's old price is still there
when Pinnacle lands needs no model at all. Not built: it is a new capture, the owner's call.

F3 now has three looks instead of one, so a bad rule can be dropped by round 6 or 12.

**Corrected later on 2026-12-23: "Duel first" is solid on 31 matches, not 60.** The 60 only
compare our two capture times. Checked against the unpriced sightings, one by one
(`research/anchor_value/duel_first_check.csv`):

| | matches |
|---|---|
| A. Pinnacle seen unpriced more than 6 hours after Duel's price | 31 |
| B. seen unpriced after it, by less | 6 |
| C. never seen unpriced after it, or the two within 1.5 hours | 22 |
| D. wrong: Guadalajara v Monterrey, 6 December, opened together (D48) | 1 |

The "39" above is 38: Club America v Monterrey was counted on a sighting made after
Pinnacle's price. Every sighting here is The Odds API's, seen 4.5 hours late once, so even
A is evidence and not proof. On A alone, acting at once makes +11.0% on 10 bets (-5.1 to
+35.4), +0.3% without the best one; waiting, at Duel's old price, +18.7% on 8 (+2.7 to
+45.1), +6.1%. The decision stands.

**The owner checked the seven weak ones by hand on 2026-12-23** and accepted the 31 on the
evidence above. Four are right (Puebla v Atlante, Atletico San Luis v Necaxa, Queretaro v
Leon, and Toluca v Cruz Azul on 3 December). Two are wrong: before Cruz Azul v Toluca (6
December) and the second leg of the final (14 December) Pinnacle had an earlier price we
did not capture. With D48's that makes A 35, B 0, C 22, D 3 (kickoffs in UTC).

`scripts/7_checked_list.py` reruns the comparison from the file. On the 35, acting at once
is +11.0% on 10 bets (-5.1 to +35.4), +0.3% without the best; waiting, at Duel's old price,
+18.7% on 8 (+2.7 to +45.1), +6.1%. The four added matches hold no bet. Nothing changes.

**All three wrong ones carry the proof `observed`**, on a false "unpriced" from The Odds
API, and two of them were winning edges. What that does to the threshold is in D52. On this
branch Liga MX no longer takes that provider's "unpriced" (D49). CSL's anchor still does.

## D49b — PinnAPI takes Liga MX's openers, The Odds API stays behind it: the overlap measured.

*Renumbered 2026-12-23: this was a second D60. The switch has been on `main` since that day.*

**Verdict 2026-12-23: switch, as D49 built it.** This measures D49 on everything the two
feeds recorded together, 4 to 14 December: `pinnacle_shadow.csv`, the capture history and
605 run logs. It is thin: two openings can be timed, both legs of the final. **On this date
the switch is on the branch only; `main` still reads Liga MX's anchor from The Odds API.**

**PinnAPI was never the later one** (UTC):

| | PinnAPI | The Odds API | later by |
|---|---|---|---|
| Final, leg 1 | 7 Dec 15:41 | "unpriced" at 16:01, quoted by 18:01 | 20 min to 2 h 20 min |
| Final, leg 2 | 11 Dec 08:21 | 11 Dec 10:01 | 1 h 40 min |

Leg 1 is the provider's own lateness. Leg 2 is explained by asking it every two hours
against every twenty minutes. The semifinals opened before the shadow ran, so they are no
evidence for PinnAPI. It also priced leg 2 on 7 December at 08:41 (2.09 / 3.20 / 3.72),
under the match's earlier date, and had no Liga MX listing at 09:01. The Odds API was not
asked in between. That may be the earlier price the owner found by hand (D59).

**Its prices are Pinnacle's, as far as can be seen.** Taken in the same tick they are
identical (2.20 / 3.40 / 3.34), and Guadalajara v Monterrey agrees 3 h 20 min apart.
Unexplained: Cruz Azul v Toluca at 1.51 on 4 December, where The Odds API had 1.70 the day
before and 1.74 at the close. Nothing else was captured near that time.

**It goes dark without saying so.** 15 of 262 polls (6%) returned no events with
`stale=False`, all between 10 December 22:21 and 11 December 08:01, for up to about three
hours running. The smallest healthy listing was 1,070, so `MIN_SOCCER_EVENTS` = 300 catches
all 15. This is why The Odds API stays as the fallback, prices only (D49).

**Not decided by this.** Closing lines stay on The Odds API. CSL does too: there is no
PinnAPI record of a CSL opening, so compare the two when its season restarts. Liga MX's
Clausura round 1 is the first live test: prices arrive, club names map, and openers earn
`observed`.

## D60 — Round 1's Pinnacle prices count as observed, on the owner's word; Duel is watched from 21 days.

**PinnAPI's first live listing, 2026-12-23 13:21 UTC, already had all nine round 1 matches
of Clausura 2027 priced**, 16.5 to 18.5 days ahead. The round before a season has no
previous round to wait for, so D39's lead times do not describe it. Nothing of ours saw
them unpriced, so the gate would have refused all nine.

**The owner checked by hand that Pinnacle posted the round at 09:43 that morning, and asked
for the price we hold to count as observed, this once.** Done with the existing pinned
exemption (`ANCHOR_PROOF_EXEMPTIONS`): one price, taken at one moment, per match. They
calibrate exactly like an observed opener and are published as `exempt`. Each lapses if the
match moves to another day or the price on file is not the one listed at 13:21.

What this rests on, plainly: the price is up to 3.6 hours later than the opener and may have
moved in between. 09:43 is read as UTC. It is not a precedent: the bar for an exemption
is that *we* stopped watching, and here the book was already quoting.

They count in the forward test of `research/ligamx_threshold/PLAN.md`, which takes what the
engine admits. None can enter F3, which needs Duel to post first.

**Duel had not posted the round when the owner looked the same day, and we were not looking.**
Its window was the league's 14 days, and five of its 150 openers were taken more than 13
days out, so that edge was already near. It is 21 now, and the odds-api.io listing reaches as far as the book that asks for
most; before, it stopped at the league's 14 whatever a book's own window said. The daily
ceiling is per tick and stays 432.

## D61 — Pinnacle's price reaches the board, and is filed when it is seen.

The owner looked for round 1's Pinnacle prices on the tracker and they were not there,
though PinnAPI had shown them to us an hour before. Two gaps, and either one hid them.

- **No Pinnacle price was ever published.** `signals.json` quotes only the books we bet at,
  and `meta.json`'s capture entry said when the opener was taken, not what it was. The
  tracker already had a row waiting for it. The entry carries `odds` now, for every book.
  Display only: the anchor is still never a price to take.
- **The opener was remembered, not filed.** `pinnacle_listing.json` (D54) holds what Pinnacle
  showed first, and it entered the capture history only once the match came inside Pinnacle's
  11 days. That window was set to save a monthly allowance (D39). PinnAPI answers for the
  whole league in one request, so there it saved nothing. It is 21 days, like Duel's.

A price filed earlier is the same price: it keeps the time it was first listed.

## D62 — The lowest acceptable price is published, not worked out by the reader.

`signals.json` rows carry `min_odds`: per side, the lowest price in cents whose EV is above
the league's `ev_min`. It is computed beside `_decide` and is null wherever no price would
fire: a club below `min_team_evidence`, a floor above the odds cap, or a fixture with no
proven Pinnacle opener. The one exception is the draw, which has a number even where
`allow_draw` is off, at the owner's request: it is there to compare a price with, and it
still cannot fire. Draws have no evidence of their own (D34). It needs no bet-book price, so it is there
as soon as Pinnacle opens. `schema` stays 1: the field is an addition.

## D63 — Liga MX's 1X2 is an average of two models. It is closer to the close; it has not been shown to bet better.

**Decided 2026-12-30.** The owner asked for a model whose own fair odds, set before seeing any
price for the match, are more accurate. `model.ensemble` replaces the published 1X2 for Liga MX
with the equal logarithmic pool of two views (`models/ensemble.py`):

- **a state-space rating**: one strength per club that drifts daily and loosens when a tournament
  starts, read from past closes, xG and goals, each with its own noise;
- **a learned correction**: the old model's home share, moved by a ridge regression fitted each
  month on what separated it from past closes a week ahead.

Neither reads a price of the match being priced. The old fit and its team offset still run and are
an input. Every setting is in `leagues/ligamx.yml`. CSL is unchanged, byte for byte.

**Evidence.** Distance to Pinnacle's no-vig close (KL x1000, lower is better), frozen at least a
week before kickoff, difference with a 95% interval by match week:

| sample | matches | new | old | difference |
|---|---|---|---|---|
| Liga MX 2024-25, where it was chosen | 623 | 8.05 | 10.29 | -2.24 [-2.61, -1.87] |
| Liga MX 2026, opened once | 152 | 13.64 | 14.66 | -1.02 [-2.19, +0.56] |
| CSL 2024-26, settings unchanged, never tuned on | 681 | 21.34 | 23.88 | -2.54 [-3.67, -1.49] |

- It was picked from 233 configurations and 7 pools. Repeating the pick with each tournament held
  out gives -2.39 against -2.42, so little of the gain is the picking. About 29% of it is
  recalibration that needs no new information.
- **Results show no gain**: log loss -0.0003 [-0.0039, +0.0034] on 987 matches. One this small
  would take thousands of matches to see.
- **2026 alone does not confirm it**, and is weaker than the seasons before (p 0.06).

**It does not bet better in 2026.** Best stored opener above the model's fair odds, one bet a match,
CLV against the close:

| gap | 2024-25 new / old | 2026 new / old |
|---|---|---|
| above 0 | +8.6% (207) / +5.9% | **-2.3%** [-6.9, +3.3] (94) / -2.8% |
| above 5% | +13.8% (134) / +9.8% | **-0.4%** [-7.8, +8.2] (44) / -0.1% |
| above 10% | +18.5% (82) / +15.1% | +8.6% [-1.6, +20.5] (19) / +6.9% |

2024-25 is the data it was chosen on and is all archived Betano; 2026 is mostly Duel. "Any price above
fair" lost. So on this evidence **the league stays paused with Telegram off**, and `ev_min` and the
calibration do not move (the owner decided otherwise the same day: D64). The 0.38 pool weight was set for the old model and has not been re-tested for this one;
in CSL, once pooled with the opener, the two models are level (-0.18 [-0.50, +0.14]).

**Known limits.** A knockout tie found between refreshes is priced as a regular round until the next
one (2% at most). A blank round is a regular round. A club missing from `ensemble.locations` is priced
with no travel or altitude and logs a warning; its odds can be out by up to 15%. Where a view cannot
price, the old model stands in and the stage says so. To go back: `model.ensemble.enabled: false`.

Code and outputs: `research/ligamx_model_upgrade/` (`BRIEF.md`, `proof/`, `parity.py`).

## D64 — Liga MX goes live on trial: the model's own odds, a 10% gap, no Pinnacle in between.

**The owner's decision, 2026-12-30.** Telegram on and the league unpaused for Clausura 2027, on the
idea the model was built for: price a match without seeing any market, and take a book's opening
price that is far enough above fair. "Far enough" is 10%, home or away, at Duel.

**It is a trial, not a result.** On 2026 this rule gave 18 bets at +9.6% against the close, interval
[-0.9%, +22.0%], +3.9% without the best one, and lost 9.8 units. `research/ligamx_direct/PLAN.md`
registers the test, with the one early exit it allows. It replaces the Clausura test in
`research/ligamx_threshold/PLAN.md`, withdrawn before any match of its sample.

**This suspends, for Liga MX only, the rule that a signal must be calibrated on Pinnacle's opener.**
That rule stands for CSL. Two reasons not to keep it here: the 0.62 weight was set for the old model,
and with it almost nothing fires, so a season would teach nothing. Pinnacle's opener is still
captured for the board and for research. The board labels these rows `uncalibrated`, which is true.

Nothing waits for the anchor now, and three things had been relying on that wait:

- **A price must still be on offer.** The model is refitted daily, so an edge can appear on a price
  Duel posted days ago. A bet is first published only on a price captured within 3 hours
  (`signals.max_price_age_hours`), else the row is `stale_price`. A bet the reader has been sent stands.
- **The re-quote is off.** It would replace the price a bet was made at when Pinnacle opened, and
  could withdraw it for that alone.
- **Nothing fires on another model's odds.** A merge changes the config at once and the fitted file
  only at the next refit. The refit now stamps `model_version`, and an ensemble league is treated as
  paused until the file and the config agree. **So run `refresh` after merging a model change.**

A rehearsal that tried to break this found six faults, all fixed here, for both leagues:

- **What was delivered is on record** (`sent` in `alert_outbox.json`, `signals/held.py`). Alerts were
  compared with the last published file, which forgets a match whose date moves: Monterrey v
  Guadalajara would have been announced three times in December. Kickoffs within 3 days are one
  match: date corrections were 1-2 days, postponements 4 or more. A bet that never arrived does not
  stand, so a refused alert is retried while its price is fresh and then dropped.
- **A lost publish is made up on the next tick** (`scripts/republish_due.py`). It used to wait for the
  next new price, which came more than 3 hours later after 45% of Duel's past openers.
- **The refresh commits its data, which pulls, and only then publishes.** From its old checkout it
  could overwrite a bet a capture tick had just announced. It now also commits whenever it published.
- **`notify` runs even if a publish failed**, so one league's error cannot swallow the other's alert.
- `score.py` reads the matches from the same ref as the bets, and a moved match is one bet.

`tests/unit/test_ligamx_alert_flow.py` follows a bet through all of it, from Duel's price to the
message. Known and accepted: a daily refit can withdraw a bet whose gap slips from just above 10% to
just below, after it was placed; the test counts it as a bet.

**To go back:** in `leagues/ligamx.yml`, `paused: true` and `telegram: false`; for the old rule,
`method: market_anchor`, `pool_weight: 0.38`, `requote_after_anchor: true`, no `max_price_age_hours`.

Also removed: eight tests another test already covers, two whose rule or code is gone, and
`scripts/sync_upstream_captures.py`, which read the archived pre-merge repositories, with its five.
The check that every data file has a writer skipped every file, because `model` is part of `betmodel`; it checks now.

## D65 — Eleven stored results were wrong, most of them live scores kept as final.

**Found 2026-12-30** by comparing the model with Pinnacle's opener. Every stored match (2,142, and 722
of League One) was then checked against SofaScore, and both 2026 seasons against their fixture provider
too. The two agree on every row below that both cover.

- **CSL, unfinished scores (eight).** A refresh stored the score so far, and a stored result is never
  revisited. Traced in git: six came from the old repository, saved 9 to 75 minutes after kickoff. Two
  (28 August) were saved here on the day; the old repository still had the same unfinished score more than
  8 hours after kickoff, so the provider itself was behind. Six had a result letter to match the wrong
  score, or the right letter by luck, so nothing looked odd: 28 June (two), 25 July, 2 August, 28 August (two). The other two
  (Liaoning Tieren 3-2 Shanghai Port, Qingdao West Coast 2-2 Shanghai Shenhua) had the right goals, but
  a commit there on 7 June (`ee46081`) carried the old letter. The guard of 31 October (`Match.final`)
  skips a match the provider has not marked finished; it repaired none of these.
- **Liga MX.** Both legs of the Clausura 2026 final had the right score and `H`. They came that way
  from the old repository. Its score field counted extra time and shootouts until July 2026, which may
  be why; that is not proven.
- **League One.** Jiangxi Dingnan United 1-0 Qingdao Red Lions was stored 0-0, missing a 90th-minute goal.

Corrected by hand, with the xG blend that depends on the goals. The sync still never overwrites a stored
result; it now warns when the provider disagrees (`disagrees` in its log line), and a test fails if a
result letter contradicts its score. `tests/golden/` keeps the old rows on purpose: it is frozen.

## D66 — Pinnacle's opener is a check on the model's bets, not an ingredient. The live rule does not move.

**Studied 2026-12-30** for Liga MX, in `research/opener_use/`; exploratory, on Apertura 2026.

- **Once Pinnacle has opened, no mix with the model beats its price** as a forecast of the close: fitted weight
  +0.61 [-0.77, +2.83] KL x1000 on 129 matches.
- **Openers of other matches add almost nothing** to a match not yet opened: 0.12 of 6.8.
- **The model's bets that the opener agrees with did better than those it rejects**: +18.2% (10) against -8.2% (11) at
  a 5% gap. CSL does not show it. To be judged on Clausura 2027, in shadow.

**A record-only re-check is on for Liga MX** (`odds.open.record_after_anchor`). When Pinnacle opens a match Duel had
priced more than 5 minutes earlier, it asks Duel once more and writes the answer to `bet_recheck.csv`, with the sides still
on offer. A price that has vanished is written as a blank, or the survival rate would flatter itself. Nothing that prices,
publishes or alerts reads the file, and an error in it cannot fail a capture. It is the D51 request without D56's
consequence. **Cost, replayed over the Apertura: 40 requests, 3 on the worst day**, of 500 a day; a blank is asked again for up to 30 minutes.

## D67 — Every Liga MX bet says whether Pinnacle's opener agrees with it. It decides nothing.

**2026-12-30, the owner's choice after D66.** The skip rule there rests on five skipped bets, so it is not a rule. But
the reader should know when a bet goes out against an opener already on file, and Pinnacle had all nine matches of round 1
up a week before Duel.

- `signals.json` rows carry `opener`: `open` with Pinnacle's no-vig odds per side and whether the best price beats them,
  `not_open`, or `unknown`. Telegram and the board both show it, so they cannot disagree.
- **`not_open` needs an unpriced sighting under 2 hours old**, and Pinnacle is asked every 20 minutes. Without one, or
  with a price not proven to be the opener, it is `unknown`: a feed that is down must not read as "not up yet".
- **Every bet is still sent**, so the trial in `research/ligamx_direct/PLAN.md` is not touched. The alert is a snapshot:
  an opener that lands later sends no second message, but the board picks it up.
- CSL has none. Its odds already contain the opener, and comparing them with it again would count it twice.
