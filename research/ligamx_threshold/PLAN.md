# Liga MX: the registered re-test, then the 0.10 threshold

Written 2026-12-23, **before any CLV, or any model score on a fixture from
2026-10-12 on, was computed**. Only sample counts had been looked at. The rules
below are not changed after seeing results.

## Order

1. Run the re-test registered in `research/ligamx_calibration/PLAN.md` (C1 `xi`
   0.004, C2 pool weight 0.137, C3 the pool itself). Its rules are the ones
   written there on 2026-10-14; nothing is added.
2. Validate the threshold on whatever calibration that leaves in production,
   which is the order that plan requires.

## Why the threshold needs it

0.10 was validated in D31 on **Betano** openers under the **uncalibrated** rule.
Betano is gone (D35) and the calibration has changed three times since (D32, D40,
D41). None of that evidence describes the rule that would run today: Duel's
opener, against the model pooled 0.38/0.62 with Pinnacle's proven opener.

## Sample

Every played Apertura 2026 fixture with all of:

- a Pinnacle opener the **engine** admits (`observed` after the cutover, `legacy`
  before it, or an exemption). `scripts/walkforward.py` now applies that gate;
- a Duel opener from the capture history;
- a Pinnacle close with a margin of 5% or less (D40's rule for a usable close);
- both clubs above `min_team_evidence`.

One candidate per fixture: the higher-EV side of home and away at Duel's opener,
as `engine._decide` picks it. CLV is Pinnacle's no-vig close times the price, minus
one. Probabilities are walk-forward: refitted before every match date.

There is no earlier data to select on. Before August 2026 the match table holds four
Pinnacle openers. So nothing here is a train/test split, and a threshold *chosen*
on this sample is not validated by it.

## Tests

- **T1, does EV rank CLV?** OLS slope of CLV on EV over all candidates, bootstrap
  95% CI by fixture (4000). Pass: lower bound above 0.
- **T2, is 0.10 validated?** Bets at EV > 0.10. Pass: at least 20 bets and a mean
  CLV interval above 0. Fewer than 20 bets is "cannot be validated", which is not
  a pass.
- **T3, is any lower bar supported?** Grid 0, 0.025, 0.05, 0.075. For each: bets,
  mean CLV with CI, total CLV, and each half by date. A bar is *a candidate for a
  forward test* if it has at least 20 bets, a CI above 0, and both halves positive.
  It is not adopted on this sample.
- **T4, does the model add anything to the price?** The same table with the pool
  weight at 0, so the "edge" is only Duel's opener against Pinnacle's no-vig
  opener. Description only.

## Decision

| result | action |
|---|---|
| T1 and T2 pass | 0.10 is validated; recommend unpausing |
| T2 fails, T3 yields a bar | stay paused; register that bar for a forward test on Clausura 2027 |
| neither | stay paused; record 0.10 as unvalidated |

**Power, stated in advance.** About 110 fixtures will qualify. CLV per bet has a
standard deviation near 0.10, so 20 bets resolve a mean of about 0.045 and no less.
A failure here will usually mean "not shown", not "refuted".
