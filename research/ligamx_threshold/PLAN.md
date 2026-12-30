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

---

# Result, 2026-12-23

`scripts/threshold.py`, run once on the plan above; 79 candidates (excluded: 67 no
admitted anchor, 11 no clean close, 9 thin). Re-run after D50 corrected 15 proofs:
identical.

| test | result |
|---|---|
| T1 | **pass**: slope +1.464 [+0.055, +2.056] |
| T2 | **cannot be validated**: 7 bets, CLV +0.261 [+0.067, +0.550], P&L -4.9u |
| T3 | **no bar qualifies**: >0 has 38 bets but a CI over zero; >0.025 has 19 bets; >0.05 15; >0.075 11 |
| T4 | much the same without the model: EV > 0.025, 23 bets, +0.104 |

Action, from the decision table's last row: stay paused; 0.10 is unvalidated.

**Post hoc, not registered** (`scripts/posthoc.py`). One fixture supplies over half of
0.10's total CLV; without it, 6 bets at +0.126 [+0.044, +0.221] and a T1 slope of
+0.559 [-0.141, +1.035]. And 43% of Duel's openers were over six hours old when the
anchor landed, so many of these bets may never have been available.

The power statement assumed a CLV standard deviation near 0.10. It was far larger,
so the plan was more optimistic about 20 bets than it should have been.

---

# Forward test, Clausura 2027 (registered 2026-12-23, before any fixture has a price)

**Sample.** Every regular-season and playoff fixture of Clausura 2027 with an admitted
Pinnacle opener, a clean Pinnacle close (margin 5% or less) and both clubs above
`min_team_evidence`. No fixture from the result above is reused.

**Price.** What Duel was offering when the anchor landed: `bet_requote.csv` where a row
exists, else Duel's opener if it came no more than five minutes before the anchor or
after it. EV and CLV both use that price. A fixture with a stale opener and no
re-quote is excluded and counted.

**Model.** Production as of this date: xi 0.0015, offset 0.008 / 2.0, pool weight 0.38,
xg_blend 0.5. If any changes mid-tournament, the frozen values are still the ones tested.

**F1, the one test that decides.** Bets at EV > 0.05, home or away, one per fixture.
Pass: at least 20 bets, mean CLV 95% CI above 0 (bootstrap by fixture, 4000), and a
mean still above 0 with the single best fixture removed.

0.05 is chosen for power, not on evidence. No bar passed T3, and at 0.10 the rate seen
here is about a dozen bets a tournament at best.

**F2, description only.** The same at 0.10 and 0.025; mean CLV at Duel's opener against
at the re-quote, on the same bets; and the T4 comparison with the model's weight at 0.

| F1 | action |
|---|---|
| pass | propose `ev_min: 0.05` at the executable price, and unpausing, to the owner |
| fails with 20 or more bets | stay paused; the executable edge is not there |
| fewer than 20 bets | stay paused; extend to Apertura 2027 and pool, without a new bar |

Run once, after the Clausura final. No interim look decides anything.

**Note, 2026-12-23, still before any price.** Production now judges the edge on the same
price this test does (D56), and more anchors should be admitted (D54). Neither changes a
rule above. F1 is not a powerful test: with the spread seen here, 25 to 30 bets resolve a
mean CLV of about +0.11 and no less, so a true edge of a few points will most likely
read as "extend". And the 25 to 30 assumes old Duel prices were still on offer: where
Duel's price was fresh only 3 of 44 fixtures cleared 0.05, so F1 may well find fewer
than 20. Why the first test failed is D57.

**Corrected 2026-12-23.** Three of the 79 openers were later than the true one (D59 in
`docs/DECISIONS.md`). Without them, 76 candidates: **T1 fails**, slope +1.483 [-0.222,
+2.079]; T2 is 5 bets, +0.264 [+0.014, +0.650]; T3 still has no bar. The decision is the same.

**Note, 2026-12-30, before any match of the sample.** Production's 1X2 is now the ensemble (D63).
Nothing above changes: this test is scored on the recipe it names, with `model.ensemble` off.
