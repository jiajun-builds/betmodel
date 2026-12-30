# Liga MX, Clausura 2027: does the model's own 10% gap beat the close?

Registered 2026-12-30, before any bet under this rule and before any match of the sample.
The rules below are not changed after seeing results.

**The rule under test** is the one that alerts (D64): model `v2.0` (D63), no Pinnacle price
in its odds, home or away, Duel's opener more than 10% above the model's fair odds, both clubs
above `min_team_evidence`, price captured within 3 hours of the alert.

**Why this rule.** On 2026, which played no part in choosing the model, home and away bets above
10% returned +9.6% against the close on 18 bets, interval [-0.9%, +22.0%], +3.9% without the best
one, and lost 9.8 units on results. The bar was seen on that data, so this is not evidence for
it; it is the reason to test it. "Any price above fair" lost and is not tested.

**Sample.** Every bet first published from the merge to the Clausura 2027 final, one per fixture
and side; a match whose date moves by 3 days or less is still one fixture. It counts at the price first published, **whether or not it was withdrawn later**,
because by then it had been bet. Read from the git history of `public/ligamx/signals.json`, so
nobody has to keep a ledger.

**Grade.** CLV = Pinnacle's no-vig closing probability x price - 1, on closes with a margin of 5% or
less. A bet without one is listed and left out. Intervals: 95%, bootstrap by match week, 4000 draws.

## The decision, once, after the final

| result | action |
|---|---|
| 20 or more graded bets, interval above 0, and mean still above 0 without the best bet | validated: say so in `publish.validated`, keep betting |
| 20 or more, and not that | pause (`signals.paused: true`) |
| fewer than 20 | carry on into Apertura 2027 and pool; same rule, same bar |

About 18 bets came from 142 usable matches in 2026, so "fewer than 20" is a likely answer.
With the spread seen there 20 bets resolve a mean of about +11% and no less.

## Looking earlier

Look whenever you like, for example after rounds 5, 10 and 17. **One thing may be done on a look:**
if there are 10 or more graded bets and the whole interval is below 0, pause. Nothing else moves:
not the bar, the model, the sides or the book. A good early run is not a pass.

Description only, never a decision: the slope of CLV on the gap over *every* priced match, which has
far more data than the bets do. A slope near 1 means the gaps are real, near 0 that they are model error.

```bash
git fetch origin && PYTHONPATH=src python research/ligamx_direct/score.py
```

This replaces the Clausura test in `research/ligamx_threshold/PLAN.md`, which judged the old model
and the old calibration. It was withdrawn before any match of its sample.
