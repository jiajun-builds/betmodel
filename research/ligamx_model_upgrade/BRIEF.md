# Liga MX model upgrade: the brief

Written 2026-12-25, before any experiment below was run.

## The idea

The model sets its own fair 1X2 odds for a match without looking at any price for that
match. If it makes Tigres 2.00, any opening price above 2.00 at any book is a candidate
bet, taken at the book paying most. Pinnacle's close grades it afterwards. Pinnacle's
opener has no part in the price or the bet.

## 1. What a professional would do that was not asked for

- **Judge the odds on every match, not on the bets.** Bets are few and noisy. Distance
  from the closing line on hundreds of matches says sooner whether the odds improved.
- **Freeze the model at the time a price goes up**, a week or so out, not on match day.
- **Lock away a test period** and open it once, for one final model. With dozens of
  configurations tried, the best one looks good by luck.
- **Expect the bet rule to pick the model's own mistakes.** Prices above fair are partly
  value and partly model error. So measure what "price above fair" earns by size of gap.

## 2. The rawest material

Shots with their xG, red cards, penalties, line-ups and minutes played, and time-stamped
openers from many books. **None of the match-event data is on disk**: `matches.csv` keeps
only match totals. This round starts from the rawest data held, which is each match's
goals, xG, date and Pinnacle close. Collecting events is the next stage, not this one.

## 3. Methods and tools

Walk-forward refits; time-weighted Poisson / Dixon-Coles; a state-space (Kalman) rating
model that treats goals, xG and past closes as noisy readings of one hidden strength;
ratings inferred from past closes; ridge and boosted-tree models; stacking; placebo
tests; bootstrap by match week. numpy, scipy, scikit-learn.

## 4. What shows the result is right

Pinnacle's no-vig closing line and the match results, both outside the model, on matches
no experiment has seen. Then Clausura 2027, which has not been played.

## The sharpened prompt

> Upgrade the Liga MX model so its own fair 1X2 odds, set at least 7 days before kickoff
> and without any price for that match, are closer to Pinnacle's no-vig close than the
> production model's. Work from match-level goals, xG and past closes. Prototype each
> modelling choice below instead of arguing for it, record every configuration tried, and
> recommend one model from what was observed. Select on 2024-25 only. Open 2026 once, for
> the single final model. Report a version that uses past closes and one that uses no
> market data at all. Grade "best opening price above fair" by CLV at gaps of 0, 5 and
> 10%, as a description, not as a rule. Leave to the owner: whether past closes may be
> used in training, how big a gap to bet, and when Telegram goes live.

## Fixed configuration, the same for every experiment

| | |
|---|---|
| league | Liga MX, `data/ligamx/matches.csv` |
| baseline A, "production" | `leagues/ligamx.yml` model: decay `xi` 0.0015, 24 months, shrinkage k 6, blend 0.5 xG / 0.5 goals, 0-9 goal grid, club correction (xi 0.008, lam 2, 18 months) |
| baseline B, "pure" | the same without the club correction, so no market data at all |
| what a model may see | matches played strictly before the freeze day, their closes included; for the match itself, only the clubs, date, season and round |
| freeze day | 7 days before kickoff, or the day the earliest soft book was captured if that is earlier |
| selection data | 1 Jan 2024 to 31 Dec 2025: four tournaments |
| locked data | 2026: Clausura (about 32 usable closes) and Apertura (about 135) |
| matches scored | both clubs with 15+ weighted matches; close margin 5% or less |
| **main measure** | KL distance to Pinnacle's no-vig close, x1000, paired against production; 95% interval by match week |
| second measure | log loss on results, every match, close or not |

## Rules

**A track's winner** must beat production on the main measure with an interval clear of 0,
in at least 3 of 4 tournaments, without worsening results log loss by more than 0.002. A
setting that is best only at one isolated value does not count.

**The final model** is chosen on 2024-25, then run on 2026 once. It ships if on 2026 it
is closer to the close than production on average, the interval's bad end is under +1.0,
and results log loss is not worse by more than 0.005. Otherwise production stays.

Known weakness: earlier studies have already looked at 2026, so it is not perfectly
clean. Clausura 2027 is.

---

# Selection, frozen 2026-12-25T01:08Z, before 2026 was opened by this study

233 configurations in six tracks, then 7 combinations, all on 2024-25 (`results/`). Main
measure, production 10.29:

| | error | vs production | results log loss |
|---|---|---|---|
| t1 faster club correction, learned draw | 9.50 | -0.79 [-1.07, -0.51] | -0.0005 |
| t2 a rating per tournament | 9.57 | -0.72 [-0.99, -0.46] | -0.0007 |
| t3 0.7 xG target, square root, learned draw | 9.58 | -0.71 [-0.90, -0.53] | 0.0000 |
| t4 past-close rating plus surprise | 8.56 | -1.73 [-2.21, -1.21] | +0.0009 |
| t5 state-space rating | 8.72 | -1.58 [-2.09, -1.04] | +0.0020 |
| t6 learned correction | 8.59 | -1.70 [-2.16, -1.19] | -0.0021 |
| **t5 + t6, equal log pool: the final model** | **8.05** | **-2.24 [-2.60, -1.86]** | -0.0007 |
| t4 + t6 | 7.93 | -2.37 [-2.72, -1.99] | -0.0013 |
| no market data at all, t5 pure | 11.82 | +1.52 [+0.67, +2.36] | +0.0114 |

t5 + t6 is chosen over t4 + t6, though its score is 0.12 worse, because t4 needs recent
closes: with the previous tournament's mostly removed, as in Clausura 2026, t4 lost 0.5 to
1.5 points and t5 + t6 between -0.06 and +0.43 (`combine.py gap`).

**Final model.** `final.py`: p proportional to sqrt(A x B).

- **A, state-space** (`t5.BEST`): one strength per club in log(P home / P away). Reading
  noise: past close 0.4, xG difference 0.7 goals, goal difference 1.6 goals, goals to logit
  1.25. Drift variance 0.0004 a day, 0.03 extra per new tournament, no pull to the mean,
  prior variance 0.5. Home advantage: start 0.4, prior variance 0.05, drift 0.00002 a day.
  Draw: logit = a + b y^2, fitted on past closes.
- **B, learned correction** (`t6.BEST`): production's home-share logit plus a ridge
  (penalty 30 per standardised column, monthly refit, at least 80 matches) on past closes.
  Columns: production, a past-close rating (xi 0.008, ridge 1, 18 months), a pure Poisson
  (xi 0.0015, blend 0.5, ridge 3, older tournaments halved); xG and goal difference over 10
  matches; knockout; altitude; distance. Draw: ridge 30 on the three draw logits and the
  squared share logit. Falls back to production where it cannot price.

The single run also scores t5 pure, as a description. Only the final model can ship.

# Result on 2026, opened once

| | error | vs production (14.66) | results log loss | CLV, price > fair | > 5% | > 10% |
|---|---|---|---|---|---|---|
| **final model** | 13.64 | -1.02 [-2.25, +0.53] | +0.0006 | -2.3% on 94 | -0.4% on 44 | +8.6% [-1.6, +20.5] on 19 |
| no market data | 17.97 | +3.31 [+0.97, +5.88] | +0.0061 | -3.3% on 112 | -4.2% on 74 | -2.5% on 45 |

152 usable closes (Clausura -2.53, Apertura -0.62), 317 results. **It passes the ship rule**:
closer on average, bad end under +1.0, results no worse than 0.005. The gain is under half of
2024-25's and its interval includes 0. The bet rule "any price above fair" loses to the close.
2026 is now spent: the next honest test is Clausura 2027.

## Shipped, and checked (2026-12-30)

Built as `src/betmodel/models/ensemble.py` (D63). `parity.py`: 987 matches, largest probability
difference 3e-8. Five independent checks are in `proof/`: `csl` (a league never tuned on), `luck`
(selection bias, significance, no-skill controls), `rebuild` (written again from the description),
`bets` (does it bet better: not in 2026) and `pipeline.md` (the daily run on damaged data). The faults
`rebuild` and `pipeline.md` list were fixed before the commit, except the knockout delay in D63.
