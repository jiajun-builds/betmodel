# Who predicts better: the new model, or Pinnacle's opening odds?

Written 2026-12-30, before any of these scores was computed. Nothing is tuned here.

**Model.** The shipped ensemble v2.0 (`betmodel.models.ensemble`), settings unchanged. They were chosen
on Liga MX 2024-25 only, and that period has no Pinnacle openers, so every match below is out of sample.

**Matches.** Every played match with a Pinnacle opener that the model can price: Liga MX Apertura 2026, and
the Chinese Super League from 2024-03-01 (no locations, as in the D63 proof). CSL is there for its size.

**Same information.** The model sees only matches played before the day the opener was captured, or before
7 days ahead of kickoff where the archive has no time. Pricing on match day is reported as a check; it favours
the model.

**Opener.** No-vig by the engine's own method (logarithmic). Multiplicative as a check.

## Tests

1. **Primary: results.** Log loss, model minus opener, on the same matches. One is better only if the 95%
   interval (bootstrap by match week) is wholly on its side of 0. Else: not separated. Liga MX, CSL, and both.
2. **Does either add to the other?** The best log-linear mix on results, `model^w x opener^(1-w)`. An interval
   for w above 0 means the model knows something the opener does not; below 1, the reverse.
3. **The close.** KL to Pinnacle's no-vig close, margin 10% or less. It leans to the opener, which is the same
   book's earlier number, so a tie here is a good result for the model and a loss is expected.
4. **Where they disagree.** On the side the model likes most over the opener, how often it happened against
   what each said. This is what the betting rule lives on.

Yardsticks: the close itself, the old model, and the league's plain home/draw/away rates.
Checks: Brier, by season, `observed` openers only, multiplicative no-vig, match-day pricing.

# Result, 2026-12-30

**The model is not better than Pinnacle's opener. In Liga MX the opener is closer to the close, and results
cannot separate them.** Rerun after eight CSL results were corrected (D65): the verdict is the same, and only the drift since July 2026 weakened, to the edge of its interval. Full output in `results.txt`; `compare.py` makes it, `checks.py` tries to break it.

| | matches | log loss, model | opener | difference, 95% | KL to close, model | opener | difference, 95% |
|---|---|---|---|---|---|---|---|
| Liga MX | 145 | 1.0858 | 1.0748 | +0.0111 [-0.0080, +0.0329] | 12.14 | 7.98 | +4.16 [+0.56, +9.15] |
| CSL | 702 | 0.9584 | 0.9575 | +0.0010 [-0.0061, +0.0077] | 21.07 | 20.58 | +0.49 [-1.40, +2.32] |
| both | 847 | 0.9802 | 0.9775 | +0.0027 [-0.0040, +0.0092] | 19.64 | 18.56 | +1.08 [-0.62, +2.87] |

- **On the best-proven openers (`observed`, 114 matches) the opener wins on results too**: +0.0211 [+0.0029, +0.0421].
- **What the model adds.** Mixed 0.38/0.62 with the opener it is closer to the close in CSL (-1.16 [-1.90, -0.49])
  and level in Liga MX (-0.05 [-1.08, +0.87]). On results the mix weight is not pinned down by either league.
- **CSL flatters the model.** 605 of 702 openers there are from the archive, untimed, and 76 of all CSL openers sit
  over 1.65x from the close. Since July 2026 the close may have moved away from the model (slope -0.37 [-0.72, +0.00], 81).
- **Limits.** Liga MX is one tournament. It would take a true gap of 0.03 to show on its results; the close itself
  beat the opener there by only 0.005.
