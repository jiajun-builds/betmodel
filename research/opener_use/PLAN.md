# How should Pinnacle's opener be used beside the model?

Written 2026-12-30, after counting the price timelines and before scoring anything. The earlier study
(`research/model_vs_pinnacle/`) asked which predicts better. This one treats the opener as an early,
noisy reading of the close and asks what to do with it.

**Exploratory.** Apertura 2026 has been looked at many times. Clausura 2027 is the confirmation. Nothing here
changes the live rule: the D64 trial runs untouched.

**Target:** Liga MX. CSL (same model settings, never tuned on it) is used only to add sample.

**Material.** `timeline.py` builds one row a match from the raw captures: when each book was first held, when
it was last seen unpriced, the prices, and the last closes at Pinnacle and at the exchanges (Betfair,
Matchbook). Known before scoring, Liga MX: 128 played matches with both openers or Pinnacle's alone; Duel
held first on about 75, in the same tick on 36, after Pinnacle on 16.

**The model** is v2.0, always frozen at the start of the day of the decision, so it sees no later result.

**Yardsticks, in order.** KL to Pinnacle's no-vig close (x1000); KL to the exchange close, a separate market,
because Pinnacle's close favours Pinnacle's own opener; log loss on results. A claim needs the first two to agree
in sign. Intervals: 95%, bootstrap by match week, 4000 draws.

## Test 1. After the opener: where will the match close?

Every estimate is `model^w x opener^(1-w)`, rescaled. All are judged on the same matches, each predicted from
weights fitted only on matches of earlier weeks, once 100 CSL matches exist.

| | w |
|---|---|
| a | 0 (opener alone) |
| b | 1 (model alone) |
| c | 0.38 (the old fixed mix) |
| d | fitted to the close; Liga MX pulled to CSL's w by a prior of sd 0.20 |
| e | as d, plus a slope on log(days before kickoff / 7), prior sd 0.20 |

Primary: d against a, Liga MX. It earns a place if its interval is wholly below 0. Diagnostic only: whether the
close is a stretched opener (slope of close on opener, in log home/away odds).

## Test 2. Before the opener: do openers of OTHER matches help?

A match already opened but not yet played says how Pinnacle rates both its clubs. The state-space view reads each
one like a noisier close: `log(home/away)`, sd = sqrt(close_sd^2 + move^2), with the open-to-close move measured on
CSL's captured prices, not on Liga MX.

- **A:** the state-space view reads them. **B:** A, and the market rating inside the learned correction reads them too.
- Priced just before the match's own Pinnacle opener, and again at the moment Duel posted.
- Judged on where Pinnacle then opened (primary; least noise), on the close, and on the exchange close.
- Only matches with at least one such opener for either club can change: 31 of the 116 where Duel posted before
  Pinnacle. The others are reported as untouched, not hidden in the average.
- Placebo: the same openers handed to the wrong clubs must not help.

## Test 3. The decision: early, wait, or confirm?

Duel, home or away, one bet a match, both clubs with 15 weighted matches. CLV = no-vig close x price - 1.

- **Early:** bet when Duel posts, gap above 10% on the model. The live rule.
- **Wait:** judge at Pinnacle's opener on (i) the opener alone and (ii) test 1's mix c, gap above 5%.
  Nobody recorded whether Duel's old price was still there, so both extremes are given: *every* old price survived; *no*
  old price survived, leaving only matches where Duel posted in the same tick or later.
- **Confirm:** the early bets, split by whether the opener still shows value (price x opener > 1).
- **Already open:** where Pinnacle was up when Duel posted, no survival question exists. Model alone against
  opener alone against the mix, on the same prices.

Bars of 3%, 5% and 10% are all printed. Beside the bets, the slope of CLV on the gap over every
priced match, which has far more data. Reported: number of bets, bets missed, mean without the best bet, and the
sample needed to settle it.

## Attempts to break it

Openers proven `observed` only; proportional no-vig; the model frozen 14 days ahead; the placebo; the largest
mover left out; each half of the season.

## Configurations

5 in test 1, 2 in test 2, 4 rules at 3 bars in test 3. Anything added after scoring is listed as such.

# Result, 2026-12-30

**Use the opener to check the model's bets, not to change its odds.** In Liga MX the check sorted good bets from
bad in Apertura 2026. It did not in CSL. It is a lead for Clausura 2027, not a rule. Full output in `results.txt`.

**1. After the opener, use the opener.** Liga MX, 129 matches, distance to the close minus the opener's own:

| | Pinnacle close | exchange close |
|---|---|---|
| model alone | +4.16 [+0.56, +9.15] | +2.11 [-0.10, +4.25] |
| fixed 0.38 | -0.05 [-1.08, +0.87] | -0.33 [-1.40, +0.57] |
| fitted weight (primary) | +0.61 [-0.77, +2.83] | -0.31 [-0.90, +0.19] |
| weight by lead time | +0.78 [-0.55, +2.94] | -0.13 [-0.59, +0.33] |

No mix beats the opener. In CSL the fitted mix does over 569 matches (-1.18 [-2.04, -0.31]), but on the 70 of 2026
with an exchange close the 0.38 mix is worse on both closes (+2.28 and +2.08), with or without Qingdao Hainiu.

**2. Openers of other matches: right sign, no size.** They improve the price at Duel's posting by 0.12 of 6.8
[-0.25, -0.01] on the 29 graded matches they touch, 0.21 if trusted almost like closes. The placebo hurts, as it should. Pinnacle
opens a round after the last one is played, so there is seldom another opener to read. Not worth building.

**3. The decision.** Duel, model gap above the bar, CLV:

| bar | opener agrees | opener rejects | difference |
|---|---|---|---|
| 3% | +14.0% (12) | -6.1% (19) | +20.1% [+4.3%, +37.4%] |
| 5% | +18.2% (10) | -8.2% (11) | +26.4% [+6.7%, +46.7%] |
| 10%, the live bar | +25.8% (6) | -2.0% (6) | +27.9% [+2.3%, +57.7%] |

- It holds on the exchange close, on proven openers, without the best bet (+16.6% [+3.0%, +31.2%]) and without any one club.
- **It does not hold in CSL**: agrees minus rejects is -17.7% at 1xBet and -11.9% at Duel, about 0 without Qingdao Hainiu.
- Part of it is built in: the opener is close to the close, so it knows which bets will grade well. It pays only
  if something can still be done when it arrives.
- **Waiting depends on what nobody recorded.** The opener alone at 5%: +13.6% on 16 if every old Duel price
  survived, 1 graded bet if none did.
- **Duel first against Pinnacle already up** looks like +17.0% (7) against +4.8% (5) at the live bar, but the interval is
  [-13.4%, +41.8%] once the three orders the owner corrected by hand are applied.

**Added after scoring:** the live rule minus the bets an opener *already up when Duel posts* rejects. It needs no
price to survive. At 10% it keeps 11 of 16 bets, +15.1% [+1.2%, +31.5%] against +10.7%; the 5 skipped made -1.5%.

## For Clausura 2027, registered before its first match

The D64 trial and its test are unchanged. In shadow, on the same matches, after the final:

1. **Survival.** Of Duel prices more than 5 minutes old when Pinnacle opened, the share still there on the bet's side
   (`bet_recheck.csv`). A blank answer counts as gone.
2. **The check.** Every home or away gap above 5% at Duel, agrees against rejects. Supported if the interval of the
   difference is above 0 and stays above 0 without the best bet. About 16 graded bets a side show a gap of 26%; half that needs 61.
3. **The skip rule** above, at the live 10% bar, described and not judged: a season gives about five such bets.

**Proved wrong if** agrees is not better than rejects, or Duel's price is nearly always gone by then *and* the skipped
bets do as well as the kept ones.
