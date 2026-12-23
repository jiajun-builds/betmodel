# What Pinnacle's opener and the model are each worth, and what waiting costs

Asked by the owner 2026-12-23. The findings are exploratory: every number below was
looked at once with no plan written first. Only the forward test F3 is registered.

## Run

From the repo root, with `PYTHONPATH=src` and `S` set to a scratch directory:

    python research/anchor_value/scripts/1_predict.py <league> 2024-01-01
    python research/anchor_value/scripts/2_market_rating.py csl .10      # ligamx .06
    python research/anchor_value/scripts/3_books.py <league>
    python research/anchor_value/scripts/4_who_posted_first.py
    python research/anchor_value/scripts/5_as_of_posting.py              # ligamx, 90 s
    python -W ignore research/anchor_value/scripts/6_early_rules.py      # after 5
    python -W ignore research/anchor_value/scripts/7_checked_list.py     # hand-checked, after 5

The last argument of step 2 is the widest margin accepted on a Pinnacle close. `START`
sets the first match day for steps 4 and 5.

## Findings

In `docs/DECISIONS.md`, D58 and D59.

## F3, registered 2026-12-23 before any Clausura 2027 price

Question: when Duel posts a Liga MX match before Pinnacle, is the model alone good
enough to act at once?

Fixtures: Clausura 2027, Duel's opener captured more than 30 minutes before Pinnacle's,
Pinnacle's opener proven `observed`. The model is refitted as of Duel's posting day
(step 5), never as of match day. `START=2027-01-01`. Uses the engine's configuration as
of this commit.

Pass, both needed:

1. The share of the Duel-to-model gap that the line closes by Pinnacle's close is above
   0: the 95% interval (bootstrap by fixture) excludes 0.
2. Model-only bets at EV > 0.05, one per fixture: at least 12, mean CLV interval above 0,
   and the mean still above 0 without the best bet.

**Amended 2026-12-23, still before any price: it is looked at three times, not once.**
After round 6, after round 12 and after the final. So that three looks do not triple the
chance of a false pass, every interval above is 97.8% rather than 95%. A pass needs at
least 12 bets instead of 20. Stop early as a fail if 10 or more bets average a CLV of 0
or less. The engine's minimum evidence per club applies, as it does to a live signal.

A pass is a proposal to the owner, not a change: it would
publish signals with no Pinnacle calibration, which `CLAUDE.md` forbids. A fail, or fewer
than 12 bets, leaves the rule as it is.

Description only: on the edges the pooled rule finds, CLV at Duel's opener against CLV at
the re-quote (D51). That is the measured cost of waiting.
