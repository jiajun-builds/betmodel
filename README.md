# betmodel

One betting-model engine. Leagues are configuration, not forks.

Merged in August 2026 from `cslmonitor` (Chinese Super League) and `ligamxterminal`
(Liga MX), which had diverged into two implementations sharing a set of filenames. Both
full histories are preserved here, and the source repositories are archived. The merge is
finished: there is no `legacy/` tree left.

Start with `CLAUDE.md`: what the tool is for, where each league stands, and what will bite
you. `docs/DECISIONS.md` says why things are the way they are, and opens with a table of
what is in force today.

## Layout

```
leagues/<id>.yml        every league-specific parameter
src/betmodel/           the engine
data/<league>/          committed CSV/JSON; git history IS the database
public/                 the published contract, defined in src/betmodel/publish/contract.py
  index.json            league manifest; consumers hardcode only this address
  <league>/             signals.json results.json meta.json
research/               one folder per study: the plan, the scripts and the results
scripts/                walk-forward replay, health checks, quota checks
tools/capture-timer/    the Cloudflare Worker that starts every capture and the refresh
tests/golden/           frozen pre-merge inputs and coefficients, for gate G1; never regenerate
```

Adding a league costs one `leagues/<id>.yml` and one `data/<id>/team_name_mapping.csv`,
and nothing under `src/`. Making its signals mean anything costs a backtest.

`myevbettracker` is the downstream consumer. It reads `public/` over
raw.githubusercontent.

## Why the data is committed

An opening line exists only while a bookmaker shows it, so
`data/<league>/odds_capture_history.csv` cannot be recreated. It is append-only and
committed. Two mechanisms depend on that: the capture workflow republishes only when a
commit brought a new price, and the signal alert takes its dedup baseline from
`git show HEAD:`.

## Network split

SofaScore blocks datacenter IPs (HTTP 403), not just non-browser TLS fingerprints.
`curl_cffi` handles the handshake; the IP still has to be residential, so CI goes through a
proxy. Stages are tagged `network: cloud | residential` in the league config.

## Verification

`python -m pytest -q` runs offline. Gate G1 asks whether the fitter reproduces the
pre-merge coefficients, G2 whether replaying the capture history is lossless, and G4
whether the published tree honours its contract. G3 was retired on 2026-08-31.
