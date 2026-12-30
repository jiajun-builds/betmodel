# The new Liga MX model, run as the daily refresh runs it

2026-12-30. Everything ran on copies of the repo and its data in
`/private/tmp/claude-501/s/889674410540/scratchpad/pipeline_break_1230` (`old` = HEAD,
`new` = HEAD plus the uncommitted change). No network, nothing written to `data/` or
`public/`. Scripts there: `stab.py`, `stab2.py`, `scen.py`, `late.py`, `noloc.py`, `mut.py`, `full.py`.

No defect found that publishes a wrong price on today's data. What follows is ordered by weight.

## Defects

1. **The wiring that puts the model into production is untested.** Three breakages pass
   all of `test_ensemble.py`, and add no failure to the full suite:
   - `ensemble.py:409-410` returns each price under the swapped pairing (home and away
     exchanged for every match). The only test of `price_pairings` uses a stub that
     returns 1/3, 1/3, 1/3, which reads the same both ways.
   - `run.py:165` does not pass `priced` on, so the old model is published.
   - `run.py:160-161` does not pass `upcoming` on, so no knockout tie is priced as one.
2. **The leak test cannot see a same-day leak.** `CUT` is 2025-03-07 and no match was played
   that day (next: 4 on 03-08). With `_before` changed from `<` to `<=`,
   `test_nothing_on_or_after_the_day_reaches_a_price` still passes; only the pinned
   numbers fail, and those are what someone re-pins after a deliberate change.
3. **The published description is of the old model.** `leagues/ligamx.yml:19-20` still says
   "Weighted Poisson on xG and goals with Dixon-Coles Time Decay", `v1.2`;
   `publish/public.py:219` writes both to `public/ligamx/meta.json`. The CSL xi change did
   bump its version. The code and YAML cite D63, which is not in `docs/DECISIONS.md`.
   `run.py`'s docstring says `team_offsets.csv` lets the correction behind a published
   probability be read; for Liga MX it is now only one input. Nothing saved explains a price.
4. **A zero-byte `upcoming_fixtures.csv` now stops the model stage** (`run.py:158`,
   `EmptyDataError`). The old stage did not read the file. A missing or header-only file is
   fine, and our writers always write a header, so this needs a truncated file. Low.
5. **The model can fall back to production without saying so.** With no closes at all it still
   logs "342 pairings priced by the ensemble". Low.
6. **A knockout tie found between refreshes is priced as a regular round until the next
   refresh.** `capture.yml` discovers fixtures and never refits. By reading the workflow, not by
   running it. Size, measured by relabelling fixtures: 1.2% on Atlas v Leon, 2.0% at most. Low.

Not a code defect: the forward test in `research/ligamx_threshold/PLAN.md` freezes the model
at the old production settings. It must be scored on those, not on what is now published.

## Model stage, end to end

| | old Liga MX | new Liga MX | CSL old / new |
|---|---|---|---|
| time | 7.5 s | 67 s wall, 37 s CPU on a shared machine; 14-37 s in later runs | 8.5 / 8.9 s |
| peak memory | 192 MB | 206 MB | 198 / 191 MB |

- No Python warnings. 342 of 342 pairings priced, 19 clubs, no blanks, rows sum to 1 within
  4e-16, probabilities between 0.084 and 0.766.
- CSL `simulations.csv`, `team_stats.csv`, `team_offsets.csv`: byte-identical. Moving `today`
  out of the `team_offset` branch changes nothing for CSL.
- Liga MX `team_stats.csv`, `team_offsets.csv` byte-identical; in `simulations.csv` only the three
  1X2 columns differ (all 342 rows, 1.4 points on average, 5.5 at most).
- `publish --dry-run`: Liga MX 9 priced fixtures, 0 firing; CSL 0 and 0.

## Bad mornings

Odds move = the largest of the three fair odds' relative change, against the undamaged run.
Old = the old model under the same damage. All priced every pairing except where stated.

| input | median move | largest | old: median, largest |
|---|---|---|---|
| fixtures file missing, header only | 0 | 0 | |
| fixtures file zero bytes | crash | | ran |
| same fixture listed twice | 0 | 0 | |
| one tie labelled Quarterfinals or Play-in | that tie only | 1.2% | |
| blank round label | read as knockout, that tie only | 1.2% | |
| one match row duplicated | 0.13% | 2.8% | |
| round 17 without xG | 2.4% | 8.7% | 1.6%, 8.2% |
| round 17 without closes | 2.0% | 8.4% | 1.8%, 7.9% |
| round 17 without either | 3.4% | 16.8% | 2.2%, 13.8% |
| no closes for 61 days | 7.7% | 27.0% | 7.1%, 26.6% |
| no closes since 2025-06 | 10.7% | 40.5% | not run |
| no closes at all | 11.9% | 43.4% | not run |
| Tijuana missing from `locations` | 1.7% | 15.0%, Toluca v Tijuana | |
| first tournament day, 2027-01-08 | 0.15% | 1.4% | |
| the 1st, 2027-01-01 | 0.11% | 1.2% | |

A missing location logs a warning and still publishes. A promoted club: with 0 matches it is not
priced; with 1 and 5 (invented draws) it is priced, 380 pairings, with the warning.

## Stability

Round 1's nine fixtures, priced as of each day.

- 2026-12-15 to 12-30, no matches: median move 0.007% a day, largest 0.03%.
- 2026-11-02 to 12-14: median 0.01% on days after no match (largest 0.28%, on 1 December), 0.39%
  after matches (largest 8.05%, Toluca v Puebla on 11-22, four matches the day before). Old model
  over the same days after matches: median 0.57%, largest 6.54%.
- Monthly refit, seventeen 1sts from 2025-02 to 2027-01 with no match the day before: median 0.14%,
  largest 1.49%. An ordinary quiet day: 0.01% and 0.08%. The refit is visible and small.
- Largest single move: FC Juarez v Cruz Azul, home odds 3.72 to 4.87 (31%) on 2026-08-01. Juarez had
  lost 1-5 to Pumas the day before (xG 0.40 to 2.70) and closed at 6.60. Old model: 22%. It was
  round 3, and Clausura 2026 left few closes on file (32 of 167 matches).

## Deliberate breakages against `test_ensemble.py`

Unbroken: 20 pass. Caught by a test that names the fault: month refit reading ahead, knockout flag
dropped, goals reading swapped, opener used as the close, no fallback for a missing view. Caught only by
the pinned numbers: same-day matches, training features priced on or after match day, xG reading swapped,
tournament jump dropped, pool weight ignored, wide-margin closes admitted. Missed: the three in defect 1.
A flipped altitude sign also passes, but changes nothing: the regression learns the opposite sign.

In the copy the full suite has 5 failures without any breakage, all from the copy lacking git and
other files; the two files they are in pass in the worktree (55 of 55).
