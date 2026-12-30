"""Independent rebuild of the Liga MX state-space model, from a written description.

Steps 1-2 were written before ensemble.py was opened; step 3 compares.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from betmodel.dates import parse_date_only_series
from betmodel.signals.ev import devig

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).with_suffix(".txt")
LINES = []


def say(*parts):
    line = " ".join(str(p) for p in parts)
    print(line)
    LINES.append(line)


def load():
    m = pd.read_csv(ROOT / "data/ligamx/matches.csv")
    m = m[m.Res.isin(["H", "D", "A"])].copy()
    m["day"] = parse_date_only_series(m.Date)
    m = m.sort_values("day", kind="stable").reset_index(drop=True)
    close = m[["pinnacle_close_h", "pinnacle_close_d", "pinnacle_close_a"]].to_numpy(float)
    m["has"] = np.isfinite(close).all(axis=1)
    fair = np.full((len(m), 3), np.nan)
    for i in np.flatnonzero(m.has):
        fair[i] = devig(tuple(close[i]))
    m[["fh", "fd", "fa"]] = fair
    m["margin"] = (1 / close).sum(axis=1) - 1
    return m


def rebuild(m):
    """Price every match from 2024 on; one forward pass, the state remembered after each match."""
    clubs = sorted(set(m.Home) | set(m.Away))
    at = {c: i for i, c in enumerate(clubs)}
    n = len(clubs)
    HOME, GOAL, XG = n, n + 1, n + 2
    mean = np.zeros(n + 3)
    mean[HOME] = 0.4
    cov = np.diag([0.5] * n + [0.05, 0.02, 0.02])
    states = [mean.copy()]
    for i, r in enumerate(m.itertuples()):
        if i:
            prev = m.iloc[i - 1]
            gap_days = (r.day - prev.day).days
            grow = np.zeros(n + 3)
            grow[:n] = 0.0004 * gap_days + (0.03 if r.Season != prev.Season else 0.0)
            grow[HOME] = 0.00002 * gap_days
            cov = cov + np.diag(grow)
        base = np.zeros(n + 3)
        base[at[r.Home]], base[at[r.Away]], base[HOME] = 1, -1, 1
        readings = []
        if r.has:
            readings.append((np.log(r.fh / r.fa), base, 0.4))
        g = base.copy()
        g[GOAL] = 1
        readings.append((1.25 * (r.HG - r.AG), g, 1.25 * 1.6))
        x = base.copy()
        x[XG] = 1
        if np.isfinite(r.HxG) and np.isfinite(r.AxG):
            readings.append((1.25 * (r.HxG - r.AxG), x, 1.25 * 0.7))
        for value, h, sd in readings:
            ph = cov @ h
            s = h @ ph + sd**2
            mean = mean + ph * (value - h @ mean) / s
            cov = cov - np.outer(ph, ph) / s
        states.append(mean.copy())

    days = m.day.to_numpy()
    out = np.full((len(m), 3), np.nan)
    for i in np.flatnonzero(m.day >= "2024-01-01"):
        k = int(np.searchsorted(days, days[i] - np.timedelta64(7, "D"), side="left"))
        s = states[k]
        gap = s[at[m.Home[i]]] - s[at[m.Away[i]]] + s[HOME]
        p = m.iloc[:k]
        p = p[p.has]
        y2 = np.log(p.fh / p.fa).to_numpy() ** 2
        a, b = np.linalg.lstsq(np.c_[np.ones(len(p)), y2], np.log(p.fd / (1 - p.fd)).to_numpy(), rcond=None)[0]
        d = 1 / (1 + np.exp(-(a + b * gap**2)))
        h = (1 - d) / (1 + np.exp(-gap))
        out[i] = h, d, 1 - d - h
    return out


def score(m, prices):
    seen, ok = {}, np.zeros(len(m), bool)
    for i, (h, a) in enumerate(zip(m.Home, m.Away)):
        ok[i] = seen.get(h, 0) >= 15 and seen.get(a, 0) >= 15
        seen[h], seen[a] = seen.get(h, 0) + 1, seen.get(a, 0) + 1
    fair = m[["fh", "fd", "fa"]].to_numpy()
    ok &= m.has.to_numpy() & (m.margin <= 0.05).to_numpy() & np.isfinite(prices).all(axis=1)
    kl = 1000 * (fair * np.log(fair / prices)).sum(axis=1)
    for name, yrs in (("2024-25", (2024, 2025)), ("2026", (2026,))):
        w = ok & m.day.dt.year.isin(yrs).to_numpy()
        say(f"  {name}: KL x1000 = {kl[w].mean():.4f} over {w.sum()} matches")


def compare(m, mine):
    """Step 3: the shipped class, refitted from scratch for each pricing day."""
    from betmodel.config import load_league
    from betmodel.models.ensemble import StateSpaceRating, prepare
    config = load_league("ligamx")
    history = prepare(pd.read_csv(ROOT / "data/ligamx/matches.csv", low_memory=False), config)
    assert (history[["Date", "Home", "Away"]].to_numpy() == m[["Date", "Home", "Away"]].to_numpy()).all()
    theirs, asym, low = np.full(mine.shape, np.nan), 0.0, np.inf
    for day, rows in m[m.day >= "2024-01-01"].groupby("day"):
        past = history[history["_day"] < day - pd.Timedelta(days=7)]
        clubs = set(past.Home) | set(past.Away)
        f = StateSpaceRating(clubs, config.model.ensemble.state_space).fit(past)
        theirs[rows.index] = f.price(rows[["Home", "Away"]])
        asym = max(asym, np.abs(f.cov - f.cov.T).max())
        low = min(low, np.linalg.eigvalsh(f.cov)[0])
    gap = np.abs(theirs - mine).max(axis=1)
    say(f"shipped StateSpaceRating: both price {np.isfinite(gap).sum()}; largest probability "
        f"difference {np.nanmax(gap):.3e}; over 1e-6: {(gap > 1e-6).sum()}")
    lone = m[np.isfinite(mine[:, 0]) & ~np.isfinite(theirs[:, 0])]
    say("  only the rebuild prices:", [f"{r.Date} {r.Home} v {r.Away}" for r in lone.itertuples()])
    score(m, theirs)
    say(f"  covariance: largest asymmetry {asym:.1e}, smallest eigenvalue {low:.4f}")


if __name__ == "__main__":
    m = load()
    mine = rebuild(m)
    say(f"rebuilt prices: {np.isfinite(mine[:, 0]).sum()} matches from 2024-01-01")
    score(m, mine)
    if "--no-compare" not in sys.argv:
        compare(m, mine)
    OUT.write_text("\n".join(LINES) + "\n")
