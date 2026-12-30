"""Does the new Liga MX model find better bets than production? Measures only; see bets.txt.

    PYTHONPATH=$PWD/src:$PWD/research/ligamx_model_upgrade python -W ignore research/ligamx_model_upgrade/proof/bets.py

Predictions are cached in $OUT (delete to rebuild). Never calls lab.score.
One bet per match: the side with the largest gap = price x model probability - 1.
CLV = Pinnacle no-vig close probability x price - 1; matches with a close margin over 5% are left out.
"""
import os, subprocess, sys
import numpy as np, pandas as pd

OUT = os.environ.get("OUT", "/private/tmp/claude-501/s/889674410540/scratchpad/proof_bets_cache"); os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
BARS, EDGES = (0, .03, .05, .10, .15), (0, .03, .05, .10, .20, np.inf)
LIVE_MARGIN = 1.084


def build(path):
    from final import final, Lab
    from lab import collapse_opens, local_matchday, triple
    L = Lab(); P = L.run(final(L)); P = np.where(np.isfinite(P).all(1)[:, None], P, L.base)
    opens = collapse_opens("ligamx", L.cfg); T = L.T; rows = []
    for k, (ix, r) in enumerate(T.iterrows()):
        ko = pd.to_datetime(r.get("kickoff_utc"), utc=True, errors="coerce"); q = {}
        for b in ("betano", "duel"):
            rec = opens.get((r.Home, r.Away, local_matchday(ko.to_pydatetime(), L.cfg.timezone), b)) if pd.notna(ko) else None
            o = (rec["home_odds"], rec["draw_odds"], rec["away_odds"]) if rec else triple(r, b, "open")
            if o: q[b] = (tuple(map(float, o)), bool(rec))
        best = np.max([o for o, _ in q.values()], axis=0) if q else None
        assert (best is None) == (r.best is None) and (best is None or np.allclose(best, r.best))
        rows.append(dict(match=f"{r._day.date()} {r.Home} v {r.Away}", day=r._day, season=r.Season, week=r.week, res="HDA".index(r.Res), quotes=q,
                         close=np.array([r.close_h, r.close_d, r.close_a], float), cm=r.close_margin, new=P[k] / P[k].sum(), prod=L.base[k] / L.base[k].sum()))
    pd.DataFrame(rows).to_pickle(path)


def load(period):
    path = f"{OUT}/{period}.pkl"
    if not os.path.exists(path):
        env = dict(os.environ); env.pop("LIGAMX_HOLDOUT", None)
        if period == "2026": env["LIGAMX_HOLDOUT"] = "1"
        subprocess.run([sys.executable, "-W", "ignore", os.path.abspath(__file__), "build", path], check=True, env=env)
    return pd.read_pickle(path)


def ok(D): return D[D.quotes.map(bool) & D.close.map(lambda c: np.isfinite(c).all()) & (D.cm <= .05)]


def picks(D, model, sides=(0, 1, 2), cut=False):
    """Every match's largest-gap side for one model, whatever the sign of the gap."""
    out = []
    for r in D.itertuples():
        opts = []
        for b, (o, live) in r.quotes.items():
            f = min(1, sum(1 / x for x in o) / LIVE_MARGIN) if cut and b == "betano" and not live else 1.
            opts += [(getattr(r, model)[i] * o[i] * f - 1, live, i, b, o[i] * f) for i in sides]
        g, live, i, b, o = max(opts)
        out.append(dict(match=r.match, week=r.week, season=r.season, gap=g, side=i, book=b, live=live, odds=o, clv=r.close[i] * o - 1, pl=o * (r.res == i) - 1))
    return pd.DataFrame(out)


def resample(week, n=4000):
    codes, u = pd.factorize(np.asarray(week)); i = np.random.default_rng(0).integers(0, len(u), (n, len(u)))
    W = np.zeros((n, len(u))); np.add.at(W, (np.arange(n)[:, None], i), 1); return W[:, codes]


def ci(x, week):
    W = resample(week); return np.percentile(W @ np.asarray(x) / W.sum(1), [2.5, 97.5])


def line(name, b):
    if len(b) < 3: return f"  {name:26} n{len(b):4d}" + (f"  CLV {b.clv.mean():+6.1%}" if len(b) else "")
    lo, hi = ci(b.clv, b.week); x = b.clv.sort_values()
    return (f"  {name:26} n{len(b):4d}  CLV {x.mean():+6.1%} [{lo:+6.1%},{hi:+6.1%}]  median {x.median():+6.1%}  positive {(x > 0).mean():4.0%}"
            f"  w/o best {x.iloc[:-1].mean():+6.1%}  P&L {b.pl.sum():+6.1f}u  odds {b.odds.mean():.2f}")


def paired(a, b, name):
    """new minus production, whole weeks resampled together."""
    weeks = pd.unique(pd.concat([a.week, b.week])); W = resample(weeks)
    agg = lambda z: z.groupby("week").clv.agg(["sum", "size"]).reindex(weeks).fillna(0).to_numpy().T
    (sa, na), (sb, nb) = agg(a), agg(b)
    with np.errstate(all="ignore"): d = (W @ sa) / (W @ na) - (W @ sb) / (W @ nb)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return f"  {name:26} new {a.clv.mean():+6.1%} (n{len(a)}) production {b.clv.mean():+6.1%} (n{len(b)})  difference {(a.clv.mean() - b.clv.mean()) * 100:+5.1f} pts [{lo * 100:+.1f},{hi * 100:+.1f}]"


def slope(b, name):
    x, y = b.gap.to_numpy(), b.clv.to_numpy(); W = resample(b.week); s = W.sum(1)
    mx, my = W @ x / s, W @ y / s; d = (W @ (x * y) / s - mx * my) / (W @ (x * x) / s - mx ** 2); m, c = np.polyfit(x, y, 1)
    return f"  {name:26} n{len(b):4d}  slope {m:+.2f} [{np.percentile(d, 2.5):+.2f},{np.percentile(d, 97.5):+.2f}]  CLV at gap 0 {c:+.1%}  r {np.corrcoef(x, y)[0, 1]:+.2f}  gap where line crosses 0: {-c / m:+.1%}"


def sizes(D, cut=False, full=True):
    for lab, sides in (("any side", (0, 1, 2)), ("home/away only", (0, 2))):
        S = {m: picks(D, m, sides, cut) for m in ("new", "prod")}
        for m, b in S.items():
            print(f" {'NEW' if m == 'new' else 'PRODUCTION'}, {lab}")
            if full:
                for lo, hi in zip(EDGES, EDGES[1:]): print(line(f"gap {lo:.0%}-{hi:.0%}" if hi < 9 else f"gap {lo:.0%}+", b[(b.gap > lo) & (b.gap <= hi)]))
            for t in BARS: print(line(f"cumulative > {t:.0%}", b[b.gap > t]))
        print(f" NEW minus PRODUCTION, {lab}: same threshold, then the same number of bets (each model's largest gaps)")
        for t in BARS: print(paired(S["new"][S["new"].gap > t], S["prod"][S["prod"].gap > t], f"> {t:.0%}"))
        for n in (20, 50, 100):
            if n < len(D): print(paired(S["new"].nlargest(n, "gap"), S["prod"].nlargest(n, "gap"), f"top {n}"))


def walk(D, model, cut):
    b = picks(D, model, cut=cut); order = list(pd.unique(D.sort_values("day").season)); got = []
    for k, s in enumerate(order[1:], 1):
        past = b[b.season.isin(order[:k])]; tot = {t: past[past.gap > t].clv.sum() for t in BARS}; t = max(tot, key=tot.get)
        z = b[(b.season == s) & (b.gap > t)]; got.append(z)
        print(line(f"{s}: >{t:.0%}", z), f" (earlier total {tot[t]:+.2f}u)")
    z = pd.concat(got); print(line("all tournaments scored", z)); return z


def main():
    raw = {p: load(p) for p in ("2024-25", "2026")}; DD = {p: ok(d) for p, d in raw.items()}
    for p, D in DD.items():
        print(f"\n######## {p}: {len(D)} matches with an opener and a usable close (of {len(raw[p])} priced); tournaments {D.season.value_counts(sort=False).to_dict()}")
        for b in ("betano", "duel"):
            for live in (False, True):
                m = [sum(1 / x for x in q[b][0]) - 1 for q in D.quotes if b in q and q[b][1] == live]
                if m: print(f"  {b} {'captured live' if live else 'archive'}: {len(m)} openers, mean margin {np.mean(m):.1%}")
        c = [(D.close.iloc[k] * np.max([o for o, _ in q.values()], axis=0) - 1).mean() for k, q in enumerate(D.quotes)]
        print(f"  no-skill yardstick, every side of every match at the best price: CLV {np.mean(c):+.1%}")
        print("\n1. CLV by size of gap"); sizes(D)
        N, O = picks(D, "new"), picks(D, "prod")
        print("\n2. CLV regressed on the predicted gap, every match's best side")
        for n, b in (("new", N), ("production", O), ("new, gap > 0", N[N.gap > 0]), ("production, gap > 0", O[O.gap > 0]), ("new, home/away", picks(D, "new", (0, 2))), ("production, home/away", picks(D, "prod", (0, 2)))): print(slope(b, n))
        print("\n3. Agreement: same match and side")
        for t in (0, .05, .10):
            a, b = N[N.gap > t], O[O.gap > t]; ka, kb = set(zip(a.match, a.side)), set(zip(b.match, b.side)); fa = np.array([k in kb for k in zip(a.match, a.side)], bool); fb = np.array([k in ka for k in zip(b.match, b.side)], bool)
            for n, z in (("both", a[fa]), ("only new", a[~fa]), ("only production", b[~fb])): print(line(f">{t:.0%} {n}", z))
        print("\n4. Splits")
        for m, b in (("new", N), ("production", O)):
            for t in (0, .05):
                z = b[b.gap > t]; print(f" {m}, gap > {t:.0%}")
                for k, g in z.groupby("book"): print(line(k, g))
                for n, g in (("odds under 2", z[z.odds < 2]), ("odds 2-4", z[(z.odds >= 2) & (z.odds <= 4)]), ("odds over 4", z[z.odds > 4])): print(line(n, g))
                for i, n in enumerate(("home", "draw", "away")): print(line(n, z[z.side == i]))
                if p == "2026":
                    for k, g in z.groupby(["book", "live"]): print(line(f"{k[0]} {'captured live' if k[1] else 'archive'}", g))
                for k, g in z.groupby("season", sort=False): print(line(str(k), g))
    print("\n######## 5. 2024-25 with archived Betano prices cut to an 8.4% margin"); D = DD["2024-25"]; sizes(D, cut=True, full=False)
    for m in ("new", "prod"): print(slope(picks(D, m, cut=True), m))
    A = pd.concat(DD.values(), ignore_index=True)
    print("\n######## 6. Walk-forward threshold: best total CLV over all earlier tournaments, scored on the next")
    for cut in (False, True):
        print(f"\n prices {'cut to 8.4% (archived Betano, both periods)' if cut else 'as stored'}"); Z = {}
        for m in ("new", "prod"): print(f" {m}"); Z[m] = walk(A, m, cut)
        print(paired(Z["new"], Z["prod"], "walk-forward"))


if __name__ == "__main__":
    build(sys.argv[2]) if sys.argv[1:2] == ["build"] else main()
