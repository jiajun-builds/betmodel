#!/usr/bin/env python3
"""Scores the three tests in PLAN.md from what timeline.py, price.py and compare.py cached in $OUT.

    PYTHONPATH=src OUT=<scratch dir> python research/opener_use/study.py 1|2|3
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from betmodel.signals.ev import devig  # noqa: E402
OUT, DRAWS = os.environ["OUT"], 4000
rd = lambda n: pd.read_pickle(f"{OUT}/{n}.pkl")
arr = lambda T, c: T[[f"{c}{i}" for i in range(3)]].to_numpy(float)
hda = lambda T, c: T[[f"{c}_{s}" for s in "hda"]].to_numpy(float)
kl = lambda q, p: (q * np.log(q / p)).sum(1) * 1000
ll = lambda p, r: -np.log(p[np.arange(len(r)), r])


def novig(o, how="log"):
    if how == "log": return np.array([devig(tuple(v)) if np.isfinite(v).all() else (np.nan,) * 3 for v in o])
    return (1 / o) / (1 / o).sum(1, keepdims=True)


def pool(a, b, w):
    p = np.exp(np.reshape(w, (-1, 1)) * np.log(a) + (1 - np.reshape(w, (-1, 1))) * np.log(b)); return p / p.sum(1, keepdims=True)


def weeks(days, n=DRAWS):
    c, u = pd.factorize(pd.to_datetime(pd.Series(np.asarray(days))).dt.to_period("W").astype(str)); return np.random.default_rng(0).multinomial(len(u), np.full(len(u), 1 / len(u)), n)[:, c].astype(float)


def ci(x, W):
    s = W.sum(1); v = (W @ x)[s > 0] / s[s > 0]; return np.percentile(v, [2.5, 97.5]), v.std()


def say(name, d, W, f="+.2f", note=""):
    ok = np.isfinite(d); (lo, hi), se = ci(d[ok], W[:, ok]); v = "BETTER" if hi < 0 else "WORSE" if lo > 0 else "not separated"
    print(f"  {name:44} n{ok.sum():4d}  {d[ok].mean():{f}} [{lo:{f}}, {hi:{f}}]  {v}{note}"); return se


# --- test 1 ------------------------------------------------------------------------------------------------------

def ratios(p): return np.column_stack([np.log(p[:, 0] / p[:, 2]), np.log(p[:, 1] / np.sqrt(p[:, 0] * p[:, 2]))])


def fit(D, X, prior=None, sd=.20):
    """Weights on (model - opener), and on that times X, that best explain (close - opener); a prior is a mean."""
    g, y = ratios(D["M"]) - ratios(D["Q"]), (ratios(D["C"]) - ratios(D["Q"])).ravel(); Z = np.column_stack([g.ravel()] + ([(g * X[:, None]).ravel()] if X is not None else []))
    A, b = Z.T @ Z, Z.T @ y; free = np.linalg.solve(A + 1e-9 * np.eye(len(A)), b); s2 = ((y - Z @ free) ** 2).mean(); lam = np.zeros(len(A)) if prior is None else np.full(len(A), s2 / sd ** 2)
    if prior is None and X is not None: lam[1] = s2 / sd ** 2       # the slope starts from no effect
    return np.linalg.solve(A + np.diag(lam), b + lam * (np.zeros(len(A)) if prior is None else prior))


def table1(how="log", observed=False):
    T = pd.concat([rd("mvp_ligamx"), rd("mvp_csl")], ignore_index=True); T[["q0", "q1", "q2"]] = novig(arr(T, "o"), how); x = []
    for l, s in (("ligamx", "duel"), ("csl", "onexbet")): p = rd(f"pr_{l}_{s}"); x.append(p.assign(league=l)[["league", "home", "away", "day", "xc_h", "xc_d", "xc_a"]].rename(columns={"home": "Home", "away": "Away"}))
    T = T.merge(pd.concat(x), on=["league", "Home", "Away", "day"], how="left")
    T = T[np.isfinite(arr(T, "m")).all(1) & np.isfinite(arr(T, "c")).all(1) & (T.margin <= .10)].sort_values("day")
    return (T[(T.league == "csl") | (T.proof == "observed")] if observed else T).reset_index(drop=True)


def predict1(T, mcol="m"):
    """Each match from weights fitted on earlier weeks only: {candidate: probabilities}, and the weights used."""
    wk = T.day.dt.to_period("W").dt.start_time; M, Q, C = arr(T, mcol), arr(T, "q"), arr(T, "c"); L = np.log(np.clip(T.lead.to_numpy(float), .5, None) / 7); w = {k: np.full(len(T), np.nan) for k in "de"}
    sub = lambda i: dict(M=M[i], Q=Q[i], C=C[i])
    for s in sorted(wk.unique()):
        past, now = (wk < s).to_numpy(), (wk == s).to_numpy(); c = past & (T.league == "csl").to_numpy(); l = past & (T.league == "ligamx").to_numpy()
        if c.sum() < 100: continue
        cd, ce = fit(sub(c), None), fit(sub(c), L[c]); nc, nl = now & (T.league == "csl").to_numpy(), now & (T.league == "ligamx").to_numpy(); w["d"][nc] = cd[0]; w["e"][nc] = ce[0] + ce[1] * L[nc]
        ld, le = (fit(sub(l), None, cd), fit(sub(l), L[l], ce)) if l.sum() else (cd, ce); w["d"][nl] = ld[0]; w["e"][nl] = le[0] + le[1] * L[nl]
    ok = np.isfinite(w["d"]); return ok, dict(a=Q, b=M, c=pool(M, Q, .38), d=pool(M, Q, np.nan_to_num(w["d"])), e=pool(M, Q, np.nan_to_num(w["e"]))), w


NAMES = dict(b="b model alone", c="c fixed 0.38", d="d fitted weight", e="e weight by lead time")


def test1(T=None, mcol="m", brief=False):
    T = table1() if T is None else T; ok, P, w = predict1(T, mcol); C, X, r = arr(T, "c"), hda(T, "xc"), T.res.to_numpy()
    for l, n in (("ligamx", "Liga MX"), ("csl", "CSL")):
        k = ok & (T.league == l).to_numpy(); W = weeks(T.day[k]); print(f"\n{n}: {k.sum()} matches | opener's own distance to the close {kl(C[k], P['a'][k]).mean():.2f} | weight d {np.nanmean(w['d'][k]):.2f}, last {w['d'][k][-1]:.2f}; e from {np.nanmin(w['e'][k]):.2f} to {np.nanmax(w['e'][k]):.2f}")
        for c in "bcde":
            if brief and c != "d": continue
            say(f"{NAMES[c]} - opener, Pinnacle close", kl(C[k], P[c][k]) - kl(C[k], P["a"][k]), W); say("     exchange close", kl(X[k], P[c][k]) - kl(X[k], P["a"][k]), W)
            if not brief: say("     results, log loss", ll(P[c][k], r[k]) - ll(P["a"][k], r[k]), W, "+.4f")
        if brief: continue
        half = T.day[k].median(); x = kl(C[k], P["d"][k]) - kl(C[k], P["a"][k])
        for nm, h in (("d, first half", (T.day[k] <= half).to_numpy()), ("d, second half", (T.day[k] > half).to_numpy())): say(nm, x[h], W[:, h])
        L = T.lead[k].to_numpy(); G = ratios(P["b"][k]) - ratios(P["a"][k]); Y = ratios(C[k]) - ratios(P["a"][k]); Z = ratios(P["a"][k])[:, 0]
        for nm, h in (("opener up 5 days or less before", L <= 5), ("6 or 7 days", (L > 5) & (L <= 7)), ("8 days or more", L > 7)):
            if h.sum() > 12: s = W[:, h]; b = (s @ (G[h] * Y[h]).sum(1)) / (s @ (G[h] ** 2).sum(1)); print(f"     share of the gap to the model the close moved, {nm:32} n{h.sum():4d}  {(G[h]*Y[h]).sum()/(G[h]**2).sum():+.2f} [{np.nanpercentile(b, 2.5):+.2f}, {np.nanpercentile(b, 97.5):+.2f}]")
        y = ratios(C[k])[:, 0]; b = [np.polyfit(Z, y, 1, w=np.sqrt(v))[0] for v in W[:800]]; print(f"     diagnostic: slope of the close on the opener {np.polyfit(Z, y, 1)[0]:.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]  (1 = neither stretched nor squeezed)")


# --- test 2 ------------------------------------------------------------------------------------------------------

def test2():
    for l, b, n in (("ligamx", "duel", "Liga MX"), ("csl", "onexbet", "CSL")):
        T = rd(f"pr_{l}_{b}").sort_values("day").reset_index(drop=True); Q, C, X = novig(T[["pinnacle_h", "pinnacle_d", "pinnacle_a"]].to_numpy(float)), hda(T, "pc"), hda(T, "xc")
        for tag, nm in (("own", "just before the match's own Pinnacle opener"), ("soft", f"when {b} posted")):
            t = T.pinnacle_held if tag == "own" else T[f"{b}_at"]; before = (t.notna() & T.pinnacle_held.notna() & (T.pinnacle_held >= t)).to_numpy(); hit = before & (T[f"{tag}_n"] > 0).to_numpy()
            print(f"\n{n}, {nm}: {before.sum()} matches, {hit.sum()} with an unplayed opener for either club")
            if hit.sum() < 8: print("     too few to score"); continue
            v = hda(T, f"{tag}_v")
            for g, h in (("those matches", hit), ("all matches", before)):
                W = weeks(T.day[h])
                for c, nmc in (("A", "A state-space reads them"), ("B", "B market rating too"), ("X", "placebo, wrong clubs")):
                    p = hda(T, f"{tag}_{c}")
                    for y, ny in ((Q, "Pinnacle's opener"), (C, "Pinnacle's close"), (X, "exchange close")):
                        if c == "X" and ny != "Pinnacle's opener" or g == "all matches" and ny == "exchange close": continue
                        say(f"{nmc} - v2.0, {ny}" + (" (all)" if g == "all matches" else ""), (kl(y, p) - kl(y, v))[h], W)
            print(f"     v2.0's own distance on those matches: to the opener {np.nanmean(kl(Q, v)[hit]):.1f}, to the close {np.nanmean(kl(C, v)[hit]):.1f}")


# --- test 3 ------------------------------------------------------------------------------------------------------

def bets(T, prob, bar, b, idx):
    """The better of home and away at the soft opener, where price x prob - 1 clears the bar."""
    o = T[[f"{b}_h", f"{b}_d", f"{b}_a"]].to_numpy(float); g = o * prob - 1; g[:, 1] = -9; g = np.nan_to_num(g, nan=-9); s = g.argmax(1); i = np.arange(len(T)); c, x = hda(T, "pc"), hda(T, "xc")
    return pd.DataFrame(dict(i=i, day=T.day, match=T.home + " v " + T.away, side=s, gap=g[i, s], odds=o[i, s], clv=o[i, s] * c[i, s] - 1, xclv=o[i, s] * x[i, s] - 1, pl=o[i, s] * (T.res == s) - 1, q=o[i, s] * novig(T[["pinnacle_h", "pinnacle_d", "pinnacle_a"]].to_numpy(float))[i, s] - 1))[(g[i, s] > bar) & idx]


def show(name, B):
    G = B[B.clv.notna()]
    if len(G) < 4: print(f"  {name:58} {len(B):3d} bets  " + (f"CLV {G.clv.mean():+.1%} on {len(G)}" if len(G) else "none graded")); return
    W = weeks(G.day); (lo, hi), se = ci(G.clv.to_numpy(), W); top = G.clv.sort_values().iloc[:-1].mean(); x = G.xclv.dropna()
    need = int(np.ceil(7.84 * G.clv.var() / G.clv.mean() ** 2)) if G.clv.mean() else 0
    print(f"  {name:58} {len(B):3d} bets  CLV {G.clv.mean():+6.1%} [{lo:+.1%}, {hi:+.1%}] on {len(G)}, w/o best {top:+.1%}, exchange {x.mean():+.1%} on {len(x)}  P&L {B.pl.sum():+.1f}u  needs ~{need}")


def slope(name, B):
    G = B[B.clv.notna()]; W = weeks(G.day); b = [np.polyfit(G.gap, G.clv, 1, w=np.sqrt(v) + 1e-9)[0] for v in W[:800]]; m = np.polyfit(G.gap, G.clv, 1); print(f"  {name:58} {len(G):3d} matches  slope {m[0]:+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]  CLV at gap 0 {m[1]:+.1%}")


def test3(jobs=(("ligamx", "duel", "LIGA MX, DUEL"), ("csl", "onexbet", "CSL, 1XBET (extra sample)"), ("csl", "duel", "CSL, DUEL (extra sample)"))):
    for l, b, n in jobs:
        T = rd(f"pr_{l}_{b}"); T = T[T[f"{b}_at"].notna()].sort_values("day").reset_index(drop=True); M = hda(T, "soft_v"); Q = novig(T[["pinnacle_h", "pinnacle_d", "pinnacle_a"]].to_numpy(float)); Z = pool(M, Q, .38); has = np.isfinite(Q).all(1)
        rich = (T.evidence >= 15).to_numpy(); lag = (T.pinnacle_held - T[f"{b}_at"]).dt.total_seconds() / 60; stale, fresh = has & (lag > 5).to_numpy(), has & (lag <= 5).to_numpy(); up = has & (lag <= 0).to_numpy()
        print(f"\n=== {n}: {len(T)} openers, {has.sum()} with Pinnacle's; the soft price was old when Pinnacle opened on {stale.sum()}, fresh on {fresh.sum()} (Pinnacle already up on {up.sum()}) ===")
        for bar in (.03, .05, .10):
            print(f" bar {bar:.0%}"); E = bets(T, M, bar, b, rich); show("EARLY: model, as soon as the soft book posts", E)
            for nm, pr in (("opener", Q), ("mix", Z)):
                show(f"WAIT: {nm}, every old price survived", bets(T, pr, bar, b, rich & has)); show(f"WAIT: {nm}, no old price survived", bets(T, pr, bar, b, rich & fresh))
            C = E[has[E.i]]; show("CONFIRM: early bets the opener agrees with", C[C.q > 0]); show("         early bets the opener rejects", C[C.q <= 0])
            show("ALREADY OPEN: model alone", bets(T, M, bar, b, rich & fresh)); show("              opener alone", bets(T, Q, bar, b, rich & fresh)); show("              both agree", (lambda x: x[x.q > 0])(bets(T, M, bar, b, rich & fresh)))
        print(" every priced match, larger gap of home and away"); g = rich & has
        for nm, pr in (("model's gap", M), ("opener's gap", Q), ("mix's gap", Z)): slope(nm, bets(T, pr, -8, b, g))
        A = pd.concat([bets(T, M, -8, b, g)]); G = A[A.clv.notna()]; y, X2 = G.clv.to_numpy(), np.column_stack([np.ones(len(G)), G.gap, G.q]); W = weeks(G.day)[:800]; f = lambda v: np.linalg.lstsq(X2 * np.sqrt(v)[:, None], y * np.sqrt(v), rcond=None)[0]; bs = np.array([f(v) for v in W]); m = f(np.ones(len(G)))
        print(f"  both gaps together on the model's side: model {m[1]:+.2f} [{np.percentile(bs[:, 1], 2.5):+.2f}, {np.percentile(bs[:, 1], 97.5):+.2f}], opener {m[2]:+.2f} [{np.percentile(bs[:, 2], 2.5):+.2f}, {np.percentile(bs[:, 2], 97.5):+.2f}]  ({len(G)} matches)")


if __name__ == "__main__" and len(sys.argv) > 1: {"1": test1, "2": test2, "3": test3}[sys.argv[1]]()
