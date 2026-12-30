"""One test bench for every Liga MX model experiment. See BRIEF.md.

A candidate is a function

    predict(past, fixtures, day) -> array (len(fixtures), 3) of P(home, draw, away)

`past` holds only matches played strictly before `day`, the freeze day:
    _day Season Round Home Away HG AG HxG AxG Res   and  HExpG+ AExpG+ (0.5/0.5 blend)
    close_h close_d close_a   Pinnacle's no-vig close (NaN if none), close_margin
    pure_h pure_d pure_a      what the pure production model said on that match's own day
`fixtures` holds only _day Season Round Home Away. A row of NaN means "cannot price it"
and is replaced by production's price, so every candidate is scored on the same matches.

    from lab import Lab
    lab = Lab()
    lab.score(predict, track="t1", name="ridge", config={"lam": 2})
    lab.production(xi=.003), lab.production(correction=False)   # ready-made candidates

2026 is absent from everything unless LIGAMX_HOLDOUT=1, which only the final run sets.
"""
import dataclasses, json, logging, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(os.path.join(HERE, "..", ".."))
os.chdir(R); sys.path[:0] = [R + "/src", R + "/scripts", R + "/research/soft_book_score"]
import walkforward as wf  # noqa: E402
from score import triple, kl, kl_parts, boot, devig, to, Outcome, collapse_opens, local_matchday, recompute, load_league  # noqa: E402
logging.disable(logging.WARNING)
HOLDOUT = os.environ.get("LIGAMX_HOLDOUT") == "1"
MIN_EVIDENCE = 15
PAST = ["_day", "Season", "Round", "Home", "Away", "HG", "AG", "HxG", "AxG", "Res", "Date", "HExpG+", "AExpG+",
        "close_h", "close_d", "close_a", "close_margin", "pure_h", "pure_d", "pure_a"]
FIX = ["_day", "Season", "Round", "Home", "Away"]


class Lab:
    def __init__(self):
        self.cfg = load_league("ligamx")
        f, _ = recompute(pd.read_csv("data/ligamx/matches.csv", low_memory=False), self.cfg)
        h = to.played_history(f)
        if not HOLDOUT:
            h = h[h._day < "2026-01-01"]
        c = [triple(r, "pinnacle", "close") for _, r in h.iterrows()]
        for i, x in enumerate("hda"):
            h[f"close_{x}"] = [devig(o)[i] if o else np.nan for o in c]
        h["close_margin"] = [sum(1 / v for v in o) - 1 if o else np.nan for o in c]
        for x in ("HExpG+", "AExpG+", "HG", "AG", "HxG", "AxG"):
            h[x] = pd.to_numeric(h[x], errors="coerce")
        pure = to.walk_forward(h, self.cfg, sorted(h._day.unique()), [])
        for x in "hda":
            h[f"pure_{x}"] = pure[f"raw_{x}"]
        self.h = h
        opens = collapse_opens("ligamx", self.cfg); freeze, best = {}, {}
        for ix, r in h.iterrows():
            ko = pd.to_datetime(r.get("kickoff_utc"), utc=True, errors="coerce"); d = r._day - pd.Timedelta(days=7); quotes = []
            for b in ("betano", "duel"):
                rec = opens.get((r.Home, r.Away, local_matchday(ko.to_pydatetime(), self.cfg.timezone), b)) if pd.notna(ko) else None
                if rec:
                    d = min(d, rec["captured_at"].tz_convert(self.cfg.timezone).tz_localize(None).normalize())
                    quotes.append((rec["home_odds"], rec["draw_odds"], rec["away_odds"]))
                elif triple(r, b, "open"):
                    quotes.append(triple(r, b, "open"))
            freeze[ix] = d; best[ix] = tuple(np.max(quotes, axis=0)) if quotes else None
        lo, hi = ("2026-01-01", "2027-01-01") if HOLDOUT else ("2024-01-01", "2026-01-01")
        T = h[(h._day >= lo) & (h._day < hi)].copy()
        T["freeze"] = pd.Series(freeze); T["best"] = pd.Series(best)
        T["week"] = T._day.dt.to_period("W").astype(str)
        self.T = T; self._ev = {}
        self.base = self.run(self.production())
        keep = np.isfinite(self.base).all(1) & np.array([self._ev.get(i, 0) >= MIN_EVIDENCE for i in T.index])
        self.T = T[keep]; self.base = self.base[keep]

    # ---- candidates production already knows how to build
    def production(self, *, correction=True, xi=None, blend=None, shrink=None, lookback=None,
                   off_xi=None, off_lam=None, off_window=None):
        """The shipped recipe with any setting replaced. Residuals are rebuilt to match."""
        cfg = wf.configure(self.cfg, xi=xi, blend=blend, shrink=shrink); m = cfg.model; t = m.team_offset
        t = dataclasses.replace(t, xi=off_xi or t.xi, lam=t.lam if off_lam is None else off_lam, window_months=off_window or t.window_months)
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(m, team_offset=t, lookback_months=lookback or m.lookback_months))
        def target(f):
            b = cfg.model.xg_blend; f = f.copy()
            f["HExpG+"] = b.xg * f.HxG + b.goals * f.HG; f["AExpG+"] = b.xg * f.AxG + b.goals * f.AG; return f
        H = target(self.h); same = xi is None and blend is None and shrink is None and lookback is None
        raw = self.h[["pure_h", "pure_d", "pure_a"]].set_axis(["raw_h", "raw_d", "raw_a"], axis=1).dropna() if same else \
            to.walk_forward(H, cfg, sorted(H._day.unique()), [])[["raw_h", "raw_d", "raw_a"]]
        res = to.residuals(self.h, raw, cfg)
        def predict(past, fixtures, day):
            x = fixtures.copy(); x["_day"] = day; x["Date"] = day.strftime("%Y-%m-%d"); x["HExpG+"] = x["AExpG+"] = 0.0
            past = target(past); past["Date"] = past._day.dt.strftime("%Y-%m-%d")
            p = to.walk_forward(pd.concat([past, x]), cfg, [day], []); out = np.full((len(x), 3), np.nan)
            off = to.estimate(res, day, t) if correction else to.Offsets()
            for k, ix in enumerate(x.index):
                if ix in p.index:
                    r = p.loc[ix]; self._ev[ix] = r.evidence
                    o = off.adjust(Outcome(r.raw_h, r.raw_d, r.raw_a), x.Home[ix], x.Away[ix]); out[k] = (o.home, o.draw, o.away)
            return out
        return predict

    # ---- running and scoring
    def run(self, predict):
        out = pd.DataFrame(np.nan, index=self.T.index, columns=list("hda"), dtype=float)
        for day, g in self.T.groupby("freeze"):
            p = np.asarray(predict(self.h.loc[self.h._day < day, PAST].copy(), g[FIX].copy(), pd.Timestamp(day)), float)
            assert p.shape == (len(g), 3), p.shape
            out.loc[g.index] = p
        return out.to_numpy()

    def metrics(self, P, ref=None):
        T = self.T; ref = self.base if ref is None else ref
        P = np.where(np.isfinite(P).all(1)[:, None], P, self.base); P = np.clip(P, 1e-6, 1); P = P / P.sum(1, keepdims=True)
        C = T[["close_h", "close_d", "close_a"]].to_numpy(); ok = np.isfinite(C).all(1) & (T.close_margin.to_numpy() <= .05)
        k = lambda Q: np.array([kl(c, q) if o else np.nan for c, q, o in zip(C, Q, ok)])
        a, b = k(P), k(ref); d = a - b; r = T.Res.map({"H": 0, "D": 1, "A": 2}).to_numpy(); n = np.arange(len(T))
        ll = -np.log(P[n, r]) + np.log(ref[n, r]); w = T.week.to_numpy(); lo, hi = boot(d[ok], w[ok]); l2, h2 = boot(ll, w)
        parts = np.array([kl_parts(c, q) for c, q in zip(C[ok], P[ok])]).mean(0); s = T.Season.to_numpy()
        m = dict(n=int(ok.sum()), kl=a[ok].mean(), kl_production=b[ok].mean(), diff=d[ok].mean(), ci=[lo, hi], draw_part=parts[0], split_part=parts[1],
                 by_tournament={x: d[ok & (s == x)].mean() for x in pd.unique(s) if (ok & (s == x)).any()}, n_results=len(T), logloss=-np.log(P[n, r]).mean(), logloss_diff=ll.mean(), logloss_ci=[l2, h2])
        bets = {}
        for gap in (0., .05, .10):
            v = []
            for p, c, o, res, week, good in zip(P, C, T.best, r, w, ok):
                if o is None or not good: continue
                e = p * np.array(o) - 1; i = int(e.argmax())
                if e[i] > gap: v.append((c[i] * o[i] - 1, o[i] * (res == i) - 1, week))
            if len(v) > 4:
                v = pd.DataFrame(v, columns=["clv", "pl", "w"]); bets[f">{gap:.0%}"] = dict(n=len(v), clv=v.clv.mean(), ci=list(boot(v.clv, v.w)), pl=v.pl.sum())
        m["bets"] = bets
        return m

    def score(self, predict, *, track, name, config, quiet=False, ref=None):
        """Run, print one block, and append the configuration and its result to results/<track>.jsonl."""
        t = time.time(); P = self.run(predict) if callable(predict) else predict; m = self.metrics(P, ref)
        rnd = lambda x: {k: rnd(v) for k, v in x.items()} if isinstance(x, dict) else [rnd(v) for v in x] if isinstance(x, (list, tuple)) else round(float(x), 4) if isinstance(x, (float, np.floating)) else x
        m = rnd(m); rec = dict(name=name, config=config, holdout=HOLDOUT, seconds=round(time.time() - t, 1), **m)
        with open(os.path.join(HERE, "results", f"{track}.jsonl"), "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        if not quiet:
            wins = sum(v < 0 for v in m["by_tournament"].values())
            print(f"{name:34} KL {m['kl']:6.2f} vs {m['kl_production']:.2f}  diff {m['diff']:+.2f} [{m['ci'][0]:+.2f},{m['ci'][1]:+.2f}] better in {wins}/{len(m['by_tournament'])}"
                  f" | draw {m['draw_part']:.1f} split {m['split_part']:.1f} | logloss {m['logloss_diff']:+.4f} | bets>5% {m['bets'].get('>5%')}", flush=True)
        return P, m


if __name__ == "__main__":
    t = time.time(); L = Lab(); print("ready", round(time.time() - t, 1), "s", len(L.T), "matches")
    L.score(L.base, track="baseline", name="production", config="leagues/ligamx.yml")
    L.score(L.production(correction=False), track="baseline", name="pure (no market data)", config="correction off")
