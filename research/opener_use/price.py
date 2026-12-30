#!/usr/bin/env python3
"""The model's prices at each decision time, cached in $OUT. Needs timeline.py first.

    PYTHONPATH=src OUT=<scratch dir> python research/opener_use/price.py ligamx|csl     (about a minute each)

For every match and moment: `v` is v2.0 as shipped; `A` lets the state-space view read the openers of other matches
already posted and not yet played; `B` lets the market rating read them too; `X` is A with those openers handed to
the wrong clubs. Moments: `own` just before the match's own Pinnacle opener, `soft` when the soft book posted, `early`
14 days before kickoff.
"""
import dataclasses, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from timeline import *  # noqa: E402,F403
from betmodel.models import auxiliary, ensemble as en  # noqa: E402

MOVE_SD = float(os.environ.get("MOVE_SD", 0.442))   # open-to-close move of log(home/away), CSL's 76 captured pairs
CLOSE_SD = load_league("ligamx").model.ensemble.state_space.close_sd
OPENER_VAR = CLOSE_SD ** 2 + MOVE_SD ** 2


def engine(league):
    cfg = load_league(league); ens = load_league("ligamx").model.ensemble; aux = ()
    if league == "csl":
        ens = dataclasses.replace(ens, enabled=True, locations={}, correction=dataclasses.replace(ens.correction, max_close_margin=.10))
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, ensemble=ens)); aux = auxiliary.load_enabled("csl", cfg)
    return cfg, en.Ensemble(pd.read_csv(paths.for_league(league).matches_csv, low_memory=False), cfg, aux)


def pool(a, b, w):
    p = np.exp(w * np.log(a) + (1 - w) * np.log(b)); return p / p.sum(-1, keepdims=True)


def views(E, fx, day, extra):
    """Both views, with `extra` openers (Home, Away, p_h, p_d, p_a) read by one or both."""
    s = E.settings; past = E._before(day); prod = E.production(fx, day)
    R = en.StateSpaceRating(set(past.Home) | set(past.Away), s.state_space).fit(past); plain = R.price(fx)
    for x in extra.itertuples():
        if x.Home in R.index and x.Away in R.index:
            d = np.zeros(R.n + 3); d[R.index[x.Home]], d[R.index[x.Away]], d[R.n] = 1., -1., 1.; R._read(d, np.log(x.p_h / x.p_a), OPENER_VAR)
    fed = R.price(fx); learned = E.correction(fx, day, prod); learned_fed = learned
    if len(extra):
        real, c = en.market_rating, s.correction
        # An opener is worth CLOSE_SD^2/OPENER_VAR of a close, which is what a close this old is worth.
        age = pd.Timedelta(days=round(np.log(OPENER_VAR / CLOSE_SD ** 2) / c.market_xi))
        rows = pd.DataFrame({"Home": extra.Home, "Away": extra.Away, "_day": day - age, "close_h": extra.p_h, "close_d": extra.p_d, "close_a": extra.p_a, "close_margin": 0.0})
        en.market_rating = lambda p, f, d, k: real(pd.concat([p, rows]), f, d, k)
        try: learned_fed = E.correction(fx, day, prod)
        finally: en.market_rating = real
    fill = lambda v: np.where(np.isfinite(v).all(1, keepdims=True), v, prod); w = s.state_space_weight
    return pool(fill(plain), fill(learned), w), pool(fill(fed), fill(learned), w), pool(fill(fed), fill(learned_fed), w)


def run(league, soft):
    t0 = time.time(); cfg, E = engine(league); T = pd.read_pickle(f"{os.environ['OUT']}/tl_{league}.pkl"); H = E.history
    ko = pd.to_datetime(H.kickoff_utc, utc=True, errors="coerce"); at = {(r.Home, r.Away, local_matchday(k.to_pydatetime(), cfg.timezone)): i for (i, r), k in zip(H.iterrows(), ko) if pd.notna(k)}
    T["ix"] = [at.get((r.home, r.away, r.matchday), -1) for r in T.itertuples()]; print(league, "not in the match table:", int((T.ix < 0).sum()), "(unplayed", int((T.kickoff > pd.Timestamp.now(tz='UTC')).sum()), ")")
    q = np.full((len(T), 3), np.nan); ok = T.pinnacle_h.notna(); q[ok] = [devig(tuple(v)) for v in T.loc[ok, ["pinnacle_h", "pinnacle_d", "pinnacle_a"]].to_numpy(float)]; T[["q_h", "q_d", "q_a"]] = q
    clubs = sorted(set(T.home)); rng = np.random.default_rng(1); wrong = dict(zip(clubs, np.roll(rng.permutation(clubs), 1)))
    xi, months = cfg.model.xi, cfg.model.lookback_months; P = T[T.ix >= 0].copy()
    P["res"] = ["HDA".index(H.Res[i]) for i in P.ix]; P["season"] = [str(H.Season[i]) for i in P.ix]; P["day"] = [H._day[i] for i in P.ix]
    for tag, when in (("own", P.pinnacle_held), ("soft", P[f"{soft}_at"]), ("early", P.kickoff - pd.Timedelta(days=14))):
        for name in "vABX":
            for s in "hda": P[f"{tag}_{name}_{s}"] = np.nan
        P[f"{tag}_n"] = 0
        for i, t in when.dropna().items():
            r = P.loc[i]; day = min(t.tz_convert(cfg.timezone).tz_localize(None).normalize(), r.day); fx = pd.DataFrame({"Home": [r.home], "Away": [r.away], "Round": [H.Round[r.ix]]})
            # Posted strictly before this moment, not yet played, and not this match.
            x = T[(T.pinnacle_held < t) & (T.kickoff > t) & T.q_h.notna() & (T.index != i)]; mine = x.home.isin([r.home, r.away]) | x.away.isin([r.home, r.away]); P.loc[i, f"{tag}_n"] = int(mine.sum())
            ex = pd.DataFrame({"Home": x.home, "Away": x.away, "p_h": x.q_h, "p_d": x.q_d, "p_a": x.q_a})
            v, A, B = views(E, fx, day, ex); W = views(E, fx, day, ex.assign(Home=ex.Home.map(wrong), Away=ex.Away.map(wrong)))[1] if len(ex) else v
            for name, p in zip("vABX", (v, A, B, W)): P.loc[i, [f"{tag}_{name}_{s}" for s in "hda"]] = p[0]
            if tag == "soft":
                past = E._before(day); past = past[past._day >= day - pd.DateOffset(months=months)]; w = np.exp(-xi * (day - past._day).dt.days)
                P.loc[i, "evidence"] = min(w[(past.Home == c) | (past.Away == c)].sum() for c in (r.home, r.away))
    P.to_pickle(f"{os.environ['OUT']}/pr_{league}_{soft}.pkl"); print(league, soft, len(P), f"{time.time()-t0:.0f}s | touched: own {(P.own_n > 0).sum()}, soft {(P.soft_n > 0).sum()}")


if __name__ == "__main__": run(sys.argv[1], {"ligamx": "duel", "csl": "onexbet"}[sys.argv[1]] if len(sys.argv) < 3 else sys.argv[2])
