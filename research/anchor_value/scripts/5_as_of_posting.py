import sys,os,time; sys.path.insert(0,"research/ligamx_calibration/scripts")
from lib import *
from betmodel.dates import local_matchday, parse_date_only_series
from betmodel.odds.reduce import collapse_opens
from multiprocessing import Pool
S=os.environ["S"]; L="ligamx"; cfg=load_league(L); A=pd.read_csv(f"data/{L}/matches.csv",low_memory=False); A["_d"]=parse_date_only_series(A["Date"])
def one(a):
    ix,day,tag,date_fmt=a; day=pd.Timestamp(day); t=A[(A._d<day)|(A.index==ix)].copy(); t.loc[ix,"Date"]=day.strftime(date_fmt); p=f"{S}/asof/{tag}_{ix}.csv"; t.drop(columns="_d").to_csv(p,index=False)
    try:
        o=wf.predict(L,cfg,str(day.date()),matches_path=p); o=o[(o.Home==A.Home[ix])&(o.Away==A.Away[ix])]; return ix,tag,(tuple(o[["raw_h","raw_d","raw_a"]].iloc[-1]) if len(o) else None)
    finally: os.remove(p)
if __name__=="__main__":
    opens=collapse_opens(L,cfg); F=pd.read_pickle(f"{S}/M_{L}.pkl"); F=F[F.close.notna()&F.mkt.notna()&(F._day>=os.environ.get("START","2026-07-15"))]; jobs=[]; meta={}
    s=str(A.Date.iloc[-1]); fmt="%d/%m/%Y" if "/" in s else "%Y-%m-%d"; print("date format",s,fmt)
    for ix,r in F.iterrows():
        ko=pd.to_datetime(r.kickoff_utc,utc=True,errors="coerce")
        if pd.isna(ko): continue
        day=local_matchday(ko.to_pydatetime(),cfg.timezone); p,q=[opens.get((r.Home,r.Away,day,b)) for b in("pinnacle","duel")]
        if q is None: continue
        assert A.Home[ix]==r.Home and A.Away[ix]==r.Away
        T=lambda z:(z["home_odds"],z["draw_odds"],z["away_odds"]); d=lambda z:min(pd.Timestamp(z["captured_at"]).tz_convert(cfg.timezone).tz_localize(None).normalize(),r._day)
        meta[ix]=dict(fx=f"{r.Home} v {r.Away} {day}",o=T(q),a=T(p) if p else None,lead=(p["captured_at"]-q["captured_at"]).total_seconds()/3600 if p else np.nan,final=tuple(r.raw),close=r.close,res="HDA".index(r.Res),gap=(r._day-d(q)).days)
        jobs.append((ix,d(q),"post",fmt)); 
        if p: jobs.append((ix,d(p),"land",fmt))
    t=time.time()
    with Pool(6) as P:
        for ix,tag,v in P.imap_unordered(one,jobs,chunksize=2): meta[ix][tag]=v
    D=pd.DataFrame(meta.values()); D.to_pickle(f"{S}/asof.pkl"); print(len(jobs),"refits",round(time.time()-t),"s; unpriced",D.post.isna().sum())
    sl=lambda p:lg(p[0]/(p[0]+p[2])); rng=np.random.default_rng(3); w=cfg.signals.debias.pool_weight
    print("model share shift, posting-day fit vs match-day fit: sd",np.std([sl(a)-sl(b) for a,b in zip(D.post,D.final) if a]).round(3))
    def go(Z,k,t):
        v=[]
        for _,r in Z.iterrows():
            m=r[k.split("+")[0]]
            if m is None or (("+" in k) and r.a is None): continue
            if "+" in k: m=debias.pool(m,r.a,w)
            e,i=max((m[i]*r.o[i]-1,i) for i in(0,2))
            if e>t: v.append((r.close[i]*r.o[i]-1,r.o[i]*(r.res==i)-1,r.fx))
        return pd.DataFrame(v,columns=["clv","pl","fx"])
    for g,Z in(("Duel first",D[D.lead>.5]),("Pinnacle first",D[D.lead<=.5]),("no Pinnacle opener",D[D.lead.isna()])):
        Y=Z[Z.post.notna()]
        for k in("final","post"):
            dx=np.array([sl(m)-sl(devig(o)) for m,o in zip(Y[k],Y.o)]); dy=np.array([sl(c)-sl(devig(o)) for c,o in zip(Y.close,Y.o)]); bs=[(lambda i:(dx[i]@dy[i])/(dx[i]@dx[i]))(rng.integers(0,len(dx),len(dx))) for _ in range(3000)]
            print(f"{g:19} {k:6} n{len(Y)} toward model {(dx@dy)/(dx@dx):+.2f} [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}]")
        for k in("final","post","final+pin","land+pin"):
            for t in(.05,.10):
                b=go(Z,k,t)
                if len(b)<3: continue
                x=np.sort(b.clv.to_numpy()); lo,hi=boot(x); print(f"   {k:9}>{t:.2f} n{len(b):3d} CLV {x.mean():+.3f} [{lo:+.3f},{hi:+.3f}] median {np.median(x):+.3f} without best {x[:-1].mean():+.3f} positive {(x>0).mean():.0%} PL {b.pl.sum():+.1f}")
