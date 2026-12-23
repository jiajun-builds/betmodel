import sys,os; sys.path.insert(0,"research/ligamx_calibration/scripts")
from lib import *
from betmodel.dates import local_matchday
from betmodel.odds.reduce import collapse_opens
S=os.environ["S"]; rng=np.random.default_rng(2); sl=lambda p:lg(p[0]/(p[0]+p[2])); kl=lambda p,q:(q*np.log(q/p)).sum()
def ci(f,n,N=3000):
    v=[f(rng.integers(0,n,n)) for _ in range(N)]; return f"[{np.nanpercentile(v,2.5):+.3f},{np.nanpercentile(v,97.5):+.3f}]"
for L,bk in(("ligamx","duel"),("csl","duel"),("csl","onexbet")):
    cfg=load_league(L); opens=collapse_opens(L,cfg); F=pd.read_pickle(f"{S}/M_{L}.pkl"); F=F[F.close.notna()&F.mkt.notna()&(F._day>=os.environ.get("START","2026-07-15"))]; R=[]
    for _,r in F.iterrows():
        ko=pd.to_datetime(r.kickoff_utc,utc=True,errors="coerce")
        if pd.isna(ko): continue
        day=local_matchday(ko.to_pydatetime(),cfg.timezone); p,q=opens.get((r.Home,r.Away,day,"pinnacle")),opens.get((r.Home,r.Away,day,bk))
        if p is None or q is None: continue
        T=lambda z:(z["home_odds"],z["draw_odds"],z["away_odds"]); o=np.array(T(q)); mg=(1/o).sum(); a=np.array(devig(T(p))); pl=np.array(debias.pool(tuple(r.raw),T(p),cfg.signals.debias.pool_weight))
        R.append(dict(fx=f"{r.Home} v {r.Away}",proven=wf._admitted_anchor(L,cfg,r,ko,opens) is not None,lead=(p["captured_at"]-q["captured_at"]).total_seconds()/3600,o=o,mg=mg,raw=r.raw,open=a,pool=pl,early=r.early,close=r.close,res="HDA".index(r.Res)))
    D=pd.DataFrame(R); D["first"]=D.lead>.5; print(f"\n=== {L} {bk}: {len(D)} fixtures, book first {D['first'].sum()}, of those proven anchors {(D['first']&D.proven).sum()}")
    X=lambda Z,k:np.array([sl(v) for v in Z[k]])
    for t,Z in(("all",D),("proven anchor only",D[D.proven])):
        for g in(True,False):
            Y=Z[Z["first"]==g]
            if len(Y)<8: continue
            b0=np.array([sl(devig(tuple(o))) for o in Y.o]); dx=X(Y,"raw")-b0; dy=X(Y,"close")-b0; po=X(Y,"open")-b0
            print(f"  {t:20}{'book first' if g else 'Pinnacle first':15} n{len(Y):3d} toward model {(dx@dy)/(dx@dx):+.2f} {ci(lambda i:(dx[i]@dy[i])/(dx[i]@dx[i]),len(Y))} | Duel-to-Pinnacle opener gap sd {po.std():.3f}")
    for g,Y in(("all",D),("book first",D[D["first"]]),("Pinnacle first",D[~D["first"]])):
        if len(Y)<8: continue
        d={k:np.array([kl(np.array(p),c) for p,c in zip(Y[k],Y.close)])*1000 for k in("raw","early","open","pool")}; e=d["pool"]-d["open"]
        print(f"  distance to close, {g:15} n{len(Y):3d}: model {d['raw'].mean():.1f} early {d['early'].mean():.1f} opener {d['open'].mean():.1f} pool {d['pool'].mean():.1f}; pool minus opener {e.mean():+.2f} {ci(lambda i:e[i].mean(),len(e))}")
    def pick(Z,k,t):
        out=[]
        for _,r in Z.iterrows():
            ev,i=max((r[k][i]*r.o[i]-1,i) for i in(0,2))
            if ev>t: out.append((r.fx,i,r.close[i]*r.o[i]-1,r.close[i]/(r.open[i]*r.mg)-1,r.pool[i]*r.o[i]-1,r.pool[i]/(r.open[i]*r.mg)-1,r.o[i]))
        return pd.DataFrame(out,columns=["fx","i","clv","clv_repriced","pool_ev","ev_repriced","odds"])
    for nm,Z in(("all fixtures",D),("book first",D[D["first"]]),("book first, proven",D[D["first"]&D.proven])):
        for k in("raw","early","open","pool"):
            b=pick(Z,k,.05)
            if len(b)<3: continue
            print(f"  {nm:19} {k:5}>.05 n{len(b):3d} CLV at posting {b.clv.mean():+.3f} {ci(lambda i:b.clv.to_numpy()[i].mean(),len(b))} | if the book had moved to Pinnacle's price {b.clv_repriced.mean():+.3f} {ci(lambda i:b.clv_repriced.to_numpy()[i].mean(),len(b))}, still >.05 EV {(b.ev_repriced>.05).sum()}")
    a,b=pick(D,"open",.05),pick(D,"pool",.05); sa,sb=set(zip(a.fx,a.i)),set(zip(b.fx,b.i)); print("  opener-only and pooled bets shared:",len(sa&sb),"opener only:",len(sa-sb),"pool only:",len(sb-sa))
