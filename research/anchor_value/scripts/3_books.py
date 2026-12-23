import sys,os; sys.path.insert(0,"research/ligamx_calibration/scripts")
from lib import *
S=os.environ["S"]; L=sys.argv[1]; F=pd.read_pickle(f"{S}/M_{L}.pkl"); F=F[F.close.notna()&F.mkt.notna()]
for bk in({"csl":["onexbet","duel"],"ligamx":["betano","duel"]}[L]):
    for lab,per in(("2024 (tuning year)",F._day<"2025-01-01"),("2025+",F._day>="2025-01-01")):
        X=F[per]; X=X[[triple(r,bk,"open") is not None for _,r in X.iterrows()]]
        if len(X)<25: continue
        O=[triple(r,bk,"open") for _,r in X.iterrows()]; mg=np.mean([sum(1/v for v in o)-1 for o in O])
        fairclose=np.array([max(c[i]*o[i]-1 for i in(0,2)) for c,o in zip(X.close,O)])
        print(f"\n{L} {bk} {lab}: {len(X)} openers, margin {mg:.1%}, Pinnacle opener on {X.open.notna().sum()}; truly +EV at close (>5%): {(fairclose>.05).mean():.0%}")
        for c in("raw","mkt","early","open","pool","pool_e"):
            ok=X[c].notna().to_numpy(); Y=X[ok]; OO=[o for o,k in zip(O,ok) if k]
            if len(Y)<25: continue
            b=[max((p[i]*o[i]-1,q[i]*o[i]-1,o[i]*(r=="HDA"[i])-1) for i in(0,2)) for p,q,o,r in zip(Y[c],Y.close,OO,Y.Res)]; b=np.array(b); s=[]
            for t in(.05,.10,.20):
                z=b[b[:,0]>t]; 
                if len(z)<4: s.append(f">{t:.2f}: n{len(z):3d}{'':34}"); continue
                lo,hi=boot(z[:,1]); s.append(f">{t:.2f}: n{len(z):3d} CLV {z[:,1].mean():+.3f} [{lo:+.3f},{hi:+.3f}] PL {z[:,2].sum():+5.1f}")
            print(f"  {c:6} (n{len(Y):3d}) "+" | ".join(s)+f"  corr(EV,CLV) {np.corrcoef(b[:,0],b[:,1])[0,1]:+.2f}")
