import sys,os,time; sys.path.insert(0,"research/ligamx_calibration/scripts")
from lib import *
l,start=sys.argv[1:3]; t=time.time(); F=wf.predict(l,load_league(l),start); F.to_pickle(f"{os.environ['S']}/P_{l}.pkl"); print(l,len(F),round(time.time()-t),"s",F._day.min(),F._day.max())
