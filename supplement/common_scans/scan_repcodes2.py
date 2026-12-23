import numpy as np, json, time
from scan_repcodes import code_B, sample_channels
rng=np.random.default_rng(11); chans=sample_channels(1500,rng)
rs=np.r_[np.linspace(0,0.98,400),1-np.logspace(-2,-6,80)]; eps=1-rs**2
out={}
for m in (3,5,7,9):
    t0=time.time(); mx=-1; mxn=-np.inf; arg=None; kinds={}
    for kind,p in chans:
        for ax in range(3):
            U,K=code_B(p,m,ax,rs); B=np.minimum(U,K); g=(B-1)/eps
            if B.max()-1>mx: mx=B.max()-1
            j=int(np.argmax(g))
            if g[j]>mxn: mxn=g[j]; arg=(kind,list(np.round(p,4)),'xyz'[ax],float(rs[j]))
            kinds[kind]=kinds.get(kind,0)+1
    out[m]=dict(channels=len(chans),max_B_minus_1=mx,max_normalized=(mxn),at=arg)
    print(f"m={m}: {len(chans)} channels ({ {k:v//3 for k,v in kinds.items()} }) x 3 axes x {len(rs)} r: max(B-1) = {mx:.3e}; max (B-1)/(1-r^2) = {mxn:.4f} at {arg} [{time.time()-t0:.0f}s]",flush=True)
json.dump({str(k):v for k,v in out.items()},open('scan_repcodes.json','w'),indent=1,default=str)
