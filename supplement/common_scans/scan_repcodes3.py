# Distribution of the normalized margin g = min_r (1-B)/(1-r^2) per (channel, axis); B = min(relaxed, Petz) per site.
import numpy as np, json
from scan_repcodes import code_B, sample_channels
rng=np.random.default_rng(11); chans=sample_channels(1500,rng)
rs=np.r_[np.linspace(0,0.98,400),1-np.logspace(-2,-6,80)]; eps=1-rs**2; out={}
for m in (3,5,7,9):
    g=[]; kinds=[]; mx=-1
    for kind,p in chans:
        for ax in range(3):
            U,K=code_B(p,m,ax,rs); B=np.minimum(U,K); g.append(float(np.min((1-B)/eps))); kinds.append(kind); mx=max(mx,B.max()-1)
    g=np.array(g); out[m]=dict(g=g.tolist(),kinds=kinds,max_B_minus_1=float(mx))
    print(m,len(chans),"channels; max(B-1)=%.2e; g: min %.3e, 1%% %.4f, median %.4f"%(mx,g.min(),np.quantile(g,0.01),np.median(g)))
json.dump(out,open('scan_repcodes_dist.json','w'))
