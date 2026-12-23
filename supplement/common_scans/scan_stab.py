import numpy as np, json, time
from scan_repcodes import block_u, block_P, sample_channels
from stab_classes import build, classes
rng=np.random.default_rng(23); chans=sample_channels(100,rng)
rs=np.r_[np.linspace(0,0.98,200),1-np.logspace(-2,-6,40)]; out={}
for code in ('513','713'):
    ent,n=build(code); t0=time.time(); mx=-1; arg=None; mxK=-1
    for kind,p in chans:
        cl=classes(p,ent)
        for ax in range(3):
            U=0;K=0
            for _,w,N in cl:
                lam=N/w; l=np.clip(lam[ax],-1+1e-15,1-1e-15); q=lam@lam-lam[ax]**2
                U=U+w*block_u(rs,l,q)/2; K=K+w*block_P(rs,l,q)/2
            B=np.minimum(U,K); j=int(np.argmax(B)); mxK=max(mxK,K.max())
            if B[j]>mx: mx=B[j]; arg=(kind,list(np.round(p,4)),'xyz'[ax],float(rs[j]))
    out[code]=dict(channels=len(chans),max_B=mx,at=arg,max_Petz=mxK)
    print(f"[[{n},1,3]]: {len(chans)} channels x 3 axes x {len(rs)} r: max B = {mx:.12f} at {arg}; max Petz alone {mxK:.5f} [{time.time()-t0:.0f}s]",flush=True)
json.dump(out,open('scan_stab.json','w'),indent=1,default=str)
