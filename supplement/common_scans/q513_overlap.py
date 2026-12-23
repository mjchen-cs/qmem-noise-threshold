import numpy as np, sys
from scan_repcodes import block_u, block_P
from stab_classes import build, classes
ent,n=build('513'); rng=np.random.default_rng(4)
rs=np.linspace(0,0.9999,201)
def p_of(v): return np.array([1+v.sum(),1+v[0]-v[1]-v[2],1-v[0]+v[1]-v[2],1-v[0]-v[1]+v[2]])/4
chans=[]
while len(chans)<600:
    v=rng.normal(size=3); v/=np.linalg.norm(v); v*=1 if rng.uniform()<0.6 else rng.uniform(0.7,1)**(1/3)
    p=p_of(v)
    if p.min()>=0: chans.append(p)
for a in np.linspace(0,2/3,40):
    c=np.sqrt(max(0,1-2*a*a)); p=np.maximum(p_of(np.array([a,a,c])),0); chans.append(p/p.sum())
mU=np.full(len(rs),-9.); mK=np.full(len(rs),-9.); mB=np.full(len(rs),-9.); axes_seen={}
for p in chans:
    cl=classes(p,ent)
    for ax in range(3):
        U=0;K=0
        for _,w,N in cl:
            lam=N/w; l=np.clip(lam[ax],-1+1e-15,1-1e-15); q=lam@lam-lam[ax]**2
            U=U+w*block_u(rs,l,q)/2; K=K+w*block_P(rs,l,q)/2
        mU=np.maximum(mU,U); mK=np.maximum(mK,K); mB=np.maximum(mB,np.minimum(U,K))
bad_U=rs[mU>1+1e-9]; bad_K=rs[mK>1+1e-9]
print(f"{len(chans)} channels x 3 axes")
print("U>1 for r in", (bad_U.min(),bad_U.max()) if len(bad_U) else None, " max U-1 =",(mU-1).max())
print("Petz>1 for r in", (bad_K.min(),bad_K.max()) if len(bad_K) else None, " max K-1 =",(mK-1).max())
print("max min(U,K)-1 =",(mB-1).max())
lo=bad_U.max() if len(bad_U) else 0; hi=bad_K.min() if len(bad_K) else 1
print("overlap band where both <=1 for every channel: r in",(lo,hi))
print("classes per channel:",len(classes(chans[0],ent)))
