import os
import sys, numpy as np, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'supplement', 'common_scans'))
from gen_blocks import letters
from block_model import kfold
from gen_test import best
from scan_repcodes import block_u
r=0.5415136904655921; lam=(-0.1629,-0.5853,0.4283)
w,L=letters(r,lam); w=w.astype(complex); L=[x.astype(complex) for x in L]
U1,v1=best(w,L,R=20); tw=np.trace(w).real
print("V1",v1,"normalized",v1/tw)
l=lam[2]; q=lam[0]**2+lam[1]**2; u=float(block_u(np.array([r]),l,q)[0]); print("relaxed u (normalized)",u)
vals=[v1]
for k in (2,3):
    W,DD=kfold(w,L,k); U0=U1
    for _ in range(k-1): U0=np.kron(U0,U1)
    _,v=best(W,DD,U0,R=6); vals.append(v); print(k,"ratio",v/v1**k)
out=dict(r=r,lam=lam,V1=v1,tw=tw,u=u,ratios=[vals[k-1]/v1**k for k in (1,2,3)],ratio4_cert=1.0000238257365675)
# dichotomy map on the threshold sphere q = 1 - l^2: (C) margin and C=tau^2-c'^2
R=np.linspace(0,0.999,300); Lg=np.linspace(0,0.999,300); Cm=np.zeros((300,300)); Cd=np.zeros((300,300))
for i,rr in enumerate(R):
    for j,ll in enumerate(Lg):
        qq=1-ll*ll; t0=(rr+ll)/(1+rr*ll); t1=(ll-rr)/(1-rr*ll); D=1-rr*rr*ll*ll; cp2=(1-rr*rr)*qq/D; h=1+t0*t1
        Cm[i,j]=np.sqrt((1+t0*t0)*(1+t1*t1))-(abs(h)+2*cp2); Cd[i,j]=((t0-t1)/2)**2-cp2
out.update(R=R.tolist(),Lg=Lg.tolist(),Cmargin=Cm.tolist(),Cdich=Cd.tolist())
json.dump(out,open('gain.json','w'))
