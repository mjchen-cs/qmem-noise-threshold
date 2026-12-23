import os
import sys, numpy as np, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'supplement', 'common_scans'))
from scan_repcodes import code_B
rng=np.random.default_rng(3)
rs=np.linspace(0,0.9999,301)
def p_of(v): return np.array([1+v.sum(),1+v[0]-v[1]-v[2],1-v[0]+v[1]-v[2],1-v[0]-v[1]+v[2]])/4
chans=[]
while len(chans)<3000:
    v=rng.normal(size=3); v/=np.linalg.norm(v); v*=rng.uniform(0.9,1)**(1/3) if rng.uniform()<0.3 else 1
    p=p_of(v)
    if p.min()>=0: chans.append(p)
# Newton-like family on the sphere: lambda=(a,a,c), 2a^2+c^2=1
for a in np.linspace(0,2/3,200):
    c=np.sqrt(max(0,1-2*a*a)); p=np.maximum(p_of(np.array([a,a,c])),0); chans.append(p/p.sum())
maxU=np.full(len(rs),-1.0); maxK=np.full(len(rs),-1.0); maxB=np.full(len(rs),-1.0)
for p in chans:
    for ax in range(3):
        U,K=code_B(p,3,ax,rs); maxU=np.maximum(maxU,U); maxK=np.maximum(maxK,K); maxB=np.maximum(maxB,np.minimum(U,K))
print("r where max Petz first >1:",rs[np.argmax(maxK>1+1e-12)], " r where max U <=1 from:", rs[np.where(maxU>1+1e-12)[0].max()+1] if (maxU>1+1e-12).any() else 'always')
print("max U at r=0..0.8:",maxU[rs<=0.8].max()," max Petz r>=0.8:",maxK[rs>=0.8].max(), "max B overall", maxB.max())
# 2-D map on the family (a,a,c) sphere, axis x: margin of each bound
A=np.linspace(0,2/3,161); Umap=[];Kmap=[]
for a in A:
    c=np.sqrt(max(0,1-2*a*a)); pp=np.maximum(p_of(np.array([a,a,c])),0); U,K=code_B(pp/pp.sum(),3,0,rs); Umap.append(U); Kmap.append(K)
json.dump(dict(rs=rs.tolist(),maxU=maxU.tolist(),maxK=maxK.tolist(),maxB=maxB.tolist(),A=A.tolist(),U=np.array(Umap).tolist(),K=np.array(Kmap).tolist(),nchan=len(chans)),open('relay.json','w'))
