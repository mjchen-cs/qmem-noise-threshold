import os
# Fig A data: Newton memory (m=3 bit-flip code, lambda=(2/3,2/3,1/3), GHZ coherence r=63/65) on n sites.
# K (Petz) multiplicative; K_m(n) = K^n E[sech(S_n/2)]; K_c(n) <= U^n (relaxed certificate) and numerical K_c(1).
import sys, numpy as np, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'supplement', 'common_scans'))
from d1_concat import inner_classes
from collective import sector_states, sector_ops, bounds
from collective_fast import optimize
r=63/65; probs=[2/3,1/6,1/6,0.0]   # pI,pX,pY,pZ for lambda=(2/3,2/3,1/3)
lam=np.array([probs[0]+probs[1]-probs[2]-probs[3],probs[0]-probs[1]+probs[2]-probs[3],probs[0]-probs[1]-probs[2]+probs[3]]); print("lambda",lam)
cl=inner_classes(3,probs); classes=[(w,pr) for w,pr,l in cl]
masses=[]; xs=[]; Kp=Km=0; Kc1=0; rng=np.random.default_rng(0)
for w,rho in sector_states(classes,r,1):
    w0,Ds=sector_ops(rho,1); s,p=bounds(w0,Ds); Kp+=p/2; Km+=s/2
    Kc1+=optimize(w0,Ds,8,rng)/2
    q,V=np.linalg.eigh(w0)
    for D in Ds:
        Db=np.abs(V.conj().T@D@V)**2
        for a in range(4):
            for b in range(4):
                if q[a]>1e-15 and q[b]>1e-15 and Db[a,b]>1e-30:
                    masses.append(Db[a,b]/np.sqrt(q[a]*q[b])/2); xs.append(np.log(q[a]/q[b]))
masses=np.array(masses); xs=np.array(xs)
print("Petz K =",Kp," sum masses",masses.sum()," K_m(1) =",Km," check sech:",(masses*1/np.cosh(xs/2)).sum()," K_c(1) numeric =",Kc1)
# relaxed bound per site, Petz per site from the closed forms (axis: Schmidt axis of the logical qubit)
from scan_repcodes import code_B
for ax in range(3):
    U,K=code_B(np.array(probs),3,ax,np.array([r])); print("axis",ax,"U",U,"Petz closed form",K)
# K_m(n) by exact distribution of S_n on a lattice: x values are combos of few logs -> use characteristic convolution on grid
P=masses/masses.sum(); vals,inv=np.unique(np.round(xs,12),return_inverse=True); pv=np.bincount(inv,weights=P)
print("distinct log-ratios:",vals, pv)
h=1e-3; grid=np.round(vals/h).astype(int); print("grid check",np.max(np.abs(grid*h-vals)))
