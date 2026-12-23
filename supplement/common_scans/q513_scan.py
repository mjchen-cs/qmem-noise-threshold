import sympy as sp, pickle, numpy as np, time
pI,pX,pY,pZ=sp.symbols('p_I p_X p_Y p_Z',nonnegative=True)
C=pickle.load(open('q513_classes.pkl','rb'))
# 4 distinct classes with multiplicity
seen={}; 
for syn,(w,N) in C.items():
    key=(w,tuple(sp.expand(x**2) for x in N)); seen.setdefault(key,[syn,0]); seen[key][1]+=1
fs=[]
for key,(syn,mult) in seen.items():
    w,N=C[syn]; fs.append((mult,sp.lambdify((pI,pX,pY,pZ),[w]+N,'numpy')))
def F_of(p,r,ax=2):
    tot=0; inball=True
    for mult,f in fs:
        w,*N=f(*p); w=np.asarray(w,float); N=np.array([np.asarray(x,float) for x in N])
        l=N[ax]/w; q=(N**2).sum(0)/w**2-l**2; D=1-r*r*l*l
        tot=tot+mult*w*((1-l*l)/D-q/np.sqrt(D))
    return tot
def p_of(v): return np.array([1+v[0]+v[1]+v[2],1+v[0]-v[1]-v[2],1-v[0]+v[1]-v[2],1-v[0]-v[1]+v[2]])/4
rng=np.random.default_rng(2); rs=np.r_[np.linspace(0,0.99,100),1-np.logspace(-2,-8,40),1.0]
V=rng.normal(size=(200000,3)); V/=np.linalg.norm(V,axis=1)[:,None]
rad=np.where(rng.uniform(size=len(V))<0.5,1.0,rng.uniform(size=len(V))**(1/3)); V*=rad[:,None]
P=p_of(V.T); ok=P.min(0)>=0; P=P[:,ok]; V=V[ok]
print("channels:",P.shape[1])
t=time.time(); Fmin=np.full(P.shape[1],np.inf); rarg=np.zeros(P.shape[1])
for r in rs:
    for ax in range(3):
        f=F_of(P,r,ax); upd=f<Fmin; Fmin=np.where(upd,f,Fmin); rarg=np.where(upd,r,rarg)
print(f"[{time.time()-t:.0f}s] min F over all = {Fmin.min():.3e}; number with F<0: {(Fmin<-1e-12).sum()}")
# where is F small? distance to the dephasing corners
corners=np.array([[1,0,0],[0,1,0],[0,0,1],[-1,0,0],[0,-1,0],[0,0,-1],[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])  # last 4: non-physical-ball points (|.|^2=3), for reference
dist=np.min(np.linalg.norm(V[:,None,:]-corners[None,:6,:],axis=2),axis=1)
for thr in (1e-1,3e-2,1e-2,3e-3):
    sel=Fmin<thr; print(f"F<{thr}: {sel.sum()} channels; max distance to a dephasing corner {dist[sel].max() if sel.any() else 0:.3f}; |lambda| range [{np.linalg.norm(V[sel],axis=1).min() if sel.any() else 0:.3f},1]; r at min {np.round(np.quantile(rarg[sel],[0,.5,1]),3) if sel.any() else '-'}")
# F/dist^k scaling near corners
near=dist<0.2
for k in (1,2):
    print(f"min F/dist^{k} near corners:",(Fmin[near]/dist[near]**k).min())

# ---- is F increasing in r?  DeltaF(r) = F(r)-F(0) >= 0 ?   and is it class-wise?
F0=np.min([F_of(P,0.0,ax) for ax in range(3)],axis=0)
print("F(0): min",F0.min()," (F(0) is axis independent:",np.ptp([F_of(P[:, :50],0.0,ax) for ax in range(3)],axis=0).max(),")")
worstD=np.inf; worst_cls=np.inf
for r in rs[1:]:
    for ax in range(3):
        d=F_of(P,r,ax)-F_of(P,0.0,ax); worstD=min(worstD,d.min())
        for mult,f in fs:
            w,*N=f(*P); N=np.array(N); l=N[ax]/w; q=(N**2).sum(0)/w**2-l**2; D=1-r*r*l*l
            worst_cls=min(worst_cls,(((1-l*l)*(1+1/np.sqrt(D))-q)).min())
print("min over r, axes, channels of F(r)-F(0):",worstD)
print("min class-wise delta(1+1/sqrt D) - q:",worst_cls)
