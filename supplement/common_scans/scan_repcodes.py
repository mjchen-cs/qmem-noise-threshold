# Supplementary scan: repetition codes m = 3, 5, 7, B(r) = min(relaxed U, Petz K) per site (both multiplicative bounds),
# all three aligned axes, r in [0, 0.99999]. Closed forms only (no optimization).
import numpy as np, sys, json, time
from repcode_classes import classes
def block_u(r,l,q):
    rl=r*l; p0,p1=(1+rl)/2,(1-rl)/2; t0=(r+l)/(1+rl); t1=(l-r)/(1-rl); z0,z1=1+t0*t0,1+t1*t1
    D=1-r*r*l*l; eps=1-r*r; K=eps*(1+l*l+2*q)/D
    C=np.sqrt(z0*z1)>=K
    x=np.maximum(z0,K*np.sqrt(p1/p0)); y=K*K/x; y2=np.maximum(y,z1); x2=np.where(y<z1,np.maximum(z0,K*K/z1),x)
    u_cl=p0*x2+p1*y2
    return np.where(C,p0*z0+p1*z1,u_cl)
def block_P(r,l,q):
    D=1-r*r*l*l; eps=1-r*r; return 2-eps*(1-l*l)/D+eps*q/np.sqrt(D)
def code_B(p,m,ax,rs):
    U=0; K=0
    for mult,w,N in classes(p,m):
        if w<1e-15: continue
        lam=N/w; l=lam[ax]; q=lam@lam-l*l; l=np.clip(l,-1+1e-15,1-1e-15)
        U=U+mult*w*block_u(rs,l,q)/2; K=K+mult*w*block_P(rs,l,q)/2
    return U,K
def sample_channels(N,rng):
    out=[]
    # (i) uniform on the sphere inside the tetrahedron
    while len(out)<N*0.6:
        v=rng.normal(size=3); v/=np.linalg.norm(v); p=np.array([1+v.sum(),1+v[0]-v[1]-v[2],1-v[0]+v[1]-v[2],1-v[0]-v[1]+v[2]])/4
        if p.min()>=0: out.append(('sphere',p))
    # (ii) near the saturating corners (complete dephasing onto x, y or z), inside the ball
    while sum(1 for t,_ in out if t=='corner')<N*0.2:
        a=rng.integers(3); base=np.zeros(4); base[0]=0.5; base[1+a]=0.5
        eps=10**rng.uniform(-4,-0.7); p=base+eps*rng.dirichlet(np.ones(4))-eps*base*rng.uniform(0,1)
        p=np.maximum(p,0); p/=p.sum()
        lam=np.array([p[0]+p[1]-p[2]-p[3],p[0]-p[1]+p[2]-p[3],p[0]-p[1]-p[2]+p[3]])
        if lam@lam<=1: out.append(('corner',p))
    # (iii) near Newton-type channels (relabelings of (2/3,2/3,1/3)), on the sphere
    import itertools
    base=np.array([2/3,2/3,1/3])
    while sum(1 for t,_ in out if t=='newton')<N*0.2:
        perm=rng.permutation(3); sg=rng.choice([-1,1],3); v=base[perm]*sg+rng.normal(size=3)*0.05; v/=np.linalg.norm(v)
        p=np.array([1+v.sum(),1+v[0]-v[1]-v[2],1-v[0]+v[1]-v[2],1-v[0]-v[1]+v[2]])/4
        if p.min()>=0: out.append(('newton',p))
    return out
if __name__=="__main__":
    N=int(sys.argv[1]); rng=np.random.default_rng(7)
    rs=np.r_[np.linspace(0,0.98,400),1-np.logspace(-2,-5,60)]
    chans=sample_channels(N,rng); res={}
    for m in (3,5,7):
        t0=time.time(); worst=(-1,); hist=[]; worstU=(-1,); worstK=(-1,)
        for kind,p in chans:
            for ax in range(3):
                U,K=code_B(p,m,ax,rs); B=np.minimum(U,K); i=int(np.argmax(B))
                hist.append(B.max())
                if B[i]>worst[0]: worst=(B[i],kind,list(np.round(p,4)),ax,rs[i],U[i],K[i])
                if K.max()>worstK[0]: worstK=(K.max(),kind,list(np.round(p,4)),ax,rs[int(np.argmax(K))])
        hist=np.array(hist)
        res[m]=dict(n_channels=len(chans),max_B=worst[0],at=worst[1:],frac_B_above_0p999=float((hist>0.999).mean()),max_Petz=worstK[0],Petz_at=worstK[1:])
        print(f"m={m}: {len(chans)} channels x 3 axes x {len(rs)} r: max B = {worst[0]:.7f} ({worst[1]}, p={worst[2]}, axis {'xyz'[worst[3]]}, r={worst[4]:.5f}, U={worst[5]:.6f}, Petz={worst[6]:.6f}); max Petz alone = {worstK[0]:.6f} [{time.time()-t0:.0f}s]",flush=True)
    json.dump({str(k):v for k,v in res.items()},open('scan_repcodes.json','w'),indent=1,default=str)
