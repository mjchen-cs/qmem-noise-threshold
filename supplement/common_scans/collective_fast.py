import numpy as np, sys, time
from scipy.linalg import expm
from collective import inner_classes, sector_states, sector_ops, bounds
def f_and_grad(U,w0,Ds):
    p=np.real(np.einsum('ix,ij,jx->x',U.conj(),w0,U)); p=np.maximum(p,1e-15)
    G=np.zeros_like(U); val=0
    W0U=w0@U
    for D in Ds:
        DU=D@U; q=np.real(np.sum(U.conj()*DU,axis=0)); val+=np.sum(q*q/p)
        G+=2*DU*(q/p)[None,:]-W0U*((q*q)/(p*p))[None,:]
    return val,G
def optimize(w0,Ds,restarts,rng,iters=1500):
    D=w0.shape[0]; best=0
    for _ in range(restarts):
        Q,_=np.linalg.qr(rng.normal(size=(D,D))+1j*rng.normal(size=(D,D))); U=Q; eta=0.5
        val,G=f_and_grad(U,w0,Ds)
        for it in range(iters):
            A=U.conj().T@G; A=A-A.conj().T        # skew-Hermitian ascent direction
            nrm=np.linalg.norm(A)
            if nrm<1e-10: break
            while eta>1e-8:
                Un=U@expm(eta*A/nrm*0.5); vn,Gn=f_and_grad(Un,w0,Ds)
                if vn>val: U,val,G=Un,vn,Gn; eta*=1.3; break
                eta*=0.5
            else: break
        best=max(best,val)
    return best
if __name__=="__main__":
    r=float(sys.argv[1]); nsite=int(sys.argv[2]); R=int(sys.argv[3]); probs=[float(x) for x in sys.argv[4].split(',')] if len(sys.argv)>4 else [2/3,1/6,1/6,0.0]
    cl=inner_classes(3,probs); classes=[(w,pr) for w,pr,lam in cl]
    rng=np.random.default_rng(1); t0=time.time(); tot=sld=petz=0; d=2**nsite
    done={}
    for w,rho in sector_states(classes,r,nsite):
        w0,Ds=sector_ops(rho,nsite)
        key=(round(w,12),round(float(np.trace(rho@rho).real),12))
        if key in done: b=done[key]
        else: b=optimize(w0,Ds,R,rng); done[key]=b
        s,p=bounds(w0,Ds); tot+=b; sld+=s; petz+=p
    print(f"n_sites={nsite} r={r:.4f}: K_c={tot/d:.6f} (per site {(tot/d)**(1/nsite):.6f}) | SLD {sld/d:.6f} (per site {(sld/d)**(1/nsite):.6f}) | Petz {petz/d:.6f} (per site {(petz/d)**(1/nsite):.6f})  [{time.time()-t0:.0f}s]",flush=True)
