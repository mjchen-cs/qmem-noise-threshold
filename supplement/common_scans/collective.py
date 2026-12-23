# Side line: can a COMMON collective measurement on two Newton memories extract more than on one?
# Measuring the bit-flip syndrome first is lossless (omega0 and all D_P are block diagonal in syndrome sectors),
# so per site: system qubit + logical qubit (4-dim) per sector; two sites: 16-dim per sector pair.
# K_c = (1/d) * max_M sum_P chi2_cl(M,P)  (all d^2 system Paulis incl. I); memoryless value 1; growth needs K_c^(1/n) > 1.
# We maximize over rank-one projective measurements (achievable values) and compare with SLD/Petz upper bounds.
import numpy as np, itertools, sys, time
from scipy.optimize import minimize
from scipy.linalg import expm
from d1_concat import inner_classes, pair_state
I2=np.eye(2,dtype=complex); X=np.array([[0,1],[1,0]],complex); Yp=np.array([[0,-1j],[1j,0]]); Z=np.diag([1.,-1]).astype(complex)
PA=[I2,X,Yp,Z]
def kron(*a):
    o=np.array([[1.0+0j]])
    for x in a:o=np.kron(o,x)
    return o
def apply_pauli(rho,pr,pos,n):   # logical Pauli channel on qubit pos of n
    out=0
    for a in range(4):
        if pr[a]<=0: continue
        U=kron(*[PA[a] if j==pos else I2 for j in range(n)]); out=out+pr[a]*U@rho@U.conj().T
    return out
def sector_states(classes,r,nsite):
    # ordering per site: (system_i, logical_i); full order (S1,L1,S2,L2,...) -> reorder to (S...,L...)
    psi1=pair_state(r); psi=psi1
    for _ in range(nsite-1): psi=np.kron(psi,psi1)
    rho0=np.outer(psi,psi.conj()); n=2*nsite
    perm=list(range(0,n,2))+list(range(1,n,2))
    out=[]
    for conf in itertools.product(range(len(classes)),repeat=nsite):
        w=np.prod([classes[c][0] for c in conf]); rho=rho0.copy()
        for i,c in enumerate(conf): rho=apply_pauli(rho,classes[c][1],2*i+1,n)
        rho=rho.reshape([2]*(2*n)).transpose(perm+[p+n for p in perm]).reshape(2**n,2**n)
        out.append((w,w*rho))
    return out
def sector_ops(rho,nsite):
    d=2**nsite; R4=rho.reshape(d,d,d,d); rA=np.einsum('iaib->ab',R4); w0=np.kron(np.eye(d)/d,rA)
    Ps=[kron(*[PA[i] for i in t]) for t in itertools.product(range(4),repeat=nsite)]
    Ds=[np.kron(P,np.einsum('ji,iajb->ab',P,R4))/d for P in Ps]
    return w0,Ds
def chi_sum(U,w0,Ds):
    p0=np.real(np.einsum('ix,ij,jx->x',U.conj(),w0,U)); tot=0
    for D in Ds:
        q=np.real(np.einsum('ix,ij,jx->x',U.conj(),D,U)); tot+=np.sum(np.where(p0>1e-15,q*q/np.maximum(p0,1e-15),0))
    return tot
def herm(v,D):
    H=np.zeros((D,D),complex); iu=np.triu_indices(D,1); H[np.diag_indices(D)]=v[:D]; k=len(iu[0])
    H[iu]=v[D:D+k]+1j*v[D+k:D+2*k]; return H+np.triu(H,1).conj().T
def best_measure(w0,Ds,restarts,rng):
    D=w0.shape[0]; best=0
    for _ in range(restarts):
        res=minimize(lambda v:-chi_sum(expm(1j*herm(v,D)),w0,Ds),rng.normal(size=D*D)*0.8,method='L-BFGS-B',options=dict(maxiter=300))
        best=max(best,-res.fun)
    return best
def bounds(w0,Ds):
    q,V=np.linalg.eigh(w0); q=np.maximum(q,0); den=q[:,None]+q[None,:]; pp=np.sqrt(np.outer(q,q))
    sld=petz=0
    for D in Ds:
        Db=np.abs(V.conj().T@D@V)**2
        sld+=np.sum(np.where(den>1e-15,2*Db/np.where(den>1e-15,den,1),0)); petz+=np.sum(np.where(pp>1e-15,Db/np.where(pp>1e-15,pp,1),0))
    return sld,petz
if __name__=="__main__":
    lam_probs=[2/3,1/6,1/6,0.0]; r=float(sys.argv[1]) if len(sys.argv)>1 else 63/65
    nsite=int(sys.argv[2]) if len(sys.argv)>2 else 1; R=int(sys.argv[3]) if len(sys.argv)>3 else 4
    cl=inner_classes(3,lam_probs); classes=[(w,pr) for w,pr,lam in cl]
    rng=np.random.default_rng(0); t0=time.time(); tot=sld=petz=0; d=2**nsite; cache={}
    for w,rho in sector_states(classes,r,nsite):
        w0,Ds=sector_ops(rho,nsite)
        key=round(w,12)
        b=best_measure(w0,Ds,R,rng); s,p=bounds(w0,Ds); tot+=b; sld+=s; petz+=p
    print(f"n_sites={nsite} r={r:.4f}: common-measurement K_c = {tot/d:.6f} (per site {(tot/d)**(1/nsite):.6f}); SLD K_m = {sld/d:.6f}; Petz K = {petz/d:.6f}  [{time.time()-t0:.0f}s]")
