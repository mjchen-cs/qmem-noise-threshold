import numpy as np, sys, time
from scipy.linalg import expm
from gen_blocks import letters, cond, state
from block_model import kfold
from collective import bounds
from collective_fast import f_and_grad
from warmstart_lib import ascend
rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 and __name__=='__main__' else 1)
def best(W,DD,U0=None,R=6,kick=0.3):
    D=W.shape[0]; bst=(None,-1); starts=[]
    if U0 is not None:
        starts.append(U0)
        for t in range(R):
            H=rng.normal(size=(D,D))+1j*rng.normal(size=(D,D)); H=(H+H.conj().T)/2
            starts.append(U0@expm(1j*kick*H/np.linalg.norm(H)*np.sqrt(D)))
    for t in range(R):
        Q,_=np.linalg.qr(rng.normal(size=(D,D))+1j*rng.normal(size=(D,D))); starts.append(Q)
    for S in starts:
        U,v,_=ascend(S,W,DD,2000)
        if v>bst[1]: bst=(U,v)
    return bst
if __name__=="__main__":
  N=int(sys.argv[1]); kmax=3
  for trial in range(N):
      while True:
          lam=rng.uniform(-1,1,3)
          try: state(0.5,lam); break
          except AssertionError: pass
      r=rng.uniform(0,1); lhs,rhs=cond(r,lam)
      w,L=letters(r,lam); w=w.astype(complex); L=[x.astype(complex) for x in L]
      U1,v1=best(w,L,R=20); s1,p1=bounds(w,L); eig=f_and_grad(np.eye(2,dtype=complex),w,L)[0]
      out=f"lam={np.round(lam,2)} r={r:.2f} (C) {'holds' if lhs<=rhs else 'FAILS'} | k=1 common {v1:.6f} (eigbasis {eig:.6f}) SLD {s1:.6f} Petz {p1:.6f}"
      for k in range(2,kmax+1):
          W,DD=kfold(w,L,k); U0=U1
          for _ in range(k-1): U0=np.kron(U0,U1)
          _,v=best(W,DD,U0,R=3); s,p=bounds(W,DD)
          out+=f" | k={k}: common ratio {v/v1**k:.6f} SLD ratio {s/s1**k:.5f}"
      print(out,flush=True)
