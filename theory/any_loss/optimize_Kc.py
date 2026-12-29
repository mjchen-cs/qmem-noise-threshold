"""Joint local optimization (L-BFGS) of probe and measurement of the common-measurement quantity K_c, equation (1), for n = log2(D) system qubits and m memory
qubits lost with probability 1-p (flagged). Supplementary Section S24: no value above 1.0000 at the end points.
Usage: python optimize_Kc.py D m restarts p iso seed   (iso = 1: maximally entangled system; 0: any probe), e.g. python optimize_Kc.py 4 2 20 1/5 0 3. Needs jax."""
import jax, jax.numpy as jnp, numpy as np, itertools, sys, time
jax.config.update('jax_enable_x64',True)
from scipy.optimize import minimize
D=int(sys.argv[1]);m=int(sys.argv[2]);R=int(sys.argv[3]);p=eval(sys.argv[4]);iso=int(sys.argv[5]);seed=int(sys.argv[6])
P1=[np.eye(2),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
n=int(np.log2(D));PS=[]
for t in itertools.product(range(4),repeat=n):
    M=np.eye(1)
    for i in t:M=np.kron(M,P1[i])
    PS.append(M)
PS=jnp.array(PS,dtype=complex)
subs=[b for b in itertools.product([0,1],repeat=m)]
sizes=[2*(D*2**sum(b)) for b in subs]   # outcomes per pattern: 2x dimension
def isqrt(M):
    # Newton-free: cholesky-type normalisation: M=LL^+, use L^{-1}
    return jnp.linalg.inv(jnp.linalg.cholesky(M))
Nc=D*2**m
def cplx(x,sh):
    k=int(np.prod(sh));return (x[:k]+1j*x[k:2*k]).reshape(sh)
tot=2*Nc+sum(2*s*(s//2) for s in sizes)
def parts(x):
    Z=cplx(x[:2*Nc],(D,2**m))
    V=isqrt(Z@Z.conj().T)@Z/np.sqrt(D) if iso else Z/jnp.sqrt(jnp.sum(jnp.abs(Z)**2))
    return V.reshape([D]+[2]*m)
def f(x):
    psi=parts(x);o=2*Nc;K=0.;
    for b,s in zip(subs,sizes):
        d=s//2;W=cplx(x[o:o+2*s*d],(d,s));o+=2*s*d
        W=isqrt(W@W.conj().T)@W   # columns w_x, sum |w><w|=1
        A=[i for i in range(m) if b[i]];Ac=[i for i in range(m) if not b[i]];da=2**len(A)
        T=psi.transpose([0]+[1+i for i in A]+[1+i for i in Ac]).reshape(D,da,-1)
        r=jnp.einsum('iac,jbc->iajb',T,T.conj())
        tau=jnp.einsum('Pji,iajb->Pab',PS,r)      # tr_S[P r]
        w=W.reshape(D,da,s)
        num=jnp.real(jnp.einsum('iax,Pij,Pab,jbx->Px',w.conj(),PS,tau,w))/D
        den=num[0]
        K=K+p**len(A)*(1-p)**len(Ac)*jnp.sum(num**2/(den+1e-12))/D
    return -K
g=jax.jit(jax.value_and_grad(f))
def fun(x):
    v,d=g(x);return float(v),np.array(d)
rng=np.random.default_rng(seed);out=[];best=None;t0=time.time()
for _ in range(R):
    r=minimize(fun,rng.normal(size=tot),jac=True,method='L-BFGS-B',options=dict(maxiter=1500,maxfun=2000))
    out.append(-r.fun)
    if best is None or -r.fun>best[0]:best=(-r.fun,r.x)
out.sort();print(f'Kc D={D} m={m} p={p:.4f} iso={iso} max={out[-1]:.6f} top={np.round(out[-4:],5)} med={out[len(out)//2]:.5f} t={time.time()-t0:.0f}',flush=True)
