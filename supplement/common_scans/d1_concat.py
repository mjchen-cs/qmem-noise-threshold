# D1 step 1: does outer coding convert the K (arithmetic-mean) excess of coherent GHZ memories into a real rate?
# Upper bound on the per-system-qubit rate for product-over-blocks protocols:
#   mu_g = ( prod_tau g_tau )^{1/(k 4^k)},  g_tau = tr[T Y T^dag Y],  T = Tr_S[(tau x I) rho'],  Y = (Tr_S rho')^{-1/2}
# Growth requires mu_g > 1/2.  AM per qubit = ((sum_tau g_tau)/4^k)^{1/k}  (= K_k^{1/k}/2).
import numpy as np, itertools
I2=np.eye(2,dtype=complex); X=np.array([[0,1],[1,0]],complex); Yp=np.array([[0,-1j],[1j,0]]); Z=np.diag([1.,-1]).astype(complex)
PA=[I2,X,Yp,Z]
def kron(*a):
    o=np.array([[1.0+0j]])
    for x in a:o=np.kron(o,x)
    return o
def op_on(U,i,n):  # single-qubit U on qubit i of n
    return kron(*[U if j==i else I2 for j in range(n)])
# ---- inner GHZ (bit-flip repetition, m qubits) -> heralded logical Pauli channels
def inner_classes(m,probs):
    d=2**m; V=np.zeros((d,2),complex); V[0,0]=1; V[d-1,1]=1
    classes=[]
    for e in range(2**(m-1)):           # representative with first bit 0
        ebar=(d-1)^e
        D=np.zeros((2,d),complex); D[0,e]=1; D[1,ebar]=1
        # Pauli transfer: logical channel L(rho)=D N(V rho V^dag) D^dag ; get Pauli probs via chi/PTM
        def L(rho):
            r=V@rho@V.conj().T; out=np.zeros((d,d),complex)
            for idx in itertools.product(range(4),repeat=m):
                w=np.prod([probs[i] for i in idx]);
                if w==0: continue
                U=kron(*[PA[i] for i in idx]); out+=w*U@r@U.conj().T
            return D@out@D.conj().T
        R=np.array([[np.real(np.trace(PA[i]@L(PA[j])))/2 for j in range(4)] for i in range(4)])
        w=R[0,0]
        off=np.abs(R-np.diag(np.diag(R))).max()
        assert off<1e-12, ("not Pauli-diagonal",off)
        lam=np.diag(R)/w   # (1, lx, ly, lz)
        # Pauli probabilities of normalized channel
        pr=np.array([1+lam[1]+lam[2]+lam[3],1+lam[1]-lam[2]-lam[3],1-lam[1]+lam[2]-lam[3],1-lam[1]-lam[2]+lam[3]])/4
        classes.append((w,pr,lam[1:]))
    return classes
# ---- outer [[N,N-2,2]] code (or N=1: no outer code) logical basis
def outer_V(N):
    if N==1: return np.eye(2,dtype=complex),1
    k=N-2; n=N
    S1=kron(*[X]*n); S2=kron(*[Z]*n); D=2**n
    Pc=(np.eye(D)+S1)@(np.eye(D)+S2)/4
    Zl=[op_on(Z,j+1,n)@op_on(Z,n-1,n) for j in range(k)]
    Xl=[op_on(X,0,n)@op_on(X,j+1,n) for j in range(k)]
    v0=np.zeros(D,complex); v0[0]=1; v0=Pc@v0
    for Zj in Zl: v0=(v0+Zj@v0)/2
    v0/=np.linalg.norm(v0)
    V=np.zeros((D,2**k),complex)
    for x in range(2**k):
        v=v0.copy()
        for j in range(k):
            if (x>>(k-1-j))&1: v=Xl[j]@v
        V[:,x]=v
    assert np.allclose(V.conj().T@V,np.eye(2**k))
    return V,k
def pair_state(r):  # sqrt(t)|0>|+> + sqrt(1-t)|1>|->
    t=(1+r)/2; p=np.array([1,1])/np.sqrt(2); mns=np.array([1,-1])/np.sqrt(2)
    return np.sqrt(t)*np.kron([1,0],p)+np.sqrt(1-t)*np.kron([0,1],mns)
def run(N,mem_classes,r):
    V,k=outer_V(N)
    # input: k pairs (system_j, logical_j); reorder to system(k) x logical(k)
    psi=pair_state(r)
    for _ in range(k-1): psi=np.kron(psi,pair_state(r))
    psi=psi.reshape([2]*(2*k)).transpose(list(range(0,2*k,2))+list(range(1,2*k,2))).reshape(-1)
    full=np.kron(np.eye(2**k),V)@psi            # system(k) x memory(N)
    rho0=np.outer(full,full.conj())
    dS=2**k; dM=2**N
    # Pauli operators on system for letters
    sysP=[kron(*[PA[i] for i in tau]) for tau in itertools.product(range(4),repeat=k)]
    G=np.zeros(4**k)
    # heralded configurations: each memory qubit picks a class
    for conf in itertools.product(range(len(mem_classes)),repeat=N):
        w=np.prod([mem_classes[c][0] for c in conf]); 
        if w<1e-15: continue
        rho=rho0.copy()
        for i,c in enumerate(conf):
            pr=mem_classes[c][1]; new=np.zeros_like(rho)
            for a in range(4):
                if pr[a]==0: continue
                U=np.kron(np.eye(dS),op_on(PA[a],i,N)); new+=pr[a]*U@rho@U.conj().T
            rho=new
        rho*=w
        R4=rho.reshape(dS,dM,dS,dM)
        S=np.einsum('iaib->ab',R4)
        ev,Vv=np.linalg.eigh((S+S.conj().T)/2); inv=np.array([e**-0.5 if e>1e-14*max(ev) else 0 for e in ev]); Yh=Vv@np.diag(inv)@Vv.conj().T
        for t,P in enumerate(sysP):
            T=np.einsum('ji,iajb->ab',P,R4)   # Tr_S[(P x I) rho]
            G[t]+=np.real(np.trace(T@Yh@T.conj().T@Yh))
    return k,G
def summarize(k,G):
    am=(G.sum()/4**k)**(1/k); gm=np.exp(np.mean(np.log(np.maximum(G,1e-300))))**(1/k)
    return am,gm
if __name__=="__main__":
    def probs(p,a):q=1-p;return [(p+a)/2,q/2,q/2,(p-a)/2]
    p,a=2/3,2/3   # Newton boundary channel, sum lam^2 = 1
    cl=inner_classes(3,probs(p,a))
    for w,pr,lam in cl: print("inner class w=%.4f lam=%s"%(w,np.round(lam,4)))
    # validation: N=1 (no outer code), should give g=(1,0.0286,0.0314,0.943) at r=63/65
    k,G=run(1,cl,63/65); print("N=1 check g:",np.round(G,5),"AM,GM per qubit:",np.round(summarize(k,G),5))
